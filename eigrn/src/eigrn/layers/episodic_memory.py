"""Episodic Index Memory & Controller for EIGRN.

This module implements the two components that give EIGRN its
*episodic* memory: an :class:`EpisodicMemoryBank` (a differentiable,
soft-addressed key/value store with surprise-driven LRU eviction) and a
:class:`CircuitController` (a straight-through-estimator gate that turns
soft token/memory probabilities into a hard routing mask).

The memory bank is an indexed key--mask store over ``N`` slots.  Reads
use a softmax ``top_r`` attention over slot keys; writes (updates)
perform three operations every chunk:

1. **Decay & age**
   stored masks decay by ``gamma ** C``; slot ages advance by ``C``.

2. **Slot reinforcement**
   the chunk's attention weights ``W`` scatter the current chunk's keys
   (``k_in``) and routed masks (``m_eff``) back onto the *read* slots,
   reinforcing whatever the model attended to.  Keys are renormalised
   with root-mean-square normalisation (unit RMS) so their magnitudes
   stay bounded.  Slots that were "hit" have their age reset.

3. **Novelty insertion (LRU)**
   the least-recently-used slot (``argmax age``) is overwritten by the
   chunk's most surprising / salient token, refreshing the memory with
   genuinely new content.

Everything is written in a purely functional, out-of-place style: no
module ever mutates a tensor that participates in autograd in place.
State is passed in and out explicitly and may be detached when carried
across chunk boundaries (see :class:`EpisodicMemoryBank` for the exact
policy).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

__all__ = ["MemoryState", "EpisodicMemoryBank", "CircuitController"]

_EPS = 1e-6


def _rms_norm(x: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    """Root-mean-square normalisation (unit RMS, i.e. L2 norm ``sqrt(d)``).

    Distinct from L2 unit normalisation: normalising to unit *RMS* keeps the
    key magnitude at ``sqrt(d_k)``.  Because the read logits are
    ``q @ K^T / sqrt(d_k)``, a perfect match then yields a logit of
    ``sqrt(d_k)`` (a strong signal) rather than the weak ``1 / sqrt(d_k)``
    produced by unit-L2 keys -- this is what lets the softmax read
    concentrate sharply on the genuinely matching slot.  The invariant
    ``torch.allclose(x.pow(2).mean(-1), 1)`` (norm ``sqrt(d_k)``) holds.
    """
    return x / (x.pow(2).mean(-1, keepdim=True).add(eps)).sqrt()


@dataclass
class MemoryState:
    """A snapshot of the episodic memory bank.

    Attributes
    ----------
    keys:
        Slot key vectors, shape ``(B, N, d_k)``.  Always kept
        RMS-normalised (unit RMS, L2 norm ``sqrt(d_k)``) so magnitudes
        stay bounded.
    masks:
        Slot gating masks, shape ``(B, N, G)``.  Values in ``[0, 1]``.
    ages:
        Integer-valued recency counters, shape ``(B, N)``.  Larger means
        older / longer since the slot was last hit.
    """

    keys: torch.Tensor  # (B, N, d_k)
    masks: torch.Tensor  # (B, N, G)
    ages: torch.Tensor  # (B, N)

    def detach(self) -> "MemoryState":
        """Return a copy of this state detached from autograd.

        Used when carrying state across chunk boundaries so gradients do
        not backpropagate through an arbitrarily long update history.
        """
        return MemoryState(
            keys=self.keys.detach(),
            masks=self.masks.detach(),
            ages=self.ages.detach(),
        )

    def to(self, device: torch.device | str) -> "MemoryState":
        return MemoryState(
            keys=self.keys.to(device),
            masks=self.masks.to(device),
            ages=self.ages.to(device),
        )


class EpisodicMemoryBank(nn.Module):
    r"""Soft-addressed episodic key--mask store with surprise-driven LRU.

    Parameters
    ----------
    n_slots:
        Number of memory slots ``N``.
    d_k:
        Dimensionality of the key vectors.
    g_blocks:
        Number of gate blocks ``G`` (dimension of the stored masks).
    top_r:
        How many slots receive non-zero read attention (``top_r``-sparse
        softmax).
    gamma:
        Mask decay factor per token, in ``(0, 1]``.
    eta:
        Slot-reinforcement learning rate, in ``(0, 1)``.
    lambda_age:
        Recency penalty scale applied to the read logits.  Kept small by
        default so that genuine -- but older -- memories remain
        retrievable (an old memory should not be penalised out of
        existence).  ``lambda_age * age`` should stay well below the
        match signal ``1 / sqrt(d_k)`` for the typical age range.
    eps_hit:
        A slot whose read weight exceeds ``eps_hit`` counts as "hit" and
        has its age reset to zero.
    """

    def __init__(
        self,
        n_slots: int,
        d_k: int,
        g_blocks: int,
        top_r: int,
        gamma: float = 0.95,
        eta: float = 0.3,
        lambda_age: float = 1e-3,
        eps_hit: float = 1e-3,
    ) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.d_k = d_k
        self.g_blocks = g_blocks
        self.top_r = top_r
        self.gamma = gamma
        self.eta = eta
        self.lambda_age = lambda_age
        self.eps_hit = eps_hit

    # ------------------------------------------------------------------ #
    # State construction
    # ------------------------------------------------------------------ #
    def init_state(self, batch_size: int, device: torch.device) -> MemoryState:
        """Create a fresh, empty memory state.

        Keys are initialised as random RMS-normalised vectors; masks are
        zero; ages
        are a strictly increasing ramp ``age[n] = n``.  The ramp gives
        every slot a *distinct* recency so that ``argmax(age)`` eviction
        deterministically recycles unused slots in a stable order (from
        the highest index downward) instead of tie-breaking onto a single
        slot.  Once a slot is written its age resets to zero, protecting
        freshly stored content from being immediately overwritten.

        The tensors are *not* tracked by autograd (they are the
        persistent memory, mutated across chunks via functional updates).
        """
        keys = _rms_norm(
            torch.randn(batch_size, self.n_slots, self.d_k, device=device)
        )
        masks = torch.zeros(batch_size, self.n_slots, self.g_blocks, device=device)
        ages = torch.arange(
            self.n_slots, device=device, dtype=torch.float32
        ).expand(batch_size, -1).contiguous()
        return MemoryState(keys=keys, masks=masks, ages=ages)

    # ------------------------------------------------------------------ #
    # Forward: read
    # ------------------------------------------------------------------ #
    def _read_raw(self, q: torch.Tensor, state: MemoryState) -> torch.Tensor:
        r"""Compute raw read logits ``(B, C, N)`` from queries ``q``.

        ``logits = q @ K^T / sqrt(d_k) - lambda_age * age``
        """
        K, ages = state.keys, state.ages  # (B,N,d_k), (B,N)
        sim = torch.einsum("bcd,bnd->bcn", q, K) / (self.d_k ** 0.5)
        age_penalty = self.lambda_age * ages[:, None, :]  # (B,1,N)
        return sim - age_penalty

    def top_r_weights(self, logits: torch.Tensor) -> torch.Tensor:
        r"""Sparse ``top_r`` softmax over the last dimension.

        Masks all but the ``top_r`` largest logits to ``-inf`` before the
        softmax, so exactly ``top_r`` slots receive mass (fewer if the
        number of slots is smaller).
        """
        B, C, N = logits.shape
        k = min(self.top_r, N)
        vals, _ = torch.topk(logits, k, dim=-1)
        keep = vals[..., -1:]  # k-th largest value (broadcast threshold)
        masked = torch.where(
            logits >= keep, logits, torch.full_like(logits, float("-inf"))
        )
        return torch.softmax(masked, dim=-1)

    def read_chunk(
        self, q: torch.Tensor, state: MemoryState
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the memory bank.

        Parameters
        ----------
        q:
            Queries ``(B, C, d_k)``.
        state:
            Current memory state.

        Returns
        -------
        W:
            Sparse ``top_r`` softmax weights ``(B, C, N)``.
        P_mem:
            Retrieved masks ``(B, C, G) = W @ M``.
        """
        logits = self._read_raw(q, state)
        W = self.top_r_weights(logits)  # (B,C,N)
        P_mem = torch.einsum("bcn,bng->bcg", W, state.masks)  # (B,C,G)
        return W, P_mem

    def surprise(self, logits: torch.Tensor) -> torch.Tensor:
        r"""Return per-query surprise ``1 - max softmax(logits)``.

        ``surprise = 1 - max_n softmax(logits)`` -- high when no slot
        explains the query well.
        """
        probs = torch.softmax(logits, dim=-1)  # (B,C,N)
        return 1.0 - probs.max(dim=-1).values  # (B,C)

    # ------------------------------------------------------------------ #
    # Forward: update
    # ------------------------------------------------------------------ #
    def update_chunk(
        self,
        k_in: torch.Tensor,
        m_eff: torch.Tensor,
        attn_weights: torch.Tensor,
        surprise: torch.Tensor,
        state: MemoryState,
    ) -> MemoryState:
        r"""Apply one chunk's write to the memory and return a new state.

        Parameters
        ----------
        k_in:
            Chunk keys ``(B, C, d_k)``.
        m_eff:
            Chunk STE masks ``(B, C, G)``.
        attn_weights:
            Read weights ``W`` ``(B, C, N)`` from :meth:`read_chunk`.
        surprise:
            Per-token surprise ``(B, C)`` from :meth:`surprise`.
        state:
            The previous memory state.

        Returns
        -------
        MemoryState
            A brand new state (fresh tensors) for the *next* chunk.
        """
        K = state.keys  # (B,N,d_k)
        M = state.masks  # (B,N,G)
        age = state.ages  # (B,N)

        C = k_in.shape[1]
        gC = self.gamma ** C

        # ---- 1. Decay & age ------------------------------------------- #
        M_dec = gC * M  # (B,N,G)
        age_next = age + C  # (B,N)

        # ---- 2. Slot reinforcement ------------------------------------ #
        # Reinforce slots in proportion to *match confidence* (1 - surprise).
        # A novel chunk (surprise ~ 1) matches nothing yet, so scattering it
        # thinly across slots via ``W`` would only create noisy "ghost"
        # copies; its clean storage is handled by novelty insertion below.
        # A well-matched chunk (surprise ~ 0) is genuinely explained by the
        # slots it read, so it is reinforced at full strength.  This keeps
        # freshly-inserted keys/masks from being diluted by later writes.
        W = attn_weights  # (B,C,N)
        w_slot = W.sum(dim=1)  # (B,N)   -- per-slot mass summed over chunk
        reinforce = (1.0 - surprise).clamp(0.0, 1.0)  # (B,C) match confidence
        dM = torch.einsum("bcn,bcg,bc->bng", W, m_eff, reinforce)  # (B,N,G)
        dK = torch.einsum("bcn,bcd,bc->bnd", W, k_in, reinforce)  # (B,N,d_k)

        M_upd = (M_dec + self.eta * dM).clamp(0.0, 1.0)  # (B,N,G)
        K_upd = _rms_norm(K + self.eta * dK)  # (B,N,d_k) RMS-normed

        # A hit slot has its age reset to zero.
        hit = w_slot > self.eps_hit  # (B,N)
        age_next = torch.where(hit, torch.zeros_like(age_next), age_next)

        # ---- 3. Novelty insertion (LRU overwrite) --------------------- #
        keys = K_upd
        masks = M_upd
        ages = age_next

        if C > 0:
            # Candidate token per batch: highest surprise within the chunk.
            # High surprise => the memory failed to explain this token.
            # Tie-break by recency if several tokens are equally surprising,
            # but here we simply take the argmax surprise.
            cand_idx = surprise.argmax(dim=1)  # (B,)
            b_idx = torch.arange(k_in.shape[0], device=k_in.device)
            k_star = _rms_norm(k_in[b_idx, cand_idx])  # (B,d_k)
            m_star = m_eff[b_idx, cand_idx]            # (B,G)

            # Overwrite the *oldest* slot (argmax age) for every batch item.
            # Functional / out-of-place scatter: clone the buffers, then use
            # ``index_put_`` only on the freshly-cloned copies (never on a
            # tensor that still participates in autograd).  Cast the inserted
            # values to the destination dtype so a bf16 forward works under
            # ``torch.autocast`` (the memory buffers are stored in fp32).
            oldest = ages.argmax(dim=1)  # (B,)
            keys = keys.clone()
            masks = masks.clone()
            ages = ages.clone()

            keys = keys.index_put(
                (b_idx, oldest), k_star.to(keys.dtype)
            )
            masks = masks.index_put(
                (b_idx, oldest), m_star.to(masks.dtype)
            )
            ages = ages.index_put(
                (b_idx, oldest), torch.zeros_like(ages[b_idx, oldest])
            )

        return MemoryState(keys=keys, masks=masks, ages=ages)


class CircuitController(nn.Module):
    r"""Straight-through hard gate over a soft routing probability.

    Given a *blended* routing probability ``p_s`` ``(B, C, G)`` -- already
    combining the token-driven circuit probability and the retrieved memory
    mask (spec §3.2, ``P_s = beta * P_tok + (1 - beta) * P_mem``) -- this
    module binarises it against the threshold ``tau`` with a straight-through
    estimator::

        hard   = (p_s > tau).float()     # hard forward value (spec: 1[P_s > tau])
        m_eff  = hard + (p_s - p_s.detach())   # STE: forward=hard, backward=p_s.grad

    The parentheses make ``p_s - p_s.detach()`` exactly zero in the forward
    pass, so ``m_eff`` is truly binary while gradients still flow through the
    soft probability ``p_s``.  ``m_expanded`` repeats each gate block's value
    across ``block_size = D // G`` contiguous channels (so channel ``d``
    carries ``m_eff[..., d // block_size]``) for gating the token stream, per
    the spec's "repeat-interleave" expansion.

    This formulation follows spec §3.2 exactly: the *blend* ``P_s`` is what is
    thresholded, not an independent log-odds gate, so ``beta`` (the token vs
    memory mixing weight) is the only routing parameter and the module has no
    learned weights of its own.

    Parameters
    ----------
    d_model:
        Feature dimension ``D`` (used only for the ``D % G == 0`` check and
        the ``D``-channel expansion).
    g_blocks:
        Number of gate blocks ``G``.
    tau:
        Binarisation threshold (spec default ``0.5``).  ``m_eff = 1[P_s > tau]``.
    """

    def __init__(
        self, d_model: int, g_blocks: int, tau: float = 0.5
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.g_blocks = g_blocks
        self.tau = tau

    def forward(
        self, p_s: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Binarise the blended routing probability and expand to ``D`` channels.

        Parameters
        ----------
        p_s:
            Blended soft routing probability ``(B, C, G)`` in ``[0, 1]``.

        Returns
        -------
        m_eff:
            Hard binary gate mask ``(B, C, G)`` (STE).
        m_expanded:
            ``(B, C, D)`` expansion of ``m_eff`` via repeat-interleave.
        """
        if p_s.ndim != 3 or p_s.shape[-1] != self.g_blocks:
            raise ValueError(
                f"CircuitController expects p_s of shape (B, C, {self.g_blocks}); "
                f"got {tuple(p_s.shape)}"
            )
        if self.d_model % self.g_blocks != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"g_blocks ({self.g_blocks})"
            )
        hard = (p_s > self.tau).to(p_s.dtype)  # (B,C,G) binary
        # Straight-through estimator.  Parentheses are load-bearing: compute
        # ``(p_s - p_s.detach())`` first so it is *exactly* zero in the forward
        # pass, then ``hard + 0.0 == hard`` yields an exact binary mask.
        # Gradients still flow through ``p_s`` because the detached copy has
        # no gradient.
        m_eff = hard + (p_s - p_s.detach())  # STE: forward=hard, backward=p_s.grad
        # Expand G blocks to D channels via repeat-interleave: channel ``d``
        # belongs to block ``d // block_size``, so its gate value is
        # ``m_eff[..., d // block_size]``.  (Broadcast/expand would give the
        # wrong layout -- each block's value must *repeat* contiguously.)
        block_size = self.d_model // self.g_blocks
        m_expanded = torch.repeat_interleave(m_eff, block_size, dim=-1)
        return m_eff, m_expanded
