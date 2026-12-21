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


def thresholded_read_weights(
    logits: torch.Tensor,
    threshold,
    ste_temp: float = 0.1,
    use_ste: bool = False,
) -> torch.Tensor:
    """Hard-thresholded softmax with an optional straight-through surrogate.

    Forward (for ``threshold`` scalar/tensor ``theta`` and logits ``L``)::

        h_i   = 1[L_i >= theta]
        W_i   = exp(L_i) h_i / sum_j exp(L_j) h_j      (uniform if all h=0)

    For ``use_ste=True`` the hard weights are kept bit-exact in the forward
    pass and a zero-valued surrogate term adds the threshold gradient::

        s_i   = logsigmoid((L_i - theta) / T)           (L detached)
        W_s   = softmax(L + log s)                      (L detached)
        W     = W_hard + (W_s - W_s.detach())

    ``W_s - W_s.detach()`` is exactly zero forward, so logits keep the exact
    hard-thresholded softmax Jacobian while ``dL/dtheta`` is the smooth
    surrogate ``dW_s/dtheta`` (finite even in the all-below fallback).
    """
    masked = torch.where(
        logits >= threshold,
        logits,
        torch.full_like(logits, float("-inf")),
    )
    any_on = masked.isfinite().any(dim=-1, keepdim=True)
    safe = torch.where(any_on, masked, torch.zeros_like(masked))
    W_hard = torch.softmax(safe, dim=-1)
    if use_ste:
        L = logits.detach()
        log_s = torch.nn.functional.logsigmoid((L - threshold) / ste_temp)
        W_s = torch.softmax(L + log_s, dim=-1)
        return W_hard + (W_s - W_s.detach())
    return W_hard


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
    timestamps: torch.Tensor | None = None  # (B, N) global write time, or None

    def detach(self) -> "MemoryState":
        """Return a copy of this state detached from autograd.

        Used when carrying state across chunk boundaries so gradients do
        not backpropagate through an arbitrarily long update history.
        """
        return MemoryState(
            keys=self.keys.detach(),
            masks=self.masks.detach(),
            ages=self.ages.detach(),
            timestamps=self.timestamps.detach() if self.timestamps is not None else None,
        )

    def to(self, device: torch.device | str) -> "MemoryState":
        return MemoryState(
            keys=self.keys.to(device),
            masks=self.masks.to(device),
            ages=self.ages.to(device),
            timestamps=self.timestamps.to(device) if self.timestamps is not None else None,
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
        temporal: bool = False,
        read_threshold: float | None = None,
        learnable_read_threshold: bool = False,
        threshold_ste_temp: float = 0.1,
        write_topk: int = 1,
        write_threshold: float = 0.0,
        chunk_size: int = 256,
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

        # ---- temporal grounding: learned relative-time scorer -------------- #
        # phi(dt) is added to the content logits so retrieval becomes
        # "content-similar AND temporally appropriate".  Content addressing
        # stays pure (q@K^T); time is a separate additive term over the
        # relative age dt = t_now - t_slot.
        self.temporal = temporal
        if temporal:
            # 1-hidden-layer MLP: relative age (log-scaled inside forward) -> score.
            self.phi = nn.Sequential(
                nn.Linear(1, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
        else:
            self.phi = None

        # ---- compute a global monotonic step counter ------------------------ #
        # incremented each chunk to timestamp writes.
        self.chunk_size = chunk_size
        # Runtime-only global chunk counter (never saved/loaded): it just needs
        # to be monotonic within a forward pass for temporal grounding.
        self.register_buffer(
            "step_counter", torch.zeros((), dtype=torch.long), persistent=False
        )

        # ---- thresholded read: similarity-gated co-activation --------------- #
        # If set, reads pass ALL slots whose score exceeds read_threshold
        # (adaptive count) instead of a fixed top_r.  Otherwise top_r sparse.
        # When learnable_read_threshold is True, the threshold is a per-bank
        # scalar nn.Parameter initialised to ``read_threshold`` (default 0.5).
        # The forward pass uses the exact hard comparison; a straight-through
        # surrogate provides a gradient to the threshold parameter.
        self.learnable_read_threshold = bool(learnable_read_threshold)
        self.threshold_ste_temp = float(threshold_ste_temp)
        if self.learnable_read_threshold:
            init_thr = 0.5 if read_threshold is None else float(read_threshold)
            self.read_threshold = init_thr
            self.read_threshold_param = nn.Parameter(
                torch.tensor(init_thr, dtype=torch.float32)
            )
        else:
            self.read_threshold = read_threshold
            self.register_parameter("read_threshold_param", None)

        # ---- surprise-gated top-k write ------------------------------------ #
        # write_topk: how many most-surprising tokens per chunk may be stored.
        # write_threshold: only store a candidate if surprise > threshold.
        self.write_topk = write_topk
        self.write_threshold = write_threshold

    def threshold_value(self):
        """Return the effective read threshold (learned scalar tensor or float)."""
        if self.read_threshold_param is not None:
            return self.read_threshold_param
        return self.read_threshold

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
        timestamps = None
        if self.temporal:
            # slots start "infinitely old" (large negative time) so empty slots
            # are never temporally preferred; written slots get stamped positive.
            timestamps = torch.full(
                (batch_size, self.n_slots), -1e6, device=device, dtype=torch.float32
            )
        return MemoryState(keys=keys, masks=masks, ages=ages, timestamps=timestamps)

    # ------------------------------------------------------------------ #
    # Forward: read
    # ------------------------------------------------------------------ #
    def _read_raw(self, q: torch.Tensor, state: MemoryState) -> torch.Tensor:
        r"""Compute raw read logits ``(B, C, N)`` from queries ``q``.

        ``logits = q @ K^T / sqrt(d_k) - lambda_age * age``

        When ``temporal`` is enabled, a learned relative-time term ``phi(dt)``
        is added (``dt = t_now - t_slot``), so retrieval is content-similar AND
        temporally-appropriate, without contaminating the content match.

        ``read_threshold`` (if set) is applied by ``top_r_weights``.
        """
        K, ages = state.keys, state.ages  # (B,N,d_k), (B,N)
        sim = torch.einsum("bcd,bnd->bcn", q, K) / (self.d_k ** 0.5)
        age_penalty = self.lambda_age * ages[:, None, :]  # (B,1,N)
        logits = sim - age_penalty
        if self.temporal and state.timestamps is not None:
            t_now = self.step_counter.float()  # current chunk index
            ts = state.timestamps[:, None, :]  # (B,1,N)
            dt = (t_now - ts).clamp(min=0.0)  # (B,1,N) relative age, >= 0
            # Empty (never-written) slots start at timestamp -1e6, so dt ~ 1e6:
            # clamp to a bounded scale (in chunks) so log1p stays well-behaved.
            dt = dt.clamp(max=1e6)
            feat = torch.log1p(dt).unsqueeze(-1)  # (B,1,N,1)
            time_score = self.phi(feat).squeeze(-1)  # (B,1,N)
            # Bound the temporal contribution so it can never dominate/explode
            # the content logits before the softmax.
            time_score = torch.tanh(time_score) * 4.0
            logits = logits + time_score
        return logits

    def top_r_weights(self, logits: torch.Tensor) -> torch.Tensor:
        r"""Sparse ``top_r`` softmax over the last dimension.

        Masks all but the ``top_r`` largest logits to ``-inf`` before the
        softmax, so exactly ``top_r`` slots receive mass (fewer if the
        number of slots is smaller).

        When ``self.read_threshold`` is set, instead masks all logits below a
        score threshold to ``-inf`` (adaptive count: however many slots are
        genuinely similar contribute, in parallel, at similarity-weighted
        amplitude), and returns both the sparse weights and the number of
        surviving slots (for the thresholded co-activation reading).
        """
        B, C, N = logits.shape
        threshold = self.threshold_value()
        if threshold is not None:
            # similarity-gated co-activation: keep every slot above threshold.
            # If EVERY slot is below threshold, thresholded_read_weights falls
            # back to uniform weights to avoid softmax(all -inf) -> NaN.
            use_ste = (
                self.read_threshold_param is not None
                and torch.is_grad_enabled()
                and self.read_threshold_param.requires_grad
            )
            return thresholded_read_weights(
                logits, threshold, self.threshold_ste_temp, use_ste=use_ste
            )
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
        # Cheaper, mathematically-identical reduction: softmax is monotone over
        # its argmax index, so max(softmax(logits)) == exp(max(logits) - LSE).
        # Avoids materialising the full (B, C, N) softmax tensor.
        m = logits.max(dim=-1).values  # (B,C)
        lse = torch.logsumexp(logits, dim=-1)  # (B,C)
        return 1.0 - torch.exp(m - lse)  # (B,C)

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
        persistence: torch.Tensor | None = None,
        slot_surprise: torch.Tensor | None = None,
        slot_mask: torch.Tensor | None = None,
        attn_extra: torch.Tensor | None = None,
        attn_extra_scale: float = 0.0,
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
        if attn_extra is not None and attn_extra_scale > 0.0:
            # recall-driven reconsolidation: extra read attention (e.g. from
            # the think loop) also modifies the recalled slots on write-back
            W = W + attn_extra_scale * attn_extra
        w_slot = W.sum(dim=1)  # (B,N)   -- per-slot mass summed over chunk
        reinforce = (1.0 - surprise).clamp(0.0, 1.0)  # (B,C) match confidence
        dM = torch.einsum("bcn,bcg,bc->bng", W, m_eff, reinforce)  # (B,N,G)
        dK = torch.einsum("bcn,bcd,bc->bnd", W, k_in, reinforce)  # (B,N,d_k)

        M_upd = (M_dec + self.eta * dM).clamp(0.0, 1.0)  # (B,N,G)
        K_upd = _rms_norm(K + self.eta * dK)  # (B,N,d_k) RMS-normed

        # A hit slot has its age reset to zero.
        hit = w_slot > self.eps_hit  # (B,N)
        age_next = torch.where(hit, torch.zeros_like(age_next), age_next)

        # ---- 3. Novelty insertion (surprise-gated top-k, LRU overwrite) ---- #
        keys = K_upd
        masks = M_upd
        ages = age_next
        timestamps = state.timestamps

        track = persistence is not None
        if track:
            written = torch.zeros_like(ages, dtype=torch.bool)
            write_surp = torch.zeros_like(ages)
            write_mask_val = torch.zeros_like(masks)
            if slot_surprise is None:
                slot_surprise = torch.zeros_like(persistence)
            if slot_mask is None:
                slot_mask = torch.zeros_like(masks)
        else:
            written = None
            write_surp = None
            write_mask_val = None

        if C > 0:
            # Candidate tokens per batch: the most surprising within the chunk,
            # filtered by a surprise threshold.  High surprise => the memory
            # failed to explain this token (genuinely novel -> worth storing).
            # With top_k/threshold we keep several *real* events instead of only
            # the single argmax, and drop boring chunks (nothing above threshold)
            # so low-value content never pollutes the bank.
            b_idx = torch.arange(k_in.shape[0], device=k_in.device)
            if self.write_topk > 1 or self.write_threshold > 0.0:
                # gather the top-k surprising token positions per batch
                kk = min(self.write_topk, surprise.shape[1])
                top_vals, top_idx = torch.topk(surprise, kk, dim=1)  # (B, kk)
                cand_idx = top_idx  # (B, kk) candidate positions
                keep_mask = top_vals > self.write_threshold  # (B, kk)
            else:
                cand_idx = surprise.argmax(dim=1, keepdim=True)  # (B, 1)
                if self.write_threshold > 0.0:
                    keep_mask = surprise.gather(1, cand_idx) > self.write_threshold
                else:
                    keep_mask = torch.ones_like(cand_idx, dtype=torch.bool)

            n_cand = cand_idx.shape[1]
            cand_surp = surprise.gather(1, cand_idx)  # (B, n_cand)
            # multi-slot eviction: the n_cand oldest slots per batch.
            # When tracking long-term persistence and temporal timestamps are
            # available, evict by true write time (LRU by last write) so that
            # surviving slots keep accumulating persistence instead of being
            # tie-evicted merely because hit-resets zeroed their ages.
            if track and timestamps is not None:
                oldest_full = torch.topk(
                    -timestamps, n_cand, dim=1, largest=True
                ).indices
            else:
                oldest_full = torch.topk(ages, n_cand, dim=1, largest=True).indices  # (B, n_cand)

            keys = keys.clone()
            masks = masks.clone()
            ages = ages.clone()
            if timestamps is not None:
                timestamps = timestamps.clone()

            t_now = self.step_counter.float() + 1.0  # current chunk index
            # Vectorized novelty insertion: no per-candidate device->host sync
            # (``bool(sel.any())``).  The scattered value is guarded so a slot a
            # candidate does *not* select keeps its original content; the
            # all-False case is therefore handled implicitly by ``torch.where``.
            #
            # The candidate positions (``cand_idx``) and eviction slots
            # (``oldest_full``) are both (B, n_cand).  For n_cand == 1 (the
            # default write_topk==1, and the single-candidate write_threshold>0
            # path) a single ``index_put`` per tensor handles the whole batch.
            # For n_cand > 1 we still scatter each candidate, but *without* the
            # sync: ``keep_mask`` already encodes which batches participate, so
            # candidates with all-False selectors are no-ops.
            if n_cand == 1:
                sel = keep_mask[:, 0]  # (B,) whether to write this candidate
                pos = cand_idx[:, 0]  # (B,) token position within chunk
                k_star = _rms_norm(k_in[b_idx, pos])  # (B,d_k)
                m_star = m_eff[b_idx, pos]            # (B,G)
                evict = oldest_full[:, 0]             # (B,) slot to overwrite
                # keep original slot content where sel is False
                k_star = torch.where(sel.unsqueeze(-1), k_star, keys[b_idx, evict])
                m_star = torch.where(sel.unsqueeze(-1), m_star, masks[b_idx, evict])
                keys = keys.index_put((b_idx, evict), k_star.to(keys.dtype))
                masks = masks.index_put((b_idx, evict), m_star.to(masks.dtype))
                ages = ages.index_put(
                    (b_idx, evict),
                    torch.where(sel, torch.zeros_like(ages[b_idx, evict]),
                                ages[b_idx, evict]),
                )
                if track:
                    written = written.index_put(
                        (b_idx, evict), sel | written[b_idx, evict]
                    )
                    write_surp = write_surp.index_put(
                        (b_idx, evict),
                        torch.where(sel, cand_surp[:, 0],
                                    write_surp[b_idx, evict]),
                    )
                    write_mask_val = write_mask_val.index_put(
                        (b_idx, evict),
                        torch.where(sel.unsqueeze(-1), m_star,
                                    write_mask_val[b_idx, evict]),
                    )
                if timestamps is not None:
                    t_star = torch.where(sel, t_now, timestamps[b_idx, evict])
                    timestamps = timestamps.index_put(
                        (b_idx, evict), t_star.to(timestamps.dtype)
                    )
            else:
                for j in range(n_cand):
                    sel = keep_mask[:, j]  # (B,) whether to write this candidate
                    pos = cand_idx[:, j]  # (B,) token position within chunk
                    k_star = _rms_norm(k_in[b_idx, pos])  # (B,d_k)
                    m_star = m_eff[b_idx, pos]            # (B,G)
                    evict = oldest_full[:, j]             # (B,) slot to overwrite
                    # keep original slot content where sel is False
                    k_star = torch.where(sel.unsqueeze(-1), k_star, keys[b_idx, evict])
                    m_star = torch.where(sel.unsqueeze(-1), m_star, masks[b_idx, evict])
                    keys = keys.index_put((b_idx, evict), k_star.to(keys.dtype))
                    masks = masks.index_put((b_idx, evict), m_star.to(masks.dtype))
                    ages = ages.index_put(
                        (b_idx, evict),
                        torch.where(sel, torch.zeros_like(ages[b_idx, evict]),
                                    ages[b_idx, evict]),
                    )
                    if track:
                        written = written.index_put(
                            (b_idx, evict), sel | written[b_idx, evict]
                        )
                        write_surp = write_surp.index_put(
                            (b_idx, evict),
                            torch.where(sel, cand_surp[:, j],
                                        write_surp[b_idx, evict]),
                        )
                        write_mask_val = write_mask_val.index_put(
                            (b_idx, evict),
                            torch.where(sel.unsqueeze(-1), m_star,
                                        write_mask_val[b_idx, evict]),
                        )
                    if timestamps is not None:
                        t_star = torch.where(sel, t_now, timestamps[b_idx, evict])
                        timestamps = timestamps.index_put(
                            (b_idx, evict), t_star.to(timestamps.dtype)
                        )

        # advance the global chunk counter (for temporal grounding)
        self.step_counter += 1

        new_state = MemoryState(
            keys=keys, masks=masks, ages=ages, timestamps=timestamps
        )
        if not track:
            return new_state
        old_active = persistence > 0
        new_persist = torch.where(
            written,
            torch.ones_like(persistence),
            torch.where(old_active, persistence + 1.0,
                        torch.zeros_like(persistence)),
        )
        new_slot_surp = torch.where(
            written,
            write_surp.to(persistence.dtype),
            torch.where(old_active, slot_surprise.to(persistence.dtype),
                        torch.zeros_like(persistence)),
        )
        new_slot_mask = torch.where(
            written.unsqueeze(-1),
            write_mask_val,
            torch.where(old_active.unsqueeze(-1), slot_mask,
                        torch.zeros_like(masks)),
        )
        return new_state, new_persist, new_slot_surp, written, new_slot_mask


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
