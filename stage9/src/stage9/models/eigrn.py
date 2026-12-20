"""EIGRN: Episodic-Indexed Gated Recurrent Network (final integration).

This module wires the three previously-landed components into a complete
sequence model that replaces :math:`O(T^2)` self-attention with:

1. a **parallel-scanned gated recurrence** (``parallel_scan``, seen as the
   "chunkwise dual form"),

2. a **dynamic sub-circuit controller** producing sparse routing masks
   (``CircuitController``, straight-through hard ``m_eff`` masks), and

3. an **episodic activation-index memory** (``EpisodicMemoryBank``, a
   surprise-driven soft-addressed key--mask store).

The public surface is deliberately small and matches the benchmark contract
(``benchmarks/eval_suite.py``)::

    from stage9.models.eigrn import EIGRN, EIGRNConfig
    model = EIGRN(cfg)
    logits, aux          = model.forward_train(input_ids, targets)
    logits, states       = model.prefill(input_ids)
    logits, states       = model.step(token_id, states)
    sparsity             = model.get_sparsity()

Design notes
------------

* **One code path for every execution mode.**  A single chunked recurrence
  loops over ``S = ceil(T / C)`` chunks of size ``C``, carrying the hidden
  state ``h`` and the per-layer :class:`MemoryState` across chunk boundaries.
  ``forward_train`` / ``prefill`` use ``C = cfg.chunk_size`` (64); ``step``
  feeds a single token (``T == 1``) so ``S == 1`` naturally.  There is no
  special-cased sequential path: ``C == 1`` is just ``S == T`` chunks of one
  token, which is exactly why ``prefill`` on a ``chunk_size=1`` model is
  bit-identical to ``T`` calls to ``step``.

* **Memory is detached across chunk boundaries** (per ``MemoryState.detach``)
  so gradients never thread through an arbitrarily long write history.  The
  hidden recurrence ``h`` is *not* detached within a call (gradients must
  flow across chunks), but the snapshot we return in :class:`LayerState` *is*
  detached, keeping ``step`` decoding at ``O(1)`` autograd growth.

* **Auxiliary losses** are reduced to scalars (``numel() == 1``) so the
  benchmark can sum them into the total loss at weight ``0.01``:
      ``"sparse"``   = ``lambda_sparse * sum_layers (mean(P_soft) - rho)^2``
      ``"key_align"``= ``lambda_aux * sum_layers -mean(cos(Q, K_matched) * conf)``
  where ``conf = 1 - surprise`` gates the alignment reward by how confidently
  the memory matched the query (a tractable surrogate for the spec's
  "gradient of CE w.r.t. ``P_mem`` is negative" signal — see the inline
  comment in :meth:`_key_alignment`).

* **Sparsity** is tracked outside the recurrence itself via non-persistent
  buffers updated with detached running sums, so ``get_sparsity()`` returns
  the fraction of *active* (``== 1``) gate blocks observed across all layers
  and positions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

from stage9.layers.episodic_memory import (
    CircuitController,
    EpisodicMemoryBank,
    MemoryState,
)
from stage9.ops.associative_scan import parallel_scan
from stage9.ops.fused_scan import fused_scan
from stage9.ops.fused_memory import fused_logits, fused_read_update

__all__ = ["EIGRN", "EIGRNConfig", "LayerState"]

_EPS = 1e-6


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class EIGRNConfig:
    """Hyper-parameters for the EIGRN model.

    Defaults target a ~300M-parameter model trained on a ``16,384``-vocab
    byte-level BPE (GPT-2 style, ``stage6/bpe_fwe.json``)::

        d_model=1024, g_blocks=64, n_layers=19

    which lands at ``~301M`` params with tied embeddings (the default) /
    ``~317M`` untied.  The output head is tied to the input embedding by
    default, so the ``~301M`` count is the representative size.
    """

    vocab_size: int = 16384
    d_model: int = 1024
    g_blocks: int = 64
    n_slots: int = 128
    d_k: int = 64
    top_r: int = 4
    gamma: float = 0.95
    tau: float = 0.5
    n_layers: int = 19
    chunk_size: int = 256
    use_fused_scan: bool = True  # use the Triton fused_scan kernel for the recurrence
    use_fused_memory: bool = True  # use the fused read+surprise+update path for memory
    grad_checkpointing: bool = False  # recompute FFN activations to save VRAM
    use_memory: bool = True  # False -> ablate the episodic index (recurrence only)
    dense: bool = (
        False  # True -> routing mask forced to all-ones (no sparsity; M4 baseline only)
    )
    # ---- human-like episodic memory extensions (all additive, off by default) #
    # temporal_memory: per-slot timestamp + learned relative-time phi(dt) score so
    #   retrieval is "content-similar AND temporally-appropriate".
    # read_threshold: if set, reads co-activate ALL slots whose score exceeds this
    #   (adaptive count) instead of a fixed top_r -- parallel graded co-activation.
    # write_topk / write_threshold: surprise-gated top-k write (store several real
    #   novel events per chunk; drop boring chunks below the surprise gate).
    # coactivate: additive output = U_current + gain(conf)*U_memory (graded memory
    #   co-activation) instead of the single beta-blended hard route.
    temporal_memory: bool = False
    read_threshold: float | None = None
    # learnable_read_threshold: make the per-bank read threshold a learnable
    #   scalar parameter (initialised from read_threshold, default 0.5).  The
    #   hard threshold is kept in the forward pass with a smooth straight-
    #   through surrogate providing the threshold gradient.
    # threshold_ste_temp: temperature of the sigmoid/logsigmoid surrogate.
    learnable_read_threshold: bool = False
    threshold_ste_temp: float = 0.1
    write_topk: int = 1
    write_threshold: float = 0.0
    coactivate: bool = False
    # gain_bias: learnable per-block additive bias on the co-activation gain:
    #   gain = clamp((1 - surprise) + gain_bias, 0, 1).
    gain_bias: bool = False
    gain_bias_init: float = 0.5
    rho_target: float = 0.25
    lambda_sparse: float = 0.1
    lambda_aux: float = 0.05
    lambda_age: float = 1e-3
    eta: float = 0.3
    # Reserved / optional fields (not required by the benchmark contract).
    max_seq_len: int = 8192  # reserved for a (currently unused) position embedding
    ffn_mult: int = 4  # SwiGLU hidden dimension = ffn_mult * d_model
    tie_embeddings: bool = True  # share the output head with the input embedding

    def __post_init__(self) -> None:
        if self.d_model % self.g_blocks != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by g_blocks "
                f"({self.g_blocks}) so each gate block maps to an integral "
                f"number of channels."
            )
        if self.top_r > self.n_slots:
            raise ValueError("top_r cannot exceed n_slots.")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1.")


# --------------------------------------------------------------------------- #
# LayerState
# --------------------------------------------------------------------------- #
@dataclass
class LayerState:
    """Per-layer resume state.

    ``h`` is the carrying hidden state ``(B, D)`` (the last hidden of the
    recurrence); ``mem`` is the per-layer :class:`MemoryState`.  Both are
    kept detached by the model so decoding is constant-memory.
    """

    h: torch.Tensor  # (B, D)
    mem: MemoryState

    def detach(self) -> "LayerState":
        return LayerState(h=self.h.detach(), mem=self.mem.detach())

    def to(self, device: torch.device | str) -> "LayerState":
        return LayerState(h=self.h.to(device), mem=self.mem.to(device))


# --------------------------------------------------------------------------- #
# Normalisation & helpers
# --------------------------------------------------------------------------- #
def _rms_norm(x: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    """Root-mean-square normalise (unit RMS) — matches ``EpisodicMemoryBank``.

    Normalising to unit *RMS* keeps key magnitudes at ``sqrt(d_k)`` so a
    perfect ``q @ K^T / sqrt(d_k)`` match lands at ``sqrt(d_k)`` logits.
    """
    return x / (x.pow(2).mean(-1, keepdim=True).add(eps)).sqrt()


class RMSNorm(nn.Module):
    """RMS normalisation with optional affine scale (Llama-style Pre-Norm)."""

    def __init__(self, dim: int, eps: float = _EPS, affine: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        if affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = _rms_norm(x, self.eps)
        if self.weight is not None:
            y = y * self.weight
        return y


def _cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Row-wise cosine similarity ``(..., d) x (..., d) -> (...)``."""
    a = F.normalize(a, dim=-1, eps=_EPS)
    b = F.normalize(b, dim=-1, eps=_EPS)
    return (a * b).sum(dim=-1)


# --------------------------------------------------------------------------- #
# EIGRN block
# --------------------------------------------------------------------------- #
@dataclass
class _BlockStats:
    """Tensors collected by an :class:`EIGRNBlock` for aux losses / sparsity.

    All are concatenated over the full sequence ``T`` (chunks concatenated).
    ``p_soft`` / ``cos`` / ``conf`` participate in autograd so the aux losses
    back-propagate; ``m_eff`` carries the hard binary mask for sparsity.
    """

    p_soft: torch.Tensor  # (B, T, G) soft blended gate probability
    m_eff: torch.Tensor  # (B, T, G) hard binary mask (STE forward value)
    cos: torch.Tensor  # (B, T)    cosine(Q, matched key)
    conf: torch.Tensor  # (B, T)    1 - surprise  (match confidence)


class EIGRNBlock(nn.Module):
    r"""One EIGRN layer: Pre-RMSNorm -> gated recurrence -> FFN (with residuals).

    Parameters are shared identically across every execution mode (train /
    prefill / step).  The recurrence is chunked over ``chunk_size = C``; each
    chunk performs one episodic read, one gate fusion, one ``parallel_scan``
    (carrying ``h``), and one memory write, in that order.
    """

    def __init__(self, cfg: EIGRNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D, G, d_k = cfg.d_model, cfg.g_blocks, cfg.d_k
        self.chunk_size = cfg.chunk_size
        self.use_fused_scan = cfg.use_fused_scan
        self.grad_checkpointing = cfg.grad_checkpointing
        self.use_memory = cfg.use_memory
        self.dense = cfg.dense
        self.d_model = D
        self.d_k = d_k
        self.coactivate = getattr(cfg, "coactivate", False)
        # Fused memory read+surprise+update path.  Enabled only when none of the
        # special memory extensions are active (see the feature-flag check at the
        # top of ``forward``); otherwise we fall back to the reference path.
        self.use_fused_memory = getattr(cfg, "use_fused_memory", True)
        # Optional learnable additive bias for the co-activation memory gain.
        self.gain_bias_enabled = getattr(cfg, "gain_bias", False)
        if self.gain_bias_enabled:
            init = float(getattr(cfg, "gain_bias_init", 0.5))
            self.gain_bias = nn.Parameter(torch.tensor(init, dtype=torch.float32))
        else:
            self.register_parameter("gain_bias", None)
        # Projections (parallelized over T by the caller).
        self.W_u = nn.Linear(D, D, bias=False)  # candidate
        self.W_a = nn.Linear(D, D, bias=False)  # forget gate logits
        self.W_q = nn.Linear(D, d_k, bias=False)  # -> d_k query
        self.W_k = nn.Linear(D, d_k, bias=False)  # -> d_k key (K_in)
        self.W_c = nn.Linear(D, G, bias=True)  # -> P_tok
        self.W_beta = nn.Linear(D, G, bias=True)  # -> beta (fusion weight)

        self.norm1 = RMSNorm(D)
        self.norm2 = RMSNorm(D)

        # SwiGLU FFN.
        ffn_dim = cfg.ffn_mult * D
        self.w_gate = nn.Linear(D, ffn_dim, bias=False)
        self.w_up = nn.Linear(D, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, D, bias=False)

        # Episodic memory + routing controller.
        self.memory = EpisodicMemoryBank(
            n_slots=cfg.n_slots,
            d_k=d_k,
            g_blocks=G,
            top_r=cfg.top_r,
            gamma=cfg.gamma,
            eta=cfg.eta,
            lambda_age=cfg.lambda_age,
            temporal=getattr(cfg, "temporal_memory", False),
            read_threshold=getattr(cfg, "read_threshold", None),
            learnable_read_threshold=getattr(cfg, "learnable_read_threshold", False),
            threshold_ste_temp=getattr(cfg, "threshold_ste_temp", 0.1),
            write_topk=getattr(cfg, "write_topk", 1),
            write_threshold=getattr(cfg, "write_threshold", 0.0),
            chunk_size=cfg.chunk_size,
        )
        self.controller = CircuitController(d_model=D, g_blocks=G, tau=cfg.tau)

        # ---- routing-gate initialisation ------------------------------- #
        # At cold start the memory bank is empty, so ``P_mem = 0`` and the
        # blended probability ``P_s = beta * P_tok``.  If every block starts
        # below the binarisation threshold ``tau`` the hard mask never opens,
        # the bank never accumulates a non-trivial mask, and the whole routing
        # path sits in an unrecoverable dead-zone (no gradient can open a gate
        # that is permanently ``0``).
        #
        # We therefore initialise the token probability to a broad spread
        # centred at ``0.5`` (standard Linear init already does this) and bias
        # ``beta`` *toward the token side* (``beta ~ 0.95``) so that a healthy
        # ~30% of blocks start above ``tau == 0.5``.  Training then learns to
        # lower ``beta`` where recalled memory should co-activate the circuit.
        with torch.no_grad():
            self.W_c.bias.zero_()
            nn.init.normal_(self.W_c.weight, std=0.02)
            nn.init.normal_(self.W_beta.weight, std=0.02)
            self.W_beta.bias.fill_(3.0)  # sigmoid(proj + 3.0) ~ 0.95

    # -- FFN -------------------------------------------------------------- #
    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    # -- whole-sequence forward ------------------------------------------ #
    def forward(
        self,
        x: torch.Tensor,
        h0: torch.Tensor,
        mem0: MemoryState,
    ) -> Tuple[torch.Tensor, torch.Tensor, MemoryState, _BlockStats]:
        """Process one layer over the full sequence ``x`` of shape ``(B,T,D)``.

        Returns ``(y, h_last, mem_last, stats)`` where ``y`` is ``(B,T,D)``
        and the others capture the resume state and observable quantities.
        """
        B, T, D = x.shape
        C = self.chunk_size
        S = (T + C - 1) // C

        z = self.norm1(x)

        # Projections over the whole sequence (O(T) parallel).
        U = self.W_u(z)  # (B,T,D)
        A = torch.sigmoid(self.W_a(z))  # (B,T,D) forget gate in (0,1)
        Q = _rms_norm(self.W_q(z))  # (B,T,d_k)
        K_in = _rms_norm(self.W_k(z))  # (B,T,d_k)
        P_tok = torch.sigmoid(self.W_c(z))  # (B,T,G)
        beta = torch.sigmoid(self.W_beta(z))  # (B,T,G)

        h = h0
        mem: MemoryState = mem0

        # Feature flag: the fused read+surprise+update path is only used when
        # none of the special memory extensions are active.  temporal / read_threshold
        # / write_topk>1 / write_threshold>0 / coactivate all change the read or
        # write semantics in ways ``fused_read_update`` does not implement, so they
        # fall back to the reference pure-PyTorch path (exact-equivalence guaranteed).
        can_fuse = (
            self.use_fused_memory
            and self.use_memory
            and not self.memory.temporal
            and self.memory.read_threshold is None
            and self.memory.write_topk == 1
            and self.memory.write_threshold == 0.0
            and not self.coactivate
        )

        H_parts: List[torch.Tensor] = []
        p_soft_parts: List[torch.Tensor] = []
        m_eff_parts: List[torch.Tensor] = []
        cos_parts: List[torch.Tensor] = []
        conf_parts: List[torch.Tensor] = []

        for s in range(S):
            c0 = s * C
            c1 = min(c0 + C, T)

            x_s = z[:, c0:c1]  # (B,Cs,D) controller features
            U_s = U[:, c0:c1]
            A_s = A[:, c0:c1]
            Q_s = Q[:, c0:c1]
            K_s = K_in[:, c0:c1]
            Pt_s = P_tok[:, c0:c1]
            beta_s = beta[:, c0:c1]

            # ---- episodic read ----------------------------------------- #
            if self.use_memory:
                if can_fuse:
                    # Fused read logits via the Triton q@K^T kernel (single
                    # launch, no materialised sim/age-penalty intermediate).
                    logits_s = fused_logits(
                        Q_s,
                        mem.keys,
                        mem.ages,
                        d_k=self.d_k,
                        lambda_age=self.memory.lambda_age,
                    )  # (B,Cs,N)
                    W_s = self.memory.top_r_weights(logits_s)  # (B,Cs,N)
                    P_mem_s = torch.einsum("bcn,bng->bcg", W_s, mem.masks)  # (B,Cs,G)
                    surprise_s = self.memory.surprise(logits_s)  # (B,Cs)
                    keys_read = mem.keys  # (B,N,d_k) pre-update
                else:
                    logits_s = self.memory._read_raw(Q_s, mem)  # (B,Cs,N)
                    W_s, P_mem_s = self.memory.read_chunk(Q_s, mem)  # (B,Cs,N)/(B,Cs,G)
                    surprise_s = self.memory.surprise(logits_s)  # (B,Cs)
                    keys_read = mem.keys  # (B,N,d_k) pre-update
            else:
                # M3/M4 ablation: no episodic index.  P_mem is identically zero
                # (empty memory), so the gate reduces to token-driven routing.
                logits_s = None
                W_s = None
                P_mem_s = torch.zeros_like(Pt_s)  # (B,Cs,G)
                surprise_s = torch.ones(
                    Pt_s.shape[0], Pt_s.shape[1], device=Pt_s.device
                )
                keys_read = None

            # ---- gate fusion & STE routing ----------------------------- #
            # Soft blended probability (spec §3.2): beta weights token vs memory.
            P_s = beta_s * Pt_s + (1.0 - beta_s) * P_mem_s  # (B,Cs,G)
            if self.dense:
                # M4 "dense" baseline: routing mask forced to all-ones (no
                # sparsity).  Keeps params for parameter-matching; disables the
                # gate's sparsity effect.
                m_tilde_s = torch.ones_like(U_s)
                m_eff_s = torch.ones_like(P_s)
            else:
                m_eff_s, m_tilde_s = self.controller(
                    P_s
                )  # hard mask 1[P_s>tau] + D-mask

            # ---- masked recurrence (chunkwise dual form) --------------- #
            if self.coactivate and self.use_memory:
                # Human-like graded co-activation:
                #   output = U_current + gain(conf) * U_memory
                # where U_current is the CURRENT token's own routing and
                # U_memory is the memory-retrieved routing, fired additively at
                # an amplitude proportional to retrieval confidence
                # (1 - surprise).  Replaces the single beta-blended hard route
                # with graded parallel co-activation of both paths.
                _, m_tok_exp = self.controller(Pt_s)     # token-only mask (B,Cs,D)
                _, m_mem_exp = self.controller(P_mem_s)  # memory-only mask (B,Cs,D)
                conf_s_here = 1.0 - surprise_s
                if self.gain_bias is not None:
                    conf_s_here = conf_s_here + self.gain_bias
                conf_s_here = conf_s_here.clamp(0.0, 1.0)  # (B,Cs)
                gain = conf_s_here.unsqueeze(-1)          # (B,Cs,1)
                U_current = U_s * m_tok_exp               # current path
                U_memory = U_s * m_mem_exp                # remembered path
                U_tilde_s = U_current + gain * U_memory   # additive co-activation
            else:
                U_tilde_s = U_s * m_tilde_s  # (B,Cs,D)
            b_s = (1.0 - A_s) * U_tilde_s  # (B,Cs,D)
            scan_fn = fused_scan if self.use_fused_scan else parallel_scan
            H_s = scan_fn(A_s, b_s, h)  # (B,Cs,D)
            h = H_s[:, -1]  # (B,D) carry

            # ---- key alignment (pre-update matched key) ---------------- #
            if self.use_memory:
                K_matched = torch.einsum("bcn,bnd->bcd", W_s, keys_read)  # (B,Cs,d_k)
                cos_s = _cosine(Q_s, K_matched)  # (B,Cs)
                conf_s = 1.0 - surprise_s  # (B,Cs)
            else:
                cos_s = torch.zeros(Pt_s.shape[0], Pt_s.shape[1], device=Pt_s.device)
                conf_s = torch.zeros_like(cos_s)

            # ---- episodic write (detach carried state) ----------------- #
            # Store the *soft blended* routing probability ``P_s`` rather than
            # the hard ``m_eff_s``.  At cold start the hard mask is all-zero
            # (``P_s`` has not yet risen above ``tau``); storing ``m_eff_s``
            # would therefore write empty masks forever and the banker could
            # never bootstrap a non-trivial ``P_mem``.  ``P_s`` carries the
            # token-driven circuit probability from the very first token, so
            # the bank accumulates a meaningful, retrievable routing signature
            # immediately (spec §3.4 "novelty insertion ... (k_{t*}, m_{t*})").
            #
            # Under ``coactivate`` we instead write ``P_tok`` (the token's own
            # bottom-up route) rather than the blended ``P_s`` or the memory's
            # own output.  Rationale: the bank must be a *pure* content->circuit
            # index.  Writing the blend (or P_mem) would feed the memory's prior
            # output back into itself, so each new slot carries a trace of every
            # earlier slot; the averaged routing patterns then drift toward a
            # uniform "gray" (representational collapse).  ``P_tok`` depends only
            # on the current input, so it is a time-invariant, collapse-free
            # signature.
            if self.use_memory:
                write_mask = Pt_s if self.coactivate else P_s
                if can_fuse:
                    # Fused read+update.  ``fused_read_update`` re-derives the
                    # read internally (the bank state ``mem`` is unchanged since
                    # the read above, so its W/P_mem/surprise are identical to the
                    # ones just computed) and returns the detached next state.
                    # Pass the *soft* routing ``write_mask`` (= P_s here), NOT the
                    # hard STE mask ``m_eff_s``, matching ``update_chunk`` exactly.
                    _kw, _pm, _surp, new_state = fused_read_update(
                        Q_s,
                        K_s,
                        write_mask,
                        (mem.keys, mem.masks, mem.ages),
                        n_slots=self.memory.n_slots,
                        d_k=self.d_k,
                        g_blocks=self.cfg.g_blocks,
                        top_r=self.memory.top_r,
                        gamma=self.memory.gamma,
                        eta=self.memory.eta,
                        lambda_age=self.memory.lambda_age,
                        eps_hit=self.memory.eps_hit,
                    )
                    mem = MemoryState(
                        keys=new_state[0],
                        masks=new_state[1],
                        ages=new_state[2],
                        timestamps=None,
                    )  # already detached inside fused_read_update
                    # Preserve the reference's global chunk-counter advance (used
                    # only for temporal grounding; a no-op here but kept consistent).
                    self.memory.step_counter += 1
                else:
                    mem = self.memory.update_chunk(K_s, write_mask, W_s, surprise_s, mem)
                    mem = mem.detach()

            H_parts.append(H_s)
            p_soft_parts.append(P_s)
            m_eff_parts.append(m_eff_s)
            cos_parts.append(cos_s)
            conf_parts.append(conf_s)

        y = torch.cat(H_parts, dim=1)  # (B,T,D)
        stats = _BlockStats(
            p_soft=torch.cat(p_soft_parts, dim=1),
            m_eff=torch.cat(m_eff_parts, dim=1),
            cos=torch.cat(cos_parts, dim=1),
            conf=torch.cat(conf_parts, dim=1),
        )

        # Residual + FFN.
        y = x + y
        if self.grad_checkpointing and self.training:
            # Recompute the FFN's activations during backward instead of storing
            # them, freeing the ~3x (1024->4096->1024) intermediate activations.
            y = y + _checkpoint(self._ffn, self.norm2(y), use_reentrant=False)
        else:
            y = y + self._ffn(self.norm2(y))
        return y, h, mem, stats


# --------------------------------------------------------------------------- #
# EIGRN model
# --------------------------------------------------------------------------- #
class EIGRN(nn.Module):
    """The complete EIGRN language model.

    ``embed -> [EIGRNBlock] * n_layers -> RMSNorm -> head``.  Exposes the
    three execution modes required by the benchmark plus ``get_sparsity``.
    """

    def __init__(self, cfg: EIGRNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # The tied head projects the hidden state against this matrix, so its
        # scale directly determines the output logit magnitude.  Default
        # nn.Embedding init is N(0, 1) (matrix norm ~ sqrt(V*D) ~ 4096), which
        # makes the untrained logits explode to logsumexp ~ 680 (CE ~ 680) and
        # destabilises training.  Stage 7 used std = D**-0.5; we match that.
        nn.init.normal_(self.embed.weight, std=cfg.d_model**-0.5)
        self.blocks = nn.ModuleList([EIGRNBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        # Tied output head (stage7-style): decode the final hidden vector by
        # projecting it against the *input* embedding matrix, so the output
        # layer shares weights with the embedding (``F.linear(norm(h), embed.W)``).
        self.tie_embeddings = cfg.tie_embeddings
        if self.tie_embeddings:
            self.head = None
        else:
            self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Sparsity accounting (updated with detached running sums).
        self.register_buffer("_sparsity_sum", torch.zeros(()), persistent=False)
        self.register_buffer("_sparsity_count", torch.zeros(()), persistent=False)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load a state dict while staying compatible with pre-bias checkpoints.

        Checkpoints trained before the learnable read-threshold / gain-bias
        additions omit ``blocks.*.memory.read_threshold_param`` and
        ``blocks.*.gain_bias``.  Missing keys from that small whitelist are
        tolerated (the freshly initialised defaults, 0.5 for both, are kept);
        any other missing/unexpected key still errors under ``strict=True``.
        """
        if not strict:
            return super().load_state_dict(state_dict, strict=False, assign=assign)
        result = super().load_state_dict(state_dict, strict=False, assign=assign)
        allowed_missing = tuple(
            (".memory.read_threshold_param", ".gain_bias")
        )
        bad_missing = [
            k for k in result.missing_keys
            if not k.endswith(allowed_missing)
        ]
        if bad_missing or result.unexpected_keys:
            msg = []
            if bad_missing:
                msg.append(f"Missing key(s) in state_dict: {bad_missing}.")
            if result.unexpected_keys:
                msg.append(f"Unexpected key(s) in state_dict: {result.unexpected_keys}.")
            raise RuntimeError("Error(s) in loading state_dict for EIGRN: " + " ".join(msg))
        # Old (pre-flag) checkpoints had no gain bias: the old coactivation
        # gain is just (1 - surprise), i.e. bias == 0.  Missing gain_bias
        # params must be set to 0 (not the fresh-training init 0.5) so old
        # checkpoints reproduce their original behaviour exactly.
        with torch.no_grad():
            for k in result.missing_keys:
                if k.endswith(".gain_bias"):
                    self.get_parameter(k).zero_()
        return result

    # -- state helpers ---------------------------------------------------- #
    def init_states(self, batch_size: int, device: torch.device) -> List[LayerState]:
        """Fresh per-layer resume state (zero hidden + fresh memory)."""
        return [
            LayerState(
                h=torch.zeros(batch_size, self.d_model, device=device),
                mem=block.memory.init_state(batch_size, device),
            )
            for block in self.blocks
        ]

    # -- core ------------------------------------------------------------- #
    def _core_forward(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[LayerState]],
        logit_slice: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[LayerState], Dict[str, torch.Tensor], torch.Tensor]:
        """Run embed -> blocks -> head and collect aux losses + sparsity.

        Returns ``(logits, states_out, aux, active_frac)``.  ``states`` may be
        ``None`` (fresh init) or a prior :class:`LayerState` list (for
        ``step``).  The returned states are detached snapshots.

        ``logit_slice`` (eval-only memory optimisation): if given, only the last
        ``logit_slice`` positions are projected to vocab logits, so the huge
        ``(B, T, V)`` tensor is never materialised for very long contexts.
        """
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(1)  # (B,) -> (B,1)

        B, T = input_ids.shape
        device = input_ids.device
        if states is None:
            states = self.init_states(B, device)
        assert len(states) == len(self.blocks), "state/block count mismatch"

        x = self.embed(input_ids)  # (B,T,D)

        states_out: List[LayerState] = []
        sparse = self._zero(device)
        key_align = self._zero(device)
        active_sum = self._zero(device)
        active_count = self._zero(device)

        for i, block in enumerate(self.blocks):
            x, h_last, mem_last, stats = block(x, states[i].h, states[i].mem)

            # Detached resume snapshot.
            mem_last = mem_last.detach()
            states_out.append(LayerState(h=h_last.detach(), mem=mem_last))

            # Aux losses.
            p = stats.p_soft  # (B,T,G)
            sparse = sparse + (p.mean() - self.cfg.rho_target) ** 2
            key_align = key_align - (stats.cos * stats.conf).mean()

            # Sparsity: fraction of active (==1) blocks.
            active_sum = active_sum + stats.m_eff.sum()
            active_count = active_count + torch.tensor(
                stats.m_eff.numel(), device=device, dtype=torch.float32
            )

        x = self.norm(x)  # (B,T,D)
        if logit_slice is not None and logit_slice < T:
            x = x[:, -logit_slice:]
        if self.tie_embeddings:
            # Tied decode: project the hidden vector against the embedding
            # matrix (``x @ embed.W^T``), matching stage7's ``F.linear(norm(h), embed.weight)``.
            logits = F.linear(x, self.embed.weight)  # (B,T,V)
        else:
            logits = self.head(x)  # (B,T,V)

        sparse = self.cfg.lambda_sparse * sparse
        key_align = self.cfg.lambda_aux * key_align
        aux = {"sparse": sparse, "key_align": key_align}

        active_frac = active_sum / active_count.clamp_min(1.0)
        return logits, states_out, aux, active_frac

    @staticmethod
    def _zero(device: torch.device) -> torch.Tensor:
        return torch.zeros((), device=device, dtype=torch.float32)

    # -- public interface ------------------------------------------------- #
    def forward_train(
        self, input_ids: torch.Tensor, targets: torch.Tensor,
        logit_slice: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Chunk-parallel training forward (``C = chunk_size``)."""
        logits, _, aux, active_frac = self._core_forward(input_ids, None,
                                                         logit_slice=logit_slice)
        self._record_sparsity(active_frac)
        return logits, aux

    def prefill(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, List[LayerState]]:
        """Process a prompt and return logits + resume states."""
        logits, states, _, active_frac = self._core_forward(input_ids, None)
        self._record_sparsity(active_frac)
        return logits, states

    def step(
        self,
        token_id: torch.Tensor,
        states: List[LayerState],
    ) -> Tuple[torch.Tensor, List[LayerState]]:
        """Decode a single token (``C = 1``) and advance the resume states."""
        logits, states, _, active_frac = self._core_forward(token_id, states)
        self._record_sparsity(active_frac)
        return logits, states

    def _record_sparsity(self, active_frac: torch.Tensor) -> None:
        """Accumulate a detached running average of the active-block fraction."""
        with torch.no_grad():
            self._sparsity_sum = self._sparsity_sum + active_frac.detach()
            self._sparsity_count = self._sparsity_count + 1.0

    def get_sparsity(self) -> float:
        """Fraction of *active* (``==1``) gate blocks observed, in ``[0, 1]``."""
        if self._sparsity_count.item() == 0:
            return 0.0
        return float((self._sparsity_sum / self._sparsity_count).item())
