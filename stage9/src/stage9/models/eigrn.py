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
from stage9.layers.long_term_memory import LongTermMemoryBank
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
    # grad_checkpoint_full: recompute the whole EIGRNBlock forward in backward
    # (much larger activation memory saving; slower compute).  Used for the
    # scaled 300M m9 model on 16GB GPUs.
    grad_checkpoint_full: bool = False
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
    # ---- goal stack (deep slow goal/prediction stream, parallel to the main
    # stack of EIGRN blocks) ------------------------------------------------- #
    # goal_stack: add a deep goal network: one goal layer per EIGRN layer,
    #   chained in depth (goal layer l output -> input of goal layer l+1) with a
    #   per-layer GRU state carried across chunks (slow, previous-context
    #   driven).  Shallow per-layer adapters project the goal vector into biases
    #   for the main layer's memory query Q and recurrent forget gate A.
    # goal_dim: width of the goal stream.
    # goal_aux_weight: weight of the predictive auxiliary loss (goal predicts
    #   the next chunk's mean final hidden state, stop-gradient target).
    goal_stack: bool = False
    goal_dim: int = 256
    goal_aux_weight: float = 0.0
    # goal_mode: "chunk" = one GRU update per chunk (slow, chunk-driven);
    #   "token" = per-token lazy walker: an affine recurrence over EVERY token
    #   g_t = (1 - r_t) * g_{t-1} + r_t * u_t with a small bounded update rate
    #   r_t <= goal_max_rate (parallelised with the exact associative scan).
    #   The walker integrates all tokens from the beginning of the stream,
    #   so every layer's goal state / adapter is fully token-dynamic while
    #   still moving lazily (long timescale) across the sequence.
    goal_mode: str = "chunk"
    goal_max_rate: float = 0.1
    # goal_adapter_init_std: >0 -> initialise adapters with small random
    #   weights (instead of exact zero) so the goal stream receives gradients
    #   from step 0; pair with goal_scale_init < 1 to keep the initial
    #   perturbation small.
    # goal_scale_init: initial value of the per-layer q_scale / a_scale.
    # goal_input_mlp: use a 2-layer GELU MLP (D->G->G) instead of a single
    #   linear projection for the walker input.
    goal_adapter_init_std: float = 0.0
    goal_scale_init: float = 1.0
    goal_input_mlp: bool = False
    # goal_adapter_token_dim: >0 -> the adapter also receives a direct linear
    #   projection of the current main-stream token/chunk activation x, so even
    #   layer 0's goal bias is token-dynamic (concat [g_out, W_x x] -> adapter).
    goal_adapter_token_dim: int = 0
    # goal_inject: in token mode, "token" injects the adapter bias per token;
    #   "chunk" pools the walker state over each chunk before the adapter and
    #   injects one bias per chunk (diagnostic for per-token vs per-chunk bias).
    goal_inject: str = "token"
    # input_projection: prepend a goal-free "layer -1" input projection
    #   (pre-RMSNorm -> Linear(D, mult*D) -> GELU -> Linear(..., D) + residual)
    #   before the EIGRN blocks.  The goal stack never biases this layer; the
    #   first EIGRN block is then effectively the second layer and starts the
    #   goal-conditioned Q/A bias injection.
    input_projection: bool = False
    input_projection_mult: int = 2
    # ---- long-term memory consolidation + iterative think loop ------------- #
    # lterm: maintain a second, larger, slowly-decaying episodic bank per layer.
    #   Short-term slots that survive >= lterm_persist_chunks chunks accumulate
    #   a surprise-weighted priority (surprise * (T - persistence)) and are
    #   promoted to the long-term bank when they cross T.
    lterm: bool = False
    lterm_slots: int = 512
    lterm_decay: float = 0.99          # per-chunk mask decay of the LTM bank
    lterm_read_threshold: float = 0.5
    lterm_lambda_age: float = 0.0
    lterm_merge_threshold: float = 1.0
    lterm_persist_chunks: int = 4      # T: promotion threshold (chunks survived)
    lterm_promote_topk: int = 2        # max promotions per layer per chunk
    lterm_gain_init: float = 0.0       # logit init; sigmoid(0.0)=0.5
    # think_iters: causal per-token iterative loop between the goal state, the
    #   short-term bank and (if enabled) the long-term bank before applying the
    #   resulting Q/A biases to the block.  0 disables the loop.
    think_iters: int = 0
    think_dim: int = 128
    # ---- recall-driven reconsolidation ------------------------------------- #
    # Every recall modifies the recalled trace: hit slots in STM (already
    # reinforced by the main read) and LTM get updated toward the current
    # key/mask content, weighted by read attention & confidence; LTM hit ages
    # are reset.  Think-loop reads can also contribute (recon_think weight).
    recon: bool = False
    recon_eta_ltm: float = 0.05
    recon_think: float = 0.5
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
    recurrence); ``mem`` is the per-layer :class:`MemoryState`; ``g`` is the
    optional slow goal-stack state ``(B, goal_dim)`` (only when ``goal_stack``).
    All are kept detached by the model so decoding is constant-memory.
    """

    h: torch.Tensor  # (B, D)
    mem: MemoryState
    g: Optional[torch.Tensor] = None  # (B, goal_dim) when goal_stack
    mem_lt: Optional[MemoryState] = None  # long-term bank when lterm
    persist: Optional[torch.Tensor] = None  # (B, N_stm) STM persistence
    prio: Optional[torch.Tensor] = None     # (B, N_stm) LTM consolidation prio
    slot_surp: Optional[torch.Tensor] = None  # (B, N_stm) stored write surprise
    slot_mask: Optional[torch.Tensor] = None  # (B, N_stm, G) stored write mask

    def detach(self) -> "LayerState":
        return LayerState(
            h=self.h.detach(),
            mem=self.mem.detach(),
            g=self.g.detach() if self.g is not None else None,
            mem_lt=self.mem_lt.detach() if self.mem_lt is not None else None,
            persist=self.persist.detach() if self.persist is not None else None,
            prio=self.prio.detach() if self.prio is not None else None,
            slot_surp=self.slot_surp.detach() if self.slot_surp is not None else None,
            slot_mask=self.slot_mask.detach() if self.slot_mask is not None else None,
        )

    def to(self, device: torch.device | str) -> "LayerState":
        return LayerState(
            h=self.h.to(device),
            mem=self.mem.to(device),
            g=self.g.to(device) if self.g is not None else None,
            mem_lt=self.mem_lt.to(device) if self.mem_lt is not None else None,
            persist=self.persist.to(device) if self.persist is not None else None,
            prio=self.prio.to(device) if self.prio is not None else None,
            slot_surp=self.slot_surp.to(device) if self.slot_surp is not None else None,
            slot_mask=self.slot_mask.to(device) if self.slot_mask is not None else None,
        )


# --------------------------------------------------------------------------- #
# Normalisation & helpers
# --------------------------------------------------------------------------- #
def _rms_norm(x: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    """Root-mean-square normalise (unit RMS) — matches ``EpisodicMemoryBank``.

    Normalising to unit *RMS* keeps key magnitudes at ``sqrt(d_k)`` so a
    perfect ``q @ K^T / sqrt(d_k)`` match lands at ``sqrt(d_k)`` logits.
    """
    return x / (x.pow(2).mean(-1, keepdim=True).add(eps)).sqrt()


class InputProjection(nn.Module):
    """Goal-free input projection layer ("layer -1").

    A small pre-norm MLP applied to the token embeddings before the EIGRN
    blocks.  It has no goal bias injection (the slow goal stream never touches
    its output); its purpose is to provide a learned, nonlinear input feature
    space for the first block and its goal adapter.
    """

    def __init__(self, d_model: int, mult: int = 2, eps: float = _EPS):
        super().__init__()
        self.norm = RMSNorm(d_model, eps=eps)
        hid = d_model * mult
        self.fc1 = nn.Linear(d_model, hid)
        self.fc2 = nn.Linear(hid, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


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
    mem_lt: Optional[MemoryState] = None
    persist: Optional[torch.Tensor] = None
    prio: Optional[torch.Tensor] = None
    slot_surp: Optional[torch.Tensor] = None
    slot_mask: Optional[torch.Tensor] = None
    promoted_count: Optional[torch.Tensor] = None  # scalar (for diagnostics)


class GoalStack(nn.Module):
    """Deep, slow goal/prediction stream running parallel to the EIGRN blocks.

    One goal layer per EIGRN layer (depth = n_layers).  Each goal layer has:
      * an input projection: mean-pooled main activation at that layer (per
        chunk) -> goal_dim
      * a GRU cell: input = previous goal-layer output + projected summary,
        hidden = the layer's carried goal state (updated once per chunk, so the
        goal changes slowly and is driven by previous context)
      * a shallow adapter mapping the goal to additive biases for the main
        layer's memory query Q (d_k) and recurrent forget-gate logits (d_model).

    Adapter outputs are zero-initialised so at init the model equals the
    baseline exactly.  ``pred`` is a small predictive head for the auxiliary
    "predict the next chunk's hidden state" loss.
    """

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        d_k: int,
        goal_dim: int = 256,
        goal_mode: str = "chunk",
        max_rate: float = 0.1,
        adapter_init_std: float = 0.0,
        scale_init: float = 1.0,
        input_mlp: bool = False,
        token_dim: int = 0,
        inject: str = "token",
    ):
        super().__init__()
        self.n_layers = n_layers
        self.d_model = d_model
        self.d_k = d_k
        self.goal_dim = goal_dim
        self.goal_mode = goal_mode
        self.max_rate = float(max_rate)
        self.token_dim = int(token_dim)
        self.inject_chunk = inject == "chunk"
        if self.token_dim > 0:
            self.token_proj = nn.ModuleList(
                [nn.Linear(d_model, self.token_dim) for _ in range(n_layers)]
            )
        if input_mlp:
            self.in_proj = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(d_model, goal_dim),
                        nn.GELU(),
                        nn.Linear(goal_dim, goal_dim),
                    )
                    for _ in range(n_layers)
                ]
            )
        else:
            self.in_proj = nn.ModuleList(
                [nn.Linear(d_model, goal_dim) for _ in range(n_layers)]
            )
        if goal_mode == "chunk":
            self.cells = nn.ModuleList(
                [nn.GRUCell(goal_dim, goal_dim) for _ in range(n_layers)]
            )
        elif goal_mode == "token":
            # Lazy walker: per-token update rate r_t = max_rate * sigmoid(...)
            # with per-layer, per-channel learned rate logits initialised to
            # span a range of lifetimes (~15 to ~200 tokens at max_rate 0.1),
            # so some channels are very slow integrators and others faster.
            self.rate_proj = nn.ModuleList(
                [nn.Linear(d_model, goal_dim) for _ in range(n_layers)]
            )
            init_logits = torch.linspace(-3.0, 1.0, goal_dim)
            self.rate_bias = nn.Parameter(
                init_logits.unsqueeze(0).repeat(n_layers, 1).clone()
            )
        else:
            raise ValueError(f"unknown goal_mode {goal_mode!r}")
        self.adapter = nn.ModuleList(
            [nn.Linear(goal_dim + self.token_dim, d_k + d_model)
             for _ in range(n_layers)]
        )
        for lin in self.adapter:
            if adapter_init_std > 0.0:
                nn.init.normal_(lin.weight, std=adapter_init_std)
            else:
                nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.pred = nn.Sequential(
            nn.Linear(goal_dim, goal_dim),
            nn.GELU(),
            nn.Linear(goal_dim, d_model),
        )
        # initial goal vector for the first goal layer (broadcast over chunks;
        # in token mode it is the additive prior on layer 0's per-token input)
        self.g_init = nn.Parameter(torch.zeros(goal_dim))
        # learnable per-layer output scales for the two adapter biases.  The
        # adapter outputs are RMS-normalised (unit RMS) before scaling, so the
        # magnitude of the goal bias is bounded and cannot grow into a runaway
        # static bias that saturates the forget gate A.  Init 1.0 == the
        # natural scale of Q (rms_norm -> RMS 1) and of A_logits (~std 1).
        self.q_scale = nn.Parameter(torch.full((n_layers,), float(scale_init)))
        self.a_scale = nn.Parameter(torch.full((n_layers,), float(scale_init)))

    def forward(self, layer_idx, chunk_pool, g_prev, g_state):
        """Run goal layer ``layer_idx`` over the sequence's chunks.

        chunk_pool: (B, S, D)  mean-pooled main input per chunk
        g_prev:     (B, S, G)  output of the previous goal layer (None for l=0)
        g_state:    (B, G)     carried goal state for this layer (previous call)
        Returns (g_out (B,S,G), g_state_new (B,G), bq (B,S,d_k), ba (B,S,D)).
        """
        B, S, D = chunk_pool.shape
        xin = self.in_proj[layer_idx](chunk_pool)  # (B,S,G)
        if g_prev is None:
            g_prev = self.g_init.view(1, 1, -1).expand(B, S, -1)
        h = g_state
        outs = []
        cell = self.cells[layer_idx]
        for s in range(S):
            h = cell(xin[:, s] + g_prev[:, s], h)
            outs.append(h)
        g_out = torch.stack(outs, dim=1)  # (B,S,G)
        if self.token_dim > 0:
            t_in = self.token_proj[layer_idx](chunk_pool)
            a = self.adapter[layer_idx](torch.cat([g_out, t_in], dim=-1))
        else:
            a = self.adapter[layer_idx](g_out)  # (B,S,d_k+D)
        aq = a[..., : self.d_k]
        aa = a[..., self.d_k :]
        # RMS-normalise each adapter output (unit RMS) then apply the learnable
        # per-layer scale.  This bounds the goal bias to a healthy fraction of
        # Q's / A_logits' natural scale (both ~RMS 1) so it can neither vanish
        # nor run away into a static bias that saturates the forget gate.
        bq = aq * torch.rsqrt(aq.pow(2).mean(dim=-1, keepdim=True) + _EPS)
        ba = aa * torch.rsqrt(aa.pow(2).mean(dim=-1, keepdim=True) + _EPS)
        bq = bq * self.q_scale[layer_idx]
        ba = ba * self.a_scale[layer_idx]
        return g_out, h, bq, ba

    def forward_token(
        self, layer_idx, x_tokens, g_prev, g_state, use_fused_scan: bool = True,
        chunk_size: Optional[int] = None,
    ):
        """Token-level lazy walker for goal layer ``layer_idx``.

        x_tokens: (B, T, D)  main-stream activation entering the matching
                             EIGRN block (per token)
        g_prev:   (B, T, G)  previous goal layer's per-token state (None for l=0)
        g_state:  (B, G)     carried walker state at the end of the last call
        Returns (g_out (B,T,G), g_state_new (B,G), bq (B,T,d_k), ba (B,T,D)).

        The walker is a lazy affine recurrence over every token::

            u_t = in_proj(x_t) (+ g_{l-1,t} or g_init)
            r_t = max_rate * sigmoid(rate_proj(x_t) + rate_bias_l)
            g_t = (1 - r_t) * g_{t-1} + r_t * u_t

        with ``r_t`` bounded to ``(0, max_rate)`` so the state moves slowly
        (timescale ~1/r per channel) yet is fully token-dynamic at every
        layer.  The recurrence is evaluated in parallel with the exact
        associative scan and carried across calls in ``LayerState.g``.
        """
        B, T, D = x_tokens.shape
        u = self.in_proj[layer_idx](x_tokens)  # (B,T,G)
        if g_prev is not None:
            u = u + g_prev
        else:
            u = u + self.g_init.view(1, 1, -1)
        r = self.max_rate * torch.sigmoid(
            self.rate_proj[layer_idx](x_tokens)
            + self.rate_bias[layer_idx].view(1, 1, -1)
        )  # (B,T,G) in (0, max_rate)
        a = 1.0 - r
        b = r * u
        # The associative scan is exact and parallel over all T tokens.
        scan_fn = fused_scan if use_fused_scan else parallel_scan
        g_out = scan_fn(a, b, g_state)  # (B,T,G)
        h = g_out[:, -1]  # (B,G) carried out

        if self.inject_chunk and chunk_size is not None:
            C = chunk_size
            S = (T + C - 1) // C
            g_ad = torch.stack(
                [g_out[:, s * C:min((s + 1) * C, T)].mean(dim=1) for s in range(S)],
                dim=1,
            )  # (B,S,G)
            x_ad = (
                torch.stack(
                    [x_tokens[:, s * C:min((s + 1) * C, T)].mean(dim=1) for s in range(S)],
                    dim=1,
                )
                if self.token_dim > 0 else None
            )
        else:
            g_ad = g_out
            x_ad = x_tokens

        if self.token_dim > 0:
            t_in = self.token_proj[layer_idx](x_ad)
            ad = self.adapter[layer_idx](torch.cat([g_ad, t_in], dim=-1))
        else:
            ad = self.adapter[layer_idx](g_ad)  # (B,S/T,d_k+D)
        aq = ad[..., : self.d_k]
        aa = ad[..., self.d_k :]
        bq = aq * torch.rsqrt(aq.pow(2).mean(dim=-1, keepdim=True) + _EPS)
        ba = aa * torch.rsqrt(aa.pow(2).mean(dim=-1, keepdim=True) + _EPS)
        bq = bq * self.q_scale[layer_idx]
        ba = ba * self.a_scale[layer_idx]
        return g_out, h, bq, ba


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

        # ---- long-term memory bank + iterative think loop ---------------- #
        self.lterm = (
            LongTermMemoryBank(
                n_slots=int(getattr(cfg, "lterm_slots", 512)),
                d_k=d_k,
                g_blocks=G,
                read_threshold=float(getattr(cfg, "lterm_read_threshold", 0.5)),
                decay_per_chunk=float(getattr(cfg, "lterm_decay", 0.99)),
                lambda_age=float(getattr(cfg, "lterm_lambda_age", 0.0)),
                merge_threshold=float(getattr(cfg, "lterm_merge_threshold", 1.0)),
            )
            if getattr(cfg, "lterm", False)
            else None
        )
        if self.lterm is not None:
            self.lterm_gain = nn.Parameter(
                torch.tensor(float(getattr(cfg, "lterm_gain_init", 0.0)))
            )
        else:
            self.register_parameter("lterm_gain", None)
        self.goal_dim_block = int(cfg.goal_dim) if getattr(cfg, "goal_stack", False) else 0
        self.recon = bool(getattr(cfg, "recon", False))
        self.recon_eta_ltm = float(getattr(cfg, "recon_eta_ltm", 0.05))
        self.recon_think = float(getattr(cfg, "recon_think", 0.5))
        self.think_iters = int(getattr(cfg, "think_iters", 0))
        if self.think_iters > 0:
            Td = int(getattr(cfg, "think_dim", 128))
            self.think_dim = Td
            lterm_part = (G + 1) if self.lterm is not None else 0
            self.think_init = nn.Linear(D + self.goal_dim_block, Td)
            self.think_cell = nn.GRUCell(
                G + lterm_part + 1 + self.goal_dim_block, Td
            )
            self.think_q = nn.Linear(Td, d_k)
            self.think_bq = nn.Linear(Td, d_k)
            self.think_ba = nn.Linear(Td, D)
            for lin in (self.think_bq, self.think_ba):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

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
        goal_bq: Optional[torch.Tensor] = None,
        goal_ba: Optional[torch.Tensor] = None,
        goal_ctx_tok: Optional[torch.Tensor] = None,
        mem_lt0: Optional[MemoryState] = None,
        persist0: Optional[torch.Tensor] = None,
        prio0: Optional[torch.Tensor] = None,
        slot_surp0: Optional[torch.Tensor] = None,
        slot_mask0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, MemoryState, _BlockStats]:
        """Process one layer over the full sequence ``x`` of shape ``(B,T,D)``.

        Returns ``(y, h_last, mem_last, stats)`` where ``y`` is ``(B,T,D)``
        and the others capture the resume state and observable quantities.

        Optional goal-stack biases (per chunk, from the GoalStack adapters):
        ``goal_bq`` (B,S,d_k) added to the memory query Q; ``goal_ba`` (B,S,D)
        added to the recurrent forget-gate logits (pre-sigmoid).
        """
        B, T, D = x.shape
        C = self.chunk_size
        S = (T + C - 1) // C

        z = self.norm1(x)

        # Projections over the whole sequence (O(T) parallel), fused into a
        # single GEMM over the shared input z (6x fewer saved input copies,
        # faster; parameter modules / state_dict unchanged).
        G = self.cfg.g_blocks
        W_proj = torch.cat(
            (
                self.W_u.weight, self.W_a.weight,
                self.W_q.weight, self.W_k.weight,
                self.W_c.weight, self.W_beta.weight,
            ),
            dim=0,
        )
        proj = F.linear(z, W_proj)  # (B,T, 2D + 2d_k + 2G)
        i0 = D
        i1 = 2 * D
        i2 = i1 + self.d_k
        i3 = i2 + self.d_k
        i4 = i3 + G
        U = proj[..., :i0]  # (B,T,D)
        A_logits = proj[..., i0:i1]  # (B,T,D) forget gate logits
        A = torch.sigmoid(A_logits)  # (B,T,D) forget gate in (0,1)
        Q = _rms_norm(proj[..., i1:i2])  # (B,T,d_k)
        K_in = _rms_norm(proj[..., i2:i3])  # (B,T,d_k)
        P_tok = torch.sigmoid(proj[..., i3:i4] + self.W_c.bias)  # (B,T,G)
        beta = torch.sigmoid(proj[..., i4:] + self.W_beta.bias)  # (B,T,G)

        h = h0
        mem: MemoryState = mem0
        # long-term memory state + STM persistence/promotion bookkeeping
        mem_lt: Optional[MemoryState] = mem_lt0
        persist = persist0
        prio = prio0
        slot_surp = slot_surp0
        slot_mask = slot_mask0
        if self.lterm is not None:
            if mem_lt is None:
                mem_lt = self.lterm.init_state(B, x.device)
            if persist is None:
                persist = torch.zeros(B, self.memory.n_slots, device=x.device)
            if prio is None:
                prio = torch.zeros(B, self.memory.n_slots, device=x.device)
            if slot_surp is None:
                slot_surp = torch.zeros(B, self.memory.n_slots, device=x.device)
            if slot_mask is None:
                slot_mask = torch.zeros(
                    B, self.memory.n_slots, self.cfg.g_blocks, device=x.device
                )
        promoted_total = None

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
            and self.lterm is None
        )

        H_parts: List[torch.Tensor] = []
        p_soft_parts: List[torch.Tensor] = []
        m_eff_parts: List[torch.Tensor] = []
        cos_parts: List[torch.Tensor] = []
        conf_parts: List[torch.Tensor] = []

        for s in range(S):
            c0 = s * C
            c1 = min(c0 + C, T)
            Cs = c1 - c0
            G = self.cfg.g_blocks

            x_s = z[:, c0:c1]  # (B,Cs,D) controller features
            U_s = U[:, c0:c1]
            A_logit_s = A_logits[:, c0:c1]
            Q_s = Q[:, c0:c1]
            K_s = K_in[:, c0:c1]
            Pt_s = P_tok[:, c0:c1]
            beta_s = beta[:, c0:c1]
            # goal-stack biases: memory query + recurrent forget gate.
            # They may be chunk-level (B,S,*) or token-level (B,T,*) -- the
            # latter is produced by the per-token lazy walker (goal_mode="token").
            if goal_bq is not None:
                if goal_bq.shape[1] == S:
                    Q_s = Q_s + goal_bq[:, s : s + 1, :]
                else:
                    Q_s = Q_s + goal_bq[:, c0:c1, :]
            if goal_ba is not None:
                if goal_ba.shape[1] == S:
                    A_logit_s = A_logit_s + goal_ba[:, s : s + 1, :]
                else:
                    A_logit_s = A_logit_s + goal_ba[:, c0:c1, :]

            # ---- iterative think loop (causal per-token refinement) ----- #
            # Reads the *pre-chunk* STM/LTM snapshots (mem, mem_lt) and the
            # causal per-token goal state; iterates K times, then produces
            # per-token Q/A biases applied to the block.
            w_think_stm_sum = None
            w_think_lt_sum = None
            if self.think_iters > 0:
                gdim = self.goal_dim_block
                g_s = None
                if gdim > 0:
                    if goal_ctx_tok is None:
                        g_s = x_s.new_zeros(B, Cs, gdim)
                    elif goal_ctx_tok.shape[1] == T:
                        g_s = goal_ctx_tok[:, c0:c1]
                    else:
                        g_s = goal_ctx_tok[:, s : s + 1].expand(B, Cs, gdim)
                    init_in = torch.cat([x_s, g_s], dim=-1)
                else:
                    init_in = x_s
                Td = self.think_dim
                zt = torch.tanh(self.think_init(init_in)).reshape(B * Cs, Td)
                for _ in range(self.think_iters):
                    qk = _rms_norm(self.think_q(zt)).reshape(B, Cs, self.d_k)
                    if self.use_memory:
                        logits_k = self.memory._read_raw(qk, mem)
                        Wk = self.memory.top_r_weights(logits_k)
                        if self.recon:
                            w_think_stm_sum = (
                                Wk if w_think_stm_sum is None
                                else w_think_stm_sum + Wk
                            )
                        Pk = torch.einsum("bcn,bng->bcg", Wk, mem.masks)
                        surpk = self.memory.surprise(logits_k).unsqueeze(-1)
                    else:
                        Pk = zt.new_zeros(B, Cs, G)
                        surpk = zt.new_ones(B, Cs, 1)
                    parts = [Pk, surpk]
                    if self.lterm is not None:
                        _, Wlt, Plt, surplt = self.lterm.read_chunk(qk, mem_lt)
                        if self.recon:
                            w_think_lt_sum = (
                                Wlt if w_think_lt_sum is None
                                else w_think_lt_sum + Wlt
                            )
                        parts += [Plt, surplt.unsqueeze(-1)]
                    if g_s is not None:
                        parts.append(g_s)
                    inp_flat = torch.cat(parts, dim=-1).reshape(B * Cs, -1)
                    zt = self.think_cell(inp_flat, zt)
                zt = zt.reshape(B, Cs, Td)
                Q_s = Q_s + self.think_bq(zt)
                A_logit_s = A_logit_s + self.think_ba(zt)
            A_s = torch.sigmoid(A_logit_s)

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
                    # avoid recomputing _read_raw inside read_chunk (2x cost)
                    W_s = self.memory.top_r_weights(logits_s)
                    P_mem_s = torch.einsum("bcn,bng->bcg", W_s, mem.masks)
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

            # ---- long-term memory read (separate data-injection path) --- #
            P_mem_lt_s = None
            surprise_lt_s = None
            W_lt_s = None
            if self.lterm is not None and self.use_memory:
                _, W_lt_s, P_mem_lt_s, surprise_lt_s = self.lterm.read_chunk(
                    Q_s, mem_lt
                )
            P_mem_for_gate = P_mem_s
            if self.coactivate and self.use_memory and P_mem_lt_s is not None:
                pass  # LTM is added as a separate co-activation term below
            elif P_mem_lt_s is not None:
                P_mem_for_gate = (
                    P_mem_s + torch.sigmoid(self.lterm_gain) * P_mem_lt_s
                ).clamp(0.0, 1.0)

            # ---- gate fusion & STE routing ----------------------------- #
            # Soft blended probability (spec §3.2): beta weights token vs memory.
            P_s = beta_s * Pt_s + (1.0 - beta_s) * P_mem_for_gate  # (B,Cs,G)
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
                if self.lterm is not None and P_mem_lt_s is not None:
                    # soft graded data injection from long-term memory
                    m_lt_exp = P_mem_lt_s.repeat_interleave(
                        self.d_model // G, dim=-1
                    )
                    conf_lt = (1.0 - surprise_lt_s).clamp(0.0, 1.0)
                    gain_lt = (
                        torch.sigmoid(self.lterm_gain) * conf_lt
                    ).unsqueeze(-1)
                    U_lt = U_s * m_lt_exp
                    U_tilde_s = U_tilde_s + gain_lt * U_lt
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
                elif self.lterm is not None:
                    extra_W = w_think_stm_sum if self.recon else None
                    extra_scale = (
                        self.recon_think / max(self.think_iters, 1)
                        if extra_W is not None else 0.0
                    )
                    (new_mem, persist_new, slot_surp_new, written,
                     slot_mask_new) = self.memory.update_chunk(
                        K_s, write_mask, W_s, surprise_s, mem,
                        persistence=persist, slot_surprise=slot_surp,
                        slot_mask=slot_mask,
                        attn_extra=extra_W, attn_extra_scale=extra_scale,
                    )
                    T_thr = float(getattr(self.cfg, "lterm_persist_chunks", 4))
                    # Persistence-weighted consolidation priority:
                    # surviving slots accumulate surprise * (T - persistence);
                    # when persistence crosses T they are promoted to LTM.
                    surv = (~written) & (persist > 0)
                    w_age = (T_thr - persist).clamp(min=0.0) / max(T_thr, 1.0)
                    contrib = torch.where(
                        surv, slot_surp_new * w_age, torch.zeros_like(prio)
                    )
                    prio_new = torch.where(
                        written, slot_surp_new, prio + contrib
                    )
                    prio_new = torch.where(
                        persist_new > 0, prio_new, torch.zeros_like(prio_new)
                    )
                    crossing = (
                        (persist_new >= T_thr) & (persist < T_thr)
                        & (prio_new > 0)
                    )
                    score = torch.where(
                        crossing, prio_new, torch.zeros_like(prio_new)
                    )
                    kprom = min(
                        int(getattr(self.cfg, "lterm_promote_topk", 2)),
                        self.memory.n_slots,
                    )
                    topv, topi = torch.topk(score, kprom, dim=1)
                    valid = topv > 0
                    ck = new_mem.keys.gather(
                        1, topi.unsqueeze(-1).expand(-1, -1, self.d_k)
                    )
                    cm = slot_mask_new.gather(
                        1, topi.unsqueeze(-1).expand(-1, -1, G)
                    )
                    norm = 1.0 + 0.5 * max(T_thr - 1.0, 0.0)
                    wprom = (topv / norm).clamp(0.0, 1.0)
                    if self.recon:
                        W_lt_all = W_lt_s
                        if (w_think_lt_sum is not None and W_lt_all is not None):
                            W_lt_all = (
                                W_lt_all
                                + (self.recon_think / max(self.think_iters, 1))
                                * w_think_lt_sum
                            )
                        mem_lt = self.lterm.update_chunk(
                            ck.detach(), cm.detach(), wprom.detach(),
                            valid.detach(), mem_lt,
                            W_read=(W_lt_all.detach() if W_lt_all is not None else None),
                            K_in=K_s.detach(),
                            mask_in=write_mask.detach(),
                            surprise_read=(
                                surprise_lt_s.detach()
                                if surprise_lt_s is not None else None
                            ),
                            recon_eta=self.recon_eta_ltm,
                        )
                    else:
                        mem_lt = self.lterm.promote(
                            ck.detach(), cm.detach(), wprom.detach(),
                            valid.detach(), mem_lt,
                        )
                    n_prom = valid.sum()
                    promoted_total = (
                        n_prom if promoted_total is None
                        else promoted_total + n_prom
                    )
                    mem = new_mem.detach()
                    persist = persist_new.detach()
                    prio = prio_new.detach()
                    slot_surp = slot_surp_new.detach()
                    slot_mask = slot_mask_new.detach()
                else:
                    extra_W = w_think_stm_sum if self.recon else None
                    extra_scale = (
                        self.recon_think / max(self.think_iters, 1)
                        if extra_W is not None else 0.0
                    )
                    mem = self.memory.update_chunk(
                        K_s, write_mask, W_s, surprise_s, mem,
                        attn_extra=extra_W, attn_extra_scale=extra_scale,
                    )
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
            mem_lt=mem_lt,
            persist=persist,
            prio=prio,
            slot_surp=slot_surp,
            slot_mask=slot_mask,
            promoted_count=promoted_total,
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
        self.input_proj = (
            InputProjection(cfg.d_model, getattr(cfg, "input_projection_mult", 2))
            if getattr(cfg, "input_projection", False)
            else None
        )
        self.blocks = nn.ModuleList([EIGRNBlock(cfg) for _ in range(cfg.n_layers)])
        # deep slow goal/prediction stream (optional; parallel to the blocks)
        self.goal_stack = (
            GoalStack(
                cfg.n_layers,
                cfg.d_model,
                cfg.d_k,
                cfg.goal_dim,
                goal_mode=getattr(cfg, "goal_mode", "chunk"),
                max_rate=getattr(cfg, "goal_max_rate", 0.1),
                adapter_init_std=getattr(cfg, "goal_adapter_init_std", 0.0),
                scale_init=getattr(cfg, "goal_scale_init", 1.0),
                input_mlp=getattr(cfg, "goal_input_mlp", False),
                token_dim=getattr(cfg, "goal_adapter_token_dim", 0),
                inject=getattr(cfg, "goal_inject", "token"),
            )
            if getattr(cfg, "goal_stack", False)
            else None
        )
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
        use_goal = self.goal_stack is not None
        gdim = self.cfg.goal_dim if use_goal else 0
        out = []
        for block in self.blocks:
            lt = block.lterm is not None
            out.append(
                LayerState(
                    h=torch.zeros(batch_size, self.d_model, device=device),
                    mem=block.memory.init_state(batch_size, device),
                    g=(torch.zeros(batch_size, gdim, device=device) if use_goal else None),
                    mem_lt=(block.lterm.init_state(batch_size, device) if lt else None),
                    persist=(torch.zeros(batch_size, block.memory.n_slots, device=device) if lt else None),
                    prio=(torch.zeros(batch_size, block.memory.n_slots, device=device) if lt else None),
                    slot_surp=(torch.zeros(batch_size, block.memory.n_slots, device=device) if lt else None),
                    slot_mask=(
                        torch.zeros(
                            batch_size, block.memory.n_slots,
                            block.cfg.g_blocks, device=device,
                        )
                        if lt else None
                    ),
                )
            )
        return out

    # -- full-block activation checkpointing ------------------------------ #
    def _block_call_ckpt(self, block, x, st, goal_bq, goal_ba, g_tok):
        """Run ``block`` under activation checkpointing, returning its normal
        outputs.  Handles the stateful memory step counter so that recomputation
        starts from the same value as the original forward pass.
        """
        dev = x.device
        dummy = x.new_zeros(0)
        def t_or(t):
            return t if t is not None else dummy

        def mat(t):
            return t if t is not None else dummy

        has_bq = goal_bq is not None
        has_ba = goal_ba is not None
        has_g = g_tok is not None
        mem = st.mem
        has_ts = mem.timestamps is not None
        has_lt = st.mem_lt is not None
        if has_lt:
            lt = st.mem_lt
            has_lts = lt.timestamps is not None
            lk, lm, la = lt.keys, lt.masks, lt.ages
            lts = mat(lt.timestamps)
            p0 = t_or(st.persist)
            pr0 = t_or(st.prio)
            ss0 = t_or(st.slot_surp)
            sm0 = t_or(st.slot_mask)
        else:
            has_lts = False
            lk = lm = la = lts = p0 = pr0 = ss0 = sm0 = dummy

        sc0 = block.memory.step_counter.detach().clone()
        fn = lambda x_, h0_, mk, mm, ma, mts, gbq, gba, gctx, lk_, lm_, la_, lts_, p_, pr_, ss_, sm_: self._block_ckpt_fn(
            block, x_, h0_, mk, mm, ma, mts, has_ts, gbq, gba, gctx,
            has_bq, has_ba, has_g, lk_, lm_, la_, lts_, has_lt, has_lts,
            p_, pr_, ss_, sm_, sc0, dummy,
        )
        outs = _checkpoint(
            fn, x, st.h, mem.keys, mem.masks, mem.ages, mat(mem.timestamps),
            t_or(goal_bq), t_or(goal_ba), t_or(g_tok),
            lk, lm, la, lts, p0, pr0, ss0, sm0,
            use_reentrant=False,
        )
        (y, h_last, mk, mm, ma, mts, p_soft, m_eff, cos, conf,
         lk_o, lm_o, la_o, lts_o, p_o, pr_o, ss_o, sm_o) = outs
        mem_out = MemoryState(
            keys=mk, masks=mm, ages=ma,
            timestamps=mts if has_ts else None,
        )
        mem_lt_out = None
        if has_lt:
            mem_lt_out = MemoryState(
                keys=lk_o, masks=lm_o, ages=la_o,
                timestamps=lts_o if has_lts else None,
            )
        stats = _BlockStats(
            p_soft=p_soft, m_eff=m_eff, cos=cos, conf=conf,
            mem_lt=mem_lt_out,
            persist=p_o if has_lt else None,
            prio=pr_o if has_lt else None,
            slot_surp=ss_o if has_lt else None,
            slot_mask=sm_o if has_lt else None,
            promoted_count=None,
        )
        return y, h_last, mem_out, stats

    def _block_ckpt_fn(self, block, x, h0, mk, mm, ma, mts, has_ts,
                       gbq, gba, gctx, has_bq, has_ba, has_g,
                       lk, lm, la, lts, has_lt, has_lts,
                       p, pr, ss, sm, sc0, dummy):
        with torch.no_grad():
            block.memory.step_counter.copy_(sc0)
        mem = MemoryState(keys=mk, masks=mm, ages=ma,
                          timestamps=mts if has_ts else None)
        mem_lt = None
        if has_lt:
            mem_lt = MemoryState(keys=lk, masks=lm, ages=la,
                                 timestamps=lts if has_lts else None)
        y, h_last, mem_last, stats = block(
            x, h0, mem,
            goal_bq=gbq if has_bq else None,
            goal_ba=gba if has_ba else None,
            goal_ctx_tok=gctx if has_g else None,
            mem_lt0=mem_lt,
            persist0=p if has_lt else None,
            prio0=pr if has_lt else None,
            slot_surp0=ss if has_lt else None,
            slot_mask0=sm if has_lt else None,
        )
        mts_out = mem_last.timestamps if mem_last.timestamps is not None else dummy
        if stats.mem_lt is not None:
            lk_o, lm_o, la_o = stats.mem_lt.keys, stats.mem_lt.masks, stats.mem_lt.ages
            lts_o = (stats.mem_lt.timestamps if stats.mem_lt.timestamps is not None
                     else dummy)
        else:
            lk_o = lm_o = la_o = lts_o = dummy
        p_o = stats.persist if stats.persist is not None else dummy
        pr_o = stats.prio if stats.prio is not None else dummy
        ss_o = stats.slot_surp if stats.slot_surp is not None else dummy
        sm_o = stats.slot_mask if stats.slot_mask is not None else dummy
        return (y, h_last, mem_last.keys, mem_last.masks, mem_last.ages, mts_out,
                stats.p_soft, stats.m_eff, stats.cos, stats.conf,
                lk_o, lm_o, la_o, lts_o, p_o, pr_o, ss_o, sm_o)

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
        if self.input_proj is not None:
            # goal-free input projection layer ("layer -1")
            x = self.input_proj(x)

        states_out: List[LayerState] = []
        sparse = self._zero(device)
        key_align = self._zero(device)
        active_sum = self._zero(device)
        active_count = self._zero(device)

        use_goal = self.goal_stack is not None
        goal_mode = getattr(self.cfg, "goal_mode", "chunk")
        C = self.cfg.chunk_size
        S = (T + C - 1) // C
        g_prev = None
        top_g = None

        for i, block in enumerate(self.blocks):
            goal_bq = None
            goal_ba = None
            g_state_new = None
            g_tok = None
            if use_goal:
                g_in = states[i].g
                if g_in is None:
                    g_in = x.new_zeros(B, self.cfg.goal_dim)
                if goal_mode == "token":
                    # Per-token lazy walker over the full sequence: every
                    # layer's goal state (and adapter bias) varies per token
                    # while moving slowly across the stream.
                    g_out, g_state_new, goal_bq, goal_ba = (
                        self.goal_stack.forward_token(
                            i, x, g_prev, g_in,
                            use_fused_scan=getattr(self.cfg, "use_fused_scan", True),
                            chunk_size=C,
                        )
                    )
                else:
                    # chunk-pooled main input summary (B, S, D)
                    pool = torch.stack(
                        [x[:, s * C: min((s + 1) * C, T)].mean(dim=1) for s in range(S)],
                        dim=1,
                    )
                    g_out, g_state_new, goal_bq, goal_ba = self.goal_stack.forward(
                        i, pool, g_prev, g_in
                    )
                g_prev = g_out
                top_g = g_out
                # causal per-token goal context for the block's think loop
                if goal_mode == "token" and g_out.shape[1] == T:
                    g_tok = g_out
                else:
                    parts_g = []
                    for _s in range(S):
                        _c0 = _s * C
                        _c1 = min(_c0 + C, T)
                        parts_g.append(
                            g_out[:, _s : _s + 1].expand(B, _c1 - _c0, g_out.shape[-1])
                        )
                    g_tok = torch.cat(parts_g, dim=1)

            if getattr(self.cfg, "grad_checkpoint_full", False) and self.training:
                x, h_last, mem_last, stats = self._block_call_ckpt(
                    block, x, states[i], goal_bq, goal_ba, g_tok
                )
            else:
                x, h_last, mem_last, stats = block(
                    x, states[i].h, states[i].mem,
                    goal_bq=goal_bq, goal_ba=goal_ba,
                    goal_ctx_tok=g_tok,
                    mem_lt0=states[i].mem_lt,
                    persist0=states[i].persist,
                    prio0=states[i].prio,
                    slot_surp0=states[i].slot_surp,
                    slot_mask0=states[i].slot_mask,
                )

            # Detached resume snapshot.
            mem_last = mem_last.detach()
            states_out.append(
                LayerState(
                    h=h_last.detach(),
                    mem=mem_last,
                    g=(g_state_new.detach() if g_state_new is not None else None),
                    mem_lt=(stats.mem_lt.detach() if stats.mem_lt is not None else None),
                    persist=(stats.persist.detach() if stats.persist is not None else None),
                    prio=(stats.prio.detach() if stats.prio is not None else None),
                    slot_surp=(stats.slot_surp.detach() if stats.slot_surp is not None else None),
                    slot_mask=(stats.slot_mask.detach() if stats.slot_mask is not None else None),
                )
            )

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

        # Goal-stack predictive auxiliary loss: from the top goal layer's
        # per-chunk vector predict the NEXT chunk's mean final hidden state
        # (stop-gradient target) -- the "predict ahead" / world-model signal.
        goal_aux = None
        if use_goal and self.cfg.goal_aux_weight > 0.0 and S > 1 and top_g is not None:
            xc = torch.stack(
                [x[:, s * C: min((s + 1) * C, T)].mean(dim=1) for s in range(S)],
                dim=1,
            )  # (B,S,D)
            # In token mode top_g is (B,T,G): pool it per chunk for the
            # "predict the next chunk's mean hidden" auxiliary loss.
            if top_g.shape[1] == T:
                top_g_chunks = torch.stack(
                    [top_g[:, s * C: min((s + 1) * C, T)].mean(dim=1) for s in range(S)],
                    dim=1,
                )  # (B,S,G)
            else:
                top_g_chunks = top_g  # (B,S,G)
            pred = self.goal_stack.pred(top_g_chunks[:, :-1])  # (B,S-1,D)
            target = xc[:, 1:].detach()
            goal_aux = self.cfg.goal_aux_weight * F.mse_loss(
                pred.float(), target.float()
            )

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
        if goal_aux is not None:
            aux["goal"] = goal_aux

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
