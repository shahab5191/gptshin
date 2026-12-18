"""M0 baseline: a causal Transformer (RoPE + SDPA) for the benchmark harness.

This is the "M0_transformer" entry in ``benchmarks/CONFIG.md``: a pre-norm
GPT-style causal Transformer with

* **RoPE** rotary positional embeddings (no extra parameters),
* **``F.scaled_dot_product_attention``** with ``is_causal=True`` (no manual mask),
* a **SwiGLU** feed-forward network (``gate`` / ``up`` / ``down``, 4x expansion),
* **tied** input/output embeddings (``F.linear(x, embed.weight)``),

tuned to land at ``~134.3M`` *non-embedding* parameters at ``d_model=1024``,
``n_layers=8``, ``n_heads=16`` (see ``tests`` / acceptance notes below).

The public surface matches the benchmark contract in ``benchmarks/eval_suite.py``::

    from benchmarks.models_transformer import Transformer
    model = Transformer(vocab_size=16384)
    logits, aux    = model.forward_train(ids, targets)
    logits         = model.forward(ids)
    logits, states = model.prefill(ids)
    logits, states = model.step(token_id, states)

Because the model is a stateless, mask-free causal Transformer, ``prefill`` and
``step`` are trivial: ``prefill`` keeps the input ids as the resume state and
``step`` re-forwards the growing context (``[old_ids | new_token]``), returning
only the new token's logits.  There is no KV-cache in this baseline.

Design notes
------------

* **Pre-norm**: every block is ``x -> x + attn(RMSNorm(x)) -> x + ffn(RMSNorm(x))``,
  matching Llama-style stabilisation; a final RMSNorm precedes the tied head.

* **RoPE (inline, fp32 -> cast)**: query/key tensors of head dim ``d_head`` are
  split into ``(d_head // 2)`` 2-vectors and rotated by a position-dependent
  angle ``theta = 10000 ** (-2i / d_head)``.  The ``cos`` / ``sin`` cache is
  built once (buffered, non-persistent) and applied per forward.  RoPE is
  computed in fp32 then cast back to the tensor dtype so it is numerically safe
  under ``bf16`` autocast.

* **Embedding init std = ``d_model ** -0.5``**: the output head is tied to the
  embedding matrix, so its scale directly sets the logit magnitude.  ``N(0,1)``
  would give a matrix norm ``~sqrt(V*D)`` and blow the untrained logits up to
  ``logsumexp ~ 680``; ``std = d_model^-0.5`` keeps the untrained CE near
  ``ln(16384) ~ 9.7`` (matching EIGRN / stage7).

* **``get_sparsity``**: this model has no learned sparsity, so it returns ``None``
  (the benchmark treats the method as optional).  Attention is dense by design.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["Transformer"]

_EPS = 1e-6


# --------------------------------------------------------------------------- #
# RMSNorm
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    """Root-mean-square normalisation with an optional affine scale."""

    def __init__(self, dim: int, eps: float = _EPS, affine: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        if affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x / (x.pow(2).mean(-1, keepdim=True).add(self.eps)).sqrt()
        if self.weight is not None:
            y = y * self.weight
        return y


# --------------------------------------------------------------------------- #
# RoPE
# --------------------------------------------------------------------------- #
def _build_rope_cache(
    seq_len: int, d_head: int, device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cos, sin)`` RoPE tables of shape ``(seq_len, d_head // 2)``.

    ``theta_i = 10000 ** (-2i / d_head)`` and ``freqs = m * theta_i`` for
    ``m = 0..seq_len-1``.  Both tables are returned in the *working* (fp32)
    dtype; the per-forward ``_apply_rope`` casts back to ``x.dtype``.
    """
    # Half the head dim is rotated in 2-vector pairs.
    half = d_head // 2
    # theta_i = 10000^(-2i/d_head), i = 0..half-1  -> shape (half,)
    dim = torch.arange(half, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (2.0 * dim / d_head))
    # positions 0..seq_len-1
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    # freqs[m, i] = m * theta_i  -> (seq_len, half)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs)  # (seq_len, half)
    sin = torch.sin(freqs)  # (seq_len, half)
    return cos.to(dtype), sin.to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` of shape ``(..., T, d_head)`` by the cached RoPE angles.

    Pairs of adjacent dimensions are rotated::

        x0' = x0 * cos - x1 * sin
        x1' = x0 * sin + x1 * cos

    The rotation is computed in fp32 (from ``cos``/``sin``) and the result cast
    back to ``x.dtype``, so it stays affine in ``x`` (differentiable) and safe
    under ``bf16`` autocast.
    """
    x_orig_dtype = x.dtype
    # (..., T, half, 2)
    x2 = x.float().reshape(*x.shape[:-1], -1, 2)
    cos = cos.to(x2.dtype)  # (T, half) -> broadcast over batch
    sin = sin.to(x2.dtype)
    # Rotated pairs (interleaved order, matching the standard RoPE formulation).
    out = torch.stack(
        (
            x2[..., 0] * cos - x2[..., 1] * sin,
            x2[..., 0] * sin + x2[..., 1] * cos,
        ),
        dim=-1,
    )  # (..., T, half, 2)
    out = out.reshape(*x.shape)
    return out.to(x_orig_dtype)


# --------------------------------------------------------------------------- #
# Transformer block
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    """One Transformer layer: pre-norm causal attention + pre-norm SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Combined QKV projection (split into heads inside forward).
        self.attn = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # SwiGLU FFN: gate / up project to 4x, down to d_model.
        ffn_dim = 4 * d_model
        self.gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.up = nn.Linear(d_model, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, d_model, bias=False)

        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)

        # Per-layer RoPE cache (non-persistent buffer); rebuilt lazily on the
        # first forward at the current seq_len/device.
        self.register_buffer("_rope_cos", None, persistent=False)
        self.register_buffer("_rope_sin", None, persistent=False)

    def _rope_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        """Return (or lazily build) the RoPE tables for ``seq_len`` positions."""
        need_rebuild = (
            self._rope_cos is None
            or self._rope_cos.shape[0] < seq_len
            or self._rope_cos.device != device
        )
        if need_rebuild:
            cos, sin = _build_rope_cache(seq_len, self.d_head, device, dtype)
            self._rope_cos = cos
            self._rope_sin = sin
        return self._rope_cos[:seq_len], self._rope_sin[:seq_len]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        cos, sin = self._rope_cache(T, x.device, x.dtype)

        # -- causal self-attention ---------------------------------------- #
        z = self.norm1(x)
        # (B, T, 3*D) -> split into q, k, v, each (B, n_heads, T, d_head)
        qkv = self.attn(z)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # RoPE on q/k only (v stays unrotated).
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # Causal attention via SDPA (is_causal=True -> no manual mask needed).
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.out_proj(attn_out)

        # -- SwiGLU FFN ---------------------------------------------------- #
        x = x + self.down(F.silu(self.gate(self.norm2(x))) * self.up(self.norm2(x)))
        return x


# --------------------------------------------------------------------------- #
# Transformer model
# --------------------------------------------------------------------------- #
class Transformer(nn.Module):
    """Causal Transformer (RoPE + SDPA + SwiGLU) with tied embeddings.

    ``embed -> [Block] * n_layers -> RMSNorm -> tied head``.  The output head is
    the embedding matrix itself (``F.linear(x, embed.weight)``), so there are
    *no separate head parameters* (matches EIGRN's tied configuration).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 1024,
        n_layers: int = 8,
        n_heads: int = 16,
        block_size: int = 2048,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.block_size = block_size

        self.embed = nn.Embedding(vocab_size, d_model)
        # Tied head -> the logit scale is set by this matrix.  ``std = d_model^-0.5``
        # (not the default ``N(0,1)``) keeps untrained logits from exploding to
        # logsumexp ~ 680 and CE ~ 680; it lands near ln(V) ~ 9.7 instead.
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)

        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, block_size) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)

        # Non-persistent buffer recording the tie (unused at runtime; documents
        # intent and matches the tied-head design note).
        self.register_buffer("_tied", torch.ones(()), persistent=False)

    # -- core ------------------------------------------------------------- #
    def _core(self, input_ids: torch.Tensor, logit_slice: int | None = None) -> torch.Tensor:
        """Embed -> blocks -> final RMSNorm -> tied head.  Returns ``(B,T,V)``.

        ``logit_slice`` (eval-only): if given, only project the last
        ``logit_slice`` positions to vocab logits (avoids the huge (B,T,V)
        tensor for very long contexts).
        """
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        x = self.embed(input_ids)  # (B,T,D)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        if logit_slice is not None and logit_slice < x.shape[1]:
            x = x[:, -logit_slice:]
        # Tied output: project hidden against the input embedding matrix.
        return F.linear(x, self.embed.weight)  # (B,T,V)

    # -- public interface ------------------------------------------------- #
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits ``(B,T,V)``."""
        return self._core(ids)

    def forward_train(
        self, ids: torch.Tensor, targets: torch.Tensor,
        logit_slice: int | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Training forward.  ``targets`` is ignored (no aux losses); returns
        ``(logits, {})``."""
        del targets
        return self._core(ids, logit_slice=logit_slice), {}

    def prefill(
        self, ids: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Process a prompt and return ``(logits, states)`` where ``states == [ids]``.

        The context ids are the only resume state a stateless Transformer needs.
        """
        return self._core(ids), [ids]

    def step(
        self, token_id: torch.Tensor, states: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Decode one token: re-forward ``[old_ids | token]`` and return the last
        position's logits ``(B,1,V)`` plus the extended context."""
        if token_id.dim() == 1:
            token_id = token_id.unsqueeze(1)  # (B,) -> (B,1)
        ctx = torch.cat([states[0], token_id], dim=1)  # growing context
        logits = self._core(ctx)
        return logits[:, -1:, :], [ctx]

    def get_sparsity(self) -> None:
        """No learned sparsity in a dense Transformer; returns ``None`` to signal
        'not applicable' (the benchmark treats the method as optional)."""
        return None
