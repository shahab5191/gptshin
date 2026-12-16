"""Mamba2: a Mamba-style selective state-space language model (M1 baseline).

This is a from-scratch implementation of the Mamba / S6 "selective scan"
linear state-space model, with **no** dependency on ``mamba-ssm``.  It is
written to the same public contract the other ``benchmarks`` models expose
(see :class:`EIGRN` and :class:`GRUBaseline`)::

    from benchmarks.models_mamba2 import Mamba2
    model = Mamba2(vocab_size=16384)
    logits, aux          = model.forward_train(ids, targets)
    logits               = model.forward(ids)
    logits, states       = model.prefill(ids)
    logits, states       = model.step(token_id, states)
    model.get_sparsity()  # -> None  (Mamba has no sparsity mask)

Architecture (pre-norm stack, no attention, no separate MLP)
-------------------------------------------------------------
``embed -> [MambaBlock] x n_layers -> RMSNorm -> tied output head``, where each
``MambaBlock`` is::

    z   = RMSNorm(x)
    z'  = Linear(d_model -> 2 * d_inner)(z)          # "inner" expansion (d_inner = 2 * d_model)
    z'  = depthwise_causal_conv1d(z', kernel=4)      # local temporal mixing
    z'  = SiLU(z')                                   # (the SSM input branch)
    h, y = selective_scan(z')                        # the S6 scan below
    x   = x + Linear(d_inner -> d_model)(y * gate)   # gate = SiLU(z_proj) residual

``d_inner = 2 * d_model`` is Mamba's standard expansion factor, so the expansion
*is* the FFN: no separate MLP/FFN module is needed.

Selective (S6) scan
-------------------
For each of the ``d_inner`` channels there is a ``d_state``-dimensional hidden
state.  The per-channel ``A`` (in log space) is a learnable parameter; ``B``,
``C`` and ``dt`` (the discretization step / delta) are produced from the input
by small linear projections (this time-variance is what makes it *selective*).

    dt   = softplus(Linear_dt(z'))          # (B, T, d_inner)
    B    = Linear_B(z')                     # (B, T, d_inner, d_state)
    C    = Linear_C(z')                     # (B, T, d_inner, d_state)
    A_bar = exp(dt * A)                     # zero-order-hold discretization
    B_bar = dt * B

    h_t = A_bar_t * h_{t-1} + B_bar_t * x_t   # diagonal-per-channel recurrence
    y_t = C_t @ h_t + D * x_t                 # D = per-channel learnable skip

The recurrence is exactly the first-order linear recurrence handled by
:func:`eigrn.ops.associative_scan.parallel_scan` (``h_t = a_t * h_{t-1} + b_t``),
so we implement it there as a **parallel associative scan** rather than a
Python per-token loop.  Reshaping the ``(d_inner, d_state)`` axes into a single
scan dimension ``D = d_inner * d_state`` gives::

    a_t = A_bar_t                      (broadcast over inner)
    b_t = B_bar_t * x_t
    H   = parallel_scan(a, b, h0)      # (B, T, d_inner*d_state)

which is exact, fully differentiable, and loads in ``O(log T)`` parallel steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as _checkpoint

from eigrn.ops.associative_scan import parallel_scan
from eigrn.ops.fused_scan import fused_scan

__all__ = ["Mamba2", "MambaState"]

# Small floor on ``dt`` (via softplus + clamp) guaranteeing a strictly positive
# discretization step so ``A_bar = exp(dt * A)`` stays inside (0, 1].
_DT_EPS = 1e-3


def _rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Root-mean-square normalise ``x`` to unit RMS along its last axis."""
    return x / (x.pow(2).mean(-1, keepdim=True).add(eps)).sqrt()


class RMSNorm(nn.Module):
    """Root-mean-square normalisation with an optional affine scale (Llama-style)."""

    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        if affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: Tensor) -> Tensor:
        y = _rms_norm(x, self.eps)
        if self.weight is not None:
            y = y * self.weight
        return y


@dataclass
class MambaState:
    """Per-layer autoregressive resume state for O(1) single-token ``step`` decode.

    The full-sequence ``_scan``/conv path is trivially parallelised over ``T``;
    for single-token generation we instead carry the recurrent quantities so each
    ``step`` is ``O(1)`` in the context length (the central SSM advantage):

    * ``h``          -- SSM hidden state ``(B, d_inner, d_state)``.
    * ``conv_state`` -- the last ``kernel - 1`` pre-activation conv inputs
                        ``(B, d_inner, kernel - 1)`` (needed to evaluate the causal
                        depthwise conv for the next token without recomputing).

    Both are detached by the model so decoding does not grow the autograd graph.
    """

    h: Tensor
    conv_state: Tensor

    def detach(self) -> "MambaState":
        return MambaState(h=self.h.detach(), conv_state=self.conv_state.detach())

    def to(self, device: torch.device | str) -> "MambaState":
        return MambaState(h=self.h.to(device), conv_state=self.conv_state.to(device))


class MambaBlock(nn.Module):
    """A single Mamba pre-norm block: conv -> SiLU -> selective scan -> residual.

    Mamba's "inner" expansion dimension (``d_inner = 2 * d_model``) plays the
    role of the FFN, so no separate MLP is needed.
    """
    def __init__(self, d_model: int, d_state: int, d_inner: int, conv_kernel: int = 4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_inner

        self.norm = RMSNorm(d_model)

        # Input projection producing both the SSM input branch (``xz``) and the
        # multiplicative gate branch (``xz_gate``).  Mamba2 fuses these two
        # projections into a single ``2 * d_inner`` linear.
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)

        # Selective parameters computed from the input (time-varying members).
        self.x_proj = nn.Linear(d_inner, d_state * 2 + 1, bias=False)  # dt, B, C
        self.dt_proj = nn.Linear(d_state * 2 + 1, d_inner, bias=True)  # -> d_inner dt

        # Log-space diagonal dynamics, per (inner channel, state dim).
        # A is shared across positions (non-selective) but learnable.
        self.A_log = nn.Parameter(
            torch.log(
                torch.linspace(0.5, 1.0, d_state, dtype=torch.float32)
                # broadcast over inner channels
            ).repeat(d_inner, 1)
        )

        # Per-channel skip connection.
        self.D = nn.Parameter(torch.ones(d_inner))

        # Causal depthwise 1D convolution (kernel ``conv_kernel``).
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=conv_kernel,
            groups=d_inner,
            padding=conv_kernel - 1,  # left-pad only (causal); we strip the tail
        )
        # Output projection back to the residual width.
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        self._reset_parameters()

        # Select the associative-scan backend: EIGRN's fused Triton kernel on
        # CUDA (memory-efficient adjoint backward), the pure-PyTorch reference
        # otherwise.  ``fused_scan`` is an exact drop-in for ``parallel_scan``.
        self.scan_fn = fused_scan if torch.cuda.is_available() else parallel_scan

    def _reset_parameters(self) -> None:
        # ``dt`` projects to a near-zero bias so ``softplus(·) ~ 0.69`` keeps the
        # discretized step small; combined with ``A_log`` in [-0.69, 0] this
        # yields a stable, near-identity ``A_bar`` at cold start (no exploding scan).
        nn.init.normal_(self.x_proj.weight, std=0.02)
        nn.init.normal_(self.in_proj.weight, std=0.02)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.constant_(self.dt_proj.bias, 0.0)  # softplus(0) ~ 0.69 gives a small initial step
        nn.init.normal_(self.dt_proj.weight, std=0.02)

    # -- selective scan (whole sequence) ---------------------------------- #
    def _scan(self, xz: Tensor) -> Tensor:
        """Run the selective SSM over ``xz`` of shape ``(B, T, d_inner)``.

        Returns the hidden-mixed output ``y`` of shape ``(B, T, d_inner)``.
        """
        y, _ = self._scan_with_hidden(xz)
        return y

    def _scan_with_hidden(self, xz: Tensor) -> Tuple[Tensor, Tensor]:
        """Selective SSM over ``xz`` returning ``(y, h_last)``.

        ``y``      -- output ``(B, T, d_inner)``.
        ``h_last`` -- the SSM hidden state after the final token, ``(B, d_inner, d_state)``
                      (the carried recurrence quantity for O(1) ``step`` decode).
        """
        B, T, d_inner = xz.shape
        ds = self.d_state

        # Project dt + B + C from the (Silu'd) input.  Mamba2 computes these
        # from a shared projection of the input; here ``x_proj`` emits
        # ``(dt, B, C)`` stacked, then ``dt_proj`` collapses dt to ``d_inner``.
        xz_proj = self.x_proj(xz)  # (B, T, d_state*2 + 1)
        dt = self.dt_proj(xz_proj)  # (B, T, d_inner)
        # softplus keeps dt strictly positive (a valid time step); ``clamp_min``
        # (rather than ``softplus(...) + eps``) preserves the activation dtype so
        # the scan stays in bf16 under autocast instead of promoting to fp32.
        dt = F.softplus(dt).clamp_min(_DT_EPS)

        Bc = xz_proj[..., 1 : 1 + ds]  # (B, T, d_state)
        Cc = xz_proj[..., 1 + ds : 1 + 2 * ds]  # (B, T, d_state)

        # Broadcast: A_log is (d_inner, d_state).  We build (B, T, d_inner, d_state)
        # shapes by moving the inner axis to the end.
        A = self.A_log.to(dt.dtype)  # (d_inner, d_state), cast to activation dtype
        # dt: (B, T, d_inner) -> (B, T, d_inner, 1)
        A_bar = torch.exp(dt.unsqueeze(-1) * A)  # (B, T, d_inner, d_state)
        # B: (B, T, d_state) -> (B, T, 1, d_state); x: (B, T, d_inner, 1)
        B_bar = dt.unsqueeze(-1) * Bc.unsqueeze(-2)  # (B, T, d_inner, d_state)

        # The recurrence is diagonal per (inner, state) channel:
        #     h_t[c, n] = A_bar_t[c, n] * h_{t-1}[c, n] + B_bar_t[c, n] * x_t[c]
        # i.e. h_t = a_t * h_{t-1} + b_t with element-wise ``a_t = A_bar`` and
        # ``b_t = B_bar * x`` (broadcast over the inner channel).  We flatten the
        # two state axes ``(d_inner, d_state)`` into a single scan dimension
        # ``D = d_inner * d_state`` and run ONE associative scan:
        #
        #     a = A_bar.reshape(B, T, d_inner * d_state)
        #     b = (B_bar * xz.unsqueeze(-1)).reshape(B, T, d_inner * d_state)
        #     H = scan(a, b, h0)          # (B, T, d_inner * d_state)
        a = A_bar.reshape(B, T, d_inner * ds)
        b = (B_bar * xz.unsqueeze(-1)).reshape(B, T, d_inner * ds)
        h0 = xz.new_zeros(B, d_inner * ds)

        # Use EIGRN's fused Triton scan on CUDA (a memory-efficient drop-in for
        # ``parallel_scan`` with an explicit adjoint backward); fall back to the
        # pure-PyTorch ``parallel_scan`` reference otherwise.  Both compute the
        # exact same associative scan EIGRN itself uses.
        H = self.scan_fn(a, b, h0)  # (B, T, d_inner * d_state)
        H = H.reshape(B, T, d_inner, ds)

        # Output: y_t[c] = sum_n C_t[c, n] * H_t[c, n] + D[c] * x_t[c]
        y = (Cc.unsqueeze(-2) * H).sum(-1)  # (B, T, d_inner)
        y = y + self.D.to(dt.dtype) * xz
        h_last = H[:, -1].contiguous()  # (B, d_inner, d_state)
        return y, h_last

    # -- per-token deconvolution (for ``step`` decoding) ------------------ #
    def forward(self, x: Tensor) -> Tensor:
        """Whole-sequence forward: ``(B, T, d_model) -> (B, T, d_model)``."""
        y, _ = self.forward_with_state(x)
        return y

    def forward_with_state(self, x: Tensor) -> Tuple[Tensor, "MambaState"]:
        """Whole-sequence forward returning ``(y, resume_state)``.

        ``resume_state`` captures the SSM hidden state and conv history at the
        *final* position so a subsequent :meth:`step` continues exactly.
        """
        B, T, _ = x.shape
        z = self.norm(x)

        # Project input -> (xz, xz_gate) split along the 2*d_inner axis.
        proj = self.in_proj(z)  # (B, T, 2*d_inner)
        x_db, gate = proj.chunk(2, dim=-1)  # each (B, T, d_inner)

        # Causal depthwise conv over the time axis: (B, d_inner, T).
        conv = self.conv1d(x_db.transpose(1, 2))  # (B, d_inner, T + k - 1)
        conv = conv[..., :T].transpose(1, 2)  # strip the causal tail -> (B, T, d_inner)
        xz = F.silu(conv)

        y, h_last = self._scan_with_hidden(xz)  # (B, T, d_inner), (B, d_inner, d_state)

        out = self.out_proj(y * F.silu(gate))

        # Resume state: the SSM hidden after the final token and the last
        # ``kernel - 1`` pre-activation conv inputs (for causal conv continuity).
        k = self.conv1d.kernel_size[0]
        conv_state = x_db[:, -(k - 1) :].transpose(1, 2).contiguous()  # (B, d_inner, k-1)
        state = MambaState(h=h_last, conv_state=conv_state)
        return x + out, state

    def init_state(self, batch_size: int, device: torch.device) -> MambaState:
        """Fresh zeroed resume state for ``batch_size`` sequences."""
        k = self.conv1d.kernel_size[0]
        return MambaState(
            h=torch.zeros(batch_size, self.d_inner, self.d_state, device=device),
            conv_state=torch.zeros(batch_size, self.d_inner, k - 1, device=device),
        )

    def step(self, x: Tensor, state: MambaState) -> Tuple[Tensor, MambaState]:
        """Single-token forward ``(B, 1, d_model) -> (B, 1, d_model)`` (O(1) in T).

        ``x`` is one token (``T == 1``); ``state`` is the prior resume state.
        Reuses the causal conv history and SSM hidden state so decoding does not
        rescatter the full context.  Matches :meth:`forward_with_state` exactly.
        """
        B, T, _ = x.shape
        z = self.norm(x)
        proj = self.in_proj(z)  # (B, 1, 2*d_inner)
        x_db, gate = proj.chunk(2, dim=-1)  # each (B, 1, d_inner)

        # Evaluate the causal conv for the new token using the carried history.
        # Cross-correlation semantics of ``nn.Conv1d`` with ``padding=k-1``:
        #     out[t] = bias + sum_i w[i] * x[t - (k-1) + i]      (x[<0] == 0)
        # i.e. ``w[i]`` weights ``x[t-(k-1)+i]``, with ``w[0]`` on the oldest and
        # ``w[k-1]`` on the newest token.  ``hist = [x_{t-k+1}, ..., x_t]`` is
        # ordered oldest -> newest, so ``w[i]`` aligns with ``hist[i]`` directly.
        w = self.conv1d.weight  # (d_inner, 1, k)
        k = w.shape[-1]
        hist = torch.cat([state.conv_state, x_db.transpose(1, 2)], dim=-1)  # (B, d_inner, k)
        conv = (w.squeeze(1) * hist).sum(-1) + self.conv1d.bias  # (B, d_inner)
        xz = F.silu(conv.unsqueeze(1))  # (B, 1, d_inner)

        ds = self.d_state
        xz_proj = self.x_proj(xz)  # (B, 1, 2*ds + 1)
        dt = F.softplus(self.dt_proj(xz_proj)).clamp_min(_DT_EPS)  # (B, 1, d_inner)
        Bc = xz_proj[..., 1 : 1 + ds]   # (B, 1, ds)
        Cc = xz_proj[..., 1 + ds : 1 + 2 * ds]  # (B, 1, ds)

        A = self.A_log.to(dt.dtype)  # (d_inner, ds)
        A_bar = torch.exp(dt.unsqueeze(-1) * A)  # (B, 1, d_inner, ds)
        B_bar = dt.unsqueeze(-1) * Bc.unsqueeze(-2)  # (B, 1, d_inner, ds)

        # One recurrence step: h_t = A_bar * h_{t-1} + B_bar * x_t.
        h = A_bar * state.h.unsqueeze(1) + B_bar * xz.unsqueeze(-1)  # (B, 1, d_inner, ds)
        # Output y (B, 1, d_inner): C @ h summed over the state axis + D skip.
        y = (Cc.unsqueeze(-2) * h).sum(-1) + self.D.to(dt.dtype) * xz  # (B, 1, d_inner)

        out = self.out_proj(y * F.silu(gate))  # (B, 1, d_model)

        # New resume state: last hidden + shifted conv history.
        new_conv_state = hist[..., 1:].contiguous()  # drop oldest, keep newest k-1
        return x + out, MambaState(h=h.squeeze(1), conv_state=new_conv_state)


class Mamba2(nn.Module):
    """The full Mamba2 selective-SSM language model (M1 baseline).

    ``embed -> [MambaBlock] x n_layers -> RMSNorm -> tied head``.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 1024,
        n_layers: int = 21,
        d_state: int = 16,
        block_size: int = 2048,
        grad_checkpointing: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_state = d_state
        self.d_inner = 2 * d_model  # standard Mamba expansion
        self.block_size = block_size
        self.grad_checkpointing = grad_checkpointing

        self.embed = nn.Embedding(vocab_size, d_model)
        # Keep the tied head's logit magnitude sane at cold start (matches the
        # EIGRN / stage7 embedding init so untrained CE ~ log(V) rather than
        # exploding to ~700).
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)

        self.blocks = nn.ModuleList(
            [MambaBlock(d_model, d_state, self.d_inner) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)

        # Tied output head: decode against the input embedding matrix.
        self.head = None

    # -- helpers ----------------------------------------------------------- #
    def _embed_forward(self, ids: Tensor) -> Tensor:
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        x = self.embed(ids)  # (B, T, d_model)
        for block in self.blocks:
            # Recompute each block's activations during backward instead of
            # holding all 14 layers' intermediate ``(d_inner x d_state)`` scan
            # tensors simultaneously (otherwise the ``(2, 1024)`` forward OOMs).
            # Gated on grad-enabled (covers both training and prefill-with-grad);
            # under ``torch.no_grad()`` nothing needs saving, so we skip it.
            if self.grad_checkpointing and torch.is_grad_enabled():
                x = _checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.norm(x)

    def _logits_from_hidden(self, h: Tensor) -> Tensor:
        return F.linear(h, self.embed.weight)  # (B, T, V)

    # -- public interface -------------------------------------------------- #
    def forward_train(self, ids: Tensor, targets: Tensor) -> Tuple[Tensor, Dict]:
        """Training forward: returns ``(logits, aux)`` (aux is empty for Mamba)."""
        ids = ids.unsqueeze(0) if ids.dim() == 1 else ids
        logits = self.forward(ids)
        return logits, {}

    def forward(self, ids: Tensor) -> Tensor:
        """Whole-sequence forward returning ``(B, T, V)`` logits."""
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        x = self._embed_forward(ids)
        return self._logits_from_hidden(x)

    def prefill(self, ids: Tensor) -> Tuple[Tensor, List[MambaState]]:
        """Process a prompt and return ``(logits, states)`` for O(1) decoding.

        ``states`` is a per-layer :class:`MambaState` list capturing the SSM
        hidden state and conv history at the final position, so :meth:`step`
        continues autoregressively without rescattering the context.
        """
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        B = ids.shape[0]
        x = self.embed(ids)
        states: List[MambaState] = []
        for block in self.blocks:
            x, st = block.forward_with_state(x)
            st = st.detach()
            states.append(st)
        logits = self._logits_from_hidden(self.norm(x))
        return logits, states

    def step(
        self, token_id: Tensor, states: List[MambaState]
    ) -> Tuple[Tensor, List[MambaState]]:
        """Decode a single token given prior ``states`` (O(1) in context length).

        Runs one ``MambaBlock.step`` per layer, carrying the recurrence and conv
        history forward.  Returns ``(B, 1, V)`` logits and the advanced states.
        """
        if token_id.dim() == 1:
            token_id = token_id.unsqueeze(0)
        x = self.embed(token_id)  # (B, 1, d_model)
        new_states: List[MambaState] = []
        for block, st in zip(self.blocks, states):
            x, st = block.step(x, st)
            new_states.append(st.detach())
        logits = self._logits_from_hidden(self.norm(x))  # (B, 1, V)
        return logits, new_states

    def get_sparsity(self):
        """Mamba has no sparsity mask; return ``None`` to satisfy the contract."""
        return None
