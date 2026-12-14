"""Instrumented model analysis for the image-to-image diffusion refiner.

This module is separate from `refiner.py` so the training/sampling code stays
untouched. It reuses the exact `DiT` and `Diffusion` definitions but adds
*optional* instrumentation hooks: at every denoising step we can capture

  * attention maps (per layer, per head) over the 32x32 token grid,
  * the residual feature (token) sequences after each encoder layer,
  * the timestep embedding vector,
  * the final predicted clean image x0.

Everything is also collected into a single pass so the web app can stream
results step-by-step and draw live graphs.

Metrics: PSNR, SSIM (torch, cuda-friendly), and a simple Fourier/edge error
proxy in place of a full LPIPS VGG network (which would add a large dependency).

SSE-friendly building blocks live here; the HTTP layer lives in `serve.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from stage8.refiner import DiT, Diffusion


# --------------------------------------------------------------------------- #
# Image metric helpers (device-agnostic, no extra deps)
# --------------------------------------------------------------------------- #
def _to_01(x: Tensor) -> Tensor:
    return (x.clamp(-1, 1) + 1) / 2


def _as_b4(x: Tensor) -> Tensor:
    """Ensure a (C,H,W) or (B,C,H,W) tensor is (B,C,H,W)."""
    if x.dim() == 3:
        return x.unsqueeze(0)
    return x


def psnr(a: Tensor, b: Tensor) -> float:
    """Peak signal-to-noise ratio (dB) between two [-1,1] (or [0,1]) images."""
    a01, b01 = _to_01(a), _to_01(b)
    a01, b01 = _as_b4(a01), _as_b4(b01)
    mse = F.mse_loss(a01, b01).item()
    if mse == 0:
        return float("inf")
    return 10 * math.log10(1.0 / mse)


def ssim(a: Tensor, b: Tensor, window: int = 11) -> float:
    """Structural similarity (SSIM) between two [-1,1] C,H,W images.

    Uses a uniform 2D window (average pooling) so it runs on GPU without
    scipy/gaussian_kernel. Returns the mean over channels.
    """
    a01, b01 = _to_01(_as_b4(a)), _to_01(_as_b4(b))  # (1,C,H,W)

    def _mean(x: Tensor) -> Tensor:
        return F.avg_pool2d(x, window, stride=1, padding=window // 2)

    mu_a, mu_b = _mean(a01), _mean(b01)
    sig_a = _mean(a01 * a01) - mu_a * mu_a
    sig_b = _mean(b01 * b01) - mu_b * mu_b
    sig_ab = _mean(a01 * b01) - mu_a * mu_b

    c1, c2 = 0.01**2, 0.03**2
    num = (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (sig_a + sig_b + c2)
    return (num / den).mean().item()


def _gf(x: Tensor) -> Tensor:
    """Gaussian blur via separable avg-pool kernels (approximate)."""
    c = x.shape[1]
    k = torch.ones(c, 1, 3, 3, device=x.device, dtype=x.dtype) / 9.0
    return F.conv2d(x, k, padding=1, groups=c)


def lap_error(a: Tensor, b: Tensor) -> float:
    """Mean absolute error of Laplacian (high-frequency) responses.

    A cheap perceptual proxy: compares edge/sharpness structure, not raw pixels.
    """
    def lap(x: Tensor) -> Tensor:
        return _gf(_as_b4(x)) - _as_b4(x)

    return F.l1_loss(lap(_to_01(a)), lap(_to_01(b))).item()


# --------------------------------------------------------------------------- #
# Instrumented DiT + diffusion wrapper
# --------------------------------------------------------------------------- #
class InstrumentedDiT(DiT):
    """DiT whose forward pass optionally records activations + attention.

    `record=True` accumulates (per batch-element-broadcast copy of) the attn
    maps and intermediate token features into `self.capture`. The hooks read the
    raw nn.TransformerEncoderLayer internals via forward hooks so we don't need
    to reimplement the attention math.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.capture: dict = {}
        self._hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        """Attach forward hooks to every encoder layer's self_attn."""
        self._hook_handles = []
        for li, layer in enumerate(self.encoder.layers):
            attn = layer.self_attn

            def make_attn_hook(lidx):
                def hook(module, args, output):
                    # args[0] = query (B,N,E) for batch_first self-attention
                    q = args[0]
                    b, n, e = q.shape
                    nhead = module.num_heads
                    hd = e // nhead
                    # recompute attention logits/weights consistent with the module
                    q = q.reshape(b, n, nhead, hd).transpose(1, 2)
                    k = module._get_input_batch(q.shape[-2:], q.dtype) if False else None  # unused
                    # Simpler: re-run the projections explicitly.
                    Q = module.in_proj_weight[:e]
                    K = module.in_proj_weight[e : 2 * e]
                    V = module.in_proj_weight[2 * e :]
                    q_ = F.linear(args[0], Q, module.in_proj_bias[:e])
                    k_ = F.linear(args[0], K, module.in_proj_bias[e : 2 * e])
                    q_ = q_.reshape(b, n, nhead, hd).transpose(1, 2)
                    k_ = k_.reshape(b, n, nhead, hd).transpose(1, 2)
                    scale = float(hd) ** -0.5
                    logits = (q_ @ k_.transpose(-2, -1)) * scale  # (b, nhead, n, n)
                    attn = logits.softmax(dim=-1)
                    self.capture[f"attn_l{lidx}"] = attn.detach().cpu()
                    self.capture[f"attn_logits_l{lidx}"] = logits.detach().cpu()
                    return output

                return hook

            handle = attn.register_forward_hook(make_attn_hook(li))
            self._hook_handles.append(handle)

    def record_forward(self, x_t: Tensor, t: Tensor, coarse: Tensor) -> Tensor:
        """Run forward while capturing token features per layer.

        We reimplement `forward` manually here so we can intercept the token
        sequence between encoder layers (the hooks above also capture attn).
        """
        x = torch.cat([x_t, coarse], dim=1)
        tok = self.patch_proj(self._patchify(x))
        tok = tok + self.pos_embed.weight[: self.n_patches] + self.t_embed(t)[:, None, :]

        self.capture["t_embed"] = self.t_embed(t).detach().cpu()
        self.capture["input_tokens"] = tok.detach().cpu()

        # step through the encoder layers one by one to grab intermediate tokens
        h = tok
        src_mask = None
        # replicate nn.TransformerEncoder.forward and nn.TransformerEncoderLayer
        for i, mod in enumerate(self.encoder.layers):
            h = mod(h, src_mask=src_mask)
            self.capture[f"tokens_l{i}"] = h.detach().cpu()

        out = self.norm_out(h)
        self.capture["normed_tokens"] = out.detach().cpu()

        B = x_t.shape[0]
        g = self.grid
        h = out.reshape(B, g, g, self.embed_dim).permute(0, 3, 1, 2)
        return self.head(h)


# --------------------------------------------------------------------------- #
# Analysis run: full trajectory + instrumentation on the final step
# --------------------------------------------------------------------------- #
@dataclass
class StepRecord:
    step: int              # denoising index (0..n)
    timestep: int          # diffusion timestep t
    x0_pred: Tensor        # predicted clean image at this step (C,H,W)
    image: Tensor          # current noisy/denoised image x


@dataclass
class AnalysisResult:
    coarse: Tensor
    target: Tensor | None
    steps: list[StepRecord] = field(default_factory=list)


def run_analysis(
    model: InstrumentedDiT,
    diffusion: Diffusion,
    coarse: Tensor,
    target: Tensor | None = None,
    strength: float = 1.0,
    sampling_steps: int = 20,
    eta: float = 0.0,
    seed: int = 0,
    guidance_scale: float = 1.0,
    record_final_forward: bool = True,
) -> AnalysisResult:
    """Run the full denoising trajectory, recording every step.

    On the *last* denoising step the model runs with `record_forward` so
    attention maps / token features / t-embed get captured for visualization.
    `guidance_scale > 1` enables classifier-free guidance (requires the model
    to have been trained with conditioning dropout).
    """
    device = coarse.device
    B = coarse.shape[0]
    T = diffusion.timesteps
    alpha_bar = diffusion.alpha_bar.to(device)
    use_cfg = guidance_scale > 1.0
    zero_coarse = torch.zeros_like(coarse)

    g = torch.Generator(device=device).manual_seed(seed) if seed is not None else None

    def noise(shape):
        if g is not None:
            return torch.randn(shape, device=device, generator=g)
        return torch.randn(shape, device=device)

    result = AnalysisResult(coarse=coarse, target=target)

    t_start = max(1, min(T, int(strength * T)))
    if t_start >= T:
        x = noise(coarse.shape)
    else:
        t0 = torch.full((B,), t_start - 1, device=device, dtype=torch.long)
        x = diffusion.q_sample(coarse, t0, noise(coarse.shape))

    n = max(1, min(sampling_steps, t_start))
    times = torch.linspace(t_start - 1, 0, n + 1, device=device).long()
    times = torch.unique(times, sorted=True).flip(0)

    for i in range(len(times) - 1):
        t = times[i].item()
        s = times[i + 1].item()
        t_t = torch.full((B,), t, device=device, dtype=torch.long)

        if use_cfg:
            # classifier-free guidance: run conditional and unconditional, push
            # the prediction toward the conditional answer. Instrument the
            # conditional branch (with the real coarse) so attention maps are
            # meaningful.
            is_last = (i == len(times) - 2) and record_final_forward
            if is_last:
                x0_cond = model.record_forward(x, t_t, coarse)
            else:
                x0_cond = model(x, t_t, coarse)
            x0_uncond = model(x, t_t, zero_coarse)
            x0_pred = x0_uncond + guidance_scale * (x0_cond - x0_uncond)
        else:
            is_last = (i == len(times) - 2) and record_final_forward
            if is_last:
                x0_pred = model.record_forward(x, t_t, coarse)
            else:
                x0_pred = model(x, t_t, coarse)

        abar_t = alpha_bar[t]
        abar_s = alpha_bar[s]
        x0_pred_c = x0_pred.clamp(-1.0, 1.0)
        eps = (x - torch.sqrt(abar_t) * x0_pred_c) / torch.sqrt(1.0 - abar_t).clamp_min(1e-8)

        sigma = eta * torch.sqrt((1.0 - abar_s) / (1.0 - abar_t).clamp_min(1e-8)) * torch.sqrt(
            1.0 - abar_t / abar_s.clamp_min(1e-8)
        )
        x_next = torch.sqrt(abar_s) * x0_pred_c + torch.sqrt(
            1.0 - abar_s - sigma**2
        ).clamp_min(0.0) * eps
        if eta > 0.0 and s > 0:
            x_next = x_next + sigma * noise(x.shape)

        result.steps.append(StepRecord(step=i, timestep=t, x0_pred=x0_pred_c, image=x))
        x = x_next

    # final image is the last x
    result.final = x
    return result


# --------------------------------------------------------------------------- #
# Visualization computation (pure numpy/torch -> serializable dicts)
# --------------------------------------------------------------------------- #
def _norm_cpu(x: Tensor) -> np.ndarray:
    """Min-max normalize a tensor to [0,1] and return a numpy array."""
    m = x - x.min()
    d = x.max() - x.min()
    return (m / (d + 1e-8)).cpu().numpy()


def attention_maps(model: InstrumentedDiT) -> dict:
    """Average attention over heads per layer, reshaped to image (grid x grid).

    Returns {layer_key: {"mean": (g,g), "heads": [(g,g), ...]}} as plain lists.
    """
    out = {}
    g = model.grid
    for key, val in model.capture.items():
        if not key.startswith("attn_l"):
            continue
        attn = val[0].float()  # (nhead, n, n)
        nhead, n, _ = attn.shape
        # mean attention received per token (column mean = how much each token
        # is attended *to*, which highlights salient regions)
        recv = attn.mean(dim=0).mean(dim=0)  # (n,)
        recv_map = recv.reshape(g, g)
        # per-head maps: mean attention each head sends to each query token
        heads = attn.mean(dim=2).reshape(nhead, g, g)
        out[key] = {
            "mean": _norm_cpu(recv_map).tolist(),
            "heads": [_norm_cpu(h).tolist() for h in heads],
        }
    return out


def attention_diagnostics(model: InstrumentedDiT) -> dict:
    """Deeper per-head attention diagnostics for model analysis.

    For every attention layer, per head, report:

    - **shared-scale maps**: all heads normalized by a *single* shared scale so
      they can be compared directly. The scale is computed from the p2-p98
      percentile range (robust to outliers) and can be viewed in log space.
      Returns the raw un-scaled map plus the shared (vmin, vmax).
    - **entropy**: -sum_k p_k log p_k per head (nats). Max for uniform over N
      tokens is log(N); a head near that ceiling is "just diffusing" — it
      spreads attention nearly uniformly and carries little signal.
    - **logit stats**: the raw pre-softmax logit magnitudes (mean/max of the
      largest value per query). Tiny logits => softmax ~ uniform => an
      under-utilized head (its attention is essentially flat regardless of
      input).

    Returns a dict keyed by layer, each holding `heads` (list of dicts).
    """
    out = {}
    g = model.grid
    n_tokens = g * g
    log_nats = float(np.log(n_tokens))  # entropy ceiling (nats)

    for key, val in model.capture.items():
        if not key.startswith("attn_l") or key.startswith("attn_logits_"):
            continue
        lidx = key[len("attn_l"):]
        attn = val[0].float()  # (nhead, n, n)
        logits_key = f"attn_logits_l{lidx}"
        logits = model.capture.get(logits_key)
        logits = logits[0].float() if logits is not None else None  # (nhead, n, n)

        nhead, n, _ = attn.shape
        # per-head "attention received" map (column mean over queries -> n)
        recv = attn.mean(dim=2)  # (nhead, n) mean attention received per key
        recv_maps = recv.reshape(nhead, g, g)  # (nhead, g, g)

        # shared scale: p2-p98 percentile over ALL heads/layers is global, but
        # per-layer is what's asked: compute p2/p98 across all heads in THIS layer.
        flat = recv_maps.flatten()
        vmin = float(np.percentile(flat.numpy(), 2.0))
        vmax = float(np.percentile(flat.numpy(), 98.0))
        if vmax <= vmin:
            vmax = vmin + 1e-8

        heads = []
        for h in range(nhead):
            p = attn[h]  # (n, n)
            # entropy per query, then mean over queries -> per-head entropy
            eps = 1e-12
            H = -(p * torch.log(p + eps)).sum(dim=-1).mean().item()  # (nats)
            # logit stats (pre-softmax)
            lg = {}
            if logits is not None:
                lh = logits[h]  # (n, n)
                # max logit per query dominates the softmax argmax
                max_per_query = lh.max(dim=-1).values
                lg = {
                    "logit_mean": float(lh.mean()),
                    "logit_max_mean": float(max_per_query.mean()),
                    "logit_abs_mean": float(lh.abs().mean()),
                }
            heads.append({
                "head": h,
                "entropy": H,
                "entropy_norm": H / log_nats,   # 1.0 = perfectly uniform
                "map": recv_maps[h].numpy().tolist(),  # raw, un-scaled
                **lg,
            })

        out[lidx] = {
            "vmin": vmin,
            "vmax": vmax,
            "n_tokens": n_tokens,
            "entropy_max": log_nats,
            "heads": heads,
        }
    return out


def token_feature_maps(model: InstrumentedDiT) -> dict:
    """Project token features to 2D via PCA (3 components -> RGB image) per layer.

    Returns {layer_key: (g, g, 3) float list in [0,1]}.
    """
    out = {}
    for key, val in model.capture.items():
        if not (key.startswith("tokens_l") or key in ("normed_tokens", "input_tokens")):
            continue
        feat = val[0].float()  # (n, E)
        feat = feat - feat.mean(0, keepdim=True)
        _, _, V = torch.pca_lowrank(feat, q=3)
        proj = feat @ V  # (n, 3)
        g = int(round(feat.shape[0] ** 0.5))
        for c in range(3):
            pc = proj[:, c]
            proj[:, c] = (pc - pc.min()) / (pc.max() - pc.min() + 1e-8)
        out[key] = proj.reshape(g, g, 3).cpu().numpy().tolist()
    return out


def timestep_spectrum(model: InstrumentedDiT, diffusion: Diffusion) -> dict:
    """Diffusion schedule curves + the timestep embedding vector for the last step."""
    alpha_bar = diffusion.alpha_bar.numpy()
    res = {
        "alpha_bar": alpha_bar.tolist(),
        "sigma": (1.0 - alpha_bar).tolist(),
        "sqrt_alpha_bar": (alpha_bar ** 0.5).tolist(),
    }
    t_embed = model.capture.get("t_embed")
    if t_embed is not None:
        res["t_embed"] = t_embed[0].numpy().ravel()[:256].tolist()
    return res


def weight_stats(model: InstrumentedDiT) -> dict:
    """Per-parameter statistics for histograms / bar charts."""
    stats = []
    for name, p in model.named_parameters():
        if p.ndim < 1:
            continue
        w = p.detach().float().cpu()
        stats.append(
            {
                "name": name,
                "shape": list(p.shape),
                "mean": float(w.mean()),
                "std": float(w.std()),
                "abs_mean": float(w.abs().mean()),
                "min": float(w.min()),
                "max": float(w.max()),
                "numel": int(w.numel()),
            }
        )
    return {"params": stats}


def layer_contribution(model: InstrumentedDiT) -> dict:
    """Feature norm per layer + residual norm deltas between successive layers."""
    names = ["input_tokens"] + [f"tokens_l{i}" for i in range(len(model.encoder.layers))] + ["normed_tokens"]
    vals = {}
    for n in names:
        if n in model.capture:
            v = model.capture[n][0].float()
            vals[n] = float(v.norm(dim=-1).mean())

    layer_names = [n for n in names if n in vals]
    norms = [vals[n] for n in layer_names]
    deltas = []
    prev = None
    for n in layer_names:
        deltas.append(0.0 if prev is None else float(abs(vals[n] - prev)))
        prev = vals[n]
    return {"layer_names": layer_names, "feature_norms": norms, "norm_deltas": deltas}


def quality_curves(result: "AnalysisResult", target: Tensor) -> dict:
    """PSNR / SSIM / Laplacian-error of each step's x0_pred vs target."""
    out = {"step": [], "timestep": [], "psnr_x0": [], "ssim_x0": [], "lap_x0": []}
    for r in result.steps:
        out["step"].append(r.step)
        out["timestep"].append(r.timestep)
        out["psnr_x0"].append(psnr(r.x0_pred, target))
        out["ssim_x0"].append(ssim(r.x0_pred, target))
        out["lap_x0"].append(lap_error(r.x0_pred, target))
    return out
