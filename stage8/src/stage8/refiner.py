"""Image-to-image diffusion refiner (no text prompt).

The denoiser is a diffusion transformer (DiT) conditioned on the coarse
(downscaled) image via channel concatenation, so it learns p(sharp | coarse)
and can *invent* detail that was never in the coarse input -- the key property
regression/VAE refiners lack ("what is lost is lost").

Two pieces, cleanly separated:

1. `DiT` -- the network. A patch transformer that takes the 6-channel
   [noisy x_t (3) | coarse (3)] input plus a timestep, and predicts v (a blend
   of noise and clean image that denoises well at every noise level).
2. `Diffusion` -- the recipe. The noise schedule (beta/alpha), `q_sample`
   (forward noising), and `sample` (reverse denoising) with a `strength` dial
   (1.0 = pure noise / full generation, <1.0 = SDEdit from half-noised coarse).

Training (see refiner_train.py):

    t ~ U(0, T);  x_t = sqrt(abar_t) * target + sqrt(1-abar_t) * eps
    v = sqrt(abar_t) * eps - sqrt(1-abar_t) * target
    loss = MSE(DiT(x_t, t, coarse), v)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class TimestepEmbedding(nn.Module):
    """Map an integer timestep t to a vector via sinusoidal embedding + MLP.

    This is what lets one shared network handle every noise level: the scalar
    t is expanded into a high-dimensional vector (sin/cos at many frequencies)
    and projected into the token embedding space.
    """

    def __init__(self, dim: int = 256, out_dim: int = 384):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim)
        )

    def forward(self, t: Tensor) -> Tensor:
        """t: (B,) long -> sinusoidal (B, dim) -> MLP -> (B, out_dim)."""
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        )
        args = t[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class DiT(nn.Module):
    """Diffusion transformer denoiser: predicts v from (noisy x_t, t, coarse).

    The coarse condition is concatenated along channels with the noisy image, so
    the model sees 6 channels total. It predicts v = sqrt(abar_t)*eps -
    sqrt(1-abar_t)*x0, a blend that behaves like x0-prediction at high noise and
    epsilon-prediction at low noise, giving balanced training gradients.
    """

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        in_ch: int = 3,
        cond_ch: int = 3,
        embed_dim: int = 256,
        n_heads: int = 8,
        n_layers: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        t_dim: int = 256,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.out_ch = in_ch
        self.grid = img_size // patch_size
        self.n_patches = self.grid * self.grid
        total_ch = in_ch + cond_ch
        patch_dim = patch_size * patch_size * total_ch

        self.patch_proj = nn.Linear(patch_dim, embed_dim)
        self.pos_embed = nn.Embedding(self.n_patches, embed_dim)
        self.t_embed = TimestepEmbedding(t_dim, embed_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation=F.gelu,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)

        self.norm_out = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, patch_size * patch_size * in_ch)

        nn.init.normal_(self.pos_embed.weight, std=embed_dim**-0.5)
        # zero-init the head so a fresh model predicts zero noise (the correct
        # prior at high t where the input is mostly noise).
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _patchify(self, x: Tensor) -> Tensor:
        B, C, H, W = x.shape
        p, g = self.patch_size, H // self.patch_size
        return (
            x.reshape(B, C, g, p, g, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(B, g * g, C * p * p)
        )

    def _unpatchify(self, x: Tensor) -> Tensor:
        B, N, _ = x.shape
        C, p, g = self.out_ch, self.patch_size, self.grid
        return (
            x.reshape(B, g, g, C, p, p)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(B, C, self.img_size, self.img_size)
        )

    def forward(self, x_t: Tensor, t: Tensor, coarse: Tensor) -> Tensor:
        """Predict v = sqrt(abar_t)*eps - sqrt(1-abar_t)*x0, conditioned on coarse.

        args:
        - x_t: noisy image (B, in_ch, H, W)
        - t: timestep index (B,) long, in [0, T-1]
        - coarse: coarse guide (B, cond_ch, H, W)

        return:
        - predicted v (B, in_ch, H, W)
        """
        x = torch.cat([x_t, coarse], dim=1)  # (B, in_ch+cond_ch, H, W)
        tok = self.patch_proj(self._patchify(x))
        tok = (
            tok
            + self.pos_embed.weight[: self.n_patches]
            + self.t_embed(t)[:, None, :]
        )
        out = self.encoder(tok)
        return self._unpatchify(self.head(self.norm_out(out)))


class Diffusion:
    """DDPM noise schedule and reverse sampling (the recipe around the DiT)."""

    def __init__(
        self, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02
    ):
        self.timesteps = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = torch.cumprod(alphas, dim=0)  # (T,) cumulative products
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)

    def q_sample(self, x0: Tensor, t: Tensor, eps: Tensor) -> Tensor:
        """Forward noising: x_t = sqrt(abar_t) * x0 + sqrt(1-abar_t) * eps.

        args:
        - x0: clean image (B, C, H, W)
        - t: timestep index (B,) long, in [0, T-1]
        - eps: noise (B, C, H, W) ~ N(0, 1)

        return:
        - noisy image x_t (B, C, H, W)
        """
        sqrt_abar = self.sqrt_alpha_bar.to(x0.device)[t].reshape(-1, 1, 1, 1)
        sqrt_1m = self.sqrt_one_minus_alpha_bar.to(x0.device)[t].reshape(-1, 1, 1, 1)
        return sqrt_abar * x0 + sqrt_1m * eps

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        coarse: Tensor,
        strength: float = 1.0,
        sampling_steps: int = 100,
        eta: float = 0.0,
        seed: int | None = None,
    ) -> Tensor:
        """Reverse denoising: noise -> sharp image, guided by `coarse` each step.

        DDIM sampling: instead of visiting all T timesteps, we visit
        `sampling_steps` of them (uniformly spaced), each producing a model call.
        `eta=0` is deterministic DDIM; `eta=1` recovers DDPM (adds noise).

        args:
        - model: the DiT denoiser
        - coarse: coarse guide (B, C, H, W)
        - strength: 1.0 = start from pure noise; <1.0 = start from half-noised
          coarse (SDEdit). Lower = stay closer to the input.
        - sampling_steps: number of denoising steps (model calls)
        - eta: 0 = deterministic DDIM, 1 = DDPM
        - seed: optional RNG seed for reproducibility

        return:
        - generated sharp image (B, C, H, W) in [-1, 1]
        """
        device = coarse.device
        B = coarse.shape[0]
        T = self.timesteps
        alpha_bar = self.alpha_bar.to(device)

        g = torch.Generator(device=device).manual_seed(seed) if seed is not None else None

        def noise(shape):
            if g is not None:
                return torch.randn(shape, device=device, generator=g)
            return torch.randn(shape, device=device)

        # 1) starting point: pure noise (strength=1) or half-noised coarse
        t_start = max(1, min(T, int(strength * T)))
        if t_start >= T:
            x = noise(coarse.shape)
        else:
            t0 = torch.full((B,), t_start - 1, device=device, dtype=torch.long)
            x = self.q_sample(coarse, t0, noise(coarse.shape))

        # 2) timesteps to visit, descending from t_start-1 down to 0
        n = max(1, min(sampling_steps, t_start))
        times = torch.linspace(t_start - 1, 0, n + 1, device=device).long()
        times = torch.unique(times, sorted=True).flip(0)  # strictly descending

        # 3) reverse loop (v-prediction DDIM): predict v, recover x0 and noise
        for i in range(len(times) - 1):
            t = times[i].item()
            s = times[i + 1].item()
            t_t = torch.full((B,), t, device=device, dtype=torch.long)
            v_pred = model(x, t_t, coarse)  # v = sqrt(abar_t)*eps - sqrt(1-abar_t)*x0

            abar_t = alpha_bar[t]
            abar_s = alpha_bar[s]
            # recover the clean image and the noise from v
            x0_pred = torch.sqrt(abar_t) * x - torch.sqrt(1.0 - abar_t) * v_pred
            eps = torch.sqrt(abar_t) * v_pred + torch.sqrt(1.0 - abar_t) * x
            x0_pred = x0_pred.clamp(-1.0, 1.0)

            # DDIM noise scale (0 when eta=0, DDPM noise when eta=1)
            sigma = (
                eta
                * torch.sqrt((1.0 - abar_s) / (1.0 - abar_t).clamp_min(1e-8))
                * torch.sqrt(1.0 - abar_t / abar_s.clamp_min(1e-8))
            )
            x = (
                torch.sqrt(abar_s) * x0_pred
                + torch.sqrt(1.0 - abar_s - sigma**2).clamp_min(0.0) * eps
            )
            if eta > 0.0 and s > 0:
                x = x + sigma * noise(x.shape)

        return x
