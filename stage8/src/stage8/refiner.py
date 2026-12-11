"""Image-to-image diffusion refiner (no text prompt).

The denoiser is a diffusion transformer (DiT) conditioned on the coarse
(downscaled) image via channel concatenation, so it learns p(sharp | coarse)
and can *invent* detail that was never in the coarse input -- the key property
regression/VAE refiners lack ("what is lost is lost").

Two pieces, cleanly separated:

1. `DiT` -- the network. A patch transformer that takes the 6-channel
   [noisy x_t (3) | coarse (3)] input plus a timestep, and predicts the detail
   delta = x0 - coarse (residual prediction: the model only generates the new
   high-frequency detail, anchored to the coarse). A conv upsampling head
   decodes tokens back to pixels.
2. `Diffusion` -- the recipe. A cosine noise schedule, `q_sample` (forward
   noising), and `sample` (reverse denoising) with a `strength` dial
   (1.0 = pure noise / full generation, <1.0 = SDEdit from half-noised coarse).

Training (see refiner_train.py):

    t ~ U(0, T);  x_t = sqrt(abar_t) * target + sqrt(1-abar_t) * eps
    loss = min(1, SNR_t) * MSE(DiT(x_t, t, coarse), target - coarse)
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
    """Diffusion transformer denoiser: predicts the detail delta = x0 - coarse.

    The coarse condition is concatenated along channels with the noisy image, so
    the model sees 6 channels total. It predicts the residual detail (the
    high-frequency content the coarse is missing) rather than the full image, so
    it only has to learn the new sharp detail -- reducing hallucinated synthesis
    of structure that should simply match the coarse. This is well-conditioned at
    every noise level (the target is always the full detail signal).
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
        self.embed_dim = embed_dim
        self.grid = img_size // patch_size
        self.n_patches = self.grid * self.grid
        total_ch = in_ch + cond_ch
        patch_dim = patch_size * patch_size * total_ch

        self.patch_proj = nn.Linear(patch_dim, embed_dim)
        self.pos_embed = nn.Embedding(self.n_patches, embed_dim)
        self.t_embed = TimestepEmbedding(t_dim, embed_dim)

        encoder_ff_size = int(embed_dim * mlp_ratio)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=encoder_ff_size,
            dropout=dropout,
            activation=F.gelu,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)

        self.norm_out = nn.LayerNorm(embed_dim)

        # Convolutional upsampling decoder head. Instead of a linear head that
        # emits each patch's pixels in isolation (which leaves seams at patch
        # boundaries), reshape the tokens into a spatial (grid x grid) feature
        # map and grow it to full image resolution with overlapping conv kernels.
        # Overlap means adjacent pixels are computed from shared features, so the
        # patch grid dissolves and no blocky seams can form. This is the same
        # "conv writes the pixels" pattern modern DiTs (SD3/Flux) use.
        self.head = self._make_upsample_head(embed_dim, in_ch, patch_size)

        nn.init.normal_(self.pos_embed.weight, std=embed_dim**-0.5)
        # zero-init the final conv so a fresh model predicts zero (correct prior
        # at high t where the input is mostly noise).
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def _make_upsample_head(embed_dim: int, out_ch: int, patch_size: int) -> nn.Sequential:
        """Build the conv upsampling decoder: (grid x grid x embed) -> (out_ch, H, W).

        The number of upsampling blocks depends on the patch size (each block
        doubles spatial resolution), so any patch_size is supported.
        """
        n_ups = 0
        while patch_size > 1:
            patch_size //= 2
            n_ups += 1

        layers: list[nn.Module] = []
        channels = embed_dim
        for _ in range(n_ups):
            out_c = max(out_ch * 16, channels // 2)
            layers.append(
                nn.ConvTranspose2d(channels, out_c, kernel_size=3, stride=2, padding=1, output_padding=1)
            )
            layers.append(nn.SiLU())
            layers.append(nn.Conv2d(out_c, out_c, kernel_size=3, padding=1))
            layers.append(nn.SiLU())
            channels = out_c
        # final projection to the target channel count
        layers.append(nn.Conv2d(channels, out_ch, kernel_size=3, padding=1))
        return nn.Sequential(*layers)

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
        """Predict the detail delta = x0 - coarse, conditioned on the coarse image.

        args:
        - x_t: noisy image (B, in_ch, H, W)
        - t: timestep index (B,) long, in [0, T-1]
        - coarse: coarse guide (B, cond_ch, H, W)

        return:
        - predicted detail delta (B, in_ch, H, W); x0 = coarse + delta
        """
        x = torch.cat([x_t, coarse], dim=1)  # (B, in_ch+cond_ch, H, W)
        tok = self.patch_proj(self._patchify(x))
        tok = (
            tok + self.pos_embed.weight[: self.n_patches] + self.t_embed(t)[:, None, :]
        )
        out = self.encoder(tok)
        h = self.norm_out(out)  # (B, N, embed_dim)
        # reshape token features into a spatial grid and upsample to image size
        B = x_t.shape[0]
        h = h.reshape(B, self.grid, self.grid, self.embed_dim).permute(0, 3, 1, 2)
        return self.head(h)  # (B, in_ch, img_size, img_size)


class Diffusion:
    """DDPM noise schedule and reverse sampling (the recipe around the DiT).

    Uses a cosine alpha-bar schedule (Nichol & Dhariwal 2021): compared to a
    linear beta schedule, it spreads more timesteps through the low-noise
    regime, so the model is trained much more at the fine-detail levels that a
    linear schedule under-serves (the cause of noisy/grainy output).
    """

    def __init__(
        self, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02
    ):
        self.timesteps = timesteps

        # cosine alpha_bar schedule
        s = 0.008
        steps = torch.arange(timesteps + 1, dtype=torch.float32)
        alpha_bar = torch.cos((steps / timesteps + s) / (1 + s) * (torch.pi / 2)) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]  # normalize so abar[0] = 1
        self.alpha_bar = alpha_bar[1:].clip(0.0, 1.0 - 1e-4)  # (T,) abar_t for t=0..T-1

        # recover per-step alphas and betas from the cumulative products
        alphas = self.alpha_bar[1:] / self.alpha_bar[:-1].clamp_min(1e-8)
        alphas = torch.cat([self.alpha_bar[:1], alphas])  # alpha_0 = abar_0
        self.alphas = alphas.clamp(0.0, 1.0 - 1e-4)
        self.betas = 1.0 - self.alphas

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
        guidance_scale: float = 1.0,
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
        - guidance_scale: classifier-free guidance strength. >1 amplifies the
          coarse condition (only trained if COND_DROPOUT > 0): the model is run
          with and without the coarse, and the result is pushed away from the
          unconditional answer toward the conditional one, anchoring the output
          to the guide.

        return:
        - generated sharp image (B, C, H, W) in [-1, 1]
        """
        device = coarse.device
        B = coarse.shape[0]
        T = self.timesteps
        alpha_bar = self.alpha_bar.to(device)

        g = (
            torch.Generator(device=device).manual_seed(seed)
            if seed is not None
            else None
        )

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

        # 3) reverse loop (residual x0-prediction DDIM): predict detail delta,
        #    reconstruct the clean image as coarse + delta, then denoise
        use_cfg = guidance_scale > 1.0
        zero_coarse = torch.zeros_like(coarse)
        for i in range(len(times) - 1):
            t = times[i].item()
            s = times[i + 1].item()
            t_t = torch.full((B,), t, device=device, dtype=torch.long)

            if use_cfg:
                # classifier-free guidance: run conditional and unconditional,
                # push the prediction toward the conditional answer.
                delta_cond = model(x, t_t, coarse)
                delta_uncond = model(x, t_t, zero_coarse)
                delta_pred = delta_uncond + guidance_scale * (delta_cond - delta_uncond)
            else:
                delta_pred = model(x, t_t, coarse)  # predicted detail (B, C, H, W)

            x0_pred = (coarse + delta_pred).clamp(-1.0, 1.0)

            abar_t = alpha_bar[t]
            abar_s = alpha_bar[s]
            # recover the noise implied by the clean-image prediction
            eps = (x - torch.sqrt(abar_t) * x0_pred) / torch.sqrt(1.0 - abar_t).clamp_min(1e-8)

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
