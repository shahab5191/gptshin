"""Multi-step patch-transformer refiner with per-pixel uncertainty.

The image is refined over `n_steps` passes: at each step the model (conditioned
on the step index `t`) predicts a mean `mu` and a per-pixel log-variance
`logvar`, and the mean is fed back as the next step's input, progressively
sharpening. Trained unrolled -- the Gaussian NLL is summed over the steps -- so
the model learns to move one sharpness level per step. At inference the mean is
used across steps and the final variance enables temperature sampling:

    sample = mu_final + T * sigma_final * eps,   eps ~ N(0,1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RefinerTransformer(nn.Module):
    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        in_ch: int = 3,
        out_ch: int = 3,
        embed_dim: int = 256,
        n_heads: int = 8,
        n_layers: int = 8,
        mlp_ratio: float = 4.0,
        n_steps: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.out_ch = out_ch
        self.grid = img_size // patch_size
        self.n_patches = self.grid * self.grid
        patch_dim = patch_size * patch_size * in_ch

        self.patch_proj = nn.Linear(patch_dim, embed_dim)
        self.pos_embed = nn.Embedding(self.n_patches, embed_dim)
        self.step_embed = nn.Embedding(n_steps, embed_dim)  # refinement step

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
        # two channels per pixel: residual mean + log-variance
        self.head = nn.Linear(embed_dim, 2 * patch_size * patch_size * out_ch)
        nn.init.normal_(self.pos_embed.weight, std=embed_dim**-0.5)
        nn.init.normal_(self.step_embed.weight, std=embed_dim**-0.5)
        # zero-init: starts at mu = input (identity) and logvar = 0 (sigma = 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _patchify(self, x: Tensor) -> Tensor:
        # (B, C, H, W) -> (B, N, C*p*p)
        B, C, H, W = x.shape
        p, g = self.patch_size, H // self.patch_size
        x = (
            x.reshape(B, C, g, p, g, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(B, g * g, C * p * p)
        )
        return x

    def _unpatchify(self, x: Tensor) -> Tensor:
        # (B, N, C*p*p) -> (B, C, H, W)
        B, N, _ = x.shape
        C, p, g = self.out_ch, self.patch_size, self.grid
        x = (
            x.reshape(B, g, g, C, p, p)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(B, C, self.img_size, self.img_size)
        )
        return x

    def forward(self, x: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        # x: (B, C, H, W), t: (B,) step index ->
        # (mu, logvar), each (B, C, H, W)
        tok = self.patch_proj(self._patchify(x))
        tok = (
            tok
            + self.pos_embed.weight[: self.n_patches]
            + self.step_embed(t)[:, None, :]
        )
        out = self.encoder(tok)
        h = self.head(self.norm_out(out))  # (B, N, 2 * C*p*p)
        half = self.patch_size * self.patch_size * self.out_ch
        mu_detail = self._unpatchify(h[..., :half])  # (B, C, H, W)
        logvar = self._unpatchify(h[..., half:])  # (B, C, H, W)
        return x + mu_detail, logvar
