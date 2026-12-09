"""Next-frame generator: a ViT-style transformer that regresses pixel values.

Input (a stack of K context frames) is tiled into non-overlapping 8x8 pixel
patches. Each patch is flattened and linearly projected to the embedding dim --
there is NO learned vocabulary and NO VQ; everything is continuous. On top of
the patch projection we add two learned embeddings:

    patch position embedding   - one vector per spatial patch location (shared
                                 across frames, i.e. it lives in image coords)
    frame number embedding     - one vector per frame index in the context stack

The token sequence (K * num_patches tokens) goes through a standard multi-head
self-attention encoder. A set of output-query tokens (one per spatial position of
the *next* frame, reusing the patch position embedding) cross-attends to the
encoder memory in a decoder, and a linear head turns each query into an 8x8x3
block of pixel values. Reassembling the blocks yields the small-resolution next
frame -- predicted pixels directly, not patches/tokens.

    x  = patch_proj(patches) + pos_embed + frame_embed     (B, K*N, D)
    mem = TransformerEncoder(x)                            (B, K*N, D)
    q   = pos_embed                                       (B, N, D)   queries
    out = TransformerDecoder(q, mem)                      (B, N, D)
    img = last_frame + head(out).reshape(B, C, H, W)      residual next frame

The head predicts a *residual* (delta) added to the last context frame, so the
model can default to "copy the last frame" and only learn the motion.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Generator(nn.Module):
    img_size: int
    patch_size: int
    in_channels: int
    embed_dim: int
    n_context_frames: int

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 256,
        n_heads: int = 8,
        n_encoder_layers: int = 8,
        n_decoder_layers: int = 4,
        mlp_ratio: float = 4.0,
        n_context_frames: int = 4,
        max_frames: int = 32,
        dropout: float = 0.0,
        residual: bool = False,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.n_context_frames = n_context_frames
        self.residual = residual
        self.grid = img_size // patch_size              # patches per side
        self.n_patches = self.grid * self.grid           # tokens per frame
        patch_dim = patch_size * patch_size * in_channels

        # Continuous patch projection (no vocab).
        self.patch_proj = nn.Linear(patch_dim, embed_dim)

        # Patch position embedding (shared by input and output positions).
        self.pos_embed = nn.Embedding(self.n_patches, embed_dim)
        # Frame number embedding (absolute index within the context stack).
        self.frame_embed = nn.Embedding(max_frames, embed_dim)
        nn.init.normal_(self.pos_embed.weight, std=embed_dim**-0.5)
        nn.init.normal_(self.frame_embed.weight, std=embed_dim**-0.5)

        ff = int(embed_dim * mlp_ratio)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=ff,
            dropout=dropout,
            activation=F.gelu,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, n_encoder_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=ff,
            dropout=dropout,
            activation=F.gelu,
            batch_first=True,
            norm_first=True,
        )
        # Non-autoregressive: each query predicts its own pixel block in parallel,
        # so no causal mask is applied (full self- and cross-attention).
        self.decoder = nn.TransformerDecoder(dec_layer, n_decoder_layers)

        self.norm_out = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, patch_dim)
        if residual:
            # Near-copy start, but NOT zero: a zero head blocks the gradient to
            # the encoder/decoder at init. Small random keeps delta ~ 0 while
            # letting gradients flow through immediately.
            nn.init.normal_(self.head.weight, std=0.01)
            nn.init.zeros_(self.head.bias)

    def _patchify(self, frames: Tensor) -> Tensor:
        # (B, K, C, H, W) -> (B, K, N, C*p*p)
        B, K, C, H, W = frames.shape
        p = self.patch_size
        g = H // p
        x = frames.reshape(B, K, C, g, p, g, p)
        x = x.permute(0, 1, 3, 5, 2, 4, 6)        # (B, K, g, g, C, p, p)
        return x.reshape(B, K, g * g, C * p * p)

    def _unpatchify(self, x: Tensor) -> Tensor:
        # (B, N, C*p*p) -> (B, C, H, W)
        B, N, _ = x.shape
        C = self.in_channels
        p = self.patch_size
        g = self.grid
        x = x.reshape(B, g, g, C, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5)           # (B, C, g, p, g, p)
        return x.reshape(B, C, self.img_size, self.img_size)

    def forward(self, frames: Tensor) -> Tensor:
        # frames: (B, K, C, H, W) -> next frame (B, C, H, W)
        B, K, C, H, W = frames.shape
        N = self.n_patches
        x = self._patchify(frames)                 # (B, K, N, C*p*p)
        x = self.patch_proj(x)                     # (B, K, N, D)

        pos = self.pos_embed.weight[:N]            # (N, D)
        fr = self.frame_embed.weight[:K]           # (K, D)
        x = x + pos[None, None] + fr[None, :, None]

        mem = self.encoder(x.reshape(B, K * N, self.embed_dim))   # (B, K*N, D)

        q = pos[None].expand(B, N, self.embed_dim)                # (B, N, D)
        q = self.decoder(q, mem)                                  # (B, N, D)
        out = self._unpatchify(self.head(self.norm_out(q)))       # (B, C, H, W)
        if self.residual:
            return frames[:, -1] + out                            # residual next frame
        return out                                                # absolute next frame

    @property
    def device(self):
        return next(self.parameters()).device
