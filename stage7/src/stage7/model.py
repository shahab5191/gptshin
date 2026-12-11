"""Context -> weight matrix -> MLP, for next-token prediction ("fast weights").

The model reads a context of T tokens, generates a weight matrix W from it via a
per-token outer-product contraction (the attention analogue), and uses W to
transform a single state vector through a deep MLP. The state starts at the last
token and is decoded into the next token at the end.

    context x = embed(tokens) + pos_embed            (B, T, C)
    h = x[:, -1]                                      (B, C)   the last token
    for each block l:
        A = tanh(gen_a(x))     (B, T, C)    per-token, signed
        B = tanh(gen_b(x))     (B, T, C)
        W = A^T @ B             (B, C, C)    contract over positions (rank <= T)
        h = MLP(h; W)           (B, C)       deep MLP, W added to each hidden weight
    logits = head(norm_f(h))                         (B, V)

The contraction A^T @ B = sum_t A_t (x) B_t is the "attention" trick transposed:
attention contracts over features (C) to get a T x T position matrix; this
contracts over positions (T) to get a C x C weight matrix. In the MLP we use the
factorized form (A^T (B h)) so the weight matrix is never materialised.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _act(name: str) -> nn.Module:
    return {"gelu": nn.GELU(), "relu": nn.ReLU(), "silu": nn.SiLU()}[name.lower()]


class Generator(nn.Module):
    """Per-token projection C -> C (optionally a small MLP)."""

    def __init__(self, dim: int, hidden: int, depth: int):
        super().__init__()
        layers: list[nn.Module] = []
        d = dim
        for i in range(depth):
            o = dim if i == depth - 1 else hidden
            layers.append(nn.Linear(d, o, bias=False))
            if i < depth - 1:
                layers.append(nn.GELU())
            d = o
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)   # (B, T, C) -> (B, T, C)


class Layer(nn.Module):
    """One block: context -> W, then W modulates a deep MLP over the state."""

    def __init__(self, embed_dim: int, inner: int, gen_hidden: int, gen_depth: int, act: str = "gelu"):
        super().__init__()
        self.inner = inner
        self.gen_a = Generator(embed_dim, gen_hidden, gen_depth)
        self.gen_b = Generator(embed_dim, gen_hidden, gen_depth)
        # Learned strength of the context injection. 0 -> this block starts as a
        # plain residual MLP, then learns how much to let the context rewire it.
        self.gate = nn.Parameter(torch.zeros(()))

        self.bases = nn.ModuleList(
            [nn.Linear(embed_dim, embed_dim, bias=False) for _ in range(inner)]
        )
        for base in self.bases:
            nn.init.zeros_(base.weight)
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(inner)])
        self.act = _act(act)

    def forward(self, context: Tensor, h: Tensor) -> Tensor:
        # context: (B, T, C), h: (B, C) -> h: (B, C)
        # L2-normalise each token's contribution so the outer-product sum over
        # T positions stays O(1) instead of blowing up (the earlier gradient
        # explosion came from this sum being unnormalised).
        A = F.normalize(torch.tanh(self.gen_a(context)), dim=-1)  # (B, T, C) unit-norm per pos
        B = F.normalize(torch.tanh(self.gen_b(context)), dim=-1)  # (B, T, C)
        inv_sqrt_t = context.shape[1] ** -0.5                     # 1 / sqrt(T)
        for i in range(self.inner):
            hn = self.norms[i](h)                              # (B, C)
            static = F.linear(hn, self.bases[i].weight)        # (B, C) learned
            scores = torch.einsum("btc,bc->bt", B, hn)         # (B, T): B_t . hn
            ctx = torch.einsum("btc,bt->bc", A, scores) * inv_sqrt_t  # (B, C): normalized
            h = h + self.act(static + self.gate * ctx)
        return h


class Model(nn.Module):
    block_size: int
    vocab_size: int
    embed_dim: int
    n_layers: int

    def __init__(
        self,
        block_size: int,
        vocab_size: int,
        embed_dim: int,
        n_layers: int,
        inner_layers: int,
        gen_hidden: int,
        gen_depth: int,
        act: str = "gelu",
    ):
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.n_layers = n_layers

        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(block_size, embed_dim)
        nn.init.normal_(self.embed.weight, std=embed_dim**-0.5)
        nn.init.normal_(self.pos_embed.weight, std=embed_dim**-0.5)

        self.layers = nn.ModuleList(
            [Layer(embed_dim, inner_layers, gen_hidden, gen_depth, act)
             for _ in range(n_layers)]
        )
        self.norm_f = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T) token ids -> logits (B, V)
        context = self.embed(x) + self.pos_embed.weight[: x.shape[1]]   # (B, T, C)
        h = context[:, -1]                                              # (B, C) last token
        for layer in self.layers:
            h = layer(context, h)
        return F.linear(self.norm_f(h), self.embed.weight)              # (B, V)

    @property
    def device(self):
        return next(self.parameters()).device
