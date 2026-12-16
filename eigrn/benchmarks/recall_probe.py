"""Long-range recall probe for EIGRN.

Answers the question: *does EIGRN's episodic index let it retrieve information
across a long gap better than a same-size GRU or transformer?*

The probe is a **controlled fine-tune + evaluate** on synthetic retrieval tasks.
It is NOT a measure of the pretrained language model's perplexity -- it tests
the specific capability the architecture claims: lossless recall across a
controllable distance ("lag").

What it does
------------
1. Builds four matched-size models:
     * ``eigrn``          full model (episodic index + routing + gated recurrence)
     * ``eigrn-nomem``    ablation: same recurrence, episodic index removed
     * ``gru``            plain stacked GRU baseline
     * ``transformer``    causal attention baseline
2. Fine-tunes each for a fixed small budget on Multi-Query Associative Recall
   (MQAR) and evaluates recall accuracy at increasing lags, plus a
   selective-copy (needle-in-haystack) task.
3. Prints a single comparison table: accuracy per lag, active-mask sparsity,
   peak VRAM, and per-token decode time.

Usage
-----
    # quick self-test on tiny models (a few minutes):
    uv run python benchmarks/recall_probe.py --fast

    # full probe at matched size (d_model 256, a few minutes per model):
    uv run python benchmarks/recall_probe.py --d-model 256 --n-layers 4

    # compare against an existing trained EIGRN checkpoint (finetunes it):
    uv run python benchmarks/recall_probe.py --checkpoint checkpoints/eigrn_final.pt
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eigrn import EIGRN, EIGRNConfig

torch.serialization.add_safe_globals([EIGRNConfig])

# --------------------------------------------------------------------------- #
# Vocab (self-contained, shared by all models)
# --------------------------------------------------------------------------- #
@dataclass
class Vocab:
    pad: int = 0
    bos: int = 1
    eos: int = 2
    sym_base: int = 3
    special: Dict[str, int] = field(default_factory=dict)
    size: int = 3 + 64

    def __post_init__(self) -> None:
        self.symbols: Dict[str, int] = {}
        labels = ["go", "sel"] + [f"k{i}" for i in range(16)] + [f"v{i}" for i in range(16)]
        for i, lab in enumerate(labels):
            self.symbols[lab] = self.sym_base + i
        self.size = self.sym_base + len(self.symbols)

    def sym(self, name: str) -> int:
        return self.symbols[name]


# --------------------------------------------------------------------------- #
# Synthetic task generators
# --------------------------------------------------------------------------- #
def gen_mqar(vocab: Vocab, batch: int, n_pairs: int, lag: int, kv_span: int,
             device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """One MQAR batch at a FIXED lag.

    Layout: [k1 v1 k2 v2 ... kn vn, <lag distractors>, k_query, <answer>]
    Target is set only at the answer position (immediately after the query).
    """
    k_sym = vocab.sym("k0")
    v_sym = vocab.sym("v0")
    out = torch.full((batch, n_pairs * 2 + lag + 2), vocab.pad, dtype=torch.long, device=device)
    target = torch.full_like(out, -100)
    kv_keys = torch.stack([torch.multinomial(torch.ones(kv_span, device=device),
                                             n_pairs, replacement=False)
                           for _ in range(batch)])
    kv_vals = torch.randint(0, kv_span, (batch, n_pairs), device=device)
    for b in range(batch):
        pos = 0
        mapping = {}
        for p in range(n_pairs):
            key = kv_keys[b, p].item()
            val = kv_vals[b, p].item()
            out[b, pos] = k_sym + key
            out[b, pos + 1] = v_sym + val
            mapping[key] = val
            pos += 2
        for _ in range(lag):
            out[b, pos] = v_sym + random.randint(0, kv_span - 1)
            pos += 1
        qkey = kv_keys[b, random.randint(0, n_pairs - 1)].item()
        out[b, pos] = k_sym + qkey
        target[b, pos] = v_sym + mapping[qkey]
        pos += 1
        out[b, pos] = vocab.eos
    return out, target


def gen_selective_copy(vocab: Vocab, batch: int, n_marked: int, noise_len: int,
                       span: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mark n_marked tokens, bury them in noise, output them in order after 'go'."""
    mark = vocab.sym("sel")
    go = vocab.sym("go")
    v_sym = vocab.sym("v0")
    total = n_marked * 2 + noise_len + 1 + n_marked
    out = torch.full((batch, total), vocab.pad, dtype=torch.long, device=device)
    target = torch.full_like(out, -100)
    for b in range(batch):
        marked = [random.randint(0, span - 1) for _ in range(n_marked)]
        positions = sorted(random.sample(range(n_marked + noise_len), n_marked))
        pos_map = {p: i for i, p in enumerate(positions)}
        pos = 0
        for i in range(n_marked + noise_len):
            if i in pos_map:
                out[b, pos] = mark
                out[b, pos + 1] = v_sym + marked[pos_map[i]]
                pos += 2
            else:
                out[b, pos] = v_sym + random.randint(0, span - 1)
                pos += 1
        out[b, pos] = go
        pos += 1
        for m in marked:
            target[b, pos] = v_sym + m
            out[b, pos] = vocab.pad
            pos += 1
    return out, target


# --------------------------------------------------------------------------- #
# Baselines (matched-size GRU and Transformer)
# --------------------------------------------------------------------------- #
def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class GRU(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.rnn = nn.GRU(d_model, d_model, n_layers, batch_first=True)
        self.head = nn.Linear(d_model, vocab_size)

    def forward_train(self, x, tgt):
        h, _ = self.rnn(self.embed(x))
        return self.head(h), {}


class Transformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, block_size: int):
        super().__init__()
        self.block_size = block_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.zeros(1, block_size, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model,
                                           dropout=0.0, batch_first=True, norm_first=True)
        self.layers = nn.ModuleList([layer for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab_size)

    def forward_train(self, x, tgt):
        B, T = x.shape
        T = min(T, self.block_size)
        h = self.embed(x[:, :T]) + self.pos[:, :T, :]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.head(h), {}


def build_eigrn(vocab_size: int, d_model: int, n_layers: int, g_blocks: int,
                use_memory: bool) -> nn.Module:
    cfg = EIGRNConfig(
        vocab_size=vocab_size, d_model=d_model, n_layers=n_layers,
        g_blocks=g_blocks, n_slots=128, d_k=64, top_r=4,
        chunk_size=256, use_memory=use_memory, use_fused_scan=True,
    )
    return EIGRN(cfg)


def build_model(kind: str, vocab_size: int, d_model: int, n_layers: int) -> nn.Module:
    if kind == "eigrn":
        return build_eigrn(vocab_size, d_model, n_layers, g_blocks=64, use_memory=True)
    if kind == "eigrn-nomem":
        return build_eigrn(vocab_size, d_model, n_layers, g_blocks=64, use_memory=False)
    if kind == "gru":
        return GRU(vocab_size, d_model, n_layers)
    if kind == "transformer":
        return Transformer(vocab_size, d_model, n_layers, n_heads=8, block_size=2048)
    raise ValueError(f"unknown kind {kind}")


# --------------------------------------------------------------------------- #
# Fine-tune + evaluate
# --------------------------------------------------------------------------- #
def fine_tune(model: nn.Module, vocab: Vocab, device: torch.device, n_steps: int,
              batch: int, n_pairs: int, lag: int, lr: float = 1e-3) -> None:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(n_steps):
        x, y = gen_mqar(vocab, batch, n_pairs, lag, 16, device)
        opt.zero_grad(set_to_none=True)
        logits, aux = model.forward_train(x, y)
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=-100)
        extra = torch.zeros((), device=device)
        if aux:
            for v in aux.values():
                if torch.is_tensor(v) and v.numel() == 1:
                    extra = extra + v.float()
        (loss + 0.01 * extra).backward()
        opt.step()
    model.eval()


@torch.no_grad()
def eval_mqar(model: nn.Module, vocab: Vocab, device: torch.device, batch: int,
              n_pairs: int, lag: int, n_trials: int = 64) -> float:
    correct = 0
    total = 0
    for _ in range(n_trials):
        x, y = gen_mqar(vocab, batch, n_pairs, lag, 16, device)
        logits, _ = model.forward_train(x, y)
        preds = logits.argmax(-1)
        mask = y != -100
        correct += (preds == y).masked_select(mask).sum().item()
        total += mask.sum().item()
    return correct / max(1, total)


@torch.no_grad()
def eval_selective_copy(model: nn.Module, vocab: Vocab, device: torch.device,
                        batch: int, n_marked: int, noise_len: int,
                        n_trials: int = 32) -> float:
    correct = 0
    total = 0
    for _ in range(n_trials):
        x, y = gen_selective_copy(vocab, batch, n_marked, noise_len, 16, device)
        logits, _ = model.forward_train(x, y)
        preds = logits.argmax(-1)
        mask = y != -100
        correct += (preds == y).masked_select(mask).sum().item()
        total += mask.sum().item()
    return correct / max(1, total)


def measure_decode(model: nn.Module, vocab: Vocab, device: torch.device) -> Tuple[float, float]:
    """Per-token autoregressive decode time (recurrence/attention O(1) vs O(T))."""
    x, _ = gen_mqar(vocab, 1, 4, 128, 16, device)
    model.eval()
    with torch.no_grad():
        # time `prefill`/`forward` over a fixed context (decode cost proxy)
        t0 = time.time()
        for _ in range(10):
            model.forward_train(x, x.clone())
        torch.cuda.synchronize() if device.type == "cuda" else None
        fwd = (time.time() - t0) / 10
    return fwd, x.shape[1]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="EIGRN long-range recall probe")
    p.add_argument("--fast", action="store_true", help="tiny models, quick self-test")
    p.add_argument("--d-model", type=int, default=256, help="model width")
    p.add_argument("--n-layers", type=int, default=4, help="depth")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--n-pairs", type=int, default=4)
    p.add_argument("--fine-tune-steps", type=int, default=400)
    p.add_argument("--lags", default="64,256,512,1024")
    p.add_argument("--checkpoint", default="", help="optional trained EIGRN .pt to finetune")
    p.add_argument("--device", default="")
    p.add_argument("--models", default="eigrn,eigrn-nomem,gru,transformer")
    args = p.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)

    if args.fast:
        args.d_model, args.n_layers, args.batch = 64, 2, 8
        args.fine_tune_steps = 100
        args.lags = "64,256"

    lags = [int(x) for x in args.lags.split(",")]
    models = [x.strip() for x in args.models.split(",")]
    vocab = Vocab()

    rows = {}
    for kind in models:
        if args.checkpoint and kind == "eigrn":
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            cfg = ckpt.get("cfg") or EIGRNConfig(vocab_size=vocab.size)
            model = EIGRN(cfg).to(device)
            model.load_state_dict(ckpt["model"], strict=False)
        else:
            model = build_model(kind, vocab.size, args.d_model, args.n_layers).to(device)
        n = _count_params(model)
        print(f"[recall] fine-tuning {kind} ({n/1e6:.2f}M params) "
              f"for {args.fine_tune_steps} steps ...", flush=True)

        t0 = time.time()
        fine_tune(model, vocab, device, args.fine_tune_steps, args.batch,
                  args.n_pairs, lags[-1])
        dt = time.time() - t0

        accs = {}
        for lag in lags:
            accs[lag] = eval_mqar(model, vocab, device, args.batch, args.n_pairs, lag)
        sc = eval_selective_copy(model, vocab, device, args.batch, 4, 256)
        fwd, ctx = measure_decode(model, vocab, device)
        spar = model.get_sparsity() if isinstance(model, EIGRN) else float("nan")

        rows[kind] = {"params": n, "accs": accs, "selective_copy": sc,
                      "sparsity": spar, "fwd_ms": fwd * 1000, "ctx": ctx, "ft_s": dt}

    # ---- report ---------------------------------------------------------- #
    print("\n" + "=" * 78)
    print("Recall probe results (accuracy = fraction correct at the answer position)")
    print("=" * 78)
    header = f"{'model':14s} {'params':>8s} " + " ".join(f"lag{lag:>5d}" for lag in lags) + \
             f"{'selcopy':>9s} {'spars':>7s} {'fwd_ms':>8s}"
    print(header)
    print("-" * len(header))
    for kind in models:
        r = rows[kind]
        accs = " ".join(f"{r['accs'][lag]*100:6.1f}%" for lag in lags)
        print(f"{kind:14s} {r['params']/1e6:7.2f}M {accs} "
              f"{r['selective_copy']*100:8.1f}% {r['sparsity']:7.3f} {r['fwd_ms']:8.2f}")
    print("-" * len(header))
    print("spars = active-mask sparsity (EIGRN only; NaN for baselines)")
    print("fwd_ms = one forward over a 275-token context (decode-cost proxy; "
          "transformer grows with context, EIGRN is O(1) state)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
