"""EIGRN benchmark suite.

Self-contained synthetic reasoning & dialogue benchmark for the
Episodic-Indexed Gated Recurrent Network (EIGRN) and two local baselines
(pure GRU, causal Transformer).

Tasks
-----
1. Multi-Query Associative Recall (MQAR)   -> accuracy per lag bucket
2. Variable Binding & Update               -> slot hit rate / final value acc
3. Selective Copy / Needle-in-Haystack     -> token accuracy, only marked tokens
4. Language modelling (char / TinyStories) -> perplexity + throughput

Usage
-----
    python benchmarks/eval_suite.py --model eigrn|gru|transformer \
        [--fast] [--device cuda|cpu] [--out results.json]

The EIGRN model is imported defensively. If it is not importable yet (Agent 3
has not landed `src/eigrn/models/eigrn.py`), the suite emits a clear SKIP
message and still runs the GRU + Transformer baselines.

Interface contract assumed from Agent 3 (see `_import_eigrn`):
    from eigrn.models.eigrn import EIGRN, EIGRNConfig
    model = EIGRN(config)   # nn.Module
    model.forward_train(input_ids, targets) -> (logits, aux_losses)
    model.prefill(input_ids)               -> (logits, list[LayerState])
    model.step(token_id, states)           -> (logits, list[LayerState])
    model.get_sparsity() -> float  (optional; 0..1 active mask sparsity)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# tiny helpers
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    print(msg, flush=True)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pick_device(requested: str) -> torch.device:
    if requested == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    return 0.0


def _reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


# ---------------------------------------------------------------------------
# Vocabularies (shared across all tasks / models for a fair comparison)
# ---------------------------------------------------------------------------

@dataclass
class Vocab:
    """A tiny explicit vocab shared by EIGRN and baselines.

    Fixed token ids so all three models see the same integer space:
        0  <pad>
        1  <bos>  (optional)
        2  <eos>
        3..         printable characters for the language task
        char_base+   reserved symbols for synthetic tasks
    """

    pad: int = 0
    bos: int = 1
    eos: int = 2
    char_base: int = 3            # printable ascii chars start here
    sym_base: int = 3 + 128       # synthetic task symbols start here
    special: Dict[str, int] = field(default_factory=dict)
    size: int = 3 + 128 + 64

    def __post_init__(self) -> None:
        self.cls = 103  # number of printable ascii chars mapped (3..128+2)
        self.symbols: Dict[str, int] = {}
        # synthesize a fixed set of symbols for the synthetic tasks
        labels = [
            "=", "+", "-", "*", ";", "print", "(", ")", ",", ":",
            "n", "d", "q", "sel", "key", "val", "go", "ret",
        ] + [f"v{i}" for i in range(16)] + [f"k{i}" for i in range(16)] \
          + [f"x{i}" for i in range(16)]
        for i, lab in enumerate(labels):
            self.symbols[lab] = self.sym_base + i
        # digits 0..9 also have their own ids for numeric outputs
        for i in range(10):
            self.symbols[str(i)] = self.sym_base + len(labels) + i
        self.size = 3 + 128 + len(self.symbols)

    def sym(self, name: str) -> int:
        return self.symbols[name]

    def digit(self, n: int) -> int:
        return self.symbols[str(n)]

    def char(self, c: str) -> int:
        return self.char_base + (ord(c) - ord("a"))


# ---------------------------------------------------------------------------
# Data generators
# ---------------------------------------------------------------------------

def gen_mqar(
    vocab: Vocab,
    batch: int,
    n_pairs: int,
    lag_range: Tuple[int, int],
    kv_span: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Multi-Query Associative Recall.

    Sequence layout (per example):
        [k1, v1, k2, v2, ... kn, vn, <distractors>, kq, <answer mask>]
    A number of distractor tokens are inserted between the KV section and the
    query to control the lag. Target is the value bound to queried key at the
    final query position only; all other positions are masked (ignore_index).
    """
    k_sym = vocab.sym("k0")
    v_sym = vocab.sym("v0")
    # distinct keys within each example (sampled without replacement) so the
    # query has an unambiguous answer
    kv_keys = torch.stack(
        [
            torch.multinomial(
                torch.ones(kv_span, device=device), n_pairs, replacement=False
            )
            for _ in range(batch)
        ]
    )
    kv_vals = torch.randint(0, kv_span, (batch, n_pairs), device=device)
    kv = torch.stack([kv_keys, kv_vals], dim=2)

    B = batch
    max_lag = lag_range[1]
    out = torch.full((B, n_pairs * 2 + max_lag + 2), vocab.pad, dtype=torch.long, device=device)
    target = torch.full_like(out, -100)

    lags: List[int] = []
    for b in range(B):
        lag = random.randint(*lag_range)
        lags.append(lag)
        pos = 0
        keys: Dict[int, int] = {}
        for p in range(n_pairs):
            key = kv[b, p, 0].item()
            val = kv[b, p, 1].item()
            out[b, pos] = k_sym + key
            out[b, pos + 1] = v_sym + val
            keys[key] = val
            pos += 2
        # distractor tokens
        for _ in range(lag):
            out[b, pos] = v_sym + random.randint(0, kv_span - 1)
            pos += 1
        # query = one of the keys, chosen randomly
        qidx = random.randint(0, n_pairs - 1)
        qkey = kv[b, qidx, 0].item()
        out[b, pos] = k_sym + qkey
        target[b, pos] = v_sym + keys[qkey]
        pos += 1
        out[b, pos] = vocab.eos
    return out, target, lags


def gen_variable_binding(
    vocab: Vocab,
    batch: int,
    n_vars: int,
    n_ops: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
    """Variable binding & update program.

    Program:
        x_i = <init_i>; ... x_j = x_j + x_k; ... print(x_q)
    The model must emit the final value of the queried variable at the
    `print(...)` position.
    """
    B = batch
    # program length: init assignments + operations + `print(x)` tail
    header = n_vars * 3                  # "x_i = val" -> 3 tokens each
    ops_len = n_ops * 5                  # "x_a = x_a + x_c" -> 5 tokens each
    max_len = header + ops_len + 4       # print ( x_q ) -> 4 tokens

    out = torch.full((B, max_len), vocab.pad, dtype=torch.long, device=device)
    target = torch.full((B, max_len), -100, dtype=torch.long, device=device)

    eq, plus, prn_l, prn_r = (
        vocab.sym("="), vocab.sym("+"), vocab.sym("("), vocab.sym(")"),
    )
    pr = vocab.sym("print")
    xbase = vocab.sym("x0")

    queries: List[Tuple[int, int]] = []
    for b in range(B):
        values = [random.randint(0, 9) for _ in range(n_vars)]
        pos = 0
        for i in range(n_vars):
            out[b, pos] = xbase + i
            out[b, pos + 1] = eq
            out[b, pos + 2] = vocab.digit(values[i])
            pos += 3
        for _ in range(n_ops):
            a = random.randrange(n_vars)
            c = random.randrange(n_vars)
            values[a] = (values[a] + values[c]) % 10
            out[b, pos] = xbase + a
            out[b, pos + 1] = eq
            out[b, pos + 2] = xbase + a
            out[b, pos + 3] = plus
            out[b, pos + 4] = xbase + c
            pos += 5
        q = random.randrange(n_vars)
        queries.append((q, values[q]))
        out[b, pos] = pr
        out[b, pos + 1] = prn_l
        out[b, pos + 2] = xbase + q
        out[b, pos + 3] = prn_r
        target[b, pos + 3] = vocab.digit(values[q])
        pos += 4
    return out, target, queries


def gen_selective_copy(
    vocab: Vocab,
    batch: int,
    n_marked: int,
    noise_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Selective copy / needle-in-haystack.

    Mark n_marked tokens (using a `sel` prefix), bury them among noise tokens,
    then a `go` token asks the model to emit the marked tokens in order.
    """
    B = batch
    mark = vocab.sym("sel")
    go = vocab.sym("go")
    v_sym = vocab.sym("v0")
    span = 8

    total_len = n_marked * 2 + noise_len + 1 + n_marked
    out = torch.full((B, total_len), vocab.pad, dtype=torch.long, device=device)
    target = torch.full((B, total_len), -100, dtype=torch.long, device=device)

    for b in range(B):
        marked = [random.randint(0, span - 1) for _ in range(n_marked)]
        # interleave marked tokens among noise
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


def gen_char_corpus(
    vocab: Vocab,
    batch: int,
    seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Synthetic character-level language corpus.

    Generates sequences over printable characters with a simple n-gram-ish
    structure so a model can reduce perplexity above random chance. Not meant
    to be a real corpus, just a cheap LM metric container.
    """
    B = batch
    nchars = 26  # lowercase a-z
    out = torch.zeros((B, seq_len), dtype=torch.long, device=device)
    # generate with a deterministic-ish simple bigram prior
    prev = torch.randint(0, nchars, (B,), device=device)
    for t in range(seq_len):
        out[:, t] = (vocab.char_base + prev) & 0x7F
        # transition: prev with p=0.6, random otherwise -> learnable structure
        follow = torch.randint(0, nchars, (B,), device=device)
        prev = torch.where(torch.rand(B, device=device) < 0.6, prev, follow)
    target = out.clone()
    return out, target


# ---------------------------------------------------------------------------
# Baselines (self-contained)
# ---------------------------------------------------------------------------

class GRUBaseline(nn.Module):
    """Stacked GRU language model with input embedding + output head.

    Same vocab / d_model as EIGRN for a fair comparison. No episodic index.
    """

    def __init__(self, vocab_size: int, d_model: int = 512, n_layers: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.rnn = nn.GRU(
            d_model, d_model, num_layers=n_layers, batch_first=True
        )
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        h, _ = self.rnn(x)
        return self.head(h)

    def forward_train(self, input_ids, targets):
        logits = self.forward(input_ids)
        aux: Dict[str, torch.Tensor] = {}
        return logits, aux

    def prefill(self, input_ids):
        logits = self.forward(input_ids)
        return logits, [None]

    def step(self, token_id, states):
        # recompute is simplest: concat is not supported here, so fallback to
        # a single-step forward using stored last hidden (kept in states[0])
        x = self.embed(token_id)
        h, new_h = self.rnn(x, states[0] if states[0] is not None else None)
        return self.head(h), [new_h]


class TransformerBaseline(nn.Module):
    """Small causal Transformer (multi-head attention + FFN)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_layers: int = 4,
        n_heads: int = 8,
        block_size: int = 1024,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.block_size = block_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.zeros(1, block_size, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.layers = nn.ModuleList([layer for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        T = min(T, self.block_size)
        input_ids = input_ids[:, :T]
        x = self.embed(input_ids) + self.pos[:, :T, :]
        mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=input_ids.device), diagonal=1
        )
        for layer in self.layers:
            x = layer(x, src_mask=mask)
        return self.head(x)

    def forward_train(self, input_ids, targets):
        return self.forward(input_ids), {}

    def prefill(self, input_ids):
        return self.forward(input_ids), [input_ids]

    def step(self, token_id, states):
        ctx = torch.cat([states[0], token_id], dim=1)
        logits = self.forward(ctx)
        return logits[:, -1:, :], [ctx]


# ---------------------------------------------------------------------------
# EIGRN import (defensive)
# ---------------------------------------------------------------------------

_EIGRN_IMPORT_ERROR: Optional[str] = None
EIGRN: Optional[Any] = None
EIGRNConfig: Optional[Any] = None


def _import_eigrn() -> None:
    global EIGRN, EIGRNConfig, _EIGRN_IMPORT_ERROR
    if EIGRN is not None or _EIGRN_IMPORT_ERROR is not None:
        return
    try:
        from eigrn.models.eigrn import EIGRN as _EIGRN  # type: ignore
        from eigrn.models.eigrn import EIGRNConfig as _CFG  # type: ignore
        EIGRN, EIGRNConfig = _EIGRN, _CFG
    except ImportError as e:
        _EIGRN_IMPORT_ERROR = (
            "Could not import EIGRN from `eigrn.models.eigrn`: %s\n"
            "Expected interface (implemented by Agent 3):\n"
            "  from eigrn.models.eigrn import EIGRN, EIGRNConfig\n"
            "  model = EIGRN(config)  # nn.Module\n"
            "  model.forward_train(input_ids (B,T) Long, targets (B,T) Long)\n"
            "      -> (logits (B,T,V), aux_losses: dict[str, Tensor])\n"
            "  model.prefill(input_ids (B,T)) -> (logits, list[LayerState])\n"
            "  model.step(token_id (B,1)|(B,), states) -> (logits (B,V), states)\n"
            "  model.get_sparsity() -> float  (optional; active-mask sparsity)\n"
            "config defaults: vocab_size, d_model=512, g_blocks=64, n_slots=128,\n"
            "  d_k=64, top_r=4, gamma=0.95, tau=0.5, n_layers, chunk_size=64"
        ) % e


def build_model(
    kind: str,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    fast: bool,
    device: torch.device,
):
    kind = kind.lower()
    _import_eigrn()
    if kind == "gru":
        m = GRUBaseline(vocab_size, d_model=d_model, n_layers=n_layers).to(device)
        return m, {}
    if kind == "transformer":
        m = TransformerBaseline(
            vocab_size, d_model=d_model, n_layers=n_layers, n_heads=8
        ).to(device)
        return m, {}
    if kind == "eigrn":
        if EIGRN is None:
            raise RuntimeError(_EIGRN_IMPORT_ERROR or "EIGRN not importable")
        cfg = EIGRNConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
        )
        m = EIGRN(cfg).to(device)
        return m, {"has_eigrn": True}
    raise ValueError(f"unknown model kind: {kind}")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    opt: torch.optim.Optimizer,
    has_eigrn: bool,
) -> Dict[str, float]:
    model.train()
    opt.zero_grad(set_to_none=True)
    logits, aux = model.forward_train(input_ids, targets)
    B, T, V = logits.shape
    loss = F.cross_entropy(
        logits.reshape(B * T, V), targets.reshape(B * T), ignore_index=-100
    )
    extra = torch.zeros((), device=input_ids.device)
    if has_eigrn:
        for v in aux.values():
            if torch.is_tensor(v) and v.numel() == 1:
                extra = extra + v.float()
    (loss + 0.01 * extra).backward()
    opt.step()
    return {"loss": float(loss.detach().cpu()), "aux": float(extra.detach().cpu())}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    has_eigrn: bool,
) -> Tuple[torch.Tensor, float]:
    """Return per-example correct mask and mean loss.

    The correct mask is only meaningful for tasks where targets != -100 at a
    single query position (MQAR, variable binding, selective copy).
    """
    model.eval()
    logits, _ = model.forward_train(input_ids, targets)
    B, T, V = logits.shape
    preds = logits.argmax(dim=-1)
    mask = targets != -100
    correct = (preds == targets) & mask
    loss = F.cross_entropy(
        logits.reshape(B * T, V), targets.reshape(B * T), ignore_index=-100
    )
    return correct.float().sum(dim=1), float(loss.detach().cpu())


# ---------------------------------------------------------------------------
# Task runners
# ---------------------------------------------------------------------------

def run_mqar(
    model, opt, vocab, device, n_batches, batch, n_pairs, lag_range, has_eigrn
) -> Dict[str, Any]:
    lo, hi = lag_range
    # adaptive lag buckets spreading across the configured lag range
    if hi - lo < 64:
        lag_buckets = [lo, (lo + hi) // 2, hi]
    else:
        lag_buckets = [64, 128, 256, 384, 512]
    bucket_correct = {b: 0 for b in lag_buckets}
    bucket_total = {b: 0 for b in lag_buckets}
    _reset_peak_vram(device)

    for step in range(n_batches):
        inp, tgt, lags = gen_mqar(
            vocab, batch, n_pairs, lag_range, 16, device
        )
        train_step(model, inp, tgt, opt, has_eigrn)

    # eval batch
    inp, tgt, lags = gen_mqar(vocab, batch, n_pairs, lag_range, 16, device)
    correct, loss = evaluate(model, inp, tgt, has_eigrn)
    for b, lag in enumerate(lags):
        for bk in lag_buckets:
            if lag <= bk:
                bucket_correct[bk] += int(correct[b].item() > 0)
                bucket_total[bk] += 1
                break
    out = {
        "task": "mqar",
        "loss": round(loss, 4),
        "per_lag_bucket": {},
        "overall_accuracy": round(
            sum(bucket_correct.values()) / max(1, sum(bucket_total.values())), 4
        ),
    }
    for bk in lag_buckets:
        out["per_lag_bucket"][str(bk)] = round(
            bucket_correct[bk] / max(1, bucket_total[bk]), 4
        )
    return out


def run_variable_binding(
    model, opt, vocab, device, n_batches, batch, n_vars, n_ops, has_eigrn
) -> Dict[str, Any]:
    for step in range(n_batches):
        inp, tgt, queries = gen_variable_binding(vocab, batch, n_vars, n_ops, device)
        train_step(model, inp, tgt, opt, has_eigrn)
    inp, tgt, queries = gen_variable_binding(vocab, batch, n_vars, n_ops, device)
    correct, loss = evaluate(model, inp, tgt, has_eigrn)
    total = batch
    n_correct = int(correct.sum().item())
    return {
        "task": "variable_binding",
        "loss": round(loss, 4),
        "slot_hit_rate": round(n_correct / max(1, total), 4),
    }


def run_selective_copy(
    model, opt, vocab, device, n_batches, batch, n_marked, noise_len, has_eigrn
) -> Dict[str, Any]:
    for step in range(n_batches):
        inp, tgt = gen_selective_copy(vocab, batch, n_marked, noise_len, device)
        train_step(model, inp, tgt, opt, has_eigrn)
    inp, tgt = gen_selective_copy(vocab, batch, n_marked, noise_len, device)
    # fraction of marked positions correct
    n_mark = int((tgt != -100).sum(dim=1).max().item())
    correct, loss = evaluate(model, inp, tgt, has_eigrn)
    n_correct = int(correct.sum().item())
    total = int((tgt != -100).sum().item())
    return {
        "task": "selective_copy",
        "loss": round(loss, 4),
        "accuracy": round(n_correct / max(1, total), 4),
    }


def run_language_model(
    model, vocab, device, seq_lens, has_eigrn
) -> List[Dict[str, Any]]:
    results = []
    for seq_len in seq_lens:
        batch = 8
        inp, tgt = gen_char_corpus(vocab, batch, seq_len, device)
        _reset_peak_vram(device)
        t0 = time.time()
        model.eval()
        with torch.no_grad():
            logits, _ = model.forward_train(inp, tgt)
            B, T, V = logits.shape
            loss = F.cross_entropy(
                logits.reshape(B * T, V), tgt.reshape(B * T), ignore_index=-100
            )
            ppl = math.exp(float(loss.cpu()))
        dt = time.time() - t0
        n_tokens = B * seq_len
        tps = n_tokens / max(dt, 1e-6)
        results.append(
            {
                "context_len": seq_len,
                "perplexity": round(ppl, 3),
                "throughput_toks_per_sec": round(tps, 1),
            }
        )
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="EIGRN benchmark suite")
    p.add_argument("--model", choices=["eigrn", "gru", "transformer"], default="eigrn")
    p.add_argument("--fast", action="store_true", help="small dims / few steps")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--out", default="results.json")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    _set_seed(args.seed)
    device = _pick_device(args.device)
    _log(f"[eigrn-bench] model={args.model} fast={args.fast} device={device}")

    vocab = Vocab()
    if args.fast:
        d_model, n_layers = 64, 2
        n_batches = 20
        batch = 8
        n_pairs, lag_range = 4, (8, 32)
        n_vars, n_ops = 4, 3
        n_marked, noise_len = 3, 16
        seq_lens = [128, 256, 512]
    else:
        d_model, n_layers = 512, 4
        n_batches = 400
        batch = 16
        n_pairs, lag_range = 8, (64, 512)
        n_vars, n_ops = 8, 8
        n_marked, noise_len = 8, 256
        seq_lens = [512, 2048, 8192]

    results: Dict[str, Any] = {
        "model": args.model,
        "fast": args.fast,
        "device": str(device),
        "config": {
            "d_model": d_model,
            "n_layers": n_layers,
            "vocab_size": vocab.size,
        },
        "tasks": {},
    }

    if args.model == "eigrn":
        _import_eigrn()
        if EIGRN is None:
            results["eigrn_skip"] = _EIGRN_IMPORT_ERROR
            _log("[eigrn-bench] SKIP eigrn: " + (_EIGRN_IMPORT_ERROR or "unknown"))

    try:
        model, flags = build_model(
            args.model, vocab.size, d_model, n_layers, args.fast, device
        )
    except RuntimeError as e:
        _log(f"[eigrn-bench] SKIP model build: {e}")
        results["eigrn_skip"] = str(e)
        _write_report(results, args.out)
        return 0

    has_eigrn = bool(flags.get("has_eigrn"))
    n_params = sum(p.numel() for p in model.parameters())
    results["num_params"] = n_params
    _log(f"[eigrn-bench] params={n_params:,} has_eigrn={has_eigrn}")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    _reset_peak_vram(device)

    _log("[eigrn-bench] task 1/4: MQAR ...")
    results["tasks"]["mqar"] = run_mqar(
        model, opt, vocab, device, n_batches, batch, n_pairs, lag_range, has_eigrn
    )
    _log(f"  -> {results['tasks']['mqar']}")

    _log("[eigrn-bench] task 2/4: variable binding & update ...")
    results["tasks"]["variable_binding"] = run_variable_binding(
        model, opt, vocab, device, n_batches, batch, n_vars, n_ops, has_eigrn
    )
    _log(f"  -> {results['tasks']['variable_binding']}")

    _log("[eigrn-bench] task 3/4: selective copy ...")
    results["tasks"]["selective_copy"] = run_selective_copy(
        model, opt, vocab, device, n_batches, batch, n_marked, noise_len, has_eigrn
    )
    _log(f"  -> {results['tasks']['selective_copy']}")

    _log("[eigrn-bench] task 4/4: language modelling ...")
    lm = run_language_model(model, vocab, device, seq_lens, has_eigrn)
    results["tasks"]["language_model"] = lm
    _log(f"  -> {lm}")

    results["peak_vram_mb"] = round(_peak_vram_mb(device), 1)

    # sparsity (EIGRN only)
    if has_eigrn:
        try:
            sp = model.get_sparsity()
            results["active_mask_sparsity_pct"] = round(float(sp) * 100, 2)
        except (AttributeError, TypeError):
            results["active_mask_sparsity_pct"] = None

    _write_report(results, args.out)
    _log(f"[eigrn-bench] wrote {args.out}")
    return 0


def _write_report(results: Dict[str, Any], path: str) -> None:
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    md_path = path.rsplit(".", 1)[0] + ".md"
    with open(md_path, "w") as f:
        f.write(render_markdown(results))


def render_markdown(r: Dict[str, Any]) -> str:
    lines = ["# EIGRN Benchmark Results", ""]
    lines.append(f"- model: `{r['model']}`")
    lines.append(f"- fast: `{r['fast']}`")
    lines.append(f"- device: `{r['device']}`")
    np_ = r.get("num_params")
    lines.append(f"- num_params: `{np_:,}`" if np_ is not None else "- num_params: `n/a`")
    vr = r.get("peak_vram_mb")
    lines.append(f"- peak_vram_mb: `{vr}`" if vr is not None else "- peak_vram_mb: `n/a`")
    if r.get("active_mask_sparsity_pct") is not None:
        lines.append(f"- active_mask_sparsity_pct: `{r['active_mask_sparsity_pct']}`")
    if r.get("eigrn_skip"):
        lines.append("")
        lines.append("> ⚠️ EIGRN skipped (not importable / not built yet):")
        lines.append(">")
        lines.append("> ```")
        lines.append("> " + str(r["eigrn_skip"]).replace("\n", "\n> "))
        lines.append("> ```")
    lines.append("")

    tasks = r.get("tasks", {})
    m = tasks.get("mqar")
    if m:
        lines.append("## Multi-Query Associative Recall")
        lines.append("")
        lines.append("| lag bucket | accuracy |")
        lines.append("|---|---|")
        for bk, acc in m.get("per_lag_bucket", {}).items():
            lines.append(f"| {bk} | {acc} |")
        lines.append("")
    vb = tasks.get("variable_binding")
    if vb:
        lines.append("## Variable Binding & Update")
        lines.append("")
        lines.append(f"- slot_hit_rate: `{vb.get('slot_hit_rate')}`")
        lines.append(f"- loss: `{vb.get('loss')}`")
        lines.append("")
    sc = tasks.get("selective_copy")
    if sc:
        lines.append("## Selective Copy")
        lines.append("")
        lines.append(f"- accuracy: `{sc.get('accuracy')}`")
        lines.append(f"- loss: `{sc.get('loss')}`")
        lines.append("")
    lm = tasks.get("language_model")
    if lm:
        lines.append("## Language Modelling")
        lines.append("")
        lines.append("| context len | perplexity | throughput (tok/s) |")
        lines.append("|---|---|---|")
        for row in lm:
            lines.append(
                f"| {row['context_len']} | {row['perplexity']} | {row['throughput_toks_per_sec']} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
