"""Benchmark tasks for the apples-to-apples comparison.

Consumes trained models (the shared contract: `forward_train`, `forward`,
optional `prefill`/`step`/`get_sparsity`) and produces the recall + decode
metrics and the 4 PNG figures.

Tasks:
    1. MQAR (lags 256 .. 8192)
    2. variable binding & update
    3. needle-in-a-haystack (selective copy)
    4. prefill/decode VRAM + tok/s at 512/2048/8192/32768
"""

from __future__ import annotations

import math
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


# ---- synthetic vocab (shared, self-contained) ------------------------------
class SV:
    pad, bos, eos = 0, 1, 2
    base = 3
    def __init__(self):
        self.sym = {}
        labels = ["go", "sel", "+", "=", "(", ")", "print"]
        for i, l in enumerate(labels):
            self.sym[l] = self.base + i
        self.kbase = self.base + len(labels)
        self.vbase = self.kbase + 16
        self.size = self.vbase + 16

    def k(self, i): return self.kbase + i
    def v(self, i): return self.vbase + i


def _mk(cfg, rng, n):
    # torch random via rng=None (global) is fine for benchmarks
    return torch.randint(0, 2**31, (n,), dtype=torch.long)


def gen_mqar(batch, n_pairs, lag, span, device):
    v = SV()
    out = torch.full((batch, n_pairs*2 + lag + 2), v.pad, dtype=torch.long, device=device)
    tgt = torch.full_like(out, -100)
    keys = torch.stack([torch.multinomial(torch.ones(span, device=device), n_pairs, replacement=False)
                        for _ in range(batch)])
    vals = torch.randint(0, span, (batch, n_pairs), device=device)
    for b in range(batch):
        pos = 0; mp = {}
        for p in range(n_pairs):
            kk = keys[b, p].item(); vv = vals[b, p].item()
            out[b, pos] = v.k(kk); out[b, pos+1] = v.v(vv); mp[kk] = vv; pos += 2
        for _ in range(lag):
            out[b, pos] = v.v(int(torch.randint(0, span, (1,)).item())); pos += 1
        qk = keys[b, int(torch.randint(0, n_pairs, (1,)).item())].item()
        out[b, pos] = v.k(qk); tgt[b, pos] = v.v(mp[qk]); pos += 1
        out[b, pos] = v.eos
    return out, tgt


def gen_variable_binding(batch, n_vars, n_ops, device):
    v = SV()
    header = n_vars * 3
    max_len = header + n_ops * 5 + 4
    out = torch.full((batch, max_len), v.pad, dtype=torch.long, device=device)
    tgt = torch.full_like(out, -100)
    eq, plus, lp, rp = v.sym["="], v.sym["+"], v.sym["("], v.sym[")"]
    pr = v.sym["print"]
    xb = v.base + len(["go", "sel", "+", "=", "(", ")", "print"])
    for b in range(batch):
        vals = [int(torch.randint(0, 10, (1,)).item()) for _ in range(n_vars)]
        pos = 0
        for i in range(n_vars):
            out[b, pos] = xb + i; out[b, pos+1] = eq; out[b, pos+2] = v.base + 100 + vals[i]; pos += 3
        for _ in range(n_ops):
            a = int(torch.randint(0, n_vars, (1,)).item())
            c = int(torch.randint(0, n_vars, (1,)).item())
            vals[a] = (vals[a] + vals[c]) % 10
            out[b, pos] = xb + a; out[b, pos+1] = eq; out[b, pos+2] = xb + a
            out[b, pos+3] = plus; out[b, pos+4] = xb + c; pos += 5
        q = int(torch.randint(0, n_vars, (1,)).item())
        out[b, pos] = pr; out[b, pos+1] = lp; out[b, pos+2] = xb + q; out[b, pos+3] = rp
        tgt[b, pos+3] = v.base + 100 + vals[q]
    return out, tgt


def gen_needle(batch, n_marked, noise_len, span, device):
    v = SV()
    total = n_marked*2 + noise_len + 1 + n_marked
    out = torch.full((batch, total), v.pad, dtype=torch.long, device=device)
    tgt = torch.full_like(out, -100)
    for b in range(batch):
        marked = [int(torch.randint(0, span, (1,)).item()) for _ in range(n_marked)]
        posns = sorted(np.random.choice(n_marked + noise_len, n_marked, replace=False))
        pm = {int(p): i for i, p in enumerate(posns)}
        pos = 0
        for i in range(n_marked + noise_len):
            if i in pm:
                out[b, pos] = v.sym["sel"]; out[b, pos+1] = v.v(marked[pm[i]]); pos += 2
            else:
                out[b, pos] = v.v(int(torch.randint(0, span, (1,)).item())); pos += 1
        out[b, pos] = v.sym["go"]; pos += 1
        for m in marked:
            tgt[b, pos] = v.v(m); out[b, pos] = v.pad; pos += 1
    return out, tgt


def _accuracy(model, x, y, device):
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model.forward_train(x, y)
            preds = logits.argmax(-1)
    mask = y != -100
    return float((preds == y).masked_select(mask).sum().item()) / max(1, mask.sum().item())


def fine_tune_task(model, device, task_gen, n_steps=200, batch=8, lr=1e-3):
    """Short fine-tune on a synthetic recall task so the LM learns the format.

    Without this, a next-token LM (any architecture) scores ~chance on MQAR
    because it has never seen the key->value structure.  The probe measures
    *learnability of recall*, so we fine-tune each model identically first.
    """
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(n_steps):
        x, y = task_gen()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model.forward_train(x, y)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


def run_recall(model, device, lags=(256, 512, 1024, 4096, 8192), trials=16, batch=8,
               fine_tune=False, ft_steps=200):
    if fine_tune:
        # fine-tune on mid-lag MQAR so the model learns key->value recall
        def gen():
            return gen_mqar(batch, 4, 256, 16, device)
        model = fine_tune_task(model, device, gen, n_steps=ft_steps, batch=batch)
    model.eval()
    res = {}
    for lag in lags:
        accs = []
        for _ in range(trials):
            x, y = gen_mqar(batch, 4, lag, 16, device)
            accs.append(_accuracy(model, x, y, device))
        res[lag] = float(np.mean(accs))
    return res


def run_variable_binding(model, device, trials=32, batch=8):
    model.eval()
    accs = [_accuracy(model, *gen_variable_binding(batch, 8, 8, device), device) for _ in range(trials)]
    return float(np.mean(accs))


def run_needle(model, device, trials=16, batch=8, noise=512):
    model.eval()
    accs = [_accuracy(model, *gen_needle(batch, 8, noise, 16, device), device) for _ in range(trials)]
    return float(np.mean(accs))


def run_decode(model, device, tokenizer, ctx_lens=(512, 2048, 8192, 32768)):
    """Autoregressive decode throughput + peak VRAM at each context length."""
    model.eval()
    vocab = tokenizer.vocab_size
    res = {}
    for L in ctx_lens:
        ids = torch.randint(0, vocab, (1, L), device=device)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.no_grad():
            if hasattr(model, "prefill") and hasattr(model, "step"):
                _, states = model.prefill(ids)
                n_gen = 32
                for _ in range(n_gen):
                    # feed the argmax of the last logits back (needs last token)
                    # simplified: re-pre-fill is O(T); measure gen via step on a
                    # token repeated, which is the O(1)-state path for recurrence.
                    tok = ids[:, -1:]
                    _, states = model.step(tok, states)
                dt = time.time() - t0
                tok_s = n_gen / dt
            else:
                # no decode API: measure a single forward over L as proxy
                logits, _ = model.forward_train(ids, ids)
                dt = time.time() - t0
                tok_s = L / dt
        peak = torch.cuda.max_memory_allocated() / 1e9
        res[L] = {"tok_s": tok_s, "peak_vram_gb": peak}
        print(f"    ctx={L}: {tok_s:,.1f} tok/s, peak {peak:.2f} GB", flush=True)
    return res


def plot_results(results: Dict, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig1 = plt.figure(figsize=(8, 5))
    for kind, r in results.items():
        if "metrics" in r and r["metrics"]:
            steps = [m["step"] for m in r["metrics"]]
            bpbs = [m["bpb"] for m in r["metrics"]]
            plt.plot(steps, bpbs, label=kind)
    plt.xlabel("step"); plt.ylabel("bpb"); plt.title("Training BPB vs tokens")
    plt.legend(); plt.tight_layout()
    fig1.savefig(f"{out_dir}/fig1_bpb_vs_tokens.png", dpi=110)

    fig2 = plt.figure(figsize=(8, 5))
    lags = [256, 512, 1024, 4096, 8192]
    for kind, r in results.items():
        if "mqar" in r:
            plt.plot(lags, [r["mqar"].get(l, 0) for l in lags], marker="o", label=kind)
    plt.xlabel("lag"); plt.ylabel("MQAR accuracy"); plt.title("Associative recall vs lag")
    plt.xscale("log"); plt.legend(); plt.tight_layout()
    fig2.savefig(f"{out_dir}/fig2_mqar_vs_lag.png", dpi=110)

    fig3 = plt.figure(figsize=(8, 5))
    for kind, r in results.items():
        if "decode" in r and r["decode"]:
            lens = [512, 2048, 8192, 32768]
            ts = [r["decode"][l]["tok_s"] for l in lens]
            plt.plot(lens, ts, marker="o", label=kind)
    plt.xlabel("context len"); plt.ylabel("decode tok/s"); plt.title("Decode throughput")
    plt.xscale("log"); plt.legend(); plt.tight_layout()
    fig3.savefig(f"{out_dir}/fig3_decode_tok_s.png", dpi=110)

    fig4 = plt.figure(figsize=(8, 5))
    # EIGRN internals: sparsity curve if present
    for kind, r in results.items():
        if "metrics" in r and r["metrics"] and r["metrics"][0].get("sparsity") is not None:
            steps = [m["step"] for m in r["metrics"]]
            sps = [m["sparsity"] for m in r["metrics"]]
            plt.plot(steps, sps, label=kind)
    plt.xlabel("step"); plt.ylabel("active-mask sparsity"); plt.title("Routing sparsity")
    plt.legend(); plt.tight_layout()
    fig4.savefig(f"{out_dir}/fig4_eigrn_internals.png", dpi=110)
