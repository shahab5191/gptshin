"""Early/cheap long-context behavior tests (synthetic, equal fine-tune).

These tests work on undertrained models because each includes its own
*equal* fine-tune curriculum (the same for every architecture), so they can be
run on short probes (e.g. 2k-step models) instead of needing a fully trained LM.

Two tasks:
  1. gap retention  : key->value pairs -> gap -> query
        filler = 'noise'  (random value tokens, high entropy, like MQAR's lag)
        filler = 'repeat' (one repeated value token, low surprise / boring)
      Tests whether the fact survives a long *boring* gap (EIGRN's LRU eviction
      risk) vs a long noisy gap (transformer's attention-dilution risk).
  2. state tracking : variables + overwrite updates -> gap -> query final value
      Tests state maintenance with overwrites under noise (no exact recall).

Usage:
    uv run python benchmarks/early_longcontext.py \
        --models m5_eigrn_human,m0_transformer --ft-steps 1000
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_tasks as bt  # noqa: E402
from run_all_evals import build_model, CFGS  # noqa: E402

SPAN = 16
GAP_STAGES = (8, 16, 32, 64, 128, 256)
STATE_GAP_STAGES = (0, 8, 32, 64, 128, 256)


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #
def gen_gap_retention(batch, n_pairs, gap, span=SPAN, device="cpu", n_queries=1,
                      filler="noise"):
    """key->value pairs, then a `gap`-token filler, then query key(s).

    filler='noise'  : gap tokens are random value tokens (high entropy).
    filler='repeat' : gap tokens are one repeated value token (low surprise).
    """
    v = bt.SV()
    L = n_pairs * 2 + gap + 2 * n_queries
    out = torch.full((batch, L), v.pad, dtype=torch.long, device=device)
    tgt = torch.full_like(out, -100)
    keys = torch.stack([
        torch.multinomial(torch.ones(span, device=device), n_pairs, replacement=False)
        for _ in range(batch)
    ])
    vals = torch.randint(0, span, (batch, n_pairs), device=device)
    for b in range(batch):
        pos = 0
        mp = {}
        for p in range(n_pairs):
            kk = keys[b, p].item()
            vv = vals[b, p].item()
            out[b, pos] = v.k(kk)
            out[b, pos + 1] = v.v(vv)
            mp[kk] = vv
            pos += 2
        if gap > 0:
            if filler == "noise":
                out[b, pos:pos + gap] = (
                    torch.randint(0, span, (gap,), device=device) + v.vbase
                )
            else:  # repeat
                rep = int(torch.randint(0, span, (1,)).item())
                out[b, pos:pos + gap] = v.v(rep)
            pos += gap
        if n_queries <= n_pairs:
            q_idx = torch.randperm(n_pairs)[:n_queries].tolist()
        else:
            q_idx = torch.randint(0, n_pairs, (n_queries,)).tolist()
        for qi in q_idx:
            qk = keys[b, qi].item()
            out[b, pos] = v.k(qk)
            tgt[b, pos] = v.v(mp[qk])
            pos += 1
            out[b, pos] = v.eos
            pos += 1
    return out, tgt


def gen_state_tracking(batch, n_vars=4, n_updates=2, gap=0, span=SPAN,
                       device="cpu", filler="noise"):
    """Variables with initial values, overwrite updates, noise gap, then query
    the final value of one variable.  No arithmetic: just state tracking."""
    v = bt.SV()
    L = 3 * n_vars + 3 * n_updates + gap + 4
    out = torch.full((batch, L), v.pad, dtype=torch.long, device=device)
    tgt = torch.full_like(out, -100)
    eq, lp, rp, pr = v.sym["="], v.sym["("], v.sym[")"], v.sym["print"]
    xb = v.kbase
    for b in range(batch):
        vals = [int(torch.randint(0, span, (1,)).item()) for _ in range(n_vars)]
        pos = 0
        for i in range(n_vars):
            out[b, pos] = xb + i
            out[b, pos + 1] = eq
            out[b, pos + 2] = v.v(vals[i])
            pos += 3
        for _ in range(n_updates):
            a = int(torch.randint(0, n_vars, (1,)).item())
            nv = int(torch.randint(0, span, (1,)).item())
            vals[a] = nv
            out[b, pos] = xb + a
            out[b, pos + 1] = eq
            out[b, pos + 2] = v.v(nv)
            pos += 3
        if gap > 0:
            if filler == "noise":
                out[b, pos:pos + gap] = (
                    torch.randint(0, span, (gap,), device=device) + v.vbase
                )
            else:
                rep = int(torch.randint(0, span, (1,)).item())
                out[b, pos:pos + gap] = v.v(rep)
            pos += gap
        q = int(torch.randint(0, n_vars, (1,)).item())
        out[b, pos] = pr
        out[b, pos + 1] = lp
        out[b, pos + 2] = xb + q
        out[b, pos + 3] = rp
        tgt[b, pos + 3] = v.v(vals[q])
        pos += 4
    return out, tgt


# --------------------------------------------------------------------------- #
# Equal fine-tune curriculum
# --------------------------------------------------------------------------- #
def _lr_at(i, n_steps, lr):
    warmup = max(1, int(0.05 * n_steps))
    if i < warmup:
        return lr * (i + 1) / warmup
    prog = (i - warmup) / max(1, n_steps - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def fine_tune_curriculum(model, device, sampler, n_steps=1000, lr=3e-4):
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for i in range(n_steps):
        cur = _lr_at(i, n_steps, lr)
        for g in opt.param_groups:
            g["lr"] = cur
        x, y = sampler(i / max(1, n_steps))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            logits, _ = model.forward_train(x, y)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


def gap_sampler(device, batch):
    def sample(prog):
        lag = GAP_STAGES[min(len(GAP_STAGES) - 1, int(prog * len(GAP_STAGES)))]
        filler = random.choice(["noise", "repeat"])
        return gen_gap_retention(batch, 4, lag, SPAN, device,
                                 n_queries=4, filler=filler)
    return sample


def state_sampler(device, batch):
    def sample(prog):
        gap = STATE_GAP_STAGES[min(len(STATE_GAP_STAGES) - 1,
                                   int(prog * len(STATE_GAP_STAGES)))]
        n_updates = random.choice([1, 2, 4])
        filler = random.choice(["noise", "repeat"])
        return gen_state_tracking(batch, 4, n_updates, gap, SPAN, device,
                                  filler=filler)
    return sample


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def eval_gap_retention(model, device, gaps=(256, 1024, 4096, 8192),
                       fillers=("noise", "repeat"), trials=16, batch=8):
    model.eval()
    res = {}
    for filler in fillers:
        for g in gaps:
            accs = []
            for _ in range(trials):
                x, y = gen_gap_retention(batch, 4, g, SPAN, device,
                                         n_queries=4, filler=filler)
                accs.append(bt._accuracy(model, x, y, device))
            key = f"{filler}@{g}"
            res[key] = float(np.mean(accs))
            print(f"    gap-retention {filler:6s} @{g:5d}: {res[key]*100:.1f}%",
                  flush=True)
    return res


def eval_state_tracking(model, device, gaps=(0, 256, 1024, 4096),
                        fillers=("noise", "repeat"), trials=16, batch=8,
                        n_updates=2):
    model.eval()
    res = {}
    for filler in fillers:
        for g in gaps:
            accs = []
            for _ in range(trials):
                x, y = gen_state_tracking(batch, 4, n_updates, g, SPAN, device,
                                          filler=filler)
                accs.append(bt._accuracy(model, x, y, device))
            key = f"{filler}@{g}"
            res[key] = float(np.mean(accs))
            print(f"    state-tracking {filler:6s} @{g:5d}: {res[key]*100:.1f}%",
                  flush=True)
    return res


def load_model(kind, device, out="results"):
    m = build_model(kind, 16384, dict(CFGS[kind])).to(device)
    sd = torch.load(os.path.join(out, f"{kind}_final.pt"), map_location=device,
                    weights_only=True)
    m.load_state_dict(sd["model"])
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="m5_eigrn_human,m0_transformer")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ft-steps", type=int, default=1000)
    ap.add_argument("--device", default="")
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    path = os.path.join(args.out, "early_longcontext_results.json")
    all_res = {}
    if os.path.exists(path):
        all_res = json.load(open(path))

    for kind in args.models.split(","):
        print(f"\n=== {kind} ===", flush=True)
        model = load_model(kind, device, args.out)

        # ---- 1) gap retention (fine-tune a copy) ---------------------- #
        print("  gap-retention fine-tune ...", flush=True)
        m_ft = copy.deepcopy(model)
        fine_tune_curriculum(m_ft, device, gap_sampler(device, 16),
                             n_steps=args.ft_steps)
        gr = eval_gap_retention(m_ft, device)
        del m_ft
        torch.cuda.empty_cache()

        # ---- 2) state tracking with updates (fine-tune a copy) -------- #
        print("  state-tracking fine-tune ...", flush=True)
        m_st = copy.deepcopy(model)
        fine_tune_curriculum(m_st, device, state_sampler(device, 16),
                             n_steps=args.ft_steps)
        st = eval_state_tracking(m_st, device)
        del m_st
        del model
        torch.cuda.empty_cache()

        all_res[kind] = {"gap_retention": gr, "state_tracking": st}
        with open(path, "w") as f:
            json.dump(all_res, f, indent=2)
        print(f"  (saved {path})", flush=True)

    print("\n=== SUMMARY ===")
    for kind, r in all_res.items():
        print(kind)
        print("  gap-retention :", {k: f"{v*100:.1f}%" for k, v in r["gap_retention"].items()})
        print("  state-tracking:", {k: f"{v*100:.1f}%" for k, v in r["state_tracking"].items()})


if __name__ == "__main__":
    main()
