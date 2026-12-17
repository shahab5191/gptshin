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


def gen_mqar(batch, n_pairs, lag, span, device, n_queries=1):
    """Multi-query associative recall (MQAR).

    Sequence layout:
        [k0 v0] [k1 v1] ... [k_{P-1} v_{P-1}]   <- the key->value pairs to memorise
        [noise x lag]                             <- unrelated value tokens (the "lag")
        [q0] eos [q1] eos ...                     <- n_queries query keys + eos

    `lag` is the number of noise tokens between the pairs and the query: large
    lag = the pair has to be recalled from far back in the context.

    With `n_queries=1` this reproduces the original single-query behaviour;
    with `n_queries=4` each sequence yields 4 supervised answer positions
    (4x the learning signal and lower evaluation noise).
    """
    v = SV()
    L = n_pairs*2 + lag + 2*n_queries
    out = torch.full((batch, L), v.pad, dtype=torch.long, device=device)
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
        # choose query pairs: distinct if possible, else sample with replacement
        if n_queries <= n_pairs:
            q_idx = torch.randperm(n_pairs)[:n_queries].tolist()
        else:
            q_idx = torch.randint(0, n_pairs, (n_queries,)).tolist()
        for qi in q_idx:
            qk = keys[b, qi].item()
            out[b, pos] = v.k(qk); tgt[b, pos] = v.v(mp[qk]); pos += 1
            out[b, pos] = v.eos; pos += 1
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


def fine_tune_mqar_curriculum(model, device, n_steps=1000, batch=16, n_pairs=4,
                              n_queries=4, span=16, lr=3e-4,
                              stages=(8, 16, 32, 64, 128, 256)):
    """Fine-tune on MQAR with a growing-lag curriculum and multi-query targets.

    Curriculum: the lag grows stage by stage (8 -> 16 -> ... -> 256 tokens) so
    the model learns the key->value recall *algorithm* on easy short contexts
    first, then generalises to longer lags, instead of being thrown straight at
    lag=256 with almost no signal.

    Each sequence has `n_queries` supervised answer positions (instead of 1),
    multiplying the learning signal per step; lr uses linear warmup + cosine.
    """
    n_steps = int(n_steps)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    warmup = max(1, int(0.05 * n_steps))
    stage = 0
    for step_i in range(n_steps):
        # advance curriculum stage by progress
        si = min(len(stages) - 1, (step_i * len(stages)) // max(1, n_steps))
        lag = stages[si]
        if step_i < warmup:
            cur_lr = lr * (step_i + 1) / warmup
        else:
            prog = (step_i - warmup) / max(1, n_steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        x, y = gen_mqar(batch, n_pairs, lag, span, device, n_queries=n_queries)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model.forward_train(x, y)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                   ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        stage = si
    model.eval()
    return model


def run_recall(model, device, lags=(256, 512, 1024, 4096, 8192), trials=16, batch=8,
               fine_tune=False, ft_steps=1000, n_queries=4):
    if fine_tune:
        # curriculum fine-tune (short -> long lags), multi-query targets so the
        # model actually gets enough signal to learn MQAR (see docstring above)
        model = fine_tune_mqar_curriculum(model, device, n_steps=ft_steps,
                                          batch=max(batch, 16), n_queries=n_queries)
    model.eval()
    res = {}
    for lag in lags:
        accs = []
        for _ in range(trials):
            x, y = gen_mqar(batch, 4, lag, 16, device, n_queries=n_queries)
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
                    tok = ids[:, -1:]
                    _, states = model.step(tok, states)
                dt = time.time() - t0
                tok_s = n_gen / dt
            else:
                logits, _ = model.forward_train(ids, ids)
                dt = time.time() - t0
                tok_s = L / dt
        peak = torch.cuda.max_memory_allocated() / 1e9
        res[L] = {"tok_s": tok_s, "peak_vram_gb": peak}
        print(f"    ctx={L}: {tok_s:,.1f} tok/s, peak {peak:.2f} GB", flush=True)
    return res


def _sample(model, tokenizer, device, prompt_ids, gen_len=64, temperature=0.8):
    """Greedy-ish autogregressive sampling; returns list of token ids."""
    model.eval()
    ids = list(prompt_ids)
    if hasattr(model, "prefill") and hasattr(model, "step"):
        states = model.prefill(torch.tensor([ids[:1024]], device=device))[1]
        for _ in range(gen_len):
            logits, states = model.step(torch.tensor([ids[-1]], device=device), states)
            logits = logits[0].float() / temperature
            nxt = int(torch.argmax(logits).item())
            ids.append(nxt)
            if tokenizer.eot_id is not None and nxt == tokenizer.eot_id:
                break
    else:
        # no decode API: extend via full forward in a loop (slow but correct)
        for _ in range(gen_len):
            ctx = torch.tensor([ids[-1024:]], device=device)
            logits = model.forward(ctx)[0] / temperature
            nxt = int(torch.argmax(logits[-1]).item())
            ids.append(nxt)
            if tokenizer.eot_id is not None and nxt == tokenizer.eot_id:
                break
    return ids


def run_lm_quality(model, tokenizer, device, val_ids, block=512, n_windows=16):
    """Token-prediction quality: held-out perplexity (fluency proxy).

    Returns (perplexity, bpb) on real held-out text.  Lower perplexity = better
    next-token prediction = more fluent/coherent language modeling.
    """
    model.eval()
    byte_len = torch.tensor([len(b) for b in tokenizer.vocab], device=device)
    total_nats = 0.0; total_bytes = 0; total_tokens = 0
    starts = np.linspace(0, len(val_ids) - block - 1, n_windows, dtype=np.int64)
    with torch.no_grad():
        for s in starts:
            xb = torch.tensor([val_ids[s:s+block]], dtype=torch.long, device=device)
            yb = torch.tensor([val_ids[s+1:s+block+1]], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, _ = model.forward_train(xb, yb)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1),
                                 reduction="sum")
            total_nats += float(ce.item())
            total_bytes += int(byte_len[yb].sum().item())
            total_tokens += yb.numel()
    ppl = math.exp(total_nats / max(1, total_tokens))
    bpb = total_nats / max(1, total_bytes) / math.log(2)
    return ppl, bpb


def run_generation(model, tokenizer, device, prompt, gen_len=128, n_seeds=3, temperature=0.8):
    """Generate text and score coherence: mean repetition rate (lower = more diverse/fluent).

    Returns (mean_repetition, sample_text): repetition = fraction of generated
    tokens that are repeats of a recent bigram/trigram (a cheap fluency proxy).
    A well-trained LM produces novel-coherent text; a collapsed LM loops.
    """
    model.eval()
    prompt_ids = tokenizer.encode(prompt)
    reps = []
    all_text = []
    for _ in range(n_seeds):
        ids = _sample(model, tokenizer, device, prompt_ids, gen_len, temperature)
        gen = ids[len(prompt_ids):]
        all_text.append(tokenizer.decode(gen))
        # repetition: fraction of tokens that repeat the previous token (a naive
        # loop detector) -- a collapsed model gets this near 1.0.
        if len(gen) >= 2:
            same = sum(1 for a, b in zip(gen, gen[1:]) if a == b) / (len(gen) - 1)
            reps.append(same)
    mean_rep = float(np.mean(reps)) if reps else 1.0
    return mean_rep, all_text[0] if all_text else ""


def plot_results(results: Dict, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")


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
