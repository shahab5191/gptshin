"""Context-length scaling sweep: quality, recall, memory and compute vs context.

For each model:
  * load its checkpoint; fine-tune a copy on the gap-retention curriculum
    (same as early_longcontext.py) so the recall test is meaningful.
  * for each context length L in --lengths:
      - natural-text quality: bpb on the last 256 tokens of an L-token val window
        (teacher forced, zero-shot)
      - gap-retention recall: accuracy at gap = L (noise filler, all 4 queries)
      - forward cost: wall time + peak VRAM of a B=1 forward of length L
  * catches CUDA OOM -> records oom_at and stops this model's sweep.
  * saves results/context_scaling_results.json

Usage:
    uv run python benchmarks/context_scaling.py \
        --models m5_eigrn_human,m0_transformer \
        --lengths 1024,2048,4096,8192,16384,32768
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_tasks as bt  # noqa: E402
import early_longcontext as el  # noqa: E402
from run_all_evals import build_model, CFGS  # noqa: E402

VOCAB = 16384


def load_model(kind, device, out="results"):
    m = build_model(kind, VOCAB, dict(CFGS[kind])).to(device)
    sd = torch.load(os.path.join(out, f"{kind}_final.pt"), map_location=device,
                    weights_only=True)
    m.load_state_dict(sd["model"])
    m.eval()
    return m


@torch.no_grad()
def measure_forward(model, L, device):
    """Wall time + peak VRAM of one B=1 forward at length L."""
    model.eval()
    ids = torch.randint(0, VOCAB, (1, L), device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, _ = model.forward_train(ids, ids)
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    del logits, ids
    torch.cuda.empty_cache()
    return dt, peak


@torch.no_grad()
def bpb_at_len(model, val_ids, L, byte_len, device, n_windows=4, tail=256):
    """Teacher-forced bpb over the last `tail` tokens of an L-token val window."""
    model.eval()
    starts = np.linspace(0, len(val_ids) - L - 2, n_windows, dtype=np.int64)
    tot_nats = 0.0
    tot_bytes = 0
    for s in starts:
        x = np.asarray(val_ids[s:s + L], dtype=np.int64)[None]
        y = np.asarray(val_ids[s + 1:s + L + 1], dtype=np.int64)[None]
        xb = torch.from_numpy(x).to(device)
        yb = torch.from_numpy(y).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model.forward_train(xb, yb, logit_slice=tail)
        ce = F.cross_entropy(
            logits[:, -tail:].reshape(-1, logits.shape[-1]),
            yb[:, -tail:].reshape(-1), reduction="sum")
        tot_nats += float(ce.item())
        tot_bytes += int(byte_len[yb[:, -tail:]].sum().item())
        del logits, xb, yb
    return tot_nats / max(1, tot_bytes) / math.log(2)


@torch.no_grad()
def _accuracy_lean(model, x, y, device, tail):
    """Accuracy on the last `tail` positions using logit_slice (lean memory)."""
    model.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, _ = model.forward_train(x, y, logit_slice=tail)
        preds = logits.argmax(-1)
    ys = y[:, -tail:]
    mask = ys != -100
    return float((preds == ys).masked_select(mask).sum().item()) / max(1, mask.sum().item())


def recall_params_for(L):
    """(trials, batch, n_queries) so targets-per-condition stays ~>=32 while
    the per-forward token count stays feasible at long contexts."""
    if L <= 2048:
        return 8, 8, 4
    if L <= 8192:
        return 6, 4, 4
    if L <= 16384:
        return 4, 2, 4
    # long context: batch=1 + many queries/sequence (same targets, 1/2 the
    # activation memory; needed because batch=2 logits blow up at 131k+)
    return 4, 1, 16


def sweep_model(kind, args, device, byte_len, val_ids):
    print(f"\n=== {kind} ===", flush=True)
    model = load_model(kind, device, args.out)          # clean (unmodified) model
    # fine-tune a copy on gap-retention curriculum (equal across models)
    m_ft = copy.deepcopy(model)
    print("  fine-tuning (gap-retention curriculum) ...", flush=True)
    el.fine_tune_curriculum(m_ft, device, el.gap_sampler(device, 16),
                            n_steps=args.ft_steps)
    torch.cuda.empty_cache()

    res = {"bpb": {}, "recall_noise": {}, "cost": {}, "oom_at": None}
    lengths = [int(x) for x in args.lengths.split(",")]
    for L in lengths:
        try:
            # 1) forward cost at context L (B=1) -- clean model
            dt, peak = measure_forward(model, L, device)
            res["cost"][str(L)] = {"sec": dt, "tok_s": L / max(dt, 1e-6),
                                   "peak_vram_gb": peak}
            print(f"  L={L:6d}: forward {dt:.2f}s ({L/dt:,.0f} tok/s), "
                  f"peak {peak:.2f} GB", flush=True)

            # 2) natural-text bpb -- must be the CLEAN model (the fine-tuned
            #    copy has been specialised on the synthetic task)
            nw = 4 if L <= 32768 else 2
            bpb = bpb_at_len(model, val_ids, L, byte_len, device, n_windows=nw)
            res["bpb"][str(L)] = bpb
            print(f"           bpb(last 256 tok) = {bpb:.4f}", flush=True)

            # 3) gap-retention recall at gap = L -- the fine-tuned copy
            trials, batch, nq = recall_params_for(L)
            accs = []
            for _ in range(trials):
                x, y = el.gen_gap_retention(batch, 4, L, el.SPAN, device,
                                            n_queries=nq, filler="noise")
                accs.append(_accuracy_lean(m_ft, x, y, device, tail=2 * nq))
            acc = float(np.mean(accs))
            res["recall_noise"][str(L)] = acc
            print(f"           recall@gap{L} = {acc*100:.1f}%  "
                  f"({trials}x{batch}x{nq} targets={trials*batch*nq})",
                  flush=True)

        except torch.OutOfMemoryError:
            print(f"  L={L}: OOM -> stopping sweep for {kind}", flush=True)
            res["oom_at"] = L
            torch.cuda.empty_cache()
            break

    del m_ft, model
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="m5_eigrn_human,m0_transformer")
    ap.add_argument("--lengths", default="1024,2048,4096,8192,16384,32768")
    ap.add_argument("--out", default="results")
    ap.add_argument("--val", default="data/fwe_bpe_val.bin")
    ap.add_argument("--ft-steps", type=int, default=1000)
    ap.add_argument("--device", default="")
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    from eigrn import load_tokenizer
    tokenizer = load_tokenizer()
    byte_len = torch.tensor([len(b) for b in tokenizer.vocab], device=device)
    val_ids = np.memmap(args.val, dtype=np.uint16, mode="r")

    path = os.path.join(args.out, "context_scaling_results.json")
    all_res = json.load(open(path)) if os.path.exists(path) else {}

    for kind in args.models.split(","):
        new = sweep_model(kind, args, device, byte_len, val_ids)
        old = all_res.get(kind, {"bpb": {}, "recall_noise": {}, "cost": {}, "oom_at": None})
        for k in ("bpb", "recall_noise", "cost"):
            old.setdefault(k, {}).update(new.get(k, {}))
        if new.get("oom_at") is None:
            old["oom_at"] = None
        else:
            old["oom_at"] = new["oom_at"]
        all_res[kind] = old
        with open(path, "w") as f:
            json.dump(all_res, f, indent=2)
        print(f"  (saved {path})", flush=True)

    print("\n=== SUMMARY ===")
    for kind, r in all_res.items():
        print(kind, "oom_at =", r.get("oom_at"))
        for L in r.get("bpb", {}):
            c = r["cost"].get(L, {})
            print(f"  L={L:>6}: bpb={r['bpb'][L]:.4f}  recall={r['recall_noise'].get(L, float('nan'))*100:.1f}%  "
                  f"peak={c.get('peak_vram_gb', 0):.2f}GB  {c.get('tok_s', 0):,.0f} tok/s")


if __name__ == "__main__":
    main()
