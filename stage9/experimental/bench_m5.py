"""Short, locked GPU / CPU benchmark for EIGRN-Human (m5) baseline vs optimized.

Usage (GPU must be wrapped in the shared lock):
    PYTHONPATH=stage9/src:stage9/experimental eigrn/.venv/bin/python \
        stage9/experimental/bench_m5.py --impl baseline --batch 2 --seq 1024

    python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
        env PYTHONPATH=stage9/src:stage9/experimental eigrn/.venv/bin/python \
        stage9/experimental/bench_m5.py --impl opt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage9" / "src"))
sys.path.insert(0, str(ROOT / "stage9" / "experimental"))

import torch
import torch.nn.functional as F

from stage9 import make_eigrn_human
from stage9.config import eigrn_human_config


def build_model(impl: str, vocab_size: int, device: torch.device, compile_model: bool = False):
    torch.manual_seed(0)
    if impl == "baseline":
        model = make_eigrn_human(vocab_size=vocab_size).to(device)
    elif impl == "opt":
        from opt_m5 import make_optimized_eigrn_human

        model = make_optimized_eigrn_human(vocab_size=vocab_size, device=device).to(device)
    else:
        raise ValueError(impl)
    if compile_model:
        # EIGRN has no nn.Module.forward: training calls forward_train directly,
        # so compile that real entry point (fullgraph, default mode).
        model.forward_train = torch.compile(model.forward_train, fullgraph=True)
    return model


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["baseline", "opt"], default="baseline")
    p.add_argument("--vocab", type=int, default=16384)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--aux-weight", type=float, default=0.0)
    p.add_argument("--no-autocast", action="store_true")
    p.add_argument("--optimizer", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--json-out", default="")
    p.add_argument("--device", default="")
    args = p.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_autocast = device.type == "cuda" and not args.no_autocast
    model = build_model(args.impl, args.vocab, device, args.compile)
    model.train()
    opt = None
    if args.optimizer:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    n_params = sum(p.numel() for p in model.parameters())
    g = torch.Generator(device="cpu").manual_seed(123)
    x = torch.randint(0, args.vocab, (args.batch, args.seq), generator=g).to(device)
    y = torch.randint(0, args.vocab, (args.batch, args.seq), generator=g).to(device)

    def step():
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ) if use_autocast else torch.autocast(device_type="cpu", enabled=False):
            logits, aux = model.forward_train(x, y)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            aux_total = sum(v.float() for v in aux.values()) if aux else torch.zeros((), device=device)
            loss = ce + args.aux_weight * aux_total
        loss.backward()
        if opt is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        return float(ce.detach()), float(aux_total.detach())

    # warmup
    for _ in range(args.warmup):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    prof = None
    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False)
        prof.__enter__()

    if device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.steps):
            ce_v, aux_v = step()
        end.record()
        torch.cuda.synchronize()
        elapsed = start.elapsed_time(end) / 1000.0
    else:
        t0 = time.perf_counter()
        for _ in range(args.steps):
            ce_v, aux_v = step()
        elapsed = time.perf_counter() - t0

    if prof is not None:
        prof.__exit__(None, None, None)
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=35))

    peak_gb = 0.0
    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
    toks_per_s = args.batch * args.seq * args.steps / max(elapsed, 1e-9)
    res = {
        "impl": args.impl,
        "device": str(device),
        "params_m": n_params / 1e6,
        "batch": args.batch,
        "seq": args.seq,
        "steps": args.steps,
        "autocast_bf16": use_autocast,
        "optimizer": args.optimizer,
        "compile": args.compile,
        "elapsed_s": elapsed,
        "ms_per_step": 1000.0 * elapsed / args.steps,
        "tok_per_s": toks_per_s,
        "peak_vram_gb": peak_gb,
        "last_ce": ce_v,
        "last_aux": aux_v,
    }
    print(json.dumps(res, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
