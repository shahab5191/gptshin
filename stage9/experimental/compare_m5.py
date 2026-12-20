"""Numerical equivalence check: baseline m5 vs optimized m5 prototype.

Compares logits, aux losses, sparsity, and parameter gradients (with the same
initial weights and the same initial memory keys) under identical seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stage9" / "src"))
sys.path.insert(0, str(ROOT / "stage9" / "experimental"))

import torch
import torch.nn.functional as F

from stage9.config import eigrn_human_config
from stage9.models.eigrn import EIGRN
from opt_m5 import patch_model


def make_pair(args, device):
    over = {}
    if args.small:
        over = dict(
            d_model=64,
            n_layers=2,
            g_blocks=8,
            d_k=16,
            n_slots=32,
            top_r=2,
            chunk_size=16,
        )
    if args.chunk_size:
        over["chunk_size"] = args.chunk_size
    cfg = eigrn_human_config(vocab_size=args.vocab, **over)
    torch.manual_seed(0)
    base = EIGRN(cfg).to(device)
    opt = EIGRN(cfg).to(device)
    opt.load_state_dict(base.state_dict())
    patch_model(opt)
    base.train()
    opt.train()
    return base, opt, cfg


def reset_counters(model):
    for b in model.blocks:
        b.memory.step_counter.zero_()
        if "_opt_step" in b.memory.__dict__:
            b.memory._opt_step = 0


def run(model, x, y, seed=123):
    reset_counters(model)
    torch.manual_seed(seed)
    logits, aux = model.forward_train(x, y)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    sparsity = model.get_sparsity()
    return logits, aux, loss, sparsity


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--small", action="store_true", default=False)
    p.add_argument("--vocab", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seq", type=int, default=64)
    p.add_argument("--chunk-size", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--autocast", action="store_true")
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--compile", action="store_true", help="compile optimized forward_train (fullgraph)")
    args = p.parse_args(argv)

    if args.small is False and args.vocab == 128:
        # default is the small config unless caller explicitly disables it; keep
        # --small accepted for clarity and enable it by default for tiny runs
        args.small = True

    device = torch.device(args.device)
    base, opt, cfg = make_pair(args, device)
    if args.compile:
        opt.forward_train = torch.compile(opt.forward_train, fullgraph=True)
    g = torch.Generator().manual_seed(7)
    x = torch.randint(0, args.vocab, (args.batch, args.seq), generator=g).to(device)
    y = torch.randint(0, args.vocab, (args.batch, args.seq), generator=g).to(device)

    def wrapped(model):
        reset_counters(model)
        torch.manual_seed(123)
        if args.autocast and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, aux = model.forward_train(x, y)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        else:
            logits, aux = model.forward_train(x, y)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        return logits.detach(), {k: v.detach() for k, v in aux.items()}, loss.detach(), model.get_sparsity()

    lb, ab, lossb, spb = wrapped(base)
    lo, ao, losso, spo = wrapped(opt)

    diff_logits = (lb.float() - lo.float()).abs()
    res = {
        "cfg": {
            "d_model": cfg.d_model, "n_layers": cfg.n_layers, "chunk_size": cfg.chunk_size,
            "vocab": args.vocab, "batch": args.batch, "seq": args.seq,
            "device": str(device), "autocast": bool(args.autocast and device.type == "cuda"),
        },
        "logits_max_abs": float(diff_logits.max()),
        "logits_mean_abs": float(diff_logits.mean()),
        "loss_base": float(lossb),
        "loss_opt": float(losso),
        "loss_abs_diff": float((lossb - losso).abs()),
        "aux_base": {k: float(v) for k, v in ab.items()},
        "aux_opt": {k: float(v) for k, v in ao.items()},
        "sparsity_base": float(spb),
        "sparsity_opt": float(spo),
    }
    grad_diffs = {}
    max_g = 0.0
    for (nb, pb), (no, po) in zip(base.named_parameters(), opt.named_parameters()):
        assert nb == no
        if pb.grad is None or po.grad is None:
            continue
        d = float((pb.grad.float() - po.grad.float()).abs().max())
        rel = float(
            (pb.grad.float() - po.grad.float()).norm()
            / (pb.grad.float().norm().clamp_min(1e-8))
        )
        grad_diffs[nb] = {"max_abs": d, "rel": rel}
        max_g = max(max_g, d)
    # summarize by parameter type
    worst = sorted(grad_diffs.items(), key=lambda kv: kv[1]["rel"], reverse=True)[:8]
    res["grad_max_abs"] = max_g
    res["grad_worst_rel"] = worst
    print(json.dumps(res, indent=2))
    ok = res["logits_max_abs"] <= args.tol and max_g <= max(args.tol * 10, 1e-2)
    if not ok:
        print("WARNING: tolerance exceeded", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
