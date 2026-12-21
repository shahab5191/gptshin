"""Causality check: logits at position t must not depend on tokens > t.

Usage:
  uv run python benchmarks/check_causality.py --kind m7_eigrn_walker \
      [--cfg '{"goal_inject":"token"}'] [--T 528] [--pos 10] [--device cpu]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from run_all_evals import CFGS, build_model
from eigrn import load_tokenizer


def reset_memory_counters(model):
    for m in model.modules():
        if hasattr(m, "step_counter") and torch.is_tensor(m.step_counter):
            m.step_counter.zero_()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="m7_eigrn_walker")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--cfg-file", default="")
    ap.add_argument("--T", type=int, default=528)
    ap.add_argument("--pos", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    over = json.loads(args.cfg)
    if args.cfg_file:
        over.update(json.load(open(args.cfg_file)))
    cfg = {**CFGS[args.kind], **over}
    dev = torch.device(args.device)
    tok = load_tokenizer()
    torch.manual_seed(0)
    model = build_model(args.kind, tok.vocab_size, cfg).eval().to(dev)
    # make goal adapters nonzero so the goal stream is active if present
    if getattr(model, "goal_stack", None) is not None:
        with torch.no_grad():
            for lin in getattr(model.goal_stack, "adapter", []):
                torch.nn.init.normal_(lin.weight, std=0.1)
                torch.nn.init.zeros_(lin.bias)
    # activate the think-loop output paths too (zero-init by default)
    with torch.no_grad():
        for mod in model.modules():
            if hasattr(mod, "think_bq") and hasattr(mod, "think_ba"):
                for lin in (mod.think_bq, mod.think_ba):
                    torch.nn.init.normal_(lin.weight, std=0.05)
                    torch.nn.init.zeros_(lin.bias)
    T = args.T
    torch.manual_seed(1)
    a = torch.randint(0, tok.vocab_size, (1, T))
    b = a.clone()
    b[0, args.pos] = (b[0, args.pos] + 1) % tok.vocab_size

    def run(x):
        reset_memory_counters(model)
        torch.manual_seed(777)  # identical random memory-init keys
        with torch.no_grad():
            if dev.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model.forward_train(x.to(dev), x.to(dev))
            else:
                logits, _ = model.forward_train(x, x)
        return logits.float().cpu()

    la, lb = run(a), run(b)
    d = (la[0] - lb[0]).abs().max(dim=-1).values
    leak = float(d[: args.pos].max())
    nz = (d > 1e-5).nonzero()
    first = int(nz[0]) if len(nz) else None
    print(f"kind={args.kind} overrides={over} T={T} changed_pos={args.pos}")
    print(f"first differing logit position: {first} (expected >= {args.pos})")
    print(f"max logit diff at positions < {args.pos}: {leak:.3e}  -> "
          f"{'CAUSAL' if leak < 1e-4 else 'LEAKY'}")
    return 0 if leak < 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
