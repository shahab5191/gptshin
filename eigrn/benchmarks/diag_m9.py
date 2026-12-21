"""Diagnostics for m9 (LTM promotion + think loop + goal stream).

Usage:
  uv run python benchmarks/diag_m9.py --ckpt results/m9_eigrn_cognitive_state.pt \
      --kind m9_eigrn_cognitive [--device cpu] [--T 2048]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F

from run_all_evals import CFGS, build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--kind", default="m9_eigrn_cognitive")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--T", type=int, default=2048)
    args = ap.parse_args()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    p = os.path.join(root, "stage9", "src")
    if p not in sys.path:
        sys.path.insert(0, p)
    cfg = {**CFGS[args.kind], **json.loads(args.cfg)}
    dev = torch.device(args.device)
    m = build_model(args.kind, 16384, cfg).eval().to(dev)
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        m.load_state_dict(sd["model"])
        print("ckpt step:", sd.get("step", "?"))
    val = np.memmap(
        os.path.join(os.path.dirname(__file__), "..", "data", "fwe_bpe_val.bin"),
        dtype=np.uint16, mode="r",
    )
    T = args.T
    ids = torch.tensor(val[10000:10000 + T].astype(np.int64)[None]).to(dev)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16,
                                         enabled=dev.type == "cuda"):
        logits, states = m.prefill(ids)
    print(f"prefill T={T}: logits {tuple(logits.shape)}")
    for i, st in enumerate(states):
        if i not in (0, 1, 3, 7):
            continue
        lt = st.mem_lt
        nz_lt = int((lt.masks.abs().sum(-1) > 1e-4).sum().item()) if lt is not None else 0
        print(
            f"L{i}: STM persist max {float(st.persist.max()):.0f} nonzero "
            f"{int((st.persist > 0).sum())} | LTM slots {nz_lt} mask_max "
            f"{float(lt.masks.max()) if lt is not None else 0:.3f} age_min "
            f"{float(lt.ages.min()) if lt is not None else -1:.0f} | "
            f"lterm_gain σ={float(torch.sigmoid(m.blocks[i].lterm_gain)):.3f}"
        )
    # think module norms
    for i in (0, 3, 7):
        b = m.blocks[i]
        print(
            f"L{i} think: |bq|={float(b.think_bq.weight.norm()):.4f} "
            f"|ba|={float(b.think_ba.weight.norm()):.4f} "
            f"|cell|={float(b.think_cell.weight_ih.norm()):.3f}"
        )
    # goal-aux alignment on a batch (quick)
    x = torch.tensor(np.stack([val[10000:10000 + 1024],
                               val[60000:60000 + 1024]]).astype(np.int64)).to(dev)
    y = torch.tensor(np.stack([val[10001:10001 + 1024],
                               val[60001:60001 + 1024]]).astype(np.int64)).to(dev)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16,
                                         enabled=dev.type == "cuda"):
        logits, aux = m.forward_train(x, y)
    ce = float(F.cross_entropy(logits.reshape(-1, 16384), y.reshape(-1)))
    print(f"val batch CE {ce:.4f}  aux: " +
          ", ".join(f"{k}={float(v):.5f}" for k, v in aux.items()))


if __name__ == "__main__":
    main()
