"""Goal-stack dynamics diagnostics for an m6/m7 checkpoint.

Usage:
  uv run python benchmarks/diag_goal.py --ckpt results/m7_eigrn_walker_state.pt \
      --kind m7_eigrn_walker [--device cpu]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F

from run_all_evals import CFGS, build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--kind", default="m7_eigrn_walker")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--T", type=int, default=1024)
    args = ap.parse_args()

    import json
    import sys as _sys
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    p = os.path.join(root, "stage9", "src")
    if p not in _sys.path:
        _sys.path.insert(0, p)

    cfg = {**CFGS[args.kind], **json.loads(args.cfg)}
    dev = torch.device(args.device)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    step = sd.get("step", "?")
    m = build_model(args.kind, 16384, cfg).eval().to(dev)
    m.load_state_dict(sd["model"])
    print(f"ckpt step: {step}  kind: {args.kind}  device: {dev}")

    T = args.T
    C = cfg["chunk_size"]
    S = (T + C - 1) // C
    val = np.memmap(os.path.join(os.path.dirname(__file__), "..", "data", "fwe_bpe_val.bin"),
                    dtype=np.uint16, mode="r")
    starts = [10000, 60000][: args.batch]
    xb = torch.tensor(np.stack([val[s:s + T] for s in starts]).astype(np.int64)).to(dev)
    yb = torch.tensor(np.stack([val[s + 1:s + 1 + T] for s in starts]).astype(np.int64)).to(dev)

    token_mode = cfg.get("goal_mode", "chunk") == "token"
    recs = {}
    if token_mode:
        og = m.goal_stack.forward_token

        def gw(i, x, gp, gs, use_fused_scan=True, chunk_size=None):
            o = og(i, x, gp, gs, use_fused_scan=use_fused_scan,
                   chunk_size=chunk_size)
            r = m.goal_stack.max_rate * torch.sigmoid(
                m.goal_stack.rate_proj[i](x)
                + m.goal_stack.rate_bias[i].view(1, 1, -1)
            )
            recs[i] = (o[0].detach().float(), o[1].detach().float(),
                       o[2].detach().float(), o[3].detach().float(),
                       r.detach().float())
            return o

        m.goal_stack.forward_token = gw
    else:
        og = m.goal_stack.forward

        def gw(i, pool, gp, gs):
            o = og(i, pool, gp, gs)
            recs[i] = (o[0].detach().float(), o[1].detach().float(),
                       o[2].detach().float(), o[3].detach().float(), None)
            return o

        m.goal_stack.forward = gw

    Ainfo = {}
    for i in [0, 4, 7]:
        if i >= cfg["n_layers"]:
            continue
        blk = m.blocks[i]
        orig = blk.forward

        def mk(orig, blk, i):
            def bw(x, h0, mem0, goal_bq=None, goal_ba=None, *args, **kwargs):
                out = orig(x, h0, mem0, goal_bq=goal_bq, goal_ba=goal_ba,
                           *args, **kwargs)
                if goal_ba is not None:
                    z = blk.norm1(x)
                    Ainfo[i] = (blk.W_a(z).float().detach(), goal_ba.detach().float())
                return out
            return bw
        blk.forward = mk(orig, blk, i)

    cap = {}
    h = m.norm.register_forward_hook(
        lambda mod, inp, out: cap.__setitem__("x", out.detach().float()))
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16,
                                         enabled=dev.type == "cuda"):
        logits, aux = m.forward_train(xb, yb)
    h.remove()
    ce = float(F.cross_entropy(logits.reshape(-1, 16384), yb.reshape(-1)))
    x = cap["x"]
    xc = torch.stack([x[:, s * C:min((s + 1) * C, T)].mean(1) for s in range(S)], dim=1)
    pers = float(F.mse_loss(xc[:, :-1], xc[:, 1:]))
    glob = float(F.mse_loss(xc[:, 1:].mean(dim=(0, 1), keepdim=True).expand_as(xc[:, 1:]),
                            xc[:, 1:]))
    gm = float(aux["goal"]) if "goal" in aux else float("nan")
    gw = cfg.get("goal_aux_weight", 0.0)
    print(f"CE {ce:.4f} | goal aux {gm:.5f} (MSE {gm / gw if gw else float('nan'):.4f}) "
          f"| persistence {pers:.4f} | global-mean {glob:.4f}")

    print("\n=== dynamics per layer ===")
    for l in sorted(recs):
        g, hh, bq, ba, r = recs[l]
        gn = float(g.norm(dim=-1).mean())
        if token_mode:
            adj = float(F.cosine_similarity(g[:, 1:], g[:, :-1], dim=-1).mean())
            xd = float((g[0] - g[1]).norm(dim=-1).mean() / max(gn, 1e-9))
            ba_adj = float(F.cosine_similarity(ba[:, 1:], ba[:, :-1], dim=-1).mean())
            med_life = float(1.0 / r.reshape(-1).median())
            rtxt = f" | rate med={float(r.reshape(-1).median()):.4f} life~{med_life:.0f} tok"
        else:
            adj = xd = ba_adj = float("nan")
            rtxt = ""
        bqm = float(bq.mean(dim=(0, 1)).norm())
        bqs = float(bq.std(dim=(0, 1)).norm())
        bam = float(ba.mean(dim=(0, 1)).norm())
        bas = float(ba.std(dim=(0, 1)).norm())
        if l in (0, 1, 2, 4, 7) or l == len(recs) - 1:
            print(f"L{l}: |g|={gn:.2f} tadj={adj:.4f} xbatch={xd:.0%} | "
                  f"ΔQ rms={float(bq.pow(2).mean(-1).sqrt().mean()):.2f} mean={bqm:.2f} std={bqs:.2f} | "
                  f"ΔA rms={float(ba.pow(2).mean(-1).sqrt().mean()):.2f} mean={bam:.1f} std={bas:.1f} "
                  f"tadj={ba_adj:.4f}{rtxt}")

    print("\n=== A gate saturation ===")
    for i in sorted(Ainfo):
        al, ba = Ainfo[i]
        Aw = torch.sigmoid(al)
        Awo = torch.sigmoid(al + ba)
        print(f"L{i}: A_logits std {al.std():.2f} ΔA rms {ba.pow(2).mean(-1).sqrt().mean():.2f} | "
              f"A mean {Aw.mean():.3f}->{Awo.mean():.3f} | "
              f"A>0.9 {(Aw > 0.9).float().mean():.2f}->{(Awo > 0.9).float().mean():.2f} | "
              f"A<0.1 {(Aw < 0.1).float().mean():.2f}->{(Awo < 0.1).float().mean():.2f}")
    print("scales q:", [round(v, 2) for v in m.goal_stack.q_scale.tolist()])
    print("scales a:", [round(v, 2) for v in m.goal_stack.a_scale.tolist()])


if __name__ == "__main__":
    main()
