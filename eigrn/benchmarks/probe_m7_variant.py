"""Short probe: train an m7 lazy-walker variant from scratch and log val_bpb.

Uses the same m7_eigrn_walker config as run_all_evals.py, with arbitrary
config overrides via --cfg (JSON), and writes to its own log dir so it never
touches the main training runs.

Usage:
  uv run python benchmarks/probe_m7_variant.py --name slow03 --steps 1000 \
      --cfg '{"goal_max_rate": 0.03}'
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import harness_core as hc  # noqa: E402
from run_all_evals import CFGS, build_model  # noqa: E402
from eigrn import load_tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", default="m7_eigrn_walker")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--cfg", default="{}", help="JSON overrides for m7 config")
    ap.add_argument("--aux-weight", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=12)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-total-steps", type=int, default=5000,
                    help="cosine schedule horizon (default matches the 5k main runs)")
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--save-model", action="store_true",
                    help="save final model weights for diagnostics")
    ap.add_argument("--out", default="results/probes/m7")
    ap.add_argument("--data", default="data/fwe_bpe_train.bin")
    ap.add_argument("--val", default="data/fwe_bpe_val.bin")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    overwrite = json.loads(args.cfg)
    cfg = {**CFGS[args.kind], **overwrite}

    device = torch.device("cuda")
    tokenizer = load_tokenizer()
    vocab = tokenizer.vocab_size
    torch.manual_seed(0)
    model = build_model(args.kind, vocab, cfg).to(device)
    n_tot = sum(p.numel() for p in model.parameters())
    n_emb = model.embed.weight.numel()
    print(f"[probe {args.name}] total {n_tot/1e6:.2f}M nonembed {(n_tot-n_emb)/1e6:.2f}M "
          f"cfg_overrides={overwrite} aux_weight={args.aux_weight}", flush=True)

    data = hc.load_tokens(args.data)
    val = hc.load_tokens(args.val)
    grad_accum = max(1, 65536 // (args.micro_batch * args.block_size))
    tps = args.micro_batch * args.block_size * grad_accum
    warmup = max(1, 2_000_000 // tps)
    m = hc.train_model(
        model, args.name, data, val, tokenizer, device,
        argparse.Namespace(
            block_size=args.block_size, micro_batch=args.micro_batch,
            grad_accum=grad_accum, steps=args.steps, lr=args.lr,
            lr_total_steps=args.lr_total_steps,
            weight_decay=0.01, warmup=warmup, min_lr_ratio=0.1,
            log_every=args.log_every, save_every=10**9,
            aux_weight=args.aux_weight),
        args.out)
    summary = {"name": args.name, "kind": args.kind, "cfg_overrides": overwrite,
               "aux_weight": args.aux_weight, "steps": args.steps,
               "tokens_per_step": tps, "total_params": n_tot,
               "nonembed_params": n_tot - n_emb, **m}
    with open(os.path.join(args.out, f"{args.name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if args.save_model:
        torch.save({"model": model.state_dict()},
                   os.path.join(args.out, f"{args.name}_model.pt"))
    print("[probe done]", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
