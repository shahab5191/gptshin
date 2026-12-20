"""Short probe: train one m5-EIGRN (stage9) variant from scratch and log val_bpb.

Usage:
  uv run python benchmarks/probe_m5_variant.py --name thresh_only --steps 2000 \
      --learnable-threshold 1 --gain-bias 0
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import harness_core as hc  # noqa: E402
from run_all_evals import CFGS  # noqa: E402
from eigrn import load_tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--impl", choices=["stage9", "eigrn"], default="stage9")
    ap.add_argument("--learnable-threshold", type=int, default=1)
    ap.add_argument("--gain-bias", type=int, default=0)
    ap.add_argument("--gain-bias-init", type=float, default=0.0)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--out", default="results/probes")
    ap.add_argument("--data", default="data/fwe_bpe_train.bin")
    ap.add_argument("--val", default="data/fwe_bpe_val.bin")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")
    tokenizer = load_tokenizer()
    vocab = tokenizer.vocab_size

    if args.impl == "eigrn":
        # original (pre-stage9) eigrn implementation, same m5 flags
        from eigrn import EIGRN, EIGRNConfig
        c = EIGRNConfig(
            vocab_size=vocab, use_memory=True, temporal_memory=True,
            read_threshold=0.5, write_topk=3, write_threshold=0.3,
            coactivate=True, **dict(CFGS["m5_eigrn_human"]))
        model = EIGRN(c).to(device)
    else:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        for p in (os.path.join(root, "stage9", "src"),
                  os.path.join(root, "stage9", "experimental")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from opt_m5 import make_optimized_eigrn_human

        model = make_optimized_eigrn_human(
            vocab,
            learnable_read_threshold=bool(args.learnable_threshold),
            gain_bias=bool(args.gain_bias),
            gain_bias_init=args.gain_bias_init,
            **dict(CFGS["m5_eigrn_human"]),
        ).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"[probe {args.name}] impl={args.impl} params {n} "
          f"learnable_threshold={args.learnable_threshold} gain_bias={args.gain_bias} "
          f"gb_init={args.gain_bias_init}", flush=True)

    data = hc.load_tokens(args.data)
    val = hc.load_tokens(args.val)
    grad_accum = max(1, 65536 // (args.micro_batch * args.block_size))
    m = hc.train_model(
        model, args.name, data, val, tokenizer, device,
        argparse.Namespace(
            block_size=args.block_size, micro_batch=args.micro_batch,
            grad_accum=grad_accum, steps=args.steps, lr=3e-4,
            weight_decay=0.01, warmup=30, min_lr_ratio=0.1,
            log_every=250, save_every=1000, aux_weight=0.0),
        args.out)
    print("[probe]", args.name, m, flush=True)


if __name__ == "__main__":
    main()
