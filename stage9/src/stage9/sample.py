"""Sample text from a trained EIGRN model (inference).

Mirrors stage7's sampling loop: load a checkpoint, seed from a prompt (or a
random context from the val corpus), then autoregressively sample ``--gen-len``
tokens and decode them.

Uses EIGRN's ``prefill`` (chunk-parallel, C=64) for the prompt and ``step``
(C=1) for each generated token, exercising the episodic memory across chunks.

Usage:

    uv run stage9-sample --checkpoint checkpoints/stage9_final.pt \
        --prompt "Once upon a time" \
        --gen-len 200 --temperature 0.8

    # or seed a random context from the val stream (stage7-style):
    uv run stage9-sample --checkpoint checkpoints/stage9_final.pt \
        --val data/fwe_bpe_val.bin --gen-len 200
"""

from __future__ import annotations

import argparse
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from stage9 import EIGRN, EIGRNConfig, load_tokenizer

# Allow the EIGRNConfig dataclass to be unpickled with weights_only=True
# (train.py saves cfg in the checkpoint).
torch.serialization.add_safe_globals([EIGRNConfig])


@torch.no_grad()
def sample(
    model: EIGRN,
    tokenizer,
    context: list[int],
    gen_len: int,
    temperature: float,
    top_k: int,
    block_size: int,
    device: torch.device,
) -> list[int]:
    """Generate ``gen_len`` tokens given a token-id ``context``."""
    model.eval()
    ids = context.copy()

    # Prime the recurring state with the full prompt in one chunk-parallel pass.
    ctx_tensor = torch.tensor([ids], device=device)
    _, states = model.prefill(ctx_tensor)

    for _ in range(gen_len):
        # step needs the *single* new token id; during generation we feed the
        # last predicted token.
        last = torch.tensor([ids[-1]], device=device)
        logits, states = model.step(last, states)  # (1, V)
        probs = logits[0].float().div(temperature).softmax(dim=-1)
        if top_k > 0:
            v, _ = torch.topk(probs, min(top_k, probs.numel()))
            probs[probs < v[-1]] = 0.0
            probs = probs / probs.sum()
        nxt = torch.multinomial(probs, 1).item()
        ids.append(nxt)

        # respect the tokenizer's end-of-text token
        if tokenizer.eot_id is not None and nxt == tokenizer.eot_id:
            break

        # keep the running context bounded (for logging only; state already
        # carries full history)
        if len(ids) > block_size + gen_len:
            ids = ids[-block_size:]

    return ids


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Sample from a trained EIGRN model")
    p.add_argument("--checkpoint", required=True, help="path to a training checkpoint .pt")
    p.add_argument("--prompt", default="", help="text prompt (overrides --val)")
    p.add_argument("--val", default="", help="token .bin to seed a random context from")
    p.add_argument("--gen-len", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=0, help="0 = off")
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--device", default="")
    args = p.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    tokenizer = load_tokenizer()

    # -- load checkpoint -------------------------------------------------- #
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt.get("cfg")
    if cfg is None:
        # Harness checkpoints store {"model", "kind"} with no cfg. Rebuild the
        # config from the kind + a small registry matching run_all_evals.py.
        kind = ckpt.get("kind")
        HARB = {
            "m2_stage9_full": dict(d_model=768, n_layers=16, g_blocks=64, d_k=64,
                                  n_slots=128, top_r=4, use_memory=True, dense=False),
            "m3_stage9_no_mem": dict(d_model=768, n_layers=16, g_blocks=64, d_k=64,
                                    n_slots=128, top_r=4, use_memory=False, dense=False),
            "m4_stage9_dense": dict(d_model=768, n_layers=16, g_blocks=64, d_k=64,
                                   n_slots=128, top_r=4, use_memory=False, dense=True),
        }
        if kind in HARB:
            cfg = EIGRNConfig(vocab_size=tokenizer.vocab_size, **HARB[kind])
        else:
            # fall back to default 300M config (vocab from tokenizer)
            cfg = EIGRNConfig(vocab_size=tokenizer.vocab_size)
    model = EIGRN(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[stage9-sample] loaded {args.checkpoint} (step {ckpt.get('step','?')}, "
          f"{n_params/1e6:.1f}M params)")

    # -- build the prompt/context ---------------------------------------- #
    if args.prompt:
        context = tokenizer.encode(args.prompt)
        print(f"prompt: {tokenizer.decode(context)}")
    elif args.val:
        data = np.memmap(args.val, dtype=np.uint16, mode="r")
        start = np.random.randint(0, len(data) - args.block_size)
        context = data[start : start + args.block_size].astype("int64").tolist()
        print(f"context (random from val @ {start}): ...{tokenizer.decode(context[-60:])}")
    else:
        raise SystemExit("provide --prompt 'text' or --val path/to/token.bin")

    ids = sample(model, tokenizer, context, args.gen_len, args.temperature,
                 args.top_k, args.block_size, device)

    # Print only the newly-generated tail (after the prompt/context).
    print("\n--- generated ---")
    print(tokenizer.decode(ids[len(context):]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
