#!/usr/bin/env python
"""Test the trained EIGRN (m2_eigrn_full) on token prediction.

Usage:
    uv run python test_prediction.py --prompt "The capital of France is"

Does three things to test token prediction / fluency:
  1. Next-token prediction: for a prompt, show the model's top-8 likely
     next tokens with probabilities (this is the literal "predict a token" test).
  2. Held-out perplexity (short): measure ppl + bpb on real val text
     (the canonical token-prediction quality score).
  3. Generation: autoregressively sample ~128 tokens and print the text.

Run with --device cpu if no GPU, and --ckpt to point at any *_final.pt.
"""
import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CKPT = "results/m2_eigrn_full_final.pt"
CFG = dict(d_model=768, n_layers=16, g_blocks=64, d_k=64, n_slots=128, top_r=4)


def build(device):
    from eigrn import EIGRN, EIGRNConfig
    c = EIGRNConfig(vocab_size=16384, use_memory=True, dense=False, **CFG)
    return EIGRN(c).to(device)


def load(ckpt, device):
    model = build(device)
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    state = sd.get("model", sd) if isinstance(sd, dict) else sd
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_next(model, tokenizer, device, prompt, topk=8, temperature=1.0):
    """Literal 'predict a token': logits for the token after `prompt`."""
    ids = tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                        enabled=device.type == "cuda"):
        logits, _ = model.forward_train(x, x)   # last position logits
    logits = logits[0, -1].float() / temperature
    probs = torch.softmax(logits, dim=-1)
    top = torch.topk(logits, topk)
    print(f"\n=== next-token prediction for: {prompt!r} ===")
    for p, idx in zip(top.values.tolist(), top.indices.tolist()):
        tok = tokenizer.decode([idx])
        print(f"  p={math.exp(p)/sum(math.exp(v) for v in top.values.tolist()):.4f}"
              f"  logit={p:.2f}  token={tok!r}")
    return top.indices[0].item()


@torch.no_grad()
def heldout_ppl(model, tokenizer, device, block=256, n_windows=4):
    """Small held-out perplexity / bpb on real val text."""
    import numpy as np
    val_path = "data/fwe_bpe_val.bin"
    val_ids = np.fromfile(val_path, dtype=np.uint16).astype(np.int64)
    byte_len = torch.tensor([len(b) for b in tokenizer.vocab], device=device)
    total_nats = total_bytes = total_tokens = 0.0
    starts = np.linspace(0, len(val_ids) - block - 1, n_windows, dtype=np.int64)
    for s in starts:
        xb = torch.tensor([val_ids[s:s+block]], dtype=torch.long, device=device)
        yb = torch.tensor([val_ids[s+1:s+block+1]], dtype=torch.long, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            logits, _ = model.forward_train(xb, yb)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                             yb.reshape(-1), reduction="sum")
        total_nats += ce.item()
        total_bytes += byte_len[yb].sum().item()
        total_tokens += yb.numel()
    ppl = math.exp(total_nats / total_tokens)
    bpb = total_nats / total_bytes / math.log(2)
    print(f"\n=== held-out quality ({n_windows}x{block} tokens) ===")
    print(f"  ppl = {ppl:.2f}    bpb = {bpb:.4f}")


def generate(model, tokenizer, device, prompt, gen_len=128, temperature=0.8):
    """Autoregressive sample; uses prefill/step if available, else full-forward."""
    prompt_ids = tokenizer.encode(prompt)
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
        for _ in range(gen_len):
            ctx = torch.tensor([ids[-1024:]], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits = model.forward_train(ctx, ctx)[0]
            logits = logits[0, -1].float() / temperature
            ids.append(int(torch.argmax(logits).item()))
    gen = ids[len(prompt_ids):]
    print(f"\n=== generation (temp={temperature}) ===")
    print(repr(tokenizer.decode(gen)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--device", default="")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--gen-len", type=int, default=128)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    from eigrn import load_tokenizer
    tokenizer = load_tokenizer()

    model = load(args.ckpt, device)
    nparams = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Loaded {os.path.basename(args.ckpt)} ({nparams:.1f}M params) on {device}")

    predict_next(model, tokenizer, device, args.prompt, args.topk)
    heldout_ppl(model, tokenizer, device)
    generate(model, tokenizer, device, args.prompt, args.gen_len, args.temperature)


if __name__ == "__main__":
    main()
