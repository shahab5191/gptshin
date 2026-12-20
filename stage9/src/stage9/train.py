"""Train EIGRN on a token corpus (OpenWebText-ready).

Reads a flat corpus of token ids and trains :class:`EIGRN` with next-token
prediction.  Two input formats are supported:

* **uint16/uint32 ``.bin``**  - pre-tokenized corpus (e.g. the output of
  ``stage6.prepare_owt``).  Mapped with ``np.memmap`` so only a batch is ever
  in RAM.  The ids must be in the SAME vocab as the EIGRN tokenizer
  (``data/bpe_fwe.json``, 16,384 tokens) -- see the note below.
* **raw ``.txt`` / ``.txt.gz``** - tokenized lazily with the EIGRN BPE at
  startup into a cached ``.bin`` (so it is fast on every subsequent run).

NOTE on the OWT vocab: ``stage6/prepare_owt.py`` encodes with its own 12k
lowercase BPE, *not* EIGRN's 16k FineWeb BPE.  If you use its ``.bin`` files
the token ids will not line up.  Either (a) pass raw text and let this script
tokenize with the EIGRN tokenizer, or (b) re-save your corpus with
``stage9.tokenizer``.  The script detects the mismatch via a ``--vocab-size``
guard and refuses to train on ids >= vocab_size.

Example (300M model, bf16, 1× 16 GB GPU — micro-batch 5, effective batch ~55):

    uv run stage9-train

    # equivalently, with explicit flags:
    uv run python -m stage9.train \
        --data data/fwe_bpe_train.bin \
        --val  data/fwe_bpe_val.bin \
        --batch-size 5 --block-size 1024 --grad-accum 11 \
        --lr 3e-4 --steps 100000 --warmup 2000 \
        --save-dir checkpoints --log-every 100

The defaults (``--batch-size 5`` x ``--block-size 1024``) peak ~13.2 GB and give
~15k tok/s.  For more headroom use ``--batch-size 4``, or ``--grad-checkpoint``
to free activation memory for longer context / larger batch.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from stage9 import (
    EIGRN,
    EIGRNConfig,
    EIGRN_HUMAN_CFG,
    EIGRN_HUMAN_FLAGS,
    load_tokenizer,
)

LN2 = math.log(2)


# --------------------------------------------------------------------------- #
# Learning-rate schedule
# --------------------------------------------------------------------------- #
def lr_for_step(step: int, lr: float, warmup: int, total: int, min_ratio: float) -> float:
    """Linear warmup -> cosine decay to ``min_ratio * lr``."""
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(progress, 1.0)
    return lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _ppl(loss: float) -> float:
    """Perplexity = exp(loss), capped so a huge early loss cannot overflow."""
    return math.exp(min(loss, 700.0))


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_tokens_bin(path: str) -> np.ndarray:
    """Map a numeric token file; auto-detect dtype by size."""
    for dt in (np.uint16, np.uint32):
        n = os.path.getsize(path) // np.dtype(dt).itemsize
        mm = np.memmap(path, dtype=dt, mode="r")
        if int(mm.max()) < 2 ** 20:  # sanity: vocab fits
            return mm
    return np.memmap(path, dtype=np.uint32, mode="r")


def tokenize_text(path: str, tokenizer, out: str) -> str:
    """Tokenize a raw/gzipped text file once, cache to ``out`` (uint16 .bin)."""
    if os.path.exists(out):
        return out
    opener = gzip.open if path.endswith(".gz") else open
    ids: list[int] = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            ids.extend(tokenizer.encode(line))
    arr = np.asarray(ids, dtype=np.uint16)
    arr.tofile(out)
    print(f"tokenized {path} -> {len(ids):,} tokens -> {out}")
    return out


def prepare_data(path: str, tokenizer) -> np.ndarray:
    """Return a numeric token array for a .bin or .txt/.gz path."""
    if path.endswith((".bin", ".npy")):
        return load_tokens_bin(path)
    cached = path + ".bin"
    actual = tokenize_text(path, tokenizer, cached)
    return load_tokens_bin(actual)


def get_batch(data: np.ndarray, batch_size: int, block_size: int, device: torch.device):
    n = len(data)
    ix = np.random.randint(0, n - block_size - 1, size=batch_size)
    chunk = np.stack([data[i : i + block_size + 1] for i in ix]).astype(np.int64)
    xy = torch.from_numpy(chunk)
    if device.type == "cuda":
        xy = xy.pin_memory().to(device, non_blocking=True)
    else:
        xy = xy.to(device)
    return xy[:, :-1], xy[:, 1:]


# --------------------------------------------------------------------------- #
# Optimizer
# --------------------------------------------------------------------------- #
def make_optimizer(model: EIGRN, lr: float, weight_decay: float, betas):
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
    )


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(
    model: EIGRN,
    data: np.ndarray,
    block_size: int,
    device: torch.device,
    byte_len: torch.Tensor,
    max_windows: int = 32,
) -> tuple[float, float]:
    """Return (mean loss per token, bits per byte).

    ``byte_len[id]`` is the number of UTF-8 bytes token ``id`` decodes to, so
    bits-per-byte is tokenizer-independent and comparable across tokenizers.
    """
    model.eval()
    total = 0.0
    total_bytes = 0
    starts = np.linspace(0, len(data) - block_size - 1, max_windows, dtype=np.int64)
    for s in starts:
        x = np.asarray(data[s : s + block_size], dtype=np.int64)[None]
        y = np.asarray(data[s + 1 : s + block_size + 1], dtype=np.int64)[None]
        xb = torch.from_numpy(x).to(device)
        yb = torch.from_numpy(y).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model.forward_train(xb, yb)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="sum")
        total += loss.item()
        total_bytes += int(byte_len[yb].sum().item())
    model.train()
    bpb = total / max(1, total_bytes) / LN2
    return total / (max_windows * block_size), bpb


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: Optional[list[str]] = None) -> int:
    # Reduce CUDA fragmentation (helps avoid OOM at high batch sizes).  Must be
    # set before any CUDA context is created.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    p = argparse.ArgumentParser(description="Train EIGRN")
    p.add_argument("--data", default="data/fwe_bpe_train.bin",
                   help="train corpus: .txt/.gz or uint16 .bin "
                        "(default: data/fwe_bpe_train.bin, the FineWeb-Edu stream)")
    p.add_argument("--val", default="data/fwe_bpe_val.bin",
                   help="val corpus (same format); empty = no val")
    p.add_argument("--batch-size", type=int, default=5,
                   help="micro-batch (5 x 1024 peaks ~13.2 GB on a 16 GB card)")
    p.add_argument("--block-size", type=int, default=1024,
                   help="context length per example (1024 fits 16 GB VRAM; 2048 needs --grad-checkpoint)")
    p.add_argument("--grad-accum", type=int, default=11,
                   help="gradient accumulation steps (effective batch = batch-size x grad-accum)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-dir", default="checkpoints")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--resume", default="", help="checkpoint .pt to resume from")
    p.add_argument("--device", default="")
    p.add_argument("--aux-weight", type=float, default=0.0,
                   help="weight on the (sparse + key_align) aux losses")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile forward_train (fullgraph, default mode)")
    p.add_argument("--optimized", action="store_true",
                   help="use the Stage 9 experimental optimized m5 model/kernels")
    p.add_argument("--preset", choices=["human", "default"], default="human",
                   help="config preset: human = m5_eigrn_human (default for stage9)")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="gradient-checkpoint the FFN to free VRAM (allows larger batch)")
    p.add_argument("--model", default="",
                   help="optional JSON path with EIGRNConfig overrides "
                        "(e.g. {\"n_layers\": 19, \"d_model\": 1024})")
    args = p.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # -- tokenizer + config ------------------------------------------------ #
    tokenizer = load_tokenizer()
    cfg_kwargs: dict = {"vocab_size": tokenizer.vocab_size}
    if args.preset == "human":
        cfg_kwargs.update(EIGRN_HUMAN_CFG)
        cfg_kwargs.update(EIGRN_HUMAN_FLAGS)
    if args.model:
        with open(args.model) as f:
            cfg_kwargs.update(json.load(f))
    if args.grad_checkpoint:
        cfg_kwargs["grad_checkpointing"] = True
    cfg = EIGRNConfig(**cfg_kwargs)
    model = EIGRN(cfg).to(device)
    if args.optimized:
        exp_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "experimental"))
        if exp_dir not in sys.path:
            sys.path.insert(0, exp_dir)
        from opt_m5 import patch_model
        model = patch_model(model)
    if args.compile:
        # EIGRN has no nn.Module.forward; training calls model.forward_train.
        # Compiling the actual entry point is what unlocks the 2-5x speedup.
        model.forward_train = torch.compile(model.forward_train, fullgraph=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[stage9-train] device={device} params={n_params/1e6:.2f}M "
          f"vocab={cfg.vocab_size} d={cfg.d_model} L={cfg.n_layers} G={cfg.g_blocks}"
          f" compile={args.compile}")

    # -- data -------------------------------------------------------------- #
    if not os.path.exists(args.data):
        raise SystemExit(
            f"[stage9-train] no such file: {args.data!r}\n"
            f"  Prepare it with:  uv run stage9-prepare-fineweb encode 13\n"
            f"  (downloads/encodes FineWeb-Edu into data/fwe_bpe_train.bin), or\n"
            f"  pass --data <path> to a raw text .txt/.gz corpus or token .bin."
        )
    train_data = prepare_data(args.data, tokenizer)
    val_data = prepare_data(args.val, tokenizer) if args.val and os.path.exists(args.val) else None
    if int(train_data.max()) >= cfg.vocab_size:
        raise SystemExit(
            f"[stage9-train] corpus has token id {int(train_data.max())} >= vocab_size "
            f"{cfg.vocab_size}; the corpus uses a different tokenizer than EIGRN. "
            f"Pass raw text (.txt) so this script tokenizes it correctly."
        )
    print(f"[stage9-train] train tokens: {len(train_data):,}" +
          (f"  val tokens: {len(val_data):,}" if val_data is not None else ""))

    # Byte length of each token id (for bits-per-byte, a tokenizer-independent
    # loss comparable to stage6/7's bits-per-character).
    byte_len = torch.tensor([len(b) for b in tokenizer.vocab], device=device)

    # -- optimizer / resume ------------------------------------------------ #
    optimizer = make_optimizer(model, args.lr, args.weight_decay, (0.9, 0.95))
    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt and ckpt["optimizer"]:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt.get("step", 0)
        print(f"[stage9-train] resumed from {args.resume} at step {start_step}")

    os.makedirs(args.save_dir, exist_ok=True)
    # --batch-size is the MICRO-batch (per forward/backward); --grad-accum is the
    # number of accumulation steps, so effective batch = batch_size * grad_accum.
    micro = args.batch_size

    model.train()
    t0 = time.time()
    running_loss = 0.0
    running_aux = 0.0
    running_spar = 0.0
    running_nats = 0.0       # sum of per-token CE nats over the window
    running_bytes = 0        # decoded bytes those targets cover

    for step in range(start_step, args.steps):
        for g in optimizer.param_groups:
            g["lr"] = lr_for_step(step, args.lr, args.warmup, args.steps, args.min_lr_ratio)

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_aux = 0.0
        step_nats = 0.0
        step_bytes = 0
        for _ in range(args.grad_accum):
            xb, yb = get_batch(train_data, micro, args.block_size, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, aux = model.forward_train(xb, yb)
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
                aux_total = sum(v.float() for v in aux.values()) if aux else torch.zeros((), device=device)
                loss = ce + args.aux_weight * aux_total
            (loss / args.grad_accum).backward()
            step_loss += ce.item() / args.grad_accum
            step_aux += aux_total.item() / args.grad_accum
            step_nats += ce.item() * yb.numel() / args.grad_accum
            step_bytes += int(byte_len[yb].sum().item()) // args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not math.isfinite(grad_norm):
            print(f"[stage9-train] step {step+1}: non-finite grad, skipping")
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()

        running_loss += step_loss
        running_aux += step_aux
        running_spar += model.get_sparsity()
        running_nats += step_nats
        running_bytes += step_bytes

        if (step + 1) % args.log_every == 0:
            mean = running_loss / args.log_every
            ma = running_aux / args.log_every
            ms = running_spar / args.log_every
            bpb = running_nats / max(1, running_bytes) / LN2
            dt = time.time() - t0
            # tokens processed in this window = batch * block * grad_accum (each
            # optimizer step runs grad_accum micro-steps) * log_every steps.
            toks = (args.batch_size * args.block_size * args.grad_accum * args.log_every) / max(dt, 1e-6)
            line = (f"[stage9-train] step {step+1:>7}/{args.steps} | "
                    f"loss {mean:.4f} ppl {_ppl(mean):.1e} bpb {bpb:.4f} | aux {ma:.4f} spar {ms:.3f} | "
                    f"gnorm {grad_norm:.2f} | {dt:.1f}s {toks:,.0f} tok/s")
            if val_data is not None and (step + 1) % args.eval_every == 0:
                vloss, vbpb = evaluate(model, val_data, args.block_size, device, byte_len)
                line += f" | val loss {vloss:.4f} bpb {vbpb:.4f}"
            print(line, flush=True)
            running_loss = running_aux = running_spar = 0.0
            running_nats = 0.0
            running_bytes = 0
            t0 = time.time()

        if (step + 1) % args.save_every == 0:
            path = os.path.join(args.save_dir, f"stage9_step{step+1}.pt")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": step + 1, "cfg": cfg}, path)
            print(f"[stage9-train] saved {path}")

    final = os.path.join(args.save_dir, "stage9_final.pt")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": args.steps, "cfg": cfg}, final)
    print(f"[stage9-train] done -> {final}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
