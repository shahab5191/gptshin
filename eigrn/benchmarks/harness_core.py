"""Core logic for the apples-to-apples runner: data, training, gate, benchmarks.

Shared by `run_all_evals.py`.  All models expose the same minimal contract:

    forward_train(ids (B,T), targets (B,T)) -> (logits (B,T,V), aux: dict)
    forward(ids) -> logits (B,T,V)

and optionally `prefill`/`step`/`get_sparsity` for decode/metric phases.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eigrn import load_tokenizer

LN2 = math.log(2)


# --------------------------------------------------------------------------- #
# Data (shared: exact same FineWeb shards for every model)
# --------------------------------------------------------------------------- #
def load_tokens(path: str) -> np.memmap:
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(data: np.ndarray, batch_size: int, block_size: int, device: torch.device):
    n = len(data)
    ix = np.random.randint(0, n - block_size - 1, size=batch_size)
    chunk = np.stack([data[i : i + block_size + 1] for i in ix]).astype(np.int64)
    xy = torch.from_numpy(chunk)
    if device.type == "cuda":
        xy = xy.pin_memory().to(device, non_blocking=True)
    else:
        xy = xy.to(device)
    return xy[:, :-1].contiguous(), xy[:, 1:].contiguous()


# --------------------------------------------------------------------------- #
# Loss / LR
# --------------------------------------------------------------------------- #
def lr_for_step(step, lr, warmup, total, min_ratio):
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    progress = min((step - warmup) / max(1, total - warmup), 1.0)
    return lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def byte_bpb(logits: torch.Tensor, targets: torch.Tensor, byte_len: torch.Tensor) -> tuple[float, float]:
    """Return (CE loss per token, bits-per-byte) using the SAME byte denominator
    as the EIGRN trainer (tokenizer.vocab byte lengths)."""
    V = logits.shape[-1]
    ce = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), reduction="sum")
    bytes_total = byte_len[targets.reshape(-1)].sum().float()
    return float(ce.item()) / targets.numel(), float(ce.item()) / max(1.0, bytes_total.item()) / LN2


def make_optimizer(model, lr, weight_decay, betas=(0.9, 0.95)):
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=betas,
    )


# --------------------------------------------------------------------------- #
# Pre-flight integrity gate
# --------------------------------------------------------------------------- #
def gate_param_match(kind: str, model: nn.Module, vocab: int, d_model: int, target: float = 135.0) -> dict:
    total = sum(p.numel() for p in model.parameters())
    # non-embedding: subtract embed + any separate head to V
    embed = vocab * d_model
    head = 0
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and m.out_features == vocab:
            head += m.in_features * m.out_features
    nonembed = total - embed - head
    ok = abs(nonembed / 1e6 - target) <= 1.5
    return {"kind": kind, "total_params": total, "nonembed_params": nonembed,
            "target_M": target, "within_1.5M": ok}


@torch.no_grad()
def gate_bpb_identity(model: nn.Module, vocab: int, d_model: int, device: torch.device, tokenizer) -> dict:
    """Untrained model must produce CE ~ ln(V), not exploding."""
    ids = torch.randint(0, vocab, (2, 256), device=device)
    tgt = torch.randint(0, vocab, (2, 256), device=device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                         enabled=device.type == "cuda"):
        logits, _ = model.forward_train(ids, tgt)
    V = logits.shape[-1]
    ce = float(F.cross_entropy(logits.reshape(-1, V).float(), tgt.reshape(-1)).item())
    lnV = math.log(vocab)
    ok = abs(ce - lnV) < 2.0
    return {"untrained_ce": ce, "ln_vocab": lnV, "ok": ok}


def gate_vram(model: nn.Module, vocab: int, tokenizer, device: torch.device, block: int = 1024) -> dict:
    """Auto-batch: find micro-batch whose peak VRAM stays < 11.5 GB."""
    model.train()
    best = None
    for B in [1, 2, 4, 8]:
        ids = torch.randint(0, vocab, (B, block), device=device)
        tgt = torch.randint(0, vocab, (B, block), device=device)
        opt = make_optimizer(model, 3e-4, 0.01)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, aux = model.forward_train(ids, tgt)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
            loss.backward(); opt.step()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1e9
            if peak <= 11.5:
                best = B
            else:
                break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
        del opt, ids, tgt, logits, loss
    if best is None:
        best = 1
    ok = best >= 2
    return {"micro_batch": best, "vr_under_11.5GB": ok}


# --------------------------------------------------------------------------- #
# Training loop (unified, exact token parity)
# --------------------------------------------------------------------------- #
def train_model(model, kind, data, val_data, tokenizer, device, args, log_root):
    vocab = tokenizer.vocab_size
    byte_len = torch.tensor([len(b) for b in tokenizer.vocab], device=device)
    block = args.block_size
    micro = args.micro_batch
    accum = args.grad_accum  # tokens_per_step = micro*block*accum == 65536
    total_steps = args.steps
    # Optional separate LR-schedule horizon (probes run short but should use
    # the same cosine schedule as the full run they are screening for).
    lr_total_steps = getattr(args, "lr_total_steps", total_steps)
    lr = args.lr
    warmup = args.warmup

    os.makedirs(log_root, exist_ok=True)
    ckpt_path = os.path.join(log_root, f"{kind}_state.pt")
    metrics_path = os.path.join(log_root, f"{kind}_metrics.jsonl")

    optimizer = make_optimizer(model, lr, args.weight_decay)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    start_step = 0
    if os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(sd["model"])
        optimizer.load_state_dict(sd["optimizer"])
        start_step = sd["step"]
        print(f"  (resumed {kind} from step {start_step})", flush=True)

    mf = open(metrics_path, "a")

    model.train()
    step_time = 0.0
    win_nats = 0.0      # summed CE nats over the logging window
    win_bytes = 0       # decoded bytes
    win_tokens = 0      # target tokens (for a correct mean loss)
    for step in range(start_step, total_steps):
        lri = lr_for_step(step, lr, warmup, lr_total_steps, args.min_lr_ratio)
        for g in optimizer.param_groups:
            g["lr"] = lri
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        for _ in range(accum):
            xb, yb = get_batch(data, micro, block, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, aux = model.forward_train(xb, yb)
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1),
                                     reduction="sum")
                extra = torch.zeros((), device=device)
                if aux:
                    for v in aux.values():
                        if torch.is_tensor(v) and v.numel() == 1:
                            extra = extra + v.float()
                loss = ce + args.aux_weight * extra
            (loss / accum).backward()
            win_nats += ce.item()
            win_bytes += int(byte_len[yb].sum().item())
            win_tokens += yb.numel()
            # Drop per-microbatch tensors before the next forward (otherwise
            # the previous ~B*T*V logits tensor stays alive during the next
            # forward and inflates peak VRAM).
            del xb, yb, logits, aux, ce, extra, loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        step_time += time.time() - t0

        if (step + 1) % args.log_every == 0:
            bpb = win_nats / max(1, win_bytes) / LN2
            mean_loss = win_nats / max(1, win_tokens)   # correct per-token mean
            sp = model.get_sparsity() if hasattr(model, "get_sparsity") else None
            row = {"step": step + 1, "loss": mean_loss,
                   "bpb": bpb, "lr": lri,
                   "tokens": (step + 1) * micro * block * accum,
                   "sparsity": (float(sp) if sp is not None else None),
                   "tok_s": (micro * block * accum * args.log_every) / max(step_time, 1e-6)}
            # periodic val bpb (memorization check: train-vs-val gap)
            val_bpb = None
            if val_data is not None:
                # small eval budget (~8 windows) so it doesn't slow training much
                _, val_bpb = evaluate_bpb(model, val_data, block, device, byte_len,
                                          max_windows=8)
                # evaluate_bpb switches to eval(); restore train mode so
                # training-only features (e.g. full-block grad checkpointing)
                # stay active for the next training step.
                model.train()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                row["val_bpb"] = val_bpb
            mf.write(json.dumps(row) + "\n"); mf.flush()
            vs = f" val_bpb {val_bpb:.4f}" if val_bpb is not None else ""
            print(f"[{kind}] step {step+1}/{total_steps} loss {mean_loss:.4f} "
                  f"bpb {bpb:.4f}{vs} tok/s {row['tok_s']:,.0f}", flush=True)
            step_time = 0.0
            win_nats = 0.0
            win_bytes = 0
            win_tokens = 0

        save_every = getattr(args, "save_every", 1000)
        if (step + 1) % save_every == 0:
            torch.save({"model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": step + 1}, ckpt_path)
            print(f"  (checkpointed {kind} at step {step+1})", flush=True)

    mf.close()
    # final val bpb
    model.eval()
    vloss, vbpb = evaluate_bpb(model, val_data, block, device, byte_len)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)  # completed: drop the intermediate state
    return {"kind": kind, "final_train_bpb": None, "val_loss": vloss, "val_bpb": vbpb}


@torch.no_grad()
def evaluate_bpb(model, data, block, device, byte_len, max_windows=32):
    model.eval()
    total_nats = 0.0
    total_bytes = 0
    total_tokens = 0
    starts = np.linspace(0, len(data) - block - 1, max_windows, dtype=np.int64)
    for s in starts:
        x = np.asarray(data[s:s+block], dtype=np.int64)[None]
        y = np.asarray(data[s+1:s+block+1], dtype=np.int64)[None]
        xb = torch.from_numpy(x).to(device); yb = torch.from_numpy(y).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model.forward_train(xb, yb)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="sum")
        total_nats += float(ce.item())
        total_bytes += int(byte_len[yb].sum().item())
        total_tokens += yb.numel()
    return total_nats / total_tokens, total_nats / max(1, total_bytes) / LN2


# --------------------------------------------------------------------------- #
# Benchmarks (recall + decode)
# --------------------------------------------------------------------------- #
def generate_mqar(vocab, batch, n_pairs, lag, kv_span, device):
    k_sym = vocab.sym("k0") if hasattr(vocab, "sym") else 3
    v_sym = k_sym + 16
    out = torch.full((batch, n_pairs*2 + lag + 2), 0, dtype=torch.long, device=device)
    target = torch.full_like(out, -100)
    keys = torch.stack([torch.multinomial(torch.ones(kv_span, device=device), n_pairs, replacement=False)
                        for _ in range(batch)])
    vals = torch.randint(0, kv_span, (batch, n_pairs), device=device)
    for b in range(batch):
        pos = 0; mapping = {}
        for p in range(n_pairs):
            kk = keys[b, p].item(); vv = vals[b, p].item()
            out[b, pos] = k_sym + kk; out[b, pos+1] = v_sym + vv; mapping[kk] = vv; pos += 2
        for _ in range(lag):
            out[b, pos] = v_sym + int(torch.randint(0, kv_span, (1,)).item()); pos += 1
        qk = keys[b, int(torch.randint(0, n_pairs, (1,)).item())].item()
        out[b, pos] = k_sym + qk; target[b, pos] = v_sym + mapping[qk]; pos += 1
        out[b, pos] = 2  # eos
    return out, target


# NOTE: MQAR/needle/variable-binding benchmarks and plotting are completed after
# the model-agents land (they need the model contract confirmed).  Kept in a
# follow-up module `benchmarks/bench_tasks.py`.
