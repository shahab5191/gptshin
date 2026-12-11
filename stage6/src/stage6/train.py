import json
import math
import os
import shutil

import numpy as np
import torch
from torch import Tensor, nn, optim

from stage6.model import Model

LN2 = math.log(2)


def _ppl(loss: float) -> float:
    """exp(loss), capped so a huge early loss cannot overflow (exp(>709) does)."""
    return math.exp(min(loss, 700.0))


def lr_for_step(
    step: int, lr: float, warmup_steps: int, total_steps: int, min_lr_ratio: float
) -> float:
    """Linear warmup from ~0 to `lr`, then cosine decay to `min_lr_ratio * lr`."""
    if step < warmup_steps:
        return lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(progress, 1.0)
    return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def load_tokens(path: str) -> np.memmap:
    """Map a flat uint16 token file into memory without reading it.

    The OS loads only the pages that are actually sliced, so a multi-GB file
    costs roughly one batch of RAM.
    """
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(
    data: np.ndarray, batch_size: int, block_size: int, device: str
) -> tuple[Tensor, Tensor]:
    """Sample `batch_size` windows at random start positions.

    x = data[i     : i + T]   input tokens
    y = data[i + 1 : i + T+1] the same window shifted by one: next-token targets

    Every start position is possible (like stride 1), but nothing is built up
    front - no window list, no shuffled index over billions of positions.
    """
    ix = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    chunk = np.stack([data[i : i + block_size + 1] for i in ix]).astype(np.int64)
    xy = torch.from_numpy(chunk)
    if device == "cuda":
        xy = xy.pin_memory().to(device, non_blocking=True)
    else:
        xy = xy.to(device)
    return xy[:, :-1], xy[:, 1:]


def val_windows(data: np.ndarray, block_size: int) -> tuple[Tensor, Tensor]:
    """Fixed, non-overlapping windows - the same ones every evaluation."""
    n = (len(data) - 1) // block_size
    x = np.asarray(data[: n * block_size], dtype=np.int64).reshape(n, block_size)
    y = np.asarray(data[1 : n * block_size + 1], dtype=np.int64).reshape(n, block_size)
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def evaluate(
    model: Model,
    x: Tensor,
    y: Tensor,
    char_len: Tensor,
    batch_size: int = 64,
    max_windows: int | None = None,
) -> tuple[float, float, float]:
    """Return (loss per token, perplexity, bits per character).

    char_len[id] = number of characters token `id` decodes to. Bits per char
    divides the total loss by the characters the targets cover, so it stays
    comparable across tokenizers (per-token loss does not).
    """
    model.eval()
    if max_windows is not None:
        x, y = x[:max_windows], y[:max_windows]
    total_loss = 0.0
    total_tokens = 0
    total_chars = 0
    char_len = char_len.to(model.device)
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size].to(model.device)
        yb = y[i : i + batch_size].to(model.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(xb)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="sum"
            )
        total_loss += loss.item()
        total_tokens += yb.numel()
        total_chars += char_len[yb].sum().item()
    model.train()
    mean_loss = total_loss / total_tokens
    bpc = total_loss / total_chars / LN2
    return mean_loss, _ppl(mean_loss), bpc


def save_checkpoint(path: str, model: Model, optimizer: optim.Optimizer, step: int) -> None:
    """Everything needed to continue training exactly where it stopped."""
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
        path,
    )


def load_checkpoint(path: str) -> tuple[dict, dict | None, int]:
    """Return (model weights, optimizer state or None, step).

    Accepts both the full checkpoint dict and the older weights-only file.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in ckpt:
        return ckpt["model"], ckpt.get("optimizer"), ckpt.get("step", 0)
    return ckpt, None, 0


def make_optimizer(
    model: Model, lr: float, weight_decay: float, betas: tuple[float, float]
) -> optim.AdamW:
    """AdamW that decays only the matrices (>= 2-D), not LayerNorm gains/biases."""
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return optim.AdamW(groups, lr=lr, betas=betas)


def train(
    model: Model,
    data: np.ndarray,
    char_len: Tensor,
    val_x: Tensor | None = None,
    val_y: Tensor | None = None,
    steps=1000,
    lr=0.1,
    device: str | None = None,
    batch_size=64,
    log_every=1000,
    eval_batches: int | None = 200,
    weight_decay=0.01,
    save_path: str | None = None,
    save_every: int = 0,
    accum_steps: int = 4,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    optimizer_state: dict | None = None,
    start_step: int = 0,
    z_loss_coef: float = 0.0,
    milestone_every: int = 0,
) -> tuple[list[float], list[float]]:
    """Train; with `save_path` = "run.pt" it writes:

    run.pt             latest full checkpoint, every `save_every` steps (resume from it)
    run_step5000.pt    a copy kept every `milestone_every` steps (never overwritten)
    run_best.pt        the checkpoint with the lowest val loss seen at a save
    run_best.json      that val loss and step, so a resumed run knows what to beat

    z_loss_coef adds coef * logsumexp(logits)^2: it keeps the output logits from
    drifting upward, the other classic cause of slow-building loss blow-ups.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    char_len_dev = char_len.to(device)

    optimizer = make_optimizer(model, lr, weight_decay, betas)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)  # moves state to param device
        # the saved param_groups carry their old hyperparameters - use today's
        for g, wd in zip(optimizer.param_groups, (weight_decay, 0.0)):
            g["betas"] = betas
            g["weight_decay"] = wd
        print(f"resumed optimizer state at step {start_step}")
    else:
        print("fresh optimizer state")
    losses: list[float] = []
    val_losses: list[float] = []
    running_loss = 0.0
    running_nats = 0.0
    running_chars = 0
    running_gn_sum = 0.0
    running_gn_max = 0.0
    running_gn_count = 0
    running_z = 0.0  # mean logsumexp of the output logits - should stay small
    micro_batch = batch_size // accum_steps

    stem = save_path[:-3] if save_path and save_path.endswith(".pt") else save_path
    best_json = f"{stem}_best.json"
    best_val = math.inf
    if save_path and os.path.exists(best_json):
        with open(best_json) as f:
            best_val = json.load(f)["val_loss"]
        print(f"best val so far: {best_val:.4f}")
    last_val: float | None = None

    for i in range(start_step, steps):
        for g in optimizer.param_groups:
            g["lr"] = lr_for_step(i, lr, warmup_steps, steps, min_lr_ratio)
        optimizer.zero_grad()
        step_loss = 0.0
        for _ in range(accum_steps):
            xb, yb = get_batch(data, micro_batch, model.block_size, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                yhat = model(xb)
                loss = nn.functional.cross_entropy(
                    yhat.reshape(-1, yhat.shape[-1]), yb.reshape(-1)
                )
            # on the bf16 logits: an fp32 copy (+ its grad) costs ~1 GB at 8192 x 16k,
            # and the penalty does not need fp32 precision
            z = torch.logsumexp(yhat, dim=-1)
            total = loss + z_loss_coef * (z**2).mean() if z_loss_coef else loss
            (total / accum_steps).backward()
            running_z += z.mean().item() / accum_steps
            step_loss += loss.item() / accum_steps  # logged loss is plain CE
            running_nats += loss.item() * yb.numel()
            running_chars += char_len_dev[yb].sum().item()
        # returns the norm BEFORE clipping - the number that reveals blow-ups
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not math.isfinite(grad_norm):
            print(f"step {i + 1}: non-finite grad norm ({grad_norm}), update skipped")
            optimizer.zero_grad()
            continue
        running_gn_sum += grad_norm
        running_gn_max = max(running_gn_max, grad_norm)
        running_gn_count += 1
        optimizer.step()
        losses.append(step_loss)
        running_loss += step_loss
        if (i + 1) % log_every == 0:
            mean_loss = running_loss / log_every
            bpc = running_nats / running_chars / LN2
            gn_mean = running_gn_sum / max(1, running_gn_count)
            line = (
                f"step {i + 1:>7}/{steps}: "
                f"train loss {mean_loss:.4f} (ppl {_ppl(mean_loss):.1f}, "
                f"bpc {bpc:.3f})   gnorm mean {gn_mean:.2f} max {running_gn_max:.2f}"
                f"   z {running_z / log_every:.2f}"
            )
            if val_x is not None and val_y is not None:
                val_loss, val_ppl, val_bpc = evaluate(
                    model,
                    val_x,
                    val_y,
                    char_len,
                    batch_size=micro_batch,
                    max_windows=eval_batches,
                )
                val_losses.append(val_loss)
                last_val = val_loss
                line += (
                    f"   val loss {val_loss:.4f} (ppl {val_ppl:.1f}, bpc {val_bpc:.3f})"
                )
            print(line, flush=True)
            running_loss = 0.0
            running_nats = 0.0
            running_chars = 0
            running_gn_sum = 0.0
            running_gn_max = 0.0
            running_gn_count = 0
            running_z = 0.0
        # saving comes after the eval above, so a save at step N knows val at N
        if save_path and save_every and (i + 1) % save_every == 0:
            save_checkpoint(save_path, model, optimizer, i + 1)
            print(f"Model Stored at {save_path} (step {i + 1})")
            if milestone_every and (i + 1) % milestone_every == 0:
                milestone = f"{stem}_step{i + 1}.pt"
                shutil.copyfile(save_path, milestone)
                print(f"milestone kept at {milestone}")
            if last_val is not None and last_val < best_val:
                best_val = last_val
                shutil.copyfile(save_path, f"{stem}_best.pt")
                with open(best_json, "w") as f:
                    json.dump({"val_loss": best_val, "step": i + 1}, f)
                print(f"new best val {best_val:.4f} -> {stem}_best.pt")

    if save_path:
        save_checkpoint(save_path, model, optimizer, steps)
        print(f"saved final checkpoint to {save_path}")
    return (losses, val_losses)
