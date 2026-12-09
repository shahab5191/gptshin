"""Training loop for the next-frame generator.

The generator predicts a *residual* next frame (last context frame + delta),
trained with a Charbonnier (smooth L1) loss. To combat autoregressive drift we
train with a two-step unroll + scheduled sampling: the second step's context is
built from the model's own prediction with a probability that ramps up over
training, instead of always teacher-forcing the ground truth. Mirrors the
earlier stages: linear warmup + cosine decay, grad clipping, gradient
accumulation, checkpoint/milestone/best saving, and a fixed validation set that
also reports the copy-last-frame baseline.
"""

import json
import math
import os
import shutil

import torch
import torch.nn.functional as F
from torch import Tensor, optim

from stage8.data import MovingMNIST
from stage8.model import Generator
from stage8.lpips import PerceptualLoss


def lr_for_step(step, lr, warmup_steps, total_steps, min_lr_ratio):
    if step < warmup_steps:
        return lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(progress, 1.0)
    return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def psnr(mse: float) -> float:
    """Peak signal-to-noise ratio in dB for pixels in [0, 1]."""
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def charbonnier(pred, target, eps=1e-3):
    """Smooth L1 (Charbonnier) loss; more robust to outliers, less blur than MSE."""
    return torch.sqrt((pred - target) ** 2 + eps**2).mean()


def pixel_loss(pred, target, loss_type="mse"):
    """Selectable per-pixel regression loss."""
    if loss_type == "charbonnier":
        return charbonnier(pred, target)
    return F.mse_loss(pred, target)


def make_optimizer(model, lr, weight_decay, betas):
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    return optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=betas,
    )


def save_checkpoint(path, model, optimizer, step):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, path)


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in ckpt:
        return ckpt["model"], ckpt.get("optimizer"), ckpt.get("step", 0)
    return ckpt, None, 0


@torch.no_grad()
def evaluate(model, data, pairs, n_context, batch_size=16):
    """Return (model MSE, copy-last-frame baseline MSE) on the val set."""
    model.eval()
    total_mse = 0.0
    base_mse = 0.0
    n = 0
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        seqs = [s for s, _ in chunk]
        starts = [t for _, t in chunk]
        x, y = data.batch(seqs, starts, n_context, model.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(x)
            mse = F.mse_loss(pred, y, reduction="sum")
            base = F.mse_loss(x[:, -1], y, reduction="sum")
        total_mse += mse.item()
        base_mse += base.item()
        n += y.numel()
    model.train()
    return total_mse / n, base_mse / n


def train(
    model: Generator,
    data: MovingMNIST,
    n_context: int,
    val_pairs,
    steps=10_000,
    lr=3e-4,
    batch_size=32,
    accum_steps=4,
    warmup_steps=500,
    min_lr_ratio=0.1,
    betas=(0.9, 0.95),
    weight_decay=0.05,
    log_every=100,
    save_path: str | None = None,
    save_every: int = 0,
    milestone_every: int = 0,
    optimizer_state=None,
    start_step=0,
    ss_max=0.5,
    ss_ramp_steps=5000,
    loss_type="mse",
    perc_weight=0.1,
):
    device = model.device
    optimizer = make_optimizer(model, lr, weight_decay, betas)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
        for g, wd in zip(optimizer.param_groups, (weight_decay, 0.0)):
            g["betas"] = betas
            g["weight_decay"] = wd
        print(f"resumed optimizer state at step {start_step}")
    else:
        print("fresh optimizer state")

    stem = save_path[:-3] if save_path and save_path.endswith(".pt") else save_path
    best_json = f"{stem}_best.json"
    best_val = math.inf
    if save_path and os.path.exists(best_json):
        with open(best_json) as f:
            best_val = json.load(f)["val_mse"]
        print(f"best val mse so far: {best_val:.6f}")
    last_val = None

    micro_batch = batch_size // accum_steps
    running_loss = 0.0

    base_loss_type = "mse" if loss_type == "lpips" else loss_type
    perc = PerceptualLoss(device=device) if loss_type == "lpips" else None

    for i in range(start_step, steps):
        for g in optimizer.param_groups:
            g["lr"] = lr_for_step(i, lr, warmup_steps, steps, min_lr_ratio)
        # scheduled sampling: probability of feeding the model's own prediction
        # (instead of ground truth) as context, ramping up over training.
        ss_prob = ss_max * min(1.0, i / max(1, ss_ramp_steps))
        optimizer.zero_grad()
        step_loss = 0.0
        for _ in range(accum_steps):
            win = data.random_window(micro_batch, n_context + 2, device)  # (B, K+2, C, H, W)
            x0 = win[:, :n_context]          # context for step 1
            y0 = win[:, n_context]           # target 1
            y1 = win[:, n_context + 1]       # target 2
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred0 = model(x0)
                free = torch.cat([x0[:, 1:], pred0.unsqueeze(1)], dim=1)  # own prediction
                teach = win[:, 1 : n_context + 1]                          # ground truth
                mask = (torch.rand(micro_batch, device=device) < ss_prob).view(-1, 1, 1, 1, 1)
                ctx2 = torch.where(mask, free, teach)
                pred1 = model(ctx2)
            # loss in float32 (stable under autocast; clean dtype for the perceptual term)
            loss = pixel_loss(pred0.float(), y0, base_loss_type) + pixel_loss(pred1.float(), y1, base_loss_type)
            if perc is not None:
                loss = loss + perc_weight * (perc(pred0.float(), y0) + perc(pred1.float(), y1))
            (loss / accum_steps).backward()
            step_loss += loss.item() / accum_steps

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not math.isfinite(grad_norm):
            print(f"step {i + 1}: non-finite grad norm ({grad_norm}), update skipped")
            optimizer.zero_grad()
            continue
        optimizer.step()
        running_loss += step_loss

        if (i + 1) % log_every == 0:
            mean_loss = running_loss / log_every
            line = f"step {i + 1:>7}/{steps}: train loss {mean_loss:.6f} (ss {ss_prob:.2f})"
            if val_pairs:
                val_mse, base_mse = evaluate(model, data, val_pairs, n_context, batch_size=micro_batch)
                last_val = val_mse
                line += (f"   val mse {val_mse:.6f} (psnr {psnr(val_mse):.2f} dB)"
                         f"   copy-last {base_mse:.6f} (psnr {psnr(base_mse):.2f} dB)")
            print(line, flush=True)
            running_loss = 0.0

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
                    json.dump({"val_mse": best_val, "step": i + 1}, f)
                print(f"new best val mse {best_val:.6f} -> {stem}_best.pt")

    if save_path:
        save_checkpoint(save_path, model, optimizer, steps)
        print(f"saved final checkpoint to {save_path}")
