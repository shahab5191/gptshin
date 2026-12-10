"""Train the multi-step patch-transformer refiner with per-pixel uncertainty.

The model refines the image over `REFINE_STEPS` passes: at each step (conditioned
on the step index) it predicts `(mu, logvar)`, the mean is fed back as the next
input, and the Gaussian NLL is summed over the steps (unrolled). At inference the
mean is used across steps and the final variance enables temperature sampling.
"""

import math
import os

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader

from stage8.lpips import PerceptualLoss
from stage8.refiner import RefinerTransformer
from stage8.refiner_data import (
    RefinerDataset,
    download_coco,
    download_div2k,
    download_pets,
    download_small,
    list_images,
)

# --- data ---------------------------------------------------------------------
DATASET = "coco"            # "coco" | "div2k" | "pets" | "small" | "folder"
IMAGE_DIR = "data/coco"
TARGET_SIZE = 512           # refiner output resolution
VAL_IDX = 0

# --- model --------------------------------------------------------------------
TOKEN_PATCH = 32            # token patch size (512/32 = 16x16 = 256 tokens)
EMBED_DIM = 384
N_HEADS = 12
N_LAYERS = 12
MLP_RATIO = 4.0
REFINE_STEPS = 4            # K: number of iterative refinement steps
DOWNSCALE = 4               # coarsest level = target // 4 (= 128)

# --- training -----------------------------------------------------------------
MODEL_FILE = "model_refiner.pt"
STEPS = 50_000
BATCH_SIZE = 4              # smaller: bigger model + unrolling K steps + 512px
LR = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 500
MIN_LR_RATIO = 0.1
LOG_EVERY = 200
SAVE_EVERY = 5_000
OUT_DIR = "samples"

# --- sampling -----------------------------------------------------------------
TEMPERATURE = 1.0           # 0 = mean, 1 = a specific draw, >1 = more variation

# --- loss ---------------------------------------------------------------------
PERC_WEIGHT = 1.0           # weight of the LPIPS (patch-embedding) loss; 0 = off


def lr_for_step(step: int, lr: float, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(progress, 1.0)
    return lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def gaussian_nll(mu, logvar, target):
    """Gaussian NLL (mean over pixels): 0.5 * (logvar + (target-mu)^2 * exp(-logvar)).

    `logvar` is floored so the model cannot collapse sigma -> 0 (overconfidence).
    Mean (not sum) keeps it on a comparable scale with the LPIPS embedding loss.
    """
    logvar = logvar.clamp(min=-4.0, max=4.0)  # sigma in [exp(-2), exp(2)] = [0.135, 7.4]
    return 0.5 * (logvar + (target - mu) ** 2 * torch.exp(-logvar)).mean()


def sample(mu, logvar, temperature=TEMPERATURE):
    sigma = torch.exp(0.5 * logvar)
    if temperature == 0.0:
        return mu
    return mu + temperature * sigma * torch.randn_like(mu)


def level_sizes(target: int, low: int, steps: int) -> list[int]:
    """steps+1 sharpness levels, geometric in size from `low` to `target`."""
    sizes = [max(low, round(low * (target / low) ** (t / steps))) for t in range(steps + 1)]
    sizes[-1] = target
    return sizes


def make_levels(target: torch.Tensor, sizes: list[int]) -> list[torch.Tensor]:
    """Downscale+upscale the target at each size -> levels (coarse .. sharp)."""
    H = target.shape[-1]
    levels = []
    for s in sizes:
        if s >= H:
            levels.append(target)
        else:
            down = F.interpolate(target, size=s, mode="bilinear", align_corners=False)
            levels.append(F.interpolate(down, size=(H, H), mode="bilinear", align_corners=False))
    return levels


def load_paths(dataset: str, image_dir: str) -> list[str]:
    if dataset == "small":
        return download_small(image_dir)
    if dataset == "pets":
        paths = list_images(image_dir)
        return paths if paths else download_pets(image_dir)
    if dataset == "div2k":
        return download_div2k(image_dir)
    if dataset == "coco":
        return download_coco(image_dir)
    return list_images(image_dir)  # "folder"


def _to_img(t):
    return ((t + 1) / 2).clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def save_sample(path, coarse, mean, sampled, target):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, img, title in zip(
        axs,
        [_to_img(coarse), _to_img(mean), _to_img(sampled), _to_img(target)],
        ["coarse input", f"mean ({REFINE_STEPS} steps)", f"sampled (T={TEMPERATURE})", "target"],
    ):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    paths = load_paths(DATASET, IMAGE_DIR)
    print(f"{len(paths)} images")

    ds = RefinerDataset(paths, TARGET_SIZE, augment=True)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4,
                        pin_memory=device == "cuda", drop_last=True)

    sizes = level_sizes(TARGET_SIZE, TARGET_SIZE // DOWNSCALE, REFINE_STEPS)
    print(f"refinement levels: {sizes}")

    model = RefinerTransformer(
        img_size=TARGET_SIZE, patch_size=TOKEN_PATCH, embed_dim=EMBED_DIM,
        n_heads=N_HEADS, n_layers=N_LAYERS, mlp_ratio=MLP_RATIO, n_steps=REFINE_STEPS,
    ).to(device)
    print(f"refiner params: {sum(p.numel() for p in model.parameters()):,}")

    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    perc = PerceptualLoss(device=device) if PERC_WEIGHT > 0 else None

    start_step = 0
    if os.path.exists(MODEL_FILE):
        ckpt = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
        try:
            model.load_state_dict(ckpt["model"])
        except RuntimeError:
            print("checkpoint architecture changed - starting fresh")
        else:
            opt.load_state_dict(ckpt["optimizer"])
            start_step = ckpt["step"]
            print(f"resumed from {MODEL_FILE} at step {start_step}")

    model.train()
    data_iter = iter(loader)
    running = 0.0
    for i in range(start_step, STEPS):
        for g in opt.param_groups:
            g["lr"] = lr_for_step(i, LR, WARMUP_STEPS, STEPS, MIN_LR_RATIO)

        try:
            target = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            target = next(data_iter)
        target = target.to(device, non_blocking=True)
        B = target.shape[0]

        # unrolled multi-step refinement: feed the mean back, sum the NLL
        levels = make_levels(target, sizes)
        x = levels[0]
        total_loss = 0.0
        for step in range(REFINE_STEPS):
            t = torch.full((B,), step, device=device, dtype=torch.long)
            mu, logvar = model(x, t)
            total_loss = total_loss + gaussian_nll(mu, logvar, levels[step + 1])
            x = mu
        loss = total_loss / REFINE_STEPS
        if perc is not None:
            # patch-embedding (perceptual) loss on the final mean vs target
            loss = loss + PERC_WEIGHT * perc((mu + 1) / 2, (target + 1) / 2)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += loss.item()

        if (i + 1) % LOG_EVERY == 0:
            lr = opt.param_groups[0]["lr"]
            print(f"step {i + 1:>7}/{STEPS}: loss {running / LOG_EVERY:.1f}  lr {lr:.2e}", flush=True)
            running = 0.0
        if (i + 1) % SAVE_EVERY == 0:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": i + 1}, MODEL_FILE)
            print(f"saved {MODEL_FILE} (step {i + 1})")

    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": STEPS}, MODEL_FILE)
    print(f"saved final {MODEL_FILE}")

    # demo: multi-step refine, then temperature sample
    target = ds[VAL_IDX].to(device)
    levels = make_levels(target.unsqueeze(0), sizes)
    coarse = levels[0]
    with torch.no_grad():
        x = coarse
        for step in range(REFINE_STEPS):
            t = torch.full((1,), step, device=device, dtype=torch.long)
            mu, logvar = model(x, t)
            x = mu
        draw = sample(mu, logvar, TEMPERATURE)
    os.makedirs(OUT_DIR, exist_ok=True)
    save_sample(os.path.join(OUT_DIR, "refiner_sample.png"), coarse[0].cpu(), mu[0].cpu(), draw[0].cpu(), target.cpu())
    print(f"saved sample -> {OUT_DIR}/refiner_sample.png")


if __name__ == "__main__":
    main()
