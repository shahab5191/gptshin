"""Train an image-to-image diffusion refiner (no text prompt).

The DiT denoiser is conditioned on the coarse (downscaled) image via channel
concatenation, and predicts the full clean image x0 (anchoring to the coarse is
done by classifier-free guidance at sampling, not by residual prediction).
Training uses min-SNR weighting and a cosine noise schedule:

    t ~ U(0, T);  x_t = sqrt(abar_t) * target + sqrt(1-abar_t) * eps
    loss = min(1, SNR_t) * MSE(DiT(x_t, t, coarse), target)

x0-prediction is well-conditioned at every noise level (the target is always
the full image signal). Residual (delta) prediction was rejected: the residual
has only ~4% of the image's energy, so its "predict zero" baseline is trivially
satisfiable and the loss sat without learning. The min-SNR weight up-emphasises
the low-noise regimes a plain average drowns out. The loss aggregates over all
noise levels: every batch samples a random t -- no unrolling, one shared
network, one MSE.
"""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader

from stage8.refiner import Diffusion, DiT
from stage8.lpips import PerceptualLoss
from stage8.refiner_data import (
    RefinerDataset,
    download_celeba,
    download_coco,
    download_div2k,
    download_ffhq,
    download_pets,
    download_small,
    list_images,
)

# --- data ---------------------------------------------------------------------
# DIV2K: 800 images at 2K resolution, purpose-built for super-resolution, so the
# "sharp target" contains genuine high-frequency detail (COCO is mostly ~640px,
# which caps how much crisp detail the refiner can learn to generate).
#
# For faces: switch DATASET to "celeba" (or "ffhq"), which trains the refiner on
# a face prior. A face reduced to ~10px in the coarse (128px) input cannot be
# *recovered*, only *re-invented*, and that requires the model to know faces.
DATASET = "div2k"  # "coco" | "div2k" | "pets" | "celeba" | "ffhq" | "small" | "folder"
IMAGE_DIR = "data/div2k"
TARGET_SIZE = 512  # refiner output resolution
VAL_IDX = 0

# --- model --------------------------------------------------------------------
# The bottleneck rule: the transformer's embedding width MUST be >= the number
# of output values per token (patch^2 * 3), or the model can't predict per-pixel
# noise (loss gets capped at 1 - embed/(patch^2*3)). patch 16 -> 3*16*16 = 768
# output values per token, so embed_dim = 768 exactly matches it (no bottleneck).
TOKEN_PATCH = 16  # token patch size (512/16 = 32x32 = 1024 tokens)
EMBED_DIM = 1024  # 768 -> 1024: more capacity for crisp detail (~2x params)
N_HEADS = 16
N_LAYERS = 16  # 12 -> 16: deeper
MLP_RATIO = 4.0
DOWNSCALE = 4  # coarse condition = target // 4 (=128), upscaled back

# --- diffusion -----------------------------------------------------------------
TIMESTEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02
COND_DROPOUT = (
    0.1  # blank the coarse 10% of steps so the model learns unconditional
    # denoising, enabling classifier-free guidance (CFG) at inference
)

# --- training -----------------------------------------------------------------
MODEL_FILE = "model_refiner.pt"
STEPS = 200_000  # was 50_000: a 215M model needs far more steps; at 50k the
# cosine LR had already decayed to ~1e-5 and the loss froze at ~0.03. Extending
# to 200k keeps the LR productive for much longer so the model can actually
# converge past the "blurry average" phase.
BATCH_SIZE = 2  # 4 -> 2: fit the ~2x larger model in GPU memory
LR = 3e-4  # was 1e-4: too low -> the zero-init DiT stalled near "predict zero"
WEIGHT_DECAY = 0.0  # was 0.01: was pulling the zero-init head back toward zero
WARMUP_STEPS = 500
MIN_LR_RATIO = 0.1
LOG_EVERY = 200
SAVE_EVERY = 5_000
OUT_DIR = "samples"

# --- environment overrides ----------------------------------------------------
# For targeted runs (e.g. face fine-tuning) without editing these constants,
# override via env vars. Example face fine-tune on a single GPU:
#
#   DATASET=celeba IMAGE_DIR=data/celeba MODEL_FILE=model_refiner_faces.pt \
#   STEPS=40000 INIT_FROM=model_refiner.pt uv run stage8-refiner
#
# INIT_FROM lets you fine-tune the existing checkpoint instead of starting from
# scratch (which is what makes a "few hours on one GPU" face prior plausible:
# the model already knows how to denoise/sharpen, it only needs a face prior).
import os as _os

DATASET = _os.environ.get("STAGE8_DATASET", DATASET)
IMAGE_DIR = _os.environ.get("STAGE8_IMAGE_DIR", IMAGE_DIR)
TARGET_SIZE = int(_os.environ.get("STAGE8_TARGET_SIZE", TARGET_SIZE))
DOWNSCALE = int(_os.environ.get("STAGE8_DOWNSCALE", DOWNSCALE))
MODEL_FILE = _os.environ.get("STAGE8_MODEL_FILE", MODEL_FILE)
STEPS = int(_os.environ.get("STAGE8_STEPS", STEPS))
BATCH_SIZE = int(_os.environ.get("STAGE8_BATCH_SIZE", BATCH_SIZE))
LR = float(_os.environ.get("STAGE8_LR", LR))
INIT_FROM = _os.environ.get("STAGE8_INIT_FROM", "") or None

# --- sampling -----------------------------------------------------------------
STRENGTH = 1.0  # 1.0 = pure noise (full generation), <1.0 = SDEdit
SAMPLING_STEPS = 100  # DDIM reverse steps at inference
ETA = 0.0  # 0 = deterministic DDIM, 1 = DDPM (adds noise each step)
GUIDANCE_SCALE = 2.5  # classifier-free guidance (only meaningful if COND_DROPOUT > 0)
# NOTE: 1.0 = off. CFG amplifies the unconditional branch, which is barely
# trained until the model is well-converged. At 200k steps the model is fully
# converged AND the unconditional branch is trained (COND_DROPOUT=0.1), so a
# scale of ~2.5 is now beneficial: it anchors the output to the coarse guide and
# reduces invented-but-wrong detail (e.g. hallucinated faces/textures).
EMA_DECAY = 0.999  # exponential-moving-average of weights for sampling (reduces grain)

# --- perceptual loss ----------------------------------------------------------
PERC_WEIGHT = 0.05  # weight of the VGG perceptual (LPIPS-style) loss; 0 = off.
# Plain MSE averages toward the blurry mean, so the model plays it safe and
# adds almost no detail. A perceptual loss rewards sharp texture/structure,
# pulling the output off the "safe blur" plateau. The raw VGG feature MSE is
# ~50 (vs ~0.03 x0-MSE), so this is a RELATIVE weight: 0.05 * 50 ~ 2.5, which is
# a meaningful nudge (was 0.005 -> ~0.25, far too timid and the model stayed
# blurry/close-to-coarse on hard faces).

# --- loss recipe ---------------------------------------------------------------
L1_WEIGHT = 1.0     # L1 (MAE) term on the reconstructed x0 -- sharper than MSE
SSIM_WEIGHT = 0.2   # structural term rewarding edge/texture alignment
LOSS = "hybrid"     # "mse" (legacy) | "hybrid" (L1 + SSIM + perceptual)
# The hybrid recipe (L1 + SSIM + perceptual) is the standard super-resolution /
# restoration objective: L1 keeps brightness faithful without MSE's blur bias,
# SSIM rewards structure/edges, and perceptual rewards high-frequency texture.


def _ssim_loss(x: torch.Tensor, y: torch.Tensor, window: int = 11) -> torch.Tensor:
    """Differentiable SSIM loss (1 - SSIM) using average-pool windows (GPU-friendly).

    x, y: (B, C, H, W) in [-1, 1]. Returns a positive scalar (the structural
    dissimilarity), lower is better.
    """
    x01, y01 = (x + 1) / 2, (y + 1) / 2

    def _mean(z):
        return F.avg_pool2d(z, window, stride=1, padding=window // 2)

    mu_x, mu_y = _mean(x01), _mean(y01)
    sig_x = _mean(x01 * x01) - mu_x * mu_x
    sig_y = _mean(y01 * y01) - mu_y * mu_y
    sig_xy = _mean(x01 * y01) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = (
        (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    ) / (
        (mu_x**2 + mu_y**2 + c1) * (sig_x + sig_y + c2)
    )
    return 1.0 - ssim_map.mean()


def lr_for_step(
    step: int, lr: float, warmup: int, total: int, min_ratio: float
) -> float:
    """Compute the learning rate (linear warmup then cosine decay).

    args:
    - step: current training step
    - lr: peak learning rate
    - warmup: number of warmup steps
    - total: total training steps
    - min_ratio: final lr as a fraction of lr

    return:
    - learning rate for this step
    """
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(progress, 1.0)
    return lr * (
        min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    )


def make_coarse(target: torch.Tensor, downscale: int) -> torch.Tensor:
    """Downscale then upscale the target to form the blurry coarse condition.

    args:
    - target: sharp image (B, C, H, W)
    - downscale: integer factor (target // downscale is the low resolution)

    return:
    - coarse image (B, C, H, W), same shape as target, blurry
    """
    H = target.shape[-1]
    low = max(1, H // downscale)
    down = F.interpolate(target, size=low, mode="bilinear", align_corners=False)
    return F.interpolate(down, size=(H, H), mode="bilinear", align_corners=False)


def load_paths(dataset: str, image_dir: str) -> list[str]:
    """Resolve image paths for a dataset (downloading if needed).

    args:
    - dataset: dataset name
    - image_dir: directory to use

    return:
    - sorted list of image paths
    """
    if dataset == "small":
        return download_small(image_dir)
    if dataset == "pets":
        paths = list_images(image_dir)
        return paths if paths else download_pets(image_dir)
    if dataset == "celeba":
        paths = list_images(image_dir)
        return paths if paths else download_celeba(image_dir)
    if dataset == "ffhq":
        return download_ffhq(image_dir)
    if dataset == "div2k":
        return download_div2k(image_dir)
    if dataset == "coco":
        return download_coco(image_dir)
    return list_images(image_dir)  # "folder"


def _to_img(t: torch.Tensor) -> np.ndarray:
    """Convert a [-1, 1] tensor to a [0, 1] HWC numpy array.

    args:
    - t: image tensor (C, H, W) in [-1, 1]

    return:
    - numpy array (H, W, C) in [0, 1]
    """
    return ((t + 1) / 2).clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def save_sample(
    path: str,
    coarse: torch.Tensor,
    generated: torch.Tensor,
    target: torch.Tensor,
) -> None:
    """Save a 3-panel comparison image.

    args:
    - path: output file path
    - coarse: coarse input image
    - generated: diffusion-generated image
    - target: ground-truth image
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.4))
    for ax, img, title in zip(
        axs,
        [_to_img(coarse), _to_img(generated), _to_img(target)],
        ["coarse input", f"generated (strength={STRENGTH})", "target"],
    ):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    """Train the image-to-image diffusion refiner and save a sample image."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    paths = load_paths(DATASET, IMAGE_DIR)
    print(f"{len(paths)} images")

    ds = RefinerDataset(paths, TARGET_SIZE, augment=True)
    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=device == "cuda",
        drop_last=True,
    )

    diffusion = Diffusion(TIMESTEPS, BETA_START, BETA_END)
    model = DiT(
        img_size=TARGET_SIZE,
        patch_size=TOKEN_PATCH,
        in_ch=3,
        cond_ch=3,
        embed_dim=EMBED_DIM,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        mlp_ratio=MLP_RATIO,
    ).to(device)
    print(f"DiT denoiser params: {sum(p.numel() for p in model.parameters()):,}")

    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    perc = PerceptualLoss(device=device) if PERC_WEIGHT > 0 else None

    # EMA copy: sampling from the exponentially-averaged weights, rather than the
    # raw weights (which jitter step-to-step at lr 3e-4), removes grain/wavy noise.
    ema = None
    if EMA_DECAY > 0:
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update_ema() -> None:
        """Update the EMA copy toward the current model weights."""
        if ema is not None:
            for k, v in model.state_dict().items():
                ema[k].mul_(EMA_DECAY).add_(v.detach(), alpha=1.0 - EMA_DECAY)

    start_step = 0
    if INIT_FROM and os.path.exists(INIT_FROM):
        # fine-tune path: load weights (and EMA) from a base checkpoint but start
        # the schedule/counter from 0 (fresh LR warmup + cosine decay), keeping
        # the model's learned denoising/sharpen prior and swapping the data prior.
        base = torch.load(INIT_FROM, map_location="cpu", weights_only=True)
        try:
            model.load_state_dict(base["model"])
        except RuntimeError:
            print(f"INIT_FROM {INIT_FROM} architecture mismatch - starting fresh")
        else:
            if ema is not None and "ema" in base:
                ema = {k: v.to(device) for k, v in base["ema"].items()}
            print(f"initialized from {INIT_FROM} (step {base.get('step')}); training from step 0")
    elif os.path.exists(MODEL_FILE):
        ckpt = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
        try:
            model.load_state_dict(ckpt["model"])
        except RuntimeError:
            print("checkpoint architecture changed - starting fresh")
        else:
            opt.load_state_dict(ckpt["optimizer"])
            start_step = ckpt["step"]
            if ema is not None and "ema" in ckpt:
                ema = {k: v.to(device) for k, v in ckpt["ema"].items()}
            print(f"resumed from {MODEL_FILE} at step {start_step}")

    model.train()
    data_iter = iter(loader)
    running = 0.0
    bucket_sum = [0.0, 0.0, 0.0]  # per-timestep loss: low / mid / high noise
    bucket_cnt = [0, 0, 0]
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

        # coarse condition: downscale then upscale the target (blurry guide)
        coarse = make_coarse(target, DOWNSCALE)

        # conditioning dropout: blank the coarse for a random fraction, so the
        # model also learns unconditional denoising (enables CFG at inference)
        if COND_DROPOUT > 0:
            mask = torch.rand(B, 1, 1, 1, device=device) < COND_DROPOUT
            coarse = torch.where(mask, torch.zeros_like(coarse), coarse)

        # sample a random noise level and corrupt the target
        t = torch.randint(0, TIMESTEPS, (B,), device=device)
        eps = torch.randn_like(target)
        x_t = diffusion.q_sample(target, t, eps)

        # x0-prediction: predict the full clean image directly. This is
        # well-conditioned at every noise level (the target is always the full
        # image signal), and its "predict zero" baseline is meaningful enough
        # (~0.1-0.4) that the loss has to fall to actually learn. Anchoring to
        # the coarse is provided by classifier-free guidance at sampling.
        x0_pred = model(x_t, t, coarse)

        # --- loss --------------------------------------------------------------
        # Standard super-resolution/restoration recipe: L1 (less blur bias than
        # MSE) + SSIM (structure/edges) + perceptual (high-frequency texture).
        # This rewards *committing* to sharp detail instead of the "safe blur"
        # near the coarse. NOTE: no min-SNR weighting -- for x0-prediction the
        # min(1, SNR) term down-weights high-noise steps and over-rewards the
        # low-noise regime where "stay near the coarse" is cheap, which teaches
        # timidity (distorted/blurry-but-conservative output).
        if LOSS == "hybrid":
            loss = L1_WEIGHT * F.l1_loss(x0_pred, target)
            loss = loss + SSIM_WEIGHT * _ssim_loss(x0_pred, target)
            if perc is not None and PERC_WEIGHT > 0:
                loss = loss + PERC_WEIGHT * perc((x0_pred + 1) / 2, (target + 1) / 2)
        else:  # legacy "mse"
            loss = F.mse_loss(x0_pred, target)
            if perc is not None and PERC_WEIGHT > 0:
                loss = loss + PERC_WEIGHT * perc((x0_pred + 1) / 2, (target + 1) / 2)

        # per-timestep loss breakdown for diagnostics: low / mid / high noise
        loss_per = F.mse_loss(x0_pred, target, reduction="none").mean(dim=(1, 2, 3))
        bucket = (t >= 500).long() + (t >= 100).long()  # 0=low, 1=mid, 2=high
        for b in range(3):
            sel = bucket == b
            if sel.any():
                bucket_sum[b] += loss_per[sel].sum().item()
                bucket_cnt[b] += sel.sum().item()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_ema()
        running += loss.item()

        if (i + 1) % LOG_EVERY == 0:
            lr = opt.param_groups[0]["lr"]
            parts = []
            for b, name in enumerate(["low", "mid", "high"]):
                if bucket_cnt[b] > 0:
                    parts.append(f"{name} {bucket_sum[b] / bucket_cnt[b]:.3f}")
            print(
                f"step {i + 1:>7}/{STEPS}: loss {running / LOG_EVERY:.4f}"
                f"  ({', '.join(parts)})  lr {lr:.2e}",
                flush=True,
            )
            running = 0.0
            bucket_sum = [0.0, 0.0, 0.0]
            bucket_cnt = [0, 0, 0]
        if (i + 1) % SAVE_EVERY == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": ema if ema is not None else {},
                    "optimizer": opt.state_dict(),
                    "step": i + 1,
                },
                MODEL_FILE,
            )
            print(f"saved {MODEL_FILE} (step {i + 1})")

    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema if ema is not None else {},
            "optimizer": opt.state_dict(),
            "step": STEPS,
        },
        MODEL_FILE,
    )
    print(f"saved final {MODEL_FILE}")

    # demo: denoise from noise, guided by the coarse image (using EMA weights)
    target = ds[VAL_IDX].to(device)
    coarse = make_coarse(target.unsqueeze(0), DOWNSCALE)
    sample_model = model
    if ema is not None:
        # load the EMA (smoothed) weights for sampling
        sample_model.load_state_dict(ema)
    sample_model.eval()
    with torch.no_grad():
        generated = diffusion.sample(
            sample_model,
            coarse,
            strength=STRENGTH,
            sampling_steps=SAMPLING_STEPS,
            eta=ETA,
            seed=0,
            guidance_scale=GUIDANCE_SCALE,
        )
    os.makedirs(OUT_DIR, exist_ok=True)
    save_sample(
        os.path.join(OUT_DIR, "refiner_sample.png"),
        coarse[0].cpu(),
        generated[0].cpu(),
        target.cpu(),
    )
    print(f"saved sample -> {OUT_DIR}/refiner_sample.png")


if __name__ == "__main__":
    main()
