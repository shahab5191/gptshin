"""Run the image-to-image diffusion refiner on one sample image.

Loads the checkpoint, denoises from noise guided by the coarse (downscaled)
image, and saves a clean 3-panel comparison: input (coarse) | output (refined)
| target (ground truth).

Usage:
    stage8-refiner-sample [image_path] [strength]
"""

import os
import random
import sys

import numpy as np
import torch
from PIL import Image

from stage8.refiner import DiT, Diffusion
from stage8.refiner_data import RefinerDataset, crop_square, to_tensor
from stage8.refiner_train import (
    BETA_END,
    BETA_START,
    DATASET,
    DOWNSCALE,
    EMBED_DIM,
    GUIDANCE_SCALE,
    IMAGE_DIR,
    MLP_RATIO,
    MODEL_FILE,
    N_HEADS,
    N_LAYERS,
    OUT_DIR,
    SAMPLING_STEPS,
    ETA,
    STRENGTH,
    TARGET_SIZE,
    TIMESTEPS,
    TOKEN_PATCH,
    load_paths,
    make_coarse,
)

SEED = 0  # fixed so re-running gives identical results


def _to_img(t: torch.Tensor) -> np.ndarray:
    """Convert a [-1, 1] tensor to a [0, 1] HWC numpy array.

    args:
    - t: image tensor (C, H, W) in [-1, 1]

    return:
    - numpy array (H, W, C) in [0, 1]
    """
    return ((t + 1) / 2).clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def main() -> None:
    """Load the refiner and save an input/output/target comparison.

    Pass an image path as argv[1] to test a specific image, and a strength
    value as argv[2] (default from refiner_train.STRENGTH); otherwise a random
    dataset image is used.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    strength = float(sys.argv[2]) if len(sys.argv) > 2 else STRENGTH
    if image_path:
        img = Image.open(image_path)
        img = crop_square(img).resize((TARGET_SIZE, TARGET_SIZE), Image.BICUBIC)
        target = to_tensor(img).to(device)
        print(f"testing image: {image_path}")
    else:
        paths = load_paths(DATASET, IMAGE_DIR)
        print(f"{len(paths)} images")
        ds = RefinerDataset(paths, TARGET_SIZE, augment=False)
        idx = random.randrange(len(ds))
        target = ds[idx].to(device)
        print(f"picked random image index {idx}")

    coarse = make_coarse(target.unsqueeze(0), DOWNSCALE)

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
    if os.path.exists(MODEL_FILE):
        ckpt = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
        try:
            # prefer the EMA (smoothed) weights, which give cleaner output than
            # the raw jittery training weights.
            if ckpt.get("ema"):
                model.load_state_dict(ckpt["ema"])
                print(f"loaded EMA weights from {MODEL_FILE} at step {ckpt.get('step')}")
            else:
                model.load_state_dict(ckpt["model"])
                print(f"loaded {MODEL_FILE} at step {ckpt.get('step')} (no EMA saved)")
        except RuntimeError:
            print("checkpoint architecture mismatch - using fresh (identity) weights")
    else:
        print("no checkpoint - using fresh weights (will predict ~noise)")

    model.eval()
    with torch.no_grad():
        output = diffusion.sample(
            model,
            coarse,
            strength=strength,
            sampling_steps=SAMPLING_STEPS,
            eta=ETA,
            seed=SEED,
            guidance_scale=GUIDANCE_SCALE,
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("input (coarse)", coarse[0]),
        ("output (refined)", output[0]),
        ("target", target),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.4))
    for ax, (title, img) in zip(axs, panels):
        ax.imshow(_to_img(img))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "refiner_inference.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
