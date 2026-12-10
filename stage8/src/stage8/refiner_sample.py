"""Run the image-to-image diffusion refiner on one sample image.

Loads the checkpoint and denoises from noise, guided by the coarse (downscaled)
image, showing the strength dial: coarse | strength 0.3 | strength 0.6 |
strength 1.0 | target.

Usage:
    stage8-refiner-sample [image_path]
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
    IMAGE_DIR,
    MLP_RATIO,
    MODEL_FILE,
    N_HEADS,
    N_LAYERS,
    OUT_DIR,
    SAMPLING_STEPS,
    ETA,
    TARGET_SIZE,
    TIMESTEPS,
    TOKEN_PATCH,
    load_paths,
    make_coarse,
)

# strengths to show in the grid (dial from "sharpen" to "imagine")
STRENGTHS = [0.3, 0.6, 1.0]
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
    """Load the refiner and save a strength-dial inference grid.

    Pass an image path as argv[1] to test a specific image; otherwise a random
    dataset image is used.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    image_path = sys.argv[1] if len(sys.argv) > 1 else None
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
            model.load_state_dict(ckpt["model"])
        except RuntimeError:
            print("checkpoint architecture mismatch - using fresh (identity) weights")
        else:
            print(f"loaded {MODEL_FILE} at step {ckpt.get('step')}")
    else:
        print("no checkpoint - using fresh weights (will predict ~noise)")

    model.eval()
    panels = [("coarse input", coarse[0])]
    with torch.no_grad():
        for s in STRENGTHS:
            gen = diffusion.sample(
                model, coarse, strength=s, sampling_steps=SAMPLING_STEPS, eta=ETA, seed=SEED
            )
            panels.append((f"strength {s}", gen[0]))
    panels.append(("target", target))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4))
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
