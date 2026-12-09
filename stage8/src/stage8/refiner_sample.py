"""Run the multi-step refiner on one sample image without training.

Loads the checkpoint if present (otherwise fresh/identity weights), refines one
coarse image over the K steps, and saves a comparison across temperatures:
coarse | mean (T=0) | T=0.5 | T=1.0 | T=1.5 | target.
"""

import os

import torch

from stage8.refiner import RefinerTransformer
from stage8.refiner_data import RefinerDataset
from stage8.refiner_train import (
    DATASET,
    DOWNSCALE,
    EMBED_DIM,
    IMAGE_DIR,
    MLP_RATIO,
    MODEL_FILE,
    N_HEADS,
    N_LAYERS,
    OUT_DIR,
    REFINE_STEPS,
    TARGET_SIZE,
    TOKEN_PATCH,
    VAL_IDX,
    level_sizes,
    load_paths,
    make_levels,
    sample,
)


def _to_img(t):
    return ((t + 1) / 2).clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    paths = load_paths(DATASET, IMAGE_DIR)
    print(f"{len(paths)} images")

    ds = RefinerDataset(paths, TARGET_SIZE, augment=False)
    target = ds[VAL_IDX].to(device)
    sizes = level_sizes(TARGET_SIZE, TARGET_SIZE // DOWNSCALE, REFINE_STEPS)
    levels = make_levels(target.unsqueeze(0), sizes)
    coarse = levels[0]

    model = RefinerTransformer(
        img_size=TARGET_SIZE, patch_size=TOKEN_PATCH, embed_dim=EMBED_DIM,
        n_heads=N_HEADS, n_layers=N_LAYERS, mlp_ratio=MLP_RATIO, n_steps=REFINE_STEPS,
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
        print("no checkpoint - using fresh (identity) weights")

    model.eval()
    with torch.no_grad():
        x = coarse
        for step in range(REFINE_STEPS):
            t = torch.full((1,), step, device=device, dtype=torch.long)
            mu, logvar = model(x, t)
            x = mu

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    temps = [0.0, 0.5, 1.0, 1.5]
    panels = [("coarse input", coarse[0])]
    panels += [(f"mean (T=0)", mu[0])] + [(f"T={t}", sample(mu, logvar, t)) for t in temps[1:]]
    panels += [("target", target)]

    fig, axs = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (title, img) in zip(axs.ravel(), panels):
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
