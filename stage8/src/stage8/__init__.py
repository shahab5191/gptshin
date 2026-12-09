"""Stage 8: next-frame video prediction.

Pipeline (this stage implements only the first, generator, model):

    1. generator   -- ViT transformer: context-frame patches + frame/pos
                      embeddings -> small-resolution next frame (pixels)
    2. upscaler    -- (future) upscale the small frame
    3. refiner     -- (future) image-to-image diffuser, generates one high-res
                      patch at a time until the full frame is produced

Run with `uv run stage8` (or `python -m stage8`).
"""

import os

import torch

from stage8.data import MovingMNIST, download_mnist
from stage8.model import Generator
from stage8.train import evaluate, load_checkpoint, psnr, train

# --- data ---------------------------------------------------------------------
DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "mnist_test_seq.npy")
N_TRAIN, N_VAL, N_TEST = 8000, 1000, 1000

# --- generator model ----------------------------------------------------------
IMG_SIZE = 64            # frame resolution (moving MNIST is already 64x64)
PATCH_SIZE = 8           # 8x8 pixel patches -> 8x8 = 64 patches per frame
IN_CHANNELS = 3          # grayscale replicated to RGB
N_CONTEXT_FRAMES = 4     # number of context frames stacked as input
MAX_FRAMES = 32

EMBED_DIM = 256
N_HEADS = 8
N_ENCODER_LAYERS = 8
N_DECODER_LAYERS = 4
MLP_RATIO = 4.0
DROPOUT = 0.0
RESIDUAL = False         # False = absolute prediction (known-good); True = predict delta

# --- training -----------------------------------------------------------------
MODEL_FILE = "model_gen.pt"
INIT_FROM = None
STEPS = 10_000
LEARNING_RATE = 3e-4
WARMUP_STEPS = 500
MIN_LR_RATIO = 0.1
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.05
BATCH_SIZE = 32
ACCUM_STEPS = 4
LOSS = "mse"             # "mse" (known-good) or "charbonnier" or "lpips"
PERC_WEIGHT = 0.1        # weight of the perceptual term when LOSS="lpips"
SS_MAX = 0.0             # scheduled-sampling probability; 0 = disabled (known-good)
SS_RAMP_STEPS = 5_000    # linear ramp to SS_MAX over this many steps
SAVE_EVERY = 1_000
MILESTONE_EVERY = 5_000
LOG_EVERY = 100

OUT_DIR = "samples"


def _save_sample(model, data, n_context, path):
    """Predict one next frame from a val sequence and save input/pred/GT side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seq, start = data.val_pairs(n_context, step=1, cap=1)[0]
    x, y = data.batch([seq], [start], n_context, model.device)
    with torch.no_grad():
        pred = model(x)
    # Channel 0 (grayscale) for display.
    last = x[0, -1, 0].float().cpu().numpy()
    p = pred[0, 0].float().cpu().numpy()
    g = y[0, 0].float().cpu().numpy()

    fig, axs = plt.subplots(1, 3, figsize=(9, 3.4))
    for ax, img, title in zip(
        axs, [last, p, g], ["last context frame", "predicted next", "ground truth next"]
    ):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"saved sample -> {path}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    data = MovingMNIST(download_mnist(DATA_FILE), N_TRAIN, N_VAL, N_TEST, IN_CHANNELS)
    print(
        f"moving mnist: {data.n_seq} seqs x {data.n_frames} frames @ "
        f"{data.H}x{data.W} | train {data.train} val {data.val} test {data.test}"
    )

    model = Generator(
        IMG_SIZE, PATCH_SIZE, IN_CHANNELS, EMBED_DIM, N_HEADS,
        N_ENCODER_LAYERS, N_DECODER_LAYERS, MLP_RATIO,
        N_CONTEXT_FRAMES, MAX_FRAMES, DROPOUT, RESIDUAL,
    ).to(device)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"generator params: {n_total:,} | {N_ENCODER_LAYERS} enc + {N_DECODER_LAYERS} dec layers")

    val_pairs = data.val_pairs(N_CONTEXT_FRAMES)
    print(f"val windows: {len(val_pairs)}")

    opt_state, step = None, 0
    if os.path.exists(MODEL_FILE):
        state, opt_state, step = load_checkpoint(MODEL_FILE)
        try:
            model.load_state_dict(state)
        except RuntimeError:
            print("checkpoint architecture changed - starting fresh")
            opt_state, step = None, 0
        else:
            print(f"loaded full checkpoint from {MODEL_FILE} at step {step}")
    elif INIT_FROM:
        state, opt_state, step = load_checkpoint(INIT_FROM)
        model.load_state_dict(state)
        opt_state, step = None, 0
        print(f"initialised weights from {INIT_FROM}")
    else:
        print(f"{MODEL_FILE} not found - starting from random weights")

    train(
        model,
        data,
        N_CONTEXT_FRAMES,
        val_pairs,
        steps=STEPS,
        lr=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        accum_steps=ACCUM_STEPS,
        warmup_steps=WARMUP_STEPS,
        min_lr_ratio=MIN_LR_RATIO,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
        log_every=LOG_EVERY,
        save_path=MODEL_FILE,
        save_every=SAVE_EVERY,
        milestone_every=MILESTONE_EVERY,
        optimizer_state=opt_state,
        start_step=step,
        ss_max=SS_MAX,
        ss_ramp_steps=SS_RAMP_STEPS,
        loss_type=LOSS,
        perc_weight=PERC_WEIGHT,
    )

    val_mse, base_mse = evaluate(model, data, val_pairs, N_CONTEXT_FRAMES)
    print(
        f"final val mse {val_mse:.6f} (psnr {psnr(val_mse):.2f} dB)   "
        f"copy-last {base_mse:.6f} (psnr {psnr(base_mse):.2f} dB)"
    )

    _save_sample(model, data, N_CONTEXT_FRAMES, os.path.join(OUT_DIR, "prediction.png"))
