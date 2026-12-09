"""Autoregressive rollout: predict N future frames from a seed context and
stack them (with ground truth) into a single image.

Loads the trained generator and rolls it forward: start from a real seed of
`n_context` frames, predict the next frame, append it to the context, drop the
oldest frame (sliding window), and repeat for `n_future` steps. Every predicted
frame is stored individually and all of them are stacked into one grid image.

Run with `uv run python -m stage8.rollout` (or `uv run stage8-rollout`).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from stage8 import (
    DATA_FILE,
    DROPOUT,
    EMBED_DIM,
    IMG_SIZE,
    IN_CHANNELS,
    MAX_FRAMES,
    MLP_RATIO,
    MODEL_FILE,
    N_CONTEXT_FRAMES,
    N_DECODER_LAYERS,
    N_ENCODER_LAYERS,
    N_HEADS,
    N_TEST,
    N_TRAIN,
    N_VAL,
    OUT_DIR,
    PATCH_SIZE,
    RESIDUAL,
)
from stage8.data import MovingMNIST, download_mnist
from stage8.model import Generator
from stage8.train import load_checkpoint

N_FUTURE = 10                 # how many frames to predict ahead
ROLLOUT_MODEL = "model_gen_best.pt"  # prefer best-val checkpoint, fall back to latest
SEQ = None                    # seed sequence index (None -> first val sequence)
START = 0                     # first context frame index within the sequence


@torch.no_grad()
def rollout_frames(model, data, seq, start, n_context, n_future, device):
    """Return a list of predicted (1, C, H, W) tensors, one per future frame."""
    model.eval()
    context, _ = data.batch([seq], [start], n_context, device)  # (1, K, C, H, W)
    preds = []
    for _ in range(n_future):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(context).float()                       # (1, C, H, W)
        preds.append(pred)
        # slide the window: drop the oldest frame, append the prediction
        context = torch.cat([context[:, 1:], pred.unsqueeze(1)], dim=1)
    return preds


def save_stacked(path, gt, pred):
    """Stack ground-truth (top) and predicted (bottom) frames into one grid."""
    n = gt.shape[0]
    fig, axs = plt.subplots(2, n, figsize=(n * 1.4, 3.2))
    for j in range(n):
        axs[0, j].imshow(gt[j], cmap="gray", vmin=0, vmax=1)
        axs[0, j].axis("off")
        axs[1, j].imshow(pred[j], cmap="gray", vmin=0, vmax=1)
        axs[1, j].axis("off")
    axs[0, 0].set_ylabel("ground truth", fontsize=9)
    axs[1, 0].set_ylabel("predicted", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    data = MovingMNIST(download_mnist(DATA_FILE), N_TRAIN, N_VAL, N_TEST, IN_CHANNELS)
    model = Generator(
        IMG_SIZE, PATCH_SIZE, IN_CHANNELS, EMBED_DIM, N_HEADS,
        N_ENCODER_LAYERS, N_DECODER_LAYERS, MLP_RATIO,
        N_CONTEXT_FRAMES, MAX_FRAMES, DROPOUT, RESIDUAL,
    ).to(device)

    model_file = ROLLOUT_MODEL if os.path.exists(ROLLOUT_MODEL) else MODEL_FILE
    state, _, step = load_checkpoint(model_file)
    model.load_state_dict(state)
    print(f"loaded {model_file} (step {step})")

    seq = SEQ if SEQ is not None else data.val[0]
    assert START + N_CONTEXT_FRAMES + N_FUTURE <= data.n_frames, "not enough frames in sequence"

    preds = rollout_frames(model, data, seq, START, N_CONTEXT_FRAMES, N_FUTURE, device)
    # ground-truth future frames, same window the model was asked to predict
    gt, _ = data.batch([seq], [START + N_CONTEXT_FRAMES], N_FUTURE, device)

    pred_stack = torch.cat(preds, dim=0)[:, 0].cpu().numpy()   # (N, H, W)
    gt_stack = gt[0, :, 0].cpu().numpy()                       # (N, H, W)

    # individual frames + one stacked image
    frame_dir = os.path.join(OUT_DIR, "rollout")
    os.makedirs(frame_dir, exist_ok=True)
    for i in range(N_FUTURE):
        plt.imsave(os.path.join(frame_dir, f"frame_{i:02d}.png"), pred_stack[i], cmap="gray", vmin=0, vmax=1)
    stacked = os.path.join(OUT_DIR, "rollout.png")
    save_stacked(stacked, gt_stack, pred_stack)
    print(f"saved {N_FUTURE} frames -> {frame_dir}/ and stacked grid -> {stacked}")


if __name__ == "__main__":
    main()
