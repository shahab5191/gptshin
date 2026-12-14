# Model Explorer — interactive refiner analysis

A local web app that loads the image-to-image diffusion **refiner** (`DiT`) and
lets you upload an image, upscale/refine it, and inspect the model while it
runs — attention heatmaps, token activations, the denoising trajectory, and
quality/metrics graphs.

## What it shows

| View | What it is |
|------|-----------|
| **Overview** | coarse input (blurry) → refined output, plus PSNR/SSIM vs an optional ground-truth target |
| **Denoising trajectory** | a slider over every DDIM step: the predicted clean image `x0` and the current noisy `x_t`, so you can watch noise → sharp |
| **Attention maps** | per-layer "attention received" heatmaps over the 32×32 token grid, plus per-head maps for the first/last layer |
| **Token activations** | each layer's 768-d token features PCA-projected to RGB, so you can see what each region encodes at each depth |
| **Graphs** | noise schedule (ᾱ, σ), timestep embedding, per-layer feature norm + residual contribution, and per-step PSNR / SSIM / Laplacian error vs target |
| **Weights** | per-parameter magnitude bar chart (93M params across the DiT) |

## Run

```bash
cd stage8
uv sync
uv run stage8-analysis-serve        # or: uv run python -m stage8.serve
```

Then open **http://127.0.0.1:8765** in your browser.

### Controls

- **Input image** — any photo; it is square-cropped and resized to 512×512.
- **Ground-truth target** *(optional)* — a second image to score the output
  against (PSNR / SSIM / Laplacian error). Useful to measure true upscaling
  quality vs the original high-res.
- **Strength** — `1.0` = start from pure noise (full generation); lower values
  = SDEdit, staying closer to the blurry input.
- **Sampling steps** — number of DDIM reverse steps (fewer = faster, coarser).
- **Eta** — `0` = deterministic DDIM, `1` = DDPM (adds noise each step).
- **Seed** — RNG seed for reproducibility.

## Architecture

```
src/stage8/
  refiner.py          # DiT + Diffusion (unchanged)
  analyze.py          # InstrumentedDiT, metrics (PSNR/SSIM/Lap), visualization
  serve.py            # FastAPI app + SSE streaming + embedded web UI
```

`InstrumentedDiT` subclasses `DiT` and registers forward hooks on the encoder's
self-attention, plus a manual `record_forward` that captures the token sequence
between every encoder layer. The reverse diffusion loop is reimplemented in
`analyze.run_analysis` (identical to `refiner.Diffusion.sample`) so every step
can be captured. All analysis runs on GPU when available; you can stream every
step live over Server-Sent Events.

## Face / portrait fine-tuning (single GPU, ~a few hours)

The refiner is trained on DIV2K (800 landscapes/nature images), so faces are
*distorted by design*: a face reduced to ~10px in the 128px coarse condition
cannot be recovered, only re-invented, and that needs a face prior. Fine-tune
the existing checkpoint on CelebA to add one:

```bash
STAGE8_DATASET=celeba \
STAGE8_IMAGE_DIR=data/celeba \
STAGE8_MODEL_FILE=model_refiner_faces.pt \
STAGE8_INIT_FROM=model_refiner.pt \
STAGE8_STEPS=40000 \
uv run stage8-refiner
```

What each override does:

| Env var | Default | Purpose |
|---------|---------|---------|
| `STAGE8_DATASET` | `div2k` | `celeba` (auto-download, 200k faces) or `ffhq` (local high-res set) |
| `STAGE8_IMAGE_DIR` | `data/div2k` | where the dataset lives |
| `STAGE8_MODEL_FILE` | `model_refiner.pt` | write a *separate* checkpoint so you keep the general model |
| `STAGE8_INIT_FROM` | *(none)* | fine-tune from this checkpoint instead of starting from scratch |
| `STAGE8_STEPS` | `200000` | fewer steps for fine-tuning (a few hours on one GPU) |
| `STAGE8_DOWNSCALE` | `4` | `2` halves the hallucination burden (256px coarse) at a detail cost |
| `STAGE8_BATCH_SIZE` | `2` | bump toward 4 if VRAM allows (16GB GPU fits ~2 at 512px) |

Then sample with the face checkpoint:

```bash
# point the sample script at the face model via MODULE_FILE is not env-wired,
# so edit refiner_train.MODEL_FILE, or use the explorer (it always loads
# refiner_train.MODEL_FILE).
```

### The data-vs-capacity rule of thumb

The refiner is **far more data-limited than capacity-limited**. DIV2K has 800
images (modern DiT models train on millions); scaling to tens of thousands of
in-domain images gives a step change that a 2× parameter bump cannot. Scale
capacity only *after* data — and prefer reducing task hardness (`DOWNSCALE` or
SDEdit `strength`) before adding parameters.

