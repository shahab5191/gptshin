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
