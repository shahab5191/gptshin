# Stage 8 — Next-frame video prediction

An experiment in generating the next frame of a video with a small generator
model plus a patch-wise diffuser refiner. This stage implements **only the
generator** (the refiner is future work).

## Idea

```
context frames ──► [ GENERATOR: ViT transformer ] ──► small-res next frame
                                                           │
                                                       upscale
                                                           │
                                                           ▼
high-res next frame ◄── [ REFINER: image-2-image diffuser, one patch at a time ]
```

1. **Generator** — tile each context frame into 8×8 pixel patches, flatten and
   linearly project each patch (continuous, **no vocabulary**), then add two
   learned embeddings: a *patch position* embedding (shared across frames) and a
   *frame number* embedding. A standard multi-head self-attention encoder reads
   all tokens; a set of output-query tokens (reusing the patch position
   embedding) cross-attends to it, and a linear head regresses the **pixels**
   of the small-resolution next frame directly (MSE).
2. **Upscaler** — (not built) upsample the small frame.
3. **Refiner** — (not built) an image-to-image diffuser that consumes the
   upscaled frame embedding and generates one high-res patch at a time until the
   full frame is produced (3-channel pixels per patch).

## Dataset

[Moving MNIST](http://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy)
(`mnist_test_seq.npy`, auto-downloaded on first run) — 10,000 sequences of 20
grayscale 64×64 frames, split 8000 / 1000 / 1000 by sequence. Grayscale is
replicated to 3 channels so the model runs with `IN_CHANNELS = 3`.

## Run

```bash
uv sync
uv run stage8          # download data, train the generator, save a sample PNG
```

Outputs: `model_gen.pt` (latest), `model_gen_best.pt`, `model_gen_stepN.pt`
milestones, and `samples/prediction.png` (last context frame / predicted next /
ground-truth next).

## Configuration

All hyperparameters are module-level constants in `src/stage8/__init__.py`.
