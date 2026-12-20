# Optimized m5 prototype — measured results

All GPU runs used the shared lock (`python3 stage9/tools/gpu_lock.py run ...`)
with short workloads. Canonical m5 config (`vocab=16384, d=768, L=16, G=64,
d_k=64, N=128, chunk_size=256`), bf16 autocast, forward + CE + backward.

## Eager (default) mode

| workload | baseline ms/step | opt ms/step | speedup | baseline tok/s | opt tok/s | baseline VRAM | opt VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| B=2, T=1024 | 273.35 | **75.30** | **3.63x** | 7,492 | **27,196** | 4.12 GB | 4.06 GB |
| B=4, T=1024 | 284.68 | **101.73** | **2.80x** | 14,388 | **40,264** | 6.76 GB | 6.25 GB |
| B=2, T=1024 + AdamW | 293.55 | **95.59** | **3.07x** | 6,977 | **21,425** | 4.70 GB | 4.65 GB |
| B=2, T=512 | 148.78 | **53.58** | **2.78x** | 6,883 | **19,112** | 2.79 GB | 2.96 GB |

## torch.compile (fullgraph=True, default mode, forward_train)

| workload | impl | eager ms/step | compiled ms/step | compile speedup | compiled tok/s | compiled VRAM |
|---|---|---:|---:|---:|---:|---:|
| B=1, T=256 | opt | 41.08 | **12.17** | 3.37x | 21,027 | 1.86 GB |
| B=2, T=512 | opt | 53.58 | **24.19** | 2.21x | 42,337 | 2.36 GB |
| B=2, T=512 | baseline | 148.78 | 27.03 | 5.50x | 37,890 | 2.26 GB |
| B=8, T=512 | opt | - | **68.50** | - | **59,799** | 4.99 GB |
| B=8, T=512 | baseline (agent profile) | - | 75.67 | - | 54,100 | 4.19 GiB |

Compiled opt is 1.12x faster than compiled baseline at B=2/T=512 and
~59.8k tok/s vs ~54.1k baseline compiled / ~47-52k transformer m0 at B=8.

## Numerical equivalence

- CPU fp32 small m5 config (single and multi-chunk, batch=2/T=512):
  logits max abs diff `1.4e-6 .. 2.1e-6`, loss diff `0`, sparsity equal,
  gradient max abs diff `1.2e-8 .. 5e-8`.
- GPU fp32 small config: logits max abs `1.55e-6`, loss diff `4.8e-7`,
  gradient max abs `4.5e-8`, sparse/key-align aux exact.
- GPU bf16 autocast small config: logits max abs `0.039` (mean `0.0051`),
  loss `5.41406 -> 5.41455` (diff `4.9e-4`), sparsity `0.2881 -> 0.2891`.
- GPU compiled bf16 autocast small config: logits max abs `0.035`, loss diff
  `2.4e-4`.
- CPU stateful sanity: `prefill(chunk_size=1)` vs 8x `step()` max logit diff
  `1.2e-6`.
