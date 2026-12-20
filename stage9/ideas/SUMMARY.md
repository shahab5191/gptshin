# Stage 9 overnight agent summary

All 9 agents completed. See individual files for derivations, code, and raw numbers.

## Perf agents
| agent | deliverable | headline result |
|---|---|---|
| kernels/fusion | `perf_kernels.md`, `perf_kernels_proto.py` | fused m5 read 2.1x/chunk, write 9.7x, Triton scan fwd+bwd 33.3x; ~30k -> ~1k launches |
| parallel/matmuls | `perf_parallel_matmul.md`, `perf_parallel_matmul_proto.py` | GPU-equiv block 1.90x at C=256, 3.1x with C=1024; packed GEMMs + global scan |
| architecture/training | `perf_architecture_training.md`, `ablation_configs.yaml` | memory path 69% of step; decay/gamma/fallback/W_k/W_beta pathologies |
| GPU profiling | `perf_gpu_profile_plan.md`, `perf_profile.py` | `--compile` was a no-op; compiling `forward_train` gives 5.3x B2/T512, 2.4x B8/T512 (54k tok/s = transformer-level) |
| SOTA transfer | `perf_sota_transfer.md`, `perf_sota_transfer_proto.py` | full m5 1.85x B1/T1024, 1.56x B2/T1024 exact loss diff 0; chunk-parallel scan 8.1x |
| optimized prototype | `perf_optimized_prototype.md`, `../experimental/` | eager B2/T1024 3.63x (27.2k tok/s); B4/T1024 2.80x (40.3k tok/s); compiled B8/T512 59.8k tok/s > transformer ~52k |

## Math agents
| agent | deliverable | headline result |
|---|---|---|
| equations | `math_equations.md` | complete m5 forward/backward/scan/memory/aux spec verified against code |
| simplification | `math_simplification.md`, `math_simplification_verify.py` | 50/50 checks; duplicate read, scan hoist, controller fusion, no_grad/vectorized write, W_k zero-grad & LRU collapse findings |
| matrix/parallel | `math_matrix_parallel.md`, `math_matrix_parallel_proto.py`, `math_matrix_parallel_gpucheck.py` | exact tensor-contraction forms, fused GEMMs; GPU error <=3.6e-7 |

## Run optimized m5 (GPU lock required)
```bash
python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
  eigrn/.venv/bin/python stage9/experimental/bench_m5.py --help
```
