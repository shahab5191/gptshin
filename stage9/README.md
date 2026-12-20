# Stage 9 — EIGRN-Human optimization

A standalone copy of the **EIGRN-Human (`m5_eigrn_human`)** model from
`eigrn/`, created as the working stage for performance and mathematical
optimization toward transformer-level training throughput and GPU utilization.

## Model

`stage9/src/stage9/config.py` defines the canonical m5 configuration:

- `d_model=768`, `n_layers=16`, `g_blocks=64`, `d_k=64`, `n_slots=128`, `top_r=4`
- `use_memory=True`, `temporal_memory=True`, `read_threshold=0.5`,
  `write_topk=3`, `write_threshold=0.3`, `coactivate=True`
- ~135M params at `vocab_size=16384`; tied embedding head

```python
from stage9 import make_eigrn_human, load_tokenizer
tok = load_tokenizer()
model = make_eigrn_human(tok.vocab_size)
```

## Baseline (from `eigrn/results/comparison_m0_m5_m2.md`)

| model | steps | val ppl | val bpb | MQAR@8k | tok/s@8k | VRAM@8k |
|---|---|---|---|---|---|---|
| m0_transformer | 2,000 | 44.3 | 1.2449 | 5.1% | 4.8 | 2.07 GB |
| m5_eigrn_human | 2,000 | 55.6 | 1.3192 | 35.4% | 17.9 | 1.80 GB |

Transformer's advantage is PyTorch-native dense matmuls / SDPA / CUDA kernels;
EIGRN-Human is latency-bound by chunk-wise Python loops, sparse top-k memory ops,
and sequential scan bookkeeping.

## Layout

```
stage9/
├── src/stage9/
│   ├── config.py            # m5_eigrn_human config + factory
│   ├── models/eigrn.py      # EIGRNBlock + EIGRN
│   ├── layers/episodic_memory.py
│   ├── ops/                 # associative_scan, fused_scan, fused_memory
│   ├── tokenizer.py, train.py, sample.py, prepare_fineweb.py
├── data/bpe_fwe.json        # tokenizer asset (copied from eigrn/data)
├── tests/                   # copied equivalence/memory/scan tests
└── ideas/                   # optimization proposals, math derivations, prototypes
```

Large training data and checkpoints are not copied; the original assets remain
at `../eigrn/data/` and `../eigrn/results/`. Use the existing virtualenv:
`PYTHONPATH=stage9/src ../eigrn/.venv/bin/python ...` (or `uv sync` in stage9).


## GPU lock (required for GPU tests)

All agents share the single 16 GB GPU. Serialize GPU runs with:

```bash
python3 stage9/tools/gpu_lock.py status
python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- <your command>
```

The lock is an OS `flock` on `stage9/.gpu.lock` (auto-released on crash) and
`--min-free-gib` waits until enough VRAM is actually free. The user's own
training workload does not take this lock, so check `status`/free VRAM and pick
a realistic `--min-free-gib`; the default `--timeout` is 900s and
`--free-timeout` is 300s. Keep GPU tests short and release promptly.


## Overnight optimization results

See `stage9/ideas/SUMMARY.md`, `stage9/ideas/math_equations.md`, and
`stage9/experimental/results.md`. Headline: the optimized m5 prototype in
`stage9/experimental/opt_m5.py` reaches 27.2k tok/s eager (B=2,T=1024, 3.63x
over baseline) and 59.8k tok/s compiled (B=8,T=512, slightly above the m0
transformer ~52k) while preserving numerical equivalence. `stage9/train.py`
now defaults to the human m5 preset and `--compile` targets `forward_train`
(previously a no-op).


## Interactive guide

Open [`OPTIMIZATIONS.html`](OPTIMIZATIONS.html) in any browser — a self-contained, interactive explanation of every implemented optimization (pipeline map, scan/GEMM/co-activation/memory-write demos, throughput-vs-VRAM playground, equivalence explorer, and the 1k-step training curve).
