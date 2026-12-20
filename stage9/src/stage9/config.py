"""Model configurations for Stage 9.

``EIGRN_HUMAN_CFG`` is the exact ``m5_eigrn_human`` configuration used in the
EIGRN benchmark harness (see ``eigrn/benchmarks/run_all_evals.py``).  It is a
135M-parameter model at ``vocab_size=16384`` with all human-like episodic
memory extensions enabled:

* ``temporal_memory=True``  — temporal grounding of memory slots
* ``read_threshold=0.5``    — thresholded graded co-activation read
* ``learnable_read_threshold=True`` — learn the per-layer read threshold
  (initialised to 0.5, STE surrogate gradient)
* ``write_topk=3``          — surprise-gated top-k write
* ``write_threshold=0.3``   — drop boring chunks below surprise gate
* ``coactivate=True``       — additive current + memory routing paths
* ``gain_bias=True``        — learnable additive bias on coactivation gain
  (initialised to 0.5, gain = clamp(1 - surprise + bias, 0, 1))

Baseline (2000 steps, ~327M tokens, from ``eigrn/results/comparison_m0_m5_m2.md``):
val ppl 55.6 / bpb 1.3192, MQAR@8k 35.4%, 17.9 tok/s@8k, 1.80 GB VRAM.
Transformer m0 baseline: val ppl 44.3 / bpb 1.2449, MQAR@8k 5.1%, 4.8 tok/s@8k.
"""

from __future__ import annotations

from .models.eigrn import EIGRN, EIGRNConfig

# Benchmark config shared by m5_eigrn_human (matches run_all_evals.py).
EIGRN_HUMAN_CFG: dict = dict(
    d_model=768,
    n_layers=16,
    g_blocks=64,
    d_k=64,
    n_slots=128,
    top_r=4,
)

# Human-like episodic-memory feature flags for m5.
EIGRN_HUMAN_FLAGS: dict = dict(
    use_memory=True,
    temporal_memory=True,
    read_threshold=0.5,
    learnable_read_threshold=True,
    write_topk=3,
    write_threshold=0.3,
    coactivate=True,
    gain_bias=True,
    gain_bias_init=0.5,
)


def eigrn_human_config(vocab_size: int = 16384, **overrides) -> EIGRNConfig:
    """Return the canonical Stage 9 EIGRN-Human (m5) config."""
    kw = {"vocab_size": vocab_size, **EIGRN_HUMAN_CFG, **EIGRN_HUMAN_FLAGS, **overrides}
    return EIGRNConfig(**kw)


def make_eigrn_human(vocab_size: int = 16384, **overrides) -> EIGRN:
    """Build a fresh EIGRN-Human (m5) model."""
    return EIGRN(eigrn_human_config(vocab_size=vocab_size, **overrides))
