# Apples-to-Apples Benchmark Configuration (derived)

Target: ~135M **non-embedding** trainable parameters per model, matched within ±1M.
Vocab = 16,384 (bpe_fwe byte-level BPE). seq_len=1024, tokens_per_step=65536,
bf16 autocast, fp32 scan/memory norms, AdamW(lr=3e-4, betas(0.9,0.95), wd=0.01),
cosine schedule (warmup 1526 steps, min_lr_ratio 0.1).

## Pinned configs (non-embedding params)

| Model | d_model | layers | extra | non-embed params |
|---|---|---|---|---|
| M0_transformer | 1024 | 8 | heads=16, RoPE, SDPA | 134.3M |
| M1_mamba2 | 1024 | 21 | d_state=16, d_inner=2048 | ~136.0M |
| M2_eigrn_full | 768 | 16 | G=64, d_k=64, N=128, top_r=4 | 135.3M |
| M3_eigrn_no_mem | 768 | 16 | use_memory=False | 135.3M (params retained for match) |
| M4_eigrn_dense | 768 | 16 | use_memory=False, M_eff=1 | 135.3M (params retained for match) |

Mamba2 (M1) requires a from-scratch selective-scan (SSM) since no external dep is
installed; d_state=16. Its exact layer count is tuned so non-embedding params
equal ~135M (target 14 layers; adjust to match M0 within ±1M).

## Definitions
- RoPE = rotary positional embeddings (no params).
- SDPA = F.scaled_dot_product_attention with causal mask.
- dense = routing mask forced to all-ones (no sparsity), memory off.

## Agreement — read before running:
The config table above is DERIVED, not user-specified. It supersedes the earlier
"~135M" note in the guide, pinning exact widths/depths so all 5 match.
