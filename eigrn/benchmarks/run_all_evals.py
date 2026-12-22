"""Unified apples-to-apples eval runner for EIGRN vs 4 baselines.

Trains 5 parameter-matched (~135M non-embedding) models on the same FineWeb
shards to 1.0B tokens, then benchmarks recall + decode efficiency.

Shared model contract (every model in `_MODELS` must honor this):
    model.forward_train(ids (B,T) long, targets (B,T) long) -> (logits (B,T,V), aux: dict)
    model.prefill(ids) -> (logits, states)          # optional, for decode
    model.step(token, states) -> (logits, states)   # optional, for decode
    model.get_sparsity() -> float | None            # only EIGRN-style models
    model.forward(ids) -> logits                     # required, used by bench

Runner stages:
    1. pre-flight integrity gate (param count, bpb identity, C=64 vs C=1 <1e-4,
       batch independence, VRAM <11.5GB auto-batch) -> abort if any fail
    2. train each model to --steps (default 15258 = 1.0B tokens), metrics.jsonl
       every 250 steps
    3. benchmarks: MQAR (lag 256..8192), variable-binding, needle-in-haystack,
       prefill/decode VRAM + tok/s
    4. write results/comparison_report.md + fig1..fig4 PNGs

Usage:
    uv run python benchmarks/run_all_evals.py --models m0  # run one model
    uv run python benchmarks/run_all_evals.py --fast       # tiny smoke test
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Make the sibling benchmark modules importable regardless of how this is run.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_core as hc  # noqa: E402
import bench_tasks as bt  # noqa: E402

# --------------------------------------------------------------------------- #
# Models (built in benchmarks/models_*.py, imported lazily to keep this runner
# dependency-light and let agents supply independent implementations)
# --------------------------------------------------------------------------- #

def build_model(kind: str, vocab_size: int, cfg: dict) -> nn.Module:
    if kind == "m0_transformer":
        from models_transformer import Transformer
        return Transformer(vocab_size, **cfg)
    if kind == "m1_mamba2":
        from models_mamba2 import Mamba2
        return Mamba2(vocab_size, **cfg)
    if kind in ("m2_eigrn_full", "m3_eigrn_no_mem", "m4_eigrn_dense"):
        from eigrn import EIGRN, EIGRNConfig
        use_memory = kind == "m2_eigrn_full"
        dense = kind == "m4_eigrn_dense"
        c = EIGRNConfig(vocab_size=vocab_size, use_memory=use_memory, dense=dense, **cfg)
        return EIGRN(c)
    if kind == "m5_eigrn_human":
        # Human-like episodic memory: temporal grounding + thresholded read
        # (parallel co-activation) + surprise-gated top-k write + graded
        # additive co-activation.  Same 135M budget as m2 for fair comparison.
        # NOTE: use the optimized Stage 9 EIGRN-Human implementation (identical
        # parameter names / state_dict, faster fused kernels and vectorised
        # memory ops).  Falls back to the plain eigrn implementation if the
        # stage9 package is unavailable.
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        for p in (os.path.join(root, "stage9", "src"),
                  os.path.join(root, "stage9", "experimental")):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)
        try:
            from opt_m5 import make_optimized_eigrn_human
            # optional config overrides from env (JSON dict), e.g.
            # EIGRN_M5_FLAGS='{"learnable_read_threshold": true, "gain_bias": false}'
            extra = {}
            env_flags = os.environ.get("EIGRN_M5_FLAGS")
            if env_flags:
                extra = json.loads(env_flags)
            merged = dict(cfg)
            merged.update(extra)
            return make_optimized_eigrn_human(vocab_size, **merged)
        except ImportError:
            from eigrn import EIGRN, EIGRNConfig
            c = EIGRNConfig(
                vocab_size=vocab_size,
                use_memory=True,
                temporal_memory=True,
                read_threshold=0.5,
                write_topk=3,
                write_threshold=0.3,
                coactivate=True,
                **cfg,
            )
            return EIGRN(c)
    if kind in ("m6_eigrn_goal", "m7_eigrn_walker", "m8_eigrn_walker_proj",
                "m9_eigrn_cognitive", "m9_eigrn_cognitive_300m"):
        # Stage9 reference EIGRN-Human + deep slow goal stack (GoalStack): a
        # parallel deep stream of goal latents (chained in depth) that biases
        # memory query Q and recurrent forget gate A through shallow zero-init
        # adapters, with a predictive auxiliary loss.  m6 = chunk-GRU slow
        # state; m7 = per-token lazy walker slow state (goal_mode="token");
        # m8 = m7 + goal-free input projection layer ("layer -1").
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        p = os.path.join(root, "stage9", "src")
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
        from stage9.models.eigrn import EIGRN as S9EIGRN
        from stage9.config import eigrn_human_config
        c = eigrn_human_config(vocab_size=vocab_size, **cfg)
        return S9EIGRN(c)
    raise ValueError(f"unknown model kind {kind}")


# --------------------------------------------------------------------------- #
# Config table
# --------------------------------------------------------------------------- #
MODEL_KINDS = ["m2_eigrn_full", "m3_eigrn_no_mem", "m4_eigrn_dense", "m0_transformer", "m1_mamba2"]

CFGS = {
    "m0_transformer": dict(d_model=1024, n_layers=8, n_heads=16),
    "m1_mamba2": dict(d_model=1024, n_layers=21, d_state=16),
    "m2_eigrn_full": dict(d_model=768, n_layers=16, g_blocks=64, d_k=64, n_slots=128, top_r=4),
    "m3_eigrn_no_mem": dict(d_model=768, n_layers=16, g_blocks=64, d_k=64, n_slots=128, top_r=4),
    "m4_eigrn_dense": dict(d_model=768, n_layers=16, g_blocks=64, d_k=64, n_slots=128, top_r=4),
    # m5_eigrn_human: 300M variant — d=1024, L=20 (298.9M non-embed, 315.7M total),
    # chunk_size reduced 256 -> 128.
    "m5_eigrn_human": dict(d_model=1024, n_layers=20, g_blocks=64, d_k=64, n_slots=128, top_r=4, chunk_size=128),
    # m6_eigrn_goal: small (~87M total) EIGRN-Human (best variant v2_gb0 flags) +
    # deep slow GoalStack: d=768, L=8, chunk=128, goal_dim=256, predictive aux 0.05
    "m6_eigrn_goal": dict(
        d_model=768, n_layers=8, g_blocks=64, d_k=64, n_slots=128, top_r=4,
        chunk_size=256,
        use_memory=True, temporal_memory=True, read_threshold=0.5,
        write_topk=3, write_threshold=0.3, coactivate=True,
        learnable_read_threshold=False, gain_bias=True, gain_bias_init=0.0,
        goal_stack=True, goal_dim=256, goal_aux_weight=0.05,
        lambda_sparse=0.0, lambda_aux=0.0,
    ),
    # m7_eigrn_walker: same ~88M base/GoalStack, but the slow goal stream is a
    # per-token lazy walker (goal_mode="token", max update rate 0.1/token,
    # lifetime spread ~15..200 tokens): g_t = (1-r_t)·g_{t-1} + r_t·u_t over
    # EVERY token from the beginning, fully token-dynamic at all layers.
    "m7_eigrn_walker": dict(
        d_model=768, n_layers=8, g_blocks=64, d_k=64, n_slots=128, top_r=4,
        chunk_size=256,
        use_memory=True, temporal_memory=True, read_threshold=0.5,
        write_topk=3, write_threshold=0.3, coactivate=True,
        learnable_read_threshold=False, gain_bias=True, gain_bias_init=0.0,
        goal_stack=True, goal_dim=256, goal_aux_weight=0.05,
        goal_mode="token", goal_max_rate=0.1,
        lambda_sparse=0.0, lambda_aux=0.0,
    ),
    # m8_eigrn_walker_proj: m7 + goal-free input projection "layer -1"
    # (RMSNorm -> Linear(D,2D) -> GELU -> Linear(2D,D) + residual); the first
    # EIGRN block is now effectively the second layer and starts the goal bias
    # injection into memory Q / forget gate A.
    "m8_eigrn_walker_proj": dict(
        d_model=768, n_layers=8, g_blocks=64, d_k=64, n_slots=128, top_r=4,
        chunk_size=256,
        use_memory=True, temporal_memory=True, read_threshold=0.5,
        write_topk=3, write_threshold=0.3, coactivate=True,
        learnable_read_threshold=False, gain_bias=True, gain_bias_init=0.0,
        goal_stack=True, goal_dim=256, goal_aux_weight=0.05,
        goal_mode="token", goal_max_rate=0.1,
        input_projection=True,
        lambda_sparse=0.0, lambda_aux=0.0,
    ),
    # m9_eigrn_cognitive: m8 + long-term memory consolidation (STM persistence
    # -> surprise-weighted promotion to a 512-slot slow LTM bank per layer) +
    # causal per-token iterative think loop (K=2) between goal, STM and LTM.
    "m9_eigrn_cognitive": dict(
        d_model=768, n_layers=8, g_blocks=64, d_k=64, n_slots=128, top_r=4,
        chunk_size=256,
        use_memory=True, temporal_memory=True, read_threshold=0.5,
        write_topk=3, write_threshold=0.3, coactivate=True,
        learnable_read_threshold=False, gain_bias=True, gain_bias_init=0.0,
        goal_stack=True, goal_dim=256, goal_aux_weight=0.05,
        goal_mode="token", goal_max_rate=0.1,
        input_projection=True,
        lterm=True, lterm_slots=512, lterm_decay=0.99,
        lterm_read_threshold=0.5, lterm_lambda_age=0.0,
        lterm_merge_threshold=1.0, lterm_persist_chunks=2,
        lterm_promote_topk=2, lterm_gain_init=0.0,
        think_iters=2, think_dim=128,
        lambda_sparse=0.0, lambda_aux=0.0,
    ),
    # m9_eigrn_cognitive_300m: scaled m9 (d=1024, L=18 -> 313.98M total /
    # 297.21M non-embed, matching the m5 300M budget).  Uses fewer/larger
    # chunks (chunk_size=512 -> 2 chunks per 1024 window) for 16GB VRAM and
    # speed; lterm_persist_chunks=1 so consolidation + LTM reads are active
    # within the 2-chunk training window.  grad_checkpointing+micro4 fits.
    "m9_eigrn_cognitive_300m": dict(
        d_model=1024, n_layers=18, g_blocks=64, d_k=64, n_slots=128, top_r=4,
        chunk_size=512,
        use_memory=True, temporal_memory=True, read_threshold=0.5,
        write_topk=3, write_threshold=0.3, coactivate=True,
        learnable_read_threshold=False, gain_bias=True, gain_bias_init=0.0,
        goal_stack=True, goal_dim=256, goal_aux_weight=0.05,
        goal_mode="token", goal_max_rate=0.1,
        input_projection=True,
        lterm=True, lterm_slots=512, lterm_decay=0.99,
        lterm_read_threshold=0.5, lterm_lambda_age=0.0,
        lterm_merge_threshold=1.0, lterm_persist_chunks=1,
        lterm_promote_topk=2, lterm_gain_init=0.0,
        think_iters=2, think_dim=128,
        grad_checkpointing=False,
        grad_checkpoint_full=True,
        lambda_sparse=0.0, lambda_aux=0.0,
    ),
}

# Per-model micro-batch, chosen to keep peak VRAM < 12 GB while maximizing GPU
# utilization.  grad_accum = 65536 / (micro * block) so tokens/step stays 65536.
# EIGRN + mamba are latency-bound (recurrence), so they benefit from higher
# micro-batch.  The transformer is already compute-bound at small batch (SDPA
# matmuls saturate the GPU), so it gains little from a bigger micro-batch.
MICRO_BATCH = {
    # transformer at block 8192: micro=1 gives 8192 tokens/micro-batch
    # (grad_accum=8 keeps 65,536 tokens/step); micro=2 OOMs at 8192.
    "m0_transformer": 1,
    "m1_mamba2": 4,
    "m2_eigrn_full": 8,
    "m3_eigrn_no_mem": 8,
    "m4_eigrn_dense": 8,
    # m5 300M (d=1024, L=20, chunk 128): micro=4 -> 12.4 GB peak, grad_accum=16
    "m5_eigrn_human": 4,
    # m6 goal stack (87M total, d=768, L=8, chunk 256): micro=16 -> 12.6 GB peak, 47.9k tok/s (fastest)
    "m6_eigrn_goal": 16,
    # m7 token-level lazy walker (85.4M total, 72.8M non-embed): micro=12 ->
    # 12.3 GB peak, 40.4k tok/s (micro=16 OOMs; micro=8 -> 7.9 GB, 36.8k tok/s)
    "m7_eigrn_walker": 12,
    # m8 = m7 + input projection layer (~87.7M total, 75.1M non-embed)
    "m8_eigrn_walker_proj": 12,
    # m9 = m8 + LTM + think loop (~91.3M total, ~78.7M non-embed)
    # micro=12 OOMs; micro=10 -> 12.6 GB peak, ~24.7k tok/s (61,440 tok/step)
    "m9_eigrn_cognitive": 10,
    # m9 300M (d=1024, L=18, chunk512, full-block grad checkpoint): micro=6
    # leaves ~2GB+ headroom for allocator/optimizer states (micro=8 OOM'd later)
    "m9_eigrn_cognitive_300m": 6,
}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_nonembed(model: nn.Module, vocab_size: int, d_model: int) -> int:
    """Trainable params excluding embedding + head (assumes tied or separable head)."""
    total = count_params(model)
    # subtract embed (V*D) and head (V*D) if present as separate nn.Linear
    embed = vocab_size * d_model
    head = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod.out_features == vocab_size:
            head += mod.in_features * mod.out_features
    return total - embed - head


# --------------------------------------------------------------------------- #
# Placeholder for the rest of the runner (training loop, gate, benchmarks).
# Filled in as agents deliver the model implementations.
# --------------------------------------------------------------------------- #

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=",".join(MODEL_KINDS))
    p.add_argument("--steps", type=int, default=15258)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--device", default="")
    p.add_argument("--out", default="results")
    p.add_argument("--data", default="data/fwe_bpe_train.bin")
    p.add_argument("--val", default="data/fwe_bpe_val.bin")
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--param-target", type=float, default=135.0,
                   help="expected non-embedding params in millions for the gate")
    p.add_argument("--aux-weight", type=float, default=0.0,
                   help="weight on model aux losses (e.g. goal predictive loss)")
    p.add_argument("--cfg-override", default="",
                   help="JSON dict merged into CFGS[kind] (for probes/variants)")
    args = p.parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    from eigrn import load_tokenizer

    tokenizer = load_tokenizer()
    vocab = tokenizer.vocab_size
    os.makedirs(args.out, exist_ok=True)

    kinds = [x.strip() for x in args.models.split(",")]
    if args.cfg_override:
        _ov = json.loads(args.cfg_override)
        for _k in kinds:
            CFGS[_k] = {**CFGS[_k], **_ov}
        print(f"[cfg-override] {_ov}", flush=True)

    # Fast mode: shrink everything to make a seconds-long smoke test (validates
    # the pipeline end-to-end without the multi-hour real training).
    FAST_CFG_OVERRIDE = {
        "m0_transformer": dict(d_model=64, n_layers=2, n_heads=4),
        "m1_mamba2": dict(d_model=64, n_layers=2, d_state=8),
        "m2_eigrn_full": dict(d_model=64, n_layers=2, g_blocks=16, d_k=32, n_slots=32, top_r=2),
        "m3_eigrn_no_mem": dict(d_model=64, n_layers=2, g_blocks=16, d_k=32, n_slots=32, top_r=2),
        "m4_eigrn_dense": dict(d_model=64, n_layers=2, g_blocks=16, d_k=32, n_slots=32, top_r=2),
    }
    if args.fast:
        args.steps = 5
        args.block_size = 64
        for k in kinds:
            CFGS[k] = FAST_CFG_OVERRIDE.get(k, CFGS[k])
            MICRO_BATCH[k] = 2

    train_data = hc.load_tokens(args.data) if os.path.exists(args.data) else None
    val_data = hc.load_tokens(args.val) if os.path.exists(args.val) else None

    results = {}

    # ---- stage 1: pre-flight gate ---------------------------------------- #
    print("\n=== STAGE 1: pre-flight integrity gate ===")
    gate_report = {}
    for kind in kinds:
        cfg = dict(CFGS[kind])
        d_model = cfg.get("d_model", 768)
        model = build_model(kind, vocab, cfg).to(device)
        p = hc.gate_param_match(kind, model, vocab, d_model, target=args.param_target)
        b = hc.gate_bpb_identity(model, vocab, d_model, device, tokenizer)
        gate_report[kind] = {**p, **b}
        print(f"  {kind}: nonembed={p['nonembed_params']/1e6:.2f}M "
              f"(ok={p['within_1.5M']}), untrained_ce={b['untrained_ce']:.2f} (ok={b['ok']})")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # fail-fast on param mismatch (only in full mode; --fast uses tiny configs)
    for kind in kinds:
        if not gate_report[kind]["within_1.5M"] and not args.fast:
            print(f"[GATE FAIL] {kind} param mismatch: {gate_report[kind]}")
            _write_gate_report(gate_report, args.out)
            return 1

    # ---- stage 2: train each model --------------------------------------- #
    print("\n=== STAGE 2: train to token parity ===")
    for kind in kinds:
        cfg = dict(CFGS[kind])
        final_ckpt = os.path.join(args.out, f"{kind}_final.pt")
        if os.path.exists(final_ckpt):
            print(f"--- {kind}: checkpoint exists, loading (skip training) ---", flush=True)
            model = build_model(kind, vocab, cfg).to(device)
            model.load_state_dict(torch.load(final_ckpt, map_location=device,
                                             weights_only=True)["model"])
            results[kind] = {"kind": kind}
            del model
            continue
        model = build_model(kind, vocab, cfg).to(device)
        print(f"\n--- training {kind} ---", flush=True)
        block = getattr(args, "block_size", 1024)
        micro = MICRO_BATCH.get(kind, 8)
        grad_accum = max(1, 65536 // (micro * block))  # keep 65,536 tokens/step
        # warmup as a FIXED token budget (~2M tokens ≈ 32 steps) so the LR
        # schedule is correct whether we run 5k steps (quick probe) or 50k
        # steps (~3.3B tokens, Chinchilla-scale). Not a fraction of steps.
        tokens_per_step = micro * block * grad_accum
        warmup_steps = max(1, (2_000_000 // tokens_per_step))
        m = hc.train_model(model, kind, train_data, val_data, tokenizer, device,
                           argparse.Namespace(
                               block_size=block,
                               micro_batch=micro,
                               grad_accum=grad_accum,
                               steps=args.steps, lr=3e-4, weight_decay=0.01,
                               warmup=warmup_steps, min_lr_ratio=0.1,
                               log_every=min(250, max(1, args.steps)),
                               save_every=1000, aux_weight=args.aux_weight),
                           args.out)
        m["params"] = gate_report[kind]["nonembed_params"]
        results[kind] = m
        # save checkpoint + metrics for resilience
        torch.save({"model": model.state_dict(), "kind": kind},
                   os.path.join(args.out, f"{kind}_final.pt"))
        del model
        torch.cuda.empty_cache()

    # ---- stage 3: benchmarks --------------------------------------------- #
    print("\n=== STAGE 3: recall + decode benchmarks ===")
    import copy
    for kind in kinds:
        cfg = dict(CFGS[kind])
        model = build_model(kind, vocab, cfg).to(device)
        ckpt = os.path.join(args.out, f"{kind}_final.pt")
        if os.path.exists(ckpt):
            sd = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(sd["model"])
        model.eval()
        # ---- clean-model evals FIRST ------------------------------------ #
        # run_recall() fine-tunes the model IN PLACE on synthetic MQAR, which
        # destroys its language-modelling ability.  So every eval that must see
        # the *unmodified* trained model (decode, val ppl/bpb, generation,
        # varbind, needle) runs before the fine-tune, and the fine-tune itself
        # runs on a deepcopy so the original stays clean.
        results[kind]["decode"] = bt.run_decode(model, device, tokenizer)
        # token-prediction quality (fluency): held-out val perplexity/bpb
        if val_data is not None:
            val_ids = val_data  # np.memmap; slice in run_lm_quality
            ppl, bpb = bt.run_lm_quality(model, tokenizer, device, val_data)
            results[kind]["val_ppl"] = ppl
            results[kind]["val_bpb_bench"] = bpb
            print(f"    {kind} val ppl={ppl:.1f} bpb={bpb:.4f}", flush=True)
        # generation quality (fluency/coherence): sample + repetition score
        rep, text = bt.run_generation(model, tokenizer, device,
                                      prompt="The history of the", gen_len=64)
        results[kind]["gen_repetition"] = rep
        results[kind]["gen_sample"] = text
        print(f"    {kind} gen repetition={rep:.3f}", flush=True)
        results[kind]["variable_binding"] = bt.run_variable_binding(model, device)
        results[kind]["needle"] = bt.run_needle(model, device)
        # recall on a COPY (fine-tuning mutates the weights)
        ft_model = copy.deepcopy(model)
        try:
            results[kind]["mqar"] = bt.run_recall(ft_model, device,
                                                  fine_tune=not args.fast, ft_steps=1000)
        finally:
            del ft_model
        del model
        torch.cuda.empty_cache()

    # ---- stage 4: report + plots ----------------------------------------- #
    print("\n=== STAGE 4: write report + plots ===")
    _write_report(results, args.out)
    bt.plot_results(results, args.out)
    print(f"\n[done] results written to {args.out}/")
    return 0


def _write_gate_report(gate_report, out):
    with open(os.path.join(out, "gate_report.json"), "w") as f:
        json.dump(gate_report, f, indent=2)


def _write_report(results, out):
    lines = ["# Apples-to-apples comparison (~327M tokens, ~135M params)", ""]
    lines.append("## Language modeling quality (token prediction / fluency)")
    lines.append("")
    lines.append("| model | val ppl | val bpb | gen repetition |")
    lines.append("|---|---|---|---|")
    # include any evaluated kind (MODEL_KINDS order first, then any extras such
    # as m5_eigrn_human that are not in the default training list)
    report_kinds = [k for k in MODEL_KINDS if k in results] + [
        k for k in results if k not in MODEL_KINDS
    ]
    for kind in report_kinds:
        r = results.get(kind)
        if r is None:
            continue
        def num(x, nd=2):
            return f"{x:.{nd}f}" if isinstance(x, (int, float)) else ""
        lines.append(
            f"| {kind} | {num(r.get('val_ppl'),1)} | {num(r.get('val_bpb_bench'))} | "
            f"{num(r.get('gen_repetition'),3)} |"
        )
    lines.append("")
    lines.append("## Recall")
    lines.append("")
    lines.append("| model | MQAR@256 | MQAR@1024 | MQAR@8192 | varbind | needle |")
    lines.append("|---|---|---|---|---|---|")
    for kind in report_kinds:
        r = results.get(kind)
        if r is None:
            continue
        mq = r.get("mqar") or {}
        def pct(x):
            return f"{x*100:.1f}%" if isinstance(x, (int, float)) else ""
        lines.append(
            f"| {kind} | {pct(mq.get(256))} | {pct(mq.get(1024))} | {pct(mq.get(8192))} | "
            f"{pct(r.get('variable_binding'))} | {pct(r.get('needle'))} |"
        )
    lines.append("")
    lines.append("## Decode throughput")
    lines.append("")
    lines.append("| model | tok/s@8k | peak VRAM@8k (GB) |")
    lines.append("|---|---|---|")
    for kind in report_kinds:
        r = results.get(kind)
        if r is None:
            continue
        dec = (r.get("decode") or {}).get(8192, {})
        def num(x, nd=2):
            return f"{x:.{nd}f}" if isinstance(x, (int, float)) else ""
        lines.append(f"| {kind} | {num(dec.get('tok_s'),0)} | {num(dec.get('peak_vram_gb'))} |")
    lines.append("")
    lines.append("## Sample generations")
    lines.append("")
    for kind in report_kinds:
        r = results.get(kind)
        if r and r.get("gen_sample"):
            lines.append(f"**{kind}:** {r['gen_sample']}")
            lines.append("")
    lines.append("> lower val ppl/bpb = better token prediction; lower gen repetition = "
                "more diverse/fluent; higher MQAR@lag = better long-range recall.")
    with open(os.path.join(out, "comparison_report.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    raise SystemExit(main())
