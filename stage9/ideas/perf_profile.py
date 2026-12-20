"""Stage 9 EIGRN-Human (m5) performance / roofline profiling harness.

Read-only with respect to shared source: this script only imports ``stage9`` and
``eigrn/benchmarks/models_transformer.py``; it never edits models or data.

ALWAYS run under the cooperative Stage 9 GPU lock::

    python3 stage9/tools/gpu_lock.py status
    python3 stage9/tools/gpu_lock.py run --min-free-gib 4 -- \
        eigrn/.venv/bin/python stage9/ideas/perf_profile.py info
    python3 stage9/tools/gpu_lock.py run --min-free-gib 4 -- \
        eigrn/.venv/bin/python stage9/ideas/perf_profile.py bench \
            --model m5 --batch-size 2 --block-size 512 \
            --warmup 2 --steps 5 --optimizer adamw
    python3 stage9/tools/gpu_lock.py run --min-free-gib 4 -- \
        eigrn/.venv/bin/python stage9/ideas/perf_profile.py profile \
            --model m5 --batch-size 1 --block-size 512 \
            --trace-out /tmp/opencode/m5_b1_t512_trace.json

Subcommands
-----------
info     Device properties, free/total VRAM, NVIDIA-SMI utilization, versions,
         plus optional short BF16 GEMM / memory-copy microbenchmarks (--micro).
bench    Synthetic next-token training micro-step timing: forward / backward /
         optimizer split via CUDA events, tokens/s, peak VRAM, analytic FLOPs
         and TFLOPS. Supports m5 and the reference m0 transformer, config
         overrides, chunk-size sweeps, compile modes and ablations.
profile  One warmup + one active micro-step under ``torch.profiler`` with
         CPU+CUDA activities; prints top CUDA kernels / ATen ops, kernel launch
         count, per-category CUDA time, and exports a Chrome trace.

Safety
------
* GPU work refuses to run unless ``STAGE9_GPU_LOCK_HELD=1`` (set by the lock).
* Use ``--min-free-gib`` on the lock for enough VRAM for the intended config.
* No ``.item()`` or host sync inside the timed loop; events are flushed once.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# Ensure stage9/src and the reference eigrn/benchmarks are importable even when
# invoked without PYTHONPATH.
_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[2]          # repo root
_STAGE9_SRC = _ROOT / "stage9" / "src"
_EIGRN_BENCH = _ROOT / "eigrn" / "benchmarks"
for _p in (str(_STAGE9_SRC), str(_EIGRN_BENCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


# --------------------------------------------------------------------------- #
# Safety / device helpers
# --------------------------------------------------------------------------- #
def _require_lock(allow_unlocked: bool = False) -> None:
    if os.environ.get("STAGE9_GPU_LOCK_HELD") == "1":
        return
    if allow_unlocked:
        print("[perf_profile] WARNING: running without Stage 9 GPU lock",
              file=sys.stderr)
        return
    raise SystemExit(
        "[perf_profile] refusing to touch CUDA without the Stage 9 GPU lock.\n"
        "  Run: python3 stage9/tools/gpu_lock.py run --min-free-gib 4 -- "
        "eigrn/.venv/bin/python stage9/ideas/perf_profile.py ..."
    )


def _nvidia_smi_query() -> Optional[Dict[str, str]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,"
                "utilization.gpu,utilization.memory,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()
    except Exception:
        return None
    if not out:
        return None
    vals = [x.strip() for x in out[0].split(",")]
    keys = ["name", "mem_total_mib", "mem_used_mib", "mem_free_mib",
            "util_gpu_pct", "util_mem_pct", "temp_c", "power_w"]
    return dict(zip(keys, vals))


def _gpu_info() -> Dict[str, object]:
    info: Dict[str, object] = {}
    info["torch"] = torch.__version__
    info["cuda"] = torch.version.cuda
    try:
        import triton
        info["triton"] = triton.__version__
    except Exception:
        info["triton"] = None
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["device"] = p.name
        info["cc"] = f"{p.major}.{p.minor}"
        info["sms"] = p.multi_processor_count
        info["vram_total_gib"] = round(p.total_memory / (1024 ** 3), 2)
        info["vram_free_gib"] = round(
            torch.cuda.mem_get_info()[0] / (1024 ** 3), 2
        )
        info["torch_cuda_allocated_gib"] = round(
            torch.cuda.memory_allocated() / (1024 ** 3), 3
        )
    info["nvidia_smi"] = _nvidia_smi_query()
    return info


def _micro_hw_bench(device: str) -> Dict[str, object]:
    """Short BF16 GEMM peak + HBM copy bandwidth probe (not a full roofline)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    res: Dict[str, object] = {}
    # BF16 GEMM: M=N=K=4096 (large enough to saturate; ~0.14 TFLOP).
    n = 4096
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    for _ in range(3):
        c = a @ b
    torch.cuda.synchronize()
    iters = 10
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        c = a @ b
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    flops = 2 * n * n * n
    res["bf16_gemm4096_ms"] = round(ms, 3)
    res["bf16_gemm4096_tflops"] = round(flops / (ms * 1e-3) / 1e12, 2)
    del a, b, c

    # HBM copy bandwidth: 256 MiB copy.
    numel = 64 * 1024 * 1024  # 256 MiB in fp32
    x = torch.empty(numel, device=device, dtype=torch.float32)
    y = torch.empty_like(x)
    for _ in range(2):
        y.copy_(x)
    torch.cuda.synchronize()
    iters = 10
    s.record()
    for _ in range(iters):
        y.copy_(x)
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    bytes_moved = 2 * numel * 4
    res["copy_256mb_ms"] = round(ms, 3)
    res["copy_gbps"] = round(bytes_moved / (ms * 1e-3) / 1e9, 1)
    del x, y
    torch.cuda.empty_cache()
    return res


# --------------------------------------------------------------------------- #
# Model construction
# --------------------------------------------------------------------------- #
def _parse_overrides(raw: Optional[str]) -> Dict[str, object]:
    if not raw:
        return {}
    val = json.loads(raw)
    if not isinstance(val, dict):
        raise SystemExit("--overrides must be a JSON object")
    return val


def build_model(kind: str, args: argparse.Namespace, device: str):
    """Build m5 (stage9) or m0 transformer (reference) and return (model, meta)."""
    overrides = _parse_overrides(getattr(args, "overrides", None))
    if kind == "m5":
        from stage9.config import eigrn_human_config
        from stage9.models.eigrn import EIGRN

        kw: Dict[str, object] = {"vocab_size": args.vocab_size}
        kw.update(overrides)
        if getattr(args, "chunk_size", None):
            kw["chunk_size"] = args.chunk_size
        if getattr(args, "grad_checkpoint", False):
            kw["grad_checkpointing"] = True
        cfg = eigrn_human_config(**kw)
        model = EIGRN(cfg).to(device)
        meta = {
            "kind": "m5_eigrn_human",
            "config": {k: getattr(cfg, k) for k in (
                "vocab_size", "d_model", "n_layers", "g_blocks", "d_k",
                "n_slots", "top_r", "chunk_size", "temporal_memory",
                "read_threshold", "write_topk", "write_threshold",
                "coactivate", "use_fused_scan", "use_fused_memory",
                "grad_checkpointing", "ffn_mult", "tie_embeddings",
            )},
        }
    elif kind in ("m0", "transformer"):
        from models_transformer import Transformer
        kw = {"vocab_size": args.vocab_size, "d_model": 1024,
              "n_layers": 8, "n_heads": 16}
        kw.update(overrides)
        model = Transformer(**kw).to(device)
        meta = {"kind": "m0_transformer", "config": kw}
    else:
        raise SystemExit(f"unknown model kind {kind!r} (use m5 or m0)")
    meta["params_total_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    return model, meta


def _model_flops_per_token(kind: str, meta: Dict[str, object], T: int) -> Dict[str, float]:
    """Analytic dense matmul FLOPs/token (forward + fwd/bwd ~3x forward).

    Deliberately approximate: counts dense GEMM/attention *math* only, not
    elementwise/scan/reduction traffic.  Used for roofline sanity checks.
    """
    cfg = meta["config"]
    V = int(cfg["vocab_size"])
    if kind == "m5":
        D = int(cfg["d_model"])
        L = int(cfg["n_layers"])
        G = int(cfg["g_blocks"])
        dk = int(cfg["d_k"])
        N = int(cfg["n_slots"])
        # per-token linear weights in one block:
        # W_u,W_a: 2*D*D; W_q,W_k: 2*D*dk; W_c,W_beta: 2*D*G; FFN: 3*D*(4D)
        lin = 2 * D * D + 2 * D * dk + 2 * D * G + 3 * D * (4 * D)
        fwd_block = 2 * lin
        # per-token memory GEMM-equivalent FLOPs (read q@K^T, W@M, W@K,
        # write dM/dK) are small; include the 4 read/write bmm terms.
        mem = 4 * 2 * (dk * N + N * G + N * dk + N * G + N * dk) / 2
        head = 2 * V * D
        fwd = L * (fwd_block + mem) + head
    else:
        D = int(cfg.get("d_model", 1024))
        L = int(cfg.get("n_layers", 8))
        head = 2 * V * D
        fwd_lin = L * (2 * (3 * D * D + D * D) + 3 * 2 * D * 4 * D)
        # causal attention core: 2 * T * D FLOPs/token/layer
        fwd_attn = L * (2 * T * D)
        fwd = fwd_lin + fwd_attn + head
    return {
        "fwd_flops_per_token": float(fwd),
        "fwd_bwd_flops_per_token": float(3.0 * fwd),
        "note": "analytic 3x-forward estimate; exclude elementwise/scan traffic",
    }


def _make_inputs(B: int, T: int, V: int, device: str):
    xb = torch.randint(0, V, (B, T), device=device, dtype=torch.long)
    yb = torch.randint(0, V, (B, T), device=device, dtype=torch.long)
    return xb, yb


def _autocast_ctx(args: argparse.Namespace):
    enabled = getattr(args, "bf16", True) and not getattr(args, "fp32", False)
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled)


def _forward_loss(model, xb, yb, V: int, args: argparse.Namespace,
                  forward_fn=None):
    with _autocast_ctx(args):
        if forward_fn is None:
            logits, aux = model.forward_train(xb, yb)
        else:
            logits, aux = forward_fn(xb, yb)
        ce = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))
        aux_weight = float(getattr(args, "aux_weight", 0.0))
        if aux_weight != 0.0 and aux:
            aux_total = sum(v.float() for v in aux.values())
            loss = ce + aux_weight * aux_total
        else:
            loss = ce
    return loss, ce, aux


# --------------------------------------------------------------------------- #
# info
# --------------------------------------------------------------------------- #
def cmd_info(args: argparse.Namespace) -> int:
    info = _gpu_info()
    if getattr(args, "micro", False):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable")
        info["microbench"] = _micro_hw_bench("cuda")
    print(json.dumps(info, indent=2))
    return 0


# --------------------------------------------------------------------------- #
# bench
# --------------------------------------------------------------------------- #
def _bench_one(args: argparse.Namespace) -> Dict[str, object]:
    _require_lock(allow_unlocked=getattr(args, "allow_unlocked", False))
    device = "cuda"
    torch.manual_seed(0)
    model, meta = build_model(args.model, args, device)
    V = int(meta["config"]["vocab_size"])
    B, T = args.batch_size, args.block_size
    xb, yb = _make_inputs(B, T, V, device)

    compile_mode = getattr(args, "compile", "none")
    compile_target = getattr(args, "compile_target", "model")
    compile_error = None
    eager_model = model
    forward_fn = None
    if compile_mode and compile_mode != "none":
        try:
            kwargs = {}
            if compile_mode != "default":
                kwargs["mode"] = compile_mode
            fullgraph = not getattr(args, "compile_no_fullgraph", False)
            if compile_target == "forward_train":
                forward_fn = torch.compile(model.forward_train,
                                           fullgraph=fullgraph, **kwargs)
            else:
                model = torch.compile(model, fullgraph=fullgraph, **kwargs)
                if forward_fn is not None:
                    forward_fn = model.forward_train
        except Exception as exc:  # pragma: no cover - depends on environment
            compile_error = repr(exc)
            print(f"[perf_profile] torch.compile failed ({compile_error}); using eager",
                  file=sys.stderr)
            model = eager_model
            forward_fn = None

    opt_kind = getattr(args, "optimizer", "adamw")
    optimizer = None
    if opt_kind == "adamw":
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01,
                                      betas=(0.9, 0.95))
    elif opt_kind != "none":
        raise SystemExit("--optimizer must be adamw or none")

    module = model
    module.train()
    warmup = args.warmup
    steps = args.steps
    fwd_callable = forward_fn if compile_target == "forward_train" else None
    cuda_graph_mode = compile_mode in ("reduce-overhead", "max-autotune")

    def _maybe_cudagraph_mark():
        if cuda_graph_mode and fwd_callable is not None:
            mark = getattr(getattr(torch, "compiler", None),
                           "cudagraph_mark_step_begin", None)
            if mark is not None:
                mark()

    def one_micro(do_step: bool = True):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        _maybe_cudagraph_mark()
        loss, ce, _ = _forward_loss(module, xb, yb, V, args, forward_fn=fwd_callable)
        loss.backward()
        if optimizer is not None and do_step:
            optimizer.step()
        return loss, ce

    # Warmup (also triggers Triton JIT / cuBLAS autotune / compile).
    for _ in range(warmup):
        try:
            one_micro(do_step=True)
        except Exception as exc:
            if compile_mode and compile_mode != "none" and compile_error is None:
                compile_error = repr(exc)
                print(f"[perf_profile] torch.compile runtime failed "
                      f"({compile_error}); falling back to eager", file=sys.stderr)
                model = eager_model
                module = model
                compile_mode = "none"
                fwd_callable = None
                one_micro(do_step=True)
            else:
                raise
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()

    # Timed loop with per-phase events (no host sync inside loop).
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    ev3 = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    ev4 = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    t_wall0 = time.perf_counter()
    for i in range(steps):
        ev0[i].record()
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        ev1[i].record()
        _maybe_cudagraph_mark()
        loss, ce, _ = _forward_loss(module, xb, yb, V, args, forward_fn=fwd_callable)
        ev2[i].record()
        loss.backward()
        ev3[i].record()
        if optimizer is not None:
            optimizer.step()
        ev4[i].record()
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_wall0
    peak_alloc = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    def _ms(a, b):
        vals = [a[i].elapsed_time(b[i]) for i in range(steps)]
        return round(statistics.mean(vals), 4), round(statistics.median(vals), 4)

    zero_ms = _ms(ev0, ev1)
    fwd_ms = _ms(ev1, ev2)
    bwd_ms = _ms(ev2, ev3)
    opt_ms = _ms(ev3, ev4)
    tot_ms = _ms(ev0, ev4)
    gpu_ms_mean = tot_ms[0]
    tokens_per_micro = B * T
    tok_s = tokens_per_micro / (gpu_ms_mean * 1e-3) if gpu_ms_mean > 0 else float("nan")
    flops = _model_flops_per_token(args.model, meta, T)
    tflops = (tok_s * flops["fwd_bwd_flops_per_token"]) / 1e12

    out: Dict[str, object] = {
        "meta": meta,
        "run": {
            "batch_size": B,
            "block_size": T,
            "tokens_per_micro": tokens_per_micro,
            "warmup": warmup,
            "steps": steps,
            "optimizer": opt_kind,
            "compile": compile_mode,
            "compile_target": compile_target,
            "compile_error": compile_error,
            "bf16_autocast": bool(getattr(args, "bf16", True) and not getattr(args, "fp32", False)),
            "aux_weight": float(getattr(args, "aux_weight", 0.0)),
            "overrides": _parse_overrides(getattr(args, "overrides", None)),
            "chunk_size": getattr(args, "chunk_size", None),
            "grad_checkpoint": bool(getattr(args, "grad_checkpoint", False)),
        },
        "timing_ms_mean": {
            "zero_grad": zero_ms[0],
            "forward_ce": fwd_ms[0],
            "backward": bwd_ms[0],
            "optimizer": opt_ms[0],
            "total": tot_ms[0],
        },
        "timing_ms_median": {
            "forward_ce": fwd_ms[1],
            "backward": bwd_ms[1],
            "optimizer": opt_ms[1],
            "total": tot_ms[1],
        },
        "wall_s": round(wall_s, 3),
        "throughput": {
            "tokens_per_s": round(tok_s, 1),
            "est_fwd_flops_per_token": flops["fwd_flops_per_token"],
            "est_fwd_bwd_flops_per_token": flops["fwd_bwd_flops_per_token"],
            "est_tflops": round(tflops, 2),
        },
        "memory_gib": {
            "peak_allocated": round(peak_alloc / 1024 ** 3, 3),
            "peak_reserved": round(peak_reserved / 1024 ** 3, 3),
            "base_allocated_after_warmup": round(base_alloc / 1024 ** 3, 3),
        },
    }
    return out


def cmd_bench(args: argparse.Namespace) -> int:
    out = _bench_one(args)
    print(json.dumps(out, indent=2))
    if getattr(args, "json_out", None):
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2))
    del out
    gc.collect()
    torch.cuda.empty_cache()
    return 0


# --------------------------------------------------------------------------- #
# profile
# --------------------------------------------------------------------------- #
_CATEGORIES = [
    ("eigrn_fused_scan", ("_fused_scan_kernel",)),
    ("gemm", ("gemm", "cutlass", "nvjet", "cublas", "gemv", "cgemm")),
    ("triton_other", ("triton_",)),
    ("softmax_topk_lse", ("softmax", "logsumexp", "topk", "sort")),
    ("reduce", ("reduce", "sum", "mean", "norm", "max", "min")),
    ("elementwise", ("elementwise", "pointwise", "vectorized", "unary", "binary")),
    ("copy_index_movement", ("index", "scatter", "gather", "copy", "fill", "cat",
                             "clone", "contiguous", "slice", "memcpy", "memset",
                             "permute", "repeat", "flip", "tril", "triu")),
]


def _categorize(name: str) -> str:
    low = name.lower()
    for cat, pats in _CATEGORIES:
        if any(p in low for p in pats):
            return cat
    return "other"


def _event_self_device_us(ev) -> float:
    for attr in ("self_device_time_total", "self_cuda_time_total"):
        v = getattr(ev, attr, None)
        if v is not None:
            try:
                return float(v)
            except Exception:
                pass
    return 0.0


def cmd_profile(args: argparse.Namespace) -> int:
    _require_lock(allow_unlocked=getattr(args, "allow_unlocked", False))
    device = "cuda"
    torch.manual_seed(0)
    model, meta = build_model(args.model, args, device)
    V = int(meta["config"]["vocab_size"])
    B, T = args.batch_size, args.block_size
    xb, yb = _make_inputs(B, T, V, device)
    model.train()

    compile_mode = getattr(args, "compile", "none")
    compile_error = None
    forward_fn = None
    if compile_mode and compile_mode != "none":
        try:
            kwargs = {}
            if compile_mode != "default":
                kwargs["mode"] = compile_mode
            fullgraph = not getattr(args, "compile_no_fullgraph", False)
            target = getattr(args, "compile_target", "forward_train")
            if target == "forward_train":
                forward_fn = torch.compile(model.forward_train,
                                           fullgraph=fullgraph, **kwargs)
            else:
                model = torch.compile(model, fullgraph=fullgraph, **kwargs)
        except Exception as exc:
            compile_error = repr(exc)
            print(f"[perf_profile] torch.compile failed ({compile_error}); using eager",
                  file=sys.stderr)
            forward_fn = None

    # Warm up outside the profiler (Triton JIT, cuBLAS, allocator, compile).
    for _ in range(max(1, args.warmup)):
        model.zero_grad(set_to_none=True)
        loss, ce, _ = _forward_loss(model, xb, yb, V, args,
                                    forward_fn=forward_fn)
        loss.backward()
    torch.cuda.synchronize()
    model.zero_grad(set_to_none=True)

    activities = [torch.profiler.ProfilerActivity.CPU,
                  torch.profiler.ProfilerActivity.CUDA]
    trace_out = getattr(args, "trace_out", None)
    with torch.profiler.profile(
        activities=activities,
        record_shapes=bool(getattr(args, "record_shapes", False)),
        profile_memory=bool(getattr(args, "profile_memory", True)),
        with_stack=bool(getattr(args, "with_stack", False)),
        with_modules=bool(getattr(args, "with_modules", False)),
    ) as prof:
        with torch.profiler.record_function("perf_profile_microstep"):
            model.zero_grad(set_to_none=True)
            with torch.profiler.record_function("forward_train"):
                loss, ce, _ = _forward_loss(model, xb, yb, V, args,
                                            forward_fn=forward_fn)
            with torch.profiler.record_function("backward"):
                loss.backward()
        torch.cuda.synchronize()

    if trace_out:
        Path(trace_out).parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace_out))

    # Raw CUDA event/kernel count + category totals.
    raw = prof.events()
    cuda_events = []
    cpu_event_count = 0
    kernel_counts: Dict[str, int] = defaultdict(int)
    for ev in raw:
        dt = getattr(ev, "device_type", None)
        if "CUDA" in str(dt):
            cuda_events.append(ev)
            kernel_counts[ev.name] += 1
        elif "CPU" in str(dt):
            cpu_event_count += 1

    key_avgs = prof.key_averages()
    rows = []
    for e in key_avgs:
        self_dev = _event_self_device_us(e)
        self_cpu = float(getattr(e, "self_cpu_time_total", 0.0) or 0.0)
        if self_dev <= 0 and self_cpu <= 0:
            continue
        rows.append({
            "name": e.key,
            "count": int(e.count),
            "self_device_us": round(self_dev, 1),
            "self_cpu_us": round(self_cpu, 1),
            "cuda_time_pct": 0.0,
        })
    total_dev_us = sum(r["self_device_us"] for r in rows)
    total_cpu_us = sum(r["self_cpu_us"] for r in rows)
    for r in rows:
        r["cuda_time_pct"] = round(
            100.0 * r["self_device_us"] / total_dev_us, 2
        ) if total_dev_us > 0 else 0.0
    rows.sort(key=lambda r: r["self_device_us"], reverse=True)
    top_n = int(getattr(args, "top", 30))

    # Raw CUDA event categories (by kernel event name).
    cat_us: Dict[str, float] = defaultdict(float)
    cat_count: Dict[str, int] = defaultdict(int)
    for r in rows:
        cat = _categorize(r["name"])
        cat_us[cat] += r["self_device_us"]
        cat_count[cat] += r["count"]
    # Also count raw CUDA event names by category to catch kernels not in key_averages.
    raw_kernel_cat_count: Dict[str, int] = defaultdict(int)
    raw_kernel_cat_us: Dict[str, float] = defaultdict(float)
    for ev in cuda_events:
        cat = _categorize(ev.name)
        raw_kernel_cat_count[cat] += 1
        try:
            dur_us = float(ev.device_time_range.elapsed_us()) if hasattr(ev, "device_time_range") else 0.0
        except Exception:
            dur_us = 0.0
        raw_kernel_cat_us[cat] += dur_us

    out = {
        "meta": meta,
        "run": {
            "batch_size": B,
            "block_size": T,
            "tokens_per_micro": B * T,
            "warmup": args.warmup,
            "overrides": _parse_overrides(getattr(args, "overrides", None)),
            "chunk_size": getattr(args, "chunk_size", None),
            "aux_weight": float(getattr(args, "aux_weight", 0.0)),
            "compile": compile_mode,
            "compile_target": getattr(args, "compile_target", "forward_train"),
            "compile_error": compile_error,
        },
        "profiler_summary": {
            "total_self_device_us": round(total_dev_us, 1),
            "total_self_cpu_us": round(total_cpu_us, 1),
            "cuda_raw_event_count": len(cuda_events),
            "cpu_raw_event_count": cpu_event_count,
            "unique_cuda_event_names": len(kernel_counts),
            "top_cuda_events_by_count": [
                {"name": k, "count": v}
                for k, v in sorted(kernel_counts.items(), key=lambda kv: -kv[1])[:20]
            ],
            "categories_by_key_avg": {
                c: {"self_device_us": round(cat_us[c], 1),
                    "count": cat_count[c]}
                for c in sorted(cat_us, key=lambda c: -cat_us[c])
            },
            "categories_by_raw_cuda_event": {
                c: {"count": raw_kernel_cat_count[c],
                    "device_us": round(raw_kernel_cat_us[c], 1)}
                for c in sorted(raw_kernel_cat_count, key=lambda c: -raw_kernel_cat_count[c])
            },
        },
        "top_ops": rows[:top_n],
    }
    print(json.dumps(out, indent=2))
    if getattr(args, "json_out", None):
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2))
    del model, prof, rows, raw
    gc.collect()
    torch.cuda.empty_cache()
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", choices=["m5", "m0", "transformer"], default="m5")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--chunk-size", type=int, default=None,
                   help="override EIGRNConfig.chunk_size (m5 only)")
    p.add_argument("--overrides", default=None,
                   help="JSON dict of extra config overrides, e.g. "
                        "'{\"use_memory\": false}'")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--aux-weight", type=float, default=0.0)
    p.add_argument("--fp32", action="store_true",
                   help="disable bf16 autocast (default is bf16 autocast)")
    p.add_argument("--bf16", dest="bf16", action="store_true", default=True)
    p.add_argument("--allow-unlocked", action="store_true")
    p.add_argument("--json-out", default=None)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    p_info = sub.add_parser("info", help="device + optional HW microbench")
    p_info.add_argument("--micro", action="store_true")
    p_info.add_argument("--allow-unlocked", action="store_true")

    p_bench = sub.add_parser("bench", help="timing / throughput microbench")
    _add_common(p_bench)
    p_bench.add_argument("--warmup", type=int, default=2)
    p_bench.add_argument("--steps", type=int, default=5)
    p_bench.add_argument("--optimizer", choices=["adamw", "none"], default="adamw")
    p_bench.add_argument("--compile", default="none",
                         choices=["none", "default", "reduce-overhead",
                                  "max-autotune", "max-autotune-no-cudagraphs"])
    p_bench.add_argument("--compile-target", default="model",
                         choices=["model", "forward_train"],
                         help="'model' matches train.py (compiles nn.Module.forward); "
                              "'forward_train' compiles the actual entry point")
    p_bench.add_argument("--compile-no-fullgraph", action="store_true")

    p_prof = sub.add_parser("profile", help="torch.profiler kernel breakdown")
    _add_common(p_prof)
    p_prof.add_argument("--warmup", type=int, default=1)
    p_prof.add_argument("--top", type=int, default=30)
    p_prof.add_argument("--trace-out", default=None)
    p_prof.add_argument("--record-shapes", action="store_true")
    p_prof.add_argument("--profile-memory", action="store_true", default=True)
    p_prof.add_argument("--with-stack", action="store_true")
    p_prof.add_argument("--with-modules", action="store_true")
    p_prof.add_argument("--compile", default="none",
                        choices=["none", "default", "reduce-overhead",
                                 "max-autotune", "max-autotune-no-cudagraphs"])
    p_prof.add_argument("--compile-target", default="forward_train",
                        choices=["model", "forward_train"])
    p_prof.add_argument("--compile-no-fullgraph", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "info":
        return cmd_info(args)
    if args.cmd == "bench":
        return cmd_bench(args)
    if args.cmd == "profile":
        return cmd_profile(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
