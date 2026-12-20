"""Short locked-GPU micro-validation for the matrix-parallel prototype.

Run under the Stage 9 GPU lock, e.g.::

    python3 stage9/tools/gpu_lock.py run --min-free-gib 6 --timeout 300 -- \
        bash -lc 'PYTHONPATH=stage9/src eigrn/.venv/bin/python \
        stage9/ideas/math_matrix_parallel_gpucheck.py'

Checks:
  1. tiny m5 block equivalence on CUDA (fp32)
  2. single-layer canonical-shape forward timing: reference EIGRNBlock vs
     matmul-native variant (single-read, fused projections, full-T scan,
     vectorized write), B=5, T=1024, C=256, fp32, no torch.compile
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import math_matrix_parallel_proto as proto  # noqa: E402
from stage9.layers.episodic_memory import MemoryState  # noqa: E402
from stage9.models.eigrn import EIGRNBlock, EIGRNConfig  # noqa: E402


def _cfg(**kw):
    base = dict(
        vocab_size=64,
        d_model=32,
        g_blocks=8,
        n_slots=16,
        d_k=16,
        top_r=2,
        n_layers=1,
        chunk_size=4,
        temporal_memory=True,
        read_threshold=0.5,
        write_topk=3,
        write_threshold=0.3,
        coactivate=True,
        use_fused_scan=False,
        use_fused_memory=False,
    )
    base.update(kw)
    return EIGRNConfig(**base)


def _timed(fn, reps=3, warmup=1):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record()
        fn()
        en.record()
        torch.cuda.synchronize()
        ts.append(st.elapsed_time(en))
    ts.sort()
    return ts[len(ts) // 2], ts


@torch.no_grad()
def main():
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda")
    torch.manual_seed(0)

    # ---- 1. tiny equivalence on CUDA ---------------------------------- #
    cfg = _cfg()
    bref = EIGRNBlock(cfg).to(dev)
    bvec = copy.deepcopy(bref)
    B, T, D = 2, 12, cfg.d_model
    x = torch.randn(B, T, D, device=dev)
    h0 = torch.randn(B, D, device=dev)
    state = bref.memory.init_state(B, dev)
    state = MemoryState(
        keys=state.keys.clone(),
        masks=torch.rand(B, cfg.n_slots, cfg.g_blocks, device=dev),
        ages=torch.arange(cfg.n_slots, dtype=torch.float32, device=dev).expand(B, -1).clone(),
        timestamps=torch.full((B, cfg.n_slots), -1e6, device=dev),
    )
    bref.memory.step_counter.fill_(0)
    bvec.memory.step_counter.fill_(0)
    y1, h1, m1, s1 = bref.forward(x, h0, copy.deepcopy(state))
    y2, h2, m2, s2 = proto.matmul_native_block_forward(bvec, x, h0, copy.deepcopy(state))
    err_y = (y1 - y2).abs().max().item()
    err_h = (h1 - h2).abs().max().item()
    err_k = (m1.keys - m2.keys).abs().max().item()
    err_m = (m1.masks - m2.masks).abs().max().item()
    err_a = (m1.ages - m2.ages).abs().max().item()
    err_p = (s1.p_soft - s2.p_soft).abs().max().item()
    print(
        f"[gpu-tiny] max abs err: y={err_y:.2e} h={err_h:.2e} "
        f"keys={err_k:.2e} masks={err_m:.2e} ages={err_a:.2e} p_soft={err_p:.2e}"
    )
    assert max(err_y, err_h, err_k, err_m, err_a, err_p) < 2e-3

    # ---- 2. canonical single-layer timing (fp32, no compile) ---------- #
    cfg2 = EIGRNConfig(
        vocab_size=16384,
        d_model=768,
        g_blocks=64,
        n_slots=128,
        d_k=64,
        top_r=4,
        n_layers=1,
        chunk_size=256,
        temporal_memory=True,
        read_threshold=0.5,
        write_topk=3,
        write_threshold=0.3,
        coactivate=True,
        use_fused_scan=False,
        use_fused_memory=False,
    )
    r1 = EIGRNBlock(cfg2).to(dev)
    r2 = copy.deepcopy(r1)
    B, T, D = 5, 1024, 768
    x = torch.randn(B, T, D, device=dev)
    h0 = torch.randn(B, D, device=dev)
    s0 = r1.memory.init_state(B, dev)
    s0 = MemoryState(
        keys=s0.keys,
        masks=torch.rand(B, cfg2.n_slots, cfg2.g_blocks, device=dev),
        ages=s0.ages,
        timestamps=torch.full((B, cfg2.n_slots), -1e6, device=dev),
    )

    def run_ref():
        r1.memory.step_counter.fill_(0)
        return r1.forward(x, h0, copy.deepcopy(s0))

    def run_vec():
        r2.memory.step_counter.fill_(0)
        return proto.matmul_native_block_forward(r2, x, h0, copy.deepcopy(s0))

    t_ref, ref_ts = _timed(run_ref, reps=3, warmup=1)
    t_vec, vec_ts = _timed(run_vec, reps=3, warmup=1)
    print(f"[gpu-layer] ref {t_ref:.2f} ms {ref_ts} | matmul-native {t_vec:.2f} ms {vec_ts}")
    print(f"[gpu-layer] single-layer forward speedup = {t_ref / t_vec:.2f}x")

    # ---- 3. projection fusion microbenchmark -------------------------- #
    z = torch.randn(B * T, D, device=dev)
    W_all = torch.cat(
        [r1.W_u.weight, r1.W_a.weight, r1.W_q.weight, r1.W_k.weight,
         r1.W_c.weight, r1.W_beta.weight], dim=0
    )
    b_all = torch.cat(
        [torch.zeros(D, device=dev), torch.zeros(D, device=dev),
         torch.zeros(64, device=dev), torch.zeros(64, device=dev),
         r1.W_c.bias, r1.W_beta.bias], dim=0
    )

    def six_linears():
        return (
            r1.W_u(z), r1.W_a(z), r1.W_q(z), r1.W_k(z), r1.W_c(z), r1.W_beta(z)
        )

    def one_gemm():
        return torch.nn.functional.linear(z, W_all, b_all)

    t6, _ = _timed(six_linears, reps=5, warmup=2)
    t1, _ = _timed(one_gemm, reps=5, warmup=2)
    print(f"[gpu-proj] six linears {t6:.3f} ms | one fused GEMM {t1:.3f} ms | speedup {t6 / t1:.2f}x")


if __name__ == "__main__":
    main()
