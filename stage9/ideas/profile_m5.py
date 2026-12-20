"""Read-only profiling/instrumentation for Stage 9 EIGRN-Human (m5).

Usage (with GPU lock):
    python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
        env PYTHONPATH=stage9/src eigrn/.venv/bin/python stage9/ideas/profile_m5.py

Does NOT modify shared source or checkpoints.  Reports:
  1. Gradient reachability for memory write / coactivate parameters (CPU tiny model)
  2. Training micro-step timing / fwd-bwd split for m5 and ablation configs (GPU)
  3. Runtime statistics of memory reads/writes/gates/decay on the real m5 checkpoint
  4. Optional torch.profiler top CUDA/CPU ops (short, one micro-step)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from stage9.config import eigrn_human_config
from stage9.models.eigrn import EIGRN, EIGRNConfig


def grad_check():
    print("\n=== 1. Gradient reachability (tiny CPU model, m5 flags) ===")
    cfg = eigrn_human_config(
        vocab_size=64, d_model=64, g_blocks=8, d_k=16, n_slots=32, top_r=4,
        n_layers=2, chunk_size=8,
    )
    torch.manual_seed(0)
    m = EIGRN(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 24))
    logits, aux = m.forward_train(ids, ids)
    ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), ids.reshape(-1))
    loss = ce + 0.0 * sum(v for v in aux.values())  # mimic harness aux_weight=0
    loss.backward()
    print("  aux_weight=0 harness-style loss; grad norms / present:")
    for layer in range(2):
        b = m.blocks[layer]
        for name in ["W_q", "W_k", "W_c", "W_beta", "W_u", "W_a"]:
            p = getattr(b, name).weight
            g = p.grad
            print(f"    L{layer} {name:6s} grad={'None' if g is None else f'{g.norm().item():.3e}'}")
        for name, p in b.memory.named_parameters():
            g = p.grad
            print(f"    L{layer} mem.{name:12s} grad={'None' if g is None else f'{g.norm().item():.3e}'}")

    # With nonzero aux weight, which dead params wake up?
    m.zero_grad(set_to_none=True)
    logits, aux = m.forward_train(ids, ids)
    ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), ids.reshape(-1))
    (ce + 0.01 * sum(v for v in aux.values())).backward()
    print("  aux_weight=0.01; selected grad norms:")
    for name in ["W_k", "W_beta"]:
        g = m.blocks[0].__getattr__(name).weight.grad
        print(f"    L0 {name:6s} grad={'None' if g is None else f'{g.norm().item():.3e}'}")


def checkpoint_stats(ckpt_path: str, device: torch.device):
    print("\n=== 2. Real m5 checkpoint: parameter statistics ===")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
    # Linear(768, 64) default uniform init is +/- 1/sqrt(768), std ~= 0.02082.
    # A trained projection (W_q/W_c) moves away from this; W_k/W_beta in this
    # checkpoint retain init-like std and W_beta.bias is exactly 3.0000 -> std 0.
    for layer in [0, 7, 15]:
        for proj in ["W_q", "W_k", "W_c", "W_beta"]:
            k = f"blocks.{layer}.{proj}.weight"
            ck = sd[k].float()
            print(f"  L{layer} {proj:6s} ckpt_std={ck.std():.5f} "
                  f"meanabs={ck.abs().mean():.5f}", end="")
            b = k.replace(".weight", ".bias")
            if b in sd:
                print(f" bias_mean={sd[b].float().mean():.4f} bias_std={sd[b].float().std():.5f}")
            else:
                print()
        # phi stats
        for p in [f"blocks.{layer}.memory.phi.0.weight", f"blocks.{layer}.memory.phi.2.weight"]:
            if p in sd:
                x = sd[p].float()
                print(f"  L{layer} {p.split('memory.')[-1]:18s} std={x.std():.4f} meanabs={x.abs().mean():.4f}")


def timing(device: torch.device, B: int = 2, T: int = 1024, reps: int = 3):
    print(f"\n=== 3. GPU micro-step timing (B={B}, T={T}, bf16 autocast) ===")
    torch.manual_seed(0)
    ids = torch.randint(0, 16384, (B, T), device=device)
    tgt = torch.randint(0, 16384, (B, T), device=device)

    base = dict(
        vocab_size=16384, d_model=768, n_layers=16, g_blocks=64, d_k=64,
        n_slots=128, top_r=4,
    )
    variants = {
        "m5_c256(baseline)": dict(base, temporal_memory=True, read_threshold=0.5,
                                  write_topk=3, write_threshold=0.3, coactivate=True,
                                  chunk_size=256),
        "m5_c64": dict(base, temporal_memory=True, read_threshold=0.5,
                        write_topk=3, write_threshold=0.3, coactivate=True,
                        chunk_size=64),
        "m5_c512": dict(base, temporal_memory=True, read_threshold=0.5,
                         write_topk=3, write_threshold=0.3, coactivate=True,
                         chunk_size=512),
        "m5_c1024": dict(base, temporal_memory=True, read_threshold=0.5,
                          write_topk=3, write_threshold=0.3, coactivate=True,
                          chunk_size=1024),
        "m5_no_coactivate": dict(base, temporal_memory=True, read_threshold=0.5,
                                 write_topk=3, write_threshold=0.3, coactivate=False,
                                 chunk_size=256),
        "m5_no_temporal": dict(base, temporal_memory=False, read_threshold=0.5,
                               write_topk=3, write_threshold=0.3, coactivate=True,
                               chunk_size=256),
        "m2_like_fused": dict(base, temporal_memory=False, read_threshold=None,
                              write_topk=1, write_threshold=0.0, coactivate=False,
                              chunk_size=256),
        "m2_like_fused_c64": dict(base, temporal_memory=False, read_threshold=None,
                                  write_topk=1, write_threshold=0.0, coactivate=False,
                                  chunk_size=64),
        "m5_no_memory": dict(base, temporal_memory=True, read_threshold=0.5,
                             write_topk=3, write_threshold=0.3, coactivate=True,
                             chunk_size=256, use_memory=False),
    }
    rows = {}
    for name, kw in variants.items():
        cfg = EIGRNConfig(**kw)
        torch.manual_seed(0)
        model = EIGRN(cfg).to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # warmup
        for _ in range(1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, aux = model.forward_train(ids, tgt)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
            loss.backward()
            opt.step()

        torch.cuda.synchronize()
        # forward no-grad
        t0 = time.time()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(reps):
                logits, _ = model.forward_train(ids, tgt)
        torch.cuda.synchronize()
        fwd_ng = (time.time() - t0) / reps

        # forward with graph
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, aux = model.forward_train(ids, tgt)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        torch.cuda.synchronize()
        fwd_g = (time.time() - t0) / reps

        # fwd + loss + backward (no optimizer; matches one grad-accum micro-step)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, aux = model.forward_train(ids, tgt)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
                loss = loss + 0.0 * sum(v for v in aux.values())
            loss.backward()
        torch.cuda.synchronize()
        fwd_bwd = (time.time() - t0) / reps
        tok_s_fb = B * T / fwd_bwd

        # full train step including clip + AdamW (what one optimizer step costs
        # if called every micro-batch; training accumulates 8 micros per step)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, aux = model.forward_train(ids, tgt)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
                loss = loss + 0.0 * sum(v for v in aux.values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        full = (time.time() - t0) / reps
        tok_s = B * T / full
        rows[name] = dict(fwd_nograd=fwd_ng, fwd_graph=fwd_g, bwd=fwd_bwd - fwd_g,
                          fwd_bwd=fwd_bwd, full_step=full, tok_s_fb=tok_s_fb,
                          tok_s=tok_s, peak_MB=torch.cuda.max_memory_allocated() / 1e6)
        print(f"  {name:20s} fwd_ng={fwd_ng*1e3:6.1f}ms fwd+loss={fwd_g*1e3:6.1f}ms "
              f"bwd~={(fwd_bwd-fwd_g)*1e3:6.1f}ms fwd+bwd={fwd_bwd*1e3:6.1f}ms "
              f"({tok_s_fb:6.0f} tok/s) full+opt={full*1e3:6.1f}ms peak={rows[name]['peak_MB']:.0f}MB")
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def runtime_stats(ckpt_path: str, device: torch.device, T: int = 1024):
    print(f"\n=== 4. Runtime memory/gate statistics on real m5 checkpoint (B=1,T={T}) ===")
    cfg = eigrn_human_config()
    model = EIGRN(cfg).to(device)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(sd)
    model.eval()

    # Real FineWeb val window
    val = np.memmap("eigrn/data/fwe_bpe_val.bin", dtype=np.uint16, mode="r")
    start = 1000
    ids = torch.from_numpy(np.asarray(val[start:start + T], dtype=np.int64))[None].to(device)

    stats = {}

    def rec(name, val):
        stats.setdefault(name, []).append(float(val))

    # Patch instance methods to observe internals.
    for layer, block in enumerate(model.blocks):
        mem = block.memory

        def make_read(layer=layer):
            def wrapped_read(q, state):
                logits = mem._read_raw(q, state)  # record via _read_raw below; avoid double count
                return logits
            return wrapped_read

        orig_read_chunk = mem.read_chunk

        def make_read_chunk(orig, mem=mem, layer=layer):
            def wrapped(q, state):
                logits = mem._read_raw(q, state)
                W = mem.top_r_weights(logits)
                P_mem = torch.einsum("bcn,bng->bcg", W, state.masks)
                # Full-softmax surprise / confidence (same as model)
                probs = torch.softmax(logits, dim=-1)
                maxp = probs.max(dim=-1).values
                rec("logit_std", logits.std())
                rec("logit_max", logits.max())
                rec("read_kept_all_slots", (logits >= 0.5).sum(dim=-1).float().mean())
                rec("read_kept_frac", (logits >= 0.5).float().mean())
                rec("any_above_threshold_frac", (logits >= 0.5).any(dim=-1).float().mean())
                rec("W_max", W.max(dim=-1).values.mean())
                ent = -(W * W.clamp_min(1e-12).log()).sum(dim=-1).mean()
                rec("W_entropy", ent)
                rec("maxprob_conf", maxp.mean())
                rec("surprise", 1.0 - maxp.mean())
                rec("P_mem_mean", P_mem.mean())
                rec("P_mem_max", P_mem.max())
                rec("P_mem_nonzero_frac", (P_mem > 0.05).float().mean())
                rec("slot_masks_mean", state.masks.mean())
                rec("slot_masks_active_slots", (state.masks.max(dim=-1).values > 0.05).float().sum(dim=-1).mean())
                rec("ages_mean", state.ages.mean())
                if state.timestamps is not None:
                    written = state.timestamps > -1e5
                    rec("ts_written_slots", written.float().sum(dim=-1).mean())
                return orig(q, state)
            return wrapped

        mem.read_chunk = make_read_chunk(orig_read_chunk, mem, layer)

        orig_update = mem.update_chunk

        def make_update(orig, mem=mem, layer=layer):
            def wrapped(k_in, m_eff, attn, surprise, state):
                new = orig(k_in, m_eff, attn, surprise, state)
                rec("post_masks_mean", new.masks.mean())
                rec("post_masks_active_slots", (new.masks.max(dim=-1).values > 0.05).float().sum(dim=-1).mean())
                rec("post_masks_sum", new.masks.sum())
                rec("write_surprise_mean", surprise.mean())
                rec("written_frac", (surprise > 0.3).float().mean())
                return new
            return wrapped

        mem.update_chunk = make_update(orig_update, mem, layer)

        # Capture W_a pre-sigmoid output and controller gate probabilities
        def make_wa_hook(layer=layer):
            def hook(mod, inp, out):
                a = torch.sigmoid(out.float())
                rec("A_mean", a.mean())
                rec("A_std", a.std())
                rec("A_q10", a.quantile(0.1))
                rec("A_q90", a.quantile(0.9))
            return hook

        block.W_a.register_forward_hook(make_wa_hook(layer))

        # controller called for P_s, Pt, P_mem in coactivate; distinguish by call order
        call_idx = {"i": 0}

        def make_ctrl_hook(block=block):
            def hook(mod, inp, out):
                p = inp[0].detach().float()
                i = call_idx["i"] % 3
                call_idx["i"] += 1
                label = ["ctrl_Ps", "ctrl_Ptok", "ctrl_Pmem"][i]
                rec(label + "_mean", p.mean())
                rec(label + "_active", (p > 0.5).float().mean())
                rec(label + "_std", p.std())
            return hook

        block.controller.register_forward_hook(make_ctrl_hook(block))

    logits, states, aux, active_frac = model._core_forward(ids, None)
    print(f"  forward done; real sparsity buffer active_frac={float(active_frac):.4f}")
    for k, v in sorted(stats.items()):
        arr = np.array(v)
        print(f"  {k:26s} mean={arr.mean():.5f}  min={arr.min():.5f} max={arr.max():.5f} n={len(arr)}")
    # weights / decay summary
    print(f"  gamma={cfg.gamma} chunk_size={cfg.chunk_size} -> gamma**C = {cfg.gamma ** cfg.chunk_size:.3e} per chunk")
    print(f"  effective decay half-life (tokens) = {math.log(0.5)/math.log(cfg.gamma):.2f}")
    # final layer state memory stats
    for layer in [0, 7, 15]:
        st = states[layer].mem
        active_slots = (st.masks.max(-1).values > 0.05).float().sum(-1).mean().item()
        print(f"  final L{layer}: masks mean={st.masks.mean():.4f} max={st.masks.max():.4f} "
              f"active_slots={active_slots:.1f}/128 "
              f"ages[min,mean,max]={st.ages.min().item():.0f},{st.ages.mean().item():.0f},{st.ages.max().item():.0f}")
    return stats


def profile_one(device: torch.device, B=2, T=1024):
    print(f"\n=== 5. torch.profiler top ops (m5 baseline B={B},T={T}, fwd+bwd) ===")
    cfg = eigrn_human_config()
    model = EIGRN(cfg).to(device)
    model.train()
    ids = torch.randint(0, 16384, (B, T), device=device)
    tgt = torch.randint(0, 16384, (B, T), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, aux = model.forward_train(ids, tgt)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        loss = loss + 0.0 * sum(v for v in aux.values())
    loss.backward()
    opt.step()
    torch.cuda.synchronize()

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, aux = model.forward_train(ids, tgt)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
            loss = loss + 0.0 * sum(v for v in aux.values())
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=18))
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=18))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="eigrn/results/archive/m5_eigrn_human_2k_final.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-profile", action="store_true")
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--T", type=int, default=1024)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    grad_check()
    if device.type == "cuda":
        checkpoint_stats(args.ckpt, device)
        timing(device, args.B, args.T)
        runtime_stats(args.ckpt, device, args.T)
        if not args.skip_profile:
            profile_one(device, args.B, args.T)
    else:
        print("CUDA unavailable; skipped GPU profiling")


if __name__ == "__main__":
    main()
