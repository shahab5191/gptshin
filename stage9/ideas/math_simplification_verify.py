"""CPU numerical verification of the algebraic simplifications in
``math_simplification.md``.

Run with:
    PYTHONPATH=stage9/src eigrn/.venv/bin/python \
        stage9/ideas/math_simplification_verify.py

All tests are tiny CPU tensors.  No shared source is modified.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from stage9.layers.episodic_memory import (
    CircuitController,
    EpisodicMemoryBank,
    MemoryState,
    _rms_norm,
)
from stage9.models.eigrn import EIGRN, EIGRNConfig
from stage9.ops.associative_scan import parallel_scan

torch.manual_seed(0)
torch.set_default_dtype(torch.float32)
DEV = torch.device("cpu")

PASS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"FAIL {name}: {detail}")
    PASS.append(name)
    print(f"PASS  {name}" + (f"  [{detail}]" if detail else ""))


def close(a: torch.Tensor, b: torch.Tensor, atol=1e-5, rtol=1e-5) -> bool:
    return torch.allclose(a, b, atol=atol, rtol=rtol)


# --------------------------------------------------------------------------- #
# 1. Affine recurrence: scan / chunk / closed forms / triangular form
# --------------------------------------------------------------------------- #
def test_recurrence():
    B, T, D = 2, 7, 3
    a_logits = torch.randn(B, T, D, requires_grad=True)
    a = torch.sigmoid(a_logits).detach().requires_grad_(True)
    b = torch.randn(B, T, D, requires_grad=True)
    h0 = torch.randn(B, D, requires_grad=True)

    # sequential reference
    H_seq = []
    h = h0
    for t in range(T):
        h = a[:, t] * h + b[:, t]
        H_seq.append(h)
    H_seq = torch.stack(H_seq, dim=1)

    H_scan = parallel_scan(a, b, h0)
    check("recurrence: parallel_scan == naive sequential", close(H_scan, H_seq, 1e-6, 1e-6))

    # chunked scans with carried state == one global scan
    C = 3
    H_parts, hc = [], h0
    for c0 in range(0, T, C):
        c1 = min(c0 + C, T)
        Hs = parallel_scan(a[:, c0:c1], b[:, c0:c1], hc)
        hc = Hs[:, -1]
        H_parts.append(Hs)
    H_chunked = torch.cat(H_parts, dim=1)
    check("recurrence: chunked scans == global scan", close(H_chunked, H_scan, 1e-6, 1e-6))

    # gradients of global vs chunked vs sequential (upstream random)
    up = torch.randn_like(H_scan)
    ga1 = torch.autograd.grad((H_scan * up).sum(), (a, b, h0), retain_graph=True)
    ga2 = torch.autograd.grad((H_chunked * up).sum(), (a, b, h0), retain_graph=True)
    ga3 = torch.autograd.grad((H_seq * up).sum(), (a, b, h0), retain_graph=True)
    check("recurrence: grads global == sequential", all(close(x, y, 1e-5, 1e-5) for x, y in zip(ga1, ga3)))
    check("recurrence: grads chunked == sequential", all(close(x, y, 1e-5, 1e-5) for x, y in zip(ga2, ga3)))

    # Closed form with cumulative products (small T, numerically safe here)
    a_np = a.detach()
    b_np = b.detach()
    h0_np = h0.detach()
    p = torch.cumprod(a_np, dim=1)  # (B,T,D)
    H_closed = p * h0_np[:, None, :]
    for t in range(T):
        for k in range(t + 1):
            w = torch.ones_like(a_np[:, 0])
            for s in range(k + 1, t + 1):
                w = w * a_np[:, s]
            H_closed[:, t] += w * b_np[:, k]
    check("recurrence: closed-form prefix-product admits exact h_t", close(H_closed, H_scan, 1e-5, 1e-5))

    # Per-channel triangular solve form: H = (I - D S)^-1 (b + a_1 h0 e_1)
    T1, B1 = 6, 1
    a1 = a_np[:1, :T1, :1]
    b1 = b_np[:1, :T1, :1]
    h01 = h0_np[:1, :1]
    S = torch.zeros(T1, T1)
    for t in range(1, T1):
        S[t, t - 1] = 1.0
    Dmat = torch.diag(a1[0, :, 0])
    M = torch.eye(T1) - Dmat @ S
    rhs = b1[0, :, 0] + torch.zeros(T1)
    rhs[0] = rhs[0] + a1[0, 0, 0] * h01[0, 0]
    H_tri = torch.linalg.solve(M, rhs)[None, :, None]
    check("recurrence: triangular solve form", close(H_tri, H_scan[:1, :T1, :1], 1e-5, 1e-5))

    # b = (1-A) U: convex-combination weights sum to 1 (telescoping)
    U = torch.randn(B, T, D)
    h0z = torch.zeros(B, D)
    H_U = parallel_scan(a_np[:1], (1 - a_np[:1]) * U[:1], h0z[:1])
    # coefficient matrix (row t): h0 weight = prod_{s<=t} a_s
    coef = torch.zeros(T, T + 1)
    cumprod = torch.ones(T)
    for t in range(T):
        prod = torch.ones(())
        prod = prod * a_np[0, 0, 0]
        # easier loop
        p0 = a_np[0, 0, 0]
        for t in range(T):
            if t == 0:
                cumprod[0] = p0
            else:
                cumprod[t] = cumprod[t - 1] * a_np[0, t, 0]
    for t in range(T):
        coef[t, 0] = cumprod[t]
        for k in range(t + 1):
            w = 1 - a_np[0, k, 0]
            for s in range(k + 1, t + 1):
                w = w * a_np[0, s, 0]
            coef[t, k + 1] = w
    check(
        "recurrence: convex weights sum to 1",
        close(coef.sum(-1), torch.ones(T), 1e-5, 1e-5),
        f"max dev={(coef.sum(-1)-1).abs().max().item():.1e}",
    )
    H_U_ref = H_U[0, :, 0]
    H_U_weighted = torch.stack([coef[t, 0] * h0z[0, 0] + (coef[t, 1:] * U[0, :, 0]).sum() for t in range(T)])
    check("recurrence: b=(1-A)U closed convex form", close(H_U_ref, H_U_weighted, 1e-5, 1e-5))

    # Numerically stable complement: sigmoid(-z) == 1 - sigmoid(z) mathematically,
    # but avoids cancellation when sigmoid(z) rounds to 1.
    z = torch.tensor([0.0, 2.0, 10.0, 30.0])
    naive = 1.0 - torch.sigmoid(z)
    stable = torch.sigmoid(-z)
    check("recurrence: sigmoid(-z) == 1-sigmoid(z) at moderate z", close(naive[:3], stable[:3], 1e-7, 1e-7))
    check(
        "recurrence: sigmoid(-z) retains small update where 1-sigmoid underflows",
        stable[-1].item() > 0 and naive[-1].item() == 0.0,
        f"1-sig(30)={naive[-1].item():.1e}, sig(-30)={stable[-1].item():.1e}",
    )


# --------------------------------------------------------------------------- #
# 2. Controller STE / coactivate fusion / masks / P_s / conf
# --------------------------------------------------------------------------- #
def ste_mask(p: torch.Tensor, tau: float) -> torch.Tensor:
    hard = (p > tau).to(p.dtype)
    return hard + (p - p.detach())


def test_controller_and_conf():
    B, C, G, D, tau = 2, 3, 5, 15, 0.5
    bs = D // G
    ctrl = CircuitController(D, G, tau=tau)

    Pt = torch.rand(B, C, G, requires_grad=True) * 0.6 + 0.2
    Pm = torch.rand(B, C, G, requires_grad=True) * 0.6 + 0.2
    beta = torch.rand(B, C, G, requires_grad=True) * 0.8 + 0.1
    U = torch.randn(B, C, D, requires_grad=True)
    gain = (torch.rand(B, C, 1) * 0.8 + 0.1).requires_grad_(True)

    # --- original code path ---
    _, m_tok_exp_ref = ctrl(Pt)
    _, m_mem_exp_ref = ctrl(Pm)
    U_tilde_ref = U * m_tok_exp_ref + gain * (U * m_mem_exp_ref)
    w_ref = torch.randn_like(U_tilde_ref)
    g_ref = torch.autograd.grad((U_tilde_ref * w_ref).sum(), (Pt, Pm, U, gain))

    # --- fused G-level STE + one grouped broadcast ---
    m_sum = ste_mask(Pt, tau) + gain * ste_mask(Pm, tau)
    m_exp = m_sum.unsqueeze(-1).expand(B, C, G, bs).reshape(B, C, D)
    U_tilde_fus = U * m_exp
    # grouped view equivalent, no materialised (B,C,D) mask copy:
    U_tilde_grp = (U.view(B, C, G, bs) * m_sum.unsqueeze(-1)).reshape(B, C, D)
    w_fus = torch.randn_like(U_tilde_fus)
    # same upstream w_ref to compare gradients exactly
    ref_fus = (U_tilde_fus * w_ref).sum()
    g_fus = torch.autograd.grad(ref_fus, (Pt, Pm, U, gain))
    check("controller: fused coactivate forward == original", close(U_tilde_fus, U_tilde_ref, 0, 0) or close(U_tilde_fus, U_tilde_ref, 1e-6, 1e-6))
    check("controller: grouped-view forward == expanded mask", close(U_tilde_grp, U_tilde_fus, 0, 0))
    check(
        "controller: fused coactivate gradients == original",
        all(close(a, b, 1e-6, 1e-6) for a, b in zip(g_ref, g_fus)),
        "grads wrt Pt, Pm, U, gain",
    )
    # Forward of STE mask is exactly binary hard mask
    check("controller: STE forward is binary hard", set(ste_mask(Pt, tau).unique().tolist()) <= {0.0, 1.0})
    # STE derivative is identity everywhere (even inactive blocks)
    ptest = torch.tensor([[[0.1, 0.9]]], requires_grad=True)
    (ste_mask(ptest, tau) * torch.tensor([[[3.0, 5.0]]])).sum().backward()
    check("controller: STE grad is identity on inactive and active", close(ptest.grad, torch.tensor([[[3.0, 5.0]]]), 0, 0))

    # P_s blend rewrite
    Ps_ref = beta * Pt + (1.0 - beta) * Pm
    Ps_new = Pm + beta * (Pt - Pm)
    check("controller: P_s blend rewrite exact", close(Ps_ref.detach(), Ps_new.detach(), 1e-6, 1e-6))

    # conf / surprise closed forms (full softmax)
    L = torch.randn(4, 6, 9) * 2.0
    # reference from episodic_memory.EpisodicMemoryBank.surprise
    bank = EpisodicMemoryBank(n_slots=9, d_k=4, g_blocks=3, top_r=2, read_threshold=0.5)
    sur_ref = bank.surprise(L)
    m = L.max(dim=-1).values
    lse = torch.logsumexp(L, dim=-1)
    conf_ref = torch.exp(m - lse)
    sur_expm1 = -torch.expm1(m - lse)
    Z = torch.exp(L - m.unsqueeze(-1)).sum(dim=-1)
    conf_direct = 1.0 / Z
    check("memory: conf == max softmax", close(conf_ref, conf_direct, 1e-6, 1e-6))
    check("memory: surprise == 1-conf via -expm1", close(sur_ref, sur_expm1, 1e-6, 1e-6))
    check("memory: conf in (0,1], clamp redundant", (conf_ref > 0).all() and (conf_ref <= 1.0).all())
    # Numerical stability near saturation (compare fp32 formulas to fp64 truth)
    for gap in (5.0, 10.0, 12.0):
        Lsat = torch.tensor([[[0.0, -gap, -2 * gap]]], dtype=torch.float32)
        m_s = Lsat.max(-1).values
        lse_s = torch.logsumexp(Lsat, -1)
        s_naive = (1.0 - torch.exp(m_s - lse_s)).item()
        # Masking the argmax term before summing avoids the cancellation in
        # 1 - 1/Z and in 1-exp(-logZ); Z = 1 + S_other.
        e = torch.exp(Lsat - m_s.unsqueeze(-1))
        idx = Lsat.argmax(-1, keepdim=True)
        e_other = e.scatter(-1, idx, torch.zeros_like(idx, dtype=e.dtype))
        S_other = e_other.sum(-1)
        s_stable = (S_other / (1.0 + S_other)).item()
        L64 = Lsat.double()
        exact = (1.0 - torch.exp(L64.max(-1).values - torch.logsumexp(L64, -1))).item()
        err_naive = abs(s_naive - exact)
        err_stable = abs(s_stable - exact)
        check(
            f"memory: masked S_other/ (1+S_other) surprise accurate (gap={gap:g})",
            err_stable <= err_naive + 1e-12 and err_stable < 1e-9,
            f"naive err={err_naive:.1e}, stable err={err_stable:.1e}",
        )

    # Fused mask from P_s only needed for sparsity metric: forward equals controller
    m_eff, _ = ctrl(Ps_ref.detach())
    hard_ps = (Ps_ref.detach() > tau).to(Ps_ref.dtype)
    check("controller: stats mask == hard(P_s) forward", torch.equal(m_eff, hard_ps))


# --------------------------------------------------------------------------- #
# 3. Memory read: single logits computation, slot bias, threshold softmax
# --------------------------------------------------------------------------- #
def test_read():
    torch.manual_seed(1)
    B, C, N, d_k, G = 2, 4, 12, 8, 6
    bank = EpisodicMemoryBank(
        n_slots=N, d_k=d_k, g_blocks=G, top_r=3,
        gamma=0.95, eta=0.3, lambda_age=1e-2, temporal=True, read_threshold=0.5,
    )
    state = bank.init_state(B, DEV)
    # make timestamps non-trivial
    ts = torch.full((B, N), 3.0)
    ts[:, :6] = torch.tensor([1.0, 2.0, 3.0, 4.0, 6.0, 0.0])
    ts[1, :3] = torch.tensor([-1e6, 2.0, 5.0])
    state = MemoryState(keys=state.keys, masks=state.masks, ages=state.ages, timestamps=ts)
    bank.step_counter.fill_(5)
    q = _rms_norm(torch.randn(B, C, d_k))

    logits_ref = bank._read_raw(q, state)

    # fast: combine static slot terms into one (B,N) bias, phi evaluated once
    sim = torch.bmm(q, state.keys.transpose(1, 2)) / (d_k ** 0.5)
    t_now = bank.step_counter.float()
    dt = (t_now - state.timestamps[:, None, :]).clamp(min=0.0).clamp(max=1e6)
    time_score = torch.tanh(bank.phi(torch.log1p(dt).unsqueeze(-1))).squeeze(-1) * 4.0
    slot_bias = -bank.lambda_age * state.ages[:, None, :] + time_score
    logits_fast = sim + slot_bias
    check("memory read: fused slot bias == age+time terms", close(logits_fast, logits_ref, 1e-6, 1e-6))

    # single-pass read: logits -> W, P_mem, surprise (no second _read_raw)
    W_ref = bank.top_r_weights(logits_ref)
    P_ref = torch.einsum("bcn,bng->bcg", W_ref, state.masks)
    W_chk, P_chk = bank.read_chunk(q, state)
    check("memory read: read_chunk duplicate _read_raw exact", close(W_chk, W_ref, 0, 0) and close(P_chk, P_ref, 0, 0))
    check("memory read: P_mem == bmm(W, masks)", close(torch.bmm(W_ref, state.masks), P_ref, 1e-6, 1e-6))

    # threshold softmax simplified guard
    W_fast = torch.softmax(
        torch.where(logits_ref >= bank.read_threshold, logits_ref, torch.full_like(logits_ref, float("-inf"))).where(
            (logits_ref >= bank.read_threshold).any(dim=-1, keepdim=True),
            torch.zeros_like(logits_ref),
        ),
        dim=-1,
    )
    check("memory read: threshold softmax simplified == reference", close(W_fast, W_ref, 1e-7, 1e-7))

    # all-below fallback = uniform 1/N; gradient zero to logits; LRU side effect
    logits_low = torch.full((B, C, N), -1.0, requires_grad=True)
    W_low = bank.top_r_weights(logits_low)
    check("memory read: all-below threshold returns uniform 1/N", close(W_low, torch.full_like(W_low, 1.0 / N), 1e-7, 1e-7))
    (W_low.sum()).backward()
    check("memory read: all-below fallback has zero grad wrt logits", logits_low.grad is None or torch.count_nonzero(logits_low.grad) == 0)

    # update consequences of uniform W: every slot receives w_slot=C/N
    bank2 = EpisodicMemoryBank(n_slots=4, d_k=4, g_blocks=3, top_r=2)
    st = bank2.init_state(1, DEV)
    st.ages.fill_(10.0)
    ks = _rms_norm(torch.randn(1, 4, 4))
    ms = torch.rand(1, 4, 3)
    Wuni = torch.full((1, 4, 4), 1.0 / 4.0)
    surp = torch.zeros(1, 4)
    # force history fixed: copy ages with novel state; use temporal=False so ts None
    st2 = MemoryState(keys=st.keys.clone(), masks=st.masks.clone(), ages=st.ages.clone())
    out = bank2.update_chunk(ks, ms, Wuni, surp, st2)
    # w_slot = 4 * (1/4) = 1 > eps_hit => every slot hit => all ages 0 (novelty also 0)
    check(
        "memory read: uniform fallback resets all ages via hit (LRU collapse)",
        torch.all(out.ages == 0),
        f"ages={out.ages.tolist()}",
    )

    # top-r ties can keep > k slots (semantic note)
    bank_r = EpisodicMemoryBank(n_slots=5, d_k=4, g_blocks=2, top_r=2)
    Ltie = torch.tensor([[[1.0, 1.0, 1.0, 0.0, -1.0]]])
    Wtie = bank_r.top_r_weights(Ltie)
    check(
        "memory read: top-r >= tie keeps >k slots (documented semantics)",
        (Wtie > 0).sum().item() == 3,
        f"nonzero slots={(Wtie > 0).sum().item()}",
    )


# --------------------------------------------------------------------------- #
# 4. Memory update: single-bmm dM/dK + vectorized novelty insertion
# --------------------------------------------------------------------------- #
def _fast_update_chunk(bank: EpisodicMemoryBank, k_in, m_write, W, surprise, state, t_now):
    K, M, age = state.keys, state.masks, state.ages
    timestamps = state.timestamps
    B, C, d_k = k_in.shape
    N, G = M.shape[1], M.shape[2]
    gC = bank.gamma ** C

    M_dec = gC * M
    conf = (1.0 - surprise).clamp(0.0, 1.0)
    Wr = W * conf.unsqueeze(-1)  # (B,C,N)
    w_slot = W.sum(dim=1)  # (B,N)
    ages_pre = torch.where(w_slot > bank.eps_hit, torch.zeros_like(age), age + C)

    X = torch.cat([m_write, k_in], dim=-1)  # (B,C,G+d_k)
    d_both = torch.bmm(Wr.transpose(1, 2), X)  # (B,N,G+d_k)
    dM, dK = d_both[..., :G], d_both[..., G:]
    M_upd = (M_dec + bank.eta * dM).clamp(0.0, 1.0)
    K_upd = _rms_norm(K + bank.eta * dK)

    # novelty candidates
    if bank.write_topk > 1 or bank.write_threshold > 0.0:
        kk = min(bank.write_topk, C)
        top_vals, top_idx = torch.topk(surprise, kk, dim=1)
        keep = top_vals > bank.write_threshold
    else:
        top_idx = surprise.argmax(dim=1, keepdim=True)
        top_vals = surprise.gather(1, top_idx)
        keep = torch.ones_like(top_vals, dtype=torch.bool)

    n_cand = top_idx.shape[1]
    evict = torch.topk(ages_pre, n_cand, dim=1, largest=True).indices  # (B,n_cand)
    b_idx = torch.arange(B, device=k_in.device)[:, None]  # (B,1)

    k_cand = _rms_norm(k_in[b_idx, top_idx])  # (B,n_cand,d_k)
    m_cand = m_write[b_idx, top_idx]  # (B,n_cand,G)
    k_old = K_upd[b_idx, evict]
    m_old = M_upd[b_idx, evict]
    a_old = ages_pre[b_idx, evict]
    k_new = torch.where(keep.unsqueeze(-1), k_cand, k_old)
    m_new = torch.where(keep.unsqueeze(-1), m_cand, m_old)
    a_new = torch.where(keep, torch.zeros_like(a_old), a_old)

    keys = K_upd.clone()
    masks = M_upd.clone()
    ages = ages_pre.clone()
    keys[b_idx, evict] = k_new.to(keys.dtype)
    masks[b_idx, evict] = m_new.to(masks.dtype)
    ages[b_idx, evict] = a_new

    new_ts = timestamps
    if timestamps is not None:
        ts_old = timestamps[b_idx, evict]
        ts_new = torch.where(keep, torch.full_like(ts_old, t_now), ts_old)
        new_ts = timestamps.clone()
        new_ts[b_idx, evict] = ts_new.to(new_ts.dtype)
    return MemoryState(keys=keys, masks=masks, ages=ages, timestamps=new_ts)


def test_update_vectorized():
    torch.manual_seed(2)
    for cfg_name, kwargs in [
        ("m5_like(topk=3,thr=0.3,temporal)", dict(write_topk=3, write_threshold=0.3, temporal=True)),
        ("default(topk=1,thr=0)", dict(write_topk=1, write_threshold=0.0, temporal=True)),
    ]:
        B, C, N, d_k, G = 2, 6, 10, 8, 5
        bank = EpisodicMemoryBank(
            n_slots=N, d_k=d_k, g_blocks=G, top_r=3,
            gamma=0.9, eta=0.3, lambda_age=0.01,
            temporal=kwargs["temporal"], read_threshold=0.5,
            write_topk=kwargs["write_topk"], write_threshold=kwargs["write_threshold"],
        )
        st = bank.init_state(B, DEV)
        # non-trivial state
        st = MemoryState(
            keys=_rms_norm(torch.randn(B, N, d_k)),
            masks=torch.rand(B, N, G),
            ages=torch.rand(B, N) * 20.0,
            timestamps=torch.rand(B, N) * 10.0 - 2.0 if kwargs["temporal"] else None,
        )
        if kwargs["temporal"]:
            st.timestamps[:, :2] = -1e6
        bank.step_counter.fill_(4)
        q = _rms_norm(torch.randn(B, C, d_k))
        k_in = _rms_norm(torch.randn(B, C, d_k))
        m_write = torch.rand(B, C, G)
        logits = bank._read_raw(q, st)
        W = bank.top_r_weights(logits)
        surprise = bank.surprise(logits)

        # clone states / counters for reference and fast
        st_ref = MemoryState(
            keys=st.keys.clone(), masks=st.masks.clone(), ages=st.ages.clone(),
            timestamps=None if st.timestamps is None else st.timestamps.clone(),
        )
        bank_ref = EpisodicMemoryBank(
            n_slots=N, d_k=d_k, g_blocks=G, top_r=3, gamma=0.9, eta=0.3,
            lambda_age=0.01, temporal=kwargs["temporal"], read_threshold=0.5,
            write_topk=kwargs["write_topk"], write_threshold=kwargs["write_threshold"],
        )
        bank_ref.step_counter.fill_(4)
        out_ref = bank_ref.update_chunk(k_in, m_write, W, surprise, st_ref)

        st_fast = MemoryState(
            keys=st.keys.clone(), masks=st.masks.clone(), ages=st.ages.clone(),
            timestamps=None if st.timestamps is None else st.timestamps.clone(),
        )
        out_fast = _fast_update_chunk(bank, k_in, m_write, W, surprise, st_fast, t_now=4.0 + 1.0)
        check(f"memory update [{cfg_name}]: keys match", close(out_fast.keys, out_ref.keys, 1e-5, 1e-5))
        check(f"memory update [{cfg_name}]: masks match", close(out_fast.masks, out_ref.masks, 1e-5, 1e-5))
        check(f"memory update [{cfg_name}]: ages match", close(out_fast.ages, out_ref.ages, 0, 0))
        if kwargs["temporal"]:
            check(f"memory update [{cfg_name}]: timestamps match", close(out_fast.timestamps, out_ref.timestamps, 0, 0))

        # gradient isolation of detached update
        k_g = k_in.detach().clone().requires_grad_(True)
        m_g = m_write.detach().clone().requires_grad_(True)
        W_g = W.detach().clone().requires_grad_(True)
        sg = surprise.detach().clone().requires_grad_(True)
        out_g = _fast_update_chunk(bank, k_g, m_g, W_g, sg, st_fast, t_now=5.0)
        # As in the model: the carried state is detached, then a later read uses
        # it with a fresh differentiable query.  Gradients reach the query but
        # never the write inputs.
        keys_det = out_g.keys.detach()
        q2_raw = torch.randn(B, C, d_k, requires_grad=True)
        q2 = _rms_norm(q2_raw)
        loss = (torch.bmm(q2, keys_det.transpose(1, 2))).sum()
        loss.backward()
        check(
            f"memory update [{cfg_name}]: detach kills all write gradients",
            q2_raw.grad is not None
            and k_g.grad is None
            and m_g.grad is None
            and W_g.grad is None
            and sg.grad is None,
        )

    # no-candidate-above-threshold case: no novelty overwrite (keys/masks/ages only decay/hit)
    bank = EpisodicMemoryBank(
        n_slots=4, d_k=4, g_blocks=3, top_r=2,
        write_topk=3, write_threshold=0.9,
    )
    st = MemoryState(
        keys=_rms_norm(torch.randn(1, 4, 4)),
        masks=torch.rand(1, 4, 3),
        ages=torch.arange(4.0)[None],
    )
    k = _rms_norm(torch.randn(1, 2, 4))
    m = torch.rand(1, 2, 3)
    W = torch.full((1, 2, 4), 0.25)
    surp = torch.full((1, 2), 0.1)  # below 0.9
    out_ref = bank.update_chunk(k, m, W, surp, st)
    out_fast = _fast_update_chunk(bank, k, m, W, surp, st, t_now=1.0)
    check("memory update: all-below write threshold skips novelty", close(out_ref.masks, out_fast.masks, 1e-6, 1e-6) and close(out_ref.keys, out_fast.keys, 1e-5, 1e-5))


# --------------------------------------------------------------------------- #
# 5. Aux loss / cosine / full tiny model gradient audit
# --------------------------------------------------------------------------- #
def test_aux_and_model_grad():
    B, C, N, d_k = 2, 5, 9, 8
    Q = _rms_norm(torch.randn(B, C, d_k, requires_grad=True))
    keys = _rms_norm(torch.randn(B, N, d_k))
    masks = torch.rand(B, N, 4)
    W = torch.softmax(torch.randn(B, C, N), dim=-1)
    Km = torch.bmm(W, keys)

    a = F.normalize(Q, dim=-1, eps=1e-6)
    b = F.normalize(Km, dim=-1, eps=1e-6)
    cos_ref = (a * b).sum(-1)
    q_inv = torch.rsqrt(Q.pow(2).sum(-1))
    km_inv = torch.rsqrt(Km.pow(2).sum(-1))
    cos_fast = (Q * Km).sum(-1) * q_inv * km_inv
    check("aux: cosine via precomputed inverse norms exact", close(cos_ref, cos_fast, 1e-6, 1e-6))

    # dot product numerator via logits/sim without extra K_matched contraction
    sim = torch.bmm(Q, keys.transpose(1, 2)) / math.sqrt(d_k)
    dot_via_sim = (W * sim).sum(-1) * math.sqrt(d_k)
    dot_direct = (Q * Km).sum(-1)
    check("aux: Q.K_matched numerator from sim", close(dot_via_sim, dot_direct, 1e-5, 1e-5))

    # Tiny m5-style model gradient audit (CPU, no fused kernels)
    Cfg = EIGRNConfig(
        vocab_size=32, d_model=16, g_blocks=4, n_slots=8, d_k=4, top_r=2,
        n_layers=1, chunk_size=4, use_memory=True, use_fused_scan=False,
        use_fused_memory=False, temporal_memory=True, read_threshold=0.5,
        write_topk=3, write_threshold=0.3, coactivate=True,
    )
    torch.manual_seed(7)
    model = EIGRN(Cfg)
    ids = torch.randint(0, Cfg.vocab_size, (2, 8))
    tgt = torch.randint(0, Cfg.vocab_size, (2, 8))
    logits, aux = model.forward_train(ids, tgt)
    loss = logits.float().pow(2).mean() + aux["sparse"] + aux["key_align"]
    loss.backward()
    blk = model.blocks[0]
    grads = {
        "W_u": blk.W_u.weight.grad is not None,
        "W_a": blk.W_a.weight.grad is not None,
        "W_q": blk.W_q.weight.grad is not None,
        "W_k": blk.W_k.weight.grad is not None,
        "W_c": blk.W_c.weight.grad is not None,
        "W_beta": blk.W_beta.weight.grad is not None,
        "phi": blk.memory.phi[0].weight.grad is not None,
    }
    print("      tiny-model grad-present:", grads)
    check("model: W_u/W_a/W_q/W_c/W_beta/phi receive gradients", all(v for k, v in grads.items() if k != "W_k"))
    check(
        "model: W_k receives NO gradient under per-chunk detach",
        not grads["W_k"],
        "K_in is only consumed by update_chunk, whose output is detached",
    )
    # W_beta only enters via P_s sparse aux loss under coactivate
    model.zero_grad()
    logits2, _ = model.forward_train(ids, tgt)
    logits2.float().pow(2).mean().backward()
    check(
        "model: W_beta grad is None from CE alone (beta unused by coactivate routing)",
        blk.W_beta.weight.grad is None,
    )

    # aux sparse reduction simplification: accumulate per-chunk sums weighted by T
    P = torch.rand(2, 5, 4, requires_grad=True)  # B,T,G
    rho = 0.25
    ref = (P.mean() - rho) ** 2
    # chunked sum (chunks of 2 along T): sum over chunks / total numel
    total = P[:, 0:2].sum() + P[:, 2:4].sum() + P[:, 4:5].sum()
    new = (total / P.numel() - rho) ** 2
    check("aux: sparse layer mean via chunk sums exact", close(ref, new, 1e-7, 1e-7))
    g1 = torch.autograd.grad(ref, P, retain_graph=True)[0]
    g2 = torch.autograd.grad(new, P)[0]
    check("aux: sparse gradient via chunk sums exact", close(g1, g2, 1e-7, 1e-7))

    # rms_norm idempotence vs eps (why dropping second norm is an approximation)
    x = torch.randn(100, 8)
    y = _rms_norm(x)
    y2 = _rms_norm(y)
    max_rel = ((y2 - y).norm(dim=-1) / y.norm(dim=-1)).max().item()
    check("memory: _rms_norm almost idempotent (eps O(5e-7)), not exact", max_rel < 2e-6, f"max rel diff={max_rel:.2e}")


if __name__ == "__main__":
    test_recurrence()
    test_controller_and_conf()
    test_read()
    test_update_vectorized()
    test_aux_and_model_grad()
    print(f"\nALL {len(PASS)} CHECKS PASSED")
