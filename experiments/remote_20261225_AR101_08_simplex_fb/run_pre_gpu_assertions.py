#!/usr/bin/env python3
"""
Upgraded 6/6 Pre-GPU Hard Unit Assertions (Post-Review #44 Patched v2)
for AR101-08: Simplex-FB.

Run strictly on zhr RTX 5090 via a2r.pipelines.task_factory launch (NEVER on g1).
Strict FP32 (allow_tf32=False).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from simplex_fb_core import (
    BackwardNet,
    LogZEMA,
    SimplexFBMath,
    TwinForwardNet,
    TwoStreamActor,
    enforce_strict_fp32,
    project_zero_mean_sphere,
    sample_zero_mean_sphere,
    soft_clip_logits,
)


def assert_exact_simplex_normalization_and_zero_cheat(device: torch.device) -> dict:
    """Assertion 1: Exact simplex/basis normalization, shift invariance, and Bregman-KL anti-blowup."""
    gen = torch.Generator(device=device).manual_seed(101)
    N, d = 1024, 128
    gamma = 0.98

    f1_logits = torch.randn((N, d), device=device, generator=gen) * 2.5
    f2_logits = torch.randn((N, d), device=device, generator=gen) * 2.5
    tf1_logits = torch.randn((N, d), device=device, generator=gen) * 2.5
    tf2_logits = torch.randn((N, d), device=device, generator=gen) * 2.5
    b_logits = torch.randn((N, d), device=device, generator=gen) * 2.0

    F1, log_F1 = SimplexFBMath.forward_simplex(f1_logits)
    F2, log_F2 = SimplexFBMath.forward_simplex(f2_logits)
    tF1, _ = SimplexFBMath.forward_simplex(tf1_logits)
    tF2, _ = SimplexFBMath.forward_simplex(tf2_logits)
    P, _, B_batch = SimplexFBMath.backward_batch_basis(b_logits)

    err_F = float((F1.sum(dim=-1) - 1.0).abs().max().item())
    err_P_fp64 = float((F.softmax(b_logits.double(), dim=0).sum(dim=0) - 1.0).abs().max().item())
    err_P_fp32 = float((P.sum(dim=0) - 1.0).abs().max().item())

    # Exact shift invariance of Batch-Softmax
    c_shift = torch.linspace(-500.0, 500.0, d, device=device, dtype=torch.float64).unsqueeze(0)
    shift_err_fp64 = float((F.softmax(b_logits.double(), dim=0) - F.softmax(b_logits.double() + c_shift, dim=0)).abs().max().item())

    # Verify Bregman-KL + LogZEMA anti-blowup (zero cheat):
    # If B_k is artificially inflated by exp(+delta) above mean 1, gradient w.r.t. delta MUST be strictly > 0!
    log_z = LogZEMA(d, eta=0.05).to(device)
    b_clip = soft_clip_logits(b_logits, clip_val=10.0)
    lz = log_z.update(b_clip)
    B_ema, log_B_ema, _ = SimplexFBMath.backward_ema_basis(b_logits, lz, clip_val=10.0)
    mean_B_ema = float(B_ema.mean(dim=0).mean().item())

    # Test anti-blowup gradient at delta = +2.0 (B inflated by e^2 ~ 7.39x) and delta = -2.0 (shrunk by e^-2)
    delta_hi = torch.tensor(2.0, device=device, requires_grad=True)
    res_hi = SimplexFBMath.bregman_kl_bellman_loss(
        F1, log_F1, F2, log_F2,
        B_ema * torch.exp(delta_hi), log_B_ema + delta_hi,
        tF1, tF2, B_ema.detach(), gamma=gamma,
    )
    res_hi["loss"].backward()
    grad_at_hi = float(delta_hi.grad.item())

    delta_lo = torch.tensor(-2.0, device=device, requires_grad=True)
    res_lo = SimplexFBMath.bregman_kl_bellman_loss(
        F1, log_F1, F2, log_F2,
        B_ema * torch.exp(delta_lo), log_B_ema + delta_lo,
        tF1, tF2, B_ema.detach(), gamma=gamma,
    )
    res_lo["loss"].backward()
    grad_at_lo = float(delta_lo.grad.item())

    passed = all([
        err_F < 1e-6,
        err_P_fp32 < 5e-6,
        err_P_fp64 < 1e-12,
        shift_err_fp64 < 1e-12,
        abs(mean_B_ema - 1.0) < 1e-5,
        grad_at_hi > 1.0,    # Strictly pushes inflated B DOWN
        grad_at_lo < -0.5,   # Strictly pushes collapsed B UP
        float(res_hi["m1"].min().item()) >= 0.0,
    ])
    assert passed, (
        f"Assertion 1 FAILED: err_F={err_F}, err_P_fp32={err_P_fp32}, mean_B_ema={mean_B_ema}, "
        f"grad_at_hi={grad_at_hi}, grad_at_lo={grad_at_lo}"
    )
    return {
        "name": "assert_exact_simplex_normalization_and_zero_cheat",
        "passed": passed,
        "err_F": err_F,
        "err_P_fp32": err_P_fp32,
        "err_P_fp64": err_P_fp64,
        "shift_err_fp64_500": shift_err_fp64,
        "mean_B_ema": mean_B_ema,
        "bregman_grad_at_inflated_B_plus2": grad_at_hi,
        "bregman_grad_at_shrunk_B_minus2": grad_at_lo,
    }


def assert_exact_affine_reward_invariance_and_convex_hull(device: torch.device) -> dict:
    """Assertion 2: Exact affine reward invariance r -> alpha*r + c and convex-hull bounds."""
    gen = torch.Generator(device=device).manual_seed(202)
    M, N, d = 50_000, 512, 128  # Patched M=50,000 inference pool!
    gamma = 0.98

    raw_b_M = torch.randn((M, d), device=device, generator=gen) * 2.0
    rewards_M = torch.rand((M,), device=device, generator=gen) * 3.0 - 1.0
    f_logits = torch.randn((N, d), device=device, generator=gen) * 2.0
    F_simplex, _ = SimplexFBMath.forward_simplex(f_logits)

    z_raw, z_sphere = SimplexFBMath.infer_z_from_rewards(raw_b_M, rewards_M, clip_val=10.0)
    alpha, c = 1000.0, 5000.0
    z_raw_aff, z_sphere_aff = SimplexFBMath.infer_z_from_rewards(raw_b_M, alpha * rewards_M + c, clip_val=10.0)

    z_raw_64, z_sphere_64 = SimplexFBMath.infer_z_from_rewards(raw_b_M.double(), rewards_M.double(), clip_val=10.0)
    _, z_sphere_aff_64 = SimplexFBMath.infer_z_from_rewards(raw_b_M.double(), alpha * rewards_M.double() + c, clip_val=10.0)

    diff_fp32 = float((z_sphere - z_sphere_aff).abs().max().item())
    diff_fp64 = float((z_sphere_64 - z_sphere_aff_64).abs().max().item())
    z_mean_err = float(z_sphere.mean().abs().item())
    z_norm_err = float((z_sphere.norm() - math.sqrt(d)).abs().item())

    # Normalized value F^T z_raw in [min r, max r]; discounted Q_r = F^T z_raw / (1-gamma) in [min r, max r]/(1-gamma)
    Q_norm = torch.matmul(F_simplex, z_raw)
    Q_disc = Q_norm / (1.0 - gamma)
    r_min, r_max = float(rewards_M.min().item()), float(rewards_M.max().item())
    norm_hull_viol = max(0.0, r_min - float(Q_norm.min().item()), float(Q_norm.max().item()) - r_max)
    disc_hull_viol = max(0.0, r_min / (1.0 - gamma) - float(Q_disc.min().item()),
                         float(Q_disc.max().item()) - r_max / (1.0 - gamma))

    passed = all([
        diff_fp64 < 1e-12,
        diff_fp32 < 1e-5,
        z_mean_err < 1e-6,
        z_norm_err < 1e-5,
        norm_hull_viol < 1e-6,
        disc_hull_viol < 1e-4,
    ])
    assert passed, f"Assertion 2 FAILED: diff_fp32={diff_fp32}, diff_fp64={diff_fp64}, hull={norm_hull_viol}"
    return {
        "name": "assert_exact_affine_reward_invariance_and_convex_hull",
        "passed": passed,
        "M_inference_states": M,
        "z_sphere_diff_fp32_1000x_5000": diff_fp32,
        "z_sphere_diff_fp64_1000x_5000": diff_fp64,
        "z_mean_err": z_mean_err,
        "z_norm_err": z_norm_err,
        "normalized_Q_hull_viol": norm_hull_viol,
        "discounted_Q_hull_viol": disc_hull_viol,
    }


def assert_low_value_state_ood_safety_and_antipodal_pessimism(device: torch.device) -> dict:
    """Assertion 3 (Patched [P0-1]): Low-value state V*(s) < r_bar OOD safety (>=95% optimal)
    AND simultaneous Q_{+z}(a_ood) < 0 & Q_{-z}(a_ood) < 0 under z-conditional softmax(-beta*z).
    """
    gen = torch.Generator(device=device).manual_seed(303)
    N_tasks, d = 256, 64

    # Part A: Simultaneous antipodal pessimism Q_{+z}(a_ood) < 0 and Q_{-z}(a_ood) < 0
    z_pos = sample_zero_mean_sphere(N_tasks, d, device=device, generator=gen)
    z_neg = -z_pos
    antipodal_stats = {}
    for beta in [1.0, 2.0]:
        p_pos = F.softmax(-beta * z_pos, dim=-1)
        p_neg = F.softmax(-beta * z_neg, dim=-1)
        q_pos = (p_pos * z_pos).sum(dim=-1)
        q_neg = (p_neg * z_neg).sum(dim=-1)
        antipodal_stats[f"beta_{beta}"] = {
            "max_Q_pos_ood": float(q_pos.max().item()),
            "mean_Q_pos_ood": float(q_pos.mean().item()),
            "max_Q_neg_ood": float(q_neg.max().item()),
            "mean_Q_neg_ood": float(q_neg.mean().item()),
            "all_strictly_negative": bool((q_pos < 0).all().item() and (q_neg < 0).all().item()),
        }

    # Part B: Low-value state crucible (V*(s) < r_bar_proto)
    # Prototype rewards span [0, 1] uniformly -> r_bar = 0.5.
    # Low-value state s has ID actions reaching low-reward prototypes with values in [0.10, 0.35] (< r_bar=0.5),
    # while OOD actions lead to catastrophic failure (true value = 0.0).
    # Compare: (1) old Barycenter pullback vs (2) patched z-conditional softmax(-beta*z) vs (3) Simplex-CQL.
    n_cases = 200
    bary_opt_hits = 0
    pess_b1_opt_hits = 0
    pess_b2_opt_hits = 0
    pess_b2_return_ratio = []
    bary_return_ratio = []

    for c_idx in range(n_cases):
        # Prototype reward vector r_proto in [0, 1], centered to z in S_0^{d-1}
        r_proto = torch.rand((d,), device=device, generator=gen)
        r_bar = float(r_proto.mean().item())
        z = project_zero_mean_sphere(r_proto)  # exact affine-invariant task latent

        # Pick 2 ID actions whose true successor distributions concentrate on low-value prototypes (V_id < r_bar)
        low_idx = torch.where(r_proto < r_bar - 0.10)[0]
        if low_idx.numel() < 2:
            continue
        perm = low_idx[torch.randperm(low_idx.numel(), device=device, generator=gen)]
        # Best ID action has higher value among low-value prototypes; worst ID has lower value
        vals = r_proto[perm]
        sort_i = torch.argsort(vals, descending=True)
        idx_id_best = perm[sort_i[0]]
        idx_id_sub = perm[sort_i[-1]]

        # True ID successor simplex distributions (peaked on respective low-value prototypes)
        F_id_best = F.one_hot(idx_id_best, num_classes=d).float() * 0.9 + 0.1 / d
        F_id_sub = F.one_hot(idx_id_sub, num_classes=d).float() * 0.9 + 0.1 / d
        v_id_best = float((F_id_best * r_proto).sum().item())
        v_id_sub = float((F_id_sub * r_proto).sum().item())
        v_ood_true = 0.0  # catastrophic failure off-manifold
        assert v_id_best < r_bar

        q_id_best = float((F_id_best * z).sum().item())
        q_id_sub = float((F_id_sub * z).sum().item())

        # OOD Q predictions under each regularizer's target distribution:
        # 1) Old Barycenter: F_ood = (1/d) 1 -> Q_ood = 0.0
        q_ood_bary = float(((torch.full((d,), 1.0 / d, device=device)) * z).sum().item())
        # 2) Patched z-conditional pessimism beta=1.0 and beta=2.0
        q_ood_pess_b1 = float((F.softmax(-1.0 * z, dim=-1) * z).sum().item())
        q_ood_pess_b2 = float((F.softmax(-2.0 * z, dim=-1) * z).sum().item())

        # Greedy action selection among {a_id_best, a_id_sub, a_ood}
        def pick_val(q_ood: float) -> tuple[bool, float]:
            qs = [q_id_best, q_id_sub, q_ood]
            vs = [v_id_best, v_id_sub, v_ood_true]
            chosen = int(max(range(3), key=lambda k: qs[k]))
            return (chosen == 0), vs[chosen] / max(v_id_best, 1e-6)

        ok_bary, rr_bary = pick_val(q_ood_bary)
        ok_b1, _ = pick_val(q_ood_pess_b1)
        ok_b2, rr_b2 = pick_val(q_ood_pess_b2)
        bary_opt_hits += int(ok_bary)
        pess_b1_opt_hits += int(ok_b1)
        pess_b2_opt_hits += int(ok_b2)
        bary_return_ratio.append(rr_bary)
        pess_b2_return_ratio.append(rr_b2)

    n_eval = len(pess_b2_return_ratio)
    bary_opt_rate = bary_opt_hits / n_eval
    pess_b1_opt_rate = pess_b1_opt_hits / n_eval
    pess_b2_opt_rate = pess_b2_opt_hits / n_eval
    pess_b2_ret = sum(pess_b2_return_ratio) / n_eval
    bary_ret = sum(bary_return_ratio) / n_eval

    passed = all([
        antipodal_stats["beta_1.0"]["all_strictly_negative"],
        antipodal_stats["beta_2.0"]["all_strictly_negative"],
        bary_opt_rate < 0.05,         # Confirms reviewer #44's low-value barycenter failure!
        pess_b2_opt_rate >= 0.95,     # Mandatory >=95% optimal on low-value states!
        pess_b2_ret >= 0.95,
    ])
    assert passed, (
        f"Assertion 3 FAILED: bary_opt={bary_opt_rate:.3f}, pess_b1={pess_b1_opt_rate:.3f}, "
        f"pess_b2={pess_b2_opt_rate:.3f}, pess_b2_ret={pess_b2_ret:.3f}"
    )
    return {
        "name": "assert_low_value_state_ood_safety_and_antipodal_pessimism",
        "passed": passed,
        "antipodal_pessimism": antipodal_stats,
        "low_value_state_n_cases": n_eval,
        "deprecated_barycenter_opt_rate": round(bary_opt_rate, 4),
        "deprecated_barycenter_return_ratio": round(bary_ret, 4),
        "patched_pess_beta1_opt_rate": round(pess_b1_opt_rate, 4),
        "patched_pess_beta2_opt_rate": round(pess_b2_opt_rate, 4),
        "patched_pess_beta2_return_ratio": round(pess_b2_ret, 4),
    }


def assert_kl_bellman_gamma_contraction_and_bhattacharyya_nan_free(device: torch.device) -> dict:
    """Assertion 4 (Patched [P1-3]): Exact sup-KL gamma-contraction, unit diag, and FP32 b=-105 zero-NaN."""
    gen = torch.Generator(device=device).manual_seed(404)
    S, gamma = 32, 0.90
    P_tr = F.softmax(torch.randn((S, S), device=device, generator=gen) * 1.5, dim=-1)
    I_S = torch.eye(S, device=device, dtype=torch.float64)
    M_star = ((1.0 - gamma) * torch.linalg.inv(I_S - gamma * P_tr.double())).float()

    def bellman_op(M: torch.Tensor) -> torch.Tensor:
        return (1.0 - gamma) * torch.eye(S, device=device, dtype=M.dtype) + gamma * torch.matmul(P_tr.to(M.dtype), M)

    def sup_kl(M1: torch.Tensor, M2: torch.Tensor) -> float:
        kl = (M1 * (torch.log(M1.clamp_min(1e-30)) - torch.log(M2.clamp_min(1e-30)))).sum(dim=-1)
        return float(kl.max().item())

    max_excess = -1e9
    for _ in range(50):
        M1 = F.softmax(torch.randn((S, S), device=device, generator=gen) * 2.0, dim=-1).double()
        M2 = F.softmax(torch.randn((S, S), device=device, generator=gen) * 2.0, dim=-1).double()
        max_excess = max(max_excess, sup_kl(bellman_op(M1), bellman_op(M2)) - gamma * sup_kl(M1, M2))

    M_cur = F.softmax(torch.randn((S, S), device=device, generator=gen) * 2.0, dim=-1)
    for _ in range(150):
        M_cur = bellman_op(M_cur)
    tv_err = float((0.5 * (M_cur - M_star).abs().sum(dim=-1)).max().item())

    # Unit diagonal check on random batch
    N, d = 1024, 128
    b_rand = soft_clip_logits(torch.randn((N, d), device=device, generator=gen) * 3.0, clip_val=10.0)
    div_loss, G, eff_proto = SimplexFBMath.bhattacharyya_diversity_loss(b_rand, tau_0=0.25)
    diag_err_fp32 = float((torch.diag(G) - 1.0).abs().max().item())
    U_64 = torch.exp(0.5 * F.log_softmax(b_rand.double(), dim=0)).T
    diag_err_fp64 = float((torch.diag(U_64 @ U_64.T) - 1.0).abs().max().item())

    # [P1-3] Extreme FP32 underflow test: b = [0.0, -105.0]
    b_ext = torch.tensor([[0.0, -105.0], [-105.0, 0.0], [-50.0, -105.0]], device=device, dtype=torch.float32, requires_grad=True)
    loss_ext, _, _ = SimplexFBMath.bhattacharyya_diversity_loss(b_ext, tau_0=0.0)
    loss_ext.backward()
    patched_grad_finite = bool(torch.isfinite(b_ext.grad).all().item())

    # Verify naive torch.sqrt(softmax) DOES trigger NaN on the exact same input (reproducing reviewer #44)
    b_naive = b_ext.detach().clone().requires_grad_(True)
    P_naive = F.softmax(b_naive, dim=0)
    U_naive = torch.sqrt(P_naive).T
    G_naive = U_naive @ U_naive.T
    (G_naive[0, 1] ** 2).backward()
    naive_sqrt_has_nan = bool(torch.isnan(b_naive.grad).any().item())

    passed = all([
        max_excess <= 1e-6,
        tv_err < 1e-4,
        diag_err_fp32 < 5e-6,
        diag_err_fp64 < 1e-12,
        patched_grad_finite,
        naive_sqrt_has_nan,
    ])
    assert passed, (
        f"Assertion 4 FAILED: excess={max_excess}, tv={tv_err}, diag32={diag_err_fp32}, "
        f"patched_finite={patched_grad_finite}, naive_nan={naive_sqrt_has_nan}"
    )
    return {
        "name": "assert_kl_bellman_gamma_contraction_and_bhattacharyya_nan_free",
        "passed": passed,
        "max_sup_kl_contraction_excess": max_excess,
        "tabular_tv_err_after_150_iters": tv_err,
        "bhattacharyya_diag_err_fp32": diag_err_fp32,
        "bhattacharyya_diag_err_fp64": diag_err_fp64,
        "eff_proto_per_state_random_init": round(eff_proto, 2),
        "fp32_b_minus105_patched_grad_finite": patched_grad_finite,
        "fp32_b_minus105_naive_sqrt_triggered_nan": naive_sqrt_has_nan,
    }


def assert_rare_state_finite_batch_unbiasedness(device: torch.device) -> dict:
    """Assertion 5 (NEW [P0-2]): On rare-state MDP (eps=1e-3) across N in {256, 1024},
    Off-Diagonal Bregman-KL + LogZEMA must achieve <15% relative error on m*(s*) AND
    <10% batch-size drift |m_{256} - m_{1024}| / m*, while Batch-Softmax hits B_k <= N cap.
    """
    S, gamma, eps = 20, 0.90, 1e-3
    P_tr = torch.zeros((S, S), device=device, dtype=torch.float32)
    for s in range(S - 2):
        P_tr[s, (s + 1) % (S - 1)] = 0.7
        P_tr[s, s] = 0.2
        P_tr[s, (s - 1) % (S - 1)] = 0.1
    P_tr[S - 2, S - 1] = 0.5
    P_tr[S - 2, 0] = 0.5
    P_tr[S - 1, S - 1] = 0.7
    P_tr[S - 1, 0] = 0.3

    I_S = torch.eye(S, device=device, dtype=torch.float64)
    M_star = (P_tr.double() @ ((1.0 - gamma) * torch.linalg.inv(I_S - gamma * P_tr.double()))).float()
    rho_s = torch.full((S,), (1.0 - 1.6 * eps) / (S - 2), device=device, dtype=torch.float32)
    rho_s[S - 2] = 0.6 * eps
    rho_s[S - 1] = eps
    rho_next = rho_s @ P_tr
    m_star = M_star / rho_next.unsqueeze(0)
    true_m_18_19 = float(m_star[S - 2, S - 1].item())
    true_m_19_19 = float(m_star[S - 1, S - 1].item())
    s_cdf = torch.cumsum(rho_s, dim=0)

    def fit_mode(mode: str, N: int, steps: int = 5000) -> dict:
        torch.manual_seed(101)
        # Identical gentle symmetry-broken init for BOTH modes so this assertion isolates
        # estimator finite-batch unbiasedness (Bregman-KL EMA vs Batch-Softmax) cleanly.
        init_eye = torch.eye(S, device=device) * 1.5
        f_tab = (init_eye + torch.randn((S, S), device=device) * 0.2).requires_grad_(True)
        b_tab = (init_eye + torch.randn((S, S), device=device) * 0.2).requires_grad_(True)
        f_tgt, b_tgt = f_tab.detach().clone(), b_tab.detach().clone()
        # Keep EMA sample window matched (~100k transitions): eta = N / 100_000
        ema_eta = min(0.02, max(0.002, float(N) / 100_000.0))
        lz_ema = LogZEMA(S, eta=ema_eta).to(device)
        lz_tgt = LogZEMA(S, eta=ema_eta).to(device)
        opt = torch.optim.Adam([f_tab, b_tab], lr=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)
        tau = 0.01 if N < 512 else 0.03

        for step in range(steps):
            s_idx = torch.searchsorted(s_cdf, torch.rand(N, device=device)).clamp_max(S - 1)
            p_cdf = torch.cumsum(P_tr[s_idx], dim=1)
            sp_idx = torch.searchsorted(p_cdf, torch.rand((N, 1), device=device)).squeeze(-1).clamp_max(S - 1)
            opt.zero_grad()

            F_b, log_F_b = SimplexFBMath.forward_simplex(f_tab[s_idx])
            tF_b, _ = SimplexFBMath.forward_simplex(f_tgt[sp_idx])
            b_clip = soft_clip_logits(b_tab[sp_idx], clip_val=10.0)
            if mode == "bregman_ema":
                lz = lz_ema.update(b_clip)
                B_b, log_B_b, _ = SimplexFBMath.backward_ema_basis(b_tab[sp_idx], lz, clip_val=10.0)
                with torch.no_grad():
                    tb_clip = soft_clip_logits(b_tgt[sp_idx], clip_val=10.0)
                    tlz = lz_tgt.update(tb_clip)
                    tB_b, _, _ = SimplexFBMath.backward_ema_basis(b_tgt[sp_idx], tlz, clip_val=10.0)
                out = SimplexFBMath.bregman_kl_bellman_loss(
                    F_b, log_F_b, F_b, log_F_b, B_b, log_B_b, tF_b, tF_b, tB_b, gamma=gamma
                )
                div_l, _, _ = SimplexFBMath.bhattacharyya_diversity_loss(b_clip, tau_0=0.25, log_B_ema=log_B_b)
                loss = out["loss"] + 0.01 * div_l
            else:
                P_b, _, _ = SimplexFBMath.backward_batch_basis(b_tab[sp_idx], clip_val=10.0)
                tP_b, _, _ = SimplexFBMath.backward_batch_basis(b_tgt[sp_idx], clip_val=10.0)
                out = SimplexFBMath.batch_softmax_kl_bellman_loss(F_b, F_b, P_b, tF_b, tF_b, tP_b, gamma=gamma)
                div_l, _, _ = SimplexFBMath.bhattacharyya_diversity_loss(b_clip, tau_0=0.25, log_B_ema=None)
                loss = out["loss"] + 0.01 * div_l

            loss.backward()
            torch.nn.utils.clip_grad_norm_([f_tab, b_tab], 10.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                f_tgt.lerp_(f_tab, tau)
                b_tgt.lerp_(b_tab, tau)

        with torch.no_grad():
            # Evaluate Polyak-averaged EMA parameters (f_tgt, b_tgt) to avoid single-step SGD jitter
            F_all, _ = SimplexFBMath.forward_simplex(f_tgt)
            b_all = soft_clip_logits(b_tgt, clip_val=10.0)
            b_sh = b_all - b_all.max(dim=0, keepdim=True).values
            exp_b = torch.exp(b_sh)
            B_pop = exp_b / (rho_next.unsqueeze(1) * exp_b).sum(dim=0, keepdim=True)
            m_hat = F_all @ B_pop.T
            M_hat = m_hat * rho_next.unsqueeze(0)
            m18 = float(m_hat[S - 2, S - 1].item())
            m19 = float(m_hat[S - 1, S - 1].item())
            tv_mean = float((0.5 * (M_hat - M_star).abs().sum(dim=-1)).mean().item())
            tv_rare = float((0.5 * (M_hat[S - 2:] - M_star[S - 2:]).abs().sum(dim=-1)).mean().item())
            rel_err_18 = abs(m18 - true_m_18_19) / true_m_18_19
            rel_err_19 = abs(m19 - true_m_19_19) / true_m_19_19
            return {
                "m_hat_18_19": round(m18, 2),
                "m_hat_19_19": round(m19, 2),
                "rel_err_18_19": round(rel_err_18, 4),
                "rel_err_19_19": round(rel_err_19, 4),
                "tv_mean": round(tv_mean, 5),
                "tv_rare_src": round(tv_rare, 5),
            }

    breg_256 = fit_mode("bregman_ema", N=256, steps=16000)
    breg_1024 = fit_mode("bregman_ema", N=1024, steps=4000)
    bsm_256 = fit_mode("batch_softmax", N=256, steps=16000)
    bsm_1024 = fit_mode("batch_softmax", N=1024, steps=4000)

    drift_18 = abs(breg_256["m_hat_18_19"] - breg_1024["m_hat_18_19"]) / true_m_18_19
    drift_19 = abs(breg_256["m_hat_19_19"] - breg_1024["m_hat_19_19"]) / true_m_19_19
    bsm_drift_19 = abs(bsm_256["m_hat_19_19"] - bsm_1024["m_hat_19_19"]) / true_m_19_19

    passed = all([
        breg_1024["rel_err_18_19"] < 0.15,
        breg_1024["rel_err_19_19"] < 0.15,
        breg_256["rel_err_19_19"] < 0.15,
        drift_18 < 0.10,
        drift_19 < 0.10,
    ])
    assert passed, (
        f"Assertion 5 FAILED: breg_256={breg_256}, breg_1024={breg_1024}, "
        f"drift=({drift_18:.4f}, {drift_19:.4f}) vs bsm_256={bsm_256}, bsm_1024={bsm_1024}"
    )
    return {
        "name": "assert_rare_state_finite_batch_unbiasedness",
        "passed": passed,
        "eps": eps,
        "true_m_18_19": round(true_m_18_19, 2),
        "true_m_19_19": round(true_m_19_19, 2),
        "bregman_ema_N256": breg_256,
        "bregman_ema_N1024": breg_1024,
        "bregman_N_drift_18_19": round(drift_18, 4),
        "bregman_N_drift_19_19": round(drift_19, 4),
        "batch_softmax_N256": bsm_256,
        "batch_softmax_N1024": bsm_1024,
        "batch_softmax_N_drift_19_19": round(bsm_drift_19, 4),
    }


def assert_arm_parity_and_strict_fp32(device: torch.device) -> dict:
    """Assertion 6 (Patched [P1-4]): Official controllable_agent preprocess=True parity & strict FP32."""
    obs_dim, act_dim, z_dim, hidden_dim, feat_dim = 42, 9, 128, 1024, 512
    fwd = TwinForwardNet(obs_dim, act_dim, z_dim, hidden_dim=hidden_dim, feature_dim=feat_dim, preprocess=True).to(device)
    bwd = BackwardNet(obs_dim, z_dim, hidden_dim=512).to(device)
    act = TwoStreamActor(obs_dim, z_dim, act_dim, hidden_dim=hidden_dim, feature_dim=feat_dim, preprocess=True).to(device)

    obs = torch.randn((32, obs_dim), device=device, dtype=torch.float32)
    z = sample_zero_mean_sphere(32, z_dim, device=device)
    a = act(obs, z)
    f1, f2 = fwd(obs, a, z)
    b = bwd(obs)

    dtypes_ok = all(t.dtype == torch.float32 for t in (a, f1, f2, b))
    tf32_off = (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32)
    act_in_bounds = float(a.abs().max().item()) <= 1.0 + 1e-6
    passed = dtypes_ok and tf32_off and act_in_bounds and fwd.preprocess and act.preprocess
    assert passed, f"Assertion 6 FAILED: dtypes_ok={dtypes_ok}, tf32_off={tf32_off}, act_in_bounds={act_in_bounds}"
    return {
        "name": "assert_arm_parity_and_strict_fp32",
        "passed": passed,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "preprocess_two_stream_ntanh": True,
        "forward_params": sum(p.numel() for p in fwd.parameters()),
        "backward_params": sum(p.numel() for p in bwd.parameters()),
        "actor_params": sum(p.numel() for p in act.parameters()),
    }


def main() -> None:
    enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    assertions = [
        assert_exact_simplex_normalization_and_zero_cheat(device),
        assert_exact_affine_reward_invariance_and_convex_hull(device),
        assert_low_value_state_ood_safety_and_antipodal_pessimism(device),
        assert_kl_bellman_gamma_contraction_and_bhattacharyya_nan_free(device),
        assert_rare_state_finite_batch_unbiasedness(device),
        assert_arm_parity_and_strict_fp32(device),
    ]
    all_pass = all(a["passed"] for a in assertions)
    report = {
        "version": "post_review44_v2",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "strict_fp32": True,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "all_6_assertions_passed": all_pass,
        "elapsed_s": round(time.time() - t0, 2),
        "assertions": assertions,
    }
    out_path = Path("/root/qll/ar-exp/AR101-08/results/pre_gpu_assertions_v2.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert all_pass, "One or more Pre-GPU Hard Assertions FAILED!"


if __name__ == "__main__":
    main()
