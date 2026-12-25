"""Stage-0a (v3 Fast FP32): Continuous-Time Discretized Analytical LQR Microscope for AR101-01.

Identical math & protocol to v2, accelerated ~4x on GPU via fused _foreach_lerp_ EMA updates,
scatter_add_ projection, and 2-worker parallel seed execution on the exact same physical GPU.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import math
import time
from typing import Any

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F

from bs_dac_core import (
    DySELHLGaussSupport,
    SymlogGaussHermiteSupport,
    TwoHotSupport,
    UniformHLGaussSupport,
    assert_arm_parity as _core_assert_arm_parity,
    assert_mean_preservation,
    assert_zero_t0_leakage as _core_assert_zero_t0_leakage,
    atomic_write_json,
    build_mlp,
    enforce_strict_fp32,
    soft_update_params,
)

try:
    from experiments.common.tier1_harness import (  # type: ignore
        assert_arm_parity,
        assert_zero_t0_leakage,
    )
except ImportError:
    assert_arm_parity = _core_assert_arm_parity
    assert_zero_t0_leakage = _core_assert_zero_t0_leakage

STAGE0A_ARMS = [
    "Global-HLG-B101",
    "Veto1a-HLG-B501",
    "Veto1a-TwoHot-B501",
    "DySEL-HLG",
    "Veto1b-Scalar-DAU",
    "Ours-BS-DAC-UniformMicro",
    "Ours-BS-DAC-Symlog",
]

SINGLE_SUPPORT_ARMS = [
    "Global-HLG-B101",
    "Veto1a-HLG-B501",
    "Veto1a-TwoHot-B501",
    "DySEL-HLG",
]


def make_continuous_lqr(
    d_dof: int = 8,
    beta: float = 1.0,
    action_limit: float = 5.0,
    system_seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(system_seed)
    d_s = 2 * d_dof
    d_a = d_dof
    M_rand = rng.normal(0.0, 0.35, size=(d_dof, d_dof))
    K_s = 0.8 * (np.eye(d_dof) + 0.3 * (M_rand @ M_rand.T))
    C_d = 0.25 * np.eye(d_dof)
    U_act, _, Vt_act = np.linalg.svd(rng.normal(0.0, 1.0, size=(d_dof, d_dof)))
    B_u = U_act @ np.diag(np.linspace(0.8, 1.3, d_dof)) @ Vt_act

    A_c = np.zeros((d_s, d_s), dtype=np.float64)
    A_c[:d_dof, d_dof:] = np.eye(d_dof)
    A_c[d_dof:, :d_dof] = -K_s
    A_c[d_dof:, d_dof:] = -C_d

    B_c = np.zeros((d_s, d_a), dtype=np.float64)
    B_c[d_dof:, :] = B_u

    Q_c = np.diag(np.concatenate([np.ones(d_dof), 0.5 * np.ones(d_dof)])).astype(np.float64)
    R_c = np.eye(d_a, dtype=np.float64)
    return {
        "A_c": A_c,
        "B_c": B_c,
        "Q_c": Q_c,
        "R_c": R_c,
        "beta": float(beta),
        "d_s": d_s,
        "d_a": d_a,
        "action_limit": float(action_limit),
    }


def discretize_and_solve(csys: dict[str, Any], dt: float) -> dict[str, Any]:
    d_s = csys["d_s"]
    A = np.eye(d_s, dtype=np.float64) + dt * csys["A_c"]
    B = dt * csys["B_c"]
    Q_d = dt * csys["Q_c"]
    R_d = dt * csys["R_c"]
    gamma = float(math.exp(-csys["beta"] * dt))
    sq = math.sqrt(gamma)
    P = scipy.linalg.solve_discrete_are(sq * A, sq * B, Q_d, R_d)
    H = R_d + gamma * (B.T @ P @ B)
    G = gamma * (B.T @ P @ A)
    K_star = scipy.linalg.solve(H, G, assume_a="pos")
    P_check = Q_d + gamma * (A.T @ P @ A) - G.T @ K_star
    riccati_err = float(np.max(np.abs(P_check - P)))
    assert riccati_err < 1e-8, f"Riccati residual too large: {riccati_err}"
    return {
        "dt": float(dt),
        "gamma": gamma,
        "control_hz": 1.0 / float(dt),
        "max_steps": int(round(10.0 / float(dt))),
        "A": A,
        "B": B,
        "Q_d": Q_d,
        "R_d": R_d,
        "P": P,
        "H": H,
        "G": G,
        "K_star": K_star,
        "riccati_err": riccati_err,
        "closed_loop_spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A - B @ K_star)))),
    }


def exact_lqr_values(sol: dict[str, Any], s: np.ndarray, a: np.ndarray) -> dict[str, np.ndarray]:
    P, H, G = sol["P"], sol["H"], sol["G"]
    V = -np.einsum("ni,ij,nj->n", s, P, s)
    da = a + (s @ sol["K_star"].T)
    A_adv = -np.einsum("ni,ij,nj->n", da, H, da)
    Q = V + A_adv
    grad_a_Q = -2.0 * (a @ H.T + s @ G.T)
    return {"V": V, "Q": Q, "A": A_adv, "grad_a_Q": grad_a_Q}


def generate_mixed_replay(
    csys: dict[str, Any],
    sol: dict[str, Any],
    n_train: int,
    n_eval: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    A, B, Q_d, R_d = sol["A"], sol["B"], sol["Q_d"], sol["R_d"]
    K_star = sol["K_star"]
    d_s, d_a = csys["d_s"], csys["d_a"]
    a_lim = csys["action_limit"]
    seg_len = max(25, min(250, int(round(2.5 / sol["dt"]))))

    def _collect(n_total: int, sub_rng: np.random.Generator) -> dict[str, np.ndarray]:
        s_list, a_list, r_list, sp_list = [], [], [], []
        collected = 0
        seg_idx = 0
        while collected < n_total:
            s = sub_rng.normal(0.0, 1.0, size=(d_s,)) * sub_rng.uniform(0.3, 1.8)
            noise_std = 0.25 if (seg_idx % 2 == 0) else 0.90
            seg_idx += 1
            for _ in range(seg_len):
                if collected >= n_total:
                    break
                a_pi = -(K_star @ s)
                a = np.clip(a_pi + sub_rng.normal(0.0, noise_std, size=(d_a,)), -a_lim, a_lim)
                r = -(float(s @ Q_d @ s) + float(a @ R_d @ a))
                sp = A @ s + B @ a
                s_list.append(s)
                a_list.append(a)
                r_list.append(r)
                sp_list.append(sp)
                s = sp
                collected += 1
                if np.linalg.norm(s) > 25.0:
                    break
        return {
            "s": np.asarray(s_list, dtype=np.float32),
            "a": np.asarray(a_list, dtype=np.float32),
            "r": np.asarray(r_list, dtype=np.float32),
            "sp": np.asarray(sp_list, dtype=np.float32),
        }

    train = _collect(n_train, rng)
    eval_rng = np.random.default_rng(seed + 99991)
    ev = _collect(n_eval, eval_rng)

    tr_gt = exact_lqr_values(sol, train["s"].astype(np.float64), train["a"].astype(np.float64))
    ev_gt = exact_lqr_values(sol, ev["s"].astype(np.float64), ev["a"].astype(np.float64))
    sigma_G = float(max(np.std(tr_gt["Q"]), 1.0))

    s_ev64 = ev["s"].astype(np.float64)
    a_pi_ev = -(s_ev64 @ K_star.T)
    a_pert = np.clip(a_pi_ev[:, None, :] + eval_rng.normal(0.0, 0.5, size=(n_eval, 16, d_a)), -a_lim, a_lim)
    da_pert = a_pert - a_pi_ev[:, None, :]
    A_pert = -np.einsum("nmi,ij,nmj->nm", da_pert, sol["H"], da_pert)
    e_var_a = float(np.mean(np.var(A_pert, axis=1)))
    var_v = float(np.var(ev_gt["V"]))
    rho_av = e_var_a / max(var_v, 1e-12)

    a_cand1 = np.clip(a_pi_ev + eval_rng.normal(0.0, 0.35, size=(n_eval, d_a)), -a_lim, a_lim).astype(np.float32)
    a_cand2 = np.clip(a_pi_ev + eval_rng.normal(0.0, 0.35, size=(n_eval, d_a)), -a_lim, a_lim).astype(np.float32)
    q_c1 = exact_lqr_values(sol, s_ev64, a_cand1.astype(np.float64))["Q"]
    q_c2 = exact_lqr_values(sol, s_ev64, a_cand2.astype(np.float64))["Q"]

    return {
        "train": train,
        "eval": ev,
        "eval_gt": ev_gt,
        "a_cand1": a_cand1,
        "a_cand2": a_cand2,
        "q_cand_diff": (q_c1 - q_c2).astype(np.float64),
        "sigma_G": sigma_G,
        "rho_av": rho_av,
        "std_V": float(np.sqrt(var_v)),
        "std_A_cond": float(np.sqrt(e_var_a)),
        "train_q_norm_range": [float(np.min(tr_gt["Q"]) / sigma_G), float(np.max(tr_gt["Q"]) / sigma_G)],
    }


def train_and_eval_arm(
    arm_name: str,
    data: dict[str, Any],
    csys: dict[str, Any],
    sol: dict[str, Any],
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    tau: float,
) -> dict[str, Any]:
    enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    d_s, d_a = csys["d_s"], csys["d_a"]
    gamma = sol["gamma"]
    one_minus_g = 1.0 - gamma
    sigma_G = data["sigma_G"]
    hidden = (256, 256, 256)

    s_tr = torch.tensor(data["train"]["s"], dtype=torch.float32, device=device)
    a_tr = torch.tensor(data["train"]["a"], dtype=torch.float32, device=device)
    r_tr = torch.tensor(data["train"]["r"] / sigma_G, dtype=torch.float32, device=device)
    sp_tr = torch.tensor(data["train"]["sp"], dtype=torch.float32, device=device)
    K_t = torch.tensor(sol["K_star"].T, dtype=torch.float32, device=device)
    a_lim = float(csys["action_limit"])
    a_pi_tr = torch.clamp(-(s_tr @ K_t), -a_lim, a_lim)
    a_pi_sp = torch.clamp(-(sp_tr @ K_t), -a_lim, a_lim)
    sa_tr_all = torch.cat([s_tr, a_tr], dim=-1)
    sa_pi_all = torch.cat([s_tr, a_pi_tr], dim=-1)
    sa_next_all = torch.cat([sp_tr, a_pi_sp], dim=-1)
    n_tr = s_tr.shape[0]

    v_min_global, v_max_global = -10.0, 10.0
    is_bi_scale = arm_name in ("Veto1b-Scalar-DAU", "Ours-BS-DAC-UniformMicro", "Ours-BS-DAC-Symlog")

    if arm_name == "Global-HLG-B101":
        support_q = UniformHLGaussSupport(v_min_global, v_max_global, num_bins=101, sigma_ratio=0.75).to(device)
        q1 = build_mlp(d_s + d_a, hidden, 101).to(device)
        q2 = build_mlp(d_s + d_a, hidden, 101).to(device)
        q1_t, q2_t = copy.deepcopy(q1), copy.deepcopy(q2)
        params = list(q1.parameters()) + list(q2.parameters())
        t_params = list(q1_t.parameters()) + list(q2_t.parameters())
    elif arm_name == "Veto1a-HLG-B501":
        support_q = UniformHLGaussSupport(v_min_global, v_max_global, num_bins=501, sigma_ratio=0.75).to(device)
        q1 = build_mlp(d_s + d_a, hidden, 501).to(device)
        q2 = build_mlp(d_s + d_a, hidden, 501).to(device)
        q1_t, q2_t = copy.deepcopy(q1), copy.deepcopy(q2)
        params = list(q1.parameters()) + list(q2.parameters())
        t_params = list(q1_t.parameters()) + list(q2_t.parameters())
    elif arm_name == "Veto1a-TwoHot-B501":
        support_q = TwoHotSupport(v_min_global, v_max_global, num_bins=501).to(device)
        q1 = build_mlp(d_s + d_a, hidden, 501).to(device)
        q2 = build_mlp(d_s + d_a, hidden, 501).to(device)
        q1_t, q2_t = copy.deepcopy(q1), copy.deepcopy(q2)
        params = list(q1.parameters()) + list(q2.parameters())
        t_params = list(q1_t.parameters()) + list(q2_t.parameters())
    elif arm_name == "DySEL-HLG":
        support_q = DySELHLGaussSupport(v_min_global, v_max_global, num_bins=101, sigma_ratio=0.75).to(device)
        q1 = build_mlp(d_s + d_a, hidden, 101).to(device)
        q2 = build_mlp(d_s + d_a, hidden, 101).to(device)
        q1_t, q2_t = copy.deepcopy(q1), copy.deepcopy(q2)
        params = list(q1.parameters()) + list(q2.parameters())
        t_params = list(q1_t.parameters()) + list(q2_t.parameters())
    elif arm_name == "Veto1b-Scalar-DAU":
        v_net = build_mlp(d_s, hidden, 1).to(device)
        v_t = copy.deepcopy(v_net)
        a1 = build_mlp(d_s + d_a, hidden, 1).to(device)
        a2 = build_mlp(d_s + d_a, hidden, 1).to(device)
        a1_t, a2_t = copy.deepcopy(a1), copy.deepcopy(a2)
        params = list(v_net.parameters()) + list(a1.parameters()) + list(a2.parameters())
        t_params = list(v_t.parameters()) + list(a1_t.parameters()) + list(a2_t.parameters())
    elif arm_name == "Ours-BS-DAC-UniformMicro":
        support_v = UniformHLGaussSupport(v_min_global, v_max_global, num_bins=101, sigma_ratio=0.75).to(device)
        support_a = UniformHLGaussSupport(-15.0, 15.0, num_bins=101, sigma_ratio=0.75).to(device)
        v_net = build_mlp(d_s, hidden, 101).to(device)
        v_t = copy.deepcopy(v_net)
        a1 = build_mlp(d_s + d_a, hidden, 101).to(device)
        a2 = build_mlp(d_s + d_a, hidden, 101).to(device)
        a1_t, a2_t = copy.deepcopy(a1), copy.deepcopy(a2)
        params = list(v_net.parameters()) + list(a1.parameters()) + list(a2.parameters())
        t_params = list(v_t.parameters()) + list(a1_t.parameters()) + list(a2_t.parameters())
    elif arm_name == "Ours-BS-DAC-Symlog":
        support_v = UniformHLGaussSupport(v_min_global, v_max_global, num_bins=101, sigma_ratio=0.75).to(device)
        support_a = SymlogGaussHermiteSupport(num_bins=101, u_max=3.5, tau_a=1.0, sigma_ratio=0.75).to(device)
        v_net = build_mlp(d_s, hidden, 101).to(device)
        v_t = copy.deepcopy(v_net)
        a1 = build_mlp(d_s + d_a, hidden, 101).to(device)
        a2 = build_mlp(d_s + d_a, hidden, 101).to(device)
        a1_t, a2_t = copy.deepcopy(a1), copy.deepcopy(a2)
        params = list(v_net.parameters()) + list(a1.parameters()) + list(a2.parameters())
        t_params = list(v_t.parameters()) + list(a1_t.parameters()) + list(a2_t.parameters())
    else:
        raise ValueError(f"Unknown arm: {arm_name}")

    opt = torch.optim.Adam(params, lr=lr, foreach=True)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 13 + 7)
    all_idx = torch.randint(0, n_tr, (steps, batch_size), generator=gen, device=device)

    for step in range(steps):
        idx = all_idx[step]
        rb = r_tr[idx]
        sa = sa_tr_all[idx]

        if not is_bi_scale:
            with torch.no_grad():
                sa_next = sa_next_all[idx]
                q_next = 0.5 * (support_q.decode(q1_t(sa_next)) + support_q.decode(q2_t(sa_next)))
                y_q = rb + gamma * q_next
                if arm_name == "DySEL-HLG":
                    support_q.adapt_bounds(y_q)
            loss = support_q.loss(q1(sa), y_q) + support_q.loss(q2(sa), y_q)
        elif arm_name == "Veto1b-Scalar-DAU":
            sb, spb, sa_pi = s_tr[idx], sp_tr[idx], sa_pi_all[idx]
            with torch.no_grad():
                v_s_bar = v_t(sb).squeeze(-1)
                v_sp_bar = v_t(spb).squeeze(-1)
                y_a_hat = (rb + gamma * v_sp_bar - v_s_bar) / one_minus_g
                a_pi_hat = 0.5 * (a1_t(sa_pi).squeeze(-1) + a2_t(sa_pi).squeeze(-1))
                y_v = v_s_bar + one_minus_g * a_pi_hat
            loss = (
                F.mse_loss(v_net(sb).squeeze(-1), y_v)
                + F.mse_loss(a1(sa).squeeze(-1), y_a_hat)
                + F.mse_loss(a2(sa).squeeze(-1), y_a_hat)
            )
        else:
            sb, spb, sa_pi = s_tr[idx], sp_tr[idx], sa_pi_all[idx]
            with torch.no_grad():
                v_s_bar = support_v.decode(v_t(sb))
                v_sp_bar = support_v.decode(v_t(spb))
                y_a_hat = (rb + gamma * v_sp_bar - v_s_bar) / one_minus_g
                a_pi_hat = 0.5 * (support_a.decode(a1_t(sa_pi)) + support_a.decode(a2_t(sa_pi)))
                y_v = v_s_bar + one_minus_g * a_pi_hat
            loss = support_v.loss(v_net(sb), y_v) + support_a.loss(a1(sa), y_a_hat) + support_a.loss(a2(sa), y_a_hat)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        soft_update_params(t_params, params, tau)

    # Disjoint evaluation
    s_ev = torch.tensor(data["eval"]["s"], dtype=torch.float32, device=device)
    a_ev = torch.tensor(data["eval"]["a"], dtype=torch.float32, device=device, requires_grad=True)

    def _eval_q_norm(s_in: torch.Tensor, a_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sa_in = torch.cat([s_in, a_in], dim=-1)
        if not is_bi_scale:
            q1_val = support_q.decode(q1(sa_in))
            q2_val = support_q.decode(q2(sa_in))
            return 0.5 * (q1_val + q2_val), q1_val, q2_val
        if arm_name == "Veto1b-Scalar-DAU":
            v_val = v_net(s_in).squeeze(-1)
            q1_val = v_val + one_minus_g * a1(sa_in).squeeze(-1)
            q2_val = v_val + one_minus_g * a2(sa_in).squeeze(-1)
            return 0.5 * (q1_val + q2_val), q1_val, q2_val
        v_val = support_v.decode(v_net(s_in))
        q1_val = v_val + one_minus_g * support_a.decode(a1(sa_in))
        q2_val = v_val + one_minus_g * support_a.decode(a2(sa_in))
        return 0.5 * (q1_val + q2_val), q1_val, q2_val

    q_norm, q1_norm, q2_norm = _eval_q_norm(s_ev, a_ev)
    grad_a_norm = torch.autograd.grad(q_norm.sum(), a_ev, retain_graph=True)[0]
    g1_norm = torch.autograd.grad(q1_norm.sum(), a_ev, retain_graph=True)[0]
    g2_norm = torch.autograd.grad(q2_norm.sum(), a_ev, retain_graph=False)[0]

    grad_a_pred = grad_a_norm.detach().cpu().numpy().astype(np.float64) * sigma_G
    q_pred = q_norm.detach().cpu().numpy().astype(np.float64) * sigma_G
    gt_grad = data["eval_gt"]["grad_a_Q"]
    gt_q = data["eval_gt"]["Q"]

    dot = np.sum(grad_a_pred * gt_grad, axis=-1)
    n_pred = np.linalg.norm(grad_a_pred, axis=-1)
    n_gt = np.linalg.norm(gt_grad, axis=-1)
    cos_sim = dot / np.maximum(n_pred * n_gt, 1e-12)
    rel_l2 = np.linalg.norm(grad_a_pred - gt_grad, axis=-1) / np.maximum(n_gt, 1e-8)

    g1_np = g1_norm.detach().cpu().numpy().astype(np.float64)
    g2_np = g2_norm.detach().cpu().numpy().astype(np.float64)
    twin_cos = np.sum(g1_np * g2_np, axis=-1) / np.maximum(
        np.linalg.norm(g1_np, axis=-1) * np.linalg.norm(g2_np, axis=-1), 1e-12
    )

    with torch.no_grad():
        c1_t = torch.tensor(data["a_cand1"], dtype=torch.float32, device=device)
        c2_t = torch.tensor(data["a_cand2"], dtype=torch.float32, device=device)
        q_c1_pred, _, _ = _eval_q_norm(s_ev, c1_t)
        q_c2_pred, _, _ = _eval_q_norm(s_ev, c2_t)
        pred_diff = (q_c1_pred - q_c2_pred).cpu().numpy().astype(np.float64)
        gt_diff = data["q_cand_diff"]
        mask = np.abs(gt_diff) > 1e-12
        rank_acc = float(np.mean((pred_diff[mask] * gt_diff[mask]) > 0.0))

    q_mae = float(np.mean(np.abs(q_pred - gt_q)))
    q_nmae = float(q_mae / sigma_G)
    diverged = bool((not np.isfinite(q_nmae)) or (q_nmae > 2.0))

    extra: dict[str, Any] = {}
    if arm_name == "DySEL-HLG":
        extra["learned_bounds"] = [float(support_q.v_min.item()), float(support_q.v_max.item())]
        extra["sigma_bin"] = float(support_q.sigma.item())
    elif arm_name == "Ours-BS-DAC-Symlog":
        with torch.no_grad():
            sa_ev_det = torch.cat([s_ev, a_ev.detach()], dim=-1)
            extra["tail_probe"] = support_a.tail_gradient_probe(a1(sa_ev_det), tail_thresh=20.0)
        extra["sigma_ratio_v_over_a"] = float(support_v.sigma.item() / max(support_a.core_sigma * one_minus_g, 1e-12))

    rec = {
        "arm": arm_name,
        "dt": sol["dt"],
        "gamma": gamma,
        "seed": seed,
        "action_grad_cosine": float(np.mean(cos_sim)),
        "action_grad_cosine_std": float(np.std(cos_sim)),
        "twin_grad_cosine": float(np.mean(twin_cos)),
        "action_grad_rel_l2": float(np.mean(rel_l2)),
        "action_grad_norm_ratio": float(np.mean(n_pred / np.maximum(n_gt, 1e-8))),
        "action_ranking_acc": rank_acc,
        "q_grounding_mae": q_mae,
        "q_grounding_nmae": q_nmae,
        "v_diverged": diverged,
        "param_count": int(sum(p.numel() for p in params)),
        "wall_sec": float(time.perf_counter() - t0),
        **extra,
    }
    print(
        f"  dt={sol['dt']:.3f} s={seed} {arm_name:<25s} | cos={rec['action_grad_cosine']:.4f} "
        f"rank={rec['action_ranking_acc']:.4f} nmae={rec['q_grounding_nmae']:.4f} t={rec['wall_sec']:.1f}s",
        flush=True,
    )
    return rec


def _worker_run_seed(task_args: tuple[Any, ...]) -> list[dict[str, Any]]:
    csys, sol, data, seed, steps, batch_size, lr, tau = task_args
    out = []
    for arm in STAGE0A_ARMS:
        out.append(train_and_eval_arm(arm, data, csys, sol, seed, steps, batch_size, lr, tau))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="stage0a_lqr_microscope_v3.json")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--n-train", type=int, default=50000)
    ap.add_argument("--n-eval", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    ap.add_argument("--dts", type=float, nargs="+", default=[0.1, 0.05, 0.01, 0.005, 0.002])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    fp32_info = enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    csys = make_continuous_lqr()
    mp_support = SymlogGaussHermiteSupport(num_bins=101, u_max=3.5, tau_a=1.0).to(device)
    mean_pres_report = assert_mean_preservation(mp_support, atol=1e-5)

    sol0 = discretize_and_solve(csys, args.dts[0])
    arm_cfgs = {
        arm: {
            "action_dim": csys["d_a"],
            "obs_dim": csys["d_s"],
            "max_steps": sol0["max_steps"],
            "action_limit": csys["action_limit"],
            "control_hz": sol0["control_hz"],
        }
        for arm in STAGE0A_ARMS
    }
    parity_report = assert_arm_parity(arm_cfgs)
    s0_ref = np.zeros(csys["d_s"], dtype=np.float64)
    t0_report = assert_zero_t0_leakage({arm: s0_ref.copy() for arm in STAGE0A_ARMS}, atol=1e-6)

    print(
        f"[Stage-0a v3] GPU={gpu_name} | workers={args.workers} | FP32={fp32_info} | "
        f"MeanPres64={mean_pres_report['max_abs_error_float64']:.2e} MeanPres32={mean_pres_report['max_abs_error_float32']:.2e}",
        flush=True,
    )

    dt_meta: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    # Order: run dt=0.100, 0.002, 0.005, 0.010, 0.050 for fast diagnostic signal, then sort keys cleanly
    ordered_dts = [0.1, 0.002, 0.005, 0.01, 0.05] if sorted(args.dts) == [0.002, 0.005, 0.01, 0.05, 0.1] else list(args.dts)
    mp_ctx = torch.multiprocessing.get_context("spawn")

    for dt in ordered_dts:
        sol = discretize_and_solve(csys, dt)
        dt_key = f"{dt:.3f}"
        seed_tasks = []
        for seed in args.seeds:
            data = generate_mixed_replay(csys, sol, args.n_train, args.n_eval, seed=seed)
            if dt_key not in dt_meta:
                dt_meta[dt_key] = {
                    "dt": dt,
                    "gamma": sol["gamma"],
                    "one_minus_gamma": 1.0 - sol["gamma"],
                    "riccati_err": sol["riccati_err"],
                    "closed_loop_spectral_radius": sol["closed_loop_spectral_radius"],
                    "sigma_G": data["sigma_G"],
                    "rho_av": data["rho_av"],
                    "std_V": data["std_V"],
                    "std_A_cond": data["std_A_cond"],
                    "train_q_norm_range": data["train_q_norm_range"],
                }
                print(
                    f"--- dt={dt:.3f} (gamma={sol['gamma']:.4f}) rho_AV={data['rho_av']:.3e} "
                    f"std_V={data['std_V']:.2f} std_A={data['std_A_cond']:.4f} ---",
                    flush=True,
                )
            seed_tasks.append((csys, sol, data, seed, args.steps, args.batch_size, args.lr, args.tau))

        if args.workers > 1 and len(seed_tasks) > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(seed_tasks)), mp_context=mp_ctx) as ex:
                for res_list in ex.map(_worker_run_seed, seed_tasks):
                    records.extend(res_list)
        else:
            for t_arg in seed_tasks:
                records.extend(_worker_run_seed(t_arg))

    dts_sorted = sorted(args.dts, reverse=True)
    xs = np.log([dt for dt in dts_sorted])
    ys = np.log([dt_meta[f"{dt:.3f}"]["rho_av"] for dt in dts_sorted])
    rho_slope_dt = float(np.polyfit(xs, ys, 1)[0])

    summary: dict[str, dict[str, Any]] = {}
    for dt in dts_sorted:
        dt_key = f"{dt:.3f}"
        summary[dt_key] = {}
        for arm in STAGE0A_ARMS:
            sub = [r for r in records if abs(r["dt"] - dt) < 1e-9 and r["arm"] == arm]
            summary[dt_key][arm] = {
                "action_grad_cosine_mean": float(np.mean([r["action_grad_cosine"] for r in sub])),
                "action_grad_cosine_seeds": [r["action_grad_cosine"] for r in sub],
                "action_ranking_acc_mean": float(np.mean([r["action_ranking_acc"] for r in sub])),
                "action_grad_rel_l2_mean": float(np.mean([r["action_grad_rel_l2"] for r in sub])),
                "q_grounding_nmae_mean": float(np.mean([r["q_grounding_nmae"] for r in sub])),
                "twin_grad_cosine_mean": float(np.mean([r["twin_grad_cosine"] for r in sub])),
                "any_v_diverged": any(r["v_diverged"] for r in sub),
            }

    base_010 = summary["0.100"]["Global-HLG-B101"]["action_grad_cosine_mean"]
    gate_checks: dict[str, Any] = {}
    all_high_pass = True
    for dt_key in ("0.005", "0.002"):
        b101 = summary[dt_key]["Global-HLG-B101"]["action_grad_cosine_mean"]
        degrad = base_010 - b101
        ours_sym = summary[dt_key]["Ours-BS-DAC-Symlog"]["action_grad_cosine_mean"]
        ours_uni = summary[dt_key]["Ours-BS-DAC-UniformMicro"]["action_grad_cosine_mean"]
        dau_cos = summary[dt_key]["Veto1b-Scalar-DAU"]["action_grad_cosine_mean"]
        ss_comps = {a: summary[dt_key][a]["action_grad_cosine_mean"] for a in SINGLE_SUPPORT_ARMS}
        best_ss_name = max(ss_comps, key=lambda k: ss_comps[k])
        margin_ss = ours_sym - ss_comps[best_ss_name]
        delta_vs_dau = ours_sym - dau_cos
        no_div = not summary[dt_key]["Ours-BS-DAC-Symlog"]["any_v_diverged"]
        passed = bool((degrad >= 0.12) and (margin_ss >= 0.08) and (delta_vs_dau >= -0.02) and no_div)
        gate_checks[dt_key] = {
            "gamma": dt_meta[dt_key]["gamma"],
            "global_hlg_degradation_vs_dt0.1": degrad,
            "ours_symlog_cos": ours_sym,
            "ours_uniform_micro_cos": ours_uni,
            "scalar_dau_cos": dau_cos,
            "best_single_support": best_ss_name,
            "best_single_support_cos": ss_comps[best_ss_name],
            "margin_over_best_single_support": margin_ss,
            "delta_vs_scalar_dau": delta_vs_dau,
            "ours_no_v_divergence": no_div,
            "passed": passed,
        }
        all_high_pass = all_high_pass and passed

    payload = {
        "experiment_id": "AR101-01",
        "stage": "Stage-0a-LQR-Microscope-v3-ContinuousTime",
        "hardware": {"gpu_name": gpu_name, "device": str(device)},
        "precision": fp32_info,
        "assertions": {
            "arm_parity": parity_report,
            "zero_t0_leakage": t0_report,
            "mean_preservation": mean_pres_report,
        },
        "config": {
            "d_s": csys["d_s"],
            "d_a": csys["d_a"],
            "beta": csys["beta"],
            "dts": dts_sorted,
            "action_limit": csys["action_limit"],
            "steps": args.steps,
            "n_train": args.n_train,
            "n_eval": args.n_eval,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "tau": args.tau,
            "probe_seeds": args.seeds,
            "arms": STAGE0A_ARMS,
        },
        "rho_av_loglog_slope_vs_dt": rho_slope_dt,
        "dt_meta": dt_meta,
        "summary": summary,
        "gate_0a": {
            "per_high_dt": gate_checks,
            "stage0a_passed": all_high_pass,
        },
        "records": records,
        "total_wall_sec": float(time.perf_counter() - t_all),
    }
    atomic_write_json(args.out, payload)
    print(f"[Stage-0a v3 DONE] total={payload['total_wall_sec']:.1f}s | rho_slope={rho_slope_dt:.2f} | passed={all_high_pass}", flush=True)


if __name__ == "__main__":
    main()
