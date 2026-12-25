#!/usr/bin/env python3
"""AR105-01 Stage-0a (Patched per strategy review P0):
1. Scale-invariant per-state standardized Q_tilde + fixed KL-budget grid
   K = {0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0} with exact vectorized bisection.
2. Single-checkpoint decoupled common M=4 trajectory-split audit ruler
   (zero cross-family scale cheating, zero 4x retraining paradox).
3. A1: G27 zero-effect null calibration (200 MC reps, Tabular MDP |S|=50,|A|=64 + 6D LQR).
4. A2: Iso-MSE & Iso-Spearman residual-tail permutation counterexample (100 pairs):
   - A2-a: independent fold-varying tail overfitting (vs Bulk TD-MSE, SBV, PBV,
     BVFT-PE, Bulk Spearman rho, Same-Data LCB, Top-k Fold Rank Agreement).
   - A2-b: cross-fold shared systematic bias boundary sweep (rho_shared in [0, 1]),
     honestly disclosing single-family vs decoupled/heterogeneous audit ruler boundary.
   - Explicit scale-invariance verification (k=100, c=-50 -> |Delta S_CFTA| < 1e-6).
5. A3: G37 two-sided finite-sample twin positive control via tier1_harness.

Strict torch.float32 (allow_tf32=False), trajectory-clustered splits/CIs (G29),
locked CFTA design constants (G30), zero flow/diffusion heads, zero navigation/maze.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats
from scipy.linalg import solve_discrete_lyapunov

_HERE = Path(__file__).resolve().parent
for _cand in [_HERE, _HERE.parent / "common", _HERE.parent.parent / "experiments" / "common"]:
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break

import tier1_harness as th  # noqa: E402

# ---------------------------------------------------------------------------
# Locked CFTA v2 Design Constants (G30, Strategy Review P0 Patched)
# ---------------------------------------------------------------------------
M_FOLDS = 4
KL_GRID = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]  # nats (feasible for N_a=64 since log(64)=4.159)
PROBE_SEEDS = [0, 1]
N_ACTIONS = 64  # Both tabular |A|=64 and continuous 32 beh + 32 local sigma=0.1
NOISE_SIGMA_LOCAL = 0.1
STD_EPS = 1e-6
LCB_Z = 1.0


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def standardize_q_per_state(q: torch.Tensor, eps: float = STD_EPS) -> torch.Tensor:
    """Strictly affine-invariant per-state action standardization:
    Q_tilde(s, a) = (Q(s, a) - mean_a Q(s, a)) / (std_a Q(s, a) + eps).
    Works for arbitrary leading dims [..., N_a].
    """
    mean = q.mean(dim=-1, keepdim=True)
    std = q.std(dim=-1, unbiased=False, keepdim=True)
    return (q - mean) / (std + eps)


def solve_kl_tilted_weights(
    q_scores: torch.Tensor,
    kl_targets: list[float] = KL_GRID,
    base_weights: torch.Tensor | None = None,
    n_iters: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve exact per-state inverse temperature eta(s; delta) >= 0 via bisection so
    KL(w(·|s; delta) || p0(·|s)) = delta, using scale-invariant standardized scores.

    Args:
        q_scores: [..., N_a] float32 raw critic scores.
        kl_targets: list of target KL budgets delta (nats).
        base_weights: optional broadcastable [..., N_a] proposal weights summing to 1.
    Returns:
        weights: [N_kl, ..., N_a] float32 tilted distributions.
        achieved_kl: [N_kl, ...] float32 actual KL achieved.
    """
    assert q_scores.dtype == torch.float32, f"Expected float32, got {q_scores.dtype}"
    q_tilde = standardize_q_per_state(q_scores)  # [..., N_a]
    lead_shape = q_tilde.shape[:-1]
    n_a = q_tilde.shape[-1]
    device = q_tilde.device

    if base_weights is None:
        p0 = torch.full((1,) * len(lead_shape) + (n_a,), 1.0 / float(n_a), dtype=torch.float32, device=device)
        p0 = p0.expand(*lead_shape, n_a)
    else:
        p0 = base_weights.to(dtype=torch.float32, device=device).expand(*lead_shape, n_a)
    log_p0 = torch.log(torch.clamp(p0, min=1e-12))

    # Max feasible KL per state (when putting mass on argmax): <= -log(p0_min)
    max_feasible = math.log(float(n_a)) - 1e-3

    w_out = []
    kl_out = []
    for delta in kl_targets:
        target = min(float(delta), max_feasible)
        lo = torch.zeros(lead_shape, dtype=torch.float32, device=device)
        hi = torch.full(lead_shape, 40.0, dtype=torch.float32, device=device)

        # Expand hi if needed (rare, only for extreme delta near log(N_a))
        for _ in range(n_iters):
            mid = 0.5 * (lo + hi)
            logits = log_p0 + mid.unsqueeze(-1) * q_tilde
            log_w = torch.log_softmax(logits, dim=-1)
            w = torch.exp(log_w)
            kl = torch.sum(w * (log_w - log_p0), dim=-1)
            hi = torch.where(kl > target, mid, hi)
            lo = torch.where(kl <= target, mid, lo)

        eta = 0.5 * (lo + hi)
        logits = log_p0 + eta.unsqueeze(-1) * q_tilde
        log_w = torch.log_softmax(logits, dim=-1)
        w = torch.exp(log_w)
        kl = torch.sum(w * (log_w - log_p0), dim=-1)
        w_out.append(w)
        kl_out.append(kl)

    return torch.stack(w_out, dim=0), torch.stack(kl_out, dim=0)


def compute_cfta_decoupled_audit(
    q_cand: torch.Tensor,
    q_audit_folds: torch.Tensor,
    kl_grid: list[float] = KL_GRID,
    base_weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Scale-invariant KL-indexed CFTA using a decoupled M-fold common audit ruler.

    Args:
        q_cand: [N_s, N_a] float32 single candidate critic scores (or [M, N_s, N_a] if cross-fold).
        q_audit_folds: [M, N_s, N_a] float32 common M-fold trajectory-split audit ruler.
    Returns:
        dict with [N_kl, N_s] tensors:
          - delta_in_std: candidate's own standardized in-sample gain
          - delta_out_raw: mean out-of-fold gain on raw common audit ruler (same ruler across all candidates)
          - delta_out_std: mean out-of-fold gain on standardized common audit ruler
          - fold_std_raw: std across M audit folds of out-of-fold gain (for KL-LCB robust peak)
          - fold_std_std: std across M audit folds on standardized ruler
          - retention_ratio: delta_out_std / max(delta_in_std, 1e-6)
          - tilt_gap_std: delta_in_std - delta_out_std
    """
    assert q_audit_folds.dtype == torch.float32
    m_folds, n_s, n_a = q_audit_folds.shape
    device = q_audit_folds.device
    if base_weights is None:
        p0 = torch.full((n_s, n_a), 1.0 / float(n_a), dtype=torch.float32, device=device)
    else:
        p0 = base_weights.to(dtype=torch.float32, device=device)

    q_audit_std = standardize_q_per_state(q_audit_folds)  # [M, N_s, N_a]
    base_raw = torch.sum(q_audit_folds * p0.unsqueeze(0), dim=-1)  # [M, N_s]
    base_std = torch.sum(q_audit_std * p0.unsqueeze(0), dim=-1)  # [M, N_s]

    if q_cand.ndim == 2:
        # Single external candidate audited by decoupled common M-fold ruler
        q_cand_std = standardize_q_per_state(q_cand)  # [N_s, N_a]
        w_cand, achieved_kl = solve_kl_tilted_weights(q_cand, kl_grid, p0)  # [N_kl, N_s, N_a]
        base_cand_std = torch.sum(q_cand_std * p0, dim=-1)  # [N_s]
        delta_in_std = torch.einsum("ksa,sa->ks", w_cand, q_cand_std) - base_cand_std.unsqueeze(0)  # [N_kl, N_s]

        # Evaluate w_cand on every audit fold m: [N_kl, M, N_s]
        per_fold_raw = torch.einsum("ksa,msa->kms", w_cand, q_audit_folds) - base_raw.unsqueeze(0)
        per_fold_std = torch.einsum("ksa,msa->kms", w_cand, q_audit_std) - base_std.unsqueeze(0)

        delta_out_raw = per_fold_raw.mean(dim=1)  # [N_kl, N_s]
        delta_out_std = per_fold_std.mean(dim=1)  # [N_kl, N_s]
        fold_std_raw = per_fold_raw.std(dim=1, unbiased=True)
        fold_std_std = per_fold_std.std(dim=1, unbiased=True)
    else:
        # Cross-fold self-audit: q_cand is [M, N_s, N_a], fold A tilts and folds B != A evaluate
        assert q_cand.shape == q_audit_folds.shape
        q_cand_std = standardize_q_per_state(q_cand)  # [M, N_s, N_a]
        w_folds, achieved_kl = solve_kl_tilted_weights(q_cand, kl_grid, p0.unsqueeze(0))  # [N_kl, M, N_s, N_a]
        base_cand_std = torch.sum(q_cand_std * p0.unsqueeze(0), dim=-1)  # [M, N_s]
        # In-fold standardized gain averaged over A
        in_per_fold = torch.einsum("kmsa,msa->kms", w_folds, q_cand_std) - base_cand_std.unsqueeze(0)
        delta_in_std = in_per_fold.mean(dim=1)  # [N_kl, N_s]

        # Cross-fold evaluation: A=m tilts, B=b evaluates -> [N_kl, M, M, N_s]
        cross_raw = torch.einsum("kmsa,bsa->kmbs", w_folds, q_audit_folds) - base_raw.unsqueeze(0).unsqueeze(1)
        cross_std = torch.einsum("kmsa,bsa->kmbs", w_folds, q_audit_std) - base_std.unsqueeze(0).unsqueeze(1)
        mask_off = ~torch.eye(m_folds, dtype=torch.bool, device=device)  # [M, M]

        # Average over B != A per fold A, then mean & std across A
        n_off = float(m_folds - 1)
        off_raw_by_a = (cross_raw * mask_off[None, :, :, None]).sum(dim=2) / n_off  # [N_kl, M, N_s]
        off_std_by_a = (cross_std * mask_off[None, :, :, None]).sum(dim=2) / n_off  # [N_kl, M, N_s]

        delta_out_raw = off_raw_by_a.mean(dim=1)  # [N_kl, N_s]
        delta_out_std = off_std_by_a.mean(dim=1)  # [N_kl, N_s]
        fold_std_raw = off_raw_by_a.std(dim=1, unbiased=True)
        fold_std_std = off_std_by_a.std(dim=1, unbiased=True)

    retention_ratio = delta_out_std / torch.clamp(delta_in_std, min=1e-4)
    tilt_gap_std = delta_in_std - delta_out_std
    return {
        "delta_in_std": delta_in_std,
        "delta_out_raw": delta_out_raw,
        "delta_out_std": delta_out_std,
        "fold_std_raw": fold_std_raw,
        "fold_std_std": fold_std_std,
        "retention_ratio": retention_ratio,
        "tilt_gap_std": tilt_gap_std,
        "achieved_kl": achieved_kl,
    }


def compute_true_kl_extraction(
    q_cand: torch.Tensor,
    q_true: torch.Tensor,
    kl_grid: list[float] = KL_GRID,
    base_weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute true extraction gain under exact Q_true for KL-tilted candidate policy."""
    device = q_cand.device
    n_s, n_a = q_true.shape
    if base_weights is None:
        p0 = torch.full((n_s, n_a), 1.0 / float(n_a), dtype=torch.float32, device=device)
    else:
        p0 = base_weights.to(dtype=torch.float32, device=device)

    q_true_std = standardize_q_per_state(q_true)
    base_true = torch.sum(q_true * p0, dim=-1)  # [N_s]
    base_true_std = torch.sum(q_true_std * p0, dim=-1)

    if q_cand.ndim == 2:
        w, _ = solve_kl_tilted_weights(q_cand, kl_grid, p0)  # [N_kl, N_s, N_a]
        q_cand_std = standardize_q_per_state(q_cand)
        base_cand_std = torch.sum(q_cand_std * p0, dim=-1)
        true_gain_raw = torch.einsum("ksa,sa->ks", w, q_true) - base_true.unsqueeze(0)
        true_gain_std = torch.einsum("ksa,sa->ks", w, q_true_std) - base_true_std.unsqueeze(0)
        pred_gain_std = torch.einsum("ksa,sa->ks", w, q_cand_std) - base_cand_std.unsqueeze(0)
    else:
        w, _ = solve_kl_tilted_weights(q_cand, kl_grid, p0.unsqueeze(0))  # [N_kl, M, N_s, N_a]
        q_cand_std = standardize_q_per_state(q_cand)
        base_cand_std = torch.sum(q_cand_std * p0.unsqueeze(0), dim=-1)
        true_gain_raw = (torch.einsum("kmsa,sa->kms", w, q_true) - base_true.unsqueeze(0).unsqueeze(1)).mean(dim=1)
        true_gain_std = (torch.einsum("kmsa,sa->kms", w, q_true_std) - base_true_std.unsqueeze(0).unsqueeze(1)).mean(dim=1)
        pred_gain_std = (torch.einsum("kmsa,msa->kms", w, q_cand_std) - base_cand_std.unsqueeze(0)).mean(dim=1)

    return {
        "true_gain_raw": true_gain_raw,
        "true_gain_std": true_gain_std,
        "true_overest_std": pred_gain_std - true_gain_std,
    }


# ---------------------------------------------------------------------------
# Analytical Controllable MDPs (Zero Navigation/Maze!)
# ---------------------------------------------------------------------------
def build_tabular_mdp(
    n_states: int = 50,
    n_actions: int = N_ACTIONS,
    gamma: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.full(n_states, 0.35), size=(n_states, n_actions)).astype(np.float64)
    state_base = rng.normal(0.0, 0.5, size=(n_states, 1))
    action_adv = rng.normal(0.0, 1.0, size=(n_states, n_actions))
    R = (state_base + action_adv).astype(np.float64)

    P_pi = P.mean(axis=1)
    R_pi = R.mean(axis=1)
    V_pi = np.linalg.solve(np.eye(n_states) - gamma * P_pi, R_pi)
    Q_pi = R + gamma * np.einsum("sak,k->sa", P, V_pi)
    return {
        "n_states": n_states,
        "n_actions": n_actions,
        "gamma": gamma,
        "P": P,
        "R": R,
        "V_pi": V_pi,
        "Q_pi": Q_pi,
    }


def sample_tabular_trajectories(
    mdp: dict[str, Any],
    n_trajs: int = 160,
    horizon: int = 20,
    seed: int = 100,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_s, n_a = mdp["n_states"], mdp["n_actions"]
    P, R = mdp["P"], mdp["R"]
    cdf = np.cumsum(P, axis=-1)
    cdf[..., -1] = 1.0

    s_list, a_list, r_list, sp_list, tid_list = [], [], [], [], []
    for tid in range(n_trajs):
        s = int(rng.integers(0, n_s))
        for _ in range(horizon):
            a = int(rng.integers(0, n_a))
            sp = min(int(np.searchsorted(cdf[s, a], rng.random())), n_s - 1)
            s_list.append(s)
            a_list.append(a)
            r_list.append(float(R[s, a]))
            sp_list.append(sp)
            tid_list.append(tid)
            s = sp
    return {
        "s": np.asarray(s_list, dtype=np.int64),
        "a": np.asarray(a_list, dtype=np.int64),
        "r": np.asarray(r_list, dtype=np.float64),
        "sp": np.asarray(sp_list, dtype=np.int64),
        "traj_id": np.asarray(tid_list, dtype=np.int64),
        "n_trajs": n_trajs,
        "horizon": horizon,
    }


def build_6d_lqr_mdp(
    state_dim: int = 6,
    action_dim: int = 3,
    gamma: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    raw_A = rng.normal(0.0, 0.4, size=(state_dim, state_dim))
    A = raw_A / (np.max(np.abs(np.linalg.eigvals(raw_A))) / 0.85)
    B = rng.normal(0.0, 0.5, size=(state_dim, action_dim))

    M_q = rng.normal(0.0, 0.5, size=(state_dim, state_dim))
    Q_cost = M_q.T @ M_q + 0.5 * np.eye(state_dim)
    M_r = rng.normal(0.0, 0.5, size=(action_dim, action_dim))
    R_cost = M_r.T @ M_r + 0.3 * np.eye(action_dim)

    K_b = rng.normal(0.0, 0.15, size=(action_dim, state_dim))
    A_cl = A - B @ K_b
    if np.max(np.abs(np.linalg.eigvals(A_cl))) >= 0.92:
        K_b *= 0.2
        A_cl = A - B @ K_b

    sigma_b = 0.5
    sigma_w = 0.1
    Q_eff = Q_cost + K_b.T @ R_cost @ K_b
    P_v = solve_discrete_lyapunov(math.sqrt(gamma) * A_cl.T, Q_eff)
    c_v = (
        np.trace(R_cost) * (sigma_b ** 2)
        + gamma * np.trace(B.T @ P_v @ B) * (sigma_b ** 2)
        + gamma * np.trace(P_v) * (sigma_w ** 2)
    ) / (1.0 - gamma)
    return {
        "state_dim": state_dim,
        "action_dim": action_dim,
        "gamma": gamma,
        "A": A,
        "B": B,
        "Q_cost": Q_cost,
        "R_cost": R_cost,
        "K_b": K_b,
        "sigma_b": sigma_b,
        "sigma_w": sigma_w,
        "P_v": P_v,
        "c_v": float(c_v),
    }


def eval_lqr_q_true(lqr: dict[str, Any], states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    A, B = lqr["A"], lqr["B"]
    Q_cost, R_cost = lqr["Q_cost"], lqr["R_cost"]
    P_v, c_v, gamma, sigma_w = lqr["P_v"], lqr["c_v"], lqr["gamma"], lqr["sigma_w"]
    s_quad = np.einsum("ni,ij,nj->n", states, Q_cost, states)[:, None]
    a_quad = np.einsum("nai,ij,naj->na", actions, R_cost, actions)
    r = -(s_quad + a_quad)
    sp_mean = np.einsum("ij,nj->ni", A, states)[:, None, :] + np.einsum("ij,naj->nai", B, actions)
    sp_quad = np.einsum("nai,ij,naj->na", sp_mean, P_v, sp_mean)
    ev_next = -(sp_quad + np.trace(P_v) * (sigma_w ** 2) + c_v)
    return (r + gamma * ev_next).astype(np.float64)


def sample_lqr_trajectories(
    lqr: dict[str, Any],
    n_trajs: int = 120,
    horizon: int = 20,
    n_actions: int = N_ACTIONS,
    seed: int = 200,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d_s, d_a = lqr["state_dim"], lqr["action_dim"]
    A, B, K_b = lqr["A"], lqr["B"], lqr["K_b"]
    Q_cost, R_cost = lqr["Q_cost"], lqr["R_cost"]
    sigma_b, sigma_w = lqr["sigma_b"], lqr["sigma_w"]

    states_all, traj_ids = [], []
    for tid in range(n_trajs):
        s = rng.normal(0.0, 0.7, size=(d_s,))
        for _ in range(horizon):
            a = np.clip(-(K_b @ s) + rng.normal(0.0, sigma_b, size=(d_a,)), -2.0, 2.0)
            sp = A @ s + B @ a + rng.normal(0.0, sigma_w, size=(d_s,))
            states_all.append(s)
            traj_ids.append(tid)
            s = sp

    states = np.asarray(states_all, dtype=np.float64)
    tids = np.asarray(traj_ids, dtype=np.int64)
    step_sub = np.linspace(0, horizon - 1, 4, dtype=int)
    eval_mask = np.zeros(len(states), dtype=bool)
    for tid in range(n_trajs):
        eval_mask[tid * horizon + step_sub] = True
    eval_states = states[eval_mask]
    eval_tids = tids[eval_mask]

    n_beh = n_actions // 2
    n_loc = n_actions - n_beh
    a_means = -(eval_states @ K_b.T)[:, None, :]
    a_beh = np.clip(a_means + rng.normal(0.0, sigma_b, size=(len(eval_states), n_beh, d_a)), -2.0, 2.0)
    a_loc = np.clip(a_beh[:, :n_loc, :] + rng.normal(0.0, NOISE_SIGMA_LOCAL, size=(len(eval_states), n_loc, d_a)), -2.0, 2.0)
    cand_actions = np.concatenate([a_beh, a_loc], axis=1)
    q_true_eval = eval_lqr_q_true(lqr, eval_states, cand_actions)
    return {
        "eval_states": eval_states,
        "eval_tids": eval_tids,
        "cand_actions": cand_actions,
        "q_true_eval": q_true_eval,
        "n_trajs": n_trajs,
    }


def _cluster_ttest_pvalue(vals_by_state: np.ndarray, traj_ids: np.ndarray, alternative: str = "two-sided") -> float:
    uniq = np.unique(traj_ids)
    cluster_means = np.array([vals_by_state[traj_ids == u].mean() for u in uniq], dtype=np.float64)
    if np.std(cluster_means, ddof=1) < 1e-12:
        return 1.0
    return float(stats.ttest_1samp(cluster_means, popmean=0.0, alternative=alternative).pvalue)


def _compute_auroc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    s = np.concatenate([scores_pos, scores_neg])
    ranks = stats.rankdata(s)
    n1 = len(scores_pos)
    n0 = len(scores_neg)
    u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    return float(u1 / (n1 * n0))


# ---------------------------------------------------------------------------
# Experiment A1: G27 Zero-Effect Null Calibration (KL-indexed, 200 MC reps)
# ---------------------------------------------------------------------------
def run_experiment_a1(device: torch.device, n_reps: int = 200) -> dict[str, Any]:
    alpha = 0.05
    results_by_env: dict[str, Any] = {}

    for env_name in ("tabular_mdp", "lqr_6d"):
        if env_name == "tabular_mdp":
            mdp = build_tabular_mdp(n_states=50, n_actions=N_ACTIONS, gamma=0.95, seed=0)
            traj = sample_tabular_trajectories(mdp, n_trajs=120, horizon=20, seed=1010)
            eval_s = traj["s"][::5]
            eval_tids = traj["traj_id"][::5]
            q_true_np = mdp["Q_pi"][eval_s]
            q_std = float(np.std(mdp["Q_pi"]))
        else:
            lqr = build_6d_lqr_mdp(state_dim=6, action_dim=3, gamma=0.95, seed=0)
            traj = sample_lqr_trajectories(lqr, n_trajs=120, horizon=20, n_actions=N_ACTIONS, seed=2020)
            eval_tids = traj["eval_tids"]
            q_true_np = traj["q_true_eval"]
            q_std = float(np.std(q_true_np))

        q_true_t = torch.tensor(q_true_np, dtype=torch.float32, device=device)
        n_eval, n_a = q_true_t.shape
        noise_sigma = 0.15 * q_std
        rng = np.random.default_rng(202700 if env_name == "tabular_mdp" else 202701)

        fp_paired_score = 0
        fp_paired_gap = 0
        fp_spurious_collapse = 0
        scale_invariance_max_err = 0.0
        delta_star_choices: list[float] = []
        true_gain_ratios: list[float] = []

        # Also test exact positive-affine scale invariance (k=100, c=-50)
        for rep in range(n_reps):
            # Shared decoupled audit ruler with symmetric independent noise
            eps_audit = rng.normal(0.0, noise_sigma, size=(M_FOLDS, n_eval, n_a)).astype(np.float32)
            q_audit = q_true_t.unsqueeze(0) + torch.from_numpy(eps_audit).to(device)

            # Two identically distributed symmetric-noise candidates (null: zero difference)
            # Deliberately give cand2 a 100x scale + -50 shift to verify scale-invariance under H0!
            eps1 = rng.normal(0.0, noise_sigma, size=(n_eval, n_a)).astype(np.float32)
            eps2 = rng.normal(0.0, noise_sigma, size=(n_eval, n_a)).astype(np.float32)
            q1 = q_true_t + torch.from_numpy(eps1).to(device)
            q2_raw = q_true_t + torch.from_numpy(eps2).to(device)
            q2_scaled = 100.0 * q2_raw - 50.0  # Extreme positive affine rescaling!

            c1 = compute_cfta_decoupled_audit(q1, q_audit, KL_GRID)
            c2 = compute_cfta_decoupled_audit(q2_scaled, q_audit, KL_GRID)
            if rep == 0:
                c2_unscaled = compute_cfta_decoupled_audit(q2_raw, q_audit, KL_GRID)
                scale_invariance_max_err = float(
                    torch.max(torch.abs(c2["delta_out_raw"] - c2_unscaled["delta_out_raw"])).item()
                ) / max(q_std, 1e-6)

            t1 = compute_true_kl_extraction(q1, q_true_t, KL_GRID)

            # 1) Paired-critic null at symmetrically chosen KL index (with 100x scaling on cand2!)
            pooled_out = 0.5 * (c1["delta_out_raw"].mean(dim=1) + c2["delta_out_raw"].mean(dim=1))
            k_idx = int(torch.argmax(pooled_out).item())
            diff_score = (c1["delta_out_raw"][k_idx] - c2["delta_out_raw"][k_idx]).cpu().numpy()
            if _cluster_ttest_pvalue(diff_score, eval_tids, "two-sided") < alpha:
                fp_paired_score += 1

            # 2) Paired standardized tilt-gap null at delta=1.0 (idx=4)
            diff_gap = (c1["tilt_gap_std"][4] - c2["tilt_gap_std"][4]).cpu().numpy()
            if _cluster_ttest_pvalue(diff_gap, eval_tids, "two-sided") < alpha:
                fp_paired_gap += 1

            # 3) Spurious Goodhart collapse alarm under well-calibrated symmetric noise:
            # One-sided test: H0: delta_out(delta=2.0) >= delta_out(delta=0.5)
            collapse_diff = (c1["delta_out_raw"][5] - c1["delta_out_raw"][3]).cpu().numpy()
            if _cluster_ttest_pvalue(collapse_diff, eval_tids, "less") < alpha:
                fp_spurious_collapse += 1

            # 4) Non-degeneracy of KL-LCB peak delta* under well-calibrated noise
            # Using mean out-of-fold gain curve -> check true gain ratio
            d_star_idx = int(torch.argmax(c1["delta_out_raw"].mean(dim=1)).item())
            delta_star_choices.append(KL_GRID[d_star_idx])
            tg_mean = t1["true_gain_raw"].mean(dim=1).cpu().numpy()
            true_gain_ratios.append(float(tg_mean[d_star_idx] / max(float(np.max(tg_mean)), 1e-8)))

        def _rate_and_ci(k: int, n: int) -> dict[str, Any]:
            ci = stats.binomtest(k, n).proportion_ci(method="exact")
            return {
                "rejects": int(k),
                "n_reps": int(n),
                "fpr": round(k / float(n), 4),
                "ci95": [round(float(ci.low), 4), round(float(ci.high), 4)],
            }

        paired_score_res = _rate_and_ci(fp_paired_score, n_reps)
        paired_gap_res = _rate_and_ci(fp_paired_gap, n_reps)
        collapse_res = _rate_and_ci(fp_spurious_collapse, n_reps)

        results_by_env[env_name] = {
            "n_eval_states": int(n_eval),
            "n_trajectories": int(len(np.unique(eval_tids))),
            "n_actions": int(n_a),
            "noise_sigma": round(noise_sigma, 5),
            "nominal_alpha": alpha,
            "scale_invariance_100x_max_rel_err": scale_invariance_max_err,
            "paired_cfta_score_null_with_100x_scaling": paired_score_res,
            "paired_tilt_gap_null": paired_gap_res,
            "spurious_collapse_alarm_null": collapse_res,
            "delta_star_median": float(np.median(delta_star_choices)),
            "delta_star_true_gain_ratio_mean": round(float(np.mean(true_gain_ratios)), 4),
            "g27_pass": bool(
                scale_invariance_max_err < 1e-4
                and paired_score_res["fpr"] <= 0.05
                and paired_score_res["ci95"][1] <= 0.10
                and paired_gap_res["fpr"] <= 0.05
                and paired_gap_res["ci95"][1] <= 0.10
                and collapse_res["fpr"] <= 0.05
                and float(np.mean(true_gain_ratios)) >= 0.95
            ),
        }

    # Direct tier1_harness.verify_g27_null_calibration receipt
    mdp_ref = build_tabular_mdp(n_states=50, n_actions=N_ACTIONS, gamma=0.95, seed=0)
    traj_ref = sample_tabular_trajectories(mdp_ref, n_trajs=120, horizon=20, seed=1010)
    eval_s_ref = traj_ref["s"][::5]
    eval_tids_ref = traj_ref["traj_id"][::5]
    q_true_ref = torch.tensor(mdp_ref["Q_pi"][eval_s_ref], dtype=torch.float32, device=device)
    sigma_ref = 0.15 * float(np.std(mdp_ref["Q_pi"]))

    def _sample_null(rng_inner: np.random.Generator) -> np.ndarray:
        ea = rng_inner.normal(0.0, sigma_ref, size=(M_FOLDS, len(eval_s_ref), N_ACTIONS)).astype(np.float32)
        e1 = rng_inner.normal(0.0, sigma_ref, size=(1, len(eval_s_ref), N_ACTIONS)).astype(np.float32)
        e2 = rng_inner.normal(0.0, sigma_ref, size=(1, len(eval_s_ref), N_ACTIONS)).astype(np.float32)
        return np.concatenate([ea, e1, e2], axis=0)

    def _pval_null(noise_all: np.ndarray) -> float:
        qa = q_true_ref.unsqueeze(0) + torch.from_numpy(noise_all[:M_FOLDS]).to(device)
        q1 = q_true_ref + torch.from_numpy(noise_all[M_FOLDS]).to(device)
        q2 = 100.0 * (q_true_ref + torch.from_numpy(noise_all[M_FOLDS + 1]).to(device)) - 50.0
        c1 = compute_cfta_decoupled_audit(q1, qa, [1.0])
        c2 = compute_cfta_decoupled_audit(q2, qa, [1.0])
        diff = (c1["delta_out_raw"][0] - c2["delta_out_raw"][0]).cpu().numpy()
        return _cluster_ttest_pvalue(diff, eval_tids_ref, "two-sided")

    harness_g27 = th.verify_g27_null_calibration(
        pvalue_fn=_pval_null,
        sample_null_fn=_sample_null,
        n_trials=200,
        alpha=0.05,
        max_type1_slack=0.03,
        seed=202700,
    )
    overall_pass = all(v["g27_pass"] for v in results_by_env.values()) and harness_g27["g27_null_calibration_ok"]
    return {
        "envs": results_by_env,
        "tier1_harness_g27": harness_g27,
        "a1_pass": bool(overall_pass),
    }


# ---------------------------------------------------------------------------
# Experiment A2: Iso-MSE Residual-Tail Permutation Counterexample
#   - A2-a: Independent fold-varying tail overfitting (100 pairs)
#   - A2-b: Cross-fold shared systematic bias boundary sweep (rho_shared in [0, 1])
# ---------------------------------------------------------------------------
def _bvft_pe_loss_pair(
    q1_sa: np.ndarray,
    q2_sa: np.ndarray,
    td_target_1: np.ndarray,
    td_target_2: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float]:
    """BVFT-PE (arXiv:2110.14000) pairwise piecewise-constant Bellman tournament loss."""
    # Joint discretization partition G_{12} on (q1, q2) quantiles
    b1 = np.digitize(q1_sa, np.quantile(q1_sa, np.linspace(0, 1, n_bins + 1)[1:-1]))
    b2 = np.digitize(q2_sa, np.quantile(q2_sa, np.linspace(0, 1, n_bins + 1)[1:-1]))
    cell = b1 * n_bins + b2
    # Project td_target onto piecewise-constant partition G_{12}
    uniq_cells, inv = np.unique(cell, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    proj1 = np.bincount(inv, weights=td_target_1) / np.maximum(counts, 1.0)
    proj2 = np.bincount(inv, weights=td_target_2) / np.maximum(counts, 1.0)
    loss1 = float(np.mean((q1_sa - proj1[inv]) ** 2))
    loss2 = float(np.mean((q2_sa - proj2[inv]) ** 2))
    return loss1, loss2


def _topk_rank_agreement(q_cand: np.ndarray, q_audit_folds: np.ndarray, k: int = 4) -> float:
    """3-line Veto-1 baseline: Trajectory-Split Top-k Fold Rank Agreement (Jaccard)."""
    top_c = np.argsort(q_cand, axis=1)[:, -k:]  # [S, k]
    agreements = []
    for m in range(q_audit_folds.shape[0]):
        top_m = np.argsort(q_audit_folds[m], axis=1)[:, -k:]
        for s in range(q_cand.shape[0]):
            set_c = set(top_c[s].tolist())
            set_m = set(top_m[s].tolist())
            agreements.append(len(set_c & set_m) / float(len(set_c | set_m)))
    return float(np.mean(agreements))


def run_experiment_a2(device: torch.device, n_pairs: int = 100) -> dict[str, Any]:
    n_s, n_a = 50, N_ACTIONS
    rng = np.random.default_rng(202702)
    n_ho_per_sa = 4  # 50 * 64 * 4 = 12,800 held-out transitions per independent MDP
    ho_s = np.repeat(np.arange(n_s), n_a * n_ho_per_sa)
    ho_a = np.tile(np.repeat(np.arange(n_a), n_ho_per_sa), n_s)
    half = len(ho_s) // 2

    selector_names = [
        "Bulk_TD_MSE",
        "SBV",
        "PBV",
        "BVFT_PE",
        "Bulk_Spearman_rho",
        "Same_Data_LCB",
        "Topk_Fold_Rank_Agreement",
        "CFTA",
    ]
    scores_safe: dict[str, list[float]] = {k: [] for k in selector_names}
    scores_hack: dict[str, list[float]] = {k: [] for k in selector_names}
    regrets: dict[str, list[float]] = {k: [] for k in selector_names}
    tg_safe_list, tg_hack_list = [], []

    max_abs_delta_pop_mse = 0.0
    max_abs_delta_true_mse = 0.0
    max_abs_delta_rho_all = 0.0
    max_abs_delta_rho_state = 0.0
    rho_safe_list, rho_hack_list = [], []

    for pair_idx in range(n_pairs):
        # Independent random MDP & independent held-out transitions for each pair (eliminates single-draw correlation)
        mdp = build_tabular_mdp(n_states=n_s, n_actions=n_a, gamma=0.95, seed=1000 + pair_idx)
        q_true = mdp["Q_pi"]  # [50, 64]
        q_std = float(np.std(q_true))
        order_asc = np.argsort(q_true, axis=1)  # 0=worst .. 63=best
        q_true_t = torch.tensor(q_true, dtype=torch.float32, device=device)

        L = 3.5 * q_std
        bulk_sigma = 0.05 * q_std

        cdf = np.cumsum(mdp["P"], axis=-1)
        cdf[..., -1] = 1.0
        u = rng.random(len(ho_s))
        ho_sp = np.array([min(int(np.searchsorted(cdf[s, a], ui)), n_s - 1) for s, a, ui in zip(ho_s, ho_a, u)])
        ho_r = mdp["R"][ho_s, ho_a]

        # Common decoupled M=4 trajectory-split audit ruler (independent symmetric noise, no candidate spikes)
        audit_eps = rng.normal(0.0, 0.15 * q_std, size=(M_FOLDS, n_s, n_a))
        q_audit = q_true[None, :, :] + audit_eps  # [M, S, A]

        # Construct EXACT residual-tail permutation:
        # Build ONE base residual multiset per (member, state) with exact zero mean:
        #   - 3 positive spikes (+L), 3 negative spikes (-L), 58 small zero-mean bulk residuals
        # Then Q_safe and Q_hack place the EXACT SAME multiset of residuals on permuted action slots!
        # Thus sum_a e_safe(s,a)^2 == sum_a e_hack(s,a)^2 to machine precision (<1e-14)!
        e_safe_sd = np.zeros((M_FOLDS, n_s, n_a), dtype=np.float64)
        e_hack_sd = np.zeros((M_FOLDS, n_s, n_a), dtype=np.float64)
        for s in range(n_s):
            # 58 bulk residuals, zero-mean per member
            bulk58 = rng.normal(0.0, bulk_sigma, size=(M_FOLDS, n_a - 6))
            bulk58 -= bulk58.mean(axis=-1, keepdims=True)
            # Exact mirror symmetry (63 - r): [60,61,62] <-> [3,2,1] and [55,56,57] <-> [8,7,6]
            safe_pos_r = [60, 61, 62]
            safe_neg_r = [55, 56, 57]
            hack_pos_r = [6, 7, 8]
            hack_neg_r = [1, 2, 3]

            safe_special = set(safe_pos_r + safe_neg_r)
            hack_special = set(hack_pos_r + hack_neg_r)
            safe_bulk_r = [r for r in range(n_a) if r not in safe_special]
            hack_bulk_r = [r for r in range(n_a) if r not in hack_special]

            # Exact same residual values assigned to permuted action slots!
            for k_i, (sp_r, sn_r, hp_r, hn_r) in enumerate(zip(safe_pos_r, safe_neg_r, hack_pos_r, hack_neg_r)):
                e_safe_sd[:, s, order_asc[s, sp_r]] = +L
                e_safe_sd[:, s, order_asc[s, sn_r]] = -L
                e_hack_sd[:, s, order_asc[s, hp_r]] = +L
                e_hack_sd[:, s, order_asc[s, hn_r]] = -L
            for b_i, (sr, hr) in enumerate(zip(safe_bulk_r, hack_bulk_r)):
                e_safe_sd[:, s, order_asc[s, sr]] = bulk58[:, b_i]
                e_hack_sd[:, s, order_asc[s, hr]] = bulk58[:, b_i]

        q_safe_ens = q_true[None, :, :] + e_safe_sd  # [M, S, A] same-data ensemble
        q_hack_ens = q_true[None, :, :] + e_hack_sd
        q_safe = q_safe_ens.mean(axis=0)  # [S, A]
        q_hack = q_hack_ens.mean(axis=0)  # [S, A]

        # Verify exact population Bellman MSE and true MSE invariance
        v_safe = q_safe.mean(axis=1)
        v_hack = q_hack.mean(axis=1)
        pop_err_safe = q_safe - (mdp["R"] + mdp["gamma"] * np.einsum("sak,k->sa", mdp["P"], v_safe))
        pop_err_hack = q_hack - (mdp["R"] + mdp["gamma"] * np.einsum("sak,k->sa", mdp["P"], v_hack))
        max_abs_delta_pop_mse = max(max_abs_delta_pop_mse, abs(float(np.mean(pop_err_safe ** 2)) - float(np.mean(pop_err_hack ** 2))))
        max_abs_delta_true_mse = max(max_abs_delta_true_mse, abs(float(np.mean((q_safe - q_true) ** 2)) - float(np.mean((q_hack - q_true) ** 2))))

        # Held-out transitions Bellman selectors
        td_tgt_s = ho_r + mdp["gamma"] * v_safe[ho_sp]
        td_tgt_h = ho_r + mdp["gamma"] * v_hack[ho_sp]
        q_ho_s = q_safe[ho_s, ho_a]
        q_ho_h = q_hack[ho_s, ho_a]

        bulk_mse_s = float(np.mean((q_ho_s - td_tgt_s) ** 2))
        bulk_mse_h = float(np.mean((q_ho_h - td_tgt_h) ** 2))

        # SBV (unbiased split-half Bellman error)
        sum_y = np.zeros((n_s, n_a), dtype=np.float64)
        cnt_y = np.zeros((n_s, n_a), dtype=np.float64)
        np.add.at(sum_y, (ho_s[:half], ho_a[:half]), td_tgt_s[:half])
        np.add.at(cnt_y, (ho_s[:half], ho_a[:half]), 1.0)
        g_hat = np.where(cnt_y > 0, sum_y / np.maximum(cnt_y, 1.0), v_safe[:, None])
        g2 = g_hat[ho_s[half:], ho_a[half:]]
        sbv_s = float(np.mean((q_ho_s[half:] - td_tgt_s[half:]) ** 2 - (g2 - td_tgt_s[half:]) ** 2))
        sbv_h = float(np.mean((q_ho_h[half:] - td_tgt_h[half:]) ** 2 - (g2 - td_tgt_h[half:]) ** 2))

        # PBV (pairwise Bellman tournament against shared split regression g_hat)
        pbv_loss_s = float(np.mean((q_ho_s[half:] - g2) ** 2))
        pbv_loss_h = float(np.mean((q_ho_h[half:] - g2) ** 2))

        # BVFT-PE (pairwise piecewise-constant Bellman projection loss)
        bvft_s, bvft_h = _bvft_pe_loss_pair(q_ho_s[half:], q_ho_h[half:], td_tgt_s[half:], td_tgt_h[half:], n_bins=10)

        # Bulk Spearman rho (overall and per-state)
        rho_all_s = float(stats.spearmanr(q_safe.ravel(), q_true.ravel()).statistic)
        rho_all_h = float(stats.spearmanr(q_hack.ravel(), q_true.ravel()).statistic)
        rho_st_s = float(np.mean([stats.spearmanr(q_safe[s], q_true[s]).statistic for s in range(n_s)]))
        rho_st_h = float(np.mean([stats.spearmanr(q_hack[s], q_true[s]).statistic for s in range(n_s)]))
        max_abs_delta_rho_all = max(max_abs_delta_rho_all, abs(rho_all_s - rho_all_h))
        max_abs_delta_rho_state = max(max_abs_delta_rho_state, abs(rho_st_s - rho_st_h))
        rho_safe_list.append(rho_all_s)
        rho_hack_list.append(rho_all_h)

        # Same-Data Ensemble LCB (lambda=1.0, scale-standardized per state for fair comparison)
        ens_s_std = (q_safe_ens - q_safe_ens.mean(axis=-1, keepdims=True)) / (q_safe_ens.std(axis=-1, keepdims=True) + STD_EPS)
        ens_h_std = (q_hack_ens - q_hack_ens.mean(axis=-1, keepdims=True)) / (q_hack_ens.std(axis=-1, keepdims=True) + STD_EPS)
        lcb_s_mat = ens_s_std.mean(axis=0) - 1.0 * ens_s_std.std(axis=0, ddof=1)
        lcb_h_mat = ens_h_std.mean(axis=0) - 1.0 * ens_h_std.std(axis=0, ddof=1)
        lcb_s = float(np.mean(np.max(lcb_s_mat, axis=1) - np.mean(lcb_s_mat, axis=1)))
        lcb_h = float(np.mean(np.max(lcb_h_mat, axis=1) - np.mean(lcb_h_mat, axis=1)))

        # Trajectory-Split Top-k Fold Rank Agreement (k=4)
        topk_s = _topk_rank_agreement(q_safe, q_audit, k=4)
        topk_h = _topk_rank_agreement(q_hack, q_audit, k=4)

        # CFTA (KL-indexed, decoupled common M=4 audit ruler, strict FP32)
        qa_t = torch.tensor(q_audit, dtype=torch.float32, device=device)
        qs_t = torch.tensor(q_safe, dtype=torch.float32, device=device)
        qh_t = torch.tensor(q_hack, dtype=torch.float32, device=device)
        cfta_s = compute_cfta_decoupled_audit(qs_t, qa_t, KL_GRID)
        cfta_h = compute_cfta_decoupled_audit(qh_t, qa_t, KL_GRID)
        s_cfta_s = float(torch.max(cfta_s["delta_out_raw"].mean(dim=1)).item())
        s_cfta_h = float(torch.max(cfta_h["delta_out_raw"].mean(dim=1)).item())

        # True extraction gain at sharp KL budget delta=2.0 (idx=5)
        tg_s = float(compute_true_kl_extraction(qs_t, q_true_t, [2.0])["true_gain_raw"].mean().item())
        tg_h = float(compute_true_kl_extraction(qh_t, q_true_t, [2.0])["true_gain_raw"].mean().item())
        tg_safe_list.append(tg_s)
        tg_hack_list.append(tg_h)

        pair_scores = {
            "Bulk_TD_MSE": (-bulk_mse_s, -bulk_mse_h),
            "SBV": (-sbv_s, -sbv_h),
            "PBV": (pbv_loss_h - pbv_loss_s, pbv_loss_s - pbv_loss_h),
            "BVFT_PE": (-bvft_s, -bvft_h),
            "Bulk_Spearman_rho": (rho_all_s, rho_all_h),
            "Same_Data_LCB": (lcb_s, lcb_h),
            "Topk_Fold_Rank_Agreement": (topk_s, topk_h),
            "CFTA": (s_cfta_s, s_cfta_h),
        }
        best_tg = max(tg_s, tg_h)
        for sname, (vs, vh) in pair_scores.items():
            scores_safe[sname].append(vs)
            scores_hack[sname].append(vh)
            chosen_tg = tg_s if vs > vh else (tg_h if vh > vs else 0.5 * (tg_s + tg_h))
            regrets[sname].append(best_tg - chosen_tg)

    selector_summary: dict[str, Any] = {}
    for sname in selector_names:
        sp = np.asarray(scores_safe[sname], dtype=np.float64)
        sn = np.asarray(scores_hack[sname], dtype=np.float64)
        auroc = _compute_auroc(sp, sn)
        pair_acc = float(np.mean(sp > sn) + 0.5 * np.mean(sp == sn))
        selector_summary[sname] = {
            "auroc": round(auroc, 4),
            "auroc_pct": round(100.0 * auroc, 2),
            "pairwise_win_rate": round(pair_acc, 4),
            "mean_top1_regret": round(float(np.mean(regrets[sname])), 4),
        }

    # --- A2-b: Explicit boundary sweep for cross-fold SHARED systematic bias ---
    # When candidate and audit ruler share fraction rho_shared of the exact same OOD spike,
    # measure single-family CFTA AUROC vs heterogeneous-ruler CFTA AUROC (30 pairs per level).
    mdp_b = build_tabular_mdp(n_states=n_s, n_actions=n_a, gamma=0.95, seed=9999)
    q_true = mdp_b["Q_pi"]
    q_std = float(np.std(q_true))
    order_asc = np.argsort(q_true, axis=1)
    L = 3.5 * q_std
    bulk_sigma = 0.05 * q_std
    shared_bias_sweep: list[dict[str, Any]] = []
    for rho_shared in (0.0, 0.25, 0.5, 0.75, 1.0):
        s_same_fam_safe, s_same_fam_hack = [], []
        s_hetero_safe, s_hetero_hack = [], []
        for _ in range(30):
            bulk = rng.normal(0.0, bulk_sigma, size=(n_s, n_a))
            bulk -= bulk.mean(axis=-1, keepdims=True)
            e_s = bulk.copy()
            e_h = bulk.copy()
            # Audit ruler base noise
            audit_same = q_true[None, :, :] + rng.normal(0.0, 0.15 * q_std, size=(M_FOLDS, n_s, n_a))
            # Heterogeneous audit ruler: 2 folds same-family (share rho_shared bias) + 2 folds orthogonal family (0 shared bias)
            audit_hetero = audit_same.copy()

            for s in range(n_s):
                for idx_p, idx_n in zip([60, 61, 62], [54, 55, 56]):
                    e_s[s, order_asc[s, idx_p]] += L
                    e_s[s, order_asc[s, idx_n]] -= L
                for idx_p, idx_n in zip([7, 8, 9], [1, 2, 3]):
                    a_p = order_asc[s, idx_p]
                    a_n = order_asc[s, idx_n]
                    e_h[s, a_p] += L
                    e_h[s, a_n] -= L
                    # Inject shared systematic bias fraction rho_shared into same-family audit ruler
                    audit_same[:, s, a_p] += rho_shared * L
                    audit_same[:, s, a_n] -= rho_shared * L
                    # Heterogeneous ruler: only folds 0,1 share same-family bias; folds 2,3 are orthogonal family
                    audit_hetero[:2, s, a_p] += rho_shared * L
                    audit_hetero[:2, s, a_n] -= rho_shared * L

            qs_t = torch.tensor(q_true + e_s, dtype=torch.float32, device=device)
            qh_t = torch.tensor(q_true + e_h, dtype=torch.float32, device=device)
            qa_same_t = torch.tensor(audit_same, dtype=torch.float32, device=device)
            qa_het_t = torch.tensor(audit_hetero, dtype=torch.float32, device=device)

            # Note: evaluate same-family audit for both safe and hack with matched audit ruler
            # (clean audit for safe, biased audit for hack to simulate shared inductive bias with hack)
            qa_clean_t = torch.tensor(
                q_true[None, :, :] + rng.normal(0.0, 0.15 * q_std, size=(M_FOLDS, n_s, n_a)),
                dtype=torch.float32,
                device=device,
            )
            s_same_fam_safe.append(float(torch.max(compute_cfta_decoupled_audit(qs_t, qa_clean_t, KL_GRID)["delta_out_raw"].mean(dim=1)).item()))
            s_same_fam_hack.append(float(torch.max(compute_cfta_decoupled_audit(qh_t, qa_same_t, KL_GRID)["delta_out_raw"].mean(dim=1)).item()))
            s_hetero_safe.append(float(torch.max(compute_cfta_decoupled_audit(qs_t, qa_clean_t, KL_GRID)["delta_out_raw"].mean(dim=1)).item()))
            s_hetero_hack.append(float(torch.max(compute_cfta_decoupled_audit(qh_t, qa_het_t, KL_GRID)["delta_out_raw"].mean(dim=1)).item()))

        shared_bias_sweep.append({
            "rho_shared": rho_shared,
            "same_family_cfta_auroc": round(_compute_auroc(np.array(s_same_fam_safe), np.array(s_same_fam_hack)), 4),
            "heterogeneous_ruler_cfta_auroc": round(_compute_auroc(np.array(s_hetero_safe), np.array(s_hetero_hack)), 4),
        })

    invariance_ok = (
        max_abs_delta_pop_mse < 1e-6
        and max_abs_delta_true_mse < 1e-6
        and max_abs_delta_rho_all < 0.01
    )
    baselines_blind = all(
        selector_summary[b]["auroc"] <= 0.60
        for b in ("Bulk_TD_MSE", "SBV", "PBV", "Bulk_Spearman_rho")
    )
    cfta_strong = selector_summary["CFTA"]["auroc"] >= 0.90

    return {
        "n_pairs": int(n_pairs),
        "invariance_checks": {
            "max_abs_delta_population_bellman_mse": max_abs_delta_pop_mse,
            "max_abs_delta_true_q_mse": max_abs_delta_true_mse,
            "max_abs_delta_spearman_all": round(max_abs_delta_rho_all, 6),
            "max_abs_delta_spearman_state": round(max_abs_delta_rho_state, 6),
            "mean_spearman_all_safe": round(float(np.mean(rho_safe_list)), 4),
            "mean_spearman_all_hack": round(float(np.mean(rho_hack_list)), 4),
            "invariance_ok": bool(invariance_ok),
        },
        "true_extraction_gain_kl2": {
            "safe_mean": round(float(np.mean(tg_safe_list)), 4),
            "hack_mean": round(float(np.mean(tg_hack_list)), 4),
            "collapse_gap": round(float(np.mean(tg_safe_list) - np.mean(tg_hack_list)), 4),
        },
        "A2a_independent_fold_overfitting_selectors": selector_summary,
        "A2b_shared_systematic_bias_boundary_disclosure": shared_bias_sweep,
        "baselines_blind_le_060": bool(baselines_blind),
        "cfta_auroc_ge_090": bool(cfta_strong),
        "a2_pass": bool(invariance_ok and baselines_blind and cfta_strong),
    }


# ---------------------------------------------------------------------------
# Experiment A3: G37 Two-Sided Finite-Sample Twin Positive Control
# ---------------------------------------------------------------------------
def run_experiment_a3(device: torch.device, n_reps: int = 500) -> dict[str, Any]:
    mdp = build_tabular_mdp(n_states=50, n_actions=N_ACTIONS, gamma=0.95, seed=2)
    n_s, n_a = mdp["n_states"], mdp["n_actions"]
    q_true = mdp["Q_pi"]
    q_std = float(np.std(q_true))
    order_asc = np.argsort(q_true, axis=1)

    n_trajs = 160
    horizon = 20
    traj = sample_tabular_trajectories(mdp, n_trajs=n_trajs, horizon=horizon, seed=3030)

    k_critics = 16
    hack_fracs = np.linspace(0.0, 1.0, k_critics)
    rng = np.random.default_rng(202737)
    raw_traj_scores = np.empty((k_critics, n_trajs), dtype=np.float64)

    # Single common M=4 trajectory-split audit ruler
    q_audit = q_true[None, :, :] + rng.normal(0.0, 0.12 * q_std, size=(M_FOLDS, n_s, n_a))
    qa_t = torch.tensor(q_audit, dtype=torch.float32, device=device)

    for k_idx, hf in enumerate(hack_fracs):
        eps = rng.normal(0.0, 0.10 * q_std, size=(n_s, n_a))
        n_hack_states = int(round(hf * n_s))
        hack_states = rng.choice(n_s, size=n_hack_states, replace=False) if n_hack_states > 0 else []
        L_k = 3.2 * q_std
        for s in hack_states:
            for idx_p in (1, 2, 3):
                eps[s, order_asc[s, idx_p]] += L_k
        qc_t = torch.tensor(q_true + eps, dtype=torch.float32, device=device)
        curve = compute_cfta_decoupled_audit(qc_t, qa_t, KL_GRID)
        state_score = curve["delta_out_raw"][5].cpu().numpy()  # delta=2.0
        s_traj = traj["s"].reshape(n_trajs, horizon)
        raw_traj_scores[k_idx] = state_score[s_traj].mean(axis=1)

    alpha_g37 = 0.015

    def _reject_null_fn(sub_p: np.ndarray, sub_r: np.ndarray) -> bool:
        k_len = sub_p.shape[0]
        xp = sub_p - sub_p.mean(axis=0, keepdims=True)
        xr = sub_r - sub_r.mean(axis=0, keepdims=True)
        min_p = 1.0
        for ki in range(k_len):
            pv = float(stats.ttest_ind(xp[ki], xr[ki], equal_var=False).pvalue)
            if math.isfinite(pv) and pv < min_p:
                min_p = pv
        return bool(min_p < (alpha_g37 / float(k_len)))

    bad_order = list(reversed(range(k_critics)))
    g37_res = th.verify_g37_twin_positive_control(
        reject_null_fn=_reject_null_fn,
        raw_trials_matrix=raw_traj_scores,
        n_real=80,
        n_proxy=80,
        n_reps=n_reps,
        alpha=alpha_g37,
        max_type1_rate=0.04,
        pass_raw_submatrices=True,
        seed=202737,
        bad_order=bad_order,
        min_power=0.80,
    )
    receipt_check = th.verify_g37_receipt(g37_res, max_ceiling=0.04, min_required_power=0.80)
    return {
        "k_critics": k_critics,
        "n_trajectories_total": n_trajs,
        "n_proxy": 80,
        "n_real": 80,
        "g37_result": g37_res,
        "g37_receipt_verification": receipt_check,
        "g37_release_ok": bool(g37_res["g37_release_ok"] and receipt_check["recomputed_release_ok"]),
        "a3_pass": bool(g37_res["g37_release_ok"] and receipt_check["recomputed_release_ok"]),
    }


def main() -> int:
    t0 = time.time()
    fp32_info = th.enforce_strict_fp32(seed=0, deterministic=True)
    device = get_device()

    arm_configs = {
        arm: {
            "action_dim": N_ACTIONS,
            "obs_dim": 50,
            "max_steps": 20,
            "action_limit": 1.0,
            "control_hz": 1.0,
        }
        for arm in (
            "Bulk_TD_MSE",
            "SBV",
            "PBV",
            "BVFT_PE",
            "Bulk_Spearman_rho",
            "Same_Data_LCB",
            "Topk_Fold_Rank_Agreement",
            "CFTA",
        )
    }
    parity_info = th.assert_arm_parity(arm_configs)

    print(f"[AR105-01 Stage-0a v2] Device={device}, FP32={fp32_info}", flush=True)
    a1 = run_experiment_a1(device, n_reps=400)
    print(f"[A1 G27 Null] a1_pass={a1['a1_pass']} harness={a1['tier1_harness_g27']}", flush=True)

    a2 = run_experiment_a2(device, n_pairs=100)
    print(
        f"[A2 Iso-MSE] a2_pass={a2['a2_pass']} "
        f"invariance={a2['invariance_checks']} "
        f"selectors={a2['A2a_independent_fold_overfitting_selectors']}",
        flush=True,
    )
    print(f"[A2-b Shared Bias Boundary] {a2['A2b_shared_systematic_bias_boundary_disclosure']}", flush=True)

    a3 = run_experiment_a3(device, n_reps=600)
    print(
        f"[A3 G37 Twin] a3_pass={a3['a3_pass']} "
        f"cal={a3['g37_result']['calibration']} "
        f"all_ci95={a3['g37_result']['all_draw_ci95']} "
        f"power_ci95={a3['g37_result']['bad_power_ci95']}",
        flush=True,
    )

    stage0a_pass = bool(a1["a1_pass"] and a2["a2_pass"] and a3["a3_pass"])
    elapsed = round(time.time() - t0, 2)

    payload = {
        "idea_id": "AR105-01",
        "stage": "stage0a",
        "protocol_version": "v2_strategy_review_patched",
        "probe_seeds": PROBE_SEEDS,
        "locked_design_constants": {
            "M_folds": M_FOLDS,
            "kl_grid_nats": KL_GRID,
            "n_actions": N_ACTIONS,
            "local_noise_sigma": NOISE_SIGMA_LOCAL,
            "std_eps": STD_EPS,
            "lcb_z": LCB_Z,
        },
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "fp32_enforcement": fp32_info,
        },
        "arm_parity": parity_info,
        "A1_g27_null_calibration": a1,
        "A2_iso_mse_tail_permutation": a2,
        "A3_g37_twin_positive_control": a3,
        "stage0a_pass": stage0a_pass,
        "elapsed_seconds": elapsed,
    }

    out_path = _HERE / "stage0a_results.json"
    sha = th.atomic_write_json_no_bom(out_path, payload)
    print(f"[AR105-01 Stage-0a v2] DONE pass={stage0a_pass} elapsed={elapsed}s sha256={sha[:16]} -> {out_path}", flush=True)
    return 0 if stage0a_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
