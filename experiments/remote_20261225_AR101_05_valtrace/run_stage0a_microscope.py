"""Stage-0a: 4-Regime Analytical Off-Policy Multi-Step Microscope (Post-Review Surgical Revision).

Strictly FP32 (allow_tf32=False), probe_seeds=[101, 202] (disjoint from holdout_seeds=[1001..1005]).
Incorporates all external-review (HOLD) P0/P1 surgical revisions:
  - Strictly independent gate/bootstrap action sampling (a_tilde_gate perp a_tilde_boot)
  - Anti-sparse-reward bandwidth tau_t = beta * max(EMA(RMS(delta^(1))), tau_min)
  - Mandatory new steelmen: HQL-Hard-1L, HQL-Soft-1L (2611.10987), SAC-lambda-R (2611.05666),
    LQL/LBQL max(y_1, y_n) (2605.05812 / 2006.07442)
  - Head-to-head 4-way gate shape duel across all regimes to lock ONE single Ours gate before Stage-0b:
      * valtrace_cauchy_2sided      (w'(0)=0 smooth, 2-sided)
      * valtrace_rational_2sided    (2-sided)
      * valtrace_cauchy_1sided_neg  (w'(0)=0 smooth, preserves A_hat > 0 good offline data)
      * valtrace_rational_1sided_neg (preserves A_hat > 0 good offline data)
  - Regime 3B (Superior-Offline A_hat >> 0 + Toxic A_hat << 0) specifically testing 2-sided vs 1-sided vs HQL
  - Regime 5 Diagnostic: Contiguous-segment DEFF (B=256,m=8 vs B=512,m=4 vs i.i.d.) + C51 non-negativity TV error
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
COMMON_DIR = REPO_ROOT / "experiments" / "common"
for _p in (str(EXP_DIR), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness  # noqa: E402
from valtrace import (  # noqa: E402
    TwinC51CriticMLP,
    TwinCriticMLP,
    ValTraceBandwidth,
    c51_project_single,
    compute_comparator_from_segments,
    compute_gate_weights,
    compute_valtrace_from_segments,
    expectile_loss,
    hql_signed_control_variate_c51,
    valtrace_c51_convex_mixture,
)


VALTRACE_AND_HQL_GATE_MAP = {
    "valtrace_cauchy_2sided": "cauchy_2sided",
    "valtrace_rational_2sided": "rational_2sided",
    "valtrace_cauchy_1sided_neg": "cauchy_1sided_neg",
    "valtrace_rational_1sided_neg": "rational_1sided_neg",
    "valtrace_gaussian_2sided": "gaussian_2sided",
    "hql_hard_1l": "hql_hard_1l",
    "hql_soft_1l": "hql_soft_1l",
}


class ExactLQRTask:
    """Discounted continuous-state, continuous-action LQR MDP with exact closed-form Q^pi."""

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Q_r: np.ndarray,
        R_r: np.ndarray,
        K: np.ndarray,
        sigma_pi: float,
        sigma_xi: float,
        sigma_r: float = 0.0,
        r_offset: float = 2.0,
        gamma: float = 0.99,
    ) -> None:
        self.A = np.asarray(A, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)
        self.Q_r = np.asarray(Q_r, dtype=np.float64)
        self.R_r = np.asarray(R_r, dtype=np.float64)
        self.K = np.asarray(K, dtype=np.float64)
        self.d_s = self.A.shape[0]
        self.d_a = self.B.shape[1]
        self.sigma_pi = float(sigma_pi)
        self.sigma_xi = float(sigma_xi)
        self.sigma_r = float(sigma_r)
        self.r_offset = float(r_offset)
        self.gamma = float(gamma)

        A_pi = self.A - self.B @ self.K
        eigs = np.abs(np.linalg.eigvals(A_pi))
        assert math.sqrt(self.gamma) * float(np.max(eigs)) < 0.999, f"Unstable A_pi: rho={np.max(eigs)}"
        Q_eff = self.Q_r + self.K.T @ self.R_r @ self.K
        self.P = solve_discrete_lyapunov(math.sqrt(self.gamma) * A_pi.T, Q_eff)
        self.P = 0.5 * (self.P + self.P.T)
        res = float(np.max(np.abs(self.P - (Q_eff + self.gamma * A_pi.T @ self.P @ A_pi))))
        assert res < 1e-9, f"Lyapunov residual too high: {res}"

        noise_cost = (self.sigma_pi ** 2) * float(
            np.trace(self.R_r + self.gamma * self.B.T @ self.P @ self.B)
        ) + self.gamma * (self.sigma_xi ** 2) * float(np.trace(self.P))
        self.c0 = (self.r_offset - noise_cost) / (1.0 - self.gamma)

    def v_pi(self, s: np.ndarray) -> np.ndarray:
        s64 = np.asarray(s, dtype=np.float64)
        quad = np.einsum("...i,ij,...j->...", s64, self.P, s64)
        return (-quad + self.c0).astype(np.float32)

    def q_pi(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        s64 = np.asarray(s, dtype=np.float64)
        a64 = np.asarray(a, dtype=np.float64)
        s_next_mean = s64 @ self.A.T + a64 @ self.B.T
        r_mean = (
            self.r_offset
            - np.einsum("...i,ij,...j->...", s64, self.Q_r, s64)
            - np.einsum("...i,ij,...j->...", a64, self.R_r, a64)
        )
        v_next_exp = (
            -np.einsum("...i,ij,...j->...", s_next_mean, self.P, s_next_mean)
            - (self.sigma_xi ** 2) * float(np.trace(self.P))
            + self.c0
        )
        return (r_mean + self.gamma * v_next_exp).astype(np.float32)

    def adv_pi(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        return self.q_pi(s, a) - self.v_pi(s)


def make_lqr_matrices(
    d_s: int,
    d_a: int,
    n_active: int,
    r_weak: float,
    r_active: float = 0.5,
    b_scale: float = 0.25,
    k_gain: float = 0.45,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    skew = rng.normal(0.0, 0.04, size=(d_s, d_s))
    skew = 0.5 * (skew - skew.T)
    A = 0.90 * np.eye(d_s) + skew

    B = np.zeros((d_s, d_a), dtype=np.float64)
    for j in range(n_active):
        B[j % d_s, j] = b_scale
        B[(j + 1) % d_s, j] = 0.5 * b_scale
    if r_weak > 0.0 and d_a > n_active:
        for j in range(n_active, d_a):
            B[j % d_s, j] = 0.01

    Q_r = 0.15 * np.eye(d_s)
    R_r = np.zeros((d_a, d_a), dtype=np.float64)
    for j in range(n_active):
        R_r[j, j] = r_active
    for j in range(n_active, d_a):
        R_r[j, j] = r_weak

    K = np.zeros((d_a, d_s), dtype=np.float64)
    for j in range(n_active):
        K[j, j % d_s] = k_gain
        K[j, (j + 1) % d_s] = 0.33 * k_gain
    return A, B, Q_r, R_r, K


def build_offline_segment_dataset(
    task: ExactLQRTask,
    n_episodes: int,
    ep_len: int,
    regime: str,
    n_active: int,
    seed: int,
    K_expert: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Roll out exact episodes under regime-specific behavior policy mu with exact joint log-density ratios."""
    rng = np.random.default_rng(seed)
    d_s, d_a = task.d_s, task.d_a
    sigma_pi = task.sigma_pi

    s_all = np.zeros((n_episodes, ep_len, d_s), dtype=np.float32)
    a_all = np.zeros((n_episodes, ep_len, d_a), dtype=np.float32)
    r_all = np.zeros((n_episodes, ep_len), dtype=np.float32)
    sn_all = np.zeros((n_episodes, ep_len, d_s), dtype=np.float32)
    term_all = np.zeros((n_episodes, ep_len), dtype=np.float32)
    ep_done_all = np.zeros((n_episodes, ep_len), dtype=np.float32)
    age_all = np.zeros((n_episodes, ep_len), dtype=np.float32)
    log_rho_all = np.zeros((n_episodes, ep_len), dtype=np.float32)
    is_toxic_all = np.zeros((n_episodes, ep_len), dtype=np.float32)
    true_adv_all = np.zeros((n_episodes, ep_len), dtype=np.float32)

    if regime == "regime1":
        p_clean = 0.70
        delta_clean = np.zeros(d_a, dtype=np.float64)
        if d_a > n_active:
            delta_clean[n_active:] = 0.45
        else:
            delta_clean[:] = 0.15
        delta_toxic = np.zeros(d_a, dtype=np.float64)
        delta_toxic[:n_active] = 4.5
    elif regime == "regime2":
        p_clean = 0.70
        delta_clean = np.zeros(d_a, dtype=np.float64)
        delta_clean[n_active:] = 2.0
        delta_toxic = np.zeros(d_a, dtype=np.float64)
        delta_toxic[:n_active] = 0.85
    elif regime == "regime3a":
        p_clean = 0.50
        delta_clean = np.zeros(d_a, dtype=np.float64)
        delta_clean[n_active:] = 1.4
        delta_toxic = np.zeros(d_a, dtype=np.float64)
        delta_toxic[:n_active] = 1.6
    elif regime == "regime3b_superior_offline":
        # 50% superior expert offline trajectories (A^pi >> 0 over noisy/suboptimal current pi!)
        # + 50% toxic trajectories (A^pi << 0), all equal age 50,000!
        p_clean = 0.50
        delta_clean = np.zeros(d_a, dtype=np.float64)
        delta_toxic = np.zeros(d_a, dtype=np.float64)
        delta_toxic[:n_active] = 1.8
    elif regime == "regime4":
        p_clean = 1.00
        delta_clean = np.zeros(d_a, dtype=np.float64)
        delta_toxic = np.zeros(d_a, dtype=np.float64)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    def gauss_log_prob_sum(a_vec: np.ndarray, mean_vec: np.ndarray, sig: float) -> float:
        diff = (a_vec - mean_vec) / sig
        return float(-0.5 * np.sum(diff ** 2 + 2.0 * math.log(sig) + math.log(2.0 * math.pi)))

    for ep in range(n_episodes):
        is_toxic = (regime != "regime4") and (rng.random() >= p_clean)
        s = rng.normal(0.0, 0.7, size=(d_s,)).astype(np.float64)

        if regime in ("regime3a", "regime3b_superior_offline"):
            ep_age = 50000.0
        elif regime == "regime4":
            ep_age = 0.0
        else:
            ep_age = float(rng.uniform(5000.0, 20000.0))

        for t in range(ep_len):
            mu_pi = -(task.K @ s)
            if is_toxic:
                sign = 1.0 if ((ep + t) % 2 == 0) else -1.0
                mean_mu = mu_pi + sign * delta_toxic
                sig_mu = sigma_pi
            elif regime == "regime3b_superior_offline" and K_expert is not None:
                # Expert offline policy takes lower-cost, higher-value actions (A^pi > 0!)
                mean_mu = -(K_expert @ s)
                sig_mu = 0.10
            else:
                mean_mu = mu_pi + delta_clean
                sig_mu = sigma_pi

            a = mean_mu + rng.normal(0.0, sig_mu, size=(d_a,))
            r_clean = task.r_offset - float(s @ task.Q_r @ s) - float(a @ task.R_r @ a)
            r = r_clean + (float(rng.normal(0.0, task.sigma_r)) if task.sigma_r > 0.0 else 0.0)
            s_next = np.clip(task.A @ s + task.B @ a + rng.normal(0.0, task.sigma_xi, size=(d_s,)), -25.0, 25.0)

            lp_pi = gauss_log_prob_sum(a, mu_pi, sigma_pi)
            lp_mu = gauss_log_prob_sum(a, mean_mu, sig_mu)

            s_all[ep, t] = s.astype(np.float32)
            a_all[ep, t] = a.astype(np.float32)
            r_all[ep, t] = float(r)
            sn_all[ep, t] = s_next.astype(np.float32)
            term_all[ep, t] = 0.0
            ep_done_all[ep, t] = 1.0 if (t == ep_len - 1) else 0.0
            age_all[ep, t] = ep_age
            log_rho_all[ep, t] = lp_pi - lp_mu
            is_toxic_all[ep, t] = 1.0 if is_toxic else 0.0
            true_adv_all[ep, t] = float(task.adv_pi(s[None, :], a[None, :])[0])
            s = s_next

    return {
        "s": s_all,
        "a": a_all,
        "r": r_all,
        "s_next": sn_all,
        "term": term_all,
        "ep_done": ep_done_all,
        "age": age_all,
        "log_rho": log_rho_all,
        "is_toxic": is_toxic_all,
        "true_adv": true_adv_all,
    }


def make_eval_grid(task: ExactLQRTask, n_eval: int = 2048, seed: int = 999) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    s_list, a_list = [], []
    n_ep = max(n_eval // 32, 1)
    for _ in range(n_ep):
        s = rng.normal(0.0, 0.7, size=(task.d_s,))
        for _t in range(32):
            a = -(task.K @ s) + rng.normal(0.0, task.sigma_pi, size=(task.d_a,))
            s_list.append(s.copy())
            a_list.append(a.copy())
            s = task.A @ s + task.B @ a + rng.normal(0.0, task.sigma_xi, size=(task.d_s,))
    s_eval = np.asarray(s_list[:n_eval], dtype=np.float32)
    a_eval = np.asarray(a_list[:n_eval], dtype=np.float32)
    return s_eval, a_eval, task.q_pi(s_eval, a_eval)


def train_and_evaluate_arm(
    arm: str,
    task: ExactLQRTask,
    dataset: dict[str, np.ndarray],
    s_eval_t: torch.Tensor,
    a_eval_t: torch.Tensor,
    q_true_t: torch.Tensor,
    device: torch.device,
    seed: int,
    n_steps: int = 1200,
    batch_size: int = 256,
    m: int = 8,
    n: int = 5,
    lr: float = 1e-3,
    tau_ema: float = 0.035,
    eval_every: int = 400,
    iid_sampling: bool = False,
) -> dict[str, Any]:
    """Train a single neural critic arm with strictly independent a_tilde_gate perp a_tilde_boot."""
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    rng = np.random.default_rng(seed + 17)

    hidden_dim = 2048 if arm.startswith("wide_h2048") else 1024
    critic = TwinCriticMLP(task.d_s, task.d_a, hidden_dim=hidden_dim).to(device)
    target_critic = TwinCriticMLP(task.d_s, task.d_a, hidden_dim=hidden_dim).to(device)
    target_critic.load_state_dict(critic.state_dict())
    opt = torch.optim.Adam(critic.parameters(), lr=lr)
    c_params = list(critic.parameters())
    t_params = list(target_critic.parameters())

    s_buf = torch.as_tensor(dataset["s"], device=device, dtype=torch.float32)
    a_buf = torch.as_tensor(dataset["a"], device=device, dtype=torch.float32)
    r_buf = torch.as_tensor(dataset["r"], device=device, dtype=torch.float32)
    sn_buf = torch.as_tensor(dataset["s_next"], device=device, dtype=torch.float32)
    term_buf = torch.as_tensor(dataset["term"], device=device, dtype=torch.float32)
    ep_done_buf = torch.as_tensor(dataset["ep_done"], device=device, dtype=torch.float32)
    age_buf = torch.as_tensor(dataset["age"], device=device, dtype=torch.float32)
    log_rho_buf = torch.as_tensor(dataset["log_rho"], device=device, dtype=torch.float32)
    toxic_buf = torch.as_tensor(dataset["is_toxic"], device=device, dtype=torch.float32)

    K_t = torch.as_tensor(task.K, device=device, dtype=torch.float32)
    n_ep, ep_len = s_buf.shape[0], s_buf.shape[1]
    eff_m = 1 if iid_sampling else m
    L_seg = eff_m + n - 1
    M = batch_size // eff_m
    max_start = ep_len - L_seg
    assert max_start >= 1

    bw = ValTraceBandwidth(gamma=task.gamma, beta=1.0, tau_min=1e-4, ema_decay=0.99)
    q_var = float(torch.var(q_true_t).item())
    curve = []
    e_eff_clean_hist, e_eff_toxic_hist = [], []
    w_clean_hist, w_toxic_hist = [], []
    target_osc_hist = []
    prev_eval_pred = None
    diverged = False

    is_gate_arm = arm in VALTRACE_AND_HQL_GATE_MAP
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        ep_idx = torch.as_tensor(rng.integers(0, n_ep, size=M), device=device, dtype=torch.long)
        st_idx = torch.as_tensor(rng.integers(0, max_start + 1, size=M), device=device, dtype=torch.long)
        t_idx = st_idx.unsqueeze(1) + torch.arange(L_seg, device=device, dtype=torch.long).unsqueeze(0)
        ep_grid = ep_idx.unsqueeze(1).expand_as(t_idx)

        s_seg = s_buf[ep_grid, t_idx]
        a_seg = a_buf[ep_grid, t_idx]
        r_seg = r_buf[ep_grid, t_idx]
        sn_seg = sn_buf[ep_grid, t_idx]
        term_seg = term_buf[ep_grid, t_idx]
        ep_done_seg = ep_done_buf[ep_grid, t_idx]
        age_seg = age_buf[ep_grid, t_idx]
        log_rho_seg = log_rho_buf[ep_grid, t_idx]
        toxic_seg = toxic_buf[ep_grid, t_idx]

        s_anchor = s_seg[:, :eff_m].reshape(batch_size, task.d_s)
        a_anchor = a_seg[:, :eff_m].reshape(batch_size, task.d_a)
        log_diag = step > int(0.8 * n_steps) or (step % eval_every == 0) or (step == n_steps)

        with torch.no_grad():
            eval_net = critic if tau_ema >= 1.0 else target_critic
            sn_flat = sn_seg.reshape(M * L_seg, task.d_s)
            a_pi_mean_flat = -(sn_flat @ K_t.T)
            a_boot_flat = a_pi_mean_flat + torch.randn_like(a_pi_mean_flat) * task.sigma_pi

            if is_gate_arm:
                # Strictly independent a_tilde_gate perp a_tilde_boot (P0-2 fix!)
                sn_h = sn_seg[:, :-1].reshape(M * (L_seg - 1), task.d_s)
                a_gate_mean = -(sn_h @ K_t.T)
                a_gate_flat = a_gate_mean + torch.randn_like(a_gate_mean) * task.sigma_pi
                a_hist_flat = a_seg[:, 1:].reshape(M * (L_seg - 1), task.d_a)

                q_all = eval_net.q_min(
                    torch.cat([sn_flat, sn_h, sn_h], dim=0),
                    torch.cat([a_boot_flat, a_gate_flat, a_hist_flat], dim=0),
                )
                n1 = M * L_seg
                n2 = M * (L_seg - 1)
                q_boot_seg = q_all[:n1].reshape(M, L_seg)
                q_gate_seg = q_all[n1 : n1 + n2].reshape(M, L_seg - 1)
                q_hist_seg = q_all[n1 + n2 :].reshape(M, L_seg - 1)

                q_curr_anchor = critic.q_min(s_anchor, a_anchor)
                td1_tgt_anchor = (
                    r_seg[:, :eff_m].reshape(batch_size)
                    + task.gamma * (1.0 - term_seg[:, :eff_m].reshape(batch_size)) * q_boot_seg[:, :eff_m].reshape(batch_size)
                )
                tau_t = bw.update(td1_tgt_anchor - q_curr_anchor, q_boot_seg[:, :eff_m].reshape(batch_size))

                out = compute_valtrace_from_segments(
                    r_seg=r_seg,
                    term_seg=term_seg,
                    ep_done_seg=ep_done_seg,
                    v_bar_boot_next_seg=q_boot_seg,
                    q_bar_hist_next_seg=q_hist_seg,
                    q_bar_pi_gate_next_seg=q_gate_seg,
                    ent_bonus_boot_next_seg=None,
                    tau=tau_t,
                    m=eff_m,
                    n=n,
                    gamma=task.gamma,
                    gate_type=VALTRACE_AND_HQL_GATE_MAP[arm],
                    return_diagnostics=log_diag,
                )
            else:
                q_boot_seg = eval_net.q_min(sn_flat, a_boot_flat).reshape(M, L_seg)
                a_hist_next = torch.cat([a_seg[:, 1:], a_seg[:, -1:]], dim=1)
                a_pi_mean_seg = a_pi_mean_flat.reshape(M, L_seg, task.d_a)
                act_dist_sq_next = torch.mean((a_hist_next - a_pi_mean_seg) ** 2, dim=-1)
                age_next = torch.cat([age_seg[:, 1:], age_seg[:, -1:]], dim=1)
                log_rho_next = torch.cat([log_rho_seg[:, 1:], log_rho_seg[:, -1:]], dim=1)
                out = compute_comparator_from_segments(
                    arm=arm,
                    r_seg=r_seg,
                    term_seg=term_seg,
                    ep_done_seg=ep_done_seg,
                    v_bar_next_seg=q_boot_seg,
                    ent_bonus_next_seg=None,
                    m=eff_m,
                    n=n,
                    gamma=task.gamma,
                    act_dist_sq_next_seg=act_dist_sq_next,
                    age_next_seg=age_next,
                    log_rho_next_seg=log_rho_next,
                    step_frac=float(step - 1) / max(n_steps - 1, 1),
                    act_dist_beta=1.0,
                    age_tau=5000.0,
                    retrace_lambda=1.0,
                )
            target = out["target"]

        q1, q2 = critic(s_anchor, a_anchor)
        if arm == "enq_n5":
            loss = expectile_loss(q1, target, expectile=0.7) + expectile_loss(q2, target, expectile=0.7)
        else:
            loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)

        if not torch.isfinite(loss):
            diverged = True
            break

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        opt.step()

        with torch.no_grad():
            if tau_ema >= 1.0:
                target_critic.load_state_dict(critic.state_dict())
            else:
                torch._foreach_lerp_(t_params, c_params, tau_ema)

        if step > int(0.8 * n_steps) and "e_eff" in out:
            tox_anchor = toxic_seg[:, :eff_m].reshape(batch_size)
            clean_mask = tox_anchor < 0.5
            toxic_mask = tox_anchor > 0.5
            if clean_mask.any():
                e_eff_clean_hist.append(float(out["e_eff"][clean_mask].mean().item()))
                if out["w"].shape[1] > 0:
                    w_clean_hist.append(float(out["w"][clean_mask].mean().item()))
            if toxic_mask.any():
                e_eff_toxic_hist.append(float(out["e_eff"][toxic_mask].mean().item()))
                if out["w"].shape[1] > 0:
                    w_toxic_hist.append(float(out["w"][toxic_mask].mean().item()))

        if step % eval_every == 0 or step == n_steps:
            with torch.no_grad():
                pred = critic.q_min(s_eval_t, a_eval_t)
                if not torch.isfinite(pred).all():
                    diverged = True
                    break
                err = pred - q_true_t
                mse = float(torch.mean(err ** 2).item())
                bias = float(torch.mean(err).item())
                if prev_eval_pred is not None:
                    target_osc_hist.append(float(torch.sqrt(torch.mean((pred - prev_eval_pred) ** 2)).item()))
                prev_eval_pred = pred.clone()
                curve.append(
                    {
                        "step": step,
                        "mse": mse,
                        "rmse": math.sqrt(mse),
                        "rel_mse": mse / max(q_var, 1e-8),
                        "signed_bias": bias,
                        "e_eff_mean": float(out["e_eff"].mean().item()) if "e_eff" in out else None,
                        "tau": bw.tau() if is_gate_arm else None,
                    }
                )

    elapsed = time.perf_counter() - t0
    final_rec = curve[-1] if (curve and not diverged) else {
        "step": n_steps, "mse": float("inf"), "rmse": float("inf"),
        "rel_mse": float("inf"), "signed_bias": float("nan"), "e_eff_mean": float("nan"), "tau": None,
    }
    return {
        "arm": arm,
        "seed": seed,
        "hidden_dim": hidden_dim,
        "batch_size": batch_size,
        "m": eff_m,
        "tau_ema": tau_ema,
        "diverged": diverged,
        "final_mse": final_rec["mse"],
        "final_rmse": final_rec["rmse"],
        "final_rel_mse": final_rec["rel_mse"],
        "final_signed_bias": final_rec["signed_bias"],
        "final_tau": final_rec["tau"],
        "e_eff_clean": float(np.mean(e_eff_clean_hist)) if e_eff_clean_hist else None,
        "e_eff_toxic": float(np.mean(e_eff_toxic_hist)) if e_eff_toxic_hist else None,
        "w_clean": float(np.mean(w_clean_hist)) if w_clean_hist else None,
        "w_toxic": float(np.mean(w_toxic_hist)) if w_toxic_hist else None,
        "mean_pred_osc": float(np.mean(target_osc_hist)) if target_osc_hist else None,
        "wallclock_s": elapsed,
        "curve": curve,
    }


def aggregate_seeds(runs: list[dict[str, Any]]) -> dict[str, Any]:
    mses = [r["final_mse"] for r in runs]
    biases = [r["final_signed_bias"] for r in runs]
    e_clean = [r["e_eff_clean"] for r in runs if r["e_eff_clean"] is not None]
    e_toxic = [r["e_eff_toxic"] for r in runs if r["e_eff_toxic"] is not None]
    w_clean = [r["w_clean"] for r in runs if r["w_clean"] is not None]
    w_toxic = [r["w_toxic"] for r in runs if r["w_toxic"] is not None]
    osc = [r["mean_pred_osc"] for r in runs if r["mean_pred_osc"] is not None]
    return {
        "mean_mse": float(np.mean(mses)),
        "std_mse": float(np.std(mses)),
        "mean_rmse": float(np.mean([r["final_rmse"] for r in runs])),
        "mean_signed_bias": float(np.mean(biases)),
        "any_diverged": any(r["diverged"] for r in runs),
        "e_eff_clean": float(np.mean(e_clean)) if e_clean else None,
        "e_eff_toxic": float(np.mean(e_toxic)) if e_toxic else None,
        "w_clean": float(np.mean(w_clean)) if w_clean else None,
        "w_toxic": float(np.mean(w_toxic)) if w_toxic else None,
        "mean_pred_osc": float(np.mean(osc)) if osc else None,
        "mean_wallclock_s": float(np.mean([r["wallclock_s"] for r in runs])),
        "per_seed": {str(r["seed"]): r for r in runs},
    }


FULL_ARMS = [
    "1step",
    "wide_h2048_1step",
    "wide_h2048_raw_n5",
    "raw_n5",
    "sac_lambda_r_05",
    "sac_lambda_r_07",
    "hql_hard_1l",
    "hql_soft_1l",
    "lql_lbql_max",
    "policy_age",
    "action_distance",
    "pilar",
    "enq_n5",
    "retrace",
    "valtrace_cauchy_2sided",
    "valtrace_rational_2sided",
    "valtrace_cauchy_1sided_neg",
    "valtrace_rational_1sided_neg",
]

VALTRACE_DUEL_ARMS = [
    "valtrace_cauchy_2sided",
    "valtrace_rational_2sided",
    "valtrace_cauchy_1sided_neg",
    "valtrace_rational_1sided_neg",
]


def summarize_vs_non_valtrace(agg: dict[str, dict[str, Any]]) -> dict[str, Any]:
    comp_arms = [a for a in agg if a not in VALTRACE_DUEL_ARMS and not a.startswith("valtrace_")]
    best_comp, best_comp_mse = min(((a, agg[a]["mean_mse"]) for a in comp_arms), key=lambda kv: kv[1])
    vt_present = [a for a in VALTRACE_DUEL_ARMS if a in agg]
    vt_ratios = {a: best_comp_mse / max(agg[a]["mean_mse"], 1e-12) for a in vt_present}
    best_vt, best_vt_mse = min(((a, agg[a]["mean_mse"]) for a in vt_present), key=lambda kv: kv[1])
    return {
        "best_comparator": best_comp,
        "best_comparator_mse": best_comp_mse,
        "best_valtrace_variant": best_vt,
        "best_valtrace_mse": best_vt_mse,
        "valtrace_ratios_vs_best_comp": vt_ratios,
    }


def run_regime1_dim_scaling(device: torch.device, seeds: list[int], n_steps: int) -> dict[str, Any]:
    print("\n=== Regime 1: Action-Dimension Scaling (d_a in {2, 8, 21, 38}) ===")
    low_da_arms = [
        "1step", "raw_n5", "retrace", "action_distance", "sac_lambda_r_07",
        "hql_hard_1l", "hql_soft_1l",
        "valtrace_cauchy_2sided", "valtrace_rational_2sided",
        "valtrace_cauchy_1sided_neg", "valtrace_rational_1sided_neg",
    ]
    out_by_da = {}
    for d_a in (2, 8, 21, 38):
        arms = FULL_ARMS if d_a >= 21 else low_da_arms
        n_active = 2
        A, B, Q_r, R_r, K = make_lqr_matrices(8, d_a, n_active, r_weak=0.005, r_active=0.8, seed=11 + d_a)
        task = ExactLQRTask(A, B, Q_r, R_r, K, sigma_pi=0.35, sigma_xi=0.05, sigma_r=0.0, r_offset=2.0, gamma=0.99)
        delta_norm = math.sqrt(max(d_a - n_active, 0)) * 0.45 if d_a > n_active else math.sqrt(d_a) * 0.15
        theory_retrace_w1 = math.erfc(delta_norm / (2.0 * task.sigma_pi * math.sqrt(2.0)))

        runs: dict[str, list[dict]] = {a: [] for a in arms}
        for seed in seeds:
            ds = build_offline_segment_dataset(task, 200, 60, "regime1", n_active, seed + d_a)
            se, ae, qt = make_eval_grid(task, 2048, seed + 500 + d_a)
            se_t, ae_t, qt_t = torch.as_tensor(se, device=device), torch.as_tensor(ae, device=device), torch.as_tensor(qt, device=device)
            for arm in arms:
                runs[arm].append(train_and_evaluate_arm(arm, task, ds, se_t, ae_t, qt_t, device, seed, n_steps=n_steps))

        agg = {a: aggregate_seeds(runs[a]) for a in arms}
        summ = summarize_vs_non_valtrace(agg)
        print(
            f"  [d_a={d_a:2d}] th_ret={theory_retrace_w1:.4f} | "
            f"Cau2S={agg['valtrace_cauchy_2sided']['mean_mse']:.1f} Rat2S={agg['valtrace_rational_2sided']['mean_mse']:.1f} "
            f"Cau1S={agg['valtrace_cauchy_1sided_neg']['mean_mse']:.1f} | "
            f"HQL-H={agg['hql_hard_1l']['mean_mse']:.1f} HQL-S={agg['hql_soft_1l']['mean_mse']:.1f} "
            f"SAC-lam0.7={agg['sac_lambda_r_07']['mean_mse']:.1f} Ret={agg['retrace']['mean_mse']:.1f} | "
            f"BestComp={summ['best_comparator']}({summ['best_comparator_mse']:.1f})"
        )
        out_by_da[f"d_a={d_a}"] = {"d_a": d_a, "theory_retrace_w1_clean": theory_retrace_w1, **summ, "arms": agg}
    return out_by_da


def run_regime2_nullspace(device: torch.device, seeds: list[int], n_steps: int) -> dict[str, Any]:
    print("\n=== Regime 2: Value-Equivalent Null-Space Symmetry (d_a=16: 4 active + 12 null-space) ===")
    n_active, d_a = 4, 16
    A, B, Q_r, R_r, K = make_lqr_matrices(8, d_a, n_active, r_weak=0.0, r_active=8.0, b_scale=0.35, seed=29)
    task = ExactLQRTask(A, B, Q_r, R_r, K, sigma_pi=0.25, sigma_xi=0.05, sigma_r=0.0, r_offset=2.0, gamma=0.99)

    runs: dict[str, list[dict]] = {a: [] for a in FULL_ARMS}
    for seed in seeds:
        ds = build_offline_segment_dataset(task, 200, 60, "regime2", n_active, seed + 200)
        se, ae, qt = make_eval_grid(task, 2048, seed + 600)
        se_t, ae_t, qt_t = torch.as_tensor(se, device=device), torch.as_tensor(ae, device=device), torch.as_tensor(qt, device=device)
        for arm in FULL_ARMS:
            runs[arm].append(train_and_evaluate_arm(arm, task, ds, se_t, ae_t, qt_t, device, seed, n_steps=n_steps))

    agg = {a: aggregate_seeds(runs[a]) for a in FULL_ARMS}
    summ = summarize_vs_non_valtrace(agg)
    print(
        f"  Cau2S={agg['valtrace_cauchy_2sided']['mean_mse']:.1f} Rat2S={agg['valtrace_rational_2sided']['mean_mse']:.1f} "
        f"Cau1S={agg['valtrace_cauchy_1sided_neg']['mean_mse']:.1f} | "
        f"HQL-H={agg['hql_hard_1l']['mean_mse']:.1f} HQL-S={agg['hql_soft_1l']['mean_mse']:.1f} "
        f"ActDist={agg['action_distance']['mean_mse']:.1f} BestComp={summ['best_comparator']}({summ['best_comparator_mse']:.1f})"
    )
    return {"d_a": d_a, "n_active": n_active, **summ, "arms": agg}


def run_regime3_offline(device: torch.device, seeds: list[int], n_steps: int) -> dict[str, Any]:
    print("\n=== Regime 3A: Equal-Age 50% Near-Optimal + 50% Toxic Offline Buffer ===")
    n_active, d_a = 4, 12
    A, B, Q_r, R_r, K = make_lqr_matrices(8, d_a, n_active, r_weak=0.0, r_active=3.5, b_scale=0.30, seed=43)
    task3a = ExactLQRTask(A, B, Q_r, R_r, K, sigma_pi=0.25, sigma_xi=0.05, sigma_r=0.0, r_offset=2.0, gamma=0.99)

    runs3a: dict[str, list[dict]] = {a: [] for a in FULL_ARMS}
    for seed in seeds:
        ds = build_offline_segment_dataset(task3a, 200, 60, "regime3a", n_active, seed + 300)
        se, ae, qt = make_eval_grid(task3a, 2048, seed + 700)
        se_t, ae_t, qt_t = torch.as_tensor(se, device=device), torch.as_tensor(ae, device=device), torch.as_tensor(qt, device=device)
        for arm in FULL_ARMS:
            runs3a[arm].append(train_and_evaluate_arm(arm, task3a, ds, se_t, ae_t, qt_t, device, seed, n_steps=n_steps))
    agg3a = {a: aggregate_seeds(runs3a[a]) for a in FULL_ARMS}
    summ3a = summarize_vs_non_valtrace(agg3a)
    print(
        f"  [3A] Cau2S={agg3a['valtrace_cauchy_2sided']['mean_mse']:.1f} Rat2S={agg3a['valtrace_rational_2sided']['mean_mse']:.1f} "
        f"Cau1S={agg3a['valtrace_cauchy_1sided_neg']['mean_mse']:.1f} Rat1S={agg3a['valtrace_rational_1sided_neg']['mean_mse']:.1f} | "
        f"HQL-H={agg3a['hql_hard_1l']['mean_mse']:.1f} HQL-S={agg3a['hql_soft_1l']['mean_mse']:.1f} "
        f"PolAge={agg3a['policy_age']['mean_mse']:.1f} LQL={agg3a['lql_lbql_max']['mean_mse']:.1f} "
        f"BestComp={summ3a['best_comparator']}({summ3a['best_comparator_mse']:.1f})"
    )

    # Regime 3B: Equal-Age 50% SUPERIOR Offline Expert (A^pi >> 0 over noisy current pi!) + 50% Toxic (A^pi << 0)
    print("\n=== Regime 3B: O2O Superior-Offline (A^pi >> 0) + Toxic (A^pi << 0) Gate-Shape Crucible ===")
    A_b, B_b, Q_b, R_b, K_exp = make_lqr_matrices(8, d_a, n_active, r_weak=0.0, r_active=3.5, b_scale=0.30, k_gain=0.55, seed=43)
    # Current policy pi is noisier/suboptimal (sigma_pi=0.90, weaker gain 0.15) so expert offline actions have large POSITIVE A^pi!
    K_sub = K_exp * 0.25
    task3b = ExactLQRTask(A_b, B_b, Q_b, R_b, K_sub, sigma_pi=0.90, sigma_xi=0.05, sigma_r=0.0, r_offset=2.0, gamma=0.99)
    arms3b = [
        "1step", "raw_n5", "sac_lambda_r_07", "hql_hard_1l", "hql_soft_1l", "lql_lbql_max", "enq_n5",
        "valtrace_cauchy_2sided", "valtrace_rational_2sided",
        "valtrace_cauchy_1sided_neg", "valtrace_rational_1sided_neg",
    ]
    runs3b: dict[str, list[dict]] = {a: [] for a in arms3b}
    adv_check_3b = []
    for seed in seeds:
        ds = build_offline_segment_dataset(task3b, 200, 60, "regime3b_superior_offline", n_active, seed + 350, K_expert=K_exp)
        adv_check_3b.append({
            "seed": seed,
            "mean_adv_expert_slice": float(np.mean(ds["true_adv"][ds["is_toxic"] < 0.5])),
            "mean_adv_toxic_slice": float(np.mean(ds["true_adv"][ds["is_toxic"] > 0.5])),
        })
        se, ae, qt = make_eval_grid(task3b, 2048, seed + 750)
        se_t, ae_t, qt_t = torch.as_tensor(se, device=device), torch.as_tensor(ae, device=device), torch.as_tensor(qt, device=device)
        for arm in arms3b:
            runs3b[arm].append(train_and_evaluate_arm(arm, task3b, ds, se_t, ae_t, qt_t, device, seed, n_steps=n_steps))
    agg3b = {a: aggregate_seeds(runs3b[a]) for a in arms3b}
    summ3b = summarize_vs_non_valtrace(agg3b)
    print(
        f"  [3B] adv_exp={adv_check_3b[0]['mean_adv_expert_slice']:+.1f} adv_tox={adv_check_3b[0]['mean_adv_toxic_slice']:+.1f} | "
        f"Cau2S={agg3b['valtrace_cauchy_2sided']['mean_mse']:.1f}(bias={agg3b['valtrace_cauchy_2sided']['mean_signed_bias']:+.1f}) "
        f"Cau1S={agg3b['valtrace_cauchy_1sided_neg']['mean_mse']:.1f}(bias={agg3b['valtrace_cauchy_1sided_neg']['mean_signed_bias']:+.1f}) "
        f"HQL-H={agg3b['hql_hard_1l']['mean_mse']:.1f}(bias={agg3b['hql_hard_1l']['mean_signed_bias']:+.1f}) "
        f"HQL-S={agg3b['hql_soft_1l']['mean_mse']:.1f}(bias={agg3b['hql_soft_1l']['mean_signed_bias']:+.1f})"
    )
    return {
        "regime3a_equal_age_near_opt_plus_toxic": {"d_a": d_a, "n_active": n_active, **summ3a, "arms": agg3a},
        "regime3b_superior_offline_pos_adv_crucible": {"adv_check": adv_check_3b, **summ3b, "arms": agg3b},
    }


def run_regime4_benign_and_coupled(device: torch.device, seeds: list[int], n_steps: int) -> dict[str, Any]:
    print("\n=== Regime 4: Benign On-Policy + Stochastic Noise (sigma_r=3.0) & Coupled tau_EMA=1.0 ===")
    arms_std = [
        "1step", "raw_n5", "sac_lambda_r_07", "pilar", "enq_n5", "lql_lbql_max",
        "hql_hard_1l", "hql_soft_1l",
        "valtrace_cauchy_2sided", "valtrace_rational_2sided",
        "valtrace_cauchy_1sided_neg", "valtrace_rational_1sided_neg",
    ]
    coupled_arms = [
        "hql_hard_1l", "hql_soft_1l",
        "valtrace_cauchy_2sided", "valtrace_rational_2sided",
        "valtrace_cauchy_1sided_neg", "valtrace_gaussian_2sided",
    ]
    A, B, Q_r, R_r, K = make_lqr_matrices(8, 8, 4, r_weak=0.05, r_active=0.5, b_scale=0.25, seed=59)
    task_r4 = ExactLQRTask(A, B, Q_r, R_r, K, sigma_pi=0.35, sigma_xi=0.05, sigma_r=3.0, r_offset=2.0, gamma=0.99)
    A3, B3, Q3, R3, K3 = make_lqr_matrices(8, 12, 4, r_weak=0.0, r_active=3.5, b_scale=0.30, seed=43)
    task_r3 = ExactLQRTask(A3, B3, Q3, R3, K3, sigma_pi=0.25, sigma_xi=0.05, sigma_r=0.0, r_offset=2.0, gamma=0.99)

    runs_std = {a: [] for a in arms_std}
    runs_cpl_r4 = {a: [] for a in coupled_arms}
    runs_cpl_r3 = {a: [] for a in coupled_arms}

    for seed in seeds:
        ds4 = build_offline_segment_dataset(task_r4, 200, 60, "regime4", 4, seed + 400)
        se, ae, qt = make_eval_grid(task_r4, 2048, seed + 800)
        se_t, ae_t, qt_t = torch.as_tensor(se, device=device), torch.as_tensor(ae, device=device), torch.as_tensor(qt, device=device)
        for arm in arms_std:
            runs_std[arm].append(train_and_evaluate_arm(arm, task_r4, ds4, se_t, ae_t, qt_t, device, seed, n_steps=n_steps, tau_ema=0.035))
        for arm in coupled_arms:
            runs_cpl_r4[arm].append(train_and_evaluate_arm(arm, task_r4, ds4, se_t, ae_t, qt_t, device, seed, n_steps=n_steps, tau_ema=1.0))

        ds3 = build_offline_segment_dataset(task_r3, 200, 60, "regime3a", 4, seed + 300)
        s3, a3, q3 = make_eval_grid(task_r3, 2048, seed + 700)
        s3_t, a3_t, q3_t = torch.as_tensor(s3, device=device), torch.as_tensor(a3, device=device), torch.as_tensor(q3, device=device)
        for arm in coupled_arms:
            runs_cpl_r3[arm].append(train_and_evaluate_arm(arm, task_r3, ds3, s3_t, a3_t, q3_t, device, seed, n_steps=n_steps, tau_ema=1.0))

    agg_std = {a: aggregate_seeds(runs_std[a]) for a in arms_std}
    agg_cpl_r4 = {a: aggregate_seeds(runs_cpl_r4[a]) for a in coupled_arms}
    agg_cpl_r3 = {a: aggregate_seeds(runs_cpl_r3[a]) for a in coupled_arms}

    raw_rmse = agg_std["raw_n5"]["mean_rmse"]
    reg_by_vt = {
        a: 100.0 * (agg_std[a]["mean_rmse"] - raw_rmse) / max(raw_rmse, 1e-8)
        for a in VALTRACE_DUEL_ARMS
    }
    print(
        f"  [4A Std] RawN5 RMSE={raw_rmse:.2f}(b={agg_std['raw_n5']['mean_signed_bias']:+.2f}) | "
        f"Cau2S={agg_std['valtrace_cauchy_2sided']['mean_rmse']:.2f}(b={agg_std['valtrace_cauchy_2sided']['mean_signed_bias']:+.2f}, reg={reg_by_vt['valtrace_cauchy_2sided']:+.1f}%) | "
        f"Cau1S={agg_std['valtrace_cauchy_1sided_neg']['mean_rmse']:.2f}(b={agg_std['valtrace_cauchy_1sided_neg']['mean_signed_bias']:+.2f}) | "
        f"HQL-H={agg_std['hql_hard_1l']['mean_rmse']:.2f}(b={agg_std['hql_hard_1l']['mean_signed_bias']:+.2f}) | "
        f"ENQ b={agg_std['enq_n5']['mean_signed_bias']:+.2f} LQL b={agg_std['lql_lbql_max']['mean_signed_bias']:+.2f}"
    )
    print(
        f"  [4B Coupled R3 tau=1.0] Cau2S={agg_cpl_r3['valtrace_cauchy_2sided']['mean_mse']:.1f} "
        f"Rat2S={agg_cpl_r3['valtrace_rational_2sided']['mean_mse']:.1f} "
        f"Cau1S={agg_cpl_r3['valtrace_cauchy_1sided_neg']['mean_mse']:.1f} "
        f"HQL-H={agg_cpl_r3['hql_hard_1l']['mean_mse']:.1f} HQL-S={agg_cpl_r3['hql_soft_1l']['mean_mse']:.1f}"
    )
    return {
        "sigma_r": 3.0,
        "benign_rmse_regression_pct_vs_raw_n5": reg_by_vt,
        "standard_tau_ema_0035": agg_std,
        "coupled_tau_ema_1_regime4": agg_cpl_r4,
        "coupled_tau_ema_1_regime3a": agg_cpl_r3,
    }


def run_regime5_deff_and_c51(device: torch.device, seeds: list[int], n_steps: int) -> dict[str, Any]:
    """Regime 5: (A) Contiguous Segment DEFF comparison (B=256,m=8 vs B=512,m=4 vs i.i.d.)
    and (B) Distributional C51 Critic Duel: ValTrace-C51 vs HQL-Eq6-Signed-C51 vs 1-Step-C51 vs Raw-n5-C51.
    """
    print("\n=== Regime 5: Segment DEFF Alignment & Distributional C51 Non-Negativity Duel ===")
    n_active, d_a = 4, 12
    A, B_m, Q_r, R_r, K = make_lqr_matrices(8, d_a, n_active, r_weak=0.0, r_active=3.5, b_scale=0.30, seed=43)
    task = ExactLQRTask(A, B_m, Q_r, R_r, K, sigma_pi=0.25, sigma_xi=0.05, sigma_r=0.0, r_offset=2.0, gamma=0.99)

    # Part 5A: DEFF comparison on Regime 3A
    deff_cfgs = [
        ("iid_1step_B256", "1step", 256, 1, True),
        ("chunk_1step_B256_m8", "1step", 256, 8, False),
        ("valtrace_cau2s_B256_m8_M32", "valtrace_cauchy_2sided", 256, 8, False),
        ("valtrace_cau2s_B512_m4_M128", "valtrace_cauchy_2sided", 512, 4, False),
    ]
    deff_runs = {name: [] for name, *_ in deff_cfgs}
    for seed in seeds:
        ds = build_offline_segment_dataset(task, 200, 60, "regime3a", n_active, seed + 300)
        se, ae, qt = make_eval_grid(task, 2048, seed + 700)
        se_t, ae_t, qt_t = torch.as_tensor(se, device=device), torch.as_tensor(ae, device=device), torch.as_tensor(qt, device=device)
        for name, arm, bs, m_val, iid_flag in deff_cfgs:
            deff_runs[name].append(
                train_and_evaluate_arm(
                    arm, task, ds, se_t, ae_t, qt_t, device, seed,
                    n_steps=n_steps, batch_size=bs, m=m_val, iid_sampling=iid_flag,
                )
            )
    deff_agg = {k: aggregate_seeds(v) for k, v in deff_runs.items()}
    print(
        f"  [5A DEFF] iid_1step={deff_agg['iid_1step_B256']['mean_mse']:.1f} | "
        f"chunk_1step_m8={deff_agg['chunk_1step_B256_m8']['mean_mse']:.1f} | "
        f"VT(B256,m8,M32)={deff_agg['valtrace_cau2s_B256_m8_M32']['mean_mse']:.1f} | "
        f"VT(B512,m4,M128)={deff_agg['valtrace_cau2s_B512_m4_M128']['mean_mse']:.1f}"
    )

    # Part 5B: Distributional C51 Training Duel on Regime 3A (ValTrace-C51 vs HQL-Eq6-Signed-C51 vs 1-Step-C51 vs Raw-n5-C51)
    c51_arms = ["1step_c51", "raw_n5_c51", "hql_eq6_signed_c51", "valtrace_cauchy_2sided_c51"]
    c51_runs: dict[str, list[dict]] = {a: [] for a in c51_arms}
    K_t = torch.as_tensor(task.K, device=device, dtype=torch.float32)

    for seed in seeds:
        ds = build_offline_segment_dataset(task, 200, 60, "regime3a", n_active, seed + 300)
        se, ae, qt = make_eval_grid(task, 2048, seed + 700)
        se_t, ae_t, qt_t = torch.as_tensor(se, device=device), torch.as_tensor(ae, device=device), torch.as_tensor(qt, device=device)
        s_buf = torch.as_tensor(ds["s"], device=device)
        a_buf = torch.as_tensor(ds["a"], device=device)
        r_buf = torch.as_tensor(ds["r"], device=device)
        sn_buf = torch.as_tensor(ds["s_next"], device=device)
        term_buf = torch.as_tensor(ds["term"], device=device)
        ep_buf = torch.as_tensor(ds["ep_done"], device=device)
        v_min_s = float(qt.min()) - 40.0
        v_max_s = float(qt.max()) + 40.0

        for arm in c51_arms:
            tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
            rng = np.random.default_rng(seed + 91)
            critic = TwinC51CriticMLP(task.d_s, task.d_a, 1024, 51, v_min_s, v_max_s).to(device)
            target_c = TwinC51CriticMLP(task.d_s, task.d_a, 1024, 51, v_min_s, v_max_s).to(device)
            target_c.load_state_dict(critic.state_dict())
            opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
            cp, tp = list(critic.parameters()), list(target_c.parameters())
            bw = ValTraceBandwidth(gamma=task.gamma, beta=1.0, tau_min=1e-4)

            m_c, n_c, bs = 8, 5, 256
            L_c, M_c = m_c + n_c - 1, bs // m_c
            n_ep, ep_len = s_buf.shape[0], s_buf.shape[1]
            neg_mass_fracs = []
            diverged = False
            t0 = time.perf_counter()

            for _step in range(1, n_steps + 1):
                ep_i = torch.as_tensor(rng.integers(0, n_ep, size=M_c), device=device, dtype=torch.long)
                st_i = torch.as_tensor(rng.integers(0, ep_len - L_c + 1, size=M_c), device=device, dtype=torch.long)
                t_i = st_i.unsqueeze(1) + torch.arange(L_c, device=device, dtype=torch.long).unsqueeze(0)
                eg = ep_i.unsqueeze(1).expand_as(t_i)
                s_seg, a_seg, r_seg = s_buf[eg, t_i], a_buf[eg, t_i], r_buf[eg, t_i]
                sn_seg, tm_seg, ed_seg = sn_buf[eg, t_i], term_buf[eg, t_i], ep_buf[eg, t_i]
                sa = s_seg[:, :m_c].reshape(bs, task.d_s)
                aa = a_seg[:, :m_c].reshape(bs, task.d_a)

                with torch.no_grad():
                    sn_f = sn_seg.reshape(M_c * L_c, task.d_s)
                    ab_f = -(sn_f @ K_t.T) + torch.randn(M_c * L_c, task.d_a, device=device) * task.sigma_pi
                    if arm == "1step_c51":
                        pb, _ = target_c.probs_and_min_q(sn_seg[:, :m_c].reshape(bs, task.d_s), ab_f.reshape(M_c, L_c, task.d_a)[:, :m_c].reshape(bs, task.d_a))
                        tgt_p = c51_project_single(r_seg[:, :m_c].reshape(bs), task.gamma * (1.0 - tm_seg[:, :m_c].reshape(bs)), pb, target_c.support)
                    else:
                        sn_h = sn_seg[:, :-1].reshape(M_c * (L_c - 1), task.d_s)
                        ag_f = -(sn_h @ K_t.T) + torch.randn(M_c * (L_c - 1), task.d_a, device=device) * task.sigma_pi
                        ah_f = a_seg[:, 1:].reshape(M_c * (L_c - 1), task.d_a)
                        p_all, q_all = target_c.probs_and_min_q(
                            torch.cat([sn_f, sn_h, sn_h], 0), torch.cat([ab_f, ag_f, ah_f], 0)
                        )
                        n1, n2 = M_c * L_c, M_c * (L_c - 1)
                        p_boot = p_all[:n1].reshape(M_c, L_c, 51)
                        q_boot = q_all[:n1].reshape(M_c, L_c)
                        q_gate = q_all[n1 : n1 + n2].reshape(M_c, L_c - 1)
                        q_hist = q_all[n1 + n2 :].reshape(M_c, L_c - 1)
                        p_hist = p_all[n1 + n2 :].reshape(M_c, L_c - 1, 51)

                        _, q_cur = critic.probs_and_min_q(sa, aa)
                        td1 = r_seg[:, :m_c].reshape(bs) + task.gamma * (1.0 - tm_seg[:, :m_c].reshape(bs)) * q_boot[:, :m_c].reshape(bs) - q_cur
                        tau_t = bw.update(td1)

                        r_w = r_seg.unfold(1, n_c, 1).reshape(bs, n_c)
                        d_w = tm_seg.unfold(1, n_c, 1).reshape(bs, n_c)
                        p_w = p_boot.unfold(1, n_c, 1).permute(0, 1, 3, 2).reshape(bs, n_c, 51)
                        if arm == "raw_n5_c51":
                            w_w = (1.0 - ed_seg.unfold(1, n_c, 1).reshape(bs, n_c)[:, : n_c - 1]).clamp(0.0, 1.0)
                            tgt_p, _ = valtrace_c51_convex_mixture(r_w[:, 0], d_w[:, 0], r_w[:, 1:], d_w[:, 1:], p_w, w_w, target_c.support, task.gamma)
                        elif arm == "valtrace_cauchy_2sided_c51":
                            w_seg = compute_gate_weights(q_hist - q_gate, tau_t, ed_seg[:, :-1], "cauchy_2sided")
                            w_w = torch.cat([w_seg, torch.zeros_like(w_seg[:, :1])], 1).unfold(1, n_c, 1).reshape(bs, n_c)[:, : n_c - 1]
                            tgt_p, _ = valtrace_c51_convex_mixture(r_w[:, 0], d_w[:, 0], r_w[:, 1:], d_w[:, 1:], p_w, w_w, target_c.support, task.gamma)
                        elif arm == "hql_eq6_signed_c51":
                            # HQL Eq.6 signed control variate (-Z_hist) with HQL hard gate
                            w_seg = compute_gate_weights(q_hist - q_gate, tau_t, ed_seg[:, :-1], "hql_hard_1l")
                            w_w = torch.cat([w_seg, torch.zeros_like(w_seg[:, :1])], 1).unfold(1, n_c, 1).reshape(bs, n_c)[:, : n_c - 1]
                            p_hist_pad = torch.cat([p_hist, p_boot[:, -1:]], 1)
                            ph_w = p_hist_pad.unfold(1, n_c, 1).permute(0, 1, 3, 2).reshape(bs, n_c, 51)
                            # Measure raw signed negative mass before clamping
                            G_raw = p_w[:, n_c - 1, :]
                            for kk in range(n_c - 2, -1, -1):
                                wk = w_w[:, kk : kk + 1]
                                pushed = c51_project_single(r_w[:, kk + 1], task.gamma * (1.0 - d_w[:, kk + 1]), G_raw, target_c.support)
                                G_raw = p_w[:, kk, :] + wk * (pushed - ph_w[:, kk, :])
                            neg_mass_fracs.append(float((G_raw.min(dim=-1).values < -1e-6).float().mean().item()))
                            tgt_p = c51_project_single(r_w[:, 0], task.gamma * (1.0 - d_w[:, 0]), G_raw.clamp_min(0.0) / G_raw.clamp_min(0.0).sum(-1, keepdim=True).clamp_min(1e-12), target_c.support)

                l1, l2 = critic.forward_logits(sa, aa)
                loss = -(tgt_p * F.log_softmax(l1, dim=-1)).sum(-1).mean() - (tgt_p * F.log_softmax(l2, dim=-1)).sum(-1).mean()
                if not torch.isfinite(loss):
                    diverged = True
                    break
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(tp, cp, 0.035)

            with torch.no_grad():
                _, q_pred = critic.probs_and_min_q(se_t, ae_t)
                mse = float(torch.mean((q_pred - qt_t) ** 2).item()) if not diverged else float("inf")
                bias = float(torch.mean(q_pred - qt_t).item()) if not diverged else float("nan")
            c51_runs[arm].append({
                "arm": arm, "seed": seed, "diverged": diverged,
                "final_mse": mse, "final_rmse": math.sqrt(mse) if math.isfinite(mse) else float("inf"),
                "final_signed_bias": bias,
                "mean_signed_neg_row_frac": float(np.mean(neg_mass_fracs)) if neg_mass_fracs else 0.0,
                "wallclock_s": time.perf_counter() - t0,
            })

    c51_agg = {
        a: {
            "mean_mse": float(np.mean([r["final_mse"] for r in c51_runs[a]])),
            "mean_signed_bias": float(np.mean([r["final_signed_bias"] for r in c51_runs[a]])),
            "mean_signed_neg_row_frac": float(np.mean([r["mean_signed_neg_row_frac"] for r in c51_runs[a]])),
            "per_seed": {str(r["seed"]): r for r in c51_runs[a]},
        }
        for a in c51_arms
    }
    print(
        f"  [5B C51 Duel] 1Step-C51={c51_agg['1step_c51']['mean_mse']:.1f} | "
        f"RawN5-C51={c51_agg['raw_n5_c51']['mean_mse']:.1f} | "
        f"HQL-Eq6-Signed-C51={c51_agg['hql_eq6_signed_c51']['mean_mse']:.1f} (neg_rows={100*c51_agg['hql_eq6_signed_c51']['mean_signed_neg_row_frac']:.1f}%) | "
        f"ValTrace-C51={c51_agg['valtrace_cauchy_2sided_c51']['mean_mse']:.1f} (neg_rows=0.0%)"
    )
    return {"deff_comparison": deff_agg, "c51_duel": c51_agg}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--out", type=str, default=str(EXP_DIR / "results" / "stage0a_microscope.json"))
    args = ap.parse_args()

    for s in args.seeds:
        assert s not in (1001, 1002, 1003, 1004, 1005), f"Holdout seed {s} forbidden in Stage-0a!"

    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage-0a Microscope v2 (Post-Review)] device={device} gpu={fp32_info['gpu_name']} seeds={args.seeds} steps={args.steps}")

    t_start = time.perf_counter()
    r1 = run_regime1_dim_scaling(device, args.seeds, args.steps)
    r2 = run_regime2_nullspace(device, args.seeds, args.steps)
    r3 = run_regime3_offline(device, args.seeds, args.steps)
    r4 = run_regime4_benign_and_coupled(device, args.seeds, args.steps)
    r5 = run_regime5_deff_and_c51(device, args.seeds, args.steps)
    total_s = time.perf_counter() - t_start

    # Gate-shape locking summary across all 4 core regimes (Regime 1 d_a=38, Regime 2, Regime 3A, Regime 3B, Regime 4)
    gate_scorecard = {}
    for g in VALTRACE_DUEL_ARMS:
        gate_scorecard[g] = {
            "r1_da38_mse": r1["d_a=38"]["arms"][g]["mean_mse"],
            "r2_nullspace_mse": r2["arms"][g]["mean_mse"],
            "r3a_offline_mse": r3["regime3a_equal_age_near_opt_plus_toxic"]["arms"][g]["mean_mse"],
            "r3b_superior_offline_mse": r3["regime3b_superior_offline_pos_adv_crucible"]["arms"][g]["mean_mse"],
            "r4_benign_reg_pct": r4["benign_rmse_regression_pct_vs_raw_n5"][g],
            "r4_signed_bias": r4["standard_tau_ema_0035"][g]["mean_signed_bias"],
            "geo_mean_mse_r1_r2_r3a_r3b": float(
                (
                    r1["d_a=38"]["arms"][g]["mean_mse"]
                    * r2["arms"][g]["mean_mse"]
                    * r3["regime3a_equal_age_near_opt_plus_toxic"]["arms"][g]["mean_mse"]
                    * r3["regime3b_superior_offline_pos_adv_crucible"]["arms"][g]["mean_mse"]
                )
                ** 0.25
            ),
        }

    recommended_gate = min(VALTRACE_DUEL_ARMS, key=lambda g: gate_scorecard[g]["geo_mean_mse_r1_r2_r3a_r3b"])

    payload = {
        "idea_id": "AR101-05",
        "stage": "stage0a_4regime_microscope_v2_post_review",
        "probe_seeds": args.seeds,
        "n_steps": args.steps,
        "fp32_info": fp32_info,
        "total_wallclock_s": total_s,
        "regime1_dim_scaling": r1,
        "regime2_nullspace_symmetry": r2,
        "regime3_offline": r3,
        "regime4_benign_and_coupled": r4,
        "regime5_deff_and_c51": r5,
        "gate_shape_duel_scorecard": gate_scorecard,
        "recommended_locked_gate": recommended_gate,
    }
    sha = tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print(f"\n[Stage-0a v2 Complete] wallclock={total_s:.1f}s -> {args.out} (sha256={sha[:12]})")
    print(f"  Recommended Locked Gate: {recommended_gate}")
    for g, sc in gate_scorecard.items():
        print(
            f"    {g:28s}: R1(38)={sc['r1_da38_mse']:6.1f} | R2={sc['r2_nullspace_mse']:6.1f} | "
            f"R3A={sc['r3a_offline_mse']:6.1f} | R3B={sc['r3b_superior_offline_mse']:6.1f} | "
            f"R4_reg={sc['r4_benign_reg_pct']:+5.1f}% | R4_bias={sc['r4_signed_bias']:+5.2f} | "
            f"GeoMean={sc['geo_mean_mse_r1_r2_r3a_r3b']:6.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
