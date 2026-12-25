"""Stage-0a: 6-Task Heterogeneous-Scale Affine-Transformed Continuous LQR Bank.

Supports TWO slices:
1. "dense": standard dense quadratic cost r_base(x, u) = -(x^T Q x + u^T R u),
   exact analytical DARE Q*_k, pi*_k.
2. "sparse_highvar": reviewer-requested cross-episode high-variance / sparse-outcome slice
   where episodes start across heterogeneous radii (0.15x..1.8x) and receive sparse goal
   bonus +30.0 when ||x||_2 < 0.40 (tests cross-episode pooling of LapEq-AC vs per-episode
   Veto1i_ep_traj_norm!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import scipy.linalg
import torch


DEFAULT_SCALES = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
SHIFT_SCHEDULES = {
    "ordered": [-50.0, -5.0, 0.0, 5.0, 50.0, 200.0],
    "matched": [0.0, -5.0, 5.0, -50.0, 50.0, 200.0],
    "zero": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}


@dataclass
class LQRTaskSpec:
    task_id: int
    scale_c: float
    shift_d: float
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    P_star: np.ndarray
    K_star: np.ndarray
    context_vec: np.ndarray


class HeterogeneousLQRBank:
    def __init__(
        self,
        scales: List[float] = DEFAULT_SCALES,
        shifts: List[float] = SHIFT_SCHEDULES["matched"],
        gamma: float = 0.95,
        horizon: int = 50,
        obs_dim: int = 12,
        act_dim: int = 6,
        geom_seed: int = 2027,
        shift_mode: str = "return_equiv",
        reward_mode: str = "dense",  # "dense" or "sparse_highvar"
    ):
        assert len(scales) == len(shifts) == 6
        assert obs_dim == 12 and act_dim == 6
        self.num_tasks = 6
        self.scales = [float(c) for c in scales]
        self.shifts = [float(d) for d in shifts]
        self.gamma = float(gamma)
        self.horizon = int(horizon)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.shift_mode = shift_mode
        self.reward_mode = reward_mode

        rng = np.random.RandomState(geom_seed)
        q_rot, _ = np.linalg.qr(rng.randn(obs_dim, obs_dim))
        self.Q_rot = q_rot.astype(np.float32)

        ctx_basis, _ = np.linalg.qr(rng.randn(6, 6))
        ctx_basis = (2.0 * ctx_basis).astype(np.float32)

        self.tasks: List[LQRTaskSpec] = []
        for k in range(6):
            skew = rng.randn(6, 6)
            skew = 0.08 * (skew - skew.T)
            A = (0.96 * np.eye(6) + skew).astype(np.float64)
            eig_max = np.max(np.abs(np.linalg.eigvals(A)))
            A = A * (0.98 / eig_max)
            B = (0.35 * np.eye(6) + 0.03 * rng.randn(6, 6)).astype(np.float64)
            Q = (2.0 * np.eye(6)).astype(np.float64)
            R = (0.5 * np.eye(6)).astype(np.float64)

            sg = np.sqrt(self.gamma)
            P = scipy.linalg.solve_discrete_are(sg * A, sg * B, Q, R)
            K = np.linalg.solve(R + self.gamma * B.T @ P @ B, self.gamma * B.T @ P @ A)

            self.tasks.append(
                LQRTaskSpec(
                    task_id=k,
                    scale_c=self.scales[k],
                    shift_d=self.shifts[k],
                    A=A.astype(np.float32),
                    B=B.astype(np.float32),
                    Q=Q.astype(np.float32),
                    R=R.astype(np.float32),
                    P_star=P.astype(np.float32),
                    K_star=K.astype(np.float32),
                    context_vec=ctx_basis[k].astype(np.float32),
                )
            )

        self.A_all = np.stack([t.A for t in self.tasks], axis=0)
        self.B_all = np.stack([t.B for t in self.tasks], axis=0)
        self.K_all = np.stack([t.K_star for t in self.tasks], axis=0)
        self.ctx_all = np.stack([t.context_vec for t in self.tasks], axis=0)
        self.c_all = np.array(self.scales, dtype=np.float32)
        if shift_mode == "return_equiv":
            self.d_step_all = np.array([(1.0 - self.gamma) * d for d in self.shifts], dtype=np.float32)
        else:
            self.d_step_all = np.array(self.shifts, dtype=np.float32)

        self.base_opt_returns, self.base_zero_returns = self._calibrate_reference_returns()

    def _obs_from_x(self, x: np.ndarray, task_ids: np.ndarray) -> np.ndarray:
        raw = np.concatenate([x, self.ctx_all[task_ids]], axis=-1)
        return (raw @ self.Q_rot.T).astype(np.float32)

    def _base_reward(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        quad = -(2.0 * np.sum(x ** 2, axis=-1) + 0.5 * np.sum(u ** 2, axis=-1))
        if self.reward_mode == "sparse_highvar":
            dist = np.linalg.norm(x, axis=-1)
            # Sparse goal bonus + mild control cost (failed episodes stay flat near 0; successful get +10/step)
            bonus = (dist < 0.45).astype(np.float32) * 10.0
            return (bonus + 0.05 * quad).astype(np.float32)
        return quad.astype(np.float32)

    def _calibrate_reference_returns(self, n_ep: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        opt_rets = np.zeros(self.num_tasks, dtype=np.float64)
        zero_rets = np.zeros(self.num_tasks, dtype=np.float64)
        for k in range(self.num_tasks):
            rng = np.random.RandomState(9000 + k)
            tids = np.full(n_ep, k, dtype=np.int64)
            x0, _ = self.reset_batch(tids, rng)
            for mode in ("opt", "zero"):
                x = x0.copy()
                ret = np.zeros(n_ep, dtype=np.float64)
                for _ in range(self.horizon):
                    if mode == "opt":
                        u = np.clip(-(x @ self.K_all[k].T), -1.0, 1.0)
                    else:
                        u = np.zeros_like(x)
                    ret += self._base_reward(x, u)
                    x = x @ self.A_all[k].T + u @ self.B_all[k].T
                if mode == "opt":
                    opt_rets[k] = float(ret.mean())
                else:
                    zero_rets[k] = float(ret.mean())
        return opt_rets, zero_rets

    def reset_batch(self, task_ids: np.ndarray, rng: np.random.RandomState) -> Tuple[np.ndarray, np.ndarray]:
        n = len(task_ids)
        if self.reward_mode == "sparse_highvar":
            # High cross-episode radius heterogeneity (some easy near goal, some far)
            radii = rng.choice([0.2, 0.7, 1.5], size=(n, 1)).astype(np.float32)
            x = rng.uniform(-1.0, 1.0, size=(n, 6)).astype(np.float32) * radii
        else:
            x = rng.uniform(-1.0, 1.0, size=(n, 6)).astype(np.float32)
        obs = self._obs_from_x(x, task_ids)
        return x, obs

    def step_batch(
        self, x: np.ndarray, act: np.ndarray, task_ids: np.ndarray, rng: np.random.RandomState
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u = np.clip(act, -1.0, 1.0).astype(np.float32)
        r_base = self._base_reward(x, u)
        r_aff = self.c_all[task_ids] * r_base + self.d_step_all[task_ids]

        A_b = self.A_all[task_ids]
        B_b = self.B_all[task_ids]
        next_x = np.einsum("nij,nj->ni", A_b, x) + np.einsum("nij,nj->ni", B_b, u)
        next_x = (next_x + 0.01 * rng.randn(*x.shape)).astype(np.float32)
        next_x = np.clip(next_x, -5.0, 5.0)
        next_obs = self._obs_from_x(next_x, task_ids)
        return next_x, next_obs, r_aff.astype(np.float32), r_base.astype(np.float32)

    @torch.no_grad()
    def evaluate_policy(
        self,
        agent,
        eval_seed: int = 7777,
        episodes_per_task: int = 30,
    ) -> Dict[str, object]:
        per_task_opt: List[float] = []
        per_task_base_ret: List[float] = []
        per_task_act_mse: List[float] = []
        per_task_S_mean: List[float] = []
        per_task_mu_mean: List[float] = []
        per_task_entropy: List[float] = []
        edge_log_ratios: List[float] = []
        edge_ratios_sq: List[float] = []
        edge_gamma_ratios: List[float] = []

        for k in range(self.num_tasks):
            rng = np.random.RandomState(eval_seed + k * 100)
            tids = np.full(episodes_per_task, k, dtype=np.int64)
            x, obs = self.reset_batch(tids, rng)
            ret_base = np.zeros(episodes_per_task, dtype=np.float64)
            mse_acc = 0.0

            s_vals, mu_vals, ent_vals = [], [], []
            for _ in range(self.horizon):
                obs_t = torch.from_numpy(obs).to(agent.device, dtype=torch.float32)
                act_t = agent.select_action(obs_t, evaluate=True)
                act_np = act_t.cpu().numpy()

                u_star = np.clip(-(x @ self.K_all[k].T), -1.0, 1.0)
                mse_acc += float(np.mean((act_np - u_star) ** 2))

                if agent.cfg.algo == "sac":
                    obs_n = agent.obs_norm(obs_t)
                    _, logp_s, _ = agent.actor.sample(obs_n)
                    ent_vals.append(float((-logp_s).mean().item()))

                next_x, next_obs, _, r_b = self.step_batch(x, act_np, tids, rng)
                ret_base += r_b

                if agent.uses_sensor and agent.sensor is not None:
                    obs_n = agent.obs_norm(obs_t)
                    next_obs_t = torch.from_numpy(next_obs).to(agent.device, dtype=torch.float32)
                    next_obs_n = agent.obs_norm(next_obs_t)
                    mu_s, S_s = agent.sensor.decode_ema(obs_n)
                    _, S_sp = agent.sensor.decode_ema(next_obs_n)
                    s_vals.append(float(S_s.mean().item()))
                    mu_vals.append(float(mu_s.mean().item()))
                    ratio = (S_sp / S_s.clamp(min=1e-6)).cpu().numpy()
                    edge_log_ratios.extend(np.abs(np.log(np.clip(ratio, 1e-6, 1e6))).tolist())
                    edge_ratios_sq.extend((ratio ** 2).tolist())
                    edge_gamma_ratios.extend((self.gamma * ratio).tolist())

                x, obs = next_x, next_obs

            mean_base = float(ret_base.mean())
            denom = max(self.base_opt_returns[k] - self.base_zero_returns[k], 1e-6)
            opt_score = (mean_base - self.base_zero_returns[k]) / denom
            per_task_base_ret.append(mean_base)
            per_task_opt.append(float(opt_score))
            per_task_act_mse.append(mse_acc / self.horizon)
            per_task_S_mean.append(float(np.mean(s_vals)) if s_vals else 0.0)
            per_task_mu_mean.append(float(np.mean(mu_vals)) if mu_vals else 0.0)
            per_task_entropy.append(float(np.mean(ent_vals)) if ent_vals else 0.0)

        r2_log_scale = None
        if any(v > 0 for v in per_task_S_mean):
            log_c = np.log10(np.array(self.scales, dtype=np.float64))
            log_s = np.log10(np.clip(np.array(per_task_S_mean, dtype=np.float64), 1e-6, 1e12))
            corr = np.corrcoef(log_c, log_s)[0, 1]
            r2_log_scale = float(corr ** 2) if np.isfinite(corr) else 0.0

        inv_g2 = 1.0 / (self.gamma ** 2)
        return {
            "mean_opt": float(np.mean(per_task_opt)),
            "low_scale_opt": float(np.mean(per_task_opt[:2])),
            "high_scale_opt": float(np.mean(per_task_opt[4:])),
            "per_task_opt": per_task_opt,
            "per_task_base_ret": per_task_base_ret,
            "per_task_act_mse": per_task_act_mse,
            "per_task_S_mean": per_task_S_mean,
            "per_task_mu_mean": per_task_mu_mean,
            "per_task_entropy": per_task_entropy,
            "r2_log_scale": r2_log_scale,
            "edge_abs_log_ratio_mean": float(np.mean(edge_log_ratios)) if edge_log_ratios else None,
            "edge_abs_log_ratio_p95": float(np.percentile(edge_log_ratios, 95)) if edge_log_ratios else None,
            "edge_sq_ratio_mean": float(np.mean(edge_ratios_sq)) if edge_ratios_sq else None,
            "inv_gamma_sq_bound": round(inv_g2, 5),
            "edge_gamma_ratio_p95": float(np.percentile(edge_gamma_ratios, 95)) if edge_gamma_ratios else None,
            "edge_gamma_ratio_max": float(np.max(edge_gamma_ratios)) if edge_gamma_ratios else None,
        }
