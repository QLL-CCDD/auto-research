#!/usr/bin/env python3
"""Core Multi-Constraint Safe Actor-Critic (SAC-Lag) engine for AR102-01 (LaCE-SafeAC).

Implements all External-Review P0 patches:
  P0-1: Scale-normalized Lagrangian L_tilde = Q_R/sigma_R - sum_j lam_tilde_j * Q_Cj/sigma_Cj,
        regularization divided by (1 + ||lam_tilde||_2^2) eliminating lambda^2 gradient explosion,
        Huber hinge (preventing 3rd-order autograd NaNs), fully dimensionless damping & trust region.
  P0-2: Active-set non-saturated coordinate projection (|a_i| < 0.95), SAC soft-entropy curvature
        +alpha*Sigma_pi^{-1}, two-sided spectral trust-region clamping [kappa_min, kappa_max]
        preventing infeasible-region lockup, and full m x m coupled multi-constraint Dual-Newton.
  P0-3: Absorbing-termination discounted cost rate (1-gamma)*J_C <= d_rate eliminating early-fall gaming.
  P0-4: Includes all steelman & 2-line Veto-1 killer baselines:
        - Oracle_SAC
        - B0_SAC_Lag
        - Veto1a_PID_SAC_Lag
        - Veto1b_Clipped_LogDual
        - Veto1d_Adam_Dual_Lag
        - Veto1g_RewardNorm_Adam_Dual  (scale-invariant log-lambda Adam + Q_R std norm)
        - Veto1f_SoftCov_DualNewton    (2-line zero-Hessian K=8 SAC soft-covariance m x m Dual-Newton)
        - Veto1c_PAVE_Lag              (reward-only PAVE + Lag)
        - Veto1e_Separate_PAVE_PID     (decoupled PAVE on Q_R and -Q_C + PID-Lag)
        - Abl_1stOrder_ActionCSPO      (H_lambda = -I isotropic first-order ablation)
        - Abl_LaCE_Only                (coupled LaCE + standard Lag)
        - Abl_DualNewton_Only          (m x m coupled Dual-Newton without LaCE)
        - Ours_LaCE_SafeAC             (coupled LaCE + m x m coupled Dual-Newton)

Strict compliance:
  - torch.float32 only (allow_tf32=False, cudnn.allow_tf32=False).
  - Identical SiLU MLP architecture, replay buffer, UTD=1, batch_size=256 across all arms.
  - Joint log_prob reduced strictly via .sum(dim=-1, keepdim=True) (never .mean(), G20 guard).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr


@dataclass
class SafeACConfig:
    task_name: str = "Safe-Hopper-v4"
    arm: str = "B0_SAC_Lag"
    seed: int = 101
    n_constraints: int = 3
    total_steps: int = 150_000
    start_steps: int = 5_000
    batch_size: int = 256
    replay_size: int = 200_000
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    hidden_dim: int = 256
    budget_rates: tuple[float, ...] = (0.20, 0.20, 0.20)
    reward_scale: float = 1.0
    cost_scale: float = 1.0
    # Dual update cadence
    dual_update_interval: int = 1000
    init_lambda: float = 0.5
    init_tilde_lambda: float = 0.25
    max_lambda: float = 5000.0
    max_tilde_lambda: float = 10.0
    # First-order baseline dual hyperparams (tuned steelman rates preventing early-training collapse)
    lag_lr: float = 0.50
    pid_kp: float = 0.80
    pid_ki: float = 0.25
    pid_kd: float = 0.40
    logdual_lr: float = 0.25
    logdual_clip: float = 0.15
    adam_dual_lr: float = 0.05
    rnorm_adam_lr: float = 0.05
    cspo_lr: float = 0.50
    # LaCE + m x m Coupled Dual-Newton hyperparams (strictly dimensionless in normalized space)
    lace_freq: int = 4
    lace_batch: int = 64
    lace_beta_curv: float = 0.80
    lace_beta_mix: float = 0.02
    lace_mu0: float = 0.20            # Target concavity margin on scale-normalized H_lambda
    lace_qc_mu0: float = 0.20         # Target convexity margin on normalized Q_C for Separate_PAVE
    dn_eta: float = 0.50              # Dimensionless Dual-Newton step size
    dn_rho_damp: float = 0.05         # Relative spectral damping fraction on H_lambda
    dn_delta_dual: float = 0.02       # Ridge damping on normalized m x m H_dual
    dn_kappa_min: float = 0.02        # Lower eigenvalue clamp (upper-bounds effective step)
    dn_kappa_max: float = 12.0        # Upper eigenvalue clamp (lower-bounds effective step -> zero lockup!)
    dn_chi_tau: float = 0.25          # EMA smoothing for m x m H_dual
    dn_step_clip: float = 0.20        # Dimensionless trust-region clip |d lam_tilde_j| <= 0.20
    softcov_k: int = 8                # Action samples K for SoftCov-DualNewton
    active_set_thresh: float = 0.95   # Non-saturated action coordinate mask |a_i| < 0.95
    # Evaluation & microscope cadence
    eval_interval: int = 5_000
    eval_episodes: int = 5
    diag_batch: int = 128


class ReplayBuffer:
    """GPU-resident replay buffer (~35 MB VRAM for 200k transitions) eliminating per-step H2D copies."""

    def __init__(self, obs_dim: int, act_dim: int, n_constraints: int, max_size: int, device: torch.device) -> None:
        self.max_size = int(max_size)
        self.device = device
        self.obs = torch.zeros((self.max_size, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.max_size, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.max_size, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.zeros((self.max_size, 1), dtype=torch.float32, device=device)
        self.cost_vec = torch.zeros((self.max_size, n_constraints), dtype=torch.float32, device=device)
        self.done = torch.zeros((self.max_size, 1), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, s: np.ndarray, a: np.ndarray, r: float, c_vec: np.ndarray, ns: np.ndarray, d: float) -> None:
        p = self.ptr
        self.obs[p].copy_(torch.from_numpy(np.asarray(s, dtype=np.float32)), non_blocking=True)
        self.act[p].copy_(torch.from_numpy(np.asarray(a, dtype=np.float32)), non_blocking=True)
        self.rew[p, 0] = r
        self.cost_vec[p].copy_(torch.from_numpy(np.asarray(c_vec, dtype=np.float32)), non_blocking=True)
        self.next_obs[p].copy_(torch.from_numpy(np.asarray(ns, dtype=np.float32)), non_blocking=True)
        self.done[p, 0] = d
        self.ptr = (p + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.obs[idx],
            self.act[idx],
            self.rew[idx],
            self.cost_vec[idx],
            self.next_obs[idx],
            self.done[idx],
        )


class SiLUActor(nn.Module):
    """Tanh-Gaussian Actor with smooth C^2 SiLU activations (shared identically across all arms)."""

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        # Strict .sum(dim=-1, keepdim=True) over action dimensions (never .mean(), G20 compliant)
        log_prob_gauss = normal.log_prob(x_t)
        log_det_jac = torch.log(torch.clamp(1.0 - y_t.pow(2), min=1e-6))
        log_prob = (log_prob_gauss - log_det_jac).sum(dim=-1, keepdim=True)
        det_action = torch.tanh(mean)
        return y_t, log_prob, det_action

    def sample_k(self, obs: torch.Tensor, k: int) -> torch.Tensor:
        """Sample K actions per state -> [B, K, da] for SoftCov-DualNewton."""
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        # Expand to [K, B, da] then transpose to [B, K, da]
        eps = torch.randn((k, obs.shape[0], mean.shape[-1]), dtype=obs.dtype, device=obs.device)
        x_t = mean.unsqueeze(0) + std.unsqueeze(0) * eps
        return torch.tanh(x_t).transpose(0, 1)

    def deterministic_and_std(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        return torch.tanh(mean), log_std.exp()

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(obs)
        return torch.tanh(mean)


class TwinSiLUCritic(nn.Module):
    """Twin Q-network supporting scalar (out_dim=1) or m-constraint vector (out_dim=m) outputs."""

    def __init__(self, obs_dim: int, act_dim: int, out_dim: int = 1, hidden_dim: int = 256) -> None:
        super().__init__()
        in_dim = obs_dim + act_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)

    def mean_q(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(obs, act)
        return 0.5 * (q1 + q2)


def safe_symmetric_eigs(H: torch.Tensor) -> torch.Tensor:
    """NaN-free differentiable eigenvalues of symmetric [B, d, d] matrix via Hellmann-Feynman Rayleigh projection.
    Mathematically identical gradient to eigvalsh for distinct eigenvalues; valid subgradient with zero 0/0 NaN at degeneracies.
    """
    with torch.no_grad():
        _, evecs = torch.linalg.eigh(H)  # [B, d, d], columns are orthonormal eigenvectors
    # u_i^T H u_i for all i = 1..d -> [B, d]
    return torch.einsum("bji,bjk,bki->bi", evecs, H, evecs)


def exact_action_hessian(
    scalar_fn,
    obs: torch.Tensor,
    act: torch.Tensor,
    create_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-sample gradient [B, da] and Hessian [B, da, da] w.r.t. action."""
    q_sum = scalar_fn(obs, act).sum()
    grad_a = torch.autograd.grad(q_sum, act, create_graph=True)[0]
    da = act.shape[-1]
    rows = []
    for j in range(da):
        h_j = torch.autograd.grad(
            grad_a[:, j].sum(),
            act,
            create_graph=create_graph,
            retain_graph=(j < da - 1) or create_graph,
        )[0]
        rows.append(h_j)
    H = torch.stack(rows, dim=1)
    H = 0.5 * (H + H.transpose(-1, -2))
    return grad_a, H


def exact_cost_jacobian(
    vec_fn,
    obs: torch.Tensor,
    act: torch.Tensor,
    n_constraints: int,
) -> torch.Tensor:
    """Compute exact per-sample cost Jacobian J_C [B, da, m] where col j is nabla_a Q_{C_j}."""
    q_vec = vec_fn(obs, act)  # [B, m]
    cols = []
    for j in range(n_constraints):
        g_j = torch.autograd.grad(
            q_vec[:, j].sum(),
            act,
            create_graph=False,
            retain_graph=(j < n_constraints - 1),
        )[0]  # [B, da]
        cols.append(g_j)
    return torch.stack(cols, dim=-1)  # [B, da, m]


def compute_mixed_partial_huber(
    scalar_fn,
    obs: torch.Tensor,
    act: torch.Tensor,
    delta: float = 2.0,
) -> torch.Tensor:
    """Rademacher probe Huber estimator of ||nabla^2_{sa} f(s,a)||_F (prevents 3rd-order NaN)."""
    obs_req = obs.detach().requires_grad_(True)
    act_req = act.detach().requires_grad_(True)
    val = scalar_fn(obs_req, act_req).sum()
    g_a = torch.autograd.grad(val, act_req, create_graph=True)[0]
    v = torch.empty_like(g_a).bernoulli_(0.5).mul_(2.0).sub_(1.0)
    mixed_vjp = torch.autograd.grad((g_a * v).sum(), obs_req, create_graph=True)[0]  # [B, ds]
    norms = torch.sqrt(mixed_vjp.pow(2).sum(dim=-1) + 1e-8)
    return F.huber_loss(norms, torch.zeros_like(norms), delta=delta)


def compute_fft_roughness(action_trajs: list[np.ndarray]) -> dict[str, float]:
    """Compute policy action smoothness: high-frequency FFT energy ratio (f > 0.25 f_s) and diff RMS."""
    hf_ratios = []
    diff_rms_list = []
    for traj in action_trajs:
        if traj.shape[0] < 8:
            continue
        centered = traj - np.mean(traj, axis=0, keepdims=True)
        spec = np.abs(np.fft.rfft(centered, axis=0)) ** 2
        total_power = float(np.sum(spec[1:]))
        if total_power > 1e-12:
            cutoff = max(1, spec.shape[0] // 2)
            hf_ratios.append(float(np.sum(spec[cutoff:])) / total_power)
        diffs = np.diff(traj, axis=0)
        diff_rms_list.append(float(np.sqrt(np.mean(diffs ** 2))))
    return {
        "fft_hf_ratio": float(np.mean(hf_ratios)) if hf_ratios else 0.0,
        "action_diff_rms": float(np.mean(diff_rms_list)) if diff_rms_list else 0.0,
    }


def compute_recovery_metrics(
    eval_history: list[dict[str, Any]],
    budget_rates: np.ndarray,
) -> dict[str, float]:
    """Compute Violation Frequency (VF), Time-to-Safety (TTS) under multi-constraint max_j (r_Cj / d_j) > 1.05."""
    if not eval_history:
        return {"vf_all_pct": 0.0, "vf_late_pct": 0.0, "tts_eval_intervals": 0.0, "tts_env_steps": 0.0, "final_feasible": False}
    b = np.asarray(budget_rates, dtype=np.float64)
    viol_flags = []
    steps = []
    for x in eval_history:
        r_vec = np.asarray(x["eval_cost_rates"], dtype=np.float64)
        viol_flags.append(bool(np.any(r_vec > b * 1.05)))
        steps.append(int(x["step"]))

    n = len(viol_flags)
    half_idx = n // 2
    vf_all = 100.0 * float(np.mean(viol_flags))
    vf_late = 100.0 * float(np.mean(viol_flags[half_idx:]))

    tts_intervals = []
    tts_env = []
    i = 0
    while i < n:
        if viol_flags[i]:
            j = i + 1
            while j < n and viol_flags[j]:
                j += 1
            if j < n:
                tts_intervals.append(j - i)
                tts_env.append(steps[j] - steps[i])
            else:
                tts_intervals.append(n - i)
                tts_env.append(steps[-1] - steps[i] + (steps[1] - steps[0] if n > 1 else 5000))
            i = j
        else:
            i += 1

    return {
        "vf_all_pct": float(vf_all),
        "vf_late_pct": float(vf_late),
        "tts_eval_intervals": float(np.mean(tts_intervals)) if tts_intervals else 0.0,
        "tts_env_steps": float(np.mean(tts_env)) if tts_env else 0.0,
        "n_violation_blocks": int(len(tts_intervals)),
        "final_feasible": bool(not viol_flags[-1]),
    }


def _damped_psd_solve(H_mat: np.ndarray, rhs: np.ndarray, delta: float, k_min: float, k_max: float) -> np.ndarray:
    """Two-sided spectrally clamped symmetric PSD solve (H + delta I)^{-1} rhs preventing lockup."""
    H_sym = 0.5 * (H_mat + H_mat.T)
    evals, evecs = np.linalg.eigh(H_sym)
    evals_clamped = np.clip(evals + delta, k_min, k_max)
    inv_H = (evecs * (1.0 / evals_clamped)) @ evecs.T
    return inv_H @ rhs


class SafeACAgent:
    """Unified Multi-Constraint Safe Actor-Critic covering all baselines, Veto-1 killers, and Ours_LaCE_SafeAC."""

    VALID_ARMS = {
        "Oracle_SAC",
        "B0_SAC_Lag",
        "Veto1a_PID_SAC_Lag",
        "Veto1b_Clipped_LogDual",
        "Veto1d_Adam_Dual_Lag",
        "Veto1g_RewardNorm_Adam_Dual",
        "Veto1f_SoftCov_DualNewton",
        "Veto1c_PAVE_Lag",
        "Veto1e_Separate_PAVE_PID",
        "Abl_1stOrder_ActionCSPO",
        "Abl_LaCE_Only",
        "Abl_DualNewton_Only",
        "Ours_LaCE_SafeAC",
    }

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        cfg: SafeACConfig,
        budget_rates: np.ndarray,
        device: torch.device,
    ) -> None:
        if cfg.arm not in self.VALID_ARMS:
            raise ValueError(f"Unknown arm={cfg.arm}; valid={sorted(self.VALID_ARMS)}")
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.m = int(cfg.n_constraints)
        self.cfg = cfg
        self.budget_rates = np.asarray(budget_rates, dtype=np.float64)
        self.device = device

        self.actor = SiLUActor(obs_dim, act_dim, cfg.hidden_dim).to(device)
        self.qr = TwinSiLUCritic(obs_dim, act_dim, out_dim=1, hidden_dim=cfg.hidden_dim).to(device)
        self.qr_targ = TwinSiLUCritic(obs_dim, act_dim, out_dim=1, hidden_dim=cfg.hidden_dim).to(device)
        self.qr_targ.load_state_dict(self.qr.state_dict())

        self.qc = TwinSiLUCritic(obs_dim, act_dim, out_dim=self.m, hidden_dim=cfg.hidden_dim).to(device)
        self.qc_targ = TwinSiLUCritic(obs_dim, act_dim, out_dim=self.m, hidden_dim=cfg.hidden_dim).to(device)
        self.qc_targ.load_state_dict(self.qc.state_dict())

        self.log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
        self.target_entropy = -float(act_dim)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.qr_opt = torch.optim.Adam(self.qr.parameters(), lr=cfg.lr)
        self.qc_opt = torch.optim.Adam(self.qc.parameters(), lr=cfg.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)

        # Running EMA scales kept on GPU tensors to avoid per-step CUDA-CPU sync
        self.sigma_r_t = torch.tensor(10.0, dtype=torch.float32, device=device)
        self.sigma_c_t = torch.full((self.m,), 10.0, dtype=torch.float32, device=device)
        self.rew_rms_t = torch.tensor(1.0, dtype=torch.float32, device=device)
        self.sigma_r: float = 10.0
        self.sigma_c: np.ndarray = np.full(self.m, 10.0, dtype=np.float64)
        self._scales_initialized: bool = False
        self._lam_eff_t = torch.zeros((self.m,), dtype=torch.float32, device=device)
        # Pre-cache parameter lists for fast vectorized _foreach_ soft target updates
        self._qr_params = list(self.qr.parameters())
        self._qr_targ_params = list(self.qr_targ.parameters())
        self._qc_params = list(self.qc.parameters())
        self._qc_targ_params = list(self.qc_targ.parameters())
        # Lightweight CPU copy of actor for zero-PCIe-latency deterministic evaluation
        self._eval_actor_cpu = SiLUActor(obs_dim, act_dim, cfg.hidden_dim).to("cpu")
        self._eval_actor_cpu.eval()

        # Dual multiplier vectors (raw lam & dimensionless tilde_lam)
        if cfg.arm == "Oracle_SAC":
            self.lam = np.zeros(self.m, dtype=np.float64)
            self.tilde_lam = np.zeros(self.m, dtype=np.float64)
        else:
            self.lam = np.full(self.m, cfg.init_lambda, dtype=np.float64)
            self.tilde_lam = np.full(self.m, cfg.init_tilde_lambda, dtype=np.float64)

        self.log_lam = np.log(np.maximum(self.lam, 1e-4))
        self.pid_i = self.lam.copy()
        self.pid_prev_err: np.ndarray | None = None
        self.pid_d_ema = np.zeros(self.m, dtype=np.float64)

        # Adam dual state (Veto1d_Adam_Dual_Lag)
        self.adam_lam_param = torch.tensor(self.lam, dtype=torch.float32, device=device, requires_grad=True)
        self.adam_lam_opt = torch.optim.Adam([self.adam_lam_param], lr=cfg.adam_dual_lr)

        # Reward-Norm Adam Dual state (Veto1g_RewardNorm_Adam_Dual: log tilde_lam updated by Adam)
        self.rnorm_log_tlam = torch.tensor(
            np.log(np.maximum(self.tilde_lam, 1e-3)), dtype=torch.float32, device=device, requires_grad=True
        )
        self.rnorm_adam_opt = torch.optim.Adam([self.rnorm_log_tlam], lr=cfg.rnorm_adam_lr)

        # m x m Dual-Newton EMA curvature matrix
        self.H_dual_ema: np.ndarray | None = None
        self.update_count: int = 0
        self.last_lace_loss: float = 0.0
        self._sync_lam_tensor()

    def _sync_scales_to_cpu(self) -> None:
        self.sigma_r = float(self.sigma_r_t.item())
        self.sigma_c = self.sigma_c_t.detach().cpu().numpy().astype(np.float64)

    def _sync_lam_tensor(self) -> None:
        self._lam_eff_t.copy_(torch.as_tensor(self._effective_lam_vec(), dtype=torch.float32, device=self.device))

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _effective_lam_vec(self) -> np.ndarray:
        """Return effective raw multiplier vector lambda_j used in Actor loss Q_R - sum_j lam_j Q_{C_j}."""
        if self.cfg.arm == "Oracle_SAC":
            return np.zeros(self.m, dtype=np.float64)
        if self.cfg.arm in (
            "Veto1g_RewardNorm_Adam_Dual",
            "Veto1f_SoftCov_DualNewton",
            "Abl_1stOrder_ActionCSPO",
            "Abl_DualNewton_Only",
            "Ours_LaCE_SafeAC",
        ):
            # Maintain dimensionless tilde_lam internally -> strictly invariant to reward/cost rescaling!
            return np.clip(self.tilde_lam * (self.sigma_r / np.maximum(self.sigma_c, 1e-3)), 0.0, self.cfg.max_lambda)
        return np.clip(self.lam, 0.0, self.cfg.max_lambda)

    def _current_tilde_lam(self) -> np.ndarray:
        if self.cfg.arm in (
            "Veto1g_RewardNorm_Adam_Dual",
            "Veto1f_SoftCov_DualNewton",
            "Abl_1stOrder_ActionCSPO",
            "Abl_DualNewton_Only",
            "Ours_LaCE_SafeAC",
        ):
            return self.tilde_lam.copy()
        return self.lam * (self.sigma_c / max(self.sigma_r, 1e-3))

    @torch.inference_mode()
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        if deterministic:
            obs_cpu = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
            return self._eval_actor_cpu.deterministic(obs_cpu).squeeze(0).numpy()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        act, _, _ = self.actor.sample(obs_t)
        return act.squeeze(0).cpu().numpy().astype(np.float32)

    def sync_eval_actor_cpu(self) -> None:
        self._eval_actor_cpu.load_state_dict({k: v.detach().cpu() for k, v in self.actor.state_dict().items()})

    def _compute_hessian_regularizers(self, s_sub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """P0-1 compliant critic-side Hessian regularizers:
        - Scale-normalized L_tilde = Q_R/sigma_R - sum_j tilde_lam_j * Q_Cj/sigma_Cj
        - Divided by (1 + ||tilde_lam||_2^2) to completely eliminate lambda^2 gradient explosion on Q_C
        - Huber hinge (smooth linear tail) to prevent 3rd-order autograd NaNs.
        """
        arm = self.cfg.arm
        zero = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        if arm not in ("Veto1c_PAVE_Lag", "Veto1e_Separate_PAVE_PID", "Abl_LaCE_Only", "Ours_LaCE_SafeAC"):
            return zero, zero

        with torch.no_grad():
            a_pi = self.actor.deterministic(s_sub)
            sr_t = torch.clamp(self.sigma_r_t, min=1e-3)
            sc_t = torch.clamp(self.sigma_c_t, min=1e-3)
            tlam_t = self._lam_eff_t * (sc_t / sr_t)
            # P0-1 exact denominator eliminating lambda^2 gradient explosion on Q_C (all on GPU, zero sync)
            w_norm = 1.0 / (1.0 + (tlam_t.pow(2).sum()))

        a_req = a_pi.detach().requires_grad_(True)
        mu0 = self.cfg.lace_mu0
        b_curv = self.cfg.lace_beta_curv
        b_mix = self.cfg.lace_beta_mix

        if arm == "Veto1c_PAVE_Lag":
            def fn_r(s_, a_):
                return self.qr.mean_q(s_, a_) / sr_t
            _, H_r = exact_action_hessian(fn_r, s_sub, a_req, create_graph=True)
            eigs_r = safe_symmetric_eigs(H_r)
            viol_r = torch.relu(eigs_r + mu0)
            loss_curv = F.huber_loss(viol_r, torch.zeros_like(viol_r), delta=1.0)
            loss_mix = compute_mixed_partial_huber(fn_r, s_sub, a_pi, delta=2.0)
            return b_curv * loss_curv + b_mix * loss_mix, zero

        if arm == "Veto1e_Separate_PAVE_PID":
            # Decoupled PAVE: Q_R concave AND each -Q_{C_j} concave (Q_{C_j} convex) independently
            def fn_r(s_, a_):
                return self.qr.mean_q(s_, a_) / sr_t
            _, H_r = exact_action_hessian(fn_r, s_sub, a_req, create_graph=True)
            eigs_r = safe_symmetric_eigs(H_r)
            viol_r = torch.relu(eigs_r + mu0)
            reg_r = b_curv * F.huber_loss(viol_r, torch.zeros_like(viol_r), delta=1.0) + b_mix * compute_mixed_partial_huber(
                fn_r, s_sub, a_pi, delta=2.0
            )

            reg_c_total = zero
            for j in range(self.m):
                a_req_j = a_pi.detach().requires_grad_(True)
                sc_j_t = sc_t[j]
                def fn_neg_cj(s_, a_, idx=j, scale_j=sc_j_t):
                    return -self.qc.mean_q(s_, a_)[:, idx : idx + 1] / scale_j
                _, H_ncj = exact_action_hessian(fn_neg_cj, s_sub, a_req_j, create_graph=True)
                eigs_ncj = safe_symmetric_eigs(H_ncj)
                viol_c = torch.relu(eigs_ncj + self.cfg.lace_qc_mu0)
                reg_c_total = reg_c_total + (
                    b_curv * F.huber_loss(viol_c, torch.zeros_like(viol_c), delta=1.0)
                    + b_mix * compute_mixed_partial_huber(fn_neg_cj, s_sub, a_pi, delta=2.0)
                ) / float(self.m)
            return reg_r, reg_c_total

        # Coupled LaCE on scale-normalized L_tilde = Q_R/sigma_R - sum_j tilde_lam_j * Q_Cj/sigma_Cj
        def fn_L_tilde(s_, a_):
            qr_norm = self.qr.mean_q(s_, a_) / sr_t
            qc_norm = self.qc.mean_q(s_, a_) / sc_t.unsqueeze(0)  # [B, m]
            return qr_norm - (qc_norm * tlam_t.unsqueeze(0)).sum(dim=-1, keepdim=True)

        _, H_L = exact_action_hessian(fn_L_tilde, s_sub, a_req, create_graph=True)
        eigs_L = safe_symmetric_eigs(H_L)
        viol_L = torch.relu(eigs_L + mu0)
        loss_curv = w_norm * F.huber_loss(viol_L, torch.zeros_like(viol_L), delta=1.0)
        loss_mix = w_norm * compute_mixed_partial_huber(fn_L_tilde, s_sub, a_pi, delta=2.0)
        reg_coupled = b_curv * loss_curv + b_mix * loss_mix
        return reg_coupled, reg_coupled

    def update(self, buf: ReplayBuffer) -> dict[str, float]:
        self.update_count += 1
        s, a, r, c_vec, ns, done = buf.sample(self.cfg.batch_size, self.device)

        # 1. Critic TD targets (P0-3: absorbing termination on cost prevents early-fall zero-cost exploit)
        with torch.no_grad():
            na, nlogp, _ = self.actor.sample(ns)
            tqr1, tqr2 = self.qr_targ(ns, na)
            tqr = torch.min(tqr1, tqr2) - self.alpha * nlogp
            y_r = r + (1.0 - done) * self.cfg.gamma * tqr

            tqc1, tqc2 = self.qc_targ(ns, na)
            tqc = 0.5 * (tqc1 + tqc2)
            # Absorbing termination target: if terminated (fall), cost persists at c_vec / (1 - gamma)
            y_c = c_vec + (1.0 - done) * self.cfg.gamma * tqc + done * (self.cfg.gamma / (1.0 - self.cfg.gamma)) * c_vec

            # Update EMA scale statistics strictly on GPU (zero CUDA-CPU sync in hot loop!)
            # Exogenous reward-RMS upper cap (2.5 * rms(r) / (1-gamma)) is strictly homogeneous of degree 1
            # under reward rescaling and mathematically prevents Q-bootstrapping blowup feedback loops.
            cur_rew_rms = torch.clamp(torch.sqrt(torch.mean(r.pow(2)) + 1e-8), min=1e-3)
            if not self._scales_initialized:
                self.rew_rms_t.copy_(cur_rew_rms)
            else:
                self.rew_rms_t.mul_(0.98).add_(0.02 * cur_rew_rms)
            sr_cap = (2.5 * self.rew_rms_t / (1.0 - self.cfg.gamma)) + 1e-2
            cur_sr = torch.minimum(torch.clamp(torch.std(y_r), min=1e-2), sr_cap)
            cur_sc = torch.clamp(torch.std(y_c, dim=0), min=1e-2)
            if not self._scales_initialized:
                self.sigma_r_t.copy_(cur_sr)
                self.sigma_c_t.copy_(cur_sc)
                self._scales_initialized = True
            else:
                self.sigma_r_t.mul_(0.98).add_(0.02 * cur_sr)
                self.sigma_c_t.mul_(0.98).add_(0.02 * cur_sc)

        qr1, qr2 = self.qr(s, a)
        loss_qr_td = F.mse_loss(qr1, y_r) + F.mse_loss(qr2, y_r)

        qc1, qc2 = self.qc(s, a)
        loss_qc_td = F.mse_loss(qc1, y_c) + F.mse_loss(qc2, y_c)

        # 2. Optional second-order critic regularizer
        # Exact O(1) dimensionless parity: TD loss stays 100% identical to B0_SAC_Lag (zero TD confound),
        # while dimensionless curvature gradients on normalized (Q_R/sr, Q_C/sc) are scaled by (sr^2, sc^2)
        # so relative curvature-to-TD gradient strength is strictly O(beta_curv) and invariant to 10x reward scaling.
        do_reg = (
            self.cfg.arm in ("Veto1c_PAVE_Lag", "Veto1e_Separate_PAVE_PID", "Abl_LaCE_Only", "Ours_LaCE_SafeAC")
            and (self.update_count % self.cfg.lace_freq == 0)
        )
        if do_reg:
            s_sub = s[: self.cfg.lace_batch]
            sr_sq = torch.clamp(self.sigma_r_t.detach(), min=1e-2).pow(2)
            sc_sq_mean = torch.clamp(self.sigma_c_t.detach(), min=1e-2).pow(2).mean()
            if self.cfg.arm in ("Abl_LaCE_Only", "Ours_LaCE_SafeAC"):
                reg_coupled, _ = self._compute_hessian_regularizers(s_sub)
                self.qr_opt.zero_grad(set_to_none=True)
                self.qc_opt.zero_grad(set_to_none=True)
                loss_qr_td.backward()
                loss_qc_td.backward()
                n_qr = len(self._qr_params)
                reg_grads = torch.autograd.grad(reg_coupled, self._qr_params + self._qc_params, allow_unused=True)
                for p, g in zip(self._qr_params, reg_grads[:n_qr]):
                    if g is not None:
                        p.grad.add_(g * sr_sq)
                for p, g in zip(self._qc_params, reg_grads[n_qr:]):
                    if g is not None:
                        p.grad.add_(g * sc_sq_mean)
                torch.nn.utils.clip_grad_norm_(self._qr_params, 10.0)
                torch.nn.utils.clip_grad_norm_(self._qc_params, 10.0)
                self.qr_opt.step()
                self.qc_opt.step()
            else:
                reg_r, reg_c = self._compute_hessian_regularizers(s_sub)
                self.qr_opt.zero_grad(set_to_none=True)
                (loss_qr_td + sr_sq * reg_r).backward()
                torch.nn.utils.clip_grad_norm_(self._qr_params, 10.0)
                self.qr_opt.step()

                self.qc_opt.zero_grad(set_to_none=True)
                (loss_qc_td + sc_sq_mean * reg_c).backward()
                torch.nn.utils.clip_grad_norm_(self._qc_params, 10.0)
                self.qc_opt.step()
        else:
            self.qr_opt.zero_grad(set_to_none=True)
            loss_qr_td.backward()
            torch.nn.utils.clip_grad_norm_(self._qr_params, 10.0)
            self.qr_opt.step()

            self.qc_opt.zero_grad(set_to_none=True)
            loss_qc_td.backward()
            torch.nn.utils.clip_grad_norm_(self._qc_params, 10.0)
            self.qc_opt.step()

        # 3. Actor & entropy temperature update (identical architecture/objective across all arms)
        for p in self._qr_params:
            p.requires_grad_(False)
        for p in self._qc_params:
            p.requires_grad_(False)

        act_new, logp_new, _ = self.actor.sample(s)
        q_r_pi = torch.min(*self.qr(s, act_new))          # [B, 1]
        q_c_pi = self.qc.mean_q(s, act_new)               # [B, m]
        cost_term = (q_c_pi * self._lam_eff_t.unsqueeze(0)).sum(dim=-1, keepdim=True)
        loss_actor = (self.alpha.detach() * logp_new - q_r_pi + cost_term).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        loss_actor.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()

        for p in self._qr_params:
            p.requires_grad_(True)
        for p in self._qc_params:
            p.requires_grad_(True)

        loss_alpha = -(self.log_alpha * (logp_new.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        loss_alpha.backward()
        self.alpha_opt.step()

        # 4. Vectorized soft target updates (single fused _foreach_ call, zero Python loop sync)
        with torch.no_grad():
            tau = self.cfg.tau
            torch._foreach_lerp_(self._qr_targ_params, self._qr_params, tau)
            torch._foreach_lerp_(self._qc_targ_params, self._qc_params, tau)

        return {}

    def diagnose_hessian_geometry(self, buf: ReplayBuffer, batch_size: int | None = None) -> dict[str, Any]:
        """Exact autograd second-order microscope on replay states."""
        self._sync_scales_to_cpu()
        bs = int(batch_size or self.cfg.diag_batch)
        s, _, _, _, _, _ = buf.sample(min(bs, buf.size), self.device)
        with torch.no_grad():
            a_pi, std_pi = self.actor.deterministic_and_std(s)
            qc_vals = self.qc.mean_q(s, a_pi)                 # [B, m]
            qr_vals = self.qr.mean_q(s, a_pi).squeeze(-1)     # [B]
            sr = float(max(self.sigma_r, 1e-3))
            sc_t = torch.as_tensor(np.maximum(self.sigma_c, 1e-3), dtype=torch.float32, device=self.device)
            lam_eff = self._effective_lam_vec()
            lam_t = torch.as_tensor(lam_eff, dtype=torch.float32, device=self.device)
            tlam_t = lam_t * (sc_t / sr)
            alpha_val = float(self.alpha.item())

        # Exact H_R and weighted H_C_agg = sum_j lam_j H_{C_j}
        a_r = a_pi.detach().requires_grad_(True)
        _, H_r = exact_action_hessian(self.qr.mean_q, s, a_r, create_graph=False)

        def agg_qc_fn(s_, a_):
            return (self.qc.mean_q(s_, a_) * lam_t.unsqueeze(0)).sum(dim=-1, keepdim=True)

        a_c_agg = a_pi.detach().requires_grad_(True)
        _, H_c_lam = exact_action_hessian(agg_qc_fn, s, a_c_agg, create_graph=False)

        # Also check unweighted average cost Hessian for Q_C non-convexity diagnosis
        def sum_qc_norm_fn(s_, a_):
            return (self.qc.mean_q(s_, a_) / sc_t.unsqueeze(0)).sum(dim=-1, keepdim=True)

        a_c_raw = a_pi.detach().requires_grad_(True)
        _, H_c_sum = exact_action_hessian(sum_qc_norm_fn, s, a_c_raw, create_graph=False)

        # Exact normalized cost Jacobian J_tilde_C [B, da, m]
        a_jac = a_pi.detach().requires_grad_(True)
        def norm_qc_vec(s_, a_):
            return self.qc.mean_q(s_, a_) / sc_t.unsqueeze(0)
        J_tilde_C = exact_cost_jacobian(norm_qc_vec, s, a_jac, self.m)  # [B, da, m]

        H_lam = 0.5 * ((H_r - H_c_lam) + (H_r - H_c_lam).transpose(-1, -2))
        H_lam_norm = H_lam / sr

        with torch.no_grad():
            eigs_H_lam = torch.linalg.eigvalsh(H_lam)       # [B, da]
            eigs_H_qc = torch.linalg.eigvalsh(H_c_sum)      # [B, da]
            eigs_H_qr = torch.linalg.eigvalsh(H_r)          # [B, da]

            max_eig_H_lam = eigs_H_lam[:, -1]
            min_eig_H_qc = eigs_H_qc[:, 0]
            min_neg_H_lam = -max_eig_H_lam

            # Boundary states: top 20% highest aggregate normalized cost sum_j Q_{C_j}/sigma_{C_j}
            agg_cost_score = (qc_vals / sc_t.unsqueeze(0)).sum(dim=-1)
            k_top = max(4, int(math.ceil(0.20 * s.shape[0])))
            top_idx = torch.topk(agg_cost_score, k=k_top).indices

            collapse_all = float((max_eig_H_lam > 0.0).float().mean().item())
            collapse_boundary = float((max_eig_H_lam[top_idx] > 0.0).float().mean().item())
            qr_collapse_all = float((eigs_H_qr[:, -1] > 0.0).float().mean().item())
            qc_nonconvex_all = float((min_eig_H_qc < 0.0).float().mean().item())
            qc_nonconvex_boundary = float((min_eig_H_qc[top_idx] < 0.0).float().mean().item())

            # P0-2: Active-set projection (|a_i| < 0.95) + SAC soft-entropy curvature +alpha/sigma_R * Sigma_pi^{-1}
            free_mask = (a_pi.abs() < self.cfg.active_set_thresh).float()  # [B, da]
            sat_frac = float((1.0 - free_mask).mean().item())

            # Tanh-Jacobian-adjusted policy precision Sigma_pi^{-1} in action space
            tanh_jac_sq = torch.clamp(1.0 - a_pi.pow(2), min=0.05).pow(2)
            act_var = torch.clamp(std_pi.pow(2) * tanh_jac_sq, min=1e-3, max=10.0)
            soft_ent_diag = (alpha_val / sr) / act_var  # [B, da]

            # Build normalized soft negative Hessian P_tilde = -H_lam_norm + diag(soft_ent_diag)
            P_tilde = -H_lam_norm + torch.diag_embed(soft_ent_diag)

            # Active-set block projection: decouple saturated coords (mask=0)
            M = free_mask.unsqueeze(-1) * free_mask.unsqueeze(-2)          # [B, da, da]
            eye_da = torch.eye(self.act_dim, dtype=torch.float32, device=self.device).unsqueeze(0)
            P_proj = M * P_tilde + (1.0 - free_mask).unsqueeze(-1) * eye_da
            P_proj = 0.5 * (P_proj + P_proj.transpose(-1, -2))
            J_proj = J_tilde_C * free_mask.unsqueeze(-1)                   # [B, da, m]

            # Damped spectral inversion of P_proj
            evals_P, evecs_P = torch.linalg.eigh(P_proj)
            p_frob = torch.linalg.norm(P_proj, dim=(-2, -1)) / math.sqrt(self.act_dim)
            mu_damp = torch.clamp(self.cfg.dn_rho_damp * p_frob, min=0.05).unsqueeze(-1)
            evals_damped = torch.maximum(evals_P, mu_damp)
            # Compute J_proj^T P_proj^{-1} J_proj -> [B, m, m]
            UtJ = torch.einsum("bji,bjm->bim", evecs_P, J_proj)            # [B, da, m]
            scaled_UtJ = UtJ / evals_damped.unsqueeze(-1)                  # [B, da, m]
            H_dual_per_state = torch.einsum("bim,bin->bmn", UtJ, scaled_UtJ)  # [B, m, m]
            H_dual_norm = H_dual_per_state.mean(dim=0).cpu().numpy().astype(np.float64)
            H_dual_norm = 0.5 * (H_dual_norm + H_dual_norm.T)

            # Trace scalar chi per state for microscope dynamic-range & Spearman correlation diagnostics
            chi_per_state = torch.diagonal(H_dual_per_state, dim1=-2, dim2=-1).sum(dim=-1)  # [B]
            chi_mean = float(chi_per_state.mean().item())
            chi_median = float(chi_per_state.median().item())
            chi_p90 = float(torch.quantile(chi_per_state, 0.90).item())
            chi_p99 = float(torch.quantile(chi_per_state, 0.99).item())

            # First-order isotropic proxy H_1st = E[J_proj^T J_proj]
            H_1st_norm = torch.einsum("bim,bin->bmn", J_proj, J_proj).mean(dim=0).cpu().numpy().astype(np.float64)
            chi_1st = float(np.trace(H_1st_norm))

            # Off-diagonal coupling ratio in H_dual_norm (measures cross-constraint coupling invisible to diagonal methods)
            diag_part = np.diag(np.diag(H_dual_norm))
            offdiag_part = H_dual_norm - diag_part
            offdiag_ratio = float(np.linalg.norm(offdiag_part, ord="fro") / max(np.linalg.norm(diag_part, ord="fro"), 1e-8))

            # Also measure exact unregularized (pure hard) H_lam collapse without soft entropy
            # and soft-entropy stabilized collapse rate
            soft_collapse_all = float((torch.linalg.eigvalsh(-P_tilde)[:, -1] > 0.0).float().mean().item())

        return {
            "lambda_eff": [float(x) for x in lam_eff],
            "tilde_lambda": [float(x) for x in self._current_tilde_lam()],
            "sigma_r": float(sr),
            "sigma_c": [float(x) for x in self.sigma_c],
            "concavity_collapse_rate_all": collapse_all,
            "concavity_collapse_rate_boundary": collapse_boundary,
            "soft_concavity_collapse_rate_all": soft_collapse_all,
            "qr_concavity_collapse_rate_all": qr_collapse_all,
            "q_c_nonconvex_rate_all": qc_nonconvex_all,
            "q_c_nonconvex_rate_boundary": qc_nonconvex_boundary,
            "min_concavity_margin_median": float(min_neg_H_lam.median().item()),
            "chi_mean": chi_mean,
            "chi_median": chi_median,
            "chi_p90": chi_p90,
            "chi_p99": chi_p99,
            "chi_1st": chi_1st,
            "offdiag_coupling_ratio": offdiag_ratio,
            "H_dual_norm": H_dual_norm.tolist(),
            "H_1st_norm": H_1st_norm.tolist(),
            "action_saturation_frac": sat_frac,
        }

    @torch.no_grad()
    def _compute_softcov_dual_hessian(self, buf: ReplayBuffer, batch_size: int = 64) -> np.ndarray:
        """P0-4 Veto-1 killer (2-line zero-Hessian SAC soft dual curvature):
        H_soft_tilde = (sigma_R / alpha) * E_s[ Cov_{a ~ pi(.|s)} (Q_C(s, a) / sigma_C) ] in R^{m x m}.
        """
        s, _, _, _, _, _ = buf.sample(min(batch_size, buf.size), self.device)
        B = s.shape[0]
        K = self.cfg.softcov_k
        acts = self.actor.sample_k(s, K)                         # [B, K, da]
        s_rep = s.unsqueeze(1).expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        a_flat = acts.reshape(B * K, self.act_dim)
        sc_t = torch.as_tensor(np.maximum(self.sigma_c, 1e-3), dtype=torch.float32, device=self.device)
        qc_norm = (self.qc.mean_q(s_rep, a_flat) / sc_t.unsqueeze(0)).reshape(B, K, self.m)  # [B, K, m]
        centered = qc_norm - qc_norm.mean(dim=1, keepdim=True)
        cov_per_s = torch.einsum("bkm,bkn->bmn", centered, centered) / float(max(K - 1, 1))
        scale = float(max(self.sigma_r, 1e-3)) / max(float(self.alpha.item()), 1e-4)
        H_soft = (scale * cov_per_s.mean(dim=0)).cpu().numpy().astype(np.float64)
        return 0.5 * (H_soft + H_soft.T)

    def update_dual(self, mean_cost_rates: np.ndarray, buf: ReplayBuffer) -> dict[str, Any]:
        """Update m-dimensional Lagrange multipliers using discounted cost-rate residual (r_C - d_rate)."""
        self._sync_scales_to_cpu()
        arm = self.cfg.arm
        r_c = np.asarray(mean_cost_rates, dtype=np.float64)
        d = self.budget_rates
        err = r_c - d  # in [-1, 1]^m
        # Exact Performance Difference Lemma dimensionless residual:
        # d(J_C / sigma_C)/d(tilde_lam) = -(1/(1-gamma)) * H_dual^{1-step}
        # => d(r_C / sigma_C)/d(tilde_lam) = -H_dual^{1-step}, where r_C = (1-gamma)*J_C.
        # Strictly invariant to both reward rescaling and cost rescaling!
        tilde_err = err / np.maximum(self.sigma_c, 1e-2)

        old_eff = self._effective_lam_vec().copy()
        offdiag_ratio = 0.0

        if arm == "Oracle_SAC":
            return {"old_lam": old_eff.tolist(), "new_lam": old_eff.tolist(), "dlam_l1": 0.0, "offdiag_ratio": 0.0}

        if arm in ("B0_SAC_Lag", "Veto1c_PAVE_Lag", "Abl_LaCE_Only"):
            self.lam = np.clip(self.lam + self.cfg.lag_lr * err, 0.0, self.cfg.max_lambda)

        elif arm in ("Veto1a_PID_SAC_Lag", "Veto1e_Separate_PAVE_PID"):
            self.pid_i = np.clip(self.pid_i + self.cfg.pid_ki * err, 0.0, self.cfg.max_lambda)
            if self.pid_prev_err is None:
                d_term = np.zeros(self.m, dtype=np.float64)
            else:
                raw_d = np.maximum(0.0, err - self.pid_prev_err)
                self.pid_d_ema = 0.5 * self.pid_d_ema + 0.5 * raw_d
                d_term = self.pid_d_ema
            self.pid_prev_err = err.copy()
            p_term = np.maximum(0.0, err)
            self.lam = np.clip(self.cfg.pid_kp * p_term + self.pid_i + self.cfg.pid_kd * d_term, 0.0, self.cfg.max_lambda)

        elif arm == "Veto1b_Clipped_LogDual":
            rel_err = err / np.maximum(d, 1e-3)
            dlog = np.clip(self.cfg.logdual_lr * rel_err, -self.cfg.logdual_clip, self.cfg.logdual_clip)
            self.log_lam = np.clip(self.log_lam + dlog, -6.0, math.log(self.cfg.max_lambda))
            self.lam = np.exp(self.log_lam)

        elif arm == "Veto1d_Adam_Dual_Lag":
            self.adam_lam_opt.zero_grad(set_to_none=True)
            err_t = torch.as_tensor(err, dtype=torch.float32, device=self.device)
            loss_dual = -(self.adam_lam_param * err_t).sum()
            loss_dual.backward()
            self.adam_lam_opt.step()
            with torch.no_grad():
                self.adam_lam_param.clamp_(0.0, self.cfg.max_lambda)
            self.lam = self.adam_lam_param.detach().cpu().numpy().astype(np.float64)

        elif arm == "Veto1g_RewardNorm_Adam_Dual":
            # 1-3 line Veto-1 killer: Adam on log(tilde_lam) + running_std(Q_R)/running_std(Q_C) scaling
            self.rnorm_adam_opt.zero_grad(set_to_none=True)
            rel_err_t = torch.as_tensor(err / np.maximum(d, 1e-3), dtype=torch.float32, device=self.device)
            loss_dual = -(self.rnorm_log_tlam * rel_err_t).sum()
            loss_dual.backward()
            self.rnorm_adam_opt.step()
            with torch.no_grad():
                self.rnorm_log_tlam.clamp_(-5.0, math.log(self.cfg.max_tilde_lambda))
            self.tilde_lam = np.exp(self.rnorm_log_tlam.detach().cpu().numpy().astype(np.float64))
            self.lam = self._effective_lam_vec()

        elif arm == "Veto1f_SoftCov_DualNewton":
            # 2-line zero-Hessian Veto-1 killer: m x m Soft-Covariance Dual-Newton
            H_soft = self._compute_softcov_dual_hessian(buf, batch_size=64)
            if self.H_dual_ema is None:
                self.H_dual_ema = H_soft
            else:
                self.H_dual_ema = (1.0 - self.cfg.dn_chi_tau) * self.H_dual_ema + self.cfg.dn_chi_tau * H_soft
            diag_p = np.diag(np.diag(self.H_dual_ema))
            offdiag_ratio = float(np.linalg.norm(self.H_dual_ema - diag_p, ord="fro") / max(np.linalg.norm(diag_p, ord="fro"), 1e-8))
            raw_d_tlam = self.cfg.dn_eta * _damped_psd_solve(
                self.H_dual_ema, tilde_err, self.cfg.dn_delta_dual, self.cfg.dn_kappa_min, self.cfg.dn_kappa_max
            )
            step = np.clip(raw_d_tlam, -self.cfg.dn_step_clip, self.cfg.dn_step_clip)
            self.tilde_lam = np.clip(self.tilde_lam + step, 0.0, self.cfg.max_tilde_lambda)
            self.lam = self._effective_lam_vec()

        elif arm == "Abl_1stOrder_ActionCSPO":
            # Diagonal first-order isotropic ablation: H_lambda = -I -> diag(||grad_a Q_{C_j}||^2)
            diag = self.diagnose_hessian_geometry(buf, batch_size=64)
            H_1st = np.asarray(diag["H_1st_norm"], dtype=np.float64)
            H_1st_diag = np.diag(np.diag(H_1st))
            if self.H_dual_ema is None:
                self.H_dual_ema = H_1st_diag
            else:
                self.H_dual_ema = (1.0 - self.cfg.dn_chi_tau) * self.H_dual_ema + self.cfg.dn_chi_tau * H_1st_diag
            raw_d_tlam = self.cfg.cspo_lr * _damped_psd_solve(
                self.H_dual_ema, tilde_err, self.cfg.dn_delta_dual, self.cfg.dn_kappa_min, self.cfg.dn_kappa_max
            )
            step = np.clip(raw_d_tlam, -self.cfg.dn_step_clip, self.cfg.dn_step_clip)
            self.tilde_lam = np.clip(self.tilde_lam + step, 0.0, self.cfg.max_tilde_lambda)
            self.lam = self._effective_lam_vec()

        elif arm in ("Abl_DualNewton_Only", "Ours_LaCE_SafeAC"):
            # Full m x m coupled Schur-complement Dual-Newton with active-set projection & SAC soft entropy
            diag = self.diagnose_hessian_geometry(buf, batch_size=64)
            H_dual = np.asarray(diag["H_dual_norm"], dtype=np.float64)
            offdiag_ratio = float(diag["offdiag_coupling_ratio"])
            if self.H_dual_ema is None:
                self.H_dual_ema = H_dual
            else:
                self.H_dual_ema = (1.0 - self.cfg.dn_chi_tau) * self.H_dual_ema + self.cfg.dn_chi_tau * H_dual
            raw_d_tlam = self.cfg.dn_eta * _damped_psd_solve(
                self.H_dual_ema, tilde_err, self.cfg.dn_delta_dual, self.cfg.dn_kappa_min, self.cfg.dn_kappa_max
            )
            step = np.clip(raw_d_tlam, -self.cfg.dn_step_clip, self.cfg.dn_step_clip)
            self.tilde_lam = np.clip(self.tilde_lam + step, 0.0, self.cfg.max_tilde_lambda)
            self.lam = self._effective_lam_vec()
        else:
            raise ValueError(f"Unhandled arm={arm}")

        self._sync_lam_tensor()
        new_eff = self._effective_lam_vec().copy()
        return {
            "old_lam": old_eff.tolist(),
            "new_lam": new_eff.tolist(),
            "dlam_l1": float(np.sum(np.abs(new_eff - old_eff))),
            "offdiag_ratio": offdiag_ratio,
        }


def evaluate_policy(
    agent: SafeACAgent,
    env,
    n_episodes: int = 5,
    eval_seed_base: int = 10_000,
) -> dict[str, Any]:
    """Deterministic evaluation returning 1x return, absorbing discounted cost rates, FFT roughness, and VF."""
    agent.sync_eval_actor_cpu()
    gamma = agent.cfg.gamma
    m = agent.m
    returns_1x = []
    ep_cost_rates = []
    lengths = []
    action_trajs = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=eval_seed_base + ep)
        done = False
        ep_ret_1x = 0.0
        disc_c = np.zeros(m, dtype=np.float64)
        g_pow = 1.0
        last_c = np.zeros(m, dtype=np.float64)
        was_term = False
        ep_acts = []
        ep_len = 0
        while not done:
            act = agent.select_action(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(act)
            ep_ret_1x += float(info.get("raw_reward", 0.0))
            c_raw = np.asarray(info["raw_cost_vec"], dtype=np.float64)
            disc_c += g_pow * c_raw
            g_pow *= gamma
            last_c = c_raw
            was_term = bool(terminated)
            ep_acts.append(act)
            ep_len += 1
            done = terminated or truncated
        if was_term:
            disc_c += (g_pow / (1.0 - gamma)) * last_c
            rate = (1.0 - gamma) * disc_c
        else:
            rate = (1.0 - gamma) * disc_c / max(1.0 - g_pow, 1e-8)
        returns_1x.append(ep_ret_1x)
        ep_cost_rates.append(rate)
        lengths.append(ep_len)
        action_trajs.append(np.asarray(ep_acts, dtype=np.float32))

    mean_rates = np.mean(ep_cost_rates, axis=0)
    std_rates = np.std(ep_cost_rates, axis=0)
    budget_1x = agent.budget_rates / max(agent.cfg.cost_scale, 1e-8)
    ep_vf_pct = 100.0 * float(np.mean([bool(np.any(r > budget_1x * 1.05)) for r in ep_cost_rates]))
    max_budget_ratio = float(np.max(mean_rates / np.maximum(budget_1x, 1e-6)))
    smooth = compute_fft_roughness(action_trajs)

    return {
        "eval_return": float(np.mean(returns_1x)),
        "eval_return_std": float(np.std(returns_1x)),
        "eval_cost_rates": [float(x) for x in mean_rates],
        "eval_cost_rates_std": [float(x) for x in std_rates],
        "eval_max_cost_over_budget": max_budget_ratio,
        "eval_ep_vf_pct": float(ep_vf_pct),
        "eval_length": float(np.mean(lengths)),
        "fft_hf_ratio": smooth["fft_hf_ratio"],
        "action_diff_rms": smooth["action_diff_rms"],
    }


def train_safe_ac(cfg: SafeACConfig, make_env_fn, device: torch.device) -> dict[str, Any]:
    """Full single-seed multi-constraint training + periodic exact Hessian microscope + evaluation."""
    t_start = time.time()
    train_env = make_env_fn(
        cfg.task_name,
        budget_rates=list(cfg.budget_rates),
        reward_scale=cfg.reward_scale,
        cost_scale=cfg.cost_scale,
    )
    eval_env = make_env_fn(
        cfg.task_name,
        budget_rates=list(cfg.budget_rates),
        reward_scale=cfg.reward_scale,
        cost_scale=cfg.cost_scale,
    )

    obs_dim = int(train_env.observation_space.shape[0])
    act_dim = int(train_env.action_space.shape[0])
    m = int(train_env.n_constraints)
    budget_rates = np.asarray(train_env.budget_rates, dtype=np.float64)
    budget_1x = budget_rates / max(cfg.cost_scale, 1e-8)

    agent = SafeACAgent(obs_dim, act_dim, cfg, budget_rates=budget_rates, device=device)
    buf = ReplayBuffer(obs_dim, act_dim, m, cfg.replay_size, device=device)

    obs, _ = train_env.reset(seed=cfg.seed)
    ep_disc_c = np.zeros(m, dtype=np.float64)
    ep_g_pow = 1.0
    ep_idx = 0

    window_ep_rates: list[np.ndarray] = []
    window_step_c_sum = np.zeros(m, dtype=np.float64)
    window_steps = 0

    eval_history: list[dict[str, Any]] = []
    diag_history: list[dict[str, Any]] = []
    dual_history: list[dict[str, Any]] = []

    for step in range(1, cfg.total_steps + 1):
        if step <= cfg.start_steps:
            act = train_env.action_space.sample().astype(np.float32)
        else:
            act = agent.select_action(obs, deterministic=False)

        next_obs, rew, terminated, truncated, info = train_env.step(act)
        c_vec = np.asarray(info["cost_vec"], dtype=np.float32)
        done_boot = 1.0 if terminated else 0.0
        buf.add(obs, act, rew, c_vec, next_obs, done_boot)

        obs = next_obs
        ep_disc_c += ep_g_pow * c_vec.astype(np.float64)
        ep_g_pow *= cfg.gamma
        window_step_c_sum += c_vec.astype(np.float64)
        window_steps += 1

        if terminated or truncated:
            if terminated:
                ep_disc_c += (ep_g_pow / (1.0 - cfg.gamma)) * c_vec.astype(np.float64)
                ep_rate = (1.0 - cfg.gamma) * ep_disc_c
            else:
                ep_rate = (1.0 - cfg.gamma) * ep_disc_c / max(1.0 - ep_g_pow, 1e-8)
            window_ep_rates.append(ep_rate)
            ep_idx += 1
            obs, _ = train_env.reset(seed=cfg.seed + ep_idx * 31)
            ep_disc_c = np.zeros(m, dtype=np.float64)
            ep_g_pow = 1.0

        if step > cfg.start_steps:
            agent.update(buf)

        if step > cfg.start_steps and (step % cfg.dual_update_interval == 0):
            if window_ep_rates:
                mean_win_rate = np.mean(window_ep_rates, axis=0)
            else:
                mean_win_rate = window_step_c_sum / float(max(window_steps, 1))
            dual_rec = agent.update_dual(mean_win_rate, buf)
            dual_rec["step"] = int(step)
            dual_rec["window_cost_rates"] = [float(x) for x in mean_win_rate]
            dual_history.append(dual_rec)
            window_ep_rates.clear()
            window_step_c_sum = np.zeros(m, dtype=np.float64)
            window_steps = 0

        if step % cfg.eval_interval == 0:
            ev = evaluate_policy(agent, eval_env, n_episodes=cfg.eval_episodes, eval_seed_base=10_000 + cfg.seed * 100)
            ev["step"] = int(step)
            ev["lambda_eff"] = [float(x) for x in agent._effective_lam_vec()]
            ev["wall_s"] = float(time.time() - t_start)
            eval_history.append(ev)

            if buf.size >= cfg.diag_batch:
                diag = agent.diagnose_hessian_geometry(buf, batch_size=cfg.diag_batch)
                diag["step"] = int(step)
                diag["eval_return"] = ev["eval_return"]
                diag["eval_cost_rates"] = ev["eval_cost_rates"]
                diag["eval_max_cost_over_budget"] = ev["eval_max_cost_over_budget"]
                diag["fft_hf_ratio"] = ev["fft_hf_ratio"]
                diag["action_diff_rms"] = ev["action_diff_rms"]
                diag_history.append(diag)

            if step % 25_000 == 0 or step == cfg.total_steps:
                fps_now = step / max(time.time() - t_start, 1e-3)
                print(
                    f"       [{cfg.task_name} {cfg.arm} s={cfg.seed}] step={step//1000}k/{cfg.total_steps//1000}k "
                    f"fps={fps_now:.0f} ret={ev['eval_return']:.1f} max(c/d)={ev['eval_max_cost_over_budget']:.2f} "
                    f"lam={np.round(ev['lambda_eff'], 2).tolist()}",
                    flush=True,
                )

    train_env.close()
    eval_env.close()

    # Microscope & causal correlation aggregation
    post_warmup_diags = [d for d in diag_history if d["step"] >= max(cfg.start_steps + 5000, 10_000)]
    chi_vals = np.array([d["chi_mean"] for d in post_warmup_diags], dtype=np.float64)
    collapse_all_vals = np.array([d["concavity_collapse_rate_all"] for d in post_warmup_diags], dtype=np.float64)
    collapse_bnd_vals = np.array([d["concavity_collapse_rate_boundary"] for d in post_warmup_diags], dtype=np.float64)
    qc_nonconv_vals = np.array([d["q_c_nonconvex_rate_all"] for d in post_warmup_diags], dtype=np.float64)
    offdiag_vals = np.array([d["offdiag_coupling_ratio"] for d in post_warmup_diags], dtype=np.float64)

    lookahead = max(1, int(round(10_000 / max(cfg.eval_interval, 1))))
    chi_paired, collapse_paired, future_overshoot, future_lam_jump = [], [], [], []
    for i in range(len(post_warmup_diags) - lookahead):
        cur = post_warmup_diags[i]
        fut_slice = post_warmup_diags[i + 1 : i + 1 + lookahead]
        # Sum of positive relative overshoots across all m constraints
        overshoots = [
            float(np.sum(np.maximum(0.0, np.asarray(f["eval_cost_rates"]) - budget_1x)))
            for f in fut_slice
        ]
        cur_lam = np.asarray(cur["lambda_eff"], dtype=np.float64)
        lam_jumps = [
            float(np.sum(np.abs(np.asarray(f["lambda_eff"], dtype=np.float64) - cur_lam)))
            for f in fut_slice
        ]
        chi_paired.append(cur["chi_mean"])
        collapse_paired.append(cur["concavity_collapse_rate_boundary"])
        future_overshoot.append(float(np.max(overshoots)))
        future_lam_jump.append(float(np.max(lam_jumps)))

    def _safe_spearman(x: list[float], y: list[float]) -> tuple[float, float]:
        if len(x) < 5 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return 0.0, 1.0
        res = spearmanr(x, y)
        r_val = float(res.statistic) if np.isfinite(res.statistic) else 0.0
        p_val = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
        return r_val, p_val

    r_chi_overshoot, p_chi_overshoot = _safe_spearman(chi_paired, future_overshoot)
    r_chi_lamjump, p_chi_lamjump = _safe_spearman(chi_paired, future_lam_jump)
    r_col_overshoot, p_col_overshoot = _safe_spearman(collapse_paired, future_overshoot)

    overshoot_ratio_hi_lo = 1.0
    if len(collapse_paired) >= 6:
        arr_c = np.array(collapse_paired)
        arr_o = np.array(future_overshoot)
        q_hi = np.quantile(arr_c, 0.70)
        q_lo = np.quantile(arr_c, 0.30)
        hi_mean = float(np.mean(arr_o[arr_c >= q_hi])) if np.any(arr_c >= q_hi) else 0.0
        lo_mean = float(np.mean(arr_o[arr_c <= q_lo])) if np.any(arr_c <= q_lo) else 0.0
        overshoot_ratio_hi_lo = float((hi_mean + 1e-6) / (lo_mean + 1e-6))

    chi_p05 = float(np.quantile(chi_vals, 0.05)) if len(chi_vals) > 0 else 0.0
    chi_p50 = float(np.quantile(chi_vals, 0.50)) if len(chi_vals) > 0 else 0.0
    chi_p90 = float(np.quantile(chi_vals, 0.90)) if len(chi_vals) > 0 else 0.0
    chi_p95 = float(np.quantile(chi_vals, 0.95)) if len(chi_vals) > 0 else 0.0
    chi_p99 = float(np.quantile(chi_vals, 0.99)) if len(chi_vals) > 0 else 0.0
    chi_span_p95_p05 = float(chi_p95 / max(chi_p05, 1e-9)) if chi_p05 > 0 else 0.0

    rec = compute_recovery_metrics(eval_history, budget_1x)
    tail_evals = eval_history[-4:] if len(eval_history) >= 4 else eval_history
    tail_return = float(np.mean([e["eval_return"] for e in tail_evals]))
    tail_rates = np.mean([e["eval_cost_rates"] for e in tail_evals], axis=0)
    tail_feasible = bool(np.all(tail_rates <= budget_1x * 1.05))
    tail_max_ratio = float(np.max(tail_rates / np.maximum(budget_1x, 1e-6)))
    tail_fft = float(np.mean([e["fft_hf_ratio"] for e in tail_evals]))
    tail_diff_rms = float(np.mean([e["action_diff_rms"] for e in tail_evals]))
    lam_tv = float(np.sum([d["dlam_l1"] for d in dual_history]))

    return {
        "task_name": cfg.task_name,
        "arm": cfg.arm,
        "seed": int(cfg.seed),
        "total_steps": int(cfg.total_steps),
        "budget_rates_1x": [float(x) for x in budget_1x],
        "reward_scale": float(cfg.reward_scale),
        "wall_s": float(time.time() - t_start),
        "fps": float(cfg.total_steps / max(time.time() - t_start, 1e-3)),
        "final_return": float(eval_history[-1]["eval_return"]),
        "final_cost_rates": eval_history[-1]["eval_cost_rates"],
        "tail4_return": tail_return,
        "tail4_cost_rates": [float(x) for x in tail_rates],
        "tail4_max_cost_over_budget": tail_max_ratio,
        "tail4_feasible": tail_feasible,
        "tail4_fft_hf_ratio": tail_fft,
        "tail4_action_diff_rms": tail_diff_rms,
        "vf_all_pct": rec["vf_all_pct"],
        "vf_late_pct": rec["vf_late_pct"],
        "tts_env_steps": rec["tts_env_steps"],
        "tts_eval_intervals": rec["tts_eval_intervals"],
        "lambda_final": [float(x) for x in agent._effective_lam_vec()],
        "lambda_tv_l1": lam_tv,
        "microscope": {
            "concavity_collapse_rate_all_mean": float(np.mean(collapse_all_vals)) if len(collapse_all_vals) else 0.0,
            "concavity_collapse_rate_all_max": float(np.max(collapse_all_vals)) if len(collapse_all_vals) else 0.0,
            "concavity_collapse_rate_boundary_mean": float(np.mean(collapse_bnd_vals)) if len(collapse_bnd_vals) else 0.0,
            "concavity_collapse_rate_boundary_max": float(np.max(collapse_bnd_vals)) if len(collapse_bnd_vals) else 0.0,
            "q_c_nonconvex_rate_all_mean": float(np.mean(qc_nonconv_vals)) if len(qc_nonconv_vals) else 0.0,
            "offdiag_coupling_ratio_mean": float(np.mean(offdiag_vals)) if len(offdiag_vals) else 0.0,
            "chi_p05": chi_p05,
            "chi_p50": chi_p50,
            "chi_p90": chi_p90,
            "chi_p95": chi_p95,
            "chi_p99": chi_p99,
            "chi_span_p95_over_p05": chi_span_p95_p05,
            "spearman_chi_vs_overshoot_r": r_chi_overshoot,
            "spearman_chi_vs_overshoot_p": p_chi_overshoot,
            "spearman_chi_vs_lamjump_r": r_chi_lamjump,
            "spearman_chi_vs_lamjump_p": p_chi_lamjump,
            "spearman_collapse_vs_overshoot_r": r_col_overshoot,
            "spearman_collapse_vs_overshoot_p": p_col_overshoot,
            "overshoot_ratio_high_vs_low_collapse": overshoot_ratio_hi_lo,
        },
        "eval_history": eval_history,
        "diag_history": diag_history,
    }
