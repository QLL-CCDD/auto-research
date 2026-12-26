"""Core TD-MPC2 SimNorm world model, strict-FP32 CD-JVP operator, and DMControl oracle utilities.

Strictly adheres to AR108-13 protocol:
- Strict torch.float32 (allow_tf32=False, no BF16/FP16 for CD-JVP).
- TD-MPC2 SimNorm architecture: 512-dim latent, NormedLinear (Linear -> LayerNorm -> Mish), SimNorm(V=8).
- Exact MuJoCo state save/restore including qpos, qvel, act with quaternion-aware geodesic midpoints.
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("MUJOCO_GL", "disabled")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dm_control import suite


# ---------------------------------------------------------------------------
# 1. TD-MPC2 SimNorm Architecture (strict FP32)
# ---------------------------------------------------------------------------
class SimNorm(nn.Module):
    """TD-MPC2 Simplicial Normalization (V=8 -> 64 simplices for 512-dim latent)."""

    def __init__(self, simnorm_dim: int = 8) -> None:
        super().__init__()
        self.dim = int(simnorm_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.reshape(*shp[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.reshape(*shp)


class NormedLinear(nn.Module):
    """TD-MPC2 NormedLinear: Linear -> LayerNorm -> Mish (or optional SimNorm)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        act: nn.Module | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)
        self.act = act if act is not None else nn.Mish(inplace=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = self.ln(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.act(x)


class TDMPC2Encoder(nn.Module):
    """State encoder E_phi: obs -> SimNorm latent z in (Delta^7)^64 (dim=512)."""

    def __init__(
        self,
        obs_dim: int,
        latent_dim: int = 512,
        mlp_dim: int = 512,
        simnorm_dim: int = 8,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.latent_dim = int(latent_dim)
        self.net = nn.Sequential(
            NormedLinear(obs_dim, mlp_dim),
            NormedLinear(mlp_dim, latent_dim, act=SimNorm(simnorm_dim)),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class TDMPC2Dynamics(nn.Module):
    """Latent dynamics f_theta(z, a) -> next SimNorm latent z'."""

    def __init__(
        self,
        latent_dim: int = 512,
        action_dim: int = 1,
        mlp_dim: int = 512,
        simnorm_dim: int = 8,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.net = nn.Sequential(
            NormedLinear(latent_dim + action_dim, mlp_dim),
            NormedLinear(mlp_dim, mlp_dim),
            NormedLinear(mlp_dim, latent_dim, act=SimNorm(simnorm_dim)),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, a], dim=-1))

    def forward_u(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u)


class TDMPC2Reward(nn.Module):
    """Continuous scalar reward head R_theta(z, a) -> r_hat."""

    def __init__(
        self,
        latent_dim: int = 512,
        action_dim: int = 1,
        mlp_dim: int = 512,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            NormedLinear(latent_dim + action_dim, mlp_dim),
            NormedLinear(mlp_dim, mlp_dim),
            nn.Linear(mlp_dim, 1),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, a], dim=-1)).squeeze(-1)

    def forward_u(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u).squeeze(-1)


class TDMPC2WorldModel(nn.Module):
    """Matched TD-MPC2 SimNorm world model + optional Q-ensemble & policy for realistic timing."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        latent_dim: int = 512,
        mlp_dim: int = 512,
        simnorm_dim: int = 8,
        num_q: int = 5,
        include_critic_policy: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.encoder = TDMPC2Encoder(obs_dim, latent_dim, mlp_dim, simnorm_dim)
        self.dynamics = TDMPC2Dynamics(latent_dim, action_dim, mlp_dim, simnorm_dim)
        self.reward = TDMPC2Reward(latent_dim, action_dim, mlp_dim)
        self.include_critic_policy = bool(include_critic_policy)
        if self.include_critic_policy:
            self.qs = nn.ModuleList(
                [
                    nn.Sequential(
                        NormedLinear(latent_dim + action_dim, mlp_dim),
                        NormedLinear(mlp_dim, mlp_dim),
                        nn.Linear(mlp_dim, 101),  # TD-MPC2 101-bin symlog distributional Q
                    )
                    for _ in range(num_q)
                ]
            )
            self.policy = nn.Sequential(
                NormedLinear(latent_dim, mlp_dim),
                NormedLinear(mlp_dim, mlp_dim),
                nn.Linear(mlp_dim, 2 * action_dim),
            )
        else:
            self.qs = None
            self.policy = None

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.dynamics(z, a)

    def predict_reward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.reward(z, a)


# ---------------------------------------------------------------------------
# 2. Strict-FP32 Optimal-Step Central-Difference JVP (CD-JVP) & Chained Sobolev Loss
# ---------------------------------------------------------------------------
def cd_jvp(
    fn_u,
    u_bar: torch.Tensor,
    v: torch.Tensor,
    eps: float = 7.5e-3,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Strict-FP32 fused-2B central-difference JVP with P0-4 clamp_min zero-norm guard.

    delta_out = (fn(u_bar + eps * v_hat) - fn(u_bar - eps * v_hat)) / (2 * eps) * ||v||_2
    where r_safe = ||v||_2.clamp_min(norm_eps), v_hat = v / r_safe (zero small-norm gradient bias).
    Preserves gradients wrt both theta and v (for chained non-detached delta_k).
    """
    assert u_bar.dtype == torch.float32 and v.dtype == torch.float32, "CD-JVP strictly requires FP32"
    v_norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    r_safe = v_norm.clamp_min(norm_eps)
    v_hat = v / r_safe
    u_plus = u_bar + eps * v_hat
    u_minus = u_bar - eps * v_hat
    # Single fused 2B forward pass for GPU efficiency
    u_cat = torch.cat([u_plus, u_minus], dim=0)
    y_cat = fn_u(u_cat)
    y_plus, y_minus = y_cat.chunk(2, dim=0)
    # Zero out exact-zero tangent rows cleanly while keeping exact gradient for ||v|| >= norm_eps
    scale = torch.where(v_norm > 0.0, v_norm / (2.0 * eps), torch.zeros_like(v_norm))
    if y_plus.ndim == 1:
        scale = scale.squeeze(-1)
    return (y_plus - y_minus) * scale


def quarter_chord_jvp(
    fn_u,
    u_bar: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Audit #92 P0-4 Steelman Veto1j_QuarterChord (0-JVP, 0-eps, BF16-safe):
    delta_out = 2 * (fn(u_bar + 0.25 * v) - fn(u_bar - 0.25 * v)).
    """
    u_cat = torch.cat([u_bar + 0.25 * v, u_bar - 0.25 * v], dim=0)
    y_cat = fn_u(u_cat)
    y_plus, y_minus = y_cat.chunk(2, dim=0)
    return 2.0 * (y_plus - y_minus)


def exact_func_jvp(
    fn_u,
    u_bar: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Exact forward-mode JVP via torch.func.jvp for parity verification."""
    _, tangent_out = torch.func.jvp(fn_u, (u_bar,), (v,))
    return tangent_out


def scale_invariant_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    c_kappa: float = 1.0,
    eps_kappa: float = 1e-5,
) -> torch.Tensor:
    """Scale-invariant per-sample Huber loss with kappa = c_kappa * sg(median_B ||target||_2)."""
    diff = pred - target
    if diff.ndim == 1:
        err = diff.abs()
        tgt_norm = target.detach().abs()
    else:
        err = torch.linalg.vector_norm(diff, dim=-1)
        tgt_norm = torch.linalg.vector_norm(target.detach(), dim=-1)
    kappa = (c_kappa * torch.median(tgt_norm)).clamp(min=eps_kappa).detach()
    # Normalized Huber: quadratically weighted by 1 / kappa^2 for scale invariance across tasks/steps
    quad = 0.5 * (err ** 2)
    lin = kappa * (err - 0.5 * kappa)
    huber = torch.where(err <= kappa, quad, lin)
    return huber / (kappa ** 2)


def compute_chained_secant_jvp_loss(
    dynamics: TDMPC2Dynamics,
    z_seq: torch.Tensor,
    a_seq: torch.Tensor,
    h_tan: int = 3,
    rho: float = 0.5,
    eps: float = 7.5e-3,
    c_kappa: float = 1.0,
    use_innov_gate: bool = True,
    use_contact_reanchor: bool = True,
    detach_delta_chain: bool = False,
    use_func_jvp: bool = False,
    use_quarter_chord: bool = False,
    sub_batch_size: int | None = None,
    step_norm_normalize: bool = True,
    reanchor_thresh: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute SecantJVP-WM chained midpoint-secant Sobolev loss (with Audit #92 P0-1..P0-4 patches).

    Inputs:
        z_seq: [B, H_tan + 2, D_z] realized encoded latent sequence z_{t-1}, z_t, ..., z_{t+H_tan}
        a_seq: [B, H_tan + 1, D_a] realized actions a_{t-1}, a_t, ..., a_{t+H_tan-1}
    P0-1: tau_innov = 3.0 * median_B(e), pairwise cross-chord gate w_pair_k = min(w_k, w_{k+1}),
          skip step-k loss when w_k < 0.25 and re-anchor delta_{k+1} <- sg[dy_{k+1}] before step k+1.
    P0-2: Optional sub_batch_size (e.g. B // 4) for <= 1.50x wall-clock.
    P0-3: Strict sg[z_bar_k] = 0.5 * sg[z_{t+k} + z_{t+k-1}] (no encoder gradient leak).
    P0-4: r_safe = r.clamp_min(1e-6), optional step-size normalization 1/(||du_k|| + c), and QuarterChord mode.
    """
    if sub_batch_size is not None and sub_batch_size < z_seq.shape[0]:
        z_seq = z_seq[:sub_batch_size]
        a_seq = a_seq[:sub_batch_size]

    # P0-3: strict stop-grad on all latent anchors & targets
    z_det = z_seq.detach()
    delta_k = z_det[:, 1] - z_det[:, 0]

    # P0-1: Precompute detached 1-step C^0 dynamics-innovation weights w_0..w_{H_tan}
    # Index m in 0..h_tan corresponds to transition (z_{t-1+m}, a_{t-1+m}) -> z_{t+m}
    # So step k (predicting z_{t+k+1} - z_{t+k} from midpoint of (t+k-1, t+k)) straddles w_k and w_{k+1}!
    with torch.no_grad():
        B = z_det.shape[0]
        n_trans = h_tan + 1
        z_in = z_det[:, :n_trans].reshape(B * n_trans, -1)
        a_in = a_seq[:, :n_trans].reshape(B * n_trans, -1)
        z_pred_1step = dynamics(z_in, a_in).reshape(B, n_trans, -1)
        innov_norm = torch.linalg.vector_norm(z_det[:, 1 : 1 + n_trans] - z_pred_1step, dim=-1)  # [B, h_tan + 1]
        med_e = torch.median(innov_norm, dim=0, keepdim=True).values
        tau_innov = (3.0 * med_e).clamp(min=1e-5)
        w_all = 1.0 / (1.0 + (innov_norm / tau_innov) ** 2)  # [B, h_tan + 1]

    total_loss = torch.zeros((), dtype=torch.float32, device=z_seq.device)
    reanchor_fracs = []
    mean_weights = []
    if use_quarter_chord:
        jvp_fn = quarter_chord_jvp
    elif use_func_jvp:
        jvp_fn = exact_func_jvp
    else:
        jvp_fn = lambda fn, u, v: cd_jvp(fn, u, v, eps=eps)

    for k in range(h_tan):
        # P0-3: midpoint strictly detached z_bar_k = 0.5 * sg[z_{t+k} + z_{t+k-1}]
        z_bar_k = 0.5 * (z_det[:, k + 1] + z_det[:, k])
        a_bar_k = 0.5 * (a_seq[:, k + 1] + a_seq[:, k])
        u_bar_k = torch.cat([z_bar_k, a_bar_k], dim=-1)
        da_k = a_seq[:, k + 1] - a_seq[:, k]

        # P0-1: Pairwise cross-chord weight w_pair_k = min(w_k, w_{k+1}); skip loss when w_k < reanchor_thresh
        w_left = w_all[:, k]
        w_right = w_all[:, k + 1]
        w_pair = torch.minimum(w_left, w_right)
        is_contact_shock = w_left < reanchor_thresh

        if k > 0 and detach_delta_chain:
            delta_k = delta_k.detach()

        v_k = torch.cat([delta_k, da_k], dim=-1)
        delta_next = jvp_fn(dynamics.forward_u, u_bar_k, v_k)
        dy_next = z_det[:, k + 2] - z_det[:, k + 1]

        per_sample_loss = scale_invariant_huber(delta_next, dy_next, c_kappa=c_kappa)
        if step_norm_normalize:
            du_real = torch.cat([z_det[:, k + 1] - z_det[:, k], da_k], dim=-1)
            du_norm = torch.linalg.vector_norm(du_real, dim=-1)
            c_du = torch.median(du_norm).clamp(min=1e-4).detach()
            step_w = c_du / (du_norm + c_du)
            per_sample_loss = per_sample_loss * step_w

        if use_innov_gate:
            eff_w = torch.where(is_contact_shock, torch.zeros_like(w_pair), w_pair) if use_contact_reanchor else w_pair
            mean_weights.append(float(eff_w.mean().item()))
            step_loss = (eff_w * per_sample_loss).mean()
        else:
            mean_weights.append(1.0)
            step_loss = per_sample_loss.mean()

        total_loss = total_loss + (rho ** k) * step_loss

        # P0-1: Re-anchor BEFORE step k+1 whenever current step had contact shock (w_left < thresh or w_right < thresh)
        if use_innov_gate and use_contact_reanchor:
            reanchor_mask = (w_pair < reanchor_thresh).unsqueeze(-1)
            reanchor_fracs.append(float(reanchor_mask.float().mean().item()))
            delta_k = torch.where(reanchor_mask, dy_next, delta_next)
        else:
            delta_k = delta_next

    stats = {
        "mean_innov_weight": float(np.mean(mean_weights)) if mean_weights else 1.0,
        "mean_reanchor_frac": float(np.mean(reanchor_fracs)) if reanchor_fracs else 0.0,
    }
    return total_loss, stats


# ---------------------------------------------------------------------------
# 3. DMControl Wrapper with Exact MuJoCo State Save/Restore & Quaternion Geodesics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DMControlTaskSpec:
    name: str
    domain: str
    task: str
    action_repeat: int = 2
    max_macro_steps: int = 500


PHASE00A_TASKS: list[DMControlTaskSpec] = [
    DMControlTaskSpec("cartpole-swingup", "cartpole", "swingup", action_repeat=2, max_macro_steps=500),
    DMControlTaskSpec("cheetah-run", "cheetah", "run", action_repeat=2, max_macro_steps=500),
    DMControlTaskSpec("walker-walk", "walker", "walk", action_repeat=2, max_macro_steps=500),
    DMControlTaskSpec("quadruped-run", "quadruped", "run", action_repeat=2, max_macro_steps=500),
    DMControlTaskSpec("dog-run", "dog", "run", action_repeat=2, max_macro_steps=500),
]


def flatten_dmc_obs(obs_dict: dict[str, np.ndarray]) -> np.ndarray:
    parts = [np.asarray(obs_dict[k], dtype=np.float64).ravel() for k in sorted(obs_dict.keys())]
    return np.concatenate(parts, axis=0)


class ExactDMControlEnv:
    """DMControl environment wrapper with exact FP64 MuJoCo state save/restore & geodesic midpoint."""

    def __init__(self, spec: DMControlTaskSpec, seed: int = 101) -> None:
        self.spec = spec
        self.seed = int(seed)
        self.env = suite.load(spec.domain, spec.task, task_kwargs={"random": int(seed)})
        self.physics = self.env.physics
        self.model = self.physics.model.ptr
        self.data = self.physics.data.ptr
        self.nq = int(self.model.nq)
        self.nv = int(self.model.nv)
        self.na = int(self.model.na)
        self.action_spec = self.env.action_spec()
        self.action_dim = int(np.prod(self.action_spec.shape))
        self.action_low = np.asarray(self.action_spec.minimum, dtype=np.float64).ravel()
        self.action_high = np.asarray(self.action_spec.maximum, dtype=np.float64).ravel()
        ts0 = self.env.reset()
        self.obs_dim = int(flatten_dmc_obs(ts0.observation).shape[0])
        self.control_dt = float(self.env.control_timestep()) * self.spec.action_repeat
        self.control_hz = float(round(1.0 / self.control_dt, 6))

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.env = suite.load(self.spec.domain, self.spec.task, task_kwargs={"random": int(seed)})
            self.physics = self.env.physics
            self.model = self.physics.model.ptr
            self.data = self.physics.data.ptr
        ts = self.env.reset()
        return flatten_dmc_obs(ts.observation)

    def get_state(self) -> dict[str, np.ndarray | float]:
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "act": self.data.act.copy() if self.na > 0 else np.zeros(0, dtype=np.float64),
            "time": float(self.data.time),
        }

    def set_state(self, state: dict[str, np.ndarray | float]) -> None:
        self.data.qpos[:] = state["qpos"]
        self.data.qvel[:] = state["qvel"]
        if self.na > 0:
            self.data.act[:] = state["act"]
        self.data.time = float(state.get("time", 0.0))
        self.data.ctrl[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def get_obs_from_current_state(self) -> np.ndarray:
        obs_dict = self.env.task.get_observation(self.physics)
        return flatten_dmc_obs(obs_dict)

    def get_reward_from_current_state(self) -> float:
        return float(self.env.task.get_reward(self.physics))

    def step_macro(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        a = np.clip(np.asarray(action, dtype=np.float64), self.action_low, self.action_high)
        total_r = 0.0
        ts = None
        for _ in range(self.spec.action_repeat):
            ts = self.env.step(a)
            total_r += float(ts.reward or 0.0)
        return flatten_dmc_obs(ts.observation), total_r

    def sim_step_from_state(
        self,
        state: dict[str, np.ndarray | float],
        action: np.ndarray,
    ) -> tuple[dict[str, np.ndarray | float], np.ndarray, float]:
        """Pure functional MuJoCo macro step: (state, action) -> (next_state, next_obs, reward)."""
        self.set_state(state)
        a = np.clip(np.asarray(action, dtype=np.float64), self.action_low, self.action_high)
        n_sub = int(self.env._n_sub_steps)
        total_r = 0.0
        for _ in range(self.spec.action_repeat):
            self.env.task.before_step(a, self.physics)
            self.physics.step(nstep=n_sub)
            self.env.task.after_step(self.physics)
            total_r += float(self.env.task.get_reward(self.physics))
        next_state = self.get_state()
        next_obs = self.get_obs_from_current_state()
        return next_state, next_obs, total_r

    def diff_state(
        self,
        s_prev: dict[str, np.ndarray | float],
        s_curr: dict[str, np.ndarray | float],
    ) -> np.ndarray:
        """Tangent difference dx = [dqpos (nv), dqvel (nv), dact (na)] respecting quaternions."""
        dqpos = np.zeros(self.nv, dtype=np.float64)
        mujoco.mj_differentiatePos(self.model, dqpos, 1.0, s_prev["qpos"], s_curr["qpos"])
        dqvel = s_curr["qvel"] - s_prev["qvel"]
        if self.na > 0:
            dact = s_curr["act"] - s_prev["act"]
            return np.concatenate([dqpos, dqvel, dact], axis=0)
        return np.concatenate([dqpos, dqvel], axis=0)

    def integrate_state(
        self,
        s_base: dict[str, np.ndarray | float],
        dx: np.ndarray,
        scale: float,
    ) -> dict[str, np.ndarray | float]:
        """Geodesic state update s_base (+) scale * dx respecting quaternions."""
        qpos = s_base["qpos"].copy()
        dqpos = dx[: self.nv]
        mujoco.mj_integratePos(self.model, qpos, dqpos, float(scale))
        qvel = s_base["qvel"] + float(scale) * dx[self.nv : 2 * self.nv]
        if self.na > 0:
            act = s_base["act"] + float(scale) * dx[2 * self.nv :]
        else:
            act = np.zeros(0, dtype=np.float64)
        return {"qpos": qpos, "qvel": qvel, "act": act, "time": float(s_base.get("time", 0.0))}

    def midpoint_state(
        self,
        s_prev: dict[str, np.ndarray | float],
        s_curr: dict[str, np.ndarray | float],
    ) -> tuple[dict[str, np.ndarray | float], np.ndarray]:
        """Exact geodesic midpoint s_bar and tangent displacement dx such that s_bar +/- 0.5*dx = s_curr/s_prev."""
        dx = self.diff_state(s_prev, s_curr)
        s_bar = self.integrate_state(s_prev, dx, 0.5)
        return s_bar, dx

    def state_to_vec(self, s: dict[str, np.ndarray | float]) -> np.ndarray:
        if self.na > 0:
            return np.concatenate([s["qpos"], s["qvel"], s["act"]], axis=0)
        return np.concatenate([s["qpos"], s["qvel"]], axis=0)


# ---------------------------------------------------------------------------
# 4. Oracle MuJoCo Finite-Difference GD-MPC (Phase 0.0a Ceiling Verification)
# ---------------------------------------------------------------------------
def run_oracle_mujoco_fd_gd_mpc(
    env: ExactDMControlEnv,
    ep_seed: int,
    n_macro_steps: int = 80,
    horizon: int = 10,
    gd_iters: int = 8,
    lr: float = 0.25,
    fd_eps: float = 1e-3,
    warm_start: bool = True,
    use_central_fd: bool = False,
    record_traj: bool = False,
) -> dict[str, Any]:
    """Closed-loop Oracle MuJoCo finite-difference GD-MPC ceiling check."""
    obs0 = env.reset(seed=ep_seed)
    a_dim = env.action_dim
    # Initialize action plan [H, a_dim]
    plan = np.zeros((horizon, a_dim), dtype=np.float64)
    rewards = []
    grad_norms = []
    planned_returns = []
    traj_states = [env.get_state()] if record_traj else []
    traj_obss = [obs0.copy()] if record_traj else []
    traj_actions = []

    def eval_plan(start_state, act_seq: np.ndarray) -> float:
        st = start_state
        ret = 0.0
        for h in range(act_seq.shape[0]):
            st, _, r = env.sim_step_from_state(st, act_seq[h])
            ret += r
        return ret

    for t in range(n_macro_steps):
        cur_state = env.get_state()
        if not warm_start:
            plan = np.zeros((horizon, a_dim), dtype=np.float64)
        # Adam state per step
        m = np.zeros_like(plan)
        v = np.zeros_like(plan)
        beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
        best_plan = plan.copy()
        best_ret = eval_plan(cur_state, best_plan)

        for it in range(1, gd_iters + 1):
            base_ret = eval_plan(cur_state, plan) if not use_central_fd else 0.0
            grad = np.zeros_like(plan)
            for h in range(horizon):
                for j in range(a_dim):
                    a_p = plan.copy()
                    a_p[h, j] = np.clip(a_p[h, j] + fd_eps, env.action_low[j], env.action_high[j])
                    r_p = eval_plan(cur_state, a_p)
                    if use_central_fd:
                        a_m = plan.copy()
                        a_m[h, j] = np.clip(a_m[h, j] - fd_eps, env.action_low[j], env.action_high[j])
                        r_m = eval_plan(cur_state, a_m)
                        denom = max(a_p[h, j] - a_m[h, j], 1e-8)
                        grad[h, j] = (r_p - r_m) / denom
                    else:
                        denom = a_p[h, j] - plan[h, j]
                        if abs(denom) < 1e-8:
                            a_m = plan.copy()
                            a_m[h, j] = np.clip(a_m[h, j] - fd_eps, env.action_low[j], env.action_high[j])
                            r_m = eval_plan(cur_state, a_m)
                            grad[h, j] = (base_ret - r_m) / max(plan[h, j] - a_m[h, j], 1e-8)
                        else:
                            grad[h, j] = (r_p - base_ret) / denom
            grad_norms.append(float(np.linalg.norm(grad)))
            # Gradient ascent via Adam
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad ** 2)
            m_hat = m / (1.0 - beta1 ** it)
            v_hat = v / (1.0 - beta2 ** it)
            plan = np.clip(plan + lr * m_hat / (np.sqrt(v_hat) + adam_eps), env.action_low, env.action_high)
            cur_ret = eval_plan(cur_state, plan)
            if cur_ret > best_ret:
                best_ret = cur_ret
                best_plan = plan.copy()

        plan = best_plan
        planned_returns.append(float(best_ret))
        # Restore true state and execute first action
        env.set_state(cur_state)
        next_obs, r_exec = env.step_macro(plan[0])
        rewards.append(float(r_exec))
        if record_traj:
            traj_actions.append(plan[0].copy())
            traj_states.append(env.get_state())
            traj_obss.append(next_obs.copy())
        # Shift plan
        plan = np.concatenate([plan[1:], np.zeros((1, a_dim), dtype=np.float64)], axis=0)

    mean_step_r = float(np.mean(rewards))
    out: dict[str, Any] = {
        "n_macro_steps": int(n_macro_steps),
        "horizon": int(horizon),
        "gd_iters": int(gd_iters),
        "warm_start": bool(warm_start),
        "total_return_window": float(np.sum(rewards)),
        "mean_reward_per_macro_step": mean_step_r,
        "projected_500step_return": float(mean_step_r * 500.0),
        "mean_planned_horizon_return": float(np.mean(planned_returns)),
        "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
    }
    if record_traj:
        out["_traj"] = {
            "ep_seed": ep_seed,
            "states": traj_states,
            "obss": np.asarray(traj_obss, dtype=np.float64),
            "actions": np.asarray(traj_actions, dtype=np.float64),
            "rewards": np.asarray(rewards, dtype=np.float64),
        }
    return out
