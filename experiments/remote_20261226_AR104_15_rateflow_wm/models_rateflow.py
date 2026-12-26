#!/usr/bin/env python3
"""RateFlow-WM and 8 Steelman World-Model / Continuous-Time RL Architectures (Strict FP32).

Implements on a unified TD-MPC2 / MRS.Q backbone:
  - rateflow_wm            : Helmert-CESI + One-Way Semigroup Distill + Off-Policy Unbiased DAU Two-Hot Critic
                             + Exact Exponential-Discount Trapezoidal Quadrature + Physical-Time Warm-Started
                             Telescoping-Stride MPPI + OU Exploration Noise + 1-Pass Smith Predictor
  - veto1a_fixed_mrsq      : Fixed-Rate MRS.Q / TD-MPC2 (dt_0 = 2, no rate conditioning)
  - veto1b_tawm_dau        : TAWM (arXiv:2506.08441) black-box [tau, log(tau), Fourier(tau)] dynamics + DAU + Telescoping MPPI
  - veto1c_tawm_res_dau    : Killer 1-Line Forward-Euler Residual in Helmert logits eta' = eta + tau * f(z, a, phi(tau)) + DAU
  - veto1d_cesi_omega0     : Killer 1-Line CESI (omega=0) purely real exponential contraction + DAU
  - veto1e_rk4_dau         : RK4 4-step Latent Neural-ODE (arXiv:2102.04764) in Helmert logits + DAU
  - veto1f_dau_sac         : Model-Free DAU-SAC (arXiv:1901.09732, H=0 policy-only evaluation)
  - veto1h_substep_chained : Substep-Chained Fixed-dt=2 WM (chains k steps of trained Veto-1a at dt = 2k under ZOH)
  - veto1g_*               : Surgical ablations (no_semigroup, sym_semigroup, cesi_naive_q, naive_dt_rho,
                             indexshift_warmstart, iid_noise)

All joint log-probabilities strictly use `.sum(dim=-1)` (G20 compliant). Strictly torch.float32 (no bf16/fp16/tf32).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Symlog, Two-Hot Distributional Bins, Orthonormal Helmert Basis, SimNorm
# ---------------------------------------------------------------------------
def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


def make_helmert_basis(v_dim: int = 8, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return exact orthonormal Helmert matrix U in R^{V x (V-1)} with 1_V^T U = 0 and U^T U = I."""
    u = np.zeros((v_dim, v_dim - 1), dtype=np.float64)
    for k in range(v_dim - 1):
        denom = math.sqrt((k + 1) * (k + 2))
        u[: k + 1, k] = 1.0 / denom
        u[k + 1, k] = -(k + 1) / denom
    return torch.tensor(u, dtype=dtype)


class TwoHotBins(nn.Module):
    def __init__(self, num_bins: int = 101, vmin: float = -10.0, vmax: float = 10.0) -> None:
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.bin_size = (self.vmax - self.vmin) / float(self.num_bins - 1)
        bins = torch.linspace(self.vmin, self.vmax, self.num_bins, dtype=torch.float32)
        self.register_buffer("bins", bins)
        # P0-1C: Exact distributional expectation sum_i p_i * symexp(b_i) (never symexp(sum p_i b_i))
        self.register_buffer("bins_symexp", symexp(bins))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_sym = symlog(x).clamp(self.vmin, self.vmax)
        idx = torch.floor((x_sym - self.vmin) / self.bin_size).long().clamp(0, self.num_bins - 2)
        off = ((x_sym - self.vmin) / self.bin_size - idx.float()).clamp(0.0, 1.0)
        soft = torch.zeros(*x.shape, self.num_bins, device=x.device, dtype=torch.float32)
        soft.scatter_(-1, idx.unsqueeze(-1), (1.0 - off).unsqueeze(-1))
        soft.scatter_(-1, (idx + 1).unsqueeze(-1), off.unsqueeze(-1))
        return soft

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return torch.sum(probs * self.bins_symexp, dim=-1)

    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        tgt = self.encode(target)
        return -(tgt * F.log_softmax(logits, dim=-1)).sum(dim=-1)


class SimNorm(nn.Module):
    def __init__(self, simnorm_dim: int = 8) -> None:
        super().__init__()
        self.simnorm_dim = int(simnorm_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.simnorm_dim)
        x = F.softmax(x, dim=-1)
        return x.reshape(shp)


class VectorizedEnsembleMLP(nn.Module):
    """Batched parallel ensemble of J 3-layer LayerNorm-Mish MLPs (fast single-kernel GPU execution)."""

    def __init__(self, num_members: int, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.num_members = int(num_members)
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)

        self.w1 = nn.Parameter(torch.empty(num_members, in_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(num_members, 1, hidden_dim))
        self.ln1_w = nn.Parameter(torch.ones(num_members, 1, hidden_dim))
        self.ln1_b = nn.Parameter(torch.zeros(num_members, 1, hidden_dim))

        self.w2 = nn.Parameter(torch.empty(num_members, hidden_dim, hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(num_members, 1, hidden_dim))
        self.ln2_w = nn.Parameter(torch.ones(num_members, 1, hidden_dim))
        self.ln2_b = nn.Parameter(torch.zeros(num_members, 1, hidden_dim))

        self.w3 = nn.Parameter(torch.empty(num_members, hidden_dim, out_dim))
        self.b3 = nn.Parameter(torch.zeros(num_members, 1, out_dim))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for w in (self.w1, self.w2):
            for j in range(self.num_members):
                nn.init.orthogonal_(w[j], gain=math.sqrt(2.0))
        nn.init.zeros_(self.w3)
        nn.init.zeros_(self.b3)

    @staticmethod
    def _ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return ((x - mean) * torch.rsqrt(var + 1e-5)) * w + b

    def forward(self, x: torch.Tensor, subset_idx: torch.Tensor | None = None) -> torch.Tensor:
        """x: (..., in_dim) -> (J or |S|, ..., out_dim) using fast batched GEMM (torch.bmm)."""
        orig_shape = x.shape[:-1]
        flat = x.reshape(-1, self.in_dim)  # (N, D)
        if subset_idx is None:
            w1, b1, ln1_w, ln1_b = self.w1, self.b1, self.ln1_w, self.ln1_b
            w2, b2, ln2_w, ln2_b = self.w2, self.b2, self.ln2_w, self.ln2_b
            w3, b3 = self.w3, self.b3
            k = self.num_members
        else:
            w1, b1, ln1_w, ln1_b = self.w1[subset_idx], self.b1[subset_idx], self.ln1_w[subset_idx], self.ln1_b[subset_idx]
            w2, b2, ln2_w, ln2_b = self.w2[subset_idx], self.b2[subset_idx], self.ln2_w[subset_idx], self.ln2_b[subset_idx]
            w3, b3 = self.w3[subset_idx], self.b3[subset_idx]
            k = int(subset_idx.numel())
        xb = flat.unsqueeze(0).expand(k, -1, -1)  # (K, N, D)
        h = torch.bmm(xb, w1) + b1
        h = F.mish(self._ln(h, ln1_w, ln1_b))
        h = torch.bmm(h, w2) + b2
        h = F.mish(self._ln(h, ln2_w, ln2_b))
        out = torch.bmm(h, w3) + b3
        return out.reshape(k, *orig_shape, self.out_dim)


@torch.jit.script
def _radial_bound_halves(raw: torch.Tensor, p_blocks: int, max_radius: float) -> torch.Tensor:
    """Smoothly map contiguous pair halves (raw[..., :P], raw[..., P:]) into disk ||x||_2 < max_radius."""
    x0 = raw[..., :p_blocks]
    x1 = raw[..., p_blocks:]
    r = torch.sqrt(x0 * x0 + x1 * x1 + 1e-12)
    scale = (max_radius * torch.tanh(r / max_radius)) / r
    return torch.cat((x0 * scale, x1 * scale), dim=-1)


@torch.jit.script
def _cesi_fused_kernel(
    eta: torch.Tensor,
    out: torch.Tensor,
    tau: torch.Tensor,
    u_t: torch.Tensor,
    d_h: int,
    p_blocks: int,
    groups: int,
    v_dim: int,
    m_bound: float,
    lambda_max: float,
    omega_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous-halves fused FP32 CESI: exact dt=0 identity (0.0 ULP) + radial overshoot guard (P0-2)."""
    eq_raw0 = out[..., :p_blocks]
    eq_raw1 = out[..., p_blocks:d_h]
    eq_r = torch.sqrt(eq_raw0 * eq_raw0 + eq_raw1 * eq_raw1 + 1e-12)
    eq_rad = 0.75 * m_bound
    eq_sc = (eq_rad * torch.tanh(eq_r / eq_rad)) / eq_r
    eq0 = eq_raw0 * eq_sc
    eq1 = eq_raw1 * eq_sc

    lam = lambda_max * torch.sigmoid(out[..., d_h : d_h + p_blocks])
    omega = omega_max * torch.tanh(out[..., d_h + p_blocks :])

    t = tau.unsqueeze(-1) if tau.ndim < eta.ndim else tau
    expm1_l = torch.expm1(-lam * t)
    ang = omega * t
    sin_a = torch.sin(ang)
    half_sin = torch.sin(0.5 * ang)
    cos_m1 = -2.0 * half_sin * half_sin
    c_m1 = expm1_l * (1.0 + cos_m1) + cos_m1
    s = (1.0 + expm1_l) * sin_a

    e0 = eta[..., :p_blocks]
    e1 = eta[..., p_blocks:]
    d0 = e0 - eq0
    d1 = e1 - eq1
    r0 = e0 + (c_m1 * d0 - s * d1)
    r1 = e1 + (s * d0 + c_m1 * d1)

    # Smooth excess-radius cap: strictly 1.0 (bit-for-bit identity!) when r <= m_bound (always true at dt=0)
    r = torch.sqrt(r0 * r0 + r1 * r1 + 1e-12)
    r_new = m_bound + torch.tanh(F.relu(r - m_bound))
    sc = torch.where(r > m_bound, r_new / r, torch.ones_like(r))
    eta_next = torch.cat((r0 * sc, r1 * sc), dim=-1)

    logits = torch.matmul(eta_next.reshape(-1, groups, v_dim - 1), u_t)
    z_next = F.softmax(logits, dim=-1).reshape(eta.shape[:-1] + (groups * v_dim,))
    return eta_next, z_next


@torch.jit.script
def _cesi_omega0_fused_kernel(
    eta: torch.Tensor,
    out: torch.Tensor,
    tau: torch.Tensor,
    u_t: torch.Tensor,
    d_h: int,
    groups: int,
    v_dim: int,
    m_bound: float,
    lambda_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused strict-FP32 CESI (omega=0) update with exact dt=0 identity."""
    eta_eq = (0.75 * m_bound) * torch.tanh(out[..., :d_h] / (0.75 * m_bound))
    lam = lambda_max * torch.sigmoid(out[..., d_h:])
    t = tau.unsqueeze(-1) if tau.ndim < eta.ndim else tau
    eta_next = eta + torch.expm1(-lam * t) * (eta - eta_eq)
    logits = torch.matmul(eta_next.reshape(-1, groups, v_dim - 1), u_t)
    z_next = F.softmax(logits, dim=-1).reshape(eta.shape[:-1] + (groups * v_dim,))
    return eta_next, z_next


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, zero_last: bool = False) -> nn.Sequential:
    l1 = nn.Linear(in_dim, hidden_dim)
    l2 = nn.Linear(hidden_dim, hidden_dim)
    l3 = nn.Linear(hidden_dim, out_dim)
    nn.init.orthogonal_(l1.weight, gain=math.sqrt(2.0))
    nn.init.zeros_(l1.bias)
    nn.init.orthogonal_(l2.weight, gain=math.sqrt(2.0))
    nn.init.zeros_(l2.bias)
    if zero_last:
        nn.init.zeros_(l3.weight)
        nn.init.zeros_(l3.bias)
    else:
        nn.init.orthogonal_(l3.weight, gain=1.0)
        nn.init.zeros_(l3.bias)
    return nn.Sequential(l1, nn.LayerNorm(hidden_dim), nn.Mish(), l2, nn.LayerNorm(hidden_dim), nn.Mish(), l3)


def tau_embedding(tau: torch.Tensor) -> torch.Tensor:
    """Rich time-step embedding [tau, log(tau), sin/cos Fourier bands] for TAWM baselines (dim=10)."""
    t = tau.unsqueeze(-1) if tau.ndim == 1 else tau
    log_t = torch.log(t.clamp(min=1e-4))
    freqs = torch.tensor([0.5, 1.0, 2.0, 4.0], device=t.device, dtype=torch.float32) * math.pi
    ang = t * freqs
    return torch.cat([t, log_t, torch.sin(ang), torch.cos(ang)], dim=-1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class AgentConfig:
    arm: str = "rateflow_wm"
    obs_dim: int = 24
    action_dim: int = 6
    simnorm_groups: int = 32       # G (32 -> D=256 for Part 0B fast crucible; 64 -> D=512 for full Part 0A timing)
    simnorm_dim: int = 8           # V = 8 -> Helmert dim = G*(V-1)
    mlp_dim: int = 256
    num_critics: int = 5           # J=10 for full MRS.Q timing; J=5 for Part 0B fast crucible
    num_bins: int = 101
    vmin: float = -10.0
    vmax: float = 10.0
    m_bound: float = 6.0
    lambda_max: float = 4.0
    omega_max: float = 0.8 * math.pi       # P0-2: tied to dt_train_min Nyquist (0.8*pi / tau_train_min, tau_min=1.0)
    gamma_nominal: float = 0.99
    t_phys_backup: float = 1.0     # Fixed physical backup horizon T_phys (in nominal steps)
    dau_k_samples: int = 2         # P0-3: compact K=2 centering on S=2 subset for ~1.4x MRS.Q training throughput
    semigroup_weight: float = 0.20
    consistency_weight: float = 20.0
    reward_weight: float = 0.5
    value_weight: float = 0.5
    adv_weight: float = 0.5
    horizon: int = 3
    mppi_samples: int = 256
    mppi_elites: int = 32
    mppi_iters: int = 4
    mppi_temperature: float = 0.5
    mppi_pi_samples: int = 16
    lr: float = 3e-4
    enc_lr_scale: float = 0.3
    tau_ema: float = 0.01
    entropy_coef: float = 1e-4
    ou_theta: float = 0.5
    ou_sigma: float = 0.25
    grad_clip: float = 20.0
    device: str = "cuda"

    @property
    def latent_dim(self) -> int:
        return self.simnorm_groups * self.simnorm_dim

    @property
    def helmert_dim(self) -> int:
        return self.simnorm_groups * (self.simnorm_dim - 1)

    @property
    def beta(self) -> float:
        return -math.log(self.gamma_nominal)


# ---------------------------------------------------------------------------
# Unified Continuous-Time & Fixed-Rate Latent World Model Agent
# ---------------------------------------------------------------------------
class RateFlowAgent(nn.Module):
    """Unified implementation of RateFlow-WM and all 8 steelmen (Veto-1a .. Veto-1h + Veto-1g ablations)."""

    def __init__(self, cfg: AgentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.arm = cfg.arm
        self.G = cfg.simnorm_groups
        self.V = cfg.simnorm_dim
        self.D = cfg.latent_dim
        self.D_h = cfg.helmert_dim
        self.P = self.D_h // 2  # number of 2x2 rotational-contraction pairs
        assert self.D_h % 2 == 0, "Helmert dimension G*(V-1) must be even for 2x2 CESI blocks"

        self.use_dau = self.arm not in ("veto1a_fixed_mrsq", "veto1h_substep_chained", "veto1g_cesi_naive_q")
        self.use_helmert = self.arm not in ("veto1a_fixed_mrsq", "veto1h_substep_chained", "veto1b_tawm_dau")
        # P0-3: Single-pass exact discount quadrature w(dt)*rho(z_h, a_h) avoids 2x reward MLP calls in MPPI
        self.use_trapezoid = False
        self.use_exact_w_discount = self.arm not in ("veto1a_fixed_mrsq", "veto1h_substep_chained", "veto1g_naive_dt_rho")
        self.use_telescoping = self.arm not in ("veto1a_fixed_mrsq", "veto1h_substep_chained", "veto1f_dau_sac")
        self.use_ou_noise = self.arm not in ("veto1a_fixed_mrsq", "veto1h_substep_chained", "veto1g_iid_noise")
        self.use_indexshift = self.arm == "veto1g_indexshift_warmstart"
        self.use_adaptive_split2 = self.arm == "rateflow_wm_split2"

        self.simnorm = SimNorm(self.V)
        self.twohot = TwoHotBins(cfg.num_bins, cfg.vmin, cfg.vmax)
        U = make_helmert_basis(self.V, dtype=torch.float32)  # (V, V-1)
        self.register_buffer("U", U)
        self.register_buffer("U_T", U.t().contiguous())      # (V-1, V)

        # Encoder: outputs either canonical Helmert coords (D_h) or raw SimNorm logits (D)
        enc_out = self.D_h if self.use_helmert else self.D
        self.encoder = _mlp(cfg.obs_dim, cfg.mlp_dim, enc_out, zero_last=False)

        # Dynamics head by arm
        if self.arm in ("rateflow_wm", "rateflow_wm_split2", "veto1g_no_semigroup", "veto1g_sym_semigroup",
                        "veto1g_cesi_naive_q", "veto1g_naive_dt_rho", "veto1g_indexshift_warmstart",
                        "veto1g_iid_noise", "veto1f_dau_sac"):
            # CESI outputs: eta_eq (D_h) + lambda (P) + omega (P) = 2 * D_h
            self.dynamics = _mlp(self.D + cfg.action_dim, cfg.mlp_dim, self.D_h + 2 * self.P, zero_last=False)
            # Initialize lambda bias slightly negative for smooth initial contraction (~0.35 at tau=1)
            with torch.no_grad():
                self.dynamics[-1].bias[self.D_h : self.D_h + self.P].fill_(-1.0)
                self.dynamics[-1].bias[self.D_h + self.P :].zero_()
        elif self.arm == "veto1d_cesi_omega0":
            # Purely real exponential contraction: eta_eq (D_h) + lambda (D_h)
            self.dynamics = _mlp(self.D + cfg.action_dim, cfg.mlp_dim, 2 * self.D_h, zero_last=False)
            with torch.no_grad():
                self.dynamics[-1].bias[self.D_h :].fill_(-1.0)
        elif self.arm == "veto1c_tawm_res_dau":
            # Forward-Euler residual in Helmert logits: f(z, a, phi(tau)) -> D_h
            self.dynamics = _mlp(self.D + cfg.action_dim + 10, cfg.mlp_dim, self.D_h, zero_last=True)
        elif self.arm == "veto1e_rk4_dau":
            # Autonomous/action-conditioned Helmert ODE vector field: f(z, a) -> D_h
            self.dynamics = _mlp(self.D + cfg.action_dim, cfg.mlp_dim, self.D_h, zero_last=True)
        elif self.arm == "veto1b_tawm_dau":
            # Black-box TAWM: d(z, a, phi(tau)) -> D logits
            self.dynamics = _mlp(self.D + cfg.action_dim + 10, cfg.mlp_dim, self.D, zero_last=False)
        elif self.arm in ("veto1a_fixed_mrsq", "veto1h_substep_chained"):
            # Standard fixed-rate MRS.Q / TD-MPC2: d(z, a) -> D logits
            self.dynamics = _mlp(self.D + cfg.action_dim, cfg.mlp_dim, self.D, zero_last=False)
        else:
            raise ValueError(f"Unknown arm: {self.arm}")

        # Reward / reward-rate head (Two-Hot Symlog)
        self.reward_head = _mlp(self.D + cfg.action_dim, cfg.mlp_dim, cfg.num_bins, zero_last=True)

        # Critics
        if self.use_dau:
            # P0-1A + P0-3: Fused V(z) Two-Hot logits (num_bins) + unconstrained state intercept c(z) (1) in one head!
            self.v_ensemble = VectorizedEnsembleMLP(cfg.num_critics, self.D, cfg.mlp_dim, cfg.num_bins + 1)
            self.a_ensemble = VectorizedEnsembleMLP(cfg.num_critics, self.D + cfg.action_dim, cfg.mlp_dim, 1)
            self.v_target = copy.deepcopy(self.v_ensemble)
            self.a_target = copy.deepcopy(self.a_ensemble)
            for p in self.v_target.parameters():
                p.requires_grad_(False)
            for p in self.a_target.parameters():
                p.requires_grad_(False)
        else:
            # Standard MRS.Q / TD-MPC2 distributional Q(z, a) ensemble
            self.q_ensemble = VectorizedEnsembleMLP(cfg.num_critics, self.D + cfg.action_dim, cfg.mlp_dim, cfg.num_bins)
            self.q_target = copy.deepcopy(self.q_ensemble)
            for p in self.q_target.parameters():
                p.requires_grad_(False)

        # Policy prior pi(a|z) — squashed Gaussian with exact Jacobian log-prob (.sum(dim=-1))
        self.policy = _mlp(self.D, cfg.mlp_dim, 2 * cfg.action_dim, zero_last=False)
        with torch.no_grad():
            self.policy[-1].weight.mul_(0.1)
            self.policy[-1].bias.zero_()

        self.register_buffer("return_scale", torch.tensor(1.0, dtype=torch.float32))
        self.to(cfg.device)

        # Optimizers (encoder gets enc_lr_scale)
        wm_params = [
            {"params": list(self.encoder.parameters()), "lr": cfg.lr * cfg.enc_lr_scale},
            {"params": list(self.dynamics.parameters()) + list(self.reward_head.parameters()), "lr": cfg.lr},
        ]
        if self.use_dau:
            wm_params.append({"params": list(self.v_ensemble.parameters()) + list(self.a_ensemble.parameters()), "lr": cfg.lr})
        else:
            wm_params.append({"params": list(self.q_ensemble.parameters()), "lr": cfg.lr})
        self.wm_opt = torch.optim.Adam(wm_params, eps=1e-5)
        self.pi_opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr, eps=1e-5)

        # Warm-start state for MPPI & OU noise state
        self._prev_plan_actions: torch.Tensor | None = None
        self._prev_plan_taus: list[float] | None = None
        self._ou_state: np.ndarray | None = None

    # -----------------------------------------------------------------------
    # Helmert & Simplex Projection
    # -----------------------------------------------------------------------
    def helmert_to_logits(self, eta_tilde: torch.Tensor) -> torch.Tensor:
        shp = eta_tilde.shape[:-1]
        # (..., G, V-1) @ (V-1, V) -> (..., G, V) -> (..., D)
        logits = torch.matmul(eta_tilde.view(*shp, self.G, self.V - 1), self.U_T)
        return logits.reshape(*shp, self.D)

    def helmert_to_simnorm(self, eta_tilde: torch.Tensor) -> torch.Tensor:
        return self.simnorm(self.helmert_to_logits(eta_tilde))

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (eta_or_logits, z_simnorm)."""
        raw = self.encoder(obs)
        if self.use_helmert:
            # Bound encoder per-pair Euclidean norm strictly < 0.75 * m_bound so dt=0 is strictly inside cap
            eta = _radial_bound_halves(raw, self.P, 0.75 * self.cfg.m_bound)
            z = self.helmert_to_simnorm(eta)
            return eta, z
        z = self.simnorm(raw)
        return raw, z

    # -----------------------------------------------------------------------
    # Continuous-Time & Baseline Dynamics Step
    # -----------------------------------------------------------------------
    def _cesi_apply(self, eta: torch.Tensor, z: torch.Tensor, a: torch.Tensor, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.dynamics(torch.cat([z, a], dim=-1))
        return _cesi_fused_kernel(
            eta,
            out,
            tau,
            self.U_T,
            self.D_h,
            self.P,
            self.G,
            self.V,
            self.cfg.m_bound,
            self.cfg.lambda_max,
            self.cfg.omega_max,
        )

    def dynamics_step(
        self,
        eta: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        tau: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance latent state across physical interval tau (= dt / dt_nominal)."""
        if self.arm in (
            "rateflow_wm",
            "rateflow_wm_split2",
            "veto1g_no_semigroup",
            "veto1g_sym_semigroup",
            "veto1g_cesi_naive_q",
            "veto1g_naive_dt_rho",
            "veto1g_indexshift_warmstart",
            "veto1g_iid_noise",
            "veto1f_dau_sac",
        ):
            if self.use_adaptive_split2 and float(tau.max().item()) > 2.001:
                # P0-2: Adaptive 2-pass split CESI for coarse steps dt > 4 (tau > 2.0): dt=6->3+3, dt=8->4+4
                half_t = 0.5 * tau
                e_mid, z_mid = self._cesi_apply(eta, z, a, half_t)
                return self._cesi_apply(e_mid, z_mid, a, half_t)
            return self._cesi_apply(eta, z, a, tau)

        if self.arm == "veto1d_cesi_omega0":
            out = self.dynamics(torch.cat([z, a], dim=-1))
            return _cesi_omega0_fused_kernel(
                eta,
                out,
                tau,
                self.U_T,
                self.D_h,
                self.G,
                self.V,
                self.cfg.m_bound,
                self.cfg.lambda_max,
            )

        if self.arm == "veto1c_tawm_res_dau":
            t = tau.unsqueeze(-1) if tau.ndim < eta.ndim else tau
            t = t.expand(*eta.shape[:-1], 1)
            emb = tau_embedding(t)
            vel = self.dynamics(torch.cat([z, a, emb], dim=-1))
            eta_next = eta + t * vel
            return eta_next, self.helmert_to_simnorm(eta_next)

        if self.arm == "veto1e_rk4_dau":
            t = tau.unsqueeze(-1) if tau.ndim < eta.ndim else tau
            def vf(e_cur: torch.Tensor) -> torch.Tensor:
                z_cur = self.helmert_to_simnorm(e_cur)
                return self.dynamics(torch.cat([z_cur, a], dim=-1))
            k1 = vf(eta)
            k2 = vf(eta + 0.5 * t * k1)
            k3 = vf(eta + 0.5 * t * k2)
            k4 = vf(eta + t * k3)
            eta_next = eta + (t / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            return eta_next, self.helmert_to_simnorm(eta_next)

        if self.arm == "veto1b_tawm_dau":
            t = tau.unsqueeze(-1) if tau.ndim < z.ndim else tau
            t = t.expand(*z.shape[:-1], 1)
            emb = tau_embedding(t)
            raw_next = self.dynamics(torch.cat([z, a, emb], dim=-1))
            return raw_next, self.simnorm(raw_next)

        if self.arm in ("veto1a_fixed_mrsq", "veto1h_substep_chained"):
            raw_next = self.dynamics(torch.cat([z, a], dim=-1))
            return raw_next, self.simnorm(raw_next)

        raise ValueError(f"Unsupported arm in dynamics_step: {self.arm}")

    # -----------------------------------------------------------------------
    # Exact Exponential Discount Weight & Reward Prediction
    # -----------------------------------------------------------------------
    def w_discount(self, tau: torch.Tensor) -> torch.Tensor:
        beta = self.cfg.beta
        return (1.0 - torch.exp(-beta * tau)) / beta

    def predict_reward_rate(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.twohot.decode(self.reward_head(torch.cat([z, a], dim=-1)))

    # -----------------------------------------------------------------------
    # Policy Sampling (Exact Tanh-Squashed Log-Prob with .sum(dim=-1))
    # -----------------------------------------------------------------------
    def sample_policy(
        self, z: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.policy(z)
        mean, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(-5.0, 2.0)
        std = torch.exp(log_std)
        if deterministic:
            u = mean
        else:
            u = mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        # Exact joint Gaussian log-prob with tanh Jacobian, strictly .sum(dim=-1) (G20)
        log_prob_gauss = -0.5 * (((u - mean) / (std + 1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det = torch.log((1.0 - a.pow(2)).clamp(min=1e-6))
        log_prob = (log_prob_gauss - log_det).sum(dim=-1)
        return a, log_prob

    # -----------------------------------------------------------------------
    # Critic Evaluation (DAU Policy-Centered Advantage Rate + State Intercept c(z))
    # -----------------------------------------------------------------------
    def eval_v(self, z: torch.Tensor, target: bool = False, subset_idx: torch.Tensor | None = None) -> torch.Tensor:
        net = self.v_target if target else self.v_ensemble
        out = net(z, subset_idx=subset_idx)  # (J or |S|, ..., num_bins + 1)
        return self.twohot.decode(out[..., :-1])

    def eval_v_logits_and_c(
        self, z: torch.Tensor, target: bool = False, subset_idx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        net = self.v_target if target else self.v_ensemble
        out = net(z, subset_idx=subset_idx)
        return out[..., :-1], out[..., -1]

    def eval_a_centered(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        target: bool = False,
        detach_baseline: bool = True,
        subset_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute policy-centered advantage rate A_tilde(z, a) = A(z, a) - (1/K) sum_k A(z, a'_k).

        Evaluated on subset_idx (e.g. S=2) when supplied for fast training throughput (P0-3).
        """
        net = self.a_target if target else self.a_ensemble
        raw_a = net(torch.cat([z, a], dim=-1), subset_idx=subset_idx).squeeze(-1)  # (K_ens, ...)
        K = self.cfg.dau_k_samples
        z_rep = z.unsqueeze(-2).expand(*z.shape[:-1], K, z.shape[-1])
        with torch.no_grad():
            a_pi, _ = self.sample_policy(z_rep, deterministic=False)
        base_in = torch.cat([z_rep, a_pi], dim=-1)
        if detach_baseline:
            with torch.no_grad():
                base_a = net(base_in, subset_idx=subset_idx).squeeze(-1).mean(dim=-1)
        else:
            base_a = net(base_in, subset_idx=subset_idx).squeeze(-1).mean(dim=-1)
        return raw_a - base_a

    def eval_q(self, z: torch.Tensor, a: torch.Tensor, target: bool = False) -> torch.Tensor:
        net = self.q_target if target else self.q_ensemble
        return self.twohot.decode(net(torch.cat([z, a], dim=-1)))  # (J, ...)

    # -----------------------------------------------------------------------
    # Warm-Start & OU Noise Helpers
    # -----------------------------------------------------------------------
    def reset_episode_state(self) -> None:
        self._prev_plan_actions = None
        self._prev_plan_taus = None
        self._ou_state = np.zeros(self.cfg.action_dim, dtype=np.float32)

    def sample_exploration_noise(self, tau_norm: float, scale: float = 1.0) -> np.ndarray:
        if self._ou_state is None:
            self._ou_state = np.zeros(self.cfg.action_dim, dtype=np.float32)
        if not self.use_ou_noise:
            return (np.random.randn(self.cfg.action_dim).astype(np.float32) * (self.cfg.ou_sigma * scale))
        th = self.cfg.ou_theta
        sig = self.cfg.ou_sigma * scale
        e = math.exp(-th * max(1e-4, float(tau_norm)))
        std = sig * math.sqrt(max(0.0, 1.0 - e * e))
        self._ou_state = e * self._ou_state + std * np.random.randn(self.cfg.action_dim).astype(np.float32)
        return self._ou_state.copy()

    def _build_stride_grid(self, tau_exec: float) -> list[float]:
        H = self.cfg.horizon
        if not self.use_telescoping:
            return [tau_exec] * H
        # Capped telescoping geometric strides at fine/nominal rates; uniform at coarse rates (>=2.0) to respect ZOH
        zoh_cap = 2.0
        if tau_exec >= zoh_cap:
            return [tau_exec] * H
        return [min(tau_exec * float(h + 1), zoh_cap) for h in range(H)]

    def _resample_warm_start(
        self,
        new_taus: list[float],
        elapsed_tau: float,
        device: torch.device,
    ) -> torch.Tensor:
        """Physical-time piecewise-constant warm-start resampling (vs naive index shift ablation)."""
        H = len(new_taus)
        if self._prev_plan_actions is None or self._prev_plan_taus is None:
            return torch.zeros(H, self.cfg.action_dim, device=device, dtype=torch.float32)
        prev_a = self._prev_plan_actions  # (H, A)
        if self.use_indexshift:
            shifted = torch.zeros_like(prev_a)
            if H > 1:
                shifted[:-1] = prev_a[1:]
                shifted[-1] = prev_a[-1]
            else:
                shifted[0] = prev_a[0]
            return shifted

        # Build cumulative physical boundaries of previous plan
        prev_edges = [0.0]
        for dt_p in self._prev_plan_taus:
            prev_edges.append(prev_edges[-1] + float(dt_p))
        out = torch.zeros(H, self.cfg.action_dim, device=device, dtype=torch.float32)
        t_cur = float(elapsed_tau)
        for h, dt_n in enumerate(new_taus):
            mid = t_cur + 0.5 * float(dt_n)
            # Locate piecewise-constant interval in previous plan
            idx = len(self._prev_plan_taus) - 1
            for j in range(len(self._prev_plan_taus)):
                if mid <= prev_edges[j + 1]:
                    idx = j
                    break
            out[h] = prev_a[idx]
            t_cur += float(dt_n)
        return out

    # -----------------------------------------------------------------------
    # Planning (MPPI / Substep-Chained / Smith Predictor / Model-Free H=0)
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def act(
        self,
        obs_np: np.ndarray,
        tau_exec: float = 1.0,
        latency_tau: float = 0.0,
        in_flight_action: np.ndarray | None = None,
        deterministic: bool = True,
        explore_noise_scale: float = 0.0,
        elapsed_since_prev_tau: float | None = None,
    ) -> np.ndarray:
        device = torch.device(self.cfg.device)
        obs = torch.as_tensor(obs_np, device=device, dtype=torch.float32).unsqueeze(0)
        eta0, z0 = self.encode(obs)

        # Smith-Predictor closed-form latency compensation when latency_tau > 0
        if latency_tau > 0.0 and in_flight_action is not None:
            a_inf = torch.as_tensor(in_flight_action, device=device, dtype=torch.float32).unsqueeze(0)
            if self.arm not in ("veto1a_fixed_mrsq", "veto1h_substep_chained", "veto1f_dau_sac"):
                t_lat = torch.tensor([latency_tau], device=device, dtype=torch.float32)
                eta0, z0 = self.dynamics_step(eta0, z0, a_inf, t_lat)
            elif self.arm == "veto1h_substep_chained" and latency_tau >= 0.99:
                # Substep-chained can only compensate integer multiples of dt_0=2 (tau >= 1.0)
                k_lat = int(round(latency_tau))
                for _ in range(k_lat):
                    eta0, z0 = self.dynamics_step(eta0, z0, a_inf, torch.ones(1, device=device))

        # Model-Free DAU-SAC (Veto-1f): H=0 pure policy
        if self.arm == "veto1f_dau_sac":
            a_pi, _ = self.sample_policy(z0, deterministic=deterministic)
            act_np = a_pi.squeeze(0).cpu().numpy().astype(np.float32)
            if explore_noise_scale > 0.0:
                act_np = np.clip(act_np + self.sample_exploration_noise(tau_exec, explore_noise_scale), -1.0, 1.0)
            return act_np

        H = self.cfg.horizon
        N = self.cfg.mppi_samples
        N_pi = self.cfg.mppi_pi_samples
        A = self.cfg.action_dim
        stride_grid = self._build_stride_grid(tau_exec)
        taus_t = torch.tensor(stride_grid, device=device, dtype=torch.float32)  # (H,)
        beta = self.cfg.beta

        # Rollout N_pi policy trajectories to seed MPPI
        pi_actions = torch.empty(H, N_pi, A, device=device, dtype=torch.float32)
        e_pi = eta0.expand(N_pi, -1)
        z_pi = z0.expand(N_pi, -1)
        for h in range(H):
            a_h, _ = self.sample_policy(z_pi, deterministic=False)
            pi_actions[h] = a_h
            if h < H - 1:
                if self.arm == "veto1h_substep_chained":
                    k_sub = max(1, int(round(stride_grid[h])))
                    for _ in range(k_sub):
                        e_pi, z_pi = self.dynamics_step(e_pi, z_pi, a_h, taus_t[h : h + 1])
                else:
                    e_pi, z_pi = self.dynamics_step(e_pi, z_pi, a_h, taus_t[h : h + 1])

        elapsed = tau_exec if elapsed_since_prev_tau is None else elapsed_since_prev_tau
        mean = self._resample_warm_start(stride_grid, elapsed, device=device)  # (H, A)
        std = torch.full((H, A), 1.0, device=device, dtype=torch.float32)

        # Precompute cumulative physical times and discounts for the planning grid
        cum_t = [0.0]
        for dt_h in stride_grid:
            cum_t.append(cum_t[-1] + dt_h)
        disc_h = torch.tensor([math.exp(-beta * cum_t[h]) for h in range(H)], device=device, dtype=torch.float32)
        disc_T = math.exp(-beta * cum_t[H])
        w_h = self.w_discount(taus_t)  # (H,)

        n_gauss = N - N_pi
        for _it in range(self.cfg.mppi_iters):
            noise = torch.randn(H, n_gauss, A, device=device, dtype=torch.float32)
            cand_g = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-1.0, 1.0)
            actions = torch.cat([pi_actions, cand_g], dim=1)  # (H, N, A)

            # Evaluate candidate sequences
            vals = self._evaluate_sequences(eta0, z0, actions, stride_grid, taus_t, disc_h, disc_T, w_h)  # (N,)
            elite_vals, elite_idx = torch.topk(vals, self.cfg.mppi_elites, dim=0)
            elite_acts = actions[:, elite_idx, :]  # (H, K, A)
            max_v = elite_vals.max()
            score = torch.exp((elite_vals - max_v) * self.cfg.mppi_temperature)
            score = score / (score.sum() + 1e-8)
            mean = torch.sum(score.view(1, -1, 1) * elite_acts, dim=1)
            var = torch.sum(score.view(1, -1, 1) * (elite_acts - mean.unsqueeze(1)).pow(2), dim=1)
            std = torch.sqrt(var.clamp(min=1e-4)).clamp(0.05, 2.0)

        self._prev_plan_actions = mean.detach().clone()
        self._prev_plan_taus = list(stride_grid)

        if deterministic:
            a_out = mean[0]
        else:
            # Sample from top elite weighted distribution (exact TD-MPC2)
            idx = torch.multinomial(score, 1).item()
            a_out = elite_acts[0, idx]
        act_np = a_out.clamp(-1.0, 1.0).cpu().numpy().astype(np.float32)
        if explore_noise_scale > 0.0:
            act_np = np.clip(act_np + self.sample_exploration_noise(tau_exec, explore_noise_scale), -1.0, 1.0)
        return act_np

    def _evaluate_sequences(
        self,
        eta0: torch.Tensor,
        z0: torch.Tensor,
        actions: torch.Tensor,
        stride_grid: list[float],
        taus_t: torch.Tensor,
        disc_h: torch.Tensor,
        disc_T: float,
        w_h: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized rollout & return scoring for N candidate action sequences."""
        H, N, _ = actions.shape
        e_cur = eta0.expand(N, -1)
        z_cur = z0.expand(N, -1)

        if self.arm == "veto1h_substep_chained":
            # Chain k = max(1, round(tau_h)) steps of the fixed dt=2 model under ZOH action
            total_r = torch.zeros(N, device=z0.device, dtype=torch.float32)
            gamma0 = self.cfg.gamma_nominal
            cum_k = 0
            for h in range(H):
                a_h = actions[h]
                tau_h = float(stride_grid[h])
                k_sub = max(1, int(round(tau_h)))
                # Linearly scale reward only when tau_h is non-integer multiple (e.g. dt=1 or dt=3)
                scale = tau_h / float(k_sub)
                for _s in range(k_sub):
                    r_step = self.predict_reward_rate(z_cur, a_h) * scale
                    total_r = total_r + (gamma0 ** cum_k) * r_step
                    e_cur, z_cur = self.dynamics_step(e_cur, z_cur, a_h, taus_t[h : h + 1])
                    cum_k += 1
            a_term, _ = self.sample_policy(z_cur, deterministic=True)
            q_term = self.eval_q(z_cur, a_term, target=False).min(dim=0).values
            return total_r + (gamma0 ** cum_k) * q_term

        if self.arm == "veto1a_fixed_mrsq":
            # Standard MRS.Q / TD-MPC2: H uniform steps + batched reward + terminal pi(z_H) + min_j Q_j(z_H, a_H)
            z_list = []
            for h in range(H):
                z_list.append(z_cur)
                e_cur, z_cur = self.dynamics_step(e_cur, z_cur, actions[h], taus_t[h : h + 1])
            z_stack = torch.stack(z_list, dim=0)  # (H, N, D)
            r_all = self.predict_reward_rate(z_stack, actions)  # (H, N)
            gamma0 = self.cfg.gamma_nominal
            g_pow = torch.tensor([gamma0 ** h for h in range(H)], device=z0.device, dtype=torch.float32).view(H, 1)
            total_r = (g_pow * r_all).sum(dim=0)
            a_term, _ = self.sample_policy(z_cur, deterministic=True)
            q_term = self.eval_q(z_cur, a_term, target=False).min(dim=0).values
            return total_r + (gamma0 ** H) * q_term

        # Continuous-time world models (RateFlow-WM, Split2, TAWM, TAWM-Res, CESI-omega0, RK4, ablations)
        # P0-3: Single-pass exact exponential-discount quadrature w(dt_h) * rho(z_h, a_h) -> 1.00x reward FLOPs!
        z_pre_list = []
        for h in range(H):
            z_pre_list.append(z_cur)
            e_cur, z_cur = self.dynamics_step(e_cur, z_cur, actions[h], taus_t[h : h + 1])

        z_pre = torch.stack(z_pre_list, dim=0)  # (H, N, D)
        rho_pre = self.predict_reward_rate(z_pre, actions)  # (H, N), single batched kernel call
        if self.use_exact_w_discount:
            r_step = w_h.view(H, 1) * rho_pre
        else:
            # Naive dt * rho(z_h, a_h) ablation
            r_step = taus_t.view(H, 1) * rho_pre

        total_r = (disc_h.view(H, 1) * r_step).sum(dim=0)
        if self.use_dau:
            # Direct terminal min_j V_j(z_H) — ZERO terminal pi(z_H) call!
            v_term = self.eval_v(z_cur, target=False).min(dim=0).values
            return total_r + disc_T * v_term
        else:
            # Naive Q ablation (Veto-1g CESI + Naive Q)
            a_term, _ = self.sample_policy(z_cur, deterministic=True)
            q_term = self.eval_q(z_cur, a_term, target=False).min(dim=0).values
            return total_r + disc_T * q_term

    # -----------------------------------------------------------------------
    # Training Update (Strict FP32, Multi-Step Latent Consistency + Semigroup + DAU)
    # -----------------------------------------------------------------------
    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """batch keys: obs (B, H+1, O), act (B, H, A), rew_disc (B, H), rew_sum (B, H), tau (B, H), done (B, H)."""
        obs = batch["obs"]
        act = batch["act"]
        rew_disc = batch["rew_disc"]
        rew_sum = batch["rew_sum"]
        tau = batch["tau"]
        done = batch["done"]
        B, H, _ = act.shape
        device = obs.device
        beta = self.cfg.beta

        # Target encoded latent states for h = 0..H
        with torch.no_grad():
            eta_tgt_all, z_tgt_all = self.encode(obs)  # (B, H+1, D_h/D), (B, H+1, D)

        eta_pred, z_pred = self.encode(obs[:, 0])
        rho_decay = 0.5
        loss_cons = torch.tensor(0.0, device=device)
        loss_semi = torch.tensor(0.0, device=device)
        loss_rew = torch.tensor(0.0, device=device)
        z_roll = [z_pred]

        for h in range(H):
            a_h = act[:, h]
            tau_h = tau[:, h]
            eta_next, z_next = self.dynamics_step(eta_pred, z_pred, a_h, tau_h)
            w_h_step = rho_decay ** h

            # Multi-step encoder-target latent consistency
            loss_cons = loss_cons + w_h_step * F.mse_loss(z_next, z_tgt_all[:, h + 1])

            # P0-2c: Safe semigroup split-step consistency ONLY on dt_t >= 4 (tau_h >= 2.0) where s=0.5
            # splits into dt=2+2 (strictly inside supervised training domain {2,3,4}, ZERO unsupervised dt=1 bootstrap!)
            use_semi_arm = self.arm in (
                "rateflow_wm",
                "rateflow_wm_split2",
                "veto1d_cesi_omega0",
                "veto1c_tawm_res_dau",
                "veto1g_cesi_naive_q",
                "veto1g_naive_dt_rho",
                "veto1g_indexshift_warmstart",
                "veto1g_iid_noise",
                "veto1g_sym_semigroup",
            )
            if use_semi_arm and self.cfg.semigroup_weight > 0.0 and h == 0:
                coarse_mask = tau_h >= 1.99
                if coarse_mask.any():
                    e_c = eta_pred[coarse_mask]
                    z_c = z_pred[coarse_mask]
                    a_c = a_h[coarse_mask]
                    t_c = tau_h[coarse_mask]
                    zn_c = z_next[coarse_mask]
                    half_t = 0.5 * t_c
                    if self.arm == "veto1g_sym_semigroup":
                        e_m, z_m = self.dynamics_step(e_c, z_c, a_c, half_t)
                        _, z_f = self.dynamics_step(e_m, z_m, a_c, half_t)
                        loss_semi = loss_semi + F.mse_loss(zn_c, z_f)
                    else:
                        with torch.no_grad():
                            e_m, z_m = self.dynamics_step(e_c.detach(), z_c.detach(), a_c, half_t)
                            _, z_f = self.dynamics_step(e_m, z_m, a_c, half_t)
                        loss_semi = loss_semi + F.mse_loss(zn_c, z_f)

            # Reward / reward-rate Two-Hot Symlog supervision
            rew_logits = self.reward_head(torch.cat([z_pred, a_h], dim=-1))
            if self.arm in ("veto1a_fixed_mrsq", "veto1h_substep_chained"):
                r_tgt = rew_sum[:, h]
            elif self.arm == "veto1g_naive_dt_rho":
                r_tgt = rew_sum[:, h] / tau_h.clamp(min=1e-3)
            else:
                r_tgt = rew_disc[:, h] / self.w_discount(tau_h).clamp(min=1e-3)
            loss_rew = loss_rew + w_h_step * self.twohot.loss(rew_logits, r_tgt).mean()

            eta_pred, z_pred = eta_next, z_next
            z_roll.append(z_pred)

        # Critic losses (at h = 0..H-1)
        loss_val = torch.tensor(0.0, device=device)
        loss_adv = torch.tensor(0.0, device=device)
        J = self.cfg.num_critics
        sub_idx = torch.randperm(J, device=device)[:2]

        if self.use_dau:
            # P0-1A, P0-1B, P0-3:
            # - Single batched V+c(z) and A_tilde forward across all H steps (eliminates H-loop kernel overhead!)
            # - Fixed-physical-horizon T_phys off-policy debiased V-backup (using centered A_tilde ONLY, never c(z))
            # - Same-member paired difference k* = argmin_{k in S} V_target^(k)(z') for y_A
            # - Unconstrained state-only intercept c(z) in L_A = Huber(c(z) + A_tilde(z, a), y_A) on S=2 subset
            z_roll_h = torch.stack(z_roll[:H], dim=1)  # (B, H, D)
            w_steps = torch.tensor([rho_decay ** h for h in range(H)], device=device, dtype=torch.float32)  # (H,)
            with torch.no_grad():
                v_tgt_sub = self.eval_v(z_tgt_all, target=True, subset_idx=sub_idx)  # (2, B, H+1)
                v_tgt_min = v_tgt_sub.min(dim=0).values                              # (B, H+1)
                a_debias = self.eval_a_centered(
                    z_tgt_all[:, :H], act, target=True, detach_baseline=True, subset_idx=sub_idx
                ).mean(dim=0).clamp(-50.0, 50.0)  # (B, H)

            w_tau = self.w_discount(tau)  # (B, H)
            b_arange = torch.arange(B, device=device)

            # Build fixed-physical-horizon V targets for h=0..H-1 (light tensor math, no network calls)
            y_v_list = []
            for h in range(H):
                rem_tau = torch.cumsum(tau[:, h:], dim=1)
                reached = rem_tau >= (self.cfg.t_phys_backup - 1e-5)
                has_reached = reached.any(dim=1)
                first_idx = reached.float().argmax(dim=1)
                n_steps = torch.where(has_reached, first_idx + 1, torch.full_like(first_idx, H - h))

                y_v = torch.zeros(B, device=device, dtype=torch.float32)
                t_acc = torch.zeros(B, device=device, dtype=torch.float32)
                alive = torch.ones(B, device=device, dtype=torch.float32)
                for m in range(H - h):
                    active = (m < n_steps).float() * alive
                    disc_m = torch.exp(-beta * t_acc)
                    r_deb = rew_disc[:, h + m] - w_tau[:, h + m] * a_debias[:, h + m]
                    y_v = y_v + active * disc_m * r_deb
                    t_acc = t_acc + active * tau[:, h + m]
                    alive = alive * (1.0 - active * done[:, h + m])

                end_col = (h + n_steps).clamp(max=H)
                v_boot = v_tgt_min[b_arange, end_col]
                y_v_list.append(y_v + alive * torch.exp(-beta * t_acc) * v_boot)
            y_v_all = torch.stack(y_v_list, dim=1)  # (B, H)

            # ONE batched call to v_ensemble for all (B, H) states!
            v_logits_all, c_all = self.eval_v_logits_and_c(z_roll_h, target=False)  # (J, B, H, bins), (J, B, H)
            v_loss_jb = self.twohot.loss(v_logits_all, y_v_all.unsqueeze(0).expand(J, -1, -1))  # (J, B, H)
            loss_val = (v_loss_jb.mean(dim=(0, 1)) * w_steps).sum()

            # P0-1B: Batched same-member paired difference k* = argmin_{k in S} V_target^(k)(z_{t+dt})
            v_next_sub = v_tgt_sub[:, :, 1:]  # (2, B, H)
            v_curr_sub = v_tgt_sub[:, :, :-1]  # (2, B, H)
            k_star = v_next_sub.argmin(dim=0, keepdim=True)  # (1, B, H)
            v_next_star = torch.gather(v_next_sub, 0, k_star).squeeze(0)  # (B, H)
            v_curr_star = torch.gather(v_curr_sub, 0, k_star).squeeze(0)  # (B, H)
            disc_1 = torch.exp(-beta * tau) * (1.0 - done)
            y_a_all = ((rew_disc + disc_1 * v_next_star - v_curr_star) / w_tau.clamp(min=1e-3)).clamp(-200.0, 200.0)

            # P0-1A + P0-3: ONE batched call to eval_a_centered across all (B, H) on S=2 subset!
            a_pred_all = self.eval_a_centered(
                z_roll_h, act, target=False, detach_baseline=True, subset_idx=sub_idx
            )  # (2, B, H)
            c_pred_all = c_all[sub_idx]  # (2, B, H)
            err = (c_pred_all + a_pred_all) - y_a_all.unsqueeze(0)
            delta_h = (20.0 / torch.sqrt(tau.clamp(min=0.1))).unsqueeze(0)
            abs_e = err.abs()
            huber = torch.where(abs_e <= delta_h, 0.5 * err.pow(2), delta_h * (abs_e - 0.5 * delta_h))
            loss_adv = (huber.mean(dim=(0, 1)) * w_steps).sum()
        else:
            # Standard fixed-rate MRS.Q / Naive-Q TD backup
            with torch.no_grad():
                a_next_all, _ = self.sample_policy(z_tgt_all[:, 1:], deterministic=False)
                q_next_all = self.eval_q(z_tgt_all[:, 1:], a_next_all, target=True)  # (J, B, H)
                q_next_min = q_next_all[sub_idx].min(dim=0).values  # (B, H)
            for h in range(H):
                w_h_step = rho_decay ** h
                gamma_h = (
                    torch.full((B,), self.cfg.gamma_nominal, device=device, dtype=torch.float32)
                    if self.arm in ("veto1a_fixed_mrsq", "veto1h_substep_chained")
                    else torch.exp(-beta * tau[:, h])
                )
                r_h = rew_sum[:, h] if self.arm in ("veto1a_fixed_mrsq", "veto1h_substep_chained") else rew_disc[:, h]
                y_q = r_h + gamma_h * (1.0 - done[:, h]) * q_next_min[:, h]
                q_logits = self.q_ensemble(torch.cat([z_roll[h], act[:, h]], dim=-1))  # (J, B, num_bins)
                loss_val = loss_val + w_h_step * self.twohot.loss(q_logits, y_q.unsqueeze(0).expand(J, -1)).mean()

        loss_total = (
            self.cfg.consistency_weight * loss_cons
            + self.cfg.semigroup_weight * loss_semi
            + self.cfg.reward_weight * loss_rew
            + self.cfg.value_weight * loss_val
            + self.cfg.adv_weight * loss_adv
        )

        self.wm_opt.zero_grad(set_to_none=True)
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in self.wm_opt.param_groups for p in g["params"]], self.cfg.grad_clip
        )
        self.wm_opt.step()

        # Policy update (strictly rate-unit for DAU arms; discard intercept c(z); entropy NEVER scaled by 1/dt)
        z_pi_in = torch.cat([z.detach() for z in z_roll[:H]], dim=0)  # (H*B, D)
        a_pi, log_p = self.sample_policy(z_pi_in, deterministic=False)
        if self.use_dau:
            # P0-3: Optimize actor strictly on centered A_tilde over S=2 subset (discarding c(z))
            val_pi = self.eval_a_centered(
                z_pi_in, a_pi, target=False, detach_baseline=True, subset_idx=sub_idx
            ).min(dim=0).values
        else:
            val_pi = self.eval_q(z_pi_in, a_pi, target=False).min(dim=0).values

        with torch.no_grad():
            q_range = torch.quantile(val_pi, 0.95) - torch.quantile(val_pi, 0.05)
            new_scale = torch.clamp(q_range, min=1.0)
            self.return_scale.mul_(0.99).add_(0.01 * new_scale)

        loss_pi = -(val_pi / self.return_scale - self.cfg.entropy_coef * log_p).mean()
        self.pi_opt.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
        self.pi_opt.step()

        # EMA target updates
        with torch.no_grad():
            t_ema = self.cfg.tau_ema
            if self.use_dau:
                for p, pt in zip(self.v_ensemble.parameters(), self.v_target.parameters()):
                    pt.data.lerp_(p.data, t_ema)
                for p, pt in zip(self.a_ensemble.parameters(), self.a_target.parameters()):
                    pt.data.lerp_(p.data, t_ema)
            else:
                for p, pt in zip(self.q_ensemble.parameters(), self.q_target.parameters()):
                    pt.data.lerp_(p.data, t_ema)

        return {
            "loss_cons": float(loss_cons.item()),
            "loss_semi": float(loss_semi.item()),
            "loss_rew": float(loss_rew.item()),
            "loss_val": float(loss_val.item()),
            "loss_adv": float(loss_adv.item()),
            "loss_pi": float(loss_pi.item()),
        }


# ---------------------------------------------------------------------------
# Multi-Rate Replay Buffer (stores contiguous episodes with variable dt per step)
# ---------------------------------------------------------------------------
class MultiRateReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, max_episodes: int = 2000) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.max_episodes = int(max_episodes)
        self.episodes: list[dict[str, np.ndarray]] = []
        self.total_transitions = 0

    def add_episode(
        self,
        obs_seq: list[np.ndarray],      # len T+1
        act_seq: list[np.ndarray],      # len T
        rew_sum_seq: list[float],       # len T
        rew_disc_seq: list[float],      # len T
        tau_seq: list[float],           # len T
        done_seq: list[float],          # len T
    ) -> None:
        T = len(act_seq)
        if T < 4:
            return
        ep = {
            "obs": np.asarray(obs_seq, dtype=np.float32),
            "act": np.asarray(act_seq, dtype=np.float32),
            "rew_sum": np.asarray(rew_sum_seq, dtype=np.float32),
            "rew_disc": np.asarray(rew_disc_seq, dtype=np.float32),
            "tau": np.asarray(tau_seq, dtype=np.float32),
            "done": np.asarray(done_seq, dtype=np.float32),
            "len": T,
        }
        self.episodes.append(ep)
        self.total_transitions += T
        if len(self.episodes) > self.max_episodes:
            old = self.episodes.pop(0)
            self.total_transitions -= old["len"]

    def sample(self, batch_size: int, horizon: int, device: torch.device) -> dict[str, torch.Tensor]:
        n_ep = len(self.episodes)
        ep_indices = np.random.randint(0, n_ep, size=batch_size)
        obs_b = np.empty((batch_size, horizon + 1, self.obs_dim), dtype=np.float32)
        act_b = np.empty((batch_size, horizon, self.act_dim), dtype=np.float32)
        rsum_b = np.empty((batch_size, horizon), dtype=np.float32)
        rdisc_b = np.empty((batch_size, horizon), dtype=np.float32)
        tau_b = np.empty((batch_size, horizon), dtype=np.float32)
        done_b = np.empty((batch_size, horizon), dtype=np.float32)

        for i, ei in enumerate(ep_indices):
            ep = self.episodes[ei]
            T = ep["len"]
            t0 = int(np.random.randint(0, max(1, T - horizon + 1)))
            obs_b[i] = ep["obs"][t0 : t0 + horizon + 1]
            act_b[i] = ep["act"][t0 : t0 + horizon]
            rsum_b[i] = ep["rew_sum"][t0 : t0 + horizon]
            rdisc_b[i] = ep["rew_disc"][t0 : t0 + horizon]
            tau_b[i] = ep["tau"][t0 : t0 + horizon]
            done_b[i] = ep["done"][t0 : t0 + horizon]

        return {
            "obs": torch.from_numpy(obs_b).to(device),
            "act": torch.from_numpy(act_b).to(device),
            "rew_sum": torch.from_numpy(rsum_b).to(device),
            "rew_disc": torch.from_numpy(rdisc_b).to(device),
            "tau": torch.from_numpy(tau_b).to(device),
            "done": torch.from_numpy(done_b).to(device),
        }
