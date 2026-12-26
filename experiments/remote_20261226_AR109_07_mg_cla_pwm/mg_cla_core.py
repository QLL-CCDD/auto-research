"""Core first-order MG-CLA operators, Veto-1 baselines, and TD-MPC2/PWM SimNorm WM loader.

Strictly first-order reverse-mode autograd (zero grad(jvp), zero 2nd-order AD).
Implements:
  - Exact SimNorm(8) block-tangent centering P_Delta (Theorem 2).
  - Purely first-order SplitAdjointGate (Theorem 3) with online Delta-z transition-tangent
    projection U_r and cancellation-free per-sample slack-preserving non-expansive gate.
  - All Veto-1 baseline hooks/operators (B0_PWM_DetachTrue, Veto1a_DetachFalse,
    Veto1b_ScalarBlend, Veto1f_z_NablaPO, Veto1f_fb_GateNoUr, Veto1f_UrOnly,
    Veto1g_TrustRepeats, Veto1h_ExpDecay).
  - Official nicklashansen/tdmpc2 single-task & mt30-5M SimNorm world-model loader
    and pure dm_control + mujoco environment wrapper (action_repeat=2).
"""

from __future__ import annotations

import copy
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Official TD-MPC2 MT30 task ordering (nicklashansen/tdmpc2/common/__init__.py)
MT30_TASKS: list[str] = [
    "walker-stand", "walker-walk", "walker-run", "cheetah-run", "reacher-easy",
    "reacher-hard", "acrobot-swingup", "pendulum-swingup", "cartpole-balance",
    "cartpole-balance-sparse", "cartpole-swingup", "cartpole-swingup-sparse",
    "cup-catch", "finger-spin", "finger-turn-easy", "finger-turn-hard",
    "fish-swim", "hopper-stand", "hopper-hop",
    "walker-walk-backwards", "walker-run-backwards", "cheetah-run-backwards",
    "cheetah-run-front", "cheetah-run-back", "cheetah-jump",
    "hopper-hop-backwards", "reacher-three-easy", "reacher-three-hard",
    "cup-spin", "pendulum-spin",
]


# ---------------------------------------------------------------------------
# 1. Exact SimNorm Block-Tangent Centering & First-Order SplitAdjointGate
# ---------------------------------------------------------------------------

def simnorm_center(v: torch.Tensor, simnorm_dim: int = 8) -> torch.Tensor:
    """Exact SimNorm block-tangent projection P_Delta v = v - (1/V) 1_V 1_V^T v."""
    shp = v.shape
    vb = v.view(*shp[:-1], -1, simnorm_dim)
    vb = vb - vb.mean(dim=-1, keepdim=True)
    return vb.view(*shp)


class SplitAdjointGate(torch.autograd.Function):
    """Purely first-order reverse-mode Manifold-Gated Closed-Loop Adjoint operator.

    Forward returns (z_ol, z_fb) = (z, z).
    Backward executes in exact reverse rollout order t = H-1 .. 0, receiving BOTH
    open-loop costate v_t^ol and policy-feedback costate v_t^fb = K_t^T q_t simultaneously.
    """

    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,
        U_r: Optional[torch.Tensor],
        state_holder: dict[str, Any],
        eta: float,
        kappa: float,
        simnorm_dim: int,
        use_gate: bool,
        done_mask: Optional[torch.Tensor],
        step_idx: int,
    ):
        ctx.U_r = U_r
        ctx.state_holder = state_holder
        ctx.eta = float(eta)
        ctx.kappa = float(kappa)
        ctx.simnorm_dim = int(simnorm_dim)
        ctx.use_gate = bool(use_gate)
        ctx.done_mask = done_mask
        ctx.step_idx = int(step_idx)
        return z.view_as(z), z.view_as(z)

    @staticmethod
    def backward(ctx, grad_ol: torch.Tensor, grad_fb: torch.Tensor):
        simnorm_dim = ctx.simnorm_dim
        state_holder = ctx.state_holder
        U_r = ctx.U_r

        # 1. Exact SimNorm block-tangent centering on both branches (Theorem 2)
        v_ol = simnorm_center(grad_ol, simnorm_dim)
        v_fb_c = simnorm_center(grad_fb, simnorm_dim)

        # 2. Dynamical transition-tangent projection on policy-feedback branch ONLY
        if U_r is not None:
            v_fb = (v_fb_c @ U_r) @ U_r.transpose(-1, -2)
        else:
            v_fb = v_fb_c

        # 3. Per-sample slack-preserving non-expansive feedback-acceptance gate (Theorem 3)
        if ctx.use_gate:
            v_ol_norm = torch.linalg.vector_norm(v_ol, dim=-1)  # (B,)
            prev_norm = state_holder.get("prev_norm", None)
            if prev_norm is None:
                prev_norm = torch.zeros_like(v_ol_norm)
            if ctx.done_mask is not None:
                prev_norm = prev_norm * (1.0 - ctx.done_mask.to(dtype=prev_norm.dtype, device=prev_norm.device))

            budget = torch.maximum((1.0 + ctx.eta) * v_ol_norm, ctx.kappa * prev_norm)

            a = (v_fb * v_fb).sum(dim=-1)
            b_q = 2.0 * (v_ol * v_fb).sum(dim=-1)
            c = (v_ol * v_ol).sum(dim=-1) - budget * budget  # strictly <= 0 when eta > 0

            unconstrained_excess = a + b_q + c
            disc = torch.clamp(b_q * b_q - 4.0 * a * c, min=0.0)
            sqrt_disc = torch.sqrt(disc)

            # Cancellation-free positive root for c <= 0, a > 0:
            #   if b_q >= 0: (-2c) / (b_q + sqrt_disc)
            #   if b_q <  0: (-b_q + sqrt_disc) / (2a)
            eps = 1e-30 if v_ol.dtype == torch.float64 else 1e-24
            root_pos_b = (-2.0 * c) / (b_q + sqrt_disc + eps)
            root_neg_b = (-b_q + sqrt_disc) / (2.0 * a + eps)
            alpha_quad = torch.where(b_q >= 0.0, root_pos_b, root_neg_b)
            alpha_quad = torch.clamp(alpha_quad, min=0.0, max=1.0)

            accept_full = (unconstrained_excess <= 0.0) | (a <= eps)
            alpha = torch.where(accept_full, torch.ones_like(a), alpha_quad)
            lam = v_ol + alpha.unsqueeze(-1) * v_fb
        else:
            alpha = torch.ones(v_ol.shape[:-1], dtype=v_ol.dtype, device=v_ol.device)
            lam = v_ol + v_fb

        lam_norm = torch.linalg.vector_norm(lam, dim=-1)
        state_holder["prev_norm"] = lam_norm.detach()

        # Optional lightweight diagnostic telemetry (detached, zero overhead when off)
        if state_holder.get("record_diag", False):
            state_holder.setdefault("backward_order", []).append(ctx.step_idx)
            v_fb_c_sq = (v_fb_c * v_fb_c).sum(dim=-1)
            diag_U = U_r if U_r is not None else state_holder.get("diag_U_r", None)
            if diag_U is not None:
                v_fb_proj_diag = (v_fb_c @ diag_U) @ diag_U.transpose(-1, -2)
                v_perp_sq = ((v_fb_c - v_fb_proj_diag) ** 2).sum(dim=-1)
            else:
                v_perp_sq = torch.zeros_like(v_fb_c_sq)
            ol_dead_sq = ((grad_ol - v_ol) ** 2).sum(dim=-1)
            ol_tot_sq = (grad_ol ** 2).sum(dim=-1)
            fb_dead_sq = ((grad_fb - v_fb_c) ** 2).sum(dim=-1)
            fb_tot_sq = (grad_fb ** 2).sum(dim=-1)
            state_holder.setdefault("step_stats", []).append({
                "step": ctx.step_idx,
                "v_ol_norm_mean": float(torch.linalg.vector_norm(v_ol, dim=-1).mean().item()),
                "v_fb_c_norm_mean": float(torch.linalg.vector_norm(v_fb_c, dim=-1).mean().item()),
                "v_fb_proj_norm_mean": float(torch.linalg.vector_norm(v_fb, dim=-1).mean().item()),
                "lam_norm_mean": float(lam_norm.mean().item()),
                "alpha_mean": float(alpha.mean().item()),
                "alpha_min": float(alpha.min().item()),
                "alpha_frac_lt1": float((alpha < 0.999999).float().mean().item()),
                "v_fb_c_sq_sum": float(v_fb_c_sq.sum().item()),
                "v_perp_sq_sum": float(v_perp_sq.sum().item()),
                "ol_dead_sq_sum": float(ol_dead_sq.sum().item()),
                "ol_tot_sq_sum": float(ol_tot_sq.sum().item()),
                "fb_dead_sq_sum": float(fb_dead_sq.sum().item()),
                "fb_tot_sq_sum": float(fb_tot_sq.sum().item()),
            })

        return lam, None, None, None, None, None, None, None, None


def register_terminal_norm_hook(
    z_H: torch.Tensor,
    state_holder: dict[str, Any],
    simnorm_dim: int = 8,
) -> None:
    """Record ||P_Delta lambda_H||_2 at terminal latent z_H without modifying grad."""

    def _hook(grad: torch.Tensor) -> torch.Tensor:
        g_bar = simnorm_center(grad.detach(), simnorm_dim)
        norm_H = torch.linalg.vector_norm(g_bar, dim=-1)
        state_holder["prev_norm"] = norm_H
        if state_holder.get("record_diag", False):
            state_holder["lam_H_norm_mean"] = float(norm_H.mean().item())
        return grad

    z_H.register_hook(_hook)


# ---------------------------------------------------------------------------
# 2. Online Dynamical Transition-Tangent Subspace U_r (Exact SVD + Streaming Oja)
# ---------------------------------------------------------------------------

def compute_transition_basis_svd(
    delta_z: torch.Tensor,
    var_thresh: float = 0.95,
    simnorm_dim: int = 8,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute transition-tangent basis U_r from real latent displacements Delta z_t."""
    dz = delta_z.to(torch.float64)
    # Verify SimNorm zero-sum invariance per 8-dim block before centering
    blk_sum_max = float(dz.view(*dz.shape[:-1], -1, simnorm_dim).sum(dim=-1).abs().max().item())
    dz = simnorm_center(dz, simnorm_dim)
    # Center mean displacement? Note: Delta z_t is a tangent vector; uncentered second moment
    # E[Delta z Delta z^T] captures both drift direction and spread along the transition manifold!
    # We report BOTH uncentered (transition tangent) and mean-centered spectra for full transparency.
    _, S, Vh = torch.linalg.svd(dz, full_matrices=False)
    energy = S * S
    cum_var = torch.cumsum(energy, dim=0) / energy.sum().clamp_min(1e-30)

    def _rank_at(p: float) -> int:
        idx = torch.nonzero(cum_var >= p, as_tuple=False)
        return int(idx[0].item() + 1) if idx.numel() > 0 else int(S.numel())

    r50 = _rank_at(0.50)
    r90 = _rank_at(0.90)
    r95 = _rank_at(0.95)
    r99 = _rank_at(0.99)
    r_sel = _rank_at(var_thresh)

    # Effective rank (Roy & Vetterli spectral entropy)
    probs = (energy / energy.sum().clamp_min(1e-30)).clamp_min(1e-30)
    eff_rank_entropy = float(torch.exp(-(probs * torch.log(probs)).sum()).item())

    # Mean-centered check
    dz_mc = dz - dz.mean(dim=0, keepdim=True)
    _, S_mc, _ = torch.linalg.svd(dz_mc, full_matrices=False)
    e_mc = S_mc * S_mc
    cum_mc = torch.cumsum(e_mc, dim=0) / e_mc.sum().clamp_min(1e-30)
    r95_mc = int(torch.nonzero(cum_mc >= 0.95, as_tuple=False)[0].item() + 1)

    U_r = Vh[:r_sel].transpose(0, 1).contiguous().to(delta_z.dtype)  # (d_z, r)
    # Enforce exact SimNorm tangent orthogonality on columns of U_r
    U_r_64 = simnorm_center(U_r.transpose(0, 1).to(torch.float64), simnorm_dim).transpose(0, 1)
    U_r_64, _ = torch.linalg.qr(U_r_64, mode="reduced")
    U_r = U_r_64.to(delta_z.dtype).contiguous()

    d_z = int(delta_z.shape[-1])
    stats = {
        "n_transitions": int(delta_z.shape[0]),
        "d_z": d_z,
        "simnorm_block_sum_max_abs": blk_sum_max,
        "r_50": r50,
        "r_90": r90,
        "r_95": r95,
        "r_99": r99,
        "r_95_frac": r95 / float(d_z),
        "r_99_frac": r99 / float(d_z),
        "r_95_mean_centered": r95_mc,
        "r_95_mean_centered_frac": r95_mc / float(d_z),
        "effective_rank_entropy": eff_rank_entropy,
        "selected_rank": r_sel,
        "selected_var_explained": float(cum_var[r_sel - 1].item()),
        "top10_singular_values": [float(x) for x in S[:10].tolist()],
    }
    return U_r, stats


def streaming_subspace_iteration(
    delta_z: torch.Tensor,
    rank: int,
    n_passes: int = 3,
    batch_size: int = 256,
    lr: float = 0.5,
    simnorm_dim: int = 8,
    seed: int = 101,
) -> torch.Tensor:
    """Streaming 1-step subspace/Oja iteration on real latent displacements Delta z_t."""
    g = torch.Generator(device=delta_z.device)
    g.manual_seed(seed)
    d_z = delta_z.shape[-1]
    U = torch.randn((d_z, rank), generator=g, device=delta_z.device, dtype=torch.float32)
    U = simnorm_center(U.T, simnorm_dim).T
    U, _ = torch.linalg.qr(U, mode="reduced")
    n = delta_z.shape[0]
    for _ in range(n_passes):
        perm = torch.randperm(n, generator=g, device=delta_z.device)
        for i in range(0, n, batch_size):
            xb = simnorm_center(delta_z[perm[i : i + batch_size]], simnorm_dim)
            cov_u = (xb.T @ (xb @ U)) / float(max(xb.shape[0], 1))
            U = U + lr * cov_u
            U = simnorm_center(U.T, simnorm_dim).T
            U, _ = torch.linalg.qr(U, mode="reduced")
    return U


# ---------------------------------------------------------------------------
# 3. Official TD-MPC2 / PWM SimNorm World Model (Exact Checkpoint Compatibility)
# ---------------------------------------------------------------------------

class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith("omegaconf"):
            return type(name, (object,), {"__setstate__": lambda self, s: None})
        return super().find_class(module, name)


class _StubPickleModule:
    Unpickler = _StubUnpickler

    @staticmethod
    def load(f):
        return _StubUnpickler(f).load()


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


class SimNorm(nn.Module):
    def __init__(self, simnorm_dim: int = 8):
        super().__init__()
        self.dim = int(simnorm_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shp)


class NormedLinear(nn.Linear):
    """Exact TD-MPC2 NormedLinear: Linear -> Dropout(eval=off) -> LayerNorm -> Act."""

    def __init__(self, in_features: int, out_features: int, act: Optional[nn.Module] = None):
        super().__init__(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)
        self.act = act if act is not None else nn.Mish(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = super().forward(x)
        return self.act(self.ln(x))


class TDMPC2Policy(nn.Module):
    """Official TD-MPC2 stochastic/deterministic policy head _pi(z[, task_emb])."""

    def __init__(self, in_dim: int, mlp_dim: int, action_dim: int, action_mask: Optional[torch.Tensor] = None):
        super().__init__()
        self.net = nn.Sequential(
            NormedLinear(in_dim, mlp_dim),
            NormedLinear(mlp_dim, mlp_dim),
            nn.Linear(mlp_dim, 2 * action_dim),
        )
        if action_mask is not None:
            self.register_buffer("action_mask", action_mask.clone().float())
        else:
            self.action_mask = None

    def forward(self, z_in: torch.Tensor) -> torch.Tensor:
        mu, _ = self.net(z_in).chunk(2, dim=-1)
        if self.action_mask is not None:
            mu = mu * self.action_mask
        return torch.tanh(mu)


class TDMPC2WorldModel(nn.Module):
    """Exact architecture matching nicklashansen/tdmpc2 single-task & mt30-5M checkpoints."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        enc_dim: int = 256,
        mlp_dim: int = 512,
        latent_dim: int = 512,
        simnorm_dim: int = 8,
        num_bins: int = 101,
        vmin: float = -10.0,
        vmax: float = 10.0,
        num_q: int = 5,
        multitask: bool = False,
        num_tasks: int = 0,
        task_dim: int = 0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.simnorm_dim = simnorm_dim
        self.num_bins = num_bins
        self.vmin = vmin
        self.vmax = vmax
        self.num_q = num_q
        self.multitask = multitask
        self.task_dim = task_dim

        if multitask:
            self._task_emb = nn.Embedding(num_tasks, task_dim, max_norm=1)

        self._encoder = nn.Sequential(
            NormedLinear(obs_dim + task_dim, enc_dim),
            NormedLinear(enc_dim, latent_dim, act=SimNorm(simnorm_dim)),
        )
        self._dynamics = nn.Sequential(
            NormedLinear(latent_dim + action_dim + task_dim, mlp_dim),
            NormedLinear(mlp_dim, mlp_dim),
            NormedLinear(mlp_dim, latent_dim, act=SimNorm(simnorm_dim)),
        )
        self._reward = nn.Sequential(
            NormedLinear(latent_dim + action_dim + task_dim, mlp_dim),
            NormedLinear(mlp_dim, mlp_dim),
            nn.Linear(mlp_dim, num_bins),
        )
        self._pi_net = nn.Sequential(
            NormedLinear(latent_dim + task_dim, mlp_dim),
            NormedLinear(mlp_dim, mlp_dim),
            nn.Linear(mlp_dim, 2 * action_dim),
        )
        # Ensemble Q-networks (5 x 3-layer MLP with LayerNorm + Mish)
        self._qs = nn.ModuleList([
            nn.Sequential(
                NormedLinear(latent_dim + action_dim + task_dim, mlp_dim),
                NormedLinear(mlp_dim, mlp_dim),
                nn.Linear(mlp_dim, num_bins),
            )
            for _ in range(num_q)
        ])
        self.register_buffer("dreg_bins", torch.linspace(vmin, vmax, num_bins, dtype=torch.float32))

    def _cat_task(self, x: torch.Tensor, task_id: Optional[int]) -> torch.Tensor:
        if not self.multitask:
            return x
        assert task_id is not None
        t = torch.full((x.shape[0],), int(task_id), dtype=torch.long, device=x.device)
        emb = self._task_emb(t)
        return torch.cat([x, emb], dim=-1)

    def encode(self, obs: torch.Tensor, task_id: Optional[int] = None) -> torch.Tensor:
        return self._encoder(self._cat_task(obs, task_id))

    def next(self, z: torch.Tensor, a: torch.Tensor, task_id: Optional[int] = None) -> torch.Tensor:
        zt = self._cat_task(z, task_id)
        return self._dynamics(torch.cat([zt, a], dim=-1))

    def two_hot_inv(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        val = (probs * self.dreg_bins.to(dtype=logits.dtype, device=logits.device)).sum(dim=-1)
        return symexp(val)

    def reward(self, z: torch.Tensor, a: torch.Tensor, task_id: Optional[int] = None) -> torch.Tensor:
        zt = self._cat_task(z, task_id)
        return self.two_hot_inv(self._reward(torch.cat([zt, a], dim=-1)))

    def step(self, z: torch.Tensor, a: torch.Tensor, task_id: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.next(z, a, task_id), self.reward(z, a, task_id)

    def value_from_frozen_pi(
        self,
        z: torch.Tensor,
        frozen_pi: TDMPC2Policy,
        task_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Smooth neural state-value V_omega(z) = mean_q Q_q(z, pi_frozen(z)).
        Depends ONLY on z (zero direct grad into trainable actor params theta).
        """
        zt = self._cat_task(z, task_id)
        a_bar = frozen_pi(zt)
        za = torch.cat([zt, a_bar], dim=-1)
        q_vals = torch.stack([self.two_hot_inv(q(za)) for q in self._qs], dim=0)  # (num_q, B)
        return q_vals.mean(dim=0)

    def make_policy_copy(self, action_dim_active: Optional[int] = None) -> TDMPC2Policy:
        mask = None
        if self.multitask and action_dim_active is not None:
            mask = torch.zeros(self.action_dim, dtype=torch.float32)
            mask[:action_dim_active] = 1.0
        pol = TDMPC2Policy(
            in_dim=self.latent_dim + self.task_dim,
            mlp_dim=self._pi_net[0].out_features,
            action_dim=self.action_dim,
            action_mask=mask,
        )
        pol.net.load_state_dict(self._pi_net.state_dict())
        return pol

    @classmethod
    def from_checkpoint(cls, ckpt_path: str | Path, device: torch.device) -> "TDMPC2WorldModel":
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except ModuleNotFoundError:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, pickle_module=_StubPickleModule)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck

        multitask = "_task_emb.weight" in sd
        num_tasks, task_dim = (int(sd["_task_emb.weight"].shape[0]), int(sd["_task_emb.weight"].shape[1])) if multitask else (0, 0)
        enc_w0 = sd["_encoder.state.0.weight"]
        enc_dim = int(enc_w0.shape[0])
        obs_dim = int(enc_w0.shape[1]) - task_dim
        latent_dim = int(sd["_encoder.state.1.weight"].shape[0])
        mlp_dim = int(sd["_dynamics.0.weight"].shape[0])
        action_dim = int(sd["_dynamics.0.weight"].shape[1]) - latent_dim - task_dim
        num_bins = int(sd["_reward.2.weight"].shape[0])
        num_q = int(sd["_Qs.params.0"].shape[0])

        wm = cls(
            obs_dim=obs_dim,
            action_dim=action_dim,
            enc_dim=enc_dim,
            mlp_dim=mlp_dim,
            latent_dim=latent_dim,
            simnorm_dim=8,
            num_bins=num_bins,
            vmin=-10.0,
            vmax=10.0,
            num_q=num_q,
            multitask=multitask,
            num_tasks=num_tasks,
            task_dim=task_dim,
        )

        with torch.no_grad():
            if multitask:
                wm._task_emb.weight.copy_(sd["_task_emb.weight"])
            # Encoder (2 NormedLinear layers)
            for i in range(2):
                wm._encoder[i].weight.copy_(sd[f"_encoder.state.{i}.weight"])
                wm._encoder[i].bias.copy_(sd[f"_encoder.state.{i}.bias"])
                wm._encoder[i].ln.weight.copy_(sd[f"_encoder.state.{i}.ln.weight"])
                wm._encoder[i].ln.bias.copy_(sd[f"_encoder.state.{i}.ln.bias"])
            # Dynamics (3 NormedLinear layers)
            for i in range(3):
                wm._dynamics[i].weight.copy_(sd[f"_dynamics.{i}.weight"])
                wm._dynamics[i].bias.copy_(sd[f"_dynamics.{i}.bias"])
                wm._dynamics[i].ln.weight.copy_(sd[f"_dynamics.{i}.ln.weight"])
                wm._dynamics[i].ln.bias.copy_(sd[f"_dynamics.{i}.ln.bias"])
            # Reward (2 NormedLinear + 1 Linear)
            for i in range(2):
                wm._reward[i].weight.copy_(sd[f"_reward.{i}.weight"])
                wm._reward[i].bias.copy_(sd[f"_reward.{i}.bias"])
                wm._reward[i].ln.weight.copy_(sd[f"_reward.{i}.ln.weight"])
                wm._reward[i].ln.bias.copy_(sd[f"_reward.{i}.ln.bias"])
            wm._reward[2].weight.copy_(sd["_reward.2.weight"])
            wm._reward[2].bias.copy_(sd["_reward.2.bias"])
            # Policy prior _pi
            for i in range(2):
                wm._pi_net[i].weight.copy_(sd[f"_pi.{i}.weight"])
                wm._pi_net[i].bias.copy_(sd[f"_pi.{i}.bias"])
                wm._pi_net[i].ln.weight.copy_(sd[f"_pi.{i}.ln.weight"])
                wm._pi_net[i].ln.bias.copy_(sd[f"_pi.{i}.ln.bias"])
            wm._pi_net[2].weight.copy_(sd["_pi.2.weight"])
            wm._pi_net[2].bias.copy_(sd["_pi.2.bias"])
            # Q-ensemble (unstacked from TensorDictParams 0..9)
            for q_idx in range(num_q):
                qnet = wm._qs[q_idx]
                qnet[0].weight.copy_(sd["_Qs.params.0"][q_idx])
                qnet[0].bias.copy_(sd["_Qs.params.1"][q_idx])
                qnet[0].ln.weight.copy_(sd["_Qs.params.2"][q_idx])
                qnet[0].ln.bias.copy_(sd["_Qs.params.3"][q_idx])
                qnet[1].weight.copy_(sd["_Qs.params.4"][q_idx])
                qnet[1].bias.copy_(sd["_Qs.params.5"][q_idx])
                qnet[1].ln.weight.copy_(sd["_Qs.params.6"][q_idx])
                qnet[1].ln.bias.copy_(sd["_Qs.params.7"][q_idx])
                qnet[2].weight.copy_(sd["_Qs.params.8"][q_idx])
                qnet[2].bias.copy_(sd["_Qs.params.9"][q_idx])

        wm.to(device=device, dtype=torch.float32)
        wm.eval()
        for p in wm.parameters():
            p.requires_grad_(False)
        return wm


# ---------------------------------------------------------------------------
# 4. Pure dm_control + MuJoCo Environment Wrapper (action_repeat=2, state save/restore)
# ---------------------------------------------------------------------------

class DMCEnvWrapper:
    """Exact TD-MPC2 DMControl wrapper (action_repeat=2, exact observation flattening)."""

    def __init__(self, task_name: str, seed: int = 101, pad_obs_dim: Optional[int] = None):
        from dm_control import suite
        from dm_control.suite.wrappers import action_scale

        self.task_name = task_name
        domain, task = task_name.replace("-", "_").split("_", 1)
        domain = {"cup": "ball_in_cup", "pointmass": "point_mass"}.get(domain, domain)
        raw_env = suite.load(domain, task, task_kwargs={"random": seed})
        self._raw_env = raw_env
        self.env = action_scale.Wrapper(raw_env, minimum=-1.0, maximum=1.0)
        self.raw_obs_dim = int(sum(int(np.prod(v.shape)) if v.shape else 1 for v in self.env.observation_spec().values()))
        self.pad_obs_dim = int(pad_obs_dim) if pad_obs_dim is not None else self.raw_obs_dim
        self.action_dim = int(self.env.action_spec().shape[0])
        self.action_dtype = self.env.action_spec().dtype
        self.action_repeat = 2
        self.control_timestep = float(raw_env.control_timestep()) * self.action_repeat

    def _obs_to_vec(self, obs_dict: dict[str, np.ndarray]) -> np.ndarray:
        arr = np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1) for v in obs_dict.values()], axis=0)
        if arr.shape[0] < self.pad_obs_dim:
            arr = np.concatenate([arr, np.zeros(self.pad_obs_dim - arr.shape[0], dtype=np.float32)], axis=0)
        return arr

    def reset(self) -> np.ndarray:
        ts = self.env.reset()
        return self._obs_to_vec(ts.observation)

    def get_physics_state(self) -> np.ndarray:
        return self.env.physics.get_state().copy()

    def set_physics_state(self, state: np.ndarray) -> np.ndarray:
        with self.env.physics.reset_context():
            self.env.physics.set_state(state)
        self.env.physics.forward()
        self._raw_env._reset_next_step = False
        self._raw_env._step_count = 0
        obs_dict = self._raw_env._task.get_observation(self.env.physics)
        return self._obs_to_vec(obs_dict)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        act = np.asarray(action[: self.action_dim], dtype=self.action_dtype)
        act = np.clip(act, -1.0, 1.0)
        rew = 0.0
        for _ in range(self.action_repeat):
            ts = self.env.step(act)
            rew += float(ts.reward or 0.0)
        return self._obs_to_vec(ts.observation), rew


# ---------------------------------------------------------------------------
# 5. Unified Imagined Rollout Engine for ALL 9 Arms (100% First-Order)
# ---------------------------------------------------------------------------

def imagined_rollout_loss(
    wm: TDMPC2WorldModel,
    actor: TDMPC2Policy,
    frozen_pi: TDMPC2Policy,
    z0: torch.Tensor,
    horizon: int,
    gamma: float,
    arm: str,
    task_id: Optional[int] = None,
    U_r: Optional[torch.Tensor] = None,
    arm_params: Optional[dict[str, Any]] = None,
    record_diag: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run H-step imagined rollout under exact specified arm and return (-J, diag_holder).

    All arms share identical forward trajectory (z_0..z_H, a_0..a_{H-1}, r_0..r_{H-1})
    to machine precision; ONLY the backward adjoint operator differs!
    """
    params = arm_params or {}
    B = z0.shape[0]
    device = z0.device
    dtype = z0.dtype

    state_holder: dict[str, Any] = {"record_diag": record_diag, "diag_U_r": U_r}
    z = z0.detach().requires_grad_(True)
    total_return = torch.zeros(B, dtype=dtype, device=device)
    disc = 1.0

    # Track z_0 gradient norm for adjoint amplification ratio ||lambda_0|| / ||lambda_H||
    z0_grad_box: dict[str, Any] = {}
    zH_grad_box: dict[str, Any] = {}
    if record_diag:
        def _z0_hook(g: torch.Tensor) -> torch.Tensor:
            g_c = simnorm_center(g.detach(), wm.simnorm_dim)
            norms = torch.linalg.vector_norm(g_c, dim=-1)
            z0_grad_box["lam_0_norm_mean"] = float(norms.mean().item())
            z0_grad_box["lam_0_norm_median"] = float(norms.median().item())
            z0_grad_box["lam_0_norm_max"] = float(norms.max().item())
            z0_grad_box["lam_0_max_over_median"] = float(norms.max().item() / max(float(norms.median().item()), 1e-30))
            return g
        z.register_hook(_z0_hook)

    for t in range(horizon):
        if arm == "B0_PWM_DetachTrue":
            z_ol = z
            z_fb = z.detach()
        elif arm == "Veto1a_DetachFalse":
            z_ol = z
            z_fb = z
        elif arm == "Veto1b_ScalarBlend":
            beta = float(params["beta"])
            z_ol = z
            z_fb = beta * z + (1.0 - beta) * z.detach()
        elif arm == "Veto1f_z_NablaPO":
            # 2-line Nabla-PO (2611.39503) per-step batch-median-relative hook clipping on detach=False
            c_med = float(params.get("c_med", 2.0))
            if t > 0:
                def _make_nabla_po_hook(cm: float):
                    def _hook(g: torch.Tensor) -> torch.Tensor:
                        norms = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
                        med = torch.median(norms)
                        cap = cm * med
                        scale = torch.clamp(cap / norms.clamp_min(1e-12), max=1.0)
                        return g * scale
                    return _hook
                z.register_hook(_make_nabla_po_hook(c_med))
            z_ol = z
            z_fb = z
        elif arm == "Veto1f_fb_GateNoUr":
            eta = float(params.get("eta", 0.25))
            kappa = float(params.get("kappa", 1.05))
            z_ol, z_fb = SplitAdjointGate.apply(
                z, None, state_holder, eta, kappa, wm.simnorm_dim, True, None, t
            )
        elif arm == "Veto1f_UrOnly":
            z_ol, z_fb = SplitAdjointGate.apply(
                z, U_r, state_holder, 0.25, 1.05, wm.simnorm_dim, False, None, t
            )
        elif arm == "Veto1g_TrustRepeats":
            # Trust What Repeats (2611.27648): rollout-level 10x-median action-gradient capping
            z_ol = z
            z_fb = z
        elif arm == "Veto1h_ExpDecay":
            # DiffPhysDrone (2407.10648): fixed exponential temporal gradient decay on dynamics step
            z_ol = z
            z_fb = z
        elif arm == "MG_CLA":
            eta = float(params.get("eta", 0.25))
            kappa = float(params.get("kappa", 1.05))
            z_ol, z_fb = SplitAdjointGate.apply(
                z, U_r, state_holder, eta, kappa, wm.simnorm_dim, True, None, t
            )
        elif arm == "DIAG_DetachFalse_Split":
            # Exact unmodified detach=False via SplitAdjointGate(U_r=None, use_gate=False) to measure raw eta_perp
            z_ol, z_fb = SplitAdjointGate.apply(
                z, None, state_holder, 0.25, 1.05, wm.simnorm_dim, False, None, t
            )
        else:
            raise ValueError(f"Unknown arm: {arm}")

        z_fb_in = wm._cat_task(z_fb, task_id)
        a = actor(z_fb_in)

        if arm == "Veto1g_TrustRepeats":
            c_act = float(params.get("c_act", 10.0))
            def _make_twr_hook(ca: float):
                def _hook(g: torch.Tensor) -> torch.Tensor:
                    norms = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
                    med = torch.median(norms)
                    cap = ca * med
                    scale = torch.clamp(cap / norms.clamp_min(1e-12), max=1.0)
                    return g * scale
                return _hook
            a.register_hook(_make_twr_hook(c_act))

        z_next, rew = wm.step(z_ol, a, task_id)
        total_return = total_return + disc * rew
        disc *= gamma

        if arm == "Veto1h_ExpDecay":
            alpha_d = float(params.get("alpha_d", 0.85))
            z = alpha_d * z_next + (1.0 - alpha_d) * z_next.detach()
        else:
            z = z_next

    # Terminal state-value critic V_omega(z_H)
    if arm in ("MG_CLA", "Veto1f_fb_GateNoUr", "Veto1f_UrOnly", "DIAG_DetachFalse_Split"):
        register_terminal_norm_hook(z, state_holder, simnorm_dim=wm.simnorm_dim)
    if record_diag:
        def _zH_hook(g: torch.Tensor) -> torch.Tensor:
            g_c = simnorm_center(g.detach(), wm.simnorm_dim)
            zH_grad_box["lam_H_norm_mean"] = float(torch.linalg.vector_norm(g_c, dim=-1).mean().item())
            return g
        z.register_hook(_zH_hook)

    v_H = wm.value_from_frozen_pi(z, frozen_pi, task_id)
    total_return = total_return + disc * v_H
    loss = -total_return.mean()

    state_holder["z0_grad_box"] = z0_grad_box
    state_holder["zH_grad_box"] = zH_grad_box
    state_holder["mean_imagined_return"] = float(total_return.detach().mean().item())
    return loss, state_holder
