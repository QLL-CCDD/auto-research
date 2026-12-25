#!/usr/bin/env python3
"""Stochastic Multi-Body Billiards: Exact Analytical & Pixel-Space Microscope for RolloutSMC.

Provides:
  1. Multi-body colliding 2D physics (N=3 colored balls in a walled [0, 1]^2 box) with
     exact discrete actions A=5, sticky-action stochasticity (p_sticky=0.25), bimodal
     contact deflection (+/- delta_theta with 50/50 probability), and Gaussian process noise.
  2. Exact closed-form log p_data(s_t | h_{t-1}, a_{t-1}), action-marginalized
     log p_data(s_t | h_{t-1}), and exact Bayes inverse dynamics log p_data(a_{t-1} | h_{t-1}, s_t).
  3. Imperfect World Model p_theta(s_t | h_{t-1}, a_{t-1}) with bounded chi^2 support
     exhibiting both scene-diverging / contact-miss drift and action-marginalized collapse,
     plus exact closed-form log p_theta densities for Theorem 1 & Theorem 2a/2b verification.
  4. Crisp 64x64 RGB pixel renderer and strictly external color-based ball centroid / recall detector.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class BilliardsConfig:
    n_balls: int = 3
    radius: float = 0.065
    dt: float = 1.0
    damping: float = 0.96
    impulse: float = 0.055
    p_sticky: float = 0.25
    contact_scatter_rad: float = 0.20
    sigma_pos: float = 0.0025
    sigma_vel: float = 0.0035
    img_size: int = 64
    n_actions: int = 5  # 0: noop, 1: +x, 2: -x, 3: +y, 4: -y
    # Imperfect WM parameters (bounded chi^2 support, realistic action-marginalization + sluggish contact drift)
    imperfect_p_action_ignore: float = 0.30
    imperfect_p_drift: float = 0.14
    imperfect_drift_sigma_pos: float = 0.035
    imperfect_drift_sigma_vel: float = 0.030
    imperfect_p_vanish_pixel: float = 0.0  # optional pixel artifact rate for pixel-space test


ACTION_VECS_NP = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
    ],
    dtype=np.float32,
)

# Distinct bright RGB colors for the 3 balls in [-1, 1] / [0, 1]
BALL_COLORS_RGB = np.array(
    [
        [0.95, 0.15, 0.15],  # Ball 0 (cue, action-controlled): Red
        [0.15, 0.90, 0.20],  # Ball 1: Green
        [0.15, 0.70, 0.95],  # Ball 2: Cyan
    ],
    dtype=np.float32,
)


def _deterministic_step_torch(
    state: torch.Tensor,
    eff_action: torch.Tensor,
    scatter_sign: float,
    cfg: BilliardsConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Advance batched states [..., N, 4] (x, y, vx, vy) one deterministic physics branch.

    Args:
        state: [..., N, 4] float32 tensor.
        eff_action: [...] int64 tensor in {0..4}.
        scatter_sign: +1.0, -1.0, or 0.0 for bimodal contact angular deflection.
        cfg: BilliardsConfig.

    Returns:
        next_state: [..., N, 4] float32 tensor.
        had_contact: [...] bool tensor indicating wall or ball-ball contact.
    """
    orig_shape = state.shape[:-2]
    N = state.shape[-2]
    s = state.reshape(-1, N, 4).clone()
    act = eff_action.reshape(-1)
    B = s.shape[0]
    device = s.device

    action_vecs = torch.tensor(ACTION_VECS_NP, dtype=torch.float32, device=device)
    imp = action_vecs[act] * cfg.impulse  # [B, 2]

    pos = s[:, :, :2]  # [B, N, 2]
    vel = s[:, :, 2:] * cfg.damping  # [B, N, 2]
    vel[:, 0, :] = vel[:, 0, :] + imp

    # Euler integrate
    pos = pos + vel * cfg.dt

    had_contact = torch.zeros(B, dtype=torch.bool, device=device)
    r = cfg.radius

    # Wall reflections
    for dim in (0, 1):
        low = pos[:, :, dim] < r
        high = pos[:, :, dim] > (1.0 - r)
        wall_hit = low | high
        had_contact = had_contact | wall_hit.any(dim=-1)
        pos[:, :, dim] = torch.where(low, 2.0 * r - pos[:, :, dim], pos[:, :, dim])
        pos[:, :, dim] = torch.where(high, 2.0 * (1.0 - r) - pos[:, :, dim], pos[:, :, dim])
        vel[:, :, dim] = torch.where(wall_hit, -vel[:, :, dim], vel[:, :, dim])

    # Pairwise elastic ball-ball collisions (N=3 -> 3 pairs)
    min_dist = 2.0 * r
    for i in range(N):
        for j in range(i + 1, N):
            diff = pos[:, j, :] - pos[:, i, :]  # [B, 2]
            dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)  # [B]
            coll = dist < min_dist
            if coll.any():
                had_contact = had_contact | coll
                normal = diff / dist.unsqueeze(-1).clamp(min=1e-6)  # [B, 2]
                # Separate overlap symmetrically
                overlap = (min_dist - dist).clamp(min=0.0) * 0.5
                pos[:, i, :] = torch.where(coll.unsqueeze(-1), pos[:, i, :] - normal * overlap.unsqueeze(-1), pos[:, i, :])
                pos[:, j, :] = torch.where(coll.unsqueeze(-1), pos[:, j, :] + normal * overlap.unsqueeze(-1), pos[:, j, :])

                rel_v = vel[:, i, :] - vel[:, j, :]
                vn = (rel_v * normal).sum(dim=-1)  # approaching if vn > 0
                approaching = coll & (vn > 0.0)
                if approaching.any():
                    dv = normal * vn.unsqueeze(-1)
                    vel[:, i, :] = torch.where(approaching.unsqueeze(-1), vel[:, i, :] - dv, vel[:, i, :])
                    vel[:, j, :] = torch.where(approaching.unsqueeze(-1), vel[:, j, :] + dv, vel[:, j, :])

                    # Apply bimodal angular deflection to both colliding balls
                    if scatter_sign != 0.0:
                        theta = scatter_sign * cfg.contact_scatter_rad
                        c, sn = math.cos(theta), math.sin(theta)
                        for idx in (i, j):
                            vx = vel[:, idx, 0]
                            vy = vel[:, idx, 1]
                            rvx = c * vx - sn * vy
                            rvy = sn * vx + c * vy
                            vel[:, idx, 0] = torch.where(approaching, rvx, vx)
                            vel[:, idx, 1] = torch.where(approaching, rvy, vy)

    # Also apply bimodal scatter to cue ball on wall contact so bimodal branches trigger cleanly
    if scatter_sign != 0.0:
        wall_only_cue = (pos[:, 0, 0] <= r + 1e-4) | (pos[:, 0, 0] >= 1.0 - r - 1e-4) | (pos[:, 0, 1] <= r + 1e-4) | (pos[:, 0, 1] >= 1.0 - r - 1e-4)
        if wall_only_cue.any():
            theta = scatter_sign * (0.5 * cfg.contact_scatter_rad)
            c, sn = math.cos(theta), math.sin(theta)
            vx, vy = vel[:, 0, 0], vel[:, 0, 1]
            vel[:, 0, 0] = torch.where(wall_only_cue, c * vx - sn * vy, vx)
            vel[:, 0, 1] = torch.where(wall_only_cue, sn * vx + c * vy, vy)

    pos = pos.clamp(r, 1.0 - r)
    vel = vel.clamp(-0.35, 0.35)
    out = torch.cat([pos, vel], dim=-1).reshape(*orig_shape, N, 4)
    return out, had_contact.reshape(*orig_shape)


def _gauss_log_prob(x: torch.Tensor, mean: torch.Tensor, sigma_pos: float, sigma_vel: float) -> torch.Tensor:
    """Diagonal Gaussian log-density over [..., N, 4] state tensor."""
    diff = x - mean
    d_pos = diff[..., :2] / sigma_pos
    d_vel = diff[..., 2:] / sigma_vel
    N = x.shape[-2]
    const = -0.5 * (2 * N * math.log(2.0 * math.pi * sigma_pos * sigma_pos) + 2 * N * math.log(2.0 * math.pi * sigma_vel * sigma_vel))
    quad = -0.5 * ((d_pos * d_pos).sum(dim=(-2, -1)) + (d_vel * d_vel).sum(dim=(-2, -1)))
    return const + quad


class StochasticBilliardsSystem:
    """Exact ground-truth p_data and controllable imperfect p_theta on Multi-Body Billiards."""

    def __init__(self, cfg: Optional[BilliardsConfig] = None, device: str = "cpu"):
        self.cfg = cfg or BilliardsConfig()
        self.device = torch.device(device)
        # Precompute pixel grid [1, 1, H, W] for fast GPU rendering
        coords = torch.linspace(0.5 / self.cfg.img_size, 1.0 - 0.5 / self.cfg.img_size, self.cfg.img_size, dtype=torch.float32, device=self.device)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.grid_x = xx[None, None, :, :]  # [1, 1, H, W]
        self.grid_y = yy[None, None, :, :]
        self.ball_colors = torch.tensor(BALL_COLORS_RGB, dtype=torch.float32, device=self.device)  # [N, 3]

    def sample_initial_states(self, batch_size: int, generator: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample non-overlapping initial states [B, N, 4] and initial prev_action [B]."""
        cfg = self.cfg
        N = cfg.n_balls
        r = cfg.radius
        states = torch.zeros(batch_size, N, 4, dtype=torch.float32)
        for b in range(batch_size):
            positions = []
            for i in range(N):
                for _ in range(200):
                    p = torch.empty(2, dtype=torch.float32).uniform_(r + 0.08, 1.0 - r - 0.08, generator=generator)
                    if all(torch.norm(p - q).item() >= 2.3 * r for q in positions):
                        positions.append(p)
                        break
                else:
                    # Fallback well-separated positions
                    angle = 2.0 * math.pi * i / N
                    positions.append(torch.tensor([0.5 + 0.22 * math.cos(angle), 0.5 + 0.22 * math.sin(angle)], dtype=torch.float32))
            for i in range(N):
                states[b, i, :2] = positions[i]
            # Initial velocities biased gently toward center to encourage collisions
            vel = torch.empty(N, 2, dtype=torch.float32).uniform_(-0.04, 0.04, generator=generator)
            states[b, :, 2:] = vel
        prev_act = torch.randint(0, cfg.n_actions, (batch_size,), generator=generator, dtype=torch.long)
        return states.to(self.device), prev_act.to(self.device)

    def sample_action_sequence(self, batch_size: int, horizon: int, generator: torch.Generator) -> torch.Tensor:
        """Sample piecewise-smooth + exploratory action sequences [B, H] (discrete 0..4)."""
        actions = torch.zeros(batch_size, horizon, dtype=torch.long)
        for b in range(batch_size):
            t = 0
            while t < horizon:
                a = int(torch.randint(0, self.cfg.n_actions, (1,), generator=generator).item())
                seg_len = int(torch.randint(2, 6, (1,), generator=generator).item())
                actions[b, t : min(horizon, t + seg_len)] = a
                t += seg_len
        return actions.to(self.device)

    def step_data(
        self,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        action: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample exact next state from p_data(s_t | s_{t-1}, a_{t-2}, a_{t-1}).

        Returns:
            next_state: [..., N, 4]
            had_contact: [...] bool
            branch_sign: [...] float32 (+1 or -1)
        """
        cfg = self.cfg
        lead_shape = state.shape[:-2]
        device = state.device
        u_sticky = torch.rand(lead_shape, device=device, generator=generator)
        eff_act = torch.where(u_sticky < cfg.p_sticky, prev_action, action)
        u_branch = torch.rand(lead_shape, device=device, generator=generator)
        is_pos = u_branch < 0.5

        mean_pos, contact_pos = _deterministic_step_torch(state, eff_act, +1.0, cfg)
        mean_neg, contact_neg = _deterministic_step_torch(state, eff_act, -1.0, cfg)

        mean = torch.where(is_pos[..., None, None], mean_pos, mean_neg)
        had_contact = torch.where(is_pos, contact_pos, contact_neg)
        branch_sign = torch.where(is_pos, torch.ones_like(u_branch), -torch.ones_like(u_branch))

        eps_pos = torch.randn(mean[..., :2].shape, device=device, generator=generator) * cfg.sigma_pos
        eps_vel = torch.randn(mean[..., 2:].shape, device=device, generator=generator) * cfg.sigma_vel
        next_state = mean + torch.cat([eps_pos, eps_vel], dim=-1)
        next_state[..., :2] = next_state[..., :2].clamp(cfg.radius, 1.0 - cfg.radius)
        return next_state, had_contact, branch_sign

    def log_prob_data(
        self,
        next_state: torch.Tensor,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Exact log p_data(s_t | s_{t-1}, prev_action, action)."""
        cfg = self.cfg
        terms = []
        weights = []
        for eff_act, w_act in ((action, 1.0 - cfg.p_sticky), (prev_action, cfg.p_sticky)):
            for sign, w_br in ((+1.0, 0.5), (-1.0, 0.5)):
                mean, _ = _deterministic_step_torch(state, eff_act, sign, cfg)
                lp = _gauss_log_prob(next_state, mean, cfg.sigma_pos, cfg.sigma_vel)
                terms.append(lp + math.log(w_act * w_br))
        stacked = torch.stack(terms, dim=0)  # [4, ...]
        return torch.logsumexp(stacked, dim=0)

    def log_prob_data_marginal(
        self,
        next_state: torch.Tensor,
        state: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        """Exact action-marginalized log p_data(s_t | s_{t-1}, prev_action) under uniform p(a)=1/A."""
        cfg = self.cfg
        A = cfg.n_actions
        lps = []
        for a_idx in range(A):
            a_t = torch.full_like(prev_action, a_idx)
            lps.append(self.log_prob_data(next_state, state, prev_action, a_t) - math.log(A))
        return torch.logsumexp(torch.stack(lps, dim=0), dim=0)

    def log_idm_data(
        self,
        next_state: torch.Tensor,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Bayes inverse dynamics log p_data(a_{t-1} | h_{t-1}, s_t)."""
        lp_cond = self.log_prob_data(next_state, state, prev_action, action)
        lp_marg = self.log_prob_data_marginal(next_state, state, prev_action)
        return lp_cond - lp_marg - math.log(self.cfg.n_actions)

    def step_imperfect_wm(
        self,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        action: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample next state from imperfect world model p_theta with bounded chi^2 support.

        Mixture components:
          - (1 - p_ign - p_drift): exact p_data(s_t | h, a)
          - p_ign: action-marginalized collapse p_data(s_t | h, a_rand)
          - p_drift: scene-diverging drift (wider Gaussian + damped cue/target motion)
        """
        cfg = self.cfg
        lead_shape = state.shape[:-2]
        device = state.device
        p_ign = cfg.imperfect_p_action_ignore
        p_drift = cfg.imperfect_p_drift

        u = torch.rand(lead_shape, device=device, generator=generator)
        # Mode 0: normal p_data
        s_norm, had_contact, _ = self.step_data(state, prev_action, action, generator=generator)
        # Mode 1: action-marginalized (uniform random action instead of conditioned action)
        rand_act = torch.randint(0, cfg.n_actions, lead_shape, device=device, generator=generator)
        s_ign, _, _ = self.step_data(state, prev_action, rand_act, generator=generator)
        # Mode 2: scene-diverging drift (broad Gaussian around damped inertial state)
        mean_inert = state.clone()
        mean_inert[..., :2] = (mean_inert[..., :2] + mean_inert[..., 2:] * 0.25).clamp(cfg.radius, 1.0 - cfg.radius)
        mean_inert[..., 2:] = mean_inert[..., 2:] * 0.30
        eps_p = torch.randn(mean_inert[..., :2].shape, device=device, generator=generator) * cfg.imperfect_drift_sigma_pos
        eps_v = torch.randn(mean_inert[..., 2:].shape, device=device, generator=generator) * cfg.imperfect_drift_sigma_vel
        s_drift = mean_inert + torch.cat([eps_p, eps_v], dim=-1)
        s_drift[..., :2] = s_drift[..., :2].clamp(cfg.radius, 1.0 - cfg.radius)

        is_ign = (u >= (1.0 - p_ign - p_drift)) & (u < (1.0 - p_drift))
        is_drift = u >= (1.0 - p_drift)
        out = torch.where(is_ign[..., None, None], s_ign, s_norm)
        out = torch.where(is_drift[..., None, None], s_drift, out)
        return out, had_contact

    def log_prob_imperfect_wm(
        self,
        next_state: torch.Tensor,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Exact log p_theta(s_t | s_{t-1}, prev_action, action) for the imperfect WM."""
        cfg = self.cfg
        p_ign = cfg.imperfect_p_action_ignore
        p_drift = cfg.imperfect_p_drift
        p_norm = 1.0 - p_ign - p_drift

        lp_norm = self.log_prob_data(next_state, state, prev_action, action) + math.log(p_norm)
        lp_ign = self.log_prob_data_marginal(next_state, state, prev_action) + math.log(p_ign)

        mean_inert = state.clone()
        mean_inert[..., :2] = (mean_inert[..., :2] + mean_inert[..., 2:] * 0.25).clamp(cfg.radius, 1.0 - cfg.radius)
        mean_inert[..., 2:] = mean_inert[..., 2:] * 0.30
        lp_drift = _gauss_log_prob(next_state, mean_inert, cfg.imperfect_drift_sigma_pos, cfg.imperfect_drift_sigma_vel) + math.log(p_drift)

        return torch.logsumexp(torch.stack([lp_norm, lp_ign, lp_drift], dim=0), dim=0)

    def log_prob_imperfect_marginal(
        self,
        next_state: torch.Tensor,
        state: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        """Exact action-marginalized log p_theta(s_t | s_{t-1}, prev_action)."""
        cfg = self.cfg
        A = cfg.n_actions
        lps = []
        for a_idx in range(A):
            a_t = torch.full_like(prev_action, a_idx)
            lps.append(self.log_prob_imperfect_wm(next_state, state, prev_action, a_t) - math.log(A))
        return torch.logsumexp(torch.stack(lps, dim=0), dim=0)

    def log_idm_imperfect(
        self,
        next_state: torch.Tensor,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Bayes inverse dynamics log p_theta(a_{t-1} | h_{t-1}, s_t)."""
        lp_cond = self.log_prob_imperfect_wm(next_state, state, prev_action, action)
        lp_marg = self.log_prob_imperfect_marginal(next_state, state, prev_action)
        return lp_cond - lp_marg - math.log(self.cfg.n_actions)

    def exact_potentials_fast(
        self,
        next_state: torch.Tensor,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        action: torch.Tensor,
        wm_mode: str = "imperfect",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (l_real, log_idm_data, log_idm_theta, log_p_theta) in ONE pass (12x faster).

        Avoids redundant A x A recomputation of log_prob_data_marginal.
        """
        cfg = self.cfg
        A = cfg.n_actions
        log_A = math.log(A)
        # Compute log p_data(s_t | h, a') for all A actions once: [A, ...]
        lp_data_all = torch.stack(
            [self.log_prob_data(next_state, state, prev_action, torch.full_like(prev_action, a_idx)) for a_idx in range(A)],
            dim=0,
        )
        # Gather conditioned action log p_data(s_t | h, a)
        act_idx = action.unsqueeze(0)  # [1, ...]
        lp_data_cond = lp_data_all.gather(0, act_idx).squeeze(0)
        lp_data_marg = torch.logsumexp(lp_data_all - log_A, dim=0)
        log_idm_data = lp_data_cond - lp_data_marg - log_A

        if wm_mode == "oracle":
            zeros = torch.zeros_like(lp_data_cond)
            return zeros, log_idm_data, log_idm_data, lp_data_cond

        p_ign = cfg.imperfect_p_action_ignore
        p_drift = cfg.imperfect_p_drift
        p_norm = 1.0 - p_ign - p_drift

        mean_inert = state.clone()
        mean_inert[..., :2] = (mean_inert[..., :2] + mean_inert[..., 2:] * 0.25).clamp(cfg.radius, 1.0 - cfg.radius)
        mean_inert[..., 2:] = mean_inert[..., 2:] * 0.30
        lp_drift = _gauss_log_prob(next_state, mean_inert, cfg.imperfect_drift_sigma_pos, cfg.imperfect_drift_sigma_vel) + math.log(p_drift)

        # For any action a': p_theta(s_t|h,a') = p_norm*p_data(s_t|h,a') + p_ign*p_data_marg(s_t|h) + p_drift*p_drift(s_t|h)
        # Notice marginal over a' is simply: (p_norm + p_ign)*p_data_marg + p_drift*p_drift!
        lp_theta_cond = torch.logsumexp(
            torch.stack([lp_data_cond + math.log(p_norm), lp_data_marg + math.log(p_ign), lp_drift], dim=0),
            dim=0,
        )
        lp_theta_marg = torch.logsumexp(
            torch.stack([lp_data_marg + math.log(p_norm + p_ign), lp_drift], dim=0),
            dim=0,
        )
        l_real = lp_data_marg - lp_theta_marg
        log_idm_theta = lp_theta_cond - lp_theta_marg - log_A
        return l_real, log_idm_data, log_idm_theta, lp_theta_cond

    def render_pixels(self, state: torch.Tensor) -> torch.Tensor:
        """Render batched states [..., N, 4] to crisp RGB images [..., 3, 64, 64] in [0, 1]."""
        orig_shape = state.shape[:-2]
        N = state.shape[-2]
        H = self.cfg.img_size
        pos = state.reshape(-1, N, 4)[:, :, :2]  # [B, N, 2]
        B = pos.shape[0]
        # Dark slate table background with subtle border
        img = torch.full((B, 3, H, H), 0.08, dtype=torch.float32, device=pos.device)
        img[:, :, 0:2, :] = 0.25
        img[:, :, -2:, :] = 0.25
        img[:, :, :, 0:2] = 0.25
        img[:, :, :, -2:] = 0.25

        r = self.cfg.radius
        px = pos[:, :, 0:1, None]  # [B, N, 1, 1]
        py = pos[:, :, 1:2, None]  # [B, N, 1, 1]
        dist2 = (self.grid_x - px) ** 2 + (self.grid_y - py) ** 2  # [B, N, H, W]
        # Soft anti-aliased disc mask
        alpha = torch.sigmoid((r - torch.sqrt(dist2 + 1e-8)) * (H * 1.4))  # [B, N, H, W]

        for i in range(N):
            col = self.ball_colors[i].view(1, 3, 1, 1)
            a_i = alpha[:, i : i + 1, :, :]
            img = img * (1.0 - a_i) + col * a_i

        return img.clamp(0.0, 1.0).reshape(*orig_shape, 3, H, H)

    @staticmethod
    def detect_balls_from_pixels(imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Strictly external pixel-space ball detector: returns (centroids_px [..., 3, 2], visible [..., 3]).

        Uses pure RGB color channel dominance (no internal simulator state!).
        """
        orig_shape = imgs.shape[:-3]
        H, W = imgs.shape[-2], imgs.shape[-1]
        x = imgs.reshape(-1, 3, H, W)
        B = x.shape[0]
        device = x.device
        r_ch, g_ch, b_ch = x[:, 0], x[:, 1], x[:, 2]

        # Color masks matching BALL_COLORS_RGB
        m_red = (r_ch > 0.55) & (g_ch < 0.45) & (b_ch < 0.45)
        m_green = (g_ch > 0.55) & (r_ch < 0.45) & (b_ch < 0.45)
        m_cyan = (b_ch > 0.55) & (g_ch > 0.40) & (r_ch < 0.45)
        masks = [m_red, m_green, m_cyan]

        ys = torch.arange(H, dtype=torch.float32, device=device).view(1, H, 1)
        xs = torch.arange(W, dtype=torch.float32, device=device).view(1, 1, W)

        centroids = torch.zeros(B, 3, 2, dtype=torch.float32, device=device)
        visible = torch.zeros(B, 3, dtype=torch.bool, device=device)
        for i, m in enumerate(masks):
            mf = m.float()
            cnt = mf.sum(dim=(-2, -1))  # [B]
            vis = cnt >= 4.0
            visible[:, i] = vis
            cx = (mf * xs).sum(dim=(-2, -1)) / cnt.clamp(min=1.0)
            cy = (mf * ys).sum(dim=(-2, -1)) / cnt.clamp(min=1.0)
            centroids[:, i, 0] = torch.where(vis, cx, torch.full_like(cx, W * 0.5))
            centroids[:, i, 1] = torch.where(vis, cy, torch.full_like(cy, H * 0.5))

        return centroids.reshape(*orig_shape, 3, 2), visible.reshape(*orig_shape, 3)


def energy_distance_batch(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Compute unbiased multi-particle Energy Distance between pred [B, K, D] and gt [B, M, D].

    ED(P, Q) = 2 E||X - Y|| - E||X - X'|| - E||Y - Y'||  (>= 0, =0 iff P = Q).
    Uses U-statistic (excluding diagonal i == j) when K > 1, M > 1.
    """
    # pred: [B, K, D], gt: [B, M, D]
    B, K, D = pred.shape
    M = gt.shape[1]
    d_xy = torch.cdist(pred, gt, p=2.0).mean(dim=(-2, -1))  # [B]
    if K > 1:
        d_xx_mat = torch.cdist(pred, pred, p=2.0)
        d_xx = d_xx_mat.sum(dim=(-2, -1)) / (K * (K - 1))
    else:
        d_xx = torch.zeros(B, dtype=pred.dtype, device=pred.device)
    if M > 1:
        d_yy_mat = torch.cdist(gt, gt, p=2.0)
        d_yy = d_yy_mat.sum(dim=(-2, -1)) / (M * (M - 1))
    else:
        d_yy = torch.zeros(B, dtype=pred.dtype, device=pred.device)
    return (2.0 * d_xy - d_xx - d_yy).clamp(min=0.0)


def systematic_resample(log_weights: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Low-variance systematic resampling over particle dim=-1.

    Args:
        log_weights: [B, K] unnormalized log-weights.
    Returns:
        ancestors: [B, K] int64 indices in [0, K-1].
    """
    B, K = log_weights.shape
    probs = torch.softmax(log_weights, dim=-1)
    cdf = torch.cumsum(probs, dim=-1)
    cdf[:, -1] = 1.0  # numerical guard
    u0 = torch.rand(B, 1, device=log_weights.device, generator=generator) / K
    u = u0 + torch.arange(K, device=log_weights.device, dtype=torch.float32).unsqueeze(0) / K
    ancestors = torch.searchsorted(cdf, u, right=False).clamp(0, K - 1)
    return ancestors
