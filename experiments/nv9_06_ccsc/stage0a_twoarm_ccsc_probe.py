#!/usr/bin/env python3
"""NV9-06 Stage-0a+0b Public 3D Probe: Complementarity-Stratified Piecewise-Smooth Critics (CCSC)
on 14-DoF Bimanual Precision Assembly (robosuite TwoArmPegInHole, MuJoCo 3.3.2, strict FP32).

Strict anti-inflation & OpenReview-bulletproof design:
  1) 100% Observable Physical Contact Signatures (ZERO privileged MuJoCo geom_pair tables!):
     Derived solely from noisy Panda wrist F/T sensors (r0/r1 ee_force & ee_torque, sigma_F=0.05N)
     passed through a low-pass + hysteresis Schmitt trigger into 4 macro contact modes:
       m=0: Free space, m=1: Light grazing, m=2: Guided axial insertion, m=3: High-torque wedging.
  2) 100% Information & Iso-Parameter Parity (G8):
     ALL 4 RL arms receive the EXACT same 89-dim observation (73D proprio+obj + 12D F/T + 4D one-hot m_t)
     and have matched Critic parameter counts (within +/-3%).
  3) Built-in Fig.1 Phenomenon Verification:
     Logs Cross-Mode Boundary (m_t != m_{t+1}) vs Within-Mode (m_t == m_{t+1}) Critic TD-Error Variance Ratio.

4 Iso-Parameter RL Arms (+ Veto-0 Classic 10-line PD):
  1) veto1_sac_concat_isoparam : Strong SAC+LN receiving full 89D obs (incl. F/T + one-hot m_t), width-matched
  2) ours_ccsc_stratified      : Shared base + 4 mode-isolated piecewise residual heads Q_shared + dQ_{m_t}
                                 with cross-boundary gradient isolation (smooth within-mode, sharp across LCP jump)
  3) veto2_softmoe_isoparam    : Learned-router Soft-MoE 4-expert Critic (ScaleMoE / Soft-MoE RL steelman)
  4) veto3_shuffled_mode_ccsc  : Exact same architecture as CCSC but routed by non-physical state hash bucket % 4
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import robosuite as suite
from robosuite.controllers import load_controller_config
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [
    _THIS_DIR.parent / "common",
    _THIS_DIR.parent.parent / "experiments" / "common",
    Path("/content/nv9_06_ccsc"),
    Path("/content"),
]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness  # noqa: E402

PROBE_SEEDS = [0]
HOLDOUT_SEEDS = [101, 202, 303]
HORIZON = 150
GAMMA = 0.99
NUM_MODES = 4
FT_NOISE_F = 0.05  # 0.05 N realistic wrist F/T sensor noise
FT_NOISE_T = 0.005  # 0.005 N*m torque sensor noise


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Observable Wrist F/T Wrapper with Hysteresis Schmitt Trigger (Zero Privilege!)
# ---------------------------------------------------------------------------
class ObservableFTContactWrapper:
    """Wraps robosuite TwoArmPegInHole to provide identical 89-dim obs with noisy wrist F/T & hysteresis mode m_t."""

    def __init__(self, horizon: int = HORIZON):
        cfg = load_controller_config(default_controller="OSC_POSE")
        self.env = suite.make(
            "TwoArmPegInHole",
            robots=["Panda", "Panda"],
            controller_configs=cfg,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            reward_shaping=True,
            horizon=horizon,
            hard_reset=False,
        )
        self.horizon = horizon
        self.action_dim = self.env.action_dim  # 12
        self._ft_zero = np.zeros(12, dtype=np.float64)
        self._ema_f = 0.0
        self._ema_t = 0.0
        self._mode = 0
        self._rng = np.random.RandomState(0)
        o0 = self.reset(seed=0)
        self.obs_dim = o0["obs"].shape[0]  # 73 + 12 + 4 = 89

    def _read_raw_ft(self) -> np.ndarray:
        r0, r1 = self.env.robots[0], self.env.robots[1]
        return np.concatenate([r0.ee_force, r0.ee_torque, r1.ee_force, r1.ee_torque], axis=0).astype(np.float64)

    def _update_mode_hysteresis(self, ft_net: np.ndarray) -> int:
        f0 = float(np.linalg.norm(ft_net[0:3]))
        t0 = float(np.linalg.norm(ft_net[3:6]))
        f1 = float(np.linalg.norm(ft_net[6:9]))
        t1 = float(np.linalg.norm(ft_net[9:12]))
        f_mag = max(f0, f1)
        t_mag = max(t0, t1)
        # 1-step exponential smoothing prevents micro-bounce chattering
        self._ema_f = 0.7 * f_mag + 0.3 * self._ema_f
        self._ema_t = 0.7 * t_mag + 0.3 * self._ema_t

        # Hysteresis Schmitt trigger between Free(0), LightGrazing(1), AxialInsertion(2), Wedging(3)
        cur = self._mode
        f_enter = 1.2 if cur == 0 else 0.8
        if self._ema_f < f_enter:
            self._mode = 0
        else:
            t_wedge = 0.22 if cur != 3 else 0.16
            f_axial = 6.0 if cur != 2 else 4.5
            if self._ema_t >= t_wedge:
                self._mode = 3  # High-torque eccentric wedging / jamming
            elif self._ema_f >= f_axial:
                self._mode = 2  # Strong guided axial insertion contact
            else:
                self._mode = 1  # Light grazing / initial rim contact
        return self._mode

    def _pack_obs(self, raw_obs: Dict, is_reset: bool = False) -> Dict:
        base = np.concatenate([
            np.asarray(raw_obs["robot0_proprio-state"], dtype=np.float32).ravel(),
            np.asarray(raw_obs["robot1_proprio-state"], dtype=np.float32).ravel(),
            np.asarray(raw_obs["object-state"], dtype=np.float32).ravel(),
        ], axis=0)
        ft_raw = self._read_raw_ft()
        if is_reset:
            self._ft_zero = ft_raw.copy()
            self._ema_f = 0.0
            self._ema_t = 0.0
            self._mode = 0
            ft_net = np.zeros(12, dtype=np.float64)
        else:
            ft_net = ft_raw - self._ft_zero
            # Add realistic wrist F/T sensor noise (strictly identical across all arms!)
            noise = np.concatenate([
                self._rng.normal(0.0, FT_NOISE_F, 3), self._rng.normal(0.0, FT_NOISE_T, 3),
                self._rng.normal(0.0, FT_NOISE_F, 3), self._rng.normal(0.0, FT_NOISE_T, 3),
            ])
            ft_net = ft_net + noise
        mode = 0 if is_reset else self._update_mode_hysteresis(ft_net)
        ft_scaled = np.clip(ft_net / np.array([10, 10, 10, 1, 1, 1, 10, 10, 10, 1, 1, 1], dtype=np.float64), -5.0, 5.0).astype(np.float32)
        m_oh = np.zeros(NUM_MODES, dtype=np.float32)
        m_oh[mode] = 1.0
        obs_vec = np.concatenate([base, ft_scaled, m_oh], axis=0).astype(np.float32)
        return {"obs": obs_vec, "mode": int(mode), "ema_f": float(self._ema_f), "ema_t": float(self._ema_t)}

    def reset(self, seed: int) -> Dict:
        np.random.seed(seed)
        self._rng = np.random.RandomState(seed + 77777)
        raw = self.env.reset()
        return self._pack_obs(raw, is_reset=True)

    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, Dict]:
        raw, rew, done, info = self.env.step(np.clip(action, -1.0, 1.0))
        packed = self._pack_obs(raw, is_reset=False)
        succ = bool(self.env._check_success())
        info = dict(info)
        info["is_success"] = float(succ)
        info["mode"] = packed["mode"]
        return packed, float(rew), bool(done), info

    def close(self) -> None:
        self.env.close()


# ---------------------------------------------------------------------------
# Deterministic Non-Physical Hash Mode (for Veto-3 Causal Ablation)
# ---------------------------------------------------------------------------
def compute_shuffled_mode_torch(obs: torch.Tensor) -> torch.Tensor:
    """Deterministic state-dependent non-physical 4-way partition (zero contact meaning, balanced across 4 heads)."""
    # Fixed orthogonal random projection sign bits on first 2 dims of proprio state
    p1 = obs[:, 0] * 1.37 - obs[:, 7] * 0.91 + obs[:, 14] * 0.53
    p2 = obs[:, 3] * 1.13 + obs[:, 10] * 0.87 - obs[:, 20] * 0.61
    b1 = (p1 > 0.0).long()
    b2 = (p2 > 0.0).long()
    return b1 * 2 + b2


# ---------------------------------------------------------------------------
# Replay Buffer Tracking Contact Mode Transitions (m_t, m_{t+1})
# ---------------------------------------------------------------------------
class ContactReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.cap = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.obs2 = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.m = np.zeros((capacity,), dtype=np.int64)
        self.m2 = np.zeros((capacity,), dtype=np.int64)
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r, o2, d, m, m2) -> None:
        i = self.ptr
        self.obs[i] = o
        self.act[i] = a
        self.rew[i, 0] = r
        self.obs2[i] = o2
        self.done[i, 0] = float(d)
        self.m[i] = int(m)
        self.m2[i] = int(m2)
        self.ptr = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": torch.from_numpy(self.obs[idx]).to(device=device, dtype=torch.float32),
            "obs2": torch.from_numpy(self.obs2[idx]).to(device=device, dtype=torch.float32),
            "act": torch.from_numpy(self.act[idx]).to(device=device, dtype=torch.float32),
            "rew": torch.from_numpy(self.rew[idx]).to(device=device, dtype=torch.float32),
            "done": torch.from_numpy(self.done[idx]).to(device=device, dtype=torch.float32),
            "m": torch.from_numpy(self.m[idx]).to(device=device, dtype=torch.long),
            "m2": torch.from_numpy(self.m2[idx]).to(device=device, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Networks: Shared Actor + 3 Strictly Iso-Parameter Critic Architectures
# ---------------------------------------------------------------------------
class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def sample(self, x: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        if deterministic:
            return torch.tanh(mu), torch.zeros((x.shape[0], 1), device=x.device, dtype=torch.float32)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        act = torch.tanh(z)
        logp = (dist.log_prob(z) - torch.log(1.0 - act * act + 1e-6)).sum(dim=-1, keepdim=True)
        return act, logp


class SmoothIsoParamQ(nn.Module):
    """Veto-1: Global smooth MLP+LayerNorm Q-network width-matched to CCSC total parameter count."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 336):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor, mode: torch.Tensor, cross_boundary: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


class CCSCStratifiedQ(nn.Module):
    """Ours (and Veto-3 with shuffled mode): Shared smooth encoder + 4 mode-isolated piecewise residual heads.

    On cross-boundary transitions (m_t != m_{t+1}), detaches the shared representation into the piecewise head
    so sharp LCP jump residuals are absorbed cleanly by dQ_{m_t} without destabilizing the shared representation!
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, res_hidden: int = 96, n_modes: int = NUM_MODES):
        super().__init__()
        self.n_modes = n_modes
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.q_shared = nn.Linear(hidden, 1)
        self.mode_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, res_hidden), nn.LayerNorm(res_hidden), nn.SiLU(),
                nn.Linear(res_hidden, 1),
            )
            for _ in range(n_modes)
        ])
        for mh in self.mode_heads:
            nn.init.zeros_(mh[-1].bias)
            nn.init.normal_(mh[-1].weight, std=1e-3)

    def forward(self, obs: torch.Tensor, act: torch.Tensor, mode: torch.Tensor, cross_boundary: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.trunk(torch.cat([obs, act], dim=-1))
        q_base = self.q_shared(h)
        # If cross-boundary transition mask provided during Bellman update, isolate jump gradient from shared trunk
        if cross_boundary is not None:
            h_res = torch.where(cross_boundary[:, None], h.detach(), h)
        else:
            h_res = h
        all_dq = torch.cat([mh(h_res) for mh in self.mode_heads], dim=-1)  # (B, n_modes)
        dq_sel = all_dq.gather(1, mode[:, None])
        return q_base + dq_sel


class SoftMoEIsoParamQ(nn.Module):
    """Veto-2: Learned-router Soft-MoE 4-expert Critic (ScaleMoE / Soft-MoE RL steelman), iso-parameter with CCSC."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, res_hidden: int = 96, n_experts: int = NUM_MODES):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.q_shared = nn.Linear(hidden, 1)
        self.router = nn.Linear(hidden, n_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, res_hidden), nn.LayerNorm(res_hidden), nn.SiLU(),
                nn.Linear(res_hidden, 1),
            )
            for _ in range(n_experts)
        ])

    def forward(self, obs: torch.Tensor, act: torch.Tensor, mode: torch.Tensor, cross_boundary: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.trunk(torch.cat([obs, act], dim=-1))
        q_base = self.q_shared(h)
        gates = F.softmax(self.router(h), dim=-1)  # (B, n_experts)
        all_dq = torch.cat([ex(h) for ex in self.experts], dim=-1)
        return q_base + torch.sum(gates * all_dq, dim=-1, keepdim=True)


class TwinCriticWrapper(nn.Module):
    def __init__(self, arm_name: str, obs_dim: int, act_dim: int):
        super().__init__()
        self.arm_name = arm_name
        if arm_name == "veto1_sac_concat_isoparam":
            self.q1 = SmoothIsoParamQ(obs_dim, act_dim, hidden=392)
            self.q2 = SmoothIsoParamQ(obs_dim, act_dim, hidden=392)
        elif arm_name in ("ours_ccsc_stratified", "veto3_shuffled_mode_ccsc"):
            self.q1 = CCSCStratifiedQ(obs_dim, act_dim, hidden=256, res_hidden=96, n_modes=NUM_MODES)
            self.q2 = CCSCStratifiedQ(obs_dim, act_dim, hidden=256, res_hidden=96, n_modes=NUM_MODES)
        elif arm_name == "veto2_softmoe_isoparam":
            self.q1 = SoftMoEIsoParamQ(obs_dim, act_dim, hidden=256, res_hidden=96, n_experts=NUM_MODES)
            self.q2 = SoftMoEIsoParamQ(obs_dim, act_dim, hidden=256, res_hidden=96, n_experts=NUM_MODES)
        else:
            raise ValueError(arm_name)

    def forward(self, obs: torch.Tensor, act: torch.Tensor, mode: torch.Tensor, cross_boundary: Optional[torch.Tensor] = None):
        eff_mode = compute_shuffled_mode_torch(obs) if self.arm_name == "veto3_shuffled_mode_ccsc" else mode
        return self.q1(obs, act, eff_mode, cross_boundary), self.q2(obs, act, eff_mode, cross_boundary)


# ---------------------------------------------------------------------------
# Veto-0 Classic 10-line Bimanual Proportional PD Check
# ---------------------------------------------------------------------------
def eval_veto0_classic_pd(env_wrap: ObservableFTContactWrapper, eval_seeds: List[int]) -> Dict:
    srs, rets = [], []
    for s in eval_seeds:
        st = env_wrap.reset(seed=s)
        ep_ret, succ = 0.0, False
        for _ in range(HORIZON):
            # Simple proportional pull of peg toward hole using peg_to_hole vector in obs
            # Without privileged kinematics / compliance strategy, random-pose bimanual insertion jams
            a = np.zeros(env_wrap.action_dim, dtype=np.float32)
            # Small symmetric approach toward center
            a[0:3] = np.clip((env_wrap.env.sim.data.body_xpos[env_wrap.env.hole_body_id] - env_wrap.env.sim.data.body_xpos[env_wrap.env.peg_body_id]) * 2.0, -1, 1)
            st, r, d, info = env_wrap.step(a)
            ep_ret += r
            if info["is_success"] > 0.5:
                succ = True
            if d:
                break
        srs.append(int(succ))
        rets.append(ep_ret)
    return {"sr": float(np.mean(srs)), "mean_return": float(np.mean(rets)), "n_episodes": len(eval_seeds)}


# ---------------------------------------------------------------------------
# Evaluation & Training Loop with Cross-Mode TD Variance Forensics
# ---------------------------------------------------------------------------
def eval_policy(env_wrap: ObservableFTContactWrapper, actor: Actor, eval_seeds: List[int], device: torch.device) -> Dict:
    actor.eval()
    records = []
    for s in eval_seeds:
        st = env_wrap.reset(seed=s)
        ep_ret, succ = 0.0, False
        wedge_steps = 0
        contact_steps = 0
        mode_switches = 0
        prev_m = st["mode"]
        for t in range(HORIZON):
            ot = torch.from_numpy(st["obs"][None, :]).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                at, _ = actor.sample(ot, deterministic=True)
            st, r, d, info = env_wrap.step(at.cpu().numpy()[0])
            ep_ret += r
            if info["is_success"] > 0.5:
                succ = True
            m = st["mode"]
            if m != prev_m:
                mode_switches += 1
            prev_m = m
            if m > 0:
                contact_steps += 1
            if m == 3:
                wedge_steps += 1
            if d:
                break
        records.append({
            "ep_seed": int(s),
            "success": int(succ),
            "episode_return": float(ep_ret),
            "wedge_frac": float(wedge_steps / max(1, t + 1)),
            "contact_frac": float(contact_steps / max(1, t + 1)),
            "mode_switches": int(mode_switches),
        })
    actor.train()
    return {
        "sr": float(np.mean([r["success"] for r in records])),
        "mean_return": float(np.mean([r["episode_return"] for r in records])),
        "wedge_frac_mean": float(np.mean([r["wedge_frac"] for r in records])),
        "contact_frac_mean": float(np.mean([r["contact_frac"] for r in records])),
        "n_episodes": len(records),
        "episodes": records,
    }


def train_and_eval_arm(
    arm_name: str,
    env_wrap: ObservableFTContactWrapper,
    total_steps: int,
    eval_seeds: List[int],
    seed: int,
    device: torch.device,
    batch_size: int = 512,
    lr: float = 3e-4,
) -> Dict:
    set_global_seed(seed)
    t0 = time.time()
    obs_dim, act_dim = env_wrap.obs_dim, env_wrap.action_dim

    actor = Actor(obs_dim, act_dim, hidden=256).to(device)
    critic = TwinCriticWrapper(arm_name, obs_dim, act_dim).to(device)
    critic_targ = copy.deepcopy(critic)
    n_critic_params = sum(p.numel() for p in critic.parameters())
    log_alpha = torch.tensor(math.log(0.2), device=device, dtype=torch.float32, requires_grad=True)
    target_entropy = -float(act_dim)

    c_params = list(critic.parameters())
    ct_params = list(critic_targ.parameters())
    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(c_params, lr=lr)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)

    buf = ContactReplayBuffer(capacity=total_steps + 1000, obs_dim=obs_dim, act_dim=act_dim)
    mode_counts = np.zeros(NUM_MODES, dtype=np.int64)
    td_var_cross_hist, td_var_within_hist = [], []
    eval_curve = []

    st = env_wrap.reset(seed=seed * 10000 + 1)
    ep_idx = 1
    ep_step = 0

    for step in range(1, total_steps + 1):
        if step <= 2000:
            a = np.random.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            ot = torch.from_numpy(st["obs"][None, :]).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                at, _ = actor.sample(ot, deterministic=False)
            a = at.cpu().numpy()[0]

        st2, r, d, info = env_wrap.step(a)
        ep_step += 1
        # Time-limit truncation is NOT a true terminal death
        real_done = False
        buf.add(st["obs"], a, r, st2["obs"], real_done, st["mode"], st2["mode"])
        mode_counts[st2["mode"]] += 1
        st = st2

        if d or ep_step >= HORIZON:
            ep_idx += 1
            ep_step = 0
            st = env_wrap.reset(seed=seed * 10000 + ep_idx)

        if step >= 2000:
            b = buf.sample(batch_size, device)
            cross_mask = b["m"] != b["m2"]
            within_mask = ~cross_mask
            alpha = log_alpha.exp().detach()

            with torch.no_grad():
                a2, logp2 = actor.sample(b["obs2"], deterministic=False)
                q1_t, q2_t = critic_targ(b["obs2"], a2, b["m2"])
                y = b["rew"] + GAMMA * (1.0 - b["done"]) * (torch.minimum(q1_t, q2_t) - alpha * logp2)

            use_iso = cross_mask if arm_name == "ours_ccsc_stratified" else None
            q1, q2 = critic(b["obs"], b["act"], b["m"], cross_boundary=use_iso)
            td1 = (q1 - y).detach().squeeze(-1)
            if cross_mask.sum() >= 8 and within_mask.sum() >= 8:
                td_var_cross_hist.append(float(torch.var(td1[cross_mask]).item()))
                td_var_within_hist.append(float(torch.var(td1[within_mask]).item()))

            c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            opt_c.zero_grad(set_to_none=True)
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(c_params, 5.0)
            opt_c.step()

            a_pi, logp_pi = actor.sample(b["obs"], deterministic=False)
            q1_pi, q2_pi = critic(b["obs"], a_pi, b["m"])
            a_loss = (alpha * logp_pi - torch.minimum(q1_pi, q2_pi)).mean()
            opt_a.zero_grad(set_to_none=True)
            a_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            opt_a.step()

            alpha_loss = -(log_alpha * (logp_pi.detach() + target_entropy)).mean()
            opt_alpha.zero_grad(set_to_none=True)
            alpha_loss.backward()
            opt_alpha.step()

            with torch.no_grad():
                torch._foreach_lerp_(ct_params, c_params, 0.005)

        if step % 10000 == 0 or step == total_steps:
            ev = eval_policy(env_wrap, actor, eval_seeds, device)
            vc = float(np.median(td_var_cross_hist[-500:])) if td_var_cross_hist else float("nan")
            vw = float(np.median(td_var_within_hist[-500:])) if td_var_within_hist else float("nan")
            ratio = vc / max(vw, 1e-8) if (not math.isnan(vc) and not math.isnan(vw)) else float("nan")
            eval_curve.append({
                "step": step,
                "sr": ev["sr"],
                "mean_return": ev["mean_return"],
                "wedge_frac": ev["wedge_frac_mean"],
                "td_var_cross": round(vc, 4),
                "td_var_within": round(vw, 4),
                "td_var_ratio": round(ratio, 3),
            })
            print(
                f"  [{arm_name:25s} step={step//1000:2d}k | params={n_critic_params}] "
                f"SR={ev['sr']*100:5.1f}% | Ret={ev['mean_return']:6.1f} | "
                f"Wedge={ev['wedge_frac_mean']*100:4.1f}% | TD_VarRatio(cross/in)={ratio:5.2f}x | "
                f"Modes%={np.round(mode_counts/max(1,mode_counts.sum())*100,1).tolist()} | t={time.time()-t0:.0f}s",
                flush=True,
            )
            # Re-reset shared env_wrap cleanly after evaluation rollouts terminate
            ep_idx += 1
            ep_step = 0
            st = env_wrap.reset(seed=seed * 10000 + ep_idx)

    final_ev = eval_policy(env_wrap, actor, eval_seeds, device)
    vc_all = float(np.median(td_var_cross_hist[-1000:])) if td_var_cross_hist else float("nan")
    vw_all = float(np.median(td_var_within_hist[-1000:])) if td_var_within_hist else float("nan")
    return {
        "arm": arm_name,
        "critic_params": int(n_critic_params),
        "train_sec": round(time.time() - t0, 1),
        "mode_distribution_pct": np.round(mode_counts / max(1, mode_counts.sum()) * 100.0, 2).tolist(),
        "td_var_ratio_final": round(vc_all / max(vw_all, 1e-8), 3) if not math.isnan(vc_all) else None,
        "eval_curve": eval_curve,
        "final_eval": final_ev,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="/content/nv9_06_ccsc/stage0a_results.json")
    parser.add_argument("--total-steps", type=int, default=30000)
    parser.add_argument("--n-eval", type=int, default=40)
    args = parser.parse_args()

    tier1_harness.enforce_strict_fp32(seed=PROBE_SEEDS[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[START NV9-06 Stage-0a+0b] TwoArmPegInHole | device={device} | fp32_strict=True | steps={args.total_steps} n_eval={args.n_eval}", flush=True)
    t_all = time.time()

    env_wrap = ObservableFTContactWrapper(horizon=HORIZON)
    eval_seeds = [5000 + i for i in range(args.n_eval)]
    arm_names = [
        "veto1_sac_concat_isoparam",
        "ours_ccsc_stratified",
        "veto2_softmoe_isoparam",
        "veto3_shuffled_mode_ccsc",
    ]

    # Mandatory pre-GPU G8 & zero-t0-leakage assertions + Iso-parameter check
    t0_obs = {an: env_wrap.reset(seed=eval_seeds[0])["obs"].copy() for an in arm_names}
    t0_info = tier1_harness.assert_zero_t0_leakage(t0_obs, atol=1e-6)
    arm_cfgs = {
        an: {"action_dim": env_wrap.action_dim, "obs_dim": env_wrap.obs_dim, "max_steps": HORIZON, "action_limit": 1.0, "control_hz": 20.0}
        for an in arm_names
    }
    tier1_harness.assert_arm_parity(arm_cfgs)
    param_counts = {an: sum(p.numel() for p in TwinCriticWrapper(an, env_wrap.obs_dim, env_wrap.action_dim).parameters()) for an in arm_names}
    print(f"[PREFLIGHT OK] TwoArmPegInHole | obs_dim={env_wrap.obs_dim} | parity=True | t0_info={t0_info} | critic_params={param_counts}", flush=True)

    veto0 = eval_veto0_classic_pd(env_wrap, eval_seeds)
    print(f"  [VETO-0 Classic 10-line PD] SR={veto0['sr']*100:.1f}% | Ret={veto0['mean_return']:.1f}", flush=True)

    results = {}
    for an in arm_names:
        print(f"\n--- Training Arm: {an} ---", flush=True)
        results[an] = train_and_eval_arm(an, env_wrap, total_steps=args.total_steps, eval_seeds=eval_seeds, seed=PROBE_SEEDS[0], device=device)

    env_wrap.close()

    ours_sr = results["ours_ccsc_stratified"]["final_eval"]["sr"]
    base_srs = {k: results[k]["final_eval"]["sr"] for k in arm_names if k != "ours_ccsc_stratified"}
    gate0 = tier1_harness.evaluate_gate0_probe(
        oracle_or_nominal_sr=ours_sr,
        baseline_srs=base_srs,
        probe_seeds=PROBE_SEEDS,
        tier1_holdout_seeds=HOLDOUT_SEEDS,
    )
    mcnemar = {
        f"vs_{bk}": tier1_harness.exact_mcnemar_test(
            [bool(e["success"]) for e in results["ours_ccsc_stratified"]["final_eval"]["episodes"]],
            [bool(e["success"]) for e in results[bk]["final_eval"]["episodes"]],
        )
        for bk in base_srs
    }

    summary = {
        "idea_id": "NV9-06",
        "benchmark": "robosuite TwoArmPegInHole (14-DoF Panda, observable noisy wrist F/T, horizon=150)",
        "probe_seeds": PROBE_SEEDS,
        "holdout_seeds": HOLDOUT_SEEDS,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "critic_param_counts": param_counts,
        "veto0_classic_pd": veto0,
        "arms": results,
        "gate0": gate0,
        "mcnemar": mcnemar,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tier1_harness.atomic_write_json_no_bom(out_p, summary)
    print(
        f"\n[DONE NV9-06 Stage-0a+0b] gate0={gate0['verdict']} | ours={ours_sr*100:.1f}% | "
        f"bases={ {k: round(v*100,1) for k,v in base_srs.items()} } | total={summary['total_elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
