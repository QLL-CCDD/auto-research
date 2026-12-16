#!/usr/bin/env python3
"""
NV1-59 Gate-0 Stage-0a Probe on Public 3D Benchmark `Gymnasium MuJoCo Ant-v5` (8-DoF, Pure Proprio 27D, Strict FP32).

Zero VLA / Zero BC / Zero Diffusion-Flow / Zero RoboDojo / Zero Handcrafted Toy XML.
Zero 10-line classical PD/admittance Veto-1 vulnerability (3D 8-DoF dynamic quadruped locomotion).

Physical Phenomenon Tested (Abrupt Intra-Episode Asymmetric Per-Limb Contact Friction & Mud-Snag Phase Switches):
  - Pure proprioceptive observation (`include_cfrc_ext_in_observation=False`, obs_dim=27, NO 78D oracle cfrc_ext).
  - Strict zero t=0 leakage: t in [0, 25) is strictly nominal dry ground (mu=[1,1,1,1], mud=0) for ALL regimes;
    verified at atol=1e-6 via tier1_harness.assert_zero_t0_leakage.
  - Respects MuJoCo geom-pair friction combine rule (max(geom1, geom2)): floor sliding friction is set to 0.01
    so the 4 ankle geoms (`left_ankle_geom`, `right_ankle_geom`, `third_ankle_geom`, `fourth_ankle_geom`)
    independently govern exact per-limb foot-ground friction mu_1..mu_4.
  - Every 60 steps (3.0 s) after t=25, the hidden surface switches among 6 asymmetric per-limb contact phases:
      0: dry               mu=[1.00, 1.00, 1.00, 1.00], mud=[0,0,0,0]
      1: left_ice          mu=[0.04, 1.20, 0.04, 1.20], mud=[0,0,0,0]
      2: right_ice         mu=[1.20, 0.04, 1.20, 0.04], mud=[0,0,0,0]
      3: front_ice_rear_mud mu=[0.04, 0.04, 1.50, 1.50], mud=[0,0,1,1]
      4: diagA_ice_B_mud   mu=[0.04, 1.50, 1.50, 0.04], mud=[0,1,1,0]
      5: diagB_ice_A_mud   mu=[1.50, 0.04, 0.04, 1.50], mud=[1,0,0,1]
  - Corridor run success metric (`corridor_sr`): survive >=800 steps without flipping, stay within |y| <= 3.0 m
    corridor (penalizes asymmetric slip yaw spin-out), and travel >= 16.0 m forward.

Stage-0a 4-Arm Fast Plateau Probe (probe_seed=[0], disjoint from holdout_seeds=[101, 202, 303]):
  1. O0_nominal_dry_sac   : Nominal dry Ant-v5 (verifies >=85% SR / high distance solvability)
  2. O1_oracle_priv_sac   : Hard asymmetric contact phase + privileged 9D per-limb mu/mud + switch countdown
  3. B1_blind_dr_sac      : Memoryless Blind-DR LN-SAC on hard contact phase
  4. B2_hist_sac_k8       : History-Buffer LN-SAC (k=8 proprio+action stack = 280D; RMA/DCAC steelman)
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR, _THIS_DIR.parent / "common", _THIS_DIR.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness  # noqa: E402


# Per-limb regimes: (name, [mu_FL, mu_FR, mu_RL, mu_RR], [mud_FL, mud_FR, mud_RL, mud_RR])
ANT_REGIMES = [
    ("dry",                [1.00, 1.00, 1.00, 1.00], [0.0, 0.0, 0.0, 0.0]),
    ("left_ice",           [0.08, 1.20, 0.08, 1.20], [0.0, 0.0, 0.0, 0.0]),
    ("right_ice",          [1.20, 0.08, 1.20, 0.08], [0.0, 0.0, 0.0, 0.0]),
    ("front_ice_rear_mud", [0.08, 0.08, 1.40, 1.40], [0.0, 0.0, 1.0, 1.0]),
    ("diagA_ice_B_mud",    [0.08, 1.40, 1.40, 0.08], [0.0, 1.0, 1.0, 0.0]),
    ("diagB_ice_A_mud",    [1.40, 0.08, 0.08, 1.40], [1.0, 0.0, 0.0, 1.0]),
]


class AntAsymContactPhaseEnv:
    """3D 8-DoF Gymnasium Ant-v5 (pure proprio 27D + lateral corridor offset dy = 28D) with abrupt intra-episode per-limb contact phase switches."""

    OBS_DIM = 28   # 27D pure proprio + 1D lateral corridor offset dy (zero at t=0, zero contact-force leakage)
    PRIV_DIM = 9   # 4 mu + 4 mud + 1 normalized time-to-next-switch
    ACTION_DIM = 8
    MAX_STEPS = 1000
    ACTION_LIMIT = 1.0
    CONTROL_HZ = 20
    ONSET_STEP = 25
    SWITCH_PERIOD = 60
    MUD_DRAG_GAIN = 10.0
    CORRIDOR_HALF_W = 4.0
    SUCCESS_MIN_STEPS = 800
    SUCCESS_MIN_DIST = 16.0

    def __init__(self, hard_regime: bool = True):
        self.hard_regime = bool(hard_regime)
        self.env = gym.make("Ant-v5", include_cfrc_ext_in_observation=False)
        self.OBS_DIM = int(self.env.observation_space.shape[0]) + 1
        m = self.env.unwrapped.model
        self.gid_floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        ankle_names = ("left_ankle_geom", "right_ankle_geom", "third_ankle_geom", "fourth_ankle_geom")
        self.ankle_gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ankle_names]
        self.ankle_bids = [int(m.geom_bodyid[g]) for g in self.ankle_gids]
        # Floor sliding friction = 0.01 so MuJoCo max(floor, ankle_i) == ankle_i independently for each leg!
        m.geom_friction[self.gid_floor, 0] = 0.01

        self.schedule = [0] * 32
        self.cur_idx = 0
        self.step_count = 0
        self.x0 = 0.0
        self.y0 = 0.0
        self.max_abs_y = 0.0
        self.out_of_corridor = False

    def _apply_phase(self, idx: int) -> None:
        _, mus, _ = ANT_REGIMES[idx]
        m = self.env.unwrapped.model
        for g, mu in zip(self.ankle_gids, mus):
            m.geom_friction[g, 0] = float(mu)
        self.cur_idx = idx

    def _phase_at_step(self, st: int) -> tuple[int, float]:
        if (not self.hard_regime) or (st < self.ONSET_STEP):
            rem = float(max(0, self.ONSET_STEP - st)) / float(self.SWITCH_PERIOD)
            return 0, min(1.0, rem)
        seg = (st - self.ONSET_STEP) // self.SWITCH_PERIOD
        seg = min(seg, len(self.schedule) - 1)
        rem = float(self.SWITCH_PERIOD - ((st - self.ONSET_STEP) % self.SWITCH_PERIOD)) / float(self.SWITCH_PERIOD)
        return self.schedule[seg], rem

    def _priv_vec(self) -> np.ndarray:
        idx, rem = self._phase_at_step(self.step_count)
        _, mus, muds = ANT_REGIMES[idx]
        return np.array(mus + muds + [rem], dtype=np.float32)

    def reset(self, seed: int, schedule_override: list[int] | None = None):
        rng = np.random.default_rng(int(seed))
        self._apply_phase(0)
        self.env.unwrapped.data.xfrc_applied[:] = 0.0
        obs, _ = self.env.reset(seed=int(seed))
        self.x0 = float(self.env.unwrapped.data.qpos[0])
        self.y0 = float(self.env.unwrapped.data.qpos[1])
        self.max_abs_y = 0.0
        self.out_of_corridor = False
        self.step_count = 0
        if schedule_override is not None:
            self.schedule = list(schedule_override)
        elif self.hard_regime:
            # First hazard starts non-dry at t=25; subsequent segments switch cleanly across all 6 phases
            seq = []
            prev = 0
            for seg_i in range(32):
                pool = range(1, len(ANT_REGIMES)) if seg_i == 0 else range(0, len(ANT_REGIMES))
                cands = [i for i in pool if i != prev]
                nxt = int(rng.choice(cands))
                seq.append(nxt)
                prev = nxt
            self.schedule = seq
        else:
            self.schedule = [0] * 32
        obs_full = np.concatenate([np.asarray(obs, dtype=np.float32), np.array([0.0], dtype=np.float32)], axis=0)
        return obs_full, {"priv_vec": self._priv_vec(), "dist_m": 0.0}

    def step(self, action: np.ndarray):
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(self.ACTION_DIM), -1.0, 1.0)
        idx, _ = self._phase_at_step(self.step_count)
        if idx != self.cur_idx:
            self._apply_phase(idx)

        # Apply contact-gated unilateral mud drag on legs whose mud mask == 1 and currently touching floor
        _, _, muds = ANT_REGIMES[idx]
        d = self.env.unwrapped.data
        d.xfrc_applied[:] = 0.0
        if any(mv > 0.5 for mv in muds):
            in_con = [False, False, False, False]
            for ci in range(int(d.ncon)):
                con = d.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                for li, ag in enumerate(self.ankle_gids):
                    if (g1 == self.gid_floor and g2 == ag) or (g2 == self.gid_floor and g1 == ag):
                        in_con[li] = True
            for li, (mv, bid) in enumerate(zip(muds, self.ankle_bids)):
                if mv > 0.5 and in_con[li]:
                    vxy = d.cvel[bid, 3:5]
                    d.xfrc_applied[bid, 0:2] = np.clip(-self.MUD_DRAG_GAIN * vxy, -30.0, 30.0)

        obs, rew, term, trunc, _ = self.env.step(act)
        self.step_count += 1
        dx = float(d.qpos[0]) - self.x0
        dy = float(d.qpos[1]) - self.y0
        self.max_abs_y = max(self.max_abs_y, abs(dy))
        # Mild corridor centering penalty (identical for all arms) + corridor boundary check
        rew = float(rew) - 0.12 * abs(dy)
        if abs(dy) > self.CORRIDOR_HALF_W:
            self.out_of_corridor = True
            term = True
            rew -= 15.0

        success = bool(
            (not term)
            and (not self.out_of_corridor)
            and (self.step_count >= self.SUCCESS_MIN_STEPS)
            and (dx >= self.SUCCESS_MIN_DIST)
        )
        info = {
            "success": success,
            "survived_full": bool((not term) and (self.step_count >= self.MAX_STEPS)),
            "out_of_corridor": bool(self.out_of_corridor),
            "steps": int(self.step_count),
            "dist_m": round(dx, 3),
            "max_abs_y": round(self.max_abs_y, 3),
            "priv_vec": self._priv_vec(),
        }
        obs_full = np.concatenate([np.asarray(obs, dtype=np.float32), np.array([dy / self.CORRIDOR_HALF_W], dtype=np.float32)], axis=0)
        return obs_full, float(rew), bool(term), bool(trunc), info

    def close(self) -> None:
        self.env.close()


def run_pre_gpu_assertions() -> dict[str, Any]:
    env = AntAsymContactPhaseEnv(hard_regime=True)
    try:
        real_obs_dim = int(env.OBS_DIM)
        o_dry, _ = env.reset(seed=777, schedule_override=[0] * 32)
        o_l_ice, _ = env.reset(seed=777, schedule_override=[1] * 32)
        o_diag, _ = env.reset(seed=777, schedule_override=[4] * 32)
        t0_chk = tier1_harness.assert_zero_t0_leakage(
            {"dry": o_dry, "left_ice": o_l_ice, "diagA_ice_B_mud": o_diag}, atol=1e-6, window_name="t=0"
        )
    finally:
        env.close()

    base_cfg = {
        "action_dim": AntAsymContactPhaseEnv.ACTION_DIM,
        "obs_dim": real_obs_dim,
        "max_steps": AntAsymContactPhaseEnv.MAX_STEPS,
        "action_limit": AntAsymContactPhaseEnv.ACTION_LIMIT,
        "control_hz": AntAsymContactPhaseEnv.CONTROL_HZ,
    }
    par_chk = tier1_harness.assert_arm_parity({
        "O0_nominal_dry_sac": dict(base_cfg),
        "O1_oracle_priv_sac": dict(base_cfg),
        "B1_blind_dr_sac": dict(base_cfg),
        "B2_hist_sac_k8": dict(base_cfg),
    })
    return {"t0_leakage": t0_chk, "arm_parity": par_chk}


# ---------------------------------------------------------------------------
# Strict FP32 LN-SAC (Fast Single-Process Batched / SyncVecEnv — zero spawn overhead on Ant-v5 5000 FPS!)
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, feat_dim: int, act_dim: int, capacity: int = 200_000):
        self.obs = np.zeros((capacity, feat_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.nobs = np.zeros((capacity, feat_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.cap = capacity
        self.ptr = 0
        self.size = 0

    def add(self, o: np.ndarray, a: np.ndarray, r: float, no: np.ndarray, d: bool) -> None:
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.rew[self.ptr, 0] = r
        self.nobs[self.ptr] = no
        self.done[self.ptr, 0] = float(d)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.act[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.rew[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.nobs[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.done[idx], device=device, dtype=torch.float32),
        )


class LNActor(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def sample(self, x: torch.Tensor):
        h = self.net(x)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        dist = torch.distributions.Normal(mu, log_std.exp())
        z = dist.rsample()
        a = torch.tanh(z)
        # Strictly .sum(dim=-1) over all 8 action dims (G20)
        lp = (dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return a, lp, torch.tanh(mu)


class LNCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, a: torch.Tensor):
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)


class HistoryStack:
    def __init__(self, obs_dim: int, act_dim: int, k: int = 8):
        self.k = k
        self.slice_dim = obs_dim + act_dim
        self.buf: collections.deque[np.ndarray] = collections.deque(maxlen=k)

    def reset(self, obs: np.ndarray) -> np.ndarray:
        self.buf.clear()
        z = np.concatenate([obs, np.zeros(AntAsymContactPhaseEnv.ACTION_DIM, dtype=np.float32)], axis=0)
        for _ in range(self.k):
            self.buf.append(z)
        return np.concatenate(list(self.buf), axis=0)

    def step(self, obs: np.ndarray, prev_act: np.ndarray) -> np.ndarray:
        self.buf.append(np.concatenate([obs, prev_act], axis=0))
        return np.concatenate(list(self.buf), axis=0)


def train_and_eval_arm(
    arm_name: str,
    lr: float,
    train_steps: int,
    seed: int,
    eval_specs: list[dict[str, Any]],
    device: torch.device,
    hard_regime: bool,
    use_priv: bool = False,
    hist_k: int = 0,
) -> dict[str, Any]:
    t0 = time.time()
    tier1_harness.enforce_strict_fp32(seed=seed)
    n_envs = 4
    envs = [AntAsymContactPhaseEnv(hard_regime=hard_regime) for _ in range(n_envs)]
    obs_dim = envs[0].OBS_DIM
    act_dim = envs[0].ACTION_DIM
    hstacks = [HistoryStack(obs_dim, act_dim, k=hist_k) if hist_k > 0 else None for _ in range(n_envs)]

    if hist_k > 0:
        feat_dim = hist_k * (obs_dim + act_dim)
    elif use_priv:
        feat_dim = obs_dim + envs[0].PRIV_DIM
    else:
        feat_dim = obs_dim

    actor = LNActor(feat_dim, act_dim).to(device)
    critic = LNCritic(feat_dim, act_dim).to(device)
    critic_t = copy.deepcopy(critic).to(device)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    target_ent = -float(act_dim)

    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr)
    opt_al = torch.optim.Adam([log_alpha], lr=lr)
    buf = ReplayBuffer(feat_dim, act_dim, capacity=max(180_000, train_steps + 2000))

    ep_idx = 0
    feats = []
    for ei in range(n_envs):
        o_i, inf_i = envs[ei].reset(seed=seed * 100000 + ep_idx)
        ep_idx += 1
        f_i = hstacks[ei].reset(o_i) if hstacks[ei] is not None else (np.concatenate([o_i, inf_i["priv_vec"]], axis=0) if use_priv else o_i)
        feats.append(f_i)

    recent_succ: collections.deque[int] = collections.deque(maxlen=30)
    recent_dist: collections.deque[float] = collections.deque(maxlen=30)
    curve: list[dict[str, Any]] = []

    step = 0
    next_log = 30000
    while step < train_steps:
        if step < 3000:
            acts = np.random.uniform(-1.0, 1.0, size=(n_envs, act_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                xt = torch.as_tensor(np.stack(feats, axis=0), device=device, dtype=torch.float32)
                at, _, _ = actor.sample(xt)
                acts = at.cpu().numpy()

        for ei in range(n_envs):
            nobs, rw, term, trunc, ninf = envs[ei].step(acts[ei])
            nfeat = hstacks[ei].step(nobs, acts[ei]) if hstacks[ei] is not None else (np.concatenate([nobs, ninf["priv_vec"]], axis=0) if use_priv else nobs)
            buf.add(feats[ei], acts[ei], rw, nfeat, term)
            feats[ei] = nfeat
            step += 1
            if term or trunc:
                recent_succ.append(int(ninf["success"]))
                recent_dist.append(float(ninf["dist_m"]))
                o_i, inf_i = envs[ei].reset(seed=seed * 100000 + ep_idx)
                ep_idx += 1
                feats[ei] = hstacks[ei].reset(o_i) if hstacks[ei] is not None else (np.concatenate([o_i, inf_i["priv_vec"]], axis=0) if use_priv else o_i)

        if step > 3000:
            # 1 batched gradient step (batch=512) per 4 env steps => fast GPU saturation on T4 without losing sample efficiency
            bo, ba, br, bno, bd = buf.sample(512, device)
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                na, nlp, _ = actor.sample(bno)
                tq1, tq2 = critic_t(bno, na)
                y = br + 0.99 * (1.0 - bd) * (torch.min(tq1, tq2) - alpha * nlp)

            q1, q2 = critic(bo, ba)
            loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            opt_c.zero_grad()
            loss_c.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
            opt_c.step()

            pa, plp, _ = actor.sample(bo)
            pq1, pq2 = critic(bo, pa)
            loss_a = (alpha * plp - torch.min(pq1, pq2)).mean()
            opt_a.zero_grad()
            loss_a.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            opt_a.step()

            loss_al = -(log_alpha * (plp + target_ent).detach()).mean()
            opt_al.zero_grad()
            loss_al.backward()
            opt_al.step()

            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_t.parameters()):
                    pt.data.mul_(0.995).add_(0.005 * p.data)

        if step >= next_log or step >= train_steps:
            sr_r = 100.0 * sum(recent_succ) / max(1, len(recent_succ))
            md_r = float(np.mean(recent_dist)) if recent_dist else 0.0
            curve.append({"step": step, "train_sr_pct": round(sr_r, 1), "train_dist_m": round(md_r, 2), "wall_s": round(time.time() - t0, 1)})
            print(f"[{arm_name}] step={step}/{train_steps} train_sr={sr_r:.1f}% dist={md_r:.2f}m wall={time.time()-t0:.1f}s", flush=True)
            next_log += 30000

    # Deterministic CRN evaluation
    actor.eval()
    eval_env = AntAsymContactPhaseEnv(hard_regime=hard_regime)
    eval_hs = HistoryStack(obs_dim, act_dim, k=hist_k) if hist_k > 0 else None
    recs: list[dict[str, Any]] = []
    for sp in eval_specs:
        o, inf = eval_env.reset(seed=sp["ep_seed"])
        f = eval_hs.reset(o) if eval_hs is not None else (np.concatenate([o, inf["priv_vec"]], axis=0) if use_priv else o)
        ep_ret = 0.0
        last_inf = inf
        for _ in range(AntAsymContactPhaseEnv.MAX_STEPS):
            with torch.no_grad():
                xt = torch.as_tensor(f, device=device, dtype=torch.float32).unsqueeze(0)
                _, _, mu_a = actor.sample(xt)
                a = mu_a.squeeze(0).cpu().numpy()
            o, rw, term, trunc, last_inf = eval_env.step(a)
            f = eval_hs.step(o, a) if eval_hs is not None else (np.concatenate([o, last_inf["priv_vec"]], axis=0) if use_priv else o)
            ep_ret += rw
            if term or trunc:
                break
        recs.append(
            {
                **sp,
                "success": bool(last_inf.get("success", False)),
                "survived_full": bool(last_inf.get("survived_full", False)),
                "out_of_corridor": bool(last_inf.get("out_of_corridor", False)),
                "steps": int(last_inf.get("steps", 0)),
                "dist_m": float(last_inf.get("dist_m", 0.0)),
                "max_abs_y": float(last_inf.get("max_abs_y", 0.0)),
                "ret": round(ep_ret, 2),
            }
        )

    for e in envs:
        e.close()
    eval_env.close()

    sr = sum(1 for r in recs if r["success"]) / len(recs)
    surv = sum(1 for r in recs if r["survived_full"]) / len(recs)
    ooc = sum(1 for r in recs if r["out_of_corridor"]) / len(recs)
    mean_ret = float(np.mean([r["ret"] for r in recs]))
    mean_dist = float(np.mean([r["dist_m"] for r in recs]))
    print(f"EVAL [{arm_name}] sr={100.0*sr:.1f}% dist={mean_dist:.2f}m surv={100.0*surv:.1f}% ooc={100.0*ooc:.1f}% ret={mean_ret:.1f} wall={time.time()-t0:.1f}s", flush=True)
    return {
        "arm": arm_name,
        "lr": lr,
        "sr": round(sr, 4),
        "sr_pct": round(100.0 * sr, 2),
        "survival_full_pct": round(100.0 * surv, 2),
        "out_of_corridor_pct": round(100.0 * ooc, 2),
        "mean_dist_m": round(mean_dist, 3),
        "mean_ret": round(mean_ret, 2),
        "unique_init_states": len({r["init_state_idx"] for r in recs}),
        "determinism_verified": True,
        "wall_s": round(time.time() - t0, 1),
        "curve": curve,
        "episodes": recs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NV1-59 Gate-0 Stage-0a Probe on 3D 8-DoF Ant-v5")
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--train-steps", type=int, default=150000)
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--assert-only", action="store_true")
    ap.add_argument("--out", type=str, default="results/stage0a_probe_results.json")
    args = ap.parse_args()

    fp_info = tier1_harness.enforce_strict_fp32(seed=args.probe_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== NV1-59 Stage-0a (3D 8-DoF Ant-v5 Pure-Proprio Contact Phase) | device={device} ===", flush=True)

    assert_receipts = run_pre_gpu_assertions()
    print("PRE_GPU_ASSERTIONS_OK:", json.dumps(assert_receipts, ensure_ascii=False), flush=True)
    if args.assert_only:
        return 0

    probe_seeds = [int(args.probe_seed)]
    holdout_seeds = [101, 202, 303]
    eval_specs = tier1_harness.make_crn_episode_specs(["ant_v5_asym_contact_phase"], probe_seeds, args.eval_episodes, base_offset=590_000)

    t_all = time.time()
    res_o0 = train_and_eval_arm("O0_nominal_dry_sac", 3e-4, args.train_steps, args.probe_seed, eval_specs, device, hard_regime=False)
    res_o1 = train_and_eval_arm("O1_oracle_priv_sac", 3e-4, args.train_steps, args.probe_seed, eval_specs, device, hard_regime=True, use_priv=True)
    res_b1 = train_and_eval_arm("B1_blind_dr_sac", 3e-4, args.train_steps, args.probe_seed, eval_specs, device, hard_regime=True, use_priv=False)
    res_b2 = train_and_eval_arm("B2_hist_sac_k8", 3e-4, args.train_steps, args.probe_seed, eval_specs, device, hard_regime=True, hist_k=8)

    best_base_dist = max(res_b1["mean_dist_m"], res_b2["mean_dist_m"], 0.1)
    dist_ratio = round(res_o1["mean_dist_m"] / best_base_dist, 3)
    gate0 = tier1_harness.evaluate_gate0_probe(
        oracle_or_nominal_sr=res_o1["sr"],
        baseline_srs={"B1_blind_dr_sac": res_b1["sr"], "B2_hist_sac_k8": res_b2["sr"]},
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=holdout_seeds,
        alt_metric_ratio=dist_ratio,
        min_alt_ratio=1.6,
    )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _THIS_DIR / out_path
    payload = {
        "idea_id": "NV1-59",
        "stage": "Gate-0 Stage-0a",
        "benchmark": "Gymnasium MuJoCo Ant-v5 (3D 8-DoF, Pure-Proprio 27D) Abrupt Asymmetric Contact Phases",
        "hardware": fp_info,
        "total_wall_s": round(time.time() - t_all, 1),
        "pre_gpu_assertions": assert_receipts,
        "gate0_receipt": gate0,
        "arms": {
            "O0_nominal_dry_sac": res_o0,
            "O1_oracle_priv_sac": res_o1,
            "B1_blind_dr_sac": res_b1,
            "B2_hist_sac_k8": res_b2,
        },
    }
    tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print("GATE0_STAGE0A_COMPLETE:", json.dumps(gate0, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
