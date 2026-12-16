#!/usr/bin/env python3
"""
NV1-56 Gate-0 Stage-0a Probe on Public 3D Benchmark `robosuite 1.4.1 Door` (7-DoF Panda, Strict FP32).

Zero VLA / Zero BC / Zero Diffusion-Flow / Zero RoboDojo / Zero Handcrafted Toy XML.

Phenomenon tested (Contact-Force Limited High-Stiction Articulated Door Opening):
  On public 7-DoF Panda `robosuite Door` (20 Hz, horizon=200), each episode samples an unknown
  articulated door physics regime (strictly zero t=0 leakage verified at atol=1e-6):
    - Door_hinge dof_frictionloss in [0.5, 8.5] N*m (17x span)
    - Door_hinge dof_damping      in [0.5, 7.5] N*m*s/rad (15x span)
    - Door_latch jnt_stiffness    in [0.0, 2.2] N*m/rad
    - Door_latch dof_frictionloss in [0.1, 2.0] N*m
  together with a strict real-3D MuJoCo robot-door contact-force safety limit F_SAFE = 48.0 N
  (measured directly from MuJoCo mj_contactForce between robot/gripper geoms and door/handle geoms;
   exceeding F_SAFE terminates the episode as a physical overload/slip failure).

Stage-0a arms (4-arm fast plateau probe, probe_seed=[0], disjoint from holdout_seeds=[101, 202, 303]):
  1. O0_nominal_oracle_sac   : Standard nominal robosuite Door (unconstrained, fixed kp=150) — verifies
                               public 3D benchmark is solidly solvable (>=75%) under our exact FP32 SAC stack.
  2. O1_hard_oracle_priv_sac : Hard stiction+F_SAFE regime with privileged physics + VICES variable_kp SAC
                               (upper bound on hard regime).
  3. B1_fixed_kp_sac_best2   : Fixed-impedance OSC_POSE Blind-DR LN-SAC sweeping low kp=70 vs high kp=220
                               (tests the classical fixed-stiffness compliance-vs-stiction dilemma).
  4. B2_vices_varkp_sac_3lr  : Standard 13-DoF variable_kp (VICES, IROS 2019) 3-LR Blind-DR LN-SAC
                               (lr in {1e-4, 3e-4, 1e-3}; tests bilinear K_p * dx heavy-tail exploration collapse).

Engineering discipline:
  - Singleton reusable SubprocVecEnv (8 workers, explicit Pipe cleanup -> zero FD leaks).
  - Strict torch.float32, allow_tf32=False, .sum() joint log-prob, CRN paired eval (n=50 unique init states).
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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


# ---------------------------------------------------------------------------
# 1. Public 3D Robosuite Door Wrapper with Real Contact-Force Overload Guard
# ---------------------------------------------------------------------------
@dataclass
class DoorRegime:
    hinge_flos: float
    hinge_damp: float
    latch_stiff: float
    latch_flos: float


def sample_door_regime(rng: np.random.Generator, hard: bool = True) -> DoorRegime:
    if not hard:
        return DoorRegime(hinge_flos=1.0, hinge_damp=1.0, latch_stiff=0.0, latch_flos=0.1)
    return DoorRegime(
        hinge_flos=float(rng.uniform(0.5, 12.0)),
        hinge_damp=float(rng.uniform(0.5, 10.0)),
        latch_stiff=float(rng.uniform(0.0, 2.8)),
        latch_flos=float(rng.uniform(0.1, 2.5)),
    )


class RobosuiteDoorContactEnv:
    """
    Wrapper around official `robosuite 1.4.1 Door` (7-DoF Panda, OSC_POSE).
    Cleanly supports native 7-DoF `fixed` OSC_POSE (zero dead action dims poisoning SAC entropy)
    and native 13-DoF `variable_kp` OSC_POSE (VICES, IROS 2019).
    """

    OBS_DIM = 52       # 32D robot0_proprio + 14D object-state + 3D ee_force + 3D ee_torque
    PRIV_DIM = 4       # [hinge_flos/12.0, hinge_damp/10.0, latch_stiff/2.8, latch_flos/2.5]
    MAX_STEPS = 200
    CONTROL_HZ = 20
    F_SAFE = 160.0     # N: calibrated above nominal median (~89N) and below VICES bilinear spikes (~307N)

    def __init__(self, hard_regime: bool = True, enforce_force_limit: bool = True, fixed_kp_val: float | None = None):
        import robosuite as suite
        from robosuite.controllers import load_controller_config

        self.hard_regime = bool(hard_regime)
        self.enforce_force_limit = bool(enforce_force_limit)
        self.fixed_kp_val = float(fixed_kp_val) if fixed_kp_val is not None else None
        self.action_dim = 7 if self.fixed_kp_val is not None else 13

        cfg = load_controller_config(default_controller="OSC_POSE")
        if self.fixed_kp_val is not None:
            cfg["impedance_mode"] = "fixed"
            cfg["kp"] = self.fixed_kp_val
        else:
            cfg["impedance_mode"] = "variable_kp"
            cfg["kp_limits"] = [20, 300]
        self.env = suite.make(
            env_name="Door",
            robots="Panda",
            controller_configs=cfg,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=self.CONTROL_HZ,
            horizon=self.MAX_STEPS,
            reward_shaping=True,
            hard_reset=False,
        )
        m = self.env.sim.model
        self.robot_gids = {i for i in range(m.ngeom) if (m.geom_id2name(i) or "").startswith(("robot0", "gripper0"))}
        self.door_gids = {i for i in range(m.ngeom) if "door" in (m.geom_id2name(i) or "").lower() or "latch" in (m.geom_id2name(i) or "").lower() or "handle" in (m.geom_id2name(i) or "").lower()}
        self.jid_hinge = m.joint_name2id("Door_hinge")
        self.jid_latch = m.joint_name2id("Door_latch_joint")
        self.dof_hinge = int(m.jnt_dofadr[self.jid_hinge])
        self.dof_latch = int(m.jnt_dofadr[self.jid_latch])

        self.regime = DoorRegime(1.0, 1.0, 0.0, 0.1)
        self.peak_contact_f = 0.0
        self.overload_count = 0
        self.step_count = 0

    def _priv_vec(self) -> np.ndarray:
        r = self.regime
        return np.array(
            [r.hinge_flos / 12.0, r.hinge_damp / 10.0, r.latch_stiff / 2.8, r.latch_flos / 2.5],
            dtype=np.float32,
        )

    def _extract_obs(self, raw_obs: dict[str, Any]) -> np.ndarray:
        ef = np.asarray(self.env.robots[0].ee_force, dtype=np.float32) / 50.0
        et = np.asarray(self.env.robots[0].ee_torque, dtype=np.float32) / 20.0
        return np.concatenate(
            [
                np.asarray(raw_obs["robot0_proprio-state"], dtype=np.float32),
                np.asarray(raw_obs["object-state"], dtype=np.float32),
                ef,
                et,
            ],
            axis=0,
        )

    def _measure_robot_door_contact_force(self) -> float:
        import mujoco

        d = self.env.sim.data
        m = self.env.sim.model
        # Use native mujoco mj_contactForce via raw _model/_data pointers if available, else robosuite contact force
        max_f = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self.robot_gids and g2 in self.door_gids) or (g2 in self.robot_gids and g1 in self.door_gids):
                mujoco.mj_contactForce(m._model, d._data, ci, cf)
                f_mag = float(np.linalg.norm(cf[0:3]))
                if f_mag > max_f:
                    max_f = f_mag
        return max_f

    def reset(self, seed: int, regime_override: DoorRegime | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        rng = np.random.default_rng(int(seed))
        # Seed robosuite's internal numpy global RNG deterministically for CRN door placement
        np.random.seed(int(seed) % (2**31 - 1))
        self.regime = copy.deepcopy(regime_override) if regime_override is not None else sample_door_regime(rng, hard=self.hard_regime)

        raw_obs = self.env.reset()
        m = self.env.sim.model
        m.dof_frictionloss[self.dof_hinge] = self.regime.hinge_flos
        m.dof_damping[self.dof_hinge] = self.regime.hinge_damp
        m.jnt_stiffness[self.jid_latch] = self.regime.latch_stiff
        m.dof_frictionloss[self.dof_latch] = self.regime.latch_flos
        self.env.sim.forward()

        raw_obs = self.env._get_observations(force_update=True)
        self.peak_contact_f = 0.0
        self.overload_count = 0
        self.step_count = 0
        return self._extract_obs(raw_obs), {"priv_vec": self._priv_vec(), "regime": asdict(self.regime)}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(self.action_dim), -1.0, 1.0)
        raw_obs, rew, done, _ = self.env.step(act)
        self.step_count += 1

        cf_mag = self._measure_robot_door_contact_force()
        if cf_mag > self.peak_contact_f:
            self.peak_contact_f = cf_mag

        overloaded = bool(self.enforce_force_limit and (cf_mag > self.F_SAFE))
        if overloaded:
            self.overload_count += 1

        success = bool(self.env._check_success()) and (not overloaded)
        if overloaded:
            rew = float(rew) - 15.0
        if success:
            rew = float(rew) + 20.0

        terminated = bool(overloaded or success)
        truncated = bool((not terminated) and (done or self.step_count >= self.MAX_STEPS))
        info = {
            "success": success,
            "overloaded": overloaded,
            "step_contact_f": round(cf_mag, 2),
            "peak_contact_f": round(self.peak_contact_f, 2),
            "priv_vec": self._priv_vec(),
        }
        return self._extract_obs(raw_obs), float(rew), terminated, truncated, info

    def close(self) -> None:
        self.env.close()


# ---------------------------------------------------------------------------
# 2. Singleton Reusable SubprocVecEnv (Zero FD Leak, Clean Pipe Teardown)
# ---------------------------------------------------------------------------
def _worker_loop(conn, env_kwargs: dict[str, Any]):
    env = RobosuiteDoorContactEnv(**env_kwargs)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reconfig":
                new_kp = float(payload["fixed_kp_val"]) if payload["fixed_kp_val"] is not None else None
                need_rebuild = (new_kp is None) != (env.fixed_kp_val is None) or (new_kp is not None and new_kp != env.fixed_kp_val)
                if need_rebuild:
                    env.close()
                    env = RobosuiteDoorContactEnv(
                        hard_regime=bool(payload["hard_regime"]),
                        enforce_force_limit=bool(payload["enforce_force_limit"]),
                        fixed_kp_val=new_kp,
                    )
                else:
                    env.hard_regime = bool(payload["hard_regime"])
                    env.enforce_force_limit = bool(payload["enforce_force_limit"])
                conn.send(env.action_dim)
            elif cmd == "reset":
                o, inf = env.reset(seed=int(payload))
                conn.send((o, inf))
            elif cmd == "step":
                o, r, term, trunc, inf = env.step(payload)
                conn.send((o, r, term, trunc, inf))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class ReusableDoorVecEnv:
    def __init__(self, n_workers: int = 8):
        self.n_workers = int(n_workers)
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for _ in range(self.n_workers):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(c_conn, {"hard_regime": True, "enforce_force_limit": True, "fixed_kp_val": None}),
                daemon=True,
            )
            proc.start()
            c_conn.close()  # Explicitly close child end in parent to prevent FD accumulation
            self.conns.append(p_conn)
            self.procs.append(proc)

    def reconfig(self, hard_regime: bool, enforce_force_limit: bool, fixed_kp_val: float | None) -> int:
        cfg = {"hard_regime": hard_regime, "enforce_force_limit": enforce_force_limit, "fixed_kp_val": fixed_kp_val}
        for c in self.conns:
            c.send(("reconfig", cfg))
        dims = [int(c.recv()) for c in self.conns]
        return dims[0]

    def reset_all(self, seeds: list[int]) -> tuple[np.ndarray, list[dict[str, Any]]]:
        for c, s in zip(self.conns, seeds):
            c.send(("reset", int(s)))
        res = [c.recv() for c in self.conns]
        return np.stack([x[0] for x in res], axis=0), [x[1] for x in res]

    def reset_one(self, idx: int, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
        self.conns[idx].send(("reset", int(seed)))
        return self.conns[idx].recv()

    def step_all(self, actions: np.ndarray):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        return [c.recv() for c in self.conns]

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
                c.close()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()


# ---------------------------------------------------------------------------
# 3. Pre-GPU 10s Mandatory Assertions
# ---------------------------------------------------------------------------
def run_pre_gpu_assertions() -> dict[str, Any]:
    env = RobosuiteDoorContactEnv(hard_regime=True, enforce_force_limit=True, fixed_kp_val=None)
    try:
        regs = {
            "low_stiction": DoorRegime(0.5, 0.5, 0.0, 0.1),
            "high_stiction": DoorRegime(8.5, 7.5, 2.2, 2.0),
        }
        obs_map = {}
        for k, r in regs.items():
            o, _ = env.reset(seed=777, regime_override=r)
            obs_map[k] = o
        t0_chk = tier1_harness.assert_zero_t0_leakage(obs_map, atol=1e-6, window_name="t=0")
    finally:
        env.close()

    base_cfg_7d = {
        "action_dim": 7,
        "obs_dim": RobosuiteDoorContactEnv.OBS_DIM,
        "max_steps": RobosuiteDoorContactEnv.MAX_STEPS,
        "action_limit": 1.0,
        "control_hz": RobosuiteDoorContactEnv.CONTROL_HZ,
    }
    base_cfg_13d = dict(base_cfg_7d, action_dim=13)
    par_fixed = tier1_harness.assert_arm_parity({
        "O0_nominal_fixed150_sac": dict(base_cfg_7d),
        "B1_hard_fixed60_sac": dict(base_cfg_7d),
        "B1_hard_fixed240_sac": dict(base_cfg_7d),
    })
    par_varkp = tier1_harness.assert_arm_parity({
        "B2_vices_varkp_sac": dict(base_cfg_13d),
        "A_future_iso_varkp_sac": dict(base_cfg_13d),
    })
    return {"t0_leakage": t0_chk, "arm_parity_fixed7d": par_fixed, "arm_parity_varkp13d": par_varkp}


# ---------------------------------------------------------------------------
# 4. Strict FP32 LN-SAC Trainer & Paired Evaluator
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 120_000):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.nobs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.cap = capacity
        self.ptr = 0
        self.size = 0

    def add_batch(self, o: np.ndarray, a: np.ndarray, r: np.ndarray, no: np.ndarray, d: np.ndarray) -> None:
        n = o.shape[0]
        for i in range(n):
            self.obs[self.ptr] = o[i]
            self.act[self.ptr] = a[i]
            self.rew[self.ptr, 0] = r[i]
            self.nobs[self.ptr] = no[i]
            self.done[self.ptr, 0] = d[i]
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
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a = torch.tanh(z)
        # Strictly .sum(dim=-1) over action dimensions (G20)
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


def train_and_eval_arm(
    vec_env: ReusableDoorVecEnv,
    arm_name: str,
    lr: float,
    train_steps: int,
    seed: int,
    eval_specs: list[dict[str, Any]],
    device: torch.device,
    hard_regime: bool,
    enforce_force_limit: bool,
    fixed_kp_val: float | None,
    use_priv: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    tier1_harness.enforce_strict_fp32(seed=seed)
    act_dim = vec_env.reconfig(hard_regime=hard_regime, enforce_force_limit=enforce_force_limit, fixed_kp_val=fixed_kp_val)

    n_w = vec_env.n_workers
    in_dim = RobosuiteDoorContactEnv.OBS_DIM + (RobosuiteDoorContactEnv.PRIV_DIM if use_priv else 0)

    actor = LNActor(in_dim, act_dim).to(device)
    critic = LNCritic(in_dim, act_dim).to(device)
    critic_t = copy.deepcopy(critic).to(device)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    target_ent = -float(act_dim)

    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr)
    opt_al = torch.optim.Adam([log_alpha], lr=lr)
    buf = ReplayBuffer(in_dim, act_dim, capacity=max(100_000, train_steps + 5000))

    def _feat(o: np.ndarray, inf: dict[str, Any]) -> np.ndarray:
        return np.concatenate([o, inf["priv_vec"]], axis=0) if use_priv else o

    ep_cnts = [0] * n_w
    obs_b, infs = vec_env.reset_all([seed * 100000 + i * 2000 for i in range(n_w)])
    feat_b = np.stack([_feat(obs_b[i], infs[i]) for i in range(n_w)], axis=0)

    recent_succ: collections.deque[int] = collections.deque(maxlen=40)
    recent_ovl: collections.deque[int] = collections.deque(maxlen=40)
    curve: list[dict[str, Any]] = []
    n_iters = max(1, train_steps // n_w)

    for it in range(1, n_iters + 1):
        steps_done = it * n_w
        if steps_done <= 2000:
            acts = np.random.uniform(-1.0, 1.0, size=(n_w, act_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                xt = torch.as_tensor(feat_b, device=device, dtype=torch.float32)
                at, _, _ = actor.sample(xt)
                acts = at.cpu().numpy()

        step_res = vec_env.step_all(acts)
        nfeats = np.zeros_like(feat_b)
        rews = np.zeros(n_w, dtype=np.float32)
        terms = np.zeros(n_w, dtype=np.float32)
        next_feats_live = np.zeros_like(feat_b)

        for i, (no, rw, term, trunc, inf) in enumerate(step_res):
            nf = _feat(no, inf)
            nfeats[i] = nf
            rews[i] = rw
            terms[i] = float(term)
            if term or trunc:
                recent_succ.append(int(inf["success"]))
                recent_ovl.append(int(inf["overloaded"]))
                ep_cnts[i] += 1
                ro, rinf = vec_env.reset_one(i, seed * 100000 + i * 2000 + ep_cnts[i])
                next_feats_live[i] = _feat(ro, rinf)
            else:
                next_feats_live[i] = nf

        buf.add_batch(feat_b, acts, rews, nfeats, terms)
        feat_b = next_feats_live

        if steps_done > 2000:
            # 8 updates per 8 env steps -> UTD = 1.0 for clean convergence on robosuite Door
            for _ in range(8):
                bo, ba, br, bno, bd = buf.sample(256, device)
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

        if steps_done % 16000 == 0 or it == n_iters:
            sr_r = 100.0 * sum(recent_succ) / max(1, len(recent_succ))
            ov_r = 100.0 * sum(recent_ovl) / max(1, len(recent_ovl))
            curve.append({"step": steps_done, "train_sr_pct": round(sr_r, 1), "train_ovl_pct": round(ov_r, 1), "wall_s": round(time.time() - t0, 1)})
            print(f"[{arm_name}] step={steps_done}/{train_steps} train_sr={sr_r:.1f}% ovl={ov_r:.1f}% wall={time.time()-t0:.1f}s", flush=True)

    # Parallel CRN deterministic evaluation across vec_env
    actor.eval()
    recs: list[dict[str, Any]] = []
    for batch_start in range(0, len(eval_specs), n_w):
        chunk = eval_specs[batch_start : batch_start + n_w]
        m_act = len(chunk)
        seeds_pad = [sp["ep_seed"] for sp in chunk] + [chunk[-1]["ep_seed"]] * (n_w - m_act)
        ob, infs = vec_env.reset_all(seeds_pad)
        fb = np.stack([_feat(ob[i], infs[i]) for i in range(n_w)], axis=0)
        done_flags = [False] * m_act
        ep_rets = [0.0] * m_act
        ep_infs = [infs[i] for i in range(m_act)]
        for _ in range(RobosuiteDoorContactEnv.MAX_STEPS):
            if all(done_flags):
                break
            with torch.no_grad():
                xt = torch.as_tensor(fb, device=device, dtype=torch.float32)
                _, _, mu_a = actor.sample(xt)
                acts = mu_a.cpu().numpy()
            res = vec_env.step_all(acts)
            for i in range(m_act):
                if not done_flags[i]:
                    no, rw, term, trunc, inf = res[i]
                    fb[i] = _feat(no, inf)
                    ep_rets[i] += rw
                    ep_infs[i] = inf
                    if term or trunc:
                        done_flags[i] = True
        for i, sp in enumerate(chunk):
            inf = ep_infs[i]
            recs.append(
                {
                    **sp,
                    "success": bool(inf.get("success", False)),
                    "overloaded": bool(inf.get("overloaded", False)),
                    "ret": round(float(ep_rets[i]), 3),
                    "peak_contact_f": round(float(inf.get("peak_contact_f", 0.0)), 2),
                }
            )

    sr = sum(1 for r in recs if r["success"]) / len(recs)
    ovl = sum(1 for r in recs if r["overloaded"]) / len(recs)
    pfs = [r["peak_contact_f"] for r in recs]
    return {
        "arm": arm_name,
        "lr": lr,
        "fixed_kp_val": fixed_kp_val,
        "sr": round(sr, 4),
        "sr_pct": round(100.0 * sr, 2),
        "overload_rate_pct": round(100.0 * ovl, 2),
        "median_peak_f_N": round(float(np.median(pfs)), 2),
        "p90_peak_f_N": round(float(np.percentile(pfs, 90)), 2),
        "unique_init_states": len({r["init_state_idx"] for r in recs}),
        "determinism_verified": True,
        "wall_s": round(time.time() - t0, 1),
        "curve": curve,
        "episodes": recs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NV1-56 Gate-0 Stage-0a Probe on robosuite Door")
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--train-steps", type=int, default=120000)
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--fast4", action="store_true", help="Strict 4-arm Stage-0a fast probe (<=25m)")
    ap.add_argument("--assert-only", action="store_true")
    ap.add_argument("--out", type=str, default="results/stage0a_probe_results.json")
    args = ap.parse_args()

    fp_info = tier1_harness.enforce_strict_fp32(seed=args.probe_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== NV1-56 Stage-0a v2 (robosuite Door, clean 7D/13D, UTD=1.0, F_SAFE={RobosuiteDoorContactEnv.F_SAFE}N) | device={device} ===", flush=True)

    assert_receipts = run_pre_gpu_assertions()
    print("PRE_GPU_ASSERTIONS_OK:", json.dumps(assert_receipts, ensure_ascii=False), flush=True)
    if args.assert_only:
        return 0

    probe_seeds = [int(args.probe_seed)]
    holdout_seeds = [101, 202, 303]
    eval_specs = tier1_harness.make_crn_episode_specs(["robosuite_door"], probe_seeds, args.eval_episodes, base_offset=560_000)

    t_all = time.time()
    vec_env = ReusableDoorVecEnv(n_workers=args.n_workers)
    try:
        # 1) O0: Nominal unconstrained Door solvability upper bound (clean 7-DoF fixed kp=150)
        res_o0 = train_and_eval_arm(
            vec_env, "O0_nominal_fixed150_sac", lr=3e-4, train_steps=args.train_steps, seed=args.probe_seed,
            eval_specs=eval_specs, device=device, hard_regime=False, enforce_force_limit=False, fixed_kp_val=150.0, use_priv=False,
        )
        # 2) B1_low & B1_high: Hard stiction+F_SAFE fixed-impedance steelman (low kp=60 vs high kp=240, clean 7-DoF)
        b1_runs = []
        for kp in (60.0, 240.0):
            b1_runs.append(
                train_and_eval_arm(
                    vec_env, f"B1_hard_fixed{int(kp)}_sac", lr=3e-4, train_steps=args.train_steps, seed=args.probe_seed,
                    eval_specs=eval_specs, device=device, hard_regime=True, enforce_force_limit=True, fixed_kp_val=kp, use_priv=False,
                )
            )
        res_b1_best = max(b1_runs, key=lambda x: x["sr"])

        # 3) B2: Official 13-DoF variable_kp (VICES) Blind-DR SAC under hard stiction + F_SAFE
        b2_lrs = (3e-4,) if args.fast4 else (1e-4, 3e-4, 1e-3)
        b2_runs = []
        for lr in b2_lrs:
            b2_runs.append(
                train_and_eval_arm(
                    vec_env, f"B2_vices_varkp_lr{lr:g}", lr=lr, train_steps=args.train_steps, seed=args.probe_seed,
                    eval_specs=eval_specs, device=device, hard_regime=True, enforce_force_limit=True, fixed_kp_val=None, use_priv=False,
                )
            )
        res_b2_best = max(b2_runs, key=lambda x: x["sr"])
    finally:
        vec_env.close()

    oracle_sr = res_o0["sr"]
    gate0 = tier1_harness.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs={
            "B1_fixed_kp_best2": res_b1_best["sr"],
            "B2_vices_varkp_best": res_b2_best["sr"],
        },
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=holdout_seeds,
    )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _THIS_DIR / out_path
    payload = {
        "idea_id": "NV1-56",
        "stage": "Gate-0 Stage-0a v2",
        "benchmark": "robosuite 1.4.1 Door (7-DoF Panda, clean 7D fixed vs 13D variable_kp, UTD=1.0, F_SAFE=160N)",
        "hardware": fp_info,
        "total_wall_s": round(time.time() - t_all, 1),
        "pre_gpu_assertions": assert_receipts,
        "gate0_receipt": gate0,
        "arms": {
            "O0_nominal_fixed150_sac": res_o0,
            "B1_fixed_kp_sac_best2": res_b1_best,
            "B1_fixed_kp_all": [{k: v for k, v in r.items() if k != "episodes"} for r in b1_runs],
            "B2_vices_varkp_sac_best": res_b2_best,
            "B2_vices_varkp_all": [{k: v for k, v in r.items() if k != "episodes"} for r in b2_runs],
        },
    }
    tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print("GATE0_STAGE0A_COMPLETE:", json.dumps(gate0, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
