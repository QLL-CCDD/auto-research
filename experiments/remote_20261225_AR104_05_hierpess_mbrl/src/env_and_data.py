#!/usr/bin/env python3
"""
AR104-05 (HierPess-MBRL) — Heterogeneous MuJoCo Environments & Strong Offline Dataset Builder
(v2: Incorporates External Review Patches #2 & #4).

Sub-tracks supported (zero maps/mazes, strictly standard unmodified MuJoCo rewards):
  - discrete          : K=4 episode-persistent regimes; per-regime strong behavior policies
                        (eliminating short-trajectory length leakage on heavy regimes!)
  - confounded        : K=4 regimes split into Group A {0,1} vs Group B {2,3} with asymmetric
                        gait support (controllable `overlap`, default 0.15) for Theorem 2
  - medium_expert_hom : Homogeneous single physics (mass=friction=damping=gain=1.0) with TWO
                        distinct behavior policies (medium + expert, 50/50) — Patch #2 negative
                        control guardrail verifying CV-NLL does NOT falsely split same physics!
  - continuous        : Continuous physics manifold theta = (mass, gain) ~ U([0.5, 1.5]^2)

Test evaluation explicitly splits held-out regimes into TWO slices (Patch #4):
  - `in_hull`  (5 regimes strictly inside the convex hull of training parameters)
  - `out_hull` (5 regimes strictly extrapolating outside the training convex hull)
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
for cand in [
    SCRIPT_DIR.parent / "common",
    SCRIPT_DIR.parent.parent / "common",
    SCRIPT_DIR.parent.parent.parent / "experiments" / "common",
]:
    if (cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(cand))
        break
import tier1_harness as th


ENV_ID_MAP = {
    "halfcheetah": "HalfCheetah-v4",
    "hopper": "Hopper-v4",
    "walker2d": "Walker2d-v4",
    "ant": "Ant-v4",
}

MIN_BEHAVIOR_RETURN = {
    "halfcheetah": 2500.0,
    "hopper": 1500.0,
    "walker2d": 2000.0,
    "ant": 1500.0,
}

# K=4 Discrete Training Regimes (Group A: {0,1} light/fast; Group B: {2,3} heavy/slow)
DISCRETE_TRAIN_REGIMES: list[dict[str, Any]] = [
    {"name": "tr_0_light_fast",  "group": 0, "mass": 0.60, "friction": 0.65, "damping": 0.70, "gain": 1.32},
    {"name": "tr_1_midlight",    "group": 0, "mass": 0.82, "friction": 0.84, "damping": 0.86, "gain": 1.14},
    {"name": "tr_2_midheavy",    "group": 1, "mass": 1.20, "friction": 1.16, "damping": 1.15, "gain": 0.86},
    {"name": "tr_3_heavy_slow",  "group": 1, "mass": 1.48, "friction": 1.35, "damping": 1.32, "gain": 0.70},
]

# 10 Held-Out Disjoint Test Regimes explicitly partitioned into In-Hull (exact convex combinations)
# and Out-of-Hull (strict extrapolation outside training convex hull) per External Review Patch #4!
DISCRETE_TEST_REGIMES: list[dict[str, Any]] = [
    # --- In-Hull Interpolation (exact convex combinations of DISCRETE_TRAIN_REGIMES) ---
    {"name": "te_in_0_light_mid",   "hull": "in_hull",  "mass": 0.688, "friction": 0.726, "damping": 0.764, "gain": 1.248},
    {"name": "te_in_1_nominal_mid", "hull": "in_hull",  "mass": 1.010, "friction": 1.000, "damping": 1.005, "gain": 1.000},
    {"name": "te_in_2_heavy_mid",   "hull": "in_hull",  "mass": 1.368, "friction": 1.274, "damping": 1.252, "gain": 0.764},
    {"name": "te_in_3_cross_02",    "hull": "in_hull",  "mass": 0.900, "friction": 0.905, "damping": 0.925, "gain": 1.090},
    {"name": "te_in_4_cross_13",    "hull": "in_hull",  "mass": 1.150, "friction": 1.095, "damping": 1.090, "gain": 0.920},
    # --- Out-of-Hull Extrapolation (strictly outside training convex hull) ---
    {"name": "te_out_0_ultralight", "hull": "out_hull", "mass": 0.520, "friction": 0.520, "damping": 0.620, "gain": 1.400},
    {"name": "te_out_1_light_stik", "hull": "out_hull", "mass": 0.680, "friction": 1.420, "damping": 0.780, "gain": 1.240},
    {"name": "te_out_2_light_weak", "hull": "out_hull", "mass": 0.720, "friction": 0.650, "damping": 1.260, "gain": 0.720},
    {"name": "te_out_3_heavy_slip", "hull": "out_hull", "mass": 1.360, "friction": 0.550, "damping": 1.120, "gain": 0.780},
    {"name": "te_out_4_ultraheavy", "hull": "out_hull", "mass": 1.600, "friction": 1.420, "damping": 1.400, "gain": 0.640},
]


def sample_continuous_regimes(n: int, seed: int, prefix: str = "cont") -> list[dict[str, Any]]:
    rng = np.random.RandomState(seed)
    out = []
    for i in range(n):
        mass = float(rng.uniform(0.5, 1.5))
        gain = float(rng.uniform(0.5, 1.5))
        in_core = (0.65 <= mass <= 1.35) and (0.65 <= gain <= 1.35)
        out.append({
            "name": f"{prefix}_{i:03d}",
            "hull": "in_hull" if in_core else "out_hull",
            "mass": round(mass, 6),
            "friction": 1.0,
            "damping": 1.0,
            "gain": round(gain, 6),
        })
    return out


def fingerprint_regimes(regimes: list[dict[str, Any]]) -> str:
    payload = [
        [round(float(r["mass"]), 6), round(float(r["friction"]), 6),
         round(float(r["damping"]), 6), round(float(r["gain"]), 6)]
        for r in regimes
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def assert_disjoint_regimes(train_regs: list[dict[str, Any]], test_regs: list[dict[str, Any]]) -> dict[str, Any]:
    tr_arr = np.array([[r["mass"], r["friction"], r["damping"], r["gain"]] for r in train_regs], dtype=np.float64)
    te_arr = np.array([[r["mass"], r["friction"], r["damping"], r["gain"]] for r in test_regs], dtype=np.float64)
    dists = np.linalg.norm(te_arr[:, None, :] - tr_arr[None, :, :], axis=-1)
    min_dist = float(np.min(dists))
    if min_dist < 1e-5:
        raise AssertionError(f"Train/test physics parameter overlap detected: min_l2_dist={min_dist}")
    return {
        "n_train_regimes": len(train_regs),
        "n_test_regimes": len(test_regs),
        "min_l2_dist": round(min_dist, 6),
        "train_sha": fingerprint_regimes(train_regs),
        "test_sha": fingerprint_regimes(test_regs),
    }


class PerturbedMuJoCoEnv:
    def __init__(
        self,
        env_id: str,
        mass_scale: float = 1.0,
        friction_scale: float = 1.0,
        damping_scale: float = 1.0,
        gain_scale: float = 1.0,
    ):
        self.env = gym.make(env_id)
        self.env_id = env_id
        self.mass_scale = float(mass_scale)
        self.friction_scale = float(friction_scale)
        self.damping_scale = float(damping_scale)
        self.gain_scale = float(gain_scale)

        model = self.env.unwrapped.model
        self._orig_body_mass = model.body_mass.copy()
        self._orig_geom_friction = model.geom_friction.copy()
        self._orig_dof_damping = model.dof_damping.copy()
        self._orig_actuator_gear = model.actuator_gear.copy()
        model.body_mass[:] = self._orig_body_mass * self.mass_scale
        model.geom_friction[:] = self._orig_geom_friction * self.friction_scale
        model.dof_damping[:] = self._orig_dof_damping * self.damping_scale
        model.actuator_gear[:] = self._orig_actuator_gear * self.gain_scale

    @property
    def max_steps(self) -> int:
        return int(self.env.spec.max_episode_steps or 1000)

    def reset(self, seed: int | None = None):
        return self.env.reset(seed=seed)

    def step(self, action: np.ndarray):
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


def verify_zero_t0_leakage_for_regimes(env_id: str, regimes: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    obs_by_regime = {}
    for reg in regimes:
        e = PerturbedMuJoCoEnv(env_id, reg["mass"], reg["friction"], reg["damping"], reg["gain"])
        o0, _ = e.reset(seed=9999)
        obs_by_regime[reg["name"]] = o0
        e.close()
    return th.assert_zero_t0_leakage(obs_by_regime, atol=1e-6, window_name=tag)


class BehaviorActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        return self.mu(h), torch.clamp(self.log_std(h), -5.0, 2.0)

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        if deterministic:
            return torch.tanh(mu), torch.zeros(obs.shape[:-1], dtype=torch.float32, device=obs.device)
        std = torch.exp(log_std)
        pre_tanh = mu + std * torch.randn_like(mu)
        act = torch.tanh(pre_tanh)
        logp_gauss = -0.5 * (((pre_tanh - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det = 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        logp = (logp_gauss - log_det).sum(dim=-1)
        return act, logp


class BehaviorTwinQ(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


def train_strong_behavior_sac(
    task: str,
    regimes: list[dict[str, Any]],
    device: torch.device,
    seed: int = 17,
    total_steps: int = 90000,
    min_target_return: float | None = None,
    max_stop_return: float | None = None,
    gait_style: str = "neutral",
    ckpt_path: Path | None = None,
) -> BehaviorActor:
    """
    Train SAC behavior policy across `regimes`.
    Supports `max_stop_return` to cleanly produce a `medium` policy (~1300-1700 on Hopper)
    distinct from an `expert` policy (~2600-3200) for the `medium_expert_hom` negative control!
    """
    env_id = ENV_ID_MAP[task]
    tmp_env = gym.make(env_id)
    obs_dim = int(tmp_env.observation_space.shape[0])
    act_dim = int(tmp_env.action_space.shape[0])
    tmp_env.close()

    if ckpt_path is not None and ckpt_path.exists():
        actor = BehaviorActor(obs_dim, act_dim, hidden=256).to(device)
        actor.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        actor.eval()
        print(f"[BehaviorSAC] Loaded cached {ckpt_path}")
        return actor

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    envs = [
        PerturbedMuJoCoEnv(env_id, r["mass"], r["friction"], r["damping"], r["gain"])
        for r in regimes
    ]

    actor = BehaviorActor(obs_dim, act_dim, hidden=256).to(device)
    critic = BehaviorTwinQ(obs_dim, act_dim, hidden=256).to(device)
    target_critic = BehaviorTwinQ(obs_dim, act_dim, hidden=256).to(device)
    target_critic.load_state_dict(critic.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(critic.parameters(), lr=3e-4)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=3e-4)
    target_ent = -float(act_dim)

    cap = total_steps + 2000
    buf_s = np.zeros((cap, obs_dim), dtype=np.float32)
    buf_a = np.zeros((cap, act_dim), dtype=np.float32)
    buf_r = np.zeros((cap,), dtype=np.float32)
    buf_ns = np.zeros((cap, obs_dim), dtype=np.float32)
    buf_d = np.zeros((cap,), dtype=np.float32)
    ptr = 0

    def apply_gait_shaping(r_env: float, a_np: np.ndarray) -> float:
        if gait_style == "neutral":
            return r_env
        if task == "halfcheetah":
            if gait_style == "gait_A":
                pref = float(a_np[0] - a_np[3] + 0.5 * (a_np[1] - a_np[4]))
                return r_env + 0.35 * pref
            else:
                # Gentle front-leg-dominant gait preference (max ~0.45/step << ~2.5/step run reward)
                # so heavy regimes still achieve strong >2000 true return while separating (s,a) support!
                pref = float(-(a_np[0] - a_np[3]) - 0.5 * (a_np[1] - a_np[4]))
                return r_env + 0.18 * pref
        if task in ("hopper", "walker2d"):
            sign = 1.0 if gait_style == "gait_A" else -1.0
            pref = float(a_np[0] - a_np[-1])
            return r_env + 0.35 * sign * pref
        return r_env

    cur_reg_idx = int(rng.randint(0, len(envs)))
    o, _ = envs[cur_reg_idx].reset(seed=seed)
    ep_ret_true = 0.0
    ep_rets_true: list[float] = []
    t0 = time.time()

    for step in range(total_steps):
        if step < 3000:
            a = np.random.uniform(-1.0, 1.0, size=(act_dim,)).astype(np.float32)
        else:
            with torch.no_grad():
                at, _ = actor.sample(torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0))
                a = at.squeeze(0).cpu().numpy()
        no, r_raw, tm, tr, _ = envs[cur_reg_idx].step(a)
        r_train = apply_gait_shaping(float(r_raw), a)
        buf_s[ptr], buf_a[ptr], buf_r[ptr], buf_ns[ptr], buf_d[ptr] = o, a, r_train, no, float(tm)
        ptr += 1
        ep_ret_true += float(r_raw)

        if tm or tr:
            ep_rets_true.append(ep_ret_true)
            ep_ret_true = 0.0
            cur_reg_idx = int(rng.randint(0, len(envs)))
            o, _ = envs[cur_reg_idx].reset(seed=seed + step + 1)
            if len(ep_rets_true) >= 12:
                recent_m = float(np.mean(ep_rets_true[-12:]))
                if max_stop_return is not None and step >= 18000 and recent_m >= max_stop_return:
                    break
                if min_target_return is not None and step >= 35000 and recent_m >= min_target_return * 1.15:
                    break
        else:
            o = no

        if step >= 3000 and step % 2 == 0:
            idx = np.random.randint(0, ptr, size=256)
            s_b = torch.as_tensor(buf_s[idx], device=device)
            a_b = torch.as_tensor(buf_a[idx], device=device)
            r_b = torch.as_tensor(buf_r[idx], device=device)
            ns_b = torch.as_tensor(buf_ns[idx], device=device)
            d_b = torch.as_tensor(buf_d[idx], device=device)
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                na_b, nlogp = actor.sample(ns_b)
                tq1, tq2 = target_critic(ns_b, na_b)
                y = r_b + 0.99 * (1.0 - d_b) * (torch.minimum(tq1, tq2) - alpha * nlogp)
            q1, q2 = critic(s_b, a_b)
            opt_q.zero_grad(set_to_none=True)
            (F.mse_loss(q1, y) + F.mse_loss(q2, y)).backward()
            opt_q.step()

            pa, logp = actor.sample(s_b)
            pq1, pq2 = critic(s_b, pa)
            opt_a.zero_grad(set_to_none=True)
            (alpha * logp - torch.minimum(pq1, pq2)).mean().backward()
            opt_a.step()

            opt_alpha.zero_grad(set_to_none=True)
            (-(log_alpha * (logp.detach() + target_ent)).mean()).backward()
            opt_alpha.step()

            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target_critic.parameters()):
                    tp.mul_(0.995).add_(p, alpha=0.005)

    for e in envs:
        e.close()

    recent = float(np.mean(ep_rets_true[-12:])) if ep_rets_true else 0.0
    print(
        f"[BehaviorSAC] {task} ({gait_style}) steps={step+1} "
        f"recent12_true_ret={recent:.1f} wall={time.time()-t0:.1f}s"
    )
    actor.eval()
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(actor.state_dict(), ckpt_path)
    return actor


def collect_trajectories(
    task: str,
    regimes: list[dict[str, Any]],
    actors_by_key: dict[str, BehaviorActor],
    policy_selector,
    device: torch.device,
    n_episodes_per_regime: int,
    seed: int = 100,
    noise_schedule: tuple[float, ...] = (0.08, 0.20),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    env_id = ENV_ID_MAP[task]
    rng = np.random.RandomState(seed)

    obs_l, act_l, rew_l, nobs_l, term_l = [], [], [], [], []
    tid_l, init_obs_l, regime_l, group_l, beh_id_l, mass_l, gain_l = [], [], [], [], [], [], []
    ep_returns_all: list[float] = []
    ep_lens_by_reg: dict[str, list[int]] = {}
    per_regime_returns: dict[str, list[float]] = {}
    tid = 0

    for r_idx, reg in enumerate(regimes):
        e = PerturbedMuJoCoEnv(env_id, reg["mass"], reg["friction"], reg["damping"], reg["gain"])
        per_regime_returns[reg["name"]] = []
        ep_lens_by_reg[reg["name"]] = []
        for ep in range(n_episodes_per_regime):
            pol_key, beh_int = policy_selector(r_idx, reg, ep, rng)
            actor = actors_by_key[pol_key]
            noise_std = float(noise_schedule[ep % len(noise_schedule)])
            o, _ = e.reset(seed=seed * 10000 + r_idx * 500 + ep)
            init_obs_l.append(o.astype(np.float32))
            ep_ret, steps = 0.0, 0
            for _ in range(e.max_steps):
                with torch.no_grad():
                    at, _ = actor.sample(
                        torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0),
                        deterministic=True,
                    )
                    a = at.squeeze(0).cpu().numpy()
                a = np.clip(a + rng.randn(*a.shape) * noise_std, -1.0, 1.0).astype(np.float32)
                no, r, tm, tr, _ = e.step(a)
                obs_l.append(o.astype(np.float32))
                act_l.append(a)
                rew_l.append(np.float32(r))
                nobs_l.append(no.astype(np.float32))
                term_l.append(np.float32(tm))
                tid_l.append(tid)
                regime_l.append(r_idx)
                group_l.append(int(reg.get("group", 0)))
                beh_id_l.append(int(beh_int))
                mass_l.append(np.float32(reg["mass"]))
                gain_l.append(np.float32(reg["gain"]))
                ep_ret += float(r)
                steps += 1
                o = no
                if tm or tr:
                    break
            ep_returns_all.append(ep_ret)
            per_regime_returns[reg["name"]].append(ep_ret)
            ep_lens_by_reg[reg["name"]].append(steps)
            tid += 1
        e.close()

    data = {
        "obs": np.stack(obs_l, axis=0),
        "act": np.stack(act_l, axis=0),
        "rew": np.array(rew_l, dtype=np.float32),
        "next_obs": np.stack(nobs_l, axis=0),
        "term": np.array(term_l, dtype=np.float32),
        "traj_id": np.array(tid_l, dtype=np.int64),
        "init_obs": np.stack(init_obs_l, axis=0),
        "true_regime_posthoc_only": np.array(regime_l, dtype=np.int64),
        "true_group_posthoc_only": np.array(group_l, dtype=np.int64),
        "true_beh_posthoc_only": np.array(beh_id_l, dtype=np.int64),
        "true_mass_posthoc_only": np.array(mass_l, dtype=np.float32),
        "true_gain_posthoc_only": np.array(gain_l, dtype=np.float32),
    }
    stats = {
        "N_transitions": int(len(data["obs"])),
        "K_trajectories": int(tid),
        "mean_ep_return": round(float(np.mean(ep_returns_all)), 2),
        "std_ep_return": round(float(np.std(ep_returns_all)), 2),
        "min_ep_return": round(float(np.min(ep_returns_all)), 2),
        "p20_ep_return": round(float(np.percentile(ep_returns_all, 20)), 2),
        "per_regime_mean_return": {k: round(float(np.mean(v)), 2) for k, v in list(per_regime_returns.items())[:10]},
        "per_regime_mean_len": {k: round(float(np.mean(v)), 1) for k, v in list(ep_lens_by_reg.items())[:10]},
    }
    return data, stats


def build_or_load_dataset(
    task: str,
    subtrack: str,
    data_dir: Path,
    device: torch.device,
    overlap: float = 0.15,
    seed: int = 17,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    env_id = ENV_ID_MAP[task]
    tag = f"{task}_{subtrack}" + (f"_ov{int(round(overlap * 100)):02d}" if subtrack == "confounded" else "")
    npz_path = data_dir / f"{tag}.npz"
    meta_path = data_dir / f"{tag}_meta.json"
    ckpt_dir = data_dir / "behavior_ckpts"

    if subtrack in ("discrete", "confounded"):
        train_regs = DISCRETE_TRAIN_REGIMES
        test_regs = DISCRETE_TEST_REGIMES
    elif subtrack == "continuous":
        train_regs = sample_continuous_regimes(200, seed=7001, prefix="tr_cont")
        test_regs = sample_continuous_regimes(20, seed=9001, prefix="te_cont")
    elif subtrack in ("homogeneous", "medium_expert_hom"):
        train_regs = [{"name": "hom_nominal", "group": 0, "mass": 1.0, "friction": 1.0, "damping": 1.0, "gain": 1.0}]
        test_regs = [{"name": "te_nominal_ref", "hull": "in_hull", "mass": 1.0, "friction": 1.0, "damping": 1.0, "gain": 1.0}]
    else:
        raise ValueError(f"Unknown subtrack: {subtrack}")

    if npz_path.exists() and meta_path.exists():
        d = np.load(npz_path)
        data = {k: d[k] for k in d.files}
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[Dataset] Loaded {npz_path} N={len(data['obs'])} mean_ret={meta['stats']['mean_ep_return']}")
        return data, test_regs, meta

    check_regs = (train_regs[:8] + test_regs[:8]) if len(train_regs) > 8 else (train_regs + test_regs)
    t0_receipt = verify_zero_t0_leakage_for_regimes(env_id, check_regs, tag=f"{tag}_t0")
    disjoint_receipt = (
        assert_disjoint_regimes(train_regs, test_regs)
        if subtrack not in ("homogeneous", "medium_expert_hom")
        else {"homogeneous": True}
    )

    min_bar = MIN_BEHAVIOR_RETURN[task]
    sac_steps = 95000 if task in ("halfcheetah", "walker2d") else 100000

    if subtrack == "discrete":
        # Per-regime strong behavior policies (Patch #4: equal trajectory quality/length across light & heavy!)
        actors: dict[str, BehaviorActor] = {}
        for r_idx, reg in enumerate(train_regs):
            key = f"R{r_idx}"
            actors[key] = train_strong_behavior_sac(
                task, [reg], device,
                seed=seed + r_idx, total_steps=sac_steps, min_target_return=min_bar * 1.15,
                gait_style="neutral", ckpt_path=ckpt_dir / f"{task}_per_reg_{r_idx}.pt",
            )
        n_eps = 50 if task == "halfcheetah" else 70
        def sel_discrete(r_idx, reg, ep, rng):
            # Mix native strong policy (70%) + neighbor regime policy (30%) for rich unconfounded support
            if rng.rand() < 0.70:
                return (f"R{r_idx}", r_idx)
            alt = int(rng.randint(0, len(train_regs)))
            return (f"R{alt}", alt)
        data, stats = collect_trajectories(
            task, train_regs, actors, sel_discrete, device,
            n_episodes_per_regime=n_eps, seed=seed + 100,
        )

    elif subtrack == "confounded":
        beh_A = train_strong_behavior_sac(
            task, [r for r in train_regs if r["group"] == 0], device,
            seed=seed + 10, total_steps=sac_steps, min_target_return=min_bar * 1.10,
            gait_style="gait_A", ckpt_path=ckpt_dir / f"{task}_gaitA.pt",
        )
        beh_B = train_strong_behavior_sac(
            task, [r for r in train_regs if r["group"] == 1], device,
            seed=seed + 11, total_steps=sac_steps, min_target_return=min_bar * 1.10,
            gait_style="gait_B", ckpt_path=ckpt_dir / f"{task}_gaitB.pt",
        )
        actors = {"A": beh_A, "B": beh_B}
        n_eps = 50 if task == "halfcheetah" else 70
        def sel_confounded(r_idx, reg, ep, rng):
            native = "A" if reg["group"] == 0 else "B"
            other = "B" if reg["group"] == 0 else "A"
            if rng.rand() < overlap:
                return (other, 0 if other == "A" else 1)
            return (native, 0 if native == "A" else 1)
        data, stats = collect_trajectories(
            task, train_regs, actors, sel_confounded, device,
            n_episodes_per_regime=n_eps, seed=seed + 200,
            noise_schedule=(0.06, 0.14),
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        sa = np.concatenate([data["obs"], data["act"]], axis=-1)
        grp = data["true_group_posthoc_only"]
        sub_rng = np.random.RandomState(42)
        sub_idx = sub_rng.choice(len(sa), size=min(20000, len(sa)), replace=False)
        half = len(sub_idx) // 2
        clf = LogisticRegression(max_iter=300)
        clf.fit(sa[sub_idx[:half]], grp[sub_idx[:half]])
        probs = clf.predict_proba(sa[sub_idx[half:]])[:, 1]
        stats["group_sa_support_separability_auroc"] = round(float(roc_auc_score(grp[sub_idx[half:]], probs)), 4)

    elif subtrack == "medium_expert_hom":
        # Patch #2 Negative Control: Official D4RL hopper-medium-expert-v2 (same physics, two behavior policies!)
        d4rl_h5 = data_dir / "hopper_medium_expert-v2.hdf5"
        if task == "hopper" and d4rl_h5.exists():
            import h5py
            with h5py.File(d4rl_h5, "r") as f:
                obs_f = f["observations"][:].astype(np.float32)
                act_f = f["actions"][:].astype(np.float32)
                rew_f = f["rewards"][:].astype(np.float32)
                term_f = f["terminals"][:].astype(np.bool_)
                trunc_f = f["timeouts"][:].astype(np.bool_) if "timeouts" in f else np.zeros_like(term_f)
                next_obs_f = f["next_observations"][:].astype(np.float32) if "next_observations" in f else None
            # Segment into whole trajectories
            done_ep = term_f | trunc_f
            trajs = []
            start = 0
            for i in range(len(obs_f)):
                if done_ep[i] or i == len(obs_f) - 1:
                    end = i + 1 if next_obs_f is not None else i
                    if end > start + 5:
                        no_seg = next_obs_f[start:end] if next_obs_f is not None else obs_f[start + 1 : end + 1]
                        trajs.append({
                            "obs": obs_f[start:end],
                            "act": act_f[start:end],
                            "rew": rew_f[start:end],
                            "next_obs": no_seg,
                            "term": term_f[start:end].astype(np.float32),
                            "ret": float(rew_f[start:end].sum()),
                        })
                    start = i + 1
            # Balanced 50/50 sample of medium (<2500) and expert (>=2500) whole trajectories (~200k transitions)
            med_trajs = [t for t in trajs if t["ret"] < 2500.0]
            exp_trajs = [t for t in trajs if t["ret"] >= 2500.0]
            sub_rng = np.random.RandomState(seed + 400)
            sub_rng.shuffle(med_trajs)
            sub_rng.shuffle(exp_trajs)
            chosen, beh_flags = [], []
            for bucket, b_id, budget in [(med_trajs, 0, 100000), (exp_trajs, 1, 100000)]:
                cnt = 0
                for tr_item in bucket:
                    chosen.append(tr_item)
                    beh_flags.append(b_id)
                    cnt += len(tr_item["obs"])
                    if cnt >= budget:
                        break
            obs_l, act_l, rew_l, nobs_l, term_l, tid_l, init_l, beh_l = [], [], [], [], [], [], [], []
            med_rets, exp_rets = [], []
            for tid_i, (tr_item, b_id) in enumerate(zip(chosen, beh_flags)):
                L = len(tr_item["obs"])
                obs_l.append(tr_item["obs"])
                act_l.append(tr_item["act"])
                rew_l.append(tr_item["rew"])
                nobs_l.append(tr_item["next_obs"])
                term_l.append(tr_item["term"])
                tid_l.append(np.full(L, tid_i, dtype=np.int64))
                init_l.append(tr_item["obs"][0])
                beh_l.append(np.full(L, b_id, dtype=np.int64))
                (med_rets if b_id == 0 else exp_rets).append(tr_item["ret"])
            N_tot = sum(len(x) for x in obs_l)
            data = {
                "obs": np.concatenate(obs_l, axis=0),
                "act": np.concatenate(act_l, axis=0),
                "rew": np.concatenate(rew_l, axis=0),
                "next_obs": np.concatenate(nobs_l, axis=0),
                "term": np.concatenate(term_l, axis=0),
                "traj_id": np.concatenate(tid_l, axis=0),
                "init_obs": np.stack(init_l, axis=0),
                "true_regime_posthoc_only": np.zeros(N_tot, dtype=np.int64),
                "true_group_posthoc_only": np.zeros(N_tot, dtype=np.int64),
                "true_beh_posthoc_only": np.concatenate(beh_l, axis=0),
                "true_mass_posthoc_only": np.ones(N_tot, dtype=np.float32),
                "true_gain_posthoc_only": np.ones(N_tot, dtype=np.float32),
            }
            all_rets = med_rets + exp_rets
            stats = {
                "source": "official_D4RL_hopper_medium_expert_v2",
                "N_transitions": int(N_tot),
                "K_trajectories": int(len(chosen)),
                "mean_ep_return": round(float(np.mean(all_rets)), 2),
                "std_ep_return": round(float(np.std(all_rets)), 2),
                "medium_trajs": len(med_rets),
                "expert_trajs": len(exp_rets),
                "medium_policy_mean_return": round(float(np.mean(med_rets)), 2) if med_rets else None,
                "expert_policy_mean_return": round(float(np.mean(exp_rets)), 2) if exp_rets else None,
            }
        else:
            beh_med = train_strong_behavior_sac(
                task, train_regs, device,
                seed=seed + 30, total_steps=45000, max_stop_return=min_bar * 0.90,
                gait_style="gait_A", ckpt_path=ckpt_dir / f"{task}_hom_med.pt",
            )
            beh_exp = train_strong_behavior_sac(
                task, train_regs, device,
                seed=seed + 31, total_steps=110000, min_target_return=min_bar * 1.60,
                gait_style="neutral", ckpt_path=ckpt_dir / f"{task}_hom_exp.pt",
            )
            actors = {"MED": beh_med, "EXP": beh_exp}
            n_eps = 180
            def sel_me(r_idx, reg, ep, rng):
                return ("MED", 0) if (ep % 2 == 0) else ("EXP", 1)
            data, stats = collect_trajectories(
                task, train_regs, actors, sel_me, device,
                n_episodes_per_regime=n_eps, seed=seed + 400,
                noise_schedule=(0.06, 0.16),
            )

    elif subtrack == "continuous":
        beh_cont = train_strong_behavior_sac(
            task, train_regs[:32], device,
            seed=seed + 20, total_steps=sac_steps, min_target_return=min_bar * 1.10,
            gait_style="neutral", ckpt_path=ckpt_dir / f"{task}_cont_dr.pt",
        )
        actors = {"C": beh_cont}
        data, stats = collect_trajectories(
            task, train_regs, actors, lambda r_idx, reg, ep, rng: ("C", 0), device,
            n_episodes_per_regime=1, seed=seed + 300,
        )

    elif subtrack == "homogeneous":
        beh_hom = train_strong_behavior_sac(
            task, train_regs, device,
            seed=seed + 30, total_steps=sac_steps, min_target_return=min_bar * 1.05,
            gait_style="neutral", ckpt_path=ckpt_dir / f"{task}_hom_single.pt",
        )
        actors = {"H": beh_hom}
        data, stats = collect_trajectories(
            task, train_regs, actors, lambda r_idx, reg, ep, rng: ("H", 0), device,
            n_episodes_per_regime=180, seed=seed + 400,
            noise_schedule=(0.10, 0.22),
        )

    print(f"[Dataset] Built {tag}: {stats}")
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **data)
    meta = {
        "task": task,
        "env_id": env_id,
        "subtrack": subtrack,
        "overlap": overlap if subtrack == "confounded" else None,
        "zero_t0_leakage": t0_receipt,
        "disjoint_physics": disjoint_receipt,
        "stats": stats,
        "min_behavior_bar": min_bar,
    }
    th.atomic_write_json_no_bom(meta_path, meta)
    return data, test_regs, meta
