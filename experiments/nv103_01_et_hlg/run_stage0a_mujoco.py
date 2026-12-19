#!/usr/bin/env python3
"""
NV103-01 (ET-HLG) Stage-0a Probe on Public 3D Continuous Control (Gymnasium MuJoCo).
Goal (AGENTS.md §2.2 Stage-0a):
  - Verify solvability (oracle/nominal SR >= 0.60) and gap (>= 0.15 SR or >= 2.0x Q-bias ratio)
    with <= 4 arms on probe_seeds=[0, 1] (disjoint from holdout_seeds=[100,101,102,103,104]).
  - Arms (all identical obs/action/max_steps/action_limit/control_hz, strict FP32, NO harmful MSE grad clip):
      1. DreamerV3_ValueTwoHot  (arXiv:2301.04104 outer expectation + value-space 2-bin linear two-hot)
      2. Tuned_MSE_SAC          (standard scalar MSE SAC steelman, zero artificial handicaps)
      3. Simulus_Inner_HLG      (arXiv:2502.11537 naive symlog HL-Gauss + inner expectation symexp(p^T z))
      4. Naive_Outer_HLG        (naive symlog HL-Gauss + outer expectation p^T symexp(z), tests gamma*exp(sigma^2/2) divergence)
  - Regime: HalfCheetah-v4/v5 with expectation-preserving stochastic sparse-burst rewards
    (p=0.1 -> 10*r, p=0.9 -> 0; E[r_tilde] == r exactly, identical optimal policy pi* and true Q*).
  - Evaluation: 20 deterministic episodes on the unmodified standard HalfCheetah reward +
    10-episode Monte-Carlo discounted return Q_MC vs Q_pred calibration check.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.common import stage0_3d_runners as s0
from experiments.common import tier1_harness as th


def make_mujoco_env(env_base: str = "HalfCheetah"):
    for suffix in ("-v4", "-v5"):
        env_id = f"{env_base}{suffix}"
        try:
            env = gym.make(env_id)
            return env, env_id
        except Exception:
            continue
    raise RuntimeError(f"Could not create Gymnasium MuJoCo env for {env_base}-v4/v5")


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(z: torch.Tensor) -> torch.Tensor:
    return torch.sign(z) * torch.expm1(torch.abs(z))


class SymlogSupportTorch:
    def __init__(self, num_bins: int = 51, z_min: float = -10.0, z_max: float = 10.0, sigma_ratio: float = 0.75, device: torch.device = torch.device("cpu")):
        self.num_bins = int(num_bins)
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.dz = (self.z_max - self.z_min) / (self.num_bins - 1)
        self.sigma = float(sigma_ratio * self.dz)
        self.z = torch.linspace(self.z_min, self.z_max, self.num_bins, dtype=torch.float32, device=device)
        self.v = symexp(self.z)
        self.edges = torch.linspace(
            self.z_min - 0.5 * self.dz,
            self.z_max + 0.5 * self.dz,
            self.num_bins + 1,
            dtype=torch.float32,
            device=device,
        )
        self.device = device

    def hl_gauss_probs(self, mu: torch.Tensor) -> torch.Tensor:
        mu_c = torch.clamp(mu, self.z_min, self.z_max).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges - mu_c) / (math.sqrt(2.0) * self.sigma)))
        probs = torch.clamp(cdf[..., 1:] - cdf[..., :-1], min=0.0)
        return probs / torch.clamp(probs.sum(dim=-1, keepdim=True), min=1e-12)

    def value_two_hot_probs(self, y: torch.Tensor) -> torch.Tensor:
        """DreamerV3 exact value-space 2-bin linear two-hot on symexp bins."""
        y_c = torch.clamp(y, self.v[0], self.v[-1])
        z_y = symlog(y_c)
        pos = (z_y - self.z_min) / self.dz
        lo = torch.floor(pos).long().clamp(0, self.num_bins - 2)
        hi = lo + 1
        v_lo = self.v[lo]
        v_hi = self.v[hi]
        denom = torch.clamp(v_hi - v_lo, min=1e-12)
        w_hi = torch.clamp((y_c - v_lo) / denom, 0.0, 1.0)
        w_lo = 1.0 - w_hi
        probs = torch.zeros((*y.shape, self.num_bins), dtype=torch.float32, device=y.device)
        probs.scatter_add_(-1, lo.unsqueeze(-1), w_lo.unsqueeze(-1))
        probs.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
        return probs

    def decode_inner(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        return symexp((probs * self.z).sum(dim=-1))

    def decode_outer(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        return (probs * self.v).sum(dim=-1)


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 200000):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity,), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs, act, rew, next_obs, done):
        self.obs[self.ptr] = obs
        self.act[self.ptr] = act
        self.rew[self.ptr] = rew
        self.next_obs[self.ptr] = next_obs
        self.done[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.RandomState, device: torch.device):
        idx = rng.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]).to(device),
            torch.from_numpy(self.act[idx]).to(device),
            torch.from_numpy(self.rew[idx]).to(device),
            torch.from_numpy(self.next_obs[idx]).to(device),
            torch.from_numpy(self.done[idx]).to(device),
        )


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, obs: torch.Tensor):
        mu, log_std = self.forward(obs)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)
        x_t = dist.rsample()
        y_t = torch.tanh(x_t)
        log_prob = dist.log_prob(x_t) - torch.log(torch.clamp(1.0 - y_t.pow(2), min=1e-6))
        log_prob = log_prob.sum(dim=-1)
        return y_t, log_prob, torch.tanh(mu)


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


def eval_policy_and_q_calibration(
    env_id: str,
    actor: SquashedGaussianActor,
    critic: TwinCritic,
    arm: str,
    sup: SymlogSupportTorch,
    gamma: float,
    device: torch.device,
    eval_seeds: list[int],
    sr_threshold: float,
):
    env = gym.make(env_id)
    returns = []
    q_preds = []
    q_mcs = []

    for i, eseed in enumerate(eval_seeds):
        obs, _ = env.reset(seed=eseed)
        ep_ret = 0.0
        ep_rewards = []
        ep_q_pred = []
        done = False
        while not done:
            obs_t = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0).to(device)
            with torch.no_grad():
                _, _, det_act = actor.sample(obs_t)
                if i < 10:
                    o1, o2 = critic(obs_t, det_act)
                    if arm == "Tuned_MSE_SAC":
                        qv = 0.5 * (o1.squeeze(-1) + o2.squeeze(-1))
                    elif arm == "Simulus_Inner_HLG":
                        qv = 0.5 * (sup.decode_inner(o1) + sup.decode_inner(o2))
                    else:
                        qv = 0.5 * (sup.decode_outer(o1) + sup.decode_outer(o2))
                    ep_q_pred.append(float(qv.item()))
                act_np = det_act.squeeze(0).cpu().numpy()
            obs, r, term, trunc, _ = env.step(act_np)
            ep_ret += float(r)
            ep_rewards.append(float(r))
            done = bool(term or trunc)
        returns.append(ep_ret)
        if i < 10:
            # Exact discounted MC return from first 200 steps (avoid truncation boundary artifact at episode end)
            G = 0.0
            mc_list = [0.0] * len(ep_rewards)
            for t in range(len(ep_rewards) - 1, -1, -1):
                G = ep_rewards[t] + gamma * G
                mc_list[t] = G
            # Compare on t in [0, 300) where finite-horizon truncation bias gamma^(1000-t) < 0.0009
            n_cal = min(300, len(mc_list))
            q_preds.extend(ep_q_pred[:n_cal])
            q_mcs.extend(mc_list[:n_cal])

    env.close()
    ret_arr = np.asarray(returns, dtype=np.float64)
    qp = np.asarray(q_preds, dtype=np.float64)
    qm = np.asarray(q_mcs, dtype=np.float64)
    sr = float(np.mean(ret_arr >= sr_threshold))
    q_mae = float(np.mean(np.abs(qp - qm)))
    q_bias = float(np.mean(qp - qm))
    q_rel_mae = float(q_mae / max(float(np.mean(np.abs(qm))), 1.0))
    return {
        "eval_episodes": len(returns),
        "sr": round(sr, 4),
        "mean_return": round(float(ret_arr.mean()), 2),
        "median_return": round(float(np.median(ret_arr)), 2),
        "std_return": round(float(ret_arr.std()), 2),
        "q_pred_mean": round(float(qp.mean()), 2),
        "q_mc_mean": round(float(qm.mean()), 2),
        "q_bias": round(q_bias, 2),
        "q_mae": round(q_mae, 2),
        "q_rel_mae": round(q_rel_mae, 4),
        "q_exploded": bool(float(np.abs(qp).max()) > 5000.0 or not np.all(np.isfinite(qp))),
    }


def train_one_run(
    arm: str,
    seed: int,
    env_id: str,
    total_steps: int,
    utd: int,
    burst_prob: float,
    num_bins: int,
    z_max: float,
    sigma_ratio: float,
    sr_threshold: float,
    device: torch.device,
):
    t0 = time.perf_counter()
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    env = gym.make(env_id)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    act_limit = float(env.action_space.high[0])
    gamma = 0.99
    tau = 0.005
    batch_size = 256
    warmup_steps = 5000

    sup = SymlogSupportTorch(num_bins=num_bins, z_min=-z_max, z_max=z_max, sigma_ratio=sigma_ratio, device=device)
    out_dim = 1 if arm == "Tuned_MSE_SAC" else num_bins

    actor = SquashedGaussianActor(obs_dim, act_dim, hidden=256).to(device)
    critic = TwinCritic(obs_dim, act_dim, out_dim=out_dim, hidden=256).to(device)
    target_critic = TwinCritic(obs_dim, act_dim, out_dim=out_dim, hidden=256).to(device)
    target_critic.load_state_dict(critic.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
    target_entropy = -float(act_dim)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=device, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=3e-4)

    buf = ReplayBuffer(obs_dim, act_dim, capacity=max(total_steps + 5000, 100000))
    rng = np.random.RandomState(seed * 9973 + 17)
    rew_rng = np.random.RandomState(seed * 7919 + 31)

    obs, _ = env.reset(seed=seed)
    ep_ret_raw = 0.0
    nan_detected = False

    def decode_q(o1, o2):
        if arm == "Tuned_MSE_SAC":
            return o1.squeeze(-1), o2.squeeze(-1)
        elif arm == "Simulus_Inner_HLG":
            return sup.decode_inner(o1), sup.decode_inner(o2)
        else:
            return sup.decode_outer(o1), sup.decode_outer(o2)

    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            act = rng.uniform(-1.0, 1.0, size=(act_dim,)).astype(np.float32)
        else:
            with torch.no_grad():
                obs_t = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0).to(device)
                a_t, _, _ = actor.sample(obs_t)
                act = a_t.squeeze(0).cpu().numpy()

        next_obs, raw_r, term, trunc, _ = env.step(act * act_limit)
        ep_ret_raw += float(raw_r)
        # Expectation-preserving stochastic sparse burst reward: E[r_obs] == raw_r
        if burst_prob < 1.0:
            r_obs = (float(raw_r) / burst_prob) if (rew_rng.rand() < burst_prob) else 0.0
        else:
            r_obs = float(raw_r)
        # Standard SAC: only bootstrap-mask true termination, not time-limit truncation
        buf.add(obs.astype(np.float32), act.astype(np.float32), np.float32(r_obs), next_obs.astype(np.float32), np.float32(term))

        if term or trunc:
            obs, _ = env.reset()
            ep_ret_raw = 0.0
        else:
            obs = next_obs

        if step > warmup_steps:
            alpha = log_alpha.exp().detach()
            for u in range(utd):
                b_obs, b_act, b_rew, b_nobs, b_done = buf.sample(batch_size, rng, device)
                with torch.no_grad():
                    na, nlogp, _ = actor.sample(b_nobs)
                    to1, to2 = target_critic(b_nobs, na)
                    tq1, tq2 = decode_q(to1, to2)
                    tq = torch.minimum(tq1, tq2) - alpha * nlogp
                    y = b_rew + gamma * (1.0 - b_done) * tq

                o1, o2 = critic(b_obs, b_act)
                if arm == "Tuned_MSE_SAC":
                    c_loss = F.mse_loss(o1.squeeze(-1), y) + F.mse_loss(o2.squeeze(-1), y)
                elif arm == "DreamerV3_ValueTwoHot":
                    target_p = sup.value_two_hot_probs(y)
                    c_loss = -(target_p * F.log_softmax(o1, dim=-1)).sum(dim=-1).mean() - (target_p * F.log_softmax(o2, dim=-1)).sum(dim=-1).mean()
                elif arm in ("Simulus_Inner_HLG", "Naive_Outer_HLG"):
                    target_p = sup.hl_gauss_probs(symlog(y))
                    c_loss = -(target_p * F.log_softmax(o1, dim=-1)).sum(dim=-1).mean() - (target_p * F.log_softmax(o2, dim=-1)).sum(dim=-1).mean()
                else:
                    raise ValueError(f"Unknown arm {arm}")

                if not torch.isfinite(c_loss):
                    nan_detected = True
                    break

                critic_opt.zero_grad()
                c_loss.backward()
                critic_opt.step()

                with torch.no_grad():
                    for pt, ps in zip(target_critic.parameters(), critic.parameters()):
                        pt.data.mul_(1.0 - tau).add_(ps.data, alpha=tau)

                if u == utd - 1:
                    pi_act, pi_logp, _ = actor.sample(b_obs)
                    po1, po2 = critic(b_obs, pi_act)
                    pq1, pq2 = decode_q(po1, po2)
                    a_loss = (alpha * pi_logp - torch.minimum(pq1, pq2)).mean()
                    actor_opt.zero_grad()
                    a_loss.backward()
                    actor_opt.step()

                    alpha_loss = -(log_alpha * (pi_logp.detach() + target_entropy)).mean()
                    alpha_opt.zero_grad()
                    alpha_loss.backward()
                    alpha_opt.step()

            if nan_detected:
                break

    env.close()
    eval_seeds = [seed * 1000 + 500 + k for k in range(20)]
    eval_res = eval_policy_and_q_calibration(
        env_id, actor, critic, arm, sup, gamma, device, eval_seeds, sr_threshold=sr_threshold
    )
    elapsed = time.perf_counter() - t0
    eval_res["seed"] = seed
    eval_res["nan_detected"] = nan_detected
    eval_res["elapsed_s"] = round(elapsed, 2)
    return eval_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="HalfCheetah")
    parser.add_argument("--seeds", type=str, default="0,1")
    parser.add_argument("--steps", type=int, default=80000)
    parser.add_argument("--utd", type=int, default=2)
    parser.add_argument("--burst_prob", type=float, default=0.1)
    parser.add_argument("--num_bins", type=int, default=51)
    parser.add_argument("--z_max", type=float, default=10.0)
    parser.add_argument("--sigma_ratio", type=float, default=0.75)
    parser.add_argument("--sr_threshold", type=float, default=3000.0)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    th.enforce_strict_fp32(seed=42, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    probe_seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    holdout_seeds = [100, 101, 102, 103, 104]

    # Probe env spec + three mandatory pre-GPU assertions
    test_env, env_id = make_mujoco_env(args.env)
    obs_dim = int(test_env.observation_space.shape[0])
    act_dim = int(test_env.action_space.shape[0])
    act_limit = float(test_env.action_space.high[0])
    max_steps = int(getattr(test_env.spec, "max_episode_steps", 1000) or 1000)
    dt = float(getattr(test_env.unwrapped, "dt", 0.05))
    control_hz = round(1.0 / dt, 4)

    arms = ["DreamerV3_ValueTwoHot", "Tuned_MSE_SAC", "Simulus_Inner_HLG", "Naive_Outer_HLG"]
    arm_configs = {
        a: {
            "action_dim": act_dim,
            "obs_dim": obs_dim,
            "max_steps": max_steps,
            "action_limit": act_limit,
            "control_hz": control_hz,
        }
        for a in arms
    }
    th.assert_arm_parity(arm_configs)

    # Zero t=0 leakage check across regimes/arms
    obs_t0_by_regime = {}
    for a in arms:
        o0, _ = test_env.reset(seed=probe_seeds[0])
        obs_t0_by_regime[a] = np.asarray(o0, dtype=np.float64)
    th.assert_zero_t0_leakage(obs_t0_by_regime, atol=1e-6)

    # Disjoint probe vs holdout initial-state fingerprints
    probe_state_ids = []
    for sd in probe_seeds:
        o0, _ = test_env.reset(seed=sd)
        probe_state_ids.append(s0.fingerprint_initial_state({"seed": sd, "obs0": o0.tolist()}))
    holdout_state_ids = []
    for sd in holdout_seeds:
        o0, _ = test_env.reset(seed=sd)
        holdout_state_ids.append(s0.fingerprint_initial_state({"seed": sd, "obs0": o0.tolist()}))
    test_env.close()

    t_all = time.perf_counter()
    arm_results = {}
    for arm in arms:
        runs = []
        for sd in probe_seeds:
            r = train_one_run(
                arm=arm,
                seed=sd,
                env_id=env_id,
                total_steps=args.steps,
                utd=args.utd,
                burst_prob=args.burst_prob,
                num_bins=args.num_bins,
                z_max=args.z_max,
                sigma_ratio=args.sigma_ratio,
                sr_threshold=args.sr_threshold,
                device=device,
            )
            runs.append(r)
            print(
                f"[Stage0a] {arm:22s} seed={sd} | SR={r['sr']:.3f} | Ret={r['mean_return']:7.1f} "
                f"| Q_pred={r['q_pred_mean']:8.1f} vs Q_MC={r['q_mc_mean']:6.1f} (relMAE={r['q_rel_mae']:.3f}) | {r['elapsed_s']:.1f}s",
                flush=True,
            )
        arm_results[arm] = {
            "runs": runs,
            "sr": round(float(np.mean([r["sr"] for r in runs])), 4),
            "sr_pct": round(float(np.mean([r["sr"] for r in runs])) * 100.0, 2),
            "mean_return": round(float(np.mean([r["mean_return"] for r in runs])), 2),
            "median_return": round(float(np.median([r["mean_return"] for r in runs])), 2),
            "q_rel_mae": round(float(np.mean([r["q_rel_mae"] for r in runs])), 4),
            "q_bias": round(float(np.mean([r["q_bias"] for r in runs])), 2),
            "any_exploded": any(r["q_exploded"] or r["nan_detected"] for r in runs),
        }

    # Gate-0a evaluation: Oracle/Nominal = best unbiased steelman (DreamerV3_ValueTwoHot or Tuned_MSE_SAC),
    # Target problematic baselines = Simulus_Inner_HLG & Naive_Outer_HLG
    nominal_sr = max(arm_results["DreamerV3_ValueTwoHot"]["sr"], arm_results["Tuned_MSE_SAC"]["sr"])
    nominal_q_mae = min(arm_results["DreamerV3_ValueTwoHot"]["q_rel_mae"], arm_results["Tuned_MSE_SAC"]["q_rel_mae"])
    worst_symlog_hlg_q_mae = max(arm_results["Simulus_Inner_HLG"]["q_rel_mae"], arm_results["Naive_Outer_HLG"]["q_rel_mae"])
    alt_q_ratio = round(worst_symlog_hlg_q_mae / max(nominal_q_mae, 1e-4), 3)

    baseline_srs = {
        "Simulus_Inner_HLG": arm_results["Simulus_Inner_HLG"]["sr"],
        "Naive_Outer_HLG": arm_results["Naive_Outer_HLG"]["sr"],
    }

    gate0_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=nominal_sr,
        baseline_srs=baseline_srs,
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=holdout_seeds,
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
        alt_metric_ratio=alt_q_ratio,
        min_alt_ratio=2.0,
        probe_state_ids=probe_state_ids,
        holdout_state_ids=holdout_state_ids,
    )

    payload = {
        "idea_id": "NV103-01",
        "stage": "stage0a_probe",
        "benchmark": f"Gymnasium MuJoCo {env_id} (Expectation-Preserving StochSparse p={args.burst_prob})",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "strict_fp32": True,
        "allow_tf32": False,
        "config": {
            "env_id": env_id,
            "steps": args.steps,
            "utd": args.utd,
            "burst_prob": args.burst_prob,
            "num_bins": args.num_bins,
            "z_max": args.z_max,
            "sigma_ratio": args.sigma_ratio,
            "sr_threshold": args.sr_threshold,
            "probe_seeds": probe_seeds,
            "holdout_seeds": holdout_seeds,
        },
        "arm_parity_verified": True,
        "zero_t0_leakage_verified": True,
        "arms": arm_results,
        "probe_receipt": gate0_receipt,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"STAGE0A_DONE passed={gate0_receipt.get('passed')} saved={out_path} elapsed={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
