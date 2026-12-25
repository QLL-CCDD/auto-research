#!/usr/bin/env python3
"""Fast 32-Env Parallel PPO depth=1 Learnability Triage on MetaWorld V3 & OGBench scene-play-v0.

Uses 32 CPU workers (180-core Xeon) + RTX 4090D GPU, strict torch.float32 (allow_tf32=False),
verbatim PlatoLTL PBRS (r_rch=0.4, Phi(s_T)=0, sparse r=+1), joint logprob .sum(dim=-1).
Tests whether 32-env parallel PPO cleanly clears >=70% SR on depth=1 atomic tasks in ~1-2 min/task!
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pipe, Process
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR, _THIS_DIR.parent / "common", _THIS_DIR.parent.parent / "experiments" / "common"]:
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness


def _worker(remote, parent_remote, suite: str, task: str, max_steps: int, seed: int):
    parent_remote.close()
    rng = np.random.default_rng(seed)
    if suite == "metaworld":
        import metaworld
        mt1 = metaworld.MT1(task, seed=seed)
        env = mt1.train_classes[task]()
        tasks = mt1.train_tasks

        def get_g(obs, info=None):
            if info is not None and float(info.get("success", 0.0)) > 0.5:
                return 0.05
            ee, obj, goal = obs[0:3], obs[4:7], obs[36:39]
            return float(-np.linalg.norm(obj - goal) - 0.5 * np.linalg.norm(ee - obj))

        def do_reset(s_override=None):
            env.set_task(tasks[int(rng.integers(0, len(tasks)))])
            s = int(rng.integers(0, 1000000)) if s_override is None else int(s_override)
            res = env.reset(seed=s)
            o = np.asarray(res[0] if isinstance(res, tuple) else res, dtype=np.float32)
            return o, get_g(o, None)

        def do_step(a):
            o, _, _, _, info = env.step(np.clip(a, -1.0, 1.0).astype(np.float32))
            o = np.asarray(o, dtype=np.float32)
            succ = float(info.get("success", 0.0)) > 0.5
            return o, succ, get_g(o, info)

    elif suite == "ogbench_scene":
        import ogbench
        env = ogbench.make_env_and_datasets("scene-play-v0", env_only=True)
        init_btn0 = [0]

        def get_g(info):
            ee = np.asarray(info["proprio/effector_pos"], dtype=np.float32)
            cube = np.asarray(info["privileged/block_0_pos"], dtype=np.float32)
            dpos = float(np.asarray(info["privileged/drawer_pos"]).reshape(-1)[0])
            dh = np.asarray(info["privileged/drawer_handle_pos"], dtype=np.float32)
            bpos = np.asarray(info["privileged/button_0_pos"], dtype=np.float32)
            bst = int(np.asarray(info["privileged/button_0_state"]).reshape(-1)[0])
            if task == "press_button0":
                return 0.05 if bst != init_btn0[0] else float(-np.linalg.norm(ee - bpos))
            elif task == "stage_cube":
                cy = float(cube[1])
                return float((-0.04 - cy) + 0.02) if cy <= -0.04 else float(-(cy + 0.04) - 0.5 * np.linalg.norm(ee - cube))
            elif task == "open_drawer":
                prog = -dpos
                return float(prog - 0.11 + 0.02) if prog >= 0.11 else float(-(0.11 - prog) - 0.5 * np.linalg.norm(ee - dh))
            raise ValueError(task)

        def do_reset(s_override=None):
            s = int(rng.integers(0, 1000000)) if s_override is None else int(s_override)
            o, info = env.reset(seed=s)
            if task == "open_drawer":
                env.unwrapped._cur_button_states = np.array([1, 1], dtype=np.int64)
                env.unwrapped._apply_button_states()
                info["privileged/button_0_state"] = np.array([1])
            init_btn0[0] = int(np.asarray(info["privileged/button_0_state"]).reshape(-1)[0])
            return np.asarray(o, dtype=np.float32), get_g(info)

        def do_step(a):
            o, _, _, _, info = env.step(np.clip(a, -1.0, 1.0).astype(np.float32))
            g = get_g(info)
            return np.asarray(o, dtype=np.float32), bool(g >= 0.0), g
    else:
        raise ValueError(suite)

    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    step_c = 0
    obs, g_cur = do_reset()

    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "meta":
                remote.send((obs_dim, act_dim))
            elif cmd == "reset":
                obs, g_cur = do_reset(data)
                step_c = 0
                remote.send((obs, g_cur))
            elif cmd == "step":
                nobs, succ, g_nxt = do_step(data)
                step_c += 1
                term = bool(succ)
                trunc = bool((step_c >= max_steps) and not term)
                r_sp = 1.0 if succ else 0.0
                if term or trunc:
                    ro, rg = do_reset()
                    step_c = 0
                    remote.send((ro, rg, r_sp, term, trunc, g_nxt, succ))
                    obs, g_cur = ro, rg
                else:
                    remote.send((nobs, g_nxt, r_sp, term, trunc, g_nxt, succ))
                    obs, g_cur = nobs, g_nxt
            elif cmd == "close":
                env.close()
                remote.close()
                break
    except EOFError:
        env.close()


class SubprocManipVecEnv:
    def __init__(self, suite: str, task: str, n_envs: int, max_steps: int, seed: int):
        self.n_envs = n_envs
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(n_envs)])
        self.ps = [
            Process(target=_worker, args=(wr, r, suite, task, max_steps, seed + i * 97), daemon=True)
            for i, (wr, r) in enumerate(zip(self.work_remotes, self.remotes))
        ]
        for p in self.ps:
            p.start()
        for wr in self.work_remotes:
            wr.close()
        self.remotes[0].send(("meta", None))
        self.obs_dim, self.act_dim = self.remotes[0].recv()

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        res = [r.recv() for r in self.remotes]
        return np.stack([x[0] for x in res], axis=0), np.array([x[1] for x in res], dtype=np.float32)

    def step(self, actions: np.ndarray):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        res = [r.recv() for r in self.remotes]
        obs = np.stack([x[0] for x in res], axis=0)
        g_reset = np.array([x[1] for x in res], dtype=np.float32)
        r_sp = np.array([x[2] for x in res], dtype=np.float32)
        term = np.array([x[3] for x in res], dtype=bool)
        trunc = np.array([x[4] for x in res], dtype=bool)
        g_nxt = np.array([x[5] for x in res], dtype=np.float32)
        succ = np.array([x[6] for x in res], dtype=bool)
        return obs, g_reset, r_sp, term, trunc, g_nxt, succ

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.ps:
            p.join(timeout=2)


class PPOActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.logstd = nn.Parameter(torch.full((act_dim,), -0.5))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        mu = torch.tanh(self.actor(obs))
        std = torch.exp(self.logstd.clamp(-2.5, 0.5))
        dist = torch.distributions.Normal(mu, std)
        a = mu if deterministic else dist.sample()
        # G20: joint logprob strictly uses .sum(dim=-1)
        lp = dist.log_prob(a).sum(dim=-1)
        v = self.critic(obs).squeeze(-1)
        return a, lp, v

    def eval_act(self, obs: torch.Tensor, a: torch.Tensor):
        mu = torch.tanh(self.actor(obs))
        std = torch.exp(self.logstd.clamp(-2.5, 0.5))
        dist = torch.distributions.Normal(mu, std)
        return dist.log_prob(a).sum(dim=-1), dist.entropy().sum(dim=-1), self.critic(obs).squeeze(-1)


def run_ppo_triage(suite: str, task: str, max_steps: int, total_steps: int, n_envs: int, seed: int, device: torch.device) -> dict[str, Any]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    t0 = time.time()
    vec = SubprocManipVecEnv(suite, task, n_envs=n_envs, max_steps=max_steps, seed=seed)
    model = PPOActorCritic(vec.obs_dim, vec.act_dim, hidden=256).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)

    obs, g_cur = vec.reset()
    # Running obs normalization for MuJoCo continuous control
    obs_mean = np.zeros(vec.obs_dim, dtype=np.float32)
    obs_var = np.ones(vec.obs_dim, dtype=np.float32)
    obs_cnt = 1e-4

    def norm_obs(x: np.ndarray, update: bool = True) -> np.ndarray:
        nonlocal obs_mean, obs_var, obs_cnt
        if update:
            bm = x.mean(axis=0)
            bv = x.var(axis=0)
            bc = float(x.shape[0])
            tot = obs_cnt + bc
            delta = bm - obs_mean
            obs_mean = obs_mean + delta * (bc / tot)
            m_a = obs_var * obs_cnt
            m_b = bv * bc
            obs_var = (m_a + m_b + (delta ** 2) * obs_cnt * bc / tot) / tot
            obs_cnt = tot
        return np.clip((x - obs_mean) / np.sqrt(obs_var + 1e-6), -10.0, 10.0).astype(np.float32)

    rollout_len = 128
    gamma, gae_lam, r_rch, g_tilde = 0.99, 0.95, 0.4, 0.25
    n_updates = max(1, total_steps // (n_envs * rollout_len))
    ep_succs: list[float] = []
    curve = []

    for upd in range(1, n_updates + 1):
        b_obs = np.zeros((rollout_len, n_envs, vec.obs_dim), dtype=np.float32)
        b_act = np.zeros((rollout_len, n_envs, vec.act_dim), dtype=np.float32)
        b_lp = np.zeros((rollout_len, n_envs), dtype=np.float32)
        b_val = np.zeros((rollout_len, n_envs), dtype=np.float32)
        b_rew = np.zeros((rollout_len, n_envs), dtype=np.float32)
        b_done = np.zeros((rollout_len, n_envs), dtype=np.float32)

        for t in range(rollout_len):
            nobs_in = norm_obs(obs, update=True)
            with torch.no_grad():
                a_t, lp_t, v_t = model.act(torch.from_numpy(nobs_in).to(device))
            a_np = a_t.cpu().numpy()

            rho_c = g_cur / (g_tilde + np.abs(g_cur))
            phi_c = r_rch * (1.0 + np.minimum(rho_c, 0.0))

            next_obs, g_after_reset, r_sp, term, trunc, g_nxt, succ = vec.step(a_np)
            done = term | trunc

            rho_n = g_nxt / (g_tilde + np.abs(g_nxt))
            phi_n = np.where(term, 0.0, r_rch * (1.0 + np.minimum(rho_n, 0.0)))
            r_tot = r_sp + (gamma * phi_n - phi_c)

            b_obs[t] = nobs_in
            b_act[t] = a_np
            b_lp[t] = lp_t.cpu().numpy()
            b_val[t] = v_t.cpu().numpy()
            b_rew[t] = r_tot
            b_done[t] = done.astype(np.float32)

            if np.any(done):
                for idx in np.where(done)[0]:
                    ep_succs.append(1.0 if succ[idx] else 0.0)
            obs, g_cur = next_obs, g_after_reset

        with torch.no_grad():
            last_v = model.critic(torch.from_numpy(norm_obs(obs, update=False)).to(device)).squeeze(-1).cpu().numpy()

        adv = np.zeros_like(b_rew)
        last_g = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(rollout_len)):
            nt = 1.0 - b_done[t]
            nv = last_v if t == rollout_len - 1 else b_val[t + 1]
            delta = b_rew[t] + gamma * nv * nt - b_val[t]
            last_g = delta + gamma * gae_lam * nt * last_g
            adv[t] = last_g
        ret = adv + b_val

        B = rollout_len * n_envs
        t_obs = torch.from_numpy(b_obs.reshape(B, -1)).to(device)
        t_act = torch.from_numpy(b_act.reshape(B, -1)).to(device)
        t_lp = torch.from_numpy(b_lp.reshape(B)).to(device)
        t_adv = torch.from_numpy(adv.reshape(B)).to(device)
        t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)
        t_ret = torch.from_numpy(ret.reshape(B)).to(device)

        idxs = np.arange(B)
        for _ in range(5):
            np.random.shuffle(idxs)
            for s in range(0, B, 512):
                mi = idxs[s : s + 512]
                nlp, ent, nv = model.eval_act(t_obs[mi], t_act[mi])
                ratio = torch.exp(nlp - t_lp[mi])
                pg = torch.max(-t_adv[mi] * ratio, -t_adv[mi] * torch.clamp(ratio, 0.8, 1.2)).mean()
                vf = 0.5 * F.mse_loss(nv, t_ret[mi])
                loss = pg + 0.5 * vf - 0.005 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        steps_done = upd * B
        if upd % max(1, n_updates // 5) == 0 or upd == n_updates:
            sr_rec = float(100.0 * np.mean(ep_succs[-100:])) if ep_succs else 0.0
            el = round(time.time() - t0, 1)
            curve.append({"step": steps_done, "train_sr_pct": sr_rec, "elapsed_s": el})
            print(f"[PPO32 {suite}:{task:16s}] step={steps_done:7d}/{total_steps} | recent_SR={sr_rec:5.1f}% | eps={len(ep_succs)} | {el}s ({steps_done/max(el,0.1):.0f} sps)", flush=True)

    vec.close()
    max_sr = max((p["train_sr_pct"] for p in curve), default=0.0)
    return {
        "suite": suite,
        "task": task,
        "total_steps": total_steps,
        "final_sr_pct": curve[-1]["train_sr_pct"] if curve else 0.0,
        "max_sr_pct": max_sr,
        "passed_70pct": bool(max_sr >= 70.0),
        "wall_sec": round(time.time() - t0, 1),
        "curve": curve,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="results_triage_ppo")
    parser.add_argument("--steps", type=int, default=400000)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    fp32 = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 32-Env Parallel PPO depth=1 Triage on {device} ===", flush=True)

    results = {}
    for suite, task, msteps in [
        ("metaworld", "button-press-v3", 150),
        ("metaworld", "window-open-v3", 150),
        ("metaworld", "push-v3", 150),
        ("metaworld", "drawer-open-v3", 150),
        ("ogbench_scene", "press_button0", 250),
        ("ogbench_scene", "stage_cube", 250),
        ("ogbench_scene", "open_drawer", 250),
    ]:
        results[f"{suite}_{task}"] = run_ppo_triage(suite, task, msteps, args.steps, args.n_envs, args.seed, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage0a_part1_ppo32_triage.json"
    tier1_harness.atomic_write_json_no_bom(out_path, {"fp32": fp32, "results": results})
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
