"""AR101-04 Mandatory Natural MetaWorld MT10-v3 Pre-Check (v2 with P0/P1 External Review Patches).

Measures on unmodified natural MetaWorld MT10-v3 (metaworld 3.0.0 -v3 task names):
1. State aliasing audit on pure 39-dim obs (linear + H=256 MLP on disjoint episodes)
   vs continuous unindexed 8-dim random task embedding (zero discrete task_id table).
2. Unmodified natural MT10-v3 dynamic cross-task Q-span, ||grad_a Q||_2 ratio, SAC entropy,
   and true headroom across:
   vanilla, veto1b_simbav2_global, veto1h_symlog_q, veto1i_ep_traj_norm, veto1j_state_alpha,
   lapeq_ac (exogenous MC + same-episode JS pairs), and oracle_mt_popart (SAC & TD3).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import metaworld
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lapeq_core import AgentConfig, EpisodicReplayBuffer, UnifiedActorCritic, enforce_fp32


MT10_V3_TASKS = [
    "reach-v3",
    "push-v3",
    "pick-place-v3",
    "door-open-v3",
    "drawer-open-v3",
    "drawer-close-v3",
    "button-press-topdown-v3",
    "peg-insert-side-v3",
    "window-open-v3",
    "window-close-v3",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def make_mt10_envs(seed: int) -> Tuple[List[Any], List[List[Any]], List[str]]:
    mt10 = metaworld.MT10(seed=seed)
    available = set(mt10.train_classes.keys())
    for name in MT10_V3_TASKS:
        assert name in available, f"Missing {name} in MT10 train_classes: {sorted(available)}"
    envs, task_lists = [], []
    for name in MT10_V3_TASKS:
        env = mt10.train_classes[name]()
        t_list = [t for t in mt10.train_tasks if t.env_name == name]
        env.set_task(t_list[0])
        envs.append(env)
        task_lists.append(t_list)
    return envs, task_lists, list(MT10_V3_TASKS)


def make_cont_task_embeddings(num_tasks: int = 10, dim: int = 8, seed: int = 4242) -> np.ndarray:
    """Fixed continuous dense random unit embeddings (zero integer task_id lookup table)."""
    rng = np.random.RandomState(seed)
    emb = rng.randn(num_tasks, dim).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-8
    return emb


def step_env(env, action: np.ndarray):
    out = env.step(action)
    if len(out) == 5:
        obs, rew, term, trunc, info = out
        done = bool(term or trunc)
    else:
        obs, rew, done, info = out
    return np.asarray(obs, dtype=np.float32), float(rew), done, info


def reset_env(env, task_list, rng: np.random.RandomState, ep_idx: Optional[int] = None) -> np.ndarray:
    t = task_list[ep_idx % len(task_list)] if ep_idx is not None else task_list[rng.randint(len(task_list))]
    env.set_task(t)
    out = env.reset()
    obs = out[0] if isinstance(out, tuple) else out
    return np.asarray(obs, dtype=np.float32)


def run_state_aliasing_probe(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    set_seed(seed)
    rng = np.random.RandomState(seed)
    envs, task_lists, task_names = make_mt10_envs(seed)

    tr_obs, tr_y, te_obs, te_y = [], [], [], []
    tr_t0_obs, tr_t0_y, te_t0_obs, te_t0_y = [], [], [], []
    per_task_rand_ret = {}

    for k, (env, tlist) in enumerate(zip(envs, task_lists)):
        ep_rets = []
        for ep in range(20):
            obs = reset_env(env, tlist, rng, ep_idx=ep)
            is_test = ep >= 16
            if is_test:
                te_t0_obs.append(obs)
                te_t0_y.append(k)
            else:
                tr_t0_obs.append(obs)
                tr_t0_y.append(k)
            r_sum = 0.0
            for _ in range(50):
                if is_test:
                    te_obs.append(obs)
                    te_y.append(k)
                else:
                    tr_obs.append(obs)
                    tr_y.append(k)
                act = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
                obs, r, done, _ = step_env(env, act)
                r_sum += r
                if done:
                    break
            ep_rets.append(r_sum)
        per_task_rand_ret[task_names[k]] = round(float(np.mean(ep_rets)), 3)

    def _fit_probe(X_tr, y_tr, X_te, y_te, mlp: bool) -> Dict[str, Any]:
        Xtr = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(device)
        ytr = torch.tensor(y_tr, dtype=torch.long, device=device)
        Xte = torch.from_numpy(np.asarray(X_te, dtype=np.float32)).to(device)
        yte = torch.tensor(y_te, dtype=torch.long, device=device)
        mean = Xtr.mean(0, keepdim=True)
        std = Xtr.std(0, keepdim=True).clamp(min=1e-5)
        Xtr = (Xtr - mean) / std
        Xte = (Xte - mean) / std
        d = Xtr.shape[1]
        if mlp:
            model = nn.Sequential(
                nn.Linear(d, 256), nn.LayerNorm(256), nn.SiLU(),
                nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
                nn.Linear(256, 10),
            ).to(device)
        else:
            model = nn.Linear(d, 10).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(400):
            idx = torch.randint(0, Xtr.shape[0], (min(512, Xtr.shape[0]),), device=device)
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            preds = model(Xte).argmax(dim=-1)
            acc = float((preds == yte).float().mean().item())
            per_task = {}
            for k, name in enumerate(task_names):
                mk = yte == k
                per_task[name] = round(float((preds[mk] == k).float().mean().item()), 4) if mk.any() else 0.0
        return {"overall_acc": round(acc, 4), "per_task_acc": per_task}

    res = {
        "obs_dim": int(len(tr_obs[0])),
        "act_dim": int(envs[0].action_space.shape[0]),
        "tasks": task_names,
        "random_50step_return_per_task": per_task_rand_ret,
        "full_rollout_linear": _fit_probe(tr_obs, tr_y, te_obs, te_y, mlp=False),
        "full_rollout_mlp256": _fit_probe(tr_obs, tr_y, te_obs, te_y, mlp=True),
        "t0_only_linear": _fit_probe(tr_t0_obs, tr_t0_y, te_t0_obs, te_t0_y, mlp=False),
        "t0_only_mlp256": _fit_probe(tr_t0_obs, tr_t0_y, te_t0_obs, te_t0_y, mlp=True),
    }
    for env in envs:
        env.close()
    return res


@torch.no_grad()
def eval_mt10(
    agent: UnifiedActorCritic,
    envs,
    task_lists,
    task_names,
    cont_emb: Optional[np.ndarray] = None,
    episodes_per_task: int = 10,
) -> Dict[str, Any]:
    per_task_sr, per_task_ret = {}, {}
    rng = np.random.RandomState(5555)
    for k, (env, tlist, name) in enumerate(zip(envs, task_lists, task_names)):
        srs, rets = [], []
        for ep in range(episodes_per_task):
            obs = reset_env(env, tlist, rng, ep_idx=ep)
            ep_ret, ep_succ = 0.0, 0.0
            for _ in range(500):
                o_in = np.concatenate([obs, cont_emb[k]]) if cont_emb is not None else obs
                obs_t = torch.from_numpy(o_in).unsqueeze(0).to(agent.device, dtype=torch.float32)
                act = agent.select_action(obs_t, evaluate=True).squeeze(0).cpu().numpy()
                obs, r, done, info = step_env(env, act)
                ep_ret += r
                if float(info.get("success", 0.0)) > 0.5:
                    ep_succ = 1.0
                if done:
                    break
            srs.append(ep_succ)
            rets.append(ep_ret)
        per_task_sr[name] = round(float(np.mean(srs)), 4)
        per_task_ret[name] = round(float(np.mean(rets)), 2)
    return {
        "mean_sr": round(float(np.mean(list(per_task_sr.values()))), 4),
        "mean_ret": round(float(np.mean(list(per_task_ret.values()))), 2),
        "per_task_sr": per_task_sr,
        "per_task_ret": per_task_ret,
    }


def diagnose_mt10_scale_spread(agent: UnifiedActorCritic, buf: EpisodicReplayBuffer, task_names: List[str]) -> Dict[str, Any]:
    b = buf.sample(min(8192, buf.size))
    obs_n = agent.obs_norm(b["obs"])
    act = b["act"]
    tid = b["task_id"]
    mc_ret = b["mc_ret"]

    q_spans, mc_spans, grad_norms, entropies, sensor_S = {}, {}, {}, {}, {}
    for p in agent.critic.parameters():
        p.requires_grad_(False)

    for k, name in enumerate(task_names):
        mk = tid == k
        if mk.sum() < 16:
            continue
        ok = obs_n[mk][:256]
        ak = act[mk][:256].detach().clone().requires_grad_(True)
        mck = mc_ret[mk].detach().cpu().numpy()
        mc_spans[name] = round(float(np.percentile(mck, 90) - np.percentile(mck, 10)), 3)

        q1, q2 = agent.critic.q_values(ok, ak)
        q_raw = torch.minimum(q1, q2)
        if agent.uses_sensor and agent.sensor is not None:
            mu_k, S_k = agent.sensor.decode_ema(ok)
            q_raw = mu_k + S_k * q_raw
            sensor_S[name] = round(float(S_k.mean().item()), 3)
        elif agent.cfg.arm == "oracle_mt_popart":
            q_raw = agent.oracle_mu[k] + agent.oracle_sigma[k] * q_raw
        elif agent.cfg.arm == "veto1b_simbav2_global":
            q_raw = torch.sqrt(agent.global_ret_var).clamp(min=1e-3) * q_raw
        elif agent.cfg.arm == "veto1i_ep_traj_norm":
            q_raw = b["ep_mu"][mk][:256] + b["ep_S"][mk][:256] * q_raw

        q_np = q_raw.detach().cpu().numpy()
        q_spans[name] = round(float(np.percentile(q_np, 90) - np.percentile(q_np, 10)), 3)
        g_a = torch.autograd.grad(q_raw.sum(), ak, create_graph=False)[0]
        grad_norms[name] = round(float(g_a.norm(dim=-1).mean().item()), 4)

        if agent.cfg.algo == "sac":
            with torch.no_grad():
                _, logp, _ = agent.actor.sample(ok)
                entropies[name] = round(float((-logp).mean().item()), 4)

    for p in agent.critic.parameters():
        p.requires_grad_(True)

    qs = [v for v in q_spans.values() if v > 1e-6]
    ms = [v for v in mc_spans.values() if v > 1e-6]
    gs = [v for v in grad_norms.values() if v > 1e-6]
    return {
        "mc_span_per_task": mc_spans,
        "mc_span_max_min_ratio": round(max(ms) / min(ms), 2) if len(ms) >= 2 else None,
        "q_span_per_task": q_spans,
        "q_span_max_min_ratio": round(max(qs) / min(qs), 2) if len(qs) >= 2 else None,
        "grad_a_q_norm_per_task": grad_norms,
        "grad_a_q_max_min_ratio": round(max(gs) / min(gs), 2) if len(gs) >= 2 else None,
        "sac_entropy_per_task": entropies if entropies else None,
        "sensor_S_per_task": sensor_S if sensor_S else None,
    }


def run_mt10_pilot(
    algo: str,
    arm: str,
    seed: int,
    device: torch.device,
    use_cont_emb: bool = False,
    total_env_steps: int = 200_000,
    lambda_tr: float = 1.0,
) -> Dict[str, Any]:
    set_seed(seed)
    rng = np.random.RandomState(seed)
    envs, task_lists, task_names = make_mt10_envs(seed)
    cont_emb = make_cont_task_embeddings(10, dim=8) if use_cont_emb else None
    raw_obs_dim = int(envs[0].observation_space.shape[0])
    obs_dim = raw_obs_dim + (8 if use_cont_emb else 0)
    act_dim = int(envs[0].action_space.shape[0])

    cfg = AgentConfig(
        algo=algo,
        arm=arm,
        obs_dim=obs_dim,
        act_dim=act_dim,
        num_tasks=10,
        gamma=0.99,
        lambda_tr=lambda_tr,
        sensor_recency_window=50_000,
    )
    agent = UnifiedActorCritic(cfg, device)
    buf = EpisodicReplayBuffer(capacity=total_env_steps + 10_000, obs_dim=obs_dim, act_dim=act_dim, device=device)

    horizon = 500
    num_rounds = total_env_steps // (10 * horizon)  # 200k / 5000 = 40 rounds
    grad_steps_per_round = 1000  # 0.2 UTD (40k grad updates total, ~2.5 min per arm on 4090D)
    t0 = time.perf_counter()
    checkpoints = []
    sensor_warmed = False

    for rd in range(1, num_rounds + 1):
        random_pol = rd <= 1  # First 5k steps random warmup (1 ep/task)
        for k in range(10):
            obs = reset_env(envs[k], task_lists[k], rng)
            ep_o = np.zeros((horizon, obs_dim), dtype=np.float32)
            ep_a = np.zeros((horizon, act_dim), dtype=np.float32)
            ep_r = np.zeros(horizon, dtype=np.float32)
            ep_no = np.zeros((horizon, obs_dim), dtype=np.float32)
            ep_d = np.zeros(horizon, dtype=np.float32)
            actual_len = 0
            for t in range(horizon):
                o_in = np.concatenate([obs, cont_emb[k]]) if cont_emb is not None else obs
                if random_pol:
                    act_np = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
                else:
                    obs_t = torch.from_numpy(o_in).unsqueeze(0).to(device, dtype=torch.float32)
                    act_np = agent.select_action(obs_t, evaluate=False).squeeze(0).cpu().numpy()
                nobs, r, done, _ = step_env(envs[k], act_np)
                no_in = np.concatenate([nobs, cont_emb[k]]) if cont_emb is not None else nobs
                ep_o[t] = o_in
                ep_a[t] = act_np
                ep_r[t] = r
                ep_no[t] = no_in
                ep_d[t] = 0.0  # MetaWorld time-limit bootstrap
                actual_len += 1
                obs = nobs
                if done:
                    break
            o_t = torch.from_numpy(ep_o[:actual_len])
            buf.add_episode(
                o_t,
                torch.from_numpy(ep_a[:actual_len]),
                torch.from_numpy(ep_r[:actual_len]),
                torch.from_numpy(ep_no[:actual_len]),
                torch.from_numpy(ep_d[:actual_len]),
                task_id=k,
                gamma=0.99,
            )
            agent.obs_norm.update(o_t.to(device))

        if not random_pol:
            if not sensor_warmed and agent.uses_sensor:
                agent.warmup_sensor(buf, steps=250, batch_size=256)
                sensor_warmed = True
            for _ in range(grad_steps_per_round):
                agent.update(buf, batch_size=256)

        env_steps = rd * 10 * horizon
        if env_steps in (100_000, total_env_steps):
            ev = eval_mt10(agent, envs, task_lists, task_names, cont_emb=cont_emb, episodes_per_task=10)
            diag = diagnose_mt10_scale_spread(agent, buf, task_names)
            checkpoints.append(
                {
                    "env_steps": env_steps,
                    "wall_s": round(time.perf_counter() - t0, 1),
                    "eval": ev,
                    "diagnostics": diag,
                }
            )
            tag = "contEmb" if use_cont_emb else "pure39d"
            print(
                f"  [MT10-v3 Natural {tag} | {algo.upper():3s} | {arm:22s} | {env_steps//1000}k] "
                f"SR={ev['mean_sr']:.3f} Ret={ev['mean_ret']:.1f} "
                f"MC_ratio={diag['mc_span_max_min_ratio']}x Q_ratio={diag['q_span_max_min_ratio']}x "
                f"grad_ratio={diag['grad_a_q_max_min_ratio']}x wall={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    for e in envs:
        e.close()
    return {
        "algo": algo,
        "arm": arm,
        "use_cont_emb": use_cont_emb,
        "seed": seed,
        "total_env_steps": total_env_steps,
        "wall_s": round(time.perf_counter() - t0, 1),
        "checkpoints": checkpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--env-steps", type=int, default=200_000)
    parser.add_argument("--lambda-tr", type=float, default=1.0)
    args = parser.parse_args()

    enforce_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_file = out_dir / "mt10_v3_natural_precheck_v2.json"

    payload: Dict[str, Any] = {
        "experiment": "AR101-04_mt10_v3_natural_precheck_v2_post_review",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seed": args.seed,
        "state_aliasing_probe": {},
        "pilots": [],
    }

    print("=== [Pre-Check 1/2] MT10-v3 Pure 39d Observation Aliasing Audit ===", flush=True)
    aliasing = run_state_aliasing_probe(device, seed=args.seed)
    payload["state_aliasing_probe"] = aliasing
    print(
        f"  Full-rollout Linear={aliasing['full_rollout_linear']['overall_acc']:.4f}, "
        f"MLP256={aliasing['full_rollout_mlp256']['overall_acc']:.4f} | "
        f"t0-only Linear={aliasing['t0_only_linear']['overall_acc']:.4f}, "
        f"MLP256={aliasing['t0_only_mlp256']['overall_acc']:.4f}",
        flush=True,
    )
    print(f"  Per-task MLP256 acc: {aliasing['full_rollout_mlp256']['per_task_acc']}", flush=True)
    atomic_write_json(out_file, payload)

    # If pure 39d aliasing is severe (< 0.85), run BOTH pure39d (vanilla/oracle) AND continuous unindexed task emb!
    use_emb_flag = aliasing["full_rollout_mlp256"]["overall_acc"] < 0.85
    print(f"\n=== [Pre-Check 2/2] Unmodified Natural MT10-v3 Headroom (use_cont_emb_extra={use_emb_flag}) ===", flush=True)

    # Always audit pure 39d on SAC & TD3 across key arms + Veto1h/1i/1j
    sac_arms = ["vanilla", "veto1b_simbav2_global", "veto1h_symlog_q", "veto1i_ep_traj_norm", "veto1j_state_alpha", "lapeq_ac", "oracle_mt_popart"]
    td3_arms = ["vanilla", "veto1b_simbav2_global", "veto1h_symlog_q", "veto1i_ep_traj_norm", "lapeq_ac", "oracle_mt_popart"]

    for algo, arm_list in [("sac", sac_arms), ("td3", td3_arms)]:
        for arm in arm_list:
            res = run_mt10_pilot(
                algo=algo, arm=arm, seed=args.seed, device=device,
                use_cont_emb=False, total_env_steps=args.env_steps, lambda_tr=args.lambda_tr,
            )
            payload["pilots"].append(res)
            atomic_write_json(out_file, payload)

    # Also test continuous unindexed embedding on SAC (decoupling state aliasing per P1 #4)
    if use_emb_flag:
        print("\n=== [Pre-Check 2b] Continuous Unindexed Task Embedding Slice (SAC) ===", flush=True)
        for arm in ["vanilla", "veto1i_ep_traj_norm", "lapeq_ac", "oracle_mt_popart"]:
            res = run_mt10_pilot(
                algo="sac", arm=arm, seed=args.seed, device=device,
                use_cont_emb=True, total_env_steps=args.env_steps, lambda_tr=args.lambda_tr,
            )
            payload["pilots"].append(res)
            atomic_write_json(out_file, payload)

    print(f"\n[DONE] Saved MT10-v3 v2 precheck to {out_file}", flush=True)


if __name__ == "__main__":
    main()
