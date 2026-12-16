#!/usr/bin/env python3
"""
NV3-06 (PULLBACK-SAC) Formal Tier-1 Benchmark (Strict FP32, Reusing tier1_harness).
Locked Single Main Method (G30): Ours_Pullback_CtrlEnt
  - Online Control-Affine Dynamics Probe f_psi(s, a) = f_0(s) + B_psi(s) a on active D_now channels
  - Ledoit-Wolf Shrunk Pullback Metric (beta=0.50) + Tikhonov-LM Spectral Preconditioner (lambda=0.12)
  - Exact Entropy-Conserving Water-Filling Controllability Entropy (sum_j w_j == d_a, actor-only)

Fair 7-Arm Matrix (strictly disjoint holdout_seeds=[101, 202, 303, 404, 505], G5 clean):
  1. Vanilla_FullBuf_SAC      : full 100k replay buffer standard SAC
  2. SlidingWindow_LN_SAC     : 20k FIFO sliding window SAC (Veto-1)
  3. SWD_AgeDecay_ICLR26      : ICLR 2026 age-based sample weight decay
  4. AES_ScalarEntropy_ICML26 : ICML 2026 variation-aware scalar entropy scheduling
  5. Diag_Pullback_Veto1      : diagonal-only pullback ablation (tests off-diagonal structure)
  6. Ours_Pullback_NoCtrlEnt  : shrunk off-diagonal pullback WITHOUT water-filling entropy (2x2 ablation)
  7. Ours_Pullback_CtrlEnt    : FULL locked method (shrunk pullback + water-filling controllability entropy)

Includes:
  - Dual 3D Benchmarks: HalfCheetah-v5 (6-DoF) + Ant-v5 (8-DoF, 105D) under coupled-actuator degradation
  - Full 5-Seed G27 Stationary Zero-Shift Control (SlidingWindow vs Ours_Pullback_CtrlEnt)
  - Incremental same-GPU checkpoint resume + paired seed t-test & clustered Bootstrap 95% CI (G6/G29)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "common", _HERE.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness  # noqa: E402
import run_stage0_probe as s0  # noqa: E402
import run_stage0b_multiseed as s0b  # noqa: E402


@dataclass
class Tier1Cfg:
    tasks: tuple[tuple[str, float], ...] = (("HalfCheetah-v5", 6e-4), ("Ant-v5", 1e-4))
    holdout_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    probe_seeds_disjoint: tuple[int, ...] = (11, 22, 33)
    num_envs: int = 8
    phase_steps: int = 40_000        # 40k P1 + 40k P2 = 80k total steps per run
    warmup_steps: int = 1_500
    batch_size: int = 256
    critic_updates_per_chunk: int = 4
    eval_every: int = 8_000          # 10 checkpoints (5 P1 + 5 P2)
    eval_episodes: int = 10
    gamma: float = 0.99
    tau_target: float = 0.005
    weight_decay: float = 1e-4
    max_grad_norm: float = 10.0
    hidden_dim: int = 256
    full_buf_cap: int = 100_000
    sliding_window_cap: int = 20_000
    swd_decay_horizon: float = 35_000.0
    micro_window_cap: int = 2_048
    dyn_hidden: int = 128
    dyn_lr: float = 1e-3
    lm_lambda: float = 0.12
    shrink_beta: float = 0.50
    out_json: str = "results/nv3_06_pullback_tier1.json"


def train_tier1_run(
    task_name: str,
    arm: str,
    lr: float,
    seed: int,
    cfg: Tier1Cfg,
    eval_seeds: list[int],
    device: torch.device,
    stationary_g27: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=False)

    envs = [gym.make(task_name) for _ in range(cfg.num_envs)]
    base_phys = [s0.snapshot_base_physics(e.unwrapped.model) for e in envs]
    eval_envs = [gym.make(task_name) for _ in range(len(eval_seeds))]
    eval_base_phys = [s0.snapshot_base_physics(e.unwrapped.model) for e in eval_envs]

    s_dim = int(envs[0].observation_space.shape[0])
    a_dim = int(envs[0].action_space.shape[0])
    act_scale = float(envs[0].action_space.high[0])

    actor = s0.ActorNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q1 = s0.CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q2 = s0.CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q1_t = s0.CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q2_t = s0.CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())

    c_params = list(q1.parameters()) + list(q2.parameters())
    ct_params = list(q1_t.parameters()) + list(q2_t.parameters())
    use_fused = device.type == "cuda"
    opt_a = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=cfg.weight_decay, fused=use_fused)
    opt_c = torch.optim.AdamW(c_params, lr=lr, weight_decay=cfg.weight_decay, fused=use_fused)
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)
    target_ent = -float(a_dim)

    uses_pullback = arm in ("Diag_Pullback_Veto1", "Ours_Pullback_NoCtrlEnt", "Ours_Pullback_CtrlEnt")
    uses_ctrl_ent = arm == "Ours_Pullback_CtrlEnt"
    diag_only = arm == "Diag_Pullback_Veto1"

    dyn_probe = s0.ControlAffineDynProbe(s_dim, a_dim, cfg.dyn_hidden).to(device) if uses_pullback else None
    opt_dyn = torch.optim.AdamW(dyn_probe.parameters(), lr=cfg.dyn_lr, weight_decay=1e-4, fused=use_fused) if uses_pullback else None

    cap = cfg.full_buf_cap if arm in ("Vanilla_FullBuf_SAC", "SWD_AgeDecay_ICLR26") else cfg.sliding_window_cap
    s_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    a_buf = torch.zeros((cap, a_dim), dtype=torch.float32, device=device)
    r_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    ns_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    d_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    step_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    ptr, size = 0, 0

    ncap = cfg.micro_window_cap
    ns_s = torch.zeros((ncap, s_dim), dtype=torch.float32, device=device)
    ns_a = torch.zeros((ncap, a_dim), dtype=torch.float32, device=device)
    ns_ns = torch.zeros((ncap, s_dim), dtype=torch.float32, device=device)
    nptr, nsize = 0, 0

    cur_regime = "normal"
    C_cur = s0.build_coupling_matrix(a_dim, "normal")
    for e_i, bp in zip(envs, base_phys):
        s0.apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)
    obs = np.stack([np.asarray(e.reset(seed=seed + i * 31)[0], dtype=np.float32) for i, e in enumerate(envs)], axis=0)
    rng_act = np.random.default_rng(seed + 777)

    total_steps = cfg.phase_steps if stationary_g27 else 2 * cfg.phase_steps
    n_iters = total_steps // cfg.num_envs
    checkpoints, last_diag = [], {}
    tr_ema, td_err_ema, td_base_ema = 0.0, 1.0, 1.0
    dead_stds, ok_stds = [], []

    for it in range(1, n_iters + 1):
        env_step = it * cfg.num_envs
        if not stationary_g27 and env_step > cfg.phase_steps and cur_regime == "normal":
            cur_regime = "shifted"
            C_cur = s0.build_coupling_matrix(a_dim, "shifted")
            for e_i, bp in zip(envs, base_phys):
                s0.apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)

        if env_step <= cfg.warmup_steps:
            acts = rng_act.uniform(-1.0, 1.0, size=(cfg.num_envs, a_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                a_t, _, _, std_t = s0b.sample_per_dim_logprob(actor, torch.from_numpy(obs).to(device))
            acts = a_t.cpu().numpy()
            if cur_regime == "shifted" and (it % 100 == 0):
                sn = std_t.cpu().numpy()
                dead_stds.append(float(sn[:, :2].mean()))
                ok_stds.append(float(sn[:, -2:].mean()))

        phys_acts = np.clip(acts @ C_cur.T, -1.0, 1.0) * act_scale
        rews = np.empty(cfg.num_envs, dtype=np.float32)
        terms = np.empty(cfg.num_envs, dtype=np.float32)
        real_nobs = np.empty((cfg.num_envs, s_dim), dtype=np.float32)
        next_obs = np.empty((cfg.num_envs, s_dim), dtype=np.float32)
        for e_i, env_i in enumerate(envs):
            no, r_i, term_i, trunc_i, _ = env_i.step(phys_acts[e_i])
            no = np.asarray(no, dtype=np.float32)
            rews[e_i] = float(r_i); terms[e_i] = 1.0 if term_i else 0.0; real_nobs[e_i] = no
            if term_i or trunc_i:
                ro, _ = env_i.reset()
                next_obs[e_i] = np.asarray(ro, dtype=np.float32)
            else:
                next_obs[e_i] = no

        t_obs, t_act, t_rew = torch.from_numpy(obs).to(device), torch.from_numpy(acts).to(device), torch.from_numpy(rews).to(device)
        t_nobs, t_term = torch.from_numpy(real_nobs).to(device), torch.from_numpy(terms).to(device)

        nend = nptr + cfg.num_envs
        ns_s[nptr:nend].copy_(t_obs); ns_a[nptr:nend].copy_(t_act); ns_ns[nptr:nend].copy_(t_nobs)
        nptr = nend % ncap; nsize = min(nsize + cfg.num_envs, ncap)

        end = ptr + cfg.num_envs
        if end <= cap:
            s_buf[ptr:end].copy_(t_obs); a_buf[ptr:end].copy_(t_act); r_buf[ptr:end].copy_(t_rew)
            ns_buf[ptr:end].copy_(t_nobs); d_buf[ptr:end].copy_(t_term); step_buf[ptr:end].fill_(float(env_step))
        else:
            k1 = cap - ptr; k2 = cfg.num_envs - k1
            s_buf[ptr:].copy_(t_obs[:k1]); s_buf[:k2].copy_(t_obs[k1:])
            a_buf[ptr:].copy_(t_act[:k1]); a_buf[:k2].copy_(t_act[k1:])
            r_buf[ptr:].copy_(t_rew[:k1]); r_buf[:k2].copy_(t_rew[k1:])
            ns_buf[ptr:].copy_(t_nobs[:k1]); ns_buf[:k2].copy_(t_nobs[k1:])
            d_buf[ptr:].copy_(t_term[:k1]); d_buf[:k2].copy_(t_term[k1:])
            step_buf[ptr:].fill_(float(env_step)); step_buf[:k2].fill_(float(env_step))
        ptr = end % cap; size = min(size + cfg.num_envs, cap); obs = next_obs

        active_f = None
        if uses_pullback and nsize >= 256:
            with torch.no_grad():
                ds_std_raw = (ns_ns[:nsize] - ns_s[:nsize]).std(dim=0)
                active_mask = ds_std_raw > 1e-3
                if not active_mask.any():
                    active_mask = torch.ones(s_dim, dtype=torch.bool, device=device)
                active_f = active_mask.float()
                act_denom = active_f.sum().clamp_min(1.0)
                ds_std = ds_std_raw.clamp_min(0.05)
            didx = torch.randint(0, nsize, (256,), device=device)
            f0_p, B_p = dyn_probe.forward_affine(ns_s[didx])
            pred_ds = f0_p + torch.bmm(B_p, ns_a[didx].unsqueeze(-1)).squeeze(-1)
            targ_ds = (ns_ns[didx] - ns_s[didx]) / ds_std
            loss_dyn = ((pred_ds - targ_ds).pow(2) * active_f).sum(dim=-1).mean() / act_denom
            opt_dyn.zero_grad(set_to_none=True); loss_dyn.backward()
            nn.utils.clip_grad_norm_(dyn_probe.parameters(), 5.0); opt_dyn.step()

        if env_step >= cfg.warmup_steps and size >= cfg.batch_size:
            base_alpha = log_alpha.exp().detach()
            eff_alpha = base_alpha * min(4.0, math.sqrt(max(1.0, td_err_ema / max(td_base_ema, 1e-3)))) if arm == "AES_ScalarEntropy_ICML26" else base_alpha

            for u in range(cfg.critic_updates_per_chunk):
                idx = torch.randint(0, size, (cfg.batch_size,), device=device)
                sb, ab, rb, nsb, db = s_buf[idx], a_buf[idx], r_buf[idx], ns_buf[idx], d_buf[idx]

                with torch.no_grad():
                    na, nlp_dim, _, _ = s0b.sample_per_dim_logprob(actor, nsb)
                    y = rb + cfg.gamma * (1.0 - db) * (torch.minimum(q1_t(nsb, na), q2_t(nsb, na)) - eff_alpha * nlp_dim.sum(dim=-1))
                c1, c2 = q1(sb, ab), q2(sb, ab)
                if arm == "SWD_AgeDecay_ICLR26":
                    age = (float(env_step) - step_buf[idx]).clamp_min(0.0)
                    w_swd = (1.0 - age / cfg.swd_decay_horizon).clamp_min(0.05)
                    w_swd = w_swd / w_swd.mean().clamp_min(1e-6)
                    loss_c = (w_swd * ((c1 - y).pow(2) + (c2 - y).pow(2))).mean()
                else:
                    loss_c = F.mse_loss(c1, y) + F.mse_loss(c2, y)

                if u == 0 and arm == "AES_ScalarEntropy_ICML26":
                    cur_td = float((c1 - y).abs().mean().item())
                    td_err_ema = 0.90 * td_err_ema + 0.10 * cur_td
                    td_base_ema = 0.995 * td_base_ema + 0.005 * cur_td

                opt_c.zero_grad(set_to_none=True); loss_c.backward()
                nn.utils.clip_grad_norm_(c_params, cfg.max_grad_norm); opt_c.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ct_params, c_params, cfg.tau_target)

                a_pi, lp_dim, _, _ = s0b.sample_per_dim_logprob(actor, sb)
                if uses_pullback and active_f is not None and env_step >= cfg.warmup_steps + 500:
                    with torch.no_grad():
                        _, B_b = dyn_probe.forward_affine(sb)
                        P_LM, w_ctrl, tr_ema, last_diag = s0b.compute_shrunk_pullback(
                            B_b, active_f, tr_ema, cfg.lm_lambda, cfg.shrink_beta, diag_only=diag_only
                        )
                    a_det = a_pi.detach().requires_grad_(True)
                    grad_a_q = torch.autograd.grad(torch.minimum(q1(sb, a_det), q2(sb, a_det)).sum(), a_det)[0]
                    precond_grad = torch.bmm(P_LM, grad_a_q.unsqueeze(-1)).squeeze(-1).detach()
                    q_surr = (precond_grad * a_pi).sum(dim=-1).mean()
                    lp_use = (w_ctrl.detach() * lp_dim).sum(dim=-1) if uses_ctrl_ent else lp_dim.sum(dim=-1)
                    loss_a = -q_surr + (eff_alpha * lp_use).mean()
                    loss_alpha = -(log_alpha * (lp_use.detach() + target_ent)).mean()
                else:
                    lp_sum = lp_dim.sum(dim=-1)
                    loss_a = (eff_alpha * lp_sum - torch.minimum(q1(sb, a_pi), q2(sb, a_pi))).mean()
                    loss_alpha = -(log_alpha * (lp_sum.detach() + target_ent)).mean()

                opt_a.zero_grad(set_to_none=True); loss_a.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm); opt_a.step()
                opt_alpha.zero_grad(set_to_none=True); loss_alpha.backward(); opt_alpha.step()

        if env_step % cfg.eval_every == 0:
            ev_ret = s0.evaluate_policy(eval_envs, eval_base_phys, actor, cur_regime, C_cur, eval_seeds, act_scale, device)
            checkpoints.append({"step": env_step, "phase": 1 if (stationary_g27 or env_step <= cfg.phase_steps) else 2, "mean_ret": ev_ret})

    for e in envs + eval_envs:
        e.close()
    p1 = [c["mean_ret"] for c in checkpoints if c["phase"] == 1]
    p2 = [c["mean_ret"] for c in checkpoints if c["phase"] == 2]
    return {
        "task": task_name, "arm": arm, "stationary_g27": stationary_g27, "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "p1_auc": round(float(np.mean(p1)), 2) if p1 else 0.0,
        "p2_shift_auc": round(float(np.mean(p2)), 2) if p2 else 0.0,
        "p2_final": round(float(p2[-1]), 2) if p2 else (round(float(p1[-1]), 2) if p1 else 0.0),
        "std_dead_ok": [round(float(np.mean(dead_stds)), 3) if dead_stds else None, round(float(np.mean(ok_stds)), 3) if ok_stds else None],
        "diag": last_diag,
        "curve": [c["mean_ret"] for c in checkpoints],
    }


def paired_stats(ours_runs: list[dict], base_runs: list[dict], key: str) -> dict[str, Any]:
    o = np.array([r[key] for r in ours_runs], dtype=np.float64)
    b = np.array([r[key] for r in base_runs], dtype=np.float64)
    d = o - b
    n_s = len(d)
    t_st, p_v = (stats.ttest_rel(o, b) if (n_s > 1 and np.std(d, ddof=1) > 1e-12) else (0.0, 1.0))
    rng = np.random.default_rng(202706)
    boots = np.array([float(np.mean(d[rng.integers(0, n_s, size=n_s)])) for _ in range(5000)])
    return {
        "ours_mean": round(float(np.mean(o)), 2),
        "base_mean": round(float(np.mean(b)), 2),
        "diff_mean": round(float(np.mean(d)), 2),
        "rel_pct": round(100.0 * float(np.mean(d)) / max(abs(float(np.mean(b))), 1e-6), 2),
        "seed_wins": int(np.sum(d > 0)),
        "n_seeds": n_s,
        "paired_t": round(float(t_st), 3),
        "paired_p": round(float(p_v), 5),
        "boot_ci95": [round(float(np.quantile(boots, 0.025)), 2), round(float(np.quantile(boots, 0.975)), 2)],
    }


def main() -> None:
    cfg = Tier1Cfg()
    fp32 = tier1_harness.enforce_strict_fp32(seed=cfg.holdout_seeds[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_seeds = [90_000 + k for k in range(cfg.eval_episodes)]
    assert len(set(eval_seeds)) == cfg.eval_episodes
    assert set(cfg.holdout_seeds).isdisjoint(set(cfg.probe_seeds_disjoint)), "G5 violation"

    arms = [
        "Vanilla_FullBuf_SAC",
        "SlidingWindow_LN_SAC",
        "SWD_AgeDecay_ICLR26",
        "AES_ScalarEntropy_ICML26",
        "Diag_Pullback_Veto1",
        "Ours_Pullback_NoCtrlEnt",
        "Ours_Pullback_CtrlEnt",
    ]
    out_path = Path(cfg.out_json)
    ckpt_path = out_path.with_name("nv3_06_pullback_tier1_ckpt.json")
    gpu_name = fp32["gpu_name"]

    # 10s Pre-flight Assertions (t0 leakage + 5-key arm parity)
    t0_checks = {}
    for task_name, _ in cfg.tasks:
        pe = gym.make(task_name)
        bp = s0.snapshot_base_physics(pe.unwrapped.model)
        s0.apply_physics_regime(pe.unwrapped.model, bp, "normal")
        o0, _ = pe.reset(seed=99999)
        s0.apply_physics_regime(pe.unwrapped.model, bp, "shifted")
        o1, _ = pe.reset(seed=99999)
        s_dim, a_dim = int(pe.observation_space.shape[0]), int(pe.action_space.shape[0])
        pe.close()
        t0_checks[task_name] = tier1_harness.assert_zero_t0_leakage({"normal": o0, "shifted": o1}, atol=1e-6)
        tier1_harness.assert_arm_parity({
            a: {"action_dim": a_dim, "obs_dim": s_dim, "max_steps": 1000, "action_limit": 1.0, "control_hz": 20.0}
            for a in arms
        })
    print(f"[NV3-06 TIER-1] GPU={gpu_name} | FP32 strict | 10s assertions PASSED | seeds={cfg.holdout_seeds}", flush=True)

    ckpt_data: dict[str, Any] = {}
    if ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ck.get("gpu_name") == gpu_name:
            ckpt_data = ck.get("runs", {})
            print(f"[RESUME] loaded same-GPU ckpt ({gpu_name})", flush=True)

    report: dict[str, Any] = {
        "idea_id": "NV3-06",
        "short_name": "PULLBACK-SAC",
        "locked_main_arm": "Ours_Pullback_CtrlEnt",
        "gpu_name": gpu_name,
        "config": asdict(cfg),
        "t0_leakage_checks": t0_checks,
        "tasks": {},
        "g27_stationary": {},
    }
    t_all = time.perf_counter()

    for task_name, lr in cfg.tasks:
        print(f"\n=== TIER-1 TASK: {task_name} (lr={lr:.0e}) ===", flush=True)
        runs_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        tck = ckpt_data.setdefault(task_name, {})
        for seed in cfg.holdout_seeds:
            for arm in arms:
                ck_k = f"s{seed}__{arm}"
                if ck_k in tck:
                    r = tck[ck_k]
                else:
                    r = train_tier1_run(task_name, arm, lr, seed, cfg, eval_seeds, device, stationary_g27=False)
                    tck[ck_k] = r
                    tier1_harness.atomic_write_json_no_bom(ckpt_path, {"gpu_name": gpu_name, "runs": ckpt_data})
                runs_by_arm[arm].append(r)
                print(
                    f"  [{task_name:14s}] s={seed} {arm:24s} | P1={r['p1_auc']:6.1f} | P2={r['p2_shift_auc']:6.1f} (Fin={r['p2_final']:6.1f}) "
                    f"| std={r['std_dead_ok']} ({r['elapsed_s']}s)",
                    flush=True,
                )

        summ = {
            a: {
                "p1_mean": round(float(np.mean([x["p1_auc"] for x in rs])), 2),
                "p2_mean": round(float(np.mean([x["p2_shift_auc"] for x in rs])), 2),
                "p2_std": round(float(np.std([x["p2_shift_auc"] for x in rs], ddof=1)), 2),
                "p2_final_mean": round(float(np.mean([x["p2_final"] for x in rs])), 2),
                "elapsed_mean_s": round(float(np.mean([x["elapsed_s"] for x in rs])), 1),
            }
            for a, rs in runs_by_arm.items()
        }
        comps = {f"Ours_vs_{b}": paired_stats(runs_by_arm["Ours_Pullback_CtrlEnt"], runs_by_arm[b], "p2_shift_auc") for b in arms[:-1]}
        best_ext = max(arms[:4], key=lambda a: summ[a]["p2_mean"])
        net_ext_pct = comps[f"Ours_vs_{best_ext}"]["rel_pct"]
        print(f"  >>> [{task_name} 5-SEED SUMMARY] Ours={summ['Ours_Pullback_CtrlEnt']['p2_mean']} vs BestExt({best_ext})={summ[best_ext]['p2_mean']} ({net_ext_pct:+.2f}%) | vs DiagPB={comps['Ours_vs_Diag_Pullback_Veto1']['rel_pct']:+.2f}%", flush=True)
        report["tasks"][task_name] = {"lr": lr, "summary": summ, "best_external_arm": best_ext, "net_vs_best_ext_pct": net_ext_pct, "comparisons": comps, "runs": runs_by_arm}
        tier1_harness.atomic_write_json_no_bom(out_path, report)

    # Full 5-Seed G27 Stationary Zero-Shift Control
    for task_name, lr in cfg.tasks:
        print(f"\n=== G27 STATIONARY 5-SEED: {task_name} ===", flush=True)
        g27_arms = ["SlidingWindow_LN_SAC", "Ours_Pullback_CtrlEnt"]
        g27_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in g27_arms}
        gck = ckpt_data.setdefault(f"g27_{task_name}", {})
        for seed in cfg.holdout_seeds:
            for arm in g27_arms:
                ck_k = f"s{seed}__{arm}"
                if ck_k in gck:
                    r = gck[ck_k]
                else:
                    r = train_tier1_run(task_name, arm, lr, seed, cfg, eval_seeds, device, stationary_g27=True)
                    gck[ck_k] = r
                    tier1_harness.atomic_write_json_no_bom(ckpt_path, {"gpu_name": gpu_name, "runs": ckpt_data})
                g27_runs[arm].append(r)
                print(f"  [G27 {task_name:14s}] s={seed} {arm:24s} | P1={r['p1_auc']:6.1f} ({r['elapsed_s']}s)", flush=True)
        report["g27_stationary"][task_name] = {
            "comparison": paired_stats(g27_runs["Ours_Pullback_CtrlEnt"], g27_runs["SlidingWindow_LN_SAC"], "p1_auc"),
            "runs": g27_runs,
        }
        tier1_harness.atomic_write_json_no_bom(out_path, report)

    report["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    tier1_harness.atomic_write_json_no_bom(out_path, report)
    print(f"\n[NV3-06 TIER-1 DONE] total={report['total_elapsed_s']}s saved={out_path}", flush=True)


if __name__ == "__main__":
    main()
