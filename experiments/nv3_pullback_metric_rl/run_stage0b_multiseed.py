#!/usr/bin/env python3
"""
NV3-06 (PULLBACK-SAC v2) Multi-Seed Dual-Env Stage-0b Validation (Strict FP32, tier1_harness).
Fixes & Upgrades from Stage-0a probe:
  1) Exact Entropy-Conserving Water-Filling Controllability Entropy:
       w_j(s) = d_a * (g_j/(g_j+lam)) / sum_m (g_m/(g_m+lam))  (sum_j w_j == d_a ALWAYS!)
       H_ctrl = -sum_j w_j(s) * log pi_j(a_j|s)
     Eliminates log_alpha explosion under tanh saturation while strictly preserving G27 invariance
     (w_j == 1 in nominal regime) and redirecting exploration away from dead actuators (g_j -> 0)!
  2) Ledoit-Wolf Diagonal Shrinkage (beta=0.5) on G(s) for low-variance non-diagonal preconditioning.
  3) Multi-Seed (probe_seeds=[11, 22, 33], strictly disjoint from holdout [101..505]) across BOTH
     HalfCheetah-v5 (6-DoF) and Ant-v5 (8-DoF) to ruthlessly test against single-seed mirage!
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

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "common", _HERE.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness  # noqa: E402
import run_stage0_probe as s0  # noqa: E402


@dataclass
class MultiSeedCfg:
    tasks: tuple[tuple[str, float], ...] = (("HalfCheetah-v5", 6e-4), ("Ant-v5", 1e-4))
    probe_seeds: tuple[int, ...] = (11, 22, 33)
    tier1_holdout_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    num_envs: int = 8
    phase_steps: int = 35_000
    warmup_steps: int = 1_500
    batch_size: int = 256
    critic_updates_per_chunk: int = 4
    eval_every: int = 7_000
    eval_episodes: int = 8
    gamma: float = 0.99
    tau_target: float = 0.005
    weight_decay: float = 1e-4
    max_grad_norm: float = 10.0
    hidden_dim: int = 256
    sliding_window_cap: int = 20_000
    micro_window_cap: int = 2_048
    dyn_hidden: int = 128
    dyn_lr: float = 1e-3
    lm_lambda: float = 0.12
    shrink_beta: float = 0.50
    out_json: str = "results/nv3_06_stage0b_multiseed.json"


def sample_per_dim_logprob(actor: s0.ActorNet, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mu, ls = actor.forward_params(s)
    std = ls.exp()
    z = mu + std * torch.randn_like(mu)
    a = torch.tanh(z)
    lp_dim = (
        -0.5 * ((z - mu) / std).pow(2)
        - ls
        - 0.5 * math.log(2.0 * math.pi)
        - torch.log((1.0 - a.pow(2)).clamp_min(1e-6))
    )  # [B, a_dim]
    return a, lp_dim, torch.tanh(mu), std


def compute_shrunk_pullback(
    B: torch.Tensor,
    active_f: torch.Tensor,
    tr_ema: float,
    lam: float,
    shrink_beta: float,
    diag_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float, dict[str, float]]:
    a_dim = B.shape[-1]
    Bw = B * active_f.view(1, -1, 1)
    G = torch.bmm(Bw.transpose(1, 2), Bw)
    G = 0.5 * (G + G.transpose(1, 2))
    diag_G = torch.diagonal(G, dim1=-2, dim2=-1)
    if diag_only:
        G_use = torch.diag_embed(diag_G)
    else:
        G_use = (1.0 - shrink_beta) * G + shrink_beta * torch.diag_embed(diag_G)

    tr_batch = float(diag_G.sum(dim=-1).mean().item())
    new_tr_ema = tr_batch if tr_ema <= 0.0 else (0.95 * tr_ema + 0.05 * tr_batch)
    scale = float(a_dim) / max(new_tr_ema, 1e-4)
    G_tilde = G_use * scale

    evals, evecs = torch.linalg.eigh(G_tilde)
    evals = evals.clamp_min(1e-6)
    psi = (torch.sqrt(evals) * (1.0 + lam) / (evals + lam)).clamp(0.05, 2.5)
    P_LM = torch.bmm(evecs * psi.unsqueeze(1), evecs.transpose(1, 2))

    # Entropy-conserving per-dim controllability weights w_j (sum_j w_j == a_dim!)
    g_diag_norm = (diag_G * scale).clamp_min(1e-6)  # [B, a_dim]
    raw_w = g_diag_norm / (g_diag_norm + lam)
    w_ctrl = float(a_dim) * raw_w / raw_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    diag_info = {
        "g_dead": round(float(g_diag_norm[:, :2].mean().item()), 4),
        "g_ok": round(float(g_diag_norm[:, -2:].mean().item()), 4),
        "w_dead": round(float(w_ctrl[:, :2].mean().item()), 3),
        "w_ok": round(float(w_ctrl[:, -2:].mean().item()), 3),
    }
    return P_LM, w_ctrl, new_tr_ema, diag_info


def train_one(
    task_name: str,
    arm: str,
    lr: float,
    seed: int,
    cfg: MultiSeedCfg,
    eval_seeds: list[int],
    device: torch.device,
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

    uses_pullback = arm in ("Diag_Pullback_Veto1", "Ours_Pullback_CtrlEnt")
    uses_ctrl_ent = arm == "Ours_Pullback_CtrlEnt"
    diag_only = arm == "Diag_Pullback_Veto1"

    dyn_probe = s0.ControlAffineDynProbe(s_dim, a_dim, cfg.dyn_hidden).to(device) if uses_pullback else None
    opt_dyn = torch.optim.AdamW(dyn_probe.parameters(), lr=cfg.dyn_lr, weight_decay=1e-4, fused=use_fused) if uses_pullback else None

    cap = cfg.sliding_window_cap
    s_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    a_buf = torch.zeros((cap, a_dim), dtype=torch.float32, device=device)
    r_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    ns_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    d_buf = torch.zeros(cap, dtype=torch.float32, device=device)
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

    total_steps = 2 * cfg.phase_steps
    n_iters = total_steps // cfg.num_envs
    checkpoints, last_diag = [], {}
    tr_ema, td_err_ema, td_base_ema = 0.0, 1.0, 1.0
    dead_stds, ok_stds = [], []

    for it in range(1, n_iters + 1):
        env_step = it * cfg.num_envs
        if env_step > cfg.phase_steps and cur_regime == "normal":
            cur_regime = "shifted"
            C_cur = s0.build_coupling_matrix(a_dim, "shifted")
            for e_i, bp in zip(envs, base_phys):
                s0.apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)

        if env_step <= cfg.warmup_steps:
            acts = rng_act.uniform(-1.0, 1.0, size=(cfg.num_envs, a_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                a_t, _, _, std_t = sample_per_dim_logprob(actor, torch.from_numpy(obs).to(device))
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
            ns_buf[ptr:end].copy_(t_nobs); d_buf[ptr:end].copy_(t_term)
        else:
            k1 = cap - ptr; k2 = cfg.num_envs - k1
            s_buf[ptr:].copy_(t_obs[:k1]); s_buf[:k2].copy_(t_obs[k1:])
            a_buf[ptr:].copy_(t_act[:k1]); a_buf[:k2].copy_(t_act[k1:])
            r_buf[ptr:].copy_(t_rew[:k1]); r_buf[:k2].copy_(t_rew[k1:])
            ns_buf[ptr:].copy_(t_nobs[:k1]); ns_buf[:k2].copy_(t_nobs[k1:])
            d_buf[ptr:].copy_(t_term[:k1]); d_buf[:k2].copy_(t_term[k1:])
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
                    na, nlp_dim, _, _ = sample_per_dim_logprob(actor, nsb)
                    y = rb + cfg.gamma * (1.0 - db) * (torch.minimum(q1_t(nsb, na), q2_t(nsb, na)) - eff_alpha * nlp_dim.sum(dim=-1))
                c1, c2 = q1(sb, ab), q2(sb, ab)
                loss_c = F.mse_loss(c1, y) + F.mse_loss(c2, y)

                if u == 0 and arm == "AES_ScalarEntropy_ICML26":
                    cur_td = float((c1 - y).abs().mean().item())
                    td_err_ema = 0.90 * td_err_ema + 0.10 * cur_td
                    td_base_ema = 0.995 * td_base_ema + 0.005 * cur_td

                opt_c.zero_grad(set_to_none=True); loss_c.backward()
                nn.utils.clip_grad_norm_(c_params, cfg.max_grad_norm); opt_c.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ct_params, c_params, cfg.tau_target)

                a_pi, lp_dim, _, _ = sample_per_dim_logprob(actor, sb)
                if uses_pullback and active_f is not None and env_step >= cfg.warmup_steps + 500:
                    with torch.no_grad():
                        _, B_b = dyn_probe.forward_affine(sb)
                        P_LM, w_ctrl, tr_ema, last_diag = compute_shrunk_pullback(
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
            checkpoints.append({"step": env_step, "phase": 1 if env_step <= cfg.phase_steps else 2, "mean_ret": ev_ret})

    for e in envs + eval_envs:
        e.close()
    p1 = [c["mean_ret"] for c in checkpoints if c["phase"] == 1]
    p2 = [c["mean_ret"] for c in checkpoints if c["phase"] == 2]
    return {
        "task": task_name, "arm": arm, "seed": seed, "elapsed_s": round(time.perf_counter() - t0, 1),
        "p1_auc": round(float(np.mean(p1)), 2), "p2_shift_auc": round(float(np.mean(p2)), 2),
        "p2_final": round(float(p2[-1]), 2),
        "std_dead_ok": [round(float(np.mean(dead_stds)), 3) if dead_stds else None, round(float(np.mean(ok_stds)), 3) if ok_stds else None],
        "diag": last_diag,
        "curve": [c["mean_ret"] for c in checkpoints],
    }


def main() -> None:
    cfg = MultiSeedCfg()
    fp32 = tier1_harness.enforce_strict_fp32(seed=cfg.probe_seeds[0], deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_seeds = [82_000 + k for k in range(cfg.eval_episodes)]
    assert set(cfg.probe_seeds).isdisjoint(set(cfg.tier1_holdout_seeds))

    arms = ["SlidingWindow_LN_SAC", "AES_ScalarEntropy_ICML26", "Diag_Pullback_Veto1", "Ours_Pullback_CtrlEnt"]
    out: dict[str, Any] = {"idea_id": "NV3-06", "gpu": fp32["gpu_name"], "tasks": {}}
    print(f"[NV3-06 STAGE-0b MULTI-SEED] GPU={fp32['gpu_name']} | seeds={cfg.probe_seeds} | arms={arms}", flush=True)

    for task_name, lr in cfg.tasks:
        print(f"\n=== TASK: {task_name} (lr={lr:.0e}) ===", flush=True)
        by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        for seed in cfg.probe_seeds:
            for arm in arms:
                r = train_one(task_name, arm, lr, seed, cfg, eval_seeds, device)
                by_arm[arm].append(r)
                print(
                    f"  [{task_name:14s}] s={seed} {arm:24s} | P1={r['p1_auc']:6.1f} | P2={r['p2_shift_auc']:6.1f} (Fin={r['p2_final']:6.1f}) "
                    f"| std={r['std_dead_ok']} | diag={r['diag']} ({r['elapsed_s']}s)",
                    flush=True,
                )
        summ = {
            a: {
                "p1_mean": round(float(np.mean([x["p1_auc"] for x in rs])), 1),
                "p2_mean": round(float(np.mean([x["p2_shift_auc"] for x in rs])), 1),
                "p2_std": round(float(np.std([x["p2_shift_auc"] for x in rs], ddof=1)), 1),
                "p2_final_mean": round(float(np.mean([x["p2_final"] for x in rs])), 1),
            }
            for a, rs in by_arm.items()
        }
        sw = summ["SlidingWindow_LN_SAC"]["p2_mean"]
        aes = summ["AES_ScalarEntropy_ICML26"]["p2_mean"]
        best_ext = max(sw, aes)
        dg = summ["Diag_Pullback_Veto1"]["p2_mean"]
        ours = summ["Ours_Pullback_CtrlEnt"]["p2_mean"]
        print(
            f"  >>> [{task_name} 3-SEED SUMMARY] SW={sw} | AES={aes} | DiagPB={dg} ({100*(dg-best_ext)/max(abs(best_ext),1):+.1f}%) "
            f"| OursCtrlEnt={ours} ({100*(ours-best_ext)/max(abs(best_ext),1):+.1f}% vs ext, {100*(ours-dg)/max(abs(dg),1):+.1f}% vs Diag)",
            flush=True,
        )
        out["tasks"][task_name] = {"summary": summ, "runs": by_arm}
        tier1_harness.atomic_write_json_no_bom(cfg.out_json, out)

    print(f"\n[NV3-06 MULTI-SEED DONE] saved={cfg.out_json}", flush=True)


if __name__ == "__main__":
    main()
