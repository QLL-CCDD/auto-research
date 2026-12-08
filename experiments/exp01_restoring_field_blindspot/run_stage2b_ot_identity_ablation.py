#!/usr/bin/env python3
"""
VAL-01 Stage 2b Targeted Ablation:
Theorem 1 Verification — Exact OT Velocity-Field Midpoint Scaling Identity
==========================================================================
验证 Stage 2 中意外发现并经第一性原理推导出的 OT Conditional Flow Matching 微分恒等式：
  对于标准 OT 直线路径 x_t = (1-t)z + t a*(s)，真实条件速度场满足：
      v*(x, t, s) = (a*(s) - x) / (1 - t)
  因此：
    1. [flow_vctrc_mid_naive] 在共享中点 x_bar_t 上直接强迫 v_θ(x_bar_t, t, s_j) - v_θ(x_bar_t, t, s_i) = Δa*
       -> 在数学上违反 OT 边界条件（真实差值为 Δa*/(1-t)），t->1 时将恢复斜率压缩 (1-t) 倍，导致闭环崩盘!
    2. [flow_vctrc_sep] 共享噪声 z，沿各自路径 x_t^i, x_t^j 施加 v_θ(x_t^j, t, s_j) - v_θ(x_t^i, t, s_i) = Δa*
       -> 严格满足 OT 恒等式 (a_j - z) - (a_i - z) = Δa*，无需 ODE 展开即可大幅救活 Flow Matching!
    3. [flow_vctrc_x1] (Theorem 1 Exact Endpoint-Projection Midpoint CTRC, Ours):
       在共享中点 x_bar_t 上对齐终点预测 a_hat_1(x, t, s) = x + (1-t) v_θ(x, t, s)：
           (1 - t) * [v_θ(x_bar_t, t, s_j) - v_θ(x_bar_t, t, s_i)] = a_j - a_i
       -> 同时满足【零 x_t 信息泄露】(s_i, s_j 共享同一 x_bar_t) 与【严格 OT 微分边界恒等式】!
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from run_stage2_velocity_ctrc import (
    ContactSlot2DEnv,
    FlowMatchingPolicy,
    SixDofPegInsertEnv,
    compute_all_offline_metrics,
    mine_horizon_convergent_pairs,
    precompute_race_and_omn_reference,
    set_seed,
)


def v_ctrc_loss_x1_midpoint(
    model: FlowMatchingPolicy,
    obs_i: torch.Tensor,
    obs_j: torch.Tensor,
    a_i: torch.Tensor,
    a_j: torch.Tensor,
) -> torch.Tensor:
    """
    Theorem 1 Exact Endpoint-Projection Shared-Midpoint v-CTRC (5 lines, 0 ODE unroll, 0 x_t leakage):
      x_bar_t = (1 - t) * z + t * 0.5 * (a_i + a_j)
      da_hat  = (1 - t) * (v_θ(x_bar_t, t, obs_j) - v_θ(x_bar_t, t, obs_i))
      loss    = MSE(da_hat, a_j - a_i)
    注：为保持梯度的数值平滑性，采用 t ~ U[0, 0.95] (避免 t=1 处 1-t=0 的零权重浪费)。
    """
    B = obs_i.shape[0]
    t = 0.95 * torch.rand(B, 1, device=obs_i.device)
    z = torch.randn_like(a_i)
    x_mid = (1.0 - t) * z + t * (0.5 * (a_i + a_j))
    dv = model.velocity(x_mid, t, obs_j) - model.velocity(x_mid, t, obs_i)
    da_hat = (1.0 - t) * dv
    return F.mse_loss(da_hat, a_j - a_i)


def run_ablation() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(__file__).resolve().parent / "results_stage2"
    out_dir.mkdir(parents=True, exist_ok=True)

    suites = [
        ("slot_2d_shortcut16", ContactSlot2DEnv(device=str(device)), 16, 45),
        ("peg_6dof_clean", SixDofPegInsertEnv(device=str(device)), 0, 55),
        ("peg_6dof_shortcut24", SixDofPegInsertEnv(device=str(device)), 24, 55),
    ]
    modes = [
        ("flow_standard",       0.0),
        ("flow_vctrc_mid_naive", 1.5),
        ("flow_vctrc_sep",      1.5),
        ("flow_vctrc_x1_ours",  1.5),
    ]
    seeds = [0, 1, 2]
    epochs = 380
    bs = 256

    print(f"[VAL-01 Stage 2b] OT Identity Ablation on {device} (3 seeds x 3 suites x 4 variants)...", flush=True)
    summary: Dict[str, Dict] = {}
    raw: Dict[str, List[Dict]] = {}

    for sname, env, sc_dim, n_tr in suites:
        raw[sname] = []
        for s in seeds:
            tr = env.collect_expert_demos(n_traj=n_tr, seed=100 + s, shortcut_dim=sc_dim)
            va = env.collect_expert_demos(n_traj=36, seed=500 + s, shortcut_dim=sc_dim)
            tr_p = mine_horizon_convergent_pairs(tr, lookahead_k=5, horizon_w=4, max_pairs=6000, seed=10 + s)
            va_p = mine_horizon_convergent_pairs(va, lookahead_k=5, horizon_w=4, max_pairs=6000, seed=20 + s)
            race_ref = precompute_race_and_omn_reference(va, action_groups=env.action_groups)

            X, Y = tr["obs"], tr["actions"]
            N = X.shape[0]
            n_pairs = tr_p["n_pairs"]

            for mname, lam in modes:
                t_m = time.time()
                set_seed(s * 100 + abs(hash(mname)) % 97)
                model = FlowMatchingPolicy(X.shape[-1], env.act_dim, hidden=192, n_steps=8).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

                for _ in range(epochs):
                    model.train()
                    perm = torch.randperm(N, device=device)
                    for st in range(0, N, bs):
                        idx = perm[st : st + bs]
                        loss = model.fm_loss(X[idx], Y[idx])
                        if lam > 0.0 and n_pairs > 0:
                            pidx = torch.randint(0, n_pairs, (min(bs, n_pairs),), device=device)
                            oi, oj = tr_p["obs_i"][pidx], tr_p["obs_j"][pidx]
                            ai, aj = tr_p["a_i"][pidx], tr_p["a_j"][pidx]
                            if mname == "flow_vctrc_mid_naive":
                                loss = loss + lam * model.v_ctrc_loss_midpoint(oi, oj, ai, aj)
                            elif mname == "flow_vctrc_sep":
                                loss = loss + lam * model.v_ctrc_loss_separate(oi, oj, ai, aj)
                            elif mname == "flow_vctrc_x1_ours":
                                loss = loss + lam * v_ctrc_loss_x1_midpoint(model, oi, oj, ai, aj)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()

                train_sec = round(time.time() - t_m, 2)
                off = compute_all_offline_metrics(model, va, va_p, race_ref, kind="flow", exec_k=4)
                sr_nom = env.evaluate(model, n_episodes=128, seed=1000 + s, shortcut_dim=sc_dim, perturbed=False, is_flow=True)
                sr_pert = env.evaluate(model, n_episodes=128, seed=2000 + s, shortcut_dim=sc_dim, perturbed=True, is_flow=True)
                raw[sname].append({
                    "seed": s,
                    "mode": mname,
                    "train_sec": train_sec,
                    "val_mse": off["val_mse"],
                    "race_exact": off["race_exact"],
                    "trs_step1": off["trs_step1"],
                    "h_trs": off["h_trs"],
                    "sr_nominal": sr_nom,
                    "sr_perturbed": sr_pert,
                })

        summary[sname] = {}
        print(f"\n>>> [{sname}] Theorem 1 OT Velocity-Field Midpoint Scaling Ablation (3 seeds):")
        print(f"  {'Variant':22s} | {'Time(s)':>7s} | {'ValMSE':>8s} | {'TRS1':>6s} | {'NomSR':>11s} | {'PertSR':>11s}")
        for mname, _ in modes:
            sub = [r for r in raw[sname] if r["mode"] == mname]
            agg = {
                "train_sec_mean": float(np.mean([r["train_sec"] for r in sub])),
                "val_mse_mean": float(np.mean([r["val_mse"] for r in sub])),
                "race_mean": float(np.mean([r["race_exact"] for r in sub])),
                "trs1_mean": float(np.mean([r["trs_step1"] for r in sub])),
                "htrs_mean": float(np.mean([r["h_trs"] for r in sub])),
                "sr_nominal_mean": float(np.mean([r["sr_nominal"] for r in sub])),
                "sr_nominal_std": float(np.std([r["sr_nominal"] for r in sub])),
                "sr_perturbed_mean": float(np.mean([r["sr_perturbed"] for r in sub])),
                "sr_perturbed_std": float(np.std([r["sr_perturbed"] for r in sub])),
            }
            summary[sname][mname] = agg
            print(
                f"  {mname:22s} | {agg['train_sec_mean']:7.2f} | {agg['val_mse_mean']:8.5f} | "
                f"{agg['trs1_mean']:6.3f} | {100*agg['sr_nominal_mean']:5.1f}±{100*agg['sr_nominal_std']:4.1f}% | "
                f"{100*agg['sr_perturbed_mean']:5.1f}±{100*agg['sr_perturbed_std']:4.1f}%",
                flush=True,
            )

    out = {"elapsed_sec": round(time.time() - t0, 2), "summary": summary, "raw": raw}
    (out_dir / "metrics_stage2b_ot_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[VAL-01 Stage 2b] Done in {out['elapsed_sec']}s -> {out_dir / 'metrics_stage2b_ot_ablation.json'}")


if __name__ == "__main__":
    run_ablation()
