#!/usr/bin/env python3
"""
Targeted Phase 0 Convergence + Oracle W2 Floor Diagnostic for AR108-07 (CocycleFlow-WM).

Tests two concrete hypotheses from phase0_results.json (Seed 101):
  H1 (Shortcut L_SC lag): Does increasing L_SC weight (0.35 -> 1.0) & steps (2500 -> 6000) close the
      2-NFE vs 10-NFE ForkRec gap (51.7% -> 70.6% -> >=95%)?
  H2 (Finite-sample M=64 bimodal W2 oracle floor): What is the exact Oracle_ExactSim W2 floor at M=64
      vs M=256 on the identical fork queries (comparing CocycleFlow_WM_SymHalf vs Veto1d_DetSemigroup_L2)?
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
for _p in (str(_REPO_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase0_contact_fork_microscope as p0


def train_arm_tuned(
    arm_name: str,
    buf: p0.TrajectoryBuffer,
    device: torch.device,
    seed: int,
    steps: int = 6000,
    bsz_total: int = 1024,
    lr: float = 1.2e-3,
    sc_weight: float = 1.0,
    wall_clock_cap_s: float | None = None,
) -> tuple[p0.CocycleFlowNet, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    is_det = arm_name == "Veto1d_DetSemigroup_L2"
    uses_ck = arm_name in ("CocycleFlow_WM_SymHalf", "Veto1d_DetSemigroup_L2")
    data_horizons = p0.DYADIC_HORIZONS
    data_probs = (0.36, 0.16, 0.16, 0.16, 0.16)

    model = p0.CocycleFlowNet(4, 2, 16, d_model=96, hidden=192, depth=3, deterministic=is_det).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    ema_params, model_params = list(ema_model.parameters()), list(model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    max_steps = int(steps * 2) if wall_clock_cap_s is not None else steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    b_flow_total = (bsz_total * 3) // 4
    b_data_ck = bsz_total // 2
    b_ck = bsz_total // 4
    b_sc = bsz_total // 4

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    actual_steps = 0

    for step in range(max_steps):
        if wall_clock_cap_s is not None and step > 0 and (step % 25 == 0):
            torch.cuda.synchronize(device)
            if (time.perf_counter() - t_start) >= wall_clock_cap_s:
                break
        opt.zero_grad(set_to_none=True)
        frac = min(float(step) / float(steps), 1.0)
        if not uses_ck or frac < 0.05:
            ck_deltas: tuple[int, ...] = ()
        elif frac < 0.08:
            ck_deltas = (2,)
        elif frac < 0.11:
            ck_deltas = (2, 4)
        elif frac < 0.14:
            ck_deltas = (2, 4, 8)
        else:
            ck_deltas = (2, 4, 8, 16)

        if ck_deltas:
            z_t_d, a_d, del_d, z_next_d = buf.sample_factual(b_data_ck, data_horizons, data_probs)
            z0_ck, _a1, _d1, z_mid_real, a2_pad, d2_ck, a_stitch, deltas_ck = buf.sample_ck_pairs(
                b_ck, ck_deltas, split_mode="sym_half"
            )
            with torch.no_grad():
                if is_det:
                    z_end_ck = ema_model.sample_jump(z_mid_real, a2_pad, d2_ck, nfe=1)
                else:
                    # Clean 4-NFE d=0 ODE EMA target
                    z_end_ck = ema_model.sample_jump(z_mid_real, a2_pad, d2_ck, nfe=4, use_d0_ode=True)
            z_t_all = torch.cat([z_t_d, z0_ck], dim=0)
            a_all = torch.cat([a_d, a_stitch], dim=0)
            del_all = torch.cat([del_d, deltas_ck], dim=0)
            z_tgt_all = torch.cat([z_next_d, z_end_ck], dim=0)
        else:
            z_t_all, a_all, del_all, z_tgt_all = buf.sample_factual(b_flow_total, data_horizons, data_probs)

        if is_det:
            zeros = torch.zeros_like(z_t_all)
            t0 = torch.zeros(b_flow_total, device=device, dtype=torch.float32)
            d1_one = torch.ones(b_flow_total, device=device, dtype=torch.float32)
            pred = model(zeros, t0, d1_one, z_t_all, a_all, del_all)
            total_loss = F.mse_loss(pred, z_tgt_all)
        else:
            eps = torch.randn_like(z_tgt_all)
            tau = torch.rand(b_flow_total, device=device, dtype=torch.float32)
            y_tau = (1.0 - tau.unsqueeze(-1)) * eps + tau.unsqueeze(-1) * z_tgt_all
            d0 = torch.zeros(b_flow_total, device=device, dtype=torch.float32)
            v_pred = model(y_tau, tau, d0, z_t_all, a_all, del_all)
            loss_fm = F.mse_loss(v_pred, z_tgt_all - eps)

            if ck_deltas:
                h_sc = b_sc // 2
                z_sc = torch.cat([z_t_all[:h_sc], z_t_all[b_data_ck : b_data_ck + h_sc]], dim=0)
                a_sc = torch.cat([a_all[:h_sc], a_all[b_data_ck : b_data_ck + h_sc]], dim=0)
                d_sc = torch.cat([del_all[:h_sc], del_all[b_data_ck : b_data_ck + h_sc]], dim=0)
                zt_sc = torch.cat([z_tgt_all[:h_sc], z_tgt_all[b_data_ck : b_data_ck + h_sc]], dim=0)
            else:
                z_sc, a_sc, d_sc, zt_sc = z_t_all[:b_sc], a_all[:b_sc], del_all[:b_sc], z_tgt_all[:b_sc]
            loss_sc = p0.compute_shortcut_loss(model, ema_model, z_sc, a_sc, d_sc, zt_sc)
            total_loss = loss_fm + sc_weight * loss_sc

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if step < steps:
            sched.step()
        p0.update_ema(ema_params, model_params, decay=0.992)
        actual_steps += 1

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t_start
    return ema_model, {"steps": actual_steps, "train_wall_clock_s": wall_s}


def main() -> int:
    p0.enforce_strict_fp32(101, deterministic=True)
    device = torch.device("cuda:0")
    env = p0.StochasticContactForkEnv(p0.ForkEnvConfig())
    states_tr, actions_tr = env.generate_dataset(4000, 48, 101 * 100 + 1, policy="open_loop_correlated", p_keep=0.98)
    buf = p0.TrajectoryBuffer(states_tr, actions_tr, device=device)
    eval_suites = p0.build_eval_suites(env, eval_seed=101 * 1000 + 7)

    # 1. Measure exact Oracle_ExactSim floor at M=64 and M=256 on fork queries!
    rng_or = np.random.default_rng(4242)
    oracle_res: dict[str, Any] = {}
    for fk in ("factual_fork_H8", "cf_fork_H8", "factual_fork_H16", "cf_fork_H16"):
        sd = eval_suites[fk]
        draw2, _ = env.rollout_exact_mc(sd["z0"], sd["actions"], n_mc=256, rng=rng_or)
        r64 = p0.evaluate_fork_queries(draw2[:, :64], sd["gt"], sd["fork_signs"])
        r256 = p0.evaluate_fork_queries(draw2, sd["gt"], sd["fork_signs"])
        oracle_res[fk] = {"M64": r64, "M256": r256}
        print(
            f"[ORACLE {fk:16s}] M64: rec={r64['branch_recall_pct']:5.1f}% w2_4d={r64['w2_4d']:.3f} w2_pos={r64['w2_pos']:.3f} ghost={r64['ghost_mean_rate_pct']:4.1f}% | "
            f"M256: rec={r256['branch_recall_pct']:5.1f}% w2_4d={r256['w2_4d']:.3f} w2_pos={r256['w2_pos']:.3f}",
            flush=True,
        )

    # 2. Train CocycleFlow_WM_SymHalf (6000st, sc_w=1.0), Veto1b_EqWallClock, Veto1d_DetSemigroup_L2
    results: dict[str, Any] = {"oracle": oracle_res, "arms": {}}
    ours_wall = 0.0
    for arm in ("CocycleFlow_WM_SymHalf", "Veto1b_EqWallClock", "Veto1d_DetSemigroup_L2"):
        if arm == "Veto1b_EqWallClock":
            m, tr = train_arm_tuned("Veto1b_DirectMultiHorizon_FM", buf, device, 101 * 31 + 2, steps=6000, sc_weight=1.0, wall_clock_cap_s=ours_wall)
        else:
            m, tr = train_arm_tuned(arm, buf, device, 101 * 31 + (1 if "Sym" in arm else 6), steps=6000, sc_weight=1.0)
            if arm == "CocycleFlow_WM_SymHalf":
                ours_wall = tr["train_wall_clock_s"]

        is_det = arm == "Veto1d_DetSemigroup_L2"
        specs = [(1, False)] if is_det else [(2, False), (4, False), (4, True), (10, True)]
        arm_out: dict[str, Any] = {"train": tr, "eval": {}}
        for nfe, d0_ode in specs:
            tag = f"nfe{nfe}_{'d0' if d0_ode else 'sc'}"
            sub: dict[str, Any] = {}
            for sk in ("factual_H16", "cf_reversal_H16", "cf_turn90_H16", "factual_fork_H8", "cf_fork_H8", "factual_fork_H16", "cf_fork_H16"):
                sd = eval_suites[sk]
                nmc = 256 if "fork" in sk else 64
                preds = p0.predict_model_samples(m, buf, sd["z0"], sd["actions"], sd["delta"], nmc, nfe, False, device, 101 + nfe, use_d0_ode=d0_ode)
                sub[sk] = (
                    p0.evaluate_fork_queries(preds, sd["gt"], sd["fork_signs"])
                    if "fork" in sk
                    else p0.evaluate_distribution_batch(preds, sd["gt"])
                )
            arm_out["eval"][tag] = sub
            print(
                f"  [{arm:24s} {tag:8s}] ({tr['train_wall_clock_s']:5.1f}s, {tr['steps']}st) | "
                f"fac16={sub['factual_H16']['w2_4d']:.3f} cfRev16={sub['cf_reversal_H16']['w2_4d']:.3f} | "
                f"facF16={sub['factual_fork_H16']['branch_recall_pct']:5.1f}%(w2={sub['factual_fork_H16']['w2_4d']:.2f},pos={sub['factual_fork_H16']['w2_pos']:.2f}) "
                f"cfF16={sub['cf_fork_H16']['branch_recall_pct']:5.1f}%(w2={sub['cf_fork_H16']['w2_4d']:.2f},pos={sub['cf_fork_H16']['w2_pos']:.2f})",
                flush=True,
            )
        results["arms"][arm] = arm_out

    out_path = "/root/qll/ar-exp/AR108-07/phase0_diag_convergence_results.json"
    p0.atomic_write_json_no_bom(out_path, results)
    print(f"[DIAG DONE] Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
