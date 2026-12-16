#!/usr/bin/env python3
"""
NV4-14 (CHEB-OSCBF: Nullspace Chebyshev-Feasibility Operational Space Control Barrier Functions)
Stage-0b Single-Seed Full 8-Arm Duel on Official `robosuite` 7-DoF Franka Panda with Real MuJoCo Collision Obstacles.

Strict Auto-Research v4.2 Compliance:
- Authentic Franka Panda rated torque limits ([80, 80, 80, 80, 80, 12, 12] Nm) & rated 2.4-3.0 kg payload across ALL arms
- Ground-truth MuJoCo physical `mj_contact` collision detection (NO virtual math obstacles!)
- Strict FP32 (`enforce_strict_fp32`), zero t=0 leakage, strict 5-key `assert_arm_parity`
- Disjoint seeds: `probe_seeds=[0]` vs `tier1_holdout_seeds=[101, 202, 303, 404, 505]`
- Full 8-Arm Matrix (incorporating ALL Path A/B steelmen, Veto-1 guards, and lethal ablations):
    0) arm1_oscbf_nominal           : Stanford OSCBF (IROS 2025, 2503.06736) static posture nullspace
    1) arm2_veto1_geom_grav_null    : Path A/B Lethal Veto-1b (Khatib geometric repulsion + joint centering + gravity margin)
    2) arm3_veto1_slow_oscbf        : Anti-NV4-12 Veto-1a (constant low EE speed cap + OSCBF)
    3) arm4_xsafe_cheb_fallback     : X-Safe / Any-Body Guard (2606.22278) reactive Chebyshev-center fallback
    4) arm5_ablation_kinematic_cheb : Ablation 1 — Kinematic-only soft-min distance nullspace (drops M(q)^-1, G(q), tau_max)
    5) arm6_ablation_min_single     : Ablation 2 — Single worst-constraint margin at nominal torque (drops Chebyshev LP z*)
    6) arm7_ablation_nonsmooth_cheb : Ablation 3 — Nonsmooth hard-min Chebyshev subgradient (drops LSE smoothing beta)
    7) arm8_ours_cheb_oscbf         : Full CHEB-OSCBF (Smooth Dual Envelope-Theorem Nullspace Gradient of Chebyshev Radius)
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "common", _HERE.parent.parent / "experiments" / "common"):
    if (_cand / "tier1_harness.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness as th
from stage0a_oscbf_probe import (
    PANDA_Q_NOM,
    PANDA_TAU_MAX,
    SCENARIOS,
    build_scenario_spec,
    build_wholebody_hocbf_polytope,
    check_ground_truth_mujoco_collision,
    compile_panda_scene,
    compute_veto1_geom_grav_nullspace,
    point_to_obstacle_sdf,
    solve_chebyshev_lp,
    solve_oscbf_elastic_qp,
    update_moving_obstacles,
    verify_t0_and_parity,
)


def _eval_polytope_margins_at_z(
    A_cbf: np.ndarray,
    b_cbf: np.ndarray,
    z_fixed: np.ndarray,
    tau_max: np.ndarray,
) -> np.ndarray:
    """Evaluate all normalized signed margins s_k(q, dq; z_fixed) of the torque-CBF polytope at fixed z_fixed."""
    box_margins = np.concatenate([1.0 - z_fixed, 1.0 + z_fixed])
    if len(b_cbf) == 0:
        return box_margins
    A_s = A_cbf * tau_max[None, :]
    norms = np.maximum(np.linalg.norm(A_s, axis=1), 1e-8)
    cbf_margins = (b_cbf - A_s @ z_fixed) / norms
    return np.concatenate([cbf_margins, box_margins])


def _smooth_min(vals: np.ndarray, beta: float) -> float:
    """Numerically stable LogSumExp smooth minimum: -(1/beta) log sum exp(-beta * vals)."""
    if beta <= 0.0:
        return float(np.min(vals))
    m = float(np.min(vals))
    shifted = -beta * (vals - m)
    return float(m - (1.0 / beta) * np.log(np.sum(np.exp(np.clip(shifted, -60.0, 0.0)))))


def compute_nullspace_orthonormal_basis(J_ee: np.ndarray) -> np.ndarray:
    """Compute a 4D orthonormal basis V_null (7 x 4) spanning ker(J_ee) via SVD."""
    _, _, vt = np.linalg.svd(J_ee, full_matrices=True)
    return vt[3:, :].T.copy()  # shape (7, 4)


def compute_cheb_envelope_nullspace_torque(
    model: Any,
    data: Any,
    data_tmp: Any,
    meta: dict[str, Any],
    dyn: dict[str, Any],
    tau_max: np.ndarray,
    mode: str = "ours_smooth",
    z_override: np.ndarray | None = None,
    beta_lse: float = 14.0,
    eps_q: float = 4e-3,
    k_gain: float = 42.0,
) -> tuple[np.ndarray, float]:
    """
    Compute proactive nullspace feasibility-expansion torque via Envelope Theorem along the 4D nullspace basis:
      1) Solve ONE Chebyshev LP at current (q, dq) -> exact center z* and radius r_feas (for `ours_smooth` / `nonsmooth`).
      2) Evaluate smooth (or hard) polytope margin along +/- eps_q along the 4 nullspace basis vectors V_null (7 x 4)
         holding z* fixed (Danskin / Envelope Theorem -> ZERO extra LP solves! Includes exact dM^-1/dq, dG/dq, dJ/dq!).
      3) Reconstruct nullspace configuration gradient grad_null = V_null @ d_r_null and project via dynamically
         consistent nullspace N(q)^T so end-effector tracking has ZERO distortion (J_ee M^-1 N^T tau_null == 0).
    Also supports exact ablations:
      - `ours_smooth`   : Full CHEB-OSCBF (Chebyshev LP z* + smooth LSE beta=14.0 + full M^-1/G/tau_max dynamics)
      - `nonsmooth`     : Hard-min Chebyshev subgradient (beta=0.0, tests smoothing anti-chatter value)
      - `min_single`    : Drops Chebyshev LP z*, evaluates single worst margin at z_fixed = clip(tau_task/tau_max)
      - `kinematic_only`: Drops M^-1/G/tau_max dynamics, evaluates pure geometric obstacle+joint clearance soft-min
    """
    import mujoco

    qpos_idx = meta["qpos_idx"]
    qvel_idx = meta["qvel_idx"]
    q0 = dyn["q"]
    dq0 = dyn["dq"]

    if mode in ("ours_smooth", "nonsmooth"):
        r_feas, tau_cheb = solve_chebyshev_lp(dyn["A_cbf"], dyn["b_cbf"], tau_max)
        z_star = np.clip(tau_cheb / tau_max, -1.0, 1.0)
        beta = beta_lse if mode == "ours_smooth" else 0.0
    elif mode == "min_single":
        r_feas, _ = solve_chebyshev_lp(dyn["A_cbf"], dyn["b_cbf"], tau_max)
        z_star = np.clip(z_override if z_override is not None else np.zeros(7), -1.0, 1.0)
        beta = beta_lse
    elif mode == "kinematic_only":
        r_feas, _ = solve_chebyshev_lp(dyn["A_cbf"], dyn["b_cbf"], tau_max)
        z_star = np.zeros(7, dtype=np.float64)
        beta = 25.0
    else:
        raise ValueError(f"Unknown mode: {mode}")

    V_null = compute_nullspace_orthonormal_basis(dyn["J_ee"])  # (7, 4)
    grad_null_coords = np.zeros(4, dtype=np.float64)

    def _eval_scalar_at_q(q_eval: np.ndarray) -> float:
        data_tmp.qpos[:] = data.qpos
        data_tmp.qvel[:] = data.qvel
        data_tmp.qpos[qpos_idx] = q_eval
        data_tmp.qvel[qvel_idx] = dq0
        mujoco.mj_forward(model, data_tmp)
        if mode == "kinematic_only":
            # Pure kinematic clearances (no M^-1, no G(q), no tau_max!)
            clrs = []
            for bid, _, loff, lrad in meta["link_ids"]:
                rot = data_tmp.xmat[bid].reshape(3, 3)
                pk = data_tmp.xpos[bid] + rot @ loff
                clrs.append(float(pk[2] - lrad - 0.825))
                for ob in meta["obstacles"]:
                    d_sdf, _ = point_to_obstacle_sdf(pk, ob)
                    clrs.append(float(d_sdf - lrad - 0.015))
            q_min = meta["q_min"] + 0.06
            q_max = meta["q_max"] - 0.06
            clrs.extend((q_eval - q_min).tolist())
            clrs.extend((q_max - q_eval).tolist())
            return _smooth_min(np.array(clrs, dtype=np.float64), beta=beta)
        dyn_p = build_wholebody_hocbf_polytope(model, data_tmp, meta, alpha1=10.0, alpha2=10.0)
        margins = _eval_polytope_margins_at_z(dyn_p["A_cbf"], dyn_p["b_cbf"], z_star, tau_max)
        return _smooth_min(margins, beta=beta)

    # Central finite difference along ONLY the 4 nullspace basis directions (8 fast mj_forward calls, 0 extra LPs!)
    for ell in range(4):
        v_dir = V_null[:, ell]
        val_p = _eval_scalar_at_q(q0 + eps_q * v_dir)
        val_m = _eval_scalar_at_q(q0 - eps_q * v_dir)
        grad_null_coords[ell] = (val_p - val_m) / (2.0 * eps_q)

    grad_q = V_null @ grad_null_coords
    gnorm = float(np.linalg.norm(grad_q))
    # Smoothly scale gain: stronger proactive reconfiguration when feasibility margin shrinks!
    urgency = 1.0 + 1.5 * float(np.clip(0.55 - r_feas, 0.0, 0.8))
    if gnorm > 1e-6:
        # Normalized-bounded torque push + mild joint damping & gentle centering tie-breaker
        step_dir = grad_q / max(gnorm, 0.25)
        tau_feas = np.clip(k_gain * urgency * step_dir, -32.0, 32.0)
    else:
        tau_feas = np.zeros(7, dtype=np.float64)

    # Mild posture tie-breaker only when feasibility radius is already very comfortable (r_feas > 0.50)
    w_post = float(np.clip((r_feas - 0.35) / 0.35, 0.0, 1.0)) * 5.0
    tau_null_raw = tau_feas - w_post * (q0 - PANDA_Q_NOM) - 4.5 * dq0
    return (dyn["N_T"] @ tau_null_raw), float(r_feas)


def _run_duel_episode(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    arm_name, spec, max_steps, substeps = args_tuple
    import mujoco

    scene_spec = build_scenario_spec(str(spec["scenario"]), int(spec["ep_seed"]))
    model, data, meta = compile_panda_scene(scene_spec)
    data_tmp = mujoco.MjData(model)

    tau_max = PANDA_TAU_MAX.copy()
    ee_goal = meta["ee_goal"]
    act_idx = meta["act_idx"]

    contact_viol_steps = 0
    infeas_steps = 0
    min_r_feas = 1e9
    min_goal_dist = 1e9
    reached_goal = False
    t_solve_ms = []
    ee_path_steps = max_steps

    for step in range(max_steps):
        ts0 = time.perf_counter()
        update_moving_obstacles(data, meta, float(data.time))
        mujoco.mj_forward(model, data)
        dyn = build_wholebody_hocbf_polytope(model, data, meta, alpha1=10.0, alpha2=10.0)

        err_p = ee_goal - dyn["ee_pos"]
        dist_g = float(np.linalg.norm(err_p))
        min_goal_dist = min(min_goal_dist, dist_g)
        if dist_g < 0.055:
            reached_goal = True
            ee_path_steps = step + 1

        # Industrial Panda speed (0.90 m/s < 2.0 m/s rated spec) vs Veto-1a slowness cap (0.22 m/s)
        v_max_ee = 0.22 if arm_name == "arm3_veto1_slow_oscbf" else 0.90
        v_des = err_p * 4.2
        vn = float(np.linalg.norm(v_des))
        if vn > v_max_ee:
            v_des = v_des * (v_max_ee / vn)
        x_dd_des = 18.0 * (v_des - dyn["ee_vel"])
        tau_task = dyn["J_ee"].T @ (dyn["Lambda"] @ x_dd_des) + dyn["bias7"]

        if arm_name in ("arm1_oscbf_nominal", "arm3_veto1_slow_oscbf"):
            tau_null_raw = -18.0 * (dyn["q"] - PANDA_Q_NOM) - 4.5 * dyn["dq"]
            tau_des = tau_task + dyn["N_T"] @ tau_null_raw
            r_f = 0.0
            if step % 4 == 0:
                r_f, _ = solve_chebyshev_lp(dyn["A_cbf"], dyn["b_cbf"], tau_max)
                min_r_feas = min(min_r_feas, r_f)
        elif arm_name == "arm2_veto1_geom_grav_null":
            g_null = compute_veto1_geom_grav_nullspace(model, data, meta, dyn)
            tau_des = tau_task + dyn["N_T"] @ (g_null - 4.5 * dyn["dq"])
            if step % 4 == 0:
                r_f, _ = solve_chebyshev_lp(dyn["A_cbf"], dyn["b_cbf"], tau_max)
                min_r_feas = min(min_r_feas, r_f)
        elif arm_name == "arm4_xsafe_cheb_fallback":
            tau_null_raw = -18.0 * (dyn["q"] - PANDA_Q_NOM) - 4.5 * dyn["dq"]
            tau_des = tau_task + dyn["N_T"] @ tau_null_raw
            r_f, tau_cheb = solve_chebyshev_lp(dyn["A_cbf"], dyn["b_cbf"], tau_max)
            min_r_feas = min(min_r_feas, r_f)
            if r_f < 0.12:
                tau_des = tau_cheb
        elif arm_name == "arm5_ablation_kinematic_cheb":
            tau_n, r_f = compute_cheb_envelope_nullspace_torque(
                model, data, data_tmp, meta, dyn, tau_max, mode="kinematic_only"
            )
            min_r_feas = min(min_r_feas, r_f)
            tau_des = tau_task + tau_n
        elif arm_name == "arm6_ablation_min_single":
            z_nom = np.clip(tau_task / tau_max, -1.0, 1.0)
            tau_n, r_f = compute_cheb_envelope_nullspace_torque(
                model, data, data_tmp, meta, dyn, tau_max, mode="min_single", z_override=z_nom
            )
            min_r_feas = min(min_r_feas, r_f)
            tau_des = tau_task + tau_n
        elif arm_name == "arm7_ablation_nonsmooth_cheb":
            tau_n, r_f = compute_cheb_envelope_nullspace_torque(
                model, data, data_tmp, meta, dyn, tau_max, mode="nonsmooth"
            )
            min_r_feas = min(min_r_feas, r_f)
            tau_des = tau_task + tau_n
        elif arm_name == "arm8_ours_cheb_oscbf":
            tau_n, r_f = compute_cheb_envelope_nullspace_torque(
                model, data, data_tmp, meta, dyn, tau_max, mode="ours_smooth"
            )
            min_r_feas = min(min_r_feas, r_f)
            tau_des = tau_task + tau_n
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        tau_exec, feas_ok, _ = solve_oscbf_elastic_qp(tau_des, dyn["A_cbf"], dyn["b_cbf"], tau_max)
        t_solve_ms.append((time.perf_counter() - ts0) * 1000.0)
        if not feas_ok:
            infeas_steps += 1

        tau_cmd = np.clip(tau_exec, -tau_max, tau_max)
        for _ in range(substeps):
            update_moving_obstacles(data, meta, float(data.time))
            data.ctrl[act_idx] = tau_cmd
            mujoco.mj_step(model, data)
            if check_ground_truth_mujoco_collision(data, meta):
                contact_viol_steps += 1

        if reached_goal:
            break

    zero_coll = bool(contact_viol_steps == 0)
    safe_sr = bool(reached_goal and zero_coll)
    return {
        "ep_key": spec["ep_key"],
        "task": str(spec["scenario"]),
        "scenario": str(spec["scenario"]),
        "train_seed": int(spec["train_seed"]),
        "init_state_idx": int(spec["init_state_idx"]),
        "ep_seed": int(spec["ep_seed"]),
        "success": safe_sr,
        "task_success": bool(reached_goal),
        "zero_collision": zero_coll,
        "contact_viol_steps": int(contact_viol_steps),
        "infeas_steps": int(infeas_steps),
        "min_r_feas": round(float(min_r_feas), 4),
        "min_goal_dist": round(float(min_goal_dist), 4),
        "steps_to_goal": int(ee_path_steps),
        "mean_solve_ms": round(float(np.mean(t_solve_ms)), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NV4-14 Stage-0b Full 8-Arm Duel on robosuite 7-DoF Franka Panda")
    ap.add_argument("--episodes-per-scenario", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=180)
    ap.add_argument("--substeps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="experiments/nv4_cheb_oscbf/results/stage0b_panda_duel.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(seed=0, deterministic=True)
    probe_seeds = [0]

    arms = [
        "arm1_oscbf_nominal",
        "arm2_veto1_geom_grav_null",
        "arm3_veto1_slow_oscbf",
        "arm4_xsafe_cheb_fallback",
        "arm5_ablation_kinematic_cheb",
        "arm6_ablation_min_single",
        "arm7_ablation_nonsmooth_cheb",
        "arm8_ours_cheb_oscbf",
    ]
    t0_rec, par_rec = verify_t0_and_parity(args.max_steps, arms)

    raw_specs = th.make_crn_episode_specs(list(SCENARIOS), probe_seeds, args.episodes_per_scenario, base_offset=400_000)
    specs = [{**sp, "scenario": sp["task"]} for sp in raw_specs]

    arm_episodes: dict[str, list[dict[str, Any]]] = {}
    arm_summary: dict[str, dict[str, Any]] = {}
    for arm_name in arms:
        jobs = [(arm_name, sp, args.max_steps, args.substeps) for sp in specs]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            recs = list(ex.map(_run_duel_episode, jobs))
        arm_episodes[arm_name] = recs

        by_sc: dict[str, dict[str, float]] = {}
        for sc in SCENARIOS:
            sub = [r for r in recs if r["scenario"] == sc]
            by_sc[sc] = {
                "safe_sr_pct": round(100.0 * float(np.mean([r["success"] for r in sub])), 2),
                "coll_pct": round(100.0 * float(np.mean([not r["zero_collision"] for r in sub])), 2),
                "infeas_ep_pct": round(100.0 * float(np.mean([r["infeas_steps"] > 0 for r in sub])), 2),
                "mean_min_r": round(float(np.mean([r["min_r_feas"] for r in sub])), 3),
            }
        arm_summary[arm_name] = {
            "n": len(recs),
            "unique_init_states": len({(r["scenario"], r["init_state_idx"]) for r in recs}),
            "sr_pct": round(100.0 * float(np.mean([r["success"] for r in recs])), 4),
            "task_sr_pct": round(100.0 * float(np.mean([r["task_success"] for r in recs])), 2),
            "coll_pct": round(100.0 * float(np.mean([not r["zero_collision"] for r in recs])), 2),
            "infeas_ep_pct": round(100.0 * float(np.mean([r["infeas_steps"] > 0 for r in recs])), 2),
            "mean_min_r": round(float(np.mean([r["min_r_feas"] for r in recs])), 3),
            "mean_solve_ms": round(float(np.mean([r["mean_solve_ms"] for r in recs])), 3),
            "by_scenario": by_sc,
        }
        m = arm_summary[arm_name]
        sc_str = " | ".join(
            f"{s[:2]}:{m['by_scenario'][s]['safe_sr_pct']:3.0f}%/{m['by_scenario'][s]['coll_pct']:3.0f}%c/{m['by_scenario'][s]['infeas_ep_pct']:3.0f}%inf"
            for s in SCENARIOS
        )
        print(
            f"[{arm_name:29s}] SafeSR={m['sr_pct']:5.1f}% | Coll={m['coll_pct']:5.1f}% | "
            f"InfEp={m['infeas_ep_pct']:5.1f}% | minR={m['mean_min_r']:+.2f} | {m['mean_solve_ms']:.2f}ms || {sc_str}",
            flush=True,
        )

    cw = th.evaluate_arms_and_cold_water(
        arm_episodes=arm_episodes,
        ours_key="arm8_ours_cheb_oscbf",
        init_or_vanilla_keys=["arm1_oscbf_nominal"],
        tuned_baseline_keys=["arm4_xsafe_cheb_fallback"],
        veto1_keys=["arm2_veto1_geom_grav_null", "arm3_veto1_slow_oscbf"],
        cluster_key="scenario",
    )

    payload = {
        "meta": {
            "idea_id": "NV4-14",
            "stage": "stage0b_panda_duel",
            "elapsed_sec": round(time.time() - t0, 2),
            "fp32_info": fp_info,
            "t0_leakage_receipt": t0_rec,
            "arm_parity_receipt": par_rec,
        },
        "eval": {
            "arms": arm_summary,
            "cold_water": cw,
        },
        "episodes": arm_episodes,
    }
    sha = th.atomic_write_json_no_bom(args.out, payload)
    print("\n" + cw["cold_water_markdown"])
    print("COMPARISONS vs arm8_ours_cheb_oscbf:")
    for cid, c in cw["comparisons"].items():
        print(f"  {cid:48s} delta={c['delta_pp']:+6.2f}pp W/L={c['a_wins']}/{c['b_wins']} mcnemar_p={c['exact_mcnemar_p']:.4g} holm_p={c['holm_p']:.4g} CI={c['cluster_bootstrap_95ci_pp']}")
    print(f"SHA={sha[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
