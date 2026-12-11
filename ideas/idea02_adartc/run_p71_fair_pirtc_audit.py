#!/usr/bin/env python3
"""SAC P0/P1 Forensic Audit Runner for VLA-02 (Ada-RTC / Flow-Stitch) on L40S (Strict FP32).

Resolves ALL 6 SAC P0/P1 items in one paired-CRN sweep (loading each backbone ONCE):
  1. P0-1: Fair Online-d PI-RTC (pi_rtc_online_delay=True, causal OnlineDelayTracker + H>=d_hat+1) vs Static prior_d=4 PI-RTC
  2. P0-2: Real 5-call multimodality calibration probe M on both SmolVLA & Pi0.5 saved to JSON
  3. P0-3: Exact paired Vanilla vs Ours at BOTH 10Hz (dt=100ms) & 20Hz (dt=50ms)
  4. P0-4: Feathering ablation (sparse_vjp feather_steps=0 vs feather_steps=2)
  5. P0-6: Exact LIBERO OffScreenRenderEnv control_freq & timestep audit
  6. P1-3: Prop. 1 Identity-Jacobian late guidance baseline (vjp_steps=1, late_zo_gain=1.0, feather_steps=0)
"""
from __future__ import annotations
import dataclasses, json, logging, os, pathlib, sys, time
import numpy as np
import torch

os.environ.setdefault("VLA_SHARED_ROOT", "/root/gpufree-data/vla_flow_tts")
SHARED = pathlib.Path(os.environ["VLA_SHARED_ROOT"])
OUT_DIR = SHARED / "exp_vla02_audit" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SHARED / "exp_vla02_audit"))
sys.path.insert(0, str(SHARED / "VLA-CF"))
sys.path.insert(0, str(SHARED / "VLA-CF/eval"))

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
import eval_async_rtc as smol_mod
import eval_async_rtc_pi05 as pi05_mod

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)


def run_5call_multimodality_probe(backbone: str, engine, suite, task_ids: list[int], n_draws: int = 5) -> dict:
    """Measure real 5-call pairwise chunk RMSE M across initial states (SAC P0-2 + P0-6 control_freq)."""
    per_task = []
    env_meta = {}
    for tid in task_ids:
        task = suite.get_task(tid)
        init_states = suite.get_task_init_states(tid)
        bddl = os.path.join(str(SHARED / "VLA-CF/libero/libero/bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(7)
        if not env_meta:
            inner = getattr(env, "env", env)
            env_meta = {
                "control_freq": float(getattr(inner, "control_freq", -1)),
                "control_timestep": float(getattr(inner, "control_timestep", -1)),
                "model_timestep": float(getattr(getattr(inner, "sim", None), "model", None).opt.timestep) if hasattr(inner, "sim") else -1.0,
            }
        env.reset()
        obs = env.set_init_state(init_states[0])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        chunks = []
        for k in range(n_draws):
            torch.manual_seed(7000 + tid * 100 + k)
            out = engine.infer_chunk(
                obs=obs, language=str(task.language), prev_norm_rem=None,
                **({"prev_noise": None, "delta_k": 0} if backbone == "smolvla" else {}),
                d_lo=0, d_hi=0, d_fixed_hat=0, exec_h_hint=10,
            )
            chunks.append(out["actions_exec"][:10, :6].astype(np.float64))
        dists = []
        for i in range(n_draws):
            for j in range(i + 1, n_draws):
                dists.append(float(np.sqrt(np.mean((chunks[i] - chunks[j]) ** 2))))
        per_task.append({"task_id": tid, "M_rmse_10x6": float(np.mean(dists)), "language": str(task.language)})
        try:
            env.close()
        except Exception:
            pass
    res = {
        "backbone": backbone,
        "n_draws": n_draws,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "env_meta": env_meta,
        "M_mean": float(np.mean([x["M_rmse_10x6"] for x in per_task])),
        "M_std": float(np.std([x["M_rmse_10x6"] for x in per_task])),
        "per_task": per_task,
    }
    logging.info(f"[5-CALL PROBE {backbone}] M={res['M_mean']:.4f} +/- {res['M_std']:.4f} | env_meta={env_meta}")
    return res


def run_smolvla_suite():
    suite_name = "libero_spatial"
    task_ids = list(range(10))
    suite = benchmark.get_benchmark_dict()[suite_name]()
    base_args = smol_mod.Args(
        model_path=str(SHARED / "models/smolvla_libero"),
        suite=suite_name, task_ids="0,1,2,3,4,5,6,7,8,9",
        num_trials=3, seed=7, max_steps=280, exec_horizon=10,
        latency_mode="wallclock", delay_steps=4, ctrl_dt_ms=100.0,
        vjp_steps=1, feather_steps=2, s_min=6, s_max=10, div_tau=0.65,
    )
    engine = smol_mod.AsyncVLAEngine(base_args)

    probe_path = OUT_DIR / "p71_5call_probe_smolvla.json"
    if not probe_path.exists():
        probe_path.write_text(json.dumps(run_5call_multimodality_probe("smolvla", engine, suite, task_ids), indent=2))

    configs = [
        # (tag, ctrl_dt_ms, method, pi_rtc_online, feather, late_zo)
        ("smol_10hz_vanilla",         100.0, "vanilla",    False, 0, 0.0),
        ("smol_10hz_pirtc_static",    100.0, "pi_rtc",     False, 0, 0.0),
        ("smol_10hz_pirtc_online",    100.0, "pi_rtc",     True,  0, 0.0),
        ("smol_10hz_ada_blend",       100.0, "ada_blend",  False, 0, 0.0),
        ("smol_10hz_svjp1_f0",        100.0, "sparse_vjp", False, 0, 0.0),
        ("smol_10hz_svjp1_f2",        100.0, "sparse_vjp", False, 2, 0.0),
        ("smol_10hz_svjp1_idjac_f0",  100.0, "sparse_vjp", False, 0, 1.0),
        ("smol_20hz_vanilla",          50.0, "vanilla",    False, 0, 0.0),
        ("smol_20hz_pirtc_static",     50.0, "pi_rtc",     False, 0, 0.0),
        ("smol_20hz_pirtc_online",     50.0, "pi_rtc",     True,  0, 0.0),
        ("smol_20hz_ada_blend",        50.0, "ada_blend",  False, 0, 0.0),
        ("smol_20hz_svjp1_f0",         50.0, "sparse_vjp", False, 0, 0.0),
    ]
    for tag, dt_ms, method, online_d, feather, late_zo in configs:
        out_json = OUT_DIR / f"p71_{tag}.json"
        if out_json.exists():
            logging.info(f"[SKIP] {tag} already exists")
            continue
        sub = dataclasses.replace(
            base_args, tag=tag, ctrl_dt_ms=dt_ms, method=method,
            pi_rtc_online_delay=online_d, feather_steps=feather,
            late_zo_gain=late_zo, out_json=str(out_json),
        )
        engine.args = sub
        _run_smol_single(sub, engine, suite, task_ids)
        torch.cuda.empty_cache()
    del engine
    torch.cuda.empty_cache()


def _run_smol_single(args, engine, suite, task_ids):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    t_all = time.monotonic()
    all_eps, per_task = [], []
    for tid in task_ids:
        task = suite.get_task(tid)
        init_states = suite.get_task_init_states(tid)
        bddl = os.path.join(str(SHARED / "VLA-CF/libero/libero/bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(args.seed)
        n_trials = min(args.num_trials, len(init_states))
        task_eps = []
        for ep in range(n_trials):
            ep_seed = args.seed * 10000 + tid * 100 + ep
            delay_rng = np.random.default_rng(ep_seed + 99991)
            delay_seq = smol_mod._sample_episode_delays(
                args.latency_mode, args.max_steps + 10, args.delay_steps, args.delay_min, args.delay_max, delay_rng
            )
            ep_res = smol_mod.run_episode(env, init_states[ep], str(task.language), engine, args, delay_seq, ep_seed)
            ep_res["task_id"] = tid
            ep_res["ep_idx"] = ep
            task_eps.append(ep_res)
            all_eps.append(ep_res)
        try:
            env.close()
        except Exception:
            pass
        per_task.append({
            "task_id": tid, "language": str(task.language), "trials": n_trials,
            "success_rate": float(np.mean([e["success"] for e in task_eps])),
            "boundary_jerk6_mean": float(np.mean([e["boundary_jerk6_mean"] for e in task_eps])),
            "mean_infer_ms": float(np.mean([e["mean_infer_ms"] for e in task_eps])),
        })
    elapsed_s = time.monotonic() - t_all
    summary = {
        "tag": args.tag, "model_type": "smolvla", "method": args.method,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "suite": args.suite, "latency_mode": args.latency_mode, "ctrl_dt_ms": args.ctrl_dt_ms,
        "pi_rtc_online_delay": args.pi_rtc_online_delay, "feather_steps": args.feather_steps,
        "late_zo_gain": args.late_zo_gain, "total_episodes": len(all_eps), "elapsed_s": elapsed_s,
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024 * 1024)),
        "success_rate": float(np.mean([e["success"] for e in all_eps])),
        "success_count": int(sum(e["success"] for e in all_eps)),
        "mean_infer_ms": float(np.mean([e["mean_infer_ms"] for e in all_eps])),
        "mean_real_delay": float(np.mean([e["mean_real_delay"] for e in all_eps])),
        "mean_horizon": float(np.mean([e["mean_horizon"] for e in all_eps])),
        "action_jerk6_mean": float(np.mean([e["action_jerk6_mean"] for e in all_eps])),
        "boundary_jerk6_mean": float(np.mean([e["boundary_jerk6_mean"] for e in all_eps])),
        "eef_jerk_mm": float(np.mean([e["eef_jerk_mm"] for e in all_eps])),
        "total_starvation_steps": int(sum(e["starvation_steps"] for e in all_eps)),
        "args": dataclasses.asdict(args), "per_task": per_task, "episodes": all_eps,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(summary, indent=2))
    logging.info(
        f"[DONE {args.tag}] SR={summary['success_rate']*100:.1f}% ({summary['success_count']}/{summary['total_episodes']}) | "
        f"BndJerk={summary['boundary_jerk6_mean']:.3f} EEFJerk={summary['eef_jerk_mm']:.3f}mm | "
        f"Infer={summary['mean_infer_ms']:.1f}ms d={summary['mean_real_delay']:.2f} H={summary['mean_horizon']:.2f} wall={elapsed_s:.1f}s"
    )


def run_pi05_suite():
    suite_name = "libero_spatial"
    task_ids = list(range(10))
    suite = benchmark.get_benchmark_dict()[suite_name]()
    base_args = pi05_mod.Args(
        model_path=str(SHARED / "models/pi05_libero_base"),
        tokenizer_path=str(SHARED / "models/paligemma_tokenizer/tokenizer.model"),
        suite=suite_name, task_ids="0,1,2,3,4,5,6,7,8,9",
        num_trials=3, seed=7, max_steps=280, exec_horizon=10,
        latency_mode="wallclock", delay_steps=4, ctrl_dt_ms=100.0,
        vjp_steps=1, feather_steps=2, s_min=6, s_max=10, div_tau=0.25,
    )
    engine = pi05_mod.AsyncPI05Engine(base_args)

    probe_path = OUT_DIR / "p71_5call_probe_pi05.json"
    if not probe_path.exists():
        probe_path.write_text(json.dumps(run_5call_multimodality_probe("pi05", engine, suite, task_ids), indent=2))

    configs = [
        ("pi05_10hz_vanilla",         100.0, "vanilla",    False, 0, 0.0),
        ("pi05_10hz_pirtc_static",    100.0, "pi_rtc",     False, 0, 0.0),
        ("pi05_10hz_pirtc_online",    100.0, "pi_rtc",     True,  0, 0.0),
        ("pi05_10hz_svjp1_f0",        100.0, "sparse_vjp", False, 0, 0.0),
        ("pi05_10hz_svjp1_f2",        100.0, "sparse_vjp", False, 2, 0.0),
        ("pi05_10hz_svjp1_idjac_f0",  100.0, "sparse_vjp", False, 0, 1.0),
        ("pi05_20hz_vanilla",          50.0, "vanilla",    False, 0, 0.0),
        ("pi05_20hz_pirtc_static",     50.0, "pi_rtc",     False, 0, 0.0),
        ("pi05_20hz_pirtc_online",     50.0, "pi_rtc",     True,  0, 0.0),
        ("pi05_20hz_svjp1_f0",         50.0, "sparse_vjp", False, 0, 0.0),
    ]
    for tag, dt_ms, method, online_d, feather, late_zo in configs:
        out_json = OUT_DIR / f"p71_{tag}.json"
        if out_json.exists():
            logging.info(f"[SKIP] {tag} already exists")
            continue
        sub = dataclasses.replace(
            base_args, tag=tag, ctrl_dt_ms=dt_ms, method=method,
            pi_rtc_online_delay=online_d, feather_steps=feather,
            late_zo_gain=late_zo, out_json=str(out_json),
        )
        engine.args = sub
        pi05_mod._run_single_config(sub, engine, suite, task_ids)
        torch.cuda.empty_cache()
    del engine
    torch.cuda.empty_cache()


if __name__ == "__main__":
    run_smolvla_suite()
    run_pi05_suite()
    logging.info("=== P71 VLA-02 SAC FAIR PI-RTC AUDIT ALL DONE ===")
