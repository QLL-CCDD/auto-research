#!/usr/bin/env python3
"""Complete remaining 3 LIBERO suites (libero_10, libero_goal, libero_object) for VLA-02 SAC Fair Online-d PI-RTC Table 1 (Strict FP32)."""
from __future__ import annotations
import argparse, dataclasses, json, logging, os, pathlib, sys, time
import torch

os.environ.setdefault("VLA_SHARED_ROOT", "/root/gpufree-data/vla_flow_tts")
SHARED = pathlib.Path(os.environ["VLA_SHARED_ROOT"])
OUT_DIR = SHARED / "exp_vla02_audit" / "results_4suites"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SHARED / "exp_vla02_audit"))
sys.path.insert(0, str(SHARED / "VLA-CF"))
sys.path.insert(0, str(SHARED / "VLA-CF/eval"))

from libero.libero import benchmark
import eval_async_rtc as smol_mod
import eval_async_rtc_pi05 as pi05_mod
import run_p71_fair_pirtc_audit as p71_mod

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)

SUITES = [("libero_goal", 300), ("libero_object", 280), ("libero_10", 520)]


def run_pi05():
    task_ids = list(range(10))
    base_args = pi05_mod.Args(
        model_path=str(SHARED / "models/pi05_libero_base"),
        tokenizer_path=str(SHARED / "models/paligemma_tokenizer/tokenizer.model"),
        suite="libero_goal", task_ids="0,1,2,3,4,5,6,7,8,9",
        num_trials=3, seed=7, max_steps=300, exec_horizon=10,
        latency_mode="wallclock", delay_steps=4, ctrl_dt_ms=100.0,
        vjp_steps=1, feather_steps=0, s_min=6, s_max=10, div_tau=0.25,
    )
    engine = pi05_mod.AsyncPI05Engine(base_args)
    bdict = benchmark.get_benchmark_dict()
    specs = [
        ("10hz_vanilla",      100.0, "vanilla",    False, 0),
        ("10hz_pirtc_online", 100.0, "pi_rtc",     True,  0),
        ("10hz_svjp1_f0",     100.0, "sparse_vjp", False, 0),
        ("10hz_svjp1_f2",     100.0, "sparse_vjp", False, 2),
        ("20hz_vanilla",       50.0, "vanilla",    False, 0),
        ("20hz_pirtc_online",  50.0, "pi_rtc",     True,  0),
        ("20hz_svjp1_f0",      50.0, "sparse_vjp", False, 0),
    ]
    for sname, msteps in SUITES:
        suite = bdict[sname]()
        for cname, dt_ms, method, online_d, feather in specs:
            tag = f"pi05_{sname}_{cname}"
            out_json = OUT_DIR / f"p75_{tag}.json"
            if out_json.exists():
                logging.info(f"[SKIP] {tag}")
                continue
            sub = dataclasses.replace(
                base_args, suite=sname, max_steps=msteps, tag=tag,
                ctrl_dt_ms=dt_ms, method=method, pi_rtc_online_delay=online_d,
                feather_steps=feather, out_json=str(out_json),
            )
            engine.args = sub
            pi05_mod._run_single_config(sub, engine, suite, task_ids)
            torch.cuda.empty_cache()
    logging.info("=== P75 PI05 3-SUITE FAIR PI-RTC DONE ===")


def run_smolvla():
    task_ids = list(range(10))
    base_args = smol_mod.Args(
        model_path=str(SHARED / "models/smolvla_libero"),
        suite="libero_goal", task_ids="0,1,2,3,4,5,6,7,8,9",
        num_trials=3, seed=7, max_steps=300, exec_horizon=10,
        latency_mode="wallclock", delay_steps=4, ctrl_dt_ms=100.0,
        vjp_steps=1, feather_steps=0, s_min=6, s_max=10, div_tau=0.65,
    )
    engine = smol_mod.AsyncVLAEngine(base_args)
    bdict = benchmark.get_benchmark_dict()
    specs = [
        ("10hz_vanilla",      100.0, "vanilla",    False, 0),
        ("10hz_pirtc_online", 100.0, "pi_rtc",     True,  0),
        ("10hz_ada_blend",    100.0, "ada_blend",  False, 0),
        ("10hz_svjp1_f0",     100.0, "sparse_vjp", False, 0),
        ("10hz_svjp1_f2",     100.0, "sparse_vjp", False, 2),
        ("20hz_vanilla",       50.0, "vanilla",    False, 0),
        ("20hz_pirtc_online",  50.0, "pi_rtc",     True,  0),
        ("20hz_ada_blend",     50.0, "ada_blend",  False, 0),
    ]
    for sname, msteps in SUITES:
        suite = bdict[sname]()
        for cname, dt_ms, method, online_d, feather in specs:
            tag = f"smol_{sname}_{cname}"
            out_json = OUT_DIR / f"p76_{tag}.json"
            if out_json.exists():
                logging.info(f"[SKIP] {tag}")
                continue
            sub = dataclasses.replace(
                base_args, suite=sname, max_steps=msteps, tag=tag,
                ctrl_dt_ms=dt_ms, method=method, pi_rtc_online_delay=online_d,
                feather_steps=feather, out_json=str(out_json),
            )
            engine.args = sub
            p71_mod._run_smol_single(sub, engine, suite, task_ids)
            torch.cuda.empty_cache()
    logging.info("=== P76 SMOLVLA 3-SUITE FAIR PI-RTC DONE ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["pi05", "smolvla"], required=True)
    args = ap.parse_args()
    if args.backbone == "pi05":
        run_pi05()
    else:
        run_smolvla()
