#!/usr/bin/env python3
"""
Merged Position Track Gate P0 — Oracle-Proxy Noise-Attenuation Monte Carlo Audit (G19, CPU on l40s-1)
=====================================================================================================
Directly executes `docs/handoff/2026-12-13_position_merged_rebuild_task_guide.md` Gate P0 (ZERO GPU,
ZERO RoboDojo, 100% portable relative paths via `data_public/public_proxy_panels.json`).

Core Statistical Question (G19 — De-Attenuation Null Distribution):
  When real-world ground-truth evaluations use small finite trial counts n_real (e.g. n=10 in WorldGym /
  WorldArena 2.0, n=20 in Ctrl-World, n=27-75 in SimplerEnv, n=40 in WorldEval), even a ZERO-BIAS PERFECT
  ORACLE PROXY (S_k == p_k) exhibits attenuated Kendall tau_b and non-zero Top-1 Regret when correlated
  against noisy binomial real-world rollouts p_hat_k ~ Bin(n_real, p_k) / n_real.

For EVERY public benchmark panel (both Full and Competitive/No-Floor, EVERY task — zero cherry-picking):
  1. Computes observed Kendall tau-b, exact permutation p-value (for small N<=10) / asymptotic p,
     bootstrap 95% CI (B_boot=5,000), Pearson r, MMRV, and Top-1 Regret.
  2. Simulates B=10,000 Monte Carlo draws of a PERFECT ORACLE PROXY (S_k = p_k) vs binomial real
     rollouts p_hat_k ~ Bin(n_real, p_k) / n_real (reporting BOTH plug-in p_k = real_obs AND
     Jeffreys-smoothed Beta(k+0.5, n-k+0.5) posterior mean for robustness against boundary 0/1).
  3. Classifies every panel cleanly into two scientifically distinct failure mechanisms:
       - `ATTENUATION_CONSISTENT`: observed tau lies INSIDE the 95% Oracle null interval
         (finite real-world trial budget n_real alone prevents certifying ANY proxy!)
       - `GENUINE_PROXY_FAILURE`: observed tau lies STRICTLY BELOW the 2.5th percentile of the
         Oracle null distribution (empirical one-sided p_deatt < 0.05 -> genuine construct/physics error
         beyond finite-sample noise!).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import pathlib
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_PUBLIC = SCRIPT_DIR / "data_public" / "public_proxy_panels.json"
OUT_DEFAULT = SCRIPT_DIR / "results" / "position_gateP0_oracle_deattenuation.json"


def atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def kendall_tau_b_vec(proxy_1d: np.ndarray, real_2d: np.ndarray) -> np.ndarray:
    """Vectorized Kendall tau-b between fixed 1D proxy (K,) and B simulated 2D reals (B, K)."""
    k = len(proxy_1d)
    iu, ju = np.triu_indices(k, k=1)
    sp = np.sign(proxy_1d[iu] - proxy_1d[ju])[None, :]  # (1, P)
    sr = np.sign(real_2d[:, iu] - real_2d[:, ju])       # (B, P)
    num = np.sum(sp * sr, axis=1).astype(np.float64)
    den_p = float(np.sum(sp != 0))
    den_r = np.sum(sr != 0, axis=1).astype(np.float64)
    den = np.sqrt(den_p * den_r)
    out = np.full(real_2d.shape[0], np.nan, dtype=np.float64)
    valid = den > 0
    out[valid] = num[valid] / den[valid]
    return out


def top1_regret_1d(proxy: np.ndarray, real: np.ndarray) -> float:
    best_real = float(np.max(real))
    max_p = float(np.max(proxy))
    top_idx = np.where(np.isclose(proxy, max_p, atol=1e-12))[0]
    return float(best_real - float(np.mean(real[top_idx])))


def top1_regret_vec_oracle(true_p: np.ndarray, sim_reals_2d: np.ndarray) -> np.ndarray:
    """Observed Top-1 Regret when an Oracle picks argmax(true_p), measured on noisy real draws sim_reals_2d."""
    max_t = float(np.max(true_p))
    oracle_idx = np.where(np.isclose(true_p, max_t, atol=1e-12))[0]
    best_noisy = np.max(sim_reals_2d, axis=1)
    oracle_noisy = np.mean(sim_reals_2d[:, oracle_idx], axis=1)
    return (best_noisy - oracle_noisy).astype(np.float64)


def mmrv_1d(proxy: np.ndarray, real: np.ndarray) -> float:
    k = len(proxy)
    viols = []
    for i in range(k):
        v = 0.0
        for j in range(k):
            if (proxy[i] > proxy[j] and real[i] < real[j]) or (proxy[i] < proxy[j] and real[i] > real[j]):
                v = max(v, abs(float(real[i] - real[j])))
        viols.append(v)
    return float(np.mean(viols))


def exact_permutation_tau_p(proxy: np.ndarray, real: np.ndarray) -> Optional[float]:
    """Exact two-sided permutation p-value for Kendall tau-b when K <= 8 (K! <= 40,320)."""
    k = len(proxy)
    if k < 3 or k > 8 or np.std(proxy) == 0 or np.std(real) == 0:
        return None
    obs_tau, _ = stats.kendalltau(proxy, real)
    if np.isnan(obs_tau):
        return None
    perms = np.array(list(itertools.permutations(real)), dtype=np.float64)
    taus = kendall_tau_b_vec(proxy, perms)
    valid = taus[~np.isnan(taus)]
    if len(valid) == 0:
        return None
    return float(np.mean(np.abs(valid) >= abs(obs_tau) - 1e-12))


def bootstrap_tau_ci(proxy: np.ndarray, real: np.ndarray, n_boot: int = 5000, seed: int = 2027) -> Optional[List[float]]:
    k = len(proxy)
    if k < 4 or np.std(proxy) == 0 or np.std(real) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    pb = proxy[idx]
    rb = real[idx]
    iu, ju = np.triu_indices(k, k=1)
    sp = np.sign(pb[:, iu] - pb[:, ju])
    sr = np.sign(rb[:, iu] - rb[:, ju])
    num = np.sum(sp * sr, axis=1).astype(np.float64)
    den = np.sqrt(np.sum(sp != 0, axis=1).astype(np.float64) * np.sum(sr != 0, axis=1).astype(np.float64))
    valid = den > 0
    if int(np.sum(valid)) < 100:
        return None
    taus = num[valid] / den[valid]
    lo, hi = np.percentile(taus, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def simulate_oracle_null(
    true_p: np.ndarray,
    n_trials_vec: np.ndarray,
    obs_tau: Optional[float],
    n_mc: int = 10000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """Simulate B=n_mc draws of p_hat_k ~ Bin(n_k, p_k) / n_k against perfect Oracle S_k = p_k."""
    rng = np.random.default_rng(seed)
    k = len(true_p)
    p_clip = np.clip(true_p, 0.0, 1.0)
    # Binomial draws shape (n_mc, K)
    sim_reals = np.empty((n_mc, k), dtype=np.float64)
    for j in range(k):
        nj = int(n_trials_vec[j])
        sim_reals[:, j] = rng.binomial(nj, p_clip[j], size=n_mc) / float(nj)

    taus = kendall_tau_b_vec(p_clip, sim_reals)
    valid_taus = taus[~np.isnan(taus)]
    nan_frac = float(np.mean(np.isnan(taus)))
    regrets = top1_regret_vec_oracle(p_clip, sim_reals)

    if len(valid_taus) == 0:
        return {"valid_draws": 0, "nan_frac": round(nan_frac, 4), "verdict": "DEGENERATE_FLAT_TRUTH"}

    q025, q50, q975 = np.percentile(valid_taus, [2.5, 50.0, 97.5])
    rq50, rq975 = np.percentile(regrets, [50.0, 97.5])
    p_one_sided = None
    verdict = "UNCOMPUTABLE"
    if obs_tau is not None and not np.isnan(obs_tau):
        p_one_sided = float(np.mean(valid_taus <= obs_tau + 1e-12))
        if obs_tau < float(q025):
            verdict = "GENUINE_PROXY_FAILURE"
        elif obs_tau <= float(q975):
            verdict = "ATTENUATION_CONSISTENT"
        else:
            verdict = "ABOVE_ORACLE_CI95"

    return {
        "n_mc": int(n_mc),
        "valid_draws": int(len(valid_taus)),
        "nan_frac": round(nan_frac, 4),
        "tau_oracle_mean": round(float(np.mean(valid_taus)), 4),
        "tau_oracle_median": round(float(q50), 4),
        "tau_oracle_ci95": [round(float(q025), 4), round(float(q975), 4)],
        "top1_regret_oracle_mean_pp": round(100.0 * float(np.mean(regrets)), 2),
        "top1_regret_oracle_median_pp": round(100.0 * float(rq50), 2),
        "top1_regret_oracle_p975_pp": round(100.0 * float(rq975), 2),
        "p_deatt_one_sided": round(p_one_sided, 5) if p_one_sided is not None else None,
        "verdict": verdict,
    }


def analyze_panel(
    panel_id: str,
    suite: str,
    proxy: List[float],
    real_01: List[float],
    n_trials: Any,
    n_mc: int = 10000,
    seed: int = 2027,
) -> Dict[str, Any]:
    p_arr = np.asarray(proxy, dtype=np.float64)
    r_arr = np.asarray(real_01, dtype=np.float64)
    k = len(p_arr)
    assert k == len(r_arr) and k >= 3
    n_vec = np.full(k, int(n_trials), dtype=np.int64) if isinstance(n_trials, int) else np.asarray(n_trials, dtype=np.int64)

    if np.std(p_arr) == 0 or np.std(r_arr) == 0:
        obs_tau, obs_tau_p, obs_r = None, None, None
    else:
        t_val, tp_val = stats.kendalltau(p_arr, r_arr)
        r_val, _ = stats.pearsonr(p_arr, r_arr)
        obs_tau = None if np.isnan(t_val) else round(float(t_val), 4)
        obs_tau_p = None if np.isnan(tp_val) else round(float(tp_val), 5)
        obs_r = None if np.isnan(r_val) else round(float(r_val), 4)

    perm_p = exact_permutation_tau_p(p_arr, r_arr)
    ci95 = bootstrap_tau_ci(p_arr, r_arr, n_boot=5000, seed=seed)
    obs_mmrv = round(100.0 * mmrv_1d(p_arr, r_arr), 2)
    obs_regret = round(100.0 * top1_regret_1d(p_arr, r_arr), 2)

    # Mode 1: Plug-in Oracle truth p_k = real_obs
    oracle_plugin = simulate_oracle_null(r_arr, n_vec, obs_tau, n_mc=n_mc, seed=seed)

    # Mode 2: Jeffreys-smoothed Beta(k+0.5, n-k+0.5) posterior mean (prevents boundary 0/1 over-optimism)
    k_succ = np.round(r_arr * n_vec)
    r_jeff = (k_succ + 0.5) / (n_vec + 1.0)
    oracle_jeffreys = simulate_oracle_null(r_jeff, n_vec, obs_tau, n_mc=n_mc, seed=seed + 1)

    return {
        "panel_id": panel_id,
        "suite": suite,
        "k_items": k,
        "n_real_trials": int(n_vec[0]) if len(set(n_vec.tolist())) == 1 else n_vec.tolist(),
        "observed": {
            "tau": obs_tau,
            "tau_p_asymp": obs_tau_p,
            "tau_p_exact_perm": round(perm_p, 5) if perm_p is not None else None,
            "tau_ci95_boot": ci95,
            "pearson_r": obs_r,
            "mmrv_pp": obs_mmrv,
            "top1_regret_pp": obs_regret,
        },
        "oracle_null_plugin": oracle_plugin,
        "oracle_null_jeffreys": oracle_jeffreys,
    }


def run_unit_tests() -> None:
    print("[POSITION GATE P0 UNIT TEST] Running U1-U4 (0-GPU verification)...")
    # U1: Vectorized tau matches scipy.stats.kendalltau identically
    rng = np.random.default_rng(7)
    p = np.array([0.1, 0.3, 0.3, 0.7, 0.9, 0.95])
    r2 = rng.uniform(0, 1, size=(20, 6))
    r2[0] = np.array([0.1, 0.4, 0.2, 0.8, 0.8, 0.9])
    v_taus = kendall_tau_b_vec(p, r2)
    for i in range(20):
        st, _ = stats.kendalltau(p, r2[i])
        assert abs(v_taus[i] - st) < 1e-12, f"U1 mismatch: {v_taus[i]} vs {st}"
    print("  [PASS U1] Vectorized Kendall tau-b matches scipy.stats.kendalltau to 1e-12.")

    # U2: Large-n well-separated truth -> Oracle tau -> 1.0, catches inverted proxy as GENUINE_PROXY_FAILURE
    truth = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    res_fail = analyze_panel("u2_fail", "test", [0.9, 0.7, 0.5, 0.3, 0.1], truth.tolist(), n_trials=500, n_mc=2000, seed=7)
    assert res_fail["oracle_null_plugin"]["tau_oracle_mean"] > 0.98
    assert res_fail["oracle_null_plugin"]["verdict"] == "GENUINE_PROXY_FAILURE"
    print("  [PASS U2] Large-n Oracle -> 1.0 & inverted proxy flagged GENUINE_PROXY_FAILURE.")

    # U3: Small-n tightly clustered truth -> Oracle tau severely attenuated -> low obs tau is ATTENUATION_CONSISTENT
    tight = np.array([0.50, 0.52, 0.54, 0.56, 0.58])
    res_att = analyze_panel("u3_att", "test", [0.50, 0.56, 0.52, 0.58, 0.54], tight.tolist(), n_trials=10, n_mc=3000, seed=7)
    assert res_att["oracle_null_plugin"]["tau_oracle_mean"] < 0.35
    assert res_att["oracle_null_plugin"]["verdict"] == "ATTENUATION_CONSISTENT"
    print(f"  [PASS U3] Tight n=10 Oracle attenuated to mean={res_att['oracle_null_plugin']['tau_oracle_mean']} -> ATTENUATION_CONSISTENT.")

    # U4: Atomic BOM-free JSON write
    tmp = SCRIPT_DIR / "_unit_test_gateP0_tmp.json"
    try:
        atomic_write_json(tmp, {"ok": True})
        assert not tmp.read_bytes().startswith(b"\xef\xbb\xbf")
    finally:
        if tmp.exists():
            tmp.unlink()
    print("  [PASS U4] Atomic BOM-free UTF-8 JSON write verified.")
    print("[POSITION GATE P0 UNIT TEST] ALL 4/4 PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Merged Position Track Gate P0: Oracle-Proxy De-Attenuation MC (G19)")
    ap.add_argument("--unit_test", action="store_true")
    ap.add_argument("--data_json", type=str, default=str(DATA_PUBLIC))
    ap.add_argument("--n_mc", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out_json", type=str, default=str(OUT_DEFAULT))
    args = ap.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    t0 = time.perf_counter()
    data_path = pathlib.Path(args.data_json)
    data = json.loads(data_path.read_text(encoding="utf-8"))
    data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()

    panels: List[Dict[str, Any]] = []
    sd = int(args.seed)

    # 1) SimplerEnv (2405.05941): ALL 5 tasks x {VA, VM} x {Full-6, Top-4}
    for ti, task in enumerate(data["simplerenv_2405_05941"]["tasks"]):
        tname = task["name"]
        nr = int(task["n_real"])
        for mode in ("va", "vm"):
            panels.append(analyze_panel(
                f"SimplerEnv|{tname}|{mode.upper()}|Full6", "SimplerEnv",
                task[mode], task["real"], nr, n_mc=args.n_mc, seed=sd + ti * 10 + (0 if mode == "va" else 2),
            ))
            panels.append(analyze_panel(
                f"SimplerEnv|{tname}|{mode.upper()}|Top4", "SimplerEnv",
                task[mode][:4], task["real"][:4], nr, n_mc=args.n_mc, seed=sd + ti * 10 + (4 if mode == "va" else 6),
            ))

    # 2) WorldGym (2506.00613): Pooled-51, Close-Pair-34 (RT-1-X & Octo), AND all 17 per-task Bridge panels (n=10)
    wg_tasks = data["worldgym_2506_00613"]["tasks"]
    wg_all_p = [v for t in wg_tasks for v in t["wm"]]
    wg_all_r = [v for t in wg_tasks for v in t["real"]]
    wg_cl_p = [v for t in wg_tasks for v in t["wm"][:2]]
    wg_cl_r = [v for t in wg_tasks for v in t["real"][:2]]
    panels.append(analyze_panel("WorldGym|Bridge_Pooled51", "WorldGym", wg_all_p, wg_all_r, 10, n_mc=args.n_mc, seed=sd + 100))
    panels.append(analyze_panel("WorldGym|Bridge_ClosePair34", "WorldGym", wg_cl_p, wg_cl_r, 10, n_mc=args.n_mc, seed=sd + 102))

    # Per-task mean tau Oracle MC for WorldGym (17 tasks x 3 policies, n=10 each)
    rng_wg = np.random.default_rng(sd + 105)
    obs_per_task_taus = []
    mc_mean_taus_plugin = np.zeros(args.n_mc, dtype=np.float64)
    mc_valid_cnt = np.zeros(args.n_mc, dtype=np.float64)
    for t in wg_tasks:
        r_t = np.asarray(t["real"], dtype=np.float64)
        w_t = np.asarray(t["wm"], dtype=np.float64)
        tv, _ = stats.kendalltau(w_t, r_t)
        if not np.isnan(tv):
            obs_per_task_taus.append(float(tv))
        sim_r = np.column_stack([rng_wg.binomial(10, np.clip(p, 0, 1), size=args.n_mc) / 10.0 for p in r_t])
        tt = kendall_tau_b_vec(r_t, sim_r)
        ok = ~np.isnan(tt)
        mc_mean_taus_plugin[ok] += tt[ok]
        mc_valid_cnt[ok] += 1.0
    mc_mean_taus_plugin /= np.maximum(1.0, mc_valid_cnt)
    wg_obs_mean = float(np.mean(obs_per_task_taus))
    wg_q025, wg_q50, wg_q975 = np.percentile(mc_mean_taus_plugin, [2.5, 50.0, 97.5])
    worldgym_per_task_meta = {
        "n_tasks_nondegenerate": len(obs_per_task_taus),
        "n_real_per_task": 10,
        "observed_mean_per_task_tau": round(wg_obs_mean, 4),
        "oracle_mean_per_task_tau_mean": round(float(np.mean(mc_mean_taus_plugin)), 4),
        "oracle_mean_per_task_tau_ci95": [round(float(wg_q025), 4), round(float(wg_q975), 4)],
        "p_deatt_one_sided": round(float(np.mean(mc_mean_taus_plugin <= wg_obs_mean + 1e-12)), 5),
        "verdict": "GENUINE_PROXY_FAILURE" if wg_obs_mean < float(wg_q025) else "ATTENUATION_CONSISTENT",
    }

    # 3) WorldEval (2505.19017): ALL 3 tasks x {All-9, NonZero-4}, n_real=40
    we = data["worldeval_2505_19017"]
    for ti, tname in enumerate(we["task_names"]):
        all_p = [r["neg_fid"][ti] for r in we["rows"]]
        all_r = [r["real_sr"][ti] for r in we["rows"]]
        panels.append(analyze_panel(f"WorldEval|{tname}|All9", "WorldEval", all_p, all_r, 40, n_mc=args.n_mc, seed=sd + 200 + ti * 4))
        nz_p = [r["neg_fid"][ti] for r in we["rows"] if r["real_sr"][ti] > 0]
        nz_r = [r["real_sr"][ti] for r in we["rows"] if r["real_sr"][ti] > 0]
        if len(nz_p) >= 3:
            panels.append(analyze_panel(f"WorldEval|{tname}|NonZero{len(nz_p)}", "WorldEval", nz_p, nz_r, 40, n_mc=args.n_mc, seed=sd + 202 + ti * 4))

    # 4) Ctrl-World (2510.10125): Pooled-21, n_real=20
    cw_rows = data["ctrlworld_2510_10125"]["rows"]
    panels.append(analyze_panel(
        "CtrlWorld|Pooled21_PiFamily", "CtrlWorld",
        [r["sr_wm"] for r in cw_rows], [r["sr_real"] for r in cw_rows], 20, n_mc=args.n_mc, seed=sd + 300,
    ))

    # 5) WorldArena 2.0 (2605.17912): ALL 4 real columns (n=10) + 2 averaged real roles (n_eff=20) vs RoboTwin & LIBERO
    wa2 = data["worldarena2_2605_17912"]["models"]
    ms = list(wa2.keys())
    rt_eng = [0.5 * (wa2[m][0] + wa2[m][1]) for m in ms]
    rt_pln = [0.5 * (wa2[m][2] + wa2[m][3]) for m in ms]
    lib_eng = [wa2[m][4] for m in ms]
    lib_pln = [wa2[m][5] for m in ms]
    real_eng_avg = [0.5 * (wa2[m][6] + wa2[m][7]) for m in ms]
    real_pln_avg = [0.5 * (wa2[m][8] + wa2[m][9]) for m in ms]
    wa2_specs = [
        ("WorldArena2|RoboTwin_vs_RealEng_Avg20", rt_eng, real_eng_avg, 20),
        ("WorldArena2|LIBERO_vs_RealEng_Avg20", lib_eng, real_eng_avg, 20),
        ("WorldArena2|RoboTwin_vs_RealPln_Avg20", rt_pln, real_pln_avg, 20),
        ("WorldArena2|LIBERO_vs_RealPln_Avg20", lib_pln, real_pln_avg, 20),
        ("WorldArena2|RoboTwin_vs_RealPln_Pour10", rt_pln, [wa2[m][8] for m in ms], 10),
        ("WorldArena2|RoboTwin_vs_RealPln_Wipe10", rt_pln, [wa2[m][9] for m in ms], 10),
        ("WorldArena2|LIBERO_vs_RealPln_Pour10", lib_pln, [wa2[m][8] for m in ms], 10),
        ("WorldArena2|LIBERO_vs_RealPln_Wipe10", lib_pln, [wa2[m][9] for m in ms], 10),
    ]
    for wi, (pid, px, rl, nr) in enumerate(wa2_specs):
        panels.append(analyze_panel(pid, "WorldArena2", px, rl, nr, n_mc=args.n_mc, seed=sd + 400 + wi * 2))

    # Aggregate breakdown by verdict (both Plug-in and Jeffreys)
    def _counts(key: str) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for p in panels:
            v = p[key]["verdict"]
            c[v] = c.get(v, 0) + 1
        return c

    summary = {
        "n_panels_total": len(panels),
        "verdict_counts_plugin": _counts("oracle_null_plugin"),
        "verdict_counts_jeffreys": _counts("oracle_null_jeffreys"),
        "worldgym_per_task_meta": worldgym_per_task_meta,
    }
    payload = {
        "experiment": "POSITION_MERGED_GATE_P0_ORACLE_DEATTENUATION",
        "uses_robodojo": False,
        "config": {
            "n_mc": args.n_mc,
            "seed": args.seed,
            "data_public_sha256": data_sha,
        },
        "summary": summary,
        "panels": panels,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "status": "completed",
    }
    out_p = pathlib.Path(args.out_json)
    atomic_write_json(out_p, payload)

    print(f"=== [POSITION GATE P0 COMPLETE] n_panels={len(panels)} | elapsed={payload['elapsed_s']}s ===")
    print("  Verdict counts (Plug-in) :", summary["verdict_counts_plugin"])
    print("  Verdict counts (Jeffreys):", summary["verdict_counts_jeffreys"])
    print("  WorldGym Per-Task Meta   :", json.dumps(worldgym_per_task_meta))
    print("\n--- PANEL BREAKDOWN ---")
    for p in panels:
        ob = p["observed"]
        op = p["oracle_null_plugin"]
        oj = p["oracle_null_jeffreys"]
        print(
            f"  {p['panel_id']:42s} | n={str(p['n_real_trials']):2s} | obs_tau={str(ob['tau']):>7s} (p_perm={str(ob['tau_p_exact_perm']):>7s}) "
            f"| OrcPlug={op['tau_oracle_mean']:+.3f} {op['tau_oracle_ci95']} [{op['verdict']}] "
            f"| OrcJeff={oj['tau_oracle_mean']:+.3f} [{oj['verdict']}]"
        )


if __name__ == "__main__":
    main()
