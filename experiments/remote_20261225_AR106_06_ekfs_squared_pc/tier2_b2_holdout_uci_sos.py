"""Tier-2 / Confirm Job T2-2: Strict G5 Holdout ([201..205]) Core Deep HCLT, SoS-PC (M=4, 16) & Unseen pumsb_star.

Strictly writes ONLY to `results/tier2_b2_holdout_uci_sos.json`.
Leaves all 19 Stage-0 historical JSONs strictly untouched.
Uses ONLY strictly frozen Stage-0 validation-selected hyperparameters — ZERO tuning on holdout seeds.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from ekfs_pc_core import set_strict_fp32
from hclt_squared_pc import HCLTSquaredPC, build_chow_liu_tree
from stage0a_benchmark import load_ucla_uci_dataset
from stage0b_hclt_benchmark import run_hclt_arm
from stage0c_step1_a2_a3a_baselines import run_cirkit_squared_hclt, run_hclt_veto_arm, run_pyjuice_param_matched


def _summarize_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    tes = [float(r["test_nll_at_best_valid"]) for r in runs]
    vas = [float(r["best_valid_nll"]) for r in runs]
    ws = [float(r.get("pure_train_wall_s", r.get("total_train_wall_s", 0.0))) for r in runs]
    n = len(runs)
    # 95% Student-t critical value for df = n - 1
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    std = float(np.std(tes, ddof=1)) if n > 1 else 0.0
    ci95 = float(t_crit * std / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n_seeds": n,
        "seeds": [int(r["seed"]) for r in runs],
        "n_params": int(runs[0].get("n_params", 0)),
        "test_nll_mean": float(np.mean(tes)),
        "test_nll_std": float(np.std(tes)),
        "test_nll_sample_std": std,
        "test_nll_ci95_half": ci95,
        "valid_nll_mean": float(np.mean(vas)),
        "wall_s_mean": float(np.mean(ws)),
        "nan_count": int(sum(1 for r in runs if r.get("nan_detected", False))),
        "per_seed_test_nll": tes,
    }


def _paired_delta(kfs_runs: List[Dict[str, Any]], base_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    k_map = {int(r["seed"]): float(r["test_nll_at_best_valid"]) for r in kfs_runs}
    b_map = {int(r["seed"]): float(r["test_nll_at_best_valid"]) for r in base_runs}
    common = sorted(set(k_map) & set(b_map))
    diffs = [k_map[s] - b_map[s] for s in common]
    n = len(diffs)
    mean_d = float(np.mean(diffs)) if n else 0.0
    std_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    t_stat = float(mean_d / (std_d / math.sqrt(n))) if (n > 1 and std_d > 1e-12) else 0.0
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    ci95 = float(t_crit * std_d / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n_paired": n,
        "delta_mean": mean_d,
        "delta_std": std_d,
        "delta_ci95_half": ci95,
        "paired_t_stat": t_stat,
        "kfs_wins_per_seed": int(sum(1 for d in diffs if d < 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--pydeps-dir", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    data_root = Path(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_seeds = [201, 202, 203, 204, 205]
    t0 = time.perf_counter()

    payload: Dict[str, Any] = (
        json.loads(out_path.read_text())
        if out_path.exists()
        else {
            "meta": {
                "script": "tier2_b2_holdout_uci_sos.py",
                "stage": "tier2_confirm_g5_holdout_uci_sos",
                "device": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                "holdout_seeds": holdout_seeds,
                "g5_disjoint_from_dev_seeds": True,
                "hyperparams_frozen_from_stage0": True,
            },
            "holdout_hclt_m1": {},
            "holdout_sos_plants": {},
            "summary": {},
        }
    )

    def _rebuild_summary() -> None:
        s: Dict[str, Any] = {"hclt_m1": {}, "sos_plants": {}}
        for ds, dv in payload["holdout_hclt_m1"].items():
            ds_s: Dict[str, Any] = {"arms": {}, "paired_vs_exact_kfs": {}}
            for arm, rs in dv.get("runs", {}).items():
                if rs:
                    ds_s["arms"][arm] = _summarize_runs(rs)
            kfs_rs = dv.get("runs", {}).get("Uniform_Exact_KFS_Cholesky", [])
            if kfs_rs:
                for arm, rs in dv.get("runs", {}).items():
                    if arm != "Uniform_Exact_KFS_Cholesky" and rs:
                        ds_s["paired_vs_exact_kfs"][arm] = _paired_delta(kfs_rs, rs)
            s["hclt_m1"][ds] = ds_s
        for mk, mv in payload["holdout_sos_plants"].items():
            m_s: Dict[str, Any] = {"arms": {}, "paired_vs_exact_kfs": {}}
            for arm, rs in mv.get("runs", {}).items():
                if rs:
                    m_s["arms"][arm] = _summarize_runs(rs)
            kfs_rs = mv.get("runs", {}).get("Uniform_Exact_KFS_Cholesky", [])
            if kfs_rs:
                for arm, rs in mv.get("runs", {}).items():
                    if arm != "Uniform_Exact_KFS_Cholesky" and rs:
                        m_s["paired_vs_exact_kfs"][arm] = _paired_delta(kfs_rs, rs)
            s["sos_plants"][mk] = m_s
        payload["summary"] = s

    def _save() -> None:
        el = time.perf_counter() - t0
        payload["meta"]["total_wall_s"] = el
        payload["meta"]["total_gpuh"] = el / 3600.0
        _rebuild_summary()
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    # ======================== 1) plants M=1 (5 holdout seeds [201..205], 35 ep) ========================
    X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, "plants")
    cl_p = build_chow_liu_tree(X_tr_np, is_continuous=False)
    X_tr_p = torch.tensor(X_tr_np, dtype=torch.long, device=device)
    X_va_p = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te_p = torch.tensor(X_te_np, dtype=torch.long, device=device)
    bs_p = min(512, max(64, int(X_tr_np.shape[0] // 12)))

    p_entry = payload["holdout_hclt_m1"].setdefault("plants", {"D": int(X_tr_p.shape[1]), "H": int(cl_p["max_depth"]), "K": 32, "epochs": 35, "runs": {}})
    print("\n=== T2-2 (1/4): plants True HCLT M=1 (5 Holdout Seeds [201..205], 35 ep, Frozen HPs) ===", flush=True)
    for arm, lr, kind in [
        ("Uniform_Exact_KFS_Cholesky", 0.25, "hclt"),
        ("Uniform_Sphere_Muon", 1e-3, "veto"),
        ("Uniform_Sphere_EmpSOAP_Fixed", 3e-4, "veto"),
        ("Uniform_Sphere_AdamW", 5e-4, "hclt"),
    ]:
        rs = p_entry["runs"].setdefault(arm, [])
        done_s = {int(r["seed"]) for r in rs}
        for sd in holdout_seeds:
            if sd in done_s:
                continue
            if kind == "hclt":
                r = run_hclt_arm(arm, cl_p, X_tr_p, X_va_p, X_te_p, 32, 1, 35, bs_p, sd, lr, 1e-3, 5, 0.05, device)
            else:
                r = run_hclt_veto_arm(arm, cl_p, X_tr_p, X_va_p, X_te_p, 32, 35, bs_p, sd, lr, 1e-3, 5, 0.05, device)
            rs.append(r)
            print(f"  [plants M1 {arm:28s} s{sd}] test={r['test_nll_at_best_valid']:.4f} wall={r['total_train_wall_s']:.1f}s", flush=True)
            _save()

    if "PyJuice_Cat2_ParamMatched" not in p_entry["runs"]:
        pj = run_pyjuice_param_matched(args.pydeps_dir, X_tr_np, X_va_np, X_te_np, target_n_params=80000, K_base=32, epochs=35, batch_size=bs_p, seeds=holdout_seeds, device=device)
        p_entry["runs"]["PyJuice_Cat2_ParamMatched"] = pj["PyJuice_Cat2_ParamMatched"]
        st = _summarize_runs(pj["PyJuice_Cat2_ParamMatched"])
        print(f"  [plants M1 PyJuice_Cat2_ParamMatched  ] K={pj['K_matched']} test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f}", flush=True)
        _save()

    rs_ck = p_entry["runs"].setdefault("Cirkit_031_SquaredHCLT_AdamW", [])
    done_ck = {int(r["seed"]) for r in rs_ck}
    for sd in holdout_seeds:
        if sd in done_ck:
            continue
        r = run_cirkit_squared_hclt(args.pydeps_dir, X_tr_np, X_va_np, X_te_np, 32, 35, bs_p, sd, 1e-2, device)
        rs_ck.append(r)
        print(f"  [plants M1 Cirkit_031_SquaredHCLT     s{sd}] test={r['test_nll_at_best_valid']:.4f} wall={r['total_train_wall_s']:.1f}s", flush=True)
        _save()

    # ======================== 2) plants SoS-HCLT M=4 & M=16 (5 holdout seeds [201..205], 35 ep) ========================
    for M_val in [4, 16]:
        mk = f"M{M_val}"
        m_entry = payload["holdout_sos_plants"].setdefault(mk, {"D": int(X_tr_p.shape[1]), "H": int(cl_p["max_depth"]), "K": 32, "M": M_val, "epochs": 35, "runs": {}})
        print(f"\n=== T2-2 (2/4): plants SoS-HCLT {mk} (5 Holdout Seeds [201..205], 35 ep) ===", flush=True)
        for arm, lr in [
            ("Uniform_Exact_KFS_Cholesky", 0.25),
            ("Uniform_Sphere_AdamW", 5e-4),
            ("Uniform_Diag_AGF_Adam", 3e-3),
        ]:
            rs = m_entry["runs"].setdefault(arm, [])
            done_s = {int(r["seed"]) for r in rs}
            for sd in holdout_seeds:
                if sd in done_s:
                    continue
                r = run_hclt_arm(arm, cl_p, X_tr_p, X_va_p, X_te_p, 32, M_val, 35, bs_p, sd, lr, 1e-3, 5, 0.05, device)
                rs.append(r)
                print(f"  [plants SoS-{mk} {arm:26s} s{sd}] test={r['test_nll_at_best_valid']:.4f} wall={r['total_train_wall_s']:.1f}s", flush=True)
                _save()

    # ======================== 3) baudio M=1 (5 holdout seeds [201..205], 35 ep) ========================
    X_tr_b, X_va_b, X_te_b = load_ucla_uci_dataset(data_root, "baudio")
    cl_b = build_chow_liu_tree(X_tr_b, is_continuous=False)
    Xtr_b = torch.tensor(X_tr_b, dtype=torch.long, device=device)
    Xva_b = torch.tensor(X_va_b, dtype=torch.long, device=device)
    Xte_b = torch.tensor(X_te_b, dtype=torch.long, device=device)
    bs_b = min(512, max(64, int(X_tr_b.shape[0] // 12)))

    b_entry = payload["holdout_hclt_m1"].setdefault("baudio", {"D": int(Xtr_b.shape[1]), "H": int(cl_b["max_depth"]), "K": 32, "epochs": 35, "runs": {}})
    print("\n=== T2-2 (3/4): baudio True HCLT M=1 (5 Holdout Seeds [201..205], 35 ep, Frozen HPs) ===", flush=True)
    for arm, lr, kind in [
        ("Uniform_Exact_KFS_Cholesky", 0.25, "hclt"),
        ("Uniform_Sphere_Muon", 1e-3, "veto"),
        ("Uniform_Sphere_EmpSOAP_Fixed", 3e-4, "veto"),
        ("Uniform_Sphere_AdamW", 1e-4, "hclt"),
    ]:
        rs = b_entry["runs"].setdefault(arm, [])
        done_s = {int(r["seed"]) for r in rs}
        for sd in holdout_seeds:
            if sd in done_s:
                continue
            if kind == "hclt":
                r = run_hclt_arm(arm, cl_b, Xtr_b, Xva_b, Xte_b, 32, 1, 35, bs_b, sd, lr, 1e-3, 5, 0.05, device)
            else:
                r = run_hclt_veto_arm(arm, cl_b, Xtr_b, Xva_b, Xte_b, 32, 35, bs_b, sd, lr, 1e-3, 5, 0.05, device)
            rs.append(r)
            print(f"  [baudio M1 {arm:28s} s{sd}] test={r['test_nll_at_best_valid']:.4f} wall={r['total_train_wall_s']:.1f}s", flush=True)
            _save()

    if "PyJuice_Cat2_ParamMatched" not in b_entry["runs"]:
        pj = run_pyjuice_param_matched(args.pydeps_dir, X_tr_b, X_va_b, X_te_b, target_n_params=116000, K_base=32, epochs=35, batch_size=bs_b, seeds=holdout_seeds, device=device)
        b_entry["runs"]["PyJuice_Cat2_ParamMatched"] = pj["PyJuice_Cat2_ParamMatched"]
        st = _summarize_runs(pj["PyJuice_Cat2_ParamMatched"])
        print(f"  [baudio M1 PyJuice_Cat2_ParamMatched  ] K={pj['K_matched']} test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f}", flush=True)
        _save()

    # ======================== 4) Unseen deep UCI pumsb_star (D=163, 3 holdout seeds [201..203], 25 ep) ========================
    X_tr_u, X_va_u, X_te_u = load_ucla_uci_dataset(data_root, "pumsb_star")
    cl_u = build_chow_liu_tree(X_tr_u, is_continuous=False)
    Xtr_u = torch.tensor(X_tr_u, dtype=torch.long, device=device)
    Xva_u = torch.tensor(X_va_u, dtype=torch.long, device=device)
    Xte_u = torch.tensor(X_te_u, dtype=torch.long, device=device)
    bs_u = min(512, max(64, int(X_tr_u.shape[0] // 12)))
    m_tmp = HCLTSquaredPC(cl_u, num_channels=32, num_components=1, num_categories=2, device=torch.device("cpu"))
    np_u = sum(p.numel() for p in m_tmp.parameters())
    del m_tmp
    u_seeds = [201, 202, 203]
    u_entry = payload["holdout_hclt_m1"].setdefault("pumsb_star", {"D": int(Xtr_u.shape[1]), "H": int(cl_u["max_depth"]), "K": 32, "epochs": 25, "runs": {}})
    print(f"\n=== T2-2 (4/4): Unseen pumsb_star (D={Xtr_u.shape[1]}, H={cl_u['max_depth']}, params={np_u}, Holdout [201..203], 25 ep) ===", flush=True)
    for arm, lr, kind in [
        ("Uniform_Exact_KFS_Cholesky", 0.25, "hclt"),
        ("Uniform_Sphere_Muon", 1e-3, "veto"),
        ("Uniform_Sphere_EmpSOAP_Fixed", 3e-4, "veto"),
        ("Uniform_Sphere_AdamW", 2e-4, "hclt"),
    ]:
        rs = u_entry["runs"].setdefault(arm, [])
        done_s = {int(r["seed"]) for r in rs}
        for sd in u_seeds:
            if sd in done_s:
                continue
            if kind == "hclt":
                r = run_hclt_arm(arm, cl_u, Xtr_u, Xva_u, Xte_u, 32, 1, 25, bs_u, sd, lr, 1e-3, 5, 0.05, device)
            else:
                r = run_hclt_veto_arm(arm, cl_u, Xtr_u, Xva_u, Xte_u, 32, 25, bs_u, sd, lr, 1e-3, 5, 0.05, device)
            rs.append(r)
            print(f"  [pumsb_star {arm:28s} s{sd}] test={r['test_nll_at_best_valid']:.4f} wall={r['total_train_wall_s']:.1f}s", flush=True)
            _save()
    if "PyJuice_Cat2_ParamMatched" not in u_entry["runs"]:
        pj = run_pyjuice_param_matched(args.pydeps_dir, X_tr_u, X_va_u, X_te_u, target_n_params=int(np_u * 1.08), K_base=32, epochs=25, batch_size=bs_u, seeds=u_seeds, device=device)
        u_entry["runs"]["PyJuice_Cat2_ParamMatched"] = pj["PyJuice_Cat2_ParamMatched"]
        _save()

    tot = time.perf_counter() - t0
    print(f"\nTIER2 T2-2 ALL DONE in {tot:.1f}s ({tot/3600:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
