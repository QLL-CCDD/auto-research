#!/usr/bin/env python3
"""
AR106-06 Tier-2 T4 (<= 0.317 GPUh = 1140s):
Holdout G5 [201..205] Steelman Polish using the newly discovered T1 strict-interior LRs:
  1) Binarized MNIST D=784 K=64 (12 ep, 5 holdout seeds [201..205]): Uniform_Sphere_Muon at lr=3e-4
  2) Binarized FashionMNIST D=784 K=64 (12 ep, 5 holdout seeds [201..205]): Uniform_Sphere_Muon at lr=3e-4
  3) baudio True HCLT M=1 (35 ep, 5 holdout seeds [201..205]): PyJuice_Cat2_ParamMatched (K_matched >= 1.0x params)
  4) mnist14_cont_d196 Continuous L^2-RBF (20 ep, 5 holdout seeds [201..205]): Uniform_Sphere_EmpSOAP_Fixed at lr=3e-4
  5) mnist14_cont_d196 Continuous L^2-RBF (20 ep, 5 holdout seeds [201..205]): Uniform_Sphere_AdamW at lr=2e-4 (if time remains)

Strict FP32 (allow_tf32=False), incremental JSON save after every single seed.
Zero modifications to any Stage-0 or T1/T2/T3 JSONs.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from hclt_squared_pc import build_chow_liu_tree, fit_gaussian_rbf_basis
from stage0a_benchmark import load_ucla_uci_dataset, run_single_arm
from stage0b_tucker_and_continuous import load_continuous_benchmarks
from stage0c_r3_emp_muon_gate import run_cont_hclt_veto_arm
from stage0c_step1_a2_a3a_baselines import run_pyjuice_param_matched
from tier2_b1_and_b2_boundaries import run_cont_adamw_arm
from tier2_b2_holdout_image_cont import load_fashion_mnist_splits
from verify_2c_real_mnist import load_binarized_mnist, morton_z_order_28x28


def _summarize_runs(runs: list[dict], include_bpd: bool = False) -> dict:
    if not runs:
        return {"n_seeds": 0}
    ts = [float(r["test_nll_at_best_valid"]) for r in runs]
    vs = [float(r["best_valid_nll"]) for r in runs]
    ws = [float(r["total_train_wall_s"]) for r in runs]
    n = len(ts)
    mean_t = float(np.mean(ts))
    std_t = float(np.std(ts, ddof=1)) if n > 1 else 0.0
    se_t = std_t / math.sqrt(n) if n > 1 else 0.0
    ci95 = (2.7764451051977987 if n == 5 else 4.302652729911275 if n == 3 else 1.96) * se_t
    out = {
        "n_seeds": n,
        "seeds": [int(r["seed"]) for r in runs],
        "lr": float(runs[0].get("lr", 0.0)),
        "n_params": int(runs[0].get("n_params", 0)),
        "test_nll_mean": mean_t,
        "test_nll_std": std_t,
        "test_nll_ci95_half": float(ci95),
        "valid_nll_mean": float(np.mean(vs)),
        "wall_s_mean": float(np.mean(ws)),
        "nan_count": int(sum(1 for r in runs if r.get("nan_detected"))),
    }
    if include_bpd:
        out["test_bpd_mean"] = mean_t / (784.0 * math.log(2.0))
        out["test_bpd_std"] = std_t / (784.0 * math.log(2.0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--fashion-root", required=True)
    ap.add_argument("--pydeps-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)
    fashion_root = Path(args.fashion_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    holdout_seeds = [201, 202, 203, 204, 205]

    payload: dict = {
        "meta": {
            "script": "tier2_t4_holdout_steelman_polish.py",
            "stage": "tier2_confirm_holdout_steelman_polish",
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "holdout_seeds": holdout_seeds,
            "dev_seeds_excluded": [42, 101, 102, 103],
        },
        "holdout_spatial_images_muon_lr3e4": {},
        "holdout_baudio_pyjuice_pm": {},
        "holdout_mnist14_cont_interior_lrs": {},
        "summary": {},
    }
    if out_path.exists():
        try:
            payload = json.loads(out_path.read_text())
        except Exception:
            pass

    def _save() -> None:
        el = time.perf_counter() - t0
        payload["meta"]["total_wall_s"] = el
        payload["meta"]["total_gpuh"] = el / 3600.0
        s = {
            "spatial_images_muon_lr3e4": {},
            "baudio_pyjuice_pm": {},
            "mnist14_cont_interior_lrs": {},
        }
        for ds, dv in payload["holdout_spatial_images_muon_lr3e4"].items():
            rs = dv.get("runs", {}).get("Uniform_Sphere_Muon_lr3e4", [])
            if rs:
                s["spatial_images_muon_lr3e4"][ds] = _summarize_runs(rs, include_bpd=True)
        bpj = payload["holdout_baudio_pyjuice_pm"].get("runs", [])
        if bpj:
            st = _summarize_runs(bpj, include_bpd=False)
            st["K_matched"] = int(payload["holdout_baudio_pyjuice_pm"].get("K_matched", 0))
            s["baudio_pyjuice_pm"] = st
        for arm, rs in payload["holdout_mnist14_cont_interior_lrs"].get("runs", {}).items():
            if rs:
                s["mnist14_cont_interior_lrs"][arm] = _summarize_runs(rs, include_bpd=False)
        payload["summary"] = s
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    var_order = morton_z_order_28x28()

    # 1) Binarized MNIST D=784 K=64 Muon lr=3e-4 (5 holdout seeds [201..205])
    Xtr_m, Xva_m, Xte_m = load_binarized_mnist(data_root)
    t_tr_m = torch.tensor(Xtr_m, dtype=torch.long, device=device)
    t_va_m = torch.tensor(Xva_m, dtype=torch.long, device=device)
    t_te_m = torch.tensor(Xte_m, dtype=torch.long, device=device)
    m_ent = payload["holdout_spatial_images_muon_lr3e4"].setdefault(
        "binarized_mnist_k64", {"D": 784, "K": 64, "epochs": 12, "runs": {}}
    )
    rs_m = m_ent["runs"].setdefault("Uniform_Sphere_Muon_lr3e4", [])
    done_m = {int(r["seed"]) for r in rs_m}
    print("\n=== T2-4 (1/4): Binarized MNIST D=784 K=64 Muon lr=3e-4 (Holdout [201..205]) ===", flush=True)
    for sd in holdout_seeds:
        if sd in done_m:
            continue
        r = run_single_arm(
            arm="Uniform_Sphere_Muon", X_tr=t_tr_m, X_va=t_va_m, X_te=t_te_m, var_order=var_order,
            K=64, M=1, epochs=12, batch_size=256, seed=sd, lr=3e-4,
            damping=1e-3, t_eig=5, kl_clip=0.05, eig_mode="eigh",
            init_mode="ortho", use_jvp_tr=True, device=device,
        )
        r["test_bpd_at_best_valid"] = r["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
        rs_m.append(r)
        print(f"  [MNIST-HO Muon lr=3e-4 s{sd}] test={r['test_nll_at_best_valid']:.4f} ({r['test_bpd_at_best_valid']:.4f} bpd) wall={r['total_train_wall_s']:.1f}s", flush=True)
        _save()

    # 2) Binarized FashionMNIST D=784 K=64 Muon lr=3e-4 (5 holdout seeds [201..205])
    f_b_tr, f_b_va, f_b_te, _, _, _ = load_fashion_mnist_splits(fashion_root)
    t_tr_f = torch.tensor(f_b_tr, dtype=torch.long, device=device)
    t_va_f = torch.tensor(f_b_va, dtype=torch.long, device=device)
    t_te_f = torch.tensor(f_b_te, dtype=torch.long, device=device)
    f_ent = payload["holdout_spatial_images_muon_lr3e4"].setdefault(
        "binarized_fashion_mnist_k64", {"D": 784, "K": 64, "epochs": 12, "runs": {}}
    )
    rs_f = f_ent["runs"].setdefault("Uniform_Sphere_Muon_lr3e4", [])
    done_f = {int(r["seed"]) for r in rs_f}
    print("\n=== T2-4 (2/4): Binarized FashionMNIST D=784 K=64 Muon lr=3e-4 (Holdout [201..205]) ===", flush=True)
    for sd in holdout_seeds:
        if sd in done_f:
            continue
        r = run_single_arm(
            arm="Uniform_Sphere_Muon", X_tr=t_tr_f, X_va=t_va_f, X_te=t_te_f, var_order=var_order,
            K=64, M=1, epochs=12, batch_size=256, seed=sd, lr=3e-4,
            damping=1e-3, t_eig=5, kl_clip=0.05, eig_mode="eigh",
            init_mode="ortho", use_jvp_tr=True, device=device,
        )
        r["test_bpd_at_best_valid"] = r["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
        rs_f.append(r)
        print(f"  [FashionMNIST-HO Muon lr=3e-4 s{sd}] test={r['test_nll_at_best_valid']:.4f} ({r['test_bpd_at_best_valid']:.4f} bpd) wall={r['total_train_wall_s']:.1f}s", flush=True)
        _save()

    # 3) baudio True HCLT M=1 PyJuice_Cat2_ParamMatched (5 holdout seeds [201..205])
    if not payload["holdout_baudio_pyjuice_pm"].get("runs"):
        print("\n=== T2-4 (3/4): baudio PyJuice_Cat2_ParamMatched (Holdout [201..205]) ===", flush=True)
        X_tr_b, X_va_b, X_te_b = load_ucla_uci_dataset(data_root, "baudio")
        bs_b = min(512, max(64, int(X_tr_b.shape[0] // 12)))
        pj = run_pyjuice_param_matched(
            args.pydeps_dir, X_tr_b, X_va_b, X_te_b,
            target_n_params=116000, K_base=32, epochs=35, batch_size=bs_b,
            seeds=holdout_seeds, device=device,
        )
        payload["holdout_baudio_pyjuice_pm"] = {
            "K_matched": int(pj["K_matched"]),
            "runs": pj["PyJuice_Cat2_ParamMatched"],
        }
        st = _summarize_runs(pj["PyJuice_Cat2_ParamMatched"])
        print(f"  [baudio PyJuice_PM K={pj['K_matched']}] test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f}", flush=True)
        _save()

    # 4) mnist14_cont_d196 Continuous L^2-RBF (20 ep, Holdout [201..205]) with T1 verified interior LRs:
    #    EmpSOAP_Fixed lr=3e-4, then AdamW lr=2e-4
    benches = load_continuous_benchmarks(data_root)
    m14_tr, m14_va, m14_te = benches["mnist14_cont_d196"]
    cl_14 = build_chow_liu_tree(m14_tr[:8000], is_continuous=True)
    c_14, s_14, G0_14 = fit_gaussian_rbf_basis(m14_tr, num_basis=12, bw_scale=1.0)
    tm14_tr = torch.tensor(m14_tr, dtype=torch.float32, device=device)
    tm14_va = torch.tensor(m14_va, dtype=torch.float32, device=device)
    tm14_te = torch.tensor(m14_te, dtype=torch.float32, device=device)
    m14_runs = payload["holdout_mnist14_cont_interior_lrs"].setdefault("runs", {})
    payload["holdout_mnist14_cont_interior_lrs"]["D"] = 196
    payload["holdout_mnist14_cont_interior_lrs"]["H"] = int(cl_14["max_depth"])
    payload["holdout_mnist14_cont_interior_lrs"]["K"] = 32
    payload["holdout_mnist14_cont_interior_lrs"]["epochs"] = 20
    print("\n=== T2-4 (4/4): mnist14_cont_d196 Interior-LR Holdout [201..205] (20 ep) ===", flush=True)
    for arm_key, arm_fn, lr, kind in [
        ("Uniform_Sphere_EmpSOAP_Fixed_lr3e4", "Uniform_Sphere_EmpSOAP_Fixed", 3e-4, "veto"),
        ("Uniform_Sphere_AdamW_lr2e4", "Uniform_Sphere_AdamW", 2e-4, "adamw"),
    ]:
        rs = m14_runs.setdefault(arm_key, [])
        done_s = {int(r["seed"]) for r in rs}
        for sd in holdout_seeds:
            if sd in done_s:
                continue
            if kind == "veto":
                r = run_cont_hclt_veto_arm(arm_fn, cl_14, c_14, s_14, G0_14, tm14_tr, tm14_va, tm14_te, 32, 20, 512, sd, lr, device)
            else:
                r = run_cont_adamw_arm(cl_14, c_14, s_14, G0_14, tm14_tr, tm14_va, tm14_te, 20, 512, sd, lr, device)
            rs.append(r)
            print(f"  [mnist14-HO {arm_key:34s} s{sd}] test={r['test_nll_at_best_valid']:.4f} wall={r['total_train_wall_s']:.1f}s", flush=True)
            _save()

    tot = time.perf_counter() - t0
    print(f"\nTIER2 T2-4 ALL DONE in {tot:.1f}s ({tot/3600:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
