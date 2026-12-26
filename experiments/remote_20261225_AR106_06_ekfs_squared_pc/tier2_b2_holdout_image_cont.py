"""Tier-2 / Confirm Job T2-3: Strict G5 Holdout ([201..205]) High-D Spatial Images & Continuous L^2-RBF PCs.

Strictly writes ONLY to `results/tier2_b2_holdout_image_cont.json`.
Leaves all 19 Stage-0 historical JSONs strictly untouched.
Uses ONLY strictly frozen Stage-0 validation-selected hyperparameters — ZERO tuning on holdout seeds.

Benchmarks (strictly disjoint holdout_seeds = [201, 202, 203, 204, 205]):
  1) Binarized MNIST (D=784, K=64, 12 ep, 5 holdout seeds)
  2) Binarized FashionMNIST (D=784, K=64, 12 ep, 5 holdout seeds) — NEW 2nd high-D spatial image suite
  3) digits_dequant_d64 Continuous L^2-RBF HCLT (D=64, H=26, 30 ep, 5 holdout seeds)
  4) mnist14_cont_d196 Continuous L^2-RBF HCLT (D=196, H=24, 20 ep, 5 holdout seeds)
  5) fashion14_cont_d196 Continuous L^2-RBF HCLT (D=196, 15 ep, 3 holdout seeds) — NEW continuous suite
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from baselines_squared_pc import SphereAdamWCosine
from ekfs_pc_core import DiagAGFAdamOptimizer, ExactKFSCholeskyOptimizer, set_strict_fp32
from hclt_squared_pc import HCLTSquaredPC, build_chow_liu_tree, fit_gaussian_rbf_basis
from stage0a_benchmark import run_single_arm
from stage0b_tucker_and_continuous import eval_cont_hclt_nll, load_continuous_benchmarks
from stage0c_r3_emp_muon_gate import run_cont_hclt_veto_arm
from tier2_b1_and_b2_boundaries import run_cont_adamw_arm
from tier2_b2_holdout_uci_sos import _paired_delta, _summarize_runs
from verify_2c_real_mnist import load_binarized_mnist, morton_z_order_28x28


def load_fashion_mnist_splits(fashion_root: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load deterministic Binarized FashionMNIST (D=784) + 14x14 Continuous FashionMNIST (D=196)."""
    from torchvision.datasets import FashionMNIST

    ds_tr = FashionMNIST(root=str(fashion_root), train=True, download=False)
    ds_te = FashionMNIST(root=str(fashion_root), train=False, download=False)
    X_all = ds_tr.data.numpy()  # (60000, 28, 28) uint8
    X_test_raw = ds_te.data.numpy()  # (10000, 28, 28) uint8

    # Fixed deterministic 50k train / 10k valid split (seed=0 permutation)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X_all))
    X_tr_raw = X_all[idx[:50000]]
    X_va_raw = X_all[idx[50000:]]

    # Static binarization (> 127)
    bin_tr = (X_tr_raw.reshape(-1, 784) > 127).astype(np.int64)
    bin_va = (X_va_raw.reshape(-1, 784) > 127).astype(np.int64)
    bin_te = (X_test_raw.reshape(-1, 784) > 127).astype(np.int64)

    # 14x14 continuous pooled + dequantized + standardized
    def _pool14(arr: np.ndarray) -> np.ndarray:
        a = arr.astype(np.float64) / 255.0
        a14 = a.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(-1, 196)
        r_loc = np.random.default_rng(42)
        return a14 + r_loc.uniform(0.0, 1.0 / 255.0, size=a14.shape)

    c_tr = _pool14(X_tr_raw)
    c_va = _pool14(X_va_raw)
    c_te = _pool14(X_test_raw)
    mu = c_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(c_tr.std(axis=0, keepdims=True), 1e-3)
    return bin_tr, bin_va, bin_te, (c_tr - mu) / sd, (c_va - mu) / sd, (c_te - mu) / sd


def run_cont_kfs_or_diag(
    arm: str,
    cl_tree: Dict[str, Any],
    centers: np.ndarray,
    sigmas: np.ndarray,
    G0: np.ndarray,
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_te: torch.Tensor,
    epochs: int,
    batch_size: int,
    seed: int,
    lr: float,
    device: torch.device,
) -> Dict[str, Any]:
    set_strict_fp32()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HCLTSquaredPC(
        cl_tree=cl_tree, num_channels=32, num_components=1, leaf_type="gaussian_rbf",
        rbf_centers=centers, rbf_sigmas=sigmas, rbf_G0=G0,
        init_mode="uniform", sphere_init=True, dtype=torch.float32, device=device,
    )
    spe = max(1, (X_tr.shape[0] + batch_size - 1) // batch_size)
    tot_s = epochs * spe
    warm = max(1, int(0.10 * tot_s))
    if arm == "Uniform_Exact_KFS_Cholesky":
        opt: Any = ExactKFSCholeskyOptimizer(
            model, lr=lr, damping=1e-2, kl_clip=0.05, t_chol=5,
            momentum=0.0, use_jvp_tr=True, lm_adaptive=True, a_inner_floor=1e-12,
        )
    elif arm == "Uniform_Diag_AGF_Adam":
        opt = DiagAGFAdamOptimizer(model, lr=lr, damping=1e-2, grad_clip_norm=1.0)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    v0, te0 = eval_cont_hclt_nll(model, X_va), eval_cont_hclt_nll(model, X_te)
    bv, bte, bep = v0, te0, 0
    curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": v0, "test_nll": te0}]
    cw, nan_f, gs = 0.0, False, 0
    for ep in range(1, epochs + 1):
        perm = torch.randperm(X_tr.shape[0], device=device)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for st in range(0, X_tr.shape[0], batch_size):
            xb = X_tr[perm[st : st + batch_size]]
            gs += 1
            mult = gs / float(warm) if gs <= warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (gs - warm) / max(1, tot_s - warm))))
            opt.lr = lr * mult
            is_kfs = arm == "Uniform_Exact_KFS_Cholesky"
            nb, gi = model.fast_step_gradients(xb, precomputed_gram_info=getattr(opt, "cached_gram_info", None), add_grad_log_z=(not is_kfs))
            if is_kfs:
                opt.step(gi, data_grad_only=True)
            else:
                opt.step(gi)
            if not math.isfinite(nb):
                nan_f = True
                break
        torch.cuda.synchronize()
        cw += time.perf_counter() - ts
        if nan_f:
            break
        ve, tee = eval_cont_hclt_nll(model, X_va), eval_cont_hclt_nll(model, X_te)
        if not math.isfinite(ve):
            nan_f = True
            break
        if ve < bv:
            bv, bte, bep = ve, tee, ep
        curve.append({"epoch": ep, "wall_s": cw, "valid_nll": ve, "test_nll": tee})
    np_cnt = sum(p.numel() for p in model.parameters())
    del model, opt
    torch.cuda.empty_cache()
    return {
        "arm": arm, "seed": seed, "lr": lr, "K": 32, "n_params": np_cnt,
        "total_train_wall_s": cw, "nan_detected": nan_f,
        "best_valid_nll": bv, "test_nll_at_best_valid": bte, "best_epoch": bep, "curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--fashion-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    data_root = Path(args.data_root)
    fashion_root = Path(args.fashion_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_seeds = [201, 202, 203, 204, 205]
    t0 = time.perf_counter()

    payload: Dict[str, Any] = (
        json.loads(out_path.read_text())
        if out_path.exists()
        else {
            "meta": {
                "script": "tier2_b2_holdout_image_cont.py",
                "stage": "tier2_confirm_g5_holdout_image_continuous",
                "device": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                "holdout_seeds": holdout_seeds,
                "g5_disjoint_from_dev_seeds": True,
                "hyperparams_frozen_from_stage0": True,
            },
            "holdout_spatial_images": {},
            "holdout_continuous_l2_rbf": {},
            "summary": {},
        }
    )

    def _rebuild_summary() -> None:
        s: Dict[str, Any] = {"spatial_images": {}, "continuous_l2_rbf": {}}
        for ds, dv in payload["holdout_spatial_images"].items():
            ds_s: Dict[str, Any] = {"arms": {}, "paired_vs_exact_kfs": {}}
            for arm, rs in dv.get("runs", {}).items():
                if rs:
                    st = _summarize_runs(rs)
                    st["test_bpd_mean"] = st["test_nll_mean"] / (784.0 * math.log(2.0))
                    ds_s["arms"][arm] = st
            kfs_rs = dv.get("runs", {}).get("Uniform_Exact_KFS_Cholesky", [])
            if kfs_rs:
                for arm, rs in dv.get("runs", {}).items():
                    if arm != "Uniform_Exact_KFS_Cholesky" and rs:
                        pd = _paired_delta(kfs_rs, rs)
                        pd["delta_bpd"] = pd["delta_mean"] / (784.0 * math.log(2.0))
                        ds_s["paired_vs_exact_kfs"][arm] = pd
            s["spatial_images"][ds] = ds_s
        for ds, dv in payload["holdout_continuous_l2_rbf"].items():
            ds_s = {"arms": {}, "paired_vs_exact_kfs": {}}
            for arm, rs in dv.get("runs", {}).items():
                if rs:
                    ds_s["arms"][arm] = _summarize_runs(rs)
            kfs_rs = dv.get("runs", {}).get("Uniform_Exact_KFS_Cholesky", [])
            if kfs_rs:
                for arm, rs in dv.get("runs", {}).items():
                    if arm != "Uniform_Exact_KFS_Cholesky" and rs:
                        ds_s["paired_vs_exact_kfs"][arm] = _paired_delta(kfs_rs, rs)
            s["continuous_l2_rbf"][ds] = ds_s
        payload["summary"] = s

    def _save() -> None:
        el = time.perf_counter() - t0
        payload["meta"]["total_wall_s"] = el
        payload["meta"]["total_gpuh"] = el / 3600.0
        _rebuild_summary()
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    var_order = morton_z_order_28x28()

    # ======================== 1) Binarized MNIST D=784 K=64 (12 ep, 5 holdout seeds [201..205]) ========================
    Xtr_m, Xva_m, Xte_m = load_binarized_mnist(data_root)
    t_tr_m = torch.tensor(Xtr_m, dtype=torch.long, device=device)
    t_va_m = torch.tensor(Xva_m, dtype=torch.long, device=device)
    t_te_m = torch.tensor(Xte_m, dtype=torch.long, device=device)
    m_entry = payload["holdout_spatial_images"].setdefault("binarized_mnist_k64", {"D": 784, "K": 64, "epochs": 12, "runs": {}})
    print("\n=== T2-3 (1/5): Binarized MNIST D=784 K=64 (5 Holdout Seeds [201..205], 12 ep) ===", flush=True)
    for arm, lr, damp, klc in [
        ("Uniform_Exact_KFS_Cholesky", 0.5, 1e-2, 0.02),
        ("Ortho_Sphere_AdamW", 2e-4, 1e-3, 0.05),
        ("Uniform_Sphere_AdamW", 5e-4, 1e-3, 0.05),
        ("Uniform_Sphere_Muon", 1e-3, 1e-3, 0.05),
        ("Uniform_Diag_AGF_Adam", 1e-3, 1e-3, 0.05),
    ]:
        rs = m_entry["runs"].setdefault(arm, [])
        done_s = {int(r["seed"]) for r in rs}
        for sd in holdout_seeds:
            if sd in done_s:
                continue
            r = run_single_arm(
                arm=arm, X_tr=t_tr_m, X_va=t_va_m, X_te=t_te_m, var_order=var_order,
                K=64, M=1, epochs=12, batch_size=256, seed=sd, lr=lr,
                damping=damp, t_eig=5, kl_clip=klc, eig_mode="eigh",
                init_mode="ortho", use_jvp_tr=True, device=device,
            )
            r["test_bpd_at_best_valid"] = r["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
            rs.append(r)
            print(f"  [MNIST-HO {arm:28s} s{sd}] test={r['test_nll_at_best_valid']:.4f} ({r['test_bpd_at_best_valid']:.4f} bpd) wall={r['total_train_wall_s']:.1f}s", flush=True)
            _save()

    # ======================== 2) Binarized FashionMNIST D=784 K=64 (12 ep, 5 holdout seeds [201..205]) ========================
    fashion_ok = (fashion_root / "FashionMNIST" / "raw").exists()
    f_c_tr = f_c_va = f_c_te = None
    if fashion_ok:
        f_b_tr, f_b_va, f_b_te, f_c_tr, f_c_va, f_c_te = load_fashion_mnist_splits(fashion_root)
        t_tr_f = torch.tensor(f_b_tr, dtype=torch.long, device=device)
        t_va_f = torch.tensor(f_b_va, dtype=torch.long, device=device)
        t_te_f = torch.tensor(f_b_te, dtype=torch.long, device=device)
        f_entry = payload["holdout_spatial_images"].setdefault("binarized_fashion_mnist_k64", {"D": 784, "K": 64, "epochs": 12, "runs": {}})
        print("\n=== T2-3 (2/5): Binarized FashionMNIST D=784 K=64 (5 Holdout Seeds [201..205], 12 ep) ===", flush=True)
        for arm, lr, damp, klc in [
            ("Uniform_Exact_KFS_Cholesky", 0.5, 1e-2, 0.02),
            ("Ortho_Sphere_AdamW", 2e-4, 1e-3, 0.05),
            ("Uniform_Sphere_Muon", 1e-3, 1e-3, 0.05),
            ("Uniform_Diag_AGF_Adam", 1e-3, 1e-3, 0.05),
        ]:
            rs = f_entry["runs"].setdefault(arm, [])
            done_s = {int(r["seed"]) for r in rs}
            for sd in holdout_seeds:
                if sd in done_s:
                    continue
                r = run_single_arm(
                    arm=arm, X_tr=t_tr_f, X_va=t_va_f, X_te=t_te_f, var_order=var_order,
                    K=64, M=1, epochs=12, batch_size=256, seed=sd, lr=lr,
                    damping=damp, t_eig=5, kl_clip=klc, eig_mode="eigh",
                    init_mode="ortho", use_jvp_tr=True, device=device,
                )
                r["test_bpd_at_best_valid"] = r["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
                rs.append(r)
                print(f"  [FashionMNIST-HO {arm:22s} s{sd}] test={r['test_nll_at_best_valid']:.4f} ({r['test_bpd_at_best_valid']:.4f} bpd) wall={r['total_train_wall_s']:.1f}s", flush=True)
                _save()

    # ======================== 3) digits_dequant_d64 Continuous L^2-RBF (30 ep, 5 holdout seeds [201..205]) ========================
    benches = load_continuous_benchmarks(data_root)
    d_tr, d_va, d_te = benches["digits_dequant_d64"]
    cl_d = build_chow_liu_tree(d_tr, is_continuous=True)
    c_d, s_d, G0_d = fit_gaussian_rbf_basis(d_tr, num_basis=12, bw_scale=1.0)
    td_tr = torch.tensor(d_tr, dtype=torch.float32, device=device)
    td_va = torch.tensor(d_va, dtype=torch.float32, device=device)
    td_te = torch.tensor(d_te, dtype=torch.float32, device=device)
    bs_d = min(512, max(64, len(d_tr) // 10))
    d_entry = payload["holdout_continuous_l2_rbf"].setdefault("digits_dequant_d64", {"D": 64, "H": int(cl_d["max_depth"]), "K": 32, "epochs": 30, "runs": {}})
    print("\n=== T2-3 (3/5): digits_dequant_d64 Continuous L^2-RBF (5 Holdout Seeds [201..205], 30 ep) ===", flush=True)
    for arm, lr, kind in [
        ("Uniform_Exact_KFS_Cholesky", 0.5, "kfs"),
        ("Uniform_Sphere_EmpSOAP_Fixed", 1e-3, "veto"),
        ("Uniform_Sphere_Muon", 3e-3, "veto"),
        ("Uniform_Sphere_AdamW", 1e-3, "adamw"),
        ("Uniform_Diag_AGF_Adam", 3e-3, "kfs"),
    ]:
        rs = d_entry["runs"].setdefault(arm, [])
        done_s = {int(r["seed"]) for r in rs}
        for sd in holdout_seeds:
            if sd in done_s:
                continue
            if kind == "kfs":
                r = run_cont_kfs_or_diag(arm, cl_d, c_d, s_d, G0_d, td_tr, td_va, td_te, 30, bs_d, sd, lr, device)
            elif kind == "veto":
                r = run_cont_hclt_veto_arm(arm, cl_d, c_d, s_d, G0_d, td_tr, td_va, td_te, 32, 30, bs_d, sd, lr, device)
            else:
                r = run_cont_adamw_arm(cl_d, c_d, s_d, G0_d, td_tr, td_va, td_te, 30, bs_d, sd, lr, device)
            rs.append(r)
            print(f"  [digits-HO {arm:28s} s{sd}] test={r['test_nll_at_best_valid']:.4f} wall={r['total_train_wall_s']:.1f}s", flush=True)
            _save()

    # ======================== 4) mnist14_cont_d196 Continuous L^2-RBF (20 ep, 5 holdout seeds [201..205]) ========================
    m14_tr, m14_va, m14_te = benches["mnist14_cont_d196"]
    cl_14 = build_chow_liu_tree(m14_tr[:8000], is_continuous=True)
    c_14, s_14, G0_14 = fit_gaussian_rbf_basis(m14_tr, num_basis=12, bw_scale=1.0)
    tm14_tr = torch.tensor(m14_tr, dtype=torch.float32, device=device)
    tm14_va = torch.tensor(m14_va, dtype=torch.float32, device=device)
    tm14_te = torch.tensor(m14_te, dtype=torch.float32, device=device)
    m14_entry = payload["holdout_continuous_l2_rbf"].setdefault("mnist14_cont_d196", {"D": 196, "H": int(cl_14["max_depth"]), "K": 32, "epochs": 20, "runs": {}})
    print("\n=== T2-3 (4/5): mnist14_cont_d196 Continuous L^2-RBF (5 Holdout Seeds [201..205], 20 ep) ===", flush=True)
    for arm, lr, kind in [
        ("Uniform_Exact_KFS_Cholesky", 0.5, "kfs"),
        ("Uniform_Sphere_EmpSOAP_Fixed", 1e-3, "veto"),
        ("Uniform_Sphere_Muon", 3e-3, "veto"),
        ("Uniform_Sphere_AdamW", 5e-4, "adamw"),
    ]:
        rs = m14_entry["runs"].setdefault(arm, [])
        done_s = {int(r["seed"]) for r in rs}
        for sd in holdout_seeds:
            if sd in done_s:
                continue
            if kind == "kfs":
                r = run_cont_kfs_or_diag(arm, cl_14, c_14, s_14, G0_14, tm14_tr, tm14_va, tm14_te, 20, 512, sd, lr, device)
            elif kind == "veto":
                r = run_cont_hclt_veto_arm(arm, cl_14, c_14, s_14, G0_14, tm14_tr, tm14_va, tm14_te, 32, 20, 512, sd, lr, device)
            else:
                r = run_cont_adamw_arm(cl_14, c_14, s_14, G0_14, tm14_tr, tm14_va, tm14_te, 20, 512, sd, lr, device)
            rs.append(r)
            print(f"  [mnist14-HO {arm:27s} s{sd}] test={r['test_nll_at_best_valid']:.4f} wall={r['total_train_wall_s']:.1f}s", flush=True)
            _save()

    # ======================== 5) fashion14_cont_d196 Continuous L^2-RBF (15 ep, 3 holdout seeds [201..203]) ========================
    if fashion_ok and f_c_tr is not None:
        cl_f14 = build_chow_liu_tree(f_c_tr[:8000], is_continuous=True)
        c_f14, s_f14, G0_f14 = fit_gaussian_rbf_basis(f_c_tr, num_basis=12, bw_scale=1.0)
        tf14_tr = torch.tensor(f_c_tr, dtype=torch.float32, device=device)
        tf14_va = torch.tensor(f_c_va, dtype=torch.float32, device=device)
        tf14_te = torch.tensor(f_c_te, dtype=torch.float32, device=device)
        f14_entry = payload["holdout_continuous_l2_rbf"].setdefault("fashion14_cont_d196", {"D": 196, "H": int(cl_f14["max_depth"]), "K": 32, "epochs": 15, "runs": {}})
        print("\n=== T2-3 (5/5): fashion14_cont_d196 Continuous L^2-RBF (3 Holdout Seeds [201..203], 15 ep) ===", flush=True)
        for arm, lr, kind in [
            ("Uniform_Exact_KFS_Cholesky", 0.5, "kfs"),
            ("Uniform_Sphere_EmpSOAP_Fixed", 1e-3, "veto"),
            ("Uniform_Sphere_Muon", 3e-3, "veto"),
            ("Uniform_Sphere_AdamW", 5e-4, "adamw"),
        ]:
            rs = f14_entry["runs"].setdefault(arm, [])
            done_s = {int(r["seed"]) for r in rs}
            for sd in [201, 202, 203]:
                if sd in done_s:
                    continue
                if kind == "kfs":
                    r = run_cont_kfs_or_diag(arm, cl_f14, c_f14, s_f14, G0_f14, tf14_tr, tf14_va, tf14_te, 15, 512, sd, lr, device)
                elif kind == "veto":
                    r = run_cont_hclt_veto_arm(arm, cl_f14, c_f14, s_f14, G0_f14, tf14_tr, tf14_va, tf14_te, 32, 15, 512, sd, lr, device)
                else:
                    r = run_cont_adamw_arm(cl_f14, c_f14, s_f14, G0_f14, tf14_tr, tf14_va, tf14_te, 15, 512, sd, lr, device)
                rs.append(r)
                print(f"  [fashion14-HO {arm:25s} s{sd}] test={r['test_nll_at_best_valid']:.4f} wall={r['total_train_wall_s']:.1f}s", flush=True)
                _save()

    tot = time.perf_counter() - t0
    print(f"\nTIER2 T2-3 ALL DONE in {tot:.1f}s ({tot/3600:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
