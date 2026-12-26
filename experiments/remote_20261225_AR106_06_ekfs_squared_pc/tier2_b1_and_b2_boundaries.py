"""Tier-2 / Confirm Job T2-1: B1 (MNIST K=64 Muon 3-seed + EmpSOAP t_eig Pareto) & B2 Boundaries.

Strictly writes ONLY to `results/tier2_b1_and_b2_boundaries.json`.
Leaves all 19 Stage-0 historical JSONs strictly untouched.
ZERO short-epoch cosine screening: every LR candidate runs for FULL epochs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from baselines_squared_pc import SphereAdamWCosine, SphereEmpSOAPOptimizer, SphereMuonOptimizer
from ekfs_pc_core import ExactKFSCholeskyOptimizer, SquaredTreePC, set_strict_fp32
from hclt_squared_pc import HCLTSquaredPC, build_chow_liu_tree, fit_gaussian_rbf_basis
from stage0a_benchmark import evaluate_nll, load_ucla_uci_dataset, run_single_arm
from stage0b_hclt_benchmark import run_hclt_arm
from stage0b_tucker_and_continuous import eval_cont_hclt_nll, load_continuous_benchmarks
from stage0c_r3_emp_muon_gate import full_epoch_interior_tune_and_3seeds, run_cont_hclt_veto_arm
from verify_2c_real_mnist import load_binarized_mnist, morton_z_order_28x28


def run_mnist_k64_custom_kfs(
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_te: torch.Tensor,
    var_order: List[int],
    epochs: int,
    seed: int,
    t_chol: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Run Exact-KFS-Cholesky on MNIST D=784 K=64 with configurable t_chol for speed-accuracy Pareto."""
    set_strict_fp32()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SquaredTreePC(
        num_vars=784, num_channels=64, num_components=1, num_categories=2,
        sphere_init=True, init_mode="uniform", var_order=var_order,
        dtype=torch.float32, device=device,
    )
    n_train = X_tr.shape[0]
    bs = 256
    spe = (n_train + bs - 1) // bs
    tot_s = epochs * spe
    warm = max(1, int(0.10 * tot_s))
    opt = ExactKFSCholeskyOptimizer(
        model, lr=0.5, damping=1e-2, kl_clip=0.02, t_chol=t_chol,
        momentum=0.0, use_jvp_tr=True, lm_adaptive=True, a_inner_floor=1e-12,
    )
    v0, te0 = evaluate_nll(model, X_va), evaluate_nll(model, X_te)
    bv, bte, bep = v0, te0, 0
    curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": v0, "test_nll": te0}]
    cw, nan_f, gs = 0.0, False, 0
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 9999)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_train, generator=gen, device=device)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for st in range(0, n_train, bs):
            gs += 1
            mult = gs / float(warm) if gs <= warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (gs - warm) / max(1, tot_s - warm))))
            opt.lr = 0.5 * mult
            xb = X_tr[perm[st : st + bs]]
            nb, gi = model.fast_step_gradients(xb, precomputed_gram_info=opt.cached_gram_info, add_grad_log_z=False)
            opt.step(gi, data_grad_only=True)
            if not math.isfinite(nb):
                nan_f = True
                break
        torch.cuda.synchronize()
        cw += time.perf_counter() - ts
        if nan_f:
            break
        ve, tee = evaluate_nll(model, X_va), evaluate_nll(model, X_te)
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
        "arm": f"Uniform_Exact_KFS_Cholesky_tchol{t_chol}",
        "t_chol": t_chol, "seed": seed, "lr": 0.5, "n_params": np_cnt,
        "total_train_wall_s": cw, "nan_detected": nan_f,
        "best_valid_nll": bv, "test_nll_at_best_valid": bte,
        "test_bpd_at_best_valid": bte / (784.0 * math.log(2.0)),
        "best_epoch": bep, "curve": curve,
    }


def run_cont_adamw_arm(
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
    opt = SphereAdamWCosine(model, lr=lr, total_steps=epochs * spe, warmup_frac=0.10, grad_clip_norm=1.0)
    v0, te0 = eval_cont_hclt_nll(model, X_va), eval_cont_hclt_nll(model, X_te)
    bv, bte, bep = v0, te0, 0
    curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": v0, "test_nll": te0}]
    cw, nan_f = 0.0, False
    for ep in range(1, epochs + 1):
        perm = torch.randperm(X_tr.shape[0], device=device)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for st in range(0, X_tr.shape[0], batch_size):
            nb, _ = model.fast_step_gradients(X_tr[perm[st : st + batch_size]], precomputed_gram_info=None, add_grad_log_z=True)
            opt.step()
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
        "arm": "Uniform_Sphere_AdamW", "seed": seed, "lr": lr, "K": 32, "n_params": np_cnt,
        "total_train_wall_s": cw, "nan_detected": nan_f,
        "best_valid_nll": bv, "test_nll_at_best_valid": bte, "best_epoch": bep, "curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    data_root = Path(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    dev_seeds = [101, 102, 103]

    payload: Dict[str, Any] = (
        json.loads(out_path.read_text())
        if out_path.exists()
        else {
            "meta": {
                "script": "tier2_b1_and_b2_boundaries.py",
                "stage": "tier2_confirm_b1_and_b2_boundaries",
                "device": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                "dev_seeds_for_boundary_closure": dev_seeds,
            },
            "b1_mnist_k64_muon_and_pareto": {},
            "b2_1_digits_muon_upper_lr": {},
            "b2_2_mnist14_cont_detrunc": {},
            "b2_3_accidents_interventions": {},
        }
    )

    def _save() -> None:
        el = time.perf_counter() - t0
        payload["meta"]["total_wall_s"] = el
        payload["meta"]["total_gpuh"] = el / 3600.0
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    # ======================== B1: MNIST K=64 Muon 3-seed + full LR sweep & EmpSOAP t_eig Pareto ========================
    X_tr_m, X_va_m, X_te_m = load_binarized_mnist(data_root)
    Xtr_m = torch.tensor(X_tr_m, dtype=torch.long, device=device)
    Xva_m = torch.tensor(X_va_m, dtype=torch.long, device=device)
    Xte_m = torch.tensor(X_te_m, dtype=torch.long, device=device)
    var_order = morton_z_order_28x28()

    b1 = payload["b1_mnist_k64_muon_and_pareto"]
    if "muon_full_lr_3seeds" not in b1:
        print("\n=== B1a: MNIST D=784 K=64 Uniform_Sphere_Muon FULL 12 ep (LR sweep {3e-4,1e-3,3e-3,1e-2} + 3 seeds) ===", flush=True)
        def _run_muon(sd: int, lv: float) -> Dict[str, Any]:
            r = run_single_arm(
                arm="Uniform_Sphere_Muon", X_tr=Xtr_m, X_va=Xva_m, X_te=Xte_m, var_order=var_order,
                K=64, M=1, epochs=12, batch_size=256, seed=sd, lr=lv,
                damping=1e-3, t_eig=5, kl_clip=0.05, eig_mode="eigh",
                init_mode="ortho", use_jvp_tr=True, device=device,
            )
            r["test_bpd_at_best_valid"] = r["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
            return r
        res_m = full_epoch_interior_tune_and_3seeds(
            _run_muon, lr_grid=[3e-4, 1e-3, 3e-3, 1e-2], lower_ext=[1e-4],
            seeds=dev_seeds, tag="B1_mnist_Muon_12ep",
        )
        res_m["stats"]["test_bpd_mean"] = res_m["stats"]["test_nll_mean"] / (784.0 * math.log(2.0))
        b1["muon_full_lr_3seeds"] = res_m
        st = res_m["stats"]
        print(f"  => [B1a MNIST Muon 12ep] lr={st['lr']:g} test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f} ({st['test_bpd_mean']:.4f} bpd) wall={st['wall_s_mean']:.1f}s", flush=True)
        _save()

    # B1b: EmpSOAP_Fixed t_eig in {50, 20} speed-accuracy Pareto + Exact-KFS t_chol in {1, 5, 10}
    pareto = b1.setdefault("speed_accuracy_pareto", {})
    for tc in [1, 5, 10]:
        key = f"Exact_KFS_Cholesky_tchol{tc}"
        if key not in pareto:
            print(f"\n=== B1b Pareto: {key} (MNIST K=64 12 ep, s101) ===", flush=True)
            r = run_mnist_k64_custom_kfs(Xtr_m, Xva_m, Xte_m, var_order, 12, 101, tc, device)
            pareto[key] = r
            print(f"  => [{key}] test={r['test_nll_at_best_valid']:.4f} ({r['test_bpd_at_best_valid']:.4f} bpd) wall={r['total_train_wall_s']:.1f}s", flush=True)
            _save()

    if "EmpSOAP_Fixed_teig50" not in pareto:
        print("\n=== B1b Pareto: EmpSOAP_Fixed t_eig=50 (MNIST K=64 12 ep, LR {3e-4, 1e-3}, 3 seeds) ===", flush=True)
        def _run_soap50(sd: int, lv: float) -> Dict[str, Any]:
            r = run_single_arm(
                arm="Uniform_Sphere_EmpSOAP", X_tr=Xtr_m, X_va=Xva_m, X_te=Xte_m, var_order=var_order,
                K=64, M=1, epochs=12, batch_size=256, seed=sd, lr=lv,
                damping=1e-3, t_eig=50, kl_clip=0.05, eig_mode="eigh",
                init_mode="ortho", use_jvp_tr=True, device=device,
            )
            r["test_bpd_at_best_valid"] = r["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
            return r
        res_s50 = full_epoch_interior_tune_and_3seeds(
            _run_soap50, lr_grid=[3e-4, 1e-3], lower_ext=[1e-4],
            seeds=dev_seeds, tag="B1_mnist_EmpSOAP_teig50",
        )
        res_s50["stats"]["test_bpd_mean"] = res_s50["stats"]["test_nll_mean"] / (784.0 * math.log(2.0))
        pareto["EmpSOAP_Fixed_teig50"] = res_s50
        st = res_s50["stats"]
        print(f"  => [EmpSOAP teig50] lr={st['lr']:g} test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f} ({st['test_bpd_mean']:.4f} bpd) wall={st['wall_s_mean']:.1f}s", flush=True)
        _save()

    if "EmpSOAP_Fixed_teig20_s101" not in pareto:
        best_soap_lr = pareto["EmpSOAP_Fixed_teig50"]["selected_lr"]
        print(f"\n=== B1b Pareto: EmpSOAP_Fixed t_eig=20 (MNIST K=64 12 ep, lr={best_soap_lr:g}, s101) ===", flush=True)
        r = run_single_arm(
            arm="Uniform_Sphere_EmpSOAP", X_tr=Xtr_m, X_va=Xva_m, X_te=Xte_m, var_order=var_order,
            K=64, M=1, epochs=12, batch_size=256, seed=101, lr=best_soap_lr,
            damping=1e-3, t_eig=20, kl_clip=0.05, eig_mode="eigh",
            init_mode="ortho", use_jvp_tr=True, device=device,
        )
        r["test_bpd_at_best_valid"] = r["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
        pareto["EmpSOAP_Fixed_teig20_s101"] = r
        print(f"  => [EmpSOAP teig20 s101] test={r['test_nll_at_best_valid']:.4f} ({r['test_bpd_at_best_valid']:.4f} bpd) wall={r['total_train_wall_s']:.1f}s", flush=True)
        _save()

    # ======================== B2 ①: digits_dequant_d64 Muon upper-edge LR check (1e-2, 3e-2) ========================
    if not payload["b2_1_digits_muon_upper_lr"]:
        benches = load_continuous_benchmarks(data_root)
        Xtr_np, Xva_np, Xte_np = benches["digits_dequant_d64"]
        cl_d = build_chow_liu_tree(Xtr_np, is_continuous=True)
        c_d, s_d, G0_d = fit_gaussian_rbf_basis(Xtr_np, num_basis=12, bw_scale=1.0)
        Xtr_d = torch.tensor(Xtr_np, dtype=torch.float32, device=device)
        Xva_d = torch.tensor(Xva_np, dtype=torch.float32, device=device)
        Xte_d = torch.tensor(Xte_np, dtype=torch.float32, device=device)
        bs_d = min(512, max(64, len(Xtr_np) // 10))
        print("\n=== B2-1: digits_dequant_d64 Muon upper-edge LR {1e-2, 3e-2} (FULL 30 ep, 3 seeds) ===", flush=True)
        res_du = full_epoch_interior_tune_and_3seeds(
            lambda sd, lv: run_cont_hclt_veto_arm("Uniform_Sphere_Muon", cl_d, c_d, s_d, G0_d, Xtr_d, Xva_d, Xte_d, 32, 30, bs_d, sd, lv, device),
            lr_grid=[1e-2, 3e-2], lower_ext=[], seeds=dev_seeds, tag="B2_digits_Muon_upper",
        )
        payload["b2_1_digits_muon_upper_lr"] = res_du
        st = res_du["stats"]
        print(f"  => [B2-1 digits Muon upper] lr={st['lr']:g} test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f} (vs Exact-KFS 48.8947)", flush=True)
        _save()

    # ======================== B2 ③: accidents high-damping / kl_clip mechanistic interventions ========================
    acc_int = payload["b2_3_accidents_interventions"]
    if len(acc_int) < 4:
        X_tr_a, X_va_a, X_te_a = load_ucla_uci_dataset(data_root, "accidents")
        cl_a = build_chow_liu_tree(X_tr_a, is_continuous=False)
        Xtr_a = torch.tensor(X_tr_a, dtype=torch.long, device=device)
        Xva_a = torch.tensor(X_va_a, dtype=torch.long, device=device)
        Xte_a = torch.tensor(X_te_a, dtype=torch.long, device=device)
        print("\n=== B2-3: accidents High-Damping / KL-Clip Mechanistic Interventions (FULL 35 ep, s101) ===", flush=True)
        for label, damp, klc, tc in [
            ("KFS_d1e-2_kl0.05_t5", 1e-2, 0.05, 5),
            ("KFS_d3e-2_kl0.02_t5", 3e-2, 0.02, 5),
            ("KFS_d1e-1_kl0.10_t5", 1e-1, 0.10, 5),
            ("KFS_d1e-2_kl0.15_t1", 1e-2, 0.15, 1),
        ]:
            if label in acc_int:
                continue
            r = run_hclt_arm(
                arm="Uniform_Exact_KFS_Cholesky", cl_tree=cl_a,
                X_tr=Xtr_a, X_va=Xva_a, X_te=Xte_a,
                K=32, M=1, epochs=35, batch_size=512, seed=101, lr=0.5,
                damping=damp, t_eig=tc, kl_clip=klc, device=device,
            )
            cb = r["curve"][min(int(r["best_epoch"]), len(r["curve"]) - 1)]
            ce = r["curve"][-1]
            acc_int[label] = {
                "damping": damp, "kl_clip": klc, "t_chol": tc, "best_epoch": int(r["best_epoch"]),
                "train_nll_at_best": float(cb["train_nll"]),
                "best_valid_nll": float(r["best_valid_nll"]),
                "test_nll_at_best": float(r["test_nll_at_best_valid"]),
                "final_train_nll": float(ce["train_nll"]),
                "final_valid_nll": float(ce["valid_nll"]),
                "generalization_gap_end": float(ce["valid_nll"] - ce["train_nll"]),
                "wall_s": float(r["total_train_wall_s"]),
                "cond_end": r["cond_end"],
            }
            print(f"  [{label:22s}] tr@best={cb['train_nll']:.4f} val={r['best_valid_nll']:.4f} test={r['test_nll_at_best_valid']:.4f} kA={r['cond_end'].get('median_kappa_A', 0):.2e} wall={r['total_train_wall_s']:.1f}s", flush=True)
            _save()

    # ======================== B2 ②: mnist14_cont_d196 lower-LR de-truncation (FULL 30 ep, 3 seeds) ========================
    m14 = payload["b2_2_mnist14_cont_detrunc"]
    if len(m14) < 3:
        benches = load_continuous_benchmarks(data_root)
        Xtr_np, Xva_np, Xte_np = benches["mnist14_cont_d196"]
        cl_14 = build_chow_liu_tree(Xtr_np[:8000], is_continuous=True)
        c_14, s_14, G0_14 = fit_gaussian_rbf_basis(Xtr_np, num_basis=12, bw_scale=1.0)
        Xtr_14 = torch.tensor(Xtr_np, dtype=torch.float32, device=device)
        Xva_14 = torch.tensor(Xva_np, dtype=torch.float32, device=device)
        Xte_14 = torch.tensor(Xte_np, dtype=torch.float32, device=device)
        if "Uniform_Sphere_AdamW" not in m14:
            print("\n=== B2-2: mnist14_cont_d196 Uniform_Sphere_AdamW lower-LR (FULL 30 ep, 3 seeds) ===", flush=True)
            res_14a = full_epoch_interior_tune_and_3seeds(
                lambda sd, lv: run_cont_adamw_arm(cl_14, c_14, s_14, G0_14, Xtr_14, Xva_14, Xte_14, 30, 512, sd, lv, device),
                lr_grid=[1e-4, 2e-4, 5e-4], lower_ext=[5e-5], seeds=dev_seeds, tag="B2_mnist14_AdamW_30ep",
            )
            m14["Uniform_Sphere_AdamW"] = res_14a
            st = res_14a["stats"]
            print(f"  => [B2-2 mnist14 AdamW 30ep] lr={st['lr']:g} test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f} (vs Exact-KFS 198.5084)", flush=True)
            _save()
        for arm, grid in [
            ("Uniform_Sphere_EmpSOAP_Fixed", [3e-4, 1e-3]),
            ("Uniform_Sphere_Muon", [1e-3, 3e-3]),
        ]:
            if arm in m14:
                continue
            print(f"\n=== B2-2: mnist14_cont_d196 {arm} (FULL 30 ep, 3 seeds) ===", flush=True)
            res_14v = full_epoch_interior_tune_and_3seeds(
                lambda sd, lv, a=arm: run_cont_hclt_veto_arm(a, cl_14, c_14, s_14, G0_14, Xtr_14, Xva_14, Xte_14, 32, 30, 512, sd, lv, device),
                lr_grid=grid, lower_ext=[], seeds=dev_seeds, tag=f"B2_mnist14_{arm}_30ep",
            )
            m14[arm] = res_14v
            st = res_14v["stats"]
            print(f"  => [B2-2 mnist14 {arm} 30ep] lr={st['lr']:g} test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f} (vs Exact-KFS 198.5084)", flush=True)
            _save()

    tot = time.perf_counter() - t0
    print(f"\nTIER2 T2-1 ALL DONE in {tot:.1f}s ({tot/3600:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
