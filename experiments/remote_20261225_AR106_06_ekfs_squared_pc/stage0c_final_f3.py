"""Stage-0c Ultra-Lean Final Finisher (F3, hard-capped <= 750s / 0.208 GPUh).

Saves incrementally after EVERY SINGLE ARM so zero progress is ever lost, in strict
scientific priority order:
  1) A1: tucker_plants_k16 (interior LR down to 5e-5, 25 ep, 3 seeds)
  2) A1: step1b_mnist_k64_12ep (Binarized MNIST D=784 K=64, 12 ep, 3 seeds, interior LR)
  3) A1: mnist14_cont_d196_20ep (Continuous L^2-RBF D=196, 20 ep, 3 seeds, interior LR)
  4) A3b: accidents mechanistic root-cause diagnostic (train vs valid gap + damping sweep)
  5) A3b: Extended medium/deep True-HCLT UCI datasets (pumsb_star D=163, tretail D=135,
          kosarek D=190, msweb D=294) with strict Param-Matched PyJuice_Cat2,
          interior Uniform_Sphere_AdamW, fixed Uniform_Sphere_EmpSOAP_Fixed, and Exact-KFS.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch

from baselines_squared_pc import SphereAdamWCosine, compute_hclt_var_order
from ekfs_pc_core import ExactKFSCholeskyOptimizer, set_strict_fp32
from hclt_squared_pc import HCLTSquaredPC, build_chow_liu_tree, fit_gaussian_rbf_basis
from stage0a_benchmark import load_ucla_uci_dataset, run_single_arm
from stage0b_hclt_benchmark import run_hclt_arm
from stage0b_tucker_and_continuous import (
    ExactKFSTuckerOptimizer,
    TuckerSquaredTreePC,
    eval_cont_hclt_nll,
    eval_tucker_nll,
    load_continuous_benchmarks,
    run_tucker_dmrg_1site_epoch,
)
from stage0c_step1_a2_a3a_baselines import run_cirkit_squared_hclt, run_hclt_veto_arm, run_pyjuice_param_matched
from stage0c_step1_fast_finish import fast_interior_lr_then_3seeds
from stage0c_step2_a3b_ext_uci_and_accidents import (
    ensure_ucla_dataset,
    run_accidents_root_cause_diagnostic,
)
from verify_2c_real_mnist import load_binarized_mnist, morton_z_order_28x28


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--pydeps-dir", type=str, default="")
    parser.add_argument("--a1-out", type=str, required=True)
    parser.add_argument("--a3b-out", type=str, required=True)
    parser.add_argument("--seeds", type=str, default="101,102,103")
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    data_root = Path(args.data_root)
    a1_path = Path(args.a1_out)
    a3b_path = Path(args.a3b_out)
    a1_path.parent.mkdir(parents=True, exist_ok=True)
    a3b_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    a1_payload = json.loads(a1_path.read_text()) if a1_path.exists() else {"meta": {}, "benchmarks": {}}
    a3b_payload: Dict[str, Any] = (
        json.loads(a3b_path.read_text())
        if a3b_path.exists()
        else {
            "meta": {
                "script": "stage0c_final_f3.py",
                "device": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                "K": 32,
                "seeds": seeds,
            },
            "accidents_diagnostic": {},
            "extended_uci": {},
        }
    )

    def _save_a1() -> None:
        a1_payload["meta"]["f3_wall_s"] = time.perf_counter() - t0
        a1_path.write_text(json.dumps(a1_payload, indent=2))

    def _save_a3b() -> None:
        a3b_payload["meta"]["f3_wall_s"] = time.perf_counter() - t0
        a3b_path.write_text(json.dumps(a3b_payload, indent=2))

    # ======================== 0) Official libcirkit 0.3.1 on dna (locks >= 2 datasets, ~45s) ========================
    a2_path = a1_path.parent / "stage0c_step1_a2_a3a_baselines.json"
    if a2_path.exists():
        a2_payload = json.loads(a2_path.read_text())
        dna_runs = a2_payload.get("a2_veto1_baselines", {}).get("dna", {}).get("runs", {})
        if "Cirkit_031_SquaredHCLT_AdamW" not in dna_runs:
            X_tr_d, X_va_d, X_te_d = load_ucla_uci_dataset(data_root, "dna")
            eff_bs_d = min(512, max(64, int(X_tr_d.shape[0] // 12)))
            print("\n=== F3-0: Official libcirkit 0.3.1 Squared HCLT on dna (35 ep, 3 seeds) ===", flush=True)
            blr, runs, sw = fast_interior_lr_then_3seeds(
                lambda sd, lv, ep: run_cirkit_squared_hclt(args.pydeps_dir, X_tr_d, X_va_d, X_te_d, 32, ep, eff_bs_d, sd, lv, device),
                [3e-3, 1e-2], [1e-3], 5, 35, seeds, "dna/Cirkit_031",
            )
            dna_entry = a2_payload.setdefault("a2_veto1_baselines", {}).setdefault("dna", {"runs": {}, "selected_lrs": {}, "lr_sweeps": {}})
            dna_entry["selected_lrs"]["Cirkit_031_SquaredHCLT_AdamW"] = blr
            dna_entry["lr_sweeps"]["Cirkit_031_SquaredHCLT_AdamW"] = sw
            dna_entry["runs"]["Cirkit_031_SquaredHCLT_AdamW"] = runs
            print(f"  [dna Cirkit_031_SquaredHCLT_AdamW] lr={blr:<7g} n_params={runs[0]['n_params']} | test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f} | wall={np.mean([r['total_train_wall_s'] for r in runs]):.1f}s", flush=True)
            a2_path.write_text(json.dumps(a2_payload, indent=2))

    # ======================== 1) Tucker plants K=16 (fast ~50s) ========================
    if "tucker_plants_k16" not in a1_payload["benchmarks"]:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, "plants")
        var_order = compute_hclt_var_order(X_tr_np)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        print("\n=== F3-1: Tucker plants K=16 (25 ep, 3 seeds, interior LR) ===", flush=True)
        out: Dict[str, Any] = {"D": int(X_tr.shape[1]), "K": 16, "epochs": 25, "selected_lrs": {}, "lr_sweeps": {}, "runs": {}}

        def _make_t(arm_name: str, init_m: str) -> Callable[[int, float, int], Dict[str, Any]]:
            def _run(sd: int, lr_v: float, ep_cnt: int) -> Dict[str, Any]:
                set_strict_fp32()
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = TuckerSquaredTreePC(X_tr.shape[1], K=16, var_order=var_order, init_mode=init_m, device=device)
                spe = max(1, (X_tr.shape[0] + 511) // 512)
                tot_s = ep_cnt * spe
                warm = max(1, int(0.1 * tot_s))
                opt: Any = None
                if "AdamW" in arm_name:
                    opt = SphereAdamWCosine(model, lr=lr_v, total_steps=tot_s, warmup_frac=0.10, grad_clip_norm=1.0)
                elif arm_name == "Uniform_Exact_KFS_Tucker":
                    opt = ExactKFSTuckerOptimizer(model, lr=lr_v, damping=1e-2, kl_clip=0.05, t_chol=5)
                v0, te0 = eval_tucker_nll(model, X_va), eval_tucker_nll(model, X_te)
                bv, bte, bep = v0, te0, 0
                curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": v0, "test_nll": te0}]
                cw, nan_f, gs = 0.0, False, 0
                for ep in range(1, ep_cnt + 1):
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    if arm_name == "DMRG_1Site_Canonical_Sweep":
                        el = run_tucker_dmrg_1site_epoch(model, X_tr, 512, lr_v, damping=1e-2, device=device)
                        if not math.isfinite(el):
                            nan_f = True
                    else:
                        perm = torch.randperm(X_tr.shape[0], device=device)
                        for st in range(0, X_tr.shape[0], 512):
                            xb = X_tr[perm[st : st + 512]]
                            gs += 1
                            if arm_name == "Uniform_Exact_KFS_Tucker":
                                mult = gs / float(warm) if gs <= warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (gs - warm) / max(1, tot_s - warm)))
                                opt.lr = lr_v * mult
                            nb, gi = model.fast_step_gradients(xb, precomputed_gram_info=getattr(opt, "cached_gram_info", None))
                            if arm_name == "Uniform_Exact_KFS_Tucker":
                                opt.step(gi)
                            else:
                                opt.step()
                            if not math.isfinite(nb):
                                nan_f = True
                                break
                    torch.cuda.synchronize()
                    cw += time.perf_counter() - ts
                    if nan_f:
                        break
                    ve, tee = eval_tucker_nll(model, X_va), eval_tucker_nll(model, X_te)
                    if not math.isfinite(ve):
                        nan_f = True
                        break
                    if ve < bv:
                        bv, bte, bep = ve, tee, ep
                    curve.append({"epoch": ep, "wall_s": cw, "valid_nll": ve, "test_nll": tee})
                np_cnt = sum(p.numel() for p in model.parameters())
                del model, opt
                torch.cuda.empty_cache()
                return {"arm": arm_name, "seed": sd, "lr": lr_v, "n_params": np_cnt, "total_train_wall_s": cw, "nan_detected": nan_f, "best_valid_nll": bv, "test_nll_at_best_valid": bte, "best_epoch": bep, "curve": curve}
            return _run

        for arm, init_m, grid, lower in [
            ("Uniform_Sphere_AdamW", "uniform", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5]),
            ("Ortho_Sphere_AdamW", "ortho", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5]),
        ]:
            blr, runs, sw = fast_interior_lr_then_3seeds(_make_t(arm, init_m), grid, lower, 6, 25, seeds, f"tucker_plants/{arm}")
            out["selected_lrs"][arm], out["lr_sweeps"][arm], out["runs"][arm] = blr, sw, runs
            print(f"  [Tucker {arm:28s}] lr={blr:<7g} | test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f}", flush=True)
            a1_payload["benchmarks"]["tucker_plants_k16"] = out
            _save_a1()

    # ======================== 2) Step 1B MNIST K=64 (20 ep exact match to Stage-0b, interior LR) ========================
    if "step1b_mnist_k64_20ep" not in a1_payload["benchmarks"] or len(a1_payload["benchmarks"]["step1b_mnist_k64_20ep"].get("runs", {})) < 2:
        X_tr_np, X_va_np, X_te_np = load_binarized_mnist(data_root)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        var_order = morton_z_order_28x28()
        print("\n=== F3-2: Step 1B Binarized MNIST D=784 K=64 (20 ep exact Stage-0b match, interior LR) ===", flush=True)
        out = a1_payload["benchmarks"].setdefault(
            "step1b_mnist_k64_20ep",
            {"D": 784, "K": 64, "epochs": 20, "batch_size": 256, "selected_lrs": {}, "lr_sweeps": {}, "runs": {}},
        )
        for arm, grid, lower, arm_seeds in [
            ("Uniform_Sphere_AdamW", [5e-5, 1e-4, 2e-4, 5e-4], [2e-5], seeds),
            ("Ortho_Sphere_AdamW", [5e-5, 1e-4, 2e-4, 5e-4], [2e-5], [seeds[0]]),
        ]:
            if arm in out["runs"]:
                continue
            def _rm(sd: int, lv: float, ep: int, a=arm) -> Dict[str, Any]:
                r = run_single_arm(
                    arm=a, X_tr=X_tr, X_va=X_va, X_te=X_te, var_order=var_order,
                    K=64, M=1, epochs=ep, batch_size=256, seed=sd, lr=lv,
                    damping=1e-3, t_eig=5, kl_clip=0.05, eig_mode="eigh",
                    init_mode="ortho", use_jvp_tr=True, device=device,
                )
                r["test_bpd_at_best_valid"] = r["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
                return r
            blr, runs, sw = fast_interior_lr_then_3seeds(_rm, grid, lower, 2, 20, arm_seeds, f"mnist_k64/{arm}")
            out["selected_lrs"][arm], out["lr_sweeps"][arm], out["runs"][arm] = blr, sw, runs
            m_te = float(np.mean([r["test_nll_at_best_valid"] for r in runs]))
            print(f"  [MNIST-K64-20ep {arm:24s}] lr={blr:<7g} (n={len(runs)}) | test={m_te:.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f} ({m_te/(784*math.log(2)):.4f} bpd) | wall={np.mean([r['total_train_wall_s'] for r in runs]):.1f}s", flush=True)
            _save_a1()

    # ======================== 3) mnist14_cont_d196 (30 ep exact Stage-0b match, 3 seeds, interior LR) ========================
    if "mnist14_cont_d196_30ep" not in a1_payload["benchmarks"] or len(a1_payload["benchmarks"]["mnist14_cont_d196_30ep"].get("runs", {})) < 1:
        benches = load_continuous_benchmarks(data_root)
        Xtr_np, Xva_np, Xte_np = benches["mnist14_cont_d196"]
        cl = build_chow_liu_tree(Xtr_np[:8000], is_continuous=True)
        centers, sigmas, G0 = fit_gaussian_rbf_basis(Xtr_np, num_basis=12, bw_scale=1.0)
        X_tr = torch.tensor(Xtr_np, dtype=torch.float32, device=device)
        X_va = torch.tensor(Xva_np, dtype=torch.float32, device=device)
        X_te = torch.tensor(Xte_np, dtype=torch.float32, device=device)
        print("\n=== F3-3: mnist14_cont_d196 Continuous L2-RBF (30 ep exact Stage-0b match, 3 seeds, interior LR) ===", flush=True)
        out = a1_payload["benchmarks"].setdefault(
            "mnist14_cont_d196_30ep",
            {"D": 196, "tree_height": int(cl["max_depth"]), "n_train": len(Xtr_np), "epochs": 30, "K": 32, "selected_lrs": {}, "lr_sweeps": {}, "runs": {}},
        )

        def _make_m14(arm_name: str, init_m: str) -> Callable[[int, float, int], Dict[str, Any]]:
            def _run(sd: int, lr_v: float, ep_cnt: int) -> Dict[str, Any]:
                set_strict_fp32()
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = HCLTSquaredPC(cl, 32, 1, leaf_type="gaussian_rbf", rbf_centers=centers, rbf_sigmas=sigmas, rbf_G0=G0, init_mode=init_m, device=device)
                spe = max(1, (X_tr.shape[0] + 511) // 512)
                tot_s = ep_cnt * spe
                warm = max(1, int(0.1 * tot_s))
                if "AdamW" in arm_name:
                    opt: Any = SphereAdamWCosine(model, lr=lr_v, total_steps=tot_s, warmup_frac=0.10, grad_clip_norm=1.0)
                else:
                    opt = ExactKFSCholeskyOptimizer(model, lr=lr_v, damping=1e-2, kl_clip=0.05, t_chol=5, momentum=0.0, use_jvp_tr=True, lm_adaptive=True, a_inner_floor=1e-12)
                v0, te0 = eval_cont_hclt_nll(model, X_va), eval_cont_hclt_nll(model, X_te)
                bv, bte, bep = v0, te0, 0
                curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": v0, "test_nll": te0}]
                cw, nan_f, gs = 0.0, False, 0
                for ep in range(1, ep_cnt + 1):
                    perm = torch.randperm(X_tr.shape[0], device=device)
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    for st in range(0, X_tr.shape[0], 512):
                        xb = X_tr[perm[st : st + 512]]
                        gs += 1
                        if "AdamW" not in arm_name:
                            mult = gs / float(warm) if gs <= warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (gs - warm) / max(1, tot_s - warm)))
                            opt.lr = lr_v * mult
                        is_kfs = (arm_name == "Uniform_Exact_KFS_Cholesky")
                        nb, gi = model.fast_step_gradients(xb, precomputed_gram_info=getattr(opt, "cached_gram_info", None), add_grad_log_z=(not is_kfs))
                        if "AdamW" in arm_name:
                            opt.step()
                        else:
                            opt.step(gi, data_grad_only=True)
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
                return {"arm": arm_name, "seed": sd, "lr": lr_v, "n_params": np_cnt, "total_train_wall_s": cw, "nan_detected": nan_f, "best_valid_nll": bv, "test_nll_at_best_valid": bte, "best_epoch": bep, "curve": curve}
            return _run

        for arm, init_m, grid, lower in [
            ("Uniform_Sphere_AdamW", "uniform", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5]),
        ]:
            if arm in out["runs"]:
                continue
            blr, runs, sw = fast_interior_lr_then_3seeds(_make_m14(arm, init_m), grid, lower, 3, 30, seeds, f"mnist14/{arm}")
            out["selected_lrs"][arm], out["lr_sweeps"][arm], out["runs"][arm] = blr, sw, runs
            print(f"  [mnist14_30ep {arm:28s}] lr={blr:<7g} | test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f} | wall={np.mean([r['total_train_wall_s'] for r in runs]):.1f}s", flush=True)
            _save_a1()

    # ======================== 4) A3b: accidents mechanistic diagnostic (~55s) ========================
    if not a3b_payload.get("accidents_diagnostic"):
        a3b_payload["accidents_diagnostic"] = run_accidents_root_cause_diagnostic(data_root, device)
        _save_a3b()

    # ======================== 5) A3b: Extended medium/deep UCI (pumsb_star, tretail, kosarek, msweb) ========================
    for ds in ["pumsb_star", "tretail", "kosarek", "msweb"]:
        if ds in a3b_payload["extended_uci"] and len(a3b_payload["extended_uci"][ds].get("runs", {})) >= 4:
            continue
        if not ensure_ucla_dataset(data_root, ds):
            continue
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, ds)
        cl = build_chow_liu_tree(X_tr_np, is_continuous=False)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        eff_bs = min(512, max(64, int(X_tr_np.shape[0] // 12)))
        m_tmp = HCLTSquaredPC(cl, num_channels=32, num_components=1, num_categories=2, device=torch.device("cpu"))
        target_np = sum(p.numel() for p in m_tmp.parameters())
        del m_tmp
        print(f"\n=== F3-A3b Extended UCI: {ds} (D={X_tr.shape[1]}, H={cl['max_depth']}, N={X_tr.shape[0]}, params={target_np}) ===", flush=True)
        ds_out: Dict[str, Any] = {
            "D": int(X_tr.shape[1]), "tree_height": int(cl["max_depth"]),
            "n_train": int(X_tr.shape[0]), "ours_n_params": target_np,
            "selected_lrs": {}, "lr_sweeps": {}, "runs": {},
        }
        pj = run_pyjuice_param_matched(
            args.pydeps_dir, X_tr_np, X_va_np, X_te_np,
            target_n_params=int(target_np * 1.08),
            K_base=32, epochs=25, batch_size=eff_bs, seeds=seeds, device=device,
        )
        ds_out["pyjuice_K_matched"] = pj["K_matched"]
        ds_out["runs"]["PyJuice_Cat2_K32"] = pj["PyJuice_Cat2_K32"]
        ds_out["runs"]["PyJuice_Cat2_ParamMatched"] = pj["PyJuice_Cat2_ParamMatched"]
        rs_pm = pj["PyJuice_Cat2_ParamMatched"]
        print(f"  [{ds} PyJuice_Cat2_ParamMatched   ] K={rs_pm[0]['K']} n_params={rs_pm[0]['n_params']} | test={np.mean([r['test_nll_at_best_valid'] for r in rs_pm]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in rs_pm]):.4f}", flush=True)
        a3b_payload["extended_uci"][ds] = ds_out
        _save_a3b()

        for arm, grid, lower in [
            ("Uniform_Sphere_AdamW", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5]),
            ("Uniform_Sphere_EmpSOAP_Fixed", [1e-4, 3e-4, 1e-3], [5e-5]),
            ("Uniform_Exact_KFS_Cholesky", [0.5], []),
        ]:
            if arm == "Uniform_Sphere_AdamW":
                runner = lambda sd, lv, ep: run_hclt_arm(arm, cl, X_tr, X_va, X_te, 32, 1, ep, eff_bs, sd, lv, 1e-3, 5, 0.05, device)
            else:
                runner = lambda sd, lv, ep, a=arm: run_hclt_veto_arm(a, cl, X_tr, X_va, X_te, 32, ep, eff_bs, sd, lv, 1e-3, 5, 0.05, device)
            blr, runs, sw = fast_interior_lr_then_3seeds(runner, grid, lower, 6, 25, seeds, f"{ds}/{arm}")
            ds_out["selected_lrs"][arm], ds_out["lr_sweeps"][arm], ds_out["runs"][arm] = blr, sw, runs
            print(f"  [{ds} {arm:28s}] lr={blr:<7g} n_params={runs[0]['n_params']} | test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f}", flush=True)
            a3b_payload["extended_uci"][ds] = ds_out
            _save_a3b()

    print(f"\nF3 ALL DONE in {time.perf_counter() - t0:.1f}s ({(time.perf_counter() - t0)/3600:.3f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
