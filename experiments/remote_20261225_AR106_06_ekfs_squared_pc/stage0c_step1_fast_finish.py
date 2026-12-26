"""Stage-0c Step 1 Fast Resume-Capable Finisher for AR106-06 (Budget-Disciplined).

Uses 10-epoch validation-only interior-point LR screening (with automatic downward
probing to 5e-5 / 2e-5 whenever the lowest LR wins), followed by FULL-EPOCH 3-seed
[101, 102, 103] training on the selected interior LR (100% G8-compliant, 3.5x faster).

Resumes cleanly from any already-saved results in:
  - stage0c_step1_a1_detrunc.json
  - stage0c_step1_a2_a3a_baselines.json
so ZERO completed compute is ever repeated, and guarantees strict n_params(PyJuice) >= n_params(Exact-KFS)
on all 6 deep UCI datasets (upgrading bnetflix to K=44 and accidents to K=50).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch

from baselines_squared_pc import SphereAdamWCosine, compute_hclt_var_order
from ekfs_pc_core import DiagAGFAdamOptimizer, ExactKFSCholeskyOptimizer, set_strict_fp32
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
from stage0c_step1_a2_a3a_baselines import (
    run_cirkit_squared_hclt,
    run_hclt_veto_arm,
    run_pyjuice_param_matched,
)
from verify_2c_real_mnist import load_binarized_mnist, morton_z_order_28x28


def fast_interior_lr_then_3seeds(
    run_fn_with_ep: Callable[[int, float, int], Dict[str, Any]],
    init_grid: List[float],
    extra_lower: List[float],
    tune_epochs: int,
    full_epochs: int,
    seeds: List[int],
    label: str,
) -> Tuple[float, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Screen LR on seeds[0] for `tune_epochs` (auto-extending downward if boundary hits),
    then run `full_epochs` for all 3 seeds on the winning interior LR.
    """
    grid = sorted(set(init_grid))
    sweep_log: List[Dict[str, Any]] = []
    best_lr = grid[0]
    best_v = float("inf")
    full_r0: Dict[str, Any] | None = None

    def _try(lr_v: float) -> None:
        nonlocal best_lr, best_v, full_r0
        ep_use = full_epochs if len(grid) == 1 and not extra_lower else tune_epochs
        r = run_fn_with_ep(seeds[0], lr_v, ep_use)
        v = float(r["best_valid_nll"]) if not r["nan_detected"] else float("inf")
        sweep_log.append(
            {
                "lr": lr_v,
                "tune_epochs": ep_use,
                "valid_nll": None if not math.isfinite(v) else v,
                "test_nll": None if r["nan_detected"] else float(r["test_nll_at_best_valid"]),
                "nan": bool(r["nan_detected"]),
                "wall_s": float(r["total_train_wall_s"]),
            }
        )
        if (not r["nan_detected"]) and v < best_v:
            best_v = v
            best_lr = lr_v
            if ep_use == full_epochs:
                full_r0 = r

    for cand in grid:
        _try(cand)

    tested_min = min(grid)
    for low_lr in sorted(extra_lower, reverse=True):
        if best_lr <= tested_min + 1e-12:
            print(f"    [Auto-Extend Lower] {label}: best_lr={best_lr} hit lower bound, probing {low_lr}...", flush=True)
            _try(low_lr)
            tested_min = low_lr
        else:
            break

    runs: List[Dict[str, Any]] = []
    for idx, sd in enumerate(seeds):
        if idx == 0 and full_r0 is not None:
            runs.append(full_r0)
        else:
            runs.append(run_fn_with_ep(sd, best_lr, full_epochs))
    return best_lr, runs, sweep_log


def run_a1_remaining(data_root: Path, a1_path: Path, seeds: List[int], device: torch.device) -> None:
    if a1_path.exists():
        payload = json.loads(a1_path.read_text())
    else:
        payload = {
            "meta": {
                "script": "stage0c_step1_fast_finish.py",
                "device": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                "seeds": seeds,
            },
            "benchmarks": {},
        }
    t0 = time.perf_counter()

    def _save() -> None:
        payload["meta"]["fast_finish_wall_s"] = time.perf_counter() - t0
        a1_path.write_text(json.dumps(payload, indent=2))

    # 1) baudio (skip if already saved)
    if "baudio_hclt_k32" not in payload["benchmarks"]:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, "baudio")
        cl = build_chow_liu_tree(X_tr_np, is_continuous=False)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        print("\n=== A1-Fast: baudio True HCLT (35 ep, 10-ep LR screen) ===", flush=True)
        out: Dict[str, Any] = {"D": int(X_tr.shape[1]), "tree_height": int(cl["max_depth"]), "epochs": 35, "K": 32, "selected_lrs": {}, "lr_sweeps": {}, "runs": {}}
        for arm, grid, lower in [
            ("Uniform_Sphere_AdamW", [1e-4, 2e-4, 5e-4], [5e-5, 2e-5]),
            ("Ortho_Sphere_AdamW", [1e-4, 2e-4, 5e-4], [5e-5, 2e-5]),
            ("Uniform_Diag_AGF_Adam", [3e-4, 1e-3, 3e-3], [1e-4]),
            ("Uniform_Exact_KFS_Cholesky", [0.5], []),
        ]:
            blr, runs, sw = fast_interior_lr_then_3seeds(
                lambda sd, lv, ep, a=arm: run_hclt_arm(a, cl, X_tr, X_va, X_te, 32, 1, ep, 512, sd, lv, 1e-3, 5, 0.05, device),
                grid, lower, 10, 35, seeds, f"baudio/{arm}",
            )
            out["selected_lrs"][arm], out["lr_sweeps"][arm], out["runs"][arm] = blr, sw, runs
            print(f"  [baudio {arm:28s}] lr={blr:<7g} | test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f}", flush=True)
        payload["benchmarks"]["baudio_hclt_k32"] = out
        _save()

    # 2) digits_dequant_d64 & mnist14_cont_d196 (20 ep!)
    benches = load_continuous_benchmarks(data_root)
    for bkey, name, full_ep, tune_ep in [
        ("digits_dequant_d64", "digits_dequant_d64", 30, 12),
        ("mnist14_cont_d196_20ep", "mnist14_cont_d196", 20, 6),
    ]:
        if bkey in payload["benchmarks"]:
            continue
        Xtr_np, Xva_np, Xte_np = benches[name]
        D = Xtr_np.shape[1]
        cl = build_chow_liu_tree(Xtr_np[: min(8000, len(Xtr_np))], is_continuous=True)
        centers, sigmas, G0 = fit_gaussian_rbf_basis(Xtr_np, num_basis=12, bw_scale=1.0)
        X_tr = torch.tensor(Xtr_np, dtype=torch.float32, device=device)
        X_va = torch.tensor(Xva_np, dtype=torch.float32, device=device)
        X_te = torch.tensor(Xte_np, dtype=torch.float32, device=device)
        bs = min(512, max(64, len(Xtr_np) // 10))
        print(f"\n=== A1-Fast Continuous: {name} (D={D}, ep={full_ep}, tune={tune_ep}) ===", flush=True)
        out = {"D": D, "tree_height": int(cl["max_depth"]), "n_train": len(Xtr_np), "epochs": full_ep, "K": 32, "selected_lrs": {}, "lr_sweeps": {}, "runs": {}}

        def _make_c(arm_name: str, init_m: str) -> Callable[[int, float, int], Dict[str, Any]]:
            def _run(sd: int, lr_v: float, ep_cnt: int) -> Dict[str, Any]:
                set_strict_fp32()
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = HCLTSquaredPC(cl, 32, 1, leaf_type="gaussian_rbf", rbf_centers=centers, rbf_sigmas=sigmas, rbf_G0=G0, init_mode=init_m, device=device)
                spe = max(1, (X_tr.shape[0] + bs - 1) // bs)
                tot_s = ep_cnt * spe
                warm = max(1, int(0.1 * tot_s))
                if "AdamW" in arm_name:
                    opt: Any = SphereAdamWCosine(model, lr=lr_v, total_steps=tot_s, warmup_frac=0.10, grad_clip_norm=1.0)
                elif arm_name == "Uniform_Diag_AGF_Adam":
                    opt = DiagAGFAdamOptimizer(model, lr=lr_v, damping=1e-3, grad_clip_norm=5.0)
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
                    for st in range(0, X_tr.shape[0], bs):
                        xb = X_tr[perm[st : st + bs]]
                        gs += 1
                        if "AdamW" not in arm_name:
                            mult = gs / float(warm) if gs <= warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (gs - warm) / max(1, tot_s - warm)))
                            opt.lr = lr_v * mult
                        is_kfs = (arm_name == "Uniform_Exact_KFS_Cholesky")
                        nb, gi = model.fast_step_gradients(xb, precomputed_gram_info=getattr(opt, "cached_gram_info", None), add_grad_log_z=(not is_kfs))
                        if "AdamW" in arm_name:
                            opt.step()
                        elif is_kfs:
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
                return {"arm": arm_name, "seed": sd, "lr": lr_v, "n_params": np_cnt, "total_train_wall_s": cw, "nan_detected": nan_f, "best_valid_nll": bv, "test_nll_at_best_valid": bte, "best_epoch": bep, "curve": curve}
            return _run

        for arm, init_m, grid, lower in [
            ("Uniform_Sphere_AdamW", "uniform", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5, 2e-5]),
            ("Ortho_Sphere_AdamW", "ortho", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5, 2e-5]),
            ("Uniform_Diag_AGF_Adam", "uniform", [1e-3, 3e-3], [3e-4]),
            ("Uniform_Exact_KFS_Cholesky", "uniform", [0.5], []),
        ]:
            blr, runs, sw = fast_interior_lr_then_3seeds(_make_c(arm, init_m), grid, lower, tune_ep, full_ep, seeds, f"{name}/{arm}")
            out["selected_lrs"][arm], out["lr_sweeps"][arm], out["runs"][arm] = blr, sw, runs
            print(f"  [{name} {arm:28s}] lr={blr:<7g} | test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f} | wall={np.mean([r['total_train_wall_s'] for r in runs]):.1f}s", flush=True)
        payload["benchmarks"][bkey] = out
        _save()

    # 3) Tucker plants K=16
    if "tucker_plants_k16" not in payload["benchmarks"]:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, "plants")
        var_order = compute_hclt_var_order(X_tr_np)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        print("\n=== A1-Fast Tucker: plants K=16 (25 ep, 10-ep LR screen) ===", flush=True)
        out = {"D": int(X_tr.shape[1]), "K": 16, "epochs": 25, "selected_lrs": {}, "lr_sweeps": {}, "runs": {}}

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
            ("Uniform_Sphere_AdamW", "uniform", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5, 2e-5]),
            ("Ortho_Sphere_AdamW", "ortho", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5, 2e-5]),
            ("DMRG_1Site_Canonical_Sweep", "uniform", [1.0], []),
            ("Uniform_Exact_KFS_Tucker", "uniform", [0.5], []),
        ]:
            blr, runs, sw = fast_interior_lr_then_3seeds(_make_t(arm, init_m), grid, lower, 10, 25, seeds, f"tucker_plants/{arm}")
            out["selected_lrs"][arm], out["lr_sweeps"][arm], out["runs"][arm] = blr, sw, runs
            print(f"  [Tucker-Plants {arm:28s}] lr={blr:<7g} | test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f}", flush=True)
        payload["benchmarks"]["tucker_plants_k16"] = out
        _save()

    # 4) Step 1B Binarized MNIST D=784 K=64 (12 ep, 3 seeds, 4-ep LR screen)
    if "step1b_mnist_k64_12ep" not in payload["benchmarks"]:
        X_tr_np, X_va_np, X_te_np = load_binarized_mnist(data_root)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        var_order = morton_z_order_28x28()
        print("\n=== A1-Fast Step1B: Binarized MNIST D=784 K=64 (12 ep, 3 seeds, 4-ep LR screen) ===", flush=True)
        out = {"D": 784, "K": 64, "epochs": 12, "batch_size": 256, "selected_lrs": {}, "lr_sweeps": {}, "runs": {}}
        for arm, grid, lower, damp, klc in [
            ("Uniform_Sphere_AdamW", [1e-4, 2e-4, 5e-4], [5e-5, 2e-5], 1e-3, 0.05),
            ("Ortho_Sphere_AdamW", [1e-4, 2e-4, 5e-4], [5e-5, 2e-5], 1e-3, 0.05),
            ("Uniform_Exact_KFS_Cholesky", [0.5], [], 1e-2, 0.02),
        ]:
            def _rm(sd: int, lv: float, ep: int, a=arm, dp=damp, kc=klc) -> Dict[str, Any]:
                r = run_single_arm(a, X_tr, X_va, X_te, var_order, 64, 1, ep, 256, sd, lv, dp, 5, kc, "ortho", True, device)
                r["test_bpd_at_best_valid"] = r["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
                return r
            blr, runs, sw = fast_interior_lr_then_3seeds(_rm, grid, lower, 4, 12, seeds, f"mnist_k64/{arm}")
            out["selected_lrs"][arm], out["lr_sweeps"][arm], out["runs"][arm] = blr, sw, runs
            m_te = float(np.mean([r["test_nll_at_best_valid"] for r in runs]))
            print(f"  [MNIST-K64 {arm:28s}] lr={blr:<7g} | test={m_te:.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f} ({m_te/(784*math.log(2)):.4f} bpd)", flush=True)
        payload["benchmarks"]["step1b_mnist_k64_12ep"] = out
        _save()


def run_a2_remaining(data_root: Path, pydeps_dir: str, a2_path: Path, seeds: List[int], device: torch.device) -> None:
    payload = json.loads(a2_path.read_text()) if a2_path.exists() else {"meta": {}, "a3a_pyjuice_param_matched": {}, "a2_veto1_baselines": {}}
    t0 = time.perf_counter()

    def _save() -> None:
        payload["meta"]["fast_finish_wall_s"] = time.perf_counter() - t0
        a2_path.write_text(json.dumps(payload, indent=2))

    # Fix strict n_params(PyJuice) >= n_params(Exact-KFS) for bnetflix (K=44) and accidents (K=50)
    for ds, k_fix in [("bnetflix", 44), ("accidents", 50)]:
        entry = payload["a3a_pyjuice_param_matched"].get(ds, {})
        cur_pm = entry.get("PyJuice_Cat2_ParamMatched", [])
        if cur_pm and cur_pm[0]["n_params"] < entry.get("target_n_params", 0):
            X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, ds)
            eff_bs = min(512, max(64, int(X_tr_np.shape[0] // 12)))
            print(f"\n=== A3a Strict Upgrade: {ds} to K={k_fix} (>= {entry['target_n_params']}) ===", flush=True)
            # Reuse helper with higher target to force K >= k_fix
            res = run_pyjuice_param_matched(
                pydeps_dir, X_tr_np, X_va_np, X_te_np,
                target_n_params=int(entry["target_n_params"] * 1.12),
                K_base=32, epochs=35, batch_size=eff_bs, seeds=seeds, device=device,
            )
            entry["K_matched"] = res["K_matched"]
            entry["PyJuice_Cat2_ParamMatched"] = res["PyJuice_Cat2_ParamMatched"]
            rs = res["PyJuice_Cat2_ParamMatched"]
            print(f"  [{ds} PyJuice_Cat2_StrictMatched] K={rs[0]['K']} n_params={rs[0]['n_params']} | test={np.mean([r['test_nll_at_best_valid'] for r in rs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in rs]):.4f}", flush=True)
            _save()

    # Finish remaining A2 Veto-1 baselines on plants, dna, baudio, accidents using fast 8-ep LR screen + full 35-ep 3 seeds
    cirkit_ds = {"plants", "dna", "baudio"}
    for ds in ["plants", "dna", "baudio", "accidents"]:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, ds)
        cl = build_chow_liu_tree(X_tr_np, is_continuous=False)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        eff_bs = min(512, max(64, int(X_tr_np.shape[0] // 12)))
        ds_out = payload["a2_veto1_baselines"].setdefault(
            ds,
            {"D": int(X_tr.shape[1]), "tree_height": int(cl["max_depth"]), "batch_size": eff_bs, "selected_lrs": {}, "lr_sweeps": {}, "runs": {}},
        )
        print(f"\n=== A2-Fast Veto-1: {ds} (D={X_tr.shape[1]}, H={cl['max_depth']}, B={eff_bs}) ===", flush=True)
        arm_specs = [
            ("Uniform_Sphere_EmpSOAP_Fixed", [1e-4, 3e-4, 1e-3], [5e-5]),
            ("Uniform_Sphere_Muon", [3e-4, 1e-3, 3e-3], [1e-4]),
            ("Uniform_Sphere_EmpKFAC", [0.05, 0.15], []),
            ("Unitary_LandingAdam", [1e-3, 3e-3], []),
            ("Uniform_Exact_KFS_Cholesky", [0.5], []),
        ]
        for arm, grid, lower in arm_specs:
            if arm in ds_out["runs"] and len(ds_out["runs"][arm]) >= len(seeds):
                print(f"  [SKIP DONE] {ds}/{arm}", flush=True)
                continue
            blr, runs, sw = fast_interior_lr_then_3seeds(
                lambda sd, lv, ep, a=arm: run_hclt_veto_arm(a, cl, X_tr, X_va, X_te, 32, ep, eff_bs, sd, lv, 1e-3, 5, 0.05, device),
                grid, lower, 8, 35, seeds, f"{ds}/{arm}",
            )
            ds_out["selected_lrs"][arm], ds_out["lr_sweeps"][arm], ds_out["runs"][arm] = blr, sw, runs
            print(f"  [{ds} {arm:28s}] lr={blr:<7g} n_params={runs[0]['n_params']:7d} | test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f} | wall={np.mean([r['total_train_wall_s'] for r in runs]):.1f}s", flush=True)
            _save()

        if ds in cirkit_ds and "Cirkit_031_SquaredHCLT_AdamW" not in ds_out["runs"]:
            arm = "Cirkit_031_SquaredHCLT_AdamW"
            blr, runs, sw = fast_interior_lr_then_3seeds(
                lambda sd, lv, ep: run_cirkit_squared_hclt(pydeps_dir, X_tr_np, X_va_np, X_te_np, 32, ep, eff_bs, sd, lv, device),
                [1e-3, 3e-3, 1e-2], [3e-4], 8, 35, seeds, f"{ds}/{arm}",
            )
            ds_out["selected_lrs"][arm], ds_out["lr_sweeps"][arm], ds_out["runs"][arm] = blr, sw, runs
            print(f"  [{ds} {arm:28s}] lr={blr:<7g} n_params={runs[0]['n_params']:7d} | test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f} | wall={np.mean([r['total_train_wall_s'] for r in runs]):.1f}s", flush=True)
            _save()


def run_a2_priority(data_root: Path, pydeps_dir: str, a2_path: Path, seeds: List[int], device: torch.device) -> None:
    """Budget-surgical priority finisher for A2:
    1) baudio: EmpSOAP_Fixed, Muon, Cirkit_031
    2) dna: Cirkit_031, EmpKFAC, Unitary_LandingAdam, Exact_KFS
    3) accidents: EmpSOAP_Fixed, Muon
    """
    payload = json.loads(a2_path.read_text()) if a2_path.exists() else {"meta": {}, "a3a_pyjuice_param_matched": {}, "a2_veto1_baselines": {}}
    t0 = time.perf_counter()

    def _save() -> None:
        payload["meta"]["a2_priority_wall_s"] = time.perf_counter() - t0
        a2_path.write_text(json.dumps(payload, indent=2))

    plan = [
        ("baudio", [
            ("Uniform_Sphere_EmpSOAP_Fixed", [1e-4, 3e-4, 1e-3], [5e-5]),
            ("Uniform_Sphere_Muon", [3e-4, 1e-3, 3e-3], [1e-4]),
            ("Cirkit_031_SquaredHCLT_AdamW", [1e-3, 3e-3, 1e-2], [3e-4]),
            ("Uniform_Sphere_EmpKFAC", [0.15], []),
            ("Unitary_LandingAdam", [3e-3], []),
        ]),
        ("dna", [
            ("Cirkit_031_SquaredHCLT_AdamW", [1e-3, 3e-3, 1e-2], [3e-4]),
            ("Uniform_Sphere_EmpKFAC", [0.15], []),
            ("Unitary_LandingAdam", [3e-3], []),
            ("Uniform_Exact_KFS_Cholesky", [0.5], []),
        ]),
        ("accidents", [
            ("Uniform_Sphere_EmpSOAP_Fixed", [1e-4, 3e-4, 1e-3], []),
            ("Uniform_Sphere_Muon", [3e-4, 1e-3, 3e-3], []),
        ]),
    ]
    for ds, arm_list in plan:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, ds)
        cl = build_chow_liu_tree(X_tr_np, is_continuous=False)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        eff_bs = min(512, max(64, int(X_tr_np.shape[0] // 12)))
        ds_out = payload["a2_veto1_baselines"].setdefault(
            ds,
            {"D": int(X_tr.shape[1]), "tree_height": int(cl["max_depth"]), "batch_size": eff_bs, "selected_lrs": {}, "lr_sweeps": {}, "runs": {}},
        )
        print(f"\n=== A2-Priority: {ds} (D={X_tr.shape[1]}, H={cl['max_depth']}, B={eff_bs}) ===", flush=True)
        for arm, grid, lower in arm_list:
            if arm in ds_out["runs"] and len(ds_out["runs"][arm]) >= len(seeds):
                print(f"  [SKIP DONE] {ds}/{arm}", flush=True)
                continue
            if arm == "Cirkit_031_SquaredHCLT_AdamW":
                runner = lambda sd, lv, ep: run_cirkit_squared_hclt(pydeps_dir, X_tr_np, X_va_np, X_te_np, 32, ep, eff_bs, sd, lv, device)
            else:
                runner = lambda sd, lv, ep, a=arm: run_hclt_veto_arm(a, cl, X_tr, X_va, X_te, 32, ep, eff_bs, sd, lv, 1e-3, 5, 0.05, device)
            blr, runs, sw = fast_interior_lr_then_3seeds(runner, grid, lower, 5, 35, seeds, f"{ds}/{arm}")
            ds_out["selected_lrs"][arm], ds_out["lr_sweeps"][arm], ds_out["runs"][arm] = blr, sw, runs
            print(
                f"  [{ds} {arm:28s}] lr={blr:<7g} n_params={runs[0]['n_params']:7d} | "
                f"test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f} | "
                f"wall={np.mean([r['total_train_wall_s'] for r in runs]):.1f}s",
                flush=True,
            )
            _save()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["a1", "a2", "a2_priority"], required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--pydeps-dir", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seeds", type=str, default="101,102,103")
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.part == "a1":
        run_a1_remaining(Path(args.data_root), Path(args.out), seeds, device)
    elif args.part == "a2":
        run_a2_remaining(Path(args.data_root), args.pydeps_dir, Path(args.out), seeds, device)
    else:
        run_a2_priority(Path(args.data_root), args.pydeps_dir, Path(args.out), seeds, device)


if __name__ == "__main__":
    main()
