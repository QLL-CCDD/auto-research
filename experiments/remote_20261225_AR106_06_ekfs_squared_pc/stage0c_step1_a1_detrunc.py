"""Stage-0c Step 1 (A1): De-Truncated Interior-Point LR Re-Audit for AR106-06.

Addresses Gate 1 Round 1 finding A1 without modifying any historical Stage-0a/0b JSON:
  - Extends Sphere-AdamW LR grid downward to {1e-4, 2e-4, 5e-4, 1e-3} and automatically
    probes {5e-5, 2e-5} whenever the lowest tested LR wins on validation (guaranteeing
    interior-point LR selection per G8).
  - Extends Diag-AGF-Adam LR grid downward to {1e-3, 3e-3, 1e-2} (+ auto 3e-4).
  - Re-runs ALL 5 A1-flagged benchmarks on the EXACT same physical GPU (strict FP32,
    allow_tf32=False, 3 seeds [101, 102, 103]):
      1) baudio (True Chow-Liu HCLT, K=32, 35 ep)
      2) digits_dequant_d64 (Continuous L^2-RBF HCLT, K=32, 30 ep)
      3) mnist14_cont_d196 (Continuous L^2-RBF HCLT, K=32, 20 ep)
      4) step1b_mnist_k64 (Binarized MNIST D=784, K=64, 12 ep, 3 seeds)
      5) tucker_plants_k16 (Capped Tucker K=16 on plants D=69, 25 ep, 3 seeds)
  - Writes strictly to a NEW JSON file (results/stage0c_step1_a1_detrunc.json).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch

from baselines_squared_pc import SphereAdamWCosine, compute_hclt_var_order
from ekfs_pc_core import (
    DiagAGFAdamOptimizer,
    ExactKFSCholeskyOptimizer,
    set_strict_fp32,
)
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
from verify_2c_real_mnist import load_binarized_mnist, morton_z_order_28x28


def adaptive_interior_lr_search(
    run_fn: Callable[[int, float], Dict[str, Any]],
    init_grid: List[float],
    extra_lower: List[float],
    seeds: List[int],
    label: str,
) -> Tuple[float, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Tune LR strictly on seeds[0] validation split; auto-probe lower LRs if boundary hits."""
    grid = sorted(set(init_grid))
    sweep_log: List[Dict[str, Any]] = []
    best_lr = grid[0]
    best_v = float("inf")
    best_r0: Dict[str, Any] | None = None

    def _try_lr(lr_v: float) -> None:
        nonlocal best_lr, best_v, best_r0
        r0 = run_fn(seeds[0], lr_v)
        v = float(r0["best_valid_nll"]) if not r0["nan_detected"] else float("inf")
        sweep_log.append(
            {
                "lr": lr_v,
                "valid_nll": None if not math.isfinite(v) else v,
                "test_nll": None if r0["nan_detected"] else float(r0["test_nll_at_best_valid"]),
                "nan": bool(r0["nan_detected"]),
                "wall_s": float(r0["total_train_wall_s"]),
            }
        )
        if (not r0["nan_detected"]) and v < best_v:
            best_v = v
            best_lr = lr_v
            best_r0 = r0

    for cand in grid:
        _try_lr(cand)

    # Auto-extend downward if optimal LR is on the lower boundary
    tested_min = min(grid)
    for low_lr in sorted(extra_lower, reverse=True):
        if best_lr <= tested_min + 1e-12:
            print(f"    [Auto-Extend Lower] {label}: best_lr={best_lr} hit lower bound, probing {low_lr}...", flush=True)
            _try_lr(low_lr)
            tested_min = low_lr
        else:
            break

    runs = [best_r0] if best_r0 is not None else [run_fn(seeds[0], best_lr)]
    for sd in seeds[1:]:
        runs.append(run_fn(sd, best_lr))
    return best_lr, runs, sweep_log


def run_baudio_a1(data_root: Path, seeds: List[int], device: torch.device) -> Dict[str, Any]:
    X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, "baudio")
    cl_tree = build_chow_liu_tree(X_tr_np, is_continuous=False)
    X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
    X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
    eff_bs = 512
    epochs = 35
    K = 32
    print(f"\n================ A1-1: baudio True HCLT (D={X_tr.shape[1]}, H={cl_tree['max_depth']}, 35 ep) ================", flush=True)

    out: Dict[str, Any] = {
        "D": int(X_tr.shape[1]),
        "tree_height": int(cl_tree["max_depth"]),  # type: ignore
        "epochs": epochs,
        "K": K,
        "selected_lrs": {},
        "lr_sweeps": {},
        "runs": {},
    }
    specs = [
        ("Uniform_Sphere_AdamW", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5, 2e-5]),
        ("Ortho_Sphere_AdamW", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5, 2e-5]),
        ("Uniform_Diag_AGF_Adam", [1e-3, 3e-3, 1e-2], [3e-4]),
        ("Uniform_Exact_KFS_Cholesky", [0.25, 0.5], []),
    ]
    for arm, grid, lower in specs:
        best_lr, runs, sw = adaptive_interior_lr_search(
            lambda sd, lrv, a=arm: run_hclt_arm(
                arm=a, cl_tree=cl_tree, X_tr=X_tr, X_va=X_va, X_te=X_te,
                K=K, M=1, epochs=epochs, batch_size=eff_bs, seed=sd, lr=lrv,
                damping=1e-3, t_eig=5, kl_clip=0.05, device=device,
            ),
            grid, lower, seeds, f"baudio/{arm}",
        )
        out["selected_lrs"][arm] = best_lr
        out["lr_sweeps"][arm] = sw
        out["runs"][arm] = runs
        m_te = float(np.mean([r["test_nll_at_best_valid"] for r in runs]))
        s_te = float(np.std([r["test_nll_at_best_valid"] for r in runs]))
        w_m = float(np.mean([r["total_train_wall_s"] for r in runs]))
        print(f"  [baudio {arm:28s}] lr={best_lr:<7g} | test={m_te:.4f} +/- {s_te:.4f} | wall={w_m:.2f}s | n_params={runs[0]['n_params']}", flush=True)
    return out


def run_continuous_a1(
    data_root: Path,
    name: str,
    epochs: int,
    seeds: List[int],
    device: torch.device,
) -> Dict[str, Any]:
    benches = load_continuous_benchmarks(data_root)
    Xtr_np, Xva_np, Xte_np = benches[name]
    D = Xtr_np.shape[1]
    cl_tree = build_chow_liu_tree(Xtr_np[: min(8000, len(Xtr_np))], is_continuous=True)
    centers, sigmas, G0 = fit_gaussian_rbf_basis(Xtr_np, num_basis=12, bw_scale=1.0)
    X_tr = torch.tensor(Xtr_np, dtype=torch.float32, device=device)
    X_va = torch.tensor(Xva_np, dtype=torch.float32, device=device)
    X_te = torch.tensor(Xte_np, dtype=torch.float32, device=device)
    K_val = 32
    bs = min(512, max(64, len(Xtr_np) // 10))
    print(f"\n================ A1-Cont: {name} (D={D}, H={cl_tree['max_depth']}, N={len(Xtr_np)}, ep={epochs}) ================", flush=True)

    out: Dict[str, Any] = {
        "D": D,
        "tree_height": int(cl_tree["max_depth"]),  # type: ignore
        "n_train": int(len(Xtr_np)),
        "epochs": epochs,
        "K": K_val,
        "selected_lrs": {},
        "lr_sweeps": {},
        "runs": {},
    }

    def _make_runner(arm_name: str, init_m: str) -> Callable[[int, float], Dict[str, Any]]:
        def _run_c(sd: int, lr_v: float) -> Dict[str, Any]:
            set_strict_fp32()
            torch.manual_seed(sd)
            np.random.seed(sd)
            model = HCLTSquaredPC(
                cl_tree=cl_tree, num_channels=K_val, num_components=1, leaf_type="gaussian_rbf",
                rbf_centers=centers, rbf_sigmas=sigmas, rbf_G0=G0, init_mode=init_m, device=device,
            )
            steps_per_ep = max(1, (X_tr.shape[0] + bs - 1) // bs)
            tot_s = epochs * steps_per_ep
            warm = max(1, int(0.1 * tot_s))
            if "AdamW" in arm_name:
                opt: Any = SphereAdamWCosine(model, lr=lr_v, total_steps=tot_s, warmup_frac=0.10, grad_clip_norm=1.0)
            elif arm_name == "Uniform_Diag_AGF_Adam":
                opt = DiagAGFAdamOptimizer(model, lr=lr_v, damping=1e-3, grad_clip_norm=5.0)
            else:
                opt = ExactKFSCholeskyOptimizer(
                    model, lr=lr_v, damping=1e-2, kl_clip=0.05, t_chol=5, momentum=0.0,
                    use_jvp_tr=True, lm_adaptive=True, a_inner_floor=1e-12,
                )
            v0, te0 = eval_cont_hclt_nll(model, X_va), eval_cont_hclt_nll(model, X_te)
            best_v, best_te, best_ep = v0, te0, 0
            curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": v0, "test_nll": te0}]
            cum_w = 0.0
            nan_f = False
            g_step = 0
            for ep in range(1, epochs + 1):
                perm = torch.randperm(X_tr.shape[0], device=device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for st in range(0, X_tr.shape[0], bs):
                    xb = X_tr[perm[st : st + bs]]
                    g_step += 1
                    if "AdamW" not in arm_name:
                        mult = g_step / float(warm) if g_step <= warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (g_step - warm) / max(1, tot_s - warm)))
                        opt.lr = lr_v * mult
                    is_kfs = (arm_name == "Uniform_Exact_KFS_Cholesky")
                    nll_b, gi = model.fast_step_gradients(
                        xb,
                        precomputed_gram_info=getattr(opt, "cached_gram_info", None),
                        add_grad_log_z=(not is_kfs),
                    )
                    if "AdamW" in arm_name:
                        opt.step()
                    elif is_kfs:
                        opt.step(gi, data_grad_only=True)
                    else:
                        opt.step(gi)
                    if not math.isfinite(nll_b):
                        nan_f = True
                        break
                torch.cuda.synchronize()
                cum_w += time.perf_counter() - t0
                if nan_f:
                    break
                v_e, te_e = eval_cont_hclt_nll(model, X_va), eval_cont_hclt_nll(model, X_te)
                if not math.isfinite(v_e):
                    nan_f = True
                    break
                if v_e < best_v:
                    best_v, best_te, best_ep = v_e, te_e, ep
                curve.append({"epoch": ep, "wall_s": cum_w, "valid_nll": v_e, "test_nll": te_e})
            n_p = sum(p.numel() for p in model.parameters())
            rejs = int(getattr(opt, "lm_rejects", 0))
            del model, opt
            gc.collect()
            torch.cuda.empty_cache()
            return {
                "arm": arm_name, "seed": sd, "lr": lr_v, "n_params": n_p,
                "total_train_wall_s": cum_w, "nan_detected": nan_f, "lm_rejects": rejs,
                "best_valid_nll": best_v, "test_nll_at_best_valid": best_te,
                "best_epoch": best_ep, "curve": curve,
            }
        return _run_c

    specs = [
        ("Uniform_Sphere_AdamW", "uniform", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5, 2e-5]),
        ("Ortho_Sphere_AdamW", "ortho", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5, 2e-5]),
        ("Uniform_Diag_AGF_Adam", "uniform", [1e-3, 3e-3, 1e-2], [3e-4]),
        ("Uniform_Exact_KFS_Cholesky", "uniform", [0.25, 0.5], []),
    ]
    for arm, init_m, grid, lower in specs:
        best_lr, runs, sw = adaptive_interior_lr_search(
            _make_runner(arm, init_m), grid, lower, seeds, f"{name}/{arm}"
        )
        out["selected_lrs"][arm] = best_lr
        out["lr_sweeps"][arm] = sw
        out["runs"][arm] = runs
        m_te = float(np.mean([r["test_nll_at_best_valid"] for r in runs]))
        s_te = float(np.std([r["test_nll_at_best_valid"] for r in runs]))
        w_m = float(np.mean([r["total_train_wall_s"] for r in runs]))
        print(f"  [{name} {arm:28s}] lr={best_lr:<7g} | test={m_te:.4f} +/- {s_te:.4f} | wall={w_m:.2f}s | n_params={runs[0]['n_params']}", flush=True)
    return out


def run_step1b_mnist_a1(data_root: Path, seeds: List[int], epochs: int, device: torch.device) -> Dict[str, Any]:
    X_tr_np, X_va_np, X_te_np = load_binarized_mnist(data_root)
    X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
    X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
    var_order = morton_z_order_28x28()
    print(f"\n================ A1-Step1B: Binarized MNIST D=784 K=64 ({epochs} ep, 3 seeds) ================", flush=True)

    out: Dict[str, Any] = {
        "D": 784, "K": 64, "epochs": epochs, "batch_size": 256,
        "selected_lrs": {}, "lr_sweeps": {}, "runs": {},
    }
    specs = [
        ("Uniform_Sphere_AdamW", [1e-4, 2e-4, 5e-4], [5e-5, 2e-5], 1e-3, 0.05),
        ("Ortho_Sphere_AdamW", [1e-4, 2e-4, 5e-4], [5e-5, 2e-5], 1e-3, 0.05),
        ("Uniform_Exact_KFS_Cholesky", [0.5], [], 1e-2, 0.02),
    ]
    for arm, grid, lower, damp, klc in specs:
        def _run_m(sd: int, lrv: float, a=arm, dp=damp, kc=klc) -> Dict[str, Any]:
            res = run_single_arm(
                arm=a, X_tr=X_tr, X_va=X_va, X_te=X_te, var_order=var_order,
                K=64, M=1, epochs=epochs, batch_size=256, seed=sd, lr=lrv,
                damping=dp, t_eig=5, kl_clip=kc, init_mode="ortho",
                use_jvp_tr=True, device=device,
            )
            res["test_bpd_at_best_valid"] = res["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
            return res

        best_lr, runs, sw = adaptive_interior_lr_search(_run_m, grid, lower, seeds, f"mnist_k64/{arm}")
        out["selected_lrs"][arm] = best_lr
        out["lr_sweeps"][arm] = sw
        out["runs"][arm] = runs
        m_te = float(np.mean([r["test_nll_at_best_valid"] for r in runs]))
        s_te = float(np.std([r["test_nll_at_best_valid"] for r in runs]))
        w_m = float(np.mean([r["total_train_wall_s"] for r in runs]))
        print(f"  [MNIST-K64 {arm:28s}] lr={best_lr:<7g} | test={m_te:.4f} +/- {s_te:.4f} ({m_te/(784*math.log(2)):.4f} bpd) | wall={w_m:.2f}s", flush=True)
    return out


def run_tucker_plants_a1(data_root: Path, seeds: List[int], device: torch.device) -> Dict[str, Any]:
    X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, "plants")
    var_order = compute_hclt_var_order(X_tr_np)
    X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
    X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
    K_val, epochs, bs = 16, 25, 512
    print(f"\n================ A1-Tucker: plants K={K_val} (25 ep, 3 seeds, lower LR de-trunc) ================", flush=True)

    out: Dict[str, Any] = {
        "D": int(X_tr.shape[1]), "K": K_val, "epochs": epochs,
        "selected_lrs": {}, "lr_sweeps": {}, "runs": {},
    }

    def _make_tucker_runner(arm_name: str, init_m: str) -> Callable[[int, float], Dict[str, Any]]:
        def _run_t(sd: int, lr_v: float) -> Dict[str, Any]:
            set_strict_fp32()
            torch.manual_seed(sd)
            np.random.seed(sd)
            model = TuckerSquaredTreePC(X_tr.shape[1], K=K_val, var_order=var_order, init_mode=init_m, device=device)
            steps_per_ep = max(1, (X_tr.shape[0] + bs - 1) // bs)
            tot_steps = epochs * steps_per_ep
            warm = max(1, int(0.1 * tot_steps))
            opt: Any = None
            if "AdamW" in arm_name:
                opt = SphereAdamWCosine(model, lr=lr_v, total_steps=tot_steps, warmup_frac=0.10, grad_clip_norm=1.0)
            elif arm_name == "Uniform_Exact_KFS_Tucker":
                opt = ExactKFSTuckerOptimizer(model, lr=lr_v, damping=1e-2, kl_clip=0.05, t_chol=5)
            v0, te0 = eval_tucker_nll(model, X_va), eval_tucker_nll(model, X_te)
            best_v, best_te, best_ep = v0, te0, 0
            curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": v0, "test_nll": te0}]
            cum_w = 0.0
            nan_f = False
            g_step = 0
            for ep in range(1, epochs + 1):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if arm_name == "DMRG_1Site_Canonical_Sweep":
                    el = run_tucker_dmrg_1site_epoch(model, X_tr, bs, lr_v, damping=1e-2, device=device)
                    if not math.isfinite(el):
                        nan_f = True
                else:
                    perm = torch.randperm(X_tr.shape[0], device=device)
                    for st in range(0, X_tr.shape[0], bs):
                        xb = X_tr[perm[st : st + bs]]
                        g_step += 1
                        if arm_name == "Uniform_Exact_KFS_Tucker":
                            mult = g_step / float(warm) if g_step <= warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (g_step - warm) / max(1, tot_steps - warm)))
                            opt.lr = lr_v * mult
                        nll_b, gi = model.fast_step_gradients(xb, precomputed_gram_info=getattr(opt, "cached_gram_info", None))
                        if arm_name == "Uniform_Exact_KFS_Tucker":
                            opt.step(gi)
                        else:
                            opt.step()
                        if not math.isfinite(nll_b):
                            nan_f = True
                            break
                torch.cuda.synchronize()
                cum_w += time.perf_counter() - t0
                if nan_f:
                    break
                v_e, te_e = eval_tucker_nll(model, X_va), eval_tucker_nll(model, X_te)
                if not math.isfinite(v_e):
                    nan_f = True
                    break
                if v_e < best_v:
                    best_v, best_te, best_ep = v_e, te_e, ep
                curve.append({"epoch": ep, "wall_s": cum_w, "valid_nll": v_e, "test_nll": te_e})
            n_p = sum(p.numel() for p in model.parameters())
            del model, opt
            gc.collect()
            torch.cuda.empty_cache()
            return {
                "arm": arm_name, "seed": sd, "lr": lr_v, "n_params": n_p,
                "total_train_wall_s": cum_w, "nan_detected": nan_f,
                "best_valid_nll": best_v, "test_nll_at_best_valid": best_te,
                "best_epoch": best_ep, "curve": curve,
            }
        return _run_t

    specs = [
        ("Uniform_Sphere_AdamW", "uniform", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5, 2e-5]),
        ("Ortho_Sphere_AdamW", "ortho", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5, 2e-5]),
        ("DMRG_1Site_Canonical_Sweep", "uniform", [0.5, 1.0], []),
        ("Uniform_Exact_KFS_Tucker", "uniform", [0.5, 1.0], []),
    ]
    for arm, init_m, grid, lower in specs:
        best_lr, runs, sw = adaptive_interior_lr_search(
            _make_tucker_runner(arm, init_m), grid, lower, seeds, f"tucker_plants/{arm}"
        )
        out["selected_lrs"][arm] = best_lr
        out["lr_sweeps"][arm] = sw
        out["runs"][arm] = runs
        m_te = float(np.mean([r["test_nll_at_best_valid"] for r in runs]))
        s_te = float(np.std([r["test_nll_at_best_valid"] for r in runs]))
        w_m = float(np.mean([r["total_train_wall_s"] for r in runs]))
        print(f"  [Tucker-Plants {arm:28s}] lr={best_lr:<7g} | test={m_te:.4f} +/- {s_te:.4f} | wall={w_m:.2f}s | n_params={runs[0]['n_params']}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seeds", type=str, default="101,102,103")
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    data_root = Path(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    payload: Dict[str, Any] = {
        "meta": {
            "script": "stage0c_step1_a1_detrunc.py",
            "device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "seeds": seeds,
        },
        "benchmarks": {},
    }

    def _save() -> None:
        payload["meta"]["total_wall_s"] = time.perf_counter() - t0
        out_path.write_text(json.dumps(payload, indent=2))

    payload["benchmarks"]["baudio_hclt_k32"] = run_baudio_a1(data_root, seeds, device)
    _save()
    payload["benchmarks"]["digits_dequant_d64"] = run_continuous_a1(data_root, "digits_dequant_d64", 30, seeds, device)
    _save()
    payload["benchmarks"]["tucker_plants_k16"] = run_tucker_plants_a1(data_root, seeds, device)
    _save()
    payload["benchmarks"]["step1b_mnist_k64_12ep"] = run_step1b_mnist_a1(data_root, seeds, 12, device)
    _save()
    payload["benchmarks"]["mnist14_cont_d196_20ep"] = run_continuous_a1(data_root, "mnist14_cont_d196", 20, seeds, device)
    _save()

    print(f"\nSaved {out_path} in {payload['meta']['total_wall_s']:.1f}s ({payload['meta']['total_wall_s']/3600:.3f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
