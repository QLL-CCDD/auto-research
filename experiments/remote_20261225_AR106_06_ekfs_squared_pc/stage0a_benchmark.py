"""Stage-0a Confound-Free Multi-Arm Benchmark Runner for AR106-06.

Evaluates Exact-EKFS, Transported-AGF-Adam, Diag-AGF-Adam, and confound-matched Veto-1
steelmen (Sphere-AdamW, Sphere-EmpSOAP, Sphere-EmpKFAC, Sphere-Muon, Unitary+LandingAdam,
PyJuice Monotone EM, plus Untransported-AGF-Adam & No-KL-TrustRegion ablations) on the
official UCLA-StarAI 20-UCI Binary Density Estimation Suite & Binarized MNIST.

Strict scientific integrity (G4, G5, G8, G12, G35):
- Strict FP32 (allow_tf32=False, cudnn.allow_tf32=False).
- All arms compared on the EXACT same physical GPU with synchronized wall-clock timing.
- Identical parameter count, HCLT variable order (fitted strictly on train split), and
  identical Frobenius unit-sphere retraction across all Euclidean squared-PC baselines.
- Hyperparameter selection strictly on validation split; test NLL reported at valid-best
  checkpoint AND at matched wall-clock budgets (time-to-NLL).
- Disjoint probe seeds [101, 102, 103] (holdout [201..205] never touched in Stage-0).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from baselines_squared_pc import (
    SphereAdamWCosine,
    SphereEmpKFACOptimizer,
    SphereEmpSOAPOptimizer,
    SphereMuonOptimizer,
    UnitaryLandingAdamOptimizer,
    compute_hclt_var_order,
)
from ekfs_pc_core import (
    CholeskyAGFAdamOptimizer,
    DiagAGFAdamOptimizer,
    ExactEKFSOptimizer,
    ExactKFSCholeskyOptimizer,
    SquaredTreePC,
    TransportedAGFAdamOptimizer,
    set_strict_fp32,
)


def load_ucla_uci_dataset(data_root: Path, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load official train/valid/test splits from UCLA-StarAI/Density-Estimation-Datasets."""
    ds_dir = data_root / "datasets" / name
    # Handle naming conventions in UCLA-StarAI repo
    def _load(split: str) -> np.ndarray:
        candidates = [
            ds_dir / f"{name}.{split}.data",
            ds_dir / f"{name}.{split}.csv",
        ]
        for c in candidates:
            if c.exists():
                with open(c, "r") as fh:
                    first_line = fh.readline()
                delim = "," if "," in first_line else None
                return np.loadtxt(c, delimiter=delim, dtype=np.int64)
        raise FileNotFoundError(f"Could not find {split} split for {name} in {ds_dir}")

    return _load("train"), _load("valid"), _load("test")


@torch.no_grad()
def evaluate_nll(model: SquaredTreePC, X: torch.Tensor, batch_size: int = 512) -> float:
    """Exact held-out mean NLL = log_Z - mean(log sum_m c_m(x)^2) with zero pole smoothing bias."""
    gram_info = model.forward_gram_and_adjoints(use_autograd=False)
    log_Z = float(gram_info["log_Z"].item())  # type: ignore
    total_log_c2 = 0.0
    n = X.shape[0]
    for start in range(0, n, batch_size):
        xb = X[start : start + batch_size]
        # Tiny 1e-30 clamp only to avoid log(0) if exact zero occurs on held-out point
        lc2, _ = model.forward_log_c2(xb, pole_eps_rel=0.0)
        total_log_c2 += float(lc2.sum().item())
    return log_Z - total_log_c2 / float(n)


@torch.no_grad()
def inspect_gram_condition_numbers(model: SquaredTreePC) -> Dict[str, float]:
    """Summarize max/median condition numbers kappa(A_l), kappa(B_l) across internal layers."""
    gi = model.forward_gram_and_adjoints(use_autograd=False)
    kA_list, kB_list = [], []
    for l in range(1, model.L):
        # Sample first node at each level
        eA = torch.linalg.eigvalsh(gi["A_raw"][l][0].double()).clamp_min(1e-30)  # type: ignore
        eB = torch.linalg.eigvalsh(gi["B_tilde"][l][0].double()).clamp_min(1e-30)  # type: ignore
        kA_list.append(float((eA[-1] / eA[0]).item()))
        kB_list.append(float((eB[-1] / eB[0]).item()))
    return {
        "max_kappa_A": float(max(kA_list)) if kA_list else 1.0,
        "median_kappa_A": float(np.median(kA_list)) if kA_list else 1.0,
        "max_kappa_B": float(max(kB_list)) if kB_list else 1.0,
        "median_kappa_B": float(np.median(kB_list)) if kB_list else 1.0,
    }


def run_single_arm(
    arm: str,
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_te: torch.Tensor,
    var_order: List[int],
    K: int,
    M: int,
    epochs: int,
    batch_size: int,
    seed: int,
    lr: float,
    damping: float = 1e-3,
    t_eig: int = 5,
    kl_clip: float = 0.05,
    eig_mode: str = "eigh",
    init_mode: str = "ortho",
    use_jvp_tr: bool = True,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Train one optimizer arm on identical initial weights (for a given seed) and return full curve."""
    set_strict_fp32()
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Allow arm-specific init override for explicit Veto-1a Ortho vs Uniform steelmen
    eff_init = init_mode
    base_arm = arm
    if arm.startswith("Ortho_"):
        eff_init = "ortho"
        base_arm = arm[len("Ortho_") :]
    elif arm.startswith("Uniform_"):
        eff_init = "uniform"
        base_arm = arm[len("Uniform_") :]
    elif arm.startswith("Gauss_"):
        eff_init = "gauss"
        base_arm = arm[len("Gauss_") :]

    D = X_tr.shape[1]
    model = SquaredTreePC(
        num_vars=D,
        num_channels=K,
        num_components=M,
        num_categories=2,
        sphere_init=True,
        init_mode=eff_init,
        var_order=var_order,
        dtype=torch.float32,
        device=device,
    )
    n_params = sum(p.numel() for p in model.parameters())
    n_train = X_tr.shape[0]
    steps_per_epoch = max(1, (n_train + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch

    if base_arm == "Exact_EKFS":
        opt = ExactEKFSOptimizer(model, lr=lr, damping=damping, kl_clip=kl_clip, t_eig=t_eig, eig_mode=eig_mode, momentum=0.0, use_jvp_tr=use_jvp_tr)
    elif base_arm == "Exact_KFS_Cholesky":
        opt = ExactKFSCholeskyOptimizer(model, lr=lr, damping=damping, kl_clip=kl_clip, t_chol=1, momentum=0.0, use_jvp_tr=use_jvp_tr)
    elif base_arm == "Exact_KFS_Cholesky_NoJVP":
        opt = ExactKFSCholeskyOptimizer(model, lr=lr, damping=damping, kl_clip=kl_clip, t_chol=1, momentum=0.0, use_jvp_tr=False)
    elif base_arm == "Cholesky_AGF_Adam":
        opt = CholeskyAGFAdamOptimizer(model, lr=lr, damping=damping, t_chol=1)
    elif base_arm == "Exact_EKFS_NoKL":
        opt = ExactEKFSOptimizer(model, lr=lr, damping=damping, kl_clip=0.0, t_eig=t_eig, eig_mode=eig_mode, momentum=0.0, use_jvp_tr=False)
    elif base_arm == "Transported_AGF_Adam":
        opt = TransportedAGFAdamOptimizer(model, lr=lr, damping=damping, t_eig=t_eig, use_transport=True, grad_clip_norm=1.0)
    elif base_arm == "Untransported_AGF_Adam":
        opt = TransportedAGFAdamOptimizer(model, lr=lr, damping=damping, t_eig=t_eig, use_transport=False, grad_clip_norm=1.0)
    elif base_arm == "Diag_AGF_Adam":
        opt = DiagAGFAdamOptimizer(model, lr=lr, damping=damping, grad_clip_norm=1.0)
    elif base_arm == "Sphere_AdamW":
        opt = SphereAdamWCosine(model, lr=lr, total_steps=total_steps, warmup_frac=0.10, grad_clip_norm=1.0)
    elif base_arm == "Sphere_EmpSOAP":
        opt = SphereEmpSOAPOptimizer(model, lr=lr, t_eig=t_eig)
    elif base_arm == "Sphere_EmpKFAC":
        opt = SphereEmpKFACOptimizer(model, lr=lr, damping=damping, kl_clip=kl_clip, t_eig=t_eig)
    elif base_arm == "Sphere_Muon":
        opt = SphereMuonOptimizer(model, lr=lr)
    elif base_arm == "Unitary_LandingAdam":
        opt = UnitaryLandingAdamOptimizer(model, lr=lr, lambda_regul=1.0, safe_step=0.5)
    else:
        raise ValueError(f"Unknown arm: {arm} (base_arm={base_arm})")

    cond_init = inspect_gram_condition_numbers(model)
    val_init = evaluate_nll(model, X_va)
    test_init = evaluate_nll(model, X_te)

    curve: List[Dict[str, float]] = [
        {"epoch": 0, "wall_s": 0.0, "train_nll": val_init, "valid_nll": val_init, "test_nll": test_init}
    ]
    best_val = val_init
    best_test_at_val = test_init
    best_epoch = 0
    nan_flag = False

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 9999)

    cum_train_s = 0.0
    step_idx = 0
    warmup_steps = max(1, int(0.10 * total_steps))
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_train, generator=gen, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ep_loss = 0.0
        n_b = 0
        for start in range(0, n_train, batch_size):
            step_idx += 1
            # Identical 10% linear warmup + cosine LR decay for ALL arms (G8 parity!)
            if base_arm != "Sphere_AdamW" and hasattr(opt, "lr"):
                if step_idx <= warmup_steps:
                    cur_lr = lr * float(step_idx) / float(warmup_steps)
                else:
                    prog = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                    cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                opt.lr = cur_lr  # type: ignore
                if base_arm == "Unitary_LandingAdam":
                    for pg in opt.non_stiefel_opt.param_groups:  # type: ignore
                        pg["lr"] = cur_lr

            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            if base_arm == "Sphere_EmpKFAC":
                nll_b = opt.compute_grads_and_emp_factors(xb)  # type: ignore
                opt.step()  # type: ignore
            else:
                cached_gi = getattr(opt, "cached_gram_info", None)
                nll_b, gram_info = model.fast_step_gradients(xb, precomputed_gram_info=cached_gi)
                if base_arm in ("Exact_EKFS", "Exact_KFS_Cholesky", "Exact_KFS_Cholesky_NoJVP", "Cholesky_AGF_Adam", "Exact_EKFS_NoKL", "Transported_AGF_Adam", "Untransported_AGF_Adam", "Diag_AGF_Adam"):
                    opt.step(gram_info)  # type: ignore
                else:
                    opt.step()  # type: ignore
            if not math.isfinite(nll_b):
                nan_flag = True
                break
            ep_loss += nll_b
            n_b += 1
        torch.cuda.synchronize()
        cum_train_s += time.perf_counter() - t0

        if nan_flag:
            break

        val_nll = evaluate_nll(model, X_va)
        test_nll = evaluate_nll(model, X_te)
        if not math.isfinite(val_nll):
            nan_flag = True
            break
        if val_nll < best_val:
            best_val = val_nll
            best_test_at_val = test_nll
            best_epoch = ep
        curve.append(
            {
                "epoch": ep,
                "wall_s": cum_train_s,
                "train_nll": ep_loss / max(1, n_b),
                "valid_nll": val_nll,
                "test_nll": test_nll,
            }
        )

    cond_end = inspect_gram_condition_numbers(model) if not nan_flag else {}
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm,
        "seed": seed,
        "lr": lr,
        "damping": damping,
        "t_eig": t_eig,
        "K": K,
        "M": M,
        "n_params": n_params,
        "epochs_done": len(curve) - 1,
        "total_train_wall_s": cum_train_s,
        "ms_per_epoch": 1000.0 * cum_train_s / max(1, len(curve) - 1),
        "nan_detected": nan_flag,
        "best_valid_nll": best_val,
        "test_nll_at_best_valid": best_test_at_val,
        "best_epoch": best_epoch,
        "final_valid_nll": curve[-1]["valid_nll"],
        "final_test_nll": curve[-1]["test_nll"],
        "cond_init": cond_init,
        "cond_end": cond_end,
        "curve": curve,
    }


def run_pyjuice_monotone_em(
    X_tr_np: np.ndarray,
    X_va_np: np.ndarray,
    X_te_np: np.ndarray,
    K: int,
    epochs: int,
    batch_size: int,
    seed: int,
    pydeps_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Veto-1g: Official PyJuice 2.7.1 Monotone PC EM Oracle (HCLT structure, matched width K)."""
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
    if pydeps_dir and pydeps_dir not in sys.path:
        sys.path.insert(0, pydeps_dir)
    try:
        import pyjuice as juice
        from pyjuice.structures import HCLT
    except Exception as e:
        return {"arm": "PyJuice_Monotone_EM", "error": f"import_failed: {e}"}

    set_strict_fp32()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")

    X_tr = torch.tensor(X_tr_np, dtype=torch.long)
    X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)

    t_build = time.perf_counter()
    ns = HCLT(X_tr.float(), num_latents=K, num_bins=2)
    pc = juice.compile(ns).to(device)
    n_params = int(pc.params.numel()) if hasattr(pc, "params") else 0
    X_tr_gpu = X_tr.to(device)

    def _eval(X_eval: torch.Tensor) -> float:
        with torch.no_grad():
            tot = 0.0
            for s in range(0, X_eval.shape[0], 512):
                lls = pc(X_eval[s : s + 512])
                tot += float(lls.sum().item())
            return -tot / float(X_eval.shape[0])

    curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": _eval(X_va), "test_nll": _eval(X_te)}]
    best_val = curve[0]["valid_nll"]
    best_test = curve[0]["test_nll"]
    best_ep = 0
    cum_s = 0.0
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 777)

    for ep in range(1, epochs + 1):
        perm = torch.randperm(X_tr_gpu.shape[0], generator=gen, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        # Full-epoch EM accumulation + single exact EM update (standard PyJuice batch/full EM)
        pc.init_param_flows(flows_memory=0.0)
        for s in range(0, X_tr_gpu.shape[0], batch_size):
            xb = X_tr_gpu[perm[s : s + batch_size]]
            lls = pc(xb)
            pc.backward(xb, flows_memory=1.0)
        pc.mini_batch_em(step_size=1.0, pseudocount=0.1)
        torch.cuda.synchronize()
        cum_s += time.perf_counter() - t0
        v = _eval(X_va)
        t = _eval(X_te)
        if v < best_val:
            best_val, best_test, best_ep = v, t, ep
        curve.append({"epoch": ep, "wall_s": cum_s, "valid_nll": v, "test_nll": t})

    del pc, ns, X_tr_gpu, X_va, X_te
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": "PyJuice_Monotone_EM",
        "seed": seed,
        "K": K,
        "n_params": n_params,
        "compile_s": time.perf_counter() - t_build - cum_s,
        "total_train_wall_s": cum_s,
        "best_valid_nll": best_val,
        "test_nll_at_best_valid": best_test,
        "best_epoch": best_ep,
        "final_test_nll": curve[-1]["test_nll"],
        "curve": curve,
    }


def interpolate_nll_at_time(curve: List[Dict[str, float]], target_s: float, key: str = "test_nll") -> float:
    """Return best-valid-selected (or current) test NLL achieved within wall-clock budget `target_s`."""
    best_val = float("inf")
    best_metric = curve[0][key]
    for pt in curve:
        if pt["wall_s"] <= target_s + 1e-9:
            if pt["valid_nll"] < best_val:
                best_val = pt["valid_nll"]
                best_metric = pt[key]
    return best_metric


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--pydeps-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default="nltcs,plants,baudio,dna,book,ad")
    parser.add_argument("--arms", type=str, default="Exact_EKFS,Transported_AGF_Adam,Diag_AGF_Adam,Sphere_AdamW,Sphere_EmpSOAP,Sphere_EmpKFAC,Sphere_Muon,Unitary_LandingAdam,PyJuice_Monotone_EM")
    parser.add_argument("--seeds", type=str, default="101,102,103")
    parser.add_argument("--K", type=int, default=32)
    parser.add_argument("--M", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--t-eig", type=int, default=5)
    parser.add_argument("--init-mode", type=str, default="ortho", choices=["ortho", "uniform", "gauss"])
    parser.add_argument("--out", type=str, default="results/stage0a_benchmark.json")
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)
    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    arms = [s.strip() for s in args.arms.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # Validation-tuned LR grids (strictly selected on valid split using first probe seed, then locked across all seeds!)
    base_lr_grids: Dict[str, List[float]] = {
        "Exact_EKFS": [0.25, 0.5, 1.0],
        "Exact_KFS_Cholesky": [0.25, 0.5, 1.0],
        "Exact_KFS_Cholesky_NoJVP": [0.25, 0.5, 1.0],
        "Cholesky_AGF_Adam": [0.005, 0.015, 0.03],
        "Exact_EKFS_NoKL": [0.05, 0.15, 0.3],
        "Transported_AGF_Adam": [0.005, 0.015, 0.03],
        "Untransported_AGF_Adam": [0.005, 0.015, 0.03],
        "Diag_AGF_Adam": [0.005, 0.015, 0.03],
        "Sphere_AdamW": [0.001, 0.002, 0.005],
        "Sphere_EmpSOAP": [0.002, 0.005, 0.015],
        "Sphere_EmpKFAC": [0.05, 0.15, 0.3],
        "Sphere_Muon": [0.01, 0.03, 0.08],
        "Unitary_LandingAdam": [0.002, 0.005, 0.015],
    }

    def _get_lr_grid(arm_name: str) -> List[float]:
        for pref in ("Ortho_", "Uniform_", "Gauss_"):
            if arm_name.startswith(pref):
                arm_name = arm_name[len(pref) :]
                break
        return base_lr_grids[arm_name]

    report: Dict[str, Any] = {
        "meta": {
            "script": "stage0a_benchmark.py",
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "K": args.K,
            "M": args.M,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "t_eig": args.t_eig,
            "seeds": seeds,
            "datasets": datasets,
            "arms": arms,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "datasets": {},
    }

    t_global = time.perf_counter()
    for ds in datasets:
        print(f"\n================ DATASET: {ds} (K={args.K}, M={args.M}) ================", flush=True)
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, ds)
        D = X_tr_np.shape[1]
        var_order = compute_hclt_var_order(X_tr_np)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        print(f"  Shape: train={X_tr_np.shape}, valid={X_va_np.shape}, test={X_te_np.shape}", flush=True)

        ds_res: Dict[str, Any] = {
            "D": int(D),
            "n_train": int(X_tr_np.shape[0]),
            "n_valid": int(X_va_np.shape[0]),
            "n_test": int(X_te_np.shape[0]),
            "selected_lrs": {},
            "runs": {},
            "summary": {},
        }

        for arm in arms:
            if arm == "PyJuice_Monotone_EM":
                arm_runs = []
                for sd in seeds:
                    r = run_pyjuice_monotone_em(X_tr_np, X_va_np, X_te_np, args.K, args.epochs, args.batch_size, sd, args.pydeps_dir)
                    arm_runs.append(r)
                ds_res["runs"][arm] = arm_runs
                if "error" not in arm_runs[0]:
                    vals = [r["test_nll_at_best_valid"] for r in arm_runs]
                    ws = [r["total_train_wall_s"] for r in arm_runs]
                    ds_res["summary"][arm] = {
                        "mean_test_nll": float(np.mean(vals)),
                        "std_test_nll": float(np.std(vals)),
                        "mean_wall_s": float(np.mean(ws)),
                    }
                    print(f"  [{arm:22s}] test_NLL={np.mean(vals):.4f} +/- {np.std(vals):.4f} | wall={np.mean(ws):.2f}s", flush=True)
                else:
                    print(f"  [{arm:22s}] ERROR: {arm_runs[0]['error']}", flush=True)
                continue

            # Step 1: Select best LR strictly on validation split using first probe seed
            grid = _get_lr_grid(arm)
            best_lr = grid[0]
            best_lr_val = float("inf")
            first_seed_cache: Dict[float, Dict[str, Any]] = {}
            for cand_lr in grid:
                r0 = run_single_arm(
                    arm=arm,
                    X_tr=X_tr,
                    X_va=X_va,
                    X_te=X_te,
                    var_order=var_order,
                    K=args.K,
                    M=args.M,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    seed=seeds[0],
                    lr=cand_lr,
                    t_eig=args.t_eig,
                    init_mode=args.init_mode,
                    device=device,
                )
                first_seed_cache[cand_lr] = r0
                if not r0["nan_detected"] and r0["best_valid_nll"] < best_lr_val:
                    best_lr_val = r0["best_valid_nll"]
                    best_lr = cand_lr

            ds_res["selected_lrs"][arm] = best_lr
            arm_runs = [first_seed_cache[best_lr]]
            for sd in seeds[1:]:
                r = run_single_arm(
                    arm=arm,
                    X_tr=X_tr,
                    X_va=X_va,
                    X_te=X_te,
                    var_order=var_order,
                    K=args.K,
                    M=args.M,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    seed=sd,
                    lr=best_lr,
                    t_eig=args.t_eig,
                    init_mode=args.init_mode,
                    device=device,
                )
                arm_runs.append(r)

            ds_res["runs"][arm] = arm_runs
            vals = [r["test_nll_at_best_valid"] for r in arm_runs]
            ws = [r["total_train_wall_s"] for r in arm_runs]
            nans = sum(1 for r in arm_runs if r["nan_detected"])
            ds_res["summary"][arm] = {
                "lr": best_lr,
                "mean_test_nll": float(np.mean(vals)),
                "std_test_nll": float(np.std(vals)),
                "mean_wall_s": float(np.mean(ws)),
                "nan_runs": nans,
            }
            print(
                f"  [{arm:22s}] lr={best_lr:<6g} | test_NLL={np.mean(vals):.4f} +/- {np.std(vals):.4f} | wall={np.mean(ws):.2f}s | nans={nans}",
                flush=True,
            )

        # Compute wall-clock matched NLL at best AdamW baseline's mean wall-clock budget
        ref_arm = next((a for a in ("Ortho_Sphere_AdamW", "Uniform_Sphere_AdamW", "Sphere_AdamW") if a in ds_res["summary"]), None)
        if ref_arm is not None:
            t_budget = ds_res["summary"][ref_arm]["mean_wall_s"]
            ds_res["wall_clock_matched_budget_s"] = t_budget
            ds_res["wall_clock_ref_arm"] = ref_arm
            for arm in arms:
                if arm in ds_res["runs"] and "curve" in ds_res["runs"][arm][0]:
                    wc_vals = [interpolate_nll_at_time(r["curve"], t_budget, "test_nll") for r in ds_res["runs"][arm]]
                    ds_res["summary"][arm]["wall_matched_test_nll"] = float(np.mean(wc_vals))
                    ds_res["summary"][arm]["wall_matched_std"] = float(np.std(wc_vals))

        report["datasets"][ds] = ds_res
        # Save incrementally after every dataset so partial progress is never lost
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp_path, out_path)

    report["meta"]["total_wall_s"] = time.perf_counter() - t_global
    out_path = Path(args.out)
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    print(f"\n[Stage-0a] Completed all datasets in {report['meta']['total_wall_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
