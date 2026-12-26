"""Stage-0b Step 1 Hard Prerequisite Gate:
  1) Part 1A (mode='k256_10k'): Real 50k Binarized MNIST (D=784, K=256, 67.4M params),
     strict FP32 (allow_tf32=False), 10,000 steps of Exact-KFS-Cholesky with
     Levenberg-Marquardt adaptive damping + step rollback + A_inner floor guard.
     Verifies 0 NaN across 10,000 steps and reports final full valid/test NLL & bpd.
  2) Part 1B (mode='k64_adamw_sweep'): Real 50k Binarized MNIST (D=784, K=64, 6 epochs, B=256),
     strict FP32, full Sphere-AdamW LR grid {5e-4, 1e-3, 1e-2} for both OrthoInit and Uniform(0,1)
     (completing {2e-3, 5e-3} from verify_2c_real_mnist.json) + LM-guarded Uniform_Exact_KFS_Cholesky.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from ekfs_pc_core import ExactKFSCholeskyOptimizer, SquaredTreePC, set_strict_fp32
from stage0a_benchmark import evaluate_nll, run_single_arm
from verify_2c_real_mnist import load_binarized_mnist, morton_z_order_28x28


def run_k256_10k(
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_te: torch.Tensor,
    var_order: List[int],
    n_steps: int = 10000,
    batch_size: int = 128,
    t_chol: int = 10,
    lr: float = 0.5,
    damping: float = 1e-2,
    kl_clip: float = 0.015,
    a_inner_floor: float = 1e-12,
    weight_decay: float = 0.0,
    seed: int = 101,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    set_strict_fp32()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = SquaredTreePC(
        num_vars=784,
        num_channels=256,
        num_components=1,
        var_order=var_order,
        init_mode="uniform",
        device=device,
        dtype=torch.float32,
    )
    opt = ExactKFSCholeskyOptimizer(
        model,
        lr=lr,
        damping=damping,
        kl_clip=kl_clip,
        t_chol=t_chol,
        momentum=0.0,
        use_jvp_tr=True,
        lm_adaptive=True,
        a_inner_floor=a_inner_floor,
        lm_inc=3.0,
        lm_dec=0.95,
        max_damping=1.0,
        max_lm_retries=6,
        weight_decay=weight_decay,
    )

    n_train = X_tr.shape[0]
    n_params = sum(p.numel() for p in model.parameters())
    val0 = evaluate_nll(model, X_va[:2048], batch_size=256)
    test0 = evaluate_nll(model, X_te[:2048], batch_size=256)
    print(
        f"[Step 1A D=784 K=256 10k] n_params={n_params:,} | B={batch_size} t_chol={t_chol} "
        f"a_floor={a_inner_floor} | init val2k={val0:.3f} test2k={test0:.3f}",
        flush=True,
    )

    trace = [{"step": 0, "wall_s": 0.0, "val_nll_2k": val0, "test_nll_2k": test0}]
    nan_events = 0
    steps_done = 0
    best_val2k = val0
    best_test2k = test0
    best_step = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        xb = X_tr[idx]
        # 5% warmup + cosine decay across 10k steps (min 5% lr)
        if step <= 500:
            lr_mult = step / 500.0
        else:
            prog = (step - 500) / float(max(1, n_steps - 500))
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.lr = lr * lr_mult
        # Exact quadratic trust-region cosine scaling: KL ~ eff_lr^2 => kl_clip ~ lr_mult^2
        opt.kl_clip = kl_clip * (lr_mult * lr_mult)

        nll_b, gram_info = model.fast_step_gradients(
            xb, precomputed_gram_info=opt.cached_gram_info, add_grad_log_z=False
        )
        eff_lr = float(opt.step(gram_info, data_grad_only=True))
        if not math.isfinite(nll_b):
            nan_events += 1
            print(f"  [Step 1A] NaN/Inf at step {step}: nll={nll_b}", flush=True)
            break
        steps_done = step
        if step % 500 == 0 or step == n_steps:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            v_nll = evaluate_nll(model, X_va[:2048], batch_size=256)
            te_nll = evaluate_nll(model, X_te[:2048], batch_size=256)
            if v_nll < best_val2k:
                best_val2k = v_nll
                best_test2k = te_nll
                best_step = step
            min_a = float(opt.cached_gram_info["min_A_inner"]) if opt.cached_gram_info is not None else float("nan")
            rec = {
                "step": step,
                "wall_s": dt,
                "ms_per_step": 1000.0 * dt / step,
                "batch_nll": float(nll_b),
                "val_nll_2k": v_nll,
                "test_nll_2k": te_nll,
                "eff_lr": eff_lr,
                "cur_damping": float(opt.cur_damping),
                "min_A_inner": min_a,
                "lm_rejects": int(opt.lm_rejects),
                "lm_skips": int(opt.lm_skips),
            }
            trace.append(rec)
            print(
                f"  [Step 1A] step {step:5d}/{n_steps} | wall={dt:6.1f}s ({1000.0*dt/step:5.1f} ms/st) "
                f"| val2k={v_nll:6.3f} | test2k={te_nll:6.3f} (bpd={te_nll/(784*math.log(2)):.4f}) "
                f"| damp={opt.cur_damping:.2e} | minA={min_a:.2e} | rej={opt.lm_rejects} skip={opt.lm_skips} rc={opt.rej_counts}",
                flush=True,
            )

    torch.cuda.synchronize()
    total_wall = time.perf_counter() - t0
    full_val = evaluate_nll(model, X_va, batch_size=256) if nan_events == 0 else float("nan")
    full_test = evaluate_nll(model, X_te, batch_size=256) if nan_events == 0 else float("nan")
    full_bpd = full_test / (784.0 * math.log(2.0)) if math.isfinite(full_test) else float("nan")
    # Independent FP64 log_Z cross-check on the final 67.4M-parameter checkpoint
    fp64_logz_err = float("nan")
    if nan_events == 0:
        with torch.no_grad():
            lz32 = float(model.forward_gram_and_adjoints(use_autograd=False)["log_Z"].item())
            m64 = copy.deepcopy(model).double()
            lz64 = float(m64.forward_gram_and_adjoints(use_autograd=False)["log_Z"].item())
            fp64_logz_err = float(lz32 - lz64)
            del m64
    print(
        f"[Step 1A DONE] steps={steps_done}/{n_steps} nan={nan_events} wall={total_wall:.1f}s "
        f"| rej={opt.lm_rejects} skip={opt.lm_skips} | fp32_vs_fp64_logZ_err={fp64_logz_err:+.4f} "
        f"| full_val_NLL={full_val:.4f} full_test_NLL={full_test:.4f} (bpd={full_bpd:.4f})",
        flush=True,
    )
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "D": 784,
        "K": 256,
        "M": 1,
        "n_params": n_params,
        "batch_size": batch_size,
        "t_chol": t_chol,
        "steps_target": n_steps,
        "steps_completed": steps_done,
        "nan_or_inf_events": nan_events,
        "lm_rejects": int(trace[-1].get("lm_rejects", 0)) if len(trace) > 1 else 0,
        "lm_skips": int(trace[-1].get("lm_skips", 0)) if len(trace) > 1 else 0,
        "fp32_vs_fp64_logZ_err": fp64_logz_err,
        "total_wall_s": total_wall,
        "ms_per_step": 1000.0 * total_wall / max(steps_done, 1),
        "best_val_nll_2k": best_val2k,
        "best_test_nll_2k": best_test2k,
        "best_step": best_step,
        "full_valid_nll": full_val,
        "full_test_nll": full_test,
        "full_test_bpd": full_bpd,
        "zero_nan_10k_verified": (nan_events == 0 and steps_done == n_steps and math.isfinite(full_test) and full_test > 0.0),
        "trace": trace,
    }


def run_k64_adamw_sweep(
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_te: torch.Tensor,
    var_order: List[int],
    epochs: int = 6,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Complete Sphere-AdamW LR grid {5e-4, 1e-3, 1e-2} for Ortho & Uniform + LM-guarded Exact_KFS_Cholesky."""
    specs = [
        ("Ortho_Sphere_AdamW_lr5e-4", "Ortho_Sphere_AdamW", 5e-4, 1e-3, 0.05),
        ("Ortho_Sphere_AdamW_lr1e-3", "Ortho_Sphere_AdamW", 1e-3, 1e-3, 0.05),
        ("Ortho_Sphere_AdamW_lr1e-2", "Ortho_Sphere_AdamW", 1e-2, 1e-3, 0.05),
        ("Uniform_Sphere_AdamW_lr5e-4", "Uniform_Sphere_AdamW", 5e-4, 1e-3, 0.05),
        ("Uniform_Sphere_AdamW_lr1e-3", "Uniform_Sphere_AdamW", 1e-3, 1e-3, 0.05),
        ("Uniform_Sphere_AdamW_lr1e-2", "Uniform_Sphere_AdamW", 1e-2, 1e-3, 0.05),
        ("Uniform_Exact_KFS_Cholesky_LM", "Uniform_Exact_KFS_Cholesky", 0.5, 1e-2, 0.02),
    ]
    out: Dict[str, Any] = {}
    for label, arm, lr, damp, klc in specs:
        print(f"\n[Step 1B D=784 K=64] Running {label} (lr={lr})...", flush=True)
        res = run_single_arm(
            arm=arm,
            X_tr=X_tr,
            X_va=X_va,
            X_te=X_te,
            var_order=var_order,
            K=64,
            M=1,
            epochs=epochs,
            batch_size=256,
            seed=101,
            lr=lr,
            damping=damp,
            t_eig=5,
            kl_clip=klc,
            init_mode="ortho",
            use_jvp_tr=True,
            device=device,
        )
        bpd = res["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
        res["test_bpd_at_best_valid"] = bpd
        out[label] = res
        print(
            f"  -> {label:32s} | test_NLL={res['test_nll_at_best_valid']:.4f} (bpd={bpd:.4f}) "
            f"| wall={res['total_train_wall_s']:.2f}s | nans={res['nan_detected']}",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["k256_10k", "k64_adamw_sweep"], required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--t-chol", type=int, default=10)
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    X_tr_np, X_va_np, X_te_np = load_binarized_mnist(Path(args.data_root))
    X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
    X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
    var_order = morton_z_order_28x28()

    payload: Dict[str, Any] = {
        "meta": {
            "script": "step1_mnist_gate.py",
            "mode": args.mode,
            "dataset": "binarized_mnist",
            "device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "var_order": "morton_z_order_28x28",
        }
    }
    if args.mode == "k256_10k":
        payload["result"] = run_k256_10k(
            X_tr, X_va, X_te, var_order,
            n_steps=args.steps, batch_size=args.batch_size, t_chol=args.t_chol, device=device,
        )
    else:
        payload["result"] = run_k64_adamw_sweep(X_tr, X_va, X_te, var_order, epochs=6, device=device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
