"""Real-Data High-Dimensional Stability & Scaling Verification (Binarized MNIST, D=784).

Part A: D=784, K=64 (5 epochs = 975 steps, B=256, T_eig=5, strict FP32) comparing
  Ortho_Sphere_AdamW, Uniform_Sphere_AdamW, and Uniform_Exact_KFS_Cholesky
  using deterministic 2D spatial Morton Z-order (quadtree) on real 50k Binarized MNIST.
Part B: D=784, K=256 (1,000 steps = 5+ epochs, B=256, T_eig=5, strict FP32) sustained
  FP32 stability test of Uniform_Exact_KFS_Cholesky on real 50k Binarized MNIST
  (contrasting with synthetic 512-sample overfitting Z-collapse in verify_2c_10k.py).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from ekfs_pc_core import ExactKFSCholeskyOptimizer, SquaredTreePC, set_strict_fp32
from stage0a_benchmark import evaluate_nll, run_single_arm


def load_binarized_mnist(data_root: Path):
    ds_dir = data_root / "datasets" / "binarized_mnist"
    def _load(split: str) -> np.ndarray:
        p = ds_dir / f"binarized_mnist.{split}.data"
        first_line = p.read_text().splitlines()[0]
        delim = "," if "," in first_line else None
        return np.loadtxt(p, delimiter=delim, dtype=np.int64)
    return _load("train"), _load("valid"), _load("test")


def morton_z_order_28x28() -> List[int]:
    """Deterministic 2D spatial Morton (Z-order) quadtree ordering of 28x28 pixels."""
    def interleave_bits(r: int, c: int) -> int:
        z = 0
        for b in range(5):
            z |= ((r >> b) & 1) << (2 * b + 1)
            z |= ((c >> b) & 1) << (2 * b)
        return z

    coords = [(interleave_bits(r, c), r * 28 + c) for r in range(28) for c in range(28)]
    coords.sort(key=lambda x: x[0])
    return [idx for _, idx in coords]


def run_sustained_d784_k256(
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_te: torch.Tensor,
    var_order: List[int],
    n_steps: int = 1000,
    batch_size: int = 256,
    t_eig: int = 5,
    damping: float = 1e-2,
    kl_clip: float = 0.02,
    lr: float = 0.5,
    seed: int = 101,
    device: torch.device = torch.device("cuda"),
) -> Dict:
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
        t_chol=t_eig,
        momentum=0.0,
        use_jvp_tr=True,
    )

    n_train = X_tr.shape[0]
    n_params = sum(p.numel() for p in model.parameters())
    val0 = evaluate_nll(model, X_va[:2048], batch_size=256)
    test0 = evaluate_nll(model, X_te[:2048], batch_size=256)
    print(f"[Part B D=784 K=256] n_params={n_params:,} | init val_NLL={val0:.3f} test_NLL={test0:.3f}", flush=True)

    trace = [{"step": 0, "wall_s": 0.0, "val_nll_2k": val0, "test_nll_2k": test0}]
    nan_events = 0
    steps_done = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        xb = X_tr[idx]
        opt.lr = lr * min(1.0, step / 100.0)
        nll_b, gram_info = model.fast_step_gradients(xb)
        eff_lr = float(opt.step(gram_info))
        if not math.isfinite(nll_b):
            nan_events += 1
            print(f"  [Part B] NaN/Inf detected at step {step}: nll={nll_b}", flush=True)
            break
        steps_done = step
        if step % 200 == 0 or step == n_steps:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            v_nll = evaluate_nll(model, X_va[:2048], batch_size=256)
            te_nll = evaluate_nll(model, X_te[:2048], batch_size=256)
            trace.append(
                {
                    "step": step,
                    "wall_s": dt,
                    "batch_nll": float(nll_b),
                    "val_nll_2k": v_nll,
                    "test_nll_2k": te_nll,
                    "eff_lr": eff_lr,
                }
            )
            print(
                f"  [Part B] step {step:4d}/{n_steps} | wall={dt:6.1f}s ({1000.0*dt/step:5.1f} ms/st) "
                f"| batch={nll_b:7.3f} | val2k={v_nll:7.3f} | test2k={te_nll:7.3f}",
                flush=True,
            )

    torch.cuda.synchronize()
    total_wall = time.perf_counter() - t0
    full_test = evaluate_nll(model, X_te, batch_size=256) if nan_events == 0 else float("nan")
    full_val = evaluate_nll(model, X_va, batch_size=256) if nan_events == 0 else float("nan")
    print(
        f"[Part B DONE] steps={steps_done}/{n_steps} nan={nan_events} wall={total_wall:.1f}s "
        f"| full_val_NLL={full_val:.4f} full_test_NLL={full_test:.4f} (bpd={full_test/(784*math.log(2)):.4f})",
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
        "steps_target": n_steps,
        "steps_completed": steps_done,
        "nan_or_inf_events": nan_events,
        "total_wall_s": total_wall,
        "ms_per_step": 1000.0 * total_wall / max(steps_done, 1),
        "full_valid_nll": full_val,
        "full_test_nll": full_test,
        "full_test_bpd": full_test / (784.0 * math.log(2.0)) if math.isfinite(full_test) else float("nan"),
        "pass": (nan_events == 0 and steps_done == n_steps),
        "trace": trace,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--k64-epochs", type=int, default=6)
    parser.add_argument("--k256-steps", type=int, default=1000)
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    X_tr_np, X_va_np, X_te_np = load_binarized_mnist(Path(args.data_root))
    X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
    X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
    var_order = morton_z_order_28x28()
    print(f"[Binarized MNIST] train={X_tr.shape}, valid={X_va.shape}, test={X_te.shape}", flush=True)

    # Part A: D=784, K=64 same-GPU comparison (including lr=0.002 & lr=0.005 for AdamW steelmen)
    part_a = {}
    arm_specs = [
        ("Ortho_Sphere_AdamW_lr2e-3", "Ortho_Sphere_AdamW", 0.002, 1e-3, 0.05),
        ("Ortho_Sphere_AdamW_lr5e-3", "Ortho_Sphere_AdamW", 0.005, 1e-3, 0.05),
        ("Uniform_Sphere_AdamW_lr2e-3", "Uniform_Sphere_AdamW", 0.002, 1e-3, 0.05),
        ("Uniform_Sphere_AdamW_lr5e-3", "Uniform_Sphere_AdamW", 0.005, 1e-3, 0.05),
        ("Uniform_Exact_KFS_Cholesky", "Uniform_Exact_KFS_Cholesky", 0.5, 1e-2, 0.02),
    ]
    for label, arm, lr, damp, klc in arm_specs:
        print(f"\n[Part A D=784 K=64] Running {label} (lr={lr}, damping={damp}, kl_clip={klc})...", flush=True)
        res = run_single_arm(
            arm=arm,
            X_tr=X_tr,
            X_va=X_va,
            X_te=X_te,
            var_order=var_order,
            K=64,
            M=1,
            epochs=args.k64_epochs,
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
        part_a[label] = res
        print(
            f"  -> {label:28s} | test_NLL={res['test_nll_at_best_valid']:.4f} (bpd={bpd:.4f}) "
            f"| wall={res['total_train_wall_s']:.2f}s | nans={res['nan_detected']}",
            flush=True,
        )

    # Part B: D=784, K=256 sustained 1000-step real-data stability
    part_b = run_sustained_d784_k256(
        X_tr=X_tr,
        X_va=X_va,
        X_te=X_te,
        var_order=var_order,
        n_steps=args.k256_steps,
        batch_size=256,
        t_eig=5,
        damping=1e-2,
        kl_clip=0.02,
        lr=0.5,
        seed=101,
        device=device,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "script": "verify_2c_real_mnist.py",
            "dataset": "binarized_mnist",
            "device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "var_order": "morton_z_order_28x28",
        },
        "part_a_d784_k64": part_a,
        "part_b_d784_k256_sustained": part_b,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
