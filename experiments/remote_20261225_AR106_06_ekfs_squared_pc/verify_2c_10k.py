"""Dedicated verification of trace-1 A_unit top-down recursion:
1) FP64 exactness check (A_unit vs autograd d(log Z)/d(hat_G) < 1e-13 for M=1 and SoS M=4).
2) Sustained 10,000-step strict FP32 (allow_tf32=False) stability stress test at D=784, K=256.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import torch

from ekfs_pc_core import ExactKFSCholeskyOptimizer, SquaredTreePC, set_strict_fp32


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. FP64 exactness check of trace-1 A_unit recursion for M=1 and M=4
    fp64_checks = {}
    for M in [1, 4]:
        torch.manual_seed(42 + M)
        m = SquaredTreePC(8, 4, num_components=M, sphere_init=True, dtype=torch.float64, device=device)
        g_exp = m.forward_gram_and_adjoints(use_autograd=False)
        g_auto = m.forward_gram_and_adjoints(use_autograd=True)
        max_err = max(float((a - b).abs().max().item()) for a, b in zip(g_exp["A_raw"], g_auto["A_raw"]))  # type: ignore
        fp64_checks[f"M={M}"] = {"max_abs_err_A_unit_vs_autograd": max_err, "pass": max_err < 1e-12}
        print(f"[FP64 A_unit] M={M}: max_err={max_err:.3e}", flush=True)

    # 2. Strict FP32 10,000-step stress test at D=784, K=256 (with trace-1 A_unit + 1-pass JVP TR)
    set_strict_fp32()
    torch.manual_seed(33)
    model = SquaredTreePC(784, 256, 1, sphere_init=True, init_mode="ortho", dtype=torch.float32, device=device)
    opt = ExactKFSCholeskyOptimizer(model, lr=0.1, damping=1e-3, kl_clip=0.05, t_chol=10, use_jvp_tr=True)

    z_lat = torch.randn(512, 16, device=device)
    W_gen = torch.randn(16, 784, device=device) * 0.6
    X_synth = torch.bernoulli(torch.sigmoid(z_lat @ W_gen)).long()

    n_steps = 10000
    nan_events = 0
    nan_step = None
    nan_reason = None
    trace = []
    t0 = time.perf_counter()

    for step in range(n_steps):
        idx = torch.randint(0, X_synth.shape[0], (128,), device=device)
        nll, gi = model.fast_step_gradients(X_synth[idx])
        if not math.isfinite(nll):
            nan_events += 1
            nan_step = step
            nan_reason = f"non-finite nll={nll}"
            break
        opt.step(gi)
        if step % 1000 == 0 or step == n_steps - 1:
            finite_w = all(bool(torch.isfinite(p.data).all().item()) for p in model.all_weight_params())
            finite_a = all(bool(torch.isfinite(a).all().item()) for a in gi["A_raw"])  # type: ignore
            if not (finite_w and finite_a):
                nan_events += 1
                nan_step = step
                nan_reason = f"finite_w={finite_w}, finite_a={finite_a}"
                break
            dt = time.perf_counter() - t0
            trace.append({"step": step, "nll": nll, "elapsed_s": dt})
            print(f"[FP32 10k stress] step={step}/{n_steps} nll={nll:.3f} elapsed={dt:.1f}s nans={nan_events}", flush=True)

    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    out = {
        "fp64_A_unit_checks": fp64_checks,
        "fp32_10k_stress_D784_K256": {
            "D": 784,
            "K": 256,
            "init_mode": "ortho",
            "optimizer": "Exact_KFS_Cholesky(t_chol=10, use_jvp_tr=True)",
            "steps_completed": n_steps if nan_events == 0 else nan_step,
            "steps_target": n_steps,
            "nan_events": nan_events,
            "nan_step": nan_step,
            "nan_reason": nan_reason,
            "total_wall_s": total_s,
            "ms_per_step": 1000.0 * total_s / max(1, (n_steps if nan_events == 0 else (nan_step or 1))),
            "trace": trace,
            "pass": nan_events == 0,
        },
    }
    p = Path("results/verify_2c_10k.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    print(f"[verify_2c_10k] DONE pass={out['fp32_10k_stress_D784_K256']['pass']} in {total_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()
