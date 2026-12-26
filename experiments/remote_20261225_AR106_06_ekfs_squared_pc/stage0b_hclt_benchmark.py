"""Stage-0b True Chow-Liu HCLT Benchmark & SoS-HCLT (M=1, 4, 16) Runner for AR106-06.

Eliminates the Stage-0a binary-tree padding topology gap by building exact zero-padding
Chow-Liu Hidden Tree (HCLT) Squared PCs on the exact same region-graph family as PyJuice.

Key G12 / Gate-1 Cold-Review Safeguards:
  1. Strict FP32 (allow_tf32=False, cudnn.allow_tf32=False), same physical GPU per dataset.
  2. Dual-timing fair PyJuice_Monotone_EM: explicitly separates one-time Triton/CUDA JIT
     compile time (`jit_compile_s`) from pure post-JIT EM training wall-clock (`pure_train_wall_s`),
     reporting BOTH pure-EM and incl-JIT wall-clock NLL curves.
  3. Identical 10% Warmup + Cosine + GradClip(1.0) + Frobenius unit-sphere retraction across
     all Euclidean squared-PC baselines, with validation-only LR selection and 3 probe seeds [101,102,103].
  4. Logs initial & final Gram condition numbers kappa(A), kappa(B) to explain Uniform vs OrthoInit
     synergy, plus Exact-KFS-Cholesky LM rollback & skip counts.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from baselines_squared_pc import (
    SphereAdamWCosine,
    SphereEmpSOAPOptimizer,
)
from ekfs_pc_core import (
    DiagAGFAdamOptimizer,
    ExactKFSCholeskyOptimizer,
    TransportedAGFAdamOptimizer,
    set_strict_fp32,
)
from hclt_squared_pc import HCLTSquaredPC, build_chow_liu_tree
from stage0a_benchmark import load_ucla_uci_dataset


@torch.no_grad()
def evaluate_hclt_nll(model: HCLTSquaredPC, X: torch.Tensor, batch_size: int = 512) -> float:
    gi = model.forward_gram_and_adjoints(use_autograd=False)
    log_Z = float(gi["log_Z"].item())  # type: ignore
    total_lc2 = 0.0
    n = X.shape[0]
    for start in range(0, n, batch_size):
        lc2, _ = model.forward_log_c2(X[start : start + batch_size], pole_eps_rel=0.0)
        total_lc2 += float(lc2.sum().item())
    return log_Z - total_lc2 / float(n)


@torch.no_grad()
def inspect_hclt_cond(model: HCLTSquaredPC) -> Dict[str, float]:
    gi = model.forward_gram_and_adjoints(use_autograd=False)
    kA_list, kB_list = [], []
    # Internal edge levels 1..H
    for l in range(1, model.L):
        A_l = gi["A_unit"][l]  # type: ignore
        B_l = gi["B_tilde"][l]  # type: ignore
        n_sample = min(4, A_l.shape[0])
        for i in range(n_sample):
            eA = torch.linalg.eigvalsh(A_l[i].double()).clamp_min(1e-30)
            eB = torch.linalg.eigvalsh(B_l[i].double()).clamp_min(1e-30)
            kA_list.append(float((eA[-1] / eA[0]).item()))
            kB_list.append(float((eB[-1] / eB[0]).item()))
    return {
        "max_kappa_A": float(max(kA_list)) if kA_list else 1.0,
        "median_kappa_A": float(np.median(kA_list)) if kA_list else 1.0,
        "max_kappa_B": float(max(kB_list)) if kB_list else 1.0,
        "median_kappa_B": float(np.median(kB_list)) if kB_list else 1.0,
        "min_A_inner": float(gi["min_A_inner"]),  # type: ignore
    }


def run_hclt_arm(
    arm: str,
    cl_tree: Dict[str, object],
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_te: torch.Tensor,
    K: int,
    M: int,
    epochs: int,
    batch_size: int,
    seed: int,
    lr: float,
    damping: float = 1e-3,
    t_eig: int = 5,
    kl_clip: float = 0.05,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    set_strict_fp32()
    torch.manual_seed(seed)
    np.random.seed(seed)

    eff_init = "uniform"
    base_arm = arm
    if arm.startswith("Ortho_"):
        eff_init = "ortho"
        base_arm = arm[len("Ortho_") :]
    elif arm.startswith("Uniform_"):
        eff_init = "uniform"
        base_arm = arm[len("Uniform_") :]

    model = HCLTSquaredPC(
        cl_tree=cl_tree,
        num_channels=K,
        num_components=M,
        num_categories=2,
        leaf_type="categorical",
        init_mode=eff_init,
        sphere_init=True,
        dtype=torch.float32,
        device=device,
    )

    n_train = X_tr.shape[0]
    steps_per_ep = max(1, (n_train + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(0.1 * total_steps))

    if base_arm == "Sphere_AdamW":
        opt: Any = SphereAdamWCosine(model, lr=lr, total_steps=total_steps, warmup_frac=0.10, grad_clip_norm=1.0)
    elif base_arm == "Sphere_EmpSOAP":
        opt = SphereEmpSOAPOptimizer(model, lr=lr, t_eig=t_eig)
    elif base_arm == "Exact_KFS_Cholesky":
        opt = ExactKFSCholeskyOptimizer(
            model,
            lr=lr,
            damping=damping,
            kl_clip=kl_clip,
            t_chol=t_eig,
            momentum=0.0,
            use_jvp_tr=True,
            lm_adaptive=True,
            a_inner_floor=1e-12,
        )
    elif base_arm == "Transported_AGF_Adam":
        opt = TransportedAGFAdamOptimizer(
            model, lr=lr, damping=damping, t_eig=t_eig, grad_clip_norm=5.0, use_transport=True
        )
    elif base_arm == "Diag_AGF_Adam":
        opt = DiagAGFAdamOptimizer(model, lr=lr, damping=damping, grad_clip_norm=5.0)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    base_lr = lr
    cond_init = inspect_hclt_cond(model)
    val0 = evaluate_hclt_nll(model, X_va)
    test0 = evaluate_hclt_nll(model, X_te)
    best_val = val0
    best_test_at_val = test0
    best_ep = 0

    curve = [{"epoch": 0, "wall_s": 0.0, "train_nll": val0, "valid_nll": val0, "test_nll": test0}]
    cum_wall = 0.0
    nan_flag = False
    global_step = 0

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_train, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ep_loss = 0.0
        n_b = 0

        for start in range(0, n_train, batch_size):
            xb = X_tr[perm[start : start + batch_size]]
            global_step += 1
            if base_arm != "Sphere_AdamW":
                if global_step <= warmup_steps:
                    mult = global_step / float(warmup_steps)
                else:
                    prog = (global_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                    mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                opt.lr = base_lr * mult

            cached_gi = getattr(opt, "cached_gram_info", None)
            is_kfs_chol = (base_arm == "Exact_KFS_Cholesky")
            nll_b, gram_info = model.fast_step_gradients(
                xb, precomputed_gram_info=cached_gi, add_grad_log_z=(not is_kfs_chol)
            )
            if is_kfs_chol:
                opt.step(gram_info, data_grad_only=True)
            elif base_arm in ("Transported_AGF_Adam", "Diag_AGF_Adam"):
                opt.step(gram_info)
            else:
                opt.step()

            if not math.isfinite(nll_b):
                nan_flag = True
                break
            ep_loss += nll_b
            n_b += 1

        torch.cuda.synchronize()
        cum_wall += time.perf_counter() - t0
        if nan_flag:
            break

        v_nll = evaluate_hclt_nll(model, X_va)
        te_nll = evaluate_hclt_nll(model, X_te)
        if not math.isfinite(v_nll):
            nan_flag = True
            break
        if v_nll < best_val:
            best_val = v_nll
            best_test_at_val = te_nll
            best_ep = ep
        curve.append(
            {
                "epoch": ep,
                "wall_s": cum_wall,
                "train_nll": ep_loss / max(1, n_b),
                "valid_nll": v_nll,
                "test_nll": te_nll,
            }
        )

    cond_end = inspect_hclt_cond(model) if not nan_flag else {}
    lm_rejects = int(getattr(opt, "lm_rejects", 0))
    lm_skips = int(getattr(opt, "lm_skips", 0))
    n_params = sum(p.numel() for p in model.parameters())
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm,
        "seed": seed,
        "lr": lr,
        "K": K,
        "M": M,
        "n_params": n_params,
        "epochs_done": len(curve) - 1,
        "total_train_wall_s": cum_wall,
        "nan_detected": nan_flag,
        "lm_rejects": lm_rejects,
        "lm_skips": lm_skips,
        "best_valid_nll": best_val,
        "test_nll_at_best_valid": best_test_at_val,
        "best_epoch": best_ep,
        "final_test_nll": curve[-1]["test_nll"],
        "cond_init": cond_init,
        "cond_end": cond_end,
        "curve": curve,
    }


def run_pyjuice_dual_timing(
    pydeps_dir: str,
    X_tr_np: np.ndarray,
    X_va_np: np.ndarray,
    X_te_np: np.ndarray,
    K: int,
    epochs: int,
    batch_size: int,
    seeds: List[int],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Run PyJuice 2.7.1 Monotone HCLT EM with FAIR DUAL WALL-CLOCK TIMING:
      - Explicitly compiles/warms up Triton/CUDA kernels once and logs `jit_compile_s`.
      - Reports BOTH `pure_train_wall_s` (post-JIT EM only) AND `total_wall_s_incl_jit`.
    """
    if pydeps_dir and pydeps_dir not in sys.path:
        sys.path.insert(0, pydeps_dir)
    import pyjuice as juice
    from pyjuice.structures import HCLT as PJ_HCLT

    set_strict_fp32()
    X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
    X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
    n_train = X_tr.shape[0]

    # Dedicated one-time JIT warmup (excluded from pure_train_wall_s, recorded in jit_compile_s!)
    torch.manual_seed(0)
    t_jit0 = time.perf_counter()
    ns_warm = PJ_HCLT(X_tr[: min(2048, n_train)].float().cpu(), num_latents=K, num_bins=2)
    pc_warm = juice.compile(ns_warm).to(device)
    # Trigger one forward + backward EM compile pass using PyJuice 2.7.1 native Triton API
    xb_w = X_tr[: min(batch_size, n_train)]
    pc_warm.init_param_flows(flows_memory=0.0)
    _ = pc_warm(xb_w)
    pc_warm.backward(xb_w, flows_memory=1.0)
    pc_warm.mini_batch_em(step_size=1.0, pseudocount=0.1)
    torch.cuda.synchronize()
    jit_compile_s = time.perf_counter() - t_jit0
    del ns_warm, pc_warm
    gc.collect()
    torch.cuda.empty_cache()

    results = []
    for s_idx, seed in enumerate(seeds):
        set_strict_fp32()
        torch.manual_seed(seed)
        np.random.seed(seed)

        t_build0 = time.perf_counter()
        ns = PJ_HCLT(X_tr.float().cpu(), num_latents=K, num_bins=2)
        pc = juice.compile(ns).to(device)
        torch.cuda.synchronize()
        build_s = time.perf_counter() - t_build0

        def _eval_pj(X_ev: torch.Tensor) -> float:
            tot = 0.0
            with torch.no_grad():
                for st in range(0, X_ev.shape[0], 512):
                    tot += float(pc(X_ev[st : st + 512]).sum().item())
            return -tot / float(X_ev.shape[0])

        val0 = _eval_pj(X_va)
        test0 = _eval_pj(X_te)
        best_val, best_test, best_ep = val0, test0, 0
        # Attribute one-time jit_compile_s amortized/tagged on seed 0 for incl_jit accounting
        seed_jit = jit_compile_s if s_idx == 0 else 0.0
        curve = [
            {
                "epoch": 0,
                "wall_s": 0.0,
                "wall_s_pure": 0.0,
                "wall_s_incl_jit": seed_jit + build_s,
                "valid_nll": val0,
                "test_nll": test0,
            }
        ]
        cum_pure = 0.0
        for ep in range(1, epochs + 1):
            perm = torch.randperm(n_train, device=device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pc.init_param_flows(flows_memory=0.0)
            for st in range(0, n_train, batch_size):
                xb = X_tr[perm[st : st + batch_size]]
                _ = pc(xb)
                pc.backward(xb, flows_memory=1.0)
            pc.mini_batch_em(step_size=1.0, pseudocount=0.1)
            torch.cuda.synchronize()
            cum_pure += time.perf_counter() - t0
            v_nll = _eval_pj(X_va)
            te_nll = _eval_pj(X_te)
            if v_nll < best_val:
                best_val, best_test, best_ep = v_nll, te_nll, ep
            curve.append(
                {
                    "epoch": ep,
                    "wall_s": cum_pure,
                    "wall_s_pure": cum_pure,
                    "wall_s_incl_jit": seed_jit + build_s + cum_pure,
                    "valid_nll": v_nll,
                    "test_nll": te_nll,
                }
            )

        results.append(
            {
                "arm": "PyJuice_Monotone_EM",
                "seed": seed,
                "K": K,
                "M": 1,
                "epochs_done": epochs,
                "jit_compile_s": jit_compile_s,
                "build_s": build_s,
                "pure_train_wall_s": cum_pure,
                "total_train_wall_s": cum_pure,
                "total_wall_s_incl_jit": seed_jit + build_s + cum_pure,
                "nan_detected": False,
                "best_valid_nll": best_val,
                "test_nll_at_best_valid": best_test,
                "best_epoch": best_ep,
                "final_test_nll": curve[-1]["test_nll"],
                "curve": curve,
            }
        )
        del ns, pc
        gc.collect()
        torch.cuda.empty_cache()
    return results


DEFAULT_LR_GRIDS: Dict[str, List[float]] = {
    "Ortho_Sphere_AdamW": [5e-4, 1e-3, 2e-3, 5e-3],
    "Uniform_Sphere_AdamW": [5e-4, 1e-3, 2e-3, 5e-3],
    "Ortho_Sphere_EmpSOAP": [5e-3, 1.5e-2, 3e-2],
    "Uniform_Diag_AGF_Adam": [1e-2, 3e-2, 5e-2],
    "Uniform_Exact_KFS_Cholesky": [0.25, 0.5, 1.0],
    "Ortho_Exact_KFS_Cholesky": [0.25, 0.5, 1.0],
    "Uniform_Transported_AGF_Adam": [5e-3, 1.5e-2],
}

COMPACT_LR_GRIDS: Dict[str, List[float]] = {
    "Ortho_Sphere_AdamW": [1e-3, 5e-3],
    "Uniform_Sphere_AdamW": [1e-3, 2e-3],
    "Ortho_Sphere_EmpSOAP": [1.5e-2],
    "Uniform_Diag_AGF_Adam": [1e-2, 3e-2],
    "Uniform_Exact_KFS_Cholesky": [0.25, 0.5],
    "Ortho_Exact_KFS_Cholesky": [0.5],
    "Uniform_Transported_AGF_Adam": [5e-3],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--pydeps-dir", type=str, default="")
    parser.add_argument("--datasets", type=str, required=True)
    parser.add_argument("--arms", type=str, required=True)
    parser.add_argument("--seeds", type=str, default="101,102,103")
    parser.add_argument("--K", type=int, default=32)
    parser.add_argument("--M", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--t-eig", type=int, default=5)
    parser.add_argument("--damping", type=float, default=1e-3)
    parser.add_argument("--kl-clip", type=float, default=0.05)
    parser.add_argument("--compact-lr", action="store_true")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    t_all0 = time.perf_counter()
    payload: Dict[str, Any] = {
        "meta": {
            "script": "stage0b_hclt_benchmark.py",
            "topology": "true_chow_liu_hclt_zero_padding",
            "device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "K": args.K,
            "M": args.M,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "t_eig": args.t_eig,
            "damping": args.damping,
            "kl_clip": args.kl_clip,
            "seeds": seeds,
            "datasets": datasets,
            "arms": arms,
        },
        "datasets": {},
    }

    for ds in datasets:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(Path(args.data_root), ds)
        cl_tree = build_chow_liu_tree(X_tr_np, is_continuous=False)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)

        # Auto-adjust batch size for small N datasets like dna (N=1600)
        eff_bs = min(args.batch_size, max(64, int(X_tr_np.shape[0] // 12)))
        print(
            f"\n================ HCLT DATASET: {ds} (D={X_tr_np.shape[1]}, H={cl_tree['max_depth']}, "
            f"K={args.K}, M={args.M}, B={eff_bs}) ================",
            flush=True,
        )
        print(f"  Shape: train={X_tr_np.shape}, valid={X_va_np.shape}, test={X_te_np.shape}", flush=True)

        ds_res: Dict[str, Any] = {
            "D": int(X_tr_np.shape[1]),
            "tree_height": int(cl_tree["max_depth"]),  # type: ignore
            "tree_root": int(cl_tree["root"]),  # type: ignore
            "n_train": int(X_tr_np.shape[0]),
            "n_valid": int(X_va_np.shape[0]),
            "n_test": int(X_te_np.shape[0]),
            "batch_size": eff_bs,
            "selected_lrs": {},
            "runs": {},
        }

        for arm in arms:
            if arm == "PyJuice_Monotone_EM":
                if args.M != 1:
                    continue
                pj_runs = run_pyjuice_dual_timing(
                    args.pydeps_dir, X_tr_np, X_va_np, X_te_np,
                    K=args.K, epochs=args.epochs, batch_size=eff_bs, seeds=seeds, device=device,
                )
                ds_res["runs"][arm] = pj_runs
                m_te = float(np.mean([r["test_nll_at_best_valid"] for r in pj_runs]))
                s_te = float(np.std([r["test_nll_at_best_valid"] for r in pj_runs]))
                w_pure = float(np.mean([r["pure_train_wall_s"] for r in pj_runs]))
                jit_s = float(pj_runs[0]["jit_compile_s"])
                print(
                    f"  [{arm:30s}] test_NLL={m_te:.4f} +/- {s_te:.4f} | pure_wall={w_pure:.2f}s (jit={jit_s:.2f}s)",
                    flush=True,
                )
                continue

            grid = COMPACT_LR_GRIDS[arm] if args.compact_lr else DEFAULT_LR_GRIDS[arm]
            best_lr = grid[0]
            best_v = float("inf")
            best_seed0_run = None
            # Tune LR strictly on seed 101 validation split
            for cand_lr in grid:
                r0 = run_hclt_arm(
                    arm=arm,
                    cl_tree=cl_tree,
                    X_tr=X_tr,
                    X_va=X_va,
                    X_te=X_te,
                    K=args.K,
                    M=args.M,
                    epochs=args.epochs,
                    batch_size=eff_bs,
                    seed=seeds[0],
                    lr=cand_lr,
                    damping=args.damping,
                    t_eig=args.t_eig,
                    kl_clip=args.kl_clip,
                    device=device,
                )
                if (not r0["nan_detected"]) and r0["best_valid_nll"] < best_v:
                    best_v = r0["best_valid_nll"]
                    best_lr = cand_lr
                    best_seed0_run = r0

            ds_res["selected_lrs"][arm] = best_lr
            arm_runs = [best_seed0_run] if best_seed0_run is not None else [
                run_hclt_arm(
                    arm, cl_tree, X_tr, X_va, X_te, args.K, args.M, args.epochs, eff_bs,
                    seeds[0], best_lr, args.damping, args.t_eig, args.kl_clip, device,
                )
            ]
            for sd in seeds[1:]:
                arm_runs.append(
                    run_hclt_arm(
                        arm, cl_tree, X_tr, X_va, X_te, args.K, args.M, args.epochs, eff_bs,
                        sd, best_lr, args.damping, args.t_eig, args.kl_clip, device,
                    )
                )
            ds_res["runs"][arm] = arm_runs
            m_te = float(np.mean([r["test_nll_at_best_valid"] for r in arm_runs]))
            s_te = float(np.std([r["test_nll_at_best_valid"] for r in arm_runs]))
            w_m = float(np.mean([r["total_train_wall_s"] for r in arm_runs]))
            nans = sum(1 for r in arm_runs if r["nan_detected"])
            rejs = sum(r["lm_rejects"] for r in arm_runs)
            print(
                f"  [{arm:30s}] lr={best_lr:<6g} | test_NLL={m_te:.4f} +/- {s_te:.4f} | wall={w_m:.2f}s | nans={nans} | lm_rej={rejs}",
                flush=True,
            )

        payload["datasets"][ds] = ds_res
        # Save incrementally after each dataset
        payload["meta"]["total_wall_s"] = time.perf_counter() - t_all0
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))

    print(f"\nSaved {args.out} in {time.perf_counter() - t_all0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
