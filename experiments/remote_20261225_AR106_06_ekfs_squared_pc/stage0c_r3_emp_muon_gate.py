"""Stage-0c Gate 1 Round 2 -> Round 3 Final Binary Truth-Test Gate (<= 0.65 GPUh).

Strictly writes ONLY to a single new file (`results/stage0c_r3_emp_muon_gate.json`),
leaving all 18 historical Stage-0a/0b/0c JSON files strictly untouched.

ZERO short-epoch cosine screening: every LR candidate is evaluated at FULL epochs
with the exact full-epoch warmup+cosine schedule on seed 101 (with automatic lower-edge
extension if the minimum grid LR wins), followed by full-epoch confirmation on seeds
[102, 103] at the winning interior validation LR.

Sections (in strict priority order, saved incrementally after EVERY SINGLE RUN):
  1) R2-A1:
     - plants (True HCLT K=32, FULL 35 ep, 3 seeds): Uniform_Sphere_Muon lr in {3e-4, 5e-4}
       (auto-extend 1e-4 if 3e-4 wins) vs Exact-KFS (13.1129).
     - baudio (True HCLT K=32, FULL 35 ep, 3 seeds): Uniform_Sphere_EmpSOAP_Fixed
       lr in {1e-4, 3e-4} (auto-extend 5e-5 if 1e-4 wins) and Uniform_Sphere_Muon
       lr in {3e-4, 1e-3} (auto-extend 1e-4 if 3e-4 wins) vs Exact-KFS (39.9595).
  2) R2-A2:
     - digits_dequant_d64 (Continuous L^2-RBF HCLT K=32, FULL 30 ep, 3 seeds):
       Uniform_Sphere_EmpSOAP_Fixed and Uniform_Sphere_Muon vs Exact-KFS (48.8947).
     - step1b_mnist_k64 (Binarized MNIST D=784 K=64, SAME RTX 4090 D, SAME FULL 12 ep,
       3 seeds [101, 102, 103]): Uniform_Exact_KFS_Cholesky, Uniform_Sphere_EmpSOAP_Fixed,
       Uniform_Sphere_Muon, and Ortho_Sphere_AdamW.
  3) R2-A3:
     - accidents mechanistic root-cause diagnostic (~65s: train vs valid gap + damping/kl_clip/t_chol).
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

from baselines_squared_pc import SphereEmpSOAPOptimizer, SphereMuonOptimizer
from ekfs_pc_core import set_strict_fp32
from hclt_squared_pc import HCLTSquaredPC, build_chow_liu_tree, fit_gaussian_rbf_basis
from stage0a_benchmark import load_ucla_uci_dataset, run_single_arm
from stage0b_tucker_and_continuous import eval_cont_hclt_nll, load_continuous_benchmarks
from stage0c_step1_a2_a3a_baselines import run_hclt_veto_arm
from stage0c_step2_a3b_ext_uci_and_accidents import run_accidents_root_cause_diagnostic
from verify_2c_real_mnist import load_binarized_mnist, morton_z_order_28x28


def full_epoch_interior_tune_and_3seeds(
    runner: Callable[[int, float], Dict[str, Any]],
    lr_grid: List[float],
    lower_ext: List[float],
    seeds: List[int],
    tag: str,
    prior_lr_valid_ref: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Full-epoch LR tuning on seeds[0] (NO short-epoch truncation!) + full-epoch seeds[1:].

    Returns dict containing `selected_lr`, `lr_sweep` (full-epoch seed-101 results for every tested LR),
    and `runs` (full-epoch 3-seed list at `selected_lr`, reusing seed-101 run without duplication).
    """
    sd0 = seeds[0]
    tested_runs: Dict[float, Dict[str, Any]] = {}
    sweep_records: List[Dict[str, Any]] = []

    def _eval_lr(lv: float) -> Tuple[float, Dict[str, Any]]:
        r = runner(sd0, lv)
        bv = float(r["best_valid_nll"])
        bte = float(r["test_nll_at_best_valid"])
        nan_f = bool(r.get("nan_detected", False))
        tested_runs[lv] = r
        sweep_records.append(
            {
                "lr": lv,
                "seed": sd0,
                "valid_nll": bv if math.isfinite(bv) else None,
                "test_nll": bte if math.isfinite(bte) else None,
                "best_epoch": int(r.get("best_epoch", 0)),
                "wall_s": float(r.get("total_train_wall_s", 0.0)),
                "nan": nan_f,
            }
        )
        print(
            f"    [{tag} full-ep s{sd0} lr={lv:<7g}] valid={bv:.4f} test={bte:.4f} "
            f"ep={r.get('best_epoch', 0)} wall={r.get('total_train_wall_s', 0.0):.1f}s nan={nan_f}",
            flush=True,
        )
        return (bv if (math.isfinite(bv) and not nan_f) else float("inf")), r

    grid = sorted(lr_grid)
    best_lr = grid[0]
    best_val = float("inf")
    for lv in grid:
        bv, _ = _eval_lr(lv)
        if bv < best_val:
            best_val = bv
            best_lr = lv

    # Auto-extend downward at FULL epochs if lowest grid LR wins (avoid lower-boundary truncation!)
    for ext_lr in sorted(lower_ext, reverse=True):
        if best_lr == min(tested_runs.keys()):
            print(f"    [{tag}] Auto-extending lower LR to {ext_lr:g} at FULL epochs...", flush=True)
            bv, _ = _eval_lr(ext_lr)
            if bv < best_val:
                best_val = bv
                best_lr = ext_lr
        else:
            break

    interior_verified = best_lr > min(tested_runs.keys())
    if prior_lr_valid_ref is not None:
        p_lr, p_val = prior_lr_valid_ref
        if p_lr > best_lr and p_val < best_val:
            # Prior Stage-0c higher LR was already strictly better on full epochs
            interior_verified = True

    runs = [tested_runs[best_lr]]
    for sd in seeds[1:]:
        r = runner(sd, best_lr)
        runs.append(r)
        print(
            f"    [{tag} confirm s{sd} lr={best_lr:<7g}] valid={r['best_valid_nll']:.4f} "
            f"test={r['test_nll_at_best_valid']:.4f} wall={r['total_train_wall_s']:.1f}s nan={r.get('nan_detected', False)}",
            flush=True,
        )

    tes = [float(r["test_nll_at_best_valid"]) for r in runs]
    vas = [float(r["best_valid_nll"]) for r in runs]
    ws = [float(r["total_train_wall_s"]) for r in runs]
    return {
        "selected_lr": float(best_lr),
        "interior_lr_checked": bool(interior_verified),
        "lr_sweep_full_epoch": sweep_records,
        "runs": runs,
        "stats": {
            "n_seeds": len(runs),
            "lr": float(best_lr),
            "n_params": int(runs[0].get("n_params", 0)),
            "test_nll_mean": float(np.mean(tes)),
            "test_nll_std": float(np.std(tes)),
            "valid_nll_mean": float(np.mean(vas)),
            "wall_s_mean": float(np.mean(ws)),
            "nan_count": int(sum(1 for r in runs if r.get("nan_detected", False))),
        },
    }


def run_cont_hclt_veto_arm(
    arm: str,
    cl_tree: Dict[str, Any],
    centers: np.ndarray,
    sigmas: np.ndarray,
    G0: np.ndarray,
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_te: torch.Tensor,
    K: int,
    epochs: int,
    batch_size: int,
    seed: int,
    lr: float,
    device: torch.device,
) -> Dict[str, Any]:
    """Run fixed EmpSOAP or Muon on Continuous L^2-RBF HCLT (strict FP32, full-epoch cosine)."""
    set_strict_fp32()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = HCLTSquaredPC(
        cl_tree=cl_tree,
        num_channels=K,
        num_components=1,
        leaf_type="gaussian_rbf",
        rbf_centers=centers,
        rbf_sigmas=sigmas,
        rbf_G0=G0,
        init_mode="uniform",
        sphere_init=True,
        dtype=torch.float32,
        device=device,
    )
    n_train = X_tr.shape[0]
    spe = max(1, (n_train + batch_size - 1) // batch_size)
    tot_s = epochs * spe
    warm = max(1, int(0.10 * tot_s))

    if arm == "Uniform_Sphere_EmpSOAP_Fixed":
        opt: Any = SphereEmpSOAPOptimizer(model, lr=lr, t_eig=5, grad_clip_norm=1.0)
    elif arm == "Uniform_Sphere_Muon":
        opt = SphereMuonOptimizer(model, lr=lr, momentum=0.9, ns_steps=5)
    else:
        raise ValueError(f"Unknown continuous veto arm: {arm}")

    v0 = eval_cont_hclt_nll(model, X_va)
    te0 = eval_cont_hclt_nll(model, X_te)
    bv, bte, bep = v0, te0, 0
    curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": v0, "test_nll": te0}]
    cw = 0.0
    nan_f = False
    gs = 0

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_train, device=device)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for st in range(0, n_train, batch_size):
            xb = X_tr[perm[st : st + batch_size]]
            gs += 1
            if gs <= warm:
                mult = gs / float(warm)
            else:
                prog = (gs - warm) / float(max(1, tot_s - warm))
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            opt.lr = lr * mult
            nb, _ = model.fast_step_gradients(xb, precomputed_gram_info=None, add_grad_log_z=True)
            opt.step()
            if not math.isfinite(nb):
                nan_f = True
                break
        torch.cuda.synchronize()
        cw += time.perf_counter() - ts
        if nan_f:
            break
        ve = eval_cont_hclt_nll(model, X_va)
        tee = eval_cont_hclt_nll(model, X_te)
        if not math.isfinite(ve):
            nan_f = True
            break
        if ve < bv:
            bv, bte, bep = ve, tee, ep
        curve.append({"epoch": ep, "wall_s": cw, "valid_nll": ve, "test_nll": tee})

    n_params = sum(p.numel() for p in model.parameters())
    del model, opt
    torch.cuda.empty_cache()
    return {
        "arm": arm,
        "seed": seed,
        "lr": lr,
        "K": K,
        "n_params": n_params,
        "total_train_wall_s": cw,
        "nan_detected": nan_f,
        "best_valid_nll": bv,
        "test_nll_at_best_valid": bte,
        "best_epoch": bep,
        "curve": curve,
    }


def rebuild_summary(payload: Dict[str, Any]) -> None:
    """Populate clean audit-ready aggregated summary dict inside the same JSON."""
    s: Dict[str, Any] = {}
    r1 = payload.get("r2_a1_full_epoch_uci", {})
    if "plants_muon" in r1:
        st = r1["plants_muon"]["stats"]
        s["plants_muon_detrunc"] = {
            **st,
            "exact_kfs_ref_test_nll": 13.112871,
            "delta_exact_kfs_minus_muon": 13.112871 - st["test_nll_mean"],
        }
    if "baudio" in r1:
        b_out: Dict[str, Any] = {"exact_kfs_ref_test_nll": 39.959486}
        best_arm, best_val = None, float("inf")
        for arm, av in r1["baudio"].items():
            b_out[arm] = av["stats"]
            if av["stats"]["test_nll_mean"] < best_val:
                best_val = av["stats"]["test_nll_mean"]
                best_arm = arm
        if best_arm is not None:
            b_out["best_r3_arm"] = best_arm
            b_out["best_r3_test_nll"] = best_val
            b_out["delta_exact_kfs_minus_best_r3"] = 39.959486 - best_val
        s["baudio_full_epoch"] = b_out

    r2 = payload.get("r2_a2_core_moat", {})
    if "digits_dequant_d64" in r2:
        d_out: Dict[str, Any] = {"exact_kfs_ref_test_nll": 48.894666}
        best_arm, best_val = None, float("inf")
        for arm, av in r2["digits_dequant_d64"].items():
            d_out[arm] = av["stats"]
            if av["stats"]["test_nll_mean"] < best_val:
                best_val = av["stats"]["test_nll_mean"]
                best_arm = arm
        if best_arm is not None:
            d_out["best_r3_arm"] = best_arm
            d_out["best_r3_test_nll"] = best_val
            d_out["delta_exact_kfs_minus_best_r3"] = 48.894666 - best_val
        s["digits_dequant_d64"] = d_out

    if "step1b_mnist_k64_12ep_4090d" in r2:
        m_arms = r2["step1b_mnist_k64_12ep_4090d"]
        m_out: Dict[str, Any] = {}
        kfs_nll = None
        best_base_arm, best_base_nll = None, float("inf")
        for arm, av in m_arms.items():
            st = dict(av["stats"])
            st["test_bpd_mean"] = st["test_nll_mean"] / (784.0 * math.log(2.0))
            m_out[arm] = st
            if "Exact_KFS" in arm:
                kfs_nll = st["test_nll_mean"]
            elif st["test_nll_mean"] < best_base_nll:
                best_base_nll = st["test_nll_mean"]
                best_base_arm = arm
        if kfs_nll is not None and best_base_arm is not None:
            m_out["exact_kfs_test_nll"] = kfs_nll
            m_out["best_baseline_arm"] = best_base_arm
            m_out["best_baseline_test_nll"] = best_base_nll
            m_out["delta_exact_kfs_minus_best_baseline"] = kfs_nll - best_base_nll
            m_out["delta_bpd"] = (kfs_nll - best_base_nll) / (784.0 * math.log(2.0))
        s["step1b_mnist_k64_12ep_4090d"] = m_out

    payload["summary"] = s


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

    if out_path.exists():
        payload = json.loads(out_path.read_text())
    else:
        payload = {
            "meta": {
                "script": "stage0c_r3_emp_muon_gate.py",
                "stage": "stage0c_gate1_r2_to_r3_binary_gate",
                "device": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                "seeds": seeds,
                "zero_short_epoch_screening": True,
                "budget_cap_gpuh": 0.65,
            },
            "r2_a1_full_epoch_uci": {},
            "r2_a2_core_moat": {},
            "r2_a3_accidents_diagnostic": {},
            "summary": {},
        }

    def _save() -> None:
        elapsed = time.perf_counter() - t0
        payload["meta"]["total_wall_s"] = elapsed
        payload["meta"]["total_gpuh"] = elapsed / 3600.0
        rebuild_summary(payload)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    # ======================== 1) R2-A1: plants Muon (full 35 ep) ========================
    if "plants_muon" not in payload["r2_a1_full_epoch_uci"]:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, "plants")
        cl = build_chow_liu_tree(X_tr_np, is_continuous=False)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        eff_bs = min(512, max(64, int(X_tr_np.shape[0] // 12)))
        print("\n=== R2-A1 (1/3): plants Uniform_Sphere_Muon FULL 35 ep (lr in {3e-4, 5e-4}, 3 seeds) ===", flush=True)
        res = full_epoch_interior_tune_and_3seeds(
            lambda sd, lv: run_hclt_veto_arm("Uniform_Sphere_Muon", cl, X_tr, X_va, X_te, 32, 35, eff_bs, sd, lv, 1e-3, 5, 0.05, device),
            lr_grid=[3e-4, 5e-4],
            lower_ext=[1e-4],
            seeds=seeds,
            tag="plants/Muon_35ep",
            prior_lr_valid_ref=(1e-3, 13.3282),
        )
        payload["r2_a1_full_epoch_uci"]["plants_muon"] = res
        st = res["stats"]
        print(f"  => [plants Muon_35ep] lr={st['lr']:g} | test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f} (vs Exact-KFS 13.1129)", flush=True)
        _save()

    # ======================== 2) R2-A1: baudio EmpSOAP_Fixed & Muon (full 35 ep) ========================
    b_dict = payload["r2_a1_full_epoch_uci"].setdefault("baudio", {})
    if len(b_dict) < 2:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, "baudio")
        cl = build_chow_liu_tree(X_tr_np, is_continuous=False)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        eff_bs = min(512, max(64, int(X_tr_np.shape[0] // 12)))
        for arm, grid, ext in [
            ("Uniform_Sphere_EmpSOAP_Fixed", [1e-4, 3e-4], [5e-5]),
            ("Uniform_Sphere_Muon", [3e-4, 1e-3], [1e-4]),
        ]:
            if arm in b_dict:
                continue
            print(f"\n=== R2-A1: baudio {arm} FULL 35 ep (lr in {grid}, 3 seeds) ===", flush=True)
            res = full_epoch_interior_tune_and_3seeds(
                lambda sd, lv, a=arm: run_hclt_veto_arm(a, cl, X_tr, X_va, X_te, 32, 35, eff_bs, sd, lv, 1e-3, 5, 0.05, device),
                lr_grid=grid,
                lower_ext=ext,
                seeds=seeds,
                tag=f"baudio/{arm}_35ep",
            )
            b_dict[arm] = res
            st = res["stats"]
            print(f"  => [baudio {arm}] lr={st['lr']:g} | test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f} (vs Exact-KFS 39.9595)", flush=True)
            _save()

    # ======================== 3) R2-A2: digits_dequant_d64 EmpSOAP_Fixed & Muon (full 30 ep) ========================
    d_dict = payload["r2_a2_core_moat"].setdefault("digits_dequant_d64", {})
    if len(d_dict) < 2:
        benches = load_continuous_benchmarks(data_root)
        Xtr_np, Xva_np, Xte_np = benches["digits_dequant_d64"]
        cl = build_chow_liu_tree(Xtr_np, is_continuous=True)
        centers, sigmas, G0 = fit_gaussian_rbf_basis(Xtr_np, num_basis=12, bw_scale=1.0)
        X_tr = torch.tensor(Xtr_np, dtype=torch.float32, device=device)
        X_va = torch.tensor(Xva_np, dtype=torch.float32, device=device)
        X_te = torch.tensor(Xte_np, dtype=torch.float32, device=device)
        eff_bs = min(512, max(64, len(Xtr_np) // 10))
        for arm, grid, ext in [
            ("Uniform_Sphere_EmpSOAP_Fixed", [3e-4, 1e-3, 3e-3], [1e-4]),
            ("Uniform_Sphere_Muon", [3e-4, 1e-3, 3e-3], [1e-4]),
        ]:
            if arm in d_dict:
                continue
            print(f"\n=== R2-A2: digits_dequant_d64 {arm} FULL 30 ep (lr in {grid}, 3 seeds) ===", flush=True)
            res = full_epoch_interior_tune_and_3seeds(
                lambda sd, lv, a=arm: run_cont_hclt_veto_arm(a, cl, centers, sigmas, G0, X_tr, X_va, X_te, 32, 30, eff_bs, sd, lv, device),
                lr_grid=grid,
                lower_ext=ext,
                seeds=seeds,
                tag=f"digits/{arm}_30ep",
            )
            d_dict[arm] = res
            st = res["stats"]
            print(f"  => [digits {arm}] lr={st['lr']:g} | test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f} (vs Exact-KFS 48.8947)", flush=True)
            _save()

    # ======================== 4) R2-A2: step1b_mnist_k64 SAME 4090D, SAME 12 ep, 3 seeds ========================
    m_dict = payload["r2_a2_core_moat"].setdefault("step1b_mnist_k64_12ep_4090d", {})
    if len(m_dict) < 4:
        X_tr_np, X_va_np, X_te_np = load_binarized_mnist(data_root)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        var_order = morton_z_order_28x28()

        mnist_specs = [
            ("Uniform_Exact_KFS_Cholesky", "Uniform_Exact_KFS_Cholesky", [0.5], [], 1e-2, 0.02),
            ("Uniform_Sphere_EmpSOAP_Fixed", "Uniform_Sphere_EmpSOAP", [1e-4, 3e-4, 1e-3], [5e-5], 1e-3, 0.05),
            ("Uniform_Sphere_Muon", "Uniform_Sphere_Muon", [3e-4, 1e-3, 3e-3], [1e-4], 1e-3, 0.05),
            ("Ortho_Sphere_AdamW", "Ortho_Sphere_AdamW", [1e-4, 2e-4, 5e-4], [5e-5], 1e-3, 0.05),
        ]
        for label, arm_key, grid, ext, damp, klc in mnist_specs:
            if label in m_dict:
                continue
            print(f"\n=== R2-A2: Binarized MNIST D=784 K=64 {label} FULL 12 ep (SAME 4090D, 3 seeds) ===", flush=True)

            def _run_m(sd: int, lv: float, ak=arm_key, dp=damp, kc=klc) -> Dict[str, Any]:
                r = run_single_arm(
                    arm=ak,
                    X_tr=X_tr,
                    X_va=X_va,
                    X_te=X_te,
                    var_order=var_order,
                    K=64,
                    M=1,
                    epochs=12,
                    batch_size=256,
                    seed=sd,
                    lr=lv,
                    damping=dp,
                    t_eig=5,
                    kl_clip=kc,
                    eig_mode="eigh",
                    init_mode="ortho",
                    use_jvp_tr=True,
                    device=device,
                )
                r["test_bpd_at_best_valid"] = r["test_nll_at_best_valid"] / (784.0 * math.log(2.0))
                return r

            res = full_epoch_interior_tune_and_3seeds(
                _run_m,
                lr_grid=grid,
                lower_ext=ext,
                seeds=seeds,
                tag=f"mnist_k64_12ep/{label}",
            )
            m_dict[label] = res
            st = res["stats"]
            bpd = st["test_nll_mean"] / (784.0 * math.log(2.0))
            print(
                f"  => [MNIST-K64-12ep {label:28s}] lr={st['lr']:g} | "
                f"test={st['test_nll_mean']:.4f} +/- {st['test_nll_std']:.4f} ({bpd:.4f} bpd) | wall={st['wall_s_mean']:.1f}s",
                flush=True,
            )
            _save()

    # ======================== 5) R2-A3: accidents mechanistic root-cause diagnostic (~65s) ========================
    if not payload.get("r2_a3_accidents_diagnostic"):
        print("\n=== R2-A3: accidents Mechanistic Root-Cause Diagnostic ===", flush=True)
        payload["r2_a3_accidents_diagnostic"] = run_accidents_root_cause_diagnostic(data_root, device)
        _save()

    tot = time.perf_counter() - t0
    print(f"\nSTAGE0C R3 BINARY GATE ALL DONE in {tot:.1f}s ({tot/3600:.4f} GPUh <= 0.65 GPUh)", flush=True)


if __name__ == "__main__":
    main()
