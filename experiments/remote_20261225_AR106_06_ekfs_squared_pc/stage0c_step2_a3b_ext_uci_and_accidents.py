"""Stage-0c Step 2 (A3b): 4 Additional Medium/Deep True-HCLT UCI Datasets
(pumsb_star D=163, tretail D=135, kosarek D=190, msweb D=294) + Mechanistic
Root-Cause Diagnostic for `accidents` (AR106-06).

Runs ONLY after Step 1 passes the hard truth-test gate.
Uses identical strict FP32 (allow_tf32=False), exact same physical GPU per dataset,
interior-point 8-ep LR screening + full 35-ep 3-seed [101, 102, 103] evaluation,
strict parameter-matched PyJuice_Cat2 (n_params(PyJuice) >= n_params(Exact-KFS)),
fixed Uniform_Sphere_EmpSOAP (Vyas et al. Alg. 1), Uniform_Sphere_Muon, and
interior-point Uniform_Sphere_AdamW.
Saves strictly to NEW JSON: results/stage0c_step2_a3b_ext_uci.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from ekfs_pc_core import ExactKFSCholeskyOptimizer, set_strict_fp32
from hclt_squared_pc import HCLTSquaredPC, build_chow_liu_tree
from stage0a_benchmark import load_ucla_uci_dataset
from stage0b_hclt_benchmark import evaluate_hclt_nll, inspect_hclt_cond, run_hclt_arm
from stage0c_step1_a2_a3a_baselines import run_hclt_veto_arm, run_pyjuice_param_matched
from stage0c_step1_fast_finish import fast_interior_lr_then_3seeds


def ensure_ucla_dataset(data_root: Path, name: str) -> bool:
    """Download official UCLA-StarAI train/valid/test splits if not already present."""
    ds_dir = data_root / "datasets" / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"https://raw.githubusercontent.com/UCLA-StarAI/Density-Estimation-Datasets/master/datasets/{name}"
    for sp in ("train", "valid", "test"):
        fp = ds_dir / f"{name}.{sp}.data"
        if fp.exists() and fp.stat().st_size > 100:
            continue
        url = f"{base_url}/{name}.{sp}.data"
        try:
            urllib.request.urlretrieve(url, fp)
        except Exception as e:
            print(f"  [WARN] Failed downloading {url}: {e}", flush=True)
            return False
    return True


def run_accidents_root_cause_diagnostic(
    data_root: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Mechanistic root-cause diagnostic for why Exact-KFS trailed Uniform_AdamW (+0.35 nats) on accidents.
    Measures train vs valid overfitting gap, Gram conditioning, and sensitivity to damping/kl_clip/t_chol.
    """
    X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, "accidents")
    cl = build_chow_liu_tree(X_tr_np, is_continuous=False)
    X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
    X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
    print(f"\n================ A3b-Diag: accidents Root-Cause Mechanistic Study (D={X_tr.shape[1]}, H={cl['max_depth']}) ================", flush=True)

    configs = [
        ("KFS_default_d1e-3_kl0.05_t5", "Uniform_Exact_KFS_Cholesky", 0.5, 1e-3, 0.05, 5),
        ("KFS_d1e-2_kl0.05_t5", "Uniform_Exact_KFS_Cholesky", 0.5, 1e-2, 0.05, 5),
        ("KFS_d3e-2_kl0.02_t5", "Uniform_Exact_KFS_Cholesky", 0.5, 3e-2, 0.02, 5),
        ("KFS_d1e-2_kl0.02_t1", "Uniform_Exact_KFS_Cholesky", 0.5, 1e-2, 0.02, 1),
        ("AdamW_lr5e-4_ref", "Uniform_Sphere_AdamW", 5e-4, 1e-3, 0.05, 5),
        ("AdamW_lr2e-4_ref", "Uniform_Sphere_AdamW", 2e-4, 1e-3, 0.05, 5),
    ]
    diag_runs: Dict[str, Any] = {}
    for label, arm, lr, damp, klc, tc in configs:
        r = run_hclt_arm(
            arm=arm, cl_tree=cl, X_tr=X_tr, X_va=X_va, X_te=X_te,
            K=32, M=1, epochs=35, batch_size=512, seed=101, lr=lr,
            damping=damp, t_eig=tc, kl_clip=klc, device=device,
        )
        # Extract train NLL at best valid epoch and at final epoch to diagnose optimization vs overfitting
        best_ep = int(r["best_epoch"])
        c_best = r["curve"][min(best_ep, len(r["curve"]) - 1)]
        c_end = r["curve"][-1]
        diag_runs[label] = {
            "arm": arm,
            "lr": lr,
            "damping": damp,
            "kl_clip": klc,
            "t_chol": tc,
            "best_epoch": best_ep,
            "train_nll_at_best_valid": float(c_best["train_nll"]),
            "best_valid_nll": float(r["best_valid_nll"]),
            "test_nll_at_best_valid": float(r["test_nll_at_best_valid"]),
            "final_train_nll": float(c_end["train_nll"]),
            "final_valid_nll": float(c_end["valid_nll"]),
            "final_test_nll": float(c_end["test_nll"]),
            "generalization_gap_end": float(c_end["valid_nll"] - c_end["train_nll"]),
            "wall_s": float(r["total_train_wall_s"]),
            "lm_rejects": int(r["lm_rejects"]),
            "cond_init": r["cond_init"],
            "cond_end": r["cond_end"],
        }
        print(
            f"  [Diag {label:28s}] best_ep={best_ep:2d} | tr@best={c_best['train_nll']:.4f} val={r['best_valid_nll']:.4f} "
            f"test={r['test_nll_at_best_valid']:.4f} | end tr={c_end['train_nll']:.4f} val={c_end['valid_nll']:.4f} "
            f"(gap={c_end['valid_nll']-c_end['train_nll']:+.4f}) | kA_end={r['cond_end'].get('median_kappa_A', 0):.2e}",
            flush=True,
        )
    return {
        "D": int(X_tr.shape[1]),
        "tree_height": int(cl["max_depth"]),  # type: ignore
        "n_train": int(X_tr.shape[0]),
        "runs": diag_runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--pydeps-dir", type=str, default="")
    parser.add_argument("--datasets", type=str, default="pumsb_star,tretail,kosarek,msweb")
    parser.add_argument("--seeds", type=str, default="101,102,103")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    data_root = Path(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    t0 = time.perf_counter()

    payload: Dict[str, Any] = {
        "meta": {
            "script": "stage0c_step2_a3b_ext_uci_and_accidents.py",
            "device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "K": 32,
            "epochs": args.epochs,
            "seeds": seeds,
            "datasets_requested": datasets,
        },
        "accidents_diagnostic": {},
        "extended_uci": {},
    }

    def _save() -> None:
        payload["meta"]["total_wall_s"] = time.perf_counter() - t0
        out_path.write_text(json.dumps(payload, indent=2))

    # 1. Mechanistic accidents root-cause diagnostic (~90s)
    payload["accidents_diagnostic"] = run_accidents_root_cause_diagnostic(data_root, device)
    _save()

    # 2. Extended medium/deep True-HCLT UCI datasets
    for ds in datasets:
        if not ensure_ucla_dataset(data_root, ds):
            print(f"  [SKIP] Could not obtain {ds}", flush=True)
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

        print(
            f"\n================ A3b Extended UCI: {ds} (D={X_tr.shape[1]}, H={cl['max_depth']}, "
            f"N={X_tr.shape[0]}, ours_params={target_np}, B={eff_bs}) ================",
            flush=True,
        )
        ds_out: Dict[str, Any] = {
            "D": int(X_tr.shape[1]),
            "tree_height": int(cl["max_depth"]),  # type: ignore
            "n_train": int(X_tr.shape[0]),
            "n_valid": int(X_va.shape[0]),
            "n_test": int(X_te.shape[0]),
            "ours_n_params": target_np,
            "selected_lrs": {},
            "lr_sweeps": {},
            "runs": {},
        }

        # Strict parameter-matched PyJuice_Cat2 (force K so n_params(PyJuice) >= target_np!)
        pj = run_pyjuice_param_matched(
            args.pydeps_dir, X_tr_np, X_va_np, X_te_np,
            target_n_params=int(target_np * 1.08),
            K_base=32, epochs=args.epochs, batch_size=eff_bs, seeds=seeds, device=device,
        )
        ds_out["pyjuice_K_matched"] = pj["K_matched"]
        ds_out["runs"]["PyJuice_Cat2_K32"] = pj["PyJuice_Cat2_K32"]
        ds_out["runs"]["PyJuice_Cat2_ParamMatched"] = pj["PyJuice_Cat2_ParamMatched"]
        for pjk in ["PyJuice_Cat2_K32", "PyJuice_Cat2_ParamMatched"]:
            rs = pj[pjk]
            print(f"  [{ds} {pjk:28s}] K={rs[0]['K']:2d} n_params={rs[0]['n_params']:7d} | test={np.mean([r['test_nll_at_best_valid'] for r in rs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in rs]):.4f} | pure_wall={np.mean([r['pure_train_wall_s'] for r in rs]):.2f}s", flush=True)

        # Core squared-PC arms: Interior AdamW, Fixed EmpSOAP, Muon, Exact-KFS-Cholesky
        arm_specs = [
            ("Uniform_Sphere_AdamW", [1e-4, 2e-4, 5e-4, 1e-3], [5e-5]),
            ("Uniform_Sphere_EmpSOAP_Fixed", [1e-4, 3e-4, 1e-3], [5e-5]),
            ("Uniform_Sphere_Muon", [3e-4, 1e-3, 3e-3], [1e-4]),
            ("Uniform_Exact_KFS_Cholesky", [0.25, 0.5], []),
        ]
        for arm, grid, lower in arm_specs:
            if arm == "Uniform_Sphere_AdamW":
                runner = lambda sd, lv, ep: run_hclt_arm(arm, cl, X_tr, X_va, X_te, 32, 1, ep, eff_bs, sd, lv, 1e-3, 5, 0.05, device)
            else:
                runner = lambda sd, lv, ep, a=arm: run_hclt_veto_arm(a, cl, X_tr, X_va, X_te, 32, ep, eff_bs, sd, lv, 1e-3, 5, 0.05, device)
            blr, runs, sw = fast_interior_lr_then_3seeds(runner, grid, lower, 8, args.epochs, seeds, f"{ds}/{arm}")
            ds_out["selected_lrs"][arm], ds_out["lr_sweeps"][arm], ds_out["runs"][arm] = blr, sw, runs
            print(
                f"  [{ds} {arm:28s}] lr={blr:<7g} n_params={runs[0]['n_params']:7d} | "
                f"test={np.mean([r['test_nll_at_best_valid'] for r in runs]):.4f} +/- {np.std([r['test_nll_at_best_valid'] for r in runs]):.4f} | "
                f"wall={np.mean([r['total_train_wall_s'] for r in runs]):.1f}s",
                flush=True,
            )
            payload["extended_uci"][ds] = ds_out
            _save()

    print(f"\nSaved {out_path} in {payload['meta']['total_wall_s']:.1f}s ({payload['meta']['total_wall_s']/3600:.3f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
