#!/usr/bin/env python3
"""Stage-0a Runner for AR105-05 (Euclid-ANOVA-BN & Uniform-Marginal Shortcut).

Runs on a single RTX 4090 D (strict FP32, allow_tf32=False, G12 same-GPU parity):
  - Dataset 1: CIFAR-10-C (WideResNet-28-10, C=10)
  - Dataset 2: CIFAR-100-C (ResNeXt-29, C=100, early layers d=64 < C=100 bottleneck!)
  - Domains  : CLEAN (G27) + 5 diverse sev-5 corruptions (contrast, brightness,
               gaussian_noise, defocus_blur, fog)
  - Streams  : iid_uniform, dirichlet_0p1, partial_class_30, one_class_sorted
  - Seeds    : probe_seeds = [0, 1] (disjoint from holdout_seeds = [101, 202, 303])
  - Pre-GPU  : Hard algebraic assertions (G29 zero leakage, Q^T Q = I, 3-way cov identity,
               wide vs bottleneck behavior, G27 clean zero-shift identity)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Reuse shared repo harness (strict FP32, atomic JSON, statistical helpers)
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from experiments.common import tier1_harness  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from methods import (  # noqa: E402
    EuclidAnovaBN2d,
    compute_source_anova_stats,
    eval_bn_stream,
    eval_cached_probes_on_stream,
    eval_online_tta_stream,
    wrap_model_bn,
)
from models_cifar import (  # noqa: E402
    NormalizedModel,
    load_cifar10_wrn28_10,
    load_cifar100_resnext29,
    load_parquet_images,
)
from streams import build_all_streams  # noqa: E402

STAGE0A_CORRUPTIONS = ["contrast", "brightness", "gaussian_noise", "defocus_blur", "fog"]

BN_METHODS = [
    "bn_adapt",
    "ema_bn",
    "source_mean_batch_var",
    "spatial_in_source_bn",
    "iabn",
    "medbn",
    "unmix_tns",
    "csn",
    "tema",
    "hard_orthobn",
    "whitened_anova_bn",
    "euclid_anova_legacy_uncentered",
    "euclid_anova_bn",
    "euclid_anova_aniso",
]

ONLINE_METHODS = [
    "rotta",
    "note",
    "roid",
    "roid_frozen_bn",
    "tent",
    "tent_frozen_bn",
    "sar",
    "sar_frozen_bn",
    "euclid_anova_tent",
    "euclid_anova_sar",
]


def _make_disjoint_stratified_folds(labels: np.ndarray, num_classes: int, n_folds: int, n_per_fold: int) -> list[np.ndarray]:
    """Split test indices into strictly disjoint class-stratified folds across probe_seeds (zero G6 reuse)."""
    rng = np.random.default_rng(20261225)
    per_cls = n_per_fold // num_classes
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for c in range(num_classes):
        idx_c = np.where(labels == c)[0].copy()
        rng.shuffle(idx_c)
        assert len(idx_c) >= n_folds * per_cls, f"Not enough samples in class {c}: {len(idx_c)} < {n_folds * per_cls}"
        for f_i in range(n_folds):
            folds[f_i].extend(idx_c[f_i * per_cls : (f_i + 1) * per_cls].tolist())
    out = [np.sort(np.array(f, dtype=np.int64)) for f in folds]
    # Verify strict G6 disjointness
    union = np.concatenate(out, axis=0)
    assert len(np.unique(union)) == len(union), "G6 violation: overlapping samples across probe_seeds!"
    return out


def _tensor_hash(t: torch.Tensor) -> str:
    arr = t[:256].detach().cpu().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()[:16]


@torch.no_grad()
def extract_source_features_and_logits(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    feats_all, logits_all = [], []
    fc = model.get_classifier()
    for start in range(0, len(images), batch_size):
        xb = images[start : start + batch_size].to(device, non_blocking=True)
        fb = model.forward_features(xb)
        lb = fc(fb)
        feats_all.append(fb.cpu())
        logits_all.append(lb.cpu())
    return torch.cat(feats_all, dim=0), torch.cat(logits_all, dim=0)


def verify_model_normalization(
    model: torch.nn.Module,
    clean_x: torch.Tensor,
    clean_y: torch.Tensor,
    device: torch.device,
    dataset_name: str,
) -> tuple[torch.nn.Module, float, str]:
    """Verify exact clean test accuracy and auto-detect standard CIFAR normalization if absent from state_dict."""
    candidates: list[tuple[str, tuple[float, float, float] | None, tuple[float, float, float] | None]] = [
        ("identity_[0,1]", None, None),
        ("norm_0.5_0.5", (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        (
            "cifar10_std" if dataset_name == "cifar10" else "cifar100_std",
            (0.4914, 0.4822, 0.4465) if dataset_name == "cifar10" else (0.5071, 0.4867, 0.4408),
            (0.2471, 0.2435, 0.2616) if dataset_name == "cifar10" else (0.2675, 0.2565, 0.2761),
        ),
    ]
    if isinstance(model, NormalizedModel):
        _, logits = extract_source_features_and_logits(model.to(device), clean_x[:2000], device)
        acc = 100.0 * float((logits.argmax(dim=1) == clean_y[:2000]).float().mean().item())
        return model, acc, "checkpoint_embedded"

    best_acc = -1.0
    best_name = "identity_[0,1]"
    best_mod = model
    for cname, m_val, s_val in candidates:
        cand = NormalizedModel(model, mean=m_val, std=s_val) if m_val is not None else model
        cand.to(device).eval()
        _, logits = extract_source_features_and_logits(cand, clean_x[:2000], device)
        acc = 100.0 * float((logits.argmax(dim=1) == clean_y[:2000]).float().mean().item())
        print(f"  [norm-check {dataset_name}] {cname}: clean_2k_acc = {acc:.2f}%")
        if acc > best_acc:
            best_acc = acc
            best_name = cname
            best_mod = cand
    if best_acc < 65.0:
        raise RuntimeError(f"Model {dataset_name} clean accuracy too low ({best_acc:.2f}%): checkpoint/architecture mismatch!")
    return best_mod, best_acc, best_name


def run_algebraic_assertions(
    dataset_name: str,
    num_classes: int,
    src_train_x: torch.Tensor,
    clean_test_x: torch.Tensor,
    clean_test_y: torch.Tensor,
    base_model: torch.nn.Module,
    anova_stats: dict[str, Any],
    anova_diag: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Hard pre-experiment algebraic & zero-leakage invariants."""
    h_train = _tensor_hash(src_train_x)
    h_test = _tensor_hash(clean_test_x)
    assert h_train != h_test, "G29 violation: source train hash equals test hash!"
    assert anova_diag["max_orthonorm_err"] < 1e-4, f"Orthonormality failed: {anova_diag['max_orthonorm_err']}"
    assert anova_diag["max_decomp_err"] < 1e-4, f"3-way covariance identity failed: {anova_diag['max_decomp_err']}"

    # Verify wide vs bottleneck behavior
    if dataset_name == "cifar100":
        assert anova_diag["num_bottleneck_layers"] >= 1, "Expected >=1 bottleneck layer d_l <= C-1 on CIFAR-100 ResNeXt-29"
        for linfo in anova_diag["layers"]:
            if linfo["bottleneck_d_le_C_minus_1"]:
                assert linfo["w_m_mean"] > 0.05 and linfo["w_s_mean"] > 0.02, f"Bottleneck layer {linfo['name']} collapsed!"
    else:
        for linfo in anova_diag["layers"]:
            if linfo["dim"] > num_classes - 1:
                assert linfo["n_zero_eta"] >= linfo["dim"] - (num_classes - 1), f"Wide layer {linfo['name']} missing zero-eta kernel!"

    # Check clean s_perp ~ 1.0 on a clean IID batch
    m_euclid = wrap_model_bn(base_model, "euclid_anova_bn", anova_stats).to(device).eval()
    with torch.no_grad():
        _ = m_euclid(clean_test_x[:64].to(device))
    s_perps = [m.last_s_perp for m in m_euclid.modules() if isinstance(m, EuclidAnovaBN2d)]
    mean_s_perp = float(np.mean(s_perps))
    max_s_dev = float(np.max(np.abs(np.array(s_perps) - 1.0)))
    assert abs(mean_s_perp - 1.0) < 0.15, f"Clean s_perp drifted from 1.0: mean={mean_s_perp:.4f}, max_dev={max_s_dev:.4f}"

    return {
        "train_hash": h_train,
        "test_hash": h_test,
        "g29_disjoint_source_target": True,
        "max_orthonorm_err": anova_diag["max_orthonorm_err"],
        "max_decomp_err": anova_diag["max_decomp_err"],
        "clean_batch_mean_s_perp": round(mean_s_perp, 4),
        "clean_batch_max_s_perp_dev": round(max_s_dev, 4),
        "num_bottleneck_layers": anova_diag["num_bottleneck_layers"],
        "mean_homoscedasticity_cv": anova_diag["mean_homoscedasticity_cv"],
        "mean_spatial_var_frac": anova_diag["mean_spatial_var_frac"],
    }


def evaluate_dataset_stage0a(
    dataset_name: str,
    num_classes: int,
    base_dir: Path,
    probe_seeds: list[int],
    batch_size: int,
    n_per_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    t_ds = time.time()
    print(f"\n==================== {dataset_name.upper()} (C={num_classes}, N/seed={n_per_seed}, B={batch_size}) ====================")

    if dataset_name == "cifar10":
        w_path = base_dir / "weights" / "wrn28_10_c10.safetensors"
        base_model = load_cifar10_wrn28_10(str(w_path))
        tr_dir = base_dir / "data" / "cifar10_hf" / "plain_text"
        c_dir = base_dir / "data" / "cifar10c" / "data"
        lab_cols = ("label",)
    else:
        w_path = base_dir / "weights" / "resnext29_c100.safetensors"
        base_model = load_cifar100_resnext29(str(w_path))
        tr_dir = base_dir / "data" / "cifar100_hf" / "cifar100"
        c_dir = base_dir / "data" / "cifar100c" / "data"
        lab_cols = ("fine_label", "label")

    train_parquets = sorted(str(p) for p in tr_dir.glob("train*.parquet"))
    test_parquets = sorted(str(p) for p in tr_dir.glob("test*.parquet"))
    src_train_x, src_train_y = load_parquet_images(train_parquets, label_col_candidates=lab_cols)
    clean_x, clean_y = load_parquet_images(test_parquets, label_col_candidates=lab_cols)
    print(f"Loaded {dataset_name}: train={tuple(src_train_x.shape)}, clean_test={tuple(clean_x.shape)}")

    base_model, clean_2k_acc, norm_mode = verify_model_normalization(base_model, clean_x, clean_y, device, dataset_name)
    print(f"Verified {dataset_name} model: norm_mode={norm_mode}, clean_2k_acc={clean_2k_acc:.2f}%")

    # Step 1: Offline source ANOVA stats (G29: strictly source training split ONLY!)
    t_fit = time.time()
    anova_stats, anova_diag = compute_source_anova_stats(
        base_model.to(device), src_train_x, src_train_y, num_classes=num_classes, device=device, batch_size=256
    )
    fit_sec = time.time() - t_fit
    print(
        f"Offline ANOVA fit ({fit_sec:.1f}s): layers={anova_diag['num_bn_layers']}, "
        f"bottleneck={anova_diag['num_bottleneck_layers']}, "
        f"max_orth_err={anova_diag['max_orthonorm_err']:.2e}, "
        f"max_decomp_err={anova_diag['max_decomp_err']:.2e}, "
        f"spatial_var_frac={anova_diag['mean_spatial_var_frac']:.3f}, "
        f"homosced_CV={anova_diag['mean_homoscedasticity_cv']:.3f}"
    )

    # Step 2: Pre-GPU hard algebraic invariants
    invariants = run_algebraic_assertions(
        dataset_name, num_classes, src_train_x, clean_x, clean_y, base_model, anova_stats, anova_diag, device
    )
    print(f"Algebraic invariants PASSED: clean_s_perp={invariants['clean_batch_mean_s_perp']} (max_dev={invariants['clean_batch_max_s_perp_dev']})")
    del src_train_x, src_train_y

    # Load domains: CLEAN + 5 Stage-0a corruptions (sev=5)
    domains: dict[str, tuple[torch.Tensor, torch.Tensor]] = {"clean": (clean_x, clean_y)}
    for corr in STAGE0A_CORRUPTIONS:
        pfiles = sorted(str(p) for p in (c_dir / corr / "severity_5").glob("*.parquet"))
        cx, cy = load_parquet_images(pfiles, label_col_candidates=("label", "fine_label"))
        domains[corr] = (cx, cy)
        print(f"  Loaded {dataset_name}/{corr} sev5: {tuple(cx.shape)}")

    # Pre-build wrapped BN models (zero-grad methods)
    bn_models = {m: wrap_model_bn(base_model, m, anova_stats).to(device).eval() for m in BN_METHODS}
    fc = base_model.get_classifier()
    fc_w = fc.weight.detach().to(device)
    fc_b = fc.bias.detach().to(device)

    all_methods = ["source", "logit_center", "sinkhorn", "neo", "t3a"] + BN_METHODS + ONLINE_METHODS
    # raw_records[domain][stream][method][seed] = {acc_pct, step1_acc_pct}
    raw_records: dict[str, dict[str, dict[str, dict[str, dict[str, float]]]]] = {}
    stream_metas: dict[str, dict[str, Any]] = {}

    for dom_name, (dx, dy) in domains.items():
        t_dom = time.time()
        raw_records[dom_name] = {}
        # Cache Source penultimate features & logits once per domain
        feats_cpu, logits_cpu = extract_source_features_and_logits(base_model.to(device), dx, device, batch_size=256)
        feats_gpu = feats_cpu.to(device)
        logits_gpu = logits_cpu.to(device)
        labels_gpu = dy.to(device)
        dy_np = dy.numpy()

        for fold_i, seed in enumerate(probe_seeds):
            t_sd = time.time()
            folds = _make_disjoint_stratified_folds(dy_np, num_classes=num_classes, n_folds=len(probe_seeds), n_per_fold=n_per_seed)
            fold_idx = folds[fold_i]
            sub_y = dy_np[fold_idx]
            rel_streams, smeta = build_all_streams(sub_y, num_classes=num_classes, seed=seed)
            streams = {k: fold_idx[v] for k, v in rel_streams.items()}
            if dom_name == "clean":
                stream_metas[f"seed_{seed}"] = smeta
            for sname, sidx in streams.items():
                raw_records[dom_name].setdefault(sname, {})
                # 1. Cached probes (Source, LogitCenter, Sinkhorn, NEO, T3A)
                probe_res = eval_cached_probes_on_stream(
                    feats_gpu, logits_gpu, labels_gpu, fc_w, fc_b, sidx, batch_size=batch_size, num_classes=num_classes
                )
                for mk, mv in probe_res.items():
                    raw_records[dom_name][sname].setdefault(mk, {})[str(seed)] = mv

                # 2. Zero-grad BN methods (Euclid-ANOVA-BN + all BN steelmen & ablations)
                for mk in BN_METHODS:
                    mv = eval_bn_stream(bn_models[mk], dx, dy, sidx, batch_size=batch_size, device=device)
                    raw_records[dom_name][sname].setdefault(mk, {})[str(seed)] = mv

                # 3. Online gradient / memory-bank TTA & decoupling controls
                for mk in ONLINE_METHODS:
                    mv = eval_online_tta_stream(
                        base_model,
                        mk,
                        anova_stats,
                        dx,
                        dy,
                        sidx,
                        batch_size=batch_size,
                        num_classes=num_classes,
                        device=device,
                    )
                    raw_records[dom_name][sname].setdefault(mk, {})[str(seed)] = mv
            print(f"    [{dataset_name}] domain={dom_name} seed={seed} done in {time.time() - t_sd:.1f}s")

        del feats_gpu, logits_gpu, labels_gpu
        torch.cuda.empty_cache()
        print(f"  [{dataset_name}] Finished domain={dom_name} in {time.time() - t_dom:.1f}s")

    # Aggregate summary tables (mean across probe_seeds, and mean across 5 corruptions)
    stream_names = ["iid_uniform", "dirichlet_0p1", "partial_class_30", "one_class_sorted"]
    summary: dict[str, dict[str, Any]] = {}
    for mk in all_methods:
        clean_by_s = {}
        corr_by_s = {}
        step1_by_s = {}
        for sname in stream_names:
            c_vals = [raw_records["clean"][sname][mk][str(sd)]["acc_pct"] for sd in probe_seeds]
            clean_by_s[sname] = round(float(np.mean(c_vals)), 3)
            r_vals = [
                raw_records[corr][sname][mk][str(sd)]["acc_pct"]
                for corr in STAGE0A_CORRUPTIONS
                for sd in probe_seeds
            ]
            s1_vals = [
                raw_records[corr][sname][mk][str(sd)]["step1_acc_pct"]
                for corr in STAGE0A_CORRUPTIONS
                for sd in probe_seeds
            ]
            corr_by_s[sname] = round(float(np.mean(r_vals)), 3)
            step1_by_s[sname] = round(float(np.mean(s1_vals)), 3)
        worst_stream = min(corr_by_s.values())
        mean_4stream = round(float(np.mean(list(corr_by_s.values()))), 3)
        mean_non_iid = round(float(np.mean([corr_by_s[s] for s in stream_names[1:]])), 3)
        summary[mk] = {
            "clean_acc_pct": clean_by_s,
            "corrupted_mean_acc_pct": corr_by_s,
            "corrupted_step1_acc_pct": step1_by_s,
            "worst_stream_acc_pct": round(float(worst_stream), 3),
            "mean_4stream_acc_pct": mean_4stream,
            "mean_non_iid_acc_pct": mean_non_iid,
        }

    # Shortcut Fraction diagnostics
    src_iid = summary["source"]["corrupted_mean_acc_pct"]["iid_uniform"]
    bn_iid = summary["bn_adapt"]["corrupted_mean_acc_pct"]["iid_uniform"]
    bn_gain = max(bn_iid - src_iid, 1e-6)
    shortcut_diag = {}
    for p_name in ("logit_center", "sinkhorn", "neo"):
        p_iid = summary[p_name]["corrupted_mean_acc_pct"]["iid_uniform"]
        p_part = summary[p_name]["corrupted_mean_acc_pct"]["partial_class_30"]
        p_1cls = summary[p_name]["corrupted_mean_acc_pct"]["one_class_sorted"]
        shortcut_diag[p_name] = {
            "iid_gain_pp": round(p_iid - src_iid, 3),
            "bn_iid_gain_pp": round(bn_gain, 3),
            "shortcut_fraction_pct": round(100.0 * (p_iid - src_iid) / bn_gain, 2),
            "collapse_iid_to_partial_pp": round(p_iid - p_part, 3),
            "collapse_iid_to_1cls_pp": round(p_iid - p_1cls, 3),
        }

    # Print concise table
    print(f"\n--- {dataset_name.upper()} CORRUPTED 5-CORR MEAN (CLEAN IID/1CLS | CORR IID / DIR0.1 / PART30 / 1CLS | WORST | STEP1-PART30) ---")
    for mk in all_methods:
        s = summary[mk]
        cc = s["corrupted_mean_acc_pct"]
        cl = s["clean_acc_pct"]
        s1 = s["corrupted_step1_acc_pct"]
        print(
            f"  {mk:30s} | CLN {cl['iid_uniform']:5.1f}/{cl['one_class_sorted']:5.1f} | "
            f"IID {cc['iid_uniform']:5.1f} DIR {cc['dirichlet_0p1']:5.1f} PART {cc['partial_class_30']:5.1f} 1CLS {cc['one_class_sorted']:5.1f} | "
            f"WRST {s['worst_stream_acc_pct']:5.1f} | S1P {s1['partial_class_30']:5.1f}"
        )

    return {
        "dataset": dataset_name,
        "num_classes": num_classes,
        "norm_mode": norm_mode,
        "batch_size": batch_size,
        "n_per_seed": n_per_seed,
        "disjoint_folds_verified": True,
        "probe_seeds": probe_seeds,
        "corruptions": STAGE0A_CORRUPTIONS,
        "offline_fit_seconds": round(fit_sec, 2),
        "elapsed_seconds": round(time.time() - t_ds, 2),
        "invariants": invariants,
        "anova_diagnostics": anova_diag,
        "stream_metas": stream_metas,
        "shortcut_diagnostics": shortcut_diag,
        "summary_by_method": summary,
        "raw_records": raw_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="AR105-05 Stage-0a CIFAR-10-C & CIFAR-100-C Marginal-Controlled Audit")
    parser.add_argument("--base-dir", type=str, default=os.path.expanduser("~/qll/ar-exp/AR105-05"))
    parser.add_argument("--out", type=str, default=os.path.expanduser("~/qll/ar-exp/AR105-05/results/stage0a_results.json"))
    parser.add_argument("--batch-size-c10", type=int, default=100)
    parser.add_argument("--batch-size-c100", type=int, default=50)
    parser.add_argument("--n-per-seed-c10", type=int, default=2000)
    parser.add_argument("--n-per-seed-c100", type=int, default=5000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--datasets", type=str, nargs="+", default=["cifar10", "cifar100"])
    args = parser.parse_args()

    t0 = time.time()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=42, deterministic=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"AR105-05 Stage-0a starting on {device} ({fp32_info.get('gpu_name')}), strict FP32={fp32_info}")

    base_dir = Path(args.base_dir)
    results_by_ds: dict[str, Any] = {}
    for ds in args.datasets:
        nc = 10 if ds == "cifar10" else 100
        bs = args.batch_size_c10 if ds == "cifar10" else args.batch_size_c100
        nps = args.n_per_seed_c10 if ds == "cifar10" else args.n_per_seed_c100
        results_by_ds[ds] = evaluate_dataset_stage0a(
            ds, nc, base_dir=base_dir, probe_seeds=args.seeds, batch_size=bs, n_per_seed=nps, device=device
        )
        # Write per-dataset checkpoint immediately
        ck_path = Path(args.out).with_name(f"stage0a_{ds}.json")
        ck_path.parent.mkdir(parents=True, exist_ok=True)
        ck_tmp = ck_path.with_suffix(".json.tmp")
        ck_tmp.write_text(json.dumps(results_by_ds[ds], indent=2), encoding="utf-8")
        os.replace(ck_tmp, ck_path)

    total_sec = time.time() - t0
    payload = {
        "idea_id": "AR105-05",
        "stage": "stage0a",
        "protocol_version": "v1_with_strategy_review_patches",
        "hardware": fp32_info,
        "total_wall_seconds": round(total_sec, 2),
        "total_gpu_hours": round(total_sec / 3600.0, 4),
        "datasets": results_by_ds,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    print(f"\nALL DONE! Saved Stage-0a results to {out_path} (total={total_sec:.1f}s = {total_sec/3600.0:.4f} GPUh)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
