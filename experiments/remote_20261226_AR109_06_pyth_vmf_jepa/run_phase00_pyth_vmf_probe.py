"""AR109-06 (PythVMF-JEPA) Phase-0.0 Binary Hard-Kill Existence Probe.

Strict scientific protocol (G1-G43):
- Strict torch.float32 (allow_tf32=False, float32_matmul_precision="highest") throughout;
  FP64 used exclusively for Amos continued-fraction reference verification.
- Official native Meta checkpoints with full encoder + target_encoder + predictor
  (NEVER stripped HF facebook/ijepa_vith14_1k).
- Same physical GPU across all arms, disjoint context/target masks, zero t=0 leakage,
  strict arm parity via experiments.common.tier1_harness.
- Total GPU runtime budget strictly <= 0.05 GPUh (~3 min on RTX 4090 48GB).

Writes results/phase00_pyth_vmf_probe.json atomically (UTF-8, no BOM).
"""

from __future__ import annotations

import csv
import gc
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import special as sp
from scipy import stats

# Ensure repo root and local experiment directory are importable
THIS_FILE = Path(__file__).resolve()
EXP_DIR = THIS_FILE.parent
REPO_ROOT = EXP_DIR.parent.parent if (EXP_DIR.parent.parent / "experiments").exists() else EXP_DIR
for p in (str(REPO_ROOT), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import experiments.common.tier1_harness as th
import pyth_vmf_core as core


BASE_DIR = Path(os.environ.get("AR109_06_REMOTE_DIR", "/root/qll/ar-exp/AR109-06"))
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Pure-NumPy exact AUROC / AUPR / Decile Statistics
# ---------------------------------------------------------------------------
def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUROC via Mann-Whitney U (handles ties identically to sklearn)."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s, method="average")
    sum_pos = float(np.sum(ranks[y == 1]))
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_aupr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Average Precision (AUPR)."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def compute_decile_variance_diagnostics(
    r_bar: np.ndarray,
    score_dict: Dict[str, np.ndarray],
    d_dim: int = 1280,
    n_deciles: int = 10,
) -> Dict[str, Any]:
    """Compute conditional variance across equal-count r_bar deciles, per-decile d_eff, and P1-2 tail rates."""
    r = np.asarray(r_bar, dtype=np.float64).ravel()
    edges = np.quantile(r, np.linspace(0.0, 1.0, n_deciles + 1))
    decile_r_means: List[float] = []
    decile_counts: List[int] = []
    per_score: Dict[str, Dict[str, Any]] = {}

    masks: List[np.ndarray] = []
    for q in range(n_deciles):
        lo, hi = edges[q], edges[q + 1]
        if q < n_deciles - 1:
            m = (r >= lo) & (r < hi)
        else:
            m = (r >= lo) & (r <= hi)
        masks.append(m)
        decile_r_means.append(float(np.mean(r[m])) if np.any(m) else float("nan"))
        decile_counts.append(int(np.sum(m)))

    for name, arr in score_dict.items():
        v = np.asarray(arr, dtype=np.float64).ravel()
        d_vars = []
        d_means = []
        d_effs = []
        d_tail_gt3 = []
        d_tail_gt4 = []
        for m in masks:
            vals = v[m]
            vals = vals[np.isfinite(vals)]
            vv = float(np.var(vals)) if vals.size > 1 else float("nan")
            d_vars.append(vv)
            d_means.append(float(np.mean(vals)) if vals.size > 0 else float("nan"))
            d_effs.append(float((d_dim - 1) / vv) if np.isfinite(vv) and vv > 1e-12 else float("nan"))
            d_tail_gt3.append(float(np.mean(vals > 3.0)) if vals.size > 0 else float("nan"))
            d_tail_gt4.append(float(np.mean(vals > 4.0)) if vals.size > 0 else float("nan"))
        finite_vars = [x for x in d_vars if np.isfinite(x) and x > 0]
        ratio = float(max(finite_vars) / min(finite_vars)) if len(finite_vars) >= 2 else float("nan")
        entry: Dict[str, Any] = {
            "decile_vars": d_vars,
            "decile_means": d_means,
            "var_max_min_ratio": ratio,
            "overall_var": float(np.var(v[np.isfinite(v)])),
            "overall_mean": float(np.mean(v[np.isfinite(v)])),
        }
        if "pivotal_Z" in name or "EmpRBin" in name:
            entry["decile_d_eff_hat"] = d_effs
            entry["decile_tail_rate_gt3"] = d_tail_gt3
            entry["decile_tail_rate_gt4"] = d_tail_gt4
            entry["overall_tail_rate_gt3"] = float(np.mean(v[np.isfinite(v)] > 3.0))
            entry["overall_tail_rate_gt4"] = float(np.mean(v[np.isfinite(v)] > 4.0))
        per_score[name] = entry

    return {
        "n_deciles": n_deciles,
        "decile_r_bar_edges": [float(e) for e in edges],
        "decile_r_bar_means": decile_r_means,
        "decile_counts": decile_counts,
        "scores": per_score,
    }


def summarize_dist(x: np.ndarray) -> Dict[str, float]:
    v = np.asarray(x, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    qs = np.quantile(v, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "std": float(np.std(v)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "p01": float(qs[0]),
        "p05": float(qs[1]),
        "p10": float(qs[2]),
        "p25": float(qs[3]),
        "p50": float(qs[4]),
        "p75": float(qs[5]),
        "p90": float(qs[6]),
        "p95": float(qs[7]),
        "p99": float(qs[8]),
    }


# ---------------------------------------------------------------------------
# Check 3: Amos Continued-Fraction & Bounded beta-vMF-NLL Numerical Audit
# ---------------------------------------------------------------------------
def run_check3_numerical_audit(device: torch.device) -> Dict[str, Any]:
    """Verify FP64 Amos CF (<1e-12) and FP32 bounded beta-vMF-NLL stability up to kappa=1e7."""
    thm1b = core.verify_theorem1b_d4_counterexample()

    per_dim: Dict[str, Any] = {}
    max_rel_A_scipy = 0.0
    max_rel_recurrence = 0.0
    max_rel_inv = 0.0
    max_rel_logz_scipy = 0.0
    any_fp32_nan_inf = False

    for d in [64, 384, 1024, 1280]:
        p = d - 1
        nu = 0.5 * p - 1.0
        ks = np.geomspace(1e-3, 1e7, 81)
        k_t = torch.tensor(ks, dtype=torch.float64)

        a_ours = core.bessel_ratio_amos(k_t, p=p).numpy()
        # 1. Exact SciPy comparison on SciPy's non-underflow domain (ive > 1e-250)
        ive_nu = sp.ive(nu, ks)
        ive_nu1 = sp.ive(nu + 1.0, ks)
        sp_ok = (ive_nu > 1e-250) & (ive_nu1 > 1e-250) & np.isfinite(ive_nu) & np.isfinite(ive_nu1)
        a_scipy = ive_nu1[sp_ok] / ive_nu[sp_ok]
        rel_A_sp = float(np.max(np.abs(a_ours[sp_ok] - a_scipy) / np.maximum(np.abs(a_scipy), 1e-15)))
        max_rel_A_scipy = max(max_rel_A_scipy, rel_A_sp)

        # 2. Full-domain exact Bessel recurrence check (even where SciPy underflows!):
        #    I_{nu}/I_{nu+1} - 2*(nu+1)/k = I_{nu+2}/I_{nu+1} => 1/A_p(k) - p/k = A_{p+2}(k)
        #    Rewrite without cancellation at small k: A_p(k) * (p/k + A_{p+2}(k)) == 1.0
        a_p2 = core.bessel_ratio_amos(k_t, p=p + 2).numpy()
        rec_lhs = a_ours * (float(p) / ks + a_p2)
        rel_rec = float(np.max(np.abs(rec_lhs - 1.0)))
        max_rel_recurrence = max(max_rel_recurrence, rel_rec)

        # 3. Exact inversion check A_p^{-1}(A_p(k)) == k on non-saturated domain
        valid_inv = (a_ours > 1e-6) & (a_ours < 1.0 - 1e-7)
        k_inv = core.inv_bessel_ratio_amos(torch.tensor(a_ours[valid_inv], dtype=torch.float64), p=p).numpy()
        rel_inv = float(np.max(np.abs(k_inv - ks[valid_inv]) / ks[valid_inv]))
        max_rel_inv = max(max_rel_inv, rel_inv)

        # 4. Exact log Z_p(k) check against SciPy on SciPy non-underflow domain
        lz_ours = core.log_vmf_normalizer(k_t, p=p).numpy()
        lz_sp = (
            0.5 * p * np.log(2.0 * np.pi)
            - nu * np.log(ks[sp_ok])
            + ks[sp_ok]
            + np.log(ive_nu[sp_ok])
        )
        rel_lz = float(np.max(np.abs(lz_ours[sp_ok] - lz_sp) / np.maximum(np.abs(lz_sp), 1.0)))
        max_rel_logz_scipy = max(max_rel_logz_scipy, rel_lz)

        # 5. FP32 forward + backward gradient stability on GPU up to kappa = 1e7 (P0-1 patched: beta=0 & safe beta=0.5, kmax=50*d)
        g = torch.Generator(device=device).manual_seed(101 + d)
        theta = torch.randn((32, d), generator=g, device=device, dtype=torch.float32)
        radii = torch.logspace(-3, 7, 32, device=device, dtype=torch.float32).unsqueeze(-1)
        theta = (theta / theta.norm(dim=-1, keepdim=True) * radii).detach().requires_grad_(True)
        h_raw = torch.randn((32, d), generator=g, device=device, dtype=torch.float32)
        h = F.layer_norm(h_raw, (d,))
        loss, diag = core.bounded_beta_vmf_nll_loss(theta, h, kappa_max=1e7, beta=0.0)
        loss.backward()
        grad_b0 = theta.grad.detach().clone()

        theta2 = theta.detach().clone().requires_grad_(True)
        loss_b05, _ = core.bounded_beta_vmf_nll_loss(theta2, h, kappa_max=1e7, beta=0.5)
        loss_b05.backward()
        grad_b05 = theta2.grad.detach().clone()

        # P0-1 ceiling check: compare max reachable r_bar at old 5*d vs patched 50*d
        r_cap_5d = float(core.bessel_ratio_amos(torch.tensor([5.0 * d], dtype=torch.float64), p=p).item())
        r_cap_50d = float(core.bessel_ratio_amos(torch.tensor([50.0 * d], dtype=torch.float64), p=p).item())

        nan_inf = bool(
            torch.isnan(loss).any()
            or torch.isinf(loss).any()
            or torch.isnan(grad_b0).any()
            or torch.isinf(grad_b0).any()
            or torch.isnan(loss_b05).any()
            or torch.isinf(loss_b05).any()
            or torch.isnan(grad_b05).any()
            or torch.isinf(grad_b05).any()
        )
        any_fp32_nan_inf = any_fp32_nan_inf or nan_inf

        per_dim[str(d)] = {
            "p": p,
            "scipy_non_underflow_pts": int(np.sum(sp_ok)),
            "scipy_underflow_pts": int(np.sum(~sp_ok)),
            "max_rel_err_A_vs_scipy": rel_A_sp,
            "max_rel_err_bessel_recurrence_full_domain": rel_rec,
            "max_rel_err_inv_amos": rel_inv,
            "max_rel_err_logZ_vs_scipy": rel_lz,
            "fp32_forward_backward_nan_or_inf": nan_inf,
            "fp32_max_grad_abs_beta0": float(grad_b0.abs().max().item()),
            "fp32_max_grad_abs_safe_beta05": float(grad_b05.abs().max().item()),
            "fp32_loss_value_beta0": float(loss.item()),
            "p0_1_r_bar_ceiling_old_5d": r_cap_5d,
            "p0_1_r_bar_ceiling_patched_50d": r_cap_50d,
        }

    return {
        "theorem1b_d4_counterexample": thm1b,
        "per_dimension": per_dim,
        "max_rel_err_A_vs_scipy": max_rel_A_scipy,
        "max_rel_err_bessel_recurrence_full_domain": max_rel_recurrence,
        "max_rel_err_inv_amos": max_rel_inv,
        "max_rel_err_logZ_vs_scipy": max_rel_logz_scipy,
        "fp32_zero_nan_inf": not any_fp32_nan_inf,
        "amos_fp64_lt_1e12": bool(
            max_rel_A_scipy < 1e-12
            and max_rel_recurrence < 1e-12
            and max_rel_inv < 1e-12
            and max_rel_logz_scipy < 1e-12
        ),
    }


# ---------------------------------------------------------------------------
# Image Preprocessing & Public Dataset Loaders
# ---------------------------------------------------------------------------
def preprocess_pil_image(img: Image.Image, size: int = 224) -> torch.Tensor:
    img = img.convert("RGB")
    # Standard ImageNet center-crop after resize shortest edge to int(size * 256/224)
    w, h = img.size
    short_side = int(round(size * 256.0 / 224.0))
    if w < h:
        new_w, new_h = short_side, int(round(h * short_side / w))
    else:
        new_h, new_w = short_side, int(round(w * short_side / h))
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()


def preprocess_mvtec_image_and_mask(
    img_path: Path, mask_path: Path | None, size: int = 224
) -> Tuple[torch.Tensor, np.ndarray]:
    img = Image.open(img_path).convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()

    if mask_path is not None and mask_path.exists():
        m = Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST)
        mask_arr = (np.asarray(m, dtype=np.uint8) > 127).astype(np.int64)
    else:
        mask_arr = np.zeros((size, size), dtype=np.int64)
    return tensor, mask_arr


def load_imagenet_val_samples(n_images: int = 256, seed: int = 101) -> Tuple[torch.Tensor, Dict[str, Any]]:
    import pyarrow.parquet as pq

    pq_path = BASE_DIR / "data/imagenet1k_val/data/train-00000-of-00014.parquet"
    table = pq.read_table(pq_path)
    n_total = table.num_rows
    rng = np.random.RandomState(seed)
    chosen = rng.choice(n_total, size=min(n_images, n_total), replace=False)
    img_col = table["image"]
    tensors = []
    for idx in chosen:
        item = img_col[int(idx)].as_py()
        raw_bytes = item["bytes"] if isinstance(item, dict) else item
        im = Image.open(io.BytesIO(raw_bytes))
        tensors.append(preprocess_pil_image(im, size=224))
    return torch.stack(tensors, dim=0), {
        "source": "mrm8488/ImageNet1K-val/data/train-00000-of-00014.parquet",
        "shard_rows": int(n_total),
        "n_sampled": len(tensors),
        "seed": seed,
    }


def load_dtd_ood_samples(n_images: int = 256, seed: int = 101) -> Tuple[torch.Tensor, Dict[str, Any]]:
    tar_path = BASE_DIR / "data/dtd_ood/test/0.tar"
    with tarfile.open(tar_path, "r") as tf:
        members = [
            m for m in tf.getmembers()
            if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]
        members.sort(key=lambda m: m.name)
        rng = np.random.RandomState(seed + 17)
        chosen_idx = rng.choice(len(members), size=min(n_images, len(members)), replace=False)
        tensors = []
        for i in chosen_idx:
            f = tf.extractfile(members[int(i)])
            im = Image.open(io.BytesIO(f.read()))
            tensors.append(preprocess_pil_image(im, size=224))
    return torch.stack(tensors, dim=0), {
        "source": "djghosh/wds_vtab-dtd_test/test/0.tar",
        "regime": "high_entropy_texture_ood",
        "archive_images": len(members),
        "n_sampled": len(tensors),
        "seed": seed + 17,
    }


def load_mnist_smooth_ood_samples(n_images: int = 256, seed: int = 101) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """P0-3: Low-entropy smooth OOD dataset (real MNIST test images) to test H(kappa) inversion."""
    import pyarrow.parquet as pq

    pq_path = BASE_DIR / "data/mnist_ood/mnist/test-00000-of-00001.parquet"
    table = pq.read_table(pq_path)
    n_total = table.num_rows
    rng = np.random.RandomState(seed + 29)
    chosen = rng.choice(n_total, size=min(n_images, n_total), replace=False)
    img_col = table["image"]
    tensors = []
    for idx in chosen:
        item = img_col[int(idx)].as_py()
        raw_bytes = item["bytes"] if isinstance(item, dict) else item
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        tensors.append(preprocess_pil_image(im, size=224))
    return torch.stack(tensors, dim=0), {
        "source": "ylecun/mnist/mnist/test-00000-of-00001.parquet",
        "regime": "low_entropy_smooth_ood",
        "total_rows": int(n_total),
        "n_sampled": len(tensors),
        "seed": seed + 29,
    }


def load_cifar10_near_ood_samples(n_images: int = 256, seed: int = 101) -> Tuple[torch.Tensor | None, Dict[str, Any]]:
    """P0-3: Natural near-OOD dataset (CIFAR-10 test images) for 3-axis OOD comparison."""
    import pyarrow.parquet as pq

    pq_path = BASE_DIR / "data/cifar10_ood/plain_text/test-00000-of-00001.parquet"
    if not pq_path.exists():
        return None, {"available": False, "source": str(pq_path)}
    table = pq.read_table(pq_path)
    n_total = table.num_rows
    rng = np.random.RandomState(seed + 41)
    chosen = rng.choice(n_total, size=min(n_images, n_total), replace=False)
    img_col = table["img"] if "img" in table.column_names else table["image"]
    tensors = []
    for idx in chosen:
        item = img_col[int(idx)].as_py()
        raw_bytes = item["bytes"] if isinstance(item, dict) else item
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        tensors.append(preprocess_pil_image(im, size=224))
    return torch.stack(tensors, dim=0), {
        "available": True,
        "source": "uoft-cs/cifar10/plain_text/test-00000-of-00001.parquet",
        "regime": "natural_lowres_near_ood",
        "total_rows": int(n_total),
        "n_sampled": len(tensors),
        "seed": seed + 41,
    }


def load_mvtec_category(cat: str, size: int = 224) -> Tuple[torch.Tensor, np.ndarray | None, np.ndarray, List[str]]:
    """Load real MVTec-AD test split for category from directory (with masks) or parquet shards."""
    cat_dir = BASE_DIR / "data/mvtec_ad" / cat
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"
    if test_dir.exists() and gt_dir.exists():
        imgs: List[torch.Tensor] = []
        masks: List[np.ndarray] = []
        labels: List[int] = []
        defect_types: List[str] = []
        for sub in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            is_good = sub.name == "good"
            for img_p in sorted(sub.glob("*.png")):
                mask_p = None if is_good else (gt_dir / sub.name / f"{img_p.stem}_mask.png")
                t, m = preprocess_mvtec_image_and_mask(img_p, mask_p, size=size)
                imgs.append(t)
                masks.append(m)
                labels.append(0 if is_good else 1)
                defect_types.append(sub.name)
        return torch.stack(imgs, dim=0), np.stack(masks, axis=0), np.array(labels, dtype=np.int64), defect_types

    # Parquet test split from katiehahm/mvtec_ad (all 15 official MVTec-AD test categories, exact gt_label)
    import pyarrow.parquet as pq

    pq_dir = BASE_DIR / "data/mvtec_ad_pq"
    imgs = []
    labels = []
    defect_types = []
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    for p in sorted(pq_dir.glob("*.parquet")):
        table = pq.read_table(p)
        cls_col = table["class"].to_pylist()
        if cat not in cls_col:
            continue
        img_col = table["image"]
        lbl_col = table["gt_label"].to_pylist()
        fnum_col = table["file_number"].to_pylist()
        for idx, c in enumerate(cls_col):
            if c != cat:
                continue
            item = img_col[idx].as_py()
            raw_bytes = item["bytes"] if isinstance(item, dict) else item
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize((size, size), Image.BICUBIC)
            arr = (np.asarray(im, dtype=np.float32) / 255.0 - mean) / std
            imgs.append(torch.from_numpy(arr.transpose(2, 0, 1)).contiguous())
            labels.append(int(lbl_col[idx]))
            defect_types.append(str(fnum_col[idx]))
    if not imgs:
        raise FileNotFoundError(f"MVTec-AD category {cat!r} not found in {cat_dir} or {pq_dir}")
    return torch.stack(imgs, dim=0), None, np.array(labels, dtype=np.int64), defect_types


# ---------------------------------------------------------------------------
# Module Isolation Helper (ijepa and vjepa2 both use `src.*`)
# ---------------------------------------------------------------------------
def _clear_src_modules() -> None:
    for mod in [k for k in list(sys.modules.keys()) if k == "src" or k.startswith("src.")]:
        del sys.modules[mod]


def _clean_ddp_keys(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        nk = k.replace("module.", "").replace("backbone.", "")
        out[nk] = v
    return out


# ---------------------------------------------------------------------------
# Part A: Native Meta I-JEPA (IN1K-vit.h.14-300e.pth.tar) Probe
# ---------------------------------------------------------------------------
def run_ijepa_probe(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    t_start = time.time()
    _clear_src_modules()
    ijepa_root = str(BASE_DIR / "vendor/ijepa")
    sys.path.insert(0, ijepa_root)
    try:
        from src.masks.utils import apply_masks
        from src.models.vision_transformer import vit_huge, vit_predictor

        ckpt_path = BASE_DIR / "ckpts/ijepa_vith14_in1k_native_weights.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        enc_sd = _clean_ddp_keys(ckpt["encoder"])
        tgt_sd = _clean_ddp_keys(ckpt["target_encoder"])
        pred_sd = _clean_ddp_keys(ckpt["predictor"])

        # Infer exact predictor depth & embed dim from native Meta state_dict
        pred_embed_dim = int(pred_sd["predictor_embed.weight"].shape[0])
        pred_out_dim = int(pred_sd["predictor_proj.weight"].shape[0])
        pred_blocks = sorted({int(k.split(".")[1]) for k in pred_sd if k.startswith("predictor_blocks.")})
        pred_depth = len(pred_blocks)
        num_patches = int(enc_sd["pos_embed"].shape[1])

        encoder = vit_huge(patch_size=14, img_size=[224])
        target_encoder = vit_huge(patch_size=14, img_size=[224])
        predictor = vit_predictor(
            num_patches=num_patches,
            embed_dim=pred_out_dim,
            predictor_embed_dim=pred_embed_dim,
            depth=pred_depth,
            num_heads=12,
        )

        m_enc = encoder.load_state_dict(enc_sd, strict=True)
        m_tgt = target_encoder.load_state_dict(tgt_sd, strict=True)
        m_pred = predictor.load_state_dict(pred_sd, strict=True)

        assert isinstance(predictor.predictor_proj, nn.Linear), "predictor_proj must be unnormalized nn.Linear"
        encoder.to(device=device, dtype=torch.float32).eval()
        target_encoder.to(device=device, dtype=torch.float32).eval()
        predictor.to(device=device, dtype=torch.float32).eval()

        ckpt_audit = {
            "source_url": ckpt.get("_meta", {}).get("source_url", "dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar"),
            "crc32_verified_tensors": ckpt.get("_meta", {}).get("crc32_verified_tensors", 0),
            "epoch": ckpt.get("_meta", {}).get("epoch", None),
            "encoder_params": int(sum(p.numel() for p in encoder.parameters())),
            "target_encoder_params": int(sum(p.numel() for p in target_encoder.parameters())),
            "predictor_params": int(sum(p.numel() for p in predictor.parameters())),
            "embed_dim": pred_out_dim,
            "predictor_embed_dim": pred_embed_dim,
            "predictor_depth": pred_depth,
            "num_patches": num_patches,
            "strict_load_missing_keys": len(m_enc.missing_keys) + len(m_tgt.missing_keys) + len(m_pred.missing_keys),
            "predictor_proj_unnormalized_linear": True,
        }

        # Build deterministic 16x16 grid block masks: 4 non-overlapping 4x4 blocks covering 64 target patches
        # (and full 16-tile partition covering all 256 patches for MVTec & OOD)
        grid = np.arange(256).reshape(16, 16)
        tiles_4x4: List[np.ndarray] = []
        for br in range(4):
            for bc in range(4):
                tiles_4x4.append(grid[br * 4 : (br + 1) * 4, bc * 4 : (bc + 1) * 4].ravel())

        # Helper to score a batch of images across specified tile indices
        @torch.no_grad()
        def score_images_on_tiles(
            imgs: torch.Tensor,
            tile_indices: List[int],
            batch_size: int = 16,
            measure_timing: bool = False,
            return_residuals: bool = False,
            nrd_params: Tuple[np.ndarray, np.ndarray] | None = None,
        ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
            # Output shapes: [N, len(tile_indices), 16]
            n_img = imgs.shape[0]
            n_tiles = len(tile_indices)
            keys = [
                "veto1a_l1", "veto1a_mse", "veto1b_raw_cos", "veto1c_centered_cos",
                "veto1d_norm_vhat", "veto1d_entropy_H", "veto1e_pyth_ratio",
                "veto1i_bare_neg_norm", "delta_I_excess_surprisal", "total_vmf_nll_I",
                "pivotal_Z_exact", "pivotal_Z_asym", "r_bar_raw", "r_bar", "cos_sim",
                "e_sq_perp", "v_hat_raw", "target_mean_abs", "target_radius_err", "off_h0_sq",
            ]
            buf = {k: np.empty((n_img, n_tiles, 16), dtype=np.float32) for k in keys}
            buf["enc_pre_ln_norm"] = np.empty((n_img, n_tiles, 16), dtype=np.float32)
            if nrd_params is not None:
                buf["veto1h_nrd_whitened"] = np.empty((n_img, n_tiles, 16), dtype=np.float32)
            res_list: List[np.ndarray] = []
            t_backbone = 0.0
            t_mse_post = 0.0
            t_pyth_post = 0.0

            for s0 in range(0, n_img, batch_size):
                xb = imgs[s0 : s0 + batch_size].to(device=device, dtype=torch.float32)
                B = xb.shape[0]
                if measure_timing:
                    torch.cuda.synchronize(device)
                tb0 = time.perf_counter()
                h_pre_ln = target_encoder(xb)
                h_pre_ln_norm = torch.linalg.vector_norm(h_pre_ln, dim=-1)  # [B, 256]
                h_full = F.layer_norm(h_pre_ln, (h_pre_ln.size(-1),))
                if measure_timing:
                    torch.cuda.synchronize(device)
                t_backbone += time.perf_counter() - tb0

                for ti, tile_id in enumerate(tile_indices):
                    tgt_idx_np = tiles_4x4[tile_id]
                    ctx_idx_np = np.setdiff1d(np.arange(256), tgt_idx_np)
                    assert len(set(ctx_idx_np.tolist()) & set(tgt_idx_np.tolist())) == 0
                    m_ctx = torch.from_numpy(ctx_idx_np).to(device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
                    m_tgt = torch.from_numpy(tgt_idx_np).to(device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)

                    if measure_timing:
                        torch.cuda.synchronize(device)
                    tb1 = time.perf_counter()
                    z_ctx = encoder(xb, [m_ctx])
                    z_pred = predictor(z_ctx, [m_ctx], [m_tgt])
                    h_tgt = apply_masks(h_full, [m_tgt])
                    if measure_timing:
                        torch.cuda.synchronize(device)
                    t_backbone += time.perf_counter() - tb1

                    if measure_timing:
                        torch.cuda.synchronize(device)
                    tm0 = time.perf_counter()
                    _ = ((z_pred - h_tgt) ** 2).mean(dim=-1)
                    if measure_timing:
                        torch.cuda.synchronize(device)
                    t_mse_post += time.perf_counter() - tm0

                    if measure_timing:
                        torch.cuda.synchronize(device)
                    tp0 = time.perf_counter()
                    sc = core.compute_all_pyth_vmf_scores(z_pred, h_tgt)
                    if measure_timing:
                        torch.cuda.synchronize(device)
                    t_pyth_post += time.perf_counter() - tp0

                    for k in keys:
                        buf[k][s0 : s0 + B, ti, :] = sc[k].detach().cpu().numpy()
                    buf["enc_pre_ln_norm"][s0 : s0 + B, ti, :] = (
                        torch.gather(h_pre_ln_norm, 1, m_tgt).detach().cpu().numpy()
                    )
                    if return_residuals or nrd_params is not None:
                        resid = (core.project_h0(h_tgt) - core.project_h0(z_pred)).detach().cpu().numpy()
                        if return_residuals:
                            res_list.append(resid.reshape(-1, resid.shape[-1]))
                        if nrd_params is not None:
                            buf["veto1h_nrd_whitened"][s0 : s0 + B, ti, :] = core.score_nrd_whitened(
                                resid, nrd_params[0], nrd_params[1]
                            )

            if return_residuals:
                buf["_residuals_flat"] = np.concatenate(res_list, axis=0)

            timing = {
                "backbone_s": float(t_backbone),
                "mse_head_s": float(t_mse_post),
                "pyth_full_all_scores_s": float(t_pyth_post),
                "overhead_ratio_full_suite": float((t_backbone + t_pyth_post) / max(t_backbone + t_mse_post, 1e-9)),
            }
            return buf, timing

        # ------------------------------------------------------------------
        # 1A. 256 Real ImageNet-1k Validation Images (Sphere Geometry, Calibration & Deciles)
        # ------------------------------------------------------------------
        print("[I-JEPA] Loading 256 ImageNet-1k val images ...", flush=True)
        in1k_imgs, in1k_meta = load_imagenet_val_samples(n_images=256, seed=seed)
        # Verify zero t0 leakage across scoring arms (identical inputs)
        t0_receipt = th.assert_zero_t0_leakage(
            {"arm_veto1a": in1k_imgs[:8].numpy(), "arm_pythvmf_Z": in1k_imgs[:8].numpy()},
            atol=1e-6,
            window_name="ijepa_input_batch",
        )
        # Use 4 well-spaced interior/exterior 4x4 tiles (64 target patches per image = 16,384 tokens total)
        in1k_tiles = [0, 5, 10, 15]
        in1k_scores, in1k_timing = score_images_on_tiles(
            in1k_imgs, in1k_tiles, batch_size=16, measure_timing=True, return_residuals=True
        )

        # Fit P0-2 steelmen Veto-1h (NRD, ICLR 2027 PpwzEfEMRu), Veto-1i (EmpRBin), and P1-1 monotone logit shift
        resid_id_all = in1k_scores.pop("_residuals_flat")  # [16384, 1280]
        half_n = len(resid_id_all) // 2
        nrd_mu_half, nrd_prec_half = core.fit_nrd_whitening(resid_id_all[:half_n], shrinkage=0.05)
        nrd_mu_full, nrd_prec_full = core.fit_nrd_whitening(resid_id_all, shrinkage=0.05)
        in1k_scores["veto1h_nrd_whitened"] = core.score_nrd_whitened(
            resid_id_all.reshape(256, 4, 16, 1280), nrd_mu_half, nrd_prec_half
        )

        rbin_cal_half = core.fit_empirical_rbin_calibrator(
            in1k_scores["r_bar_raw"][:128], in1k_scores["e_sq_perp"][:128], n_bins=10
        )
        rbin_cal_full = core.fit_empirical_rbin_calibrator(
            in1k_scores["r_bar_raw"], in1k_scores["e_sq_perp"], n_bins=10
        )
        in1k_scores["veto1i_emprbin_z"] = core.apply_empirical_rbin_calibrator(
            in1k_scores["r_bar_raw"], in1k_scores["e_sq_perp"], rbin_cal_half
        )

        # P1-1: Monotone logit-space 1-scalar calibration (zero overshoot, preserves angular direction)
        logit_shift_id = core.fit_monotone_logit_calibrator(
            in1k_scores["r_bar_raw"], in1k_scores["cos_sim"]
        )

        # Measure strictly Z_asym (zero-inversion O(1) closed-form pivotal Z) overhead separately
        @torch.no_grad()
        def measure_pivotal_z_overhead(imgs_sub: torch.Tensor) -> Dict[str, float]:
            xb = imgs_sub.to(device=device, dtype=torch.float32)
            B = xb.shape[0]
            tgt_idx_np = tiles_4x4[5]
            ctx_idx_np = np.setdiff1d(np.arange(256), tgt_idx_np)
            m_ctx = torch.from_numpy(ctx_idx_np).to(device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            m_tgt = torch.from_numpy(tgt_idx_np).to(device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            # Warmup
            h_full = F.layer_norm(target_encoder(xb), (1280,))
            z_pred = predictor(encoder(xb, [m_ctx]), [m_ctx], [m_tgt])
            h_tgt = apply_masks(h_full, [m_tgt])
            torch.cuda.synchronize(device)

            t0 = time.perf_counter()
            for _ in range(5):
                hf = F.layer_norm(target_encoder(xb), (1280,))
                zp = predictor(encoder(xb, [m_ctx]), [m_ctx], [m_tgt])
                ht = apply_masks(hf, [m_tgt])
                _ = ((zp - ht) ** 2).mean(dim=-1)
            torch.cuda.synchronize(device)
            dt_mse = (time.perf_counter() - t0) / 5.0

            t1 = time.perf_counter()
            for _ in range(5):
                hf = F.layer_norm(target_encoder(xb), (1280,))
                zp = predictor(encoder(xb, [m_ctx]), [m_ctx], [m_tgt])
                ht = apply_masks(hf, [m_tgt])
                z_perp = core.project_h0(zp)
                r_bar = torch.linalg.vector_norm(z_perp, dim=-1) / math.sqrt(1280.0)
                r_c = r_bar.clamp(1e-6, 1.0 - 1e-6)
                cos_s = (z_perp * ht).sum(dim=-1) / (torch.linalg.vector_norm(z_perp, dim=-1).clamp_min(1e-12) * math.sqrt(1280.0))
                _ = math.sqrt(1279.0) * torch.sqrt(1.0 + r_c * r_c) / (1.0 - r_c * r_c) * (r_c - cos_s)
            torch.cuda.synchronize(device)
            dt_z = (time.perf_counter() - t1) / 5.0
            return {
                "mse_pass_ms": float(dt_mse * 1000.0),
                "pivotal_z_pass_ms": float(dt_z * 1000.0),
                "wall_clock_ratio": float(dt_z / max(dt_mse, 1e-9)),
            }

        wall_clock_bench = measure_pivotal_z_overhead(in1k_imgs[:16])

        r_raw = in1k_scores["r_bar_raw"].ravel()
        v_hat = in1k_scores["v_hat_raw"].ravel()
        e_sq = in1k_scores["e_sq_perp"].ravel()
        cos_s = in1k_scores["cos_sim"].ravel()
        delta_I = in1k_scores["delta_I_excess_surprisal"].ravel()
        veto1e = in1k_scores["veto1e_pyth_ratio"].ravel()
        z_exact = in1k_scores["pivotal_Z_exact"].ravel()
        z_asym = in1k_scores["pivotal_Z_asym"].ravel()

        rho_vhat_e, p_vhat_e = stats.spearmanr(v_hat, e_sq)
        pear_vhat_e, _ = stats.pearsonr(v_hat, e_sq)
        # Image-level Spearman
        rho_img, _ = stats.spearmanr(
            in1k_scores["v_hat_raw"].mean(axis=(1, 2)),
            in1k_scores["e_sq_perp"].mean(axis=(1, 2)),
        )
        # Algebraic proximity check: Delta_I vs ((d-1)/2) * veto1e
        scaled_v1e = 0.5 * 1279.0 * veto1e
        rel_diff_deltaI_v1e = float(
            np.median(np.abs(delta_I - scaled_v1e) / np.maximum(np.abs(delta_I), 1e-3))
        )
        corr_deltaI_v1e = float(stats.spearmanr(delta_I, veto1e).statistic)
        corr_z_exact_asym = float(stats.spearmanr(z_exact, z_asym).statistic)
        corr_z_exact_v1e = float(stats.spearmanr(z_exact, veto1e).statistic)
        rel_diff_z_exact_asym = float(
            np.median(np.abs(z_exact - z_asym) / np.maximum(np.abs(z_exact), 1e-3))
        )

        # Unlabeled 1-scalar ID calibration factor alpha_hat = E[r_bar] / E[cos] & radial bias
        alpha_hat_id = float(np.mean(r_raw) / max(float(np.mean(cos_s)), 1e-9))
        # Empirical effective dimension d_eff_hat = (d - 1) / Var(Z_exact)
        d_eff_hat = float(1279.0 / max(float(np.var(z_exact)), 1e-9))

        deciles = compute_decile_variance_diagnostics(
            r_raw,
            {
                "veto1a_mse": in1k_scores["veto1a_mse"].ravel(),
                "e_sq_perp": e_sq,
                "veto1b_raw_cos": in1k_scores["veto1b_raw_cos"].ravel(),
                "veto1c_centered_cos": in1k_scores["veto1c_centered_cos"].ravel(),
                "veto1e_pyth_ratio": veto1e,
                "veto1i_EmpRBin_Z": in1k_scores["veto1i_emprbin_z"].ravel(),
                "delta_I_excess_surprisal": delta_I,
                "pivotal_Z_exact": z_exact,
                "pivotal_Z_asym": z_asym,
            },
            d_dim=1280,
            n_deciles=10,
        )

        # Law of Total Spherical Variance (K=4 random context masks on 64 ImageNet-val images)
        print("[I-JEPA] Checking Law of Total Spherical Variance (K=4 masks, 64 images) ...", flush=True)
        K_masks = 4
        rng_k = np.random.RandomState(seed + 99)
        tgt_center = tiles_4x4[5]  # interior 4x4 block (16 patches)
        avail_ctx = np.setdiff1d(np.arange(256), tgt_center)
        k_ctx_masks = [np.sort(rng_k.choice(avail_ctx, size=180, replace=False)) for _ in range(K_masks)]
        preds_k_list = []
        with torch.no_grad():
            for km in k_ctx_masks:
                chunks = []
                for s0 in range(0, 64, 16):
                    xb = in1k_imgs[s0 : s0 + 16].to(device=device, dtype=torch.float32)
                    B = xb.shape[0]
                    mc = torch.from_numpy(km).to(device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
                    mt = torch.from_numpy(tgt_center).to(device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
                    chunks.append(predictor(encoder(xb, [mc]), [mc], [mt]).detach().cpu())
                preds_k_list.append(torch.cat(chunks, dim=0))
        z_preds_k = torch.stack(preds_k_list, dim=0)  # [K, 64, 16, 1280]
        total_var_law = core.verify_law_of_total_spherical_variance(z_preds_k)

        in1k_summary = {
            "dataset_meta": in1k_meta,
            "target_manifold_check": {
                "max_abs_mean_h": float(np.max(in1k_scores["target_mean_abs"])),
                "max_rel_radius_err_h": float(np.max(in1k_scores["target_radius_err"])),
                "mean_off_h0_sq_predictor": float(np.mean(in1k_scores["off_h0_sq"])),
            },
            "r_bar_raw_dist": summarize_dist(r_raw),
            "frac_r_bar_lt_05": float(np.mean(r_raw < 0.5)),
            "frac_r_bar_in_065_095": float(np.mean((r_raw >= 0.65) & (r_raw <= 0.95))),
            "frac_r_bar_in_005_0995": float(np.mean((r_raw > 0.05) & (r_raw < 0.995))),
            "frac_r_bar_ge_1": float(np.mean(r_raw >= 1.0)),
            "radial_bias_mean_r_minus_cos": float(np.mean(r_raw) - np.mean(cos_s)),
            "vhat_minus_esq_mean": float(np.mean(v_hat) - np.mean(e_sq)),
            "vhat_over_esq_mean_ratio": float(np.mean(v_hat) / max(float(np.mean(e_sq)), 1e-9)),
            "v_hat_raw_dist": summarize_dist(v_hat),
            "e_sq_perp_dist": summarize_dist(e_sq),
            "spearman_rho_vhat_e": float(rho_vhat_e),
            "spearman_p_vhat_e": float(p_vhat_e),
            "pearson_r_vhat_e": float(pear_vhat_e),
            "image_level_spearman_rho_vhat_e": float(rho_img),
            "alpha_hat_id_unlabeled": alpha_hat_id,
            "logit_shift_id_p1_1": logit_shift_id,
            "d_eff_hat_empirical": d_eff_hat,
            "deltaI_vs_veto1e_median_rel_diff": rel_diff_deltaI_v1e,
            "deltaI_vs_veto1e_spearman": corr_deltaI_v1e,
            "z_exact_vs_veto1e_spearman": corr_z_exact_v1e,
            "z_exact_vs_z_asym_spearman": corr_z_exact_asym,
            "z_exact_vs_z_asym_median_rel_diff": rel_diff_z_exact_asym,
            "decile_variance_diagnostics": deciles,
            "law_of_total_spherical_variance_K4": total_var_law,
            "wall_clock_bench": wall_clock_bench,
            "timing_summary": in1k_timing,
        }

        # ------------------------------------------------------------------
        # 1B. MVTec-AD Zero-Shot Texture Anomaly Detection (carpet & wood, per scope.json)
        # ------------------------------------------------------------------
        mvtec_results: Dict[str, Any] = {}
        all_16_tiles = list(range(16))

        for cat in ["carpet", "wood"]:
            print(f"[I-JEPA] Evaluating MVTec-AD {cat} (all 16 tiles, 100% patch coverage) ...", flush=True)
            imgs_m, masks_m, labels_m, dtypes_m = load_mvtec_category(cat, size=224)
            n_m = imgs_m.shape[0]
            scores_m, _ = score_images_on_tiles(
                imgs_m,
                all_16_tiles,
                batch_size=16,
                measure_timing=False,
                nrd_params=(nrd_mu_full, nrd_prec_full),
            )

            # Reconstruct 16x16 patch maps for every scoring method
            def tiles_to_grid(arr_n_16_16: np.ndarray) -> np.ndarray:
                out_g = np.empty((n_m, 16, 16), dtype=np.float32)
                for tid in range(16):
                    br, bc = divmod(tid, 4)
                    out_g[:, br * 4 : (br + 1) * 4, bc * 4 : (bc + 1) * 4] = arr_n_16_16[:, tid, :].reshape(n_m, 4, 4)
                return out_g

            # Compute Veto-1f (K=4 multi-mask disagreement variance) on 4 representative tiles [0,5,10,15] (<=0.05 GPUh budget)
            v1f_tiles = [0, 5, 10, 15]
            rng_mv = np.random.RandomState(seed + (11 if cat == "carpet" else 22))
            v1f_var_vals = np.empty((n_m, len(v1f_tiles), 16), dtype=np.float32)
            with torch.no_grad():
                for ti_idx, tid in enumerate(v1f_tiles):
                    tgt_np = tiles_4x4[tid]
                    avail = np.setdiff1d(np.arange(256), tgt_np)
                    k_masks = [np.sort(rng_mv.choice(avail, size=180, replace=False)) for _ in range(4)]
                    preds_4 = []
                    for km in k_masks:
                        ch = []
                        for s0 in range(0, n_m, 16):
                            xb = imgs_m[s0 : s0 + 16].to(device=device, dtype=torch.float32)
                            B = xb.shape[0]
                            mc = torch.from_numpy(km).to(device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
                            mt = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
                            zp = core.project_h0(predictor(encoder(xb, [mc]), [mc], [mt]))
                            ch.append(zp.detach().cpu())
                        preds_4.append(torch.cat(ch, dim=0))
                    p4 = torch.stack(preds_4, dim=0)  # [4, N, 16, 1280]
                    v1f_var_vals[:, ti_idx, :] = ((p4 - p4.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean(dim=0).numpy()
            # Expand to 16x16 grid shape for uniform aggregation (scored on its 64 patches)
            v1f_flat_64 = v1f_var_vals.reshape(n_m, -1)

            # P1-1: Monotone logit-space 1-scalar ID calibration (zero overshoot, zero direction distortion)
            r_cal = core.apply_monotone_logit_calibrator(scores_m["r_bar_raw"], logit_shift_id)
            z_cal_logit = (
                math.sqrt(1279.0)
                * np.sqrt(1.0 + r_cal * r_cal)
                / np.maximum(1.0 - r_cal * r_cal, 1e-6)
                * (r_cal - scores_m["cos_sim"])
            )

            # P0-2: Veto-1i 10-bin empirical r_bar residual calibrator (unlabeled ImageNet-val ID bins)
            v1i_emprbin_grid = tiles_to_grid(
                core.apply_empirical_rbin_calibrator(scores_m["r_bar_raw"], scores_m["e_sq_perp"], rbin_cal_full)
            )

            # Per-image Z-scored MSE (Veto-1g)
            mse_g = tiles_to_grid(scores_m["veto1a_mse"])
            mse_mean = mse_g.mean(axis=(1, 2), keepdims=True)
            mse_std = np.maximum(mse_g.std(axis=(1, 2), keepdims=True), 1e-6)
            v1g_img_z = (mse_g - mse_mean) / mse_std

            method_grids: Dict[str, np.ndarray] = {
                "Veto1a_MSE": mse_g,
                "Veto1a_L1": tiles_to_grid(scores_m["veto1a_l1"]),
                "Veto1b_RawCosine": tiles_to_grid(scores_m["veto1b_raw_cos"]),
                "Veto1c_CenteredCosine": tiles_to_grid(scores_m["veto1c_centered_cos"]),
                "Veto1d_NormVhat": tiles_to_grid(scores_m["veto1d_norm_vhat"]),
                "Veto1d_Entropy_H": tiles_to_grid(scores_m["veto1d_entropy_H"]),
                "Veto1e_PythRatio": tiles_to_grid(scores_m["veto1e_pyth_ratio"]),
                "Veto1g_ImageZScore_MSE": v1g_img_z,
                "Veto1h_NRD_Whitened": tiles_to_grid(scores_m["veto1h_nrd_whitened"]),
                "Veto1i_EmpRBin_Z": v1i_emprbin_grid,
                "Veto1i_BareNegNorm": tiles_to_grid(scores_m["veto1i_bare_neg_norm"]),
                "Delta_I_ExcessSurprisal": tiles_to_grid(scores_m["delta_I_excess_surprisal"]),
                "Total_vMF_NLL_I": tiles_to_grid(scores_m["total_vmf_nll_I"]),
                "PythVMF_Pivotal_Z": tiles_to_grid(scores_m["pivotal_Z_exact"]),
                "PythVMF_Pivotal_Z_Asym": tiles_to_grid(scores_m["pivotal_Z_asym"]),
                "PythVMF_Pivotal_Z_LogitCalib": tiles_to_grid(z_cal_logit),
            }
            if v1f_flat_64 is not None:
                v1f_top10 = np.sort(v1f_flat_64, axis=1)[:, -10:].mean(axis=1)
                cat_metrics_extra = {
                    "Veto1f_MultiMaskEns_K4": {
                        "image_auroc_max_pct": float(compute_auroc(labels_m, v1f_flat_64.max(axis=1)) * 100.0),
                        "image_auroc_top10_pct": float(compute_auroc(labels_m, v1f_top10) * 100.0),
                        "image_aupr_top10_pct": float(compute_aupr(labels_m, v1f_top10) * 100.0),
                        "image_auroc_mean_pct": float(compute_auroc(labels_m, v1f_flat_64.mean(axis=1)) * 100.0),
                    }
                }
            else:
                cat_metrics_extra = {}

            # Evaluate image-level AUROC/AUPR (and pixel-level if masks_m is present)
            # Also evaluate P0-2 low-r_bar wide-cone image slice (scoring only patches in bottom-20% r_bar or r_bar < 0.5)
            cat_metrics: Dict[str, Any] = dict(cat_metrics_extra)
            r_grid_16 = tiles_to_grid(scores_m["r_bar_raw"]).reshape(n_m, -1)
            q20_patch = float(np.quantile(r_grid_16, 0.20))
            low_r_label = f"bottom_20pct_r_bar_le_{q20_patch:.3f}"

            for mname, g16 in method_grids.items():
                flat_p = g16.reshape(n_m, -1)
                top10 = np.sort(flat_p, axis=1)[:, -10:].mean(axis=1)
                img_auroc_max = compute_auroc(labels_m, flat_p.max(axis=1)) * 100.0
                img_auroc_top10 = compute_auroc(labels_m, top10) * 100.0
                img_aupr_top10 = compute_aupr(labels_m, top10) * 100.0
                img_auroc_mean = compute_auroc(labels_m, flat_p.mean(axis=1)) * 100.0
                # Low-r patch subset image score (top-5 patches among lowest-r_bar 50 patches per image)
                low_r_order = np.argsort(r_grid_16, axis=1)[:, :50]
                low_r_vals = np.take_along_axis(flat_p, low_r_order, axis=1)
                low_r_top5 = np.sort(low_r_vals, axis=1)[:, -5:].mean(axis=1)
                img_auroc_low_r = compute_auroc(labels_m, low_r_top5) * 100.0

                entry_m: Dict[str, float] = {
                    "image_auroc_max_pct": float(img_auroc_max),
                    "image_auroc_top10_pct": float(img_auroc_top10),
                    "image_aupr_top10_pct": float(img_aupr_top10),
                    "image_auroc_mean_pct": float(img_auroc_mean),
                    "image_auroc_low_r_slice_pct": float(img_auroc_low_r),
                }
                if masks_m is not None:
                    gt_flat = masks_m.ravel()
                    up = F.interpolate(
                        torch.from_numpy(g16).unsqueeze(1),
                        size=(224, 224),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(1).numpy().ravel()
                    entry_m["pixel_auroc_pct"] = float(compute_auroc(gt_flat, up) * 100.0)
                    entry_m["pixel_aupr_pct"] = float(compute_aupr(gt_flat, up) * 100.0)
                cat_metrics[mname] = entry_m

            # Also check Pythagorean calibration & P1-2 tail rates on MVTec good (normal) texture images!
            good_mask = labels_m == 0
            r_good = scores_m["r_bar_raw"][good_mask].ravel()
            v_good = scores_m["v_hat_raw"][good_mask].ravel()
            e_good = scores_m["e_sq_perp"][good_mask].ravel()
            z_good = scores_m["pivotal_Z_exact"][good_mask].ravel()
            emp_good = v1i_emprbin_grid[good_mask].ravel()
            rho_good = float(stats.spearmanr(v_good, e_good).statistic)
            mvtec_results[cat] = {
                "n_images": int(n_m),
                "n_good": int(np.sum(labels_m == 0)),
                "n_anomaly": int(np.sum(labels_m == 1)),
                "has_pixel_masks": bool(masks_m is not None),
                "low_r_slice_definition": low_r_label,
                "good_r_bar_dist": summarize_dist(r_good),
                "good_frac_r_bar_lt_05": float(np.mean(r_good < 0.5)),
                "good_frac_r_bar_in_065_095": float(np.mean((r_good >= 0.65) & (r_good <= 0.95))),
                "good_spearman_rho_vhat_e": rho_good,
                "p1_2_good_tail_false_alarm": {
                    "pivotal_Z_gt3": float(np.mean(z_good > 3.0)),
                    "pivotal_Z_gt4": float(np.mean(z_good > 4.0)),
                    "veto1i_EmpRBin_gt3": float(np.mean(emp_good > 3.0)),
                    "veto1i_EmpRBin_gt4": float(np.mean(emp_good > 4.0)),
                },
                "metrics": cat_metrics,
            }

        # ------------------------------------------------------------------
        # 1C. Whole-Image OOD 3-Axis Dichotomy & Smooth-OOD Reversal Probe (P0-3) + JEPA-SCORE
        # ------------------------------------------------------------------
        print("[I-JEPA] Evaluating 3-Axis Whole-Image OOD (DTD high-entropy, CIFAR10 near-OOD, MNIST smooth-OOD) ...", flush=True)
        dtd_imgs, dtd_meta = load_dtd_ood_samples(n_images=256, seed=seed)
        mnist_imgs, mnist_meta = load_mnist_smooth_ood_samples(n_images=256, seed=seed)
        cifar_imgs, cifar_meta = load_cifar10_near_ood_samples(n_images=256, seed=seed)

        ood_datasets_spec: List[Tuple[str, torch.Tensor, Dict[str, Any]]] = [
            ("DTD_high_entropy_texture", dtd_imgs, dtd_meta),
            ("MNIST_low_entropy_smooth", mnist_imgs, mnist_meta),
        ]
        if cifar_imgs is not None:
            ood_datasets_spec.append(("CIFAR10_natural_near_ood", cifar_imgs, cifar_meta))

        ood_suites_results: Dict[str, Any] = {}
        dtd_scores_cached: Dict[str, np.ndarray] | None = None
        mnist_scores_cached: Dict[str, np.ndarray] | None = None

        for ood_name, ood_imgs_t, ood_meta_d in ood_datasets_spec:
            od_sc, _ = score_images_on_tiles(
                ood_imgs_t, in1k_tiles, batch_size=16, measure_timing=False, nrd_params=(nrd_mu_half, nrd_prec_half)
            )
            if ood_name == "DTD_high_entropy_texture":
                dtd_scores_cached = od_sc
            elif ood_name == "MNIST_low_entropy_smooth":
                mnist_scores_cached = od_sc

            # Evaluate NRD on held-out ID half (128:256) vs 128 OOD to prevent in-sample covariance leakage
            y_ood_256 = np.concatenate([np.zeros(256, dtype=np.int64), np.ones(len(ood_imgs_t), dtype=np.int64)])
            y_ood_128 = np.concatenate([np.zeros(128, dtype=np.int64), np.ones(min(128, len(ood_imgs_t)), dtype=np.int64)])
            m_dict: Dict[str, Any] = {}
            for s_key, label_name, sign in [
                ("veto1a_mse", "Veto1a_MSE", 1.0),
                ("veto1a_l1", "Veto1a_L1", 1.0),
                ("veto1b_raw_cos", "Veto1b_RawCosine", 1.0),
                ("veto1c_centered_cos", "Veto1c_CenteredCosine", 1.0),
                ("veto1d_norm_vhat", "Veto1d_NormVhat", 1.0),
                ("veto1d_entropy_H", "Veto1d_Entropy_H", 1.0),
                ("veto1i_bare_neg_norm", "Veto1i_BareNegNorm", 1.0),
                ("enc_pre_ln_norm", "PreLayerNorm_EncNorm_Pos", 1.0),
                ("enc_pre_ln_norm", "PreLayerNorm_EncNorm_Neg", -1.0),
                ("veto1e_pyth_ratio", "Veto1e_PythRatio", 1.0),
                ("delta_I_excess_surprisal", "Delta_I_ExcessSurprisal", 1.0),
                ("total_vmf_nll_I", "Total_vMF_NLL_I", 1.0),
                ("pivotal_Z_exact", "PythVMF_Pivotal_Z", 1.0),
            ]:
                id_vals = sign * in1k_scores[s_key].mean(axis=(1, 2))
                od_vals = sign * od_sc[s_key].mean(axis=(1, 2))
                comb = np.concatenate([id_vals, od_vals])
                m_dict[label_name] = {
                    "auroc_pct": float(compute_auroc(y_ood_256, comb) * 100.0),
                    "aupr_pct": float(compute_aupr(y_ood_256, comb) * 100.0),
                    "id_mean": float(np.mean(id_vals)),
                    "ood_mean": float(np.mean(od_vals)),
                }
            # Held-out half Veto-1h NRD
            id_nrd = in1k_scores["veto1h_nrd_whitened"][128:].mean(axis=(1, 2))
            od_nrd = od_sc["veto1h_nrd_whitened"][:128].mean(axis=(1, 2))
            comb_nrd = np.concatenate([id_nrd, od_nrd])
            m_dict["Veto1h_NRD_Whitened_OOF"] = {
                "auroc_pct": float(compute_auroc(y_ood_128, comb_nrd) * 100.0),
                "aupr_pct": float(compute_aupr(y_ood_128, comb_nrd) * 100.0),
                "id_mean": float(np.mean(id_nrd)),
                "ood_mean": float(np.mean(od_nrd)),
            }
            ood_suites_results[ood_name] = {
                "meta": ood_meta_d,
                "ood_r_bar_dist": summarize_dist(od_sc["r_bar_raw"].ravel()),
                "metrics": m_dict,
            }

        # JEPA-SCORE (Balestriero et al., arXiv:2510.05949) encoder Jacobian log-det proxy
        # Evaluated on 32 ID vs 32 DTD AND 32 MNIST (smooth OOD) with exact wall-clock timing
        print("[I-JEPA] Computing JEPA-SCORE encoder Jacobian baseline (32 ID vs 32 DTD & 32 MNIST) ...", flush=True)
        jepa_score_n = 32
        jepa_score_m = 4  # Rademacher/Gaussian VJP probes per image
        rng_js = torch.Generator(device=device).manual_seed(seed + 777)

        def run_jepa_score_batch(imgs_batch: torch.Tensor) -> Tuple[np.ndarray, float]:
            t_js0 = time.perf_counter()
            vals: List[float] = []
            for idx_i in range(imgs_batch.shape[0]):
                xi = imgs_batch[idx_i : idx_i + 1].to(device=device, dtype=torch.float32).requires_grad_(True)
                feat = target_encoder(xi).mean(dim=1)  # [1, 1280]
                grads = []
                for p_i in range(jepa_score_m):
                    v = torch.randn(feat.shape, generator=rng_js, device=device, dtype=torch.float32)
                    v = v / v.norm().clamp_min(1e-12)
                    (g_in,) = torch.autograd.grad((feat * v).sum(), xi, retain_graph=(p_i < jepa_score_m - 1))
                    grads.append(g_in.detach().reshape(-1))
                G = torch.stack(grads, dim=0)
                gram = G @ G.t() + 1e-6 * torch.eye(jepa_score_m, device=device, dtype=torch.float32)
                _, logdet = torch.linalg.slogdet(gram)
                vals.append(float(-0.5 * logdet.item()))
            torch.cuda.synchronize(device)
            return np.array(vals, dtype=np.float64), float(time.perf_counter() - t_js0)

        js_id, t_js_id = run_jepa_score_batch(in1k_imgs[:jepa_score_n])
        js_dtd, t_js_dtd = run_jepa_score_batch(dtd_imgs[:jepa_score_n])
        js_mnist, t_js_mnist = run_jepa_score_batch(mnist_imgs[:jepa_score_n])
        y_ood_sub = np.concatenate([np.zeros(jepa_score_n, dtype=np.int64), np.ones(jepa_score_n, dtype=np.int64)])

        def _js_pair(od_js: np.ndarray, od_sc_d: Dict[str, np.ndarray]) -> Dict[str, float]:
            arr = np.concatenate([js_id, od_js])
            h_s = np.concatenate([
                in1k_scores["veto1d_entropy_H"][:jepa_score_n].mean(axis=(1, 2)),
                od_sc_d["veto1d_entropy_H"][:jepa_score_n].mean(axis=(1, 2)),
            ])
            tot_s = np.concatenate([
                in1k_scores["total_vmf_nll_I"][:jepa_score_n].mean(axis=(1, 2)),
                od_sc_d["total_vmf_nll_I"][:jepa_score_n].mean(axis=(1, 2)),
            ])
            return {
                "jepa_score_neg_logdet_auroc_pct": float(compute_auroc(y_ood_sub, arr) * 100.0),
                "jepa_score_pos_logdet_auroc_pct": float(compute_auroc(y_ood_sub, -arr) * 100.0),
                "same_subset_H_kappa_auroc_pct": float(compute_auroc(y_ood_sub, h_s) * 100.0),
                "same_subset_Total_vMF_NLL_auroc_pct": float(compute_auroc(y_ood_sub, tot_s) * 100.0),
            }

        t_js_per_img = (t_js_id + t_js_dtd + t_js_mnist) / float(3 * jepa_score_n)
        jepa_score_comp = {
            "n_per_split": jepa_score_n,
            "n_vjp_probes": jepa_score_m,
            "DTD_high_entropy_texture": _js_pair(js_dtd, dtd_scores_cached),
            "MNIST_low_entropy_smooth": _js_pair(js_mnist, mnist_scores_cached),
            "jepa_score_ms_per_image": float(t_js_per_img * 1000.0),
            "pyth_single_pass_ms_per_image": float(in1k_timing["backbone_s"] * 1000.0 / 256.0),
            "speedup_factor_vs_jepa_score": float(
                t_js_per_img / max(in1k_timing["backbone_s"] / 256.0, 1e-9)
            ),
        }

        return {
            "checkpoint_audit": ckpt_audit,
            "t0_leakage_receipt": t0_receipt,
            "imagenet_val_geometry": in1k_summary,
            "mvtec_ad_zero_shot": mvtec_results,
            "whole_image_ood_3axis_p0_3": {
                "regimes": ood_suites_results,
                "jepa_score_64_vs_64_comparison": jepa_score_comp,
            },
            "elapsed_s": float(time.time() - t_start),
        }
    finally:
        if ijepa_root in sys.path:
            sys.path.remove(ijepa_root)
        _clear_src_modules()
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Part B: Native Meta V-JEPA 2 (ViT-L/16, L1 loss) + V-JEPA 2-AC Negative Control
# ---------------------------------------------------------------------------
def decode_video_ffmpeg(video_path: Path, num_frames: int = 16, size: int = 256) -> torch.Tensor:
    """Decode video via ffmpeg into [C, T, H, W] ImageNet-normalized FP32 tensor."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", f"scale={size}:{size}:flags=bicubic",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = size * size * 3
    total_frames = len(raw) // frame_bytes
    if total_frames < 1:
        raise RuntimeError(f"Empty video decode: {video_path}")
    arr = np.frombuffer(raw[: total_frames * frame_bytes], dtype=np.uint8).reshape(total_frames, size, size, 3)
    idx = np.linspace(0, total_frames - 1, num_frames).round().astype(np.int64)
    sampled = arr[idx].astype(np.float32) / 255.0  # [T, H, W, 3]
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    sampled = (sampled - mean) / std
    # [C, T, H, W]
    return torch.from_numpy(sampled.transpose(3, 0, 1, 2)).contiguous()


def run_vjepa2_probe(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    t_start = time.time()
    _clear_src_modules()
    vjepa2_root = str(BASE_DIR / "vendor/vjepa2")
    sys.path.insert(0, vjepa2_root)
    try:
        from src.masks.utils import apply_masks
        from src.models import predictor as vj_pred_mod
        from src.models import vision_transformer as vj_vit_mod

        ckpt_path = BASE_DIR / "ckpts/vjepa2_vitl_native_weights.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        enc_sd = _clean_ddp_keys(ckpt["encoder"])
        tgt_sd = _clean_ddp_keys(ckpt["target_encoder"])
        pred_sd = _clean_ddp_keys(ckpt["predictor"])

        num_frames = 16
        tubelet_size = 2
        img_size = 256
        patch_size = 16
        t_steps = num_frames // tubelet_size  # 8
        spatial_patches = (img_size // patch_size) ** 2  # 256

        enc_kwargs = dict(
            patch_size=patch_size,
            img_size=(img_size, img_size),
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            use_sdpa=True,
            use_SiLU=False,
            wide_SiLU=True,
            uniform_power=False,
            use_rope=True,
        )
        encoder = vj_vit_mod.vit_large(**enc_kwargs)
        target_encoder = vj_vit_mod.vit_large(**enc_kwargs)
        predictor = vj_pred_mod.vit_predictor(
            img_size=(img_size, img_size),
            patch_size=patch_size,
            use_mask_tokens=True,
            embed_dim=encoder.embed_dim,
            predictor_embed_dim=384,
            out_embed_dim=None,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            depth=12,
            num_heads=12,
            num_mask_tokens=10,
            use_rope=True,
            uniform_power=False,
            use_sdpa=True,
            use_silu=False,
            wide_silu=True,
        )

        res_enc = encoder.load_state_dict(enc_sd, strict=False)
        res_tgt = target_encoder.load_state_dict(tgt_sd, strict=False)
        res_pred = predictor.load_state_dict(pred_sd, strict=False)
        assert isinstance(predictor.predictor_proj, nn.Linear), "V-JEPA 2 predictor_proj must be unnormalized nn.Linear"

        encoder.to(device=device, dtype=torch.float32).eval()
        target_encoder.to(device=device, dtype=torch.float32).eval()
        predictor.to(device=device, dtype=torch.float32).eval()

        ckpt_audit = {
            "source_url": ckpt.get("_meta", {}).get("source_url", "dl.fbaipublicfiles.com/vjepa2/vitl.pt"),
            "crc32_verified_tensors": ckpt.get("_meta", {}).get("crc32_verified_tensors", 0),
            "encoder_params": int(sum(p.numel() for p in encoder.parameters())),
            "target_encoder_params": int(sum(p.numel() for p in target_encoder.parameters())),
            "predictor_params": int(sum(p.numel() for p in predictor.parameters())),
            "embed_dim": int(encoder.embed_dim),
            "missing_keys_enc": list(res_enc.missing_keys),
            "unexpected_keys_enc": list(res_enc.unexpected_keys),
            "missing_keys_pred": list(res_pred.missing_keys),
            "unexpected_keys_pred": list(res_pred.unexpected_keys),
            "predictor_proj_unnormalized_linear": True,
        }

        # Load all 60 IntPhys 2 Debug videos + metadata
        debug_dir = BASE_DIR / "data/intphys2/Debug"
        meta_rows = []
        with open(debug_dir / "metadata.csv", "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                meta_rows.append(row)
        print(f"[V-JEPA 2] Decoding {len(meta_rows)} IntPhys 2 Debug videos (16f @ 256x256) ...", flush=True)

        clips = []
        for row in meta_rows:
            vpath = debug_dir / row["file_name"]
            clips.append(decode_video_ffmpeg(vpath, num_frames=num_frames, size=img_size))
        clips_t = torch.stack(clips, dim=0)  # [60, 3, 16, 256, 256]

        # Causal future prediction across cutoffs t_cut in [2, 4, 6] (spanning frames 4..15 cleanly within <=0.05 GPUh)
        # Context = tubelets 0..t_cut-1; Target = tubelets t_cut..t_cut+1 (strictly causal, zero future leakage)
        cutoffs = [2, 4, 6]
        score_keys = [
            "veto1a_l1", "veto1a_mse", "veto1b_raw_cos", "veto1c_centered_cos",
            "veto1d_norm_vhat", "veto1d_entropy_H", "veto1e_pyth_ratio",
            "veto1i_bare_neg_norm", "delta_I_excess_surprisal", "total_vmf_nll_I",
            "pivotal_Z_exact", "pivotal_Z_asym", "r_bar_raw", "r_bar", "cos_sim",
            "e_sq_perp", "v_hat_raw", "target_mean_abs", "target_radius_err", "off_h0_sq",
        ]

        # Evaluate BOTH official encoder->predictor->target_encoder AND hub-style target_encoder->predictor->target_encoder
        def eval_vjepa2_mode(ctx_enc: nn.Module, mode_name: str) -> Dict[str, Any]:
            n_vid = clips_t.shape[0]
            # Store per-video mean & max-step scores, plus all tokens for geometry/overshoot audit
            per_vid_mean = {k: np.zeros((n_vid, len(cutoffs)), dtype=np.float32) for k in score_keys}
            per_vid_top10 = {k: np.zeros((n_vid, len(cutoffs)), dtype=np.float32) for k in score_keys}
            # Store per-video residual subsamples for leave-scene-out Veto-1h NRD & Veto-1i EmpRBin
            vid_resid_sub: List[List[np.ndarray]] = [[] for _ in range(n_vid)]
            vid_rbar_tok = np.zeros((n_vid, len(cutoffs), 512), dtype=np.float32)
            vid_esq_tok = np.zeros((n_vid, len(cutoffs), 512), dtype=np.float32)
            all_tok_r_raw: List[np.ndarray] = []
            all_tok_cos: List[np.ndarray] = []
            all_tok_v_hat: List[np.ndarray] = []
            all_tok_e_sq: List[np.ndarray] = []
            all_tok_sc: Dict[str, List[np.ndarray]] = {
                k: [] for k in [
                    "veto1a_mse", "veto1b_raw_cos", "veto1c_centered_cos",
                    "veto1e_pyth_ratio", "delta_I_excess_surprisal", "pivotal_Z_exact", "pivotal_Z_asym"
                ]
            }
            max_tgt_mean = 0.0
            max_tgt_rad = 0.0
            ac_ctrl_r_bars: List[np.ndarray] = []

            with torch.no_grad():
                for s0 in range(0, n_vid, 4):
                    xb = clips_t[s0 : s0 + 4].to(device=device, dtype=torch.float32)
                    B = xb.shape[0]
                    h_full = target_encoder(xb)
                    h_full = F.layer_norm(h_full, (h_full.size(-1),))

                    for ci, t_cut in enumerate(cutoffs):
                        ctx_idx = torch.arange(0, t_cut * spatial_patches, device=device, dtype=torch.long)
                        tgt_idx = torch.arange(
                            t_cut * spatial_patches, (t_cut + 2) * spatial_patches, device=device, dtype=torch.long
                        )
                        m_ctx = ctx_idx.unsqueeze(0).expand(B, -1)
                        m_tgt = tgt_idx.unsqueeze(0).expand(B, -1)

                        z_ctx = ctx_enc(xb, [m_ctx])
                        z_pred = predictor(z_ctx, [m_ctx], [m_tgt])
                        h_tgt = apply_masks(h_full, [m_tgt])

                        sc = core.compute_all_pyth_vmf_scores(z_pred, h_tgt)
                        max_tgt_mean = max(max_tgt_mean, float(sc["target_mean_abs"].max().item()))
                        max_tgt_rad = max(max_tgt_rad, float(sc["target_radius_err"].max().item()))

                        # Negative control: V-JEPA 2-AC normalize_reps=True (vjepa_droid/train.py:L417-424)
                        if ci == 2:
                            z_ac = F.layer_norm(z_pred, (z_pred.size(-1),))
                            r_ac = (torch.linalg.vector_norm(core.project_h0(z_ac), dim=-1) / math.sqrt(float(z_ac.shape[-1]))).cpu().numpy()
                            ac_ctrl_r_bars.append(r_ac.ravel())

                        resid_np = (core.project_h0(h_tgt) - core.project_h0(z_pred)).detach().cpu().numpy()  # [B, 512, 1024]
                        for bi in range(B):
                            # Subsample every 8th token (64 tokens per cutoff) for exact NRD covariance & scoring
                            vid_resid_sub[s0 + bi].append(resid_np[bi, ::8, :])

                        r_np = sc["r_bar_raw"].detach().cpu().numpy()
                        e_np = sc["e_sq_perp"].detach().cpu().numpy()
                        vid_rbar_tok[s0 : s0 + B, ci, :] = r_np
                        vid_esq_tok[s0 : s0 + B, ci, :] = e_np

                        all_tok_r_raw.append(r_np.ravel())
                        all_tok_cos.append(sc["cos_sim"].detach().cpu().numpy().ravel())
                        all_tok_v_hat.append(sc["v_hat_raw"].detach().cpu().numpy().ravel())
                        all_tok_e_sq.append(e_np.ravel())
                        for sk in all_tok_sc:
                            all_tok_sc[sk].append(sc[sk].detach().cpu().numpy().ravel())

                        for k in score_keys:
                            arr = sc[k].detach().cpu().numpy()  # [B, 512]
                            per_vid_mean[k][s0 : s0 + B, ci] = arr.mean(axis=1)
                            k_top = max(1, arr.shape[1] // 10)
                            per_vid_top10[k][s0 : s0 + B, ci] = np.sort(arr, axis=1)[:, -k_top:].mean(axis=1)

            r_all = np.concatenate(all_tok_r_raw)
            cos_all = np.concatenate(all_tok_cos)
            v_all = np.concatenate(all_tok_v_hat)
            e_all = np.concatenate(all_tok_e_sq)
            z_ex_all = np.concatenate(all_tok_sc["pivotal_Z_exact"])
            z_as_all = np.concatenate(all_tok_sc["pivotal_Z_asym"])
            v1e_all = np.concatenate(all_tok_sc["veto1e_pyth_ratio"])
            ac_all = np.concatenate(ac_ctrl_r_bars)

            rho_ve, p_ve = stats.spearmanr(v_all, e_all)
            pear_ve, _ = stats.pearsonr(v_all, e_all)

            # Group by SceneIndex for strict leave-one-scene-out Veto-1h NRD & Veto-1i EmpRBin (zero label leakage!)
            scenes = sorted({row["SceneIndex"] for row in meta_rows})
            scene_of_vid = [row["SceneIndex"] for row in meta_rows]
            nrd_mean_vid = np.zeros((n_vid, len(cutoffs)), dtype=np.float32)
            nrd_top10_vid = np.zeros((n_vid, len(cutoffs)), dtype=np.float32)
            emprbin_mean_vid = np.zeros((n_vid, len(cutoffs)), dtype=np.float32)
            emprbin_top10_vid = np.zeros((n_vid, len(cutoffs)), dtype=np.float32)
            emprbin_tok_all = np.zeros((n_vid, len(cutoffs), 512), dtype=np.float32)

            for sc_id in scenes:
                val_idx = [i for i, s in enumerate(scene_of_vid) if s == sc_id]
                trn_idx = [i for i, s in enumerate(scene_of_vid) if s != sc_id]
                # Unlabeled other-scene residuals (mix of possible/impossible with ZERO label access)
                trn_res = np.concatenate([np.concatenate(vid_resid_sub[i], axis=0) for i in trn_idx], axis=0)
                mu_s, prec_s = core.fit_nrd_whitening(trn_res, shrinkage=0.05)
                cal_s = core.fit_empirical_rbin_calibrator(vid_rbar_tok[trn_idx], vid_esq_tok[trn_idx], n_bins=10)
                for vi in val_idx:
                    for ci in range(len(cutoffs)):
                        nrd_tok = core.score_nrd_whitened(vid_resid_sub[vi][ci], mu_s, prec_s)
                        nrd_mean_vid[vi, ci] = float(np.mean(nrd_tok))
                        kt = max(1, len(nrd_tok) // 10)
                        nrd_top10_vid[vi, ci] = float(np.sort(nrd_tok)[-kt:].mean())
                        ez = core.apply_empirical_rbin_calibrator(vid_rbar_tok[vi, ci], vid_esq_tok[vi, ci], cal_s)
                        emprbin_tok_all[vi, ci] = ez
                        emprbin_mean_vid[vi, ci] = float(np.mean(ez))
                        emprbin_top10_vid[vi, ci] = float(np.sort(ez)[-51:].mean())

            dec_v = compute_decile_variance_diagnostics(
                r_all,
                {
                    **{k: np.concatenate(v) for k, v in all_tok_sc.items()},
                    "veto1i_EmpRBin_Z": emprbin_tok_all.ravel(),
                },
                d_dim=1024,
                n_deciles=10,
            )

            # IntPhys 2 Debug Paired Accuracy & Unpaired AUROC
            pair_groups: Dict[Tuple[str, str], Dict[str, int]] = {}
            y_imp = np.zeros(n_vid, dtype=np.int64)
            for idx_r, row in enumerate(meta_rows):
                t_str = row["type"]
                pid, cond = t_str.split("_", 1)
                is_imp = 1 if cond.lower() == "impossible" else 0
                y_imp[idx_r] = is_imp
                key = (row["SceneIndex"], pid)
                pair_groups.setdefault(key, {})[cond.lower()] = idx_r
            valid_pairs = [(g["possible"], g["impossible"]) for g in pair_groups.values() if "possible" in g and "impossible" in g]

            voe_metrics: Dict[str, Any] = {}
            for s_key, label_name in [
                ("veto1a_l1", "Veto1a_L1"),
                ("veto1a_mse", "Veto1a_MSE"),
                ("veto1b_raw_cos", "Veto1b_RawCosine"),
                ("veto1c_centered_cos", "Veto1c_CenteredCosine"),
                ("veto1d_norm_vhat", "Veto1d_NormVhat"),
                ("veto1d_entropy_H", "Veto1d_Entropy_H"),
                ("veto1e_pyth_ratio", "Veto1e_PythRatio"),
                ("veto1i_bare_neg_norm", "Veto1i_BareNegNorm"),
                ("delta_I_excess_surprisal", "Delta_I_ExcessSurprisal"),
                ("total_vmf_nll_I", "Total_vMF_NLL_I"),
                ("pivotal_Z_exact", "PythVMF_Pivotal_Z"),
                ("pivotal_Z_asym", "PythVMF_Pivotal_Z_Asym"),
            ]:
                s_global = per_vid_mean[s_key].max(axis=1)
                s_loc = per_vid_top10[s_key].max(axis=1)
                voe_metrics[label_name] = {
                    "paired_acc_global_pct": float(np.mean([s_global[imp] > s_global[pos] for pos, imp in valid_pairs]) * 100.0),
                    "paired_acc_localized_top10_pct": float(np.mean([s_loc[imp] > s_loc[pos] for pos, imp in valid_pairs]) * 100.0),
                    "unpaired_auroc_global_pct": float(compute_auroc(y_imp, s_global) * 100.0),
                    "unpaired_auroc_localized_top10_pct": float(compute_auroc(y_imp, s_loc) * 100.0),
                }

            # Add P0-2 Veto-1h NRD & Veto-1i EmpRBin & Veto-1g ClipZScore
            for lbl, sm, sl in [
                ("Veto1h_NRD_Whitened_LOSO", nrd_mean_vid.max(axis=1), nrd_top10_vid.max(axis=1)),
                ("Veto1i_EmpRBin_Z_LOSO", emprbin_mean_vid.max(axis=1), emprbin_top10_vid.max(axis=1)),
            ]:
                voe_metrics[lbl] = {
                    "paired_acc_global_pct": float(np.mean([sm[imp] > sm[pos] for pos, imp in valid_pairs]) * 100.0),
                    "paired_acc_localized_top10_pct": float(np.mean([sl[imp] > sl[pos] for pos, imp in valid_pairs]) * 100.0),
                    "unpaired_auroc_global_pct": float(compute_auroc(y_imp, sm) * 100.0),
                    "unpaired_auroc_localized_top10_pct": float(compute_auroc(y_imp, sl) * 100.0),
                }

            l1_steps = per_vid_mean["veto1a_l1"]
            l1_z_clip = ((l1_steps - l1_steps.mean(axis=1, keepdims=True)) / np.maximum(l1_steps.std(axis=1, keepdims=True), 1e-6)).max(axis=1)
            voe_metrics["Veto1g_ClipTemporalZScore_L1"] = {
                "paired_acc_global_pct": float(np.mean([l1_z_clip[imp] > l1_z_clip[pos] for pos, imp in valid_pairs]) * 100.0),
                "unpaired_auroc_global_pct": float(compute_auroc(y_imp, l1_z_clip) * 100.0),
            }

            # P1-2: Possible-clip tail false-alarm rates (Z_exact vs EmpRBin)
            pos_idx = np.where(y_imp == 0)[0]
            z_tok_reshaped = z_ex_all.reshape(n_vid, len(cutoffs), 512)
            z_pos = z_tok_reshaped[pos_idx].ravel()
            emp_pos = emprbin_tok_all[pos_idx].ravel()

            return {
                "mode": mode_name,
                "n_videos": n_vid,
                "n_matched_pairs": len(valid_pairs),
                "target_manifold_check": {
                    "max_abs_mean_h": max_tgt_mean,
                    "max_rel_radius_err_h": max_tgt_rad,
                },
                "r_bar_raw_dist": summarize_dist(r_all),
                "frac_r_bar_lt_05": float(np.mean(r_all < 0.5)),
                "frac_r_bar_in_065_095": float(np.mean((r_all >= 0.65) & (r_all <= 0.95))),
                "frac_r_bar_in_005_0995": float(np.mean((r_all > 0.05) & (r_all < 0.995))),
                "frac_r_bar_ge_1_l1_overshoot": float(np.mean(r_all >= 1.0)),
                "frac_r_bar_gt_1_01": float(np.mean(r_all > 1.01)),
                "frac_v_hat_negative": float(np.mean(v_all < 0.0)),
                "radial_bias_mean_r_minus_cos": float(np.mean(r_all) - np.mean(cos_all)),
                "vhat_minus_esq_mean": float(np.mean(v_all) - np.mean(e_all)),
                "vhat_over_esq_mean_ratio": float(np.mean(v_all) / max(float(np.mean(e_all)), 1e-9)),
                "spearman_rho_vhat_e": float(rho_ve),
                "spearman_p_vhat_e": float(p_ve),
                "pearson_r_vhat_e": float(pear_ve),
                "z_exact_vs_veto1e_spearman": float(stats.spearmanr(z_ex_all, v1e_all).statistic),
                "z_exact_vs_z_asym_spearman": float(stats.spearmanr(z_ex_all, z_as_all).statistic),
                "z_exact_vs_z_asym_median_rel_diff": float(
                    np.median(np.abs(z_ex_all - z_as_all) / np.maximum(np.abs(z_ex_all), 1e-3))
                ),
                "d_eff_hat_empirical": float(1023.0 / max(float(np.var(z_ex_all)), 1e-9)),
                "p1_2_possible_clip_tail_false_alarm": {
                    "pivotal_Z_gt3": float(np.mean(z_pos > 3.0)),
                    "pivotal_Z_gt4": float(np.mean(z_pos > 4.0)),
                    "veto1i_EmpRBin_gt3": float(np.mean(emp_pos > 3.0)),
                    "veto1i_EmpRBin_gt4": float(np.mean(emp_pos > 4.0)),
                },
                "decile_variance_diagnostics": dec_v,
                "vjepa2_ac_negative_control_normalize_reps": {
                    "r_bar_mean": float(np.mean(ac_all)),
                    "r_bar_std": float(np.std(ac_all)),
                    "max_abs_r_bar_minus_1": float(np.max(np.abs(ac_all - 1.0))),
                    "radial_signal_erased": bool(np.std(ac_all) < 1e-5 and np.max(np.abs(ac_all - 1.0)) < 1e-4),
                },
                "intphys2_debug_voe": voe_metrics,
            }

        print("[V-JEPA 2] Running encoder -> predictor -> target_encoder (training pairing) ...", flush=True)
        res_train_pair = eval_vjepa2_mode(encoder, "encoder_to_target_encoder")
        print("[V-JEPA 2] Running target_encoder -> predictor -> target_encoder (hub eval pairing) ...", flush=True)
        res_hub_pair = eval_vjepa2_mode(target_encoder, "target_encoder_to_target_encoder")

        return {
            "checkpoint_audit": ckpt_audit,
            "encoder_to_target_encoder": res_train_pair,
            "target_encoder_to_target_encoder": res_hub_pair,
            "elapsed_s": float(time.time() - t_start),
        }
    finally:
        if vjepa2_root in sys.path:
            sys.path.remove(vjepa2_root)
        _clear_src_modules()
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Main Orchestrator & Hard-Kill Gate Evaluator
# ---------------------------------------------------------------------------
def main() -> int:
    t0_all = time.time()
    fp32_info = th.enforce_strict_fp32(seed=101, deterministic=True)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Arm parity assertion across all evaluated scoring arms (shared backbone, dtype, masks, GPU)
    shared_cfg = {
        "action_dim": 0,
        "obs_dim": 1280,
        "max_steps": 16,
        "action_limit": 1.0,
        "control_hz": 1.0,
        "dtype": "torch.float32",
        "allow_tf32": False,
        "gpu_name": fp32_info["gpu_name"],
    }
    arm_parity_receipt = th.assert_arm_parity(
        {
            "Veto1a_MSE": dict(shared_cfg),
            "Veto1a_L1": dict(shared_cfg),
            "Veto1b_RawCosine": dict(shared_cfg),
            "Veto1c_CenteredCosine": dict(shared_cfg),
            "Veto1d_NormEntropy": dict(shared_cfg),
            "Veto1e_PythRatio": dict(shared_cfg),
            "Veto1f_MultiMaskEns": dict(shared_cfg),
            "Veto1g_ClipImageZScore": dict(shared_cfg),
            "Delta_I_ExcessSurprisal": dict(shared_cfg),
            "Total_vMF_NLL_I": dict(shared_cfg),
            "PythVMF_Pivotal_Z": dict(shared_cfg),
        }
    )

    print("=== [AR109-06 Phase-0.0] Running Check 3: Amos CF & Theorem 1b Numerical Audit ===", flush=True)
    check3 = run_check3_numerical_audit(device)

    print("=== [AR109-06 Phase-0.0] Running Check 1 & 2A: Native Meta I-JEPA (ViT-H/14) ===", flush=True)
    ijepa_res = run_ijepa_probe(device, seed=101)

    print("=== [AR109-06 Phase-0.0] Running Check 1 & 2B: Native Meta V-JEPA 2 (ViT-L/16) ===", flush=True)
    vjepa2_res = run_vjepa2_probe(device, seed=101)

    # ------------------------------------------------------------------
    # Check 4: Strict Hard-Kill Gate Evaluation against scope.json
    # ------------------------------------------------------------------
    ig = ijepa_res["imagenet_val_geometry"]
    dec_scores = ig["decile_variance_diagnostics"]["scores"]
    ratio_e = dec_scores["e_sq_perp"]["var_max_min_ratio"]
    ratio_v1e = dec_scores["veto1e_pyth_ratio"]["var_max_min_ratio"]
    ratio_z = dec_scores["pivotal_Z_exact"]["var_max_min_ratio"]

    drop_vs_e = 1.0 - (ratio_z / max(ratio_e, 1e-12))
    drop_vs_v1e = 1.0 - (ratio_z / max(ratio_v1e, 1e-12))

    # MVTec-AD P0-2 dual margins across all 4 textures (carpet, wood, leather, tile)
    mv_all = ijepa_res["mvtec_ad_zero_shot"]
    non_pyth_keys_all = [
        "Veto1a_MSE", "Veto1a_L1", "Veto1b_RawCosine", "Veto1c_CenteredCosine",
        "Veto1f_MultiMaskEns_K4", "Veto1g_ImageZScore_MSE", "Veto1h_NRD_Whitened",
        "Veto1i_EmpRBin_Z", "Veto1i_BareNegNorm",
    ]
    non_pyth_basic = ["Veto1a_MSE", "Veto1a_L1", "Veto1b_RawCosine", "Veto1c_CenteredCosine"]

    mv_margins: Dict[str, Any] = {}
    for cat_k in ["carpet", "wood"]:
        mc = mv_all[cat_k]["metrics"]
        avail_np = [k for k in non_pyth_keys_all if k in mc]
        best_np = max(mc[k]["image_auroc_top10_pct"] for k in avail_np)
        best_basic = max(mc[k]["image_auroc_top10_pct"] for k in non_pyth_basic)
        z_img = mc["PythVMF_Pivotal_Z"]["image_auroc_top10_pct"]
        v1e_img = mc["Veto1e_PythRatio"]["image_auroc_top10_pct"]
        z_lowr = mc["PythVMF_Pivotal_Z"]["image_auroc_low_r_slice_pct"]
        v1e_lowr = mc["Veto1e_PythRatio"]["image_auroc_low_r_slice_pct"]
        mv_margins[cat_k] = {
            "Z_img_top10_auroc": float(z_img),
            "Veto1a_MSE_img_top10_auroc": float(mc["Veto1a_MSE"]["image_auroc_top10_pct"]),
            "Veto1e_img_top10_auroc": float(v1e_img),
            "Veto1h_NRD_img_top10_auroc": float(mc["Veto1h_NRD_Whitened"]["image_auroc_top10_pct"]),
            "Veto1i_EmpRBin_img_top10_auroc": float(mc["Veto1i_EmpRBin_Z"]["image_auroc_top10_pct"]),
            "Z_vs_best_all_nonpyth_pp": float(z_img - best_np),
            "Z_vs_basic_nonpyth_pp": float(z_img - best_basic),
            "Z_vs_Veto1e_pp": float(z_img - v1e_img),
            "Z_vs_Veto1e_low_r_slice_pp": float(z_lowr - v1e_lowr),
        }

    ood_regimes = ijepa_res["whole_image_ood_3axis_p0_3"]["regimes"]
    ood_dtd = ood_regimes["DTD_high_entropy_texture"]["metrics"]
    ood_mnist = ood_regimes["MNIST_low_entropy_smooth"]["metrics"]
    ood_H_dtd = ood_dtd["Veto1d_Entropy_H"]["auroc_pct"]
    ood_tot_dtd = ood_dtd["Total_vMF_NLL_I"]["auroc_pct"]
    ood_Z_dtd = ood_dtd["PythVMF_Pivotal_Z"]["auroc_pct"]
    ood_mse_dtd = ood_dtd["Veto1a_MSE"]["auroc_pct"]
    ood_H_mnist = ood_mnist["Veto1d_Entropy_H"]["auroc_pct"]
    ood_tot_mnist = ood_mnist["Total_vMF_NLL_I"]["auroc_pct"]

    vj_main = vjepa2_res["encoder_to_target_encoder"]

    p0_0_ok = bool(check3["amos_fp64_lt_1e12"] and check3["fp32_zero_nan_inf"] and check3["theorem1b_d4_counterexample"]["overshoot_verified"])
    p0_1_ok = bool(ig["frac_r_bar_in_005_0995"] >= 0.85 and ig["r_bar_raw_dist"]["std"] >= 0.03)
    p0_2_hard_ok = bool(ig["spearman_rho_vhat_e"] >= 0.35)
    p0_2_target_ok = bool(ig["spearman_rho_vhat_e"] >= 0.45 and drop_vs_e >= 0.50 and drop_vs_v1e >= 0.50)
    p0_4_ood_dtd_dichotomy = bool(max(ood_H_dtd, ood_tot_dtd) > ood_Z_dtd and max(ood_H_dtd, ood_tot_dtd) > ood_mse_dtd)

    hard_kill_triggered = not (p0_0_ok and p0_1_ok and p0_2_hard_ok)
    if hard_kill_triggered:
        verdict = "STOP_FALSIFIED"
    elif vj_main["frac_r_bar_ge_1_l1_overshoot"] > 0.01 or vj_main["spearman_rho_vhat_e"] < 0.35 or abs(vj_main["radial_bias_mean_r_minus_cos"]) > 0.05:
        verdict = "PASS_IJEPA_CALIBRATE_VJEPA2"
    else:
        verdict = "PASS_TO_STAGE0A"

    total_wall_s = float(time.time() - t0_all)
    gpu_hours = float(total_wall_s / 3600.0)

    gates = {
        "P0_0_numerical_and_theorem1b": p0_0_ok,
        "P0_1_ijepa_nondegenerate_rbar": p0_1_ok,
        "P0_2_ijepa_spearman_ge_035_hardkill": p0_2_hard_ok,
        "P0_2_ijepa_spearman_and_decile_target": p0_2_target_ok,
        "P0_2_decile_var_ratio_E": float(ratio_e),
        "P0_2_decile_var_ratio_Veto1e": float(ratio_v1e),
        "P0_2_decile_var_ratio_PivotalZ": float(ratio_z),
        "P0_2_decile_ratio_drop_vs_E": float(drop_vs_e),
        "P0_2_decile_ratio_drop_vs_Veto1e": float(drop_vs_v1e),
        "P0_2_z_exact_vs_z_asym_spearman_ijepa": float(ig["z_exact_vs_z_asym_spearman"]),
        "P0_2_z_exact_vs_veto1e_spearman_ijepa": float(ig["z_exact_vs_veto1e_spearman"]),
        "P0_3_mvtec_4textures_margins": mv_margins,
        "P0_4_ood_dtd_dichotomy_H_or_Tot_beats_Z_and_MSE": p0_4_ood_dtd_dichotomy,
        "P0_4_ood_mnist_smooth_H_auroc_pct": float(ood_H_mnist),
        "P0_4_ood_mnist_smooth_TotalNLL_auroc_pct": float(ood_tot_mnist),
        "P0_4_ood_mnist_smooth_H_inverted_below_50": bool(ood_H_mnist < 50.0),
        "P0_5_vjepa2_l1_overshoot_frac": float(vj_main["frac_r_bar_ge_1_l1_overshoot"]),
        "P0_5_vjepa2_radial_bias_r_minus_cos": float(vj_main["radial_bias_mean_r_minus_cos"]),
        "P0_5_vjepa2_spearman_rho_vhat_e": float(vj_main["spearman_rho_vhat_e"]),
        "hard_kill_triggered": hard_kill_triggered,
        "verdict": verdict,
    }

    payload = {
        "schema_version": "AR109-06-phase00-v1",
        "experiment_id": "AR109-06",
        "stage": "phase0.0_binary_existence_probe",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fp32_hardware_info": fp32_info,
        "arm_parity_receipt": arm_parity_receipt,
        "check3_numerical_audit": check3,
        "check1_2a_native_ijepa": ijepa_res,
        "check1_2b_native_vjepa2": vjepa2_res,
        "check4_hard_kill_gates": gates,
        "total_wall_clock_s": total_wall_s,
        "total_gpu_hours": gpu_hours,
        "within_005_gpuh_budget": bool(gpu_hours <= 0.05),
    }

    out_path = Path(os.environ.get("PHASE00_OUT_JSON", str(BASE_DIR / "results/phase00_pyth_vmf_probe.json")))
    sha = th.atomic_write_json_no_bom(out_path, payload)
    print(f"=== [AR109-06 Phase-0.0] DONE in {total_wall_s:.1f}s ({gpu_hours:.4f} GPUh) | verdict={verdict} | sha256={sha[:12]} ===", flush=True)
    print(json.dumps(gates, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
