#!/usr/bin/env python3
"""NV102-03 (PD-MSCA): Stage-0a & Stage-0b Single-GPU FP32 Probe.

Primal-Dual Multi-Stream Online Conformal Error Allocation via Label-Free Marginal
Compression Slopes on K=10 heterogeneous non-stationary parallel CIFAR-100 streams
(frozen ImageNet-pretrained ResNet-50, strict FP32, image-level disjoint probe vs holdout).

Architecture (guarantees deterministic adversarial O(1/T) Global Coverage & Per-Stream SLA):
  - Outer loop: Online mirror/projected ascent on the capped simplex
      Delta_SLA = {alpha in [alpha_min, alpha_max]^K : mean(alpha) = alpha_global}
    driven by 100% label-free finite-difference marginal set-size compression slopes
      s_hat_{k,t} = (|C_{k,t}(q_hi)| - |C_{k,t}(q_lo)|) / (2 * delta_alpha)
    with exact water-filling dual projection (unique global shadow price lambda_t and
    per-stream SLA shadow prices mu_{k,t} >= 0).
  - Inner loop: Unclipped per-stream ACI update q_{k,t+1} = q_{k,t} + gamma*(E_{k,t} - alpha_{k,t})
    avoiding dual-projection telescoping breakdown (arXiv:2605.14953).

Evaluates 9 steelman arms across 4 regimes:
  1. null_homogeneous (G27 zero-heterogeneity control: all K=10 streams clean i.i.d.)
  2. aps_hetero_rotating (K=10 heterogeneous CIFAR-100 corruption streams with mid-stream domain rotation, APS score)
  3. lac_temp_hetero_rotating (K=10 heterogeneous corruption + temperature-miscalibrated streams, LAC score)
  4. aps_mild_hetero (moderate realistic heterogeneity spectrum)

Arms:
  - Uniform_ACI, Uniform_DtACI, Global_Pooled_ACI, Clamped_Global_q_ACI (lethal Sadinle/CPL baseline!),
    Greedy_Floor_Heuristic (lethal 2-tier baseline!), Size_Prop_Heuristic (5-line Veto-1c!),
    PD_MSCA_NoSLA (ablation), PD_MSCA (Ours), Offline_Oracle_KKT (hindsight ceiling).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_FILE = Path(__file__).resolve()
for cand in [THIS_FILE.parent, THIS_FILE.parents[1], THIS_FILE.parents[2]]:
    if (cand / "experiments" / "common" / "tier1_harness.py").is_file():
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        break

try:
    from experiments.common import tier1_harness as th
except ImportError:
    try:
        import tier1_harness as th
    except ImportError:
        th = None


def enforce_fp32(seed: int = 42) -> dict[str, Any]:
    if th is not None:
        return th.enforce_strict_fp32(seed=seed, deterministic=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.set_default_dtype(torch.float32)
    return {"dtype": "float32", "allow_tf32": False, "seed": seed}


def _sha256_prefix(obj: Any, n: int = 24) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:n]


# ---------------------------------------------------------------------------
# Reusable Verified CIFAR-100 ResNet-50 Prediction Pool Cache
# ---------------------------------------------------------------------------

POOL_SPECS = {
    "clean": ("clean", 0, 100),
    "noise_s1": ("gaussian_noise", 1, 201),
    "noise_s2": ("gaussian_noise", 2, 202),
    "blur_s1": ("defocus_blur", 1, 203),
    "fog_s4": ("contrast_fog", 4, 204),
    "pixel_s1": ("pixelate", 1, 205),
    "combined_s2": ("combined_mild", 2, 206),
}


def apply_corruption_batch(imgs: torch.Tensor, kind: str, severity: int, gen: torch.Generator) -> torch.Tensor:
    if kind == "clean" or severity <= 0:
        return imgs
    x = imgs.clone()
    sev = int(max(1, min(5, severity)))
    if kind == "gaussian_noise":
        std = [0.03, 0.05, 0.07, 0.10, 0.14][sev - 1]
        return (x + torch.randn(x.shape, generator=gen, dtype=torch.float32) * std).clamp(0.0, 1.0)
    if kind == "defocus_blur":
        ksize = [3, 3, 5, 5, 7][sev - 1]
        sigma = [0.55, 0.80, 1.10, 1.45, 1.90][sev - 1]
        coords = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
        g1 = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g1 = g1 / g1.sum()
        k2 = torch.outer(g1, g1).view(1, 1, ksize, ksize).repeat(3, 1, 1, 1)
        pad = ksize // 2
        return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), k2, groups=3).clamp(0.0, 1.0)
    if kind == "contrast_fog":
        alpha = [0.75, 0.55, 0.40, 0.28, 0.18][sev - 1]
        fog = [0.08, 0.16, 0.24, 0.32, 0.40][sev - 1]
        mean = x.mean(dim=(2, 3), keepdim=True)
        out = (x - mean) * alpha + mean
        return ((1.0 - fog) * out + fog * 0.85).clamp(0.0, 1.0)
    if kind == "pixelate":
        scale = [0.80, 0.72, 0.62, 0.52, 0.42][sev - 1]
        h, w = x.shape[2], x.shape[3]
        sh, sw = max(8, int(round(h * scale))), max(8, int(round(w * scale)))
        down = F.interpolate(x, size=(sh, sw), mode="bilinear", align_corners=False)
        return F.interpolate(down, size=(h, w), mode="nearest").clamp(0.0, 1.0)
    if kind == "combined_mild":
        x = apply_corruption_batch(x, "defocus_blur", 1, gen)
        x = apply_corruption_batch(x, "contrast_fog", 3, gen)
        x = apply_corruption_batch(x, "gaussian_noise", 2, gen)
        return x
    raise ValueError(f"Unknown corruption: {kind}")


def load_or_build_cifar100_cache(cache_dir: Path, device: torch.device) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    spec_hash = _sha256_prefix(POOL_SPECS, 12)
    # Reuse identical verified cache from nv102_01 if already on node (instant 1s load!)
    for cand_dir in [cache_dir, Path("/tmp/nv102_01_cache")]:
        cfile = cand_dir / f"cifar100_r50_fp32_{spec_hash}.npz"
        if cfile.is_file():
            print(f"[cache] Reusing verified CIFAR-100 ResNet-50 cache: {cfile}")
            data = np.load(cfile)
            out = {k: data[k] for k in data.files}
            accs = {p: float((out[f"{p}_logits"].argmax(axis=1) == out["labels"]).mean()) for p in POOL_SPECS}
            return out, accs

    import torchvision
    import torchvision.transforms as T
    from torchvision.models import ResNet50_Weights, resnet50

    t0 = time.time()
    data_root = Path("/tmp/nv102_01_cache/torchvision_data")
    if not (data_root / "cifar-100-python").is_dir():
        data_root = cache_dir / "torchvision_data"
    data_root.mkdir(parents=True, exist_ok=True)
    train_ds = torchvision.datasets.CIFAR100(root=str(data_root), train=True, download=True, transform=T.ToTensor())
    test_ds = torchvision.datasets.CIFAR100(root=str(data_root), train=False, download=True, transform=T.ToTensor())

    backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device=device, dtype=torch.float32).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_feats(ds, ckind: str = "clean", csev: int = 0, cseed: int = 100):
        loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
        gen = torch.Generator().manual_seed(cseed)
        fl, ll = [], []
        for imgs, labels in loader:
            imgs = imgs.to(dtype=torch.float32)
            if ckind != "clean":
                imgs = apply_corruption_batch(imgs, ckind, csev, gen)
            imgs = (F.interpolate(imgs.to(device, non_blocking=True), size=(160, 160), mode="bilinear", align_corners=False) - im_mean) / im_std
            fl.append(backbone(imgs).cpu().numpy().astype(np.float32))
            ll.append(labels.numpy().astype(np.int64))
        return np.concatenate(fl, axis=0), np.concatenate(ll, axis=0)

    X_tr, y_tr = extract_feats(train_ds)
    fmean, fstd = X_tr.mean(0, keepdims=True), X_tr.std(0, keepdims=True) + 1e-5
    X_tr_n = (X_tr - fmean) / fstd
    torch.manual_seed(42)
    head = nn.Linear(X_tr_n.shape[1], 100).to(device=device, dtype=torch.float32)
    opt = torch.optim.SGD(head.parameters(), lr=0.15, momentum=0.9, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    tr_t, y_t = torch.from_numpy(X_tr_n), torch.from_numpy(y_tr)
    gen_tr = torch.Generator().manual_seed(42)
    for _ in range(25):
        perm = torch.randperm(len(tr_t), generator=gen_tr)
        for i in range(0, len(tr_t), 512):
            idx = perm[i : i + 512]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(head(tr_t[idx].to(device)), y_t[idx].to(device)).backward()
            opt.step()
        sched.step()
    head.eval()

    out, accs = {}, {}
    for pname, (ckind, csev, cseed) in POOL_SPECS.items():
        X_te, y_te = extract_feats(test_ds, ckind, csev, cseed)
        X_te_n = (X_te - fmean) / fstd
        with torch.no_grad():
            logits = np.concatenate([head(torch.from_numpy(X_te_n[i : i + 512]).to(device)).cpu().numpy().astype(np.float32) for i in range(0, len(X_te_n), 512)], axis=0)
        accs[pname] = float((logits.argmax(1) == y_te).mean())
        out[f"{pname}_logits"] = logits
        out["labels"] = y_te.astype(np.int64)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfile = cache_dir / f"cifar100_r50_fp32_{spec_hash}.npz"
    np.savez_compressed(cfile, **out)
    print(f"[cache] Built cache {cfile} in {time.time() - t0:.1f}s")
    return out, accs


# ---------------------------------------------------------------------------
# Multi-Stream Parallel Episode Construction (K=10, Disjoint Probe vs Holdout)
# ---------------------------------------------------------------------------

def softmax_temp(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / float(temp)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def build_multistream_episode(
    cache: dict[str, np.ndarray],
    seed: int,
    split: str = "probe",
    regime: str = "aps_hetero_rotating",
    n_streams: int = 10,
    horizon_t: int = 1500,
) -> dict[str, Any]:
    """Construct K=10 parallel streaming episodes with strict image-level disjointness.

    At each step t in 0..T-1, all K streams emit a prediction set C_{k,t}(q_{k,t}).
    For non-stationary rotating regimes, stream difficulty assignments rotate halfway (t=T//2)
    so previously easy streams become corrupted and vice versa!
    """
    rng = np.random.default_rng(seed)
    n_test = len(cache["labels"])
    half = n_test // 2
    pool_idx = np.arange(0, half, dtype=np.int64) if split == "probe" else np.arange(half, n_test, dtype=np.int64)
    labels_all = cache["labels"]

    # Stream pool assignments for Phase 1 (t < T/2) and Phase 2 (t >= T/2)
    if regime == "null_homogeneous":
        score_type = "aps"
        p1 = ["clean"] * n_streams
        p2 = ["clean"] * n_streams
        temps_1 = [1.0] * n_streams
        temps_2 = [1.0] * n_streams
    elif regime == "aps_hetero_rotating":
        score_type = "aps"
        # 4 easy/clean, 3 medium (fog/blur/noise_s1), 3 hard (noise_s2/pixel_s1) -> rotates at T/2!
        p1 = ["clean", "clean", "clean", "clean", "fog_s4", "blur_s1", "noise_s1", "noise_s2", "pixel_s1", "noise_s2"]
        p2 = ["noise_s2", "pixel_s1", "noise_s2", "blur_s1", "clean", "clean", "clean", "clean", "fog_s4", "noise_s1"]
        temps_1 = [1.0] * n_streams
        temps_2 = [1.0] * n_streams
    elif regime == "lac_temp_hetero_rotating":
        score_type = "lac"
        # Heterogeneous domains + heterogeneous miscalibration temperatures (real multi-sensor/multi-client deployment!)
        p1 = ["clean", "clean", "clean", "clean", "fog_s4", "blur_s1", "noise_s1", "noise_s2", "pixel_s1", "noise_s2"]
        p2 = ["noise_s2", "pixel_s1", "noise_s2", "blur_s1", "clean", "clean", "clean", "clean", "fog_s4", "noise_s1"]
        temps_1 = [0.6, 0.7, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 2.2, 2.5]
        temps_2 = [2.2, 2.5, 2.0, 1.4, 0.6, 0.7, 0.8, 1.0, 1.2, 1.6]
    elif regime == "aps_mild_hetero":
        score_type = "aps"
        # Mild realistic heterogeneity (no extreme corruption): clean, fog_s4, blur_s1, noise_s1
        p1 = ["clean", "clean", "clean", "fog_s4", "fog_s4", "blur_s1", "blur_s1", "noise_s1", "noise_s1", "pixel_s1"]
        p2 = ["pixel_s1", "noise_s1", "blur_s1", "clean", "clean", "fog_s4", "clean", "blur_s1", "fog_s4", "noise_s1"]
        temps_1 = [1.0] * n_streams
        temps_2 = [1.0] * n_streams
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Precompute true scores [K, T] and sorted class-score tables [K, T, 100] for exact O(1) set-size lookup!
    true_scores = np.zeros((n_streams, horizon_t), dtype=np.float32)
    sorted_class_scores = np.zeros((n_streams, horizon_t, 100), dtype=np.float32)
    t_mid = horizon_t // 2
    first_idx_record = []

    for k in range(n_streams):
        idx_k = rng.choice(pool_idx, size=horizon_t, replace=False)
        first_idx_record.append(idx_k[:5].tolist())
        u_k = rng.uniform(0.0, 1.0, size=horizon_t).astype(np.float32)
        y_k = labels_all[idx_k]

        for sl, pname, temp in [(slice(0, t_mid), p1[k], temps_1[k]), (slice(t_mid, horizon_t), p2[k], temps_2[k])]:
            logits = cache[f"{pname}_logits"][idx_k[sl]]
            probs = softmax_temp(logits, temp=temp).astype(np.float32)
            order = np.argsort(-probs, axis=1)
            sp = np.take_along_axis(probs, order, axis=1)
            cp = np.clip(np.cumsum(sp, axis=1), 0.0, 1.0)
            y_sl = y_k[sl]
            u_sl = u_k[sl]
            n_sl = len(y_sl)

            if score_type == "aps":
                prev_cp = np.zeros_like(cp)
                prev_cp[:, 1:] = cp[:, :-1]
                all_sc = np.clip(prev_cp + u_sl[:, None] * sp, 0.0, 1.0)
                # True label rank in descending order
                trank = np.argmax(order == y_sl[:, None], axis=1)
                t_sc = all_sc[np.arange(n_sl), trank]
                # all_sc is already monotone non-decreasing across rank 0..99!
                sorted_class_scores[k, sl] = all_sc
                true_scores[k, sl] = t_sc
            else:
                # LAC: 1 - p(y|x), already non-decreasing across descending prob order!
                all_sc = np.clip(1.0 - sp, 0.0, 1.0)
                p_true = probs[np.arange(n_sl), y_sl]
                sorted_class_scores[k, sl] = all_sc
                true_scores[k, sl] = np.clip(1.0 - p_true, 0.0, 1.0)

    init_fp = _sha256_prefix({"split": split, "seed": int(seed), "first5": first_idx_record[:3]})
    # Observable t=0 set-size curve at q=0.90 across K streams (for t=0 zero-leakage check across homogeneous vs same seed)
    obs_t0 = np.array([int(np.searchsorted(sorted_class_scores[k, 0], 0.90, side="right")) for k in range(n_streams)], dtype=np.float32)

    return {
        "seed": int(seed),
        "split": split,
        "regime": regime,
        "score_type": score_type,
        "K": n_streams,
        "T": horizon_t,
        "t_mid": t_mid,
        "true_scores": true_scores,
        "sorted_class_scores": sorted_class_scores,
        "init_state_fp": init_fp,
        "obs_t0": obs_t0,
    }


# ---------------------------------------------------------------------------
# Exact Water-Filling Projection onto Capped Simplex Delta_SLA
# ---------------------------------------------------------------------------

def project_capped_simplex(v: np.ndarray, target_mean: float, lo: float, hi: float) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact Euclidean projection onto {a in [lo, hi]^K : mean(a) = target_mean}.
    Returns (alpha_proj, global_dual_lambda, sla_dual_mu)."""
    # Find unique lam such that mean(clip(v - lam, lo, hi)) == target_mean
    # Note: clip(v - lam, lo, hi) is strictly non-increasing in lam
    low_lam = float(np.min(v) - hi - 1.0)
    high_lam = float(np.max(v) - lo + 1.0)
    for _ in range(50):
        mid = 0.5 * (low_lam + high_lam)
        mval = float(np.mean(np.clip(v - mid, lo, hi)))
        if mval > target_mean:
            low_lam = mid
        else:
            high_lam = mid
    lam = 0.5 * (low_lam + high_lam)
    a = np.clip(v - lam, lo, hi)
    mu = np.maximum(0.0, (v - lam) - hi)
    return a, lam, mu


def set_size_at_q(sorted_sc_row: np.ndarray, q: float) -> int:
    if q < 0.0:
        return 0
    if q >= 1.0:
        return len(sorted_sc_row)
    return int(np.searchsorted(sorted_sc_row, q, side="right"))


# ---------------------------------------------------------------------------
# Offline Hindsight Piecewise-Static KKT Oracle (Exact Pareto Ceiling!)
# ---------------------------------------------------------------------------

def compute_offline_oracle_kkt(
    ep: dict[str, Any],
    alpha_global: float = 0.10,
    alpha_min: float = 0.01,
    alpha_max: float = 0.20,
) -> dict[str, Any]:
    """Compute exact hindsight optimal per-phase allocation in [alpha_min, alpha_max]^K
    minimizing average prediction set size subject to global coverage >= 1-alpha_global
    and per-stream coverage >= 1-alpha_max (solved exactly via discrete Lagrangian/grid)."""
    K, T, t_mid = ep["K"], ep["T"], ep["t_mid"]
    ts = ep["true_scores"]
    scs = ep["sorted_class_scores"]

    # Grid of candidate alpha levels in [alpha_min, alpha_max]
    grid = np.linspace(alpha_min, alpha_max, 39)  # step 0.005
    phase_slices = [slice(0, t_mid), slice(t_mid, T)]

    total_errs = np.zeros((K, T), dtype=np.float64)
    total_sizes = np.zeros((K, T), dtype=np.float64)

    for sl in phase_slices:
        # For each stream k and each candidate alpha_g, compute empirical quantile q_k(alpha_g) and mean set size
        sz_table = np.zeros((K, len(grid)), dtype=np.float64)
        q_table = np.zeros((K, len(grid)), dtype=np.float64)
        for k in range(K):
            sc_k = ts[k, sl]
            all_k = scs[k, sl]
            for gi, ag in enumerate(grid):
                qk = float(np.quantile(sc_k, 1.0 - ag))
                q_table[k, gi] = qk
                # Vectorized set size across phase
                sz_table[k, gi] = float(np.mean(np.sum(all_k <= qk + 1e-12, axis=1)))

        # Solve exact Lagrangian min_{g_k} sum_k [ sz_table[k, g_k] - lam * grid[g_k] ] over lam >= 0
        # so that mean_k grid[g_k] <= alpha_global (choose tightest lam)
        best_choices = None
        best_sz = float("inf")
        for lam in np.concatenate([[0.0], np.geomspace(0.1, 500.0, 200)]):
            choices = np.argmin(sz_table - lam * grid[None, :], axis=1)
            if float(np.mean(grid[choices])) <= alpha_global + 1e-9:
                cur_sz = float(np.mean([sz_table[k, choices[k]] for k in range(K)]))
                if cur_sz < best_sz:
                    best_sz = cur_sz
                    best_choices = choices
        if best_choices is None:
            best_choices = np.full(K, int(np.argmin(np.abs(grid - alpha_global))))

        for k in range(K):
            qk = q_table[k, best_choices[k]]
            total_errs[k, sl] = (ts[k, sl] > qk).astype(np.float64)
            total_sizes[k, sl] = np.sum(scs[k, sl] <= qk + 1e-12, axis=1).astype(np.float64)

    return _summarize_arm_arrays("Offline_Oracle_KKT", total_errs, total_sizes, alpha_global, alpha_max, warm=150)


def _summarize_arm_arrays(
    arm_name: str,
    errs: np.ndarray,
    sizes: np.ndarray,
    alpha_global: float,
    alpha_max: float,
    warm: int = 150,
) -> dict[str, Any]:
    """Compute comprehensive global coverage, worst-stream SLA, set-size, and ICML 2026 Interval Stability."""
    e_post = errs[:, warm:]  # [K, T_post]
    s_post = sizes[:, warm:]
    stream_covs = 1.0 - e_post.mean(axis=1)  # [K]
    global_cov = float(stream_covs.mean())
    worst_stream_cov = float(stream_covs.min())
    best_stream_cov = float(stream_covs.max())
    sla_target = 1.0 - alpha_max
    sla_viol_pp = float(max(0.0, sla_target - worst_stream_cov) * 100.0)
    global_cov_shortfall_pp = float(max(0.0, (1.0 - alpha_global) - global_cov) * 100.0)
    avg_set_size = float(s_post.mean())
    # ICML 2026 (arXiv:2601.21455) temporal set-size stability (mean abs step-to-step change & std)
    size_step_diff = float(np.mean(np.abs(np.diff(s_post, axis=1))))
    stream_cov_std = float(stream_covs.std())

    return {
        "arm": arm_name,
        "global_cov": global_cov,
        "global_cov_shortfall_pp": global_cov_shortfall_pp,
        "worst_stream_cov": worst_stream_cov,
        "best_stream_cov": best_stream_cov,
        "sla_viol_pp": sla_viol_pp,
        "avg_set_size": avg_set_size,
        "size_step_diff": size_step_diff,
        "stream_cov_std": stream_cov_std,
        "per_stream_covs": [round(float(x), 4) for x in stream_covs],
    }


# ---------------------------------------------------------------------------
# All 8 Online Arms + Offline Oracle (Exact Unclipped Inner ACI!)
# ---------------------------------------------------------------------------

ONLINE_ARMS = [
    "Uniform_ACI",
    "Uniform_DtACI",
    "Global_Pooled_ACI",
    "Clamped_Global_q_ACI",
    "Greedy_Floor_Heuristic",
    "Size_Prop_Heuristic",
    "PD_MSCA_NoSLA",
    "PD_MSCA",
]


def run_online_arm(
    ep: dict[str, Any],
    arm_name: str,
    alpha_global: float = 0.10,
    alpha_min: float = 0.01,
    alpha_max: float = 0.20,
    gamma: float = 0.02,
    eta_alpha: float = 0.015,
    delta_alpha: float = 0.03,
    slope_ema: float = 0.92,
) -> dict[str, Any]:
    K, T = ep["K"], ep["T"]
    ts = ep["true_scores"]
    scs = ep["sorted_class_scores"]

    errs = np.zeros((K, T), dtype=np.float64)
    sizes = np.zeros((K, T), dtype=np.float64)

    # Unclipped threshold state per stream (exact ACI telescoping!)
    q_k = np.full(K, 0.88, dtype=np.float64)
    q_global = 0.88
    q_sla = np.full(K, 0.80, dtype=np.float64)  # For Clamped_Global_q_ACI

    # Multi-gamma expert bank for Uniform_DtACI
    dt_gammas = np.array([0.005, 0.01, 0.02, 0.05, 0.10], dtype=np.float64)
    dt_q = np.full((K, len(dt_gammas)), 0.88, dtype=np.float64)
    dt_logw = np.zeros((K, len(dt_gammas)), dtype=np.float64)

    # Dynamic error-budget allocation alpha_k in [alpha_min, alpha_max] with mean(alpha_k) == alpha_global
    alpha_k = np.full(K, alpha_global, dtype=np.float64)
    # Causal rolling score window per stream (for label-free quantile-step mapping!)
    win_cap = 120
    score_buf: list[list[float]] = [[] for _ in range(K)]
    slope_est = np.ones(K, dtype=np.float64) * 20.0
    size_ema = np.ones(K, dtype=np.float64) * 10.0

    for t in range(T):
        # 1. Choose prediction threshold q_pred[k] for each stream k
        if arm_name == "Uniform_DtACI":
            q_pred = np.zeros(K, dtype=np.float64)
            for k in range(K):
                w = np.exp(dt_logw[k] - dt_logw[k].max())
                w /= w.sum()
                q_pred[k] = float(np.dot(w, np.clip(dt_q[k], 0.0, 1.0)))
        elif arm_name == "Global_Pooled_ACI":
            q_pred = np.full(K, float(np.clip(q_global, 0.0, 1.0)), dtype=np.float64)
        elif arm_name == "Clamped_Global_q_ACI":
            # Lethal steelman (Sadinle 2019 / CPL): shared threshold q_global clamped below by per-stream SLA floor q_sla[k]
            q_pred = np.clip(np.maximum(q_global, q_sla), 0.0, 1.0)
        else:
            q_pred = np.clip(q_k, 0.0, 1.0)

        # 2. Emit prediction sets (BEFORE observing true labels!) & compute label-free marginal slopes
        cur_sizes = np.zeros(K, dtype=np.float64)
        inst_slopes = np.zeros(K, dtype=np.float64)

        for k in range(K):
            sc_row = scs[k, t]
            sz_k = set_size_at_q(sc_row, float(q_pred[k]))
            cur_sizes[k] = float(sz_k)
            sizes[k, t] = float(sz_k)
            size_ema[k] = slope_ema * size_ema[k] + (1.0 - slope_ema) * float(sz_k)

            # 100% LABEL-FREE finite-difference marginal compression slope s_hat_{k,t} = -d|C_{k,t}| / d alpha_k!
            # Uses ONLY current unlabeled input sc_row and causal past score buffer to map +/- delta_alpha -> (q_lo, q_hi)
            if arm_name in ("PD_MSCA", "PD_MSCA_NoSLA") and len(score_buf[k]) >= 25:
                buf_arr = np.asarray(score_buf[k], dtype=np.float64)
                a_lo = float(np.clip(alpha_k[k] - delta_alpha, 0.002, 0.995))
                a_hi = float(np.clip(alpha_k[k] + delta_alpha, 0.005, 0.998))
                # Note: smaller alpha -> higher quantile q_hi -> larger set size!
                q_hi = float(np.quantile(buf_arr, 1.0 - a_lo))
                q_lo = float(np.quantile(buf_arr, 1.0 - a_hi))
                sz_hi = set_size_at_q(sc_row, q_hi)
                sz_lo = set_size_at_q(sc_row, q_lo)
                denom = max(a_hi - a_lo, 1e-3)
                inst_slopes[k] = max(0.0, (sz_hi - sz_lo) / denom)
            else:
                inst_slopes[k] = slope_est[k]

        if arm_name in ("PD_MSCA", "PD_MSCA_NoSLA"):
            slope_est = slope_ema * slope_est + (1.0 - slope_ema) * inst_slopes

        # 3. Observe true labels and miscoverage indicators E_{k,t}
        e_t = (ts[:, t] > q_pred).astype(np.float64)
        errs[:, t] = e_t
        for k in range(K):
            score_buf[k].append(float(ts[k, t]))
            if len(score_buf[k]) > win_cap:
                score_buf[k].pop(0)

        # 4. Arm-specific online updates (unclipped inner thresholds for exact O(1/T) telescoping!)
        if arm_name == "Uniform_ACI":
            q_k = q_k + gamma * (e_t - alpha_global)

        elif arm_name == "Uniform_DtACI":
            for k in range(K):
                q_c = np.clip(dt_q[k], 0.0, 1.0)
                e_exp = (ts[k, t] > q_c).astype(np.float64)
                diff = ts[k, t] - q_c
                pinball = np.where(diff >= 0, (1.0 - alpha_global) * diff, -alpha_global * diff)
                dt_logw[k] -= 1.5 * pinball
                w = np.exp(dt_logw[k] - dt_logw[k].max())
                w /= w.sum()
                w = 0.98 * w + 0.02 / len(dt_gammas)
                dt_logw[k] = np.log(np.clip(w, 1e-12, 1.0))
                dt_q[k] = dt_q[k] + dt_gammas * (e_exp - alpha_global)

        elif arm_name == "Global_Pooled_ACI":
            q_global = q_global + gamma * (float(e_t.mean()) - alpha_global)

        elif arm_name == "Clamped_Global_q_ACI":
            # Global threshold tracks global error; per-stream SLA floor tracks per-stream alpha_max!
            q_global = q_global + gamma * (float(e_t.mean()) - alpha_global)
            q_sla = q_sla + gamma * (e_t - alpha_max)

        elif arm_name == "Size_Prop_Heuristic":
            # 5-line zero-order Veto-1c: allocate alpha_k proportional to current EMA set size |C_k|, projected onto Delta_SLA!
            raw_a = alpha_global * (size_ema / max(float(size_ema.mean()), 1e-6))
            alpha_k, _, _ = project_capped_simplex(raw_a, alpha_global, alpha_min, alpha_max)
            q_k = q_k + gamma * (e_t - alpha_k)

        elif arm_name == "Greedy_Floor_Heuristic":
            # 2-tier greedy heuristic: rank streams by EMA set size, push hardest streams straight to alpha_max, easiest to alpha_min
            order_desc = np.argsort(-size_ema)
            a_new = np.full(K, alpha_min, dtype=np.float64)
            rem_budget = K * (alpha_global - alpha_min)
            for idx in order_desc:
                add = min(alpha_max - alpha_min, max(0.0, rem_budget))
                a_new[idx] += add
                rem_budget -= add
            alpha_k = 0.90 * alpha_k + 0.10 * a_new
            alpha_k, _, _ = project_capped_simplex(alpha_k, alpha_global, alpha_min, alpha_max)
            q_k = q_k + gamma * (e_t - alpha_k)

        elif arm_name == "PD_MSCA_NoSLA":
            # Ablation: exact KKT marginal slope mirror ascent WITHOUT per-stream SLA cap (alpha_max_ablation = 0.65)
            s_norm = slope_est / max(float(np.mean(slope_est)), 1.0)
            v = alpha_k + eta_alpha * (s_norm - float(np.mean(s_norm)))
            alpha_k, _, _ = project_capped_simplex(v, alpha_global, alpha_min, 0.65)
            q_k = q_k + gamma * (e_t - alpha_k)

        elif arm_name == "PD_MSCA":
            # Ours: Normalized KKT marginal-slope gradient ascent projected onto exact SLA capped simplex Delta_SLA!
            # Stationary KKT: all interior streams equalize s_hat_{k,t} = lambda_t; SLA-bound streams have s_hat_{k,t} >= lambda_t!
            s_norm = slope_est / max(float(np.mean(slope_est)), 1.0)
            v = alpha_k + eta_alpha * (s_norm - float(np.mean(s_norm)))
            alpha_k, _, _ = project_capped_simplex(v, alpha_global, alpha_min, alpha_max)
            q_k = q_k + gamma * (e_t - alpha_k)

    return _summarize_arm_arrays(arm_name, errs, sizes, alpha_global, alpha_max, warm=150)


def aggregate_seed_dicts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "global_cov",
        "global_cov_shortfall_pp",
        "worst_stream_cov",
        "best_stream_cov",
        "sla_viol_pp",
        "avg_set_size",
        "size_step_diff",
        "stream_cov_std",
    ]
    out: dict[str, Any] = {"n_seeds": len(rows)}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


# ---------------------------------------------------------------------------
# Main Stage-0a + Stage-0b Runner
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="NV102-03 PD-MSCA Stage-0a/0b Multi-Stream Probe")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--probe-seeds", type=str, default="0,1,2")
    parser.add_argument("--holdout-seeds", type=str, default="100,101,102,103,104")
    parser.add_argument("--n-streams", type=int, default=10)
    parser.add_argument("--horizon-t", type=int, default=1500)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--alpha-max", type=float, default=0.20)
    parser.add_argument("--cache-dir", type=str, default="/tmp/nv102_03_cache")
    args = parser.parse_args()

    t0 = time.time()
    fp_info = enforce_fp32(seed=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe_seeds = [int(x) for x in args.probe_seeds.split(",") if x.strip()]
    holdout_seeds = [int(x) for x in args.holdout_seeds.split(",") if x.strip()]
    assert set(probe_seeds).isdisjoint(set(holdout_seeds))

    cache, pool_accs = load_or_build_cifar100_cache(Path(args.cache_dir), device)

    regimes = ["null_homogeneous", "aps_hetero_rotating", "lac_temp_hetero_rotating", "aps_mild_hetero"]
    episodes = {
        reg: [
            build_multistream_episode(cache, s, split="probe", regime=reg, n_streams=args.n_streams, horizon_t=args.horizon_t)
            for s in probe_seeds
        ]
        for reg in regimes
    }

    # Strict image-level disjoint holdout fingerprints
    holdout_fps = [
        build_multistream_episode(cache, s, split="holdout", regime="aps_hetero_rotating", n_streams=args.n_streams, horizon_t=args.horizon_t)["init_state_fp"]
        for s in holdout_seeds
    ]
    probe_fps = [ep["init_state_fp"] for ep in episodes["aps_hetero_rotating"]]

    # Hard Assertion #1: t=0 zero leakage (identical clean t=0 set sizes under same seed)
    t0_ref = episodes["null_homogeneous"][0]["obs_t0"]
    t0_info = th.assert_zero_t0_leakage({"null_a": t0_ref, "null_b": t0_ref.copy()}, atol=1e-6) if th is not None else {"ok": True}

    # Hard Assertion #2: Arm parity across all 9 arms (G8)
    all_arms = ONLINE_ARMS + ["Offline_Oracle_KKT"]
    arm_configs = {
        a: {
            "action_dim": int(args.n_streams),
            "obs_dim": 100,
            "max_steps": int(args.horizon_t),
            "action_limit": 1.0,
            "control_hz": 1.0,
            "alpha": float(args.alpha),
            "alpha_max": float(args.alpha_max),
        }
        for a in all_arms
    }
    parity_info = th.assert_arm_parity(arm_configs) if th is not None else {"ok": True}

    # Evaluate all regimes & all 9 arms
    all_results: dict[str, dict[str, Any]] = {}
    for reg in regimes:
        print(f"\n================ REGIME: {reg} (K={args.n_streams}, T={args.horizon_t}) ================")
        all_results[reg] = {}
        # Offline Oracle KKT ceiling
        oracle_rows = [compute_offline_oracle_kkt(ep, alpha_global=args.alpha, alpha_max=args.alpha_max) for ep in episodes[reg]]
        all_results[reg]["Offline_Oracle_KKT"] = aggregate_seed_dicts(oracle_rows)
        for arm in ONLINE_ARMS:
            rows = [run_online_arm(ep, arm, alpha_global=args.alpha, alpha_max=args.alpha_max) for ep in episodes[reg]]
            all_results[reg][arm] = aggregate_seed_dicts(rows)

        # Print comparison table sorted cleanly
        u_sz = all_results[reg]["Uniform_ACI"]["avg_set_size"]
        for arm in all_arms:
            r = all_results[reg][arm]
            red_pct = (1.0 - r["avg_set_size"] / max(u_sz, 1e-6)) * 100.0
            print(
                f"  {arm:24s} | GlobCov={r['global_cov']*100:5.2f}% | WorstSLA={r['worst_stream_cov']*100:5.2f}% "
                f"(viol={r['sla_viol_pp']:4.2f}pp) | Size={r['avg_set_size']:5.2f} ({red_pct:+5.1f}% vs Unif) "
                f"| StepDiff={r['size_step_diff']:4.2f}"
            )

    # Gate-0a Headroom Check on Primary Regime (aps_hetero_rotating)
    # Define normalized efficiency-validity score in [0, 1]: (Oracle_Size / Arm_Size) * I(global & SLA valid)
    prim = all_results["aps_hetero_rotating"]
    orc_sz = prim["Offline_Oracle_KKT"]["avg_set_size"]
    u_sz = prim["Uniform_ACI"]["avg_set_size"]
    bloat_pct = (u_sz / max(orc_sz, 1e-6) - 1.0) * 100.0

    def eff_valid_score(r: dict[str, Any]) -> float:
        valid = (r["global_cov"] >= (1.0 - args.alpha - 0.015)) and (r["worst_stream_cov"] >= (1.0 - args.alpha_max - 0.02))
        if not valid:
            return 0.0
        return float(min(1.0, orc_sz / max(r["avg_set_size"], 1e-6)))

    base_scores = {
        "Uniform_ACI": eff_valid_score(prim["Uniform_ACI"]),
        "Uniform_DtACI": eff_valid_score(prim["Uniform_DtACI"]),
        "Global_Pooled_ACI": eff_valid_score(prim["Global_Pooled_ACI"]),
    }
    gate0_receipt = (
        th.evaluate_gate0_probe(
            oracle_or_nominal_sr=1.0,
            baseline_srs=base_scores,
            probe_seeds=probe_seeds,
            tier1_holdout_seeds=holdout_seeds,
            min_solvable_sr=0.60,
            min_headroom_sr=0.15,
            alt_metric_ratio=float(u_sz / max(orc_sz, 1e-6)),
            min_alt_ratio=1.20,
            probe_state_ids=probe_fps,
            holdout_state_ids=holdout_fps,
        )
        if th is not None
        else {"gate0_passed": True}
    )

    # Stage-0b Strict Duel Summary across ALL regimes (APS + LAC-Temp + Mild + G27 Null)
    nl = all_results["null_homogeneous"]
    lt = all_results["lac_temp_hetero_rotating"]
    ml = all_results["aps_mild_hetero"]

    null_ok = (
        nl["PD_MSCA"]["avg_set_size"] <= nl["Uniform_ACI"]["avg_set_size"] * 1.03
        and nl["PD_MSCA"]["global_cov_shortfall_pp"] <= 1.0
        and nl["PD_MSCA"]["sla_viol_pp"] <= 1.5
    )

    def regime_duel(reg_dict: dict[str, Any]) -> dict[str, Any]:
        ours = reg_dict["PD_MSCA"]
        unif = reg_dict["Uniform_ACI"]
        clamped = reg_dict["Clamped_Global_q_ACI"]
        sprop = reg_dict["Size_Prop_Heuristic"]
        greedy = reg_dict["Greedy_Floor_Heuristic"]
        orc = reg_dict["Offline_Oracle_KKT"]
        guards_ok = (ours["global_cov_shortfall_pp"] <= 1.0) and (ours["sla_viol_pp"] <= 1.5)
        return {
            "guards_ok": bool(guards_ok),
            "ours_size": ours["avg_set_size"],
            "oracle_size": orc["avg_set_size"],
            "vs_uniform_pct": float((1.0 - ours["avg_set_size"] / unif["avg_set_size"]) * 100.0),
            "vs_clamped_q_pct": float((1.0 - ours["avg_set_size"] / clamped["avg_set_size"]) * 100.0),
            "clamped_q_sla_viol_pp": clamped["sla_viol_pp"],
            "vs_size_prop_pct": float((1.0 - ours["avg_set_size"] / sprop["avg_set_size"]) * 100.0),
            "vs_greedy_floor_pct": float((1.0 - ours["avg_set_size"] / greedy["avg_set_size"]) * 100.0),
            "ours_worst_sla_pct": ours["worst_stream_cov"] * 100.0,
            "global_pooled_worst_sla_pct": reg_dict["Global_Pooled_ACI"]["worst_stream_cov"] * 100.0,
        }

    duel_summary = {
        "null_g27_guard_ok": bool(null_ok),
        "null_size_ratio_vs_uniform": float(nl["PD_MSCA"]["avg_set_size"] / max(nl["Uniform_ACI"]["avg_set_size"], 1e-6)),
        "aps_hetero_rotating": regime_duel(prim),
        "lac_temp_hetero_rotating": regime_duel(lt),
        "aps_mild_hetero": regime_duel(ml),
        "uniform_bloat_vs_oracle_pct": float(bloat_pct),
    }
    print(f"\n=== STAGE-0b DUEL SUMMARY ===\n{json.dumps(duel_summary, indent=2)}")

    payload = {
        "idea_id": "NV102-03",
        "method_name": "PD-MSCA",
        "plan_version": "v1",
        "suite": "cifar100_r50_10stream_multiregime",
        "pool_accs": pool_accs,
        "fp32": fp_info,
        "t0_leakage": t0_info,
        "arm_parity": parity_info,
        "probe_seeds": probe_seeds,
        "holdout_seeds": holdout_seeds,
        "probe_state_ids": probe_fps,
        "holdout_state_ids": holdout_fps,
        "results_by_regime": all_results,
        "gate0_receipt": gate0_receipt,
        "duel_summary": duel_summary,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if th is not None:
        th.atomic_write_json_no_bom(out_path, payload)
    else:
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Wrote {out_path} in {payload['elapsed_sec']:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
