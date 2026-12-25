"""Core math, evaluation protocols, and attribution operators for AR105-04 (SED-TDA).

Incorporates all P0/P1 external-review upgrades:
  1. Dimension- and d_proj-invariant effective-rank mean eigenvalue:
       lam_eff(S) = tr(S^2) / tr(S)  (invariant to zero-padding / dead neurons / d >> N).
  2. Exact Coupled Rank-r Woodbury Anisotropic Inverse (retains S_{par,perp} coupling
     and strictly converges to exact TRAK as gamma -> 0, and to SED-GradDot as gamma -> inf):
       (S + g_par P_par + g P_perp)^{-1} = A^{-1} - A^{-1} V ( (g_par - g)^{-1} I_r + V^T A^{-1} V )^{-1} V^T A^{-1}
  3. Full Veto-1 Steelmen Roster:
     - Full DeGMatch: g' = (I - U_r U_r^T)(g - mu), r = C
     - Unsupervised Rank-C Woodbury (LoRIF 2601.21929 style): (U_C Lam_C U_C^T + g I)^{-1}
       at both zero-hyperparam g = lam_perp_eff and 7-point g sweep
     - Unsupervised Coupled SED-TRAK & SED-GradDot (using top-C SVD U_C, zero labels!)
     - 1-line P_perp-GradDot & 1-line Within-Class Score De-Meaning (ScoreClassDemean)
     - GlobalCenter-GradDot, ClassMeanSub-GradDot, GradCos, RelatIF, CC-TRAK, EK-FAC
  4. Collinearity-free CR-LDS(2), CR-LDS(1+k) (top-k competing classes for high-C),
     CR-LDS(C), and Vary et al. (2611.19451) Corrected-LDS / CR-Corrected-LDS,
     with strict zero-variance guard eliminating floating-point dust on 0-Bit Class-Ind.

Strict FP32 (allow_tf32=False), zero test-label leakage (G29), zero extra hyperparameters.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR, _THIS_DIR.parent / "common", _THIS_DIR.parent.parent / "experiments" / "common"]:
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
try:
    import tier1_harness  # type: ignore
except ImportError:
    tier1_harness = None  # type: ignore

DEFAULT_GAMMA_REL_GRID: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 5e-2, 0.2, 1.0, 5.0)
PRACTICAL_GAMMA_REL: float = 0.2


def setup_strict_fp32(seed: int = 0) -> Dict[str, Any]:
    """Enforce strict FP32 (allow_tf32=False, cudnn.allow_tf32=False) and seed RNGs."""
    if tier1_harness is not None:
        info = tier1_harness.enforce_strict_fp32(seed=seed, deterministic=False)
    else:
        import random

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        info = {"seed": seed, "allow_tf32": False, "cudnn_allow_tf32": False}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    return info


def atomic_write_json(path: str | Path, payload: Dict[str, Any]) -> str:
    """Write UTF-8 JSON without BOM atomically."""
    if tier1_harness is not None:
        return tier1_harness.atomic_write_json_no_bom(path, payload)
    import hashlib
    import json
    import os

    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp.write_bytes(raw)
    os.replace(tmp, dst)
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Evaluation Metrics: Rand-LDS, CS-LDS, CR-LDS(2), CR-LDS(1+k), CR-LDS(C)
# ---------------------------------------------------------------------------
def _safe_spearman(x: np.ndarray, y: np.ndarray, zero_tol: float = 1e-10) -> float:
    """Spearman correlation returning exact 0.0 for constant/zero-variance vectors."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if np.std(x) <= zero_tol or np.std(y) <= zero_tol:
        return 0.0
    r = spearmanr(x, y).statistic
    if r is None or not np.isfinite(r):
        return 0.0
    return float(r)


def _ols_residual(vec: np.ndarray, X: np.ndarray, rel_zero_tol: float = 1e-10) -> Tuple[np.ndarray, bool]:
    """Project out column space of X via rank-revealing SVD OLS.

    Returns (residual, is_zero) with strict zero-variance guard (std < 1e-10 -> 0.0)
    so exact linear functions of class counts (0-Bit Class-Ind) produce exact 0.0.
    """
    v = np.asarray(vec, dtype=np.float64)
    v_centered = v - np.mean(v)
    orig_std = float(np.std(v_centered))
    if orig_std <= 1e-12:
        return np.zeros_like(v), True
    coef, _, _, _ = np.linalg.lstsq(X, v, rcond=1e-10)
    res = v - X @ coef
    res_std = float(np.std(res))
    if res_std <= 1e-10 or res_std <= rel_zero_tol * orig_std:
        return np.zeros_like(v), True
    return res, False


def _summarize_per_test(
    vals_01: np.ndarray,
    y_te: Optional[np.ndarray] = None,
    minority_classes: Optional[Sequence[int]] = None,
    majority_classes: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    v = np.asarray(vals_01, dtype=np.float64) * 100.0
    n = int(v.shape[0])
    out: Dict[str, Any] = {
        "mean_pp": float(np.mean(v)),
        "median_pp": float(np.median(v)),
        "se_pp": float(np.std(v, ddof=1) / math.sqrt(max(n, 1))) if n > 1 else 0.0,
        "std_pp": float(np.std(v, ddof=1)) if n > 1 else 0.0,
        "n_test": n,
    }
    if y_te is not None:
        y_arr = np.asarray(y_te)
        if minority_classes is not None:
            mask_min = np.isin(y_arr, list(minority_classes))
            if np.any(mask_min):
                vm = v[mask_min]
                out["minority_mean_pp"] = float(np.mean(vm))
                out["minority_se_pp"] = float(np.std(vm, ddof=1) / math.sqrt(max(len(vm), 1)))
        if majority_classes is not None:
            mask_maj = np.isin(y_arr, list(majority_classes))
            if np.any(mask_maj):
                vmaj = v[mask_maj]
                out["majority_mean_pp"] = float(np.mean(vmaj))
                out["majority_se_pp"] = float(np.std(vmaj, ddof=1) / math.sqrt(max(len(vmaj), 1)))
    return out


def compute_lds(
    scores_te_by_tr: np.ndarray,
    masks_k_by_tr: np.ndarray,
    targets_k_by_te: np.ndarray,
    y_te: Optional[np.ndarray] = None,
    minority_classes: Optional[Sequence[int]] = None,
    majority_classes: Optional[Sequence[int]] = None,
    return_per_test: bool = False,
) -> Dict[str, Any]:
    S = np.asarray(scores_te_by_tr, dtype=np.float64)
    M = np.asarray(masks_k_by_tr, dtype=np.float64)
    F = np.asarray(targets_k_by_te, dtype=np.float64)
    pred = M @ S.T
    n_te = F.shape[1]
    corrs = np.empty(n_te, dtype=np.float64)
    for j in range(n_te):
        corrs[j] = _safe_spearman(pred[:, j], F[:, j])
    res = _summarize_per_test(corrs, y_te, minority_classes, majority_classes)
    if return_per_test:
        res["per_test"] = corrs
    return res


def compute_cr_lds(
    scores_te_by_tr: np.ndarray,
    masks_k_by_tr: np.ndarray,
    targets_k_by_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    num_classes: int,
    mode: str = "cr2",
    top_competing_classes: Optional[np.ndarray] = None,
    minority_classes: Optional[Sequence[int]] = None,
    majority_classes: Optional[Sequence[int]] = None,
    return_per_test: bool = False,
) -> Dict[str, Any]:
    """Zero-retrain Retroactive Class-Residualized LDS with collinearity & zero-var guards.

    Modes:
      - 'cr2': regress out [1, N_{y_j}] (fixed subset size) or [1, N_{y_j}, N_tot] (variable size).
      - 'cr1k': CR-LDS(1+k) — regress out [1, N_{y_j}, N_{c_1^*}, ..., N_{c_k^*}] (+ N_tot if variable),
                where top_competing_classes [N_te, k] are the base model's top-k non-y_j classes.
                Scales cleanly to C=100/1000 when C > M_sub!
      - 'crc': regress out [1, N_0, ..., N_{C-1}] (only valid when K > C + 4).
    """
    S = np.asarray(scores_te_by_tr, dtype=np.float64)
    M = np.asarray(masks_k_by_tr, dtype=np.float64)
    F = np.asarray(targets_k_by_te, dtype=np.float64)
    y_tr_arr = np.asarray(y_tr, dtype=np.int64)
    y_te_arr = np.asarray(y_te, dtype=np.int64)
    K, _ = M.shape
    N_te = F.shape[1]

    class_counts = np.zeros((K, num_classes), dtype=np.float64)
    for c in range(num_classes):
        idx_c = (y_tr_arr == c)
        if np.any(idx_c):
            class_counts[:, c] = M[:, idx_c].sum(axis=1)
    n_tot = M.sum(axis=1)
    # P0 Fix: explicitly drop collinear N_tot under fixed-subset-size sampling
    has_var_size = bool(np.std(n_tot) > 1e-10)
    ones = np.ones(K, dtype=np.float64)

    pred = M @ S.T
    corrs = np.empty(N_te, dtype=np.float64)

    if mode == "crc":
        # Under fixed size, drop last class column to avoid exact sum-to-const collinearity
        cols = [ones, class_counts[:, :-1]] if not has_var_size else [ones, class_counts]
        X_all = np.column_stack(cols)
        for j in range(N_te):
            p_res, p_zero = _ols_residual(pred[:, j], X_all)
            f_res, f_zero = _ols_residual(F[:, j], X_all)
            corrs[j] = 0.0 if (p_zero or f_zero) else _safe_spearman(p_res, f_res)
    elif mode == "cr2":
        X_by_c: Dict[int, np.ndarray] = {}
        for c in range(num_classes):
            cols = [ones, class_counts[:, c], n_tot] if has_var_size else [ones, class_counts[:, c]]
            X_by_c[c] = np.column_stack(cols)
        for j in range(N_te):
            Xc = X_by_c[int(y_te_arr[j])]
            p_res, p_zero = _ols_residual(pred[:, j], Xc)
            f_res, f_zero = _ols_residual(F[:, j], Xc)
            corrs[j] = 0.0 if (p_zero or f_zero) else _safe_spearman(p_res, f_res)
    elif mode == "cr1k":
        assert top_competing_classes is not None, "cr1k requires top_competing_classes [N_te, k]"
        comp = np.asarray(top_competing_classes, dtype=np.int64)
        for j in range(N_te):
            col_list = [ones, class_counts[:, int(y_te_arr[j])]]
            for c_comp in comp[j]:
                if int(c_comp) != int(y_te_arr[j]) and 0 <= int(c_comp) < num_classes:
                    col_list.append(class_counts[:, int(c_comp)])
            if has_var_size:
                col_list.append(n_tot)
            Xj = np.column_stack(col_list)
            p_res, p_zero = _ols_residual(pred[:, j], Xj)
            f_res, f_zero = _ols_residual(F[:, j], Xj)
            corrs[j] = 0.0 if (p_zero or f_zero) else _safe_spearman(p_res, f_res)
    else:
        raise ValueError(f"Unknown CR-LDS mode: {mode}")

    res = _summarize_per_test(corrs, y_te_arr, minority_classes, majority_classes)
    res["has_variable_subset_size"] = has_var_size
    if return_per_test:
        res["per_test"] = corrs
    return res


def compute_vary_corrected_lds(
    scores_te_by_tr: np.ndarray,
    masks_k_by_tr: np.ndarray,
    targets_r_k_te: np.ndarray,
    y_tr: Optional[np.ndarray] = None,
    y_te: Optional[np.ndarray] = None,
    num_classes: Optional[int] = None,
    cr_mode: Optional[str] = None,
    min_reliability: float = 0.05,
) -> Dict[str, Any]:
    """Vary, Mousavi-Hosseini & Grosse (arXiv:2611.19451) noise-ceiling debiased LDS,
    optionally composed with CR-LDS(2) / CR-LDS(C) (CR-Corrected-LDS).
    """
    T_all = np.asarray(targets_r_k_te, dtype=np.float64)
    R, K, N_te = T_all.shape
    assert R >= 2
    S = np.asarray(scores_te_by_tr, dtype=np.float64)
    M = np.asarray(masks_k_by_tr, dtype=np.float64)
    pred = M @ S.T

    X_by_c = None
    X_all = None
    if cr_mode is not None:
        assert y_tr is not None and y_te is not None and num_classes is not None
        y_tr_arr = np.asarray(y_tr, dtype=np.int64)
        y_te_arr = np.asarray(y_te, dtype=np.int64)
        class_counts = np.zeros((K, num_classes), dtype=np.float64)
        for c in range(num_classes):
            idx_c = (y_tr_arr == c)
            if np.any(idx_c):
                class_counts[:, c] = M[:, idx_c].sum(axis=1)
        n_tot = M.sum(axis=1)
        has_var_size = bool(np.std(n_tot) > 1e-10)
        ones = np.ones(K, dtype=np.float64)
        if cr_mode == "cr2":
            X_by_c = {
                c: np.column_stack([ones, class_counts[:, c], n_tot] if has_var_size else [ones, class_counts[:, c]])
                for c in range(num_classes)
            }
        elif cr_mode == "crc":
            X_all = np.column_stack([ones, class_counts] if has_var_size else [ones, class_counts[:, :-1]])

    raw_corrs = np.empty(N_te, dtype=np.float64)
    corr_debiased = np.empty(N_te, dtype=np.float64)
    reliabilities = np.empty(N_te, dtype=np.float64)
    valid_mask = np.zeros(N_te, dtype=bool)

    for j in range(N_te):
        p_vec = pred[:, j]
        f_reps = T_all[:, :, j].copy()
        if cr_mode is not None:
            X = X_by_c[int(y_te_arr[j])] if cr_mode == "cr2" else X_all
            p_vec, p_zero = _ols_residual(p_vec, X)
            if p_zero:
                raw_corrs[j] = 0.0
                corr_debiased[j] = 0.0
                reliabilities[j] = 0.0
                continue
            for r_idx in range(R):
                f_reps[r_idx], _ = _ols_residual(f_reps[r_idx], X)

        f_mean = f_reps.mean(axis=0)
        raw_r = _safe_spearman(p_vec, f_mean)
        raw_corrs[j] = raw_r

        var_between = float(np.var(f_mean, ddof=1))
        var_within = float(np.mean(np.var(f_reps, axis=0, ddof=1)))
        sig_var = max(var_between - var_within / R, 0.0)
        rel = sig_var / max(var_between, 1e-14)
        reliabilities[j] = rel
        if rel >= min_reliability:
            valid_mask[j] = True
            corr_debiased[j] = float(np.clip(raw_r / math.sqrt(rel), -1.0, 1.0))
        else:
            corr_debiased[j] = raw_r

    out = _summarize_per_test(corr_debiased, y_te)
    out["raw_mean_pp"] = float(np.mean(raw_corrs) * 100.0)
    out["mean_reliability"] = float(np.mean(reliabilities))
    out["frac_valid_reliability"] = float(np.mean(valid_mask))
    if np.any(valid_mask):
        out["valid_only_mean_pp"] = float(np.mean(corr_debiased[valid_mask]) * 100.0)
    return out


def audit_mask_class_fluctuations(
    masks_k_by_tr: np.ndarray,
    y_tr: np.ndarray,
    num_classes: int,
) -> Dict[str, Any]:
    M = np.asarray(masks_k_by_tr, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.int64)
    K, N = M.shape
    subset_sizes = M.sum(axis=1)
    alpha = float(np.mean(subset_sizes) / N)
    per_class = []
    for c in range(num_classes):
        idx = (y == c)
        nc = int(idx.sum())
        if nc == 0:
            continue
        counts = M[:, idx].sum(axis=1)
        emp_std = float(np.std(counts, ddof=1))
        hg_std = math.sqrt(max(alpha * (1.0 - alpha) * nc * (N - nc) / max(N - 1, 1), 0.0))
        per_class.append({
            "class": c,
            "n_c": nc,
            "mean_count": float(np.mean(counts)),
            "emp_std": emp_std,
            "hypergeom_expected_std": hg_std,
            "ratio_emp_to_hg": float(emp_std / max(hg_std, 1e-12)),
        })
    max_std = max(x["emp_std"] for x in per_class)
    return {
        "n_subsets": int(K),
        "n_train": int(N),
        "alpha": alpha,
        "subset_size_min": int(subset_sizes.min()),
        "subset_size_max": int(subset_sizes.max()),
        "is_stratified": bool(max_std < 1e-9),
        "mean_emp_std": float(np.mean([x["emp_std"] for x in per_class])),
        "mean_hg_expected_std": float(np.mean([x["hypergeom_expected_std"] for x in per_class])),
        "per_class": per_class,
    }


def verify_g27_null(
    masks_k_by_tr: np.ndarray,
    targets_k_by_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    num_classes: int,
    seed: int = 0,
    is_stratified: bool = False,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    N_tr = masks_k_by_tr.shape[1]
    N_te = targets_k_by_te.shape[1]
    rand_scores = rng.standard_normal((N_te, N_tr)).astype(np.float64)
    res_raw = compute_lds(rand_scores, masks_k_by_tr, targets_k_by_te, y_te=y_te)
    out: Dict[str, Any] = {
        "seed": seed,
        "is_stratified": is_stratified,
        "lds_mean_pp": res_raw["mean_pp"],
        "lds_se_pp": res_raw["se_pp"],
        "lds_within_2pp": bool(abs(res_raw["mean_pp"]) <= 2.0),
    }
    if not is_stratified:
        res_cr2 = compute_cr_lds(rand_scores, masks_k_by_tr, targets_k_by_te, y_tr, y_te, num_classes, mode="cr2")
        out["cr2_mean_pp"] = res_cr2["mean_pp"]
        out["cr2_se_pp"] = res_cr2["se_pp"]
        out["cr2_within_2pp"] = bool(abs(res_cr2["mean_pp"]) <= 2.0)
        out["pass"] = bool(out["lds_within_2pp"] and out["cr2_within_2pp"])
    else:
        out["pass"] = bool(out["lds_within_2pp"])
    return out


def verify_g37_twin_split(
    scores_dict: Dict[str, np.ndarray],
    masks_k_by_tr: np.ndarray,
    targets_k_by_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    num_classes: int,
    mode: str = "lds",
) -> Dict[str, Any]:
    K = masks_k_by_tr.shape[0]
    half = K // 2
    idx_a = np.arange(0, half)
    idx_b = np.arange(half, 2 * half)
    arms_out = {}
    max_z = 0.0
    for name, S in scores_dict.items():
        if mode == "lds":
            ra = compute_lds(S, masks_k_by_tr[idx_a], targets_k_by_te[idx_a], y_te=y_te, return_per_test=True)
            rb = compute_lds(S, masks_k_by_tr[idx_b], targets_k_by_te[idx_b], y_te=y_te, return_per_test=True)
        else:
            ra = compute_cr_lds(S, masks_k_by_tr[idx_a], targets_k_by_te[idx_a], y_tr, y_te, num_classes, mode=mode, return_per_test=True)
            rb = compute_cr_lds(S, masks_k_by_tr[idx_b], targets_k_by_te[idx_b], y_tr, y_te, num_classes, mode=mode, return_per_test=True)
        diff_pp = float(ra["mean_pp"] - rb["mean_pp"])
        paired_diffs = (ra["per_test"] - rb["per_test"]) * 100.0
        se_paired = float(np.std(paired_diffs, ddof=1) / math.sqrt(max(len(paired_diffs), 1)))
        se_comb = math.sqrt(ra["se_pp"] ** 2 + rb["se_pp"] ** 2)
        se_ref = max(se_comb, se_paired, 1e-6)
        z = abs(diff_pp) / se_ref
        max_z = max(max_z, z)
        arms_out[name] = {
            "half_a_pp": ra["mean_pp"],
            "half_b_pp": rb["mean_pp"],
            "diff_pp": diff_pp,
            "se_comb_pp": se_comb,
            "z_score": float(z),
            "within_2se": bool(z <= 2.0),
        }
    n_within_2se = sum(1 for v in arms_out.values() if v["within_2se"])
    return {
        "mode": mode,
        "n_subsets_per_half": int(half),
        "n_arms": len(arms_out),
        "n_within_2se": int(n_within_2se),
        "frac_within_2se": float(n_within_2se / max(len(arms_out), 1)),
        "max_z_score": float(max_z),
        "pass": bool(max_z <= 2.5 and n_within_2se >= math.ceil(0.8 * len(arms_out))),
        "arms": arms_out,
    }


def evaluate_cr_fidelity(
    cr_means_by_arm: Dict[str, float],
    cs_means_by_arm: Dict[str, float],
) -> Dict[str, Any]:
    keys = sorted(set(cr_means_by_arm.keys()) & set(cs_means_by_arm.keys()))
    a = np.array([cr_means_by_arm[k] for k in keys], dtype=np.float64)
    b = np.array([cs_means_by_arm[k] for k in keys], dtype=np.float64)
    diffs = np.abs(a - b)
    rho = _safe_spearman(a, b)
    pear = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else 0.0
    return {
        "n_arms": len(keys),
        "spearman_r": rho,
        "pearson_r": pear,
        "mae_pp": float(np.mean(diffs)),
        "max_abs_err_pp": float(np.max(diffs)),
        "per_arm_err_pp": {k: float(cr_means_by_arm[k] - cs_means_by_arm[k]) for k in keys},
    }


# ---------------------------------------------------------------------------
# 2. Spectral Helpers (P0 Dimension-Invariant Effective Eigenvalue)
# ---------------------------------------------------------------------------
def _effective_mean_eig_from_gram(S: np.ndarray) -> Tuple[float, float, float]:
    """Return (lam_eff = tr(S^2)/tr(S), tr(S), tr(S^2)) — strictly invariant to ambient d & zero-padding!"""
    tr1 = float(np.trace(S))
    tr2 = float(np.sum(S * S))
    lam_eff = tr2 / max(tr1, 1e-14)
    return lam_eff, tr1, tr2


def _effective_mean_eig_from_matrix(Z: np.ndarray) -> Tuple[float, float, float]:
    """Compute tr(S^2)/tr(S) for S = Z^T Z using whichever of Z^T Z or Z Z^T is smaller."""
    N, d = Z.shape
    if d <= N:
        return _effective_mean_eig_from_gram(Z.T @ Z)
    else:
        return _effective_mean_eig_from_gram(Z @ Z.T)


def score_0bit_class_indicator(y_tr: np.ndarray, y_te: np.ndarray, num_classes: int) -> np.ndarray:
    y_tr_arr = np.asarray(y_tr, dtype=np.int64)
    y_te_arr = np.asarray(y_te, dtype=np.int64)
    same = (y_te_arr[:, None] == y_tr_arr[None, :]).astype(np.float64)
    return same - (1.0 / max(num_classes - 1, 1)) * (1.0 - same)


def score_0feat_class_residual(y_tr: np.ndarray, y_te: np.ndarray, q_tr: np.ndarray, num_classes: int) -> np.ndarray:
    base = score_0bit_class_indicator(y_tr, y_te, num_classes)
    return base * np.asarray(q_tr, dtype=np.float64)[None, :]


def apply_score_class_demean(scores_te_by_tr: np.ndarray, y_tr: np.ndarray, num_classes: int) -> np.ndarray:
    """1-line Veto-1: Within-class score de-meaning tilde_tau_{ji} = tau_{ji} - mean_{i': y_{i'}=y_i} tau_{ji'}.
    Strictly G29 clean (training labels only).
    """
    S = np.asarray(scores_te_by_tr, dtype=np.float64).copy()
    y = np.asarray(y_tr, dtype=np.int64)
    for c in range(num_classes):
        idx = (y == c)
        if np.any(idx):
            S[:, idx] -= S[:, idx].mean(axis=1, keepdims=True)
    return S


def compute_class_centroid_basis(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    num_classes: int,
    rank_tol: float = 1e-8,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Orthonormal rank-r basis V (d x r) of training class-mean subspace + P0 effective-rank spectrum.

    STRICT G29: uses ONLY training matrix Z_tr and training labels y_tr. Zero test data.
    Uses dimension- and d_proj-invariant effective-rank mean eigenvalue:
      lam_eff(S_perp) = tr(S_perp^2) / tr(S_perp), lam_eff(S_par) = tr(S_par^2) / tr(S_par).
    """
    Z = np.asarray(Z_tr, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.int64)
    N, d = Z.shape
    means = []
    for c in range(num_classes):
        idx = (y == c)
        if np.any(idx):
            means.append(Z[idx].mean(axis=0))
    M = np.stack(means, axis=0)
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-14:
        return np.zeros((d, 0), dtype=np.float64), {
            "rank": 0, "lam_par_eff": 1.0, "lam_perp_eff": 1.0, "eig_ratio_eff": 1.0,
            "lam_par_raw_mean": 1.0, "lam_perp_raw_mean": 1.0, "eig_ratio_raw": 1.0, "energy_par_frac": 0.0,
        }
    keep = s > (rank_tol * s[0])
    V = Vt[keep].T.copy()  # [d, r]
    r = int(V.shape[1])

    Z_par = Z @ V
    Z_perp = Z - Z_par @ V.T
    lam_par_eff, tr_par, _ = _effective_mean_eig_from_matrix(Z_par)
    lam_perp_eff, tr_perp, _ = _effective_mean_eig_from_matrix(Z_perp)
    tr_tot = tr_par + tr_perp

    # Also log raw arithmetic mean (using min(d, N)) for diagnostic comparison against lam_eff
    d_eff = min(d, N)
    lam_par_raw = tr_par / max(r, 1)
    lam_perp_raw = tr_perp / max(d_eff - r, 1)

    stats = {
        "rank": r,
        "d_ambient": int(d),
        "n_train": int(N),
        "tr_par": tr_par,
        "tr_perp": tr_perp,
        "energy_par_frac": float(tr_par / max(tr_tot, 1e-14)),
        "lam_par_eff": float(lam_par_eff),
        "lam_perp_eff": float(lam_perp_eff),
        "eig_ratio_eff": float(lam_par_eff / max(lam_perp_eff, 1e-14)),
        "lam_par_raw_mean": float(lam_par_raw),
        "lam_perp_raw_mean": float(lam_perp_raw),
        "eig_ratio_raw": float(lam_par_raw / max(lam_perp_raw, 1e-14)),
        # Effective rank (participation ratio) of S_perp: tr(S_perp)^2 / tr(S_perp^2)
        "effective_rank_perp": float(tr_perp / max(lam_perp_eff, 1e-14)),
    }
    return V, stats


def compute_unsupervised_svd_basis(
    Z_tr: np.ndarray,
    rank: int,
    center: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Unsupervised top-r right singular vectors U_r (d x r) & eigenvalues lam_r of Z_tr."""
    Z = np.asarray(Z_tr, dtype=np.float64)
    if center:
        Z = Z - Z.mean(axis=0, keepdims=True)
    N, d = Z.shape
    r = min(int(rank), min(N, d) - 1)
    if r <= 0:
        return np.zeros((d, 0), dtype=np.float64), np.zeros(0, dtype=np.float64), {"rank": 0, "eig_ratio_eff": 1.0}
    if d <= N:
        S = Z.T @ Z
        evals, evecs = np.linalg.eigh(S)
        lam_top = np.maximum(evals[-r:][::-1], 0.0).copy()
        V = evecs[:, -r:][:, ::-1].copy()
    else:
        G = Z @ Z.T
        evals, evecs = np.linalg.eigh(G)
        lam_top = np.maximum(evals[-r:][::-1], 0.0).copy()
        U_top = evecs[:, -r:][:, ::-1]
        s_top = np.sqrt(np.maximum(lam_top, 1e-14))
        V = (Z.T @ U_top) / s_top[None, :]
        V, _ = np.linalg.qr(V)

    Z_par = Z @ V
    Z_perp = Z - Z_par @ V.T
    lam_par_eff, tr_par, _ = _effective_mean_eig_from_matrix(Z_par)
    lam_perp_eff, tr_perp, _ = _effective_mean_eig_from_matrix(Z_perp)
    stats = {
        "rank": r,
        "lam_par_eff": float(lam_par_eff),
        "lam_perp_eff": float(lam_perp_eff),
        "eig_ratio_eff": float(lam_par_eff / max(lam_perp_eff, 1e-14)),
        "energy_par_frac": float(tr_par / max(tr_par + tr_perp, 1e-14)),
        "effective_rank_perp": float(tr_perp / max(lam_perp_eff, 1e-14)),
    }
    return V, lam_top, stats


# ---------------------------------------------------------------------------
# 3. Hessian-Free Veto-1 Family + SED-GradDot + Unsup-SED-GradDot + Full DeGMatch
# ---------------------------------------------------------------------------
def compute_hessian_free_family(
    G_tr: np.ndarray,
    G_te: np.ndarray,
    y_tr: np.ndarray,
    num_classes: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Compute complete Hessian-free Veto-1 roster + SED-GradDot (OURS) + Unsup-SED-GradDot."""
    Gtr = np.asarray(G_tr, dtype=np.float64)
    Gte = np.asarray(G_te, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.int64)
    eps = 1e-12

    out: Dict[str, np.ndarray] = {}

    # 1. GradDot
    dot = Gte @ Gtr.T
    out["GradDot"] = dot

    # 2. GradDot + 1-line Within-Class Score De-Meaning (P0 Veto-1!)
    out["GradDot-ScoreClassDemean"] = apply_score_class_demean(dot, y, num_classes)

    # 3. GradCos & RelatIF (2003.11630)
    norm_tr = np.linalg.norm(Gtr, axis=1) + eps
    norm_te = np.linalg.norm(Gte, axis=1) + eps
    out["RelatIF"] = dot / norm_tr[None, :]
    out["GradCos"] = (dot / norm_tr[None, :]) / norm_te[:, None]

    # 4. GlobalCenter-GradDot (1-line global centering)
    g_bar = Gtr.mean(axis=0, keepdims=True)
    Gtr_c = Gtr - g_bar
    Gte_c = Gte - g_bar
    out["GlobalCenter-GradDot"] = Gte_c @ Gtr_c.T

    # 5. Full DeGMatch (arXiv:2610.24963 P0 Veto-1: g' = (I - U_r U_r^T)(g - mu), r = C!)
    U_deg, _, deg_stats = compute_unsupervised_svd_basis(Gtr_c, rank=num_classes, center=False)
    Gtr_deg = Gtr_c - (Gtr_c @ U_deg) @ U_deg.T
    Gte_deg = Gte_c - (Gte_c @ U_deg) @ U_deg.T
    out["DeGMatch-Full"] = Gte_deg @ Gtr_deg.T

    # 6. ClassMeanSub-GradDot (1-line per-class mean subtraction on train only, G29)
    Gtr_csub = Gtr.copy()
    for c in range(num_classes):
        idx = (y == c)
        if np.any(idx):
            Gtr_csub[idx] -= Gtr[idx].mean(axis=0, keepdims=True)
    out["ClassMeanSub-GradDot"] = Gte @ Gtr_csub.T

    # 7. SED-GradDot (OURS: P0 effective-rank ratio lam_perp_eff / lam_par_eff, 0-inv, 0-param, G29)
    V_cls, cls_stats = compute_class_centroid_basis(Gtr, y, num_classes)
    Gtr_par = Gtr @ V_cls
    Gte_par = Gte @ V_cls
    Gtr_perp = Gtr - Gtr_par @ V_cls.T
    Gte_perp = Gte - Gte_par @ V_cls.T
    w_par_eff = cls_stats["lam_perp_eff"] / max(cls_stats["lam_par_eff"], 1e-14)
    out["SED-GradDot"] = w_par_eff * (Gte_par @ Gtr_par.T) + (Gte_perp @ Gtr_perp.T)

    # 8. 1-Line Pure Projection P_perp-GradDot (P0 Veto-1!)
    out["P_perp-GradDot"] = Gte_perp @ Gtr_perp.T

    # 9. Unsupervised Top-r SVD Scale-Equalized GradDot (Zero-Label Upgrade Candidate!)
    r_cls = max(int(cls_stats["rank"]), 1)
    U_up, lam_up, up_stats = compute_unsupervised_svd_basis(Gtr, rank=r_cls, center=False)
    Gtr_up = Gtr @ U_up
    Gte_up = Gte @ U_up
    Gtr_uperp = Gtr - Gtr_up @ U_up.T
    Gte_uperp = Gte - Gte_up @ U_up.T
    w_up_eff = up_stats["lam_perp_eff"] / max(up_stats["lam_par_eff"], 1e-14)
    out["UnsupSVD-GradDot"] = w_up_eff * (Gte_up @ Gtr_up.T) + (Gte_uperp @ Gtr_uperp.T)

    # 10. Unsupervised Rank-C Woodbury LoRIF-style (0 full inv, 0 labels, closed-form g = lam_perp_eff!)
    # (U_C Lam_C U_C^T + g I)^{-1} = (1/g) [ I - U_C diag(lam_k / (lam_k + g)) U_C^T ]
    g_eff_up = max(up_stats["lam_perp_eff"], 1e-14)
    shrink_up = lam_up / (lam_up + g_eff_up)
    # Multiply by g_eff_up (positive scalar, preserves Spearman rank)
    out["LoRIF-Woodbury-HF(eff)"] = dot - ((Gte_up * shrink_up[None, :]) @ Gtr_up.T)

    meta = {
        "sed_graddot_spectral": cls_stats,
        "unsup_svd_spectral": up_stats,
        "degmatch_spectral": deg_stats,
        "w_par_sed_eff": float(w_par_eff),
        "w_par_unsup_eff": float(w_up_eff),
    }
    return out, meta


# ---------------------------------------------------------------------------
# 4. Curvature-Preconditioned Family: Exact Coupled Woodbury SED-TRAK + LoRIF + TRAK
# ---------------------------------------------------------------------------
def _coupled_woodbury_kernel(
    Pte_e: np.ndarray,
    Ptr_e: np.ndarray,
    evals_all: np.ndarray,
    evecs_all: np.ndarray,
    V: np.ndarray,
    gamma: float,
    gamma_par: float,
    base_trak_raw: np.ndarray,
) -> np.ndarray:
    """Exact Coupled Rank-r Woodbury Anisotropic Inverse (P0 Upgrade!):

      (S + g_par P_par + g P_perp)^{-1}
        = A^{-1} - A^{-1} V ( (g_par - g)^{-1} I_r + V^T A^{-1} V )^{-1} V^T A^{-1}
    where A = S + g I = U diag(evals + g) U^T.
    Retains full S_{par,perp} coupling and strictly converges to exact TRAK as g -> 0!
    """
    r = V.shape[1]
    dg = float(gamma_par - gamma)
    if r == 0 or abs(dg) <= 1e-14 * max(abs(gamma), 1.0):
        return base_trak_raw

    inv_all = 1.0 / np.maximum(evals_all + gamma, 1e-14)  # [d]
    # Rotate V into eigenbasis of S: VtU = V^T U [r, d]
    UtV = evecs_all.T @ V  # [d, r]
    Ainv_V_in_U = UtV * inv_all[:, None]  # [d, r]
    # M = (1/dg) I_r + V^T A^{-1} V  [r, r]
    VtAinvV = UtV.T @ Ainv_V_in_U
    M = VtAinvV + (1.0 / dg) * np.eye(r, dtype=np.float64)

    # W_te = Phi_te A^{-1} V = Pte_e @ Ainv_V_in_U  [N_te, r]
    # W_tr = Phi_tr A^{-1} V = Ptr_e @ Ainv_V_in_U  [N_tr, r]
    W_te = Pte_e @ Ainv_V_in_U
    W_tr = Ptr_e @ Ainv_V_in_U
    # Solve M X = W_tr^T -> correction = W_te @ X
    X = np.linalg.solve(M, W_tr.T)  # [r, N_tr]
    return base_trak_raw - (W_te @ X)


def compute_trak_and_sed_family(
    Phi_tr: np.ndarray,
    Phi_te: np.ndarray,
    y_tr: np.ndarray,
    q_tr: np.ndarray,
    num_classes: int,
    gamma_rel_grid: Sequence[float] = DEFAULT_GAMMA_REL_GRID,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Compute full 7-point damping sweep for:
      - Standard Isotropic TRAK (incl. 1-line ScoreClassDemean at g=0.2)
      - Coupled-SED-TRAK (OURS — exact Woodbury anisotropic inverse + lam_eff ratio!)
      - Block-SED-TRAK (ablation dropping S_{par,perp})
      - CC-TRAK (P_perp-only ablation)
      - Unsup-SED-TRAK (zero-label upgrade candidate: exact Woodbury on top-C unsupervised U_C!)
      - LoRIF-Woodbury (2601.21929 Veto-1: (U_C Lam_C U_C^T + g I)^{-1} at g=lam_perp_eff & 7-pt sweep)

    Dimension-invariant damping scale: gamma = gamma_rel * lam_all_eff, where
      lam_all_eff = tr(S^2) / tr(S) (strictly invariant to ambient d and d_proj!).
    """
    Ptr = np.asarray(Phi_tr, dtype=np.float64)
    Pte = np.asarray(Phi_te, dtype=np.float64)
    q = np.asarray(q_tr, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.int64)

    S_all = Ptr.T @ Ptr
    lam_all_eff, tr_all, _ = _effective_mean_eig_from_gram(S_all)
    evals_all, evecs_all = np.linalg.eigh(S_all)
    evals_all = np.maximum(evals_all, 0.0)
    Pte_e = Pte @ evecs_all
    Ptr_e = Ptr @ evecs_all
    raw_dot = Pte @ Ptr.T

    # Training-only supervised class-centroid basis V_cls (G29)
    V_cls, cls_stats = compute_class_centroid_basis(Ptr, y, num_classes)
    ratio_cls = float(cls_stats["eig_ratio_eff"])

    # Block-diagonal components (for CC-TRAK & Block-SED-TRAK ablation)
    Ptr_par = Ptr @ V_cls
    Pte_par = Pte @ V_cls
    Ptr_perp = Ptr - Ptr_par @ V_cls.T
    Pte_perp = Pte - Pte_par @ V_cls.T
    evals_par, evecs_par = np.linalg.eigh(Ptr_par.T @ Ptr_par)
    evals_par = np.maximum(evals_par, 0.0)
    Pte_par_e = Pte_par @ evecs_par
    Ptr_par_e = Ptr_par @ evecs_par
    evals_perp, evecs_perp = np.linalg.eigh(Ptr_perp.T @ Ptr_perp)
    evals_perp = np.maximum(evals_perp, 0.0)
    Pte_perp_e = Pte_perp @ evecs_perp
    Ptr_perp_e = Ptr_perp @ evecs_perp

    # Unsupervised top-r SVD basis U_C (for Unsup-SED-TRAK & LoRIF-Woodbury Veto-1!)
    r_cls = max(int(cls_stats["rank"]), 1)
    U_up, lam_up, up_stats = compute_unsupervised_svd_basis(Ptr, rank=r_cls, center=False)
    ratio_up = float(up_stats["eig_ratio_eff"])
    Pte_up = Pte @ U_up
    Ptr_up = Ptr @ U_up

    # Scale anchor: use lam_perp_eff (so gamma_rel=0.2..1.0 sits right in the practical within-class regime!)
    # Note: log both lam_perp_eff and lam_all_eff! Using lam_perp_eff as the shared anchor ensures
    # g_rel in {1e-4 .. 5.0} sweeps cleanly from underdamped (1e-4 * lam_perp_eff) to overdamped (5 * lam_perp_eff)
    # identically across all architectures regardless of class-spike height!
    gamma_anchor = float(cls_stats["lam_perp_eff"])

    out: Dict[str, np.ndarray] = {}

    # LoRIF-Woodbury zero-hyperparam closed-form g = lam_perp_eff (unsupervised!)
    g_lorif_eff = max(float(up_stats["lam_perp_eff"]), 1e-14)
    shrink_eff = lam_up / (lam_up + g_lorif_eff)
    out["LoRIF-Woodbury(eff)"] = (raw_dot - ((Pte_up * shrink_eff[None, :]) @ Ptr_up.T)) * q[None, :]

    for g_rel in gamma_rel_grid:
        g_str = f"{g_rel:g}"
        gamma = float(g_rel) * gamma_anchor

        # 1. Standard Isotropic TRAK
        inv_all = 1.0 / np.maximum(evals_all + gamma, 1e-14)
        k_trak_raw = (Pte_e * inv_all[None, :]) @ Ptr_e.T
        out[f"TRAK(g={g_str})"] = k_trak_raw * q[None, :]

        # 2. Coupled-SED-TRAK (OURS — exact rank-r Woodbury, P0 upgrade!)
        gamma_par = gamma * ratio_cls
        k_coupled = _coupled_woodbury_kernel(Pte_e, Ptr_e, evals_all, evecs_all, V_cls, gamma, gamma_par, k_trak_raw)
        out[f"Post-SED-TRAK(g={g_str})"] = k_coupled * q[None, :]

        # 3. Unsup-SED-TRAK (zero-label exact coupled Woodbury on top-C SVD U_C!)
        gamma_up_par = gamma * ratio_up
        k_unsup_coupled = _coupled_woodbury_kernel(Pte_e, Ptr_e, evals_all, evecs_all, U_up, gamma, gamma_up_par, k_trak_raw)
        out[f"Unsup-SED-TRAK(g={g_str})"] = k_unsup_coupled * q[None, :]

        # 4. LoRIF-Woodbury (2601.21929 Veto-1: rank-C Woodbury ONLY, no S_perp inverse)
        shrink_g = lam_up / (lam_up + gamma)
        out[f"LoRIF-Woodbury(g={g_str})"] = (raw_dot - ((Pte_up * shrink_g[None, :]) @ Ptr_up.T)) * q[None, :]

        # 5. Block-SED-TRAK & CC-TRAK ablations (at practical & key gammas)
        inv_perp = 1.0 / np.maximum(evals_perp + gamma, 1e-14)
        k_perp = (Pte_perp_e * inv_perp[None, :]) @ Ptr_perp_e.T
        out[f"CC-TRAK(g={g_str})"] = k_perp * q[None, :]
        if g_rel in (1e-2, 0.2, 1.0, 5.0):
            inv_par = 1.0 / np.maximum(evals_par + gamma_par, 1e-14)
            k_par = (Pte_par_e * inv_par[None, :]) @ Ptr_par_e.T
            out[f"Block-SED-TRAK(g={g_str})"] = (k_par + k_perp) * q[None, :]

    # 6. 1-line Within-Class Score De-Meaning on TRAK(g=0.2) & TRAK(g=1) (P0 Veto-1!)
    out["TRAK(g=0.2)-ScoreClassDemean"] = apply_score_class_demean(out["TRAK(g=0.2)"], y, num_classes)
    out["TRAK(g=1)-ScoreClassDemean"] = apply_score_class_demean(out["TRAK(g=1)"], y, num_classes)

    meta = {
        "gamma_anchor_lam_perp_eff": gamma_anchor,
        "lam_all_eff": lam_all_eff,
        "tr_all": tr_all,
        "cls_spectral": cls_stats,
        "unsup_spectral": up_stats,
        "gamma_rel_grid": [float(g) for g in gamma_rel_grid],
        "gamma_abs_grid": [float(g) * gamma_anchor for g in gamma_rel_grid],
    }
    return out, meta


def compute_pre_sed_trak_sweep(
    Phi_tr_par: np.ndarray,
    Phi_te_par: np.ndarray,
    Phi_tr_perp: np.ndarray,
    Phi_te_perp: np.ndarray,
    q_tr: np.ndarray,
    gamma_rel_grid: Sequence[float] = DEFAULT_GAMMA_REL_GRID,
    ref_gamma_anchor: Optional[float] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Compute Pre-SED-TRAK across the 7-point damping sweep with P0 coupled Woodbury
    on the exact [Phi_par | Phi_perp_jl] concatenated sketch (total dim = r + (d_proj - r) = d_proj!).

    WAIT — look how clean that is! Because Phi_par (r dims) and Phi_perp_jl (d_proj - r dims)
    are stacked into a SINGLE d_proj-dim vector [Phi_par, Phi_perp_jl], we can apply the EXACT
    Coupled Rank-r Woodbury Inverse (retaining the empirical cross-covariance S_{par, perp_jl}!)
    with V_canon = [I_r; 0]!! Zero cross-term dropped, identical total storage d_proj!
    """
    P_tr_par = np.asarray(Phi_tr_par, dtype=np.float64)
    P_te_par = np.asarray(Phi_te_par, dtype=np.float64)
    P_tr_perp = np.asarray(Phi_tr_perp, dtype=np.float64)
    P_te_perp = np.asarray(Phi_te_perp, dtype=np.float64)
    q = np.asarray(q_tr, dtype=np.float64)

    N, r = P_tr_par.shape
    d_perp = P_tr_perp.shape[1]
    d_total = r + d_perp

    lam_par_eff, tr_par, _ = _effective_mean_eig_from_gram(P_tr_par.T @ P_tr_par)
    lam_perp_eff, tr_perp, _ = _effective_mean_eig_from_gram(P_tr_perp.T @ P_tr_perp)
    ratio = lam_par_eff / max(lam_perp_eff, 1e-14)
    gamma_anchor = float(ref_gamma_anchor) if ref_gamma_anchor is not None else float(lam_perp_eff)

    # Concatenate into joint d_proj-dim representation [Phi_par, Phi_perp_jl]
    P_tr_joint = np.concatenate([P_tr_par, P_tr_perp], axis=1)
    P_te_joint = np.concatenate([P_te_par, P_te_perp], axis=1)
    S_joint = P_tr_joint.T @ P_tr_joint
    evals_j, evecs_j = np.linalg.eigh(S_joint)
    evals_j = np.maximum(evals_j, 0.0)
    Pte_e = P_te_joint @ evecs_j
    Ptr_e = P_tr_joint @ evecs_j

    # Canonical basis for the exact pre-projected parallel subspace: V_canon = [I_r; 0]
    V_canon = np.zeros((d_total, r), dtype=np.float64)
    V_canon[:r, :r] = np.eye(r, dtype=np.float64)

    out: Dict[str, np.ndarray] = {}
    for g_rel in gamma_rel_grid:
        g_str = f"{g_rel:g}"
        gamma = float(g_rel) * gamma_anchor
        gamma_par = gamma * ratio
        inv_j = 1.0 / np.maximum(evals_j + gamma, 1e-14)
        base_j = (Pte_e * inv_j[None, :]) @ Ptr_e.T
        k_pre = _coupled_woodbury_kernel(Pte_e, Ptr_e, evals_j, evecs_j, V_canon, gamma, gamma_par, base_j)
        out[f"Pre-SED-TRAK(g={g_str})"] = k_pre * q[None, :]

    # Pre-SED-GradDot (Hessian-free limit on exact pre-projected split!)
    w_par = lam_perp_eff / max(lam_par_eff, 1e-14)
    out["Pre-SED-GradDot"] = (w_par * (P_te_par @ P_tr_par.T) + (P_te_perp @ P_tr_perp.T)) * q[None, :]

    meta = {
        "r": int(r),
        "d_perp": int(d_perp),
        "d_total": int(d_total),
        "lam_par_eff": float(lam_par_eff),
        "lam_perp_eff": float(lam_perp_eff),
        "eig_ratio_eff": float(ratio),
        "gamma_anchor": gamma_anchor,
        "tr_par": tr_par,
        "tr_perp": tr_perp,
    }
    return out, meta


def compute_ekfac_lastlayer_scores(
    A_tr: np.ndarray,
    B_tr: np.ndarray,
    A_te: np.ndarray,
    B_te: np.ndarray,
    gamma_rel_grid: Sequence[float] = (1e-3, 1e-2, 0.1, 1.0),
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Exact EK-FAC (Grosse et al. arXiv:2308.03296) on linear classification head."""
    Atr = np.asarray(A_tr, dtype=np.float64)
    Btr = np.asarray(B_tr, dtype=np.float64)
    Ate = np.asarray(A_te, dtype=np.float64)
    Bte = np.asarray(B_te, dtype=np.float64)
    N = Atr.shape[0]

    cov_A = (Atr.T @ Atr) / N
    cov_B = (Btr.T @ Btr) / N
    _, U_A = np.linalg.eigh(cov_A)
    _, U_B = np.linalg.eigh(cov_B)

    Atr_r = Atr @ U_A
    Btr_r = Btr @ U_B
    Ate_r = Ate @ U_A
    Bte_r = Bte @ U_B

    S_diag = ((Btr_r ** 2).T @ (Atr_r ** 2)) / N
    s_flat = S_diag.reshape(-1)
    # Effective mean eigenvalue of EK-FAC diagonal too
    lam_s_eff = float(np.sum(s_flat ** 2) / max(np.sum(s_flat), 1e-14))

    Gtr_rot = (Btr_r[:, :, None] * Atr_r[:, None, :]).reshape(N, -1)
    Gte_rot = (Bte_r[:, :, None] * Ate_r[:, None, :]).reshape(Ate.shape[0], -1)

    out = {}
    for g_rel in gamma_rel_grid:
        gamma = float(g_rel) * max(lam_s_eff, 1e-12)
        inv_s = 1.0 / (s_flat + gamma)
        out[f"EK-FAC(g={g_rel:g})"] = (Gte_rot * inv_s[None, :]) @ Gtr_rot.T
    return out, {"lam_s_eff": lam_s_eff, "dim": int(s_flat.size)}


# ---------------------------------------------------------------------------
# 5. Sampling Utilities
# ---------------------------------------------------------------------------
def make_unstratified_masks(n_train: int, n_subsets: int, alpha: float = 0.5, seed: int = 0) -> np.ndarray:
    """Exact TRAIS-Lab/dattri retrain.py:L246 unstratified random subset sampling."""
    rng = np.random.default_rng(seed)
    sub_len = int(round(alpha * n_train))
    masks = np.zeros((n_subsets, n_train), dtype=np.uint8)
    for m in range(n_subsets):
        idx = rng.choice(n_train, size=sub_len, replace=False)
        masks[m, idx] = 1
    return masks


def make_stratified_masks(y_tr: np.ndarray, n_subsets: int, alpha: float = 0.5, seed: int = 1000) -> np.ndarray:
    """Exact Class-Stratified subset sampling: fixed N_c(S) = floor(alpha * N_c) per class."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_tr, dtype=np.int64)
    n_train = len(y)
    classes = np.unique(y)
    idx_by_c = {int(c): np.where(y == c)[0] for c in classes}
    masks = np.zeros((n_subsets, n_train), dtype=np.uint8)
    for m in range(n_subsets):
        for c, idx_c in idx_by_c.items():
            k_c = max(1, int(math.floor(alpha * len(idx_c))))
            chosen = rng.choice(idx_c, size=k_c, replace=False)
            masks[m, chosen] = 1
    return masks
