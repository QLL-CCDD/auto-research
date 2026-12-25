#!/usr/bin/env python3
"""
Auto-Research Shared Tier-1/Tier-2 Statistical & Forensic Harness (`tier1_harness.py`, PLAYBOOK v4.0 G1-G36)

设计目标：
  1. 零任务简化、100% 完整门禁：完整封装严格 FP32/TF32 锁、无重用 CRN 初始态生成（G6）、
     精确双侧二项 McNemar 检验、按任务/种子簇 Bootstrap 95% CI（G6/G29）、Holm-Bonferroni 多重校正（G11）、
     Adam 单位坐标 RMS 正交基构造（G33，消除 sqrt(D/k) 步长饥饿）、G27 零效应合成负对照校验、
     爆炸提升/饱和榜自动标记（G24/G25）、置顶《冷水四问披露表》生成、无 BOM UTF-8 原子落盘与 `audit_manifest.json` 生成。
  2. 大幅节省 Output/Input Token：各课题 `run_tier1.py` 直接 `from experiments.common.tier1_harness import ...`
     （远端单目录运行时同传本文件 `import tier1_harness` 亦可），免去每轮重复手敲 30-45KB 统计样板代码；
     同时提供 CLI `--summarize <results.json>` 单屏提取聚合指标（免 `read_file` 整读百 KB 逐局数组）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np


def enforce_strict_fp32(seed: int = 42, deterministic: bool = True) -> dict[str, Any]:
    """强制开启严格 FP32（禁 TF32）并固定随机种子，返回硬件与精度元数据字典。"""
    random.seed(seed)
    np.random.seed(seed)
    info: dict[str, Any] = {
        "seed": int(seed),
        "dtype": "float32",
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "cudnn_deterministic": bool(deterministic),
        "torch_available": False,
        "cuda_available": False,
        "gpu_name": "CPU",
    }
    try:
        import torch

        torch.manual_seed(seed)
        torch.set_default_dtype(torch.float32)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = bool(deterministic)
            torch.backends.cudnn.benchmark = False
        info["torch_available"] = True
        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            info["cuda_available"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def make_crn_episode_specs(
    tasks: list[str],
    seeds: list[int],
    episodes_per_task_seed: int,
    base_offset: int = 100_000,
) -> list[dict[str, Any]]:
    """生成严格互斥、跨实验臂 100% 配对（Common Random Numbers）的评估回合清单（防 G6 初始态取模复用）。"""
    if episodes_per_task_seed <= 0 or not tasks or not seeds:
        raise ValueError("tasks, seeds 与 episodes_per_task_seed 均不能为空或 <= 0")
    specs: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for t_idx, task in enumerate(tasks):
        for s_idx, tr_seed in enumerate(seeds):
            init_indices = list(range(s_idx * episodes_per_task_seed, (s_idx + 1) * episodes_per_task_seed))
            if len(set(init_indices)) != episodes_per_task_seed:
                raise AssertionError("G6 violation: duplicate init_state_idx within seed")
            for local_i, init_idx in enumerate(init_indices):
                ep_seed = int(base_offset + t_idx * 10_000 + int(tr_seed) * 100 + local_i)
                ep_key = f"{task}|s{tr_seed}|init{init_idx}"
                if ep_key in seen_keys:
                    raise AssertionError(f"G6 violation: duplicate ep_key {ep_key}")
                seen_keys.add(ep_key)
                specs.append(
                    {
                        "ep_key": ep_key,
                        "task": task,
                        "train_seed": int(tr_seed),
                        "trial_idx": int(local_i),
                        "init_state_idx": int(init_idx),
                        "ep_seed": ep_seed,
                    }
                )
    return specs


def exact_mcnemar_test(success_a: list[bool], success_b: list[bool]) -> dict[str, Any]:
    """精确双侧二项 McNemar 检验（小样本 W+L 下零正态近似偏差）。"""
    if len(success_a) != len(success_b) or not success_a:
        raise ValueError("exact_mcnemar_test 要求两个非空等长布尔序列")
    n = len(success_a)
    a_wins = sum(1 for a, b in zip(success_a, success_b) if a and not b)
    b_wins = sum(1 for a, b in zip(success_a, success_b) if (not a) and b)
    ties_pass = sum(1 for a, b in zip(success_a, success_b) if a and b)
    ties_fail = n - a_wins - b_wins - ties_pass
    m = a_wins + b_wins
    if m == 0:
        exact_p = 1.0
    else:
        k = min(a_wins, b_wins)
        tail = sum(math.comb(m, i) for i in range(k + 1)) / (2.0**m)
        exact_p = min(1.0, 2.0 * tail)
    sr_a = 100.0 * sum(bool(x) for x in success_a) / n
    sr_b = 100.0 * sum(bool(x) for x in success_b) / n
    return {
        "n": n,
        "sr_a_pct": round(sr_a, 4),
        "sr_b_pct": round(sr_b, 4),
        "delta_pp": round(sr_a - sr_b, 4),
        "a_wins": a_wins,
        "b_wins": b_wins,
        "discordant": m,
        "ties_pass": ties_pass,
        "ties_fail": ties_fail,
        "exact_mcnemar_p": float(exact_p),
    }


def clustered_bootstrap_ci_pp(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    cluster_key: str = "task",
    metric_key: str = "success",
    scale: float = 100.0,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng_seed: int = 2027,
) -> dict[str, Any]:
    """按簇（如 task 或 train_seed）执行配对 Bootstrap 置信区间估计（遵守 G6 & G29 独立推断单元）。"""
    if len(records_a) != len(records_b) or not records_a:
        raise ValueError("records_a 与 records_b 必须非空且逐局一一对应")
    map_b = {r["ep_key"]: r for r in records_b} if "ep_key" in records_b[0] else None
    clusters: dict[Any, list[float]] = {}
    all_diffs: list[float] = []
    for idx, ra in enumerate(records_a):
        rb = map_b[ra["ep_key"]] if (map_b is not None and "ep_key" in ra) else records_b[idx]
        diff = scale * (float(ra[metric_key]) - float(rb[metric_key]))
        cid = ra.get(cluster_key, idx)
        clusters.setdefault(cid, []).append(diff)
        all_diffs.append(diff)

    c_keys = sorted(clusters.keys(), key=str)
    n_clusters = len(c_keys)
    c_sums = np.array([sum(clusters[k]) for k in c_keys], dtype=np.float64)
    c_cnts = np.array([len(clusters[k]) for k in c_keys], dtype=np.float64)

    rng = np.random.default_rng(rng_seed)
    idx_mat = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = c_sums[idx_mat].sum(axis=1) / np.maximum(1.0, c_cnts[idx_mat].sum(axis=1))
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    point = float(np.mean(all_diffs))
    return {
        "cluster_key": cluster_key,
        "n_clusters": n_clusters,
        "n_episodes": len(all_diffs),
        "delta_mean": round(point, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "ci_level": 1.0 - alpha,
        "n_boot": n_boot,
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """精确 Step-Down Holm-Bonferroni 多重假设检验校正（G11）。"""
    items = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, float(p) * (m - i))
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 8)
    return adjusted


def unit_rms_orthonormal_basis(raw_cols_d_by_k: np.ndarray, rank_tol: float = 1e-10) -> np.ndarray:
    """
    构造满足门禁 G33 的『Adam 步长同构单位坐标 RMS 正交基』(Q <- Q * sqrt(D / k))：
      1) 在 FP64 下执行 Thin-QR 得到列标准正交基 Q (||Q[:,j]||_2 = 1, Q^T Q = I_k)；
      2) 乘以 sqrt(D / k)，使 k 维子空间 1 步 Adam 更新 (Delta_c = +-lr * 1_k) 在 D 维参数空间
         产生的坐标均方根 RMS(Q_scaled @ Delta_c) == lr，与 D 维直接坐标微调严格 1.00x 步长同构
         （消除 sqrt(D / k) 倍步长饥饿，且避免仅乘 sqrt(D) 导致 sqrt(k) 倍步长过冲）。
    返回 shape=(D, k), dtype=float32。
    """
    mat = np.asarray(raw_cols_d_by_k, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < mat.shape[1]:
        raise ValueError(f"期望 2D 矩阵 (D >= k)，实际收到 shape={mat.shape}")
    d_dim, k_dim = mat.shape
    if k_dim < 1:
        raise ValueError(f"期望子空间维数 k >= 1，实际收到 shape={mat.shape}")
    q, r = np.linalg.qr(mat, mode="reduced")
    diag_r = np.abs(np.diag(r))
    if np.any(diag_r < rank_tol):
        raise ValueError(f"G33 QR basis rank-deficient: min|diag(R)|={diag_r.min():.3e} < {rank_tol}")
    q_unit_rms = q * math.sqrt(float(d_dim) / float(k_dim))
    return q_unit_rms.astype(np.float32)


make_unit_rms_orthonormal_basis = unit_rms_orthonormal_basis


def verify_g27_null_calibration(
    pvalue_fn: Callable[[np.ndarray], float],
    sample_null_fn: Callable[[np.random.Generator], np.ndarray],
    n_trials: int = 400,
    alpha: float = 0.05,
    max_type1_slack: float = 0.03,
    seed: int = 202700,
) -> dict[str, Any]:
    """执行门禁 G27 的 0-GPU 零效应合成负对照：验证零效应下假阳性率 <= alpha + slack。"""
    rng = np.random.default_rng(seed)
    false_pos = 0
    for _ in range(n_trials):
        null_data = sample_null_fn(rng)
        p = float(pvalue_fn(null_data))
        if p < alpha:
            false_pos += 1
    type1 = false_pos / max(1, n_trials)
    passed = type1 <= (alpha + max_type1_slack)
    return {
        "n_trials": n_trials,
        "nominal_alpha": alpha,
        "empirical_type1_rate": round(type1, 4),
        "g27_null_calibration_ok": bool(passed),
    }


def verify_g37_twin_positive_control(
    reject_null_fn: Callable[[np.ndarray, np.ndarray], bool],
    raw_trials_matrix: np.ndarray | None = None,
    p_true: np.ndarray | None = None,
    n_real: int | np.ndarray = 20,
    n_proxy: int | np.ndarray | None = None,
    n_reps: int = 300,
    alpha: float = 0.025,
    max_type1_rate: float | None = None,
    crn_rho: float = 0.0,
    pass_raw_submatrices: bool = False,
    seed: int = 202737,
    *,
    bad_order: list[int] | None = None,
    min_power: float = 0.80,
) -> dict[str, Any]:
    """Fixed-budget twin check. Optional predeclared policy permutation tests power.

    Intervals are marginal 95% exact binomial intervals over simulation draws,
    conditional on the input panel. A skipped draw is not a successful detection.
    """
    from scipy.stats import binomtest

    if type(n_reps) is not int or n_reps < 1 or not 0 < min_power <= 1:
        raise ValueError("G37 invalid budget or power")
    allowed = 0.04 if max_type1_rate is None else float(max_type1_rate)
    if not 0 < allowed < 1:
        raise ValueError("G37 invalid fixed ceiling")

    def interval(hits, total):
        if not total:
            return [0., 1.]
        ci = binomtest(hits, total).proportion_ci(method="exact")
        return [float(ci.low), float(ci.high)]

    bad_hits = 0
    k = len(raw_trials_matrix if raw_trials_matrix is not None else p_true) if (
        raw_trials_matrix is not None or p_true is not None) else 0
    if bad_order is not None and (any(type(x) is not int for x in bad_order)
                                  or sorted(bad_order) != list(range(k))
                                  or list(bad_order) == list(range(k))):
        raise ValueError("G37 bad_order must be a non-identity permutation")

    def check_draw(px, real):
        nonlocal false_rejects, valid_reps, bad_hits
        if np.std(px.mean(axis=1) if px.ndim == 2 else px) == 0 or np.std(
                real.mean(axis=1) if real.ndim == 2 else real) == 0:
            return
        valid_reps += 1
        def rejected(a, b):
            value = reject_null_fn(a.copy(), b.copy())
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError("G37 decision must be boolean")
            return int(value)
        false_rejects += rejected(px, real)
        if bad_order is not None:
            bad_hits += rejected(px[list(bad_order)], real)

    if (raw_trials_matrix is None) == (p_true is None):
        raise ValueError("G37: must provide exactly one of `raw_trials_matrix` (split-half twin) or `p_true` (parametric finite two-sample)")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"G37: alpha must be in (0, 1), got {alpha}")
    if not (0.0 <= float(crn_rho) < 1.0):
        raise ValueError(f"G37: crn_rho must be in [0, 1), got {crn_rho}")

    rng = np.random.default_rng(seed)
    false_rejects = 0
    valid_reps = 0

    if raw_trials_matrix is not None:
        mat = np.asarray(raw_trials_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
            raise ValueError(f"G37 split-half requires 2D matrix (K>=2, M>=2), got shape={mat.shape}")
        if not np.isfinite(mat).all() or crn_rho:
            raise ValueError("G37 raw trials must be finite and use their observed dependence")
        _, m_cols = mat.shape
        if np.ndim(n_real) or np.ndim(n_proxy):
            raise ValueError("G37 split-half requires scalar budgets")
        nr = int(n_real)
        np_ = int(n_proxy) if n_proxy is not None else nr
        if nr != n_real or (n_proxy is not None and np_ != n_proxy):
            raise ValueError("G37 noninteger budget")
        if nr < 1 or np_ < 1 or (nr + np_) > m_cols:
            raise ValueError(f"G37 split-half requires 1 <= n_real({nr}) + n_proxy({np_}) <= M({m_cols}) for disjoint twin halves")
        mode = "split_half_empirical_twin"
        for _ in range(int(n_reps)):
            perm = rng.permutation(m_cols)
            sub_p = mat[:, perm[:np_]]
            sub_r = mat[:, perm[np_ : np_ + nr]]
            p_arg = sub_p if pass_raw_submatrices else sub_p.mean(axis=1)
            r_arg = sub_r if pass_raw_submatrices else sub_r.mean(axis=1)
            check_draw(p_arg, r_arg)
        nr_meta: Any = nr
        np_meta: Any = np_
    else:
        pt = np.asarray(p_true, dtype=np.float64)
        if not np.all((pt >= 0.) & (pt <= 1.)):
            raise ValueError("G37 probabilities outside [0,1]")
        if bad_order is not None and np.array_equal(pt, pt[list(bad_order)]):
            raise ValueError("G37 permutation leaves all probabilities unchanged")
        if pt.ndim != 1 or pt.size < 2:
            raise ValueError(f"G37 parametric mode requires 1D p_true with K>=2, got shape={pt.shape}")
        k_len = pt.size
        if n_proxy is None:
            n_proxy_eff = n_real
        else:
            n_proxy_eff = n_proxy
        nr_arr = np.broadcast_to(np.asarray(n_real, dtype=np.float64), (k_len,))
        np_arr = np.broadcast_to(np.asarray(n_proxy_eff, dtype=np.float64), (k_len,))
        if not (np.all(np.isfinite(nr_arr)) and np.all(np.isfinite(np_arr))):
            raise ValueError("G37 violation: non-finite n_real or n_proxy (single-sided N_proxy=inf null is strictly banned)")
        if np.any(nr_arr < 1) or np.any(np_arr < 1):
            raise ValueError("G37: n_real and n_proxy must be >= 1")
        if np.any(nr_arr % 1) or np.any(np_arr % 1):
            raise ValueError("G37 noninteger budget")
        nr_i = nr_arr.astype(np.int64)
        np_i = np_arr.astype(np.int64)
        mode = "parametric_two_sample_crn" if crn_rho > 0.0 else "parametric_two_sample_indep"
        for _ in range(int(n_reps)):
            if crn_rho == 0.0:
                real_est = rng.binomial(nr_i, pt) / nr_i.astype(np.float64)
                prox_est = rng.binomial(np_i, pt) / np_i.astype(np.float64)
            else:
                real_est = np.empty(k_len, dtype=np.float64)
                prox_est = np.empty(k_len, dtype=np.float64)
                for idx in range(k_len):
                    m_shared = min(int(nr_i[idx]), int(np_i[idx]))
                    u_base = rng.random(m_shared)
                    share_mask = rng.random(m_shared) < crn_rho
                    u_prox_head = np.where(share_mask, u_base, rng.random(m_shared))
                    r_hits = int(np.sum(u_base < pt[idx]))
                    p_hits = int(np.sum(u_prox_head < pt[idx]))
                    if nr_i[idx] > m_shared:
                        r_hits += int(rng.binomial(int(nr_i[idx] - m_shared), pt[idx]))
                    if np_i[idx] > m_shared:
                        p_hits += int(rng.binomial(int(np_i[idx] - m_shared), pt[idx]))
                    real_est[idx] = r_hits / float(nr_i[idx])
                    prox_est[idx] = p_hits / float(np_i[idx])
            check_draw(prox_est, real_est)
        nr_meta = int(nr_i[0]) if np.all(nr_i == nr_i[0]) else nr_i.tolist()
        np_meta = int(np_i[0]) if np.all(np_i == np_i[0]) else np_i.tolist()

    all_ci = interval(false_rejects, n_reps)
    valid_ci = interval(false_rejects, valid_reps)
    # Require both estimands to clear the cap. A flat panel cannot pass.
    if max(valid_ci[0], all_ci[0]) > allowed:
        calibration = "EXCEEDED"
    elif max(valid_ci[1], all_ci[1]) <= allowed:
        calibration = "WITHIN_TESTED_RANGE"
    else:
        calibration = "INSUFFICIENT"
    power_ci = interval(bad_hits, n_reps) if bad_order is not None else None
    power_ok = power_ci is not None and power_ci[0] >= min_power
    return {
        "calibration": calibration,
        "false_rejects": false_rejects,
        "degenerate_reps": n_reps - valid_reps,
        "all_draw_rate": false_rejects / n_reps,
        "all_draw_ci95": all_ci,
        "conditional_ci95": valid_ci,
        "bad_order": bad_order,
        "bad_hits": bad_hits if power_ci else None,
        "bad_power": bad_hits / n_reps if power_ci else None,
        "bad_power_ci95": power_ci,
        "min_power": min_power,
        "power_ok": power_ok,
        "g37_release_ok": calibration == "WITHIN_TESTED_RANGE" and power_ok,
        "mode": mode,
        "n_reps": int(n_reps),
        "valid_reps": int(valid_reps),
        "n_real": nr_meta,
        "n_proxy": np_meta,
        "crn_rho": float(crn_rho),
        "nominal_alpha": float(alpha),
        "max_allowed_type1": allowed,
        "empirical_false_reject_rate": false_rejects / valid_reps if valid_reps else None,
        "g37_twin_positive_control_ok": calibration == "WITHIN_TESTED_RANGE",
    }


def verify_g37_receipt(
    receipt: dict[str, Any],
    *,
    max_ceiling: float = 0.04,
    min_required_power: float = 0.80,
) -> dict[str, Any]:
    """Recompute G37 exact binomial intervals and bad-proxy detection power from raw counts.

    Prevents adapters from bypassing G37 by returning an unverified `{"g37_release_ok": True}` flag,
    inflating `max_allowed_type1` above `max_ceiling`, or lowering `min_power` below `min_required_power`.
    """
    from scipy.stats import binomtest

    if not isinstance(receipt, dict):
        return {"recomputed_release_ok": False, "reason": "g37 receipt is not a dict"}
    for k in ("n_reps", "valid_reps", "degenerate_reps", "false_rejects", "bad_hits"):
        if type(receipt.get(k)) is not int:
            return {"recomputed_release_ok": False, "reason": f"missing integer count {k}"}
    n_reps = receipt["n_reps"]
    valid_reps = receipt["valid_reps"]
    deg_reps = receipt["degenerate_reps"]
    false_rejects = receipt["false_rejects"]
    bad_hits = receipt["bad_hits"]
    if n_reps < 1 or valid_reps < 0 or valid_reps > n_reps or deg_reps != n_reps - valid_reps:
        return {"recomputed_release_ok": False, "reason": "inconsistent replication counts"}
    if not (0 <= false_rejects <= valid_reps) or not (0 <= bad_hits <= valid_reps):
        return {"recomputed_release_ok": False, "reason": "hits exceed valid_reps"}
    allowed = receipt.get("max_allowed_type1")
    if type(allowed) not in (int, float) or not math.isfinite(allowed) or not (0.0 < float(allowed) <= max_ceiling + 1e-12):
        return {"recomputed_release_ok": False, "reason": f"max_allowed_type1 must be in (0, {max_ceiling}]"}
    min_power = receipt.get("min_power")
    if type(min_power) not in (int, float) or not math.isfinite(min_power) or not (min_required_power - 1e-12 <= float(min_power) <= 1.0):
        return {"recomputed_release_ok": False, "reason": f"min_power must be in [{min_required_power}, 1]"}
    bad_order = receipt.get("bad_order")
    if (
        not isinstance(bad_order, list)
        or len(bad_order) < 2
        or any(type(x) is not int for x in bad_order)
        or sorted(bad_order) != list(range(len(bad_order)))
        or bad_order == list(range(len(bad_order)))
    ):
        return {"recomputed_release_ok": False, "reason": "bad_order must be a non-identity permutation"}

    def _ci(hits: int, total: int) -> list[float]:
        if total <= 0:
            return [0.0, 1.0]
        c = binomtest(hits, total).proportion_ci(method="exact")
        return [float(c.low), float(c.high)]

    all_ci = _ci(false_rejects, n_reps)
    valid_ci = _ci(false_rejects, valid_reps)
    if max(valid_ci[0], all_ci[0]) > float(allowed):
        calibration = "EXCEEDED"
    elif max(valid_ci[1], all_ci[1]) <= float(allowed):
        calibration = "WITHIN_TESTED_RANGE"
    else:
        calibration = "INSUFFICIENT"
    power_ci = _ci(bad_hits, n_reps)
    power_ok = power_ci[0] >= float(min_power)
    ok = (calibration == "WITHIN_TESTED_RANGE") and power_ok and (receipt.get("g37_release_ok") is True)
    return {
        "recomputed_release_ok": ok,
        "calibration": calibration,
        "all_draw_ci95": all_ci,
        "conditional_ci95": valid_ci,
        "bad_power_ci95": power_ci,
        "power_ok": power_ok,
        "reason": "ok" if ok else f"calibration={calibration} power_ok={power_ok} declared={receipt.get('g37_release_ok')}",
    }


def check_matplotlib_legend_occlusion(fig: Any) -> dict[str, Any]:
    """门禁 G41 图例遮挡像素检测：在 `fig.canvas.draw()` 后检测所有可见 Legend 是否覆盖散点/标记像素点。"""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    occluded = 0
    details: list[str] = []
    for ax_idx, ax in enumerate(getattr(fig, "axes", [])):
        leg = ax.get_legend()
        if leg is None or not leg.get_visible():
            continue
        leg_bbox = leg.get_window_extent(renderer=renderer)
        for coll in getattr(ax, "collections", []):
            if not coll.get_visible() or not hasattr(coll, "get_offsets"):
                continue
            offs = coll.get_offsets()
            if len(offs) == 0:
                continue
            pts_disp = coll.get_offset_transform().transform(offs)
            hit = int(sum(1 for xy in pts_disp if leg_bbox.contains(float(xy[0]), float(xy[1]))))
            if hit > 0:
                occluded += hit
                details.append(f"ax[{ax_idx}] scatter occluded={hit}")
    return {
        "occluded_points": occluded,
        "details": details,
        "g41_zero_occlusion_ok": occluded == 0,
    }


def evaluate_arms_and_cold_water(
    arm_episodes: dict[str, list[dict[str, Any]]],
    ours_key: str,
    init_or_vanilla_keys: list[str],
    tuned_baseline_keys: list[str],
    veto1_keys: list[str],
    cluster_key: str = "task",
) -> dict[str, Any]:
    """
    全量无隐藏（G4）汇总所有实验臂、计算逐对 McNemar + 簇 Bootstrap CI + Holm-p、
    按任务/种子拆解失效切片（Where It Fails），并自动生成置顶《冷水四问披露表》与 G24/G25 门禁告警。
    每个 episode dict 需包含: {'ep_key': str, 'task': str, 'train_seed': int, 'success': bool/0-1}。
    """
    if ours_key not in arm_episodes:
        raise KeyError(f"ours_key '{ours_key}' 不在 arm_episodes 中")

    arm_summary: dict[str, Any] = {}
    for k, eps in arm_episodes.items():
        n = len(eps)
        sr = 100.0 * sum(float(e["success"]) for e in eps) / max(1, n)
        uniq_inits = len({(e.get("task"), e.get("init_state_idx", e.get("ep_key"))) for e in eps})
        by_task: dict[str, list[float]] = {}
        by_seed: dict[Any, list[float]] = {}
        for e in eps:
            by_task.setdefault(str(e.get("task", "default")), []).append(float(e["success"]))
            by_seed.setdefault(str(e.get("train_seed", 0)), []).append(float(e["success"]))
        seed_srs = [100.0 * np.mean(v) for v in by_seed.values()]
        arm_summary[k] = {
            "n": n,
            "unique_init_states": uniq_inits,
            "sr_pct": round(sr, 4),
            "seed_srs_pct": [round(float(x), 2) for x in seed_srs],
            "seed_std_pp": round(float(np.std(seed_srs, ddof=1)) if len(seed_srs) > 1 else 0.0, 4),
            "per_task_sr_pct": {t: round(100.0 * float(np.mean(v)), 2) for t, v in sorted(by_task.items())},
        }

    ours_eps = arm_episodes[ours_key]
    ours_bool = [bool(e["success"]) for e in ours_eps]
    comparisons: dict[str, Any] = {}
    raw_pvals: dict[str, float] = {}
    for k, eps in arm_episodes.items():
        if k == ours_key:
            continue
        other_bool = [bool(e["success"]) for e in eps]
        mc = exact_mcnemar_test(ours_bool, other_bool)
        ci = clustered_bootstrap_ci_pp(ours_eps, eps, cluster_key=cluster_key, metric_key="success", scale=100.0)
        comp_id = f"{ours_key}_vs_{k}"
        comparisons[comp_id] = {**mc, "cluster_bootstrap_95ci_pp": [ci["ci_low"], ci["ci_high"]], "n_clusters": ci["n_clusters"]}
        raw_pvals[comp_id] = mc["exact_mcnemar_p"]

    holm = holm_bonferroni(raw_pvals)
    for comp_id, hp in holm.items():
        comparisons[comp_id]["holm_p"] = hp

    all_ref_keys = [k for k in (init_or_vanilla_keys + tuned_baseline_keys + veto1_keys) if k in arm_summary and k != ours_key]
    if not all_ref_keys:
        all_ref_keys = [k for k in arm_summary if k != ours_key]
    best_ref_key = max(all_ref_keys, key=lambda k: arm_summary[k]["sr_pct"])
    ours_sr = arm_summary[ours_key]["sr_pct"]
    best_ref_sr = arm_summary[best_ref_key]["sr_pct"]
    delta_net = round(ours_sr - best_ref_sr, 4)

    best_comp = comparisons[f"{ours_key}_vs_{best_ref_key}"]
    explosive_hold = (
        (delta_net >= 20.0)
        or (best_ref_sr > 0 and (ours_sr / best_ref_sr) >= 2.0)
        or (best_ref_sr < 20.0)
    )
    saturated_flag = best_ref_sr >= 85.0

    # Q3: 诚实找出零增益或倒跌的任务切片
    ours_tasks = arm_summary[ours_key]["per_task_sr_pct"]
    ref_tasks = arm_summary[best_ref_key]["per_task_sr_pct"]
    failing_slices = [
        f"{t}: Ours {ours_tasks[t]:.1f}% vs {best_ref_key} {ref_tasks.get(t, 0.0):.1f}% ({ours_tasks[t]-ref_tasks.get(t,0.0):+.1f} pp)"
        for t in sorted(ours_tasks)
        if ours_tasks[t] <= ref_tasks.get(t, 0.0)
    ]

    min_discordant = min((c["discordant"] for c in comparisons.values()), default=0)
    min_task_n = min(
        (sum(1 for e in ours_eps if str(e.get("task")) == t) for t in ours_tasks),
        default=len(ours_eps),
    )

    cold_water_4q = {
        "Q1_net_gain_vs_strongest_fair_baseline": (
            f"Ours ({ours_key}) = {ours_sr:.2f}% vs Strongest Reference ({best_ref_key}) = {best_ref_sr:.2f}% -> "
            f"delta_net = {delta_net:+.2f} pp (95% cluster CI {best_comp['cluster_bootstrap_95ci_pp']}, "
            f"W/L={best_comp['a_wins']}/{best_comp['b_wins']}, Holm-p={best_comp['holm_p']:.4g})"
        ),
        "Q2_benchmark_regime_and_stratum_breakdown": (
            f"Regime={'SATURATED>=85% (non-inferiority only!)' if saturated_flag else 'DISCRIMINATIVE_25_75%' if 25.0 <= best_ref_sr < 85.0 else 'LOW_BASE<20% (check G20!)'}; "
            f"total n={arm_summary[ours_key]['n']}, unique_inits={arm_summary[ours_key]['unique_init_states']}"
        ),
        "Q3_where_it_fails": failing_slices if failing_slices else ["本批次任务切片均 > 最强基线（仍须扩域核查失效边界）"],
        "Q4_min_slice_power_and_seed_spread": (
            f"min_task_n={min_task_n}, best_ref_discordant(W+L)={best_comp['discordant']} (all_arms_min={min_discordant}), "
            f"ours_seed_srs={arm_summary[ours_key]['seed_srs_pct']} (std={arm_summary[ours_key]['seed_std_pp']:.2f} pp)"
        ),
    }

    md_table = (
        "| 冷水四问 | 实测硬核披露 |\n|---|---|\n"
        f"| **Q1. 满配真基线净增益** | {cold_water_4q['Q1_net_gain_vs_strongest_fair_baseline']} |\n"
        f"| **Q2. 榜单余量与分层显著性** | {cold_water_4q['Q2_benchmark_regime_and_stratum_breakdown']} |\n"
        f"| **Q3. 失效边界 (Where It Fails)** | {'; '.join(cold_water_4q['Q3_where_it_fails'])} |\n"
        f"| **Q4. 最小切片样本量与波动** | {cold_water_4q['Q4_min_slice_power_and_seed_spread']} |\n"
    )

    return {
        "ours_key": ours_key,
        "strongest_reference_key": best_ref_key,
        "delta_net_pp": delta_net,
        "explosive_gain_hold_triggered": bool(explosive_hold),
        "saturated_benchmark_triggered": bool(saturated_flag),
        "arms": arm_summary,
        "comparisons": comparisons,
        "cold_water_4q": cold_water_4q,
        "cold_water_markdown": md_table,
    }


def atomic_write_json_no_bom(path: str | Path, payload: dict[str, Any]) -> str:
    """以严格无 BOM UTF-8 + LF 原子落盘 JSON，并返回 64 位 SHA-256 校验和。"""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if raw.startswith(b"\xef\xbb\xbf"):
        raise AssertionError("UTF-8 BOM detected")
    tmp.write_bytes(raw)
    os.replace(tmp, dst)
    return hashlib.sha256(raw).hexdigest()


def write_audit_manifest(
    idea_dir: str | Path,
    result_json_rel_repo: str,
    benchmark_name: str,
    eval_summary: dict[str, Any],
    arms_root_dotpath: str = "eval.arms",
    kl_reduction_mode: str = "sum",
    deterministic_seed_invariance_verified: bool = True,
    explosive_note: str = "",
) -> Path:
    """按 `scripts/audit_preflight.py` G1/G20/G24/G25 标准生成可机器重算的 `audit_manifest.json`。"""
    idir = Path(idea_dir)
    ours = eval_summary["ours_key"]
    ref = eval_summary["strongest_reference_key"]
    ours_info = eval_summary["arms"][ours]
    ref_info = eval_summary["arms"][ref]
    headline = {
        "name": f"{ours}_vs_{ref}",
        "benchmark": benchmark_name,
        "unit": "pct",
        "baseline_sr": ref_info["sr_pct"],
        "method_sr": ours_info["sr_pct"],
        "n": ours_info["n"],
        "unique_init_states": ours_info["unique_init_states"],
        "json_path": result_json_rel_repo.replace("\\", "/"),
        "json_keys": {
            "baseline": f"{arms_root_dotpath}.{ref}.sr_pct",
            "method": f"{arms_root_dotpath}.{ours}.sr_pct",
        },
        "explosive_gain_cleared": bool(explosive_note) if eval_summary["explosive_gain_hold_triggered"] else True,
        "explosive_gain_checklist_note": explosive_note,
        "saturated_guard_cleared": not eval_summary["saturated_benchmark_triggered"],
        "unsaturated_companion_benchmark": "" if not eval_summary["saturated_benchmark_triggered"] else "REQUIRED",
    }
    manifest = {
        "schema_version": "4.0",
        "kl_reduction_mode": kl_reduction_mode,
        "deterministic_seed_invariance_verified": bool(deterministic_seed_invariance_verified),
        "headlines": [headline],
    }
    out_path = idir / "audit_manifest.json"
    atomic_write_json_no_bom(out_path, manifest)
    return out_path


# ---------------------------------------------------------------------------
# 7. 上卡前 10 秒物理/协议自检硬断言 & Gate-0 现象先行探针回执（AGENTS.md §1 机器化）
# ---------------------------------------------------------------------------
def assert_zero_t0_leakage(
    obs_by_regime: dict[str, Any],
    atol: float = 1e-6,
    window_name: str = "t=0",
) -> dict[str, Any]:
    """核验不同隐物理工况在 t=0（或主动探测前窗口）观测严格零侧信道泄露（防 MuJoCo 重力沉降/穿透反力偷喂标签）。"""
    if len(obs_by_regime) < 2:
        raise ValueError("assert_zero_t0_leakage 至少需要传入 >= 2 个隐物理工况的同初态观测张量进行交叉比对")
    names = list(obs_by_regime.keys())
    ref_arr = np.asarray(obs_by_regime[names[0]], dtype=np.float64)
    max_diff = 0.0
    worst_pair = (names[0], names[0])
    for other in names[1:]:
        arr = np.asarray(obs_by_regime[other], dtype=np.float64)
        if arr.shape != ref_arr.shape:
            raise AssertionError(f"[t0_leakage] 观测形状不一致: {names[0]}={ref_arr.shape} vs {other}={arr.shape}")
        diff = float(np.max(np.abs(arr - ref_arr))) if arr.size else 0.0
        if diff > max_diff:
            max_diff = diff
            worst_pair = (names[0], other)
    if max_diff > atol:
        raise AssertionError(
            f"[t0_leakage BLOCKED] {window_name} 检测到隐物理侧信道泄露: {worst_pair[0]} vs {worst_pair[1]} "
            f"max|Δobs|={max_diff:.3e} > atol={atol:.1e}（请检查重力沉降步、初始接触反力或微偏移）"
        )
    return {"zero_t0_leakage_verified": True, "window": window_name, "max_abs_diff": max_diff, "atol": atol, "regimes": names}


def assert_arm_parity(
    arm_configs: dict[str, dict[str, Any]],
    required_equal_keys: tuple[str, ...] = ("action_dim", "obs_dim", "max_steps", "action_limit", "control_hz"),
) -> dict[str, Any]:
    """核验所有强基线与 Ours 拥有完全一致的可控自由度、观测维、步数上限、限幅与反馈频率（防硬锁 z=0 或步数双标）。"""
    if len(arm_configs) < 2:
        raise ValueError("assert_arm_parity 至少需要 >= 2 个对比臂配置字典")
    arms = list(arm_configs.keys())
    ref_name = arms[0]
    ref_cfg = arm_configs[ref_name]
    checked: dict[str, Any] = {}
    for k in required_equal_keys:
        present = [a for a in arms if k in arm_configs[a]]
        if not present:
            continue
        if len(present) != len(arms):
            raise AssertionError(f"[arm_parity BLOCKED] 字段 '{k}' 仅在部分实验臂中声明: {present} vs {arms}")
        ref_val = ref_cfg[k]
        for a in arms[1:]:
            v = arm_configs[a][k]
            eq = bool(np.allclose(v, ref_val, atol=1e-7)) if isinstance(ref_val, (int, float, list, tuple, np.ndarray)) and not isinstance(ref_val, bool) else (v == ref_val)
            if not eq:
                raise AssertionError(f"[arm_parity BLOCKED] 实验臂不对称 '{k}': {ref_name}={ref_val!r} vs {a}={v!r}")
        checked[k] = ref_val
    if not checked:
        raise ValueError(f"[arm_parity BLOCKED] 未匹配到任何校验键 {required_equal_keys}，请核对 arm_configs 字段名")
    return {"arm_parity_verified": True, "arms_checked": arms, "matched_fields": checked}


def evaluate_gate0_probe(
    oracle_or_nominal_sr: float,
    baseline_srs: dict[str, float],
    probe_seeds: list[int],
    tier1_holdout_seeds: list[int],
    min_solvable_sr: float = 0.60,
    min_headroom_sr: float = 0.15,
    alt_metric_ratio: float | None = None,
    min_alt_ratio: float = 2.0,
    out_json_path: str | Path | None = None,
    *,
    probe_state_ids: list[str] | None = None,
    holdout_state_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Verify distinct physical initial states as well as distinct RNG seeds."""
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number))
           for v in (oracle_or_nominal_sr, *baseline_srs.values())):
        raise ValueError("Gate-0 expects numeric rates")
    if len(baseline_srs) < 2 or len({x.strip().casefold() for x in baseline_srs if x.strip()}) < 2:
        raise ValueError("Gate-0 requires at least two distinct strong baselines")
    states = []
    for seeds, ids in ((probe_seeds, probe_state_ids), (tier1_holdout_seeds, holdout_state_ids)):
        if not isinstance(seeds, (list, tuple)) or not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Gate-0 requires nonempty unique seeds per split")
        if not isinstance(ids, (list, tuple)) or not ids or len(ids) != len(seeds) or any(not isinstance(x, str) or not x.strip() for x in ids):
            raise ValueError("Gate-0 requires one initial state fingerprint per seed")
        states.extend(x.strip() for x in ids)
    if len(set(states)) != len(states):
        raise ValueError("Gate-0 initial state repeated within or across splits")
    if alt_metric_ratio is not None and not math.isfinite(alt_metric_ratio):
        raise ValueError("Gate-0 invalid ratio")
    if not (0.0 <= float(oracle_or_nominal_sr) <= 1.0) or any(not (0.0 <= float(v) <= 1.0) for v in baseline_srs.values()):
        raise ValueError("evaluate_gate0_probe 的成功率参数必须使用 [0.0, 1.0] 比例量纲（例如 0.65 而非 65.0）")
    overlap_seeds = sorted(set(probe_seeds) & set(tier1_holdout_seeds))
    if overlap_seeds:
        raise AssertionError(f"[Gate-0 G5 BLOCKED] probe_seeds 与正式 Tier-1 盲测 seeds 存在重叠: {overlap_seeds}")

    best_base_name = max(baseline_srs, key=lambda k: baseline_srs[k])
    best_base_sr = float(baseline_srs[best_base_name])
    solvable_ok = float(oracle_or_nominal_sr) >= min_solvable_sr
    headroom = float(oracle_or_nominal_sr) - best_base_sr
    sr_gap_ok = headroom >= min_headroom_sr
    alt_gap_ok = bool(alt_metric_ratio is not None and float(alt_metric_ratio) >= min_alt_ratio)
    passed = solvable_ok and (sr_gap_ok or alt_gap_ok)

    if not solvable_ok:
        verdict = "FAIL_FLOOR_DEADZONE"
    elif not (sr_gap_ok or alt_gap_ok):
        verdict = "FAIL_NO_HEADROOM_ALREADY_SOLVED"
    else:
        verdict = "PASS_GATE0_GO_SINGLE_SEED_DUEL"

    receipt = {
        "gate0_passed": passed,
        "verdict": verdict,
        "oracle_or_nominal_sr": round(float(oracle_or_nominal_sr), 4),
        "best_baseline_name": best_base_name,
        "best_baseline_sr": round(best_base_sr, 4),
        "headroom_sr": round(headroom, 4),
        "alt_metric_ratio": alt_metric_ratio,
        "all_baselines_sr": {k: round(float(v), 4) for k, v in baseline_srs.items()},
        "probe_seeds": list(probe_seeds),
        "tier1_holdout_seeds": list(tier1_holdout_seeds),
        "probe_state_ids": probe_state_ids,
        "holdout_state_ids": holdout_state_ids,
        "seed_isolation_verified": True,
    }
    if out_json_path:
        atomic_write_json_no_bom(Path(out_json_path), receipt)
    return receipt


def summarize_result_json(json_path: str | Path, max_depth: int = 3) -> str:
    """单屏紧凑摘要任意大型结果 JSON（自动剥离 >10 元素的原始 episodes 大数组，省去 95% read_file Token）。"""
    p = Path(json_path)
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    data = json.loads(raw.decode("utf-8"))

    def _compact(obj: Any, depth: int = 0) -> Any:
        if isinstance(obj, dict):
            if depth >= max_depth:
                return f"<dict keys={list(obj.keys())[:10]}>"
            return {k: _compact(v, depth + 1) for k, v in obj.items() if k not in ("episodes", "raw_records", "trajectories")}
        if isinstance(obj, list):
            if len(obj) > 10:
                return f"<list len={len(obj)}>"
            return [_compact(x, depth + 1) for x in obj]
        return obj

    slim = {"file": p.name, "bytes": len(raw), "sha256_16": sha, "summary": _compact(data)}
    return json.dumps(slim, ensure_ascii=False, indent=2)


def _self_test() -> int:
    fp = enforce_strict_fp32(seed=7)
    specs = make_crn_episode_specs(["peg_insert", "door_open"], [7, 19], episodes_per_task_seed=15)
    assert len(specs) == 60
    q = unit_rms_orthonormal_basis(np.random.default_rng(0).standard_normal((1000, 5)))
    q64 = q.astype(np.float64)
    gram_err = float(np.max(np.abs((q64.T @ q64) / (1000.0 / 5.0) - np.eye(5))))
    step_rms = float(np.sqrt(np.mean((q64 @ np.ones(5, dtype=np.float64)) ** 2)))
    assert gram_err < 1e-5 and abs(step_rms - 1.0) < 1e-5, f"G33 parity mismatch: gram_err={gram_err}, step_rms={step_rms}"

    rng = np.random.default_rng(42)
    arms = {}
    for name, p_succ in [("vanilla", 0.45), ("veto1_linear", 0.50), ("ours", 0.62)]:
        arms[name] = [{**sp, "success": bool(rng.random() < p_succ)} for sp in specs]
    ev = evaluate_arms_and_cold_water(arms, "ours", ["vanilla"], [], ["veto1_linear"])
    assert ev["strongest_reference_key"] == "veto1_linear"
    g27 = verify_g27_null_calibration(
        pvalue_fn=lambda arr: exact_mcnemar_test(arr[:, 0].tolist(), arr[:, 1].tolist())["exact_mcnemar_p"],
        sample_null_fn=lambda r: (r.random((40, 1)) < 0.5).repeat(2, axis=1),
        n_trials=100,
    )
    assert g27["g27_null_calibration_ok"]
    t0_chk = assert_zero_t0_leakage({"regime_a": np.zeros((4, 8)), "regime_b": np.zeros((4, 8)) + 1e-9})
    assert t0_chk["zero_t0_leakage_verified"]
    par_chk = assert_arm_parity({
        "ours": {"action_dim": 7, "obs_dim": 24, "max_steps": 200, "control_hz": 20},
        "baseline_sac": {"action_dim": 7, "obs_dim": 24, "max_steps": 200, "control_hz": 20},
    })
    assert par_chk["arm_parity_verified"]
    g0_chk = evaluate_gate0_probe(0.82, {"sac_3lr": 0.50, "gru_ppo": 0.54, "pid_steelman": 0.48}, [0], [101, 202, 303],
                                 probe_state_ids=["a"], holdout_state_ids=["b", "c", "d"])
    assert g0_chk["gate0_passed"] and g0_chk["verdict"] == "PASS_GATE0_GO_SINGLE_SEED_DUEL"

    # G37 self-test: 1) calibrated two-sample test passes; 2) uncalibrated one-sided Nu=inf test fails on split-half twin!
    p_panel = np.linspace(0.20, 0.80, 16)
    raw_mat = (np.random.default_rng(37).random((16, 64)) < p_panel[:, None]).astype(np.float64)
    se_2samp = np.sqrt(2.0 * p_panel * (1.0 - p_panel) / 16.0)
    se_1sided_bug = np.sqrt(p_panel * (1.0 - p_panel) / 16.0)  # bug: ignores proxy sampling variance!
    g37_good = verify_g37_twin_positive_control(
        reject_null_fn=lambda px, rl: bool(np.max(np.abs(px - rl) / np.maximum(se_2samp, 1e-6)) > 3.20),
        raw_trials_matrix=raw_mat,
        n_real=16,
        n_proxy=16,
        n_reps=200,
        alpha=0.025,
    )
    assert g37_good["calibration"] == "INSUFFICIENT", g37_good
    g37_good = verify_g37_twin_positive_control(
        reject_null_fn=lambda px, rl: bool(np.max(np.abs(px - rl) / np.maximum(se_2samp, 1e-6)) > 3.20),
        raw_trials_matrix=raw_mat, n_real=16, n_proxy=16, n_reps=2000,
        bad_order=list(reversed(range(16))),
    )
    assert g37_good["g37_release_ok"], g37_good
    assert verify_g37_receipt(g37_good)["recomputed_release_ok"], g37_good
    assert not verify_g37_receipt({"g37_release_ok": True})["recomputed_release_ok"]
    assert not verify_g37_receipt({**g37_good, "max_allowed_type1": 0.15})["recomputed_release_ok"]
    assert not verify_g37_receipt({**g37_good, "bad_hits": 10})["recomputed_release_ok"]
    g37_bad = verify_g37_twin_positive_control(
        reject_null_fn=lambda px, rl: bool(np.max(np.abs(px - rl) / np.maximum(se_1sided_bug, 1e-6)) > 2.65),
        p_true=p_panel,
        n_real=16,
        n_proxy=16,
        n_reps=200,
        alpha=0.025,
    )
    assert not g37_bad["g37_twin_positive_control_ok"], f"Expected uncalibrated 1-sided test to fail G37: {g37_bad}"

    for bad_fn in (
        lambda: assert_arm_parity({"a": {"wrong_key": 1}, "b": {"wrong_key": 2}}),
        lambda: evaluate_gate0_probe(65.0, {"sac": 50.0}, [0], [101]),
        lambda: verify_g37_twin_positive_control(lambda a, b: False, p_true=p_panel, n_real=16, n_proxy=float("inf")),
    ):
        try:
            bad_fn()
            raise AssertionError("Expected ValueError guard did not trigger")
        except ValueError:
            pass
    print(
        f"TIER1_HARNESS_SELFTEST_OK | dtype={fp['dtype']} | g33_step_rms={step_rms:.4f} | "
        f"g37_twin={g37_good['empirical_false_reject_rate']:.3f}<=0.04 | delta_net={ev['delta_net_pp']:+.2f}pp | gate0={g0_chk['verdict']}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Auto-Research 公共统计评测底座 & 大型结果 JSON 单屏摘要器")
    ap.add_argument("--self-test", action="store_true", help="运行内置统计、G27、G33 与 G37 底座自检")
    ap.add_argument("--api", action="store_true", help="0-Token 速查全部底座函数精确签名与门禁 JSON 最小模板（免整读 >30KB 源码）")
    ap.add_argument("--summarize", default="", help="传入任意 results/*.json 路径，输出无逐局数组污染的紧凑摘要")
    ap.add_argument("--max-depth", type=int, default=3, help="配合 --summarize 控制字典展开深度")
    args = ap.parse_args()
    if args.api:
        cheat = Path(__file__).resolve().parents[2] / "docs" / "API_CHEATSHEET.md"
        if cheat.is_file():
            print(cheat.read_text(encoding="utf-8").strip())
        else:
            print("Missing docs/API_CHEATSHEET.md", file=sys.stderr)
            return 1
        return 0
    if args.self_test:
        return _self_test()
    if args.summarize:
        print(summarize_result_json(args.summarize, max_depth=args.max_depth))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
