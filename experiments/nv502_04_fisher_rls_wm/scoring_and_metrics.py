"""Registered Stage-0a scoring, statistical inference, and parity assertions for NV502-04.

Implements the exact criteria locked in plan.json#tasks[0].criteria:
  - F0: Frozen TD-MPC2 ID return
  - Fs: Frozen TD-MPC2 shifted return
  - Os: True-Physics Dynamics Oracle shifted return
  - Bs: Deployable baseline shifted return
  - B0: Deployable baseline ID return
  - frozen_drop_pct = 100 * (F0 - Fs) / F0
  - oracle_recovery_pct = 100 * (Os - Fs) / Fs
  - baseline_gap_to_oracle_pct = 100 * (Os - Bs) / Os
  - id_degradation_pct = 100 * (F0 - B0) / F0  (strictly < 2.0% to pass)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


PARITY_KEYS = ("action_dim", "obs_dim", "max_steps", "action_limit", "control_hz")


def canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_seed_manifest(manifest_path: str | Path) -> Dict[str, Any]:
    """Load and cryptographically verify probe/holdout seed manifest and disjointness."""
    path = Path(manifest_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    probe = [int(s) for s in data["probe_seeds"]]
    holdout = [int(s) for s in data["holdout_seeds"]]
    if len(probe) != 20 or len(set(probe)) != 20:
        raise ValueError(f"probe_seeds must contain exactly 20 unique seeds, got {len(probe)} ({len(set(probe))} unique)")
    if len(holdout) < 50 or len(set(holdout)) != len(holdout):
        raise ValueError(f"holdout_seeds must contain >=50 unique seeds, got {len(holdout)}")
    overlap = sorted(set(probe).intersection(holdout))
    if overlap:
        raise ValueError(f"probe_seeds and holdout_seeds are NOT disjoint: overlap={overlap[:5]}")
    proof = data.get("disjoint_proof", {})
    exp_probe_sha = canonical_sha256(probe)
    exp_holdout_sha = canonical_sha256(holdout)
    if proof.get("probe_seeds_sha256") != exp_probe_sha:
        raise ValueError("probe_seeds_sha256 mismatch in seed_manifest.json")
    if proof.get("holdout_seeds_sha256") != exp_holdout_sha:
        raise ValueError("holdout_seeds_sha256 mismatch in seed_manifest.json")
    if proof.get("intersection_count") != 0 or proof.get("disjoint_verified") is not True:
        raise ValueError("disjoint_proof not verified in seed_manifest.json")
    return {
        "manifest_path": str(path),
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe_count": len(probe),
        "holdout_count": len(holdout),
        "intersection_count": 0,
        "disjoint_verified": True,
        "probe_seeds": probe,
        "probe_seeds_sha256": exp_probe_sha,
        "holdout_seeds_sha256": exp_holdout_sha,
    }


def assert_zero_t0_leakage(obs_by_regime: Mapping[str, np.ndarray], atol: float = 1e-6) -> Dict[str, Any]:
    """Verify t=0 observations are identical across nominal and shifted physics regimes."""
    regimes = sorted(obs_by_regime.keys())
    if len(regimes) < 2:
        return {"passed": True, "regimes_checked": regimes, "max_abs_diff": 0.0, "atol": atol}
    ref_name = "id" if "id" in obs_by_regime else regimes[0]
    ref_obs = np.asarray(obs_by_regime[ref_name], dtype=np.float64)
    max_diff = 0.0
    diffs: Dict[str, float] = {}
    for name in regimes:
        if name == ref_name:
            continue
        arr = np.asarray(obs_by_regime[name], dtype=np.float64)
        if arr.shape != ref_obs.shape:
            raise AssertionError(f"t=0 obs shape mismatch between {ref_name} {ref_obs.shape} and {name} {arr.shape}")
        d = float(np.max(np.abs(arr - ref_obs))) if arr.size else 0.0
        diffs[name] = d
        max_diff = max(max_diff, d)
        if d > atol:
            raise AssertionError(f"t=0 leakage detected between {ref_name} and {name}: max_abs_diff={d:.3e} > atol={atol:.3e}")
    return {"passed": True, "ref_regime": ref_name, "max_abs_diff": max_diff, "per_regime_max_diff": diffs, "atol": atol}


def assert_arm_parity(arm_configs: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Verify all compared arms share identical (action_dim, obs_dim, max_steps, action_limit, control_hz)."""
    arms = sorted(arm_configs.keys())
    if not arms:
        raise AssertionError("arm_configs cannot be empty")
    ref_arm = arms[0]
    ref_cfg = arm_configs[ref_arm]
    for k in PARITY_KEYS:
        if k not in ref_cfg:
            raise AssertionError(f"Missing parity key '{k}' in arm '{ref_arm}'")
    for arm in arms[1:]:
        cfg = arm_configs[arm]
        for k in PARITY_KEYS:
            if k not in cfg:
                raise AssertionError(f"Missing parity key '{k}' in arm '{arm}'")
            if cfg[k] != ref_cfg[k]:
                raise AssertionError(f"Arm parity mismatch on '{k}': {ref_arm}={ref_cfg[k]!r} vs {arm}={cfg[k]!r}")
    return {
        "passed": True,
        "arms_checked": arms,
        "parity_spec": {k: ref_cfg[k] for k in PARITY_KEYS},
    }


def _safe_pct_ratio(num: float, den: float) -> float | None:
    if abs(den) < 1e-12:
        return None
    return 100.0 * float(num) / float(den)


def paired_cluster_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    mode: str = "diff",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired cluster bootstrap over independent seed clusters.

    mode:
      - "diff": mean(a - b)
      - "rel_pct": 100 * (mean(a) - mean(b)) / mean(b)
      - "drop_pct": 100 * (mean(a) - mean(b)) / mean(a)
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Invalid paired arrays: {a.shape} vs {b.shape}")
    n = a.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    a_boot = a[idx].mean(axis=1)
    b_boot = b[idx].mean(axis=1)

    if mode == "diff":
        point = float(a.mean() - b.mean())
        samples = a_boot - b_boot
    elif mode == "rel_pct":
        point = _safe_pct_ratio(float(a.mean() - b.mean()), float(b.mean()))
        valid = np.abs(b_boot) >= 1e-12
        samples = 100.0 * (a_boot[valid] - b_boot[valid]) / b_boot[valid]
    elif mode == "drop_pct":
        point = _safe_pct_ratio(float(a.mean() - b.mean()), float(a.mean()))
        valid = np.abs(a_boot) >= 1e-12
        samples = 100.0 * (a_boot[valid] - b_boot[valid]) / a_boot[valid]
    else:
        raise ValueError(f"Unknown bootstrap mode: {mode}")

    if samples.size == 0 or point is None:
        return {"point": point, "ci95": [None, None], "n_clusters": int(n)}
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "ci95": [float(lo), float(hi)], "n_clusters": int(n)}


def compute_bucket_metrics(
    seed_ids: Sequence[int],
    f0_by_seed: Mapping[int, float],
    fs_by_seed: Mapping[int, float],
    os_by_seed: Mapping[int, float],
    baselines_shift: Mapping[str, Mapping[int, float]],
    baselines_id: Mapping[str, Mapping[int, float]],
    *,
    n_boot: int = 2000,
    boot_seed: int = 42,
) -> Dict[str, Any]:
    """Compute all registered metrics for a single (task, shift_bucket) slice."""
    seeds = list(seed_ids)
    f0 = np.array([f0_by_seed[s] for s in seeds], dtype=np.float64)
    fs = np.array([fs_by_seed[s] for s in seeds], dtype=np.float64)
    os_arr = np.array([os_by_seed[s] for s in seeds], dtype=np.float64)

    mean_f0 = float(f0.mean())
    mean_fs = float(fs.mean())
    mean_os = float(os_arr.mean())

    frozen_drop = paired_cluster_bootstrap_ci(f0, fs, mode="drop_pct", n_boot=n_boot, seed=boot_seed)
    oracle_rec = paired_cluster_bootstrap_ci(os_arr, fs, mode="rel_pct", n_boot=n_boot, seed=boot_seed + 1)
    oracle_abs = paired_cluster_bootstrap_ci(os_arr, fs, mode="diff", n_boot=n_boot, seed=boot_seed + 2)

    arm_metrics: Dict[str, Any] = {}
    for arm_name, bs_map in sorted(baselines_shift.items()):
        bs = np.array([bs_map[s] for s in seeds], dtype=np.float64)
        b0_map = baselines_id.get(arm_name, {})
        has_id = all(s in b0_map for s in seeds)
        b0 = np.array([b0_map[s] for s in seeds], dtype=np.float64) if has_id else None

        gap_pct = paired_cluster_bootstrap_ci(os_arr, bs, mode="drop_pct", n_boot=n_boot, seed=boot_seed + 10)
        gap_abs = paired_cluster_bootstrap_ci(os_arr, bs, mode="diff", n_boot=n_boot, seed=boot_seed + 11)
        vs_fs_abs = paired_cluster_bootstrap_ci(bs, fs, mode="diff", n_boot=n_boot, seed=boot_seed + 12)
        id_deg = (
            paired_cluster_bootstrap_ci(f0, b0, mode="drop_pct", n_boot=n_boot, seed=boot_seed + 13)
            if b0 is not None
            else {"point": None, "ci95": [None, None], "n_clusters": 0}
        )
        arm_metrics[arm_name] = {
            "Bs_mean": float(bs.mean()),
            "B0_mean": float(b0.mean()) if b0 is not None else None,
            "baseline_gap_to_oracle_pct": gap_pct,
            "baseline_gap_to_oracle_abs": gap_abs,
            "baseline_gap_to_oracle_norm_f0_pct": _safe_pct_ratio(mean_os - float(bs.mean()), mean_f0),
            "delta_vs_frozen_shift_abs": vs_fs_abs,
            "delta_vs_frozen_shift_norm_f0_pct": _safe_pct_ratio(float(bs.mean()) - mean_fs, mean_f0),
            "id_degradation_pct": id_deg,
        }

    return {
        "n_paired_seeds": len(seeds),
        "F0_mean": mean_f0,
        "Fs_mean": mean_fs,
        "Os_mean": mean_os,
        "frozen_drop_pct": frozen_drop,
        "oracle_recovery_pct": oracle_rec,
        "oracle_recovery_abs": oracle_abs,
        "oracle_recovery_norm_f0_pct": _safe_pct_ratio(mean_os - mean_fs, mean_f0),
        "deployable_baselines": arm_metrics,
    }


def evaluate_stage0a_verdict(
    aggregate_metrics: Mapping[str, Any],
    *,
    n_valid_seeds: int,
    simnorm_sparse_verified: bool | None = None,
) -> Dict[str, Any]:
    """Evaluate Stage-0a hard stop / headroom criteria from plan.json."""
    if n_valid_seeds < 20:
        return {
            "disposition": "unresolved",
            "reason": f"valid independent probe seeds {n_valid_seeds} < 20",
            "checks": {},
        }

    drop_pct = aggregate_metrics["frozen_drop_pct"]["point"]
    oracle_rec_pct = aggregate_metrics["oracle_recovery_pct"]["point"]
    baselines = aggregate_metrics["deployable_baselines"]

    if drop_pct is None or oracle_rec_pct is None or not baselines:
        return {"disposition": "unresolved", "reason": "missing core aggregate metrics", "checks": {}}

    # Find strongest deployable baseline (smallest gap to Oracle)
    strongest_arm = None
    min_gap_pct = None
    max_id_deg_pct = None
    for arm, m in baselines.items():
        g = m["baseline_gap_to_oracle_pct"]["point"]
        if g is not None and (min_gap_pct is None or g < min_gap_pct):
            min_gap_pct = g
            strongest_arm = arm
        deg = m["id_degradation_pct"]["point"]
        if deg is not None and (max_id_deg_pct is None or deg > max_id_deg_pct):
            max_id_deg_pct = deg

    c_drop = drop_pct >= 15.0
    c_oracle = oracle_rec_pct >= 12.0
    c_gap = (min_gap_pct is not None) and (min_gap_pct >= 5.0)
    # ID guard: strictly < 2.0% (exact 2.0% does NOT pass)
    c_id_guard_note = (max_id_deg_pct is None) or (max_id_deg_pct < 2.0)

    checks = {
        "frozen_drop_ge_15pct": {"passed": bool(c_drop), "value": drop_pct, "threshold": 15.0},
        "oracle_recovery_ge_12pct": {"passed": bool(c_oracle), "value": oracle_rec_pct, "threshold": 12.0},
        "all_deployable_gap_ge_5pct": {
            "passed": bool(c_gap),
            "strongest_deployable_arm": strongest_arm,
            "min_gap_pct": min_gap_pct,
            "threshold": 5.0,
        },
        "simnorm_sparse_verified": simnorm_sparse_verified,
        "id_degradation_strictly_lt_2pct_max_arm": {
            "passed": bool(c_id_guard_note),
            "max_id_deg_pct": max_id_deg_pct,
            "threshold": 2.0,
        },
    }

    if not c_drop or not c_oracle or not c_gap:
        reasons = []
        if not c_drop:
            reasons.append(f"frozen_drop={drop_pct:.2f}% < 15%")
        if not c_oracle:
            reasons.append(f"oracle_recovery={oracle_rec_pct:.2f}% < 12%")
        if not c_gap:
            reasons.append(f"strongest_baseline({strongest_arm})_gap={min_gap_pct:.2f}% < 5%")
        return {"disposition": "refute_stop", "reason": "; ".join(reasons), "checks": checks}

    return {
        "disposition": "support_headroom",
        "reason": "All Stage-0a headroom thresholds passed (frozen drop >=15%, Oracle recovery >=12%, all deployable baselines gap >=5%).",
        "checks": checks,
    }
