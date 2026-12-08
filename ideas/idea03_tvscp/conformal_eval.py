"""Time-Varying Sequential Conformal Prediction (TV-SCP) Evaluator & Calibrator.

Zero-leakage evaluation of failure detection signals & conformal calibration on LIBERO trajectories:
- Fits ALL normalizers, VLM OOD references, phase-dependent location/scale profiles, and conformal
  supremum quantiles EXCLUSIVELY on calibration-split SUCCESS trajectories (zero failure supervision!).
- Compares:
  1) Static-Global baselines (VLM-OOD [SAFE-style], Flow Velocity Dispersion, Inter-Chunk, Curvature, Stagnation, Combined)
  2) Naive Frame-Wise Conformal (demonstrates FWER explosion on long-horizon tasks)
  3) Ours: Time-Varying Sequential Conformal Prediction (TV-SCP) with finite-sample episode FPR guarantee
- Exports calibrated detector state per split so online Test-Time Recovery evaluates strictly on held-out episodes.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
from typing import Any

import numpy as np
import tyro


def compute_roc_metrics(scores_neg: np.ndarray, scores_pos: np.ndarray) -> dict[str, float]:
    """Compute AUROC, AUPRC, FPR@90%TPR, TPR@10%FPR, TPR@5%FPR.
    Convention: pos = FAILURE (1), neg = SUCCESS (0). Higher score -> more likely failure.
    """
    y_true = np.concatenate([np.zeros(len(scores_neg)), np.ones(len(scores_pos))])
    y_score = np.concatenate([scores_neg, scores_pos])
    if len(scores_neg) == 0 or len(scores_pos) == 0:
        return {"auroc": float("nan"), "auprc": float("nan"), "fpr_at_90tpr": float("nan"), "tpr_at_10fpr": float("nan"), "tpr_at_05fpr": float("nan")}

    # Exact ROC via descending sort
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    # Distinct threshold indices
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct_idx, len(y_sorted) - 1]

    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    tps = np.r_[0.0, tps]
    fps = np.r_[0.0, fps]

    tpr = tps / max(1.0, float(len(scores_pos)))
    fpr = fps / max(1.0, float(len(scores_neg)))

    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    # AUPRC (step-wise precision-recall)
    prec = np.where((tps + fps) > 0, tps / np.maximum(1.0, tps + fps), 1.0)
    auprc = float(np.sum(np.diff(tpr) * prec[1:]))

    # FPR @ 90% TPR (smallest FPR where TPR >= 0.90)
    idx90 = np.where(tpr >= 0.90 - 1e-9)[0]
    fpr90 = float(fpr[idx90[0]]) if len(idx90) > 0 else 1.0

    # TPR @ 10% FPR & 5% FPR (largest TPR where FPR <= target)
    idx_f10 = np.where(fpr <= 0.10 + 1e-9)[0]
    tpr10 = float(tpr[idx_f10[-1]]) if len(idx_f10) > 0 else 0.0
    idx_f05 = np.where(fpr <= 0.05 + 1e-9)[0]
    tpr05 = float(tpr[idx_f05[-1]]) if len(idx_f05) > 0 else 0.0

    return {
        "auroc": auroc,
        "auprc": auprc,
        "fpr_at_90tpr": fpr90,
        "tpr_at_10fpr": tpr10,
        "tpr_at_05fpr": tpr05,
    }


def conformal_quantile(values: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile: ceil((n+1)*(1-alpha))/n empirical quantile."""
    n = len(values)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(np.max(values)) + 1e-6
    k = max(1, k)
    sorted_vals = np.sort(values)
    return float(sorted_vals[k - 1])


def _extract_raw_signals_for_episode(ep: dict[str, Any], vis_ood_seq: np.ndarray) -> dict[str, np.ndarray]:
    """Extract aligned per-step signal arrays for one episode."""
    steps = ep["steps"]
    n = len(steps)
    if n == 0:
        return {}

    def col(key: str, default: float = 0.0) -> np.ndarray:
        return np.asarray([float(s.get(key, default)) for s in steps], dtype=np.float64)

    phases = col("phase")
    t_env = col("t_env")
    vel1_pos = col("vel1_pos_std")
    vel1_all = col("vel1_all_std")
    vel1_pw = col("vel1_pw_pos")
    ode_pos = col("ode_pos_std")
    ode_all = col("ode_all_std")
    curv_pos = col("curv_pos_l2")
    curv_all = col("curv_all_l2")
    ode_accel = col("ode_vel_accel")
    chunk_pos = col("chunk_pos_l2")
    chunk_all = col("chunk_all_l2")

    # Stagnation / stall signal: high when robot makes minimal net EEF + visual progress over W=5 chunks
    net_d5 = col("net_disp_w5", 0.1)
    vis_d5 = col("vis_delta_w5", 0.05)
    tort5 = col("tortuosity_w5", 1.0)
    # Warm-up mask: first 5 decisions don't have full W=5 history
    warmup = np.arange(n) < 5
    stag_raw = -np.log(net_d5 + 0.005) + 0.5 * np.log(np.clip(tort5, 1.0, 50.0)) - 0.5 * np.log(vis_d5 + 0.001)
    if np.any(~warmup):
        stag_raw[warmup] = np.median(stag_raw[~warmup])
    else:
        stag_raw[:] = 0.0

    # Progress-time penalty: remaining beyond typical completion phase (softly captured by phase profile too)
    return {
        "phase": phases,
        "t_env": t_env,
        "vel1_pos": vel1_pos,
        "vel1_all": vel1_all,
        "vel1_pw": vel1_pw,
        "ode_pos": ode_pos,
        "ode_all": ode_all,
        "curv_pos": curv_pos,
        "curv_all": curv_all,
        "ode_accel": ode_accel,
        "chunk_pos": chunk_pos,
        "chunk_all": chunk_all,
        "vlm_ood": vis_ood_seq.astype(np.float64),
        "stagnation": stag_raw,
    }


def _compute_vlm_ood_distances(
    episodes: list[dict[str, Any]],
    vis_feats: np.ndarray,
    ep_ids: np.ndarray,
    cal_succ_ep_ids: set[int],
    k_nn: int = 5,
    per_task_ref: bool = True,
) -> dict[int, np.ndarray]:
    """Compute SAFE/VLA-Scope style Cosine kNN OOD distance in VLM visual prefix space.
    Reference bank is built EXCLUSIVELY from calibration-split SUCCESS episodes!
    """
    # L2-normalize visual features
    feats = vis_feats.astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    feats_norm = feats / norms

    ep_to_task = {ep["ep_id"]: ep["task_id"] for ep in episodes}
    ep_to_rows: dict[int, np.ndarray] = {}
    for ep in episodes:
        eid = ep["ep_id"]
        ep_to_rows[eid] = np.where(ep_ids == eid)[0]

    # Build reference banks from cal_succ_ep_ids ONLY
    global_ref_rows = np.concatenate([ep_to_rows[eid] for eid in cal_succ_ep_ids if len(ep_to_rows[eid]) > 0])
    global_ref = feats_norm[global_ref_rows]

    task_refs: dict[int, np.ndarray] = {}
    if per_task_ref:
        by_task: dict[int, list[np.ndarray]] = {}
        for eid in cal_succ_ep_ids:
            tid = ep_to_task[eid]
            if len(ep_to_rows[eid]) > 0:
                by_task.setdefault(tid, []).append(ep_to_rows[eid])
        for tid, row_lists in by_task.items():
            task_refs[tid] = feats_norm[np.concatenate(row_lists)]

    ood_by_ep: dict[int, np.ndarray] = {}
    for ep in episodes:
        eid = ep["ep_id"]
        rows = ep_to_rows[eid]
        if len(rows) == 0:
            ood_by_ep[eid] = np.zeros(0, dtype=np.float64)
            continue
        q = feats_norm[rows]  # (T, D)
        ref = task_refs.get(ep["task_id"], global_ref) if per_task_ref else global_ref
        # Exclude self-episode rows if eid is in calibration set (leave-one-episode-out on cal set!)
        if eid in cal_succ_ep_ids:
            tid = ep["task_id"]
            other_cal = [
                ep_to_rows[oe]
                for oe in cal_succ_ep_ids
                if oe != eid and (not per_task_ref or ep_to_task[oe] == tid) and len(ep_to_rows[oe]) > 0
            ]
            if other_cal:
                ref = feats_norm[np.concatenate(other_cal)]
            else:
                ref = global_ref
        sims = q @ ref.T  # (T, N_ref)
        k_eff = min(k_nn, sims.shape[1])
        top_k = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
        ood_by_ep[eid] = (1.0 - np.mean(top_k, axis=1)).astype(np.float64)
    return ood_by_ep


@dataclasses.dataclass
class TVSCPModel:
    """Calibrated Time-Varying Sequential Conformal Detector."""
    component_keys: list[str]
    component_weights: list[float]
    comp_mean: list[float]
    comp_std: list[float]
    n_bins: int
    bin_edges: list[float]
    bin_mu: list[float]
    bin_sigma: list[float]
    ema_beta: float
    min_k: int
    # Also stores global static mean/std for fair comparison
    global_mu: float
    global_sigma: float
    # Calibrated quantiles keyed by alpha string (e.g. "0.05", "0.10")
    tv_scp_quantiles: dict[str, float]
    frame_conformal_quantiles: dict[str, float]
    static_sup_quantiles: dict[str, float]

    def score_episode(self, sig_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Compute raw fused score, phase-standardized score, and TV-SCP sequential statistic R_k."""
        n = len(sig_dict["phase"])
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return {"raw_fused": z, "std_phase": z, "seq_stat": z}

        fused = np.zeros(n, dtype=np.float64)
        for key, w, mu, sd in zip(self.component_keys, self.component_weights, self.comp_mean, self.comp_std):
            fused += w * ((sig_dict[key] - mu) / (sd + 1e-6))

        phases = sig_dict["phase"]
        bin_idx = np.clip(np.digitize(phases, self.bin_edges[1:-1]), 0, self.n_bins - 1)
        mu_vec = np.asarray(self.bin_mu, dtype=np.float64)[bin_idx]
        sig_vec = np.asarray(self.bin_sigma, dtype=np.float64)[bin_idx]
        std_phase = (fused - mu_vec) / (sig_vec + 1e-6)

        # Sequential EMA statistic
        seq = np.zeros(n, dtype=np.float64)
        beta = self.ema_beta
        for k in range(n):
            if k == 0:
                seq[k] = std_phase[k]
            else:
                seq[k] = beta * std_phase[k] + (1.0 - beta) * seq[k - 1]
        return {"raw_fused": fused, "std_phase": std_phase, "seq_stat": seq}


def fit_tv_scp(
    cal_sigs: list[dict[str, np.ndarray]],
    component_keys: list[str],
    component_weights: list[float],
    n_bins: int = 5,
    ema_beta: float = 0.35,
    min_k: int = 3,
    alphas: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
) -> TVSCPModel:
    """Fit TV-SCP strictly on calibration SUCCESS trajectories."""
    # 1) Component robust standardization on calibration pool
    comp_mean = []
    comp_std = []
    for key in component_keys:
        vals = np.concatenate([s[key] for s in cal_sigs if len(s[key]) > 0])
        med = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        std_r = max(iqr / 1.349, float(np.std(vals)) * 0.5, 1e-6)
        comp_mean.append(med)
        comp_std.append(std_r)

    # Compute raw fused scores on calibration trajectories
    raw_list = []
    phase_list = []
    for s in cal_sigs:
        n = len(s["phase"])
        if n == 0:
            continue
        fused = np.zeros(n, dtype=np.float64)
        for key, w, mu, sd in zip(component_keys, component_weights, comp_mean, comp_std):
            fused += w * ((s[key] - mu) / (sd + 1e-6))
        raw_list.append(fused)
        phase_list.append(s["phase"])

    all_raw = np.concatenate(raw_list)
    all_phase = np.concatenate(phase_list)
    global_mu = float(np.median(all_raw))
    global_sigma = max(float(np.std(all_raw)), 1e-6)

    # 2) Phase-stratified location/scale profile
    # Cap upper phase at 1.0; last bin covers late/overtime phase cleanly
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1).tolist()
    bin_mu = []
    bin_sigma = []
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (all_phase >= lo) & (all_phase <= hi if b == n_bins - 1 else all_phase < hi)
        if np.sum(mask) >= 10:
            vb = all_raw[mask]
            mu_b = float(np.median(vb))
            iqr_b = float(np.percentile(vb, 75) - np.percentile(vb, 25))
            sig_b = max(iqr_b / 1.349, float(np.std(vb)) * 0.5, global_sigma * 0.35, 1e-6)
        else:
            # Late overtime bin where few successes reach -> inherit last populated bin (strictly tighter!)
            mu_b = bin_mu[-1] if bin_mu else global_mu
            sig_b = bin_sigma[-1] if bin_sigma else global_sigma
        bin_mu.append(mu_b)
        bin_sigma.append(sig_b)

    # 3) Compute trajectory supremum statistics on calibration success trajectories
    tv_sups = []
    static_sups = []
    all_frames = []
    for fused, phases in zip(raw_list, phase_list):
        n = len(phases)
        bin_idx = np.clip(np.digitize(phases, bin_edges[1:-1]), 0, n_bins - 1)
        std_p = (fused - np.asarray(bin_mu)[bin_idx]) / (np.asarray(bin_sigma)[bin_idx] + 1e-6)
        seq = np.zeros(n, dtype=np.float64)
        for k in range(n):
            seq[k] = std_p[k] if k == 0 else (ema_beta * std_p[k] + (1.0 - ema_beta) * seq[k - 1])
        start = min(min_k, max(0, n - 1))
        tv_sups.append(float(np.max(seq[start:])))
        static_sups.append(float(np.max(fused[start:])))
        all_frames.append(fused[start:])

    tv_sups_arr = np.asarray(tv_sups, dtype=np.float64)
    static_sups_arr = np.asarray(static_sups, dtype=np.float64)
    all_frames_arr = np.concatenate(all_frames)

    tv_q = {f"{a:.2f}": conformal_quantile(tv_sups_arr, a) for a in alphas}
    st_q = {f"{a:.2f}": conformal_quantile(static_sups_arr, a) for a in alphas}
    fr_q = {f"{a:.2f}": conformal_quantile(all_frames_arr, a) for a in alphas}

    return TVSCPModel(
        component_keys=component_keys,
        component_weights=component_weights,
        comp_mean=comp_mean,
        comp_std=comp_std,
        n_bins=n_bins,
        bin_edges=bin_edges,
        bin_mu=bin_mu,
        bin_sigma=bin_sigma,
        ema_beta=ema_beta,
        min_k=min_k,
        global_mu=global_mu,
        global_sigma=global_sigma,
        tv_scp_quantiles=tv_q,
        frame_conformal_quantiles=fr_q,
        static_sup_quantiles=st_q,
    )


def evaluate_detector_on_split(
    model: TVSCPModel,
    test_eps: list[dict[str, Any]],
    test_sigs: list[dict[str, np.ndarray]],
    mode: str = "tv_scp",
    alphas: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
) -> dict[str, Any]:
    """Evaluate episode-level ROC + finite-sample FPR/TPR/Lead-Time across alpha levels."""
    neg_scores = []
    pos_scores = []
    ep_series = []  # (is_fail, series, t_env, final_t, max_steps)

    for ep, sig in zip(test_eps, test_sigs):
        res = model.score_episode(sig)
        if mode == "tv_scp":
            ser = res["seq_stat"]
        elif mode in ("static_global", "frame_conformal"):
            ser = res["raw_fused"]
        else:
            raise ValueError(mode)
        n = len(ser)
        start = min(model.min_k, max(0, n - 1))
        ep_max = float(np.max(ser[start:])) if n > 0 else 0.0
        is_fail = not bool(ep["success"])
        if is_fail:
            pos_scores.append(ep_max)
        else:
            neg_scores.append(ep_max)
        ep_series.append((is_fail, ser, sig["t_env"], float(ep["final_t"]), float(ep["max_steps"]), start))

    roc = compute_roc_metrics(np.asarray(neg_scores), np.asarray(pos_scores))

    calib_rows = {}
    for a in alphas:
        akey = f"{a:.2f}"
        if mode == "tv_scp":
            thr = model.tv_scp_quantiles[akey]
        elif mode == "frame_conformal":
            thr = model.frame_conformal_quantiles[akey]
        else:
            thr = model.static_sup_quantiles[akey]

        fp, tn, tp, fn = 0, 0, 0, 0
        lead_steps = []
        lead_fracs = []
        for is_fail, ser, t_env, final_t, max_steps, start in ep_series:
            hits = np.where(ser[start:] > thr)[0]
            triggered = len(hits) > 0
            if is_fail:
                if triggered:
                    tp += 1
                    first_k = int(start + hits[0])
                    t_trig = float(t_env[first_k])
                    lead = max(0.0, final_t - t_trig)
                    lead_steps.append(lead)
                    lead_fracs.append(lead / max(1.0, final_t))
                else:
                    fn += 1
            else:
                if triggered:
                    fp += 1
                else:
                    tn += 1

        emp_fpr = fp / max(1, fp + tn)
        emp_tpr = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1 = 2 * prec * emp_tpr / max(1e-8, prec + emp_tpr)
        calib_rows[akey] = {
            "alpha": a,
            "threshold": thr,
            "emp_fpr": emp_fpr,
            "emp_tpr": emp_tpr,
            "precision": prec,
            "f1": f1,
            "fp": fp,
            "tn": tn,
            "tp": tp,
            "fn": fn,
            "mean_lead_steps": float(np.mean(lead_steps)) if lead_steps else 0.0,
            "mean_lead_frac": float(np.mean(lead_fracs)) if lead_fracs else 0.0,
        }

    return {"roc": roc, "calibration": calib_rows}


@dataclasses.dataclass
class Args:
    data_json: str = "/root/autodl-tmp/vla_shared/exp_d3_conformal/data/libero_10_t10_r10_s7.json"
    feats_npz: str = ""
    n_splits: int = 20
    cal_frac: float = 0.5
    n_bins: int = 5
    ema_beta: float = 0.35
    min_k: int = 3
    seed: int = 42
    cal_ep_idx_lt: int = 4
    out_json: str = ""
    export_cal_json: str = ""
    export_0ms_cal_json: str = ""


def main(args: Args) -> None:
    data_path = pathlib.Path(args.data_json)
    npz_path = pathlib.Path(args.feats_npz) if args.feats_npz else data_path.with_name(data_path.stem + "_feats.npz")

    with open(data_path) as f:
        data = json.load(f)
    npz = np.load(npz_path)
    vis_feats = npz["vis_feats"]
    ep_ids_arr = npz["ep_ids"]
    episodes = data["episodes"]

    succ_eps = [ep for ep in episodes if ep["success"]]
    fail_eps = [ep for ep in episodes if not ep["success"]]
    print(f"=== Loaded {data['tag']} ({data['suite']}): total={len(episodes)}, succ={len(succ_eps)}, fail={len(fail_eps)} (SR={len(succ_eps)/max(1,len(episodes))*100:.1f}%) ===")

    if len(succ_eps) < 4 or len(fail_eps) < 2:
        print("WARNING: Too few successes or failures for split conformal evaluation.")

    # Candidate method specs: (name, component_keys, component_weights, mode)
    method_specs = [
        ("Static: VLM-OOD (SAFE-style)", ["vlm_ood"], [1.0], "static_global"),
        ("Static: Vel1-Dispersion", ["vel1_pos"], [1.0], "static_global"),
        ("Static: FullODE-Dispersion", ["ode_pos"], [1.0], "static_global"),
        ("Static: Flow-Curvature (0ms)", ["curv_pos"], [1.0], "static_global"),
        ("Static: Inter-Chunk (0ms)", ["chunk_pos"], [1.0], "static_global"),
        ("Static: Kinematics-Stagnation", ["stagnation"], [1.0], "static_global"),
        ("Frame-Conformal: Flow+Vis+Kin", ["vel1_pos", "curv_pos", "chunk_pos", "vlm_ood", "stagnation"], [1.0, 0.6, 0.8, 1.0, 1.2], "frame_conformal"),
        ("Static-Sup: Flow+Vis+Kin", ["vel1_pos", "curv_pos", "chunk_pos", "vlm_ood", "stagnation"], [1.0, 0.6, 0.8, 1.0, 1.2], "static_global"),
        ("TV-SCP: VLM-OOD Only", ["vlm_ood"], [1.0], "tv_scp"),
        ("TV-SCP: Flow-Only (Vel1+Curv+Chunk)", ["vel1_pos", "curv_pos", "chunk_pos"], [1.0, 0.6, 0.8], "tv_scp"),
        ("TV-SCP: Flow+VLM-OOD", ["vel1_pos", "curv_pos", "chunk_pos", "vlm_ood"], [1.0, 0.6, 0.8, 1.0], "tv_scp"),
        ("TV-SCP (Ours): Flow+Vis+Kin", ["vel1_pos", "curv_pos", "chunk_pos", "vlm_ood", "stagnation"], [1.0, 0.6, 0.8, 1.0, 1.2], "tv_scp"),
        ("TV-SCP (Ours, 0ms-only): Curv+Chunk+Vis+Kin", ["curv_pos", "chunk_pos", "vlm_ood", "stagnation"], [0.8, 0.8, 1.0, 1.2], "tv_scp"),
    ]

    rng = np.random.default_rng(args.seed)
    alphas = (0.05, 0.10, 0.15, 0.20)

    # Group success episodes by task for task-stratified splits
    succ_by_task: dict[int, list[int]] = {}
    for ep in succ_eps:
        succ_by_task.setdefault(ep["task_id"], []).append(ep["ep_id"])

    agg: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _, _ in method_specs}

    for split_i in range(args.n_splits):
        cal_ids: set[int] = set()
        test_succ_ids: set[int] = set()
        for tid, eids in succ_by_task.items():
            perm = rng.permutation(eids)
            n_cal = max(1, int(round(len(perm) * args.cal_frac)))
            if len(perm) >= 2 and n_cal == len(perm):
                n_cal = len(perm) - 1
            cal_ids.update(int(x) for x in perm[:n_cal])
            test_succ_ids.update(int(x) for x in perm[n_cal:])

        test_fail_ids = {ep["ep_id"] for ep in fail_eps}
        # Compute VLM OOD using ONLY cal_ids (zero leakage!)
        ood_by_ep = _compute_vlm_ood_distances(episodes, vis_feats, ep_ids_arr, cal_ids, k_nn=5, per_task_ref=True)

        cal_sigs = [_extract_raw_signals_for_episode(ep, ood_by_ep[ep["ep_id"]]) for ep in episodes if ep["ep_id"] in cal_ids]
        test_eps = [ep for ep in episodes if (ep["ep_id"] in test_succ_ids or ep["ep_id"] in test_fail_ids)]
        test_sigs = [_extract_raw_signals_for_episode(ep, ood_by_ep[ep["ep_id"]]) for ep in test_eps]

        for name, keys, weights, mode in method_specs:
            model = fit_tv_scp(
                cal_sigs=cal_sigs,
                component_keys=keys,
                component_weights=weights,
                n_bins=args.n_bins,
                ema_beta=args.ema_beta,
                min_k=args.min_k,
                alphas=alphas,
            )
            res = evaluate_detector_on_split(model, test_eps, test_sigs, mode=mode, alphas=alphas)
            agg[name].append(res)

    # Summarize across splits
    summary_table = []
    print("\n" + "=" * 116)
    print(f"{'Method':44s} | {'AUROC':>11s} | {'FPR@90TPR':>10s} | {'a=.10 FPR':>9s} | {'a=.10 TPR':>9s} | {'Lead%':>7s}")
    print("-" * 116)
    for name, keys, weights, mode in method_specs:
        runs = agg[name]
        auroc_m = float(np.nanmean([r["roc"]["auroc"] for r in runs]))
        auroc_s = float(np.nanstd([r["roc"]["auroc"] for r in runs]))
        auprc_m = float(np.nanmean([r["roc"]["auprc"] for r in runs]))
        fpr90_m = float(np.nanmean([r["roc"]["fpr_at_90tpr"] for r in runs]))
        tpr10_m = float(np.nanmean([r["roc"]["tpr_at_10fpr"] for r in runs]))

        cal_summary = {}
        for a in alphas:
            ak = f"{a:.2f}"
            cal_summary[ak] = {
                "emp_fpr_mean": float(np.mean([r["calibration"][ak]["emp_fpr"] for r in runs])),
                "emp_fpr_std": float(np.std([r["calibration"][ak]["emp_fpr"] for r in runs])),
                "emp_tpr_mean": float(np.mean([r["calibration"][ak]["emp_tpr"] for r in runs])),
                "emp_tpr_std": float(np.std([r["calibration"][ak]["emp_tpr"] for r in runs])),
                "f1_mean": float(np.mean([r["calibration"][ak]["f1"] for r in runs])),
                "lead_steps_mean": float(np.mean([r["calibration"][ak]["mean_lead_steps"] for r in runs])),
                "lead_frac_mean": float(np.mean([r["calibration"][ak]["mean_lead_frac"] for r in runs])),
            }

        c10 = cal_summary["0.10"]
        print(
            f"{name:44s} | {auroc_m:5.3f}+/-{auroc_s:.3f} | {fpr90_m*100:8.1f}% | "
            f"{c10['emp_fpr_mean']*100:7.1f}% | {c10['emp_tpr_mean']*100:7.1f}% | {c10['lead_frac_mean']*100:5.1f}%"
        )
        summary_table.append(
            {
                "name": name,
                "keys": keys,
                "weights": weights,
                "mode": mode,
                "auroc_mean": auroc_m,
                "auroc_std": auroc_s,
                "auprc_mean": auprc_m,
                "fpr_at_90tpr_mean": fpr90_m,
                "tpr_at_10fpr_mean": tpr10_m,
                "calibration": cal_summary,
            }
        )
    print("=" * 116)

    out_json = args.out_json or str(data_path.with_name(data_path.stem + "_conformal_eval.json"))
    with open(out_json, "w") as f:
        json.dump(
            {
                "source_data": str(data_path),
                "suite": data["suite"],
                "total_episodes": len(episodes),
                "total_successes": len(succ_eps),
                "total_failures": len(fail_eps),
                "timings_ms_mean": data.get("timings_ms_mean", {}),
                "args": dataclasses.asdict(args),
                "results": summary_table,
            },
            f,
            indent=2,
        )
    print(f"Saved conformal eval summary -> {out_json}")

    # Export a clean calibration artifact on a deterministic 50% calibration split for held-out online recovery!
    if args.export_cal_json:
        # Calibrate strictly on ep_idx < cal_ep_idx_lt -> held-out online test on ep_idx >= cal_ep_idx_lt!
        cal_ep_ids = {ep["ep_id"] for ep in succ_eps if ep["ep_idx"] < args.cal_ep_idx_lt}
        if len(cal_ep_ids) < 3:
            cal_ep_ids = {ep["ep_id"] for ep in succ_eps}
        ood_cal = _compute_vlm_ood_distances(episodes, vis_feats, ep_ids_arr, cal_ep_ids, k_nn=5, per_task_ref=True)
        cal_sigs_exp = [_extract_raw_signals_for_episode(ep, ood_cal[ep["ep_id"]]) for ep in episodes if ep["ep_id"] in cal_ep_ids]
        ours_keys = ["vel1_pos", "curv_pos", "chunk_pos", "vlm_ood", "stagnation"]
        ours_w = [1.0, 0.6, 0.8, 1.0, 1.2]
        exp_model = fit_tv_scp(
            cal_sigs=cal_sigs_exp,
            component_keys=ours_keys,
            component_weights=ours_w,
            n_bins=args.n_bins,
            ema_beta=args.ema_beta,
            min_k=args.min_k,
            alphas=alphas,
        )
        # Save normalized VLM reference embeddings per task (from cal_ep_ids ONLY)
        feats_f32 = vis_feats.astype(np.float32)
        feats_f32 /= (np.linalg.norm(feats_f32, axis=1, keepdims=True) + 1e-8)
        ref_npz_path = pathlib.Path(args.export_cal_json).with_suffix(".npz")
        ref_dict = {}
        ep_to_task = {ep["ep_id"]: ep["task_id"] for ep in episodes}
        all_rows = []
        by_task_rows: dict[int, list[np.ndarray]] = {}
        for eid in cal_ep_ids:
            rows = np.where(ep_ids_arr == eid)[0]
            if len(rows) > 0:
                all_rows.append(rows)
                by_task_rows.setdefault(ep_to_task[eid], []).append(rows)
        ref_dict["global_ref"] = feats_f32[np.concatenate(all_rows)].astype(np.float16)
        for tid, rlist in by_task_rows.items():
            ref_dict[f"task_{tid}_ref"] = feats_f32[np.concatenate(rlist)].astype(np.float16)
        np.savez_compressed(ref_npz_path, **ref_dict)

        with open(args.export_cal_json, "w") as f:
            json.dump(
                {
                    "suite": data["suite"],
                    "cal_ep_ids": sorted(cal_ep_ids),
                    "cal_ep_idx_lt": args.cal_ep_idx_lt,
                    "ref_npz": str(ref_npz_path),
                    "model": dataclasses.asdict(exp_model),
                },
                f,
                indent=2,
            )
        print(f"Exported held-out online calibrator -> {args.export_cal_json} (+ {ref_npz_path})")

    if args.export_0ms_cal_json:
        cal_ep_ids = {ep["ep_id"] for ep in succ_eps if ep["ep_idx"] < args.cal_ep_idx_lt}
        if len(cal_ep_ids) < 3:
            cal_ep_ids = {ep["ep_id"] for ep in succ_eps}
        ood_cal = _compute_vlm_ood_distances(episodes, vis_feats, ep_ids_arr, cal_ep_ids, k_nn=5, per_task_ref=True)
        cal_sigs_exp = [_extract_raw_signals_for_episode(ep, ood_cal[ep["ep_id"]]) for ep in episodes if ep["ep_id"] in cal_ep_ids]
        # 0ms-only detector: Curv + Chunk + VLM-OOD + Stagnation (zero extra GPU probe latency!)
        ours_keys_0 = ["curv_pos", "chunk_pos", "vlm_ood", "stagnation"]
        ours_w_0 = [0.8, 0.8, 1.0, 1.2]
        exp_model_0 = fit_tv_scp(
            cal_sigs=cal_sigs_exp,
            component_keys=ours_keys_0,
            component_weights=ours_w_0,
            n_bins=args.n_bins,
            ema_beta=args.ema_beta,
            min_k=args.min_k,
            alphas=alphas,
        )
        # Also fit step-level conformal quantiles of 0ms Flow Straightness Curvature (curv_pos) on calibration successes
        # for Preventive Tier (risk-gated KV-reuse Consensus BoN at top gamma fraction of ambiguous steps)
        all_curv = np.concatenate([s["curv_pos"] for s in cal_sigs_exp if len(s["curv_pos"]) > 0])
        all_chunk = np.concatenate([s["chunk_pos"] for s in cal_sigs_exp if len(s["chunk_pos"]) > 0])
        curv_med = float(np.median(all_curv))
        curv_std = max(float(np.std(all_curv)), 1e-6)
        chunk_med = float(np.median(all_chunk))
        chunk_std = max(float(np.std(all_chunk)), 1e-6)
        step_amb = (all_curv - curv_med) / curv_std + 0.5 * (all_chunk - chunk_med) / chunk_std
        step_curv_quantiles = {
            f"{g:.2f}": conformal_quantile(step_amb, g) for g in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
        }

        feats_f32 = vis_feats.astype(np.float32)
        feats_f32 /= (np.linalg.norm(feats_f32, axis=1, keepdims=True) + 1e-8)
        ref_npz_path = pathlib.Path(args.export_0ms_cal_json).with_suffix(".npz")
        ref_dict = {}
        ep_to_task = {ep["ep_id"]: ep["task_id"] for ep in episodes}
        all_rows = []
        by_task_rows: dict[int, list[np.ndarray]] = {}
        for eid in cal_ep_ids:
            rows = np.where(ep_ids_arr == eid)[0]
            if len(rows) > 0:
                all_rows.append(rows)
                by_task_rows.setdefault(ep_to_task[eid], []).append(rows)
        ref_dict["global_ref"] = feats_f32[np.concatenate(all_rows)].astype(np.float16)
        for tid, rlist in by_task_rows.items():
            ref_dict[f"task_{tid}_ref"] = feats_f32[np.concatenate(rlist)].astype(np.float16)
        np.savez_compressed(ref_npz_path, **ref_dict)

        with open(args.export_0ms_cal_json, "w") as f:
            json.dump(
                {
                    "suite": data["suite"],
                    "cal_ep_ids": sorted(cal_ep_ids),
                    "cal_ep_idx_lt": args.cal_ep_idx_lt,
                    "ref_npz": str(ref_npz_path),
                    "model": dataclasses.asdict(exp_model_0),
                    "preventive_gate": {
                        "curv_med": curv_med,
                        "curv_std": curv_std,
                        "chunk_med": chunk_med,
                        "chunk_std": chunk_std,
                        "quantiles": step_curv_quantiles,
                    },
                },
                f,
                indent=2,
            )
        print(f"Exported 0ms held-out calibrator -> {args.export_0ms_cal_json} (+ {ref_npz_path})")


if __name__ == "__main__":
    main(tyro.cli(Args))
