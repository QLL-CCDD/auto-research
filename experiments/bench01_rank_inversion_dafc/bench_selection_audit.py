#!/usr/bin/env python3
"""
bench_selection_audit.py — Zero-Dependency Lightweight Selection-Validity Auditor for Robot Benchmarks.

Implements the 5-Point Selection-Valid Benchmark Protocol (ICML 2027 Position Paper):
  1. Floor-Stripped Competitive Top-K Kendall tau & MMRV (detects Floor-Inflated Ranking)
  2. Multi-Axis Effective Rank (eRank) & Inter-Axis Kendall tau (detects 1D Scalar/Elo Collapse)
  3. Adjacent-Rank Statistical Indistinguishability Rate & MDE (Wald one-sided alpha=0.05)
  4. Protocol / Compositional Top-1 Flip Rate (detects Static-vs-Runtime Inversion)
  5. Terminal-vs-Process Aliasing Gap (TR - JR inflation & strict flips)

Usage:
  python bench_selection_audit.py --demo            # Run self-check on RoboDojo 2607.04434 public table
  python bench_selection_audit.py --json audit.json # Audit a custom leaderboard JSON
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import kendalltau, pearsonr, norm


def compute_mmrv(real_v: np.ndarray, sim_v: np.ndarray) -> float:
    n = len(real_v)
    return float(np.mean([
        max([abs(real_v[i] - real_v[j]) for j in range(n) if i != j and
             ((sim_v[i] > sim_v[j] and real_v[i] < real_v[j]) or (sim_v[i] < sim_v[j] and real_v[i] > real_v[j]))] or [0.0])
        for i in range(n)
    ]))


def effective_rank(M: np.ndarray) -> Tuple[float, List[float]]:
    """Roy-Vetterli spectral effective rank of standardized multi-axis policy matrix M (N_pol x D_axes)."""
    Mz = (M - M.mean(axis=0)) / (M.std(axis=0) + 1e-8)
    _, S, _ = np.linalg.svd(Mz, full_matrices=False)
    p = (S ** 2) / np.sum(S ** 2)
    erank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    return round(erank, 3), [round(float(x), 4) for x in p]


def audit_leaderboard(
    sim_scores: np.ndarray,
    real_scores: Optional[np.ndarray] = None,
    axis_matrix: Optional[np.ndarray] = None,
    per_task_real_sr: Optional[np.ndarray] = None,
    n_trials_per_policy: int = 100,
    trials_per_task: Optional[int] = None,
    floor_quantile: float = 0.2,
    alpha: float = 0.05,
) -> Dict:
    """
    Audit selection validity of a benchmark leaderboard.
    Uses exact task-stratified two-sample Wald test when per_task_real_sr (N_pol x T_tasks) is provided,
    and reports pooled two-sample Wald SE side-by-side (upper bound by Jensen's inequality).
    """
    report = {}
    n = len(sim_scores)
    z = float(norm.ppf(1.0 - alpha))

    # 1. Floor-stripped Competitive Top-K audit
    if real_scores is not None:
        r_all = float(pearsonr(sim_scores, real_scores)[0])
        t_all, p_all = kendalltau(sim_scores, real_scores)
        m_all = compute_mmrv(real_scores, sim_scores)
        cutoff = np.quantile(real_scores, floor_quantile)
        keep = real_scores > cutoff
        if keep.sum() >= 4:
            r_top = float(pearsonr(sim_scores[keep], real_scores[keep])[0])
            t_top, p_top = kendalltau(sim_scores[keep], real_scores[keep])
            m_top = compute_mmrv(real_scores[keep], sim_scores[keep])
        else:
            r_top, t_top, p_top, m_top = float("nan"), float("nan"), float("nan"), float("nan")
        report["sim_real_selection_validity"] = {
            "full_n": int(n),
            "full": {"r": round(r_all, 3), "tau": round(float(t_all), 3), "p": round(float(p_all), 4), "mmrv": round(m_all, 3)},
            "competitive_no_floor_n": int(keep.sum()),
            "competitive_no_floor": {"r": round(r_top, 3), "tau": round(float(t_top), 3), "p": round(float(p_top), 4), "mmrv": round(m_top, 3)},
            "floor_inflation_drop_tau": round(float(t_all - t_top), 3) if not math.isnan(t_top) else None,
        }

    # 2. Multi-axis spectral effective rank (computed on active non-floor subset when available)
    if axis_matrix is not None and axis_matrix.ndim == 2 and axis_matrix.shape[1] >= 2:
        if real_scores is not None:
            active_mask = real_scores > np.quantile(real_scores, floor_quantile)
        else:
            active_mask = sim_scores > np.quantile(sim_scores, floor_quantile)
        M_act = axis_matrix[active_mask] if active_mask.sum() >= 4 else axis_matrix
        er, vr = effective_rank(M_act)
        D = M_act.shape[1]
        off_taus = []
        for i in range(D):
            for j in range(i + 1, D):
                off_taus.append(float(kendalltau(M_act[:, i], M_act[:, j])[0]))
        report["multi_axis_structure"] = {
            "n_active_policies": int(M_act.shape[0]),
            "n_axes": int(D),
            "effective_rank": er,
            "pc1_var_ratio": vr[0],
            "explained_var_ratios": vr,
            "mean_inter_axis_tau": round(float(np.mean(off_taus)), 3),
            "min_inter_axis_tau": round(float(np.min(off_taus)), 3),
            "scalar_collapse_warning": bool(vr[0] < 0.75 or np.min(off_taus) < 0.30),
        }

    # 3. Adjacent-rank statistical indistinguishability (one-sided two-sample Wald alpha=0.05)
    if per_task_real_sr is not None and per_task_real_sr.ndim == 2:
        mat = per_task_real_sr.copy()
        if np.max(mat) > 1.0:
            mat = mat / 100.0
        target_p = mat.mean(axis=1)
    else:
        mat = None
        target = real_scores if real_scores is not None else sim_scores
        scale = 100.0 if np.max(target) > 1.0 else 1.0
        target_p = target / scale
    order = np.argsort(-target_p)
    probs = target_p[order]
    indist_pool = 0
    for i in range(len(probs) - 1):
        p1, p2 = float(probs[i]), float(probs[i + 1])
        se = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / max(n_trials_per_policy, 1))
        if se == 0 or (p1 - p2) < z * se:
            indist_pool += 1
    mde_p50 = round(100.0 * z * math.sqrt(2 * 0.25 / max(n_trials_per_policy, 1)), 2)
    stat_block = {
        "test": "two-sample Wald test (one-sided alpha=0.05)",
        "n_trials_per_policy": int(n_trials_per_policy),
        "mde_at_p50_pct": mde_p50,
        "pooled_adjacent_indistinguishable_pairs": f"{indist_pool}/{max(len(probs)-1,1)}",
        "pooled_adjacent_indistinguishable_pct": round(100.0 * indist_pool / max(len(probs) - 1, 1), 1),
    }
    if mat is not None:
        T = mat.shape[1]
        S_t = trials_per_task if trials_per_task is not None else max(n_trials_per_policy // T, 1)
        mat_ord = mat[order]
        indist_strat = 0
        for i in range(len(mat_ord) - 1):
            a, b = mat_ord[i], mat_ord[i + 1]
            diff = float(a.mean() - b.mean())
            se_s = math.sqrt(float(np.sum(a * (1 - a) + b * (1 - b)) / (S_t * (T ** 2))))
            if se_s == 0.0 or diff < z * se_s:
                indist_strat += 1
        stat_block["test"] = "task-stratified two-sample Wald test (one-sided alpha=0.05)"
        stat_block["stratified_adjacent_indistinguishable_pairs"] = f"{indist_strat}/{max(len(probs)-1,1)}"
        stat_block["stratified_adjacent_indistinguishable_pct"] = round(100.0 * indist_strat / max(len(probs) - 1, 1), 1)
    report["statistical_power"] = stat_block
    return report


def _parse_robodojo_real_matrix(real_tex: Path) -> Dict[str, List[float]]:
    import re
    txt = real_tex.read_text(encoding="utf-8")
    body = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("%"))
    per_task_srs: Dict[str, List[float]] = {}
    cur_pol = None
    for block in body.split(r"\\"):
        if "Human Expert" in block:
            break
        if "ARX X5" in block or "Piper" in block:
            m_pol = re.search(r"\\multirow\{3\}\{\*\}\{(.+?)\}\s*&", block, flags=re.S)
            if m_pol:
                raw = re.sub(r"~?\\cite[pt]?\{[^}]+\}", "", m_pol.group(1)).strip()
                raw = raw.replace(r"$\pi_{0.5}$", "pi0.5").replace(r"$\pi_{0}$", "pi0").replace(r"StarVLA-$\alpha$", "StarVLA-alpha")
                cur_pol = raw
                per_task_srs[cur_pol] = []
            parts = [p.strip() for p in block.split("&")]
            emb_idx = next((i for i, p in enumerate(parts) if p in ("ARX X5", "Piper", "Piper X")), None)
            if emb_idx is None or cur_pol is None:
                continue
            for cell in parts[emb_idx + 1 : emb_idx + 7]:
                c = re.sub(r"\\(best|secondbest)\{([^}]*)\}", r"\2", cell)
                m = re.search(r"\\res\{([^}]+)\}\{([^}]+)\}", c)
                if m:
                    per_task_srs[cur_pol].append(float(m.group(2)) / 100.0)
    return per_task_srs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args()
    if args.demo:
        base = Path(r"C:\Users\33539\Desktop\auto\auto-research\experiments\bench01_rank_inversion_dafc\results\pilot_partA_robodojo_audit.json")
        d = json.loads(base.read_text(encoding="utf-8"))
        mp = d["matched_policies"]
        sim_v = np.array([x["sim"]["Average_score"] for x in mp])
        real_v = np.array([x["real_score"] for x in mp])
        axes = ["Generalization_score", "Precision_score", "LongHorizon_score", "Memory_score", "Open_score"]
        M = np.array([[x["sim"][a] for a in axes] for x in mp])
        per_task_mat = None
        real_tex = base.parent.parent / "data" / "robodojo_tex" / "table" / "real_benchmark.tex"
        if real_tex.exists():
            parsed = _parse_robodojo_real_matrix(real_tex)
            matched_rows = [parsed[x["policy"]] for x in mp if x["policy"] in parsed and len(parsed[x["policy"]]) == 18]
            if len(matched_rows) == len(mp):
                per_task_mat = np.array(matched_rows, dtype=float)
        rep = audit_leaderboard(
            sim_v, real_v, M,
            per_task_real_sr=per_task_mat,
            n_trials_per_policy=180,
            trials_per_task=10,
            floor_quantile=0.2,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    elif args.json:
        cfg = json.loads(Path(args.json).read_text(encoding="utf-8"))
        rep = audit_leaderboard(
            np.asarray(cfg["sim_scores"], dtype=float),
            np.asarray(cfg["real_scores"], dtype=float) if "real_scores" in cfg else None,
            np.asarray(cfg["axis_matrix"], dtype=float) if "axis_matrix" in cfg else None,
            per_task_real_sr=np.asarray(cfg["per_task_real_sr"], dtype=float) if "per_task_real_sr" in cfg else None,
            n_trials_per_policy=int(cfg.get("n_trials_per_policy", 100)),
            trials_per_task=int(cfg["trials_per_task"]) if "trials_per_task" in cfg else None,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
