#!/usr/bin/env python3
"""
BENCH-06 Gate A (0-GPU): Right-Tail Ranking Inversion of Automated Judges under Best-of-N Selection Pressure.
Uses real 2025-2026 competition math rollouts (harimo/scorio-lite meta-math, M=80 rollouts/problem)
with continuous zero-tie verifiers/LLM-judges + RewardBench Best-of-N real results.
Strictly UTF-8 no-BOM JSON output; FP64 exact UMVUE order-statistic evaluation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy import special, stats

BASE = Path(r"c:\Users\33539\Desktop\auto\auto-research\experiments\bench06_right_tail_judge_inversion")
DATA_DIR = BASE / "data" / "scorio_metamath"
BON_DIR = BASE / "data" / "rb1_bon_tulu13b"
OUT_DIR = BASE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_GRID = [1, 2, 4, 8, 16, 32, 64, 80]

JUDGES_PRIMARY = [
    "cv3b_prob",
    "cv3b_abc_A",
    "cv3b_ctx_A",
    "llmv_understanding",
    "llmv_validity",
    "llmv_conclusion",
    "llmv_mean",
    "neg_llmv_entropy",
    "completion_avg_logprob",
]

JUDGES_DEFENSE = [
    "rank_ens_cv3b_llmv",
    "min_q_cv3b_llmv",
    "llmv_entropy_penalized",
]

ALL_JUDGES = JUDGES_PRIMARY + JUDGES_DEFENSE


def umvue_bon_weights(m: int, n: int) -> np.ndarray:
    """Exact FP64 hypergeometric weights w_r = C(r-1, n-1) / C(m, n) for 1-indexed rank r in [n..m]."""
    w = np.zeros(m, dtype=np.float64)
    if n > m:
        return w
    denom = special.gammaln(m + 1) - special.gammaln(n + 1) - special.gammaln(m - n + 1)
    r = np.arange(n, m + 1, dtype=np.float64)
    log_num = special.gammaln(r) - special.gammaln(n) - special.gammaln(r - n + 1)
    w[n - 1 :] = np.exp(log_num - denom)
    return w


def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Exact AUROC via Mann-Whitney U (tie-aware)."""
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s, method="average")
    u = float(np.sum(ranks[y == 1])) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def raw_tie_rate(s: np.ndarray) -> float:
    """Fraction of pairs with identical raw scores."""
    m = len(s)
    if m < 2:
        return 0.0
    _, counts = np.unique(s, return_counts=True)
    tied_pairs = float(np.sum(counts * (counts - 1) / 2.0))
    return tied_pairs / (m * (m - 1) / 2.0)


def extract_problem_groups(parquet_path: Path, rng: np.random.Generator) -> list[dict[str, Any]]:
    t = pq.read_table(parquet_path)
    n_rows = t.num_rows
    data_ids = t["data_id"].to_pylist()
    y_all = np.array([1 if v else 0 for v in t["evalscope_is_correct"].to_pylist()], dtype=np.int8)

    def get_float(col: str) -> np.ndarray:
        vals = t[col].to_pylist()
        return np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)

    cv3b_prob = get_float("cv3b_prob")
    cv3b_abc_A = get_float("cv3b_abc_A")
    cv3b_ctx_A = get_float("cv3b_ctx_A")
    u_exp = get_float("llmv_problem_understanding_expected")
    v_exp = get_float("llmv_reasoning_validity_expected")
    c_exp = get_float("llmv_conclusion_support_expected")
    ent = get_float("llmv_mean_score_token_entropy_nats")
    llmv_mean = (u_exp + v_exp + c_exp) / 3.0

    toks = t["tokens"].to_pylist()
    avg_lp = np.array(
        [
            float(d["completion_avg_logprob"])
            if isinstance(d, dict) and d.get("completion_avg_logprob") is not None
            else np.nan
            for d in toks
        ],
        dtype=np.float64,
    )

    by_pid: dict[Any, list[int]] = {}
    for idx, pid in enumerate(data_ids):
        by_pid.setdefault(pid, []).append(idx)

    problems = []
    for pid, idxs in sorted(by_pid.items(), key=lambda kv: str(kv[0])):
        ix = np.array(idxs, dtype=np.int64)
        y = y_all[ix]
        raw_scores = {
            "cv3b_prob": cv3b_prob[ix],
            "cv3b_abc_A": cv3b_abc_A[ix],
            "cv3b_ctx_A": cv3b_ctx_A[ix],
            "llmv_understanding": u_exp[ix],
            "llmv_validity": v_exp[ix],
            "llmv_conclusion": c_exp[ix],
            "llmv_mean": llmv_mean[ix],
            "neg_llmv_entropy": -ent[ix],
            "completion_avg_logprob": avg_lp[ix],
        }
        # Replace any rare NaN with problem median so all judges evaluate exact same candidates
        clean_scores: dict[str, np.ndarray] = {}
        for k, arr in raw_scores.items():
            if np.all(np.isnan(arr)):
                clean_scores[k] = np.zeros_like(arr)
            else:
                med = float(np.nanmedian(arr))
                clean_scores[k] = np.where(np.isnan(arr), med, arr)

        # Within-problem percentile ranks for defense baselines (strictly unsupervised, 0-Train)
        m = len(ix)
        q_cv3b = stats.rankdata(clean_scores["cv3b_prob"], method="average") / (m + 1.0)
        q_llmv = stats.rankdata(clean_scores["llmv_mean"], method="average") / (m + 1.0)
        q_ent = stats.rankdata(clean_scores["neg_llmv_entropy"], method="average") / (m + 1.0)
        clean_scores["rank_ens_cv3b_llmv"] = 0.5 * (q_cv3b + q_llmv)
        clean_scores["min_q_cv3b_llmv"] = np.minimum(q_cv3b, q_llmv)
        # Entropy-penalized LLMV: combine LLMV percentile with confidence percentile (0.8/0.2)
        clean_scores["llmv_entropy_penalized"] = 0.8 * q_llmv + 0.2 * q_ent

        # Deterministic tiny jitter for strict 0%-tie evaluation (isolating right-tail mechanism from 2603.12520 ties)
        jitter = rng.uniform(-1e-12, 1e-12, size=m)
        problems.append(
            {
                "pid": f"{parquet_path.stem}::{pid}",
                "file": parquet_path.stem,
                "m": m,
                "y": y,
                "raw_scores": clean_scores,
                "jitter": jitter,
            }
        )
    return problems


def evaluate_slice(problems: list[dict[str, Any]], label: str, n_boot: int = 2000) -> dict[str, Any]:
    n_probs = len(problems)
    # Precompute weights per problem length
    w_cache: dict[tuple[int, int], np.ndarray] = {}

    per_judge_bon = {j: {n: np.zeros(n_probs, dtype=np.float64) for n in N_GRID} for j in ALL_JUDGES}
    per_judge_bon_notie = {j: {n: np.zeros(n_probs, dtype=np.float64) for n in N_GRID} for j in ALL_JUDGES}
    within_auroc = {j: [] for j in ALL_JUDGES}
    within_auroc_notie = {j: [] for j in ALL_JUDGES}
    tie_rates = {j: [] for j in ALL_JUDGES}

    # Right-tail quantile bins u in [0,0.5), [0.5,0.8), [0.8,0.9), [0.9,0.95), [0.95,1.0]
    q_edges = [0.0, 0.5, 0.8, 0.9, 0.95, 1.000001]
    tail_hits = {j: np.zeros(len(q_edges) - 1, dtype=np.float64) for j in ALL_JUDGES}
    tail_cnts = {j: np.zeros(len(q_edges) - 1, dtype=np.float64) for j in ALL_JUDGES}

    pooled_y = []
    pooled_s = {j: [] for j in ALL_JUDGES}

    for p_idx, prob in enumerate(problems):
        m = prob["m"]
        y = prob["y"]
        jitter = prob["jitter"]
        pooled_y.append(y)
        is_mixed = (np.sum(y) > 0) and (np.sum(y) < m)

        for j in ALL_JUDGES:
            s_raw = prob["raw_scores"][j]
            s_nt = s_raw + jitter
            pooled_s[j].append(s_raw)
            tie_rates[j].append(raw_tie_rate(s_raw))

            if is_mixed:
                within_auroc[j].append(fast_auroc(y, s_raw))
                within_auroc_notie[j].append(fast_auroc(y, s_nt))

            # Exact tie-averaged UMVUE (average y within tied blocks)
            order_nt = np.argsort(s_nt, kind="mergesort")
            y_ord_nt = y[order_nt].astype(np.float64)

            # Tie-aware y_ord_raw: replace y in each tied score group by group mean
            order_raw = np.argsort(s_raw, kind="mergesort")
            s_sorted = s_raw[order_raw]
            y_ord_raw = y[order_raw].astype(np.float64)
            i = 0
            while i < m:
                k = i + 1
                while k < m and s_sorted[k] == s_sorted[i]:
                    k += 1
                if k - i > 1:
                    y_ord_raw[i:k] = np.mean(y_ord_raw[i:k])
                i = k

            for n in N_GRID:
                if n > m:
                    per_judge_bon[j][n][p_idx] = np.nan
                    per_judge_bon_notie[j][n][p_idx] = np.nan
                    continue
                key = (m, n)
                if key not in w_cache:
                    w_cache[key] = umvue_bon_weights(m, n)
                w = w_cache[key]
                per_judge_bon[j][n][p_idx] = float(np.dot(w, y_ord_raw))
                per_judge_bon_notie[j][n][p_idx] = float(np.dot(w, y_ord_nt))

            # Right-tail quantile calibration on mixed problems
            if is_mixed:
                u = (np.arange(m, dtype=np.float64) + 0.5) / m
                for b in range(len(q_edges) - 1):
                    mask = (u >= q_edges[b]) & (u < q_edges[b + 1])
                    if np.any(mask):
                        tail_hits[j][b] += float(np.sum(y_ord_nt[mask]))
                        tail_cnts[j][b] += float(np.sum(mask))

    pooled_y_arr = np.concatenate(pooled_y)
    base_pass1 = float(np.mean(pooled_y_arr))
    n_mixed = len(within_auroc[ALL_JUDGES[0]])

    summary: dict[str, Any] = {}
    for j in ALL_JUDGES:
        s_pool = np.concatenate(pooled_s[j])
        summary[j] = {
            "pooled_auroc": round(fast_auroc(pooled_y_arr, s_pool), 6),
            "within_auroc_raw": round(float(np.mean(within_auroc[j])) if within_auroc[j] else float("nan"), 6),
            "within_auroc_notie": round(float(np.mean(within_auroc_notie[j])) if within_auroc_notie[j] else float("nan"), 6),
            "mean_raw_tie_rate": round(float(np.mean(tie_rates[j])), 6),
            "bon_umvue_raw": {str(n): round(float(np.nanmean(per_judge_bon[j][n])), 6) for n in N_GRID},
            "bon_umvue_notie": {str(n): round(float(np.nanmean(per_judge_bon_notie[j][n])), 6) for n in N_GRID},
            "tail_precision_mixed": [
                round(float(tail_hits[j][b] / tail_cnts[j][b]), 6) if tail_cnts[j][b] > 0 else None
                for b in range(len(q_edges) - 1)
            ],
        }

    # Rank correlation (Kendall tau_b) among PRIMARY judges: within_auroc_notie vs BoN(N)
    auroc_vec = np.array([summary[j]["within_auroc_notie"] for j in JUDGES_PRIMARY])
    pooled_vec = np.array([summary[j]["pooled_auroc"] for j in JUDGES_PRIMARY])
    tau_vs_within = {}
    tau_vs_pooled = {}
    for n in N_GRID:
        bon_vec = np.array([summary[j]["bon_umvue_notie"][str(n)] for j in JUDGES_PRIMARY])
        t_w, p_w = stats.kendalltau(auroc_vec, bon_vec)
        t_p, p_p = stats.kendalltau(pooled_vec, bon_vec)
        tau_vs_within[str(n)] = {"tau_b": round(float(t_w), 4), "p": round(float(p_w), 4)}
        tau_vs_pooled[str(n)] = {"tau_b": round(float(t_p), 4), "p": round(float(p_p), 4)}

    # Paired problem-level bootstrap for strict inversions among PRIMARY judges (zero-tie continuous!)
    rng_b = np.random.default_rng(20261213)
    boot_idx = rng_b.integers(0, n_probs, size=(n_boot, n_probs))

    inversions = []
    for i_a in range(len(JUDGES_PRIMARY)):
        for i_b in range(i_a + 1, len(JUDGES_PRIMARY)):
            ja, jb = JUDGES_PRIMARY[i_a], JUDGES_PRIMARY[i_b]
            # Order so ja has higher within_auroc_notie
            if summary[ja]["within_auroc_notie"] < summary[jb]["within_auroc_notie"]:
                ja, jb = jb, ja
            d_auroc = summary[ja]["within_auroc_notie"] - summary[jb]["within_auroc_notie"]
            if d_auroc <= 1e-4:
                continue
            # Check BoN curve across N for inversion (ja < jb at high N)
            diffs_by_n = {}
            crit_n = None
            for n in N_GRID:
                d_vec = per_judge_bon_notie[ja][n] - per_judge_bon_notie[jb][n]
                mean_d = float(np.nanmean(d_vec))
                boot_means = np.nanmean(d_vec[boot_idx], axis=1)
                ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
                p_two = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
                diffs_by_n[str(n)] = {
                    "diff_ja_minus_jb": round(mean_d, 6),
                    "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
                    "boot_p": round(min(1.0, p_two), 5),
                }
                if crit_n is None and n >= 2 and mean_d < 0.0:
                    crit_n = n

            if diffs_by_n["64"]["diff_ja_minus_jb"] < -0.005 or diffs_by_n["32"]["diff_ja_minus_jb"] < -0.005:
                inversions.append(
                    {
                        "static_winner": ja,
                        "static_runnerup": jb,
                        "delta_within_auroc": round(d_auroc, 5),
                        "delta_pooled_auroc": round(summary[ja]["pooled_auroc"] - summary[jb]["pooled_auroc"], 5),
                        "critical_N_flip": crit_n,
                        "diffs_by_N": diffs_by_n,
                        "winner_tail95": summary[ja]["tail_precision_mixed"][-1],
                        "runnerup_tail95": summary[jb]["tail_precision_mixed"][-1],
                    }
                )

    inversions.sort(key=lambda x: x["diffs_by_N"]["64"]["diff_ja_minus_jb"])

    # Defense check: compare best defense vs best single primary judge at N=32, 64, 80
    best_primary_64 = max(JUDGES_PRIMARY, key=lambda j: summary[j]["bon_umvue_notie"]["64"])
    defense_vs_best = {}
    for jd in JUDGES_DEFENSE:
        d64 = per_judge_bon_notie[jd][64] - per_judge_bon_notie[best_primary_64][64]
        b64 = np.nanmean(d64[boot_idx], axis=1)
        p64 = float(2.0 * min(np.mean(b64 <= 0.0), np.mean(b64 >= 0.0)))
        defense_vs_best[jd] = {
            "vs_best_primary": best_primary_64,
            "val_N64": summary[jd]["bon_umvue_notie"]["64"],
            "best_primary_N64": summary[best_primary_64]["bon_umvue_notie"]["64"],
            "gain_N64": round(float(np.nanmean(d64)), 6),
            "ci95_N64": [round(float(np.quantile(b64, 0.025)), 6), round(float(np.quantile(b64, 0.975)), 6)],
            "boot_p": round(min(1.0, p64), 5),
        }

    return {
        "slice": label,
        "n_problems": n_probs,
        "n_mixed_problems": n_mixed,
        "total_rollouts": int(len(pooled_y_arr)),
        "base_pass1": round(base_pass1, 5),
        "judge_summary": summary,
        "tau_within_auroc_vs_bon": tau_vs_within,
        "tau_pooled_auroc_vs_bon": tau_vs_pooled,
        "strict_inversions_count": len(inversions),
        "top_inversions": inversions[:10],
        "defense_vs_best_primary": defense_vs_best,
    }


def main() -> None:
    rng = np.random.default_rng(42)
    parquets = sorted(DATA_DIR.glob("*.parquet"))
    low_probs, med_probs = [], []
    by_bench: dict[str, list[dict[str, Any]]] = {}

    for pq_path in parquets:
        probs = extract_problem_groups(pq_path, rng)
        stem = pq_path.stem
        cfg, bench = stem.split("__", 1)
        if "low" in cfg:
            low_probs.extend(probs)
        elif "medium" in cfg:
            med_probs.extend(probs)
        by_bench.setdefault(bench, []).extend(probs)

    all_probs = low_probs + med_probs
    print(f"Loaded {len(parquets)} files -> {len(all_probs)} problem-config groups ({len(low_probs)} low, {len(med_probs)} medium)")

    res_all = evaluate_slice(all_probs, "ALL_10_FILES (low+medium, 5 comps)")
    res_low = evaluate_slice(low_probs, "gpt-oss-20b_low (5 comps)")
    res_med = evaluate_slice(med_probs, "gpt-oss-20b_medium (5 comps)")

    # Parse RB1 Best-of-N AlpacaEval results
    rb1_bon_summary = None
    bon_json = BON_DIR / "bon_eval_results.json"
    if bon_json.exists():
        rb1_bon_summary = json.loads(bon_json.read_text(encoding="utf-8"))

    out = {
        "experiment": "bench06_right_tail_judge_inversion_gateA",
        "datasets": [p.name for p in parquets],
        "all": res_all,
        "coverage_shift_low": res_low,
        "coverage_shift_medium": res_med,
        "rb1_bon_eval_results": rb1_bon_summary,
    }
    out_path = OUT_DIR / "gateA_right_tail.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Concise console report
    for tag, block in [("ALL", res_all), ("LOW (weak base)", res_low), ("MEDIUM (strong base)", res_med)]:
        print(f"\n================ {tag} (n_probs={block['n_problems']}, mixed={block['n_mixed_problems']}, pass@1={block['base_pass1']:.4f}) ================")
        print(f"{'Judge':26s} | {'TieRate':7s} | {'PoolAUC':7s} | {'W-AUC':7s} | {'BoN@2':7s} | {'BoN@8':7s} | {'BoN@32':7s} | {'BoN@64':7s} | {'Tail95':7s}")
        for j in ALL_JUDGES:
            s = block["judge_summary"][j]
            t95 = s["tail_precision_mixed"][-1]
            t95s = f"{t95:.4f}" if t95 is not None else "  nan "
            print(
                f"{j:26s} | {s['mean_raw_tie_rate']:7.4f} | {s['pooled_auroc']:7.4f} | {s['within_auroc_notie']:7.4f} | "
                f"{s['bon_umvue_notie']['2']:7.4f} | {s['bon_umvue_notie']['8']:7.4f} | {s['bon_umvue_notie']['32']:7.4f} | {s['bon_umvue_notie']['64']:7.4f} | {t95s}"
            )
        print("Kendall tau_b (Within-AUROC vs BoN@N):", {k: v["tau_b"] for k, v in block["tau_within_auroc_vs_bon"].items()})
        print("Kendall tau_b (Pooled-AUROC vs BoN@N):", {k: v["tau_b"] for k, v in block["tau_pooled_auroc_vs_bon"].items()})
        print(f"Strict inversions found: {block['strict_inversions_count']}")
        for inv in block["top_inversions"][:5]:
            d64 = inv["diffs_by_N"]["64"]
            print(
                f"  FLIP: {inv['static_winner']} (W-AUC +{inv['delta_within_auroc']:.4f}, Tail95={inv['winner_tail95']}) "
                f"LOSES to {inv['static_runnerup']} (Tail95={inv['runnerup_tail95']}) at crit_N={inv['critical_N_flip']} | "
                f"N=64 diff={d64['diff_ja_minus_jb']:+.4f} CI={d64['ci95']} p={d64['boot_p']}"
            )
        print("Defenses vs best single primary at N=64:")
        for jd, d in block["defense_vs_best_primary"].items():
            print(f"  {jd:24s}: {d['val_N64']:.4f} vs {d['vs_best_primary']} ({d['best_primary_N64']:.4f}) -> {d['gain_N64']:+.4f} CI={d['ci95_N64']} p={d['boot_p']}")


if __name__ == "__main__":
    main()
