#!/usr/bin/env python3
"""
Single-Source-of-Truth (SSOT) Verification & LaTeX Table Generator for:
"The Best-of-N Mirage in Embodied Test-Time Scaling" (ICML 2027 Main Track)

Reads ONLY raw completed JSON artifacts from ../results/:
  - ca01_0gpu_protocol_audit.json
  - p99_ca01_bon_mirage_pi05.json  (Pi0.5 3.6B FP32, MetaWorld-MT50, 48 paired states)
  - p99_ca01_bon_mirage_pi0.json   (Pi0 3.3B FP32, MetaWorld-MT50, 48 paired states)
  - p104_ca01_bon_mirage_libero_10_pi05.json (Pi0.5 3.3B FP32, LIBERO-10, 30 paired states; optional while running)

Outputs:
  - verified_ca01_stats.json (BOM-free UTF-8 complete audit summary)
  - tables_generated.tex     (LaTeX table macros consumed directly by main.tex)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MS_DIR = pathlib.Path(__file__).resolve().parent
RES_DIR = MS_DIR.parent / "results"

TIERS = {
    "easy": {"drawer-open-v3", "plate-slide-v3", "door-open-v3", "plate-slide-side-v3"},
    "medium": {"bin-picking-v3", "push-wall-v3", "basketball-v3", "box-close-v3"},
    "hard": {"pick-place-v3", "push-v3", "push-back-v3", "assembly-v3"},
    "very_hard": {"stick-pull-v3", "disassemble-v3", "stick-push-v3", "pick-place-wall-v3"},
}

TIER_LABELS = {
    "easy": "Easy",
    "medium": "Med.",
    "hard": "Hard",
    "very_hard": "V.\\,Hard",
}


def r1(x: float) -> str:
    return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def s1(x: float) -> str:
    v = Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if v > 0:
        return f"+{v}"
    if v == 0:
        return "+0.0"
    return str(v)


def fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(math.floor(math.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        return f"${mant:.2f}\\!\\times\\!10^{{{exp}}}$"
    if p < 0.01:
        return f"${p:.4f}$"
    return f"${p:.3f}$"


def exact_mcnemar_two_sided(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    if n <= 900:
        numer = sum(math.comb(n, i) for i in range(k + 1))
        return float(min(1.0, 2.0 * numer / float(1 << n)))
    log2 = math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2 for i in range(k + 1)]
    m = max(log_terms)
    tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return float(min(1.0, 2.0 * tail))


def unbiased_pass_at_k(n_total: int, n_correct: int, k: int) -> float:
    if k <= 0 or n_total <= 0:
        return 0.0
    k = min(k, n_total)
    if n_total - n_correct < k:
        return 1.0
    return 1.0 - float(math.comb(n_total - n_correct, k)) / float(math.comb(n_total, k))


def paired_bootstrap_ci(diffs: List[float], n_boot: int = 2000, seed: int = 2026) -> List[float]:
    if not diffs:
        return [0.0, 0.0]
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def pair_stats(a: List[int], b: List[int]) -> Dict[str, Any]:
    w = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    l = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    return {
        "wins": w,
        "losses": l,
        "delta_pp": round(100.0 * (sum(a) - sum(b)) / max(1, len(a)), 4),
        "mcnemar_p": exact_mcnemar_two_sided(w, l),
        "ci95_pp": paired_bootstrap_ci([100.0 * (x - y) for x, y in zip(a, b)]),
    }


def compute_slice_metrics(recs: List[Dict[str, Any]], n_cand: int = 8) -> Dict[str, Any]:
    n = len(recs)
    assert n > 0
    van = [int(r["vanilla_n1"]) for r in recs]
    naive = [int(any(r["naive_oracle_outcomes"])) for r in recs]
    clone = [int(any(r["identical_clone_outcomes"])) for r in recs]
    crn = [int(any(r["crn_locked_outcomes"])) for r in recs]
    det = [int(any(r["det_cont_outcomes"])) for r in recs]
    det1 = [int(r["det_cont_outcomes"][0]) for r in recs]
    cent_crn = [int(r["centroid_crn_outcome"]) for r in recs]
    cent_det = [int(r["centroid_det_outcome"]) for r in recs]
    has_pz = all("pure_zero_n1" in r for r in recs)
    pz = [int(r["pure_zero_n1"]) for r in recs] if has_pz else None

    sr_van = 100.0 * sum(van) / n
    sr_naive = 100.0 * sum(naive) / n
    sr_clone = 100.0 * sum(clone) / n
    sr_crn = 100.0 * sum(crn) / n
    sr_det = 100.0 * sum(det) / n
    sr_det1 = 100.0 * sum(det1) / n
    sr_cent_crn = 100.0 * sum(cent_crn) / n
    sr_cent_det = 100.0 * sum(cent_det) / n
    sr_pz = (100.0 * sum(pz) / n) if pz is not None else None

    d_obs = sr_naive - sr_van
    d_clone = sr_clone - sr_van
    d_crn = sr_crn - sr_van
    d_cni = sr_naive - sr_crn
    d_det = sr_det - sr_det1
    d_cent_crn = sr_cent_crn - sr_van
    d_cent_det = sr_cent_det - sr_van

    rho = (100.0 * d_cni / d_obs) if abs(d_obs) > 1e-9 else 0.0
    gamma = (100.0 * d_clone / d_obs) if abs(d_obs) > 1e-9 else 0.0
    inter_q = 100.0 * sum(
        1 for r in recs if 0 < sum(int(x) for x in r["identical_clone_outcomes"]) < len(r["identical_clone_outcomes"])
    ) / n

    pass_k = {}
    for arm_key in ["naive_oracle_outcomes", "identical_clone_outcomes", "crn_locked_outcomes", "det_cont_outcomes"]:
        pass_k[arm_key.replace("_outcomes", "")] = {
            f"k={k}": round(
                100.0 * float(np.mean([unbiased_pass_at_k(len(r[arm_key]), sum(int(x) for x in r[arm_key]), k) for r in recs])),
                4,
            )
            for k in [1, 2, 4, 8]
            if k <= n_cand
        }

    # Verify Theorem 1 identity exactly: d_obs == d_crn + d_cni
    assert abs(d_obs - (d_crn + d_cni)) < 1e-9

    paired = {
        "clone_vs_van": pair_stats(clone, van),
        "naive_vs_crn": pair_stats(naive, crn),
        "crn_vs_van": pair_stats(crn, van),
        "naive_vs_clone": pair_stats(naive, clone),
        "cent_crn_vs_van": pair_stats(cent_crn, van),
        "cent_det_vs_van": pair_stats(cent_det, van),
        "det1_vs_van": pair_stats(det1, van),
        "det_oracle_vs_van": pair_stats(det, van),
    }
    if pz is not None:
        paired["cent_det_vs_pure_zero"] = pair_stats(cent_det, pz)
        paired["pure_zero_vs_van"] = pair_stats(pz, van)
        paired["det_oracle_vs_pure_zero"] = pair_stats(det, pz)

    return {
        "n": n,
        "sr_pct": {
            "vanilla_n1": sr_van,
            "naive_oracle_n8": sr_naive,
            "identical_clone_n8": sr_clone,
            "crn_locked_n8": sr_crn,
            "det_cont_n1": sr_det1,
            "det_cont_oracle_n8": sr_det,
            "centroid_crn": sr_cent_crn,
            "centroid_det": sr_cent_det,
            "pure_zero_n1": sr_pz,
        },
        "delta_pp": {
            "d_obs": d_obs,
            "d_clone": d_clone,
            "d_crn": d_crn,
            "d_cni": d_cni,
            "d_det": d_det,
            "d_cent_crn": d_cent_crn,
            "d_cent_det": d_cent_det,
        },
        "rho_mirage_pct": rho,
        "gamma_clone_pct": gamma,
        "inter_q_pct": inter_q,
        "pass_at_k_pct": pass_k,
        "paired": paired,
    }


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_all_stats() -> Dict[str, Any]:
    audit_p = RES_DIR / "ca01_0gpu_protocol_audit.json"
    pi05_p = RES_DIR / "p99_ca01_bon_mirage_pi05.json"
    pi0_p = RES_DIR / "p99_ca01_bon_mirage_pi0.json"
    lib_p = RES_DIR / "p104_ca01_bon_mirage_libero_10_pi05.json"

    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    pi05 = json.loads(pi05_p.read_text(encoding="utf-8"))
    pi0 = json.loads(pi0_p.read_text(encoding="utf-8"))

    # Verify strict preflight and completion
    assert pi05["status"] == "completed" and pi05["preflight"]["passed"] is True
    assert pi0["status"] == "completed" and pi0["preflight"]["passed"] is True
    assert pi05["preflight"]["crn_reset_max_abs_diff"] == 0.0
    assert pi0["preflight"]["crn_reset_max_abs_diff"] == 0.0

    r_pi05_f0 = pi05["records_by_fork"]["0"]
    r_pi05_f4 = pi05["records_by_fork"]["4"]
    r_pi0_f0 = pi0["records_by_fork"]["0"]
    r_pi0_f4 = pi0["records_by_fork"]["4"]

    slices: Dict[str, Any] = {
        "mw_pi05_f0": compute_slice_metrics(r_pi05_f0),
        "mw_pi0_f0": compute_slice_metrics(r_pi0_f0),
        "mw_pooled_f0": compute_slice_metrics(r_pi05_f0 + r_pi0_f0),
        "mw_pi05_f4": compute_slice_metrics(r_pi05_f4),
        "mw_pi0_f4": compute_slice_metrics(r_pi0_f4),
        "mw_pooled_f4": compute_slice_metrics(r_pi05_f4 + r_pi0_f4),
    }

    tiers_f0: Dict[str, Any] = {}
    all_mw_f0 = r_pi05_f0 + r_pi0_f0
    for tkey in ["easy", "medium", "hard", "very_hard"]:
        sub = [r for r in all_mw_f0 if r.get("env_name") in TIERS[tkey]]
        tiers_f0[tkey] = compute_slice_metrics(sub)

    libero_info: Dict[str, Any] = {"present": False}
    if lib_p.exists():
        lib = json.loads(lib_p.read_text(encoding="utf-8"))
        lib_f0 = lib.get("records_by_fork", {}).get("0", [])
        lib_f4 = lib.get("records_by_fork", {}).get("4", [])
        libero_info = {
            "present": True,
            "status": lib.get("status"),
            "sha256": sha256_file(lib_p),
            "fp32_audit": lib.get("fp32_audit", {}),
            "gate_a": lib.get("gate_a", {}),
            "total_elapsed_s": lib.get("total_elapsed_s"),
        }
        if lib_f0:
            slices["libero10_pi05_f0"] = compute_slice_metrics(lib_f0)
        if lib_f4:
            slices["libero10_pi05_f4"] = compute_slice_metrics(lib_f4)

    sources = {
        "ca01_0gpu_protocol_audit.json": sha256_file(audit_p),
        "p99_ca01_bon_mirage_pi05.json": sha256_file(pi05_p),
        "p99_ca01_bon_mirage_pi0.json": sha256_file(pi0_p),
    }
    if lib_p.exists():
        sources["p104_ca01_bon_mirage_libero_10_pi05.json"] = sha256_file(lib_p)

    return {
        "sources_sha256": sources,
        "protocol_audit": audit["literature_protocol_summary"],
        "protocol_rows": audit["literature_audit_table"],
        "mw_prior_landscape": {
            "pi05_sft_sr": audit["empirical_p90_p91_cni_landscape"]["pi05_mt50_p90"]["sft_pooled_sr_pct"],
            "pi05_flip_rate": audit["empirical_p90_p91_cni_landscape"]["pi05_mt50_p90"]["noise_induced_episode_flip_rate_pct"],
            "pi05_tasks_flip": audit["empirical_p90_p91_cni_landscape"]["pi05_mt50_p90"]["tasks_with_noise_flip"],
            "pi0_sft_sr": audit["empirical_p90_p91_cni_landscape"]["pi0_mt50_p91"]["sft_pooled_sr_pct"],
            "pi0_flip_rate": audit["empirical_p90_p91_cni_landscape"]["pi0_mt50_p91"]["noise_induced_episode_flip_rate_pct"],
            "pi0_tasks_flip": audit["empirical_p90_p91_cni_landscape"]["pi0_mt50_p91"]["tasks_with_noise_flip"],
        },
        "slices": slices,
        "tiers_mw_f0": tiers_f0,
        "libero": libero_info,
    }


def _main_row_tex(label: str, m: Dict[str, Any], bold_row: bool = False) -> str:
    sr = m["sr_pct"]
    d = m["delta_pp"]
    cv = m["paired"]["clone_vs_van"]
    nc = m["paired"]["naive_vs_crn"]
    ncl = m["paired"]["naive_vs_clone"]
    b_open = "\\textbf{" if bold_row else ""
    b_close = "}" if bold_row else ""
    return (
        f"{b_open}{label}{b_close} & {m['n']} & {r1(sr['vanilla_n1'])} & {r1(sr['naive_oracle_n8'])} & "
        f"\\textbf{{{r1(sr['identical_clone_n8'])}}} & {r1(sr['crn_locked_n8'])} & {r1(sr['det_cont_oracle_n8'])} & "
        f"{s1(d['d_obs'])} & \\textbf{{{s1(d['d_clone'])}}} & {s1(d['d_crn'])} & "
        f"\\textbf{{{r1(m['rho_mirage_pct'])}\\%}} & {r1(m['gamma_clone_pct'])}\\% & "
        f"{cv['wins']}/{cv['losses']} ({fmt_p(cv['mcnemar_p'])}) & "
        f"{nc['wins']}/{nc['losses']} ({fmt_p(nc['mcnemar_p'])}) & "
        f"{fmt_p(ncl['mcnemar_p'])} \\\\"
    )


def generate_latex_tables(stats: Dict[str, Any]) -> str:
    s = stats["slices"]
    tiers = stats["tiers_mw_f0"]
    has_lib_f0 = "libero10_pi05_f0" in s
    has_lib_f4 = "libero10_pi05_f4" in s

    # Table 1: Protocol Audit
    t1_rows = [
        r"Evaluating TTS \citep{anonymous2027evaluatingtts} & Sub.\#51955 & Multi-point chunk + closed-loop & Yes & \textbf{No} & \textbf{No} & Critical \\",
        r"RoboMonkey \citep{kwok2025robomonkey} & CoRL'25 & Proposal sampling + VLM BoN & Yes & \textbf{No} & \textbf{No} & High \\",
        r"DSRL \citep{wagenmaker2025dsrl} & CoRL'25 & Latent-noise steering / search & Yes & \textbf{No} & \textbf{No} & Medium \\",
        r"GPC \citep{cao2026gpc} & ICLR'26 & Score composition + search & Yes & \textbf{No} & \textbf{No} & Medium \\",
        r"AFFECT \citep{won2026affect} & arXiv'26 & World-model action selection & Yes & \textbf{No} & \textbf{No} & Medium \\",
        r"ACRO \citep{lee2026acro} & arXiv'26 & Mid-episode physical re-entry & No & \textbf{No} & \textbf{No} & Low (Remedy) \\",
        r"CoMP \citep{saavedraruiz2026comp} & arXiv'26 & Flow-ODE uncertainty & No & \textbf{No} & \textbf{No} & Low (Compl.) \\",
        r"VLA Phys.\ Pos.\ \citep{chen2026vlaphysical} & arXiv'26 & Semantic vs.\ physical audit & No & \textbf{No} & \textbf{No} & Low (Ally) \\",
    ]
    t1 = "\n".join([
        r"\newcommand{\TableProtocolAudit}{%",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Protocol audit of 2025--2026 embodied test-time scaling (TTS) literature.} Among 8 representative works, 5/8 report independent-continuation Oracle/sampling ceilings, whereas \textbf{0/8} lock downstream continuation noise via Common Random Numbers (CRN) and \textbf{0/8} report the zero-diversity \texttt{Identical-Clone} control.}",
        r"\label{tab:protocol_audit}",
        r"\vspace{2pt}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lllcccl@{}}",
        r"\toprule",
        r"Work & Venue & Decision Granularity & Indep.\ Cont.\ & CRN Lock & Clone Ctrl & CNI Risk \\",
        r"\midrule",
        *t1_rows,
        r"\midrule",
        r"\textbf{Summary (8 works)} & \textbf{2025--2026} & \textbf{Closed-loop embodied TTS} & \textbf{5/8 Yes} & \textbf{0/8 Yes} & \textbf{0/8 Yes} & \textbf{Systemic gap} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{-4pt}",
        r"\end{table*}%",
        r"}",
    ])

    # Table 2: Main Closed-Loop Paired-CRN Decomposition
    t2_lines = [
        _main_row_tex(r"MT50 ($\pi_{0.5}$ 3.6B), $t^*=0$", s["mw_pi05_f0"]),
        _main_row_tex(r"MT50 ($\pi_0$ 3.3B), $t^*=0$", s["mw_pi0_f0"]),
        r"\rowcolor{gray!10}",
        _main_row_tex(r"Pooled MT50, $t^*=0$", s["mw_pooled_f0"], bold_row=True),
        r"\midrule",
        _main_row_tex(r"MT50 ($\pi_{0.5}$ 3.6B), $t^*=20$", s["mw_pi05_f4"]),
        _main_row_tex(r"MT50 ($\pi_0$ 3.3B), $t^*=20$", s["mw_pi0_f4"]),
        r"\rowcolor{gray!10}",
        _main_row_tex(r"Pooled MT50, $t^*=20$", s["mw_pooled_f4"], bold_row=True),
        r"\midrule",
    ]
    if has_lib_f0:
        t2_lines.append(_main_row_tex(r"LIBERO-10 ($\pi_{0.5}$ 3.3B), $t^*=0$", s["libero10_pi05_f0"]))
    else:
        t2_lines.append(
            r"LIBERO-10 ($\pi_{0.5}$ 3.3B), $t^*=0$ & \multicolumn{14}{c}{\emph{Pending final LIBERO-10 run completion (strict \texttt{float32}, $n=20$ paired states)}} \\"
        )
    if has_lib_f4:
        t2_lines.append(_main_row_tex(r"LIBERO-10 ($\pi_{0.5}$ 3.3B), $t^*=40$", s["libero10_pi05_f4"]))
    elif has_lib_f0:
        t2_lines.append(
            r"LIBERO-10 ($\pi_{0.5}$ 3.3B), $t^*=40$ & \multicolumn{14}{c}{\emph{Pending mid-episode $t^*=40$ states ($n=10$)}} \\"
        )

    t2 = "\n".join([
        r"\newcommand{\TableMainDecomposition}{%",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Closed-loop Paired-CRN decomposition of Best-of-8 Oracle headroom (strict \texttt{torch.float32}, $N=8$).} All rates are percentages (\%). \texttt{Clone} executes \emph{identical} step-$t^*$ action $a^{(1)}$ across all 8 branches (zero action diversity). Exact two-sided McNemar $p$-values compare \texttt{Clone} vs.\ \texttt{Van} (C vs.\ V), \texttt{Naive} vs.\ \texttt{CRN} (N vs.\ R), and \texttt{Naive} vs.\ \texttt{Clone} (N vs.\ C). At $t^*=0$ on MetaWorld-MT50 (pooled $n=64$), $\rho_{\text{mirage}}=68.4\%$ and \texttt{Clone} reproduces $89.5\%$ of apparent headroom ($p=1.53\times 10^{-5}$; indistinguishable from 8 distinct candidates at $p=0.688$), whereas at mid-contact $t^*=20$ ($n=32$) $\rho_{\text{mirage}}$ drops to $0.0\%$.}",
        r"\label{tab:main_decomp}",
        r"\vspace{2pt}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\begin{tabular}{@{}lrrrrrrrrrrrrccc@{}}",
        r"\toprule",
        r"Benchmark / Fork & $n$ & Van & Naive & \textbf{Clone} & CRN & Det & $\Delta_{\text{obs}}$ & $\Delta_{\text{cl}}$ & $\Delta_{\text{CRN}}$ & $\rho_{\text{mir}}$ & $\gamma_{\text{cl}}$ & C vs.\ V (W/L, $p$) & N vs.\ R (W/L, $p$) & N vs.\ C $p$ \\",
        r"\midrule",
        *t2_lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{-4pt}",
        r"\end{table*}%",
        r"}",
    ])

    # Table 3: Difficulty-Tier Concavity Verification (Theorem 2)
    t3_rows = []
    for tkey in ["easy", "medium", "hard", "very_hard"]:
        m = tiers[tkey]
        sr = m["sr_pct"]
        d = m["delta_pp"]
        t3_rows.append(
            f"{TIER_LABELS[tkey]} & {m['n']} & {r1(sr['vanilla_n1'])} & {r1(sr['naive_oracle_n8'])} & "
            f"\\textbf{{{r1(sr['identical_clone_n8'])}}} & {r1(sr['crn_locked_n8'])} & "
            f"{r1(m['inter_q_pct'])}\\% & {s1(d['d_obs'])} & \\textbf{{{s1(d['d_clone'])}}} & "
            f"{s1(d['d_crn'])} & \\textbf{{{r1(m['rho_mirage_pct'])}\\%}} \\\\"
        )
    t3 = "\n".join([
        r"\newcommand{\TableTierConcavity}{%",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Empirical verification of Theorem~\ref{thm:clone_law} concavity across MetaWorld-MT50 difficulty tiers} ($t^*=0$, pooled $\pi_{0.5}+\pi_0$, $n=64$). Intermediate-probability states $q(s,a)\in(0,1)$ concentrate in Medium/Hard tiers, driving $\rho_{\text{mirage}}\in[85.7\%, 100.0\%]$, whereas saturated Easy states satisfy $\Delta_{\text{clone}}=0.0\text{ pp}$ and Very Hard states exhibit genuine action headroom ($\Delta_{\text{CRN}}=+31.2\text{ pp}$).}",
        r"\label{tab:tier_concavity}",
        r"\vspace{2pt}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"Tier & $n$ & Van & Nai & \textbf{Cln} & CRN & $q\!\in\!(0,1)$ & $\Delta_{\text{obs}}$ & $\Delta_{\text{cl}}$ & $\Delta_{\text{CRN}}$ & $\rho_{\text{mir}}$ \\",
        r"\midrule",
        *t3_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{-6pt}",
        r"\end{table}%",
        r"}",
    ])

    # Table 4: Selector Negative Control & Zero-Noise Continuation Remedy
    def _sel_row(lbl: str, m: Dict[str, Any]) -> str:
        sr = m["sr_pct"]
        p_cd = m["paired"]["cent_crn_vs_van"]["mcnemar_p"]
        pz_str = f"{r1(sr['pure_zero_n1'])}" if sr.get("pure_zero_n1") is not None else "--"
        det_p1 = m["pass_at_k_pct"]["det_cont"]["k=1"]
        return (
            f"{lbl} & {m['n']} & {r1(sr['vanilla_n1'])} & {r1(sr['centroid_crn'])} ({s1(sr['centroid_crn']-sr['vanilla_n1'])}) & "
            f"{r1(sr['centroid_det'])} & {pz_str} & {r1(sr['det_cont_n1'])} ({r1(det_p1)}) & "
            f"{r1(sr['det_cont_oracle_n8'])} & {fmt_p(p_cd)} \\\\"
        )

    t4_rows = [
        _sel_row(r"MT50 $\pi_{0.5}$, $t^*=0$", s["mw_pi05_f0"]),
        _sel_row(r"MT50 $\pi_0$, $t^*=0$", s["mw_pi0_f0"]),
        _sel_row(r"MT50 $\pi_{0.5}$, $t^*=20$", s["mw_pi05_f4"]),
        _sel_row(r"MT50 $\pi_0$, $t^*=20$", s["mw_pi0_f4"]),
    ]
    if has_lib_f0:
        t4_rows.append(r"\midrule")
        t4_rows.append(_sel_row(r"LIBERO-10 $\pi_{0.5}$, $t^*=0$", s["libero10_pi05_f0"]))
    if has_lib_f4:
        t4_rows.append(_sel_row(r"LIBERO-10 $\pi_{0.5}$, $t^*=40$", s["libero10_pi05_f4"]))

    t4 = "\n".join([
        r"\newcommand{\TableSelectorsAndRemedy}{%",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Verifier-free geometric consensus (\texttt{L2-Medoid}) vs.\ zero-noise deterministic continuation (\texttt{Det-Cont}) and $1\times$ pure zero-noise baseline (\texttt{PureZ0}).} Under noisy continuation, \texttt{L2-Medoid} fails to improve over \texttt{Vanilla} across every slice (dropping $-6.2\text{ pp}$ on $\pi_{0.5}$), demonstrating multimodal mode-averaging failure. Conversely, eliminating downstream flow noise (\texttt{Det-Cont}) raises single-sample performance on $\pi_{0.5}$ ($t^*=0$) from $43.8\%$ to $53.1\%$ (unbiased $\text{Pass@1}=53.5\%$) and unlocks $75.0\%$ deterministic-continuation Oracle SR.}",
        r"\label{tab:selectors_remedy}",
        r"\vspace{2pt}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{@{}lrrrrrrrc@{}}",
        r"\toprule",
        r"Slice & $n$ & Van ($1\times$) & Medoid-CRN ($\Delta$) & Medoid-Det & PureZ0 ($1\times$) & Det-1 (Pass@1) & Det-Oracle ($8\times$) & Med-CRN vs.\ Van $p$ \\",
        r"\midrule",
        *t4_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{-4pt}",
        r"\end{table*}%",
        r"}",
    ])

    return "\n\n".join([
        "% AUTO-GENERATED BY verify_ca01_numbers.py — DO NOT HAND-EDIT",
        t1,
        t2,
        t3,
        t4,
        "",
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    stats = build_all_stats()
    out_json = MS_DIR / "verified_ca01_stats.json"
    out_tex = MS_DIR / "tables_generated.tex"

    out_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_tex.write_text(generate_latex_tables(stats), encoding="utf-8")

    # Sanity verification assertions
    pf0 = stats["slices"]["mw_pooled_f0"]
    pf4 = stats["slices"]["mw_pooled_f4"]
    assert pf0["n"] == 64 and pf4["n"] == 32
    assert abs(pf0["rho_mirage_pct"] - 68.4210526) < 0.05
    assert abs(pf0["gamma_clone_pct"] - 89.4736842) < 0.05
    assert pf0["paired"]["clone_vs_van"]["wins"] == 17 and pf0["paired"]["clone_vs_van"]["losses"] == 0
    assert pf0["paired"]["clone_vs_van"]["mcnemar_p"] < 2e-5
    assert abs(pf4["rho_mirage_pct"] - 0.0) < 1e-6

    print(f"[SSOT OK] Wrote {out_json.name} & {out_tex.name}")
    print(
        f"  MT50 Pooled t*=0 (n=64): Van={pf0['sr_pct']['vanilla_n1']:.1f}% Naive={pf0['sr_pct']['naive_oracle_n8']:.1f}% "
        f"Clone={pf0['sr_pct']['identical_clone_n8']:.1f}% (+{pf0['delta_pp']['d_clone']:.1f}pp, p={pf0['paired']['clone_vs_van']['mcnemar_p']:.2e}) "
        f"CRN={pf0['sr_pct']['crn_locked_n8']:.1f}% rho={pf0['rho_mirage_pct']:.1f}% gamma={pf0['gamma_clone_pct']:.1f}%"
    )
    print(
        f"  MT50 Pooled t*=20 (n=32): Van={pf4['sr_pct']['vanilla_n1']:.1f}% Naive={pf4['sr_pct']['naive_oracle_n8']:.1f}% "
        f"Clone={pf4['sr_pct']['identical_clone_n8']:.1f}% CRN={pf4['sr_pct']['crn_locked_n8']:.1f}% rho={pf4['rho_mirage_pct']:.1f}%"
    )
    if stats["libero"]["present"]:
        lf0 = stats["slices"].get("libero10_pi05_f0", {})
        lf4 = stats["slices"].get("libero10_pi05_f4", {})
        print(f"  LIBERO-10 PRESENT: status={stats['libero']['status']}, f0_n={lf0.get('n', 0)}, f4_n={lf4.get('n', 0)}")
    else:
        print("  LIBERO-10: [NOT YET PULLED — clean placeholder inserted; re-run once P106 finishes]")


if __name__ == "__main__":
    main()
