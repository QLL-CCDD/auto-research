#!/usr/bin/env python3
"""
G41-3 Automated Table & Headline Number Verifier for TropMET (AR107-06).

Parses every \\begin{tabular}...\\end{tabular} table in paper/sections/*.tex and
checks exact single-rounding consistency against locked frozen JSONs under results/.
Exits 0 iff 0 mismatches and all expected tables are verified.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
EXP_DIR = PAPER_DIR.parent
RES_DIR = EXP_DIR / "results"
SEC_DIR = PAPER_DIR / "sections"


def _load(name: str) -> dict:
    with open(RES_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def _strip_tex(cell: str) -> str:
    s = cell.strip()
    # Unwrap \multirow{k}{*}{...}, \textbf{...}, \makecell[l]{...}
    for _ in range(4):
        s = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\(?:textbf|emph|texttt|mathrm)\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\makecell(?:\[[^\]]*\])?\{([^{}]*)\}", r"\1", s)
    s = s.replace("{,}", "").replace(",", "").replace("\\%", "%").replace("\\pm", "+/-")
    s = re.sub(r"\$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _split_top_level_rows(data_blk: str) -> list[str]:
    """Split LaTeX table body on `\\\\` ONLY at brace depth 0 (so \\makecell{a\\\\b} stays intact)."""
    cleaned_lines = []
    for raw_ln in data_blk.splitlines():
        ln = re.sub(r"(?<!\\)%.*$", "", raw_ln).strip()
        if not ln or ln.startswith(("\\midrule", "\\cmidrule", "\\toprule")):
            continue
        cleaned_lines.append(ln)
    joined = " ".join(cleaned_lines)
    rows = []
    buf = []
    depth = 0
    i = 0
    n = len(joined)
    while i < n:
        ch = joined[i]
        if ch == "{":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0 and ch == "\\" and i + 1 < n and joined[i + 1] == "\\":
            row_s = "".join(buf).strip()
            if row_s:
                rows.append(row_s)
            buf = []
            i += 2
        else:
            buf.append(ch)
            i += 1
    rem = "".join(buf).strip()
    if rem:
        rows.append(rem)
    return rows


def _extract_tables(tex_path: Path) -> dict[str, list[list[str]]]:
    txt = tex_path.read_text(encoding="utf-8")
    out: dict[str, list[list[str]]] = {}
    for m in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", txt, re.S):
        blk = m.group(1)
        lm = re.search(r"\\label\{([^}]+)\}", blk)
        if not lm:
            continue
        label = lm.group(1)
        tm = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", blk, re.S)
        if not tm:
            continue
        body = tm.group(1)
        parts = body.split("\\midrule", 1)
        if len(parts) < 2:
            continue
        data_blk = parts[1].split("\\bottomrule", 1)[0]
        rows = []
        for row_str in _split_top_level_rows(data_blk):
            cells = [_strip_tex(c) for c in row_str.split("&")]
            rows.append(cells)
        out[label] = rows
    return out


def _assert_close_fmt(label: str, shown: str, truth: float, mode: str, tol: float = 0.0) -> None:
    """Verify exact single-rounding formatting of `shown` against raw float `truth`."""
    shown = shown.strip()
    if mode == "f2":
        exp = f"{truth:.2f}"
    elif mode == "f3":
        exp = f"{truth:.3f}"
    elif mode == "f4":
        exp = f"{truth:.4f}"
    elif mode == "f6":
        exp = f"{truth:.6f}"
    elif mode == "e2":
        exp = f"{truth:.2e}"
    elif mode == "int":
        exp = f"{int(round(truth))}"
    elif mode == "pct2":
        exp = f"{truth:+.2f}%"
    elif mode == "f1x":
        exp = f"{truth:.1f}x"
    elif mode == "f2x":
        exp = f"{truth:.2f}x"
    else:
        raise ValueError(mode)
    if shown != exp:
        # Allow half-to-even vs half-up edge difference within 1 ULP if tol > 0
        try:
            v_s = float(shown.replace("%", "").replace("x", ""))
            v_e = float(exp.replace("%", "").replace("x", ""))
            if tol > 0.0 and abs(v_s - v_e) <= tol:
                return
        except ValueError:
            pass
        raise AssertionError(f"[{label}] MISMATCH: LaTeX has {shown!r}, locked JSON formats to {exp!r} (raw={truth})")


def _parse_med_mean_std(cell: str) -> tuple[str, str, str]:
    m = re.match(r"([0-9.]+)\s*\(([0-9.]+)\s*\+/-\s*([0-9.]+)\)", cell)
    assert m, f"Could not parse med(mean+/-std) from {cell!r}"
    return m.group(1), m.group(2), m.group(3)


def main() -> int:
    summary = _load("tier2_gate2_summary.json")
    unit = _load("unit_verify.json")
    b1 = _load("tier2_block1_scale_exact_cpu.json")
    b2 = _load("tier2_block2_organic_3seed.json")
    b3 = _load("tier2_block3_crossdomain_hubs.json")
    s0b = _load("stage0b_results.json")
    rw = _load("tier2_gate2_rework.json")

    tables: dict[str, list[list[str]]] = {}
    for tf in sorted(SEC_DIR.glob("*.tex")):
        tables.update(_extract_tables(tf))

    expected_tables = [
        "tab:cclp_main", "tab:repair_main",
        "tab:app_exact", "tab:app_oom", "tab:app_16k",
        "tab:app_cclp", "tab:app_rounding", "tab:app_repair",
        "tab:app_hubs", "tab:app_cpu", "tab:app_csr", "tab:app_csr_seeds",
    ]
    missing = [t for t in expected_tables if t not in tables]
    assert not missing, f"Missing expected tables: {missing}"

    checks = 0
    f1 = summary["fig1_scale_vram_oom"]
    f2 = summary["fig2_organic_cclp_3seed"]
    f3 = summary["fig3_metric_repair_organic_vs_hub"]
    f4 = summary["fig4_atomic_vs_csr_crossover"]["benchmarks"]

    # 1. Verify tab:cclp_main (24 arm rows)
    cclp_main_spec = [
        ("20NG-CC 4k (3-seed)", ["tropmet_pdhg_p1", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz", "unprecond_pdhg"]),
        ("20NG-CC 8k (3-seed, 20-rd polish)", ["tropmet_pdhg_p1", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz", "unprecond_pdhg"]),
        ("CIFAR10-CC 4k (3-seed)", ["tropmet_pdhg_p1", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz", "unprecond_pdhg"]),
        ("DBLP-Scholar ER 4k (3-seed)", ["tropmet_pdhg", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz", "unprecond_pdhg"]),
        ("Amazon-Google ER 4k (3-seed)", ["tropmet_pdhg", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz", "unprecond_pdhg"]),
        ("BSDS500 SLIC (3 images)", ["tropmet_pdhg", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz", "unprecond_pdhg"]),
    ]
    rows = tables["tab:cclp_main"]
    assert len(rows) == 24, f"tab:cclp_main expected 24 rows, got {len(rows)}"
    ridx = 0
    for bkey, arms in cclp_main_spec:
        for ai, akey in enumerate(arms):
            row = rows[ridx]
            rec = f2[bkey]["arms"][akey]
            med, mn, sd = _parse_med_mean_std(row[3])
            _assert_close_fmt(f"cclp_main:{bkey}:{akey}:wmed", med, rec["wall_time_s_median"], "f2")
            _assert_close_fmt(f"cclp_main:{bkey}:{akey}:wmn", mn, rec["wall_time_s_mean"], "f2")
            _assert_close_fmt(f"cclp_main:{bkey}:{akey}:wsd", sd, rec["wall_time_s_std"], "f2")
            _assert_close_fmt(f"cclp_main:{bkey}:{akey}:gap", row[4], rec["rel_gap_median"], "e2")
            checks += 4
            if ai == 0:
                rd = f2[bkey]["rounding"]
                rm = re.match(r"([0-9.]+)\s*\+/-\s*([0-9.]+)", row[5])
                assert rm, f"Bad ratio cell: {row[5]}"
                _assert_close_fmt(f"cclp_main:{bkey}:rat", rm.group(1), rd["lp_round_cert_ratio_mean"], "f3")
                _assert_close_fmt(f"cclp_main:{bkey}:rstd", rm.group(2), rd["lp_round_cert_ratio_std"], "f3")
                gm = re.match(r"([+-][0-9.]+%)\s*/\s*([+-][0-9.]+%)", row[6])
                assert gm, f"Bad gain cell: {row[6]}"
                _assert_close_fmt(f"cclp_main:{bkey}:gpiv", gm.group(1), rd["lp_vs_pivot_cost_reduction_pct"], "pct2")
                _assert_close_fmt(f"cclp_main:{bkey}:gfg", gm.group(2), rd["lp_vs_feature_greedy_cost_reduction_pct"], "pct2")
                checks += 4
            ridx += 1

    # 2. Verify tab:repair_main (22 rows)
    rows = tables["tab:repair_main"]
    assert len(rows) == 22, f"tab:repair_main expected 22 rows, got {len(rows)}"
    rep_main_spec = [
        ("table_a_pure_organic", "10x PBMC-5k JS-l2 4k (organic)", ["tropmet_pdhg", "tropmet_dual_fista", "cupdlpx_ruiz_pc_p1", "gpu_paf_pierra", "unprecond_pdhg"]),
        ("table_a_pure_organic", "20NG-JS-l2 8k (organic)", ["tropmet_dual_fista", "tropmet_pdhg", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz", "gpu_paf_pierra", "unprecond_pdhg"]),
    ]
    ridx = 0
    for grp, bkey, arms in rep_main_spec:
        for akey in arms:
            row = rows[ridx]
            rec = f3[grp][bkey]["arms"][akey]
            med, mn, sd = _parse_med_mean_std(row[4])
            _assert_close_fmt(f"rep_main:{bkey}:{akey}:dmax", row[3], rec["peak_max_deg_mean"], "int")
            _assert_close_fmt(f"rep_main:{bkey}:{akey}:wmed", med, rec["wall_time_s_median"], "f2")
            _assert_close_fmt(f"rep_main:{bkey}:{akey}:wmn", mn, rec["wall_time_s_mean"], "f2")
            _assert_close_fmt(f"rep_main:{bkey}:{akey}:wsd", sd, rec["wall_time_s_std"], "f2")
            _assert_close_fmt(f"rep_main:{bkey}:{akey}:gap", row[5], rec["rel_gap_median"], "e2")
            _assert_close_fmt(f"rep_main:{bkey}:{akey}:vram", row[6], rec["peak_vram_mib_mean"], "int")
            checks += 6
            ridx += 1
    # 16k rows (6 rows)
    arms16 = [
        ("tropmet_dual_fista", rw["metric_20ng_js_l2_16384_organic"]["tropmet_dual_fista"]),
        ("tropmet_pdhg", rw["metric_20ng_js_l2_16384_organic"]["tropmet_pdhg"]),
        ("cupdlpx_ruiz_pc_p1", rw["metric_20ng_js_l2_16384_organic"]["cupdlpx_ruiz_pc_p1"]),
        ("cupdlpx_l2_ruiz", rw["metric_20ng_js_l2_16384_organic"]["cupdlpx_l2_ruiz"]),
        ("gpu_paf_pierra", b1["n16384_full_convergence"]["20ng_js_l2_16384_organic"]["gpu_paf_pierra"]),
        ("unprecond_pdhg", b1["n16384_full_convergence"]["20ng_js_l2_16384_organic"]["unprecond_pdhg"]),
    ]
    for akey, rec in arms16:
        row = rows[ridx]
        _assert_close_fmt(f"rep_main:16k:{akey}:dmax", row[3], rec["peak_max_deg"], "int")
        _assert_close_fmt(f"rep_main:16k:{akey}:wall", row[4], rec["wall_time_s"], "f2")
        _assert_close_fmt(f"rep_main:16k:{akey}:gap", row[5], rec["cert"]["rel_gap"], "e2")
        _assert_close_fmt(f"rep_main:16k:{akey}:vram", row[6], rec["peak_vram_mib"], "int")
        checks += 4
        ridx += 1
    # 8k hubs (5 rows)
    for akey in ["tropmet_pdhg", "tropmet_dual_fista", "cupdlpx_ruiz_pc_p1", "gpu_paf_pierra", "unprecond_pdhg"]:
        row = rows[ridx]
        rec = f3["table_b_adversarial_hubs"]["20NG-JS-l2 8k (hubs=12)"]["arms"][akey]
        med, mn, sd = _parse_med_mean_std(row[4])
        _assert_close_fmt(f"rep_main:hub8k:{akey}:dmax", row[3], rec["peak_max_deg_mean"], "int")
        _assert_close_fmt(f"rep_main:hub8k:{akey}:wmed", med, rec["wall_time_s_median"], "f2")
        _assert_close_fmt(f"rep_main:hub8k:{akey}:wmn", mn, rec["wall_time_s_mean"], "f2")
        _assert_close_fmt(f"rep_main:hub8k:{akey}:wsd", sd, rec["wall_time_s_std"], "f2")
        _assert_close_fmt(f"rep_main:hub8k:{akey}:gap", row[5], rec["rel_gap_median"], "e2")
        _assert_close_fmt(f"rep_main:hub8k:{akey}:vram", row[6], rec["peak_vram_mib_mean"], "int")
        checks += 6
        ridx += 1

    # 3. Verify tab:app_exact (9 rows)
    rows = tables["tab:app_exact"]
    assert len(rows) == 9, f"tab:app_exact expected 9 rows, got {len(rows)}"
    exact_truths = [
        unit["reference_4of4"]["explicit_n60"]["l2_dense"],
        unit["reference_4of4"]["explicit_n60"]["l2_missing70"],
        unit["reference_4of4"]["explicit_n60"]["l1_dense"],
        unit["reference_4of4"]["explicit_n60"]["cclp"],
        b1["midscale_exact_cutting_plane"]["n200_real_20ng_js_l2"],
        b1["midscale_exact_cutting_plane"]["n500_real_20ng_js_l2"],
        {"ref": b1["midscale_exact_cutting_plane"]["n200_real_20ng_bc_l1"]["ref"],
         "tropmet": rw["a4_zero_viol_shortcircuit_check"]["n200_real_20ng_bc_l1"],
         "rel_obj_diff": 0.0},
        b1["midscale_exact_cutting_plane"]["n200_cclp_highs_cp"],
        b1["midscale_exact_cutting_plane"]["n300_cclp_highs_cp"],
    ]
    for idx, (row, tr) in enumerate(zip(rows, exact_truths)):
        ref_obj = row[4].split(" ", 1)[0]
        _assert_close_fmt(f"exact:{idx}:ref", ref_obj, tr["ref"]["obj"], "f6")
        _assert_close_fmt(f"exact:{idx}:trop", row[5], tr["tropmet"]["cert"]["primal_lifted"], "f6")
        _assert_close_fmt(f"exact:{idx}:diff", row[6], tr["rel_obj_diff"], "e2")
        _assert_close_fmt(f"exact:{idx}:gap", row[7], tr["tropmet"]["cert"]["rel_gap"], "e2")
        _assert_close_fmt(f"exact:{idx}:time", row[8], tr["tropmet"]["wall_time_s"], "f2")
        checks += 5

    # 4. Verify tab:app_oom (10 rows)
    rows = tables["tab:app_oom"]
    oom_truth = f1["scaling_and_oom_wall"]
    assert len(rows) == len(oom_truth) == 10
    for row, tr in zip(rows, oom_truth):
        _assert_close_fmt(f"oom:{tr['n']}:fp32", row[3], tr["explicit_csr_fp32_gib"], "f2")
        _assert_close_fmt(f"oom:{tr['n']}:fp64", row[4], tr["explicit_csr_fp64_gib"], "f2")
        if tr["highs_explicit_total_s"] != "":
            _assert_close_fmt(f"oom:{tr['n']}:highs", row[6], float(tr["highs_explicit_total_s"]), "f3")
        if tr["triton_fp32_witness_ms"] != "":
            _assert_close_fmt(f"oom:{tr['n']}:trit32", row[7], float(tr["triton_fp32_witness_ms"]), "f3")
            _assert_close_fmt(f"oom:{tr['n']}:tops", row[8], float(tr["triton_t_trop_ops_s"]), "f3")
            _assert_close_fmt(f"oom:{tr['n']}:trit64", row[9], float(tr["triton_fp64_cert_ms"]), "f3")
        checks += 4

    # 5. Verify tab:app_16k (10 rows)
    rows = tables["tab:app_16k"]
    assert len(rows) == 10
    rows16_truth = [
        rw["metric_20ng_js_l2_16384_organic"]["tropmet_dual_fista"],
        rw["metric_20ng_js_l2_16384_organic"]["tropmet_pdhg"],
        rw["metric_20ng_js_l2_16384_organic"]["cupdlpx_ruiz_pc_p1"],
        rw["metric_20ng_js_l2_16384_organic"]["cupdlpx_l2_ruiz"],
        b1["n16384_full_convergence"]["20ng_js_l2_16384_organic"]["gpu_paf_pierra"],
        b1["n16384_full_convergence"]["20ng_js_l2_16384_organic"]["unprecond_pdhg"],
        b1["n16384_full_convergence"]["20ng_js_l2_16384_hubs12"]["tropmet_dual_fista"],
        b1["n16384_full_convergence"]["20ng_js_l2_16384_hubs12"]["tropmet_pdhg"],
        b1["n16384_full_convergence"]["20ng_js_l2_16384_hubs12"]["gpu_paf_pierra"],
        b1["n16384_full_convergence"]["20ng_js_l2_16384_hubs12"]["unprecond_pdhg"],
    ]
    for idx, (row, tr) in enumerate(zip(rows, rows16_truth)):
        _assert_close_fmt(f"16k:{idx}:wall", row[3], tr["wall_time_s"], "f2")
        _assert_close_fmt(f"16k:{idx}:inner", row[4], tr["t_inner_s"], "f2")
        _assert_close_fmt(f"16k:{idx}:gap", row[5], tr["cert"]["rel_gap"], "e2")
        _assert_close_fmt(f"16k:{idx}:draw", row[6], tr["cert"]["delta_raw_fp64"], "e2")
        _assert_close_fmt(f"16k:{idx}:vram", row[7], tr["peak_vram_mib"], "int")
        checks += 5

    # 6. Verify tab:app_cclp (all 34 rows)
    rows = tables["tab:app_cclp"]
    expected_cclp_pairs = []
    for bkey, bval in f2.items():
        for akey, aval in bval["arms"].items():
            expected_cclp_pairs.append((bkey, akey, aval))
    assert len(rows) == len(expected_cclp_pairs) == 34, f"Expected 34 rows, got {len(rows)}"
    for row, (bkey, akey, rec) in zip(rows, expected_cclp_pairs):
        med, mn, sd = _parse_med_mean_std(row[3])
        _assert_close_fmt(f"app_cclp:{bkey}:{akey}:wmed", med, rec["wall_time_s_median"], "f2")
        _assert_close_fmt(f"app_cclp:{bkey}:{akey}:wmn", mn, rec["wall_time_s_mean"], "f2")
        _assert_close_fmt(f"app_cclp:{bkey}:{akey}:wsd", sd, rec["wall_time_s_std"], "f2")
        gm = re.match(r"([0-9.eE+-]+)\s*\(([0-9.eE+-]+)\)", row[4])
        assert gm, f"Bad gap cell: {row[4]}"
        _assert_close_fmt(f"app_cclp:{bkey}:{akey}:gmed", gm.group(1), rec["rel_gap_median"], "e2")
        _assert_close_fmt(f"app_cclp:{bkey}:{akey}:gmn", gm.group(2), rec["rel_gap_mean"], "e2")
        _assert_close_fmt(f"app_cclp:{bkey}:{akey}:draw", row[5], rec["delta_raw_fp64_median"], "e2")
        _assert_close_fmt(f"app_cclp:{bkey}:{akey}:vram", row[6], rec["peak_vram_mib_mean"], "int")
        checks += 7

    # 7. Verify tab:app_rounding (8 rows)
    rows = tables["tab:app_rounding"]
    assert len(rows) == len(f2) == 8
    for row, (bkey, bval) in zip(rows, f2.items()):
        rd = bval["rounding"]
        rm = re.match(r"([0-9.]+)\s*\+/-\s*([0-9.]+)", row[5])
        assert rm
        _assert_close_fmt(f"app_rd:{bkey}:rat", rm.group(1), rd["lp_round_cert_ratio_mean"], "f4")
        _assert_close_fmt(f"app_rd:{bkey}:rstd", rm.group(2), rd["lp_round_cert_ratio_std"], "f4")
        gm = re.match(r"([+-][0-9.]+%)\s*/\s*([+-][0-9.]+%)", row[6])
        assert gm
        _assert_close_fmt(f"app_rd:{bkey}:gpiv", gm.group(1), rd["lp_vs_pivot_cost_reduction_pct"], "pct2")
        _assert_close_fmt(f"app_rd:{bkey}:gfg", gm.group(2), rd["lp_vs_feature_greedy_cost_reduction_pct"], "pct2")
        checks += 4

    # 8. Verify tab:app_repair (22 rows) & tab:app_hubs (14 rows)
    for tname, grp_key, n_exp in [
        ("tab:app_repair", "table_a_pure_organic", 22),
        ("tab:app_hubs", "table_b_adversarial_hubs", 14),
    ]:
        rows = tables[tname]
        pairs = [(bk, ak, av) for bk, bv in f3[grp_key].items() for ak, av in bv["arms"].items()]
        assert len(rows) == len(pairs) == n_exp, f"{tname}: {len(rows)} vs {n_exp}"
        for row, (bk, ak, rec) in zip(rows, pairs):
            med, mn, sd = _parse_med_mean_std(row[3])
            _assert_close_fmt(f"{tname}:{bk}:{ak}:wmed", med, rec["wall_time_s_median"], "f2")
            _assert_close_fmt(f"{tname}:{bk}:{ak}:wmn", mn, rec["wall_time_s_mean"], "f2")
            _assert_close_fmt(f"{tname}:{bk}:{ak}:wsd", sd, rec["wall_time_s_std"], "f2")
            _assert_close_fmt(f"{tname}:{bk}:{ak}:gap", row[4], rec["rel_gap_median"], "e2")
            _assert_close_fmt(f"{tname}:{bk}:{ak}:draw", row[5], rec["delta_raw_fp64_median"], "e2")
            _assert_close_fmt(f"{tname}:{bk}:{ak}:dmax", row[6], rec["peak_max_deg_mean"], "int")
            checks += 6

    # 9. Verify tab:app_cpu (6 rows)
    rows = tables["tab:app_cpu"]
    h2h = f3["fair_cpu_paf_opt_head_to_head"]
    cpu_keys = [
        "20ng_js_l2_4k_organic_32t",
        "20ng_js_l2_4k_organic_64t",
        "pbmc5k_js_l2_4k_organic_32t",
        "cifar10_sqcos_l2_4k_organic_32t",
        "pbmc5k_bc_l2_4k_1scan_cert_32t",
        "20ng_js_l2_4k_hubs12_32t",
    ]
    assert len(rows) == 6
    for row, ck in zip(rows, cpu_keys):
        rec = h2h[ck]
        _assert_close_fmt(f"cpu:{ck}:gpu", row[2], rec["tropmet_s"], "f2")
        _assert_close_fmt(f"cpu:{ck}:cpu", row[3], rec["cpu_paf_opt_s"], "f2")
        checks += 2

    # 10. Verify tab:app_csr (5 rows) -- check wall-clock medians directly from raw leaf JSONs (single rounding!)
    import statistics as _stats
    def _find_csr_atomic_block(d: dict, tokens: tuple[str, ...]) -> tuple[float, float]:
        for k, v in d.items():
            kl = k.lower()
            if all(t in kl for t in tokens) and isinstance(v, dict):
                if "tropmet_pdhg" in v and "atomic_pdhg" in v:
                    return float(v["tropmet_pdhg"]["wall_time_s"]), float(v["atomic_pdhg"]["wall_time_s"])
                if all(sd in v for sd in ("101", "202", "303")):
                    return (
                        _stats.median(float(v[sd]["tropmet_pdhg"]["wall_time_s"]) for sd in ("101", "202", "303")),
                        _stats.median(float(v[sd]["atomic_pdhg"]["wall_time_s"]) for sd in ("101", "202", "303")),
                    )
                if "42" in v and isinstance(v["42"], dict) and "tropmet_pdhg" in v["42"]:
                    return float(v["42"]["tropmet_pdhg"]["wall_time_s"]), float(v["42"]["atomic_pdhg"]["wall_time_s"])
        raise KeyError(f"Could not find leaf CSR/atomic block matching {tokens}")

    leaf_csr_walls = {
        "Cora-CC 2.7k (organic)": (
            float(s0b["suite1_real_cclp"]["cora_cc_2708"]["tropmet_pdhg"]["wall_time_s"]),
            float(s0b["suite1_real_cclp"]["cora_cc_2708"]["atomic_pdhg"]["wall_time_s"]),
        ),
        "20NG-JS-l2 4k (hubs=12, 3-seed)": _find_csr_atomic_block(b3, ("20ng", "js", "4096")),
        "20NG-JS-l2 8k (hubs=12, 3-seed)": _find_csr_atomic_block(b3, ("20ng", "js", "8192")),
        "20NG-CC 4k (organic, 3-seed)": _find_csr_atomic_block(b2, ("cclp", "20ng", "4096")),
        "20NG-CC 8k (organic, 3-seed)": _find_csr_atomic_block(b2, ("cclp", "20ng", "8192")),
    }
    rows = tables["tab:app_csr"]
    csr_keys = [
        "Cora-CC 2.7k (organic)",
        "20NG-JS-l2 4k (hubs=12, 3-seed)",
        "20NG-JS-l2 8k (hubs=12, 3-seed)",
        "20NG-CC 4k (organic, 3-seed)",
        "20NG-CC 8k (organic, 3-seed)",
    ]
    assert len(rows) == 5
    for row, ck in zip(rows, csr_keys):
        rec = f4[ck]
        cw_raw, aw_raw = leaf_csr_walls[ck]
        _assert_close_fmt(f"csr:{ck}:ar", row[1], rec["csr_peak_active_ratio_mean"], "f4")
        _assert_close_fmt(f"csr:{ck}:dmax", row[2], rec["csr_peak_max_deg_mean"], "int")
        _assert_close_fmt(f"csr:{ck}:cw", row[3], cw_raw, "f2")
        _assert_close_fmt(f"csr:{ck}:aw", row[4], aw_raw, "f2")
        _assert_close_fmt(f"csr:{ck}:cm", row[5], rec["csr_ms_per_iter_mean"], "f3")
        _assert_close_fmt(f"csr:{ck}:am", row[6], rec["atomic_ms_per_iter_mean"], "f3")
        _assert_close_fmt(f"csr:{ck}:sp", row[7], rec["csr_vs_atomic_per_iter_speedup"], "f2x")
        _assert_close_fmt(f"csr:{ck}:cg", row[8], rec["csr_rel_gap_median"], "e2")
        _assert_close_fmt(f"csr:{ck}:ag", row[9], rec["atomic_rel_gap_median"], "e2")
        checks += 9

    # 11. Verify tab:app_csr_seeds (3 rows)
    rows = tables["tab:app_csr_seeds"]
    assert len(rows) == 3
    for row, sd in zip(rows, ["101", "202", "303"]):
        p1 = rw["cclp_20ng_8192_3seed"][sd]["tropmet_pdhg_p1"]
        p05 = b2["cclp_20ng_8192"][sd]["tropmet_pdhg"]
        at = b2["cclp_20ng_8192"][sd]["atomic_pdhg"]
        _assert_close_fmt(f"s8k:{sd}:p1w", row[1], p1["wall_time_s"], "f2")
        _assert_close_fmt(f"s8k:{sd}:p1g", row[2], p1["cert"]["rel_gap"], "e2")
        _assert_close_fmt(f"s8k:{sd}:p05w", row[3], p05["wall_time_s"], "f2")
        _assert_close_fmt(f"s8k:{sd}:p05g", row[4], p05["cert"]["rel_gap"], "e2")
        _assert_close_fmt(f"s8k:{sd}:atw", row[5], at["wall_time_s"], "f2")
        _assert_close_fmt(f"s8k:{sd}:atg", row[6], at["cert"]["rel_gap"], "e2")
        checks += 6

    print(f"G41-3 VERIFICATION PASS: {len(expected_tables)}/12 tables, {checks} individual numeric cells matched locked JSONs with 0 mismatches.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
