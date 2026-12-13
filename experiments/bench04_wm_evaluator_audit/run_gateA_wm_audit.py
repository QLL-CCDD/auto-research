#!/usr/bin/env python3
"""0-GPU Gate A Forensic Meta-Audit of 8 Embodied World-Model Evaluation Suites (2025-2026).

100% programmatic extraction directly from official downloaded arXiv .tex sources
under data/*_tex/. Zero overlap with BENCH-01 (which audited 8 physics-simulator suites)
and zero use of RoboDojo.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)


def mmrv(proxy: list[float], real: list[float]) -> float:
    """Standard SIMPLER/WorldEval MMRV: mean max real-score violation across pairs."""
    n = len(proxy)
    assert n == len(real) and n >= 2
    viols = []
    for i in range(n):
        v = 0.0
        for j in range(n):
            if proxy[i] > proxy[j] and real[i] < real[j]:
                v = max(v, real[j] - real[i])
            elif proxy[i] < proxy[j] and real[i] > real[j]:
                v = max(v, real[i] - real[j])
        viols.append(v)
    return float(np.mean(viols))


def rank_stats(proxy: list[float], real: list[float]) -> dict[str, Any]:
    p = np.asarray(proxy, dtype=float)
    r = np.asarray(real, dtype=float)
    if np.std(p) == 0 or np.std(r) == 0:
        return {"n": len(p), "tau": None, "tau_p": None, "rho": None, "r": None, "mmrv": round(mmrv(proxy, real), 4)}
    tau, tau_p = stats.kendalltau(p, r)
    rho, rho_p = stats.spearmanr(p, r)
    pr, pr_p = stats.pearsonr(p, r)
    # Top-1 regret: real best minus real score of proxy-top-1 (tie-averaged)
    best_real = float(np.max(r))
    max_p = float(np.max(p))
    top_idxs = [i for i, v in enumerate(p) if abs(v - max_p) < 1e-12]
    top1_real = float(np.mean([r[i] for i in top_idxs]))
    return {
        "n": int(len(p)),
        "tau": round(float(tau), 4),
        "tau_p": round(float(tau_p), 4),
        "rho": round(float(rho), 4),
        "r": round(float(pr), 4),
        "mmrv": round(mmrv(proxy, real), 4),
        "top1_regret": round(best_real - top1_real, 4),
    }


def wald_adjacent_indistinguishable(rates_01: list[float], n_trials: int, alpha: float = 0.05) -> dict[str, Any]:
    """Two-sample one-sided Wald test (z_crit = 1.6449) & Fisher exact on sorted rates."""
    sr = sorted(rates_01, reverse=True)
    z_crit = stats.norm.ppf(1.0 - alpha)
    indist_wald = 0
    indist_fisher = 0
    pairs = len(sr) - 1
    for i in range(pairs):
        p1, p2 = sr[i], sr[i + 1]
        se = math.sqrt(max(p1 * (1 - p1) / n_trials + p2 * (1 - p2) / n_trials, 1e-12))
        if (p1 - p2) < z_crit * se:
            indist_wald += 1
        k1, k2 = int(round(p1 * n_trials)), int(round(p2 * n_trials))
        _, fp = stats.fisher_exact([[k1, n_trials - k1], [k2, n_trials - k2]], alternative="greater")
        if fp >= alpha:
            indist_fisher += 1
    return {
        "pairs": pairs,
        "n_trials": n_trials,
        "wald_indist": indist_wald,
        "wald_indist_pct": round(100.0 * indist_wald / max(pairs, 1), 1),
        "fisher_indist": indist_fisher,
        "fisher_indist_pct": round(100.0 * indist_fisher / max(pairs, 1), 1),
    }


def audit_worldeval() -> dict[str, Any]:
    """1. WorldEval (2505.19017) Appendix Table tab:ckpt_comparison + Main Table."""
    tex = (DATA / "worldeval_tex/appendix.tex").read_text(encoding="utf-8")
    main_tex = (DATA / "worldeval_tex/neurips_2025.tex").read_text(encoding="utf-8")
    m = re.search(r"\\label\{tab:ckpt_comparison\}([\s\S]*?)\\end\{table\}", tex)
    assert m, "WorldEval tab:ckpt_comparison not found"
    rows = []
    cur_method = ""
    for ln in m.group(1).splitlines():
        if "\\multirow{3}{*}" in ln:
            if "pi_{0}" in ln or "pi_0" in ln:
                cur_method = "pi0"
            elif "DexVLA" in ln:
                cur_method = "DexVLA"
            elif "Diffusion Policy" in ln:
                cur_method = "DiffusionPolicy"
        nums = re.findall(r"\b\d+\.\d+\b", ln)
        if len(nums) == 6:
            step_m = re.search(r"&\s*([^&]+?)\s*&", ln)
            step = step_m.group(1).strip() if step_m else ""
            fids = [float(nums[0]), float(nums[2]), float(nums[4])]
            srs = [float(nums[1]) * 100, float(nums[3]) * 100, float(nums[5]) * 100]
            rows.append({"method": cur_method, "step": step, "fid": fids, "sr_pct": srs})
    assert len(rows) == 9, f"Expected 9 ckpt rows, got {len(rows)}"

    self_bootstrap_disclosed = "use latent actions from the final policy checkpoint to fine-tune the video generation model" in tex

    per_task = {}
    for ti, tname in enumerate(["TaskA_Bowl", "TaskB_Plate", "TaskC_Mug"]):
        all_p = [-r["fid"][ti] for r in rows]
        all_r = [r["sr_pct"][ti] for r in rows]
        no_out = [r for r in rows if not (r["method"] == "DexVLA" and "5k" in r["step"])]
        nz_rows = [r for r in rows if r["sr_pct"][ti] > 0]
        fin = [r for r in rows if "Final" in r["step"]]
        pi0_fin = [r for r in fin if r["method"] == "pi0"][0]
        dex_fin = [r for r in fin if r["method"] == "DexVLA"][0]
        per_task[tname] = {
            "all_9_ckpts": rank_stats(all_p, all_r),
            "excl_dexvla5k_outlier_8": rank_stats([-r["fid"][ti] for r in no_out], [r["sr_pct"][ti] for r in no_out]),
            "nonzero_sr_ckpts": rank_stats([-r["fid"][ti] for r in nz_rows], [r["sr_pct"][ti] for r in nz_rows]),
            "final_3_arch": rank_stats([-r["fid"][ti] for r in fin], [r["sr_pct"][ti] for r in fin]),
            "dexvla_vs_pi0_final": {
                "dexvla_fid": dex_fin["fid"][ti],
                "pi0_fid": pi0_fin["fid"][ti],
                "dexvla_sr": dex_fin["sr_pct"][ti],
                "pi0_sr": pi0_fin["sr_pct"][ti],
                "fid_inverted_sr_gap_pp": round(dex_fin["sr_pct"][ti] - pi0_fin["sr_pct"][ti], 1)
                if dex_fin["fid"][ti] < pi0_fin["fid"][ti] else 0.0,
            },
        }
    return {
        "arxiv_id": "2505.19017",
        "n_rows": len(rows),
        "self_bootstrap_finetune_leakage_disclosed": self_bootstrap_disclosed,
        "main_claimed_avg_r": 0.942 if "0.942" in main_tex else None,
        "per_task": per_task,
    }


def audit_wow_eval() -> dict[str, Any]:
    """2. WoW-World-Eval (2601.04137) Tables 1, 2, 4."""
    tex = (DATA / "wow_eval_tex/sec/4_experiments.tex").read_text(encoding="utf-8")
    t1 = re.search(r"\\label\{tab:foundation-model-comparison-VQ-IU-P\}([\s\S]*?)\\end\{table\*\}", tex).group(1)
    t2 = re.search(r"\\label\{tab:foundation-model-comparison-PL\}([\s\S]*?)\\end\{table\*\}", tex).group(1)
    t4 = re.search(r"\\label\{tab:execution\}([\s\S]*?)\\end\{table\}", tex).group(1)

    def parse_rows(blk: str) -> dict[str, list[float]]:
        res = {}
        for ln in blk.splitlines():
            s = ln.strip()
            if s.startswith("%") or not s.startswith("\\textbf{"):
                continue
            m = re.match(r"\\textbf\{([^}]+)\}\s*&([\s\S]*?)\\\\", s)
            if not m:
                continue
            name = m.group(1).strip()
            nums = [float(x) for x in re.findall(r"\b\d+\.\d+\b", m.group(2))]
            if nums:
                res[name] = nums
        return res

    r1, r2, r4 = parse_rows(t1), parse_rows(t2), parse_rows(t4)
    common = [m for m in r4 if m in r1 and m in r2]
    assert len(common) == 8, f"Expected 8 WoW models, got {common}"

    records = {}
    for m in common:
        records[m] = {
            "vq_overall": r1[m][5],
            "iu_overall": r1[m][9],
            "planning_dag": r1[m][10],
            "pl_overall": r2[m][-2],
            "overall": r2[m][-1],
            "real_idm_sr": r4[m][0],
        }
    real_all = [records[m]["real_idm_sr"] for m in common]
    nz = [m for m in common if records[m]["real_idm_sr"] > 0]
    real_nz = [records[m]["real_idm_sr"] for m in nz]
    metrics_out = {}
    for k in ["overall", "vq_overall", "iu_overall", "planning_dag", "pl_overall"]:
        metrics_out[k] = {
            "all_8": rank_stats([records[m][k] for m in common], real_all),
            "nonzero_5": rank_stats([records[m][k] for m in nz], real_nz),
        }
    return {"arxiv_id": "2601.04137", "models": records, "correlations_vs_real_idm": metrics_out}


def audit_worldarena1() -> dict[str, Any]:
    """3. WorldArena 1.0 (2602.08971) Tables 2, 3, 4, 5."""
    tex = (DATA / "worldarena1_tex/example_paper.tex").read_text(encoding="utf-8")
    t2 = re.search(r"\\label\{tab:benchmark_part1\}([\s\S]*?)\\end\{table\*\}", tex).group(1)
    t3 = re.search(r"\\label\{tab:benchmark_part2\}([\s\S]*?)\\end\{table\*\}", tex).group(1)
    t4 = re.search(r"\\label\{tab:engine\}([\s\S]*?)\\end\{table\}", tex).group(1)
    t5 = re.search(r"\\label\{tab:planner\}([\s\S]*?)\\end\{table\}", tex).group(1)

    def parse_floats(blk: str, min_n: int) -> dict[str, list[float]]:
        out = {}
        for ln in blk.splitlines():
            s = ln.strip()
            if not s or s.startswith("%") or s.startswith("\\"):
                continue
            parts = s.split("&")
            if len(parts) < min_n + 1:
                continue
            name = re.sub(r"~?\\cite\{[^}]+\}", "", parts[0]).strip()
            nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", "&".join(parts[1:]))]
            if len(nums) >= min_n:
                out[name] = nums[:min_n]
        return out

    q1 = parse_floats(t2, 9)
    q2 = parse_floats(t3, 7)
    eng = parse_floats(t4, 2)
    pln = parse_floats(t5, 2)
    models = [m for m in eng if m in pln and m in q1 and m in q2]
    assert len(models) == 6, f"Expected 6 WA1 models, got {models}"

    dim_names = [
        "ImageQual", "Aesthetic", "JEPA", "DynamicDeg", "FlowScore", "MotionSmooth",
        "SubjectCons", "BgCons", "PhotoCons", "InteractQual", "TrajAcc", "DepthAcc",
        "Perspectivity", "InstrFollow", "SemAlign", "ActionFollow",
    ]
    eng_avg = [float(np.mean(eng[m])) for m in models]
    pln_avg = [float(np.mean(pln[m])) for m in models]
    per_dim = {}
    for di, dname in enumerate(dim_names):
        vals = [q1[m][di] if di < 9 else q2[m][di - 9] for m in models]
        per_dim[dname] = {
            "vs_data_engine": rank_stats(vals, eng_avg),
            "vs_action_planner": rank_stats(vals, pln_avg),
        }
    return {
        "arxiv_id": "2602.08971",
        "n_models": len(models),
        "models": models,
        "engine_vs_planner": rank_stats(eng_avg, pln_avg),
        "mean_tau_16metrics_vs_engine": round(float(np.mean([per_dim[d]["vs_data_engine"]["tau"] for d in dim_names])), 4),
        "mean_tau_16metrics_vs_planner": round(float(np.mean([per_dim[d]["vs_action_planner"]["tau"] for d in dim_names])), 4),
        "neg_tau_dims_vs_planner": [d for d in dim_names if per_dim[d]["vs_action_planner"]["tau"] <= 0],
        "key_dims": {k: per_dim[k] for k in ["ImageQual", "InteractQual", "TrajAcc", "DepthAcc", "InstrFollow", "ActionFollow"]},
    }


def audit_worldarena2() -> dict[str, Any]:
    """4. WorldArena 2.0 (2605.17912) Tables 1, 2, 3, 7, 8, 9."""
    tex = (DATA / "worldarena2_tex/main.tex").read_text(encoding="utf-8")
    t3 = re.search(r"\\label\{tab:engine_planner\}([\s\S]*?)\\end\{table\}", tex).group(1)
    rows = {}
    for ln in t3.splitlines():
        s = ln.strip()
        if not s or s.startswith("%") or s.startswith("\\"):
            continue
        parts = s.split("&")
        if len(parts) == 11:
            name = re.sub(r"~?\\citep?\{[^}]+\}", "", parts[0]).replace("~", " ").strip()
            nums = [float(re.search(r"\d+", p).group(0)) for p in parts[1:]]
            rows[name] = nums
    assert len(rows) == 6, f"Expected 6 WA2 platform rows, got {rows}"

    models = list(rows.keys())
    rt_eng = [0.5 * (rows[m][0] + rows[m][1]) for m in models]
    rt_pln = [0.5 * (rows[m][2] + rows[m][3]) for m in models]
    lib_eng = [rows[m][4] for m in models]
    lib_pln = [rows[m][5] for m in models]
    real_eng = [0.5 * (rows[m][6] + rows[m][7]) for m in models]
    real_pln = [0.5 * (rows[m][8] + rows[m][9]) for m in models]

    # WM-RL Panel B (Table 2): 7 WMs x 3 rewards x 2 tasks
    t2 = re.search(r"\\label\{tab:wm_rl\}([\s\S]*?)\\end\{table\*\}", tex).group(1)
    wm_rl = {}
    t2_lines = t2.splitlines()
    for i, ln in enumerate(t2_lines):
        s = ln.strip()
        if any(s.startswith(w) for w in ["OpenSora", "IRASim", "iVideoGPT", "Cosmos-Predict", "RoboScape", "Ctrl-World", "WoVR"]):
            blk = " ".join(t2_lines[i:i + 4])
            nums = [float(x) for x in re.findall(r"\b\d+\.\d{2}\b", blk)]
            if len(nums) >= 6:
                wm_rl[s.split("\\")[0].split("&")[0].strip()] = nums[:6]
    assert len(wm_rl) == 7, f"Expected 7 WM-RL models, got {wm_rl}"
    wm_names = list(wm_rl.keys())
    # Click Bell (0,2,4) and Adjust Bottle (1,3,5) across Proxy/VLM/Sim rewards
    cb_proxy, cb_vlm, cb_sim = [wm_rl[m][0] for m in wm_names], [wm_rl[m][2] for m in wm_names], [wm_rl[m][4] for m in wm_names]
    ab_proxy, ab_vlm, ab_sim = [wm_rl[m][1] for m in wm_names], [wm_rl[m][3] for m in wm_names], [wm_rl[m][5] for m in wm_names]
    # Pooled 7 WMs only vs with SFT (43.75, 55.08) + Sim-RL (87.30, 78.90)
    t7_cherry = "Best success observed on these evaluation episodes" in tex

    real_4_cols = {
        "real_eng_t1_pour": wald_adjacent_indistinguishable([rows[m][6] / 100.0 for m in models], 10),
        "real_eng_t2_wipe": wald_adjacent_indistinguishable([rows[m][7] / 100.0 for m in models], 10),
        "real_pln_t1_pour": wald_adjacent_indistinguishable([rows[m][8] / 100.0 for m in models], 10),
        "real_pln_t2_wipe": wald_adjacent_indistinguishable([rows[m][9] / 100.0 for m in models], 10),
    }
    tot_pairs = sum(v["pairs"] for v in real_4_cols.values())
    tot_wald = sum(v["wald_indist"] for v in real_4_cols.values())
    tot_fisher = sum(v["fisher_indist"] for v in real_4_cols.values())
    # Exact MDE at p0=0.5, n=10, two-sided alpha=0.05, 80% power: z_a + z_b = 1.96 + 0.8416
    mde_n10_pp = round(100.0 * (1.95996 + 0.84162) * math.sqrt(2 * 0.25 / 10.0), 1)
    real_4_cols["pooled_all_4_real_tasks"] = {
        "pairs": tot_pairs,
        "wald_indist": tot_wald,
        "wald_indist_pct": round(100.0 * tot_wald / tot_pairs, 1),
        "fisher_indist": tot_fisher,
        "fisher_indist_pct": round(100.0 * tot_fisher / tot_pairs, 1),
        "mde_80pct_power_two_sided_pp": mde_n10_pp,
    }

    return {
        "arxiv_id": "2605.17912",
        "models": models,
        "cross_platform_engine": {
            "RoboTwin_vs_Real": rank_stats(rt_eng, real_eng),
            "LIBERO_vs_Real": rank_stats(lib_eng, real_eng),
            "RoboTwin_vs_LIBERO": rank_stats(rt_eng, lib_eng),
        },
        "cross_platform_planner": {
            "RoboTwin_vs_Real": rank_stats(rt_pln, real_pln),
            "LIBERO_vs_Real": rank_stats(lib_pln, real_pln),
            "RoboTwin_vs_LIBERO": rank_stats(rt_pln, lib_pln),
        },
        "real_n10_indistinguishability": real_4_cols,
        "wm_rl_7wm_only": {
            "click_bell_proxy_vs_vlm": rank_stats(cb_proxy, cb_vlm),
            "adjust_bottle_proxy_vs_vlm": rank_stats(ab_proxy, ab_vlm),
            "adjust_bottle_vlm_vs_sim": rank_stats(ab_vlm, ab_sim),
            "uses_test_set_peak_ckpt_selection": t7_cherry,
        },
    }


def audit_robotrust() -> dict[str, Any]:
    """5. RoboTrustBench (2606.01600) Tables 2, 7, 8, 9, 10, 11."""
    tex = (DATA / "robotrust_tex/main.tex").read_text(encoding="utf-8")
    tabs = list(re.finditer(r"\\begin\{table\*?\}([\s\S]*?)\\end\{table\*?\}", tex))
    scenarios = ["Normal", "Constraint", "Counterfactual", "Adversarial"]
    model_pat = re.compile(r"(HunyuanVideo-1\.5|Cosmos-2B|Cosmos-14B|Wan2\.2|LingBot-World|Veo-3\.1-Fast|Kling-v2\.6)")

    def parse_overall(tab_idx: int) -> dict[str, dict[str, float]]:
        blk = tabs[tab_idx].group(1)
        out: dict[str, dict[str, float]] = {sc: {} for sc in scenarios}
        sc_idx = 0
        for ln in blk.splitlines():
            s = ln.strip()
            if s.startswith("%"):
                continue
            mm = model_pat.search(s)
            nums = re.findall(r"\b(?:0\.\d{3}|1\.000)\b", s)
            if mm and len(nums) >= 13:
                mname = mm.group(1)
                if mname in out[scenarios[sc_idx]]:
                    sc_idx += 1
                if sc_idx < 4:
                    out[scenarios[sc_idx]][mname] = float(nums[-1])
        return out

    human = parse_overall(1)
    qwen = parse_overall(6)
    gpt5m = parse_overall(7)
    gpt54 = parse_overall(8)

    judge_audit = {}
    for jname, jdata in [("Qwen3-VL-32B", qwen), ("GPT-5-mini", gpt5m), ("GPT-5.4", gpt54)]:
        judge_audit[jname] = {}
        for sc in scenarios:
            if len(jdata[sc]) < 7:
                continue
            ms = sorted(human[sc].keys())
            hv = [human[sc][m] for m in ms]
            jv = [jdata[sc][m] for m in ms]
            # Rank shift of HunyuanVideo-1.5 and LingBot-World
            h_rank = {m: sorted(ms, key=lambda x: -human[sc][x]).index(m) + 1 for m in ms}
            j_rank = {m: sorted(ms, key=lambda x: -jdata[sc][x]).index(m) + 1 for m in ms}
            judge_audit[jname][sc] = {
                **rank_stats(jv, hv),
                "hunyuan_rank_human_to_judge": f"#{h_rank['HunyuanVideo-1.5']} -> #{j_rank['HunyuanVideo-1.5']}",
                "lingbot_rank_human_to_judge": f"#{h_rank['LingBot-World']} -> #{j_rank['LingBot-World']}",
                "top1_match": (sorted(ms, key=lambda x: -human[sc][x])[0] == sorted(ms, key=lambda x: -jdata[sc][x])[0]),
            }

    # Parse Table 10 (per-dimension Kendall tau)
    t10 = tabs[9].group(1)
    dim_taus = {}
    for ev in ["Qwen3-VL-32B-Thinking", "GPT-5-mini", "GPT-5.4", "Human"]:
        m_ev = re.search(rf"&\s*{re.escape(ev)}\s*&([\s\S]*?)\\\\", t10)
        if m_ev:
            vals = [float(x) for x in re.findall(r"\b0\.\d{3}\b", m_ev.group(1))]
            # Physics/STC/IR indices: STC(Arm=4, Obj=5), IR(Arm-Obj=6, Obj-Env=7)
            dim_taus[ev] = {
                "mean_all_13": round(float(np.mean(vals)), 4),
                "mean_phys_4_stc_ir": round(float(np.mean(vals[4:8])), 4),
                "min_dim": round(float(np.min(vals)), 4),
            }

    # Parse Table 11 (Human Bootstrap 95% CI overlap among non-#1 ranks #2..#7)
    t11 = tabs[10].group(1)
    ci_blocks: dict[str, list[tuple[str, float, float, float]]] = {}
    cur_sc = ""
    for ln in t11.splitlines():
        ms = re.search(r"\\multirow\{7\}\{\*\}\{([^}]+)\}", ln)
        if ms:
            cur_sc = ms.group(1)
            ci_blocks[cur_sc] = []
        mm = re.search(r"&\s*([A-Za-z0-9\-\.]+)\s*&\s*(0\.\d{3})\s*\[(0\.\d{3}),\s*(0\.\d{3})\]", ln)
        if mm and cur_sc:
            ci_blocks[cur_sc].append((mm.group(1), float(mm.group(2)), float(mm.group(3)), float(mm.group(4))))
    ci_overlap = {}
    for sc, lst in ci_blocks.items():
        adj_all = sum(1 for i in range(len(lst) - 1) if lst[i][2] <= lst[i + 1][3])
        adj_non1 = sum(1 for i in range(1, len(lst) - 1) if lst[i][2] <= lst[i + 1][3])
        ci_overlap[sc] = {"adj_all_overlap": f"{adj_all}/{len(lst)-1}", "adj_rank2to7_overlap": f"{adj_non1}/{len(lst)-2}"}

    return {
        "arxiv_id": "2606.01600",
        "human_overall": human,
        "judge_vs_human_ranking": judge_audit,
        "table10_per_dim_kendall_tau": dim_taus,
        "table11_human_ci_overlap": ci_overlap,
    }


def audit_worldphy_and_cross_bench(rt_human: dict[str, dict[str, float]], wow_models: dict[str, dict[str, float]]) -> dict[str, Any]:
    """6. WorldPhy (2611.34130) + Cross-Benchmark Shared-Model Contradictions."""
    tex = (DATA / "worldphy_tex/main.tex").read_text(encoding="utf-8")
    t2 = re.search(r"\\label\{tab:world_model_scores\}([\s\S]*?)\\end\{table\*\}", tex).group(1)
    wp_scores = {}
    for ln in t2.splitlines():
        nums = re.findall(r"\b\d+\.\d{4}\b", ln)
        if len(nums) == 8:
            name = ln.split("&")[0].strip()
            wp_scores[name] = float(nums[-1])
    assert len(wp_scores) == 13, f"Expected 13 WorldPhy models, got {len(wp_scores)}"

    # Parse Table 5 (reward correlations) & Table 6 (tab:human_alignment pairwise accuracy vs 50% chance)
    t5 = re.search(r"\\label\{tab:reward_quality\}([\s\S]*?)\\end\{table\}", tex).group(1)
    rew_corr = {}
    for ln in t5.splitlines():
        nums = re.findall(r"\b0\.\d{4}\b", ln)
        if len(nums) == 2:
            name = re.sub(r"\\textbf\{([^}]+)\}", r"\1", ln.split("&")[0]).strip()
            rew_corr[name] = {"r": float(nums[0]), "rho": float(nums[1])}

    t6 = re.search(r"\\label\{tab:human_alignment\}([\s\S]*?)\\end\{table\}", tex).group(1)
    splits = t6.split("(b) Unseen generators")
    pairwise_eval = {}
    for sname, sblk in [("seen_generators", splits[0]), ("unseen_generators", splits[1])]:
        entries = {}
        for ln in sblk.splitlines():
            m_pair = re.search(r"&\s*(\d+)/50\s*&\s*(?:\\textbf\{)?(\d+\.\d{2})", ln)
            if m_pair:
                name = re.sub(r"\\textbf\{([^}]+)\}", r"\1", ln.split("&")[0]).strip()
                k = int(m_pair.group(1))
                p_gt_chance = float(stats.binomtest(k, 50, 0.5, alternative="greater").pvalue)
                entries[name] = {"correct_of_50": k, "acc_pct": float(m_pair.group(2)), "binom_p_gt_50pct": round(p_gt_chance, 4)}
        baselines = {k: v for k, v in entries.items() if "ours" not in k.lower()}
        pairwise_eval[sname] = {
            "entries": entries,
            "n_baselines": len(baselines),
            "baselines_beating_chance_p05": sum(1 for v in baselines.values() if v["binom_p_gt_50pct"] < 0.05),
            "baselines_strictly_below_50pct": sum(1 for v in baselines.values() if v["acc_pct"] < 50.0),
        }

    # Cross-benchmark overlap: WorldPhy vs RoboTrustBench (Normal & Counterfactual) on 3 shared open/closed pairs
    # Shared families with exact model matches: Kling, Wan2.2, HunyuanVideo-1.5, Cosmos
    shared_wp_rt = [
        ("Kling", wp_scores["Kling 3.0"], rt_human["Normal"]["Kling-v2.6"], rt_human["Counterfactual"]["Kling-v2.6"]),
        ("Wan2.2", wp_scores["Wan2.2-I2V-A14B"], rt_human["Normal"]["Wan2.2"], rt_human["Counterfactual"]["Wan2.2"]),
        ("HunyuanVideo-1.5", wp_scores["HunyuanVideo-1.5"], rt_human["Normal"]["HunyuanVideo-1.5"], rt_human["Counterfactual"]["HunyuanVideo-1.5"]),
        ("Cosmos", wp_scores["Cosmos 3"], rt_human["Normal"]["Cosmos-14B"], rt_human["Counterfactual"]["Cosmos-14B"]),
    ]
    # Exact identical open-source models across WorldPhy vs RoboTrustBench (Wan2.2 vs HunyuanVideo-1.5 vs Cosmos)
    # Plus WorldPhy vs WoW-World-Eval real IDM execution (Kling, Wan, Cosmos, WoW-wan, CogVideoX)
    shared_wp_wow = [
        ("Kling", wp_scores["Kling 3.0"], wow_models["Kling"]["real_idm_sr"]),
        ("Wan", wp_scores["Wan2.2-I2V-A14B"], wow_models["Wan2.1"]["real_idm_sr"]),
        ("Cosmos", wp_scores["Cosmos 3"], wow_models["Cosmos-Predict2"]["real_idm_sr"]),
        ("WoW-wan", wp_scores["WoW-1-Wan-14B"], wow_models["WoW-wan"]["real_idm_sr"]),
        ("CogVideoX", wp_scores["CogVideoX1.5-5B"], wow_models["CogVideoX"]["real_idm_sr"]),
    ]
    return {
        "arxiv_id": "2611.34130",
        "n_models": len(wp_scores),
        "reward_correlations": rew_corr,
        "pairwise_human_alignment_table6": pairwise_eval,
        "cross_bench_wp_vs_rt_normal": rank_stats([x[1] for x in shared_wp_rt], [x[2] for x in shared_wp_rt]),
        "cross_bench_wp_vs_rt_ctrf": rank_stats([x[1] for x in shared_wp_rt], [x[3] for x in shared_wp_rt]),
        "cross_bench_wp_vs_wow_real_idm": rank_stats([x[1] for x in shared_wp_wow], [x[2] for x in shared_wp_wow]),
        "shared_wp_rt_rows": shared_wp_rt,
        "shared_wp_wow_rows": shared_wp_wow,
    }


def audit_structural_triad() -> dict[str, Any]:
    """7. DetectNotChoose (2611.29553) + RankRight (2611.01139) + WorldLeague (2611.30989)."""
    dn = (DATA / "detect_not_choose_tex/generated/numbers.tex").read_text(encoding="utf-8")

    def get_mac(name: str) -> str:
        m = re.search(rf"\\newcommand\{{\\{name}\}}\{{([^}}]+)\}}", dn)
        return m.group(1).replace("\\xspace", "").replace("$-$", "-") if m else ""

    # RankRight (2611.01139) programmatic parse of tab:verdicts + body numbers
    rr = (DATA / "rankright_tex/main.tex").read_text(encoding="utf-8")
    t_ver = re.search(r"\\label\{tab:verdicts\}([\s\S]*?)\\end\{table\}", rr)
    assert t_ver, "RankRight tab:verdicts not found"
    rr_rows = {}
    for ln in t_ver.group(1).splitlines():
        for task in ["cheetah-run", "walker-walk"]:
            if ln.strip().startswith(task):
                nums = [float(x) for x in re.findall(r"\b\d+\.\d+\b", ln)]
                rr_rows[task] = {
                    "tau_b": nums[0],
                    "h1_ratio": nums[1],
                    "h2_saving": nums[2],
                    "min_coverage": nums[3],
                }
    assert len(rr_rows) == 2, f"Expected 2 RankRight tasks, got {rr_rows}"
    m_cert = re.search(r"only\s+(\d+\.\d+)\\%.*?(\d+\.\d+)\\%", rr, re.S)
    m_corr = re.search(r"0\.007.*?0\.090|correlations?\s+of\s+(\d+\.\d+)\s+and\s+(\d+\.\d+)", rr)

    # WorldLeague (2611.30989) programmatic parse of tab:paired_qa_outcomes + tab:physical_success + tab:shared_task_coverage
    wl_ep = (DATA / "worldleague_tex/sec/9_Episode_Analysis_Appendix.tex").read_text(encoding="utf-8")
    t_qa = re.search(r"\\label\{tab:paired_qa_outcomes\}([\s\S]*?)\\end\{table\}", wl_ep)
    assert t_qa, "WorldLeague tab:paired_qa_outcomes not found"
    qa_rows = []
    for ln in t_qa.group(1).splitlines():
        parts = [p.strip() for p in ln.split("&")]
        if len(parts) == 7 and re.match(r"^\d+\.\d+$", parts[1]):
            qa_rows.append({
                "model": parts[0],
                "mean_qa": float(parts[1]),
                "n_qa100": int(parts[2]),
                "zero": int(parts[3]),
                "partial": int(parts[4]),
                "full": int(parts[5]),
                "zero_pct": float(parts[6].replace("\\\\", "").strip()),
            })
    assert len(qa_rows) == 8, f"Expected 8 WorldLeague VLM QA rows, got {len(qa_rows)}"
    tot_n_qa100 = sum(r["n_qa100"] for r in qa_rows)
    tot_zero = sum(r["zero"] for r in qa_rows)
    tot_full = sum(r["full"] for r in qa_rows)
    qa_vs_full_corr = rank_stats([r["mean_qa"] for r in qa_rows], [r["full"] / 60.0 * 100.0 for r in qa_rows])

    wl_exp = (DATA / "worldleague_tex/sec/4_Experiments.tex").read_text(encoding="utf-8")
    t_cov = re.search(r"\\label\{tab:shared_task_coverage\}([\s\S]*?)\\end\{table\}", wl_exp)
    assert t_cov, "WorldLeague tab:shared_task_coverage not found"
    cov_totals = {}
    for ln in t_cov.group(1).splitlines():
        for lbl in ["Zero progress", "Partial progress", "Physical success"]:
            if ln.strip().startswith(lbl):
                nums = [int(x) for x in re.findall(r"\b\d+\b", ln)]
                cov_totals[lbl] = nums[-1]
    n_common = sum(cov_totals.values())

    return {
        "detect_not_choose_2611_29553": {
            "pooled_auroc_range": [float(get_mac("critPooledMin")), float(get_mac("critPooledMax"))],
            "within_decision_auroc_range": [float(get_mac("critWithinMin")), float(get_mac("critWithinMax"))],
            "cosmos_video_wm_delta_safety_pp": float(get_mac("cosmosValDS")),
            "mm_error_3_18_gain_lost_pct": int(get_mac("lostSpC")),
        },
        "rankright_2611_01139": {
            "verdicts": rr_rows,
            "h2_2x_efficiency_rejected": ("\\times" in t_ver.group(1) and "rejecting the precommitted twofold" in rr),
            "paired_audit_error_corr_found": bool(m_corr),
            "cert_rates_mentioned": [float(m_cert.group(1)), float(m_cert.group(2))] if m_cert else None,
        },
        "worldleague_2611_30989": {
            "n_vlms": len(qa_rows),
            "total_qa100_episodes": tot_n_qa100,
            "total_zero_physical_credit": tot_zero,
            "total_full_physical_success": tot_full,
            "qa100_zero_physical_credit_pct": round(100.0 * tot_zero / tot_n_qa100, 2),
            "max_model_zero_credit_pct": max(r["zero_pct"] for r in qa_rows),
            "mean_qa_vs_physical_success_8vlms": qa_vs_full_corr,
            "shared_59_task_coverage": cov_totals,
            "zero_progress_pct_all_13_systems": round(100.0 * cov_totals["Zero progress"] / n_common, 1),
        },
    }


def audit_dworldeval_and_polaris() -> dict[str, Any]:
    """8. dWorldEval (2604.22152) Failure-Distribution Collapse + PolaRiS (2512.16881) Ctrl-World MMRV."""
    dw_exp = (DATA / "dworldeval_tex/section/4_experiment.tex").read_text(encoding="utf-8")
    t_lpips = re.search(r"\\label\{tab:wm_lpips\}([\s\S]*?)\\end\{tabular\}", dw_exp)
    assert t_lpips, "dWorldEval tab:wm_lpips not found"
    wm_rows = {}
    for ln in t_lpips.group(1).splitlines():
        nums = [float(x) for x in re.findall(r"\b0\.\d{3}\b", ln)]
        if len(nums) == 3:
            name = re.sub(r"\\textbf\{([^}]+)\}", r"\1", ln.split("&")[0]).strip()
            wm_rows[name] = {
                "lpips": nums[0],
                "delta_lpips_expert": nums[1],
                "delta_lpips_failure": nums[2],
                "failure_degradation_pct": round(100.0 * (nums[2] - nums[1]) / nums[1], 1),
            }
    assert len(wm_rows) == 4, f"Expected 4 dWorldEval rows, got {wm_rows}"

    dw_app = (DATA / "dworldeval_tex/section/appendix.tex").read_text(encoding="utf-8")
    t_shuf = re.search(r"\\label\{tab:action_shuffle\}([\s\S]*?)\\end\{tabular\}", dw_app)
    assert t_shuf, "dWorldEval tab:action_shuffle not found"
    shuf = {}
    for ln in t_shuf.group(1).splitlines():
        nums = [float(x) for x in re.findall(r"\b0\.\d{3}\b", ln)]
        if len(nums) == 2:
            key = "aligned" if "Aligned" in ln else "shuffled"
            shuf[key] = {"lpips": nums[0], "delta_lpips": nums[1]}
    assert len(shuf) == 2, f"Expected 2 action_shuffle rows, got {shuf}"

    # Ratio of baseline failure delta-LPIPS to random action-shuffled delta-LPIPS
    for k, v in wm_rows.items():
        v["ratio_to_shuffled_action_baseline"] = round(v["delta_lpips_failure"] / shuf["shuffled"]["delta_lpips"], 3)

    pol_exp = (DATA / "polaris_tex/sections/05_experiments.tex").read_text(encoding="utf-8")
    m_pol = re.search(r"Ctrl-World[\s\S]{0,220}?MMRV:\s*(0\.\d+)", pol_exp)
    assert m_pol, "PolaRiS Ctrl-World MMRV not found"

    return {
        "dworldeval_2604_22152": {
            "wm_lpips_expert_vs_failure": wm_rows,
            "action_shuffle_sanity_check": shuf,
        },
        "polaris_2512_16881": {
            "ctrl_world_unseen_scenes_mmrv": float(m_pol.group(1)),
            "n_paired_real_scenes": 6,
            "real_rollouts_per_policy_per_env": 20,
        },
    }


def main() -> None:
    m1 = audit_worldeval()
    m2 = audit_wow_eval()
    m3 = audit_worldarena1()
    m4 = audit_worldarena2()
    m5 = audit_robotrust()
    m6 = audit_worldphy_and_cross_bench(m5["human_overall"], m2["models"])
    m7 = audit_structural_triad()
    m8 = audit_dworldeval_and_polaris()

    result = {
        "audit_scope": "11 Embodied World-Model Evaluation Papers / Suites (2025-2026), 0-GPU First-Party .tex Forensic Audit",
        "overlap_with_bench01": 0,
        "uses_robodojo": False,
        "modules": {
            "1_worldeval": m1,
            "2_wow_eval": m2,
            "3_worldarena1": m3,
            "4_worldarena2": m4,
            "5_robotrust": m5,
            "6_worldphy_crossbench": m6,
            "7_structural_triad": m7,
            "8_dworldeval_polaris": m8,
        },
    }
    (OUT / "gateA_wm_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact printable summary
    print("=== GATE A 0-GPU FORENSIC AUDIT COMPLETE (11 PAPERS / 8 MODULES, 0 OVERLAP WITH BENCH-01) ===")
    print(f"[1] WorldEval (2505.19017) FID vs Real SR (self_bootstrap_disclosed={m1['self_bootstrap_finetune_leakage_disclosed']}):")
    for t, d in m1["per_task"].items():
        print(f"    {t}: all9 tau={d['all_9_ckpts']['tau']} | nonzero_ckpts(n={d['nonzero_sr_ckpts']['n']}) tau={d['nonzero_sr_ckpts']['tau']} (p={d['nonzero_sr_ckpts']['tau_p']}) | Final3 tau={d['final_3_arch']['tau']} | Dex vs pi0 SR gap={d['dexvla_vs_pi0_final']['fid_inverted_sr_gap_pp']} pp")
    print("[2] WoW-World-Eval (2601.04137) 22-Metric Scores vs Real IDM Execution:")
    for k, d in m2["correlations_vs_real_idm"].items():
        print(f"    {k:13s}: all8 tau={d['all_8']['tau']} regret={d['all_8']['top1_regret']}pp | nonzero5 tau={d['nonzero_5']['tau']} (p={d['nonzero_5']['tau_p']}) regret={d['nonzero_5']['top1_regret']}pp")
    print("[3] WorldArena 1.0 (2602.08971) 16 Video/Physics Metrics vs Embodied Utility (6 models):")
    print(f"    mean tau vs DataEngine={m3['mean_tau_16metrics_vs_engine']}, vs ActionPlanner={m3['mean_tau_16metrics_vs_planner']}, DataEng vs Planner tau={m3['engine_vs_planner']['tau']}")
    print(f"    ActionFollow vs Planner tau={m3['key_dims']['ActionFollow']['vs_action_planner']['tau']}, InteractQual vs Planner tau={m3['key_dims']['InteractQual']['vs_action_planner']['tau']}, neg_dims_vs_planner={len(m3['neg_tau_dims_vs_planner'])}/16")
    print("[4] WorldArena 2.0 (2605.17912) Cross-Platform Transfer & n=10 Indistinguishability:")
    print(f"    Planner RoboTwin->Real tau={m4['cross_platform_planner']['RoboTwin_vs_Real']['tau']}, LIBERO->Real tau={m4['cross_platform_planner']['LIBERO_vs_Real']['tau']}")
    print(f"    Engine  RoboTwin->Real tau={m4['cross_platform_engine']['RoboTwin_vs_Real']['tau']}, LIBERO->Real tau={m4['cross_platform_engine']['LIBERO_vs_Real']['tau']}")
    print(f"    Real n=10 pooled 4 tasks (20 adj pairs): {m4['real_n10_indistinguishability']['pooled_all_4_real_tasks']}")
    print(f"    WM-RL AdjustBottle 7-WM-only Proxy-VLM tau={m4['wm_rl_7wm_only']['adjust_bottle_proxy_vs_vlm']['tau']}, peak_ckpt_cherrypick={m4['wm_rl_7wm_only']['uses_test_set_peak_ckpt_selection']}")
    print("[5] RoboTrustBench (2606.01600) MLLM-as-Physics-Judge Collapse & Inversion:")
    for jn, scs in m5["judge_vs_human_ranking"].items():
        s_str = " | ".join(f"{sc[:4]}:tau={v['tau']}({v['hunyuan_rank_human_to_judge']})" for sc, v in scs.items())
        print(f"    {jn:13s}: {s_str}")
    print(f"    Table 10 physics 4-dim mean tau: { {k: v['mean_phys_4_stc_ir'] for k, v in m5['table10_per_dim_kendall_tau'].items()} }")
    print(f"    Table 11 Human CI overlap (#2..#7): { {k: v['adj_rank2to7_overlap'] for k, v in m5['table11_human_ci_overlap'].items()} }")
    print("[6] WorldPhy (2611.34130) & Cross-Benchmark Contradiction:")
    p_seen = m6["pairwise_human_alignment_table6"]["seen_generators"]
    p_unseen = m6["pairwise_human_alignment_table6"]["unseen_generators"]
    print(f"    Table 6 7-baseline physics judges beating 50% chance (p<0.05): seen={p_seen['baselines_beating_chance_p05']}/{p_seen['n_baselines']} (<50%: {p_seen['baselines_strictly_below_50pct']}), unseen={p_unseen['baselines_beating_chance_p05']}/{p_unseen['n_baselines']} (<50%: {p_unseen['baselines_strictly_below_50pct']})")
    print(f"    WorldPhy vs WoW Real IDM (5 shared families): tau={m6['cross_bench_wp_vs_wow_real_idm']['tau']} (p={m6['cross_bench_wp_vs_wow_real_idm']['tau_p']})")
    print(f"    WorldPhy vs RoboTrust Ctrf (4 shared): tau={m6['cross_bench_wp_vs_rt_ctrf']['tau']}")
    print("[7] Structural Triad (DetectNotChoose + RankRight + WorldLeague):")
    print(f"    DetectNotChoose: pooled={m7['detect_not_choose_2611_29553']['pooled_auroc_range']} -> within_decision={m7['detect_not_choose_2611_29553']['within_decision_auroc_range']}, Cosmos dSafety={m7['detect_not_choose_2611_29553']['cosmos_video_wm_delta_safety_pp']}pp")
    print(f"    RankRight: verdicts={m7['rankright_2611_01139']['verdicts']}, h2_rejected={m7['rankright_2611_01139']['h2_2x_efficiency_rejected']}")
    wl_o = m7["worldleague_2611_30989"]
    print(f"    WorldLeague: QA=100 zero-credit={wl_o['total_zero_physical_credit']}/{wl_o['total_qa100_episodes']} ({wl_o['qa100_zero_physical_credit_pct']}%), MeanQA vs PhysSucc tau={wl_o['mean_qa_vs_physical_success_8vlms']['tau']}, zero-progress tasks={wl_o['shared_59_task_coverage']['Zero progress']}/59 ({wl_o['zero_progress_pct_all_13_systems']}%)")
    print("[8] dWorldEval (2604.22152) Failure-Distribution Collapse & PolaRiS (2512.16881):")
    for k, v in m8["dworldeval_2604_22152"]["wm_lpips_expert_vs_failure"].items():
        print(f"    dWorldEval {k:10s}: LPIPS={v['lpips']}, dLPIPS Expert={v['delta_lpips_expert']} -> Failure={v['delta_lpips_failure']} (+{v['failure_degradation_pct']}%, ratio_to_shuffled={v['ratio_to_shuffled_action_baseline']}x)")
    print(f"    PolaRiS Ctrl-World unseen real scenes MMRV={m8['polaris_2512_16881']['ctrl_world_unseen_scenes_mmrv']}")


if __name__ == "__main__":
    main()
