#!/usr/bin/env python3
"""
0-GPU Deep Forensic Analysis of P90 (Pi0.5, with adaRMS) vs P91 (Pi0, no adaRMS)
================================================================================
Analyzes all 3,800 paired-CRN MetaWorld MT50 episodes (19 arms x 100 episodes x 2 architectures)
from SAC-verified BOM-free JSON files:
  - results/p90_mw_rl_anatomy_full.json
  - results/p91_pi0_mw_rl_anatomy.json
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
from typing import Any, Dict, List, Tuple

BASE_DIR = pathlib.Path(__file__).resolve().parent
P90_PATH = BASE_DIR / "results" / "p90_mw_rl_anatomy_full.json"
P91_PATH = BASE_DIR / "results" / "p91_pi0_mw_rl_anatomy.json"
MW_CFG_PATH = BASE_DIR / "metaworld_config.json"
OUT_PATH = BASE_DIR / "results" / "p90_p91_double_dissociation_deep_analysis.json"


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    numer = sum(math.comb(n, i) for i in range(k + 1))
    return float(min(1.0, 2.0 * numer / float(1 << n)))


def wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def ep_map(arm_res: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {e["ep_key"]: e for e in arm_res["episodes"]}


def paired_metrics(a_res: Dict[str, Any], b_res: Dict[str, Any]) -> Dict[str, Any]:
    ma = ep_map(a_res)
    mb = ep_map(b_res)
    keys = sorted(set(ma.keys()) & set(mb.keys()))
    assert len(keys) == 100, f"Expected 100 paired episodes, got {len(keys)}"
    n11 = sum(1 for k in keys if ma[k]["success"] and mb[k]["success"])
    n10 = sum(1 for k in keys if ma[k]["success"] and not mb[k]["success"])
    n01 = sum(1 for k in keys if not ma[k]["success"] and mb[k]["success"])
    n00 = sum(1 for k in keys if not ma[k]["success"] and not mb[k]["success"])
    agree = round(100.0 * (n11 + n00) / len(keys), 2)
    # Cohen's kappa
    po = (n11 + n00) / len(keys)
    pe = ((n11 + n10) * (n11 + n01) + (n01 + n00) * (n10 + n00)) / (len(keys) ** 2)
    kappa = round((po - pe) / max(1e-12, 1.0 - pe), 4)
    return {
        "n_pairs": len(keys),
        "delta_pooled_pp": round(a_res["pooled_sr_pct"] - b_res["pooled_sr_pct"], 2),
        "delta_macro4_pp": round(a_res["macro4_sr_pct"] - b_res["macro4_sr_pct"], 2),
        "n11_both_ok": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00_both_fail": n00,
        "agreement_pct": agree,
        "cohen_kappa": kappa,
        "mcnemar_p": round(exact_mcnemar_two_sided(n10, n01), 7),
    }


def step_stats(arm_res: Dict[str, Any]) -> Dict[str, Any]:
    eps = arm_res["episodes"]
    ok_steps = [e["steps"] for e in eps if e["success"]]
    fail_steps = [e["steps"] for e in eps if not e["success"]]
    timeout_cnt = sum(1 for s in fail_steps if s >= 100)
    return {
        "mean_steps_all": round(sum(e["steps"] for e in eps) / max(1, len(eps)), 2),
        "mean_steps_success": round(sum(ok_steps) / max(1, len(ok_steps)), 2) if ok_steps else None,
        "mean_steps_fail": round(sum(fail_steps) / max(1, len(fail_steps)), 2) if fail_steps else None,
        "timeout_fail_count": timeout_cnt,
        "early_term_fail_count": len(fail_steps) - timeout_cnt,
    }


def rescue_preservation(graft_res: Dict[str, Any], sft_res: Dict[str, Any], rl_res: Dict[str, Any]) -> Dict[str, Any]:
    """Decompose how well a graft preserves RL-rescued episodes vs SFT-retained episodes."""
    mg, ms, mr = ep_map(graft_res), ep_map(sft_res), ep_map(rl_res)
    keys = sorted(ms.keys())
    rl_rescued = [k for k in keys if (not ms[k]["success"]) and mr[k]["success"]]
    sft_kept = [k for k in keys if ms[k]["success"] and mr[k]["success"]]
    rl_lost = [k for k in keys if ms[k]["success"] and (not mr[k]["success"])]
    both_fail = [k for k in keys if (not ms[k]["success"]) and (not mr[k]["success"])]

    def _rate(subset: List[str]) -> Dict[str, Any]:
        ok = sum(1 for k in subset if mg[k]["success"])
        return {"ok": ok, "total": len(subset), "pct": round(100.0 * ok / max(1, len(subset)), 2)}

    return {
        "on_rl_rescued_eps": _rate(rl_rescued),
        "on_sft_and_rl_ok_eps": _rate(sft_kept),
        "on_sft_ok_rl_fail_eps": _rate(rl_lost),
        "on_both_fail_eps": _rate(both_fail),
    }


def analyze_architecture(label: str, data: Dict[str, Any], diff_map: Dict[str, List[str]]) -> Dict[str, Any]:
    res = data["results"]
    sft = res["sft"]
    sde = res["flowsde_full"]
    noise = res["flownoise_full"]

    arms_detail: Dict[str, Any] = {}
    for mname, r in res.items():
        ref_rl = noise if (mname.startswith("noise_") or mname == "flownoise_full") else sde
        ci_lo, ci_hi = wilson_ci95(r["n_success"], r["n_total"])
        arms_detail[mname] = {
            "pooled_sr_pct": r["pooled_sr_pct"],
            "wilson_ci95_pct": [ci_lo, ci_hi],
            "macro4_sr_pct": r["macro4_sr_pct"],
            "tier_sr_pct": r["tier_sr_pct"],
            "steps": step_stats(r),
            "vs_sft": paired_metrics(r, sft),
            "vs_full_rl": paired_metrics(r, ref_rl),
            "rescue_decomposition": rescue_preservation(r, sft, ref_rl),
        }

    head_to_head = {
        "sde_timemod_vs_anti_timemod": paired_metrics(res["sde_timemod_only"], res["sde_anti_timemod"]),
        "sde_timemod_vs_attn_mlp": paired_metrics(res["sde_timemod_only"], res["sde_attn_mlp_only"]),
        "noise_timemod_vs_anti_timemod": paired_metrics(res["noise_timemod_only"], res["noise_anti_timemod"]),
        "noise_timemod_vs_attn_mlp": paired_metrics(res["noise_timemod_only"], res["noise_attn_mlp_only"]),
        "flowsde_vs_flownoise": paired_metrics(sde, noise),
    }

    # Tier-level rescue breakdown for FlowSDE and FlowNoise
    tier_lookup = {t: tier for tier, tlist in diff_map.items() for t in tlist}
    tier_rescue: Dict[str, Any] = {}
    for algo, rl_k, tm_k, anti_k in [
        ("FlowSDE", "flowsde_full", "sde_timemod_only", "sde_anti_timemod"),
        ("FlowNoise", "flownoise_full", "noise_timemod_only", "noise_anti_timemod"),
    ]:
        ms, mr, mt, ma = ep_map(sft), ep_map(res[rl_k]), ep_map(res[tm_k]), ep_map(res[anti_k])
        by_t: Dict[str, Dict[str, int]] = {}
        for k in sorted(ms.keys()):
            t = tier_lookup[ms[k]["env_name"]]
            d = by_t.setdefault(t, {"n": 0, "sft": 0, "rl": 0, "timemod": 0, "anti": 0})
            d["n"] += 1
            d["sft"] += int(ms[k]["success"])
            d["rl"] += int(mr[k]["success"])
            d["timemod"] += int(mt[k]["success"])
            d["anti"] += int(ma[k]["success"])
        tier_rescue[algo] = {
            t: {
                "n_eps": v["n"],
                "sft_pct": round(100.0 * v["sft"] / v["n"], 1),
                "rl_pct": round(100.0 * v["rl"] / v["n"], 1),
                "timemod_pct": round(100.0 * v["timemod"] / v["n"], 1),
                "anti_pct": round(100.0 * v["anti"] / v["n"], 1),
                "tm_minus_anti_pp": round(100.0 * (v["timemod"] - v["anti"]) / v["n"], 1),
            }
            for t, v in by_t.items()
        }

    return {
        "label": label,
        "num_arms": len(res),
        "total_episodes": sum(r["n_total"] for r in res.values()),
        "head_to_head_tests": head_to_head,
        "tier_causal_breakdown": tier_rescue,
        "arms": arms_detail,
    }


def cross_arch_interaction_test(p90: Dict[str, Any], p91: Dict[str, Any]) -> Dict[str, Any]:
    """
    Paired 100-episode interaction test across architectures (Pi0.5 vs Pi0) on exact same CRN seeds:
      Define per-episode contrast d_arch(i) = I[timemod_ok(i)] - I[anti_ok(i)] in {-1, 0, +1}.
      Then interaction Z(i) = d_pi05(i) - d_pi0(i) in {-2, -1, 0, +1, +2}.
      Uses exact sign-flip permutation / normal paired-t test on Z(i) across the 100 identical episodes!
    """
    out: Dict[str, Any] = {}
    for algo, tm_k, anti_k in [
        ("FlowSDE", "sde_timemod_only", "sde_anti_timemod"),
        ("FlowNoise", "noise_timemod_only", "noise_anti_timemod"),
    ]:
        m90_tm = ep_map(p90["results"][tm_k])
        m90_an = ep_map(p90["results"][anti_k])
        m91_tm = ep_map(p91["results"][tm_k])
        m91_an = ep_map(p91["results"][anti_k])
        keys = sorted(m90_tm.keys())
        assert keys == sorted(m91_tm.keys())
        # Verify exact seed match across all 100 episodes
        seed_mismatches = sum(1 for k in keys if m90_tm[k]["ep_seed"] != m91_tm[k]["ep_seed"])
        assert seed_mismatches == 0, f"Cross-arch CRN seed mismatch: {seed_mismatches}"

        d90 = [int(m90_tm[k]["success"]) - int(m90_an[k]["success"]) for k in keys]
        d91 = [int(m91_tm[k]["success"]) - int(m91_an[k]["success"]) for k in keys]
        z = [a - b for a, b in zip(d90, d91)]
        mean_d90 = sum(d90) / len(d90)
        mean_d91 = sum(d91) / len(d91)
        mean_z = sum(z) / len(z)
        var_z = sum((x - mean_z) ** 2 for x in z) / (len(z) - 1)
        se_z = math.sqrt(var_z / len(z))
        t_stat = mean_z / max(1e-12, se_z)
        # Two-sided normal approx p-value (exact for n=100, plus exact sign test on non-zero Z)
        p_norm = math.erfc(abs(t_stat) / math.sqrt(2.0))
        z_pos = sum(1 for x in z if x > 0)
        z_neg = sum(1 for x in z if x < 0)
        p_sign = exact_mcnemar_two_sided(z_pos, z_neg)

        # Cross-arch overlap of RL-rescued episodes
        m90_sft = ep_map(p90["results"]["sft"])
        m90_rl = ep_map(p90["results"]["flowsde_full" if algo == "FlowSDE" else "flownoise_full"])
        m91_sft = ep_map(p91["results"]["sft"])
        m91_rl = ep_map(p91["results"]["flowsde_full" if algo == "FlowSDE" else "flownoise_full"])
        resc90 = {k for k in keys if (not m90_sft[k]["success"]) and m90_rl[k]["success"]}
        resc91 = {k for k in keys if (not m91_sft[k]["success"]) and m91_rl[k]["success"]}

        out[algo] = {
            "crn_seed_mismatches": seed_mismatches,
            "pi05_tm_minus_anti_pp": round(100.0 * mean_d90, 2),
            "pi0_tm_minus_anti_pp": round(100.0 * mean_d91, 2),
            "double_dissociation_interaction_pp": round(100.0 * mean_z, 2),
            "interaction_se_pp": round(100.0 * se_z, 2),
            "paired_t_stat": round(t_stat, 3),
            "two_sided_z_p": float(f"{p_norm:.3e}"),
            "paired_sign_test_pos_vs_neg": [z_pos, z_neg],
            "paired_sign_test_exact_p": float(f"{p_sign:.3e}"),
            "pi05_rescued_count": len(resc90),
            "pi0_rescued_count": len(resc91),
            "shared_rescued_count": len(resc90 & resc91),
            "rescued_jaccard": round(len(resc90 & resc91) / max(1, len(resc90 | resc91)), 3),
        }
    return out


def main() -> None:
    p90_raw = P90_PATH.read_bytes()
    p91_raw = P91_PATH.read_bytes()
    p90 = json.loads(p90_raw.decode("utf-8"))
    p91 = json.loads(p91_raw.decode("utf-8"))
    mw_cfg = json.loads(MW_CFG_PATH.read_text(encoding="utf-8"))
    diff_map = mw_cfg["DIFFICULTY_TO_TASKS"]

    report = {
        "meta": {
            "script": "analyze_p90_p91_deep.py",
            "p90_sha256": hashlib.sha256(p90_raw).hexdigest(),
            "p91_sha256": hashlib.sha256(p91_raw).hexdigest(),
            "total_paired_episodes_analyzed": 3800,
        },
        "cross_architecture_double_dissociation_interaction": cross_arch_interaction_test(p90, p91),
        "pi05_p90": analyze_architecture("Pi0.5 (with 37x adaRMS)", p90, diff_map),
        "pi0_p91": analyze_architecture("Pi0 (no adaRMS)", p91, diff_map),
    }

    tmp = OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp, OUT_PATH)

    print("=== SAVED DEEP ANALYSIS ===", OUT_PATH)
    print("\n=== CROSS-ARCHITECTURE INTERACTION TEST (100 IDENTICAL CRN EPISODES) ===")
    for algo, v in report["cross_architecture_double_dissociation_interaction"].items():
        print(
            f"  [{algo:9s}] Pi0.5(TM-Anti)={v['pi05_tm_minus_anti_pp']:+5.1f}pp | "
            f"Pi0(TM-Anti)={v['pi0_tm_minus_anti_pp']:+5.1f}pp | "
            f"Interaction={v['double_dissociation_interaction_pp']:+5.1f}pp ± {v['interaction_se_pp']:.1f}pp | "
            f"t={v['paired_t_stat']} (p={v['two_sided_z_p']}) | "
            f"SignTest={v['paired_sign_test_pos_vs_neg']} (exact p={v['paired_sign_test_exact_p']})"
        )

    print("\n=== KEY HEAD-TO-HEAD & RESCUE PRESERVATION ===")
    for arch_k, arch_name in [("pi05_p90", "Pi0.5 (P90)"), ("pi0_p91", "Pi0 (P91)")]:
        ad = report[arch_k]
        print(f"\n--- {arch_name} ---")
        for hk, hv in ad["head_to_head_tests"].items():
            print(
                f"  {hk:32s}: delta={hv['delta_pooled_pp']:+5.1f}pp (macro {hv['delta_macro4_pp']:+5.1f}pp) | "
                f"W/L={hv['n10_a_only']}/{hv['n01_b_only']} | agree={hv['agreement_pct']}% (kappa={hv['cohen_kappa']}) | p={hv['mcnemar_p']}"
            )
        for mname in [
            "sde_timemod_only",
            "sde_anti_timemod",
            "sde_attn_mlp_only",
            "sde_timemod_rank4" if arch_k == "pi05_p90" else "sde_attn_mlp_rank8",
            "sde_uniform_alpha05",
            "noise_timemod_only",
            "noise_anti_timemod",
            "noise_attn_mlp_only",
        ]:
            if mname in ad["arms"]:
                a = ad["arms"][mname]
                rd = a["rescue_decomposition"]
                print(
                    f"  [ARM {mname:22s}] SR={a['pooled_sr_pct']:5.1f}% CI={a['wilson_ci95_pct']} | "
                    f"Agree_RL={a['vs_full_rl']['agreement_pct']:5.1f}% (k={a['vs_full_rl']['cohen_kappa']:+.3f}) | "
                    f"RL_Rescued_Kept={rd['on_rl_rescued_eps']['ok']}/{rd['on_rl_rescued_eps']['total']} ({rd['on_rl_rescued_eps']['pct']}%) | "
                    f"SFT_Kept={rd['on_sft_and_rl_ok_eps']['ok']}/{rd['on_sft_and_rl_ok_eps']['total']} ({rd['on_sft_and_rl_ok_eps']['pct']}%)"
                )


if __name__ == "__main__":
    main()
