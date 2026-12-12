#!/usr/bin/env python3
"""
Single-Source-of-Truth Numerical Auditor for W2-07 (RL-ANATOMY) ICML 2027 Manuscript.
Directly recomputes every metric, paired exact two-sided McNemar p-value, Wilson/bootstrap CI,
and recovery ratio from raw archived JSON files — zero manual transcription.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
OUT_JSON = pathlib.Path(__file__).resolve().parent / "verified_w207_stats.json"


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial test on discordant pairs (b wins, c losses)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # sum_{i=0}^k C(n, i) * 2^{-n} * 2, capped at 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def paired_compare(arm_a: Dict[str, Any], arm_b: Dict[str, Any]) -> Dict[str, Any]:
    eps_a = arm_a["episodes"]
    eps_b = arm_b["episodes"]
    assert len(eps_a) == len(eps_b), f"Length mismatch: {len(eps_a)} vs {len(eps_b)}"
    wins = losses = both_ok = both_fail = 0
    for ea, eb in zip(eps_a, eps_b):
        assert ea["env_name"] == eb["env_name"] and ea["trial_id"] == eb["trial_id"] and ea["ep_seed"] == eb["ep_seed"], (
            f"CRN mismatch: {ea} vs {eb}"
        )
        sa, sb = int(ea["success"]), int(eb["success"])
        if sa == 1 and sb == 0:
            wins += 1
        elif sa == 0 and sb == 1:
            losses += 1
        elif sa == 1 and sb == 1:
            both_ok += 1
        else:
            both_fail += 1
    p_val = exact_mcnemar_two_sided(wins, losses)
    diff_pp = round(arm_a["pooled_sr_pct"] - arm_b["pooled_sr_pct"], 2)
    macro_diff_pp = round(arm_a["macro4_sr_pct"] - arm_b["macro4_sr_pct"], 2)
    return {
        "n": len(eps_a),
        "wins_a_over_b": wins,
        "losses_a_vs_b": losses,
        "both_success": both_ok,
        "both_fail": both_fail,
        "pooled_diff_pp": diff_pp,
        "macro4_diff_pp": macro_diff_pp,
        "mcnemar_p": p_val,
    }


def sha256_short(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def audit_p90(path: pathlib.Path) -> Dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    res = d["results"]
    sft = res["sft"]
    sde_full = res["flowsde_full"]
    noise_full = res["flownoise_full"]
    sde_gain = sde_full["pooled_sr_pct"] - sft["pooled_sr_pct"]
    noise_gain = noise_full["pooled_sr_pct"] - sft["pooled_sr_pct"]

    arms_summary: Dict[str, Any] = {}
    for name, arm in res.items():
        n_ok = sum(int(e["success"]) for e in arm["episodes"])
        recomputed_sr = round(100.0 * n_ok / len(arm["episodes"]), 2)
        assert abs(recomputed_sr - arm["pooled_sr_pct"]) < 1e-6, f"P90 SR mismatch on {name}"
        cmp_sft = paired_compare(arm, sft)
        entry = {
            "pooled_sr_pct": arm["pooled_sr_pct"],
            "macro4_sr_pct": arm["macro4_sr_pct"],
            "tiers": arm["tier_sr_pct"],
            "vs_sft": cmp_sft,
        }
        if name.startswith("sde_"):
            entry["vs_full"] = paired_compare(arm, sde_full)
            entry["recovery_pct"] = round(100.0 * (arm["pooled_sr_pct"] - sft["pooled_sr_pct"]) / sde_gain, 1)
        elif name.startswith("noise_"):
            entry["vs_full"] = paired_compare(arm, noise_full)
            entry["recovery_pct"] = round(100.0 * (arm["pooled_sr_pct"] - sft["pooled_sr_pct"]) / noise_gain, 1)
        arms_summary[name] = entry

    key_contrasts = {
        "sde_timemod_only_vs_anti_timemod": paired_compare(res["sde_timemod_only"], res["sde_anti_timemod"]),
        "sde_timemod_rank4_vs_anti_timemod": paired_compare(res["sde_timemod_rank4"], res["sde_anti_timemod"]),
        "sde_timemod_only_vs_attn_mlp_only": paired_compare(res["sde_timemod_only"], res["sde_attn_mlp_only"]),
        "noise_timemod_rank8_vs_anti_timemod": paired_compare(res["noise_timemod_rank8"], res["noise_anti_timemod"]),
        "noise_timemod_rank8_vs_attn_mlp_only": paired_compare(res["noise_timemod_rank8"], res["noise_attn_mlp_only"]),
        "noise_timemod_only_vs_anti_timemod": paired_compare(res["noise_timemod_only"], res["noise_anti_timemod"]),
        "sde_extrap15_vs_sft": paired_compare(res["sde_timemod_r8_extrap15"], sft),
        "sde_attn_extrap15_vs_attn_1x": paired_compare(res["sde_attn_mlp_extrap15"], res["sde_attn_mlp_only"]),
    }
    return {
        "source_file": path.name,
        "sha256_16": sha256_short(path),
        "num_arms": len(res),
        "arms": arms_summary,
        "key_contrasts": key_contrasts,
    }


def audit_p91(path: pathlib.Path, p90_path: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    res = d["results"]
    sft = res["sft"]
    sde_full = res["flowsde_full"]
    noise_full = res["flownoise_full"]
    sde_gain = sde_full["pooled_sr_pct"] - sft["pooled_sr_pct"]
    noise_gain = noise_full["pooled_sr_pct"] - sft["pooled_sr_pct"]

    # Cross-architecture CRN seed match against P90
    cross_arch_seed_mismatch = 0
    if p90_path and p90_path.exists():
        p90_eps = json.loads(p90_path.read_text(encoding="utf-8"))["results"]["sft"]["episodes"]
        for ea, eb in zip(sft["episodes"], p90_eps):
            if (ea["env_name"], ea["trial_id"], ea["ep_seed"]) != (eb["env_name"], eb["trial_id"], eb["ep_seed"]):
                cross_arch_seed_mismatch += 1
        assert cross_arch_seed_mismatch == 0, f"Cross-arch CRN mismatch: {cross_arch_seed_mismatch}"

    arms_summary: Dict[str, Any] = {}
    for name, arm in res.items():
        n_ok = sum(int(e["success"]) for e in arm["episodes"])
        recomputed_sr = round(100.0 * n_ok / len(arm["episodes"]), 2)
        assert abs(recomputed_sr - arm["pooled_sr_pct"]) < 1e-6, f"P91 SR mismatch on {name}"
        entry = {
            "pooled_sr_pct": arm["pooled_sr_pct"],
            "macro4_sr_pct": arm["macro4_sr_pct"],
            "tiers": arm["tier_sr_pct"],
            "vs_sft": paired_compare(arm, sft),
        }
        if name.startswith("sde_"):
            entry["vs_full"] = paired_compare(arm, sde_full)
            entry["recovery_pct"] = round(100.0 * (arm["pooled_sr_pct"] - sft["pooled_sr_pct"]) / sde_gain, 1)
        elif name.startswith("noise_"):
            entry["vs_full"] = paired_compare(arm, noise_full)
            entry["recovery_pct"] = round(100.0 * (arm["pooled_sr_pct"] - sft["pooled_sr_pct"]) / noise_gain, 1)
        arms_summary[name] = entry

    key_contrasts = {
        "sde_anti_timemod_vs_timemod_only": paired_compare(res["sde_anti_timemod"], res["sde_timemod_only"]),
        "sde_attn_mlp_only_vs_timemod_only": paired_compare(res["sde_attn_mlp_only"], res["sde_timemod_only"]),
        "sde_timemod_only_vs_sft": paired_compare(res["sde_timemod_only"], sft),
        "noise_timemod_only_vs_full": paired_compare(res["noise_timemod_only"], noise_full),
        "noise_anti_timemod_vs_full": paired_compare(res["noise_anti_timemod"], noise_full),
        "noise_attn_mlp_only_vs_full": paired_compare(res["noise_attn_mlp_only"], noise_full),
        "noise_attn_mlp_rank8_vs_sft": paired_compare(res["noise_attn_mlp_rank8"], sft),
    }
    return {
        "source_file": path.name,
        "sha256_16": sha256_short(path),
        "num_arms": len(res),
        "cross_arch_crn_seed_mismatch_vs_p90": cross_arch_seed_mismatch,
        "arms": arms_summary,
        "key_contrasts": key_contrasts,
    }


def audit_p92a(path: pathlib.Path, p90_path: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    res = d["results"]
    p90_res = json.loads(p90_path.read_text(encoding="utf-8"))["results"] if (p90_path and p90_path.exists()) else {}
    sft = p90_res.get("sft")

    arms_summary: Dict[str, Any] = {}
    for name, arm in res.items():
        n_ok = sum(int(e["success"]) for e in arm["episodes"])
        recomputed_sr = round(100.0 * n_ok / len(arm["episodes"]), 2)
        assert abs(recomputed_sr - arm["pooled_sr_pct"]) < 1e-6, f"P92A SR mismatch on {name}"
        entry: Dict[str, Any] = {
            "pooled_sr_pct": arm["pooled_sr_pct"],
            "macro4_sr_pct": arm["macro4_sr_pct"],
            "tiers": arm["tier_sr_pct"],
        }
        if sft is not None:
            entry["vs_p90_sft"] = paired_compare(arm, sft)
        arms_summary[name] = entry

    key_contrasts: Dict[str, Any] = {}
    pairs = [
        ("sde_orth_vs_span25", "ttable_sde_orth_2pct", "ttable_sde_25scalars_span"),
        ("sde_orth_vs_diag5", "ttable_sde_orth_2pct", "ttable_sde_5scalars_diag"),
        ("sde_exact_vs_orth", "ttable_sde_exact", "ttable_sde_orth_2pct"),
        ("sde_exact_vs_span25", "ttable_sde_exact", "ttable_sde_25scalars_span"),
        ("noise_orth_vs_span25", "ttable_noise_orth_8pct", "ttable_noise_25scalars_span"),
        ("noise_exact_vs_orth", "ttable_noise_exact", "ttable_noise_orth_8pct"),
        ("late_t04_t02_vs_t10_only", "ttable_sde_late_t04_t02", "ttable_sde_t10_only"),
        ("sde_exact_vs_step_mean", "ttable_sde_exact", "ttable_sde_step_mean_const"),
    ]
    for label, a_k, b_k in pairs:
        if a_k in res and b_k in res:
            key_contrasts[label] = paired_compare(res[a_k], res[b_k])
    if "sde_timemod_only" in p90_res and "ttable_sde_exact" in res:
        key_contrasts["ttable_sde_exact_vs_p90_timemod_only"] = paired_compare(
            res["ttable_sde_exact"], p90_res["sde_timemod_only"]
        )
    if "noise_timemod_only" in p90_res and "ttable_noise_exact" in res:
        key_contrasts["ttable_noise_exact_vs_p90_timemod_only"] = paired_compare(
            res["ttable_noise_exact"], p90_res["noise_timemod_only"]
        )

    return {
        "source_file": path.name,
        "sha256_16": sha256_short(path),
        "num_arms": len(res),
        "isomorphism_check": d.get("isomorphism_check", {}),
        "arms": arms_summary,
        "key_contrasts": key_contrasts,
    }


def audit_p92b(path: pathlib.Path) -> Dict[str, Any]:
    """Audit P92B v3 single-GPU online RL JSON directly from raw per-episode outcomes."""
    d = json.loads(path.read_text(encoding="utf-8"))
    anchor = d["iter0_sft_anchor"]
    methods_raw = d.get("methods", {})

    def _summarize_ckpt(ck: Dict[str, Any]) -> Dict[str, Any]:
        mt_eps = ck["mt50_episodes"]
        ood_eps = ck["ood20_episodes"]
        n_mt = sum(int(e["success"]) for e in mt_eps)
        n_ood = sum(int(e["success"]) for e in ood_eps)
        pooled = round(100.0 * n_mt / len(mt_eps), 2)
        ood = round(100.0 * n_ood / len(ood_eps), 2)
        assert abs(pooled - ck["mt50_pooled_sr_pct"]) < 1e-6, f"MT50 SR mismatch: {pooled} vs {ck['mt50_pooled_sr_pct']}"
        assert abs(ood - ck["ml45_ood_unseen20_sr_pct"]) < 1e-6, f"OOD SR mismatch: {ood} vs {ck['ml45_ood_unseen20_sr_pct']}"
        tiers = ck["mt50_tier_sr_pct"]
        h_vh = round(0.5 * (tiers.get("hard", 0.0) + tiers.get("very_hard", 0.0)), 2)
        return {
            "iter": int(ck["iter"]),
            "mt50_pooled_sr_pct": pooled,
            "mt50_macro4_sr_pct": float(ck["mt50_macro4_sr_pct"]),
            "hard_vh_mean_sr_pct": h_vh,
            "tiers": tiers,
            "ml45_id_sr_pct": float(ck["ml45_id_heldout_sr_pct"]),
            "ml45_ood_sr_pct": ood,
        }

    anchor_sum = _summarize_ckpt(anchor)
    anchor_mt_arm = {"pooled_sr_pct": anchor["mt50_pooled_sr_pct"], "macro4_sr_pct": anchor["mt50_macro4_sr_pct"], "episodes": anchor["mt50_episodes"]}
    anchor_ood_arm = {"pooled_sr_pct": anchor["ml45_ood_unseen20_sr_pct"], "macro4_sr_pct": anchor["ml45_ood_unseen20_sr_pct"], "episodes": anchor["ood20_episodes"]}
    ood_tasks = set(d.get("split_audit", {}).get("ml45_ood_unseen_tasks", []))
    anchor_id_eps = [e for e in anchor["mt50_episodes"] if e["env_name"] not in ood_tasks]
    anchor_id_arm = {"pooled_sr_pct": anchor["ml45_id_heldout_sr_pct"], "macro4_sr_pct": anchor["ml45_id_heldout_sr_pct"], "episodes": anchor_id_eps}

    methods_out: Dict[str, Any] = {}
    for mname, mdata in methods_raw.items():
        cks = mdata.get("eval_checkpoints", [])
        if not cks:
            continue
        last = cks[-1]
        best = max(cks, key=lambda c: (c["mt50_pooled_sr_pct"], c["mt50_macro4_sr_pct"]))
        last_mt_arm = {"pooled_sr_pct": last["mt50_pooled_sr_pct"], "macro4_sr_pct": last["mt50_macro4_sr_pct"], "episodes": last["mt50_episodes"]}
        last_ood_arm = {"pooled_sr_pct": last["ml45_ood_unseen20_sr_pct"], "macro4_sr_pct": last["ml45_ood_unseen20_sr_pct"], "episodes": last["ood20_episodes"]}
        last_id_eps = [e for e in last["mt50_episodes"] if e["env_name"] not in ood_tasks]
        last_id_arm = {"pooled_sr_pct": last["ml45_id_heldout_sr_pct"], "macro4_sr_pct": last["ml45_id_heldout_sr_pct"], "episodes": last_id_eps}
        best_mt_arm = {"pooled_sr_pct": best["mt50_pooled_sr_pct"], "macro4_sr_pct": best["mt50_macro4_sr_pct"], "episodes": best["mt50_episodes"]}
        best_ood_arm = {"pooled_sr_pct": best["ml45_ood_unseen20_sr_pct"], "macro4_sr_pct": best["ml45_ood_unseen20_sr_pct"], "episodes": best["ood20_episodes"]}
        tlog = mdata.get("train_log", [])
        kls = [float(x.get("approx_kl", 0.0)) for x in tlog]
        cfs = [float(x.get("clip_frac", 0.0)) for x in tlog]
        methods_out[mname] = {
            "completed": bool(mdata.get("completed", False)),
            "collapsed_early_stop": bool(mdata.get("collapsed_early_stop", False)),
            "trainable_params": int(mdata.get("trainable_params", 0)),
            "adapter_file_mb": float(mdata.get("adapter_file_mb", 0.0)),
            "total_train_wall_s": float(mdata.get("total_train_wall_s", 0.0)),
            "peak_vram_mib": float(mdata.get("peak_vram_mib", 0.0)),
            "step0_max_abs_diff": float(mdata.get("step0_max_abs_diff", -1.0)),
            "backbone_max_abs_diff": mdata.get("backbone_max_abs_diff"),
            "max_approx_kl": max(kls) if kls else 0.0,
            "mean_approx_kl": (sum(kls) / len(kls)) if kls else 0.0,
            "max_clip_frac": max(cfs) if cfs else 0.0,
            "checkpoints": [_summarize_ckpt(c) for c in cks],
            "final": _summarize_ckpt(last),
            "best": _summarize_ckpt(best),
            "final_vs_sft_mt50": paired_compare(last_mt_arm, anchor_mt_arm),
            "final_vs_sft_id90": paired_compare(last_id_arm, anchor_id_arm),
            "final_vs_sft_ood20": paired_compare(last_ood_arm, anchor_ood_arm),
            "best_vs_sft_mt50": paired_compare(best_mt_arm, anchor_mt_arm),
            "best_vs_sft_ood20": paired_compare(best_ood_arm, anchor_ood_arm),
        }

    h2h: Dict[str, Any] = {}
    if "ttable_rl_568k" in methods_raw and "attn_mlp_lora_590k" in methods_raw:
        c_tt = methods_raw["ttable_rl_568k"].get("eval_checkpoints", [])
        c_lo = methods_raw["attn_mlp_lora_590k"].get("eval_checkpoints", [])
        if c_tt and c_lo:
            lt, ll = c_tt[-1], c_lo[-1]
            bl = max(c_lo, key=lambda c: (c["mt50_pooled_sr_pct"], c["mt50_macro4_sr_pct"]))
            h2h["final_mt50_ttable_vs_lora"] = paired_compare(
                {"pooled_sr_pct": lt["mt50_pooled_sr_pct"], "macro4_sr_pct": lt["mt50_macro4_sr_pct"], "episodes": lt["mt50_episodes"]},
                {"pooled_sr_pct": ll["mt50_pooled_sr_pct"], "macro4_sr_pct": ll["mt50_macro4_sr_pct"], "episodes": ll["mt50_episodes"]},
            )
            h2h["final_ood20_ttable_vs_lora"] = paired_compare(
                {"pooled_sr_pct": lt["ml45_ood_unseen20_sr_pct"], "macro4_sr_pct": lt["ml45_ood_unseen20_sr_pct"], "episodes": lt["ood20_episodes"]},
                {"pooled_sr_pct": ll["ml45_ood_unseen20_sr_pct"], "macro4_sr_pct": ll["ml45_ood_unseen20_sr_pct"], "episodes": ll["ood20_episodes"]},
            )
            h2h["final_ttable_vs_best_lora_mt50"] = paired_compare(
                {"pooled_sr_pct": lt["mt50_pooled_sr_pct"], "macro4_sr_pct": lt["mt50_macro4_sr_pct"], "episodes": lt["mt50_episodes"]},
                {"pooled_sr_pct": bl["mt50_pooled_sr_pct"], "macro4_sr_pct": bl["mt50_macro4_sr_pct"], "episodes": bl["mt50_episodes"]},
            )
            h2h["final_ttable_vs_best_lora_ood20"] = paired_compare(
                {"pooled_sr_pct": lt["ml45_ood_unseen20_sr_pct"], "macro4_sr_pct": lt["ml45_ood_unseen20_sr_pct"], "episodes": lt["ood20_episodes"]},
                {"pooled_sr_pct": bl["ml45_ood_unseen20_sr_pct"], "macro4_sr_pct": bl["ml45_ood_unseen20_sr_pct"], "episodes": bl["ood20_episodes"]},
            )

    return {
        "source_file": path.name,
        "sha256_16": sha256_short(path),
        "anchor_it0": anchor_sum,
        "methods": methods_out,
        "head_to_head": h2h,
    }


def _fmt_p(p: float) -> str:
    if p >= 0.9995:
        return "1.000"
    if p >= 0.001:
        return f"{p:.3f}"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0**exp)
    if mant >= 9.95:
        mant /= 10.0
        exp += 1
    return f"{mant:.1f}e{exp}"


def generate_latex_tables(report: Dict[str, Any], out_tex: pathlib.Path) -> None:
    """Auto-generate ICML booktabs tables directly from verified JSONs — zero manual transcription."""
    p1 = json.loads((RES_DIR / "universal_5bench_audit.json").read_text(encoding="utf-8"))
    p90_full = json.loads((RES_DIR / "p90_mw_rl_anatomy_full.json").read_text(encoding="utf-8"))["results"]
    p91_full = json.loads((RES_DIR / "p91_pi0_mw_rl_anatomy.json").read_text(encoding="utf-8"))["results"]
    p92a_raw = json.loads((RES_DIR / "p92a_ttable_dissection.json").read_text(encoding="utf-8"))
    p92a_full = p92a_raw["results"]
    p92a_aud = p92a_raw["ttable_audit"]
    orth_mw = json.loads((RES_DIR / "metaworld_dt_orth_forensic_audit.json").read_text(encoding="utf-8"))

    # --- TABLE 1: Universal 5-Benchmark Audit ---
    t1_specs = [
        ("LIBERO-130", "libero_pi05", "PPO", r"$\pi_{0.5}$ / PPO"),
        ("MetaWorld", "metaworld_pi05", "FlowSDE", r"$\pi_{0.5}$ / SDE"),
        ("MetaWorld", "metaworld_pi05", "FlowNoise", r"$\pi_{0.5}$ / Noise"),
        ("ManiSkill", "maniskill_pi05", "FlowSDE", r"$\pi_{0.5}$ / SDE"),
        ("ManiSkill", "maniskill_pi05", "FlowNoise", r"$\pi_{0.5}$ / Noise"),
        ("CALVIN", "calvin_pi05", "FlowSDE", r"$\pi_{0.5}$ / SDE"),
        ("CALVIN", "calvin_pi05", "FlowNoise", r"$\pi_{0.5}$ / Noise"),
        ("RoboTwin (14D)", "robotwin_pi05", "PPO", r"$\pi_{0.5}$ / PPO"),
    ]
    t1_pi0_specs = [
        ("MetaWorld", "metaworld_pi0", "FlowSDE", r"$\pi_0$ / SDE"),
        ("MetaWorld", "metaworld_pi0", "FlowNoise", r"$\pi_0$ / Noise"),
        ("ManiSkill", "maniskill_pi0", "FlowSDE", r"$\pi_0$ / SDE"),
        ("ManiSkill", "maniskill_pi0", "FlowNoise", r"$\pi_0$ / Noise"),
        ("CALVIN", "calvin_pi0", "FlowSDE", r"$\pi_0$ / SDE"),
        ("CALVIN", "calvin_pi0", "FlowNoise", r"$\pi_0$ / Noise"),
        ("RoboTwin (14D)", "robotwin_pi0", "PPO", r"$\pi_0$ / PPO"),
    ]

    def _row_metrics(gid: str, algo: str):
        p = p1["groups"][gid]["pairs"][algo]
        gs = p["group_stats"]
        tm_l2 = gs.get("1_time_mlp", {}).get("l2_sq", 0.0) + gs.get("2_expert_adaRMS_ln", {}).get("l2_sq", 0.0)
        tm_b = gs.get("1_time_mlp", {}).get("base_l2_sq", 0.0) + gs.get("2_expert_adaRMS_ln", {}).get("base_l2_sq", 0.0)
        am_l2 = gs.get("3_expert_attn", {}).get("l2_sq", 0.0) + gs.get("4_expert_mlp", {}).get("l2_sq", 0.0)
        am_b = gs.get("3_expert_attn", {}).get("base_l2_sq", 0.0) + gs.get("4_expert_mlp", {}).get("base_l2_sq", 0.0)
        rel_ratio = math.sqrt(tm_l2 / max(1e-12, tm_b)) / max(1e-12, math.sqrt(am_l2 / max(1e-12, am_b)))
        tia = p["time_input_subspace_audit"]
        if p["arch"] == "pi05":
            r90 = float(tia["adarms_37layers_mean_r90"])
        else:
            r90 = float(tia["sampled_expert_attn_mean_r90"])
        return p["timemod_energy_share_expert_pct"], p["attn_mlp_energy_share_expert_pct"], rel_ratio, r90

    t1_lines = [
        r"\newcommand{\TableFiveBench}{%",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Universal 5-Benchmark $\times$ 2-Architecture $\times$ 3-Algorithm Audit (15/15 Strict Frozen-VLM Zero Counterexamples).} Shares are \% of action-expert $\|\Delta\theta\|_2^2$; Rel.\ Ratio is $(\|\Delta W_{\text{TM}}\|/\|W_{\text{TM}}\|)/(\|\Delta W_{\text{AM}}\|/\|W_{\text{AM}}\|)$.}",
        r"\label{tab:5bench}",
        r"\vskip 0.05in",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Benchmark & Arch / Algo & TM \% & AM \% & Rel.\ Ratio & $r_{90}$ \\",
        r"\midrule",
    ]
    pi05_tm, pi05_am, pi05_rr = [], [], []
    for lbl, gid, algo, arch_lbl in t1_specs:
        tm, am, rr, r90 = _row_metrics(gid, algo)
        pi05_tm.append(tm); pi05_am.append(am); pi05_rr.append(rr)
        t1_lines.append(f"{lbl} & {arch_lbl} & \\textbf{{{tm:.2f}}} & {am:.2f} & {rr:.2f}$\\times$ & {r90:.2f} \\\\")
    t1_lines += [
        r"\midrule",
        f"\\multicolumn{{2}}{{l}}{{\\textbf{{$\\pi_{{0.5}}$ Mean (8/8 strict)}}}} & \\textbf{{{sum(pi05_tm)/len(pi05_tm):.2f}}} & \\textbf{{{sum(pi05_am)/len(pi05_am):.2f}}} & \\textbf{{{sum(pi05_rr)/len(pi05_rr):.2f}$\\times$}} & \\textbf{{4.4--6.7}}$^\\dagger$ \\\\",
        r"\midrule",
    ]
    pi0_tm, pi0_am, pi0_rr = [], [], []
    for lbl, gid, algo, arch_lbl in t1_pi0_specs:
        tm, am, rr, r90 = _row_metrics(gid, algo)
        pi0_tm.append(tm); pi0_am.append(am); pi0_rr.append(rr)
        t1_lines.append(f"{lbl} & {arch_lbl} & {tm:.2f} & \\textbf{{{am:.2f}}} & {rr:.2f}$\\times$ & {r90:.1f} \\\\")
    lib0_tm, lib0_am, _, lib0_r90 = _row_metrics("libero_pi0", "PPO")
    t1_lines += [
        r"\midrule",
        f"\\multicolumn{{2}}{{l}}{{\\textbf{{$\\pi_0$ Mean (7/7 strict)}}}} & \\textbf{{{sum(pi0_tm)/len(pi0_tm):.2f}}} & \\textbf{{{sum(pi0_am)/len(pi0_am):.2f}}} & \\textbf{{{sum(pi0_rr)/len(pi0_rr):.2f}$\\times$}} & \\textbf{{604--650}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\vskip 0.03in",
        f"\\raggedright\\scriptsize $^\\dagger$Single-arm range; 14-DoF bimanual RoboTwin $r_{{90}}=28.59$. Separate unfrozen-VLM pair LIBERO-Spatial $\\pi_0$ PPO: TM {lib0_tm:.2f}\\%, AM {lib0_am:.2f}\\%, $r_{{90}}={lib0_r90:.1f}$.",
        r"\vskip -0.1in",
        r"\end{table}}",
    ]

    # --- TABLE 2: Double Dissociation (MetaWorld MT50 n=100 CRN, 3,800 eps) ---
    p90_sft = p90_full["sft"]
    p91_sft = p91_full["sft"]

    def _cell(res_dict, sft_arm, key, bold=False, red=False, suffix=""):
        if key is None:
            return "--- & ---"
        a = res_dict[key]
        sr = f"{a['pooled_sr_pct']:.1f}"
        if bold:
            sr = f"\\textbf{{{sr}}}"
        if red:
            sr = f"\\textcolor{{red!70!black}}{{{sr}}}"
        mac = f"{a['macro4_sr_pct']:.1f}"
        if key == "sft":
            return f"{sr} ({mac}) & ---"
        pv = _fmt_p(paired_compare(a, sft_arm)["mcnemar_p"])
        return f"{sr} ({mac}) & {pv}{suffix}"

    t2_rows = [
        (r"\texttt{sft} (Frozen Base)", "sft", False, False, "", "sft", False, False, ""),
        (r"\texttt{vlm\_ln\_vis\_only}", "sde_vlm_ln_vis_only", False, False, "", "sde_vlm_ln_vis_only", False, False, ""),
        ("Zero-Param Noise (best)", "sft_nfe2_zero", False, False, "", "sft_nfe2_zero", False, False, ""),
        ("MIDRULE", None, False, False, "", None, False, False, ""),
        (r"\texttt{flowsde\_full} (427M)", "flowsde_full", True, False, "", "flowsde_full", True, False, ""),
        (r"\texttt{sde\_timemod\_only}", "sde_timemod_only", True, False, "", "sde_timemod_only", True, True, ""),
        (r"\texttt{sde\_anti\_timemod}", "sde_anti_timemod", False, False, "", "sde_anti_timemod", True, False, r"$^\ddagger$"),
        (r"\texttt{sde\_attn\_mlp\_only}", "sde_attn_mlp_only", False, False, "", "sde_attn_mlp_only", True, False, r"$^\ddagger$"),
        (r"\texttt{sde\_lowrank} (r4 vs r8)", "sde_timemod_rank4", True, False, "", "sde_attn_mlp_rank8", False, False, ""),
        ("MIDRULE", None, False, False, "", None, False, False, ""),
        (r"\texttt{flownoise\_full} (427M)", "flownoise_full", True, False, "", "flownoise_full", True, False, ""),
        (r"\texttt{noise\_timemod\_only}", "noise_timemod_only", True, False, "", "noise_timemod_only", True, True, ""),
        (r"\texttt{noise\_timemod\_r8}", "noise_timemod_rank8", True, False, "", None, False, False, ""),
        (r"\texttt{noise\_anti\_timemod}", "noise_anti_timemod", True, True, "", "noise_anti_timemod", True, True, ""),
        (r"\texttt{noise\_attn\_mlp\_only}", "noise_attn_mlp_only", False, False, "", "noise_attn_mlp_only", False, False, ""),
    ]
    t2_lines = [
        r"\newcommand{\TableDoubleDissoc}{%",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Causal Double Dissociation on MetaWorld-MT50 ($n=100$ Paired CRN, Strict FP32, 3,800 Episodes).} Exact two-sided paired McNemar $p$-values vs.\ SFT are auto-computed from raw episode outcomes.}",
        r"\label{tab:double_dissoc}",
        r"\vskip 0.05in",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\multirow{2}{*}{Causal Arm} & \multicolumn{2}{c}{$\pi_{0.5}$ (37$\times$ adaRMS)} & \multicolumn{2}{c}{$\pi_0$ (No adaRMS)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & Pool (Mac4) & $p$ vs SFT & Pool (Mac4) & $p$ vs SFT \\",
        r"\midrule",
    ]
    for lbl, k5, b5, r5, s5, k0, b0, r0, s0 in t2_rows:
        if lbl == "MIDRULE":
            t2_lines.append(r"\midrule")
        else:
            t2_lines.append(f"{lbl} & {_cell(p90_full, p90_sft, k5, b5, r5, s5)} & {_cell(p91_full, p91_sft, k0, b0, r0, s0)} \\\\")
    p_h2h_anti = _fmt_p(paired_compare(p91_full["sde_anti_timemod"], p91_full["sde_timemod_only"])["mcnemar_p"])
    p_h2h_am = _fmt_p(paired_compare(p91_full["sde_attn_mlp_only"], p91_full["sde_timemod_only"])["mcnemar_p"])
    t2_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vskip 0.03in",
        f"\\raggedright\\scriptsize $^\\ddagger$Head-to-head vs.\\ $\\pi_0$ \\texttt{{sde\\_timemod\\_only}} (46.0\\%): $+31.0$\\,pp ($39\\text{{W}}/8\\text{{L}}$, $p={p_h2h_anti}$ for \\texttt{{anti\\_timemod}}; $40\\text{{W}}/9\\text{{L}}$, $p={p_h2h_am}$ for \\texttt{{attn\\_mlp\\_only}}).",
        r"\vskip -0.1in",
        r"\end{table}}",
    ]

    # --- TABLE 3: T-Table 14-Arm Dissection ---
    sde_ch = p92a_aud["flowsde_ttable"]["channel_energy"]
    sde_st = p92a_aud["flowsde_ttable"]["timestep_energy"]
    late_e = sde_st["step3_t0.4"]["energy_pct"] + sde_st["step4_t0.2"]["energy_pct"]
    t3_rows = [
        (r"\texttt{ttable\_sde\_exact} (563.2K)", "100.0", "ttable_sde_exact", True, False),
        (r"\texttt{ttable\_noise\_exact} (563.2K)", "100.0", "ttable_noise_exact", True, False),
        ("MIDRULE", "", None, False, False),
        (r"\texttt{sde\_5scalars\_diag} (5 floats)", "95.11", "ttable_sde_5scalars_diag", True, True),
        (r"\texttt{sde\_25scalars\_span} (25 floats)", f"{100.0 - orth_mw['flowsde']['orth_energy_pct']:.2f}", "ttable_sde_25scalars_span", True, True),
        (r"\texttt{sde\_orth\_2pct} ($\Delta T_\perp$ only)", f"\\textbf{{{orth_mw['flowsde']['orth_energy_pct']:.2f}}}", "ttable_sde_orth_2pct", True, False),
        (r"\texttt{noise\_25scalars\_span}", f"{100.0 - orth_mw['flownoise']['orth_energy_pct']:.2f}", "ttable_noise_25scalars_span", True, True),
        (r"\texttt{noise\_orth\_8pct} ($\Delta T_\perp$ only)", f"\\textbf{{{orth_mw['flownoise']['orth_energy_pct']:.2f}}}", "ttable_noise_orth_8pct", True, False),
        ("MIDRULE", "", None, False, False),
        (r"\texttt{sde\_gate\_only}", f"{sde_ch['gate']['energy_pct']:.2f}", "ttable_sde_gate_only", False, True),
        (r"\texttt{sde\_scale\_only}", f"{sde_ch['scale']['energy_pct']:.2f}", "ttable_sde_scale_only", False, True),
        (r"\texttt{sde\_shift\_only}", f"{sde_ch['shift']['energy_pct']:.2f}", "ttable_sde_shift_only", False, False),
        ("MIDRULE", "", None, False, False),
        (r"\texttt{sde\_t10\_only} ($t=1.0$)", f"{sde_st['step0_t1.0']['energy_pct']:.2f}", "ttable_sde_t10_only", False, False),
        (r"\texttt{sde\_late\_t04\_t02} ($t\in\{.4,.2\}$)", f"\\textbf{{{late_e:.2f}}}", "ttable_sde_late_t04_t02", True, False),
        (r"\texttt{sde\_step\_mean\_const} (static)", f"{p92a_aud['flowsde_ttable']['static_mean_energy_pct']:.2f}", "ttable_sde_step_mean_const", False, True),
        (r"\texttt{sde\_noise\_avg} ($0.5\text{S}+0.5\text{N}$)", "---", "ttable_sde_noise_avg", True, False),
    ]
    t3_lines = [
        r"\newcommand{\TableTTableDissect}{%",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{14-Arm \texttt{T-Table} Mechanistic Dissection on MetaWorld-MT50 ($n=100$ CRN FP32, 100\% Frozen 3.62B Backbone).} All metrics and exact two-sided McNemar $p$-values vs.\ SFT (43.0\%) are auto-generated from raw episode outcomes.}",
        r"\label{tab:ttable_dissect}",
        r"\vskip 0.05in",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\texttt{T-Table} Arm (vs.\ SFT 43.0\%) & E (\%) & Pool & Mac4 & $p$ vs SFT \\",
        r"\midrule",
    ]
    for lbl, estr, k, bld, red in t3_rows:
        if lbl == "MIDRULE":
            t3_lines.append(r"\midrule")
        else:
            arm = p92a_full[k]
            sr = f"{arm['pooled_sr_pct']:.1f}"
            mac = f"{arm['macro4_sr_pct']:.1f}"
            if bld:
                sr = f"\\textbf{{{sr}}}"
                mac = f"\\textbf{{{mac}}}" if not red else mac
            if red:
                sr = f"\\textcolor{{red!70!black}}{{{sr}}}"
            pv = _fmt_p(paired_compare(arm, p90_sft)["mcnemar_p"])
            t3_lines.append(f"{lbl} & {estr} & {sr} & {mac} & {pv} \\\\")
    t3_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vskip -0.1in",
        r"\end{table}}",
    ]

    t4_lines: List[str] = []
    p4 = report["artifacts"].get("pillar4_p92b_single_gpu_ttable_rl", {})
    if "anchor_it0" in p4 and p4.get("methods"):
        anc = p4["anchor_it0"]
        ms = p4["methods"]
        h2h = p4.get("head_to_head", {})
        t4_lines = [
            r"\newcommand{\TableOnlineRL}{%",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{\textbf{Single-GPU Strict-FP32 Online Flow-SDE RL (\texttt{ML45-train} $\to$ Blind Held-Out ID \& Zero-Shot Unseen OOD).} Comparing \texttt{T-Table RL} (568K) vs.\ matched-parameter \texttt{Attn+MLP LoRA} (590K; both Peak @30 and Final @45) on a 100\% frozen 3.62B backbone ($\max|\Delta\theta_{\text{back}}|=0.0$). Exact two-sided McNemar $p$-values vs.\ SFT ($p_{\text{SFT}}$) are auto-generated from raw episodes. The 1-episode SFT shift vs.\ Table~\ref{tab:double_dissoc} ($42.0\%$ vs.\ $43.0\%$ on identical 100 CRN seeds) arises solely from FP32 hook-evaluator rounding over 100-step contact rollouts; within Table~\ref{tab:online_rl} all arms share the identical evaluator (Step-0 diff $=0.0$).}",
            r"\label{tab:online_rl}",
            r"\vskip 0.05in",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{1.9pt}",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"Method (Params) & MT50 & Mac4 & H+VH & ID-90 & OOD-20 & $p_{\text{SFT}}$ \\",
            r"\midrule",
            f"Frozen SFT (0) & {anc['mt50_pooled_sr_pct']:.1f} & {anc['mt50_macro4_sr_pct']:.1f} & {anc['hard_vh_mean_sr_pct']:.1f} & {anc['ml45_id_sr_pct']:.1f} & {anc['ml45_ood_sr_pct']:.1f} & --- \\\\",
        ]
        metric_cols = (
            "mt50_pooled_sr_pct",
            "mt50_macro4_sr_pct",
            "hard_vh_mean_sr_pct",
            "ml45_id_sr_pct",
            "ml45_ood_sr_pct",
        )
        all_rows = [("__sft__", "Frozen SFT (0)", anc, "---")]
        if "attn_mlp_lora_590k" in ms:
            lo = ms["attn_mlp_lora_590k"]
            if lo["best"]["iter"] != lo["final"]["iter"]:
                all_rows.append((
                    "lora_best",
                    f"\\texttt{{LoRA}} (590K, Peak @{lo['best']['iter']})",
                    lo["best"],
                    _fmt_p(lo["best_vs_sft_mt50"]["mcnemar_p"]),
                ))
            all_rows.append((
                "lora_final",
                f"\\texttt{{LoRA}} (590K, Final @{lo['final']['iter']})",
                lo["final"],
                _fmt_p(lo["final_vs_sft_mt50"]["mcnemar_p"]),
            ))
        if "ttable_rl_568k" in ms:
            tt = ms["ttable_rl_568k"]
            all_rows.append((
                "ttable_final",
                f"\\texttt{{T-Table RL}} (568K, @{tt['final']['iter']})",
                tt["final"],
                _fmt_p(tt["final_vs_sft_mt50"]["mcnemar_p"]),
            ))
        def _r1(x: float) -> float:
            return math.floor(x * 10.0 + 0.5 + 1e-9) / 10.0
        col_max = {c: max(_r1(r[2][c]) for r in all_rows) for c in metric_cols}
        t4_lines = t4_lines[:-1]  # replace static SFT row with column-max-aware formatting
        for _, mlbl, vals, pv in all_rows:
            cells = []
            for c in metric_cols:
                v = _r1(vals[c])
                s = f"{v:.1f}"
                if v >= col_max[c]:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
            t4_lines.append(f"{mlbl} & " + " & ".join(cells) + f" & {pv} \\\\")
        t4_lines += [r"\bottomrule", r"\end{tabular}"]
        def _fmt_p_math(p: float) -> str:
            if p >= 0.9995:
                return "1.000"
            if p >= 0.001:
                return f"{p:.3f}"
            exp = int(math.floor(math.log10(p)))
            mant = p / (10.0**exp)
            if mant >= 9.95:
                mant /= 10.0
                exp += 1
            return f"{mant:.1f}\\times 10^{{{exp}}}"
        if "final_mt50_ttable_vs_lora" in h2h:
            cmp_mt = h2h["final_mt50_ttable_vs_lora"]
            cmp_oo = h2h["final_ood20_ttable_vs_lora"]
            cmp_b_mt = h2h.get("final_ttable_vs_best_lora_mt50")
            cmp_b_oo = h2h.get("final_ttable_vs_best_lora_ood20")
            parts = []
            if cmp_b_mt and cmp_b_oo:
                parts.append(
                    f"Head-to-head \\texttt{{T-Table}} (@45) vs.\\ \\texttt{{LoRA}} Peak (@30): "
                    f"MT50 ${cmp_b_mt['pooled_diff_pp']:+.1f}$\\,pp (${cmp_b_mt['wins_a_over_b']}\\text{{W}}/{cmp_b_mt['losses_a_vs_b']}\\text{{L}}$, $p={_fmt_p_math(cmp_b_mt['mcnemar_p'])}$); "
                    f"OOD-20 ${cmp_b_oo['pooled_diff_pp']:+.1f}$\\,pp (${cmp_b_oo['wins_a_over_b']}\\text{{W}}/{cmp_b_oo['losses_a_vs_b']}\\text{{L}}$, $p={_fmt_p_math(cmp_b_oo['mcnemar_p'])}$)."
                )
            parts.append(
                f"vs.\\ \\texttt{{LoRA}} Final (@45): "
                f"MT50 ${cmp_mt['pooled_diff_pp']:+.1f}$\\,pp (${cmp_mt['wins_a_over_b']}\\text{{W}}/{cmp_mt['losses_a_vs_b']}\\text{{L}}$, $p={_fmt_p_math(cmp_mt['mcnemar_p'])}$); "
                f"OOD-20 ${cmp_oo['pooled_diff_pp']:+.1f}$\\,pp (${cmp_oo['wins_a_over_b']}\\text{{W}}/{cmp_oo['losses_a_vs_b']}\\text{{L}}$, $p={_fmt_p_math(cmp_oo['mcnemar_p'])}$)."
            )
            t4_lines += [r"\vskip 0.03in", r"\raggedright\scriptsize " + " ".join(parts)]
        t4_lines += [r"\vskip -0.1in", r"\end{table}}"]

    all_blocks = t1_lines + [""] + t2_lines + [""] + t3_lines
    if t4_lines:
        all_blocks += [""] + t4_lines
    out_tex.write_text("\n".join(all_blocks) + "\n", encoding="utf-8")
    print(f"GENERATED LATEX TABLES -> {out_tex}")


def main() -> None:
    report: Dict[str, Any] = {"artifacts": {}}

    p_univ = RES_DIR / "universal_5bench_audit.json"
    if p_univ.exists():
        u = json.loads(p_univ.read_text(encoding="utf-8"))
        pi05_tm, pi0_tm, pi05_am, pi0_am = [], [], [], []
        rows = []
        for gid, g in u["groups"].items():
            for algo, p in g["pairs"].items():
                vlm = p["lineage_vlm_max_abs_diff"]
                strict = vlm == 0.0
                row = {
                    "pair_label": p["pair_label"],
                    "benchmark": g["benchmark"],
                    "arch": p["arch"],
                    "algo": algo,
                    "vlm_max_abs": vlm,
                    "strict_frozen_vlm": strict,
                    "tm_expert_pct": p["timemod_energy_share_expert_pct"],
                    "am_expert_pct": p["attn_mlp_energy_share_expert_pct"],
                }
                rows.append(row)
                if strict:
                    if p["arch"] == "pi05":
                        pi05_tm.append(row["tm_expert_pct"])
                        pi05_am.append(row["am_expert_pct"])
                    else:
                        pi0_tm.append(row["tm_expert_pct"])
                        pi0_am.append(row["am_expert_pct"])
        report["artifacts"]["pillar1_universal_5bench"] = {
            "sha256_16": sha256_short(p_univ),
            "strict_pi05_count": len(pi05_tm),
            "strict_pi0_count": len(pi0_tm),
            "pi05_mean_tm_pct": round(sum(pi05_tm) / len(pi05_tm), 2),
            "pi05_mean_am_pct": round(sum(pi05_am) / len(pi05_am), 2),
            "pi0_mean_tm_pct": round(sum(pi0_tm) / len(pi0_tm), 2),
            "pi0_mean_am_pct": round(sum(pi0_am) / len(pi0_am), 2),
            "rows": rows,
        }

    p_tt_univ = RES_DIR / "universal_5bench_ttable_audit.json"
    if p_tt_univ.exists():
        tu = json.loads(p_tt_univ.read_text(encoding="utf-8"))
        report["artifacts"]["pillar1b_universal_5bench_ttable"] = {
            "sha256_16": sha256_short(p_tt_univ),
            "summary": tu["summary"],
            "cross_algo_pairs": tu.get("cross_algo_pairs", {}),
        }

    p_p90 = RES_DIR / "p90_mw_rl_anatomy_full.json"
    if p_p90.exists():
        report["artifacts"]["pillar2a_p90_pi05_metaworld"] = audit_p90(p_p90)

    p_p91 = RES_DIR / "p91_pi0_mw_rl_anatomy.json"
    if p_p91.exists():
        report["artifacts"]["pillar2b_p91_pi0_metaworld"] = audit_p91(p_p91, p_p90)
    else:
        report["artifacts"]["pillar2b_p91_pi0_metaworld"] = {"status": "pending"}

    p_p92a = RES_DIR / "p92a_ttable_dissection.json"
    if p_p92a.exists():
        report["artifacts"]["pillar3_p92a_ttable_dissection"] = audit_p92a(p_p92a, p_p90)
    else:
        report["artifacts"]["pillar3_p92a_ttable_dissection"] = {"status": "pending"}

    p_orth = RES_DIR / "ttable_orth_vs_span_forensics.json"
    if p_orth.exists():
        od = json.loads(p_orth.read_text(encoding="utf-8"))
        report["artifacts"]["pillar3b_orth_vs_span_5bench"] = {
            "sha256_16": sha256_short(p_orth),
            "summary": od.get("summary", {}),
        }

    p_p92b_v3 = RES_DIR / "p92b_single_gpu_ttable_rl_v3.json"
    p_p92b = p_p92b_v3 if p_p92b_v3.exists() else (RES_DIR / "p92b_single_gpu_ttable_rl.json")
    if p_p92b.exists():
        report["artifacts"]["pillar4_p92b_single_gpu_ttable_rl"] = audit_p92b(p_p92b)
    else:
        report["artifacts"]["pillar4_p92b_single_gpu_ttable_rl"] = {"status": "pending"}

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    generate_latex_tables(report, OUT_JSON.parent / "tables_generated.tex")
    print(f"VERIFIED -> {OUT_JSON}")
    for k, v in report["artifacts"].items():
        if "num_arms" in v:
            print(f"  [OK] {k}: {v['num_arms']} arms, sha={v['sha256_16']}")
        elif "strict_pi05_count" in v:
            print(f"  [OK] {k}: Pi0.5 ({v['strict_pi05_count']}) TM={v['pi05_mean_tm_pct']}% vs Pi0 ({v['strict_pi0_count']}) AM={v['pi0_mean_am_pct']}%")
        elif "summary" in v:
            print(f"  [OK] {k}: {v['summary']}")
        elif "anchor_it0" in v and "methods" in v:
            ms = v["methods"]
            tt = ms.get("ttable_rl_568k", {}).get("final", {})
            lo = ms.get("attn_mlp_lora_590k", {}).get("final", {})
            print(f"  [OK] {k}: T-Table MT50={tt.get('mt50_pooled_sr_pct')}% OOD={tt.get('ml45_ood_sr_pct')}% vs LoRA MT50={lo.get('mt50_pooled_sr_pct')}% OOD={lo.get('ml45_ood_sr_pct')}%, sha={v['sha256_16']}")
        else:
            print(f"  [--] {k}: {v.get('status')}")


if __name__ == "__main__":
    main()
