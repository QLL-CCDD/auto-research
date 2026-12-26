"""Aggregate all Stage-0b raw JSONs into results/stage0b_summary.json (pure stdlib, G35-compliant)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, List


def nll_at_wall(run: Dict[str, Any], target_w: float, wall_key: str = "wall_s") -> float:
    best_v = float("inf")
    best_t = float("inf")
    for pt in run["curve"]:
        w = pt.get(wall_key, pt.get("wall_s", 0.0))
        if w <= target_w + 1e-9:
            if pt["valid_nll"] < best_v:
                best_v = pt["valid_nll"]
                best_t = pt["test_nll"]
    return best_t


def summarize_runs(runs: Dict[str, List[Dict[str, Any]]], ref_arm: str = "Uniform_Sphere_AdamW") -> Dict[str, Any]:
    ref_w = statistics.mean(r["total_train_wall_s"] for r in runs[ref_arm])
    out: Dict[str, Any] = {"ref_adamw_wall_s": round(ref_w, 4), "arms": {}}
    for arm, rlist in runs.items():
        tes = [r["test_nll_at_best_valid"] for r in rlist]
        ws = [r["total_train_wall_s"] for r in rlist]
        at_ref = [nll_at_wall(r, ref_w) for r in rlist]
        entry: Dict[str, Any] = {
            "n_seeds": len(rlist),
            "test_nll_mean": round(statistics.mean(tes), 6),
            "test_nll_std": round(statistics.pstdev(tes) if len(tes) > 1 else 0.0, 6),
            "test_nll_at_ref_wall_mean": round(statistics.mean(at_ref), 6),
            "wall_s_mean": round(statistics.mean(ws), 4),
            "nans": sum(1 for r in rlist if r.get("nan_detected")),
            "lm_rejects_total": sum(int(r.get("lm_rejects", 0)) for r in rlist),
        }
        if arm == "PyJuice_Monotone_EM":
            entry["pure_train_wall_s_mean"] = round(statistics.mean(r["pure_train_wall_s"] for r in rlist), 4)
            entry["jit_compile_s"] = round(float(rlist[0]["jit_compile_s"]), 4)
            entry["total_wall_s_incl_jit_mean"] = round(statistics.mean(r["total_wall_s_incl_jit"] for r in rlist), 4)
        if rlist[0].get("cond_init"):
            entry["median_kappa_A_init"] = rlist[0]["cond_init"].get("median_kappa_A")
            entry["median_kappa_B_init"] = rlist[0]["cond_init"].get("median_kappa_B")
            entry["median_kappa_A_end"] = rlist[0].get("cond_end", {}).get("median_kappa_A")
            entry["median_kappa_B_end"] = rlist[0].get("cond_end", {}).get("median_kappa_B")
        out["arms"][arm] = entry
    return out


def main() -> None:
    root = Path(__file__).resolve().parent
    res_dir = root / "results"

    s1a = json.loads((res_dir / "step1a_k256_10k.json").read_text())["result"]
    s1b = json.loads((res_dir / "step1b_k64_adamw_sweep.json").read_text())["result"]

    hclt_all: Dict[str, Any] = {}
    for fn in [
        "stage0b_hclt_core2_nltcs_plants.json",
        "stage0b_hclt_ext3_baudio_jester_bnetflix.json",
        "stage0b_hclt_accidents.json",
        "stage0b_hclt_dna.json",
    ]:
        data = json.loads((res_dir / fn).read_text())
        for ds, info in data["datasets"].items():
            s = summarize_runs(info["runs"])
            s["D"] = info["D"]
            s["tree_height"] = info["tree_height"]
            s["n_train"] = info["n_train"]
            hclt_all[ds] = s

    sos_m4_raw = json.loads((res_dir / "stage0b_sos_m4.json").read_text())
    sos_m16_raw = json.loads((res_dir / "stage0b_sos_m16.json").read_text())
    sos_m4 = {ds: summarize_runs(info["runs"]) for ds, info in sos_m4_raw["datasets"].items()}
    sos_m16 = {ds: summarize_runs(info["runs"]) for ds, info in sos_m16_raw["datasets"].items()}

    tc_raw = json.loads((res_dir / "stage0b_tucker_and_continuous.json").read_text())
    tucker = {ds: summarize_runs(info["runs"]) for ds, info in tc_raw["tucker_capped_k16"].items()}
    continuous = {ds: summarize_runs(info["runs"]) for ds, info in tc_raw["continuous_l2_rbf_hclt"].items()}

    summary = {
        "step1a_k256_10k": {
            "steps_completed": s1a["steps_completed"],
            "nan_or_inf_events": s1a["nan_or_inf_events"],
            "lm_rejects": s1a["lm_rejects"],
            "lm_skips": s1a["lm_skips"],
            "fp32_vs_fp64_logZ_err": round(float(s1a["fp32_vs_fp64_logZ_err"]), 6),
            "full_valid_nll": round(float(s1a["full_valid_nll"]), 6),
            "full_test_nll": round(float(s1a["full_test_nll"]), 6),
            "full_test_bpd": round(float(s1a["full_test_bpd"]), 6),
            "total_wall_s": round(float(s1a["total_wall_s"]), 2),
            "ms_per_step": round(float(s1a["ms_per_step"]), 2),
        },
        "step1b_k64_mnist": {
            k: {
                "test_nll": round(float(v["test_nll_at_best_valid"]), 6),
                "test_bpd": round(float(v["test_bpd_at_best_valid"]), 6),
                "wall_s": round(float(v["total_train_wall_s"]), 2),
                "nan_detected": bool(v["nan_detected"]),
            }
            for k, v in s1b.items()
        },
        "true_hclt_7uci_m1": hclt_all,
        "sos_hclt_m4": sos_m4,
        "sos_hclt_m16": sos_m16,
        "tucker_capped_k16": tucker,
        "continuous_l2_rbf_hclt": continuous,
    }
    out_path = res_dir / "stage0b_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
