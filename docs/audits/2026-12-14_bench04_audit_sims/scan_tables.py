#!/usr/bin/env python3
"""Cell-by-cell LaTeX table scanner for Tables 3, 4, and 5 against raw JSONs.

Usage:
    python scan_tables.py [path/to/bench04_wm_evaluator_audit]
"""
import json
import re
import sys
from pathlib import Path

BASE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (Path(__file__).resolve().parent.parent / "audit_bench04")
P1 = json.loads((BASE / "results/position_gateP1_unified_audit.json").read_text(encoding="utf-8"))
P2 = json.loads((BASE / "results/position_gateP2_confounder_free_ppi.json").read_text(encoding="utf-8"))
tex = (BASE / "manuscript_icml2027_position/main.tex").read_text(encoding="utf-8")

print("--- Checking Table 4 (37 rows) ---")
tab4_lines = [ln.strip() for ln in tex.splitlines() if re.match(r"^\s*\d+\s*&", ln)]
assert len(tab4_lines) == 37
for i, (ln, pan) in enumerate(zip(tab4_lines, P1["panels"])):
    parts = [c.strip().rstrip("\\").strip() for c in ln.split("&")]
    eb = pan["oracle_null_louis_eb"]
    obs = pan["observed"]
    pid = pan["panel_id"]
    checks = [
        ("nr", int(parts[2]), pan["n_real_trials"], pan["n_real_trials"], 0),
        ("tau", float(parts[3].replace("$", "").replace("+", "")), round(obs["tau"], 3), obs["tau"], 1e-6),
        ("r", float(parts[4].replace("$", "").replace("+", "")), round(obs["pearson_r"], 3), obs["pearson_r"], 1e-6),
        ("top1", float(parts[5].replace("$", "")), round(obs["top1_regret_pp"], 1), obs["top1_regret_pp"], 1e-6),
        ("ci_lo", float(parts[6].replace("$", "").strip("[]").split(",")[0].replace("+", "")), round(eb["tau_oracle_ci95"][0], 3), eb["tau_oracle_ci95"][0], 1e-6),
        ("ci_hi", float(parts[6].replace("$", "").strip("[]").split(",")[1].replace("+", "")), round(eb["tau_oracle_ci95"][1], 3), eb["tau_oracle_ci95"][1], 1e-6),
        ("p_eb", float(parts[7]), round(eb["p_deatt_one_sided"], 4), eb["p_deatt_one_sided"], 1e-6),
    ]
    for cname, got, rnd, raw, tol in checks:
        if abs(got - rnd) > tol:
            print(f"  [DIFF Tab4 Row {i+1} ({pid}) {cname}]: tex={got} vs json_raw={raw} (round={rnd})")
    veb = "FAIL" if eb["verdict"] == "GENUINE_PROXY_FAILURE" else "ENV"
    vpl = "FAIL" if pan["oracle_null_plugin"]["verdict"] == "GENUINE_PROXY_FAILURE" else "ENV"
    if parts[8] != veb or parts[9] != vpl:
        print(f"  [DIFF Tab4 Row {i+1} verdict]: tex=({parts[8]},{parts[9]}) vs json=({veb},{vpl})")

print("--- Checking Table 5 (15 rows) ---")
t5_block = tex.split(r"\label{tab:stress_full}")[1].split(r"\end{table*}")[0]
tab5_lines = [ln.strip() for ln in t5_block.splitlines() if "&" in ln and ("Square &" in ln or "Can &" in ln or "Lift &" in ln)]
pmap = {"ExactPhys": "exact_phys_matched", "NaiveSim": "naive_forgiving_sim", "ObsPert": "micropert_obs_only", "ActPert": "micropert_act", "Obs+Act": "micropert_obs_act"}
for ln in tab5_lines:
    parts = [c.strip().rstrip("\\").strip() for c in ln.split("&")]
    tk, pk = parts[0].lower(), pmap[parts[1]]
    td = P2["tasks"][tk]
    mf, mt = td["metrics_full24"][pk], td["metrics_top12"][pk]
    d10, d20, d40 = [float(x.strip()) for x in parts[9].split("/")]
    j100 = td["ppi_phase_boundary"][pk]["J1.00_OracleJudge"]["aggregate_nondegenerate"]["n=20"]
    j078 = td["ppi_phase_boundary"][pk]["J0.78_WorldGymGPT4o"]["aggregate_nondegenerate"]["n=20"]
    j050 = td["ppi_phase_boundary"][pk]["J0.50_NoisyVLM"]["aggregate_nondegenerate"]["n=20"]
    nums11 = [float(x) for x in re.findall(r"\d*\.\d+", parts[11])]
    nums12 = [float(x) for x in re.findall(r"\d*\.\d+", parts[12])]
    checks = [
        ("tau24", float(parts[2].replace("$", "").replace("+", "")), round(mf["tau"], 3), mf["tau"]),
        ("r24", float(parts[3].replace("$", "").replace("+", "")), round(mf["r"], 3), mf["r"]),
        ("mmrv", float(parts[4]), round(mf["mmrv_pp"], 2), mf["mmrv_pp"]),
        ("top1", float(parts[5].replace("$", "")), round(mf["top1_regret_pp"], 2), mf["top1_regret_pp"]),
        ("tau12", float(parts[6].replace("$", "").replace("+", "")), round(mt["tau"], 3), mt["tau"]),
        ("r12", float(parts[7].replace("$", "").replace("+", "")), round(mt["r"], 3), mt["r"]),
        ("d10", d10, mf["true_subsample_power_n10_louis_eb"]["detection_power_pct"], mf["true_subsample_power_n10_louis_eb"]["detection_power_pct"]),
        ("d20", d20, mf["true_subsample_power_n20_louis_eb"]["detection_power_pct"], mf["true_subsample_power_n20_louis_eb"]["detection_power_pct"]),
        ("d40", d40, mf["true_subsample_power_n40_louis_eb"]["detection_power_pct"], mf["true_subsample_power_n40_louis_eb"]["detection_power_pct"]),
        ("rho1", float(parts[10]), round(j100["mean_trial_rho"], 3), j100["mean_trial_rho"]),
        ("j1_ppi1", nums11[0], round(j100["median_emp_mse_ess_ppi1"], 2), j100["median_emp_mse_ess_ppi1"]),
        ("j1_ppipp", nums11[1], round(j100["median_emp_mse_ess_ppipp"], 2), j100["median_emp_mse_ess_ppipp"]),
        ("j78_ppi1", nums12[0], round(j078["median_emp_mse_ess_ppi1"], 2), j078["median_emp_mse_ess_ppi1"]),
        ("j78_ppipp", nums12[1], round(j078["median_emp_mse_ess_ppipp"], 2), j078["median_emp_mse_ess_ppipp"]),
        ("j50_ppi1", nums12[2], round(j050["median_emp_mse_ess_ppi1"], 2), j050["median_emp_mse_ess_ppi1"]),
        ("j50_ppipp", nums12[3], round(j050["median_emp_mse_ess_ppipp"], 2), j050["median_emp_mse_ess_ppipp"]),
    ]
    for cname, got, rnd, raw in checks:
        if abs(got - rnd) > 1e-6:
            print(f"  [DIFF Tab5 {tk}|{pk} {cname}]: tex={got} vs json_raw={raw} (round={rnd})")

print("--- Checking Table 3 (8 rows) ---")
t3_block = tex.split(r"\label{tab:stress_compact}")[1].split(r"\end{table}")[0]
tab3_lines = [ln.strip() for ln in t3_block.splitlines() if "&" in ln and ("Square &" in ln or "Can &" in ln or "Lift &" in ln)]
for ln in tab3_lines:
    parts = [c.strip().rstrip("\\").strip() for c in ln.split("&")]
    tk, pk = parts[0].lower(), pmap[parts[1]]
    td = P2["tasks"][tk]
    mf = td["metrics_full24"][pk]
    j100 = td["ppi_phase_boundary"][pk]["J1.00_OracleJudge"]["aggregate_nondegenerate"]["n=20"]
    t_v, r_v = [float(x) for x in re.findall(r"\d*\.\d+", parts[2])]
    p1_v, pp_v = [float(x) for x in re.findall(r"\d*\.\d+", parts[6])]
    m_v = float(re.findall(r"\d+\.\d+", parts[4])[0])
    exp_m = mf["true_subsample_power_n10_louis_eb"]["masking_rate_pct"] if "Fail" in parts[4] else mf["true_subsample_power_n10_louis_eb"]["detection_power_pct"]
    checks = [
        ("tau", t_v, round(mf["tau"], 2), mf["tau"]),
        ("r", r_v, round(mf["r"], 2), mf["r"]),
        ("top1", float(parts[3].replace("$", "")), round(mf["top1_regret_pp"], 1), mf["top1_regret_pp"]),
        ("mask_or_det", m_v, exp_m, exp_m),
        ("rho1", float(parts[5].replace("$", "")), round(j100["mean_trial_rho"], 3), j100["mean_trial_rho"]),
        ("ppi1", p1_v, round(j100["median_emp_mse_ess_ppi1"], 2), j100["median_emp_mse_ess_ppi1"]),
        ("ppipp", pp_v, round(j100["median_emp_mse_ess_ppipp"], 2), j100["median_emp_mse_ess_ppipp"]),
    ]
    for cname, got, rnd, raw in checks:
        if abs(got - rnd) > 1e-6:
            print(f"  [DIFF Tab3 {tk}|{pk} {cname}]: tex={got} vs json_raw={raw} (round={rnd})")
print("Done scanning Tables 3, 4, 5.")
