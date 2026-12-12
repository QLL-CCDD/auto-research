#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau, pearsonr

p = Path(r"C:\Users\33539\Desktop\auto\auto-research\experiments\bench01_rank_inversion_dafc\results\stage3_3d_kappa_phase.json")
raw = p.read_bytes()
txt = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
d = json.loads(txt[txt.find("{"):])
p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")


def mmrv(real_v, sim_v):
    n = len(real_v)
    return float(np.mean([
        max([abs(real_v[i] - real_v[j]) for j in range(n) if i != j and
             ((sim_v[i] > sim_v[j] and real_v[i] < real_v[j]) or (sim_v[i] < sim_v[j] and real_v[i] > real_v[j]))] or [0.0])
        for i in range(n)
    ]))


print(f"wall_s: {d['wall_s']}")
for t, td in d["tasks"].items():
    print(f"\n=== TASK: {t.upper()} (N={td['n_policies']}, mean_s_c={td['mean_subsidy_sc']:+.2f}) ===")
    for k, m in td["metrics"].items():
        print(f"  {k:20s}: r={m['r']:+.3f}, tau={m['tau']:+.3f} (p={m['tau_p']:.4f}), MMRV={m['mmrv']:5.2f}")
    print("  boot_dmmrv_a075:", td["boot_dmmrv_a075"])

    srs = td["srs"]
    pnames = list(srs["real_physics_gt"].keys())
    r_gt = np.array([srs["real_physics_gt"][x] for x in pnames])
    r_fg = np.array([srs["sim_forgiving"][x] for x in pnames])
    r_vo = np.array([srs["sim_vis_only"][x] for x in pnames])
    r_pr = np.array([srs["dafc_phys_probe"][x] for x in pnames])
    r_a075 = r_fg - 0.75 * (r_fg - r_pr)
    r_a050 = r_fg - 0.50 * (r_fg - r_pr)

    # Competitive Top-10 by sim_forgiving
    top10 = np.argsort(-r_fg)[:10]
    print("  --- Competitive Top-10 (by sim_forgiving) ---")
    for label, arr in [("sim_forgiving_0p", r_fg), ("sim_vis_only_0p", r_vo), ("dafc_0p_a050", r_a050), ("dafc_0p_a075", r_a075), ("dafc_probe_0p", r_pr)]:
        kt, kp = kendalltau(arr[top10], r_gt[top10])
        pr, _ = pearsonr(arr[top10], r_gt[top10])
        mv = mmrv(r_gt[top10], arr[top10])
        print(f"    Top10 {label:18s}: r={pr:+.3f}, tau={kt:+.3f} (p={kp:.4f}), MMRV={mv:5.2f}")

    # Print per-policy table sorted by real_physics_gt
    order = np.argsort(-r_gt)
    print(f"  {'Policy':16s} | {'SimForg':7s} | {'VisOnly':7s} | {'Probe16':7s} | {'DAFC.75':7s} | {'RealGT':7s} | {'s_c':6s}")
    for idx in order:
        pn = pnames[idx]
        sc = r_fg[idx] - r_pr[idx]
        print(f"  {pn:16s} | {r_fg[idx]:7.2f} | {r_vo[idx]:7.2f} | {r_pr[idx]:7.2f} | {r_a075[idx]:7.2f} | {r_gt[idx]:7.2f} | {sc:+6.2f}")
