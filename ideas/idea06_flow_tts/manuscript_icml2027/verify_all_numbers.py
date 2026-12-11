#!/usr/bin/env python3
"""Forensic single-source-of-truth verifier for VLA-06 ICML 2027 manuscript."""
import json, pathlib
from math import comb
import numpy as np

RES = pathlib.Path(r"C:\Users\33539\Desktop\auto\auto-research\ideas\idea06_flow_tts\results")
OUT = pathlib.Path(r"C:\Users\33539\Desktop\auto\auto-research\ideas\idea06_flow_tts\manuscript_icml2027\verified_stats.json")
SUITES = ["libero_10", "libero_spatial", "libero_goal", "libero_object"]

def load(fn):
    return json.loads((RES / fn).read_text(encoding="utf-8"))

def mcnemar_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))

def holm_adjust(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.zeros(m)
    running_max = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, pvals[i] * (m - rank))
        running_max = max(running_max, val)
        adj[i] = running_max
    return adj.tolist()

# 1. Check exact episode overlap between Table 1 (seed=7 discovery) and Table 3 (8-method Block A)
k_pi = load("l40s_kstep_discovery_pi05.json")["runs"]
k_sm = load("l40s_kstep_discovery_smolvla.json")["runs"]
b_pi = load("l40s_pi05_blockA_4suites.json")["runs"]
b_sm = load("l40s_smolvla_blockA_40ep_4suites.json")["runs"]

overlap_counts = {}
for name, kr, br, kmap in [
    ("pi05", k_pi, b_pi, [("K1_rand", "euler_1step"), ("K10_rand", "vanilla")]),
    ("smolvla", k_sm, b_sm, [("K1_rand", "euler_1step"), ("K10_rand", "vanilla")]),
]:
    for kc, bc in kmap:
        same = 0
        tot = 0
        for su in SUITES:
            ke = {(e["task_id"], e["ep_idx"]): e["success"] for e in kr[f"{su}__{kc}"]["episodes"]}
            be = {(e["task_id"], e["ep_idx"]): e["success"] for e in br[f"{su}__{bc}"]["episodes"]}
            for k in ke:
                if k in be:
                    tot += 1
                    if ke[k] == be[k]:
                        same += 1
        overlap_counts[f"{name}_{kc}_vs_{bc}"] = {"shared_keys": tot, "identical_outcomes": same}

# Count exact unique LIBERO rollouts:
# Table 1 (kstep): 2 backbones * 4 suites * 9 configs * 30 eps = 2160
# Table 3 (8-method): 8 methods * (120 pi05 + 160 smolvla) = 2240; minus 2 shared configs (euler_1step, vanilla) * (120 + 120) = 480 shared seed=7 baseline episodes -> 1760 strictly non-overlapping rollouts
# Table 5 (3-seed s42/123): 4 configs * 2 seeds * 240 = 1920 + P70 K2_zero 1 config * 2 seeds * 240 = 480 -> 2400 new s42/123 rollouts
# Grand total strictly non-overlapping rollouts = 2160 + 1760 + 2400 = 6320! (And 6800 gross executions incl. 480 shared seed=7 baseline replays)
unique_rollouts = 2160 + (2240 - 480) + 1920 + 480

# 2. Full 5-method x 720-pair 3-seed verification + task-level Cluster-Bootstrap (80 clusters = 2 backbones x 40 tasks)
s3_pi = load("l40s_3seed_zero_vs_ten_pi05.json")["runs"]
s3_sm = load("l40s_3seed_zero_vs_ten_smolvla.json")["runs"]
k2_pi = load("l40s_3seed_k2zero_pi05.json")["runs"]
k2_sm = load("l40s_3seed_k2zero_smolvla.json")["runs"]

CFGS = ["K2_zero", "K1_mean8", "K1_rand", "K1_zero", "K10_rand"]
ep_data = {c: [] for c in CFGS}  # list of (bb, suite, tid, seed, ep_idx, succ)
for bb, disc, s3, k2 in [("pi05", k_pi, s3_pi, k2_pi), ("smolvla", k_sm, s3_sm, k2_sm)]:
    for seed in [7, 42, 123]:
        for su in SUITES:
            for c in CFGS:
                if seed == 7:
                    r = disc[f"{su}__{c}"]
                elif c == "K2_zero":
                    r = k2[f"s{seed}__{su}__K2_zero"]
                else:
                    r = s3[f"s{seed}__{su}__{c}"]
                for e in r["episodes"]:
                    ep_data[c].append((bb, su, e["task_id"], seed, e["ep_idx"], int(e["success"])))

# Cluster bootstrap over 80 (bb, suite, task_id) clusters (each has 9 episodes = 3 seeds x 3 trials)
rng = np.random.default_rng(2027)
clusters = sorted({(x[0], x[1], x[2]) for x in ep_data["K10_rand"]})
c_map = {c: {cl: [] for cl in clusters} for c in CFGS}
for c in CFGS:
    for bb, su, tid, seed, ep_idx, succ in ep_data[c]:
        c_map[c][(bb, su, tid)].append(succ)

B = 10000
boot_idx = rng.integers(0, len(clusters), size=(B, len(clusters)))
base_mat = np.array([sum(c_map["K10_rand"][cl]) for cl in clusters], dtype=np.float64)
cl_n = np.array([len(c_map["K10_rand"][cl]) for cl in clusters], dtype=np.float64)

stats_3seed = {}
raw_pvals = []
non_base = ["K2_zero", "K1_mean8", "K1_rand", "K1_zero"]
for c in CFGS:
    vec = [x[5] for x in ep_data[c]]
    bvec = [x[5] for x in ep_data["K10_rand"]]
    w = sum(1 for a, b in zip(vec, bvec) if a == 1 and b == 0)
    l = sum(1 for a, b in zip(vec, bvec) if a == 0 and b == 1)
    p = mcnemar_p(w, l)
    mat = np.array([sum(c_map[c][cl]) for cl in clusters], dtype=np.float64)
    diff_cl = mat - base_mat
    boot_delta = 100.0 * diff_cl[boot_idx].sum(axis=1) / cl_n[boot_idx].sum(axis=1)
    ci_lo, ci_hi = np.percentile(boot_delta, [2.5, 97.5])
    # Per-seed pooled SR (3 seeds, each n=240)
    seed_srs = [100.0 * sum(x[5] for x in ep_data[c] if x[3] == s) / 240.0 for s in [7, 42, 123]]
    bb_stats = {}
    for bb in ["pi05", "smolvla"]:
        bv = [x[5] for x in ep_data[c] if x[0] == bb]
        bbv = [x[5] for x in ep_data["K10_rand"] if x[0] == bb]
        bw = sum(1 for a, b in zip(bv, bbv) if a == 1 and b == 0)
        bl = sum(1 for a, b in zip(bv, bbv) if a == 0 and b == 1)
        bsr = [100.0 * sum(x[5] for x in ep_data[c] if x[0] == bb and x[3] == s) / 120.0 for s in [7, 42, 123]]
        bb_stats[bb] = {
            "succ": sum(bv), "n": len(bv), "sr_pct": round(100.0 * sum(bv) / len(bv), 2),
            "std_pop": round(float(np.std(bsr, ddof=0)), 2), "std_samp": round(float(np.std(bsr, ddof=1)), 2),
            "w": bw, "l": bl, "p": mcnemar_p(bw, bl),
            "suites": {su: round(100.0 * sum(x[5] for x in ep_data[c] if x[0] == bb and x[1] == su) / 90.0, 1) for su in SUITES},
        }
    stats_3seed[c] = {
        "succ": sum(vec), "n": len(vec), "sr_pct": round(100.0 * sum(vec) / len(vec), 2),
        "delta_pp": round(100.0 * (sum(vec) - sum(bvec)) / len(vec), 2),
        "std_pop": round(float(np.std(seed_srs, ddof=0)), 2), "std_samp": round(float(np.std(seed_srs, ddof=1)), 2),
        "w": w, "l": l, "p_mcnemar": p,
        "cluster_boot_95ci": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "by_backbone": bb_stats,
    }
    if c in non_base:
        raw_pvals.append(p)

holm_p = holm_adjust(raw_pvals)
for c, hp in zip(non_base, holm_p):
    stats_3seed[c]["p_holm_4cmp"] = hp

# Shell OOD paired tests on SmolVLA (n=360) and pooled (n=720): K2_zero / K1_mean8 / K1_rand vs K1_zero
shell_tests = {}
for c in ["K2_zero", "K1_mean8", "K1_rand"]:
    for scope in ["smolvla", "pi05", "pooled"]:
        v1 = [x[5] for x in ep_data[c] if scope == "pooled" or x[0] == scope]
        v0 = [x[5] for x in ep_data["K1_zero"] if scope == "pooled" or x[0] == scope]
        w = sum(1 for a, b in zip(v1, v0) if a == 1 and b == 0)
        l = sum(1 for a, b in zip(v1, v0) if a == 0 and b == 1)
        shell_tests[f"{c}_vs_K1_zero__{scope}"] = {
            "delta_pp": round(100.0 * (sum(v1) - sum(v0)) / len(v1), 2),
            "w": w, "l": l, "p": mcnemar_p(w, l),
        }

# 3. euler_1step vs mean_bon exact paired test (280 pairs)
v_e1, v_mb = [], []
for br in [b_pi, b_sm]:
    for su in SUITES:
        v_e1.extend([int(e["success"]) for e in br[f"{su}__euler_1step"]["episodes"]])
        v_mb.extend([int(e["success"]) for e in br[f"{su}__mean_bon"]["episodes"]])
w_em = sum(1 for a, b in zip(v_e1, v_mb) if a == 1 and b == 0)
l_em = sum(1 for a, b in zip(v_e1, v_mb) if a == 0 and b == 1)

# 4. Whitebox bias_to_mc10_l2 and isolated speedups
wb_pi = load("l40s_whitebox_tweedie_pi05.json")
wb_sm = load("l40s_whitebox_tweedie_smolvla.json")
wb_bias = {
    bb: {k: round(v.get("bias_to_mc10_l2", -1.0), 4) for k, v in wb["theorem1_k_curve"].items()}
    for bb, wb in [("pi05", wb_pi), ("smolvla", wb_sm)]
}
iso_speed = {}
for bb, wb in [("pi05", wb_pi), ("smolvla", wb_sm)]:
    k10_ms = wb["isolated_latency"]["K10_rand"]["mean_ms"]
    iso_speed[bb] = {
        k: {
            "mean_ms": round(v["mean_ms"], 1),
            "median_ms": round(v["median_ms"], 1),
            "hz": round(v["action_hz_replan10"], 1),
            "speedup_vs_k10": round(k10_ms / v["mean_ms"], 2),
        }
        for k, v in wb["isolated_latency"].items()
    }

out = {
    "unique_rollouts": unique_rollouts,
    "gross_rollouts": 2160 + 2240 + 1920 + 480,
    "shared_seed7_replays": 480,
    "overlap_check": overlap_counts,
    "stats_3seed_720": stats_3seed,
    "shell_ood_tests": shell_tests,
    "euler1step_vs_meanbon_280": {"w": w_em, "l": l_em, "p": mcnemar_p(w_em, l_em)},
    "whitebox_bias_to_mc10": wb_bias,
    "isolated_speed": iso_speed,
}
OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("UNIQUE ROLLOUTS:", unique_rollouts, "(gross:", out["gross_rollouts"], ", shared:", out["shared_seed7_replays"], ")")
print("OVERLAP:", overlap_counts)
print("EULER1 vs MEAN_BON:", out["euler1step_vs_meanbon_280"])
print("WHITEBOX BIAS TO MC10:", wb_bias)
print("3-SEED SUMMARY:")
for c in CFGS:
    s = stats_3seed[c]
    print(f"  {c:9s} | {s['sr_pct']:5.2f}% ({s['succ']}/720) | d={s['delta_pp']:+5.2f}pp CI={s['cluster_boot_95ci']} | p={s['p_mcnemar']:.4g} holm={s.get('p_holm_4cmp',1):.4g} | pi05={s['by_backbone']['pi05']['sr_pct']}% (p={s['by_backbone']['pi05']['p']:.3f}) | smol={s['by_backbone']['smolvla']['sr_pct']}% (p={s['by_backbone']['smolvla']['p']:.4g})")
print("SHELL OOD K2_zero vs K1_zero:", {k: v for k, v in shell_tests.items() if "K2_zero" in k or "smolvla" in k})
