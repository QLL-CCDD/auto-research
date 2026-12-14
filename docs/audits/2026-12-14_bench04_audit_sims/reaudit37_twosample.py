#!/usr/bin/env python3
"""Re-audit all 37 Gate P1 public panels under two-sample finite-N_u Louis-EB Oracle Null
(and excluding the 6 mis-targeted WorldEval Appendix FID panels per P0-2).

Reproduced verbatim from Auditor A's viability & sensitivity analysis (2026-12-14).

Usage:
    python reaudit37_twosample.py [path/to/bench04_wm_evaluator_audit]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from scipy import stats

D = str(Path(sys.argv[1]).resolve()) if len(sys.argv) > 1 else "experiments/bench04_wm_evaluator_audit"
sys.path.insert(0, D)
import run_position_gateP1_unified_audit as P1

d = json.load(open(D + "/data_public/public_proxy_panels.json", encoding="utf-8"))
J = json.load(open(D + "/results/position_gateP1_unified_audit.json", encoding="utf-8"))

# Rebuild panel vectors in exact Gate P1 main() order
panels = []
for t in d["simplerenv_2405_05941"]["tasks"]:
    for m in ("va", "vm"):
        panels.append((f"SE|{t['name'][:14]}|{m}|Full6", t[m], t["real"], t["n_real"], None))
        panels.append((f"SE|{t['name'][:14]}|{m}|Top4", t[m][:4], t["real"][:4], t["n_real"], None))

wg = d["worldgym_2506_00613"]["tasks"]
panels.append(("WG|Pooled51", [v for t in wg for v in t["wm"]], [v for t in wg for v in t["real"]], 10, 10))
panels.append(("WG|Close34", [v for t in wg for v in t["wm"][:2]], [v for t in wg for v in t["real"][:2]], 10, 10))

we = d["worldeval_2505_19017"]
for ti, tn in enumerate(we["task_names"]):
    panels.append((f"WE-FID|{tn}|All9", None, None, 40, "skip"))
    panels.append((f"WE-FID|{tn}|NZ4", None, None, 40, "skip"))

cw = d["ctrlworld_2510_10125"]["rows"]
panels.append(("CW|Pooled21", [r["sr_wm"] for r in cw], [r["sr_real"] for r in cw], 20, 20))

wa = d["worldarena2_2605_17912"]["models"]
ms = list(wa)
rt_pln = [0.5 * (wa[m][2] + wa[m][3]) for m in ms]
rt_eng = [0.5 * (wa[m][0] + wa[m][1]) for m in ms]
lib_eng = [wa[m][4] for m in ms]
lib_pln = [wa[m][5] for m in ms]
re_ = [0.5 * (wa[m][6] + wa[m][7]) for m in ms]
rp = [0.5 * (wa[m][8] + wa[m][9]) for m in ms]
for nm, px, rl, n in [
    ("WA|RT-Eng", rt_eng, re_, 20),
    ("WA|LIB-Eng", lib_eng, re_, 20),
    ("WA|RT-Pln", rt_pln, rp, 20),
    ("WA|LIB-Pln", lib_pln, rp, 20),
    ("WA|RT-Pour", rt_pln, [wa[m][8] for m in ms], 10),
    ("WA|RT-Wipe", rt_pln, [wa[m][9] for m in ms], 10),
    ("WA|LIB-Pour", lib_pln, [wa[m][8] for m in ms], 10),
    ("WA|LIB-Wipe", lib_pln, [wa[m][9] for m in ms], 10),
]:
    # WorldArena 2.0 proxy = RoboTwin / LIBERO sim SR; N_u unstated in paper -> test N_u=100 and N_u=n
    panels.append((nm, px, rl, n, "sim"))

rng = np.random.default_rng(0)


def q025_two(ptil: np.ndarray, n: int, Nu: int | None, B: int = 4000) -> float:
    k = len(ptil)
    real = np.column_stack([rng.binomial(n, p, B) / n for p in ptil])
    if Nu is None:
        return float(np.nanpercentile(P1.kendall_tau_b_vec(ptil, real), 2.5))
    prox = np.column_stack([rng.binomial(Nu, p, B) / Nu for p in ptil])
    iu, ju = np.triu_indices(k, 1)
    sa = np.sign(prox[:, iu] - prox[:, ju])
    sb = np.sign(real[:, iu] - real[:, ju])
    den = np.sqrt((sa != 0).sum(1) * (sb != 0).sum(1))
    ok = den > 0
    return float(np.nanpercentile((sa * sb).sum(1)[ok] / den[ok], 2.5))


orig = [p["oracle_null_louis_eb"]["verdict"] for p in J["panels"]]
cnt = {"orig_37": 0, "orig_excl_we31": 0, "twosamp_wa100_31": 0, "twosamp_wan_31": 0}
for i, (nm, px, rl, n, nu) in enumerate(panels):
    o = orig[i] == "GENUINE_PROXY_FAILURE"
    cnt["orig_37"] += int(o)
    if nu == "skip":
        print(f"{i+1:2d} {nm:28s} orig={'FAIL' if o else 'ENV '} -> EXCLUDED (FID cheap metric, P0-2)")
        continue
    cnt["orig_excl_we31"] += int(o)
    px_arr = np.array(px, float)
    rl_arr = np.array(rl, float)
    tau = float(stats.kendalltau(px_arr, rl_arr).statistic)
    pl, _, _ = P1.empirical_bayes_shrink(rl_arr, np.full(len(rl_arr), n))
    if nu == "sim":
        q_a = q025_two(pl, n, 100)
        q_b = q025_two(pl, n, n)
        fa = tau < q_a
        fb = tau < q_b
        cnt["twosamp_wa100_31"] += int(fa)
        cnt["twosamp_wan_31"] += int(fb)
        print(
            f"{i+1:2d} {nm:28s} tau={tau:+.3f} orig={'FAIL' if o else 'ENV '} -> "
            f"Nu=100:{'FAIL' if fa else 'ENV '}(q={q_a:+.3f}) Nu=n:{'FAIL' if fb else 'ENV '}(q={q_b:+.3f})"
        )
    else:
        q = q025_two(pl, n, nu)
        f = tau < q
        cnt["twosamp_wa100_31"] += int(f)
        cnt["twosamp_wan_31"] += int(f)
        print(
            f"{i+1:2d} {nm:28s} tau={tau:+.3f} orig={'FAIL' if o else 'ENV '} -> "
            f"Nu={str(nu):4s}:{'FAIL' if f else 'ENV '}(q={q:+.3f})"
        )
print("Summary counts:", cnt)
