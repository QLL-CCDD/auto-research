"""Read-only checks on the frozen public panel and simulation summaries."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2] / "experiments/bench04_wm_evaluator_audit"
LOG = HERE.parent / "2026-12-15_bench04_reaudit/results.txt"
p1 = LAB / "results/position_gateP1_unified_audit.json"
p2 = LAB / "results/position_gateP2_confounder_free_ppi.json"
public = LAB / "data_public/public_proxy_panels.json"
lines = LOG.read_text().splitlines()
for line in lines[1:4]:
    name, digest = line.split()
    assert sha256((p2 if name == p2.name else LAB / name).read_bytes()).hexdigest() == digest
a, b = (json.loads(f.read_bytes()) for f in (p1, p2))
assert sha256(public.read_bytes()).hexdigest() == a["meta"]["data_public_sha256"]
print("P1 result", sha256(p1.read_bytes()).hexdigest(), "public", a["meta"]["data_public_sha256"])
primary = [p for p in a["panels"] if p["is_primary_unit"]]
groups = defaultdict(list)
for p in primary:
    groups[p["independent_real_unit_id"]].append(p["oracle_null_louis_eb"]["p_deatt_one_sided"])
assert [len(a["panels"]), len(primary), len(groups)] == [24, 12, 7]
within = {g: min(1, len(ps) * min(ps)) for g, ps in groups.items()}
holm = 0
stored = {u["independent_real_unit_id"]: u for u in a["independent_real_unit_summary_G39"]["units"]}
for i, (g, adjusted) in enumerate(sorted(within.items(), key=lambda pair: pair[1])):
    holm = min(1, max(holm, (len(groups) - i) * adjusted))
    assert round(holm, 5) == stored[g]["unit_holm_p_Mind"]
    print(g, groups[g], "Bonf", round(adjusted, 5), "Holm", round(holm, 5))
print("primary, any, within, Holm(.05)", sum(p <= .025 for ps in groups.values() for p in ps),
      sum(min(ps) <= .025 for ps in groups.values()), sum(v <= .025 for v in within.values()),
      sum(u["unit_holm_p_Mind"] <= .05 for u in stored.values()))

fail = "GENUINE_PROXY_FAILURE"
main = [m for task in b["tasks"].values() for name, m in task["metrics_full24"].items()
        if name not in ("real_target_twin", "noiseless_target_delay1")]
selected = [m for m in main if m["oracle_null_n_paired_louis_eb"]["verdict"] == fail]
print("P2 selected at 128", len(selected), "/", len(main))
for n in (10, 20):
    key = f"true_subsample_power_n{n}_louis_eb"
    rows = [m[key] for m in selected]
    assert all(r["valid_reps"] == r["n_rep"] == 200 and r["n_proxy_budget"] == 128 for r in rows)
    print(n, "detections", sum(round(2*r["detection_power_pct"]) for r in rows),
          "/ 1600 B0", sum(r["b0_underpowered_reps"] for r in rows))
for steps in (200, 300):
    rows = [list(map(int, s.split()[-5:])) for s in lines if f" {steps} rows," in s]
    assert len(rows) == 6
    print("P2 log", steps, "total, object, p, CI, verdict", list(map(sum, zip(*rows))))
