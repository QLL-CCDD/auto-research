"""Gate-by-gate analysis script for AR105-06 Stage-0a (Audit #40 patched)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/qll/ar-exp/AR105-06/results/stage0a_audit40_results.json")
    d = json.loads(path.read_text(encoding="utf-8"))

    print("P0-2 Math Audit:", json.dumps(d.get("p02_math_audit", {})))
    print("RAP-Norm L=512 latency (ms/series):", d.get("rap_norm_ms_per_series_L512"))
    print("Dataset sizes:", json.dumps(d.get("dataset_sizes", {})))

    arms_ge = [
        "native_global", "r2_in", "asinh_revin", "ema_revin", "tail_softclip",
        "multi_ctx_median", "trend_season_norm", "last_cycle_anchor", "boxcox_revin",
        "fixed_trunc_48", "fixed_trunc_96", "stl_tsfm", "cpd_trunc",
        "rap_norm", "rap_level_only", "rap_no_season", "rap_no_var_prop",
    ]
    arms_ctrl = arms_ge + ["oracle_trunc", "oracle_rap"]

    for mname, m in d["models"].items():
        print(f"\n==================== {mname} (elapsed={m.get('elapsed_s')}s) ====================")
        print("-- (b) Context-Length Inversion (L64 / L96 -> L512 -> L1024) --")
        for dname, scs in m["context_inversion"].items():
            for sc, sw in scs.items():
                m64 = sw["L64"]["mase"]
                m96 = sw["L96"]["mase"]
                m512 = sw["L512"]["mase"]
                extra = ""
                if "L1024" in sw:
                    m1024 = sw["L1024"]["mase"]
                    extra = f"  L1024={m1024:.3f}({(m1024/m64 - 1)*100:+.1f}% vs64)"
                print(
                    f"  {dname:10s} {sc:16s}: L64={m64:.3f} L96={m96:.3f} "
                    f"L512={m512:.3f}({(m512/m64 - 1)*100:+.1f}% vs64, {(m512/m96 - 1)*100:+.1f}% vs96){extra}"
                )

        print("-- (a)/(e)/(f)/(g) Untouched GIFT-Eval (MASE / mCRPS / cov80 / fire) --")
        for sl in ["gifteval_clean_stationary", "gifteval_natural_shift", "gifteval_strong_trend"]:
            row = m["gifteval_untouched"][sl]
            g_mase = row["native_global"]["mase"]
            g_crps = row["native_global"]["mcrps"]
            print(f"  [{sl}] (n={row['native_global']['n_windows']})")
            for arm in arms_ge:
                r = row[arm]
                print(
                    f"    {arm:18s}: MASE={r['mase']:.4f} ({(r['mase']/g_mase - 1)*100:+6.2f}%)  "
                    f"mCRPS={r['mcrps']:.4f} ({(r['mcrps']/g_crps - 1)*100:+6.2f}%)  "
                    f"c80={r['cov80']:.3f}  fire={r['fire_rate']:.2f}"
                )

        print("-- Controlled Clean (uci_bike / ett2_15T / ett2_H) --")
        for dname in ["uci_bike", "ett2_15T", "ett2_H"]:
            row = m["controlled_shifts"][dname]["clean"]
            g = row["native_global"]["mase"]
            print(
                f"  {dname:10s} clean: Glob={g:.4f}  RAP={row['rap_norm']['mase']:.4f}({(row['rap_norm']['mase']/g-1)*100:+.2f}%,fire={row['rap_norm']['fire_rate']:.2f})  "
                f"RAP_LvlOnly={row['rap_level_only']['mase']:.4f}({(row['rap_level_only']['mase']/g-1)*100:+.2f}%,fire={row['rap_level_only']['fire_rate']:.2f})  "
                f"CPD-T={row['cpd_trunc']['mase']:.4f}  TailSC={row['tail_softclip']['mase']:.4f}"
            )

        all_shift_rows = []
        short_m_rows = []
        for dname, scs in m["controlled_shifts"].items():
            for sc, row in scs.items():
                if sc == "clean":
                    continue
                all_shift_rows.append((f"{dname}/{sc}", row))
                if any(tok in sc for tok in ("075P", "050P", "150P")):
                    short_m_rows.append((f"{dname}/{sc}", row))

        print(f"-- (c) Macro-Avg ALL {len(all_shift_rows)} Controlled Shifts --")
        g_all = float(np.mean([r["native_global"]["mase"] for _, r in all_shift_rows]))
        for arm in arms_ctrl:
            mase_avg = float(np.mean([r[arm]["mase"] for _, r in all_shift_rows]))
            crps_avg = float(np.mean([r[arm]["mcrps"] for _, r in all_shift_rows]))
            c80_avg = float(np.mean([r[arm]["cov80"] for _, r in all_shift_rows]))
            print(
                f"    {arm:18s}: MASE={mase_avg:.4f} ({(mase_avg/g_all - 1)*100:+6.2f}%)  "
                f"mCRPS={crps_avg:.4f}  c80={c80_avg:.3f}"
            )

        print(f"-- (d) Macro-Avg SEASONAL m<2P ({len(short_m_rows)} Shifts) --")
        cpd_avg = float(np.mean([r["cpd_trunc"]["mase"] for _, r in short_m_rows]))
        for arm in ["native_global", "tail_softclip", "multi_ctx_median", "cpd_trunc", "oracle_trunc", "rap_norm", "rap_level_only", "rap_no_season", "rap_no_var_prop", "oracle_rap"]:
            mase_avg = float(np.mean([r[arm]["mase"] for _, r in short_m_rows]))
            crps_avg = float(np.mean([r[arm]["mcrps"] for _, r in short_m_rows]))
            c80_avg = float(np.mean([r[arm]["cov80"] for _, r in short_m_rows]))
            print(
                f"    {arm:18s}: MASE={mase_avg:.4f} ({(mase_avg/cpd_avg - 1)*100:+6.2f}% vs CPD-T)  "
                f"mCRPS={crps_avg:.4f}  c80={c80_avg:.3f}"
            )


if __name__ == "__main__":
    main()
