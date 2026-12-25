#!/usr/bin/env python3
"""AR106-05 Stage-0a Part 0 Asymptotic EFCE Headroom Check (15,000 iters).

Tests whether External-CFR (RM & RM+) and Local-Swap-RM (Veto-1a) stall at a
strictly positive asymptotic EFCE gap floor or continue decaying at O(1/sqrt(T)) -> 0
on Sheriff-2r, Sheriff-2r-highpen, Battleship-2x2-gs, 3P First-Sealed Auction,
and 2P Goofspiel-4-gs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np

from efg_exact_core import ExactGameTree
from stage0a_part0_microscope import (
    TabularExternalCFRPlayer,
    TabularICFRPlayer,
    TabularLocalSwapRMPlayer,
)


def run_asymp(name: str, os_name: str, iters: int, ckpts: List[int]) -> Dict[str, object]:
    tr = ExactGameTree.from_pyspiel_game(os_name)
    tr.name = name
    unif = [tr.uniform_behavioral(p) for p in range(tr.num_players)]
    u_ev = tr.evaluate_correlation_device([1.0], [unif])
    unif_efce = float(u_ev["efce_gap"])
    print(f"\n=== ASYMP {name} (seqs={tr.num_seqs_by_player}, Unif EFCE={unif_efce:.4f}) ===", flush=True)

    out: Dict[str, object] = {
        "openspiel_name": os_name,
        "unif_efce": unif_efce,
        "seqs": list(tr.num_seqs_by_player),
        "algos": {},
    }
    algos = [
        ("External_CFR_RM", lambda p: TabularExternalCFRPlayer(tr, p, rm_plus=False)),
        ("External_CFR_Plus", lambda p: TabularExternalCFRPlayer(tr, p, rm_plus=True)),
        ("Local_Swap_RM", lambda p: TabularLocalSwapRMPlayer(tr, p)),
        ("ICFR_Standard_RMplus", lambda p: TabularICFRPlayer(tr, p, mode="standard_rmplus", use_path_local=False)),
        ("ICFR_Thm2_SelfNorm_RM", lambda p: TabularICFRPlayer(tr, p, mode="thm2_selfnorm_rm", eps0=0.1, use_path_local=False)),
    ]
    n_p = tr.num_players
    ckpt_set = set(ckpts)

    for aname, ctor in algos:
        if aname.startswith("ICFR") and max(tr.num_seqs_by_player) > 250 and iters > 3000:
            continue
        t0 = time.time()
        pls = [ctor(p) for p in range(n_p)]
        U_hist = [np.zeros((iters, tr.num_seqs_by_player[p]), dtype=np.float64) for p in range(n_p)]
        X_hist = [np.zeros((iters, tr.num_seqs_by_player[p]), dtype=np.float64) for p in range(n_p)]
        V_hist = np.zeros((iters, n_p), dtype=np.float64)
        traj = []
        for it in range(1, iters + 1):
            prof = [pl.current_strategy() for pl in pls]
            u_seqs, opp_r, on_v = tr.compute_sequence_utility_and_reaches(prof)
            idx = it - 1
            for p in range(n_p):
                U_hist[p][idx] = u_seqs[p]
                X_hist[p][idx] = tr.behavioral_to_sequence(p, prof[p])
                V_hist[idx, p] = on_v[p]
                pls[p].observe_utility(u_seqs[p], opp_r[p])
            if it in ckpt_set:
                ev = tr.evaluate_from_cached_sequences(
                    np.full(it, 1.0 / it, dtype=np.float64),
                    [U_hist[p][:it] for p in range(n_p)],
                    [X_hist[p][:it] for p in range(n_p)],
                    V_hist[:it].mean(axis=0),
                )
                traj.append({
                    "iter": it,
                    "efce": float(ev["efce_gap"]),
                    "efce_1trig": float(ev["efce_single_trigger_gap"]),
                    "efcce": float(ev["efcce_gap"]),
                    "nfcce": float(ev["nfcce_gap"]),
                    "sw": float(ev["social_welfare"]),
                })
        dt = time.time() - t0
        parts = [f"T={r['iter']}:EFCE={r['efce']:.4f}(NF={r['nfcce']:.4f},SW={r['sw']:.3f})" for r in traj]
        print(f"  {aname:22s} ({dt:5.1f}s): " + " | ".join(parts), flush=True)
        out["algos"][aname] = {"wall_s": round(dt, 2), "traj": traj}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    results = {}
    specs = [
        ("sheriff_2r_b2_15k", "sheriff(num_rounds=2,max_bribe=2)", 15000, [1000, 3000, 8000, 15000]),
        ("sheriff_2r_b2_highpen_15k", "sheriff(num_rounds=2,max_bribe=2,max_items=4,item_value=5.0,item_penalty=1.0,sheriff_penalty=3.0)", 15000, [1000, 3000, 8000, 15000]),
        ("battleship_2x2_s2_gs_5k", "battleship(board_width=2,board_height=2,num_shots=2,ship_sizes=[1],ship_values=[2.0],loss_multiplier=2.0)", 5000, [1000, 3000, 5000]),
        ("first_sealed_auction_3p", "first_sealed_auction(players=3,max_value=4)", 3000, [500, 1500, 3000]),
        ("goofspiel_2p_c4_gs", "goofspiel(players=2,num_cards=4,imp_info=True,points_order=descending,returns_type=total_points)", 2000, [500, 1000, 2000]),
    ]
    for name, os_name, iters, ckpts in specs:
        try:
            results[name] = run_asymp(name, os_name, iters, ckpts)
        except Exception as e:
            print(f"  SKIP {name}: {e}", flush=True)
            results[name] = {"error": str(e)}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\nSaved asymptotic results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
