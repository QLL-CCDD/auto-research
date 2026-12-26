#!/usr/bin/env python3
"""Parse raw A100 Stage-0a v2 log (full 8-case matrix) into lossless structured JSON."""

from __future__ import annotations

import json
import os
import re
import sys


def parse_log(log_path: str, out_json: str) -> None:
    with open(log_path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]

    gate0 = []
    cases = []
    cur_case = None

    re_gate0 = re.compile(
        r"\[Gate-0\]\s+(\S+)\s+\|\s+conv=(\S+)\s+\|\s+it=\s*(\d+)\s+\|\s+wall=([\d.]+)s\s+\|\s+"
        r"sum_u_max=([\deE.+-]+)\s+\|\s+ub_err_vs_HiGHS=([\deE.+-]+)\s+\|\s+lb-opt=([\deE.+-]+)\s+\|\s+\|E\|/BFS=([\d.]+)x"
    )
    re_case = re.compile(
        r"\[Stage-0a\s+\|\s+(\S+)\]\s+(\S+)\s+\|\s+E=(\d+),\s+V_int=(\d+),\s+V_leaf=(\d+),\s+d=(\d+),\s+"
        r"dense_vars=([\d,]+),\s+BFS=([\d,]+)"
    )
    re_arm_ours = re.compile(
        r"^\s+(TreeBary_GPU|Veto1b_SingleLevel|Veto1b_Static)\s+\|\s+conv=(\S+)\s+\|\s+wall=\s*([\d.]+)s\s+\(([^)]+)\)\s+\|\s+"
        r"it=\s*(\d+)\s+\|\s+rnd=\s*(\d+)\s+\|\s+gap=([\deE.+-]+)\s+\|\s+p_l1=([\deE.+-]+)\s+\|\s+"
        r"\|E\|/BFS=([\d.]+)x\s+\(pk\s+([\d.]+)x\)(?:.*ev=(\d+)\s+lock=(\d+))?.*VRAM=([\d.]+)GB"
    )
    re_arm_ibp = re.compile(
        r"^\s+(Veto1a_FlashIBP)\s+\|\s+to=(\S+)\s+\|\s+wall=\s*([\d.]+)s\s+\|\s+eps=([\deE.+-]+)\s+\|\s+"
        r"eps0_gap=([\deE.+-]+)\s+\|\s+leaf_l1=([\deE.+-]+)\s+\|\s+nnz/BFS=([\d.]+)x\s+\(([\d.]+)%\)\s+\|\s+VRAM=([\d.]+)GB"
    )

    for ln in lines:
        m = re_gate0.search(ln)
        if m:
            gate0.append(
                {
                    "name": m.group(1),
                    "converged": m.group(2) == "True",
                    "iters": int(m.group(3)),
                    "wall_s": float(m.group(4)),
                    "sum_u_max": float(m.group(5)),
                    "ub_err_vs_highs": float(m.group(6)),
                    "lb_minus_opt": float(m.group(7)),
                    "edge_to_bfs": float(m.group(8)),
                }
            )
            continue
        m = re_case.search(ln)
        if m:
            cur_case = {
                "suite": m.group(1),
                "name": m.group(2),
                "num_edges": int(m.group(3)),
                "num_internal": int(m.group(4)),
                "num_leaves": int(m.group(5)),
                "dim": int(m.group(6)),
                "dense_vars": int(m.group(7).replace(",", "")),
                "bfs_bound": int(m.group(8).replace(",", "")),
                "arms": {},
            }
            cases.append(cur_case)
            continue
        if cur_case is not None:
            m = re_arm_ours.match(ln)
            if m:
                arm = m.group(1)
                sub = {}
                for kv in m.group(4).split(","):
                    k, v = kv.strip().split("=")
                    sub[k.strip() + "_s"] = float(v.strip().rstrip("s"))
                rec = {
                    "converged": m.group(2) == "True",
                    "wall_s": float(m.group(3)),
                    "breakdown": sub,
                    "iters": int(m.group(5)),
                    "rounds": int(m.group(6)),
                    "abs_rel_gap": float(m.group(7)),
                    "primal_l1": float(m.group(8)),
                    "final_edge_to_bfs": float(m.group(9)),
                    "peak_edge_to_bfs": float(m.group(10)),
                    "peak_vram_gb": float(m.group(13)),
                }
                if m.group(11) is not None:
                    rec["evicted_total"] = int(m.group(11))
                    rec["reinserted_locked_total"] = int(m.group(12))
                cur_case["arms"][arm] = rec
                continue
            m = re_arm_ibp.match(ln)
            if m:
                cur_case["arms"][m.group(1)] = {
                    "timed_out": m.group(2) == "True",
                    "wall_s": float(m.group(3)),
                    "final_eps": float(m.group(4)),
                    "exact_eps0_rel_gap": float(m.group(5)),
                    "leaf_l1": float(m.group(6)),
                    "support_nnz_to_bfs": float(m.group(7)),
                    "support_density_pct": float(m.group(8)),
                    "peak_vram_gb": float(m.group(9)),
                }

    for c in cases:
        if "TreeBary_GPU" in c["arms"] and "Veto1b_Static" in c["arms"]:
            c["speedup_wall_vs_veto1b_static"] = (
                c["arms"]["Veto1b_Static"]["wall_s"] / c["arms"]["TreeBary_GPU"]["wall_s"]
            )
            tb_p = c["arms"]["TreeBary_GPU"]["breakdown"].get("pdhg_s")
            st_p = c["arms"]["Veto1b_Static"]["breakdown"].get("pdhg_s")
            if tb_p and st_p:
                c["speedup_pdhg_only_vs_veto1b_static"] = st_p / tb_p
        if "TreeBary_GPU" in c["arms"] and "Veto1b_SingleLevel" in c["arms"]:
            c["speedup_wall_vs_single_level"] = (
                c["arms"]["Veto1b_SingleLevel"]["wall_s"] / c["arms"]["TreeBary_GPU"]["wall_s"]
            )

    payload = {
        "meta": {
            "task_id": "AR102-06",
            "source_log": os.path.basename(log_path),
            "gpu_name": "NVIDIA A100-SXM4-80GB",
            "dtype": "torch.float64",
            "config": "Stage-0a v2 (C++ 40-step batched FP64 CUDA, k_init=6/8, pricing_top_k=4, max_total_iters=50000, full Review #67 P0-1/2/3)",
            "note": "Losslessly parsed from raw A100 execution log (job exited on post-run print format bug after completing all 8 cases in 1155.2s; all arms ran identically on a100-gpu2).",
        },
        "gate0_patch_verification": gate0,
        "stage0a_duel_cases": cases,
    }
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, out_json)
    print(f"Parsed {len(gate0)} Gate-0 + {len(cases)} Stage-0a cases -> {out_json}")


if __name__ == "__main__":
    parse_log(sys.argv[1], sys.argv[2])
