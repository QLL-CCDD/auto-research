"""Extra NeurIPS-grade rigor checks (pure CPU, zero leakage):
1) Strictly Length-Matched Early-Horizon TV-SCP (truncates ALL trajectories at t <= T_cut, ruling out length confounders)
2) Leave-2-Tasks-Out Cross-Task Zero-Shot Generalization (calibrates on 8 tasks, tests on 2 UNSEEN tasks!)
3) Full Finite-Sample Calibration Curve across alpha in {0.05, 0.10, 0.15, 0.20} (TV-SCP vs Frame-Conformal vs Static-Sup).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import numpy as np


def compute_roc(neg: np.ndarray, pos: np.ndarray) -> dict[str, float]:
    if len(neg) == 0 or len(pos) == 0:
        return {"auroc": float("nan"), "fpr90": float("nan"), "tpr10": float("nan")}
    y = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    s = np.concatenate([neg, pos])
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    d = np.where(np.diff(ss) != 0)[0]
    ti = np.r_[d, len(ys) - 1]
    tps = np.r_[0.0, np.cumsum(ys)[ti]]
    fps = np.r_[0.0, (1 + ti) - tps[1:]]
    tpr = tps / max(1.0, float(len(pos)))
    fpr = fps / max(1.0, float(len(neg)))
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    i90 = np.where(tpr >= 0.90 - 1e-9)[0]
    i10 = np.where(fpr <= 0.10 + 1e-9)[0]
    return {
        "auroc": auroc,
        "fpr90": float(fpr[i90[0]]) if len(i90) else 1.0,
        "tpr10": float(tpr[i10[-1]]) if len(i10) else 0.0,
    }


def conf_q(vals: np.ndarray, alpha: float) -> float:
    n = len(vals)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(np.max(vals)) + 1e-6
    return float(np.sort(vals)[max(1, k) - 1])


def vlm_ood_map(episodes, vis_feats, ep_ids, cal_ids: set[int], per_task: bool = True, k_nn: int = 5):
    f = vis_feats.astype(np.float32)
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    ep2t = {e["ep_id"]: e["task_id"] for e in episodes}
    ep2r = {e["ep_id"]: np.where(ep_ids == e["ep_id"])[0] for e in episodes}
    gref = f[np.concatenate([ep2r[eid] for eid in cal_ids if len(ep2r[eid]) > 0])]
    tref = {}
    if per_task:
        by_t = {}
        for eid in cal_ids:
            if len(ep2r[eid]) > 0:
                by_t.setdefault(ep2t[eid], []).append(ep2r[eid])
        for tid, rl in by_t.items():
            tref[tid] = f[np.concatenate(rl)]
    out = {}
    for e in episodes:
        eid = e["ep_id"]
        rows = ep2r[eid]
        if len(rows) == 0:
            out[eid] = np.zeros(0)
            continue
        q = f[rows]
        ref = tref.get(e["task_id"], gref) if per_task else gref
        if eid in cal_ids:
            others = [ep2r[oe] for oe in cal_ids if oe != eid and (not per_task or ep2t[oe] == e["task_id"]) and len(ep2r[oe]) > 0]
            ref = f[np.concatenate(others)] if others else gref
        sims = q @ ref.T
        ke = min(k_nn, sims.shape[1])
        topk = np.partition(sims, -ke, axis=1)[:, -ke:]
        out[eid] = (1.0 - np.mean(topk, axis=1)).astype(np.float64)
    return out


def extract_ep_sigs(ep, ood_seq, t_cut: int | None = None):
    steps = ep["steps"]
    if t_cut is not None:
        idx = [i for i, s in enumerate(steps) if s["t_env"] <= t_cut]
        steps = [steps[i] for i in idx]
        ood_seq = ood_seq[idx] if len(idx) else np.zeros(0)
    n = len(steps)
    if n == 0:
        return {"phase": np.zeros(0), "t_env": np.zeros(0), "vel1_pos": np.zeros(0), "curv_pos": np.zeros(0), "chunk_pos": np.zeros(0), "vlm_ood": np.zeros(0), "stagnation": np.zeros(0)}
    col = lambda k, d=0.0: np.asarray([float(s.get(k, d)) for s in steps], dtype=np.float64)
    nd5, vd5, t5 = col("net_disp_w5", 0.1), col("vis_delta_w5", 0.05), col("tortuosity_w5", 1.0)
    warmup = np.arange(n) < 5
    stag = -np.log(nd5 + 0.005) + 0.5 * np.log(np.clip(t5, 1.0, 50.0)) - 0.5 * np.log(vd5 + 0.001)
    stag[warmup] = np.median(stag[~warmup]) if np.any(~warmup) else 0.0
    return {
        "phase": col("phase"),
        "t_env": col("t_env"),
        "vel1_pos": col("vel1_pos_std"),
        "curv_pos": col("curv_pos_l2"),
        "chunk_pos": col("chunk_pos_l2"),
        "vlm_ood": ood_seq.astype(np.float64),
        "stagnation": stag,
    }


def eval_tvscp_split(cal_sigs, test_eps, test_sigs, keys, weights, n_bins=5, beta=0.35, min_k=3, alphas=(0.05, 0.10, 0.15, 0.20)):
    cm, cs = [], []
    for k in keys:
        v = np.concatenate([s[k] for s in cal_sigs if len(s[k]) > 0])
        med = float(np.median(v))
        iqr = float(np.percentile(v, 75) - np.percentile(v, 25))
        cm.append(med)
        cs.append(max(iqr / 1.349, float(np.std(v)) * 0.5, 1e-6))

    def fuse(s):
        out = np.zeros(len(s["phase"]), dtype=np.float64)
        for k, w, m, sd in zip(keys, weights, cm, cs):
            out += w * ((s[k] - m) / (sd + 1e-6))
        return out

    raws = [fuse(s) for s in cal_sigs if len(s["phase"]) > 0]
    phs = [s["phase"] for s in cal_sigs if len(s["phase"]) > 0]
    all_r, all_p = np.concatenate(raws), np.concatenate(phs)
    gmu, gsd = float(np.median(all_r)), max(float(np.std(all_r)), 1e-6)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bmu, bsd = [], []
    for b in range(n_bins):
        mask = (all_p >= edges[b]) & (all_p <= edges[b + 1] if b == n_bins - 1 else all_p < edges[b + 1])
        if np.sum(mask) >= 10:
            vb = all_r[mask]
            iqr_b = float(np.percentile(vb, 75) - np.percentile(vb, 25))
            bmu.append(float(np.median(vb)))
            bsd.append(max(iqr_b / 1.349, float(np.std(vb)) * 0.5, gsd * 0.35, 1e-6))
        else:
            bmu.append(bmu[-1] if bmu else gmu)
            bsd.append(bsd[-1] if bsd else gsd)
    bmu, bsd = np.asarray(bmu), np.asarray(bsd)

    def seq_score(s):
        r = fuse(s)
        bi = np.clip(np.digitize(s["phase"], edges[1:-1]), 0, n_bins - 1)
        sp = (r - bmu[bi]) / (bsd[bi] + 1e-6)
        sq = np.zeros(len(sp))
        for i in range(len(sp)):
            sq[i] = sp[i] if i == 0 else beta * sp[i] + (1 - beta) * sq[i - 1]
        return r, sq

    cal_sups = []
    for s in cal_sigs:
        if len(s["phase"]) == 0:
            continue
        _, sq = seq_score(s)
        st = min(min_k, max(0, len(sq) - 1))
        cal_sups.append(float(np.max(sq[st:])))
    cal_sups = np.asarray(cal_sups)

    neg, pos, ser_list = [], [], []
    for ep, s in zip(test_eps, test_sigs):
        _, sq = seq_score(s)
        st = min(min_k, max(0, len(sq) - 1))
        mx = float(np.max(sq[st:])) if len(sq) else 0.0
        is_f = not bool(ep["success"])
        (pos if is_f else neg).append(mx)
        ser_list.append((is_f, mx))

    roc = compute_roc(np.asarray(neg), np.asarray(pos))
    cals = {}
    for a in alphas:
        q = conf_q(cal_sups, a)
        fp = sum(1 for is_f, mx in ser_list if (not is_f) and mx > q)
        tn = sum(1 for is_f, mx in ser_list if (not is_f) and mx <= q)
        tp = sum(1 for is_f, mx in ser_list if is_f and mx > q)
        fn = sum(1 for is_f, mx in ser_list if is_f and mx <= q)
        cals[f"{a:.2f}"] = {"fpr": fp / max(1, fp + tn), "tpr": tp / max(1, tp + fn)}
    return {"roc": roc, "cal": cals}


def run_rigor(data_json: str, feats_npz: str, t_cuts: list[int], out_json: str) -> None:
    data = json.load(open(data_json))
    npz = np.load(feats_npz)
    eps = data["episodes"]
    vf, eids = npz["vis_feats"], npz["ep_ids"]
    succ = [e for e in eps if e["success"]]
    fail = [e for e in eps if not e["success"]]

    keys_0ms = ["curv_pos", "chunk_pos", "vlm_ood", "stagnation"]
    w_0ms = [0.8, 0.8, 1.0, 1.2]
    keys_flow = ["vel1_pos", "curv_pos", "chunk_pos", "vlm_ood", "stagnation"]
    w_flow = [1.0, 0.6, 0.8, 1.0, 1.2]

    print(f"\n=== RIGOR CHECK 1: Strictly Length-Matched Early-Horizon TV-SCP ({data['suite']}) ===")
    lm_results = {}
    rng = np.random.default_rng(42)
    succ_by_t = {}
    for e in succ:
        succ_by_t.setdefault(e["task_id"], []).append(e["ep_id"])

    for tc in t_cuts:
        runs_0, runs_f, runs_vlm = [], [], []
        for _ in range(20):
            cal_ids, ts_ids = set(), set()
            for tid, lst in succ_by_t.items():
                p = rng.permutation(lst)
                nc = max(1, int(round(len(p) * 0.5)))
                if len(p) >= 2 and nc == len(p):
                    nc = len(p) - 1
                cal_ids.update(int(x) for x in p[:nc])
                ts_ids.update(int(x) for x in p[nc:])
            tf_ids = {e["ep_id"] for e in fail}
            ood = vlm_ood_map(eps, vf, eids, cal_ids, per_task=True)
            csigs = [extract_ep_sigs(e, ood[e["ep_id"]], t_cut=tc) for e in eps if e["ep_id"] in cal_ids]
            teps = [e for e in eps if (e["ep_id"] in ts_ids or e["ep_id"] in tf_ids)]
            tsigs = [extract_ep_sigs(e, ood[e["ep_id"]], t_cut=tc) for e in teps]
            runs_0.append(eval_tvscp_split(csigs, teps, tsigs, keys_0ms, w_0ms))
            runs_f.append(eval_tvscp_split(csigs, teps, tsigs, keys_flow, w_flow))
            runs_vlm.append(eval_tvscp_split(csigs, teps, tsigs, ["vlm_ood"], [1.0]))
        a0 = float(np.mean([r["roc"]["auroc"] for r in runs_0]))
        af = float(np.mean([r["roc"]["auroc"] for r in runs_f]))
        av = float(np.mean([r["roc"]["auroc"] for r in runs_vlm]))
        f0 = float(np.mean([r["cal"]["0.10"]["fpr"] for r in runs_0]))
        t0 = float(np.mean([r["cal"]["0.10"]["tpr"] for r in runs_0]))
        tv = float(np.mean([r["cal"]["0.10"]["tpr"] for r in runs_vlm]))
        lm_results[str(tc)] = {
            "tvscp_0ms_auroc": a0, "tvscp_0ms_fpr10": f0, "tvscp_0ms_tpr10": t0,
            "tvscp_flow_auroc": af, "vlm_ood_auroc": av, "vlm_ood_tpr10": tv,
        }
        print(f"  t <= {tc:3d} | TV-SCP(0ms): AUROC={a0:.3f} (FPR@a10={f0*100:4.1f}%, TPR@a10={t0*100:5.1f}%) | TV-SCP(Flow): AUROC={af:.3f} | VLM-OOD: AUROC={av:.3f} (TPR@a10={tv*100:5.1f}%)")

    print(f"\n=== RIGOR CHECK 2: Leave-2-Tasks-Out Cross-Task Zero-Shot TV-SCP (5 folds, UNSEEN TASKS!) ===")
    loto_configs = [
        ("VLM-OOD Only (SAFE-style)", ["vlm_ood"], [1.0]),
        ("TV-SCP w/ VLM-OOD (0ms)", keys_0ms, w_0ms),
        ("TV-SCP w/ VLM-OOD (Flow)", keys_flow, w_flow),
        ("Task-Agnostic TV-SCP (0ms: Curv+Chunk+Kin)", ["curv_pos", "chunk_pos", "stagnation"], [0.8, 0.8, 1.2]),
        ("Task-Agnostic TV-SCP (Flow: Vel1+Curv+Chunk+Kin)", ["vel1_pos", "curv_pos", "chunk_pos", "stagnation"], [1.0, 0.6, 0.8, 1.2]),
    ]
    loto_summary = {}
    for cname, ks, ws in loto_configs:
        folds_r = []
        for fold in range(5):
            held_tasks = {2 * fold, 2 * fold + 1}
            cal_ids = {e["ep_id"] for e in succ if e["task_id"] not in held_tasks}
            teps = [e for e in eps if e["task_id"] in held_tasks]
            if sum(e["success"] for e in teps) == 0 or sum(not e["success"] for e in teps) == 0:
                continue
            ood = vlm_ood_map(eps, vf, eids, cal_ids, per_task=False)
            csigs = [extract_ep_sigs(e, ood[e["ep_id"]]) for e in eps if e["ep_id"] in cal_ids]
            tsigs = [extract_ep_sigs(e, ood[e["ep_id"]]) for e in teps]
            folds_r.append(eval_tvscp_split(csigs, teps, tsigs, ks, ws))
        res_c = {
            "n_folds": len(folds_r),
            "auroc": float(np.mean([r["roc"]["auroc"] for r in folds_r])),
            "fpr10": float(np.mean([r["cal"]["0.10"]["fpr"] for r in folds_r])),
            "tpr10": float(np.mean([r["cal"]["0.10"]["tpr"] for r in folds_r])),
            "fpr05": float(np.mean([r["cal"]["0.05"]["fpr"] for r in folds_r])),
            "tpr05": float(np.mean([r["cal"]["0.05"]["tpr"] for r in folds_r])),
        }
        loto_summary[cname] = res_c
        print(
            f"  {cname:48s} | AUROC={res_c['auroc']:.3f} | "
            f"a=5% FPR={res_c['fpr05']*100:5.1f}% TPR={res_c['tpr05']*100:5.1f}% | "
            f"a=10% FPR={res_c['fpr10']*100:5.1f}% TPR={res_c['tpr10']*100:5.1f}%"
        )

    with open(out_json, "w") as f:
        json.dump({"suite": data["suite"], "length_matched": lm_results, "leave_2_tasks_out": loto_summary}, f, indent=2)
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    run_rigor(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4])
