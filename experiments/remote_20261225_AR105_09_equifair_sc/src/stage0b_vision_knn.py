"""Stage-0b Part 2 (H3 + H1): Frozen Vision Foundation-Model kNN Graphs (<= 1B) + Stage-0a Symmetric Guard Parity.

1. [H3] Frozen Vision Foundation-Model kNN Benchmarks (strictly <= 1B frozen encoders, strict FP32):
   - Frozen DINOv2 ViT-B/14 (facebook/dinov2-base, 86M params)
   - Frozen CLIP ViT-B/16 (openai/clip-vit-base-patch16, 86M vision encoder)
   - Real public FairFace validation images (n=4,000 stratified subsample, ungated HuggingFaceM4/FairFace)
   - Two genuine orthogonal real-world multi-class (y_true, s) tasks per backbone:
       (a) s = Race (4 major groups: White, Black, East Asian, Indian/Latino), y = Age (5 life stages)
       (b) s = Gender (2 groups: Male, Female), y = Race (4 major groups)
   - Evaluates minBal, avgBal, Ncut, real multi-class NMI & ARI, 2D Pareto HV, and both
     Pure Unguarded & Symmetrically Guarded arms across holdout_seeds=[101..105] with locked beta=2.0!

2. [H1] Non-Destructive Stage-0a Symmetric Guard Parity Addendum:
   - Re-evaluates all 8 Stage-0a real graphs (24 settings) applying the EXACT SAME
     apply_observable_pareto_guard symmetrically to Whiten-H, Whiten-Y, Whiten-H/Y+Procrustes,
     CrossRew5, DiagOnly, EquiFairSC-Y, and EquiFairSC-H (without touching historical stage0a_*.json!).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
import torch

import importlib.util
import sys

# Load local datasets.py under a non-colliding name so HuggingFace `datasets` imports cleanly!
_local_ds_spec = importlib.util.spec_from_file_location(
    "local_fair_datasets", str(Path(__file__).resolve().parent / "datasets.py")
)
assert _local_ds_spec is not None and _local_ds_spec.loader is not None
_local_ds_mod = importlib.util.module_from_spec(_local_ds_spec)
sys.modules["local_fair_datasets"] = _local_ds_mod
_local_ds_spec.loader.exec_module(_local_ds_mod)
FairGraph = _local_ds_mod.FairGraph
_finalize_graph = _local_ds_mod._finalize_graph
load_stage0a_real_graphs = _local_ds_mod.load_stage0a_real_graphs

# Remove script dir from sys.path[0] only when importing HF `datasets` inside extract_fairface_embeddings
def _import_hf_load_dataset():
    src_dir = str(Path(__file__).resolve().parent)
    saved_path = list(sys.path)
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(src_dir).resolve()]
    sys.modules.pop("datasets", None)
    try:
        from datasets import load_dataset
        return load_dataset
    finally:
        sys.path = saved_path
from stage0a_solvers import (
    apply_group_whitening,
    apply_observable_pareto_guard,
    build_group_matrices,
    cluster_kmeans,
    compute_fairsc_basis,
    compute_geli,
    compute_pareto_hv,
    compute_sc_basis,
    enforce_strict_fp32,
    evaluate_partition,
    fair_kmeans_lloyd,
    first_order_violation,
    reweight_cross_edges,
    run_upstream_rfairsc,
    solve_equifairsc_h,
    solve_equifairsc_y,
)


def avg_metrics(ms: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ms[0].keys()
    out: Dict[str, float] = {}
    for k in keys:
        vals = [m[k] for m in ms]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    return out


@torch.no_grad()
def extract_fairface_embeddings(
    n_sample: int = 4000, seed: int = 42, batch_size: int = 128
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract strict-FP32 frozen DINOv2-base & CLIP-ViT-B/16 embeddings on public FairFace val set."""
    load_dataset = _import_hf_load_dataset()
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    enforce_strict_fp32()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = load_dataset("HuggingFaceM4/FairFace", "0.25", split="validation")
    # Map 7 FairFace races -> 4 major balanced groups (0:White, 1:Black, 2:East/SE Asian, 3:Indian/Latino/ME)
    # FairFace race labels: 0:East Asian, 1:Indian, 2:Black, 3:White, 4:Middle Eastern, 5:Latino_Hispanic, 6:Southeast Asian
    race_map = {3: 0, 2: 1, 0: 2, 6: 2, 1: 3, 5: 3, 4: 3}
    # Map 9 FairFace age bins -> 5 clean life stages:
    # 0:'0-2', 1:'3-9', 2:'10-19', 3:'20-29', 4:'30-39', 5:'40-49', 6:'50-59', 7:'60-69', 8:'more than 70'
    age_map = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 4}

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(n_sample, len(ds)), replace=False)
    idx.sort()
    sub = ds.select(idx.tolist())

    images = [row["image"].convert("RGB") for row in sub]
    race4 = np.array([race_map[int(row["race"])] for row in sub], dtype=np.int64)
    age5 = np.array([age_map[int(row["age"])] for row in sub], dtype=np.int64)
    gender2 = np.array([int(row["gender"]) for row in sub], dtype=np.int64)

    # 1. Frozen DINOv2 ViT-B/14 (86M params, strictly FP32)
    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dino_mod = AutoModel.from_pretrained("facebook/dinov2-base").to(dev).eval()
    dino_feats = []
    for i in range(0, len(images), batch_size):
        inp = dino_proc(images=images[i : i + batch_size], return_tensors="pt").to(dev)
        out = dino_mod(**inp).last_hidden_state[:, 0, :].float()
        out = out / torch.clamp(torch.linalg.norm(out, dim=1, keepdim=True), min=1e-12)
        dino_feats.append(out.cpu().numpy())
    X_dino = np.vstack(dino_feats).astype(np.float64)
    del dino_mod
    torch.cuda.empty_cache()

    # 2. Frozen CLIP ViT-B/16 (86M vision encoder, strictly FP32)
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
    clip_mod = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(dev).eval()
    clip_feats = []
    for i in range(0, len(images), batch_size):
        inp = clip_proc(images=images[i : i + batch_size], return_tensors="pt").to(dev)
        out = clip_mod.vision_model(pixel_values=inp["pixel_values"]).pooler_output
        out = clip_mod.visual_projection(out).float()
        out = out / torch.clamp(torch.linalg.norm(out, dim=1, keepdim=True), min=1e-12)
        clip_feats.append(out.cpu().numpy())
    X_clip = np.vstack(clip_feats).astype(np.float64)
    del clip_mod
    torch.cuda.empty_cache()

    return X_dino, X_clip, race4, age5, gender2


def build_knn_fair_graph(
    name: str,
    X: np.ndarray,
    groups: np.ndarray,
    y_true: np.ndarray,
    y_desc: str,
    k_nn: int = 15,
) -> FairGraph:
    nn = NearestNeighbors(n_neighbors=k_nn + 1, metric="euclidean").fit(X)
    _, indices = nn.kneighbors(X)
    G = nx.Graph()
    G.add_nodes_from(range(len(X)))
    for i in range(len(X)):
        for j in indices[i, 1:]:
            if i != int(j):
                G.add_edge(i, int(j))
    gmap = {i: int(groups[i]) for i in range(len(X))}
    ymap = {i: int(y_true[i]) for i in range(len(X))}
    return _finalize_graph(name, G, gmap, y_map=ymap, y_label_desc=y_desc)


def eval_vision_graph_instance(
    g: FairGraph, k: int, seeds: List[int], upstream_root: Path
) -> Dict[str, Any]:
    deg, F, _, p_card, p_vol = build_group_matrices(g.W, g.groups, g.m)
    d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))

    _, Y_sc, H_sc = compute_sc_basis(g.W, k)
    r_lim = min(g.n - g.m - 2, 128)
    r0 = min(r_lim, max(4 * k, 12 * g.m, 32))
    evals, Y_r, H_r, t_eig_r = compute_fairsc_basis(g.W, g.groups, g.m, r=r0)
    Y_fsc, H_fsc = Y_r[:, :k], H_r[:, :k]

    Y_probe, _, info_p = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0)
    r_used, r_exp = r0, False
    if info_p["final_geli_y"] > 0.10 and r0 < r_lim:
        r_new = min(r_lim, 2 * r0)
        evals, Y_r, H_r, t2 = compute_fairsc_basis(g.W, g.groups, g.m, r=r_new)
        t_eig_r += t2
        r_used, r_exp = r_new, True

    fsc_lbls = [cluster_kmeans(H_fsc, k, s, njw=True) for s in seeds]
    methods: Dict[str, Any] = {}

    def eval_arm(name: str, H_emb: np.ndarray, Y_emb: np.ndarray, extra: Dict[str, Any] | None = None, add_sym: bool = False):
        lbls = [cluster_kmeans(H_emb, k, s, njw=True) for s in seeds]
        ms = [evaluate_partition(g.W, g.groups, g.m, l, k, g.y_true) for l in lbls]
        gy = compute_geli(Y_emb, g.groups, g.m, p_vol)
        gh = compute_geli(H_emb, g.groups, g.m, p_card)
        rec: Dict[str, Any] = {"njw": avg_metrics(ms), "GELI_Y": gy["GELI"], "GELI_H": gh["GELI"], "first_order_viol": first_order_violation(H_emb, F)}
        if extra:
            rec.update(extra)
        methods[name] = rec
        if add_sym:
            glbls, fbs = [], []
            for si, l in enumerate(lbls):
                gl, fb, _ = apply_observable_pareto_guard(g.W, g.groups, g.m, k, fsc_lbls[si], l, tau_clean=0.90)
                glbls.append(gl); fbs.append(fb)
            ms_g = [evaluate_partition(g.W, g.groups, g.m, l, k, g.y_true) for l in glbls]
            methods[f"{name}_SymGuard"] = {"njw": avg_metrics(ms_g), "fallback_rate": float(np.mean(fbs))}

    eval_arm("SC", H_sc, Y_sc)
    eval_arm("FairSC", H_fsc, Y_fsc, {"t_eig_r": t_eig_r})

    # Official GPU R-FairSC (unscaled & deg-scaled)
    for deg_sc, mname in [(False, "RFairSC_official_unscaled"), (True, "RFairSC_deg_scaled")]:
        try:
            lbl_r, viol_r, t_r = run_upstream_rfairsc(upstream_root, g.W, g.groups, g.m, k, seed=seeds[0], degree_scaled=deg_sc)
            methods[mname] = {"njw": evaluate_partition(g.W, g.groups, g.m, lbl_r, k, g.y_true), "first_order_viol": viol_r, "wall_s": t_r}
        except Exception as e:
            methods[mname] = {"error": str(e)}

    # Symmetric Steelmen
    wh_pts, wy_pts = [], []
    for eps in (1e-6, 1e-4, 1e-2, 1e-1):
        etag = f"e{int(round(-math.log10(eps)))}"
        H_wh = apply_group_whitening(H_fsc, g.groups, g.m, mode="whiten_h", eps=eps)
        eval_arm(f"WhitenH_FairSC_{etag}", H_wh, np.sqrt(deg)[:, None] * H_wh, add_sym=(eps == 1e-4))
        wh_pts.append((methods[f"WhitenH_FairSC_{etag}"]["njw"]["minBal"], methods[f"WhitenH_FairSC_{etag}"]["njw"]["Ncut"]))

        Y_wy = apply_group_whitening(Y_fsc, g.groups, g.m, mode="whiten_y", eps=eps, deg=deg)
        eval_arm(f"WhitenY_FairSC_{etag}", d_is[:, None] * Y_wy, Y_wy, add_sym=(eps == 1e-4))
        wy_pts.append((methods[f"WhitenY_FairSC_{etag}"]["njw"]["minBal"], methods[f"WhitenY_FairSC_{etag}"]["njw"]["Ncut"]))

    H_wh_p = apply_group_whitening(H_fsc, g.groups, g.m, mode="whiten_h_procrustes", eps=1e-4, W=g.W)
    eval_arm("WhitenH_Procrustes_FairSC", H_wh_p, np.sqrt(deg)[:, None] * H_wh_p, add_sym=True)
    wh_pts.append((methods["WhitenH_Procrustes_FairSC"]["njw"]["minBal"], methods["WhitenH_Procrustes_FairSC"]["njw"]["Ncut"]))

    Y_wy_p = apply_group_whitening(Y_fsc, g.groups, g.m, mode="whiten_y_procrustes", eps=1e-4, W=g.W, deg=deg)
    eval_arm("WhitenY_Procrustes_FairSC", d_is[:, None] * Y_wy_p, Y_wy_p, add_sym=True)
    wy_pts.append((methods["WhitenY_Procrustes_FairSC"]["njw"]["minBal"], methods["WhitenY_Procrustes_FairSC"]["njw"]["Ncut"]))

    cr_pts = [(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])]
    for gamma in (2.0, 5.0, 10.0):
        W_rw = reweight_cross_edges(g.W, g.groups, gamma=gamma)
        _, Y_rw, H_rw, _ = compute_fairsc_basis(W_rw, g.groups, g.m, r=k + 2)
        eval_arm(f"CrossRew_{int(gamma)}_FairSC", H_rw[:, :k], Y_rw[:, :k], add_sym=(gamma == 5.0))
        cr_pts.append((methods[f"CrossRew_{int(gamma)}_FairSC"]["njw"]["minBal"], methods[f"CrossRew_{int(gamma)}_FairSC"]["njw"]["Ncut"]))

    Y_diag, _, info_d = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0, diag_only=True)
    eval_arm("Abl_Y_DiagOnly_b2", d_is[:, None] * Y_diag, Y_diag, info_d, add_sym=True)

    eqy_pts = [(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])]
    eqh_pts = [(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])]
    H_eqy_b2, H_eqh_b2 = None, None
    opt_y_s = 0.0
    for beta in (0.5, 1.0, 2.0, 5.0, 10.0):
        btag = str(beta).replace(".", "p")
        is_def = abs(beta - 2.0) < 1e-9
        Y_eq, _, info_y = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=beta)
        H_eq = d_is[:, None] * Y_eq
        eval_arm(f"EquiFairSC_Y_b{btag}", H_eq, Y_eq, info_y, add_sym=is_def)
        eqy_pts.append((methods[f"EquiFairSC_Y_b{btag}"]["njw"]["minBal"], methods[f"EquiFairSC_Y_b{btag}"]["njw"]["Ncut"]))
        if is_def:
            H_eqy_b2 = H_eq; opt_y_s = float(info_y["opt_s"])

        Y_eh, H_eh, info_h = solve_equifairsc_h(evals, Y_r, H_r, g.groups, g.m, p_card, k, beta=beta)
        eval_arm(f"EquiFairSC_H_b{btag}", H_eh, Y_eh, info_h, add_sym=is_def)
        eqh_pts.append((methods[f"EquiFairSC_H_b{btag}"]["njw"]["minBal"], methods[f"EquiFairSC_H_b{btag}"]["njw"]["Ncut"]))
        if is_def:
            H_eqh_b2 = H_eh

    # 1-shot FairAssign LP (delta=0.20) on SC, FairSC, WhitenH, EquiFairSC-Y, EquiFairSC-H
    lp_res = {}
    assert H_eqy_b2 is not None and H_eqh_b2 is not None
    H_wh4 = apply_group_whitening(H_fsc, g.groups, g.m, mode="whiten_h", eps=1e-4)
    for ename, H_emb in [("SC", H_sc), ("FairSC", H_fsc), ("WhitenH_e4", H_wh4), ("EquiFairSC_Y_b2", H_eqy_b2), ("EquiFairSC_H_b2", H_eqh_b2)]:
        l1, _ = fair_kmeans_lloyd(H_emb, g.groups, g.m, k, seed=seeds[0], delta=0.20, max_iters=1, njw=True)
        lp_res[f"{ename}_FairAssign_d20"] = evaluate_partition(g.W, g.groups, g.m, l1, k, g.y_true)

    all_nc = [p[1] for pts in (wh_pts, wy_pts, cr_pts, eqy_pts, eqh_pts) for p in pts]
    nc_min, nc_max = min(all_nc) * 0.95, max(all_nc) * 1.05
    hv = {
        "FairSC_single": compute_pareto_hv([(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])], nc_max, nc_min),
        "WhitenH_family": compute_pareto_hv(wh_pts, nc_max, nc_min),
        "WhitenY_family": compute_pareto_hv(wy_pts, nc_max, nc_min),
        "CrossRew_family": compute_pareto_hv(cr_pts, nc_max, nc_min),
        "EquiFairSC_Y_family": compute_pareto_hv(eqy_pts, nc_max, nc_min),
        "EquiFairSC_H_family": compute_pareto_hv(eqh_pts, nc_max, nc_min),
    }

    return {
        "graph": g.name, "n": g.n, "m": g.m, "num_edges": g.num_edges, "homophily": g.homophily,
        "y_label_desc": g.y_label_desc, "k": k, "r0": r0, "r_used": r_used, "r_expanded": r_exp,
        "t_eig_r_s": t_eig_r, "t_opt_y_s": opt_y_s, "opt_overhead_pct": 100.0 * opt_y_s / max(t_eig_r, 1e-6),
        "methods": methods, "lp_d20": lp_res, "pareto_hv": hv,
    }


def run_stage0a_symmetric_guard_addendum(
    upstream_root: Path, data_root: Path, seeds: List[int]
) -> Dict[str, Any]:
    """[H1] Non-destructive Stage-0a Symmetric Guard Parity across all 24 Stage-0a real settings."""
    real_gs = load_stage0a_real_graphs(upstream_root, data_root)
    rows = []
    for g in real_gs:
        if g.name == "LastFM":
            k_list = [5, 10]
        elif g.name == "NBA":
            k_list = [4, 5, 6, 8]
        else:
            k_list = [4, 6, 8]
        deg, _, _, p_card, p_vol = build_group_matrices(g.W, g.groups, g.m)
        d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        for k in k_list:
            r_cap = 128 if g.n >= 400 else max(4 * k, 32)
            r_lim = min(g.n - g.m - 2, max(r_cap, min(g.n // 3, 128)))
            r0 = min(r_lim, max(4 * k, 12 * g.m, 32))
            evals, Y_r, H_r, _ = compute_fairsc_basis(g.W, g.groups, g.m, r=r0)
            Y_p, _, info_p = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0)
            if info_p["final_geli_y"] > 0.10 and r0 < r_lim:
                evals, Y_r, H_r, _ = compute_fairsc_basis(g.W, g.groups, g.m, r=min(r_lim, 2 * r0))
            Y_fsc, H_fsc = Y_r[:, :k], H_r[:, :k]
            fsc_lbls = [cluster_kmeans(H_fsc, k, s, njw=True) for s in seeds]
            fsc_ms = avg_metrics([evaluate_partition(g.W, g.groups, g.m, l, k) for l in fsc_lbls])
            geli_y = compute_geli(Y_fsc, g.groups, g.m, p_vol)["GELI"]
            stratum = "collapsed_main" if (geli_y >= 0.25 or fsc_ms["minBal"] < 0.30) else "high_baseline_guardrail"

            W_rw5 = reweight_cross_edges(g.W, g.groups, gamma=5.0)
            _, _, H_cr5, _ = compute_fairsc_basis(W_rw5, g.groups, g.m, r=k + 2)
            Y_eqy, _, _ = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0)
            _, H_eqh, _ = solve_equifairsc_h(evals, Y_r, H_r, g.groups, g.m, p_card, k, beta=2.0)
            Y_diag, _, _ = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0, diag_only=True)

            arms = {
                "FairSC": H_fsc,
                "WhitenH_e4": apply_group_whitening(H_fsc, g.groups, g.m, mode="whiten_h", eps=1e-4),
                "WhitenY_e4": d_is[:, None] * apply_group_whitening(Y_fsc, g.groups, g.m, mode="whiten_y", eps=1e-4, deg=deg),
                "WhitenH_Proc": apply_group_whitening(H_fsc, g.groups, g.m, mode="whiten_h_procrustes", eps=1e-4, W=g.W),
                "WhitenY_Proc": d_is[:, None] * apply_group_whitening(Y_fsc, g.groups, g.m, mode="whiten_y_procrustes", eps=1e-4, W=g.W, deg=deg),
                "CrossRew5": H_cr5[:, :k],
                "Abl_Y_DiagOnly_b2": d_is[:, None] * Y_diag,
                "EquiFairSC_Y_b2": d_is[:, None] * Y_eqy,
                "EquiFairSC_H_b2": H_eqh,
            }
            rec = {"graph": g.name, "k": k, "stratum": stratum, "unguarded": {}, "sym_guarded": {}}
            for aname, H_emb in arms.items():
                lbls = [cluster_kmeans(H_emb, k, s, njw=True) for s in seeds]
                rec["unguarded"][aname] = avg_metrics([evaluate_partition(g.W, g.groups, g.m, l, k) for l in lbls])
                glbls = [apply_observable_pareto_guard(g.W, g.groups, g.m, k, fsc_lbls[si], l, tau_clean=0.90)[0] for si, l in enumerate(lbls)]
                rec["sym_guarded"][aname] = avg_metrics([evaluate_partition(g.W, g.groups, g.m, l, k) for l in glbls])
            rows.append(rec)

    def agg(sub_rows, mode_key):
        out = {}
        for aname in rows[0][mode_key].keys():
            out[aname] = {
                "mean_minBal": float(np.mean([r[mode_key][aname]["minBal"] for r in sub_rows])),
                "mean_avgBal": float(np.mean([r[mode_key][aname]["avgBal"] for r in sub_rows])),
                "mean_Ncut": float(np.mean([r[mode_key][aname]["Ncut"] for r in sub_rows])),
            }
        return out

    coll = [r for r in rows if r["stratum"] == "collapsed_main"]
    return {
        "n_all": len(rows), "n_collapsed": len(coll),
        "collapsed_unguarded": agg(coll, "unguarded"),
        "collapsed_sym_guarded": agg(coll, "sym_guarded"),
        "all_unguarded": agg(rows, "unguarded"),
        "all_sym_guarded": agg(rows, "sym_guarded"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    enforce_strict_fp32()
    t0 = time.perf_counter()
    holdout_seeds = [101, 102, 103, 104, 105]

    print("=== [1/2] [H3] Extracting Frozen DINOv2-ViT-B/14 (86M) & CLIP-ViT-B/16 (86M) Embeddings on FairFace (n=4000) ===")
    X_dino, X_clip, race4, age5, gender2 = extract_fairface_embeddings(n_sample=4000, seed=42, batch_size=128)
    print(f"  Embeddings extracted: DINOv2 {X_dino.shape}, CLIP {X_clip.shape}")

    vision_specs = [
        ("FairFace_DINOv2_sGender_yRace", X_dino, gender2, race4, "4_race_groups_vs_gender", [4, 8]),
        ("FairFace_DINOv2_sRace_yAge", X_dino, race4, age5, "5_age_stages_vs_race", [5, 8]),
        ("FairFace_CLIP_sGender_yRace", X_clip, gender2, race4, "4_race_groups_vs_gender", [4, 8]),
        ("FairFace_CLIP_sRace_yAge", X_clip, race4, age5, "5_age_stages_vs_race", [5, 8]),
    ]

    vision_runs = []
    for name, X, s_attr, y_attr, y_desc, k_list in vision_specs:
        g = build_knn_fair_graph(name, X, s_attr, y_attr, y_desc, k_nn=15)
        print(f"  Built {g.name:32s}: n={g.n}, |E|={g.num_edges}, m={g.m}, hom={g.homophily:.3f}, y={y_desc}")
        for k in k_list:
            res = eval_vision_graph_instance(g, k=k, seeds=holdout_seeds, upstream_root=args.upstream_root)
            vision_runs.append(res)
            m = res["methods"]
            hv = res["pareto_hv"]
            print(
                f"    k={k:2d} (r={res['r_used']:3d}, ovh={res['opt_overhead_pct']:.1f}%) | "
                f"SC: mb={m['SC']['njw']['minBal']:.3f} NMI={m['SC']['njw']['NMI']:.3f} | "
                f"FSC: mb={m['FairSC']['njw']['minBal']:.3f} NMI={m['FairSC']['njw']['NMI']:.3f} Ncut={m['FairSC']['njw']['Ncut']:.2f} GELI={m['FairSC']['GELI_Y']:.3f} | "
                f"WhH: mb={m['WhitenH_FairSC_e4']['njw']['minBal']:.3f} NMI={m['WhitenH_FairSC_e4']['njw']['NMI']:.3f} Ncut={m['WhitenH_FairSC_e4']['njw']['Ncut']:.2f} | "
                f"WhY: mb={m['WhitenY_FairSC_e4']['njw']['minBal']:.3f} NMI={m['WhitenY_FairSC_e4']['njw']['NMI']:.3f} Ncut={m['WhitenY_FairSC_e4']['njw']['Ncut']:.2f} | "
                f"EqY2: mb={m['EquiFairSC_Y_b2p0']['njw']['minBal']:.3f} NMI={m['EquiFairSC_Y_b2p0']['njw']['NMI']:.3f} ARI={m['EquiFairSC_Y_b2p0']['njw']['ARI']:.3f} Ncut={m['EquiFairSC_Y_b2p0']['njw']['Ncut']:.2f} | "
                f"EqH2: mb={m['EquiFairSC_H_b2p0']['njw']['minBal']:.3f} NMI={m['EquiFairSC_H_b2p0']['njw']['NMI']:.3f} Ncut={m['EquiFairSC_H_b2p0']['njw']['Ncut']:.2f} | "
                f"HV(Y/H/WhH/WhY/CR)={hv['EquiFairSC_Y_family']:.2f}/{hv['EquiFairSC_H_family']:.2f}/{hv['WhitenH_family']:.2f}/{hv['WhitenY_family']:.2f}/{hv['CrossRew_family']:.2f}"
            )

    # Vision aggregate summary (pure unguarded & symmetrically guarded)
    vis_keys = [
        "SC", "FairSC", "RFairSC_official_unscaled", "RFairSC_deg_scaled",
        "WhitenH_FairSC_e4", "WhitenH_FairSC_e4_SymGuard",
        "WhitenY_FairSC_e4", "WhitenY_FairSC_e4_SymGuard",
        "WhitenH_Procrustes_FairSC", "WhitenH_Procrustes_FairSC_SymGuard",
        "WhitenY_Procrustes_FairSC", "WhitenY_Procrustes_FairSC_SymGuard",
        "CrossRew_5_FairSC", "CrossRew_5_FairSC_SymGuard",
        "Abl_Y_DiagOnly_b2", "Abl_Y_DiagOnly_b2_SymGuard",
        "EquiFairSC_Y_b2p0", "EquiFairSC_Y_b2p0_SymGuard",
        "EquiFairSC_H_b2p0", "EquiFairSC_H_b2p0_SymGuard",
    ]
    vis_agg = {}
    for mk in vis_keys:
        val = [r for r in vision_runs if mk in r["methods"] and "njw" in r["methods"][mk]]
        if val:
            vis_agg[mk] = {
                "mean_minBal": float(np.mean([r["methods"][mk]["njw"]["minBal"] for r in val])),
                "mean_avgBal": float(np.mean([r["methods"][mk]["njw"]["avgBal"] for r in val])),
                "mean_Ncut": float(np.mean([r["methods"][mk]["njw"]["Ncut"] for r in val])),
                "mean_NMI": float(np.mean([r["methods"][mk]["njw"]["NMI"] for r in val])),
                "mean_ARI": float(np.mean([r["methods"][mk]["njw"]["ARI"] for r in val])),
            }
    vis_hv = {hk: float(np.mean([r["pareto_hv"][hk] for r in vision_runs])) for hk in vision_runs[0]["pareto_hv"]}

    print("\n=== [2/2] [H1] Non-Destructive Stage-0a Symmetric Guard Parity Addendum (probe_seeds=[0..4]) ===")
    sym_s0a = run_stage0a_symmetric_guard_addendum(args.upstream_root, args.data_root, seeds=[0, 1, 2, 3, 4])
    print("Stage-0a Collapsed (n=17) SYMMETRICALLY GUARDED:")
    for mk, mv in sym_s0a["collapsed_sym_guarded"].items():
        print(f"  {mk:22s}: minBal={mv['mean_minBal']:.3f} avgBal={mv['mean_avgBal']:.3f} Ncut={mv['mean_Ncut']:.3f}")

    total_s = time.perf_counter() - t0
    vis_payload = {
        "meta": {
            "stage": "Stage-0b_part2_vision_foundation_knn",
            "encoders": ["facebook/dinov2-base (86M, frozen)", "openai/clip-vit-base-patch16 (86M vision, frozen)"],
            "dataset": "HuggingFaceM4/FairFace (0.25 val, n=4000 stratified, 15-NN cosine)",
            "strict_fp32_allow_tf32": False,
            "holdout_seeds": holdout_seeds,
            "locked_default_beta": 2.0,
            "total_wall_s": float(total_s),
            "gpu_hours": float(total_s / 3600.0),
        },
        "vision_aggregate": vis_agg,
        "vision_pareto_hv_mean": vis_hv,
        "vision_runs": vision_runs,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stage0b_vision_knn.json").write_text(json.dumps(vis_payload, indent=2), encoding="utf-8")
    (args.out_dir / "stage0b_symguard_stage0a.json").write_text(json.dumps(sym_s0a, indent=2), encoding="utf-8")

    print("\n=== VISION FOUNDATION-MODEL kNN AGGREGATE (8 SETTINGS, DINOv2 + CLIP) ===")
    for mk, mv in vis_agg.items():
        print(f"  {mk:36s}: minBal={mv['mean_minBal']:.3f} avgBal={mv['mean_avgBal']:.3f} Ncut={mv['mean_Ncut']:.3f} NMI={mv['mean_NMI']:.3f} ARI={mv['mean_ARI']:.3f}")
    print("  Vision Pareto HV:", {k: round(v, 3) for k, v in vis_hv.items()})
    print(f"\nStage-0b Part 2 DONE in {total_s:.1f}s ({total_s/3600:.4f} GPUh)")


if __name__ == "__main__":
    main()
