"""
AR107-06 (TropMET) Gate-2 Rework [A2] — OFFLINE CPU FeatureGreedy-LS Re-Run (0.000 GPUh)
========================================================================================
Replaces legacy 'ClusterFuG' proxy (which had cid<256 cap & 1 start x 2 passes) with fair,
budget-matched FeatureGreedy-LS (uncapped clusters, 6 multi-starts across quantiles x 3 LS
passes, matching Pivot+LS and LP-Round+LS). Runs 100% OFFLINE on CPU (zero GPU held!).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import torch

from baselines_tropmet import run_feature_greedy_ls
from data_loaders_tropmet import (
    load_20newsgroups_features,
    load_cifar10_visual_features,
    load_cora_cc_instance,
    load_real_cclp_from_features,
)
from data_loaders_tier2 import (
    load_bsds500_superpixel_cclp,
    load_er_cclp_instance,
)

SEEDS = [101, 202, 303]


def _save(out: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def _load_dual_lbs(res_dir: str) -> dict:
    with open(os.path.join(res_dir, "tier2_block2_organic_3seed.json")) as f:
        b2 = json.load(f)
    with open(os.path.join(res_dir, "tier2_block3_crossdomain_hubs.json")) as f:
        b3 = json.load(f)
    with open(os.path.join(res_dir, "stage0b_results.json")) as f:
        s0b = json.load(f)
    return {"b2": b2, "b3": b3, "s0b": s0b}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    res_dir = os.path.dirname(os.path.abspath(args.out))
    ref = _load_dual_lbs(res_dir)
    t0 = time.perf_counter()
    out = {
        "idea_id": "AR107-06",
        "stage": "gate2_a2_feature_greedy_ls_cpu",
        "protocol": "uncapped_clusters_6starts_3ls_passes_budget_matched_to_pivot_and_lp_round",
        "cclp_20ng_4096": {},
        "cclp_cifar10_4096": {},
        "cclp_20ng_8192": {},
        "crossdomain_dblp_scholar_er": {},
        "crossdomain_amazon_google_er": {},
        "crossdomain_bsds500_superpixel": {},
        "cora_cc_2708": {},
    }
    print("Gate-2 [A2] Offline CPU FeatureGreedy-LS (uncapped, 6 starts x 3 LS passes)", flush=True)

    # 1. Cora-CC 2708
    prob, meta = load_cora_cc_instance(device="cpu")
    lb = ref["s0b"]["suite1_real_cclp"]["cora_cc_2708"]["tropmet_pdhg"]["cert"]["dual_lb"]
    r = run_feature_greedy_ls(prob, meta["X_feat"], dual_lb=lb, seed=42, n_trials=6, max_passes=3)
    out["cora_cc_2708"]["single"] = r
    print(f"  [Cora-2708 ] FG-LS={r['feature_greedy_ls_cost']:.1f} (ratio={r['certified_approx_ratio_via_tropmet_dual']:.4f}) t={r['time_s']:.1f}s", flush=True)
    _save(out, args.out)

    # 2. BSDS500 (3 images)
    for idx_i, s in zip([0, 1, 2], SEEDS):
        prob, meta = load_bsds500_superpixel_cclp(img_idx=idx_i, n_segments=2800, device="cpu")
        lb = ref["b3"]["crossdomain_bsds500_superpixel"][f"img_{idx_i}"]["tropmet_pdhg"]["cert"]["dual_lb"]
        r = run_feature_greedy_ls(prob, meta["X_feat"], dual_lb=lb, seed=s, n_trials=6, max_passes=3)
        out["crossdomain_bsds500_superpixel"][f"img_{idx_i}"] = r
        print(f"  [BSDS img{idx_i}] FG-LS={r['feature_greedy_ls_cost']:.1f} (ratio={r['certified_approx_ratio_via_tropmet_dual']:.4f}) t={r['time_s']:.1f}s", flush=True)
        _save(out, args.out)

    # 3. 20NG-CC 4k (3 seeds)
    for s in SEEDS:
        X, _, _ = load_20newsgroups_features(4096, n_features=256, seed=s)
        prob, meta = load_real_cclp_from_features(f"20NG-CC-4096-s{s}", X, pos_quantile=0.88, knn_boost=2.0, device="cpu")
        lb = ref["b2"]["cclp_20ng_4096"][str(s)]["tropmet_pdhg"]["cert"]["dual_lb"]
        r = run_feature_greedy_ls(prob, meta["X_feat"], dual_lb=lb, seed=s, n_trials=6, max_passes=3)
        out["cclp_20ng_4096"][str(s)] = r
        print(f"  [20NG-4k s={s}] FG-LS={r['feature_greedy_ls_cost']:.1f} (ratio={r['certified_approx_ratio_via_tropmet_dual']:.4f}) t={r['time_s']:.1f}s", flush=True)
        _save(out, args.out)

    # 4. CIFAR10-CC 4k (3 seeds)
    for s in SEEDS:
        X, _ = load_cifar10_visual_features(4096, seed=s)
        prob, meta = load_real_cclp_from_features(f"CIFAR10-CC-4096-s{s}", X, pos_quantile=0.88, knn_boost=2.0, device="cpu")
        lb = ref["b2"]["cclp_cifar10_4096"][str(s)]["tropmet_pdhg"]["cert"]["dual_lb"]
        r = run_feature_greedy_ls(prob, meta["X_feat"], dual_lb=lb, seed=s, n_trials=6, max_passes=3)
        out["cclp_cifar10_4096"][str(s)] = r
        print(f"  [CIF10-4k s={s}] FG-LS={r['feature_greedy_ls_cost']:.1f} (ratio={r['certified_approx_ratio_via_tropmet_dual']:.4f}) t={r['time_s']:.1f}s", flush=True)
        _save(out, args.out)

    # 5. DBLP-Scholar ER 4k (3 seeds)
    for s in SEEDS:
        prob, meta = load_er_cclp_instance("dblp_scholar", n=4096, seed=s, device="cpu")
        lb = ref["b3"]["crossdomain_dblp_scholar_er"][str(s)]["tropmet_pdhg"]["cert"]["dual_lb"]
        r = run_feature_greedy_ls(prob, meta["X_feat"], dual_lb=lb, seed=s, n_trials=6, max_passes=3)
        out["crossdomain_dblp_scholar_er"][str(s)] = r
        print(f"  [DBLP-4k s={s}] FG-LS={r['feature_greedy_ls_cost']:.1f} (ratio={r['certified_approx_ratio_via_tropmet_dual']:.4f}) t={r['time_s']:.1f}s", flush=True)
        _save(out, args.out)

    # 6. Amazon-Google ER (full 4589 + 3-seed 4k)
    prob_f, meta_f = load_er_cclp_instance("amazon_google", n=5000, seed=101, device="cpu")
    lb_f = ref["b3"]["crossdomain_amazon_google_er"]["full_4589"]["tropmet_pdhg"]["cert"]["dual_lb"]
    rf = run_feature_greedy_ls(prob_f, meta_f["X_feat"], dual_lb=lb_f, seed=101, n_trials=6, max_passes=3)
    out["crossdomain_amazon_google_er"]["full_4589"] = rf
    print(f"  [AMZ-4589] FG-LS={rf['feature_greedy_ls_cost']:.1f} (ratio={rf['certified_approx_ratio_via_tropmet_dual']:.4f}) t={rf['time_s']:.1f}s", flush=True)
    _save(out, args.out)
    for s in SEEDS:
        prob, meta = load_er_cclp_instance("amazon_google", n=4096, seed=s, device="cpu")
        lb = ref["b3"]["crossdomain_amazon_google_er"][str(s)]["tropmet_pdhg"]["cert"]["dual_lb"]
        r = run_feature_greedy_ls(prob, meta["X_feat"], dual_lb=lb, seed=s, n_trials=6, max_passes=3)
        out["crossdomain_amazon_google_er"][str(s)] = r
        print(f"  [AMZ-4k s={s}] FG-LS={r['feature_greedy_ls_cost']:.1f} (ratio={r['certified_approx_ratio_via_tropmet_dual']:.4f}) t={r['time_s']:.1f}s", flush=True)
        _save(out, args.out)

    # 7. 20NG-CC 8k (3 seeds)
    for s in SEEDS:
        X, _, _ = load_20newsgroups_features(8192, n_features=256, seed=s)
        prob, meta = load_real_cclp_from_features(f"20NG-CC-8192-s{s}", X, pos_quantile=0.88, knn_boost=2.0, device="cpu")
        lb = ref["b2"]["cclp_20ng_8192"][str(s)]["tropmet_pdhg"]["cert"]["dual_lb"]
        r = run_feature_greedy_ls(prob, meta["X_feat"], dual_lb=lb, seed=s, n_trials=6, max_passes=3)
        out["cclp_20ng_8192"][str(s)] = r
        print(f"  [20NG-8k s={s}] FG-LS={r['feature_greedy_ls_cost']:.1f} (ratio={r['certified_approx_ratio_via_tropmet_dual']:.4f}) t={r['time_s']:.1f}s", flush=True)
        _save(out, args.out)

    out["total_wall_s"] = time.perf_counter() - t0
    _save(out, args.out)
    print(f"\n=== Offline A2 FeatureGreedy-LS finished in {out['total_wall_s']:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
