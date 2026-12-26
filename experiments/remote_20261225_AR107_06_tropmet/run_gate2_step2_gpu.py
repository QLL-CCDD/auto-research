"""
AR107-06 (TropMET) Gate-2 Rework Step 2 — Full 3-Seed Completion (~0.85 GPUh on a100-gpu0)
==========================================================================================
Completes full 3-seed coverage of real cuPDLPx preconditioners (cupdlpx_ruiz_pc_p1,
cupdlpx_l2_ruiz) + analytical zero-power-iter Theorem 2(a) (tropmet_pdhg_p1) across:
  1. 20NG-CC 8k (seeds=[101, 202, 303], sym 300s, 20-rd FP64 polish)
  2. CIFAR10-CC 4k (seeds=[101, 202, 303], sym 90s)
  3. Cross-domain DBLP-Scholar 4k, Amazon-Google 4k (seeds=[202, 303]), BSDS500 (img_1, img_2)
  4. 20NG-JS-l2 8k (seeds=[202, 303], organic & hubs=12)
Merges Step 1 GPU + Step 2 GPU + Offline CPU PAF Opt + Offline CPU A2 FeatureGreedy-LS
into the single unified new artifact: results/tier2_gate2_rework.json
(ZERO edits to any historical JSON!).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import torch

from tropmet_core import TropMETConfig, enforce_strict_fp32, solve_tropmet
from data_loaders_tropmet import (
    load_20newsgroups_features,
    load_cifar10_visual_features,
    load_real_cclp_from_features,
    load_real_nonmetric_repair,
)
from data_loaders_tier2 import (
    load_bsds500_superpixel_cclp,
    load_er_cclp_instance,
)


def _slim(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("d_lifted", "history")}


def _save(out: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def _run_arms(prob, modes: list[str], t_cap: float, tol_gap: float, tol_feas: float,
              max_outer: int, polish_rounds: int, polish_inner: int, alpha_max: float = 2.5) -> dict:
    res_map = {}
    for mode in modes:
        cfg = TropMETConfig(
            mode=mode, tol_gap=tol_gap, tol_feas=tol_feas, max_outer_rounds=max_outer,
            inner_iters_base=300 if prob.problem_type == "cclp" else 200,
            inner_iters_max=700 if prob.problem_type == "cclp" else 500,
            max_time_s=t_cap, alpha_max=alpha_max, fp64_polish=True,
            fp64_polish_rounds=polish_rounds, fp64_polish_inner=polish_inner,
        )
        res = solve_tropmet(prob, cfg)
        res_map[mode] = _slim(res)
        c = res["cert"]
        print(
            f"  {mode:20s} | conv={str(res['converged']):5s} | t={res['wall_time_s']:6.2f}s | "
            f"gap={c['rel_gap']:.2e} d_raw={c['delta_raw_fp64']:.2e} g={c['dual_lb']:.1f} dmax={res['peak_max_deg']}",
            flush=True,
        )
        del res
        torch.cuda.empty_cache()
    return res_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    enforce_strict_fp32()
    device = "cuda"
    t0_all = time.perf_counter()
    res_dir = os.path.dirname(os.path.abspath(args.out))

    # Load Step 1 GPU, Offline CPU PAF Opt, Offline A2 FeatureGreedy-LS
    with open(os.path.join(res_dir, "gate2_step1_cupdlpx_gpu.json")) as f:
        s1_gpu = json.load(f)
    with open(os.path.join(res_dir, "gate2_step1_cpu_paf_opt.json")) as f:
        s1_cpu = json.load(f)
    with open(os.path.join(res_dir, "gate2_a2_feature_greedy_ls_cpu.json")) as f:
        s2_a2 = json.load(f)

    out = {
        "idea_id": "AR107-06",
        "stage": "tier2_gate2_rework",
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "allow_tf32": False,
        "a1_preconditioner_unit_assert": s1_gpu["a1_preconditioner_unit_assert"],
        "a4_zero_viol_shortcircuit_check": s1_gpu["a4_zero_viol_shortcircuit_check"],
        "a3_cpu_paf_opt": s1_cpu,
        "a2_feature_greedy_ls": s2_a2,
        "cclp_20ng_4096_3seed": s1_gpu["cclp_20ng_4096_3seed"],
        "cclp_cifar10_4096_3seed": {"101": dict(s1_gpu["cclp_cifar10_4096_s101"])},
        "cclp_dblp_4096_3seed": {"101": dict(s1_gpu["cclp_crossdomain_s101"]["dblp_scholar_4096_s101"])},
        "cclp_amazon_4096_3seed": {"101": dict(s1_gpu["cclp_crossdomain_s101"]["amazon_google_4096_s101"])},
        "cclp_bsds500_3img": {"img_0": dict(s1_gpu["cclp_crossdomain_s101"]["bsds500_img0"])},
        "cclp_20ng_8192_3seed": {"101": dict(s1_gpu["cclp_20ng_8192_s101"])},
        "metric_pbmc5k_js_l2_4096_3seed": s1_gpu["metric_pbmc5k_js_l2_4096_3seed"],
        "metric_20ng_js_l2_8192_organic_3seed": {"101": dict(s1_gpu["metric_20ng_js_l2_8192_s101"]["organic"])},
        "metric_20ng_js_l2_8192_hubs12_3seed": {"101": dict(s1_gpu["metric_20ng_js_l2_8192_s101"]["hubs12"])},
        "metric_20ng_js_l2_16384_organic": s1_gpu["metric_20ng_js_l2_16384_organic"],
        "step1_gpu_wall_s": s1_gpu["total_wall_s"],
    }
    _save(out, args.out)
    print(f"Gate-2 Step 2 GPU Completion | Device={out['device']} | allow_tf32=False", flush=True)

    # 1. 20NG-CC 8k: add tropmet_pdhg_p1 (s=101,202,303) & real cuPDLPx (s=202,303)
    print("\n================ 1. 20NG-CC 8k 3-SEED COMPLETION (sym 300s, 20-rd polish) ================", flush=True)
    for s in [101, 202, 303]:
        print(f"--- 20NG-CC 8k s={s} ---", flush=True)
        X, _, _ = load_20newsgroups_features(8192, n_features=256, seed=s)
        prob, _ = load_real_cclp_from_features(f"20NG-CC-8192-s{s}", X, pos_quantile=0.88, knn_boost=2.0, device=device)
        arms = ["tropmet_pdhg_p1"] if s == 101 else ["tropmet_pdhg_p1", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz"]
        r_map = _run_arms(prob, arms, 300.0, 1e-3, 1e-5, 260, 20, 500)
        out["cclp_20ng_8192_3seed"].setdefault(str(s), {}).update(r_map)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 2. CIFAR10-CC 4k: add tropmet_pdhg_p1 (s=101,202,303) & real cuPDLPx (s=202,303)
    print("\n================ 2. CIFAR10-CC 4k 3-SEED COMPLETION (sym 90s) ================", flush=True)
    for s in [101, 202, 303]:
        print(f"--- CIFAR10-CC 4k s={s} ---", flush=True)
        X, _ = load_cifar10_visual_features(4096, seed=s)
        prob, _ = load_real_cclp_from_features(f"CIFAR10-CC-4096-s{s}", X, pos_quantile=0.88, knn_boost=2.0, device=device)
        arms = ["tropmet_pdhg_p1"] if s == 101 else ["tropmet_pdhg_p1", "cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz"]
        r_map = _run_arms(prob, arms, 90.0, 1e-3, 1e-5, 180, 12, 400)
        out["cclp_cifar10_4096_3seed"].setdefault(str(s), {}).update(r_map)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 3. 20NG-CC 4k: add tropmet_pdhg_p1 across 3 seeds (~1 min total)
    print("\n================ 3. 20NG-CC 4k tropmet_pdhg_p1 (3 seeds, sym 90s) ================", flush=True)
    for s in [101, 202, 303]:
        print(f"--- 20NG-CC 4k s={s} ---", flush=True)
        X, _, _ = load_20newsgroups_features(4096, n_features=256, seed=s)
        prob, _ = load_real_cclp_from_features(f"20NG-CC-4096-s{s}", X, pos_quantile=0.88, knn_boost=2.0, device=device)
        r_map = _run_arms(prob, ["tropmet_pdhg_p1"], 90.0, 1e-3, 1e-5, 180, 12, 400)
        out["cclp_20ng_4096_3seed"][str(s)].update(r_map)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 4. Cross-domain remaining seeds: DBLP (202,303), Amazon (202,303), BSDS500 (img_1,img_2)
    print("\n================ 4. CROSS-DOMAIN 3-SEED COMPLETION (sym 90s) ================", flush=True)
    for s in [202, 303]:
        print(f"--- DBLP-Scholar s={s} ---", flush=True)
        prob, _ = load_er_cclp_instance("dblp_scholar", n=4096, seed=s, device=device)
        out["cclp_dblp_4096_3seed"][str(s)] = _run_arms(prob, ["cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz"], 90.0, 1e-3, 1e-5, 180, 12, 400)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

        print(f"--- Amazon-Google s={s} ---", flush=True)
        prob, _ = load_er_cclp_instance("amazon_google", n=4096, seed=s, device=device)
        out["cclp_amazon_4096_3seed"][str(s)] = _run_arms(prob, ["cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz"], 90.0, 1e-3, 1e-5, 180, 12, 400)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    for idx_i in [1, 2]:
        print(f"--- BSDS500 img_{idx_i} ---", flush=True)
        prob, _ = load_bsds500_superpixel_cclp(img_idx=idx_i, n_segments=2800, device=device)
        out["cclp_bsds500_3img"][f"img_{idx_i}"] = _run_arms(prob, ["cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz"], 90.0, 1e-3, 1e-5, 180, 12, 400)
        _save(out, args.out)
        del prob
        torch.cuda.empty_cache()

    # 5. 20NG-JS-l2 8k (seeds=[202, 303], organic & hubs=12)
    print("\n================ 5. 20NG-JS-l2 8k 3-SEED COMPLETION (organic & hubs=12) ================", flush=True)
    for nh, key_out in [(0, "metric_20ng_js_l2_8192_organic_3seed"), (12, "metric_20ng_js_l2_8192_hubs12_3seed")]:
        for s in [202, 303]:
            print(f"--- 20NG-JS-l2 8k hubs={nh} s={s} ---", flush=True)
            prob, _ = load_real_nonmetric_repair("20newsgroups", 8192, dissim="js", problem_type="l2", n_hubs=nh, seed=s, device=device)
            out[key_out][str(s)] = _run_arms(prob, ["cupdlpx_ruiz_pc_p1", "cupdlpx_l2_ruiz"], 60.0, 1e-4, 1e-5, 40, 5, 600, alpha_max=1.5)
            _save(out, args.out)
            del prob
            torch.cuda.empty_cache()

    out["step2_gpu_wall_s"] = time.perf_counter() - t0_all
    out["total_rework_gpu_s"] = out["step1_gpu_wall_s"] + out["step2_gpu_wall_s"]
    _save(out, args.out)
    print(f"\n=== Gate-2 Step 2 GPU finished in {out['step2_gpu_wall_s']:.1f}s (total rework GPU={out['total_rework_gpu_s']/3600:.3f} GPUh) -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
