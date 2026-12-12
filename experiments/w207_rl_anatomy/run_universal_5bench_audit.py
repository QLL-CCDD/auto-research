#!/usr/bin/env python3
"""
W2-07 RL-ANATOMY — Shard A: Pure 0-GPU Universal 5-Benchmark x 2-Architecture x 3-Algorithm Audit
==================================================================================================
Strictly CPU-only (CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=2), zero GPU interference with running P90.

Covers 5 official RLinf benchmarks x 2 architectures (Pi0.5 w/ 37-layer adaRMS vs Pi0 w/o adaRMS)
x 3 RL algorithms (PPO, FlowSDE, FlowNoise) = 16 official parent-child RL pairs:
  1. LIBERO          : Pi0.5 (PPO), Pi0 (PPO-Spatial)                      [already on disk]
  2. MetaWorld-MT50  : Pi0.5 (FlowSDE, FlowNoise) [on disk],
                       Pi0   (FlowSDE, FlowNoise) [DOWNLOADED & KEPT for P91]
  3. ManiSkill-25Main: Pi0.5 (FlowSDE, FlowNoise), Pi0 (FlowSDE, FlowNoise) [tmp -> auto-clean]
  4. CALVIN-ABC-D    : Pi0.5 (FlowSDE, FlowNoise), Pi0 (FlowSDE, FlowNoise) [tmp -> auto-clean]
  5. RoboTwin-ALOHA  : Pi0.5 (PPO), Pi0 (PPO)                               [tmp -> auto-clean]

Exact metrics aligned verbatim with `run_p90_mw_rl_anatomy_pilot.py`:
  - `norm_stats.json` SHA-256 cryptographic lineage match (SFT vs RL)
  - Frozen VLM `max_abs_diff` across `8_vlm_attn_mlp` & `6_vision_tower`
  - Module-group parameter & squared-L2 energy shares (strictly including Pi0.5's 37th layer
    `gemma_expert.model.norm.dense` in `2_expert_adaRMS_ln`)
  - 5-step, 10-step, and 100-step sinusoidal/MLP time-activation subspace H capture ratios
  - 37-layer adaRMS mean r90 (Pi0.5) & action_time_mlp time-half capture / r90 (Pi0)
  - Cross-algorithm delta cosine similarity (FlowSDE vs FlowNoise) per module group
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/root/gpufree-data/hf_cache")
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file as safetensors_load_file

torch.set_num_threads(2)

EXTRA_HEAD_PREFIXES = ("value_head.", "noise_head.")
W207_ROOT = pathlib.Path("/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy")
CKPT_ROOT = W207_ROOT / "checkpoints"
TMP_ROOT = W207_ROOT / "_tmp_audit"
OUT_JSON_DEFAULT = W207_ROOT / "results" / "universal_5bench_audit.json"


def _atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _create_sinusoidal_pos_embedding(
    time_vals: torch.Tensor,
    dimension: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> torch.Tensor:
    """Verbatim OpenPI / LeRobot sinusoidal time embedding (CPU FP32)."""
    assert dimension % 2 == 0
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float64)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = (1.0 / period) * 2.0 * math.pi
    sin_input = scaling_factor[None, :] * time_vals.to(torch.float64)[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1).to(torch.float32)


def _classify_key(k: str) -> str:
    if "time_mlp" in k:
        return "1_time_mlp"
    if "gemma_expert" in k and ("layernorm" in k or ".model.norm." in k):
        return "2_expert_adaRMS_ln"
    if "gemma_expert" in k and "self_attn" in k:
        return "3_expert_attn"
    if "gemma_expert" in k and "mlp" in k:
        return "4_expert_mlp"
    if "action_" in k:
        return "5_action_proj"
    if "state_proj" in k:
        return "5b_state_proj"
    if "vision_tower" in k or "multi_modal_projector" in k:
        return "6_vision_tower"
    if "language_model" in k and ("layernorm" in k or ".model.norm." in k):
        return "7_vlm_layernorm"
    if "language_model" in k or "paligemma.lm_head" in k:
        return "8_vlm_attn_mlp"
    return "9_other"


def _load_all_safetensors(ckpt_dir: pathlib.Path) -> Dict[str, torch.Tensor]:
    single = ckpt_dir / "model.safetensors"
    if single.exists():
        return safetensors_load_file(str(single), device="cpu")
    shards = sorted(ckpt_dir.glob("model-*-of-*.safetensors"))
    if not shards:
        shards = sorted(ckpt_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors found in {ckpt_dir}")
    merged: Dict[str, torch.Tensor] = {}
    for sf in shards:
        merged.update(safetensors_load_file(str(sf), device="cpu"))
    return merged


def _normalize_actor_sd(ckpt_dir: pathlib.Path) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    raw_sd = _load_all_safetensors(ckpt_dir)
    ignored: List[str] = []
    actor_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith(EXTRA_HEAD_PREFIXES):
            ignored.append(k)
            continue
        actor_sd[k] = v.to(dtype=torch.float32)
    embed_key = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    lm_head_key = "paligemma_with_expert.paligemma.lm_head.weight"
    if embed_key not in actor_sd and lm_head_key in actor_sd:
        actor_sd[embed_key] = actor_sd[lm_head_key].clone()
    elif lm_head_key not in actor_sd and embed_key in actor_sd:
        actor_sd[lm_head_key] = actor_sd[embed_key].clone()
    return actor_sd, sorted(ignored)


def _effective_ranks(s: torch.Tensor) -> Dict[str, Any]:
    s_f = s.float()
    e = (s_f**2) / (s_f**2).sum().clamp(min=1e-12)
    c = torch.cumsum(e, dim=0)
    r50 = int((c < 0.50).sum().item()) + 1
    r90 = int((c < 0.90).sum().item()) + 1
    r99 = int((c < 0.99).sum().item()) + 1
    return {
        "top1_energy_pct": round(float(100.0 * e[0].item()), 2),
        "r50": r50,
        "r90": r90,
        "r99": r99,
        "dim": int(len(s_f)),
        "top5_sv": [round(float(x), 5) for x in s_f[:5].tolist()],
    }


def _subspace_capture_ratio(dw: torch.Tensor, H: torch.Tensor, rank_cap: int = 10) -> Dict[str, float]:
    _, s_h, vh_h = torch.linalg.svd(H.float(), full_matrices=False)
    keep = int((s_h > 1e-6 * s_h[0]).sum().item())
    keep = max(1, min(keep, rank_cap))
    V_h = vh_h[:keep, :].T
    dw_f = dw.float()
    proj = (dw_f @ V_h) @ V_h.T
    total_e = float((dw_f**2).sum().item())
    proj_e = float((proj**2).sum().item())
    rand_expected = float(keep / dw_f.shape[1])
    return {
        "basis_dim": keep,
        "captured_energy_pct": round(100.0 * proj_e / max(1e-12, total_e), 2),
        "random_subspace_expected_pct": round(100.0 * rand_expected, 3),
    }


def _find_norm_stats(ckpt_dir: pathlib.Path) -> Optional[pathlib.Path]:
    direct = ckpt_dir / "norm_stats.json"
    if direct.exists():
        return direct
    matches = sorted(ckpt_dir.rglob("norm_stats.json"))
    return matches[0] if matches else None


def _sha256_file(path: Optional[pathlib.Path]) -> Optional[str]:
    if path is None or not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _has_safetensors(ckpt_dir: pathlib.Path) -> bool:
    return (ckpt_dir / "model.safetensors").exists() or bool(list(ckpt_dir.glob("model-*-of-*.safetensors")))


def _download_ckpt(repo_id: str, dst_dir: pathlib.Path, api: HfApi) -> pathlib.Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if _has_safetensors(dst_dir) and _find_norm_stats(dst_dir) is not None:
        print(f"  [CACHE HIT] {repo_id} -> {dst_dir}", flush=True)
        return dst_dir

    t0 = time.time()
    print(f"  [{time.strftime('%H:%M:%S')}] Downloading {repo_id} -> {dst_dir}", flush=True)
    files = api.list_repo_files(repo_id=repo_id)
    ns_candidates = [f for f in files if f.endswith("norm_stats.json")]
    to_get: List[Tuple[str, str]] = []
    if "model.safetensors" in files:
        to_get.append(("model.safetensors", "model.safetensors"))
    else:
        st_files = sorted(f for f in files if f.endswith(".safetensors") and "/" not in f)
        if not st_files:
            st_files = sorted(f for f in files if f.endswith(".safetensors"))
        if not st_files:
            raise RuntimeError(f"No .safetensors in {repo_id}; files={files[:20]}")
        for sf in st_files:
            to_get.append((sf, pathlib.Path(sf).name))
        if "model.safetensors.index.json" in files:
            to_get.append(("model.safetensors.index.json", "model.safetensors.index.json"))
    if ns_candidates:
        to_get.append((ns_candidates[0], "norm_stats.json"))
    for opt in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
        if opt in files:
            to_get.append((opt, opt))

    for remote_fn, local_name in to_get:
        local_dst = dst_dir / local_name
        if local_dst.exists():
            continue
        p = pathlib.Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=remote_fn,
                local_dir=str(dst_dir),
                local_dir_use_symlinks=False,
            )
        )
        if p.resolve() != local_dst.resolve():
            shutil.copy2(p, local_dst)
        print(f"    ok {local_name} ({local_dst.stat().st_size / 1e9:.3f} GB) in {time.time() - t0:.1f}s", flush=True)
    return dst_dir


def _cleanup_dir(d: pathlib.Path) -> None:
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
        print(f"  [CLEANED TMP] {d}", flush=True)


def _audit_single_pair(
    pair_label: str,
    arch: str,
    sft_dir: pathlib.Path,
    rl_dir: pathlib.Path,
    sft_sd: Dict[str, torch.Tensor],
    ns_sft: Optional[str],
    compute_svd: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    t0 = time.time()
    ns_rl = _sha256_file(_find_norm_stats(rl_dir))
    ns_match = (ns_sft is not None) and (ns_rl is not None) and (ns_sft == ns_rl)

    rl_sd, ignored_heads = _normalize_actor_sd(rl_dir)
    common_keys = sorted(set(sft_sd.keys()) & set(rl_sd.keys()))
    missing_in_rl = sorted(set(sft_sd.keys()) - set(rl_sd.keys()))
    extra_in_rl = sorted(set(rl_sd.keys()) - set(sft_sd.keys()))

    vlm_max_abs = 0.0
    vlm_checked = 0
    vis_max_abs = 0.0
    vis_checked = 0
    group_stats: Dict[str, Dict[str, Any]] = {}
    deltas: Dict[str, torch.Tensor] = {}

    for k in common_keys:
        t1 = sft_sd[k]
        t2 = rl_sd[k]
        if t1.shape != t2.shape:
            raise RuntimeError(f"[{pair_label}] Shape mismatch on {k}: {t1.shape} vs {t2.shape}")
        dw = t2 - t1
        max_abs = float(dw.abs().max().item())
        d2 = float((dw**2).sum().item())
        n2 = float((t1**2).sum().item())
        g = _classify_key(k)
        if g == "8_vlm_attn_mlp":
            vlm_checked += 1
            if max_abs > vlm_max_abs:
                vlm_max_abs = max_abs
        if g == "6_vision_tower":
            vis_checked += 1
            if max_abs > vis_max_abs:
                vis_max_abs = max_abs
        if d2 > 0.0:
            deltas[k] = dw

        st = group_stats.setdefault(g, {"tensors": 0, "changed": 0, "params": 0, "l2_sq": 0.0, "base_l2_sq": 0.0})
        st["tensors"] += 1
        st["params"] += int(t1.numel())
        if max_abs > 1e-7:
            st["changed"] += 1
        st["l2_sq"] += d2
        st["base_l2_sq"] += n2

    total_l2_sq = sum(v["l2_sq"] for v in group_stats.values())
    expert_groups = {"1_time_mlp", "2_expert_adaRMS_ln", "3_expert_attn", "4_expert_mlp", "5_action_proj", "5b_state_proj"}
    expert_l2_sq = sum(group_stats[g]["l2_sq"] for g in expert_groups if g in group_stats)
    total_params = sum(v["params"] for v in group_stats.values())

    for g, st in group_stats.items():
        st["param_pct"] = round(100.0 * st["params"] / max(1, total_params), 3)
        st["l2_norm"] = round(math.sqrt(st["l2_sq"]), 5)
        st["rel_diff"] = round(math.sqrt(st["l2_sq"]) / (math.sqrt(st["base_l2_sq"]) + 1e-12), 6)
        st["energy_share_all_pct"] = round(100.0 * st["l2_sq"] / max(1e-12, total_l2_sq), 2)
        st["energy_share_expert_pct"] = (
            round(100.0 * st["l2_sq"] / max(1e-12, expert_l2_sq), 2) if g in expert_groups else 0.0
        )

    tm_exp_pct = round(
        group_stats.get("1_time_mlp", {}).get("energy_share_expert_pct", 0.0)
        + group_stats.get("2_expert_adaRMS_ln", {}).get("energy_share_expert_pct", 0.0),
        2,
    )
    am_exp_pct = round(
        group_stats.get("3_expert_attn", {}).get("energy_share_expert_pct", 0.0)
        + group_stats.get("4_expert_mlp", {}).get("energy_share_expert_pct", 0.0),
        2,
    )
    tm_all_pct = round(
        group_stats.get("1_time_mlp", {}).get("energy_share_all_pct", 0.0)
        + group_stats.get("2_expert_adaRMS_ln", {}).get("energy_share_all_pct", 0.0),
        2,
    )
    am_all_pct = round(
        group_stats.get("3_expert_attn", {}).get("energy_share_all_pct", 0.0)
        + group_stats.get("4_expert_mlp", {}).get("energy_share_all_pct", 0.0),
        2,
    )

    time_input_audit: Dict[str, Any] = {}
    t5 = torch.tensor([1.0 - step / 5.0 for step in range(5)], dtype=torch.float32)
    t10 = torch.tensor([1.0 - step / 10.0 for step in range(10)], dtype=torch.float32)
    t100 = torch.linspace(0.01, 1.0, 100, dtype=torch.float32)

    if arch == "pi05" and "time_mlp_in.weight" in sft_sd:
        w_in = sft_sd["time_mlp_in.weight"]
        b_in = sft_sd["time_mlp_in.bias"]
        w_out = sft_sd["time_mlp_out.weight"]
        b_out = sft_sd["time_mlp_out.bias"]
        dim_t = int(w_in.shape[1])

        def _compute_H(t_vals: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            hs = _create_sinusoidal_pos_embedding(t_vals, dim_t)
            hm = torch.nn.functional.silu(torch.nn.functional.linear(hs, w_in, b_in))
            ho = torch.nn.functional.silu(torch.nn.functional.linear(hm, w_out, b_out))
            return hs, hm, ho

        H_sin5, H_mid5, H_out5 = _compute_H(t5)
        H_sin10, H_mid10, H_out10 = _compute_H(t10)
        _, H_mid100, H_out100 = _compute_H(t100)

        if "time_mlp_in.weight" in deltas:
            time_input_audit["alignment_time_mlp_in_vs_H_sin_5"] = _subspace_capture_ratio(
                deltas["time_mlp_in.weight"], H_sin5, rank_cap=5
            )
            time_input_audit["alignment_time_mlp_in_vs_H_sin_10"] = _subspace_capture_ratio(
                deltas["time_mlp_in.weight"], H_sin10, rank_cap=10
            )
        if "time_mlp_out.weight" in deltas:
            time_input_audit["alignment_time_mlp_out_vs_H_mid_5"] = _subspace_capture_ratio(
                deltas["time_mlp_out.weight"], H_mid5, rank_cap=5
            )
            time_input_audit["alignment_time_mlp_out_vs_H_mid_10"] = _subspace_capture_ratio(
                deltas["time_mlp_out.weight"], H_mid10, rank_cap=10
            )
            time_input_audit["alignment_time_mlp_out_vs_H_mid_100"] = _subspace_capture_ratio(
                deltas["time_mlp_out.weight"], H_mid100, rank_cap=16
            )

        adarms_a5, adarms_a10, adarms_a100, adarms_r90 = [], [], [], []
        for k, dw in deltas.items():
            if "gemma_expert" in k and ("layernorm.dense.weight" in k or ".model.norm.dense.weight" in k) and dw.ndim == 2:
                adarms_a5.append(_subspace_capture_ratio(dw, H_out5, rank_cap=5)["captured_energy_pct"])
                adarms_a10.append(_subspace_capture_ratio(dw, H_out10, rank_cap=10)["captured_energy_pct"])
                adarms_a100.append(_subspace_capture_ratio(dw, H_out100, rank_cap=16)["captured_energy_pct"])
                if compute_svd:
                    adarms_r90.append(_effective_ranks(torch.linalg.svdvals(dw.float()))["r90"])

        time_input_audit["adarms_37layers_count"] = len(adarms_a5)
        time_input_audit["adarms_37layers_mean_capture_by_H_out_5_pct"] = (
            round(float(np.mean(adarms_a5)), 2) if adarms_a5 else 0.0
        )
        time_input_audit["adarms_37layers_mean_capture_by_H_out_10_pct"] = (
            round(float(np.mean(adarms_a10)), 2) if adarms_a10 else 0.0
        )
        time_input_audit["adarms_37layers_mean_capture_by_H_out_100_pct"] = (
            round(float(np.mean(adarms_a100)), 2) if adarms_a100 else 0.0
        )
        time_input_audit["adarms_37layers_mean_r90"] = round(float(np.mean(adarms_r90)), 2) if adarms_r90 else 0.0

    elif arch == "pi0" and "action_time_mlp_in.weight" in sft_sd:
        # Pi0 concatenates [action_emb (0:1024), time_emb (1024:2048)] into action_time_mlp_in
        dim_t = int(sft_sd["action_time_mlp_in.weight"].shape[1] // 2)
        H_sin5 = _create_sinusoidal_pos_embedding(t5, dim_t)
        H_sin10 = _create_sinusoidal_pos_embedding(t10, dim_t)
        H_sin100 = _create_sinusoidal_pos_embedding(t100, dim_t)
        if "action_time_mlp_in.weight" in deltas:
            dw_in = deltas["action_time_mlp_in.weight"]
            dw_act_half = dw_in[:, :dim_t]
            dw_time_half = dw_in[:, dim_t:]
            e_act = float((dw_act_half**2).sum().item())
            e_time = float((dw_time_half**2).sum().item())
            time_input_audit["action_time_mlp_in_action_half_pct"] = round(100.0 * e_act / max(1e-12, e_act + e_time), 2)
            time_input_audit["action_time_mlp_in_time_half_pct"] = round(100.0 * e_time / max(1e-12, e_act + e_time), 2)
            time_input_audit["alignment_time_half_vs_H_sin_5"] = _subspace_capture_ratio(dw_time_half, H_sin5, rank_cap=5)
            time_input_audit["alignment_time_half_vs_H_sin_10"] = _subspace_capture_ratio(dw_time_half, H_sin10, rank_cap=10)
            time_input_audit["alignment_time_half_vs_H_sin_100"] = _subspace_capture_ratio(dw_time_half, H_sin100, rank_cap=16)
            if compute_svd:
                time_input_audit["action_time_mlp_in_time_half_r90"] = _effective_ranks(torch.linalg.svdvals(dw_time_half))["r90"]
                time_input_audit["action_time_mlp_in_action_half_r90"] = _effective_ranks(torch.linalg.svdvals(dw_act_half))["r90"]
        if compute_svd:
            # Sampled expert attention r90 (L0, L9, L17 q_proj & o_proj)
            sample_r90 = []
            for li in (0, 9, 17):
                for proj in ("q_proj", "o_proj"):
                    pk = f"paligemma_with_expert.gemma_expert.model.layers.{li}.self_attn.{proj}.weight"
                    if pk in deltas:
                        sample_r90.append(_effective_ranks(torch.linalg.svdvals(deltas[pk].float()))["r90"])
            time_input_audit["sampled_expert_attn_r90_list"] = sample_r90
            time_input_audit["sampled_expert_attn_mean_r90"] = round(float(np.mean(sample_r90)), 2) if sample_r90 else 0.0

    del rl_sd
    gc.collect()

    elapsed = time.time() - t0
    print(
        f"  [DONE {pair_label}] arch={arch} | ns_match={ns_match} | VLM_max={vlm_max_abs:.2e} ({vlm_checked}) | "
        f"TimeMod_exp={tm_exp_pct:5.2f}% | AttnMLP_exp={am_exp_pct:5.2f}% | "
        f"TimeMod_all={tm_all_pct:5.2f}% | AttnMLP_all={am_all_pct:5.2f}% | {elapsed:.1f}s",
        flush=True,
    )

    audit = {
        "pair_label": pair_label,
        "arch": arch,
        "norm_stats_sha256_sft": ns_sft,
        "norm_stats_sha256_rl": ns_rl,
        "norm_stats_sha256_match": bool(ns_match),
        "ignored_extra_heads": ignored_heads,
        "missing_in_rl": missing_in_rl,
        "extra_in_rl": extra_in_rl,
        "lineage_vlm_tensors_checked": vlm_checked,
        "lineage_vlm_max_abs_diff": vlm_max_abs,
        "lineage_vlm_frozen_exact": bool(vlm_checked >= 100 and vlm_max_abs == 0.0),
        "lineage_vision_tensors_checked": vis_checked,
        "lineage_vision_max_abs_diff": vis_max_abs,
        "total_params": total_params,
        "total_l2_sq": round(total_l2_sq, 5),
        "expert_l2_sq": round(expert_l2_sq, 5),
        "timemod_energy_share_expert_pct": tm_exp_pct,
        "attn_mlp_energy_share_expert_pct": am_exp_pct,
        "timemod_energy_share_all_pct": tm_all_pct,
        "attn_mlp_energy_share_all_pct": am_all_pct,
        "group_stats": group_stats,
        "time_input_subspace_audit": time_input_audit,
        "elapsed_s": round(elapsed, 2),
    }
    return audit, deltas


def _cross_algo_cosine(deltas_a: Dict[str, torch.Tensor], deltas_b: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    all_keys = sorted(set(deltas_a.keys()) | set(deltas_b.keys()))
    by_group: Dict[str, Tuple[float, float, float]] = {}
    for k in all_keys:
        g = _classify_key(k)
        a = deltas_a.get(k)
        b = deltas_b.get(k)
        dot, na, nb = by_group.get(g, (0.0, 0.0, 0.0))
        if a is not None:
            na += float((a * a).sum().item())
        if b is not None:
            nb += float((b * b).sum().item())
        if a is not None and b is not None:
            dot += float((a * b).sum().item())
        by_group[g] = (dot, na, nb)
    for g, (dot, na, nb) in sorted(by_group.items()):
        denom = math.sqrt(na * nb)
        out[g] = {
            "cosine": round(dot / denom, 4) if denom > 1e-12 else 0.0,
            "a_l2": round(math.sqrt(na), 4),
            "b_l2": round(math.sqrt(nb), 4),
        }
    return out


# Full 5-benchmark x 2-architecture x 3-algorithm official RLinf audit plan
BENCH_GROUPS: List[Dict[str, Any]] = [
    # 1) Already on disk: LIBERO Pi0.5 & Pi0, MetaWorld Pi0.5
    {
        "group_id": "libero_pi05",
        "benchmark": "LIBERO-130",
        "arch": "pi05",
        "keep_files": True,
        "sft": {"local": "/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic/checkpoints/rlinf_pi05_libero130_sft"},
        "rls": [
            {"algo": "PPO", "local": "/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic/checkpoints/rlinf_pi05_libero130_ppo"},
        ],
    },
    {
        "group_id": "libero_pi0",
        "benchmark": "LIBERO-Spatial",
        "arch": "pi0",
        "keep_files": True,
        "sft": {"local": str(CKPT_ROOT / "pi0_libero_sft")},
        "rls": [
            {"algo": "PPO", "local": str(CKPT_ROOT / "pi0_libero_ppo_spatial")},
        ],
    },
    {
        "group_id": "metaworld_pi05",
        "benchmark": "MetaWorld-MT50",
        "arch": "pi05",
        "keep_files": True,
        "sft": {"local": str(CKPT_ROOT / "pi05_mw_sft")},
        "rls": [
            {"algo": "FlowSDE", "local": str(CKPT_ROOT / "pi05_mw_flowsde")},
            {"algo": "FlowNoise", "local": str(CKPT_ROOT / "pi05_mw_flownoise")},
        ],
    },
    # 2) HIGH PRIORITY DOWNLOAD & KEEP FOR P91: MetaWorld Pi0
    {
        "group_id": "metaworld_pi0",
        "benchmark": "MetaWorld-MT50",
        "arch": "pi0",
        "keep_files": True,
        "sft": {"repo": "RLinf/RLinf-Pi0-MetaWorld-SFT", "local": str(CKPT_ROOT / "pi0_mw_sft")},
        "rls": [
            {"algo": "FlowSDE", "repo": "RLinf/RLinf-Pi0-MetaWorld-RL-FlowSDE", "local": str(CKPT_ROOT / "pi0_mw_flowsde")},
            {"algo": "FlowNoise", "repo": "RLinf/RLinf-Pi0-MetaWorld-RL-FlowNoise", "local": str(CKPT_ROOT / "pi0_mw_flownoise")},
        ],
    },
    # 3) ManiSkill-25Main (tmp -> auto-clean)
    {
        "group_id": "maniskill_pi05",
        "benchmark": "ManiSkill-25Main",
        "arch": "pi05",
        "keep_files": False,
        "sft": {"repo": "RLinf/RLinf-Pi05-ManiSkill-25Main-SFT", "local": str(TMP_ROOT / "pi05_ms_sft")},
        "rls": [
            {"algo": "FlowSDE", "repo": "RLinf/RLinf-Pi05-ManiSkill-25Main-RL-FlowSDE", "local": str(TMP_ROOT / "pi05_ms_flowsde")},
            {"algo": "FlowNoise", "repo": "RLinf/RLinf-Pi05-ManiSkill-25Main-RL-FlowNoise", "local": str(TMP_ROOT / "pi05_ms_flownoise")},
        ],
    },
    {
        "group_id": "maniskill_pi0",
        "benchmark": "ManiSkill-25Main",
        "arch": "pi0",
        "keep_files": False,
        "sft": {"repo": "RLinf/RLinf-Pi0-ManiSkill-25Main-SFT", "local": str(TMP_ROOT / "pi0_ms_sft")},
        "rls": [
            {"algo": "FlowSDE", "repo": "RLinf/RLinf-Pi0-ManiSkill-25Main-RL-FlowSDE", "local": str(TMP_ROOT / "pi0_ms_flowsde")},
            {"algo": "FlowNoise", "repo": "RLinf/RLinf-Pi0-ManiSkill-25Main-RL-FlowNoise", "local": str(TMP_ROOT / "pi0_ms_flownoise")},
        ],
    },
    # 4) CALVIN-ABC-D (tmp -> auto-clean)
    {
        "group_id": "calvin_pi05",
        "benchmark": "CALVIN-ABC-D",
        "arch": "pi05",
        "keep_files": False,
        "sft": {"repo": "RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT", "local": str(TMP_ROOT / "pi05_calvin_sft")},
        "rls": [
            {"algo": "FlowSDE", "repo": "RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowSDE", "local": str(TMP_ROOT / "pi05_calvin_flowsde")},
            {"algo": "FlowNoise", "repo": "RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowNoise", "local": str(TMP_ROOT / "pi05_calvin_flownoise")},
        ],
    },
    {
        "group_id": "calvin_pi0",
        "benchmark": "CALVIN-ABC-D",
        "arch": "pi0",
        "keep_files": False,
        "sft": {"repo": "RLinf/RLinf-Pi0-CALVIN-ABC-D-SFT", "local": str(TMP_ROOT / "pi0_calvin_sft")},
        "rls": [
            {"algo": "FlowSDE", "repo": "RLinf/RLinf-Pi0-CALVIN-ABC-D-RL-FlowSDE", "local": str(TMP_ROOT / "pi0_calvin_flowsde")},
            {"algo": "FlowNoise", "repo": "RLinf/RLinf-Pi0-CALVIN-ABC-D-RL-FlowNoise", "local": str(TMP_ROOT / "pi0_calvin_flownoise")},
        ],
    },
    # 5) RoboTwin Dual-Arm ALOHA (tmp -> auto-clean)
    {
        "group_id": "robotwin_pi05",
        "benchmark": "RoboTwin-ALOHA",
        "arch": "pi05",
        "keep_files": False,
        "sft": {"repo": "RLinf/RLinf-Pi05-RoboTwin-SFT-adjust_bottle", "local": str(TMP_ROOT / "pi05_rt_sft")},
        "rls": [
            {"algo": "PPO", "repo": "RLinf/RLinf-Pi05-RoboTwin-PPO-adjust_bottle", "local": str(TMP_ROOT / "pi05_rt_ppo")},
        ],
    },
    {
        "group_id": "robotwin_pi0",
        "benchmark": "RoboTwin-ALOHA",
        "arch": "pi0",
        "keep_files": False,
        "sft": {"repo": "RLinf/RLinf-Pi0-RoboTwin-SFT-adjust_bottle", "local": str(TMP_ROOT / "pi0_rt_sft")},
        "rls": [
            {"algo": "PPO", "repo": "RLinf/RLinf-Pi0-RoboTwin-PPO-adjust_bottle", "local": str(TMP_ROOT / "pi0_rt_ppo")},
        ],
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="W2-07 0-GPU Universal 5-Benchmark x 2-Architecture Audit")
    parser.add_argument("--out_json", type=str, default=str(OUT_JSON_DEFAULT))
    parser.add_argument("--groups", type=str, default="", help="Optional comma-separated group_ids")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_path = pathlib.Path(args.out_json)
    payload: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload.setdefault("meta", {})
    payload["meta"].update(
        {
            "script": "run_universal_5bench_audit.py",
            "mode": "0-GPU_CPU_ONLY_OMP2",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    payload.setdefault("groups", {})
    payload.setdefault("summary_rows", [])

    selected = set(x.strip() for x in args.groups.split(",") if x.strip())
    api = HfApi()

    for grp in BENCH_GROUPS:
        gid = grp["group_id"]
        if selected and gid not in selected:
            continue
        if args.resume and gid in payload["groups"] and payload["groups"][gid].get("status") == "done":
            print(f"[SKIP DONE] {gid}", flush=True)
            continue

        print(f"\n================ [{gid}] {grp['benchmark']} | arch={grp['arch']} ================", flush=True)
        tmp_dirs: List[pathlib.Path] = []
        try:
            sft_spec = grp["sft"]
            sft_dir = pathlib.Path(sft_spec["local"])
            if "repo" in sft_spec:
                _download_ckpt(sft_spec["repo"], sft_dir, api)
                if not grp["keep_files"]:
                    tmp_dirs.append(sft_dir)

            ns_sft = _sha256_file(_find_norm_stats(sft_dir))
            sft_sd, sft_ignored = _normalize_actor_sd(sft_dir)

            pair_audits: Dict[str, Any] = {}
            pair_deltas: Dict[str, Dict[str, torch.Tensor]] = {}

            for rl_spec in grp["rls"]:
                algo = rl_spec["algo"]
                rl_dir = pathlib.Path(rl_spec["local"])
                if "repo" in rl_spec:
                    _download_ckpt(rl_spec["repo"], rl_dir, api)
                    if not grp["keep_files"]:
                        tmp_dirs.append(rl_dir)

                plabel = f"{grp['benchmark']}_{grp['arch']}_{algo}"
                au, dl = _audit_single_pair(
                    pair_label=plabel,
                    arch=grp["arch"],
                    sft_dir=sft_dir,
                    rl_dir=rl_dir,
                    sft_sd=sft_sd,
                    ns_sft=ns_sft,
                    compute_svd=True,
                )
                pair_audits[algo] = au
                if len(grp["rls"]) >= 2:
                    pair_deltas[algo] = dl
                else:
                    del dl
                    gc.collect()

                # Delete individual RL tmp dir right away if not keeping
                if not grp["keep_files"] and rl_dir in tmp_dirs:
                    _cleanup_dir(rl_dir)

            cross_cos: Dict[str, Any] = {}
            if "FlowSDE" in pair_deltas and "FlowNoise" in pair_deltas:
                cross_cos = _cross_algo_cosine(pair_deltas["FlowSDE"], pair_deltas["FlowNoise"])
                print(
                    "  [Cross-Algo Cosine FlowSDE vs FlowNoise]",
                    {k: v["cosine"] for k, v in cross_cos.items()},
                    flush=True,
                )

            payload["groups"][gid] = {
                "status": "done",
                "benchmark": grp["benchmark"],
                "arch": grp["arch"],
                "sft_repo_or_path": sft_spec.get("repo", sft_spec["local"]),
                "sft_ignored_heads": sft_ignored,
                "norm_stats_sha256_sft": ns_sft,
                "pairs": pair_audits,
                "cross_algorithm_cosine": cross_cos,
            }

            # Rebuild flat summary_rows for paper Table 1
            rows: List[Dict[str, Any]] = []
            for g_id, g_val in payload["groups"].items():
                if g_val.get("status") != "done":
                    continue
                for algo_k, au in g_val["pairs"].items():
                    tia = au.get("time_input_subspace_audit", {})
                    row = {
                        "group_id": g_id,
                        "benchmark": g_val["benchmark"],
                        "arch": g_val["arch"],
                        "algo": algo_k,
                        "norm_stats_match": au["norm_stats_sha256_match"],
                        "vlm_max_abs_diff": au["lineage_vlm_max_abs_diff"],
                        "vlm_frozen_exact": au["lineage_vlm_frozen_exact"],
                        "timemod_expert_pct": au["timemod_energy_share_expert_pct"],
                        "attn_mlp_expert_pct": au["attn_mlp_energy_share_expert_pct"],
                        "timemod_all_pct": au["timemod_energy_share_all_pct"],
                        "attn_mlp_all_pct": au["attn_mlp_energy_share_all_pct"],
                        "adarms37_count": tia.get("adarms_37layers_count", 0),
                        "adarms37_H5_cap_pct": tia.get("adarms_37layers_mean_capture_by_H_out_5_pct", None),
                        "adarms37_H10_cap_pct": tia.get("adarms_37layers_mean_capture_by_H_out_10_pct", None),
                        "adarms37_mean_r90": tia.get("adarms_37layers_mean_r90", None),
                        "pi0_time_half_H5_cap_pct": tia.get("alignment_time_half_vs_H_sin_5", {}).get("captured_energy_pct", None),
                        "pi0_sampled_attn_r90": tia.get("sampled_expert_attn_mean_r90", None),
                        "cross_algo_cos_timemod": g_val.get("cross_algorithm_cosine", {}).get("2_expert_adaRMS_ln", {}).get("cosine", None),
                        "cross_algo_cos_attn": g_val.get("cross_algorithm_cosine", {}).get("3_expert_attn", {}).get("cosine", None),
                    }
                    rows.append(row)
            payload["summary_rows"] = rows
            payload["meta"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _atomic_write_json(out_path, payload)

            del sft_sd, pair_deltas
            gc.collect()
        except Exception as ex:
            print(f"  [ERROR {gid}] {type(ex).__name__}: {ex}", flush=True)
            payload["groups"][gid] = {"status": "error", "error": f"{type(ex).__name__}: {ex}"}
            _atomic_write_json(out_path, payload)
        finally:
            if not grp["keep_files"]:
                for td in tmp_dirs:
                    _cleanup_dir(td)

    if TMP_ROOT.exists():
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
    print("\n=== ALL 5-BENCHMARK x 2-ARCH AUDITS COMPLETE ===", flush=True)
    for r in payload["summary_rows"]:
        print(
            f"  {r['benchmark']:17s} | {r['arch']:4s} | {r['algo']:9s} | VLM_frozen={str(r['vlm_frozen_exact']):5s} | "
            f"TimeMod_exp={r['timemod_expert_pct']:6.2f}% | AttnMLP_exp={r['attn_mlp_expert_pct']:6.2f}% | "
            f"adaRMS_r90={r['adarms37_mean_r90']} | H5_cap={r['adarms37_H5_cap_pct']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
