#!/usr/bin/env python3
"""
Wave 2 Pilot P91 — W2-07: Zero-Confounder Architectural Double-Dissociation on MetaWorld MT50 (Pi0, No adaRMS)
==============================================================================================================
Strict FP32, zero-privilege, paired-CRN closed-loop causal dissection of official 3.3B Pi0 (NO 37-layer adaRMS)
parent-child triplets on the EXACT SAME MetaWorld MT50 benchmark & dual RL algorithms as P90 (Pi0.5):
  - SFT      : RLinf/RLinf-Pi0-MetaWorld-SFT         (official RLinf ~50.8%)
  - FlowSDE  : RLinf/RLinf-Pi0-MetaWorld-RL-FlowSDE  (official RLinf ~78.1%, +27.3 pp)
  - FlowNoise: RLinf/RLinf-Pi0-MetaWorld-RL-FlowNoise

Architectural Contrast vs P90 (Zero-Confounder Double Dissociation):
  - Same benchmark (MetaWorld MT50), same 50x2=100 paired CRN episodes, same byte-identical norm_stats.json,
    same strictly frozen VLM (129/129 tensors max_abs_diff == 0.0 for BOTH FlowSDE and FlowNoise),
    same RL algorithms (FlowSDE & FlowNoise).
  - ONLY architectural difference: Pi0 removes 37-layer adaRMS conditioning and injects timestep via
    `action_time_mlp` (concat([action_emb, time_emb])) + `state_proj` + 1D RMSNorms.
  - Weight-update energy phase transition already verified at 0-GPU:
      Pi0.5 (with adaRMS): TimeMod = 95.63% / 95.46% vs Attn+MLP = 4.33% / 4.50%
      Pi0   (no adaRMS)  : TimeMod =  8.80% /  7.91% vs Attn+MLP = 90.97% / 91.92%  (86.8 pp flip!)

Built-in SAC Forensic Redlines (100% enforced in code, 1:1 aligned with P90):
  1. Redline 1 (Pi0 Time/Action Subspace & Effective-Rank Audit):
     Splits `action_time_mlp_in.weight` into `action_half [:, :1024]` vs `time_half [:, 1024:]`, computes
     5-step / 10-step / 100-step sinusoidal H_sin capture ratios, plus SVD effective ranks (r50/r90/r99)
     of expert attention/MLP deltas and cross-algorithm FlowSDE vs FlowNoise cosine similarity.
  2. Redline 2 (Cryptographic Lineage Assertion + Gate A >= +15.0 pp Power Gate):
     - Hard-asserts identical `norm_stats.json` SHA-256 across SFT == FlowSDE == FlowNoise.
     - Hard-asserts `max_abs_diff == 0.0` across all >=100 frozen VLM attention/MLP tensors for BOTH
       (SFT, FlowSDE) and (SFT, FlowNoise).
     - Filters critic/noise heads (`value_head.*`, `noise_head.*`) with zero illegal missing/unexpected keys.
     - Gate A runs SFT vs FlowSDE vs FlowNoise on paired CRN MT50 (50 tasks x 2 trials = 100 pairs).
       If max(delta_sde, delta_noise) < +15.0 pp (both pooled & 4-tier macro) or min(p) >= 0.02, exits early.
  3. Redline 3 (Veto-1 Zero-Parameter Noise/Step Controls):
     - Evaluates `sft_zero_noise_t0` (tau=0, K=5), `sft_low_noise_t03` (tau=0.3, K=5), and
       `sft_nfe2_zero` (tau=0, K=2) head-to-head against all causal weight grafts.
  4. Redline 4 (Strict FP32 + Atomic BOM-Free UTF-8 JSON Checkpointing + Resume + Calibration Mode).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import random
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import gymnasium as gym
import metaworld
import numpy as np
import sentencepiece as spm
import torch
from safetensors.torch import load_file as safetensors_load_file

from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.pi0.modeling_pi0 import (
    PI0Policy,
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    prepare_attention_masks_4d,
)

SFT_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi0_mw_sft"
SDE_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi0_mw_flowsde"
NOISE_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi0_mw_flownoise"
TOKENIZER_DEFAULT = "/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model"

EXTRA_HEAD_PREFIXES = ("value_head.", "noise_head.")
GEMMA_EXPERT_UNUSED_LM_HEAD = "paligemma_with_expert.gemma_expert.lm_head.weight"
MW_CAM2_POS = [0.75, 0.075, 0.7]


def _register_metaworld_once() -> None:
    if not getattr(metaworld, "_has_registered_mw_envs", False):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Overriding environment.*already in registry.*")
            metaworld.register_mw_envs()
        metaworld._has_registered_mw_envs = True


def _atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    numer = sum(math.comb(n, i) for i in range(k + 1))
    return float(min(1.0, 2.0 * numer / float(1 << n)))


def _classify_key(k: str) -> str:
    if "time_mlp" in k:
        return "1_time_mlp"
    if "gemma_expert" in k and ("layernorm" in k or ".model.norm." in k):
        return "2_expert_rmsnorm"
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


def _load_safetensors_dir(ckpt_dir: pathlib.Path) -> Dict[str, torch.Tensor]:
    single = ckpt_dir / "model.safetensors"
    if single.exists():
        return safetensors_load_file(str(single), device="cpu")
    shards = sorted(ckpt_dir.glob("model-*-of-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No model.safetensors or shards found in {ckpt_dir}")
    merged: Dict[str, torch.Tensor] = {}
    for sh in shards:
        part = safetensors_load_file(str(sh), device="cpu")
        merged.update(part)
    return merged


def _normalize_actor_sd(ckpt_dir: pathlib.Path) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    raw_sd = _load_safetensors_dir(ckpt_dir)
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
    e = (s**2) / (s**2).sum().clamp(min=1e-12)
    c = torch.cumsum(e, dim=0)
    r50 = int((c < 0.50).sum().item()) + 1
    r90 = int((c < 0.90).sum().item()) + 1
    r99 = int((c < 0.99).sum().item()) + 1
    return {
        "top1_energy_pct": round(float(100.0 * e[0].item()), 2),
        "r50": r50,
        "r90": r90,
        "r99": r99,
        "dim": int(len(s)),
        "top10_sv": [round(float(x), 5) for x in s[:10].tolist()],
    }


def _subspace_capture_ratio(dw: torch.Tensor, H: torch.Tensor, rank_cap: int = 10) -> Dict[str, float]:
    _, s_h, vh_h = torch.linalg.svd(H.float(), full_matrices=False)
    keep = int((s_h > 1e-6 * s_h[0]).sum().item())
    keep = max(1, min(keep, rank_cap))
    V_h = vh_h[:keep, :].T
    proj = (dw.float() @ V_h) @ V_h.T
    total_e = float((dw.float() ** 2).sum().item())
    proj_e = float((proj**2).sum().item())
    rand_expected = float(keep / dw.shape[1])
    return {
        "basis_dim": keep,
        "captured_energy_pct": round(100.0 * proj_e / max(1e-12, total_e), 2),
        "random_subspace_expected_pct": round(100.0 * rand_expected, 3),
    }


def _audit_single_pair(
    pair_label: str,
    sft_dir: pathlib.Path,
    rl_dir: pathlib.Path,
    sft_sd: Dict[str, torch.Tensor],
    ns_sft: str,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    ns_rl = hashlib.sha256((rl_dir / "norm_stats.json").read_bytes()).hexdigest()
    assert ns_sft == ns_rl, f"[{pair_label}] norm_stats SHA mismatch: SFT={ns_sft} vs RL={ns_rl}"

    rl_sd, ignored_heads = _normalize_actor_sd(rl_dir)
    common_keys = sorted(set(sft_sd.keys()) & set(rl_sd.keys()))
    assert len(common_keys) == len(sft_sd) == len(rl_sd), (
        f"[{pair_label}] Actor key mismatch: common={len(common_keys)}, sft={len(sft_sd)}, rl={len(rl_sd)}"
    )

    vlm_max_abs = 0.0
    vlm_checked = 0
    group_stats: Dict[str, Dict[str, Any]] = {}
    deltas: Dict[str, torch.Tensor] = {}

    for k in common_keys:
        t1 = sft_sd[k]
        t2 = rl_sd[k]
        assert t1.shape == t2.shape, f"[{pair_label}] Shape mismatch on {k}: {t1.shape} vs {t2.shape}"
        dw = t2 - t1
        max_abs = float(dw.abs().max().item())
        d2 = float((dw**2).sum().item())
        n2 = float((t1**2).sum().item())
        g = _classify_key(k)
        if g == "8_vlm_attn_mlp":
            vlm_checked += 1
            if max_abs > vlm_max_abs:
                vlm_max_abs = max_abs
        if d2 > 0.0:
            deltas[k] = dw

        st = group_stats.setdefault(g, {"tensors": 0, "changed": 0, "params": 0, "l2_sq": 0.0, "base_l2_sq": 0.0})
        st["tensors"] += 1
        st["params"] += int(t1.numel())
        if max_abs > 1e-7:
            st["changed"] += 1
        st["l2_sq"] += d2
        st["base_l2_sq"] += n2

    assert vlm_checked >= 100 and vlm_max_abs == 0.0, (
        f"[{pair_label}] SAC REDLINE 2 LINEAGE ASSERTION FAILED: vlm_checked={vlm_checked}, vlm_max_abs={vlm_max_abs}"
    )

    total_l2_sq = sum(v["l2_sq"] for v in group_stats.values())
    expert_groups = {
        "1_time_mlp",
        "2_expert_rmsnorm",
        "3_expert_attn",
        "4_expert_mlp",
        "5_action_proj",
        "5b_state_proj",
    }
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

    # SAC Redline 1 (Pi0 adaptation): action_time_mlp_in concatenates [action_emb (0:1024), time_emb (1024:2048)]
    dw_at_in = deltas["action_time_mlp_in.weight"]
    half_dim = int(dw_at_in.shape[1] // 2)
    dw_action_half = dw_at_in[:, :half_dim]
    dw_time_half = dw_at_in[:, half_dim:]
    e_action_half = float((dw_action_half**2).sum().item())
    e_time_half = float((dw_time_half**2).sum().item())

    t5 = torch.tensor([1.0 - step / 5.0 for step in range(5)], dtype=torch.float32)
    t10 = torch.tensor([1.0 - step / 10.0 for step in range(10)], dtype=torch.float32)
    t100 = torch.linspace(0.01, 1.0, 100, dtype=torch.float32)
    H_sin5 = create_sinusoidal_pos_embedding(t5, half_dim, min_period=4e-3, max_period=4.0, device=torch.device("cpu")).float()
    H_sin10 = create_sinusoidal_pos_embedding(t10, half_dim, min_period=4e-3, max_period=4.0, device=torch.device("cpu")).float()
    H_sin100 = create_sinusoidal_pos_embedding(t100, half_dim, min_period=4e-3, max_period=4.0, device=torch.device("cpu")).float()

    svd_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    attn_r90, mlp_r90 = [], []
    for k, dw in deltas.items():
        if dw.ndim != 2:
            continue
        g = _classify_key(k)
        if g == "3_expert_attn":
            attn_r90.append(_effective_ranks(torch.linalg.svdvals(dw.to(svd_dev, dtype=torch.float32)).cpu())["r90"])
        elif g == "4_expert_mlp":
            mlp_r90.append(_effective_ranks(torch.linalg.svdvals(dw.to(svd_dev, dtype=torch.float32)).cpu())["r90"])

    pi0_subspace_audit: Dict[str, Any] = {
        "action_time_mlp_in_action_half_energy_pct": round(100.0 * e_action_half / max(1e-12, e_action_half + e_time_half), 2),
        "action_time_mlp_in_time_half_energy_pct": round(100.0 * e_time_half / max(1e-12, e_action_half + e_time_half), 2),
        "H_sin_5step": _effective_ranks(torch.linalg.svdvals(H_sin5)),
        "alignment_time_half_vs_H_sin_5": _subspace_capture_ratio(dw_time_half, H_sin5, rank_cap=5),
        "alignment_time_half_vs_H_sin_10": _subspace_capture_ratio(dw_time_half, H_sin10, rank_cap=10),
        "alignment_time_half_vs_H_sin_100": _subspace_capture_ratio(dw_time_half, H_sin100, rank_cap=16),
        "action_time_mlp_out_rank": _effective_ranks(
            torch.linalg.svdvals(deltas["action_time_mlp_out.weight"].to(svd_dev, dtype=torch.float32)).cpu()
        ),
        "expert_attn_2d_count": len(attn_r90),
        "expert_attn_mean_r90": round(float(np.mean(attn_r90)), 2) if attn_r90 else 0.0,
        "expert_mlp_2d_count": len(mlp_r90),
        "expert_mlp_mean_r90": round(float(np.mean(mlp_r90)), 2) if mlp_r90 else 0.0,
    }

    del rl_sd
    gc.collect()

    audit = {
        "pair_label": pair_label,
        "architecture": "pi0_no_adarms",
        "norm_stats_sha256": ns_sft,
        "ignored_extra_heads": ignored_heads,
        "lineage_vlm_tensors_checked": vlm_checked,
        "lineage_vlm_max_abs_diff": vlm_max_abs,
        "lineage_verified_parent_child": True,
        "total_params": total_params,
        "total_l2_sq": round(total_l2_sq, 5),
        "expert_l2_sq": round(expert_l2_sq, 5),
        "group_stats": group_stats,
        "pi0_subspace_audit": pi0_subspace_audit,
    }
    return audit, deltas


def run_dual_zero_gpu_audit(
    sft_dir: pathlib.Path,
    sde_dir: pathlib.Path,
    noise_dir: pathlib.Path,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    ns_sft = hashlib.sha256((sft_dir / "norm_stats.json").read_bytes()).hexdigest()
    sft_sd, sft_ignored = _normalize_actor_sd(sft_dir)

    audit_sde, deltas_sde = _audit_single_pair("MetaWorld_Pi0_FlowSDE", sft_dir, sde_dir, sft_sd, ns_sft)
    audit_noise, deltas_noise = _audit_single_pair("MetaWorld_Pi0_FlowNoise", sft_dir, noise_dir, sft_sd, ns_sft)

    cross_cos: Dict[str, Any] = {}
    all_keys = sorted(set(deltas_sde.keys()) | set(deltas_noise.keys()))
    by_group: Dict[str, Tuple[float, float, float]] = {}
    for k in all_keys:
        g = _classify_key(k)
        a = deltas_sde.get(k)
        b = deltas_noise.get(k)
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
        cross_cos[g] = {
            "cosine_sde_vs_noise": round(dot / denom, 4) if denom > 1e-12 else 0.0,
            "sde_l2": round(math.sqrt(na), 4),
            "noise_l2": round(math.sqrt(nb), 4),
        }

    bundle = {
        "norm_stats_sha256": ns_sft,
        "sft_ignored_heads": sft_ignored,
        "flowsde_audit": audit_sde,
        "flownoise_audit": audit_noise,
        "cross_algorithm_delta_alignment": cross_cos,
    }
    return bundle, sft_sd, deltas_sde, deltas_noise


class RLinfPi0MetaWorldFP32Engine:
    """Strict FP32 Pi0 (no adaRMS) engine aligned verbatim with official RLinf `pi0_metaworld`."""

    def __init__(
        self,
        ckpt_dir: str,
        tokenizer_path: str = TOKENIZER_DEFAULT,
        resize_size: int = 224,
        action_horizon: int = 5,
        num_steps: int = 5,
        max_token_len: int = 48,
        norm_mode: str = "mean_std",
        device: str = "cuda",
    ) -> None:
        self.ckpt_dir = pathlib.Path(ckpt_dir)
        self.resize_size = int(resize_size)
        self.action_horizon = int(action_horizon)
        self.num_steps = int(num_steps)
        self.max_token_len = int(max_token_len)
        self.norm_mode = str(norm_mode)
        self.device = torch.device(device)

        cfg = PI0Config(
            paligemma_variant="gemma_2b",
            action_expert_variant="gemma_300m",
            chunk_size=self.action_horizon,
            n_action_steps=self.action_horizon,
            max_state_dim=32,
            max_action_dim=32,
            num_inference_steps=self.num_steps,
            tokenizer_max_length=self.max_token_len,
            device=str(self.device),
            dtype="float32",
        )
        self.policy = PI0Policy(cfg)

        actor_sd, ignored_heads = _normalize_actor_sd(self.ckpt_dir)
        model_keys = set(self.policy.model.state_dict().keys())
        missing_before = sorted(model_keys - set(actor_sd.keys()))
        unexpected_before = sorted(set(actor_sd.keys()) - model_keys)
        illegal_missing = [k for k in missing_before if k != GEMMA_EXPERT_UNUSED_LM_HEAD]
        illegal_unexpected = [k for k in unexpected_before if k != GEMMA_EXPERT_UNUSED_LM_HEAD]
        if illegal_missing or illegal_unexpected:
            raise RuntimeError(
                f"Forensic key mismatch for {ckpt_dir}: "
                f"illegal_missing={illegal_missing[:10]} (n={len(illegal_missing)}), "
                f"illegal_unexpected={illegal_unexpected[:10]} (n={len(illegal_unexpected)})"
            )

        load_sd = {k: v for k, v in actor_sd.items() if k in model_keys}
        self.policy.model.load_state_dict(load_sd, strict=False)
        self.policy.to(device=self.device, dtype=torch.float32).eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)
            assert p.dtype == torch.float32, f"Non-FP32 parameter detected: {p.dtype}"

        del actor_sd, load_sd
        gc.collect()

        self.model = self.policy.model
        self.model.config.chunk_size = self.action_horizon
        self.state_dim = 4
        self.max_state_dim = 32
        self.action_dim = 4
        self.max_action_dim = 32
        self._sp = spm.SentencePieceProcessor(model_file=tokenizer_path)

        ns_bytes = (self.ckpt_dir / "norm_stats.json").read_bytes()
        self.norm_stats_sha256 = hashlib.sha256(ns_bytes).hexdigest()
        ns = json.loads(ns_bytes.decode("utf-8"))["norm_stats"]
        self._state_mean = torch.tensor(ns["state"]["mean"][: self.state_dim], dtype=torch.float32, device=self.device)
        self._state_std = torch.tensor(ns["state"]["std"][: self.state_dim], dtype=torch.float32, device=self.device)
        self._state_q01 = torch.tensor(ns["state"]["q01"][: self.state_dim], dtype=torch.float32, device=self.device)
        self._state_q99 = torch.tensor(ns["state"]["q99"][: self.state_dim], dtype=torch.float32, device=self.device)

        self._act_mean = torch.tensor(ns["actions"]["mean"][: self.action_dim], dtype=torch.float32, device=self.device)
        self._act_std = torch.tensor(ns["actions"]["std"][: self.action_dim], dtype=torch.float32, device=self.device)
        self._act_q01 = torch.tensor(ns["actions"]["q01"][: self.action_dim], dtype=torch.float32, device=self.device)
        self._act_q99 = torch.tensor(ns["actions"]["q99"][: self.action_dim], dtype=torch.float32, device=self.device)
        self.ignored_heads = ignored_heads

    def _tokenize_openpi(self, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        toks = list(self._sp.encode(cleaned, add_bos=True)) + list(self._sp.encode("\n"))
        n = len(toks)
        if n < self.max_token_len:
            mask = [True] * n + [False] * (self.max_token_len - n)
            toks = toks + [0] * (self.max_token_len - n)
        else:
            toks = toks[: self.max_token_len]
            mask = [True] * self.max_token_len
        return (
            torch.tensor([toks], dtype=torch.long, device=self.device),
            torch.tensor([mask], dtype=torch.bool, device=self.device),
        )

    def _encode_state(self, state_vec: np.ndarray) -> torch.Tensor:
        s4 = torch.tensor(
            np.asarray(state_vec[: self.state_dim], dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        if self.norm_mode == "mean_std":
            s_norm = (s4 - self._state_mean) / (self._state_std + 1e-6)
        elif self.norm_mode == "quantile":
            s_norm = (s4 - self._state_q01) / (self._state_q99 - self._state_q01 + 1e-6) * 2.0 - 1.0
        else:
            raise ValueError(f"Unsupported norm_mode: {self.norm_mode}")
        out = torch.zeros((1, self.max_state_dim), dtype=torch.float32, device=self.device)
        out[0, : self.state_dim] = s_norm
        return out

    @torch.no_grad()
    def infer_chunk(
        self,
        img_hwc: np.ndarray,
        state_vec: np.ndarray,
        prompt: str,
        step_seed: int,
        noise_scale: float = 1.0,
        num_steps: Optional[int] = None,
    ) -> np.ndarray:
        k_steps = int(self.num_steps if num_steps is None else num_steps)
        rsz = self.resize_size
        img = cv2.resize(img_hwc, (rsz, rsz), interpolation=cv2.INTER_LINEAR)

        t_img = (
            torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)
            / 255.0
            * 2.0
            - 1.0
        )
        # Official RLinf MetaworldInputs: ONLY base_0_rgb is active; left & right wrist cams are zero-padded & masked False
        t_pad = torch.ones_like(t_img) * -1.0
        images = [t_img, t_pad, t_pad]
        img_masks = [
            torch.ones(1, dtype=torch.bool, device=self.device),
            torch.zeros(1, dtype=torch.bool, device=self.device),
            torch.zeros(1, dtype=torch.bool, device=self.device),
        ]
        lang_tokens, lang_masks = self._tokenize_openpi(prompt)
        state_32 = self._encode_state(state_vec)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att4d = prepare_attention_masks_4d(att2d)
        self.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv = self.model.paligemma_with_expert.forward(
            attention_mask=att4d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        if noise_scale == 0.0:
            x = torch.zeros((1, self.action_horizon, self.max_action_dim), device=self.device, dtype=torch.float32)
        else:
            g = torch.Generator(device=self.device).manual_seed(int(step_seed))
            x = (
                torch.randn(
                    (1, self.action_horizon, self.max_action_dim),
                    generator=g,
                    device=self.device,
                    dtype=torch.float32,
                )
                * float(noise_scale)
            )

        dt = -1.0 / float(k_steps)
        for step in range(k_steps):
            t_tensor = torch.full((1,), 1.0 + step * dt, dtype=torch.float32, device=self.device)
            v = self.model.denoise_step(
                state=state_32,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=pkv,
                x_t=x,
                timestep=t_tensor,
            )
            x = x + dt * v

        sliced = x[:, :, : self.action_dim]
        if self.norm_mode == "mean_std":
            unnorm = sliced * (self._act_std + 1e-6) + self._act_mean
        elif self.norm_mode == "quantile":
            unnorm = (sliced + 1.0) / 2.0 * (self._act_q99 - self._act_q01 + 1e-6) + self._act_q01
        else:
            raise ValueError(f"Unsupported norm_mode: {self.norm_mode}")
        return unnorm[0].detach().cpu().numpy().astype(np.float32)


def _svd_truncate_delta(dw: torch.Tensor, rank: int) -> torch.Tensor:
    if dw.ndim != 2 or min(dw.shape) <= rank:
        return dw.clone()
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    u, s, vh = torch.linalg.svd(dw.to(device=dev, dtype=torch.float32), full_matrices=False)
    return ((u[:, :rank] * s[:rank]) @ vh[:rank, :]).cpu()


def _build_all_grafts(
    deltas_sde: Dict[str, torch.Tensor],
    deltas_noise: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], Dict[str, Any]]:
    def _split(deltas: Dict[str, torch.Tensor]) -> Tuple[set, set, set, set, set]:
        tm = {k for k in deltas if _classify_key(k) in {"1_time_mlp", "2_expert_rmsnorm", "5b_state_proj"}}
        am = {k for k in deltas if _classify_key(k) in {"3_expert_attn", "4_expert_mlp", "5_action_proj"}}
        attn = {k for k in deltas if _classify_key(k) == "3_expert_attn"}
        mlp = {k for k in deltas if _classify_key(k) == "4_expert_mlp"}
        vl = {k for k in deltas if _classify_key(k) in {"6_vision_tower", "7_vlm_layernorm", "9_other"}}
        return tm, am, attn, mlp, vl

    def _eff_params(deltas: Dict[str, torch.Tensor], keys: set, rank: int) -> int:
        return int(
            sum(
                (deltas[k].shape[0] + deltas[k].shape[1]) * min(rank, min(deltas[k].shape))
                if deltas[k].ndim == 2
                else deltas[k].numel()
                for k in keys
            )
        )

    sde_tm, sde_am, sde_attn, sde_mlp, sde_vl = _split(deltas_sde)
    n_tm, n_am, _, _, _ = _split(deltas_noise)

    sde_am_r8 = {k: _svd_truncate_delta(deltas_sde[k], 8) for k in sde_am}
    sde_am_r16 = {k: _svd_truncate_delta(deltas_sde[k], 16) for k in sde_am}
    n_am_r8 = {k: _svd_truncate_delta(deltas_noise[k], 8) for k in n_am}

    meta = {
        "sde_timemod_keys": len(sde_tm),
        "sde_attn_mlp_keys": len(sde_am),
        "sde_attn_keys": len(sde_attn),
        "sde_mlp_keys": len(sde_mlp),
        "sde_vlm_other_keys": len(sde_vl),
        "sde_attn_mlp_r8_eff_params": _eff_params(deltas_sde, sde_am, 8),
        "sde_attn_mlp_r16_eff_params": _eff_params(deltas_sde, sde_am, 16),
        "noise_timemod_keys": len(n_tm),
        "noise_attn_mlp_keys": len(n_am),
        "noise_attn_mlp_r8_eff_params": _eff_params(deltas_noise, n_am, 8),
    }
    print(
        f"[GRAFT CACHE] SDE(tm+st+ln={len(sde_tm)}, am+act={len(sde_am)}, attn={len(sde_attn)}, mlp={len(sde_mlp)}, "
        f"am_r8={meta['sde_attn_mlp_r8_eff_params']/1e6:.2f}M, am_r16={meta['sde_attn_mlp_r16_eff_params']/1e6:.2f}M) | "
        f"Noise(tm+st+ln={len(n_tm)}, am+act={len(n_am)}, am_r8={meta['noise_attn_mlp_r8_eff_params']/1e6:.2f}M)",
        flush=True,
    )

    grafts: Dict[str, Dict[str, torch.Tensor]] = {
        # Gate A anchors
        "sft": {},
        "flowsde_full": deltas_sde,
        "flownoise_full": deltas_noise,
        # SAC Redline 3 Veto-1 noise controls (1:1 aligned with P90)
        "sft_zero_noise_t0": {},
        "sft_low_noise_t03": {},
        "sft_nfe2_zero": {},
        # FlowSDE causal grafts (Pi0 double-dissociation suite)
        "sde_timemod_only": {k: deltas_sde[k] for k in sde_tm},
        "sde_anti_timemod": {k: v for k, v in deltas_sde.items() if k not in sde_tm},
        "sde_attn_mlp_only": {k: deltas_sde[k] for k in sde_am},
        "sde_attn_only": {k: deltas_sde[k] for k in sde_attn},
        "sde_mlp_only": {k: deltas_sde[k] for k in sde_mlp},
        "sde_attn_mlp_rank8": sde_am_r8,
        "sde_attn_mlp_rank16": sde_am_r16,
        "sde_vlm_ln_vis_only": {k: deltas_sde[k] for k in sde_vl},
        "sde_uniform_alpha05": {k: 0.5 * v for k, v in deltas_sde.items()},
        # FlowNoise independent cross-algorithm causal replication
        "noise_timemod_only": {k: deltas_noise[k] for k in n_tm},
        "noise_anti_timemod": {k: v for k, v in deltas_noise.items() if k not in n_tm},
        "noise_attn_mlp_only": {k: deltas_noise[k] for k in n_am},
        "noise_attn_mlp_rank8": n_am_r8,
    }
    return grafts, meta


@torch.no_grad()
def apply_graft_inplace(
    engine: RLinfPi0MetaWorldFP32Engine,
    sft_sd: Dict[str, torch.Tensor],
    delta_subset: Dict[str, torch.Tensor],
) -> None:
    params = dict(engine.model.named_parameters())
    applied = 0
    for k, p in params.items():
        if k not in sft_sd:
            continue
        base = sft_sd[k]
        if k in delta_subset:
            val = (base + delta_subset[k]).to(device=p.device, dtype=torch.float32)
            applied += 1
        else:
            val = base.to(device=p.device, dtype=torch.float32)
        p.copy_(val)
        assert p.dtype == torch.float32, f"Non-FP32 param after graft: {k}"
    expected = sum(1 for k in delta_subset if k in params)
    skipped_unloaded = [k for k in delta_subset if k not in params]
    illegal_skipped = [
        k
        for k in skipped_unloaded
        if k not in {
            GEMMA_EXPERT_UNUSED_LM_HEAD,
            "paligemma_with_expert.paligemma.lm_head.weight",
            "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
        }
    ]
    assert applied == expected and not illegal_skipped, (
        f"Graft key mismatch: applied={applied}, expected={expected}, illegal_skipped={illegal_skipped[:10]}"
    )


def _method_infer_kwargs(method_name: str, base_num_steps: int) -> Dict[str, Any]:
    if method_name == "sft_zero_noise_t0":
        return {"noise_scale": 0.0, "num_steps": base_num_steps}
    if method_name == "sft_low_noise_t03":
        return {"noise_scale": 0.3, "num_steps": base_num_steps}
    if method_name == "sft_nfe2_zero":
        return {"noise_scale": 0.0, "num_steps": 2}
    return {"noise_scale": 1.0, "num_steps": base_num_steps}


def _find_task_wrapper(env: gym.Env) -> Any:
    cur: Any = env
    while cur is not None:
        if hasattr(cur, "tasks") and hasattr(cur, "sample_tasks_on_reset"):
            return cur
        cur = getattr(cur, "env", None)
    return None


def _make_mw_env(env_name: str, make_seed: int = 0) -> gym.Env:
    _register_metaworld_once()
    random.seed(int(make_seed))
    np.random.seed(int(make_seed))
    env = gym.make(
        "Meta-World/MT1",
        env_name=env_name,
        render_mode="rgb_array",
        camera_id=2,
        disable_env_checker=True,
        seed=int(make_seed),
    )
    env.unwrapped.model.cam_pos[2] = MW_CAM2_POS
    assert np.allclose(env.unwrapped.model.cam_pos[2], MW_CAM2_POS, atol=1e-6), (
        f"Failed to set cam_pos[2] for {env_name}: got {env.unwrapped.model.cam_pos[2]}"
    )
    tw = _find_task_wrapper(env)
    if tw is not None:
        tw.sample_tasks_on_reset = False
    return env


def _reset_mw_crn(
    env: gym.Env,
    trial_id: int,
    ep_seed: int,
) -> np.ndarray:
    """Bit-exact CRN reset: selects deterministic MT1 task[trial_id] and runs 15 dummy settle steps."""
    random.seed(int(ep_seed))
    np.random.seed(int(ep_seed))
    tw = _find_task_wrapper(env)
    assert tw is not None and len(tw.tasks) > 0, "RandomTaskSelectWrapper with tasks not found"
    tw.sample_tasks_on_reset = False
    task_obj = tw.tasks[int(trial_id) % len(tw.tasks)]
    env.unwrapped.set_task(task_obj)
    obs, _ = env.reset(seed=int(ep_seed))
    dummy_action = np.zeros(4, dtype=np.float32)
    for _ in range(15):
        obs, _, _, _, _ = env.step(dummy_action)
    return np.asarray(obs, dtype=np.float64)


def eval_metaworld_method(
    engine: RLinfPi0MetaWorldFP32Engine,
    method_name: str,
    task_list: List[str],
    task_descriptions: Dict[str, str],
    difficulty_to_tasks: Dict[str, List[str]],
    trials_per_task: int,
    max_steps: int,
    replan_steps: int,
    seed: int,
) -> Dict[str, Any]:
    ikw = _method_infer_kwargs(method_name, base_num_steps=engine.num_steps)
    episodes: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for env_name in task_list:
        prompt = task_descriptions[env_name]
        mk_seed = stable_seed(seed, "mw_make", env_name)
        env = _make_mw_env(env_name, make_seed=mk_seed)
        for trial_id in range(trials_per_task):
            ep_seed = stable_seed(seed, "mw_reset", env_name, trial_id)
            obs = _reset_mw_crn(env, trial_id=trial_id, ep_seed=ep_seed)

            success = False
            steps = 0
            chunk: Optional[np.ndarray] = None
            ptr = 0
            replan_idx = 0

            while steps < max_steps:
                if chunk is None or ptr >= replan_steps:
                    img = np.ascontiguousarray(env.render()[::-1, ::-1])
                    step_seed = stable_seed(seed, "flow_noise", env_name, trial_id, replan_idx)
                    chunk = engine.infer_chunk(
                        img_hwc=img,
                        state_vec=np.asarray(obs, dtype=np.float32)[:4],
                        prompt=prompt,
                        step_seed=step_seed,
                        **ikw,
                    )
                    ptr = 0
                    replan_idx += 1

                act = chunk[ptr]
                ptr += 1
                obs, _, terminated, truncated, info = env.step(act)
                steps += 1
                if bool(info.get("success", 0)):
                    success = True
                    break
                if terminated or truncated:
                    break

            episodes.append(
                {
                    "ep_key": f"{env_name}|e{trial_id:02d}",
                    "env_name": env_name,
                    "trial_id": trial_id,
                    "ep_seed": ep_seed,
                    "success": bool(success),
                    "steps": int(steps),
                }
            )
        env.close()

    n_ok = sum(1 for e in episodes if e["success"])
    n_tot = len(episodes)
    pooled_sr = 100.0 * n_ok / max(1, n_tot)

    per_task: Dict[str, List[int]] = {}
    for e in episodes:
        per_task.setdefault(e["env_name"], []).append(int(e["success"]))
    per_task_sr = {k: 100.0 * sum(v) / len(v) for k, v in per_task.items()}

    tier_srs: Dict[str, float] = {}
    for tier, tnames in difficulty_to_tasks.items():
        vals = [per_task_sr[t] for t in tnames if t in per_task_sr]
        if vals:
            tier_srs[tier] = round(float(np.mean(vals)), 2)
    macro_sr = round(float(np.mean(list(tier_srs.values()))), 2) if tier_srs else round(pooled_sr, 2)
    elapsed = time.perf_counter() - t0
    print(
        f"  [{method_name:24s}] Pooled={pooled_sr:5.1f}% ({n_ok:3d}/{n_tot}) | "
        f"Macro4={macro_sr:5.1f}% | E={tier_srs.get('easy', 0):4.1f} M={tier_srs.get('medium', 0):4.1f} "
        f"H={tier_srs.get('hard', 0):4.1f} VH={tier_srs.get('very_hard', 0):4.1f} | {elapsed:5.1f}s",
        flush=True,
    )
    return {
        "method": method_name,
        "n_success": n_ok,
        "n_total": n_tot,
        "pooled_sr_pct": round(pooled_sr, 2),
        "macro4_sr_pct": macro_sr,
        "tier_sr_pct": tier_srs,
        "elapsed_s": round(elapsed, 2),
        "episodes": episodes,
    }


def _paired_compare(res_cur: Dict[str, Any], res_ref: Dict[str, Any]) -> Dict[str, Any]:
    ref_map = {e["ep_key"]: bool(e["success"]) for e in res_ref["episodes"]}
    cur_map = {e["ep_key"]: bool(e["success"]) for e in res_cur["episodes"]}
    keys = sorted(set(ref_map.keys()) & set(cur_map.keys()))
    n10 = sum(1 for k in keys if cur_map[k] and not ref_map[k])
    n01 = sum(1 for k in keys if (not cur_map[k]) and ref_map[k])
    return {
        "n_pairs": len(keys),
        "delta_pooled_pp": round(res_cur["pooled_sr_pct"] - res_ref["pooled_sr_pct"], 2),
        "delta_macro4_pp": round(res_cur["macro4_sr_pct"] - res_ref["macro4_sr_pct"], 2),
        "wins": n10,
        "losses": n01,
        "mcnemar_p": round(exact_mcnemar_two_sided(n10, n01), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P91 W2-07 MetaWorld MT50 Pi0 (No adaRMS) Dual-Algorithm Double-Dissociation Pilot"
    )
    parser.add_argument("--sft_dir", type=str, default=SFT_DEFAULT)
    parser.add_argument("--sde_dir", type=str, default=SDE_DEFAULT)
    parser.add_argument("--noise_dir", type=str, default=NOISE_DEFAULT)
    parser.add_argument("--tokenizer_path", type=str, default=TOKENIZER_DEFAULT)
    parser.add_argument(
        "--mw_config_json",
        type=str,
        default=str(pathlib.Path(__file__).resolve().parent / "metaworld_config.json"),
    )
    parser.add_argument(
        "--out_json",
        type=str,
        default="/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/results/p91_pi0_mw_rl_anatomy.json",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trials_per_task", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--replan_steps", type=int, default=5)
    parser.add_argument("--num_steps", type=int, default=5)
    parser.add_argument("--max_token_len", type=int, default=48)
    parser.add_argument("--norm_mode", type=str, default="mean_std", choices=["mean_std", "quantile"])
    parser.add_argument("--gate_a_min_gap_pp", type=float, default=15.0)
    parser.add_argument("--audit_only", action="store_true")
    parser.add_argument("--calibrate_only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_path = pathlib.Path(args.out_json)
    mw_cfg = json.loads(pathlib.Path(args.mw_config_json).read_text(encoding="utf-8"))
    task_descriptions: Dict[str, str] = mw_cfg["TASK_DESCRIPTIONS"]
    difficulty_to_tasks: Dict[str, List[str]] = mw_cfg["DIFFICULTY_TO_TASKS"]
    all_50_tasks = list(task_descriptions.keys())
    assert len(all_50_tasks) == 50, f"Expected 50 MT50 tasks, got {len(all_50_tasks)}"

    print("=== [STAGE 0] 0-GPU Dual-Algorithm Forensic Audit (Pi0 No-adaRMS, SAC Redlines 1 & 2) ===", flush=True)
    t_aud = time.perf_counter()
    audit_bundle, sft_sd, deltas_sde, deltas_noise = run_dual_zero_gpu_audit(
        pathlib.Path(args.sft_dir),
        pathlib.Path(args.sde_dir),
        pathlib.Path(args.noise_dir),
    )
    print(
        f"  0-GPU Audit PASSED in {time.perf_counter() - t_aud:.1f}s | norm_stats SHA={audit_bundle['norm_stats_sha256'][:16]}",
        flush=True,
    )
    for label, au in [("FlowSDE", audit_bundle["flowsde_audit"]), ("FlowNoise", audit_bundle["flownoise_audit"])]:
        gs = au["group_stats"]
        tm_exp = gs.get("1_time_mlp", {}).get("energy_share_expert_pct", 0.0) + gs.get("2_expert_rmsnorm", {}).get(
            "energy_share_expert_pct", 0.0
        )
        st_exp = gs.get("5b_state_proj", {}).get("energy_share_expert_pct", 0.0)
        am_exp = (
            gs.get("3_expert_attn", {}).get("energy_share_expert_pct", 0.0)
            + gs.get("4_expert_mlp", {}).get("energy_share_expert_pct", 0.0)
            + gs.get("5_action_proj", {}).get("energy_share_expert_pct", 0.0)
        )
        psa = au["pi0_subspace_audit"]
        print(
            f"  [{label:9s}] VLM max_abs={au['lineage_vlm_max_abs_diff']} ({au['lineage_vlm_tensors_checked']} tensors) | "
            f"TimeMod+LN={tm_exp:.2f}% StateProj={st_exp:.2f}% Attn+MLP+Act={am_exp:.2f}% | "
            f"at_mlp_in(time_half={psa['action_time_mlp_in_time_half_energy_pct']}%, "
            f"H5_cap={psa['alignment_time_half_vs_H_sin_5']['captured_energy_pct']}%) | "
            f"r90(attn={psa['expert_attn_mean_r90']}, mlp={psa['expert_mlp_mean_r90']})",
            flush=True,
        )
    print(
        "  [Cross-Algo Cosine SDE vs Noise]",
        {k: v["cosine_sde_vs_noise"] for k, v in audit_bundle["cross_algorithm_delta_alignment"].items()},
        flush=True,
    )

    payload: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["config"] = vars(args)
    payload["forensic_audit"] = audit_bundle
    payload.setdefault("results", {})
    payload.setdefault("comparisons", {})
    _atomic_write_json(out_path, payload)

    if args.audit_only:
        print("=== --audit_only COMPLETE ===", flush=True)
        return

    # SAC P0 Fix: Bit-exact RandomTaskSelectWrapper.tasks[trial_id] CRN check
    active_tasks = (
        difficulty_to_tasks["easy"][:3]
        + difficulty_to_tasks["medium"][:3]
        + difficulty_to_tasks["hard"][:3]
        + difficulty_to_tasks["very_hard"][:3]
        if args.calibrate_only
        else all_50_tasks
    )
    chk_task = active_tasks[0]
    chk_mk = stable_seed(args.seed, "mw_make", chk_task)
    chk_ep0 = stable_seed(args.seed, "mw_reset", chk_task, 0)
    chk_ep1 = stable_seed(args.seed, "mw_reset", chk_task, 1)

    e_a = _make_mw_env(chk_task, make_seed=chk_mk)
    o_a0 = _reset_mw_crn(e_a, trial_id=0, ep_seed=chk_ep0)
    o_a1 = _reset_mw_crn(e_a, trial_id=1, ep_seed=chk_ep1)
    test_img = e_a.render()
    e_a.close()

    e_b = _make_mw_env(chk_task, make_seed=chk_mk)
    o_b0 = _reset_mw_crn(e_b, trial_id=0, ep_seed=chk_ep0)
    o_b1 = _reset_mw_crn(e_b, trial_id=1, ep_seed=chk_ep1)
    e_b.close()

    crn_cross_inst_diff = max(float(np.max(np.abs(o_a0 - o_b0))), float(np.max(np.abs(o_a1 - o_b1))))
    div_trial_diff = float(np.max(np.abs(o_a0 - o_a1)))
    assert crn_cross_inst_diff == 0.0, f"MetaWorld cross-instance CRN FAILED: max_diff={crn_cross_inst_diff}"
    assert div_trial_diff > 1e-3, f"MetaWorld cross-trial diversity FAILED: trial0 vs trial1 diff={div_trial_diff}"
    print(
        f"  [ENV CRN CHECK] PASS (cross_instance_diff=0.0, trial0_vs_trial1_diff={div_trial_diff:.4f}, render_shape={test_img.shape})",
        flush=True,
    )

    engine = RLinfPi0MetaWorldFP32Engine(
        ckpt_dir=args.sft_dir,
        tokenizer_path=args.tokenizer_path,
        action_horizon=5,
        num_steps=args.num_steps,
        max_token_len=args.max_token_len,
        norm_mode=args.norm_mode,
        device="cuda",
    )

    if args.calibrate_only:
        cal_tasks = active_tasks
        print(
            f"=== [CALIBRATE ONLY] 12 stratified tasks x {args.trials_per_task} trials | norm={args.norm_mode} | max_steps={args.max_steps} ===",
            flush=True,
        )
        cal_res: Dict[str, Any] = {}
        for mname, ddict in [("sft", {}), ("flowsde_full", deltas_sde), ("flownoise_full", deltas_noise)]:
            apply_graft_inplace(engine, sft_sd, ddict)
            cal_res[mname] = eval_metaworld_method(
                engine=engine,
                method_name=mname,
                task_list=cal_tasks,
                task_descriptions=task_descriptions,
                difficulty_to_tasks=difficulty_to_tasks,
                trials_per_task=args.trials_per_task,
                max_steps=args.max_steps,
                replan_steps=args.replan_steps,
                seed=args.seed,
            )
        payload["calibration_smoke"] = {
            "tasks": cal_tasks,
            "sde_vs_sft": _paired_compare(cal_res["flowsde_full"], cal_res["sft"]),
            "noise_vs_sft": _paired_compare(cal_res["flownoise_full"], cal_res["sft"]),
            "summary": {k: {kk: vv for kk, vv in v.items() if kk != "episodes"} for k, v in cal_res.items()},
        }
        _atomic_write_json(out_path, payload)
        print(
            "CALIBRATION SUMMARY:",
            json.dumps(payload["calibration_smoke"]["sde_vs_sft"]),
            json.dumps(payload["calibration_smoke"]["noise_vs_sft"]),
            flush=True,
        )
        return

    grafts, graft_meta = _build_all_grafts(deltas_sde, deltas_noise)
    payload["graft_meta"] = graft_meta

    gate_a_methods = ["sft", "flowsde_full", "flownoise_full"]
    print(
        f"=== [GATE A] Official MT50 Paired CRN ({len(all_50_tasks)} tasks x {args.trials_per_task} = {len(all_50_tasks)*args.trials_per_task} eps) ===",
        flush=True,
    )
    for mname in gate_a_methods:
        if mname in payload["results"]:
            print(f"  [SKIP CACHED] {mname}: pooled={payload['results'][mname]['pooled_sr_pct']}%", flush=True)
            continue
        apply_graft_inplace(engine, sft_sd, grafts[mname])
        payload["results"][mname] = eval_metaworld_method(
            engine=engine,
            method_name=mname,
            task_list=all_50_tasks,
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            trials_per_task=args.trials_per_task,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
        )
        _atomic_write_json(out_path, payload)

    cmp_sde = _paired_compare(payload["results"]["flowsde_full"], payload["results"]["sft"])
    cmp_noise = _paired_compare(payload["results"]["flownoise_full"], payload["results"]["sft"])
    payload["gate_a"] = {
        "flowsde_vs_sft": cmp_sde,
        "flownoise_vs_sft": cmp_noise,
        "min_gap_pp": args.gate_a_min_gap_pp,
    }
    best_gap = max(
        cmp_sde["delta_pooled_pp"],
        cmp_sde["delta_macro4_pp"],
        cmp_noise["delta_pooled_pp"],
        cmp_noise["delta_macro4_pp"],
    )
    best_p = min(cmp_sde["mcnemar_p"], cmp_noise["mcnemar_p"])
    gate_a_pass = (best_gap >= args.gate_a_min_gap_pp) and (best_p < 0.02)
    payload["gate_a"]["passed"] = bool(gate_a_pass)
    print(
        f"=== [GATE A VERDICT] PASS={gate_a_pass} | SDE: pooled {cmp_sde['delta_pooled_pp']:+.1f}pp / macro {cmp_sde['delta_macro4_pp']:+.1f}pp (p={cmp_sde['mcnemar_p']}) | "
        f"Noise: pooled {cmp_noise['delta_pooled_pp']:+.1f}pp / macro {cmp_noise['delta_macro4_pp']:+.1f}pp (p={cmp_noise['mcnemar_p']}) ===",
        flush=True,
    )
    if not gate_a_pass:
        payload["verdict"] = "GATE_A_FAILED_LOW_POWER"
        _atomic_write_json(out_path, payload)
        return

    gate_b_methods = [
        # Redline 3 Veto-1 noise controls
        "sft_zero_noise_t0",
        "sft_low_noise_t03",
        "sft_nfe2_zero",
        # FlowSDE causal grafts
        "sde_timemod_only",
        "sde_anti_timemod",
        "sde_attn_mlp_only",
        "sde_attn_only",
        "sde_mlp_only",
        "sde_attn_mlp_rank8",
        "sde_attn_mlp_rank16",
        "sde_vlm_ln_vis_only",
        "sde_uniform_alpha05",
        # FlowNoise independent replication
        "noise_timemod_only",
        "noise_anti_timemod",
        "noise_attn_mlp_only",
        "noise_attn_mlp_rank8",
    ]
    print(f"=== [GATE B] Running {len(gate_b_methods)} Causal Grafting & Noise-Control Arms ===", flush=True)
    for mname in gate_b_methods:
        if mname in payload["results"]:
            print(f"  [SKIP CACHED] {mname}: pooled={payload['results'][mname]['pooled_sr_pct']}%", flush=True)
            continue
        apply_graft_inplace(engine, sft_sd, grafts[mname])
        payload["results"][mname] = eval_metaworld_method(
            engine=engine,
            method_name=mname,
            task_list=all_50_tasks,
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            trials_per_task=args.trials_per_task,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
        )
        _atomic_write_json(out_path, payload)

    sft_r = payload["results"]["sft"]
    sde_r = payload["results"]["flowsde_full"]
    noise_r = payload["results"]["flownoise_full"]
    sde_gap = max(1e-6, sde_r["pooled_sr_pct"] - sft_r["pooled_sr_pct"])
    noise_gap = max(1e-6, noise_r["pooled_sr_pct"] - sft_r["pooled_sr_pct"])

    summary_rows: List[Dict[str, Any]] = []
    for mname in gate_a_methods + gate_b_methods:
        r = payload["results"][mname]
        vs_sft = _paired_compare(r, sft_r)
        ref_rl = noise_r if mname.startswith("noise_") or mname == "flownoise_full" else sde_r
        ref_gap = noise_gap if ref_rl is noise_r else sde_gap
        vs_rl = _paired_compare(r, ref_rl)
        rec_pct = round(100.0 * (r["pooled_sr_pct"] - sft_r["pooled_sr_pct"]) / ref_gap, 1)
        summary_rows.append(
            {
                "method": mname,
                "pooled_sr_pct": r["pooled_sr_pct"],
                "macro4_sr_pct": r["macro4_sr_pct"],
                "tier_sr_pct": r["tier_sr_pct"],
                "recovery_of_rl_gain_pct": rec_pct,
                "vs_sft": vs_sft,
                "vs_full_rl": vs_rl,
            }
        )
    payload["summary_table"] = summary_rows

    r_sde_tm = (payload["results"]["sde_timemod_only"]["pooled_sr_pct"] - sft_r["pooled_sr_pct"]) / sde_gap
    r_sde_anti = (payload["results"]["sde_anti_timemod"]["pooled_sr_pct"] - sft_r["pooled_sr_pct"]) / sde_gap
    r_sde_am = (payload["results"]["sde_attn_mlp_only"]["pooled_sr_pct"] - sft_r["pooled_sr_pct"]) / sde_gap
    r_noise_tm = (payload["results"]["noise_timemod_only"]["pooled_sr_pct"] - sft_r["pooled_sr_pct"]) / noise_gap
    r_noise_anti = (payload["results"]["noise_anti_timemod"]["pooled_sr_pct"] - sft_r["pooled_sr_pct"]) / noise_gap
    r_noise_am = (payload["results"]["noise_attn_mlp_only"]["pooled_sr_pct"] - sft_r["pooled_sr_pct"]) / noise_gap

    if r_sde_am >= 0.70 and r_sde_anti >= 0.75 and r_sde_tm <= 0.35 and r_noise_am >= 0.70:
        verdict = "CASE_B_PI0_ATTNMLP_CORE_DOUBLE_DISSOCIATION"
    elif r_sde_tm >= 0.70 and r_sde_anti <= 0.35 and r_noise_tm >= 0.70:
        verdict = "CASE_A_PI0_TIMEMOD_CORE_EVEN_WITHOUT_ADARMS"
    elif (r_sde_tm >= 0.35 and r_sde_am >= 0.35) or (r_sde_tm < 0.70 and r_sde_am < 0.70):
        verdict = "CASE_C_PI0_SYNERGISTIC_OR_MIXED"
    else:
        verdict = "MIXED_CHECK_PER_ALGORITHM_TABLE"

    payload["verdict"] = verdict
    payload["causal_recovery_ratios"] = {
        "sde_timemod_only": round(100.0 * r_sde_tm, 1),
        "sde_anti_timemod": round(100.0 * r_sde_anti, 1),
        "sde_attn_mlp_only": round(100.0 * r_sde_am, 1),
        "noise_timemod_only": round(100.0 * r_noise_tm, 1),
        "noise_anti_timemod": round(100.0 * r_noise_anti, 1),
        "noise_attn_mlp_only": round(100.0 * r_noise_am, 1),
    }
    _atomic_write_json(out_path, payload)
    print(f"=== [P91 COMPLETE] VERDICT={verdict} | Recovery Ratios={payload['causal_recovery_ratios']} ===", flush=True)


if __name__ == "__main__":
    main()
