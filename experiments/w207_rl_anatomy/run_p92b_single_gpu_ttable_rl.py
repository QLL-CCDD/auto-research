#!/usr/bin/env python3
"""
Wave 2 Pilot P92B — W2-07: Single-GPU Strict-FP32 Online T-Table Flow-RL (568K = 0.0157%)
vs Same-Parameter Attn+MLP LoRA Flow-RL (~590K) on MetaWorld ML45-Train -> Blind ID + Zero-Shot OOD
====================================================================================================
Implements verbatim official RLinf Flow-SDE GRPO/PPO clipped surrogate policy optimization on a
SINGLE L40S 48GB GPU in strict `torch.float32` (zero FSDP, zero bf16/fp16, zero critic head).

100% Enforces ALL 5 SAC Forensic Redlines:
  1. Redline 1 (Step-0 Bit-Exact Isomorphism Assertion):
     Hard-asserts `max_abs_diff(adapter_step0_chunk, full_sft_chunk) == 0.0` for BOTH T-Table
     (`delta_T = 0`) and Attn+MLP LoRA (`B = 0`).
  2. Redline 2 (Zero Backbone Drift Hard Assertion):
     All 3.6B backbone weights (`VLM + expert_attn + expert_mlp + action_proj + time_mlp + adaRMS.dense`)
     stay `requires_grad_(False)` throughout training; post-training asserts `backbone_max_abs_diff == 0.0`.
  3. Redline 3 (Zero Train/Test Leakage Split — Official ML45 + Trial Split):
     - Online RL training strictly samples ONLY from `ML45["train"]` (45 tasks) with `trial_id >= 2`
       (`tw.tasks[2:50]`, asserting `trial_id >= 2` on every rollout!).
     - Blind evaluation runs strictly on:
         * Held-out ID: `ML45["train"]` `trial_id in {0, 1}` (n=90 CRN pairs, identical to P90!)
         * Zero-shot UNSEEN OOD: `ML45["test"]` 5 held-out tasks x `trial_id in {0, 1, 2, 3}` (n=20)
         * Full MT50: all 50 tasks x `trial_id in {0, 1}` (n=100, 1:1 comparable to P90!)
  4. Redline 4 (Same-Param Same-Budget Veto-1 Online RL Baseline):
     Trains BOTH `ttable_rl_568k` (`568,320` params = `0.0157%`, 2.27 MB adapter) AND
     `attn_mlp_lora_590k` (`589,824` params = `0.0163%`, rank=2 on expert q/k/v/o + rank=1 on expert
     gate/up/down; adaRMS frozen) — plus optional 25-scalar `ttable_span25_rl` (`25` floats in span(T_sft)) —
     under IDENTICAL episode rollout budget, IDENTICAL pre-generated read-only (task, trial_id) schedule,
     IDENTICAL learning rate (`--lr`, zero baseline handicap), Flow-SDE `noise_level=0.5`, and PPO
     `clip_ratio=0.2`, logging peak VRAM (MiB), throughput, and blind SR curves.
  5. Redline 5 (Strict torch.float32 + Per-Eval Incremental Atomic BOM-Free UTF-8 JSON Checkpointing).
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
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, prepare_attention_masks_4d
from run_p90_mw_rl_anatomy_pilot import (
    SFT_DEFAULT,
    TOKENIZER_DEFAULT,
    RLinfPi05MetaWorldFP32Engine,
    _atomic_write_json,
    _make_mw_env,
    _paired_compare,
    _reset_mw_crn,
    stable_seed,
)
from run_p92a_ttable_dissection import _get_37_adarms_specs, compute_exact_ttable


# =============================================================================
# Verbatim Official RLinf Flow-SDE Sampler Helpers (rl_sampler.py)
# =============================================================================
def get_timesteps(num_steps: int, device: torch.device) -> torch.Tensor:
    timesteps = torch.linspace(1.0, 1.0 / num_steps, num_steps, device=device, dtype=torch.float32)
    return torch.cat([timesteps, torch.zeros(1, device=device, dtype=torch.float32)])


def sample_mean_var_flow_sde(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    idx: torch.Tensor,
    *,
    noise_method: str,
    noise_level: float,
    num_steps: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = x_t.device
    timesteps = get_timesteps(num_steps, device).to(torch.float32)
    t_input = timesteps[idx][:, None, None].expand_as(x_t)
    delta = (timesteps[idx] - timesteps[idx + 1])[:, None, None].expand_as(x_t)
    x0_pred = x_t - v_t * t_input
    x1_pred = x_t + v_t * (1.0 - t_input)

    if noise_method == "flow_ode":
        x0_weight = 1.0 - (t_input - delta)
        x1_weight = t_input - delta
        x_t_std = torch.zeros_like(t_input)
    elif noise_method == "flow_sde":
        denom_timesteps = torch.where(timesteps == 1.0, timesteps[1], timesteps)
        sigma_ratio = timesteps / (1.0 - denom_timesteps)
        sigmas = noise_level * torch.sqrt(sigma_ratio)[:-1]
        sigma_i = sigmas[idx][:, None, None].expand_as(x_t)
        x0_weight = torch.ones_like(t_input) - (t_input - delta)
        x1_weight = (t_input - delta) - sigma_i * sigma_i * delta / (2.0 * t_input)
        x_t_std = torch.sqrt(delta) * sigma_i
    else:
        raise ValueError(f"Unsupported noise_method: {noise_method}")

    x_t_mean = x0_pred * x0_weight + x1_pred * x1_weight
    return x_t_mean, x_t_std


def gaussian_logprob(sample: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    mask = sigma == 0
    sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
    log_two_pi = math.log(2.0 * math.pi)
    lp = -torch.log(sigma_safe) - 0.5 * log_two_pi - 0.5 * ((sample - mu) / sigma_safe) ** 2
    return torch.where(mask, torch.zeros_like(lp), lp)


# =============================================================================
# Trainable Zero-Backbone-Drift Adapters (Strict FP32)
# =============================================================================
class TrainableTTableAdapter(nn.Module):
    """0.0157% (568,320 FP32 params = 2.27 MB) observation-blind Flow-Time Modulation Table."""

    def __init__(self, engine: RLinfPi05MetaWorldFP32Engine, num_steps: int = 5) -> None:
        super().__init__()
        self.engine = engine
        self.num_steps = int(num_steps)
        self.specs = _get_37_adarms_specs(engine)
        self.delta_table = nn.Parameter(torch.zeros((self.num_steps, 37, 3072), dtype=torch.float32, device=engine.device))
        self.current_step_indices: Optional[torch.Tensor] = None  # shape (B,) long on GPU
        self.enabled: bool = True
        self._handles: List[Any] = []
        for idx, (_, dense_mod) in enumerate(self.specs):
            self._handles.append(dense_mod.register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            if not self.enabled or self.current_step_indices is None:
                return out
            # delta_table[step_ids, idx] -> (B, 3072)
            delta_vec = self.delta_table[self.current_step_indices, idx]
            return out + delta_vec.to(device=out.device, dtype=out.dtype)

        return _hook

    def set_step(self, step_indices: torch.Tensor) -> None:
        self.current_step_indices = step_indices.to(device=self.engine.device, dtype=torch.long)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class TrainableSpan25Adapter(nn.Module):
    """25-scalar (5x5 matrix Delta_A) adapter operating strictly inside 5-dim span(T_sft[0..4])."""

    def __init__(self, engine: RLinfPi05MetaWorldFP32Engine, T_sft: torch.Tensor) -> None:
        super().__init__()
        self.engine = engine
        self.num_steps = int(T_sft.shape[0])
        self.specs = _get_37_adarms_specs(engine)
        # Orthonormalize T_sft basis per-row? Keep exact T_sft basis so Delta_A=0 -> Step-0 bit-exact SFT!
        self.register_buffer("T_sft_basis", T_sft.to(device=engine.device, dtype=torch.float32).contiguous())
        self.delta_A = nn.Parameter(torch.zeros((self.num_steps, self.num_steps), dtype=torch.float32, device=engine.device))
        self.current_step_indices: Optional[torch.Tensor] = None
        self.enabled: bool = True
        self._handles: List[Any] = []
        for idx, (_, dense_mod) in enumerate(self.specs):
            self._handles.append(dense_mod.register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def _hook(_mod: torch.nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            if not self.enabled or self.current_step_indices is None:
                return out
            # weights: (B, K) @ basis[:, idx, :] (K, 3072) -> (B, 3072)
            w = self.delta_A[self.current_step_indices]  # (B, K)
            delta_vec = w @ self.T_sft_basis[:, idx, :]
            return out + delta_vec.to(device=out.device, dtype=out.dtype)

        return _hook

    def set_step(self, step_indices: torch.Tensor) -> None:
        self.current_step_indices = step_indices.to(device=self.engine.device, dtype=torch.long)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class LoRALinearHook(nn.Module):
    """Zero-backbone-mutation strict-FP32 LoRA hook (B initialized to 0 -> Step-0 bit-exact SFT)."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, device: torch.device, gen: torch.Generator) -> None:
        super().__init__()
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        a_init = torch.randn((rank, in_features), generator=gen, device=device, dtype=torch.float32) * (1.0 / math.sqrt(in_features))
        self.lora_A = nn.Parameter(a_init)
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank), device=device, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale


class TrainableAttnMLPLoRAAdapter(nn.Module):
    """Same-parameter Veto-1 baseline: rank=2 on expert q/k/v/o + rank=1 on expert gate/up/down (~589,824 params)."""

    def __init__(
        self,
        engine: RLinfPi05MetaWorldFP32Engine,
        attn_rank: int = 2,
        mlp_rank: int = 1,
        lora_alpha: float = 2.0,  # [G8/G20] default aligned to attn_rank (scale<=2.0); Step 2/3 uses FairAttnMLPLoRAAdapter (alpha=rank, scale=1.0)
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.enabled: bool = True
        self._handles: List[Any] = []
        self.loras = nn.ModuleList()

        gen = torch.Generator(device=engine.device).manual_seed(int(seed))
        ge = engine.model.paligemma_with_expert.gemma_expert.model
        targets: List[Tuple[nn.Linear, int]] = []
        for layer in ge.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj):
                targets.append((proj, attn_rank))
            for proj in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                targets.append((proj, mlp_rank))

        for lin, r in targets:
            assert isinstance(lin, nn.Linear)
            lora = LoRALinearHook(lin.in_features, lin.out_features, rank=r, alpha=lora_alpha, device=engine.device, gen=gen)
            idx = len(self.loras)
            self.loras.append(lora)
            self._handles.append(lin.register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
            if not self.enabled:
                return out
            x = inp[0]
            return out + self.loras[idx](x).to(dtype=out.dtype)

        return _hook

    def set_step(self, _step_indices: torch.Tensor) -> None:
        return  # observation-dependent LoRA does not index by step

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# =============================================================================
# Batched Prefix & Denoise Helpers (Strict FP32, Frozen VLM Prefix under no_grad)
# =============================================================================
def _encode_batch_inputs(
    engine: RLinfPi05MetaWorldFP32Engine,
    imgs_224_u8: List[np.ndarray],
    prompts: List[str],
) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]:
    B = len(imgs_224_u8)
    arr = np.stack(imgs_224_u8, axis=0)  # (B, 224, 224, 3) uint8
    t_img = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).to(engine.device, dtype=torch.float32) / 255.0 * 2.0 - 1.0
    t_pad = torch.ones_like(t_img) * -1.0
    images = [t_img, t_pad, t_pad]
    img_masks = [
        torch.ones(B, dtype=torch.bool, device=engine.device),
        torch.zeros(B, dtype=torch.bool, device=engine.device),
        torch.zeros(B, dtype=torch.bool, device=engine.device),
    ]
    tok_list, mask_list = [], []
    for pr in prompts:
        lt, lm = engine._tokenize_openpi(pr)
        tok_list.append(lt)
        mask_list.append(lm)
    lang_tokens = torch.cat(tok_list, dim=0)
    lang_masks = torch.cat(mask_list, dim=0)
    return images, img_masks, lang_tokens, lang_masks


@torch.no_grad()
def _compute_frozen_prefix_kv(
    engine: RLinfPi05MetaWorldFP32Engine,
    imgs_224_u8: List[np.ndarray],
    prompts: List[str],
) -> Tuple[torch.Tensor, Any]:
    images, img_masks, lang_tokens, lang_masks = _encode_batch_inputs(engine, imgs_224_u8, prompts)
    prefix_embs, prefix_pad_masks, prefix_att_masks = engine.model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    att4d = prepare_attention_masks_4d(att2d)
    engine.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = engine.model.paligemma_with_expert.forward(
        attention_mask=att4d,
        position_ids=pos_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )
    return prefix_pad_masks, pkv


@torch.no_grad()
def _infer_batch_ode(
    engine: RLinfPi05MetaWorldFP32Engine,
    adapter: nn.Module,
    imgs_224_u8: List[np.ndarray],
    prompts: List[str],
    step_seeds: List[int],
) -> np.ndarray:
    """Deterministic Euler ODE batched inference (bit-exact with single-env P90)."""
    B = len(imgs_224_u8)
    k_steps = engine.num_steps
    prefix_pad_masks, pkv = _compute_frozen_prefix_kv(engine, imgs_224_u8, prompts)

    x_list = []
    for s in step_seeds:
        g = torch.Generator(device=engine.device).manual_seed(int(s))
        x_list.append(torch.randn((1, engine.action_horizon, engine.max_action_dim), generator=g, device=engine.device, dtype=torch.float32))
    x = torch.cat(x_list, dim=0)

    dt = -1.0 / float(k_steps)
    for step in range(k_steps):
        step_idx = torch.full((B,), step, dtype=torch.long, device=engine.device)
        adapter.set_step(step_idx)
        t_tensor = torch.full((B,), 1.0 + step * dt, dtype=torch.float32, device=engine.device)
        v = engine.model.denoise_step(
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=pkv,
            x_t=x,
            timestep=t_tensor,
        )
        x = x + dt * v

    sliced = x[:, :, : engine.action_dim]
    unnorm = (sliced + 1.0) / 2.0 * (engine._act_q99 - engine._act_q01 + 1e-6) + engine._act_q01
    return unnorm.detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def _sample_batch_flow_sde(
    engine: RLinfPi05MetaWorldFP32Engine,
    adapter: nn.Module,
    imgs_224_u8: List[np.ndarray],
    prompts: List[str],
    rng: torch.Generator,
    noise_level: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, torch.Tensor]]:
    """Official RLinf Flow-SDE stochastic chunk sampling (1 random SDE step per chunk)."""
    B = len(imgs_224_u8)
    k_steps = engine.num_steps
    timesteps = get_timesteps(k_steps, engine.device)
    prefix_pad_masks, pkv = _compute_frozen_prefix_kv(engine, imgs_224_u8, prompts)

    x = torch.randn((B, engine.action_horizon, engine.max_action_dim), generator=rng, device=engine.device, dtype=torch.float32)
    # Choose one SDE step index uniformly in [0, k_steps - 1] per sample in batch
    sde_steps = torch.randint(0, k_steps, (B,), generator=rng, device=engine.device, dtype=torch.long)

    saved_x_in = torch.empty_like(x)
    saved_x_out = torch.empty_like(x)
    saved_lp = torch.zeros((B,), device=engine.device, dtype=torch.float32)

    for step in range(k_steps):
        step_idx = torch.full((B,), step, dtype=torch.long, device=engine.device)
        adapter.set_step(step_idx)
        t_tensor = torch.full((B,), float(timesteps[step].item()), dtype=torch.float32, device=engine.device)
        v = engine.model.denoise_step(
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=pkv,
            x_t=x,
            timestep=t_tensor,
        )
        # Compute both ODE and SDE transitions cleanly
        mean_ode, _ = sample_mean_var_flow_sde(x, v, step_idx, noise_method="flow_ode", noise_level=0.0, num_steps=k_steps)
        mean_sde, std_sde = sample_mean_var_flow_sde(x, v, step_idx, noise_method="flow_sde", noise_level=noise_level, num_steps=k_steps)
        eps = torch.randn(x.shape, generator=rng, device=engine.device, dtype=torch.float32)
        x_next_sde = mean_sde + eps * std_sde

        is_sde = sde_steps == step  # (B,)
        if is_sde.any():
            saved_x_in[is_sde] = x[is_sde]
            saved_x_out[is_sde] = x_next_sde[is_sde]
            lp_full = gaussian_logprob(x_next_sde[is_sde], mean_sde[is_sde], std_sde[is_sde])
            # [G20] Joint action logprob MUST sum across active (H=5 x D=4) coordinates (never .mean())
            saved_lp[is_sde] = lp_full[:, : engine.action_horizon, : engine.action_dim].sum(dim=(1, 2))

        x = torch.where(is_sde[:, None, None], x_next_sde, mean_ode)

    sliced = x[:, :, : engine.action_dim]
    unnorm = (sliced + 1.0) / 2.0 * (engine._act_q99 - engine._act_q01 + 1e-6) + engine._act_q01
    rollout_meta = {
        "x_in": saved_x_in.detach().cpu(),
        "x_out": saved_x_out.detach().cpu(),
        "sde_step": sde_steps.detach().cpu(),
        "old_logprob": saved_lp.detach().cpu(),
    }
    return unnorm.detach().cpu().numpy().astype(np.float32), rollout_meta


def _compute_sde_logprob_grad(
    engine: RLinfPi05MetaWorldFP32Engine,
    adapter: nn.Module,
    imgs_224_u8: List[np.ndarray],
    prompts: List[str],
    x_in: torch.Tensor,
    x_out: torch.Tensor,
    sde_step: torch.Tensor,
    noise_level: float = 0.5,
) -> torch.Tensor:
    """Recompute Flow-SDE logprob with autograd ONLY through trainable adapter (frozen VLM under no_grad)."""
    k_steps = engine.num_steps
    timesteps = get_timesteps(k_steps, engine.device)
    prefix_pad_masks, pkv = _compute_frozen_prefix_kv(engine, imgs_224_u8, prompts)

    x_in_g = x_in.to(device=engine.device, dtype=torch.float32)
    x_out_g = x_out.to(device=engine.device, dtype=torch.float32)
    step_g = sde_step.to(device=engine.device, dtype=torch.long)
    t_tensor = timesteps[step_g]

    adapter.set_step(step_g)
    v = engine.model.denoise_step(
        prefix_pad_masks=prefix_pad_masks,
        past_key_values=pkv,
        x_t=x_in_g,
        timestep=t_tensor,
    )
    mean_sde, std_sde = sample_mean_var_flow_sde(x_in_g, v, step_g, noise_method="flow_sde", noise_level=noise_level, num_steps=k_steps)
    lp_full = gaussian_logprob(x_out_g, mean_sde, std_sde)
    # [G20] Joint action logprob MUST sum across active (H=5 x D=4) coordinates (never .mean())
    return lp_full[:, : engine.action_horizon, : engine.action_dim].sum(dim=(1, 2))


# =============================================================================
# Blind Evaluation & Online GRPO-FlowSDE Trainer
# =============================================================================
def _resize224(img_hwc: np.ndarray) -> np.ndarray:
    return cv2.resize(img_hwc, (224, 224), interpolation=cv2.INTER_LINEAR)


def eval_blind_suite(
    engine: RLinfPi05MetaWorldFP32Engine,
    adapter: nn.Module,
    task_list: List[str],
    trial_ids: List[int],
    task_descriptions: Dict[str, str],
    difficulty_to_tasks: Dict[str, List[str]],
    max_steps: int,
    replan_steps: int,
    seed: int,
    label: str,
) -> Dict[str, Any]:
    adapter.eval()
    episodes: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for env_name in task_list:
        prompt = task_descriptions[env_name]
        mk_seed = stable_seed(seed, "mw_make", env_name)
        env = _make_mw_env(env_name, make_seed=mk_seed)
        for trial_id in trial_ids:
            ep_seed = stable_seed(seed, "mw_reset", env_name, trial_id)
            _ = _reset_mw_crn(env, trial_id=trial_id, ep_seed=ep_seed)
            success = False
            steps = 0
            chunk: Optional[np.ndarray] = None
            ptr = 0
            replan_idx = 0
            while steps < max_steps:
                if chunk is None or ptr >= replan_steps:
                    img224 = _resize224(np.ascontiguousarray(env.render()[::-1, ::-1]))
                    step_seed = stable_seed(seed, "flow_noise", env_name, trial_id, replan_idx)
                    chunk = _infer_batch_ode(engine, adapter, [img224], [prompt], [step_seed])[0]
                    ptr = 0
                    replan_idx += 1
                act = chunk[ptr]
                ptr += 1
                _, _, terminated, truncated, info = env.step(act)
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
    print(f"    [BLIND EVAL {label:16s}] Pooled={pooled_sr:5.1f}% ({n_ok:3d}/{n_tot}) | Macro4={macro_sr:5.1f}% | {elapsed:5.1f}s", flush=True)
    return {
        "label": label,
        "n_success": n_ok,
        "n_total": n_tot,
        "pooled_sr_pct": round(pooled_sr, 2),
        "macro4_sr_pct": macro_sr,
        "tier_sr_pct": tier_srs,
        "elapsed_s": round(elapsed, 2),
        "episodes": episodes,
    }


def collect_grpo_group_rollouts(
    engine: RLinfPi05MetaWorldFP32Engine,
    adapter: nn.Module,
    env_name: str,
    prompt: str,
    train_trial_id: int,
    group_size: int,
    max_steps: int,
    replan_steps: int,
    noise_level: float,
    seed: int,
    rng: torch.Generator,
) -> Tuple[List[Dict[str, Any]], float, int]:
    """Collect `group_size` batched stochastic Flow-SDE rollouts on identical (env_name, train_trial_id >= 2)."""
    assert train_trial_id >= 2, f"SAC REDLINE 3 LEAKAGE VIOLATION: train_trial_id={train_trial_id} < 2!"
    mk_seed = stable_seed(seed, "mw_make", env_name)
    ep_seed = stable_seed(seed, "mw_reset", env_name, train_trial_id)

    envs = [_make_mw_env(env_name, make_seed=mk_seed) for _ in range(group_size)]
    for e in envs:
        _ = _reset_mw_crn(e, trial_id=train_trial_id, ep_seed=ep_seed)

    active = [True] * group_size
    successes = [0.0] * group_size
    ep_chunks: List[List[Dict[str, Any]]] = [[] for _ in range(group_size)]
    cur_chunks: List[Optional[np.ndarray]] = [None] * group_size
    ptrs = [0] * group_size
    env_steps_total = 0

    for _step in range(max_steps):
        need_replan = [i for i in range(group_size) if active[i] and (cur_chunks[i] is None or ptrs[i] >= replan_steps)]
        if need_replan:
            imgs = [_resize224(np.ascontiguousarray(envs[i].render()[::-1, ::-1])) for i in need_replan]
            prs = [prompt] * len(need_replan)
            chunks_np, meta = _sample_batch_flow_sde(engine, adapter, imgs, prs, rng=rng, noise_level=noise_level)
            for bi, ei in enumerate(need_replan):
                cur_chunks[ei] = chunks_np[bi]
                ptrs[ei] = 0
                ep_chunks[ei].append(
                    {
                        "img224": imgs[bi],
                        "prompt": prompt,
                        "x_in": meta["x_in"][bi],
                        "x_out": meta["x_out"][bi],
                        "sde_step": int(meta["sde_step"][bi].item()),
                        "old_logprob": float(meta["old_logprob"][bi].item()),
                    }
                )

        any_active = False
        for i in range(group_size):
            if not active[i]:
                continue
            any_active = True
            act = cur_chunks[i][ptrs[i]]
            ptrs[i] += 1
            _, _, terminated, truncated, info = envs[i].step(act)
            env_steps_total += 1
            if bool(info.get("success", 0)):
                successes[i] = 1.0
                active[i] = False
            elif terminated or truncated:
                active[i] = False
        if not any_active:
            break

    for e in envs:
        e.close()

    # Pure sparse binary group-relative advantage (zero shaping reward!)
    # v3 Fix A: Episode-balanced chunk weight (1 / len(ep_chunks[i])) eliminates 4x negative-chunk
    # length bias where winning episodes terminate early (~5 chunks) and failing ones run to 20 chunks!
    r_arr = np.array(successes, dtype=np.float32)
    mean_r = float(r_arr.mean())
    std_r = float(r_arr.std())
    samples: List[Dict[str, Any]] = []
    if std_r > 1e-6:
        advs = (r_arr - mean_r) / (std_r + 1e-6)
        for i in range(group_size):
            a_val = float(advs[i])
            n_ch = max(1, len(ep_chunks[i]))
            w_ep = 1.0 / float(n_ch)
            for rec in ep_chunks[i]:
                rec["adv"] = a_val
                rec["ep_weight"] = w_ep
                samples.append(rec)
    return samples, mean_r, env_steps_total


def build_fixed_train_schedule(
    train_tasks: List[str],
    num_iters: int,
    tasks_per_iter: int,
    seed: int,
) -> Tuple[List[List[Tuple[str, int]]], str]:
    """Pre-generate read-only (env_name, train_trial_id >= 2) schedule shared identically by all RL methods."""
    sched_rng = random.Random(int(seed) + 9027)
    pool = list(train_tasks)
    sched_rng.shuffle(pool)
    cursor = 0
    schedule: List[List[Tuple[str, int]]] = []
    for _it in range(num_iters):
        row: List[Tuple[str, int]] = []
        for _ in range(tasks_per_iter):
            if cursor >= len(pool):
                sched_rng.shuffle(pool)
                cursor = 0
            env_name = pool[cursor]
            cursor += 1
            trial_id = sched_rng.randint(2, 49)
            assert trial_id >= 2, f"Leakage violation in schedule: {trial_id}"
            row.append((env_name, trial_id))
        schedule.append(row)
    sched_sha = hashlib.sha256(json.dumps(schedule).encode("utf-8")).hexdigest()[:16]
    return schedule, sched_sha


def run_single_method_online_rl(
    method_name: str,
    engine: RLinfPi05MetaWorldFP32Engine,
    sft_fingerprint: Dict[str, torch.Tensor],
    T_sft_cpu: torch.Tensor,
    train_schedule: List[List[Tuple[str, int]]],
    train_tasks: List[str],
    ood_tasks: List[str],
    all_50_tasks: List[str],
    task_descriptions: Dict[str, str],
    difficulty_to_tasks: Dict[str, List[str]],
    args: argparse.Namespace,
    out_dir: pathlib.Path,
    save_callback: Any,
    anchor_mt50: Optional[float] = None,
) -> Dict[str, Any]:
    print(f"\n==================== [ONLINE RL METHOD: {method_name}] ====================", flush=True)
    # Build trainable adapter on 100% frozen 3.6B SFT backbone
    for p in engine.model.parameters():
        p.requires_grad_(False)
        assert p.dtype == torch.float32

    lr = float(args.lr)
    if method_name == "ttable_rl_568k":
        adapter: nn.Module = TrainableTTableAdapter(engine, num_steps=args.num_steps)
    elif method_name == "attn_mlp_lora_590k":
        adapter = TrainableAttnMLPLoRAAdapter(engine, attn_rank=2, mlp_rank=1, lora_alpha=2.0, seed=args.seed + 101)
    elif method_name == "ttable_span25_rl":
        adapter = TrainableSpan25Adapter(engine, T_sft=T_sft_cpu)
    else:
        raise ValueError(f"Unknown method_name: {method_name}")

    trainable_params = [p for p in adapter.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in trainable_params))
    for p in trainable_params:
        assert p.dtype == torch.float32, f"Non-FP32 trainable param in {method_name}: {p.dtype}"
    print(f"  [{method_name}] trainable_params={n_trainable:,} ({100.0 * n_trainable / 3_622_000_000.0:.5f}% of 3.6B) | shared_lr={lr}", flush=True)

    # SAC Redline 1: Step-0 Bit-Exact Isomorphism Hard Assertion
    chk_env = _make_mw_env(train_tasks[0], make_seed=stable_seed(args.seed, "mw_make", train_tasks[0]))
    _ = _reset_mw_crn(chk_env, trial_id=0, ep_seed=stable_seed(args.seed, "mw_reset", train_tasks[0], 0))
    chk_img = _resize224(np.ascontiguousarray(chk_env.render()[::-1, ::-1]))
    chk_prompt = task_descriptions[train_tasks[0]]
    chk_env.close()

    adapter.enabled = False
    chunk_base = _infer_batch_ode(engine, adapter, [chk_img], [chk_prompt], [77771])[0]
    adapter.enabled = True
    chunk_step0 = _infer_batch_ode(engine, adapter, [chk_img], [chk_prompt], [77771])[0]
    step0_diff = float(np.max(np.abs(chunk_base - chunk_step0)))
    print(f"  [SAC REDLINE 1 STEP-0 DIFF] {method_name}: max_abs_diff={step0_diff:.3e}", flush=True)
    assert step0_diff == 0.0, f"Step-0 isomorphism violated for {method_name}: {step0_diff}"

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    rng = torch.Generator(device=engine.device).manual_seed(int(args.seed) + 2027)
    ppo_rng = random.Random(int(args.seed) + 3037)  # Strictly isolated from train_schedule!

    # Reset CUDA peak memory stats to measure true single-GPU peak VRAM during training
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(engine.device)

    eval_checkpoints: List[Dict[str, Any]] = []
    train_log: List[Dict[str, Any]] = []
    total_env_steps = 0
    total_episodes = 0
    t_train_start = time.perf_counter()

    def _snapshot(completed: bool, ckpt_mb: float = 0.0, backbone_diff: Optional[float] = None) -> Dict[str, Any]:
        return {
            "method": method_name,
            "completed": completed,
            "collapsed_early_stop": collapsed_early_stop,
            "trainable_params": n_trainable,
            "trainable_pct_of_3600M": round(100.0 * n_trainable / 3_622_000_000.0, 5),
            "adapter_file_mb": ckpt_mb,
            "lr": lr,
            "step0_max_abs_diff": step0_diff,
            "backbone_max_abs_diff": backbone_diff,
            "peak_vram_mib": max((x["peak_vram_mib"] for x in train_log), default=0.0),
            "total_train_wall_s": round(time.perf_counter() - t_train_start, 1),
            "total_env_steps": total_env_steps,
            "total_episodes": total_episodes,
            "train_log": train_log,
            "eval_checkpoints": eval_checkpoints,
        }

    def _run_blind_eval(it_idx: int) -> Dict[str, Any]:
        res_mt50 = eval_blind_suite(
            engine=engine,
            adapter=adapter,
            task_list=all_50_tasks,
            trial_ids=[0, 1],
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
            label=f"{method_name}@it{it_idx}_MT50",
        )
        train_set = set(train_tasks)
        id_eps = [e for e in res_mt50["episodes"] if e["env_name"] in train_set]
        id_sr = round(100.0 * sum(1 for e in id_eps if e["success"]) / max(1, len(id_eps)), 2)

        res_ood = eval_blind_suite(
            engine=engine,
            adapter=adapter,
            task_list=ood_tasks,
            trial_ids=[0, 1, 2, 3],
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
            label=f"{method_name}@it{it_idx}_OOD20",
        )
        return {
            "iter": it_idx,
            "total_env_steps": total_env_steps,
            "total_episodes": total_episodes,
            "wall_s": round(time.perf_counter() - t_train_start, 1),
            "mt50_pooled_sr_pct": res_mt50["pooled_sr_pct"],
            "mt50_macro4_sr_pct": res_mt50["macro4_sr_pct"],
            "mt50_tier_sr_pct": res_mt50["tier_sr_pct"],
            "ml45_id_heldout_sr_pct": id_sr,
            "ml45_ood_unseen20_sr_pct": res_ood["pooled_sr_pct"],
            "mt50_episodes": res_mt50["episodes"],
            "ood20_episodes": res_ood["episodes"],
        }

    collapsed_early_stop = False
    if not args.skip_iter0_eval:
        eval_checkpoints.append(_run_blind_eval(0))
        save_callback(method_name, _snapshot(completed=False))
        if anchor_mt50 is None:
            anchor_mt50 = eval_checkpoints[0]["mt50_pooled_sr_pct"]

    for it in range(1, args.num_iters + 1):
        t_it = time.perf_counter()
        adapter.eval()

        batch_samples: List[Dict[str, Any]] = []
        iter_rewards: List[float] = []
        iter_env_steps = 0
        non_trivial_groups = 0

        # SAC P0 Fix 1: Read-only pre-generated (env_name, train_trial_id >= 2) schedule identical across all methods
        for env_name, train_trial_id in train_schedule[it - 1]:
            samples, mean_r, steps_used = collect_grpo_group_rollouts(
                engine=engine,
                adapter=adapter,
                env_name=env_name,
                prompt=task_descriptions[env_name],
                train_trial_id=train_trial_id,
                group_size=args.group_size,
                max_steps=args.max_steps,
                replan_steps=args.replan_steps,
                noise_level=args.noise_level,
                seed=args.seed,
                rng=rng,
            )
            iter_rewards.append(mean_r)
            iter_env_steps += steps_used
            total_env_steps += steps_used
            total_episodes += args.group_size
            if samples:
                non_trivial_groups += 1
                batch_samples.extend(samples)

        t_rollout = time.perf_counter() - t_it

        # v3 PPO Clipped Surrogate Update (Strict FP32):
        # 1) Episode-balanced weighted advantage standardization (exact zero weighted mean & unit std)
        # 2) Full-batch gradient accumulation: EXACTLY 1 optimizer.step() per PPO epoch (no 99x micro-step overshoot!)
        # 3) Hard target_kl trust-region brake (skips remaining epochs if approx_kl > args.target_kl)
        t_upd_start = time.perf_counter()
        ppo_losses: List[float] = []
        clip_fracs: List[float] = []
        grad_norms: List[float] = []
        approx_kls: List[float] = []
        kl_early_stopped = False

        if len(batch_samples) >= 2:
            w_raw = np.array([r["ep_weight"] for r in batch_samples], dtype=np.float64)
            a_raw = np.array([r["adv"] for r in batch_samples], dtype=np.float64)
            w_sum = float(w_raw.sum())
            w_mean = float((w_raw * a_raw).sum() / max(1e-12, w_sum))
            w_var = float((w_raw * ((a_raw - w_mean) ** 2)).sum() / max(1e-12, w_sum))
            w_std = math.sqrt(max(1e-12, w_var))
            a_norm = (a_raw - w_mean) / (w_std + 1e-6)
            assert abs(float((w_raw * a_norm).sum() / max(1e-12, w_sum))) < 1e-4, "Weighted advantage mean != 0"
            for rec, an in zip(batch_samples, a_norm):
                rec["adv_norm"] = float(an)

            adapter.train()
            mb = int(args.micro_batch_size)
            for _ep in range(args.ppo_epochs):
                ppo_rng.shuffle(batch_samples)
                optimizer.zero_grad(set_to_none=True)
                ep_loss_accum = 0.0
                ep_clip_w = 0.0
                ep_kl_w = 0.0
                ep_w_seen = 0.0

                for start in range(0, len(batch_samples), mb):
                    chunk_batch = batch_samples[start : start + mb]
                    imgs = [r["img224"] for r in chunk_batch]
                    prs = [r["prompt"] for r in chunk_batch]
                    x_in_b = torch.stack([r["x_in"] for r in chunk_batch], dim=0)
                    x_out_b = torch.stack([r["x_out"] for r in chunk_batch], dim=0)
                    step_b = torch.tensor([r["sde_step"] for r in chunk_batch], dtype=torch.long)
                    old_lp_b = torch.tensor([r["old_logprob"] for r in chunk_batch], dtype=torch.float32, device=engine.device)
                    adv_b = torch.tensor([r["adv_norm"] for r in chunk_batch], dtype=torch.float32, device=engine.device)
                    w_b = torch.tensor([r["ep_weight"] for r in chunk_batch], dtype=torch.float32, device=engine.device)

                    new_lp = _compute_sde_logprob_grad(
                        engine=engine,
                        adapter=adapter,
                        imgs_224_u8=imgs,
                        prompts=prs,
                        x_in=x_in_b,
                        x_out=x_out_b,
                        sde_step=step_b,
                        noise_level=args.noise_level,
                    )
                    log_ratio = torch.clamp(new_lp - old_lp_b, min=-10.0, max=10.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_ratio, 1.0 + args.clip_ratio) * adv_b
                    # Full-batch weighted mean objective accumulated across all micro-batches
                    loss_mb = -(w_b * torch.minimum(surr1, surr2)).sum() / float(w_sum)
                    loss_mb.backward()

                    with torch.no_grad():
                        wb_sum = float(w_b.sum().item())
                        ep_loss_accum += float(loss_mb.item())
                        ep_clip_w += float((w_b * ((ratio - 1.0).abs() > args.clip_ratio).float()).sum().item())
                        ep_kl_w += float((w_b * (0.5 * (new_lp - old_lp_b) ** 2)).sum().item())
                        ep_w_seen += wb_sum

                ep_kl = ep_kl_w / max(1e-12, ep_w_seen)
                ep_clip = ep_clip_w / max(1e-12, ep_w_seen)
                approx_kls.append(ep_kl)
                if _ep > 0 and ep_kl > float(args.target_kl):
                    optimizer.zero_grad(set_to_none=True)
                    kl_early_stopped = True
                    break

                gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
                optimizer.step()

                ppo_losses.append(ep_loss_accum)
                clip_fracs.append(ep_clip)
                grad_norms.append(gn)

        t_upd = time.perf_counter() - t_upd_start
        it_wall = time.perf_counter() - t_it
        peak_mib = round(torch.cuda.max_memory_allocated(engine.device) / (1024 * 1024), 1)
        param_l2 = round(math.sqrt(sum(float((p.detach() ** 2).sum().item()) for p in trainable_params)), 4)

        rec_it = {
            "iter": it,
            "train_sr_pct": round(100.0 * float(np.mean(iter_rewards)), 1),
            "non_trivial_groups": non_trivial_groups,
            "n_train_chunks": len(batch_samples),
            "env_steps_iter": iter_env_steps,
            "total_env_steps": total_env_steps,
            "rollout_s": round(t_rollout, 2),
            "update_s": round(t_upd, 2),
            "iter_wall_s": round(it_wall, 2),
            "peak_vram_mib": peak_mib,
            "param_l2": param_l2,
            "mean_loss": round(float(np.mean(ppo_losses)), 5) if ppo_losses else 0.0,
            "clip_frac": round(float(np.mean(clip_fracs)), 4) if clip_fracs else 0.0,
            "approx_kl": round(float(np.mean(approx_kls)), 6) if approx_kls else 0.0,
            "kl_early_stopped": kl_early_stopped,
            "grad_norm": round(float(np.mean(grad_norms)), 4) if grad_norms else 0.0,
        }
        train_log.append(rec_it)
        print(
            f"  [{method_name} it {it:02d}/{args.num_iters}] trainSR={rec_it['train_sr_pct']:5.1f}% "
            f"(activeGrp={non_trivial_groups}/{args.tasks_per_iter}, chunks={len(batch_samples):3d}) | "
            f"roll={t_rollout:4.1f}s upd={t_upd:4.1f}s | kl={rec_it['approx_kl']:.5f} | VRAM={peak_mib:7.1f}MiB | ||p||={param_l2:.3f}",
            flush=True,
        )

        if (it % args.eval_every == 0) or (it == args.num_iters):
            ev = _run_blind_eval(it)
            eval_checkpoints.append(ev)
            save_callback(method_name, _snapshot(completed=False))
            # v3 Safety Fuse: abort only on severe collapse (< anchor - 15 pp) to save GPU hours
            if anchor_mt50 is not None and ev["mt50_pooled_sr_pct"] < (anchor_mt50 - 15.0):
                print(
                    f"  [COLLAPSE SAFETY FUSE] {method_name}@it{it} MT50={ev['mt50_pooled_sr_pct']:.1f}% < anchor-15pp ({anchor_mt50 - 15.0:.1f}%); stopping method early.",
                    flush=True,
                )
                collapsed_early_stop = True
                break

    # Save standalone tiny adapter checkpoint
    ckpt_path = out_dir / f"{method_name}_adapter_fp32.pt"
    torch.save({k: v.detach().cpu() for k, v in adapter.state_dict().items()}, ckpt_path)
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 3)

    # Remove hooks cleanly & verify SAC Redline 2: ZERO backbone drift across all 3.6B parameters
    adapter.remove()
    del optimizer, adapter
    gc.collect()
    torch.cuda.empty_cache()

    backbone_max_diff = 0.0
    for k, p in engine.model.named_parameters():
        if k in sft_fingerprint:
            d = float((p.detach().cpu() - sft_fingerprint[k]).abs().max().item())
            if d > backbone_max_diff:
                backbone_max_diff = d
    assert backbone_max_diff == 0.0, f"SAC REDLINE 2 VIOLATED after {method_name}: {backbone_max_diff}"
    print(f"  [SAC REDLINE 2 ZERO BACKBONE DRIFT] {method_name}: PASS (max_abs_diff=0.0, adapter_file={ckpt_mb} MB)", flush=True)

    return _snapshot(completed=True, ckpt_mb=ckpt_mb, backbone_diff=backbone_max_diff)


def main() -> None:
    parser = argparse.ArgumentParser(description="P92B W2-07 Single-GPU Strict-FP32 Online T-Table Flow-RL vs Attn+MLP LoRA")
    parser.add_argument("--sft_dir", type=str, default=SFT_DEFAULT)
    parser.add_argument("--tokenizer_path", type=str, default=TOKENIZER_DEFAULT)
    parser.add_argument("--mw_config_json", type=str, default=str(SCRIPT_DIR / "metaworld_config.json"))
    parser.add_argument(
        "--out_json",
        type=str,
        default="/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/results/p92b_single_gpu_ttable_rl_v3.json",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--replan_steps", type=int, default=5)
    parser.add_argument("--num_steps", type=int, default=5)
    parser.add_argument("--noise_level", type=float, default=0.5)
    parser.add_argument("--num_iters", type=int, default=45)
    parser.add_argument("--tasks_per_iter", type=int, default=9)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--ppo_epochs", type=int, default=2)
    parser.add_argument("--micro_batch_size", type=int, default=16)
    parser.add_argument("--clip_ratio", type=float, default=0.2)
    parser.add_argument("--target_kl", type=float, default=0.015, help="Hard PPO trust-region KL brake per epoch")
    parser.add_argument("--lr", type=float, default=2e-4, help="Identical full-batch AdamW LR shared by ALL methods (zero baseline handicap)")
    parser.add_argument("--eval_every", type=int, default=15)
    parser.add_argument("--skip_iter0_eval", action="store_true")
    parser.add_argument("--methods", type=str, default="ttable_rl_568k,attn_mlp_lora_590k")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_path = pathlib.Path(args.out_json)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    mw_cfg = json.loads(pathlib.Path(args.mw_config_json).read_text(encoding="utf-8"))
    task_descriptions: Dict[str, str] = mw_cfg["TASK_DESCRIPTIONS"]
    difficulty_to_tasks: Dict[str, List[str]] = mw_cfg["DIFFICULTY_TO_TASKS"]
    train_tasks: List[str] = list(mw_cfg["ML45"]["train"])
    ood_tasks: List[str] = list(mw_cfg["ML45"]["test"])
    all_50_tasks: List[str] = list(task_descriptions.keys())
    assert len(train_tasks) == 45 and len(ood_tasks) == 5 and set(train_tasks).isdisjoint(set(ood_tasks))

    # SAC P0 Fix 1: Pre-generate read-only shared training schedule
    train_schedule, sched_sha = build_fixed_train_schedule(
        train_tasks=train_tasks,
        num_iters=args.num_iters,
        tasks_per_iter=args.tasks_per_iter,
        seed=args.seed,
    )

    payload: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["config"] = vars(args)
    payload["split_audit"] = {
        "train_suite": "ML45_train (45 tasks), trial_id in [2, 49]",
        "train_schedule_sha256": sched_sha,
        "episodes_per_method_budget": int(args.num_iters * args.tasks_per_iter * args.group_size),
        "heldout_id_suite": "ML45_train (45 tasks), trial_id in {0, 1} (n=90 CRN)",
        "heldout_ood_suite": "ML45_test (5 unseen tasks), trial_id in {0, 1, 2, 3} (n=20 CRN)",
        "mt50_suite": "MT50 (all 50 tasks), trial_id in {0, 1} (n=100 CRN, identical to P90)",
        "zero_leakage_enforced": True,
    }
    payload.setdefault("methods", {})
    _atomic_write_json(out_path, payload)

    engine = RLinfPi05MetaWorldFP32Engine(
        ckpt_dir=args.sft_dir,
        tokenizer_path=args.tokenizer_path,
        action_horizon=5,
        num_steps=args.num_steps,
        max_token_len=200,
        norm_mode="quantile",
        device="cuda",
    )

    # Snapshot 100% of SFT backbone on CPU for SAC Redline 2 zero-drift assertion & compute T_sft basis
    sft_fingerprint = {k: p.detach().cpu().clone() for k, p in engine.model.named_parameters()}
    T_sft_cpu = compute_exact_ttable(sft_fingerprint, num_steps=args.num_steps)
    print(f"[P92B INIT] Snapshot {len(sft_fingerprint)} FP32 backbone tensors | train_schedule_sha={sched_sha}", flush=True)

    # Run shared Step-0 SFT blind anchor ONCE (since all adapters assert step0_diff == 0.0)
    if "iter0_sft_anchor" not in payload and not args.skip_iter0_eval:
        dummy_adapter = TrainableTTableAdapter(engine, num_steps=args.num_steps)
        dummy_adapter.enabled = False
        res_mt50_0 = eval_blind_suite(
            engine=engine,
            adapter=dummy_adapter,
            task_list=all_50_tasks,
            trial_ids=[0, 1],
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
            label="sft@it0_MT50",
        )
        train_set = set(train_tasks)
        id_eps_0 = [e for e in res_mt50_0["episodes"] if e["env_name"] in train_set]
        id_sr_0 = round(100.0 * sum(1 for e in id_eps_0 if e["success"]) / max(1, len(id_eps_0)), 2)
        res_ood_0 = eval_blind_suite(
            engine=engine,
            adapter=dummy_adapter,
            task_list=ood_tasks,
            trial_ids=[0, 1, 2, 3],
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
            label="sft@it0_OOD20",
        )
        dummy_adapter.remove()
        payload["iter0_sft_anchor"] = {
            "iter": 0,
            "mt50_pooled_sr_pct": res_mt50_0["pooled_sr_pct"],
            "mt50_macro4_sr_pct": res_mt50_0["macro4_sr_pct"],
            "mt50_tier_sr_pct": res_mt50_0["tier_sr_pct"],
            "ml45_id_heldout_sr_pct": id_sr_0,
            "ml45_ood_unseen20_sr_pct": res_ood_0["pooled_sr_pct"],
            "mt50_episodes": res_mt50_0["episodes"],
            "ood20_episodes": res_ood_0["episodes"],
        }
        _atomic_write_json(out_path, payload)

    args.skip_iter0_eval = True

    def _save_cb(mname: str, snap: Dict[str, Any]) -> None:
        payload["methods"][mname] = snap
        _atomic_write_json(out_path, payload)

    anchor_mt50_val = payload.get("iter0_sft_anchor", {}).get("mt50_pooled_sr_pct")
    method_list = [m.strip() for m in args.methods.split(",") if m.strip()]
    for mname in method_list:
        if mname in payload["methods"] and payload["methods"][mname].get("completed", False):
            print(f"  [SKIP COMPLETED] {mname}", flush=True)
            continue
        final_snap = run_single_method_online_rl(
            method_name=mname,
            engine=engine,
            sft_fingerprint=sft_fingerprint,
            T_sft_cpu=T_sft_cpu,
            train_schedule=train_schedule,
            train_tasks=train_tasks,
            ood_tasks=ood_tasks,
            all_50_tasks=all_50_tasks,
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            args=args,
            out_dir=out_dir,
            save_callback=_save_cb,
            anchor_mt50=anchor_mt50_val,
        )
        _save_cb(mname, final_snap)

    # Head-to-head paired comparison on final blind eval checkpoint
    if "ttable_rl_568k" in payload["methods"] and "attn_mlp_lora_590k" in payload["methods"]:
        ev_tt = payload["methods"]["ttable_rl_568k"]["eval_checkpoints"][-1]
        ev_lo = payload["methods"]["attn_mlp_lora_590k"]["eval_checkpoints"][-1]
        payload["head_to_head_final"] = {
            "mt50_ttable_vs_lora": _paired_compare(
                {"pooled_sr_pct": ev_tt["mt50_pooled_sr_pct"], "macro4_sr_pct": ev_tt["mt50_macro4_sr_pct"], "episodes": ev_tt["mt50_episodes"]},
                {"pooled_sr_pct": ev_lo["mt50_pooled_sr_pct"], "macro4_sr_pct": ev_lo["mt50_macro4_sr_pct"], "episodes": ev_lo["mt50_episodes"]},
            ),
            "ood20_ttable_vs_lora": _paired_compare(
                {"pooled_sr_pct": ev_tt["ml45_ood_unseen20_sr_pct"], "macro4_sr_pct": ev_tt["ml45_ood_unseen20_sr_pct"], "episodes": ev_tt["ood20_episodes"]},
                {"pooled_sr_pct": ev_lo["ml45_ood_unseen20_sr_pct"], "macro4_sr_pct": ev_lo["ml45_ood_unseen20_sr_pct"], "episodes": ev_lo["ood20_episodes"]},
            ),
        }
        _atomic_write_json(out_path, payload)
        print("=== [P92B HEAD-TO-HEAD FINAL] ===", json.dumps(payload["head_to_head_final"]), flush=True)

    print("=== [P92B COMPLETE] ===", flush=True)


if __name__ == "__main__":
    main()
