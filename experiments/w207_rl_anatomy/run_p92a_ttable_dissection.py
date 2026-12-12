#!/usr/bin/env python3
"""
Wave 2 Pilot P92A — W2-07: Exact Finite-Grid T-Table Isomorphism (0.0157% / 568K / 2.27 MB)
& Mechanistic Channel (Scale/Shift/Gate) x Timestep (t=1.0..0.2) Dissection on MetaWorld MT50
=============================================================================================
Strict FP32, zero-privilege, bit-exact paired-CRN dissection (identical 100 episodes as P90).

Enforces SAC Redlines 1, 2, 5:
  1. Step-0 Bit-Exact Isomorphism Assertion:
     - Compares 3.6B frozen-SFT + 568K T-Table hook (`delta_T_sde`, 2.27 MB) against explicit
       `sde_timemod_only` weight grafting (115.5M params) on identical input & flow noise,
       hard-asserting `max_abs_diff < 1e-5` (exact finite-grid equivalence theorem).
  2. Zero Backbone Drift Hard Assertion:
     - 100% of the 3.6B model weights stay frozen at SFT (`requires_grad=False`, `backbone_max_abs_diff == 0.0`).
  3. Complete Mechanistic Dissection (10 arms x n=100 MT50 CRN = 1,000 FP32 episodes):
     - Exact isomorphism check on BOTH FlowSDE & FlowNoise (`ttable_sde_exact`, `ttable_noise_exact`)
     - Channel dissection: `scale_only` [0:1024] vs `shift_only` [1024:2048] vs `gate_only` [2048:3072]
     - Denoising-timestep dissection: `early_t10_t08` vs `late_t04_t02` vs `t10_only`
     - Time-invariance control: `step_mean_const` (time-averaged static bias across all 5 steps)
     - Cross-algorithm linear mode connectivity: `sde_noise_avg` (`0.5 * dT_sde + 0.5 * dT_noise`)
  4. Strict torch.float32 + atomic BOM-free UTF-8 JSON checkpointing + `--resume` + `--audit_only`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lerobot.policies.pi05.modeling_pi05 import create_sinusoidal_pos_embedding
from run_p90_mw_rl_anatomy_pilot import (
    NOISE_DEFAULT,
    SDE_DEFAULT,
    SFT_DEFAULT,
    TOKENIZER_DEFAULT,
    RLinfPi05MetaWorldFP32Engine,
    _atomic_write_json,
    _classify_key,
    _make_mw_env,
    _normalize_actor_sd,
    _paired_compare,
    _reset_mw_crn,
    apply_graft_inplace,
    stable_seed,
)


def _get_37_adarms_specs(engine: RLinfPi05MetaWorldFP32Engine) -> List[Tuple[str, torch.nn.Linear]]:
    """Return ordered list of all 37 (sd_key_prefix, dense_linear_module) in Pi0.5 gemma_expert."""
    ge = engine.model.paligemma_with_expert.gemma_expert.model
    specs: List[Tuple[str, torch.nn.Linear]] = []
    prefix_base = "paligemma_with_expert.gemma_expert.model"
    for i, layer in enumerate(ge.layers):
        specs.append((f"{prefix_base}.layers.{i}.input_layernorm", layer.input_layernorm.dense))
        specs.append((f"{prefix_base}.layers.{i}.post_attention_layernorm", layer.post_attention_layernorm.dense))
    specs.append((f"{prefix_base}.norm", ge.norm.dense))
    assert len(specs) == 37, f"Expected 37 adaRMS modules, found {len(specs)}"
    for pfx, mod in specs:
        assert isinstance(mod, torch.nn.Linear) and mod.in_features == 1024 and mod.out_features == 3072, (
            f"Unexpected adaRMS dense shape at {pfx}: {mod}"
        )
    return specs


def _get_37_adarms_prefixes() -> List[str]:
    prefix_base = "paligemma_with_expert.gemma_expert.model"
    out: List[str] = []
    for i in range(18):
        out.append(f"{prefix_base}.layers.{i}.input_layernorm")
        out.append(f"{prefix_base}.layers.{i}.post_attention_layernorm")
    out.append(f"{prefix_base}.norm")
    assert len(out) == 37
    return out


def compute_exact_ttable(
    sd: Dict[str, torch.Tensor],
    num_steps: int = 5,
) -> torch.Tensor:
    """Compute exact (K, 37, 3072) FP32 adaRMS modulation tensor on Euler grid t_k = 1 - k/K."""
    prefixes = _get_37_adarms_prefixes()
    dt = -1.0 / float(num_steps)
    t_grid = torch.tensor([1.0 + step * dt for step in range(num_steps)], dtype=torch.float32)
    w_in = sd["time_mlp_in.weight"].float()
    b_in = sd["time_mlp_in.bias"].float()
    w_out = sd["time_mlp_out.weight"].float()
    b_out = sd["time_mlp_out.bias"].float()
    dim_t = int(w_in.shape[1])

    H_sin = create_sinusoidal_pos_embedding(t_grid, dim_t, min_period=4e-3, max_period=4.0, device=torch.device("cpu")).float()
    H_mid = F.silu(F.linear(H_sin, w_in, b_in))
    H_out = F.silu(F.linear(H_mid, w_out, b_out))  # (K, 1024)

    rows: List[torch.Tensor] = []
    for pfx in prefixes:
        w = sd[f"{pfx}.dense.weight"].float()
        b = sd[f"{pfx}.dense.bias"].float()
        rows.append(F.linear(H_out, w, b))  # (K, 3072)
    return torch.stack(rows, dim=1).contiguous()  # (K, 37, 3072)


def audit_ttables_zero_gpu(
    sft_dir: pathlib.Path,
    sde_dir: pathlib.Path,
    noise_dir: pathlib.Path,
    num_steps: int = 5,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """0-GPU exact T-Table extraction & activation-space spectral/channel/timestep alignment audit."""
    ns_sft = hashlib.sha256((sft_dir / "norm_stats.json").read_bytes()).hexdigest()
    ns_sde = hashlib.sha256((sde_dir / "norm_stats.json").read_bytes()).hexdigest()
    ns_noise = hashlib.sha256((noise_dir / "norm_stats.json").read_bytes()).hexdigest()
    assert ns_sft == ns_sde == ns_noise, "norm_stats SHA mismatch across SFT/FlowSDE/FlowNoise"

    sft_sd, _ = _normalize_actor_sd(sft_dir)
    sde_sd, _ = _normalize_actor_sd(sde_dir)
    noise_sd, _ = _normalize_actor_sd(noise_dir)

    # Hard VLM lineage check
    for label, rl_sd in [("FlowSDE", sde_sd), ("FlowNoise", noise_sd)]:
        vlm_max = 0.0
        vlm_cnt = 0
        for k in sft_sd:
            if _classify_key(k) == "8_vlm_attn_mlp":
                vlm_cnt += 1
                vlm_max = max(vlm_max, float((rl_sd[k] - sft_sd[k]).abs().max().item()))
        assert vlm_cnt >= 100 and vlm_max == 0.0, f"[{label}] VLM drift detected: {vlm_max}"

    T_sft = compute_exact_ttable(sft_sd, num_steps=num_steps)
    T_sde = compute_exact_ttable(sde_sd, num_steps=num_steps)
    T_noise = compute_exact_ttable(noise_sd, num_steps=num_steps)
    dT_sde = T_sde - T_sft
    dT_noise = T_noise - T_sft

    # Keep only timemod deltas for Step-0 isomorphism verification (free rest of sde_sd / noise_sd)
    sde_tm_deltas = {
        k: (sde_sd[k] - sft_sd[k]).clone()
        for k in sft_sd
        if _classify_key(k) in {"1_time_mlp", "2_expert_adaRMS_ln"}
    }
    del sde_sd, noise_sd
    gc.collect()

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na = float(torch.linalg.norm(a.flatten()).item())
        nb = float(torch.linalg.norm(b.flatten()).item())
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return round(float((a.flatten() @ b.flatten()).item() / (na * nb)), 4)

    def _breakdown(dT: torch.Tensor) -> Dict[str, Any]:
        tot_e = float((dT**2).sum().item())
        ch_slices = {"scale": slice(0, 1024), "shift": slice(1024, 2048), "gate": slice(2048, 3072)}
        ch_e = {
            cname: {
                "l2_norm": round(math.sqrt(float((dT[:, :, sl] ** 2).sum().item())), 4),
                "energy_pct": round(100.0 * float((dT[:, :, sl] ** 2).sum().item()) / max(1e-12, tot_e), 2),
            }
            for cname, sl in ch_slices.items()
        }
        step_e = {
            f"step{k}_t{1.0 - k / num_steps:.1f}": {
                "l2_norm": round(math.sqrt(float((dT[k] ** 2).sum().item())), 4),
                "energy_pct": round(100.0 * float((dT[k] ** 2).sum().item()) / max(1e-12, tot_e), 2),
            }
            for k in range(num_steps)
        }
        # Static (time-mean) vs Dynamic (time-varying) energy decomposition
        dT_mean = dT.mean(dim=0, keepdim=True)
        static_e = float((dT_mean.expand_as(dT) ** 2).sum().item())
        dynamic_e = float(((dT - dT_mean) ** 2).sum().item())
        # Layer-depth breakdown: early (0..5), mid (6..11), late (12..17), final_norm (36)
        early_e = float((dT[:, 0:12, :] ** 2).sum().item())
        mid_e = float((dT[:, 12:24, :] ** 2).sum().item())
        late_e = float((dT[:, 24:36, :] ** 2).sum().item())
        fn_e = float((dT[:, 36:37, :] ** 2).sum().item())
        # Input vs Post-Attn layernorm split
        in_ln_e = float((dT[:, 0:36:2, :] ** 2).sum().item())
        post_ln_e = float((dT[:, 1:36:2, :] ** 2).sum().item())
        return {
            "total_params": int(dT.numel()),
            "size_mb_fp32": round(dT.numel() * 4 / (1024 * 1024), 3),
            "total_l2_norm": round(math.sqrt(tot_e), 4),
            "channel_energy": ch_e,
            "timestep_energy": step_e,
            "static_mean_energy_pct": round(100.0 * static_e / max(1e-12, tot_e), 2),
            "dynamic_timevar_energy_pct": round(100.0 * dynamic_e / max(1e-12, tot_e), 2),
            "depth_energy_pct": {
                "layers_0_5": round(100.0 * early_e / max(1e-12, tot_e), 2),
                "layers_6_11": round(100.0 * mid_e / max(1e-12, tot_e), 2),
                "layers_12_17": round(100.0 * late_e / max(1e-12, tot_e), 2),
                "final_norm": round(100.0 * fn_e / max(1e-12, tot_e), 2),
            },
            "norm_type_energy_pct": {
                "input_layernorm_18": round(100.0 * in_ln_e / max(1e-12, tot_e), 2),
                "post_attn_layernorm_18": round(100.0 * post_ln_e / max(1e-12, tot_e), 2),
                "final_norm_1": round(100.0 * fn_e / max(1e-12, tot_e), 2),
            },
        }

    ch_cos = {
        "overall": _cos(dT_sde, dT_noise),
        "scale": _cos(dT_sde[:, :, 0:1024], dT_noise[:, :, 0:1024]),
        "shift": _cos(dT_sde[:, :, 1024:2048], dT_noise[:, :, 1024:2048]),
        "gate": _cos(dT_sde[:, :, 2048:3072], dT_noise[:, :, 2048:3072]),
        "static_mean": _cos(dT_sde.mean(dim=0), dT_noise.mean(dim=0)),
        "dynamic_timevar": _cos(dT_sde - dT_sde.mean(dim=0, keepdim=True), dT_noise - dT_noise.mean(dim=0, keepdim=True)),
    }
    step_cos = {f"step{k}_t{1.0 - k / num_steps:.1f}": _cos(dT_sde[k], dT_noise[k]) for k in range(num_steps)}

    # Span(T_sft) 5-dim projection & 5-scalar diagonal projection audit
    M_sft = T_sft.reshape(num_steps, -1)  # (K, 113664)
    Q_sft, _ = torch.linalg.qr(M_sft.T)  # (113664, K)
    span_audit: Dict[str, Any] = {}
    for name, dX in [("flowsde", dT_sde), ("flownoise", dT_noise)]:
        M_d = dX.reshape(num_steps, -1)
        proj_span = (M_d @ Q_sft) @ Q_sft.T
        cap_span_pct = round(100.0 * float((proj_span**2).sum().item()) / max(1e-12, float((M_d**2).sum().item())), 2)
        A = torch.linalg.lstsq(M_sft.T, (M_sft + M_d).T).solution.T  # (K, K)
        gammas = [
            round(float((dX[k].flatten() @ T_sft[k].flatten()).item() / max(1e-12, float((T_sft[k] ** 2).sum().item()))), 4)
            for k in range(num_steps)
        ]
        proj_diag = torch.stack([gammas[k] * T_sft[k] for k in range(num_steps)], dim=0)
        cap_diag_pct = round(100.0 * float((proj_diag**2).sum().item()) / max(1e-12, float((dX**2).sum().item())), 2)
        span_audit[name] = {
            "span5_captured_energy_pct": cap_span_pct,
            "orth_residual_energy_pct": round(100.0 - cap_span_pct, 2),
            "diag5_gammas": gammas,
            "diag5_captured_energy_pct": cap_diag_pct,
            "optimal_5x5_A": [[round(float(x), 4) for x in row] for row in A.tolist()],
        }

    audit = {
        "norm_stats_sha256": ns_sft,
        "ttable_shape": list(dT_sde.shape),
        "ttable_params": int(dT_sde.numel()),
        "ttable_param_pct_of_3600M": round(100.0 * dT_sde.numel() / 3_622_000_000.0, 5),
        "flowsde_ttable": _breakdown(dT_sde),
        "flownoise_ttable": _breakdown(dT_noise),
        "cross_algo_ttable_cosine": {"by_channel": ch_cos, "by_timestep": step_cos},
        "span_T_sft_decomposition": span_audit,
    }
    return audit, sft_sd, sde_tm_deltas, T_sft, dT_sde, dT_noise


class TTableHookController:
    """Zero-backbone-mutation hook injector for (K, 37, 3072) FP32 delta_T tables."""

    def __init__(self, engine: RLinfPi05MetaWorldFP32Engine) -> None:
        self.engine = engine
        self.specs = _get_37_adarms_specs(engine)
        self.active_delta: Optional[torch.Tensor] = None  # (K, 37, 3072) on GPU FP32
        self.current_step: int = 0
        self._handles: List[Any] = []
        for idx, (_, dense_mod) in enumerate(self.specs):
            handle = dense_mod.register_forward_hook(self._make_hook(idx))
            self._handles.append(handle)

    def _make_hook(self, idx: int):
        def _hook(_mod: torch.nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            if self.active_delta is None:
                return out
            delta_vec = self.active_delta[self.current_step, idx].to(device=out.device, dtype=out.dtype)
            return out + delta_vec.unsqueeze(0)

        return _hook

    def set_delta(self, delta_table: Optional[torch.Tensor]) -> None:
        if delta_table is None:
            self.active_delta = None
        else:
            assert delta_table.shape == (self.engine.num_steps, 37, 3072), f"Bad T-Table shape: {delta_table.shape}"
            self.active_delta = delta_table.to(device=self.engine.device, dtype=torch.float32).contiguous()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @torch.no_grad()
    def infer_chunk_with_ttable(
        self,
        img_hwc: np.ndarray,
        prompt: str,
        step_seed: int,
    ) -> np.ndarray:
        """Exact step-indexed Euler denoising identical to RLinfPi05MetaWorldFP32Engine.infer_chunk."""
        import cv2
        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, prepare_attention_masks_4d

        eng = self.engine
        k_steps = eng.num_steps
        img = cv2.resize(img_hwc, (eng.resize_size, eng.resize_size), interpolation=cv2.INTER_LINEAR)
        t_img = (
            torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).to(eng.device, dtype=torch.float32)
            / 255.0
            * 2.0
            - 1.0
        )
        t_pad = torch.ones_like(t_img) * -1.0
        images = [t_img, t_pad, t_pad]
        img_masks = [
            torch.ones(1, dtype=torch.bool, device=eng.device),
            torch.zeros(1, dtype=torch.bool, device=eng.device),
            torch.zeros(1, dtype=torch.bool, device=eng.device),
        ]
        lang_tokens, lang_masks = eng._tokenize_openpi(prompt)
        prefix_embs, prefix_pad_masks, prefix_att_masks = eng.model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att4d = prepare_attention_masks_4d(att2d)
        eng.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv = eng.model.paligemma_with_expert.forward(
            attention_mask=att4d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        g = torch.Generator(device=eng.device).manual_seed(int(step_seed))
        x = torch.randn((1, eng.action_horizon, eng.max_action_dim), generator=g, device=eng.device, dtype=torch.float32)

        dt = -1.0 / float(k_steps)
        for step in range(k_steps):
            self.current_step = step
            t_tensor = torch.full((1,), 1.0 + step * dt, dtype=torch.float32, device=eng.device)
            v = eng.model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=pkv,
                x_t=x,
                timestep=t_tensor,
            )
            x = x + dt * v

        sliced = x[:, :, : eng.action_dim]
        unnorm = (sliced + 1.0) / 2.0 * (eng._act_q99 - eng._act_q01 + 1e-6) + eng._act_q01
        return unnorm[0].detach().cpu().numpy().astype(np.float32)


def _build_dissection_tables(
    T_sft: torch.Tensor,
    dT_sde: torch.Tensor,
    dT_noise: torch.Tensor,
) -> Dict[str, Tuple[torch.Tensor, int]]:
    """Return mapping arm_name -> (delta_table (K,37,3072), effective_free_params)."""
    k_steps = int(T_sft.shape[0])
    M_sft = T_sft.reshape(k_steps, -1)
    Q_sft, _ = torch.linalg.qr(M_sft.T)  # (113664, K)

    def _span_and_orth(dX: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M_d = dX.reshape(k_steps, -1)
        span_proj = ((M_d @ Q_sft) @ Q_sft.T).reshape_as(dX)
        orth_res = dX - span_proj
        gammas = [
            float((dX[k].flatten() @ T_sft[k].flatten()).item() / max(1e-12, float((T_sft[k] ** 2).sum().item())))
            for k in range(k_steps)
        ]
        diag_proj = torch.stack([gammas[k] * T_sft[k] for k in range(k_steps)], dim=0)
        return diag_proj, span_proj, orth_res

    sde_diag5, sde_span25, sde_orth = _span_and_orth(dT_sde)
    _, noise_span25, noise_orth = _span_and_orth(dT_noise)

    def _ch(dT: torch.Tensor, start: int, end: int) -> torch.Tensor:
        out = torch.zeros_like(dT)
        out[:, :, start:end] = dT[:, :, start:end]
        return out

    def _steps(dT: torch.Tensor, step_ids: List[int]) -> torch.Tensor:
        out = torch.zeros_like(dT)
        for s in step_ids:
            out[s] = dT[s]
        return out

    dT_mean_const = dT_sde.mean(dim=0, keepdim=True).expand_as(dT_sde).clone()

    return {
        # 1. Theorem 1 Bit-Exact Equivalence (568,320 floats = 0.0157%)
        "ttable_sde_exact": (dT_sde.clone(), int(dT_sde.numel())),
        "ttable_noise_exact": (dT_noise.clone(), int(dT_noise.numel())),
        # 2. Ultra-Low-Dim Span(T_sft) vs Orthogonal Residual Showdown (5 / 25 scalars vs 2.7% / 8.0% orth!)
        "ttable_sde_5scalars_diag": (sde_diag5, k_steps),
        "ttable_sde_25scalars_span": (sde_span25, k_steps * k_steps),
        "ttable_sde_orth_2pct": (sde_orth, int(dT_sde.numel())),
        "ttable_noise_25scalars_span": (noise_span25, k_steps * k_steps),
        "ttable_noise_orth_8pct": (noise_orth, int(dT_noise.numel())),
        # 3. Channel Dissection (Gate 71% vs Scale 28% vs Shift 1.3%)
        "ttable_sde_gate_only": (_ch(dT_sde, 2048, 3072), int(dT_sde.numel() // 3)),
        "ttable_sde_scale_only": (_ch(dT_sde, 0, 1024), int(dT_sde.numel() // 3)),
        "ttable_sde_shift_only": (_ch(dT_sde, 1024, 2048), int(dT_sde.numel() // 3)),
        # 4. Timestep & Time-Invariance Dissection
        "ttable_sde_t10_only": (_steps(dT_sde, [0]), int(dT_sde.numel() // k_steps)),
        "ttable_sde_late_t04_t02": (_steps(dT_sde, [3, 4]), int(2 * dT_sde.numel() // k_steps)),
        "ttable_sde_step_mean_const": (dT_mean_const, int(dT_sde.numel() // k_steps)),
        # 5. Cross-Algorithm Linear Mode Connectivity
        "ttable_sde_noise_avg": (0.5 * (dT_sde + dT_noise), int(dT_sde.numel())),
    }


def eval_ttable_arm(
    ctrl: TTableHookController,
    arm_name: str,
    delta_table: torch.Tensor,
    task_list: List[str],
    task_descriptions: Dict[str, str],
    difficulty_to_tasks: Dict[str, List[str]],
    trials_per_task: int,
    max_steps: int,
    replan_steps: int,
    seed: int,
) -> Dict[str, Any]:
    ctrl.set_delta(delta_table)
    episodes: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for env_name in task_list:
        prompt = task_descriptions[env_name]
        mk_seed = stable_seed(seed, "mw_make", env_name)
        env = _make_mw_env(env_name, make_seed=mk_seed)
        for trial_id in range(trials_per_task):
            ep_seed = stable_seed(seed, "mw_reset", env_name, trial_id)
            _ = _reset_mw_crn(env, trial_id=trial_id, ep_seed=ep_seed)

            success = False
            steps = 0
            chunk: Optional[np.ndarray] = None
            ptr = 0
            replan_idx = 0

            while steps < max_steps:
                if chunk is None or ptr >= replan_steps:
                    img = np.ascontiguousarray(env.render()[::-1, ::-1])
                    step_seed = stable_seed(seed, "flow_noise", env_name, trial_id, replan_idx)
                    chunk = ctrl.infer_chunk_with_ttable(img_hwc=img, prompt=prompt, step_seed=step_seed)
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
    nnz = int((delta_table != 0).sum().item())
    print(
        f"  [{arm_name:26s}] nnz={nnz:6d} | Pooled={pooled_sr:5.1f}% ({n_ok:3d}/{n_tot}) | "
        f"Macro4={macro_sr:5.1f}% | E={tier_srs.get('easy', 0):4.1f} M={tier_srs.get('medium', 0):4.1f} "
        f"H={tier_srs.get('hard', 0):4.1f} VH={tier_srs.get('very_hard', 0):4.1f} | {elapsed:5.1f}s",
        flush=True,
    )
    return {
        "method": arm_name,
        "nnz_params": nnz,
        "n_success": n_ok,
        "n_total": n_tot,
        "pooled_sr_pct": round(pooled_sr, 2),
        "macro4_sr_pct": macro_sr,
        "tier_sr_pct": tier_srs,
        "elapsed_s": round(elapsed, 2),
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P92A W2-07 Exact Finite-Grid T-Table Isomorphism & Mechanistic Dissection")
    parser.add_argument("--sft_dir", type=str, default=SFT_DEFAULT)
    parser.add_argument("--sde_dir", type=str, default=SDE_DEFAULT)
    parser.add_argument("--noise_dir", type=str, default=NOISE_DEFAULT)
    parser.add_argument("--tokenizer_path", type=str, default=TOKENIZER_DEFAULT)
    parser.add_argument("--mw_config_json", type=str, default=str(SCRIPT_DIR / "metaworld_config.json"))
    parser.add_argument(
        "--p90_ref_json",
        type=str,
        default="/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/results/p90_mw_rl_anatomy_full.json",
    )
    parser.add_argument(
        "--out_json",
        type=str,
        default="/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/results/p92a_ttable_dissection.json",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trials_per_task", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--replan_steps", type=int, default=5)
    parser.add_argument("--num_steps", type=int, default=5)
    parser.add_argument("--audit_only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_path = pathlib.Path(args.out_json)
    mw_cfg = json.loads(pathlib.Path(args.mw_config_json).read_text(encoding="utf-8"))
    task_descriptions: Dict[str, str] = mw_cfg["TASK_DESCRIPTIONS"]
    difficulty_to_tasks: Dict[str, List[str]] = mw_cfg["DIFFICULTY_TO_TASKS"]
    all_50_tasks = list(task_descriptions.keys())

    print("=== [STAGE 0] 0-GPU T-Table Extraction & Channel/Timestep Forensic Audit ===", flush=True)
    t0 = time.perf_counter()
    audit, sft_sd, sde_tm_deltas, T_sft, dT_sde, dT_noise = audit_ttables_zero_gpu(
        pathlib.Path(args.sft_dir),
        pathlib.Path(args.sde_dir),
        pathlib.Path(args.noise_dir),
        num_steps=args.num_steps,
    )
    print(f"  0-GPU T-Table Audit PASSED in {time.perf_counter() - t0:.1f}s | shape={audit['ttable_shape']} ({audit['ttable_params']} params = {audit['ttable_param_pct_of_3600M']}%)", flush=True)
    print("  [FlowSDE  Channels]", audit["flowsde_ttable"]["channel_energy"], "| static/dyn:", audit["flowsde_ttable"]["static_mean_energy_pct"], "/", audit["flowsde_ttable"]["dynamic_timevar_energy_pct"], flush=True)
    print("  [FlowSDE  Steps   ]", audit["flowsde_ttable"]["timestep_energy"], flush=True)
    print("  [FlowNoise Channls]", audit["flownoise_ttable"]["channel_energy"], "| static/dyn:", audit["flownoise_ttable"]["static_mean_energy_pct"], "/", audit["flownoise_ttable"]["dynamic_timevar_energy_pct"], flush=True)
    print("  [Cross-Algo T-Table Cosine]", audit["cross_algo_ttable_cosine"], flush=True)

    payload: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["config"] = vars(args)
    payload["ttable_audit"] = audit
    payload.setdefault("results", {})
    _atomic_write_json(out_path, payload)

    if args.audit_only:
        print("=== --audit_only COMPLETE ===", flush=True)
        return

    engine = RLinfPi05MetaWorldFP32Engine(
        ckpt_dir=args.sft_dir,
        tokenizer_path=args.tokenizer_path,
        action_horizon=5,
        num_steps=args.num_steps,
        max_token_len=200,
        norm_mode="quantile",
        device="cuda",
    )

    # SAC Redline 1: Step-0 Bit-Exact Isomorphism Assertion
    # Verify: (a) SFT + zero T-Table == SFT (diff == 0.0)
    #         (b) SFT + dT_sde T-Table (568K, 2.27 MB) == explicit sde_timemod_only weight graft (115.5M) (< 1e-5)
    chk_env = _make_mw_env(all_50_tasks[0], make_seed=stable_seed(args.seed, "mw_make", all_50_tasks[0]))
    _ = _reset_mw_crn(chk_env, trial_id=0, ep_seed=stable_seed(args.seed, "mw_reset", all_50_tasks[0], 0))
    chk_img = np.ascontiguousarray(chk_env.render()[::-1, ::-1])
    chk_prompt = task_descriptions[all_50_tasks[0]]
    chk_env.close()

    # 1. Explicit weight graft reference (115.5M params)
    apply_graft_inplace(engine, sft_sd, sde_tm_deltas)
    chunk_weight_graft = engine.infer_chunk(chk_img, chk_prompt, step_seed=99991)

    # 2. Restore exact SFT backbone & snapshot backbone fingerprint for SAC Redline 2
    apply_graft_inplace(engine, sft_sd, {})
    chunk_sft_direct = engine.infer_chunk(chk_img, chk_prompt, step_seed=99991)

    ctrl = TTableHookController(engine)
    ctrl.set_delta(torch.zeros_like(dT_sde))
    chunk_sft_zero_hook = ctrl.infer_chunk_with_ttable(chk_img, chk_prompt, step_seed=99991)
    diff_zero = float(np.max(np.abs(chunk_sft_direct - chunk_sft_zero_hook)))

    ctrl.set_delta(dT_sde)
    chunk_ttable_sde = ctrl.infer_chunk_with_ttable(chk_img, chk_prompt, step_seed=99991)
    diff_iso = float(np.max(np.abs(chunk_weight_graft - chunk_ttable_sde)))
    diff_vs_sft = float(np.max(np.abs(chunk_sft_direct - chunk_ttable_sde)))

    print(
        f"  [SAC REDLINE 1 ISOMORPHISM] zero_hook_diff={diff_zero:.3e} | "
        f"ttable_vs_115M_weight_graft_diff={diff_iso:.3e} | action_shift_vs_sft={diff_vs_sft:.4f}",
        flush=True,
    )
    assert diff_zero == 0.0, f"Zero T-Table hook not bit-exact with SFT: {diff_zero}"
    assert diff_iso < 1e-5, f"T-Table isomorphism check failed: max_abs_diff={diff_iso}"
    payload["isomorphism_check"] = {
        "zero_hook_vs_sft_max_abs_diff": diff_zero,
        "ttable_568K_vs_weight_graft_115M_max_abs_diff": diff_iso,
        "ttable_sde_vs_sft_max_action_diff": diff_vs_sft,
        "passed": True,
    }
    _atomic_write_json(out_path, payload)

    # Run all 14 dissection arms
    arms = _build_dissection_tables(T_sft, dT_sde, dT_noise)
    print(f"=== [P92A DISSECTION] Running {len(arms)} T-Table Arms on MT50 n={len(all_50_tasks)*args.trials_per_task} CRN ===", flush=True)
    for arm_name, (delta_tbl, eff_params) in arms.items():
        if arm_name in payload["results"]:
            print(f"  [SKIP CACHED] {arm_name}: pooled={payload['results'][arm_name]['pooled_sr_pct']}%", flush=True)
            continue
        res = eval_ttable_arm(
            ctrl=ctrl,
            arm_name=arm_name,
            delta_table=delta_tbl,
            task_list=all_50_tasks,
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            trials_per_task=args.trials_per_task,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
        )
        res["effective_free_params"] = eff_params
        payload["results"][arm_name] = res
        _atomic_write_json(out_path, payload)

    # SAC Redline 2: Hard verify 0.0 backbone drift across all 3.6B parameters
    backbone_max_diff = 0.0
    for k, p in engine.model.named_parameters():
        if k in sft_sd:
            d = float((p.detach().cpu() - sft_sd[k]).abs().max().item())
            if d > backbone_max_diff:
                backbone_max_diff = d
    assert backbone_max_diff == 0.0, f"SAC REDLINE 2 VIOLATED: backbone_max_abs_diff={backbone_max_diff}"
    payload["backbone_zero_drift_check"] = {"backbone_max_abs_diff": backbone_max_diff, "passed": True}
    print(f"  [SAC REDLINE 2 ZERO BACKBONE DRIFT] PASS (backbone_max_abs_diff={backbone_max_diff})", flush=True)

    # Paired comparison against P90 anchors (sft, flowsde_full, flownoise_full, sde_timemod_only, noise_timemod_only)
    p90_path = pathlib.Path(args.p90_ref_json)
    if p90_path.exists():
        p90 = json.loads(p90_path.read_text(encoding="utf-8"))
        ref_sft = p90["results"]["sft"]
        ref_sde_tm = p90["results"]["sde_timemod_only"]
        ref_noise_tm = p90["results"]["noise_timemod_only"]
        ref_sde_full = p90["results"]["flowsde_full"]
        ref_noise_full = p90["results"]["flownoise_full"]

        # Exact episode-level equivalence check vs P90 weight grafts
        sde_ep_diff = sum(
            1
            for a, b in zip(payload["results"]["ttable_sde_exact"]["episodes"], ref_sde_tm["episodes"])
            if a["success"] != b["success"] or a["steps"] != b["steps"]
        )
        noise_ep_diff = sum(
            1
            for a, b in zip(payload["results"]["ttable_noise_exact"]["episodes"], ref_noise_tm["episodes"])
            if a["success"] != b["success"] or a["steps"] != b["steps"]
        )
        payload["closed_loop_isomorphism_vs_p90"] = {
            "ttable_sde_exact_vs_p90_sde_timemod_only_episode_diffs": sde_ep_diff,
            "ttable_noise_exact_vs_p90_noise_timemod_only_episode_diffs": noise_ep_diff,
        }
        summary: List[Dict[str, Any]] = []
        for arm_name in arms:
            r = payload["results"][arm_name]
            ref_rl = ref_noise_full if arm_name.startswith("ttable_noise_") else ref_sde_full
            summary.append(
                {
                    "method": arm_name,
                    "effective_free_params": r.get("effective_free_params", r["nnz_params"]),
                    "pooled_sr_pct": r["pooled_sr_pct"],
                    "macro4_sr_pct": r["macro4_sr_pct"],
                    "tier_sr_pct": r["tier_sr_pct"],
                    "vs_p90_sft": _paired_compare(r, ref_sft),
                    "vs_p90_full_rl": _paired_compare(r, ref_rl),
                }
            )
        payload["summary_vs_p90"] = summary
        print(
            f"=== [P92A CLOSED-LOOP ISOMORPHISM] SDE ep_diffs={sde_ep_diff}/100 | Noise ep_diffs={noise_ep_diff}/100 ===",
            flush=True,
        )

    ctrl.remove()
    _atomic_write_json(out_path, payload)
    print("=== [P92A COMPLETE] ===", flush=True)


if __name__ == "__main__":
    main()
