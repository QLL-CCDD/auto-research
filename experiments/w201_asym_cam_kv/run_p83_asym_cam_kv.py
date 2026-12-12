#!/usr/bin/env python3
"""
Wave 2 / W2-01 (ASYM-CAM-KV) — P83 Pre-Registered Falsification Pilot on 3.3B Pi0.5 + LIBERO 4 Suites.

Incorporates ALL Total-Control & SAC (97fcb750) Forensic Clauses:
  - Part 1 (60s Amdahl Micro-Benchmark Gate): 0.1 ms CUDA Event profiling under BOTH NFE=10 and NFE=2
    (plus NFE=3) comparing Vanilla-Full (968 tok), Vanilla-DenseTrim (~532 tok, mathematically equivalent),
    Base-Only, Wrist-Only, and AsymKV (Refresh/Hit -> amortized K=4, 8, inf).
    Hard early-stop gate: if BOTH NFE=10 and NFE=2 K=8 speedups vs Vanilla-DenseTrim are < 1.35x, stop immediately.
  - Part 2 (Closed-Loop Paired CRN across all 4 LIBERO suites: spatial, object, goal, libero_10; 6x4=24 pairs):
    Ordered fastest-falsification-first with incremental UTF-8 (no-BOM) JSON checkpointing:
      1) vanilla_dense_trim_rep5      : Fair strong baseline (no empty cam, no trailing lang PAD, rep=5)
      2) ablation_blockcausal_K1      : SAC Clause 2 — Zero-staleness topology ablation (K=1 fresh base, block-causal KV)
      3) ours_slowbase_fastwrist_K8   : Ours K=8 (base+lang KV refreshed every 8 replans; wrist dense inc-prefill)
      4) ours_slowbase_fastwrist_Kinf : SAC Clause 1 — Static t=0 base forever (tests single-stage vs LIBERO-10 boundary)
      5) ours_slowbase_fastwrist_K4   : Ours K=4
      6) veto1_base_only_rep5         : SAC Clause 1 — Veto-1 trivial opponent (drop wrist camera completely)
      7) veto1_wrist_only_rep5        : SAC Clause 1 — Veto-1 trivial opponent (drop base camera completely)
      8) veto1_longer_replan_rep10    : Total-Control Veto-1 trivial opponent (no KV cache, replan_steps=10)
      9) reverse_fastbase_slowwrist_K8: Reverse causal control (wrist+lang KV every 8 replans; base inc-prefill)
     10) uniform_skip_all_K8          : Uniform skip baseline (reuse full prefix KV for 8 replans)
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

VLA_CF_ROOT = "/root/gpufree-data/vla_flow_tts/VLA-CF"
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(VLA_CF_ROOT, ".libero"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
if VLA_CF_ROOT not in sys.path:
    sys.path.insert(0, VLA_CF_ROOT)

import cv2
import numpy as np
import sentencepiece as spm
import torch
from safetensors.torch import load_file as safetensors_load_file
from transformers.cache_utils import DynamicCache

_orig_torch_load = torch.load


def _compat_torch_load(*args: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _compat_torch_load  # type: ignore[assignment]

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from lerobot.policies.pi05.modeling_pi05 import (
    PI05Policy,
    make_att_2d_masks,
    prepare_attention_masks_4d,
)

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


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


def clone_kv_cache(kv: DynamicCache) -> DynamicCache:
    return DynamicCache(tuple((k.clone(), v.clone(), sw) for k, v, sw in kv))


class AsymCamPi05Engine:
    """Strict FP32 Pi0.5 engine with exact RoPE-preserving dense block KV caching."""

    def __init__(
        self,
        ckpt_dir: str = "/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic/checkpoints/rlinf_pi05_libero130_sft",
        tokenizer_path: str = "/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model",
        resize_size: int = 224,
        action_horizon: int = 10,
        num_steps: int = 10,
        max_token_len: int = 200,
        device: str = "cuda",
    ) -> None:
        self.ckpt_dir = pathlib.Path(ckpt_dir)
        self.resize_size = int(resize_size)
        self.action_horizon = int(action_horizon)
        self.num_steps = int(num_steps)
        self.max_token_len = int(max_token_len)
        self.device = torch.device(device)

        cfg = PI05Policy.config_class.from_pretrained(str(self.ckpt_dir))
        cfg.device = str(self.device)
        cfg.dtype = "float32"
        cfg.chunk_size = self.action_horizon
        self.policy = PI05Policy(cfg)

        raw_sd = safetensors_load_file(str(self.ckpt_dir / "model.safetensors"), device="cpu")
        actor_sd = {k: v.to(dtype=torch.float32) for k, v in raw_sd.items() if not k.startswith("value_head.")}
        ek = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        lk = "paligemma_with_expert.paligemma.lm_head.weight"
        if ek not in actor_sd and lk in actor_sd:
            actor_sd[ek] = actor_sd[lk].clone()

        load_res = self.policy.model.load_state_dict(actor_sd, strict=False)
        self.policy.to(device=self.device, dtype=torch.float32).eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)
            assert p.dtype == torch.float32

        self.model = self.policy.model
        self.model.config.chunk_size = self.action_horizon
        self.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        self.action_dim = 7
        self.max_action_dim = 32
        self._sp = spm.SentencePieceProcessor(model_file=tokenizer_path)

        ns = json.loads((self.ckpt_dir / "norm_stats.json").read_text(encoding="utf-8"))["norm_stats"]
        self._act_q01 = torch.tensor(ns["actions"]["q01"][: self.action_dim], dtype=torch.float32, device=self.device)
        self._act_q99 = torch.tensor(ns["actions"]["q99"][: self.action_dim], dtype=torch.float32, device=self.device)

        self.audit_info = {
            "ckpt_dir": str(self.ckpt_dir),
            "runtime_dtype": "torch.float32",
            "action_horizon": self.action_horizon,
            "num_steps": self.num_steps,
            "missing_keys": list(load_res.missing_keys),
            "unexpected_keys": list(load_res.unexpected_keys),
        }
        del raw_sd, actor_sd
        gc.collect()
        self.reset_cache()

    def reset_cache(self) -> None:
        self._cached_static_kv: Optional[DynamicCache] = None
        self._cached_static_pad: Optional[torch.Tensor] = None
        self._cached_full_kv: Optional[DynamicCache] = None
        self._cached_full_pad: Optional[torch.Tensor] = None
        self._cached_lang_emb: Optional[torch.Tensor] = None
        self._cached_lang_len: int = 0
        self._cached_prompt_str: Optional[str] = None

    def _img_to_tensor(self, img_hwc: np.ndarray) -> torch.Tensor:
        rsz = self.resize_size
        img = cv2.resize(img_hwc, (rsz, rsz), interpolation=cv2.INTER_LINEAR)
        return (
            torch.from_numpy(np.ascontiguousarray(img))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32)
            / 255.0
            * 2.0
            - 1.0
        )

    def _tokenize(self, prompt: str, trim_pad: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        toks = list(self._sp.encode(cleaned, add_bos=True)) + list(self._sp.encode("\n"))
        toks = toks[: self.max_token_len]
        if trim_pad:
            mask = [True] * len(toks)
        else:
            n = len(toks)
            mask = [True] * n + [False] * (self.max_token_len - n)
            toks = toks + [0] * (self.max_token_len - n)
        return (
            torch.tensor([toks], dtype=torch.long, device=self.device),
            torch.tensor([mask], dtype=torch.bool, device=self.device),
        )

    def _embed_lang_trimmed(self, prompt: str) -> Tuple[torch.Tensor, int]:
        if self._cached_prompt_str == prompt and self._cached_lang_emb is not None:
            return self._cached_lang_emb, self._cached_lang_len
        lang_tokens, _ = self._tokenize(prompt, trim_pad=True)
        # Match lerobot PI05Pytorch.embed_prefix verbatim (NO extra sqrt(D) scaling; GemmaModel scales internally)
        emb = self.model.paligemma_with_expert.embed_language_tokens(lang_tokens)
        self._cached_prompt_str = prompt
        self._cached_lang_emb = emb
        self._cached_lang_len = int(emb.shape[1])
        return emb, self._cached_lang_len

    def _embed_single_image(self, img_hwc: np.ndarray) -> torch.Tensor:
        return self.model.paligemma_with_expert.embed_image(self._img_to_tensor(img_hwc))

    def _denoise(self, prefix_pad_masks: torch.Tensor, pkv: DynamicCache, step_seed: int, num_steps: Optional[int] = None) -> np.ndarray:
        n_steps = int(num_steps or self.num_steps)
        g = torch.Generator(device=self.device).manual_seed(int(step_seed))
        x = torch.randn((1, self.action_horizon, self.max_action_dim), generator=g, device=self.device, dtype=torch.float32)
        dt = -1.0 / n_steps
        for step in range(n_steps):
            t_tensor = torch.full((1,), 1.0 + step * dt, dtype=torch.float32, device=self.device)
            v = self.model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv, x_t=x, timestep=t_tensor)
            x = x + dt * v
        sliced = x[:, :, : self.action_dim]
        unnorm = (sliced + 1.0) / 2.0 * (self._act_q99 - self._act_q01 + 1e-6) + self._act_q01
        return unnorm[0].detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def infer_vanilla_full(self, base_img: np.ndarray, wrist_img: np.ndarray, prompt: str, step_seed: int, num_steps: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, float]]:
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        ev[0].record()
        t_base = self._img_to_tensor(base_img)
        t_wrist = self._img_to_tensor(wrist_img)
        images = [t_base, t_wrist, torch.ones_like(t_base) * -1.0]
        img_masks = [
            torch.ones(1, dtype=torch.bool, device=self.device),
            torch.ones(1, dtype=torch.bool, device=self.device),
            torch.zeros(1, dtype=torch.bool, device=self.device),
        ]
        lang_tokens, lang_masks = self._tokenize(prompt, trim_pad=False)
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        ev[1].record()
        att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att4d = prepare_attention_masks_4d(att2d)
        _, pkv = self.model.paligemma_with_expert.forward(
            attention_mask=att4d, position_ids=pos_ids, past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True
        )
        ev[2].record()
        chunk = self._denoise(prefix_pad_masks, pkv, step_seed, num_steps=num_steps)
        ev[3].record()
        torch.cuda.synchronize()
        return chunk, {
            "embed_ms": ev[0].elapsed_time(ev[1]),
            "prefill_ms": ev[1].elapsed_time(ev[2]),
            "denoise_ms": ev[2].elapsed_time(ev[3]),
            "total_ms": ev[0].elapsed_time(ev[3]),
        }

    @torch.no_grad()
    def infer_dense_trim(self, base_img: np.ndarray, wrist_img: np.ndarray, prompt: str, step_seed: int, num_steps: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, float]]:
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        ev[0].record()
        base_emb = self._embed_single_image(base_img)
        wrist_emb = self._embed_single_image(wrist_img)
        lang_emb, l_len = self._embed_lang_trimmed(prompt)
        prefix_embs = torch.cat([base_emb, wrist_emb, lang_emb], dim=1)
        total_len = 512 + l_len
        prefix_pad = torch.ones((1, total_len), dtype=torch.bool, device=self.device)
        ev[1].record()
        att4d = torch.zeros((1, 1, total_len, total_len), dtype=torch.float32, device=self.device)
        pos_ids = torch.arange(total_len, dtype=torch.long, device=self.device).unsqueeze(0)
        _, pkv = self.model.paligemma_with_expert.forward(
            attention_mask=att4d, position_ids=pos_ids, past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True
        )
        ev[2].record()
        chunk = self._denoise(prefix_pad, pkv, step_seed, num_steps=num_steps)
        ev[3].record()
        torch.cuda.synchronize()
        return chunk, {
            "embed_ms": ev[0].elapsed_time(ev[1]),
            "prefill_ms": ev[1].elapsed_time(ev[2]),
            "denoise_ms": ev[2].elapsed_time(ev[3]),
            "total_ms": ev[0].elapsed_time(ev[3]),
        }

    @torch.no_grad()
    def infer_single_cam(self, base_img: np.ndarray, wrist_img: np.ndarray, prompt: str, step_seed: int, active_cam: str, num_steps: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, float]]:
        """SAC Clause 1 Veto-1 opponent: Base-Only or Wrist-Only (exact native RoPE positions preserved)."""
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        ev[0].record()
        img = base_img if active_cam == "base" else wrist_img
        cam_emb = self._embed_single_image(img)
        lang_emb, l_len = self._embed_lang_trimmed(prompt)
        prefix_embs = torch.cat([cam_emb, lang_emb], dim=1)
        total_len = 256 + l_len
        prefix_pad = torch.ones((1, total_len), dtype=torch.bool, device=self.device)
        ev[1].record()
        cam_pos = torch.arange(0, 256, dtype=torch.long, device=self.device) if active_cam == "base" else torch.arange(256, 512, dtype=torch.long, device=self.device)
        lang_pos = torch.arange(512, 512 + l_len, dtype=torch.long, device=self.device)
        pos_ids = torch.cat([cam_pos, lang_pos], dim=0).unsqueeze(0)
        att4d = torch.zeros((1, 1, total_len, total_len), dtype=torch.float32, device=self.device)
        _, pkv = self.model.paligemma_with_expert.forward(
            attention_mask=att4d, position_ids=pos_ids, past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True
        )
        ev[2].record()
        chunk = self._denoise(prefix_pad, pkv, step_seed, num_steps=num_steps)
        ev[3].record()
        torch.cuda.synchronize()
        return chunk, {
            "embed_ms": ev[0].elapsed_time(ev[1]),
            "prefill_ms": ev[1].elapsed_time(ev[2]),
            "denoise_ms": ev[2].elapsed_time(ev[3]),
            "total_ms": ev[0].elapsed_time(ev[3]),
        }

    @torch.no_grad()
    def infer_asym_kv(
        self,
        base_img: np.ndarray,
        wrist_img: np.ndarray,
        prompt: str,
        step_seed: int,
        replan_idx: int,
        refresh_k: int,  # use >= 100000 for K=inf (t0 only)
        slow_cam: str = "base",
        num_steps: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        ev[0].record()
        is_refresh = (replan_idx == 0) or (refresh_k > 0 and (replan_idx % refresh_k == 0)) or (self._cached_static_kv is None)
        lang_emb, l_len = self._embed_lang_trimmed(prompt)

        if is_refresh:
            slow_img = base_img if slow_cam == "base" else wrist_img
            slow_emb = self._embed_single_image(slow_img)
            static_embs = torch.cat([slow_emb, lang_emb], dim=1)
            s_len = 256 + l_len
            slow_pos = torch.arange(0, 256, dtype=torch.long, device=self.device) if slow_cam == "base" else torch.arange(256, 512, dtype=torch.long, device=self.device)
            lang_pos = torch.arange(512, 512 + l_len, dtype=torch.long, device=self.device)
            static_pos = torch.cat([slow_pos, lang_pos], dim=0).unsqueeze(0)
            static_att4d = torch.zeros((1, 1, s_len, s_len), dtype=torch.float32, device=self.device)
            _, static_kv = self.model.paligemma_with_expert.forward(
                attention_mask=static_att4d, position_ids=static_pos, past_key_values=None, inputs_embeds=[static_embs, None], use_cache=True
            )
            self._cached_static_kv = static_kv
            self._cached_static_pad = torch.ones((1, s_len), dtype=torch.bool, device=self.device)

        fast_img = wrist_img if slow_cam == "base" else base_img
        fast_emb = self._embed_single_image(fast_img)
        ev[1].record()

        s_len = int(self._cached_static_pad.shape[1])
        total_len = s_len + 256
        fast_pos = (
            torch.arange(256, 512, dtype=torch.long, device=self.device).unsqueeze(0)
            if slow_cam == "base"
            else torch.arange(0, 256, dtype=torch.long, device=self.device).unsqueeze(0)
        )
        inc_att4d = torch.zeros((1, 1, 256, total_len), dtype=torch.float32, device=self.device)
        kv_work = clone_kv_cache(self._cached_static_kv)
        _, merged_kv = self.model.paligemma_with_expert.forward(
            attention_mask=inc_att4d, position_ids=fast_pos, past_key_values=kv_work, inputs_embeds=[fast_emb, None], use_cache=True
        )
        merged_pad = torch.ones((1, total_len), dtype=torch.bool, device=self.device)
        ev[2].record()

        chunk = self._denoise(merged_pad, merged_kv, step_seed, num_steps=num_steps)
        ev[3].record()
        torch.cuda.synchronize()
        return chunk, {
            "is_refresh": float(is_refresh),
            "embed_plus_refresh_ms": ev[0].elapsed_time(ev[1]),
            "inc_prefill_ms": ev[1].elapsed_time(ev[2]),
            "denoise_ms": ev[2].elapsed_time(ev[3]),
            "total_ms": ev[0].elapsed_time(ev[3]),
        }

    @torch.no_grad()
    def infer_uniform_skip_kv(self, base_img: np.ndarray, wrist_img: np.ndarray, prompt: str, step_seed: int, replan_idx: int, refresh_k: int) -> Tuple[np.ndarray, Dict[str, float]]:
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        ev[0].record()
        is_refresh = (replan_idx % refresh_k == 0) or (self._cached_full_kv is None)
        if is_refresh:
            base_emb = self._embed_single_image(base_img)
            wrist_emb = self._embed_single_image(wrist_img)
            lang_emb, l_len = self._embed_lang_trimmed(prompt)
            prefix_embs = torch.cat([base_emb, wrist_emb, lang_emb], dim=1)
            total_len = 512 + l_len
            att4d = torch.zeros((1, 1, total_len, total_len), dtype=torch.float32, device=self.device)
            pos_ids = torch.arange(total_len, dtype=torch.long, device=self.device).unsqueeze(0)
            _, pkv = self.model.paligemma_with_expert.forward(
                attention_mask=att4d, position_ids=pos_ids, past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True
            )
            self._cached_full_kv = pkv
            self._cached_full_pad = torch.ones((1, total_len), dtype=torch.bool, device=self.device)
        ev[1].record()
        chunk = self._denoise(self._cached_full_pad, self._cached_full_kv, step_seed)
        ev[2].record()
        torch.cuda.synchronize()
        return chunk, {
            "is_refresh": float(is_refresh),
            "prefill_ms": ev[0].elapsed_time(ev[1]),
            "denoise_ms": ev[1].elapsed_time(ev[2]),
            "total_ms": ev[0].elapsed_time(ev[2]),
        }


def run_part1_profiling(engine: AsymCamPi05Engine) -> Dict[str, Any]:
    """SAC Clause 3: 60s Amdahl Micro-Benchmark Gate under NFE=10, NFE=3, and NFE=2."""
    rng = np.random.default_rng(42)
    base_img = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    wrist_img = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    prompt = "pick up the black bowl between the plate and the ramekin and place it on the plate"

    c_full, _ = engine.infer_vanilla_full(base_img, wrist_img, prompt, step_seed=12345, num_steps=10)
    c_trim, _ = engine.infer_dense_trim(base_img, wrist_img, prompt, step_seed=12345, num_steps=10)
    max_abs_diff = float(np.max(np.abs(c_full - c_trim)))
    mean_abs_diff = float(np.mean(np.abs(c_full - c_trim)))
    assert max_abs_diff < 1e-4, f"DenseTrim NOT equivalent to Vanilla-Full: max_abs_diff={max_abs_diff:.6f}"

    engine.reset_cache()
    for i in range(6):
        engine.infer_vanilla_full(base_img, wrist_img, prompt, step_seed=i, num_steps=10)
        engine.infer_dense_trim(base_img, wrist_img, prompt, step_seed=i, num_steps=10)
        engine.infer_single_cam(base_img, wrist_img, prompt, step_seed=i, active_cam="base", num_steps=10)
        engine.infer_asym_kv(base_img, wrist_img, prompt, step_seed=i, replan_idx=i, refresh_k=8, slow_cam="base", num_steps=10)

    def bench(fn, n_runs: int = 25) -> Dict[str, float]:
        stats = collections.defaultdict(list)
        for i in range(n_runs):
            _, tdict = fn(i)
            for k, v in tdict.items():
                stats[k].append(v)
        return {k: round(float(np.mean(vs)), 3) for k, vs in stats.items()}

    prof: Dict[str, Any] = {
        "equivalence_full_vs_dense_trim": {"max_abs_diff": max_abs_diff, "mean_abs_diff": mean_abs_diff},
        "regimes": {},
    }

    for key_lbl, n_st in [("nfe10", 10), ("nfe3", 3), ("nfe2", 2)]:
        b_full = bench(lambda i: engine.infer_vanilla_full(base_img, wrist_img, prompt, step_seed=i, num_steps=n_st))
        b_trim = bench(lambda i: engine.infer_dense_trim(base_img, wrist_img, prompt, step_seed=i, num_steps=n_st))
        b_base_only = bench(lambda i: engine.infer_single_cam(base_img, wrist_img, prompt, step_seed=i, active_cam="base", num_steps=n_st))

        engine.reset_cache()
        engine.infer_asym_kv(base_img, wrist_img, prompt, step_seed=0, replan_idx=0, refresh_k=100000, slow_cam="base", num_steps=n_st)
        b_hit = bench(lambda i: engine.infer_asym_kv(base_img, wrist_img, prompt, step_seed=i, replan_idx=i + 1, refresh_k=100000, slow_cam="base", num_steps=n_st))
        b_ref = bench(lambda i: engine.infer_asym_kv(base_img, wrist_img, prompt, step_seed=i, replan_idx=0, refresh_k=1, slow_cam="base", num_steps=n_st), n_runs=15)

        amort_k4 = (b_ref["total_ms"] + 3.0 * b_hit["total_ms"]) / 4.0
        amort_k8 = (b_ref["total_ms"] + 7.0 * b_hit["total_ms"]) / 8.0
        amort_kinf = b_hit["total_ms"]
        prof["regimes"][key_lbl] = {
            "vanilla_full": b_full,
            "vanilla_dense_trim": b_trim,
            "base_only": b_base_only,
            "asym_kv_refresh_step": b_ref,
            "asym_kv_hit_step": b_hit,
            "amortized_K4_ms": round(amort_k4, 3),
            "amortized_K8_ms": round(amort_k8, 3),
            "amortized_Kinf_ms": round(amort_kinf, 3),
            "speedup_K4_vs_dense_trim": round(b_trim["total_ms"] / amort_k4, 3),
            "speedup_K8_vs_dense_trim": round(b_trim["total_ms"] / amort_k8, 3),
            "speedup_Kinf_vs_dense_trim": round(b_trim["total_ms"] / amort_kinf, 3),
            "speedup_K8_vs_vanilla_full": round(b_full["total_ms"] / amort_k8, 3),
            "prefill_share_of_dense_trim_pct": round((b_trim["embed_ms"] + b_trim["prefill_ms"]) / max(1e-6, b_trim["total_ms"]) * 100.0, 2),
        }

    s10 = prof["regimes"]["nfe10"]["speedup_K8_vs_dense_trim"]
    s2 = prof["regimes"]["nfe2"]["speedup_K8_vs_dense_trim"]
    prof["amdahl_gate"] = {
        "nfe10_k8_speedup_vs_dense_trim": s10,
        "nfe2_k8_speedup_vs_dense_trim": s2,
        "pass_ge_1_35x_either_regime": bool(max(s10, s2) >= 1.35),
    }
    return prof


def run_method_closed_loop(
    engine: AsymCamPi05Engine,
    method_name: str,
    plan: List[Tuple[str, List[int], int]],
    seed: int = 7,
    num_steps: int = 10,
) -> Dict[str, Any]:
    benchmark_dict = benchmark.get_benchmark_dict()
    episodes: List[Dict[str, Any]] = []
    t0_all = time.perf_counter()
    replan_steps = 10 if method_name == "veto1_longer_replan_rep10" else 5

    for suite_name, task_ids, trials in plan:
        task_suite = benchmark_dict[suite_name]()
        max_steps = SUITE_MAX_STEPS[suite_name]

        for task_id in task_ids:
            task = task_suite.get_task(task_id)
            init_states = task_suite.get_task_init_states(task_id)
            bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=LIBERO_ENV_RESOLUTION, camera_widths=LIBERO_ENV_RESOLUTION)
            env.seed(seed)
            prompt = str(task.language)

            for ep_idx in range(trials):
                engine.reset_cache()
                env.reset()
                obs = env.set_init_state(init_states[ep_idx])
                action_plan: collections.deque = collections.deque()

                t = 0
                replan_idx = 0
                done = False
                infer_ms_list: List[float] = []
                t_ep0 = time.perf_counter()

                while t < max_steps + 10:
                    if t < 10:
                        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    if not action_plan:
                        base_img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        s_seed = stable_seed(suite_name, task_id, ep_idx, t)

                        if method_name in {"vanilla_dense_trim_rep5", "veto1_longer_replan_rep10"}:
                            chunk, tdict = engine.infer_dense_trim(base_img, wrist_img, prompt, s_seed, num_steps=num_steps)
                        elif method_name == "ablation_blockcausal_K1":
                            chunk, tdict = engine.infer_asym_kv(base_img, wrist_img, prompt, s_seed, replan_idx, refresh_k=1, slow_cam="base", num_steps=num_steps)
                        elif method_name == "ours_slowbase_fastwrist_K4":
                            chunk, tdict = engine.infer_asym_kv(base_img, wrist_img, prompt, s_seed, replan_idx, refresh_k=4, slow_cam="base", num_steps=num_steps)
                        elif method_name == "ours_slowbase_fastwrist_K8":
                            chunk, tdict = engine.infer_asym_kv(base_img, wrist_img, prompt, s_seed, replan_idx, refresh_k=8, slow_cam="base", num_steps=num_steps)
                        elif method_name == "ours_slowbase_fastwrist_Kinf":
                            chunk, tdict = engine.infer_asym_kv(base_img, wrist_img, prompt, s_seed, replan_idx, refresh_k=100000, slow_cam="base", num_steps=num_steps)
                        elif method_name == "veto1_base_only_rep5":
                            chunk, tdict = engine.infer_single_cam(base_img, wrist_img, prompt, s_seed, active_cam="base", num_steps=num_steps)
                        elif method_name == "veto1_wrist_only_rep5":
                            chunk, tdict = engine.infer_single_cam(base_img, wrist_img, prompt, s_seed, active_cam="wrist", num_steps=num_steps)
                        elif method_name == "reverse_fastbase_slowwrist_K8":
                            chunk, tdict = engine.infer_asym_kv(base_img, wrist_img, prompt, s_seed, replan_idx, refresh_k=8, slow_cam="wrist", num_steps=num_steps)
                        elif method_name == "uniform_skip_all_K8":
                            chunk, tdict = engine.infer_uniform_skip_kv(base_img, wrist_img, prompt, s_seed, replan_idx, refresh_k=8)
                        else:
                            raise ValueError(method_name)

                        infer_ms_list.append(float(tdict["total_ms"]))
                        action_plan.extend(chunk[:replan_steps])
                        replan_idx += 1

                    act = action_plan.popleft()
                    obs, _, done, _ = env.step(act.tolist())
                    if done:
                        break
                    t += 1

                ctrl_steps = max(1, t - 10)
                total_infer_ms = float(sum(infer_ms_list))
                episodes.append(
                    {
                        "pair_id": f"{suite_name}|t{task_id:02d}|e{ep_idx:02d}",
                        "suite": suite_name,
                        "task_id": int(task_id),
                        "episode_idx": int(ep_idx),
                        "success": bool(done),
                        "ctrl_steps": int(ctrl_steps),
                        "n_replans": int(replan_idx),
                        "mean_infer_ms": round(float(np.mean(infer_ms_list)) if infer_ms_list else 0.0, 3),
                        "infer_ms_per_ctrl_step": round(total_infer_ms / ctrl_steps, 3),
                        "elapsed_s": round(time.perf_counter() - t_ep0, 2),
                    }
                )

            env.close()
            del env

    n = len(episodes)
    per_suite = {}
    for s_name, _, _ in plan:
        sub = [e for e in episodes if e["suite"] == s_name]
        per_suite[s_name] = {
            "n": len(sub),
            "success_rate": round(sum(int(e["success"]) for e in sub) / max(1, len(sub)), 6),
            "mean_infer_ms": round(float(np.mean([e["mean_infer_ms"] for e in sub])), 3),
            "infer_ms_per_ctrl_step": round(float(np.mean([e["infer_ms_per_ctrl_step"] for e in sub])), 3),
        }

    return {
        "method": method_name,
        "replan_steps": replan_steps,
        "n_episodes": n,
        "success_count": sum(int(e["success"]) for e in episodes),
        "success_rate": round(sum(int(e["success"]) for e in episodes) / max(1, n), 6),
        "mean_infer_ms": round(float(np.mean([e["mean_infer_ms"] for e in episodes])), 3),
        "mean_infer_ms_per_ctrl_step": round(float(np.mean([e["infer_ms_per_ctrl_step"] for e in episodes])), 3),
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "per_suite": per_suite,
        "episodes": episodes,
    }


def paired_cmp(ref_eps: List[Dict[str, Any]], cmp_eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    r_map = {e["pair_id"]: bool(e["success"]) for e in ref_eps}
    c_map = {e["pair_id"]: bool(e["success"]) for e in cmp_eps}
    ids = sorted(r_map.keys())
    assert ids == sorted(c_map.keys())
    n = len(ids)
    n11 = n10 = n01 = n00 = 0
    for pid in ids:
        a, b = r_map[pid], c_map[pid]
        if a and b:
            n11 += 1
        elif a and not b:
            n10 += 1
        elif (not a) and b:
            n01 += 1
        else:
            n00 += 1
    r_sr = (n11 + n10) / max(1, n)
    c_sr = (n11 + n01) / max(1, n)
    return {
        "n": n,
        "ref_sr": round(r_sr, 6),
        "cmp_sr": round(c_sr, 6),
        "delta_cmp_minus_ref_pp": round((c_sr - r_sr) * 100.0, 3),
        "n10_ref1_cmp0": n10,
        "n01_ref0_cmp1": n01,
        "mcnemar_exact_two_sided_p": round(exact_mcnemar_two_sided(n10, n01), 6),
    }


def save_json_utf8(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_json", default="/root/gpufree-data/contrarian_2026/w201_asym_cam_kv/results/p83_w201_asym_cam_kv.json")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num_steps", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_path = pathlib.Path(args.out_json)
    t_all0 = time.perf_counter()

    engine = AsymCamPi05Engine(device="cuda", num_steps=args.num_steps)
    print(f"Engine loaded: {json.dumps(engine.audit_info)}", flush=True)

    print("\n=== Part 1: 60s Amdahl Micro-Benchmark Gate (NFE=10, 3, 2) ===", flush=True)
    prof = run_part1_profiling(engine)
    print(json.dumps(prof, indent=2), flush=True)

    results: Dict[str, Any] = {
        "experiment": "P83_W201_ASYM_CAM_KV_PILOT",
        "smoke": bool(args.smoke),
        "timestamp_start": time.strftime("%Y-%m-%d %H:%M:%S"),
        "audit": engine.audit_info,
        "part1_profiling": prof,
        "part2_methods": {},
    }
    save_json_utf8(out_path, results)

    # SAC Clause 3 Hard Early-Stop Gate (60s): stop immediately if BOTH NFE=10 and NFE=2 K=8 speedups < 1.35x
    if not prof["amdahl_gate"]["pass_ge_1_35x_either_regime"]:
        results["comparison"] = {
            "preregistered_gate": {
                "amdahl_gate_passed": False,
                "verdict": "STOP_AMDAHL_BOTTLENECK_60S_GATE",
            }
        }
        results["timestamp_end"] = time.strftime("%Y-%m-%d %H:%M:%S")
        results["total_elapsed_s"] = round(time.perf_counter() - t_all0, 2)
        save_json_utf8(out_path, results)
        print("EARLY STOP: Failed 60s Amdahl >= 1.35x gate in BOTH NFE=10 and NFE=2!", flush=True)
        return

    if args.smoke:
        plan = [("libero_object", [0], 1)]
        methods = [
            "vanilla_dense_trim_rep5",
            "ablation_blockcausal_K1",
            "ours_slowbase_fastwrist_K8",
            "veto1_base_only_rep5",
            "veto1_wrist_only_rep5",
        ]
    else:
        plan = [
            ("libero_spatial", list(range(6)), 1),
            ("libero_object", list(range(6)), 1),
            ("libero_goal", list(range(6)), 1),
            ("libero_10", list(range(6)), 1),
        ]
        methods = [
            "vanilla_dense_trim_rep5",
            "ablation_blockcausal_K1",
            "ours_slowbase_fastwrist_K8",
            "ours_slowbase_fastwrist_Kinf",
            "ours_slowbase_fastwrist_K4",
            "veto1_base_only_rep5",
            "veto1_wrist_only_rep5",
            "veto1_longer_replan_rep10",
            "reverse_fastbase_slowwrist_K8",
            "uniform_skip_all_K8",
        ]

    for m in methods:
        print(f"\n=== Part 2 Running method: {m} ===", flush=True)
        mres = run_method_closed_loop(engine, m, plan, seed=args.seed, num_steps=args.num_steps)
        results["part2_methods"][m] = mres
        print(
            f"  DONE {m}: SR={mres['success_rate']*100:.1f}% ({mres['success_count']}/{mres['n_episodes']}), "
            f"L10={mres['per_suite'].get('libero_10', {}).get('success_rate', -1)*100:.1f}%, "
            f"mean_infer_ms={mres['mean_infer_ms']}, ms/ctrl_step={mres['mean_infer_ms_per_ctrl_step']}, "
            f"elapsed={mres['elapsed_s']}s",
            flush=True,
        )
        save_json_utf8(out_path, results)

    if args.smoke:
        v_sr = results["part2_methods"]["vanilla_dense_trim_rep5"]["success_rate"]
        assert v_sr == 1.0, f"Smoke Vanilla-DenseTrim SR={v_sr} != 1.0 on libero_object#0!"
    else:
        pm = results["part2_methods"]
        v_eps = pm["vanilla_dense_trim_rep5"]["episodes"]
        o8_eps = pm["ours_slowbase_fastwrist_K8"]["episodes"]
        ok1_eps = pm["ablation_blockcausal_K1"]["episodes"]
        oinf_eps = pm["ours_slowbase_fastwrist_Kinf"]["episodes"]
        o4_eps = pm["ours_slowbase_fastwrist_K4"]["episodes"]
        bo_eps = pm["veto1_base_only_rep5"]["episodes"]
        wo_eps = pm["veto1_wrist_only_rep5"]["episodes"]
        r10_eps = pm["veto1_longer_replan_rep10"]["episodes"]
        rev_eps = pm["reverse_fastbase_slowwrist_K8"]["episodes"]
        uni_eps = pm["uniform_skip_all_K8"]["episodes"]

        v_ms = pm["vanilla_dense_trim_rep5"]["mean_infer_ms"]
        o8_ms = pm["ours_slowbase_fastwrist_K8"]["mean_infer_ms"]
        speedup_vs_trim = round(v_ms / max(1e-6, o8_ms), 3)

        cmp_summary = {
            "speedup_K8_vs_dense_trim_closed_loop": speedup_vs_trim,
            "speedup_K8_vs_dense_trim_nfe2_profiled": prof["regimes"]["nfe2"]["speedup_K8_vs_dense_trim"],
            "speedup_K8_vs_vanilla_full_nfe10_profiled": prof["regimes"]["nfe10"]["speedup_K8_vs_vanilla_full"],
            "speedup_K8_vs_vanilla_full_nfe2_profiled": prof["regimes"]["nfe2"]["speedup_K8_vs_vanilla_full"],
            "blockcausal_K1_vs_vanilla": paired_cmp(v_eps, ok1_eps),
            "ours_K4_vs_vanilla": paired_cmp(v_eps, o4_eps),
            "ours_K8_vs_vanilla": paired_cmp(v_eps, o8_eps),
            "ours_Kinf_vs_vanilla": paired_cmp(v_eps, oinf_eps),
            "ours_K8_vs_base_only": paired_cmp(bo_eps, o8_eps),
            "ours_K8_vs_wrist_only": paired_cmp(wo_eps, o8_eps),
            "ours_K8_vs_longer_replan_rep10": paired_cmp(r10_eps, o8_eps),
            "ours_K8_vs_reverse_K8": paired_cmp(rev_eps, o8_eps),
            "ours_K8_vs_uniform_skip_K8": paired_cmp(uni_eps, o8_eps),
        }

        sr_loss_ok = cmp_summary["ours_K8_vs_vanilla"]["delta_cmp_minus_ref_pp"] >= -2.5
        speed_ok = max(speedup_vs_trim, prof["regimes"]["nfe2"]["speedup_K8_vs_dense_trim"]) >= 1.40
        beats_base_only = cmp_summary["ours_K8_vs_base_only"]["delta_cmp_minus_ref_pp"] >= 5.0
        beats_reverse = cmp_summary["ours_K8_vs_reverse_K8"]["delta_cmp_minus_ref_pp"] >= 15.0
        verdict = "GO_CONFIRMED" if (sr_loss_ok and speed_ok and beats_base_only and beats_reverse) else "STOP_OR_REVIEW"
        cmp_summary["preregistered_gate"] = {
            "amdahl_gate_passed": True,
            "speed_ge_1_40x_nfe10_or_nfe2": bool(speed_ok),
            "sr_loss_le_2_5pp": bool(sr_loss_ok),
            "beats_base_only_ge_5pp": bool(beats_base_only),
            "beats_reverse_ge_15pp": bool(beats_reverse),
            "verdict": verdict,
        }
        results["comparison"] = cmp_summary

    results["timestamp_end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    results["total_elapsed_s"] = round(time.perf_counter() - t_all0, 2)
    save_json_utf8(out_path, results)
    print("\n================ P83 SUMMARY ================", flush=True)
    print(json.dumps(results.get("comparison", results["part1_profiling"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
