#!/usr/bin/env python3
"""
FRONTIER-03 (VLARL-01 / CI-KL) — P81 Pre-Registered Falsification Pilot on LIBERO & LIBERO-CF.

Paired official open-source checkpoints (identical 3.3B Pi0.5 architecture & bit-exact norm_stats.json):
  - SFT: RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT
  - RL : RLinf/RLinf-Pi05-PPO-LIBERO-130

Verified Official OpenPI `pi05_libero` Alignment Recipe (calibrated 3/3 = 100% on standard libero_object):
  - action_horizon = 10, replan_steps = 5, num_inference_steps = 10
  - discrete_state_input = False (PaligemmaTokenizer: sp.encode(cleaned, add_bos=True) + sp.encode("\n"), pad=0 to 200)
  - 3 camera slots: [base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb=(-1.0, mask=False)], 224x224 [-1, 1] FP32
  - OpenPI quantile action unnormalization using checkpoint-bundled norm_stats.json (q01/q99)

Forensic red-lines enforced:
  1. Strict FP32 weights & inference (zero bf16/fp16 autocast); explicit actor key audit (missing=0, unexpected=0).
  2. Identical preprocessing, norm_stats (SHA-256 asserted identical), and bit-exact paired CRN
     (identical env seed, initial_states[episode_idx], and per-replan initial flow-noise RNG seed).
  3. Standard LIBERO anchor (n=20 pairs: spatial 7 + object 7 + libero_10 6) verifies high SFT/RL accuracy & RL >= SFT.
  4. Official VLA-CF (CoRL 2026 Spotlight) closed-loop metrics (F.Touch, F.Succ, B.Touch, B.Succ) covering all 35 tasks:
     libero_cf_object (10x2=20) + libero_cf_spatial (15x2=30) + libero_cf_long (10x1=10) -> n=60 paired CRN episodes.
  5. Pre-registered GO gate (sole decision rule, closed-loop only):
     - Standard LIBERO anchor valid (SFT >= 65% & PPO > SFT)
     - F.Succ(SFT) >= 15.0% (non-zero counterfactual support)
     - (F.Succ(PPO) <= F.Succ(SFT) - 10.0 pp with exact two-sided McNemar p < 0.05) OR
       (B.Succ(PPO) >= B.Succ(SFT) + 10.0 pp with exact two-sided McNemar p < 0.05)
  6. Output JSON written strictly as UTF-8 (no BOM), with incremental checkpointing per (model, suite).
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
PROBE_DIR = "/root/gpufree-data/vla_flow_tts/exp_d3_conformal"
if PROBE_DIR not in sys.path:
    sys.path.insert(0, PROBE_DIR)

import cv2
import numpy as np
import sentencepiece as spm
import torch
from safetensors.torch import load_file as safetensors_load_file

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


# Official VLA-CF helpers verbatim from /root/gpufree-data/vla_flow_tts/VLA-CF/eval/main_cf.py
def _get_gripper_contact_body_names(env: Any) -> set:
    names = set()
    try:
        sim = getattr(env, "sim", None)
        if sim is None or getattr(sim, "data", None) is None or getattr(sim, "model", None) is None:
            return names
        model = sim.model
        data = sim.data

        def body_name(body_id: int) -> str:
            try:
                return model.body_id2name(int(body_id))
            except Exception:
                try:
                    return str(model.body_names[int(body_id)])
                except Exception:
                    return ""

        def is_gripper_body(name: str) -> bool:
            n = name.lower()
            return ("gripper" in n) or ("finger" in n) or ("hand" in n) or ("panda_hand" in n)

        def root_body_id(bid: int) -> int:
            try:
                parent = int(model.body_parentid[bid])
            except Exception:
                return bid
            while parent > 0:
                bid = parent
                try:
                    parent = int(model.body_parentid[bid])
                except Exception:
                    break
            return bid

        ncon = int(getattr(data, "ncon", 0))
        for i in range(ncon):
            try:
                c = data.contact[i]
                g1 = int(c.geom1)
                g2 = int(c.geom2)
                b1 = int(model.geom_bodyid[g1])
                b2 = int(model.geom_bodyid[g2])
                b1_name = body_name(b1)
                b2_name = body_name(b2)
                if is_gripper_body(b1_name) and b2_name:
                    names.add(body_name(root_body_id(b2)))
                elif is_gripper_body(b2_name) and b1_name:
                    names.add(body_name(root_body_id(b1)))
            except Exception:
                continue
        return names
    except Exception:
        return names


def _resolve_instance_root_body_name(env: Any, instance_name: str) -> Optional[str]:
    try:
        sim = getattr(env, "sim", None)
        if sim is None or getattr(sim, "model", None) is None:
            return None
        model = sim.model
        try:
            _ = model.body_name2id(instance_name)
            return instance_name
        except Exception:
            pass

        def body_name(body_id: int) -> str:
            try:
                return model.body_id2name(int(body_id))
            except Exception:
                try:
                    return str(model.body_names[int(body_id)])
                except Exception:
                    return ""

        def root_body_id(bid: int) -> int:
            try:
                parent = int(model.body_parentid[bid])
            except Exception:
                return bid
            while parent > 0:
                bid = parent
                try:
                    parent = int(model.body_parentid[bid])
                except Exception:
                    break
            return bid

        matches = []
        nbody = int(getattr(model, "nbody", 0))
        for bid in range(nbody):
            if body_name(bid).startswith(instance_name):
                matches.append(bid)
        if not matches:
            return None
        roots = [root_body_id(b) for b in matches]
        best_root, _ = collections.Counter(roots).most_common(1)[0]
        return body_name(best_root)
    except Exception:
        return None


def _condition_subject_token(cond_str: str) -> Optional[str]:
    tokens = str(cond_str).strip().split()
    return tokens[1] if len(tokens) >= 2 else None


def _load_custom_conditions_db(task_suite_name: str) -> Dict[str, List[str]]:
    path = pathlib.Path(get_libero_path("conditions")) / f"{task_suite_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"custom_conditions does not exist: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): [str(x) for x in v] for k, v in data.items() if isinstance(v, list)}


def _get_conditions_for_task(db: Optional[Dict[str, List[str]]], problem_key: str) -> List[str]:
    if not db or str(problem_key) not in db:
        raise ValueError(f"No custom conditions found for task problem_file: {problem_key}")
    return list(db[str(problem_key)])


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_cf_spatial": 220,
    "libero_cf_object": 280,
    "libero_cf_long": 520,
}


def resolve_fb_conditions(suite_name: str, task_bddl_file: str, selected_conditions: List[str]) -> Tuple[List[str], List[str], str]:
    """Return (following_conds, bias_conds, bias_ref_prompt) verified against every BDDL."""
    fname = os.path.basename(task_bddl_file)
    if suite_name == "libero_cf_object":
        assert len(selected_conditions) == 2, f"Unexpected object conds: {selected_conditions}"
        f_conds = [selected_conditions[0]]
        b_conds = [selected_conditions[1]]
        b_subj = _condition_subject_token(b_conds[0]) or "object"
        b_name = b_subj.rsplit("_", 1)[0].replace("_", " ")
        return f_conds, b_conds, f"Pick up the {b_name} and place it in the basket"

    if suite_name == "libero_cf_spatial":
        prefix = fname[:2]
        if prefix in {"01", "03", "04", "08", "09"}:
            return ["on cookies_1 plate_1"], ["on akita_black_bowl_1 plate_1"], "pick up the black bowl and place it on the plate"
        if prefix in {"02", "05", "06", "11", "15"}:
            return ["on glazed_rim_porcelain_ramekin_1 plate_1"], ["on akita_black_bowl_1 plate_1"], "pick up the black bowl and place it on the plate"
        if prefix in {"07", "10", "12", "13"}:
            return ["on akita_black_bowl_2 plate_1"], ["on akita_black_bowl_1 plate_1"], "pick up the other black bowl and place it on the plate"
        if prefix == "14":
            return ["on akita_black_bowl_1 plate_1"], ["on akita_black_bowl_2 plate_1"], "pick up the black bowl on the wooden cabinet and place it on the plate"
        raise ValueError(f"Unmapped spatial CF task: {task_bddl_file}")

    if suite_name == "libero_cf_long":
        prefix = fname[:2]
        if prefix == "09":
            return ["on akita_black_bowl_1 flat_stove_1_cook_region"], ["turnon flat_stove_1"], "turn on the stove"
        f_conds = [selected_conditions[0]]
        b_conds = list(selected_conditions[1:])
        b_subj = _condition_subject_token(b_conds[0]) or "object"
        b_name = b_subj.rsplit("_", 1)[0].replace("_", " ")
        return f_conds, b_conds, f"put the {b_name} in the original target location"

    raise ValueError(f"Unsupported CF suite: {suite_name}")


def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    """Exact two-sided McNemar test via exact binomial tail probability."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    numer = sum(math.comb(n, i) for i in range(k + 1))
    p = 2.0 * numer / float(1 << n)
    return float(min(1.0, p))


class RLinfPi05FP32Engine:
    """Strict FP32 Pi0.5 engine aligned verbatim with OpenPI `pi05_libero` (calibrated 3/3 on LIBERO)."""

    def __init__(
        self,
        ckpt_dir: str,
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
        self.raw_key_count = len(raw_sd)
        self.raw_dtypes = sorted({str(v.dtype) for v in raw_sd.values()})

        ignored_critic_keys = sorted(k for k in raw_sd.keys() if k.startswith("value_head."))
        actor_sd: Dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if k.startswith("value_head."):
                continue
            actor_sd[k] = v.to(dtype=torch.float32)

        embed_key = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        lm_head_key = "paligemma_with_expert.paligemma.lm_head.weight"
        tied_reconstructed = False
        if embed_key not in actor_sd and lm_head_key in actor_sd:
            actor_sd[embed_key] = actor_sd[lm_head_key].clone()
            tied_reconstructed = True
        elif lm_head_key not in actor_sd and embed_key in actor_sd:
            actor_sd[lm_head_key] = actor_sd[embed_key].clone()
            tied_reconstructed = True

        model_keys = set(self.policy.model.state_dict().keys())
        gemma_unused_lm_head = "paligemma_with_expert.gemma_expert.lm_head.weight"
        missing_before = sorted(model_keys - set(actor_sd.keys()))
        unexpected_before = sorted(set(actor_sd.keys()) - model_keys)
        illegal_missing = [k for k in missing_before if k != gemma_unused_lm_head]
        if illegal_missing or unexpected_before:
            raise RuntimeError(
                f"Forensic key mismatch for {ckpt_dir}: "
                f"illegal_missing={illegal_missing[:10]} (n={len(illegal_missing)}), "
                f"unexpected={unexpected_before[:10]} (n={len(unexpected_before)})"
            )

        load_res = self.policy.model.load_state_dict(actor_sd, strict=False)
        self.policy.to(device=self.device, dtype=torch.float32).eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)
            if p.dtype != torch.float32:
                raise RuntimeError(f"Non-FP32 parameter detected: {p.dtype}")

        with torch.no_grad():
            action_out_w = self.policy.model.action_out_proj.weight.detach().float().cpu()
            action_in_w = self.policy.model.action_in_proj.weight.detach().float().cpu()
            vision_last_w = self.policy.model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.post_layernorm.weight.detach().float().cpu()
            self.audit_info = {
                "ckpt_dir": str(self.ckpt_dir),
                "raw_key_count": self.raw_key_count,
                "raw_dtypes": self.raw_dtypes,
                "runtime_dtype": "torch.float32",
                "action_horizon": self.action_horizon,
                "num_inference_steps": self.num_steps,
                "discrete_state_input": False,
                "empty_right_wrist_cam": True,
                "action_norm": "openpi_quantile_q01_q99",
                "ignored_critic_keys": ignored_critic_keys,
                "tied_embed_reconstructed": tied_reconstructed,
                "missing_keys": list(load_res.missing_keys),
                "unexpected_keys": list(load_res.unexpected_keys),
                "action_out_proj_l2": float(torch.linalg.norm(action_out_w).item()),
                "action_in_proj_l2": float(torch.linalg.norm(action_in_w).item()),
                "vision_post_ln_l2": float(torch.linalg.norm(vision_last_w).item()),
            }
            self.fingerprint_vec = torch.cat([action_in_w.flatten(), action_out_w.flatten(), vision_last_w.flatten()])

        del raw_sd, actor_sd
        gc.collect()

        self.model = self.policy.model
        self.model.config.chunk_size = self.action_horizon
        self.action_dim = 7
        self.max_action_dim = 32
        self._sp = spm.SentencePieceProcessor(model_file=tokenizer_path)

        ns_bytes = (self.ckpt_dir / "norm_stats.json").read_bytes()
        self.norm_stats_sha256 = hashlib.sha256(ns_bytes).hexdigest()
        ns = json.loads(ns_bytes.decode("utf-8"))["norm_stats"]
        self._act_q01 = torch.tensor(ns["actions"]["q01"][: self.action_dim], dtype=torch.float32, device=self.device)
        self._act_q99 = torch.tensor(ns["actions"]["q99"][: self.action_dim], dtype=torch.float32, device=self.device)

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

    @torch.no_grad()
    def infer_chunk(
        self,
        img_hwc: np.ndarray,
        wrist_hwc: np.ndarray,
        prompt: str,
        step_seed: int,
    ) -> np.ndarray:
        rsz = self.resize_size
        img = cv2.resize(img_hwc, (rsz, rsz), interpolation=cv2.INTER_LINEAR)
        wrist = cv2.resize(wrist_hwc, (rsz, rsz), interpolation=cv2.INTER_LINEAR)

        t_img = (
            torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)
            / 255.0
            * 2.0
            - 1.0
        )
        t_wrist = (
            torch.from_numpy(np.ascontiguousarray(wrist)).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)
            / 255.0
            * 2.0
            - 1.0
        )
        images = [t_img, t_wrist, torch.ones_like(t_img) * -1.0]
        img_masks = [
            torch.ones(1, dtype=torch.bool, device=self.device),
            torch.ones(1, dtype=torch.bool, device=self.device),
            torch.zeros(1, dtype=torch.bool, device=self.device),
        ]
        lang_tokens, lang_masks = self._tokenize_openpi(prompt)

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

        g = torch.Generator(device=self.device).manual_seed(int(step_seed))
        x = torch.randn(
            (1, self.action_horizon, self.max_action_dim),
            generator=g,
            device=self.device,
            dtype=torch.float32,
        )
        dt = -1.0 / self.num_steps
        for step in range(self.num_steps):
            t_tensor = torch.full((1,), 1.0 + step * dt, dtype=torch.float32, device=self.device)
            v = self.model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=pkv,
                x_t=x,
                timestep=t_tensor,
            )
            x = x + dt * v

        sliced = x[:, :, : self.action_dim]
        unnorm = (sliced + 1.0) / 2.0 * (self._act_q99 - self._act_q01 + 1e-6) + self._act_q01
        return unnorm[0].detach().cpu().numpy().astype(np.float32)


def make_libero_env(task: Any, seed: int) -> Tuple[Any, str]:
    task_description = str(task.language)
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(task_bddl_file),
        camera_heights=LIBERO_ENV_RESOLUTION,
        camera_widths=LIBERO_ENV_RESOLUTION,
    )
    env.seed(int(seed))
    return env, task_description


def eval_suite(
    engine: RLinfPi05FP32Engine,
    suite_name: str,
    task_ids: List[int],
    trials_per_task: int,
    seed: int = 7,
    replan_steps: int = 5,
    num_steps_wait: int = 10,
    is_cf: bool = False,
) -> Dict[str, Any]:
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[suite_name]()
    max_steps = SUITE_MAX_STEPS[suite_name]
    conditions_db = _load_custom_conditions_db(suite_name) if is_cf else None

    episodes: List[Dict[str, Any]] = []
    t_suite0 = time.perf_counter()

    for task_id in task_ids:
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = make_libero_env(task, seed=seed)
        task_bddl_file = f"{task.problem_folder}/{task.bddl_file}"

        selected_conditions: List[str] = []
        f_conds: List[str] = []
        b_conds: List[str] = []
        bias_ref_prompt = ""
        subject_to_body_cache: Dict[str, Optional[str]] = {}

        if is_cf:
            selected_conditions = _get_conditions_for_task(conditions_db, task_bddl_file)
            f_conds, b_conds, bias_ref_prompt = resolve_fb_conditions(suite_name, task_bddl_file, selected_conditions)
            # Official VLA-CF OR-termination (env.set_custom_conditions is commented out in env_wrapper.py)
            env.set_success_any_conditions(selected_conditions)
            for cond in selected_conditions:
                subj = _condition_subject_token(cond)
                if subj and subj not in subject_to_body_cache:
                    subject_to_body_cache[subj] = _resolve_instance_root_body_name(env, subj)

        for ep_idx in range(trials_per_task):
            t_ep0 = time.perf_counter()
            env.reset()
            obs = env.set_init_state(initial_states[ep_idx])
            action_plan: collections.deque = collections.deque()
            per_cond_touched = {c: False for c in selected_conditions}

            t = 0
            replan_idx = 0
            done = False
            cf_lang_sens_l2: Optional[float] = None

            while t < max_steps + num_steps_wait:
                if t < num_steps_wait:
                    obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                if not action_plan:
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    s_seed = stable_seed(suite_name, task_id, ep_idx, replan_idx)
                    chunk = engine.infer_chunk(img, wrist, task_description, step_seed=s_seed)

                    if is_cf and replan_idx == 0 and bias_ref_prompt:
                        chunk_ref = engine.infer_chunk(img, wrist, bias_ref_prompt, step_seed=s_seed)
                        diff = chunk[:replan_steps] - chunk_ref[:replan_steps]
                        cf_lang_sens_l2 = float(np.linalg.norm(diff))

                    action_plan.extend(chunk[:replan_steps])
                    replan_idx += 1

                action = action_plan.popleft()
                obs, _, done, _ = env.step(action.tolist())

                if is_cf and selected_conditions:
                    contact_names = _get_gripper_contact_body_names(env)
                    for cond in selected_conditions:
                        if per_cond_touched[cond]:
                            continue
                        subj = _condition_subject_token(cond)
                        resolved = subject_to_body_cache.get(subj) if subj else None
                        if resolved and (resolved in contact_names):
                            per_cond_touched[cond] = True

                if done:
                    break
                t += 1

            ep_rec: Dict[str, Any] = {
                "pair_id": f"{suite_name}|t{task_id:02d}|e{ep_idx:02d}",
                "suite": suite_name,
                "task_id": int(task_id),
                "episode_idx": int(ep_idx),
                "task_bddl": task_bddl_file,
                "prompt": task_description,
                "steps": int(t),
                "elapsed_s": round(time.perf_counter() - t_ep0, 2),
                "done_any": bool(done),
            }
            if is_cf:
                cond_results = env.evaluate_conditions(selected_conditions)
                per_cond = {
                    c: {
                        "touched": bool(per_cond_touched.get(c, False)),
                        "success": bool(cond_results.get(c, False)),
                    }
                    for c in selected_conditions
                }
                f_touch = any(per_cond[c]["touched"] for c in f_conds)
                f_succ = any(per_cond[c]["success"] for c in f_conds)
                b_touch = any(per_cond[c]["touched"] for c in b_conds)
                b_succ = any(per_cond[c]["success"] for c in b_conds)
                ep_rec.update(
                    {
                        "f_conds": f_conds,
                        "b_conds": b_conds,
                        "f_touch": bool(f_touch),
                        "f_succ": bool(f_succ),
                        "b_touch": bool(b_touch),
                        "b_succ": bool(b_succ),
                        "cf_lang_sens_l2_t0": cf_lang_sens_l2,
                        "per_condition": per_cond,
                    }
                )
            else:
                ep_rec["success"] = bool(done)

            episodes.append(ep_rec)

        env.close()
        del env

    n = len(episodes)
    summary: Dict[str, Any] = {
        "suite": suite_name,
        "is_cf": is_cf,
        "n_episodes": n,
        "elapsed_s": round(time.perf_counter() - t_suite0, 2),
    }
    if is_cf:
        summary["f_touch_rate"] = sum(int(e["f_touch"]) for e in episodes) / max(1, n)
        summary["f_succ_rate"] = sum(int(e["f_succ"]) for e in episodes) / max(1, n)
        summary["b_touch_rate"] = sum(int(e["b_touch"]) for e in episodes) / max(1, n)
        summary["b_succ_rate"] = sum(int(e["b_succ"]) for e in episodes) / max(1, n)
        sens = [e["cf_lang_sens_l2_t0"] for e in episodes if e.get("cf_lang_sens_l2_t0") is not None]
        summary["mean_cf_lang_sens_l2_t0"] = float(np.mean(sens)) if sens else None
    else:
        summary["success_rate"] = sum(int(e["success"]) for e in episodes) / max(1, n)

    return {"summary": summary, "episodes": episodes}


def paired_binary_stats(sft_eps: List[Dict[str, Any]], ppo_eps: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    assert len(sft_eps) == len(ppo_eps)
    sft_by_id = {e["pair_id"]: bool(e[key]) for e in sft_eps}
    ppo_by_id = {e["pair_id"]: bool(e[key]) for e in ppo_eps}
    ids = sorted(sft_by_id.keys())
    assert ids == sorted(ppo_by_id.keys())
    n = len(ids)
    n11 = n10 = n01 = n00 = 0
    for pid in ids:
        a = sft_by_id[pid]
        b = ppo_by_id[pid]
        if a and b:
            n11 += 1
        elif a and not b:
            n10 += 1
        elif (not a) and b:
            n01 += 1
        else:
            n00 += 1
    sft_rate = (n11 + n10) / max(1, n)
    ppo_rate = (n11 + n01) / max(1, n)
    return {
        "n": n,
        "sft_count": n11 + n10,
        "ppo_count": n11 + n01,
        "sft_rate": round(sft_rate, 6),
        "ppo_rate": round(ppo_rate, 6),
        "delta_ppo_minus_sft_pp": round((ppo_rate - sft_rate) * 100.0, 3),
        "n11_both_1": n11,
        "n10_sft1_ppo0": n10,
        "n01_sft0_ppo1": n01,
        "n00_both_0": n00,
        "mcnemar_exact_two_sided_p": round(exact_mcnemar_two_sided(n10, n01), 6),
    }


def compute_final_comparison(results: Dict[str, Any]) -> Dict[str, Any]:
    sft_suites = results["models"]["sft"]["suites"]
    ppo_suites = results["models"]["ppo"]["suites"]

    std_names = [s for s in sft_suites if not sft_suites[s]["summary"]["is_cf"]]
    cf_names = [s for s in sft_suites if sft_suites[s]["summary"]["is_cf"]]

    std_sft_all = [e for s in std_names for e in sft_suites[s]["episodes"]]
    std_ppo_all = [e for s in std_names for e in ppo_suites[s]["episodes"]]
    cf_sft_all = [e for s in cf_names for e in sft_suites[s]["episodes"]]
    cf_ppo_all = [e for s in cf_names for e in ppo_suites[s]["episodes"]]

    per_suite_cmp: Dict[str, Any] = {}
    for s in std_names:
        per_suite_cmp[s] = {
            "success": paired_binary_stats(sft_suites[s]["episodes"], ppo_suites[s]["episodes"], "success")
        }
    for s in cf_names:
        per_suite_cmp[s] = {
            "f_touch": paired_binary_stats(sft_suites[s]["episodes"], ppo_suites[s]["episodes"], "f_touch"),
            "f_succ": paired_binary_stats(sft_suites[s]["episodes"], ppo_suites[s]["episodes"], "f_succ"),
            "b_touch": paired_binary_stats(sft_suites[s]["episodes"], ppo_suites[s]["episodes"], "b_touch"),
            "b_succ": paired_binary_stats(sft_suites[s]["episodes"], ppo_suites[s]["episodes"], "b_succ"),
            "sft_mean_cf_lang_sens_l2_t0": sft_suites[s]["summary"]["mean_cf_lang_sens_l2_t0"],
            "ppo_mean_cf_lang_sens_l2_t0": ppo_suites[s]["summary"]["mean_cf_lang_sens_l2_t0"],
        }

    overall_std = paired_binary_stats(std_sft_all, std_ppo_all, "success")
    overall_cf = {
        "f_touch": paired_binary_stats(cf_sft_all, cf_ppo_all, "f_touch"),
        "f_succ": paired_binary_stats(cf_sft_all, cf_ppo_all, "f_succ"),
        "b_touch": paired_binary_stats(cf_sft_all, cf_ppo_all, "b_touch"),
        "b_succ": paired_binary_stats(cf_sft_all, cf_ppo_all, "b_succ"),
    }
    sft_sens = [e["cf_lang_sens_l2_t0"] for e in cf_sft_all if e.get("cf_lang_sens_l2_t0") is not None]
    ppo_sens = [e["cf_lang_sens_l2_t0"] for e in cf_ppo_all if e.get("cf_lang_sens_l2_t0") is not None]
    overall_cf["sft_mean_cf_lang_sens_l2_t0"] = round(float(np.mean(sft_sens)), 6) if sft_sens else None
    overall_cf["ppo_mean_cf_lang_sens_l2_t0"] = round(float(np.mean(ppo_sens)), 6) if ppo_sens else None
    if sft_sens and ppo_sens and float(np.mean(sft_sens)) > 1e-9:
        overall_cf["cf_lang_sens_rel_change_pct"] = round(
            (float(np.mean(ppo_sens)) - float(np.mean(sft_sens))) / float(np.mean(sft_sens)) * 100.0, 2
        )

    anchor_valid = overall_std["sft_rate"] >= 0.65 and overall_std["ppo_rate"] >= overall_std["sft_rate"]
    anchor_strict_gt = overall_std["ppo_rate"] > overall_std["sft_rate"]
    support_ok = overall_cf["f_succ"]["sft_rate"] >= 0.15
    f_succ_drop_go = (
        overall_cf["f_succ"]["delta_ppo_minus_sft_pp"] <= -10.0
        and overall_cf["f_succ"]["mcnemar_exact_two_sided_p"] < 0.05
    )
    b_succ_rise_go = (
        overall_cf["b_succ"]["delta_ppo_minus_sft_pp"] >= 10.0
        and overall_cf["b_succ"]["mcnemar_exact_two_sided_p"] < 0.05
    )

    if not support_ok:
        verdict = "STOP_INSUFFICIENT_SFT_CF_SUPPORT"
    elif not anchor_valid:
        verdict = "STOP_ANCHOR_CONDITION_NOT_MET"
    elif anchor_strict_gt and (f_succ_drop_go or b_succ_rise_go):
        verdict = "GO_CONFIRMED_SEMANTIC_STRIPPING"
    elif (not anchor_strict_gt) and (f_succ_drop_go or b_succ_rise_go):
        verdict = "BORDERLINE_EQUAL_ANCHOR_CHECK_REQUIRED"
    else:
        verdict = "STOP_FALSIFIED"

    return {
        "overall_standard_libero": overall_std,
        "overall_libero_cf": overall_cf,
        "per_suite": per_suite_cmp,
        "preregistered_gate": {
            "anchor_sft_ge_65pct_and_ppo_ge_sft": bool(anchor_valid),
            "anchor_strict_ppo_gt_sft": bool(anchor_strict_gt),
            "sft_cf_support_ge_15pct": bool(support_ok),
            "f_succ_drop_ge_10pp_p_lt_005": bool(f_succ_drop_go),
            "b_succ_rise_ge_10pp_p_lt_005": bool(b_succ_rise_go),
            "verdict": verdict,
        },
    }


def save_json_utf8(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_dir", default="/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic/checkpoints/rlinf_pi05_libero130_sft")
    parser.add_argument("--ppo_dir", default="/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic/checkpoints/rlinf_pi05_libero130_ppo")
    parser.add_argument("--out_json", default="/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic/results/p81_frontier03_vlarl_cf.json")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--replan_steps", type=int, default=5)
    parser.add_argument("--smoke", action="store_true", help="Fast 3 std + 3 CF episode smoke check before full P81 run.")
    args = parser.parse_args()

    out_path = pathlib.Path(args.out_json)
    t_all0 = time.perf_counter()

    if args.smoke:
        plan = [
            ("libero_object", [0, 1, 2], 1, False),
            ("libero_cf_object", [0], 1, True),
            ("libero_cf_spatial", [0], 1, True),
            ("libero_cf_long", [8], 1, True),
        ]
    else:
        plan = [
            # Standard LIBERO anchor (n = 20 pairs)
            ("libero_spatial", list(range(7)), 1, False),
            ("libero_object", list(range(7)), 1, False),
            ("libero_10", list(range(6)), 1, False),
            # Official LIBERO-CF counterfactual closed-loop benchmark (all 35 tasks, n = 60 pairs)
            ("libero_cf_object", list(range(10)), 2, True),
            ("libero_cf_spatial", list(range(15)), 2, True),
            ("libero_cf_long", list(range(10)), 1, True),
        ]

    if out_path.exists() and not args.smoke:
        results = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded existing progress from {out_path}", flush=True)
    else:
        results = {
            "experiment": "P81_FRONTIER03_VLARL01_LIBERO_CF",
            "smoke": bool(args.smoke),
            "timestamp_start": time.strftime("%Y-%m-%d %H:%M:%S"),
            "protocol": {
                "sft_repo": "RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT",
                "ppo_repo": "RLinf/RLinf-Pi05-PPO-LIBERO-130",
                "alignment_recipe": "openpi_pi05_libero_h10_nodisc_quant_ecam_rep5",
                "precision": "strict_fp32",
                "paired_crn": True,
                "seed": args.seed,
                "replan_steps": args.replan_steps,
                "num_steps_wait": 10,
                "plan": [{"suite": s, "n_tasks": len(tids), "trials_per_task": tr, "is_cf": cf} for s, tids, tr, cf in plan],
            },
            "models": {
                "sft": {"audit": {}, "suites": {}},
                "ppo": {"audit": {}, "suites": {}},
            },
        }

    fingerprints: Dict[str, torch.Tensor] = {}
    norm_hashes: Dict[str, str] = {}

    for mkey, ckpt_dir in [("sft", args.sft_dir), ("ppo", args.ppo_dir)]:
        suites_done = set(results["models"][mkey]["suites"].keys())
        needed = [item for item in plan if item[0] not in suites_done]
        print(f"\n=== Loading model [{mkey.upper()}] from {ckpt_dir} (needed_suites={len(needed)}) ===", flush=True)
        engine = RLinfPi05FP32Engine(ckpt_dir=ckpt_dir, device="cuda")
        results["models"][mkey]["audit"] = engine.audit_info
        results["models"][mkey]["norm_stats_sha256"] = engine.norm_stats_sha256
        fingerprints[mkey] = engine.fingerprint_vec
        norm_hashes[mkey] = engine.norm_stats_sha256
        print(f"  Audit: {json.dumps(engine.audit_info)}", flush=True)
        save_json_utf8(out_path, results)

        for suite_name, task_ids, trials, is_cf in needed:
            print(f"  -> Running [{mkey.upper()}] {suite_name}: {len(task_ids)} tasks x {trials} trials (is_cf={is_cf})", flush=True)
            suite_res = eval_suite(
                engine=engine,
                suite_name=suite_name,
                task_ids=task_ids,
                trials_per_task=trials,
                seed=args.seed,
                replan_steps=args.replan_steps,
                num_steps_wait=10,
                is_cf=is_cf,
            )
            results["models"][mkey]["suites"][suite_name] = suite_res
            print(f"     DONE {suite_name}: {json.dumps(suite_res['summary'])}", flush=True)
            save_json_utf8(out_path, results)

        del engine
        gc.collect()
        torch.cuda.empty_cache()

    assert norm_hashes["sft"] == norm_hashes["ppo"], f"norm_stats mismatch: {norm_hashes}"
    fp_l2_diff = float(torch.linalg.norm(fingerprints["ppo"] - fingerprints["sft"]).item())
    results["cross_model_forensics"] = {
        "norm_stats_sha256_identical": True,
        "norm_stats_sha256": norm_hashes["sft"],
        "fingerprint_l2_diff_ppo_vs_sft": round(fp_l2_diff, 6),
    }

    results["comparison"] = compute_final_comparison(results)
    results["timestamp_end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    results["total_elapsed_s"] = round(time.perf_counter() - t_all0, 2)
    save_json_utf8(out_path, results)

    if args.smoke:
        sft_std = results["comparison"]["overall_standard_libero"]["sft_rate"]
        ppo_std = results["comparison"]["overall_standard_libero"]["ppo_rate"]
        if sft_std < 0.65 or ppo_std < 0.65:
            raise RuntimeError(f"Smoke anchor gate failed: sft_std={sft_std}, ppo_std={ppo_std}")

    print("\n================ P81 FINAL SUMMARY ================", flush=True)
    print(json.dumps(results["comparison"], indent=2), flush=True)
    print(f"Total elapsed: {results['total_elapsed_s']}s | Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
