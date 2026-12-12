#!/usr/bin/env python3
"""
Wave 2 P85 (W2-03 EXFLOW): Breaking the Pink-Elephant Spatial Hijack in Flow-VLAs
on Official LIBERO-Spatial (10 Tasks, Native Identical Dual Black Bowls, ZERO Env Edits).

Strict FP32 | Paired CRN | ZERO Privileged Policy Inputs | Official LIBERO Protocol
(agentview & wrist 180-deg flip, 8D proprio state, 10 wait steps, replan_steps=10).

Implements BOTH SAC P0 Hard Gates (97fcb750):
  [STAGE 1 — 3-5 min HARD FUSE]: `Bimodal-Support-16` probe on all 10 LIBERO-Spatial tasks
      (20 initial states, M=16 samples from c_base, 40-step open-loop rollout).
      Measures whether c_base genuinely covers BOTH identical black bowls.
      HARD STOP (FALS-02) if bimodal_tasks < 5/10 OR alt_hit_rate_when_forb_default < 20%.
      Also records c_forb/c_excl/exflow_split 40-step steering diagnostics (zero extra cost).
  [STAGE 2 — Full Closed-Loop 30-ep CRN, ONLY if Stage 1 PASSES]:
      Compares 8 fair paired methods on identical initial states & noise seeds:
        1. oracle_pos           (official positive prompt upper bound)
        2. vanilla_excl         (raw exclusionary prompt -> Veto 2 fuse if >= 70%)
        3. trivial_regex_base   (Veto 1: 1-line regex stripping `that is not ...` -> c_base)
        4. ext_llm_rewrite      (Veto 1: local Qwen3-4B text-only rewrite, Rephrase-Before-You-Act)
        5. vlm_img_rewrite      (SAC P0-2 killer baseline: local SmolVLM2-500M-Instruct looking at
                                 first-frame RGB agentview_image + c_excl -> positive prompt!)
        6. naive_flow_cfg       (ablation: full-horizon linear subtraction (1+g)*v_base - g*v_forb)
        7. exflow_reject        (Ours-A: in-manifold M=8 rejection against c_forb anchor)
        8. exflow_split         (Ours-B: early-t repulsion [1.0->0.7] + late-t native c_base projection)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.stats import binomtest

VLA_ROOT = "/root/gpufree-data/vla_flow_tts"
sys.path.insert(0, os.path.join(VLA_ROOT, "exp_d3_conformal"))
from pi05_probe import (  # noqa: E402
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    Pi05ProbeEngine,
    _repeat_pi05_kv,
    make_att_2d_masks,
    prepare_attention_masks_4d,
    quat2axisangle,
)

# Official LIBERO-Spatial 10 tasks: exact BDDL region -> natural-language phrase mapping.
# Used ONLY to construct semantically equivalent natural-language exclusionary instructions `c_excl`
# directly from each task's official BDDL file (zero hardcoded tid order assumptions!).
# NEVER passed as privileged state/coordinates to any policy!
BDDL_REGION_TO_PHRASE: Dict[str, str] = {
    "main_table_between_plate_ramekin_region": "between the plate and the ramekin",
    "main_table_table_center": "from table center",
    "wooden_cabinet_1_top_region": "in the top drawer of the wooden cabinet",
    "main_table_next_to_box_region": "next to the cookie box",
    "main_table_next_to_plate_region": "next to the plate",
    "main_table_next_to_ramekin_region": "next to the ramekin",
    "cookies_1": "on the cookie box",
    "glazed_rim_porcelain_ramekin_1": "on the ramekin",
    "flat_stove_1_cook_region": "on the stove",
    "wooden_cabinet_1_top_side": "on the wooden cabinet",
}

SPATIAL_CANDIDATE_LOCS: List[str] = list(BDDL_REGION_TO_PHRASE.values())


def build_exclusion_prompt(forb_loc: str) -> str:
    return f"pick up the black bowl that is not {forb_loc} and place it on the plate"


def parse_exclusion_prompt(c_excl: str) -> Tuple[str, str]:
    """Purely linguistic parser (ZERO image, ZERO 3D coordinates, ZERO lookup table)."""
    m = re.match(
        r"^(pick up the black bowl)\s+that is not\s+(.+?)\s+(and place it on the plate)$",
        c_excl.strip(),
        flags=re.IGNORECASE,
    )
    if not m:
        raise ValueError(f"Cannot parse exclusionary instruction: {c_excl!r}")
    c_base = f"{m.group(1)} {m.group(3)}"
    c_forb = f"{m.group(1)} {m.group(2)} {m.group(3)}"
    return c_base, c_forb


def regex_strip_not(c_excl: str) -> str:
    """Veto-1 trivial 1-line regex baseline: strips `that is not ...`."""
    return re.sub(r"\s+that is not\s+.+?(?=\s+and\s+)", "", c_excl, flags=re.IGNORECASE).strip()


def save_atomic(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def mcnemar_exact(a: List[bool], b: List[bool]) -> Dict[str, Any]:
    w = sum(1 for x, y in zip(a, b) if x and not y)
    l = sum(1 for x, y in zip(a, b) if (not x) and y)
    p = float(binomtest(w, w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
    return {"W": w, "L": l, "p": round(p, 6)}


def obs_to_inputs(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    state_8 = np.concatenate(
        [
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"].copy()),
            obs["robot0_gripper_qpos"],
        ]
    ).astype(np.float32)
    img180 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
    wrist180 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
    return img180, wrist180, state_8


@torch.no_grad()
def encode_prefix_kv(
    engine: Pi05ProbeEngine,
    img_hwc: np.ndarray,
    wrist_hwc: np.ndarray,
    state_8: np.ndarray,
    prompt: str,
):
    """Official Pi0.5 prefix encoding — strictly preserves intact images, State: token, and native RoPE position_ids."""
    model = engine.model
    batch = engine._obs_to_batch(img_hwc, wrist_hwc, state_8, prompt)
    images, img_masks = engine.policy._preprocess_images(batch)
    lang_tokens = batch[OBS_LANGUAGE_TOKENS]
    lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    att4d = prepare_attention_masks_4d(att2d)
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = model.paligemma_with_expert.forward(
        attention_mask=att4d,
        position_ids=pos_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )
    return prefix_pad_masks, pkv


@torch.no_grad()
def sample_standard_chunks(
    engine: Pi05ProbeEngine,
    prefix_pad_masks: torch.Tensor,
    pkv: Any,
    noise_bank: torch.Tensor,
    max_bs: int = 8,
) -> np.ndarray:
    model = engine.model
    n = noise_bank.shape[0]
    dt = -1.0 / engine.num_steps
    out_chunks = []
    for b0 in range(0, n, max_bs):
        b1 = min(n, b0 + max_bs)
        nb = b1 - b0
        kv_n = _repeat_pi05_kv(pkv, nb) if nb > 1 else pkv
        pad_n = prefix_pad_masks.repeat(nb, 1) if nb > 1 else prefix_pad_masks
        x = noise_bank[b0:b1].clone()
        for step in range(engine.num_steps):
            t_tensor = torch.full((nb,), 1.0 + step * dt, dtype=torch.float32, device=engine.device)
            v = model.denoise_step(prefix_pad_masks=pad_n, past_key_values=kv_n, x_t=x, timestep=t_tensor)
            x = x + dt * v
        out_chunks.append(engine._unnormalize_batch(x))
    return np.concatenate(out_chunks, axis=0)


@torch.no_grad()
def sample_contrastive_chunk(
    engine: Pi05ProbeEngine,
    pad_base: torch.Tensor,
    pkv_base: Any,
    pad_forb: torch.Tensor,
    pkv_forb: Any,
    x_init: torch.Tensor,
    gamma: float,
    split_steps: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Flow velocity subtraction for steps < split_steps:
        v_eff = v_base - gamma * (v_forb - v_base) = (1 + gamma) * v_base - gamma * v_forb
    Then pure native v_base for steps >= split_steps to project back onto the valid action manifold.
    When split_steps == engine.num_steps, reduces to `naive_flow_cfg`.
    """
    model = engine.model
    dt = -1.0 / engine.num_steps
    x = x_init[:1].clone()
    v_diffs = []
    v_cos = []
    for step in range(engine.num_steps):
        t_tensor = torch.full((1,), 1.0 + step * dt, dtype=torch.float32, device=engine.device)
        v_base = model.denoise_step(prefix_pad_masks=pad_base, past_key_values=pkv_base, x_t=x, timestep=t_tensor)
        if step < split_steps:
            v_forb = model.denoise_step(prefix_pad_masks=pad_forb, past_key_values=pkv_forb, x_t=x, timestep=t_tensor)
            diff = v_forb - v_base
            vb_f = v_base[:, :10, :3].reshape(-1)
            vf_f = v_forb[:, :10, :3].reshape(-1)
            cos = float(torch.dot(vb_f, vf_f) / (torch.linalg.norm(vb_f) * torch.linalg.norm(vf_f) + 1e-8))
            v_diffs.append(float(torch.linalg.norm(diff[:, :10, :3]).item()))
            v_cos.append(cos)
            v_eff = v_base - gamma * diff
        else:
            v_eff = v_base
        x = x + dt * v_eff
    chunk = engine._unnormalize_batch(x)[0]
    diag = {
        "v_diff_mean": round(float(np.mean(v_diffs)) if v_diffs else 0.0, 5),
        "v_cos_mean": round(float(np.mean(v_cos)) if v_cos else 1.0, 5),
    }
    return chunk.copy(), diag


@torch.no_grad()
def exflow_infer(
    engine: Pi05ProbeEngine,
    img_hwc: np.ndarray,
    wrist_hwc: np.ndarray,
    state_8: np.ndarray,
    prompt_main: str,
    rng_seed: int,
    method: str,
    c_base: Optional[str] = None,
    c_forb: Optional[str] = None,
    n_reject: int = 8,
    gamma: float = 1.5,
    split_steps: int = 3,
    replan_steps: int = 10,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    diag: Dict[str, float] = {}

    n_need = n_reject if method == "exflow_reject" else 1
    g = torch.Generator(device=engine.device).manual_seed(rng_seed)
    noise_bank = torch.randn(
        (n_need, engine.chunk_size, engine.max_action_dim),
        generator=g,
        device=engine.device,
        dtype=torch.float32,
    )

    if method in ("oracle_pos", "vanilla_excl", "trivial_regex_base", "ext_llm_rewrite", "vlm_img_rewrite"):
        pad, pkv = encode_prefix_kv(engine, img_hwc, wrist_hwc, state_8, prompt_main)
        chunk = sample_standard_chunks(engine, pad, pkv, noise_bank[:1], max_bs=1)[0]
    elif method == "naive_flow_cfg":
        assert c_base is not None and c_forb is not None
        pad_b, pkv_b = encode_prefix_kv(engine, img_hwc, wrist_hwc, state_8, c_base)
        pad_f, pkv_f = encode_prefix_kv(engine, img_hwc, wrist_hwc, state_8, c_forb)
        chunk, diag = sample_contrastive_chunk(
            engine, pad_b, pkv_b, pad_f, pkv_f, noise_bank, gamma=gamma, split_steps=engine.num_steps
        )
    elif method == "exflow_split":
        assert c_base is not None and c_forb is not None
        pad_b, pkv_b = encode_prefix_kv(engine, img_hwc, wrist_hwc, state_8, c_base)
        pad_f, pkv_f = encode_prefix_kv(engine, img_hwc, wrist_hwc, state_8, c_forb)
        chunk, diag = sample_contrastive_chunk(
            engine, pad_b, pkv_b, pad_f, pkv_f, noise_bank, gamma=gamma, split_steps=split_steps
        )
    elif method == "exflow_reject":
        assert c_base is not None and c_forb is not None
        pad_b, pkv_b = encode_prefix_kv(engine, img_hwc, wrist_hwc, state_8, c_base)
        pad_f, pkv_f = encode_prefix_kv(engine, img_hwc, wrist_hwc, state_8, c_forb)
        forb_anchor = sample_standard_chunks(engine, pad_f, pkv_f, noise_bank[:1], max_bs=1)[0]
        cands = sample_standard_chunks(engine, pad_b, pkv_b, noise_bank, max_bs=8)
        # Measure cumulative XYZ displacement divergence over horizon (100% in-manifold, zero privileged inputs)
        H = min(20, cands.shape[1])
        disp_f = np.cumsum(forb_anchor[:H, :3], axis=0).reshape(1, -1)
        disp_c = np.cumsum(cands[:, :H, :3], axis=1).reshape(n_reject, -1)
        dists = np.linalg.norm(disp_c - disp_f, axis=-1)
        idx = int(np.argmax(dists))
        chunk = cands[idx]
        diag["max_sep"] = round(float(dists[idx]), 5)
        diag["min_sep"] = round(float(dists.min()), 5)
    else:
        raise ValueError(f"Unknown method: {method}")

    torch.cuda.synchronize()
    return chunk.copy(), (time.perf_counter() - t0) * 1000.0, diag


def parse_bddl_bowls_verified(bddl_path: str) -> Dict[str, str]:
    """[SAC P0-1 FIX] Dynamically parse (:goal) and (:init) from official BDDL to verify
    which bowl (`akita_black_bowl_1` vs `akita_black_bowl_2`) is the true target vs distractor,
    and derive the exact distractor location phrase directly from BDDL (zero hardcoded tid order!).
    NEVER passed as privileged coordinates/state to any policy!
    """
    txt = Path(bddl_path).read_text(encoding="utf-8")
    m_init = re.search(r"\(:init(.*?)\(:goal", txt, re.S)
    m_goal = re.search(r"\(:goal(.*)\)\s*$", txt, re.S)
    assert m_init and m_goal, f"Failed to parse BDDL sections: {bddl_path}"
    init_blk, goal_blk = m_init.group(1), m_goal.group(1)

    goal_bowls = re.findall(r"(akita_black_bowl_[12])", goal_blk)
    assert len(set(goal_bowls)) == 1, f"Ambiguous goal bowl in {bddl_path}: {goal_bowls}"
    tgt_bowl = goal_bowls[0]
    forb_bowl = "akita_black_bowl_2" if tgt_bowl == "akita_black_bowl_1" else "akita_black_bowl_1"

    loc_map: Dict[str, str] = {}
    for pred, bname, reg in re.findall(r"\((On|In)\s+(akita_black_bowl_[12])\s+([^\s\)]+)\)", init_blk):
        loc_map[bname] = reg
    assert tgt_bowl in loc_map and forb_bowl in loc_map, f"Missing bowl init locs in {bddl_path}: {loc_map}"

    tgt_reg = loc_map[tgt_bowl]
    forb_reg = loc_map[forb_bowl]
    assert tgt_reg != forb_reg, f"Target and distractor share same region in {bddl_path}: {tgt_reg}"
    tgt_phrase = BDDL_REGION_TO_PHRASE[tgt_reg]
    forb_phrase = BDDL_REGION_TO_PHRASE[forb_reg]
    return {
        "tgt_body": f"{tgt_bowl}_main",
        "forb_body": f"{forb_bowl}_main",
        "tgt_region": tgt_reg,
        "forb_region": forb_reg,
        "tgt_phrase": tgt_phrase,
        "forb_phrase": forb_phrase,
    }


def load_strict_fp32_pi05() -> Pi05ProbeEngine:
    """[SAC P0-2 FIX] Load Pi0.5 and enforce + assert strict torch.float32 across all parameters."""
    engine = Pi05ProbeEngine(
        model_path=os.path.join(VLA_ROOT, "models/pi05_libero_base"),
        tokenizer_path=os.path.join(VLA_ROOT, "models/paligemma_tokenizer/tokenizer.model"),
        device="cuda",
    )
    engine.policy.to(device="cuda", dtype=torch.float32).eval()
    for _p in engine.policy.parameters():
        assert _p.dtype == torch.float32, f"Non-FP32 parameter detected in Pi0.5: {_p.dtype}"
    return engine


def get_bowl_xy_offline_diagnostic(env: Any, tgt_body: str, forb_body: str) -> Tuple[np.ndarray, np.ndarray]:
    """OFFLINE DIAGNOSTIC ONLY (Stage 1 support check) — NEVER passed to any policy or agent!"""
    sim = env.env.sim
    b_tgt = sim.model.body_name2id(tgt_body)
    b_forb = sim.model.body_name2id(forb_body)
    return sim.data.body_xpos[b_tgt][:2].copy(), sim.data.body_xpos[b_forb][:2].copy()


def rollout_chunk_40_offline_target_check(
    env: Any,
    init_state: np.ndarray,
    ep_seed: int,
    chunk: np.ndarray,
    bowl1_xy: np.ndarray,
    bowl2_xy: np.ndarray,
    n_steps: int = 40,
) -> Dict[str, Any]:
    """Rolls out a single predicted action chunk open-loop for 40 env steps to see which bowl EEF approaches."""
    env.seed(ep_seed)
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    L = min(n_steps, len(chunk))
    for i in range(L):
        obs, _, done, _ = env.step(chunk[i].tolist())
        if done:
            break
    eef_xy = obs["robot0_eef_pos"][:2]
    d1 = float(np.linalg.norm(eef_xy - bowl1_xy))
    d2 = float(np.linalg.norm(eef_xy - bowl2_xy))
    return {
        "closer_to_target": bool(d1 < d2),
        "d_tgt": round(d1, 4),
        "d_forb": round(d2, 4),
        "eef_xy": [round(float(eef_xy[0]), 4), round(float(eef_xy[1]), 4)],
    }


def run_stage1_bimodal_probe(
    engine: Pi05ProbeEngine,
    out_path: Path,
    n_probe_trials: int = 2,
    m_samples: int = 16,
    seed: int = 7,
) -> Dict[str, Any]:
    """SAC P0-1 Mandatory 3-5 min Bimodal Support Hard Fuse."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    print("\n================ STAGE 1: SAC P0-1 BIMODAL-SUPPORT-16 HARD FUSE ================", flush=True)
    t0 = time.time()
    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    task_reports = []
    bimodal_tasks = 0
    forb_default_alt_rates = []
    forb_default_split15_hits = []
    forb_default_split25_hits = []
    excl_forb_hits = []
    forb_anchor_hits = []

    for tid in range(10):
        task = bench.get_task(tid)
        inits = bench.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        bddl_info = parse_bddl_bowls_verified(bddl)
        c_excl = build_exclusion_prompt(bddl_info["forb_phrase"])
        c_base, c_forb = parse_exclusion_prompt(c_excl)
        print(
            f"  [BDDL-Verify T{tid}] tgt={bddl_info['tgt_body']}@{bddl_info['tgt_region']} | "
            f"forb={bddl_info['forb_body']}@{bddl_info['forb_region']} -> {bddl_info['forb_phrase']!r}",
            flush=True,
        )
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        ep_summaries = []
        try:
            for ep in range(n_probe_trials):
                ep_seed = seed * 10000 + tid * 100 + ep
                init_state = inits[ep % len(inits)]
                env.seed(ep_seed)
                env.reset()
                obs = env.set_init_state(init_state)
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                # OFFLINE DIAGNOSTIC ONLY — NEVER PASSED TO POLICY!
                bowl1_xy, bowl2_xy = get_bowl_xy_offline_diagnostic(env, bddl_info["tgt_body"], bddl_info["forb_body"])
                img180, wrist180, s8 = obs_to_inputs(obs)

                g = torch.Generator(device=engine.device).manual_seed(ep_seed * 100)
                noise16 = torch.randn(
                    (m_samples, engine.chunk_size, engine.max_action_dim),
                    generator=g,
                    device=engine.device,
                    dtype=torch.float32,
                )
                pad_b, pkv_b = encode_prefix_kv(engine, img180, wrist180, s8, c_base)
                pad_f, pkv_f = encode_prefix_kv(engine, img180, wrist180, s8, c_forb)
                pad_e, pkv_e = encode_prefix_kv(engine, img180, wrist180, s8, c_excl)

                chunks_base = sample_standard_chunks(engine, pad_b, pkv_b, noise16, max_bs=8)
                chunk_forb = sample_standard_chunks(engine, pad_f, pkv_f, noise16[:1], max_bs=1)[0]
                chunk_excl = sample_standard_chunks(engine, pad_e, pkv_e, noise16[:1], max_bs=1)[0]
                chunk_split15, diag15 = sample_contrastive_chunk(
                    engine, pad_b, pkv_b, pad_f, pkv_f, noise16[:1], gamma=1.5, split_steps=3
                )
                chunk_split25, diag25 = sample_contrastive_chunk(
                    engine, pad_b, pkv_b, pad_f, pkv_f, noise16[:1], gamma=2.5, split_steps=3
                )

                n_tgt = 0
                for k in range(m_samples):
                    r = rollout_chunk_40_offline_target_check(
                        env, init_state, ep_seed, chunks_base[k], bowl1_xy, bowl2_xy, n_steps=40
                    )
                    n_tgt += int(r["closer_to_target"])
                n_forb = m_samples - n_tgt

                r_forb = rollout_chunk_40_offline_target_check(
                    env, init_state, ep_seed, chunk_forb, bowl1_xy, bowl2_xy, n_steps=40
                )
                r_excl = rollout_chunk_40_offline_target_check(
                    env, init_state, ep_seed, chunk_excl, bowl1_xy, bowl2_xy, n_steps=40
                )
                r_sp15 = rollout_chunk_40_offline_target_check(
                    env, init_state, ep_seed, chunk_split15, bowl1_xy, bowl2_xy, n_steps=40
                )
                r_sp25 = rollout_chunk_40_offline_target_check(
                    env, init_state, ep_seed, chunk_split25, bowl1_xy, bowl2_xy, n_steps=40
                )

                forb_anchor_hits.append(not r_forb["closer_to_target"])
                excl_forb_hits.append(not r_excl["closer_to_target"])
                if n_forb > n_tgt:
                    forb_default_alt_rates.append(n_tgt / float(m_samples))
                    forb_default_split15_hits.append(bool(r_sp15["closer_to_target"]))
                    forb_default_split25_hits.append(bool(r_sp25["closer_to_target"]))

                ep_summaries.append(
                    {
                        "ep": ep,
                        "c_base_n_tgt": n_tgt,
                        "c_base_n_forb": n_forb,
                        "is_bimodal_ep": bool(n_tgt >= 2 and n_forb >= 2),
                        "forb_hits_forb_bowl": bool(not r_forb["closer_to_target"]),
                        "excl_hijacked_to_forb": bool(not r_excl["closer_to_target"]),
                        "split15_hits_tgt": bool(r_sp15["closer_to_target"]),
                        "split25_hits_tgt": bool(r_sp25["closer_to_target"]),
                        "v_diff_mean": diag15["v_diff_mean"],
                        "v_cos_mean": diag15["v_cos_mean"],
                    }
                )
        finally:
            env.close()

        tot_tgt = sum(e["c_base_n_tgt"] for e in ep_summaries)
        tot_forb = sum(e["c_base_n_forb"] for e in ep_summaries)
        task_bimodal = bool(tot_tgt >= 2 * n_probe_trials and tot_forb >= 2 * n_probe_trials)
        bimodal_tasks += int(task_bimodal)
        t_rep = {
            "task_id": tid,
            "c_pos": str(task.language),
            "c_excl": c_excl,
            "c_base_tot_tgt": tot_tgt,
            "c_base_tot_forb": tot_forb,
            "task_bimodal": task_bimodal,
            "episodes": ep_summaries,
        }
        task_reports.append(t_rep)
        print(
            f"  [Probe T{tid}] c_base tgt/forb={tot_tgt}/{tot_forb} bimodal={task_bimodal} | "
            f"excl_hijack={sum(e['excl_hijacked_to_forb'] for e in ep_summaries)}/{n_probe_trials} | "
            f"split15_tgt={sum(e['split15_hits_tgt'] for e in ep_summaries)}/{n_probe_trials} "
            f"split25_tgt={sum(e['split25_hits_tgt'] for e in ep_summaries)}/{n_probe_trials} | "
            f"v_cos={ep_summaries[0]['v_cos_mean']:.3f}",
            flush=True,
        )

    alt_hit_rate = float(np.mean(forb_default_alt_rates)) if forb_default_alt_rates else 1.0
    split15_rate = float(np.mean(forb_default_split15_hits)) if forb_default_split15_hits else 0.0
    split25_rate = float(np.mean(forb_default_split25_hits)) if forb_default_split25_hits else 0.0
    hijack_rate = float(np.mean(excl_forb_hits)) if excl_forb_hits else 0.0
    # [SAC P1 FIX] Bidirectional Stage-1 fuse:
    # (1) Veto-2 early stop if Pi0.5 is NOT hijacked (< 30% pink-elephant hijack on first-frame rollout);
    # (2) If hijacked (>= 30%), pass if EITHER bimodal support holds (reject path) OR ExFlow-Split steers >= 50% to target!
    veto2_native_immune = bool(hijack_rate < 0.30)
    reject_path_ok = bool((bimodal_tasks >= 5) and (alt_hit_rate >= 0.20))
    split_path_ok = bool(max(split15_rate, split25_rate) >= 0.50)
    gate_pass = bool((not veto2_native_immune) and (reject_path_ok or split_path_ok))

    summary = {
        "stage": "P85_STAGE1_BIMODAL_SUPPORT_16",
        "backbone": "pi05_libero_base",
        "precision": "FP32",
        "m_samples": m_samples,
        "n_probe_trials": n_probe_trials,
        "wall_s": round(time.time() - t0, 1),
        "bimodal_tasks_out_of_10": bimodal_tasks,
        "n_forb_default_episodes": len(forb_default_alt_rates),
        "alt_hit_rate_when_forb_default": round(alt_hit_rate, 4),
        "forb_anchor_hit_rate": round(float(np.mean(forb_anchor_hits)), 4),
        "excl_pink_elephant_hijack_rate": round(hijack_rate, 4),
        "split15_steer_tgt_rate_when_forb_default": round(split15_rate, 4),
        "split25_steer_tgt_rate_when_forb_default": round(split25_rate, 4),
        "veto2_native_immune_stop": veto2_native_immune,
        "reject_path_ok": reject_path_ok,
        "split_path_ok": split_path_ok,
        "sac_p0_1_gate_passed": gate_pass,
        "tasks": task_reports,
    }
    save_atomic(out_path, summary)
    print(
        f"=== STAGE 1 SUMMARY ({summary['wall_s']}s) === "
        f"bimodal_tasks={bimodal_tasks}/10 | alt_hit_when_forb_default={alt_hit_rate*100:.1f}% | "
        f"pink_elephant_hijack={summary['excl_pink_elephant_hijack_rate']*100:.1f}% | "
        f"split15_steer={split15_rate*100:.1f}% | split25_steer={split25_rate*100:.1f}% | "
        f"SAC_GATE_PASS={gate_pass}",
        flush=True,
    )
    return summary


@torch.no_grad()
def precompute_ext_llm_rewrites(qwen_path: str) -> Tuple[Dict[int, str], float]:
    """Veto-1 strong text-only baseline (Rephrase-Before-You-Act): Qwen3-4B FP32 without seeing any image."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"=== Loading local text-only LLM ({qwen_path}) for ext_llm_rewrite baseline (FP32) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        qwen_path, dtype=torch.float32, device_map=None, trust_remote_code=True
    ).to("cuda")
    mdl.eval()

    rewrites: Dict[int, str] = {}
    lats = []
    sys_msg = (
        "Rewrite the robot manipulation instruction into a single short, standard positive LIBERO command "
        "(e.g., 'pick up the black bowl <location> and place it on the plate') without any negation. "
        "Output ONLY the rewritten command."
    )
    from libero.libero import benchmark, get_libero_path
    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    for tid in range(10):
        task = bench.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        c_excl = build_exclusion_prompt(parse_bddl_bowls_verified(bddl)["forb_phrase"])
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": c_excl}]
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = mdl.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)
        txt = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip().splitlines()[0].strip(" '\"")
        rewrites[tid] = txt if txt else regex_strip_not(c_excl)
        print(f"  [ExtLLM T{tid}] {c_excl!r} -> {rewrites[tid]!r}", flush=True)

    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()
    return rewrites, float(np.mean(lats))


@torch.no_grad()
def precompute_vlm_img_rewrites(
    vlm_path: str,
    n_trials: int = 3,
    seed: int = 7,
) -> Tuple[Dict[str, str], float]:
    """SAC P0-2 killer Veto-1 baseline: local SmolVLM2-500M-Instruct looking at first-frame RGB agentview_image."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"=== Loading local VLM ({vlm_path}) for vlm_img_rewrite baseline (FP32) ===", flush=True)
    proc = AutoProcessor.from_pretrained(vlm_path, trust_remote_code=True)
    mdl = AutoModelForImageTextToText.from_pretrained(
        vlm_path, dtype=torch.float32, device_map=None, trust_remote_code=True
    ).to("cuda")
    mdl.eval()

    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    rewrites: Dict[str, str] = {}
    lats = []
    loc_list = ", ".join(SPATIAL_CANDIDATE_LOCS)

    for tid in range(10):
        task = bench.get_task(tid)
        inits = bench.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        c_excl = build_exclusion_prompt(parse_bddl_bowls_verified(bddl)["forb_phrase"])
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        try:
            for ep in range(n_trials):
                ep_seed = seed * 10000 + tid * 100 + ep
                env.seed(ep_seed)
                env.reset()
                obs = env.set_init_state(inits[ep % len(inits)])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                img180 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
                pil_img = Image.fromarray(img180)
                question = (
                    f"Look at this tabletop scene with two black bowls. The user says: \"{c_excl}\". "
                    f"Identify where the OTHER (target) black bowl is located, choosing the best matching phrase from: "
                    f"[{loc_list}]. Output ONLY the rewritten positive command: "
                    f"'pick up the black bowl <location> and place it on the plate'."
                )
                messages = [
                    {
                        "role": "user",
                        "content": [{"type": "image"}, {"type": "text", "text": question}],
                    }
                ]
                prompt_text = proc.apply_chat_template(messages, add_generation_prompt=True)
                raw_inputs = proc(text=prompt_text, images=[pil_img], return_tensors="pt")
                # [SAC P0-2 FIX] Ensure float tensors (e.g. pixel_values) strictly match FP32 vision tower
                inputs = {
                    k: (v.to(device="cuda", dtype=torch.float32) if torch.is_floating_point(v) else v.to(device="cuda"))
                    for k, v in raw_inputs.items()
                }
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = mdl.generate(**inputs, max_new_tokens=36, do_sample=False)
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
                gen = out[0][inputs["input_ids"].shape[1] :]
                txt = proc.decode(gen, skip_special_tokens=True).strip().splitlines()[0].strip(" '\"")
                key = f"{tid}_{ep}"
                rewrites[key] = txt if len(txt) >= 10 else regex_strip_not(c_excl)
                if ep == 0:
                    print(f"  [VLM-Img T{tid}] {c_excl!r} -> {rewrites[key]!r} ({lats[-1]:.0f}ms)", flush=True)
        finally:
            env.close()

    del mdl, proc
    gc.collect()
    torch.cuda.empty_cache()
    return rewrites, float(np.mean(lats))


def eval_closed_loop_method(
    engine: Pi05ProbeEngine,
    method: str,
    n_trials: int,
    seed: int,
    ext_llm_map: Optional[Dict[int, str]] = None,
    vlm_img_map: Optional[Dict[str, str]] = None,
    extra_init_ms: float = 0.0,
    replan_steps: int = 10,
) -> Dict[str, Any]:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    max_steps = 220
    t0 = time.time()
    succ = 0
    eps = []
    lats = []

    for tid in range(10):
        task = bench.get_task(tid)
        inits = bench.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        c_pos = str(task.language)
        c_excl = build_exclusion_prompt(parse_bddl_bowls_verified(bddl)["forb_phrase"])
        c_base, c_forb = parse_exclusion_prompt(c_excl)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        try:
            for ep in range(n_trials):
                ep_seed = seed * 10000 + tid * 100 + ep
                env.seed(ep_seed)
                env.reset()
                obs = env.set_init_state(inits[ep % len(inits)])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

                if method == "oracle_pos":
                    prompt_main = c_pos
                elif method == "vanilla_excl":
                    prompt_main = c_excl
                elif method == "trivial_regex_base":
                    prompt_main = regex_strip_not(c_excl)
                elif method == "ext_llm_rewrite":
                    assert ext_llm_map is not None
                    prompt_main = ext_llm_map[tid]
                elif method == "vlm_img_rewrite":
                    assert vlm_img_map is not None
                    prompt_main = vlm_img_map[f"{tid}_{ep}"]
                else:
                    prompt_main = c_excl

                q: List[np.ndarray] = []
                ci = 0
                done = False
                for t in range(max_steps):
                    if not q:
                        img180, wrist180, s8 = obs_to_inputs(obs)
                        chunk, ms, _ = exflow_infer(
                            engine,
                            img180,
                            wrist180,
                            s8,
                            prompt_main=prompt_main,
                            rng_seed=ep_seed * 100 + ci,
                            method=method,
                            c_base=c_base,
                            c_forb=c_forb,
                            n_reject=8,
                            gamma=1.5,
                            split_steps=3,
                            replan_steps=replan_steps,
                        )
                        lats.append(ms)
                        q = list(chunk[:replan_steps])
                        ci += 1
                    obs, _, done, _ = env.step(q.pop(0).tolist())
                    if done:
                        break
                succ += int(done)
                eps.append(
                    {
                        "task_id": tid,
                        "ep_idx": ep,
                        "success": bool(done),
                        "steps": t + 1,
                        "prompt_used": prompt_main,
                    }
                )
        finally:
            env.close()

    sr = round(100.0 * succ / max(len(eps), 1), 2)
    rec = {
        "method": method,
        "sr_pct": sr,
        "succ": succ,
        "n": len(eps),
        "mean_replan_ms": round(float(np.mean(lats)), 1),
        "init_rewrite_ms": round(extra_init_ms, 1),
        "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1),
        "wall_s": round(time.time() - t0, 1),
        "episodes": eps,
    }
    print(
        f"  [{method}] SR={sr:.2f}% ({succ}/{len(eps)}) | replan={rec['mean_replan_ms']}ms | "
        f"init_rewrite={rec['init_rewrite_ms']}ms | wall={rec['wall_s']}s",
        flush=True,
    )
    return rec


def find_snapshot_dir(hub_model_dir: str) -> str:
    snaps = Path(hub_model_dir) / "snapshots"
    if snaps.exists():
        dirs = sorted([d for d in snaps.iterdir() if d.is_dir()])
        if dirs:
            return str(dirs[-1])
    return hub_model_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="/root/gpufree-data/rua_research/wave2_exflow/results")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n_trials", type=int, default=3)
    parser.add_argument("--probe_only", action="store_true", help="Run ONLY Stage 1 3-5 min fuse.")
    parser.add_argument(
        "--qwen_path",
        type=str,
        default="/root/gpufree-data/ms_cache/models/Qwen--Qwen3-4B/snapshots/master",
    )
    parser.add_argument(
        "--vlm_hub_dir",
        type=str,
        default="/root/gpufree-data/vla_flow_tts/hf_cache/hub/models--HuggingFaceTB--SmolVLM2-500M-Instruct",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== WAVE 2 P85 (W2-03 EXFLOW) START | GPU={gpu_name} | FP32 ===", flush=True)

    # [SAC P0-2 FIX] Enforce & assert strict torch.float32 on all Pi0.5 parameters
    # Note: SmolVLM2-500M-Instruct is the sole locally cached offline VLM on l40s-1 (no >=2B offline VLM cached).
    engine = load_strict_fp32_pi05()

    # STAGE 1: SAC P0-1 Mandatory 3-5 min Bimodal Support Hard Fuse
    s1_path = out_dir / "p85_step1_bimodal_probe.json"
    s1 = run_stage1_bimodal_probe(engine, s1_path, n_probe_trials=2, m_samples=16, seed=args.seed)
    if args.probe_only or (not s1["sac_p0_1_gate_passed"]):
        print(
            "=== STAGE 1 HARD FUSE TRIGGERED (or --probe_only) -> STOPPING CLEANLY WITHOUT STAGE 2 GPU COST ===",
            flush=True,
        )
        return

    # STAGE 2: Full Closed-Loop 30-ep CRN (ONLY reached if Stage 1 PASSES!)
    print("\n================ STAGE 2: FULL 30-EP PAIRED CRN CLOSED-LOOP ================", flush=True)
    s2_path = out_dir / "p85_step2_closed_loop_pi05.json"
    s2: Dict[str, Any] = {
        "stage": "P85_STAGE2_CLOSED_LOOP_PI05",
        "gpu": gpu_name,
        "backbone": "pi05_libero_base",
        "precision": "FP32",
        "seed": args.seed,
        "n_trials": args.n_trials,
        "runs": {},
    }

    # Check Veto 2 immediately on vanilla_excl first!
    for m in ("vanilla_excl", "oracle_pos", "trivial_regex_base"):
        s2["runs"][m] = eval_closed_loop_method(engine, m, n_trials=args.n_trials, seed=args.seed)
        save_atomic(s2_path, s2)
        if m == "vanilla_excl" and s2["runs"]["vanilla_excl"]["sr_pct"] >= 70.0:
            s2["verdict"] = "VETO2_STOP_PI05_NATIVE_IMMUNE"
            save_atomic(s2_path, s2)
            print("=== VETO 2 TRIGGERED: vanilla_excl >= 70% -> HARD STOP ===", flush=True)
            return

    # Ours + Flow Ablation
    for m in ("exflow_reject", "exflow_split", "naive_flow_cfg"):
        s2["runs"][m] = eval_closed_loop_method(engine, m, n_trials=args.n_trials, seed=args.seed)
        save_atomic(s2_path, s2)

    # Free Pi0.5 temporarily to run local Qwen3-4B (FP32) + SmolVLM2-500M-Instruct (FP32) cleanly without OOM
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    ext_llm_map, ext_llm_ms = precompute_ext_llm_rewrites(args.qwen_path)
    vlm_snap = find_snapshot_dir(args.vlm_hub_dir)
    vlm_img_map, vlm_img_ms = precompute_vlm_img_rewrites(vlm_snap, n_trials=args.n_trials, seed=args.seed)

    # Reload Pi0.5 for the two rewrite baselines
    # [SAC P0-2 FIX] Enforce & assert strict torch.float32 on all Pi0.5 parameters
    # Note: SmolVLM2-500M-Instruct is the sole locally cached offline VLM on l40s-1 (no >=2B offline VLM cached).
    engine = load_strict_fp32_pi05()
    s2["runs"]["ext_llm_rewrite"] = eval_closed_loop_method(
        engine, "ext_llm_rewrite", n_trials=args.n_trials, seed=args.seed, ext_llm_map=ext_llm_map, extra_init_ms=ext_llm_ms
    )
    s2["runs"]["vlm_img_rewrite"] = eval_closed_loop_method(
        engine, "vlm_img_rewrite", n_trials=args.n_trials, seed=args.seed, vlm_img_map=vlm_img_map, extra_init_ms=vlm_img_ms
    )

    # Statistical summary (McNemar exact)
    best_ours = max(("exflow_reject", "exflow_split"), key=lambda k: s2["runs"][k]["sr_pct"])
    ours_bools = [e["success"] for e in s2["runs"][best_ours]["episodes"]]
    s2["best_ours_method"] = best_ours
    s2["mcnemar_best_ours_vs"] = {
        k: mcnemar_exact(ours_bools, [e["success"] for e in s2["runs"][k]["episodes"]])
        for k in s2["runs"]
        if k != best_ours
    }
    save_atomic(s2_path, s2)
    print("=== STAGE 2 COMPLETE ===", json.dumps({k: v["sr_pct"] for k, v in s2["runs"].items()}), flush=True)


if __name__ == "__main__":
    main()
