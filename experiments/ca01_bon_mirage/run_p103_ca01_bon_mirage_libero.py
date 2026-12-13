#!/usr/bin/env python3
"""
C-A1 Stage-2 Cross-Benchmark Audit (P104) — The Best-of-N Mirage on Public 3D LIBERO-10 (Pi0.5 3.3B FP32)
=========================================================================================================
Directly mirrors the LIBERO testbed of ICLR 2027 Sub #51955 & RoboMonkey, using strict FP32 3.3B Pi0.5
(pi05_libero_base, H=50, replan=10, 100% zero-privileged, ZERO RoboDojo).

Evaluates all 7 surgical C-A1 arms at decision point t* in {0, mid (replan=4 -> step 40)} with N=8:
  1. vanilla_n1         (shared branch 0)
  2. naive_oracle_n8    (distinct cand i + independent downstream flow noise xi^(i))
  3. identical_clone_n8 (IDENTICAL cand 0 + independent downstream flow noise xi^(i))
  4. crn_locked_n8      (distinct cand i + LOCKED identical downstream flow noise xi*)
  5. det_cont_oracle_n8 (distinct cand i + deterministic z=0 continuation)
  6. centroid_selector  (L2-Medoid consensus selector from N=8 candidates)
  7. pure_zero_n1       (1x-compute Veto-1 baseline: deterministic z=0 at fork + z=0 continuation,
                         with exact paired two-sided McNemar test vs centroid_det_outcome)

SAC Four-Step Hard Lock (P104):
  - Local 0-GPU --unit_test (U1-U5: medoid/decomp, pure_zero_n1 McNemar, Gate-A fuse, FP32 validator, BOM-free JSON)
  - Strict FP32 config.dtype="float32" BEFORE weight load + full parameter & floating-point buffer audit
  - Active Gate-A stop-loss fuse at f_idx=0, n=gate_a_states (default 10 = all 10 LIBERO-10 tasks x trial 0)
  - Atomic BOM-free UTF-8 JSON checkpointing + clean resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

# Reuse exact verified stats & C-A1 decomposition from P99, and shared LIBERO constants/adapters from P101
EXP_ROOT = pathlib.Path(__file__).resolve().parents[1]
for sub in ["ca01_bon_mirage", "ca02_precontact_aoi"]:
    p = str(EXP_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from run_p99_ca01_bon_mirage_pilot import (
    atomic_write_json,
    evaluate_gate_a,
    exact_mcnemar_two_sided,
    paired_bootstrap_ci,
    select_medoid_index,
    stable_seed,
    summarize_fork_records,
)
from run_p101_ca02_aoi_pilot import (
    MODEL_DEFAULT,
    SHARED_DEFAULT,
    TOKENIZER_DEFAULT,
    _SPAdapter,
    _quat2axisangle,
)


def verify_strict_fp32_policy(policy: Any, float32_dtype: Any) -> Dict[str, Any]:
    """Verify policy/model config.dtype == 'float32' and ALL parameters & floating-point buffers are FP32."""
    cfg_dtype = getattr(getattr(policy, "config", None), "dtype", None)
    if cfg_dtype != "float32":
        raise RuntimeError(f"Non-FP32 policy.config.dtype detected: {cfg_dtype!r}")
    model = getattr(policy, "model", None)
    if model is not None and hasattr(model, "config") and hasattr(model.config, "dtype"):
        if model.config.dtype != "float32":
            raise RuntimeError(f"Non-FP32 model.config.dtype detected: {model.config.dtype!r}")

    n_params = 0
    for name, p in policy.named_parameters():
        if p.dtype != float32_dtype:
            raise RuntimeError(f"Non-FP32 parameter detected: {name} ({p.dtype})")
        n_params += 1

    n_float_bufs = 0
    for name, b in policy.named_buffers():
        if b.is_floating_point():
            if b.dtype != float32_dtype:
                raise RuntimeError(f"Non-FP32 floating-point buffer detected: {name} ({b.dtype})")
            n_float_bufs += 1

    return {
        "config_dtype": "float32",
        "n_params_checked": n_params,
        "n_float_buffers_checked": n_float_bufs,
        "fp32_verified": True,
    }


class StrictFP32LiberoPi05Engine:
    """Strict FP32 LIBERO Pi0.5 engine enforcing config.dtype='float32' BEFORE weight load."""

    def __init__(self, model_path: str, tokenizer_path: str, device: str = "cuda") -> None:
        import cv2
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import (
            PI05Policy,
            make_att_2d_masks,
            prepare_attention_masks_4d,
        )
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        self.cv2 = cv2
        self.torch = torch
        self.make_att_2d_masks = make_att_2d_masks
        self.prepare_attention_masks_4d = prepare_attention_masks_4d
        self.OBS_LANGUAGE_TOKENS = OBS_LANGUAGE_TOKENS
        self.OBS_LANGUAGE_ATTENTION_MASK = OBS_LANGUAGE_ATTENTION_MASK
        self.device = torch.device(device)

        # Force config.dtype="float32" BEFORE instantiating/loading weights so lerobot never downcasts to bf16
        cfg = PI05Policy.config_class.from_pretrained(model_path)
        cfg.device = str(self.device)
        cfg.dtype = "float32"

        self.policy = (
            PI05Policy.from_pretrained(model_path, config=cfg)
            .to(device=self.device, dtype=torch.float32)
            .eval()
        )
        self.policy.config.device = str(self.device)
        self.policy.config.dtype = "float32"
        if hasattr(self.policy.model, "config") and hasattr(self.policy.model.config, "dtype"):
            self.policy.model.config.dtype = "float32"

        for p in self.policy.parameters():
            p.requires_grad_(False)
        for _, b in self.policy.named_buffers():
            if b.is_floating_point() and b.dtype != torch.float32:
                b.data = b.data.to(device=self.device, dtype=torch.float32)

        self.fp32_audit = verify_strict_fp32_policy(self.policy, torch.float32)

        self._tok = _SPAdapter(tokenizer_path)
        overrides = {
            "device_processor": {"device": str(self.device)},
            "tokenizer_processor": {"tokenizer": self._tok, "tokenizer_name": None},
        }
        self.preprocess, _ = make_pre_post_processors(
            self.policy.config, model_path, preprocessor_overrides=overrides
        )
        self.model = self.policy.model
        self.action_dim = int(self.policy.config.output_features["action"].shape[0])
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.num_steps = int(self.policy.config.num_inference_steps)

        ns_bytes = (pathlib.Path(model_path) / "norm_stats.json").read_bytes()
        self.norm_stats_sha256 = hashlib.sha256(ns_bytes).hexdigest()
        ns = json.loads(ns_bytes.decode("utf-8"))["norm_stats"]
        self._state_q01 = np.asarray(ns["state"]["q01"], dtype=np.float32)
        self._state_q99 = np.asarray(ns["state"]["q99"], dtype=np.float32)
        self._act_q01 = torch.tensor(
            ns["actions"]["q01"][: self.action_dim], dtype=torch.float32, device=self.device
        )
        self._act_q99 = torch.tensor(
            ns["actions"]["q99"][: self.action_dim], dtype=torch.float32, device=self.device
        )

        if self.device.type == "cuda" and torch.cuda.is_available():
            vram_gib = float(torch.cuda.memory_allocated(self.device) / (1024.0 ** 3))
            self.fp32_audit["vram_allocated_gib"] = round(vram_gib, 3)
        self.fp32_audit["norm_stats_sha256"] = self.norm_stats_sha256


def infer_n_candidates_libero(
    engine: StrictFP32LiberoPi05Engine,
    obs: Dict[str, Any],
    language: str,
    cand_seeds: List[int],
) -> List[np.ndarray]:
    """Encode LIBERO VLM prefix ONCE and denoise N candidate chunks in strict FP32."""
    torch = engine.torch
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    if img.shape[0] != 224 or img.shape[1] != 224:
        img = engine.cv2.resize(img, (224, 224), interpolation=engine.cv2.INTER_AREA)
    if wrist.shape[0] != 224 or wrist.shape[1] != 224:
        wrist = engine.cv2.resize(wrist, (224, 224), interpolation=engine.cv2.INTER_AREA)

    state = np.concatenate(
        [obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
    ).astype(np.float32)
    q01 = engine._state_q01[: state.shape[-1]]
    q99 = engine._state_q99[: state.shape[-1]]
    state_norm = (state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

    raw = {
        "observation.images.image": torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0,
        "observation.images.image2": torch.from_numpy(wrist).permute(2, 0, 1).contiguous().float() / 255.0,
        "observation.state": torch.from_numpy(state_norm).contiguous().float(),
        "task": language,
    }
    batch = engine.preprocess(raw)
    images, img_masks = engine.policy._preprocess_images(batch)
    lang_tokens = batch[engine.OBS_LANGUAGE_TOKENS]
    lang_masks = batch[engine.OBS_LANGUAGE_ATTENTION_MASK]

    chunks: List[np.ndarray] = []
    with torch.no_grad():
        pe, ppm, pam = engine.model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        assert pe.dtype == torch.float32, f"Non-FP32 prefix_embs: {pe.dtype}"
        att2d = engine.make_att_2d_masks(ppm, pam)
        pos = torch.cumsum(ppm, dim=1) - 1
        att4d = engine.prepare_attention_masks_4d(att2d)
        engine.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv = engine.model.paligemma_with_expert.forward(
            attention_mask=att4d, position_ids=pos, past_key_values=None, inputs_embeds=[pe, None], use_cache=True
        )
        dt = -1.0 / float(engine.num_steps)
        for s in cand_seeds:
            if s < 0:
                x = torch.zeros((1, engine.chunk_size, engine.max_action_dim), device=engine.device, dtype=torch.float32)
            else:
                g = torch.Generator(device=engine.device).manual_seed(int(s))
                x = torch.randn(
                    (1, engine.chunk_size, engine.max_action_dim), generator=g, device=engine.device, dtype=torch.float32
                )
            for step in range(engine.num_steps):
                tt = torch.full((1,), 1.0 + step * dt, dtype=torch.float32, device=engine.device)
                v = engine.model.denoise_step(prefix_pad_masks=ppm, past_key_values=pkv, x_t=x, timestep=tt)
                assert v.dtype == torch.float32, f"Non-FP32 velocity output: {v.dtype}"
                x = x + dt * v
            sliced = x[0, :, : engine.action_dim]
            unnorm = (sliced + 1.0) / 2.0 * (engine._act_q99 - engine._act_q01 + 1e-6) + engine._act_q01
            chunks.append(unnorm.detach().cpu().numpy().astype(np.float32))
    return chunks


def _reset_libero(env, init_state: np.ndarray):
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    return obs


def run_libero_branch(
    env,
    init_state: np.ndarray,
    language: str,
    engine: StrictFP32LiberoPi05Engine,
    prefix_actions: List[np.ndarray],
    eef_at_fork_ref: np.ndarray,
    fork_chunk: np.ndarray,
    fork_replan_idx: int,
    cont_branch_id: int,
    det_cont: bool,
    state_tag: str,
    max_steps: int,
    replan_steps: int,
    base_seed: int,
) -> Tuple[bool, int]:
    obs = _reset_libero(env, init_state)
    steps = 0
    for act in prefix_actions:
        obs, _, done, _ = env.step(act.tolist())
        steps += 1
        if env.check_success():
            return True, steps
        if done:
            return False, steps

    eef_diff = float(np.max(np.abs(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - eef_at_fork_ref)))
    assert eef_diff <= 1e-12, f"LIBERO bit-exact fork replay failed: eef_diff={eef_diff}"

    for ptr in range(min(replan_steps, len(fork_chunk))):
        if steps >= max_steps:
            return False, steps
        obs, _, done, _ = env.step(fork_chunk[ptr].tolist())
        steps += 1
        if env.check_success():
            return True, steps
        if done:
            return False, steps

    replan_idx = fork_replan_idx + 1
    chunk: Optional[np.ndarray] = None
    ptr = 0
    while steps < max_steps:
        if chunk is None or ptr >= replan_steps:
            s = -1 if det_cont else stable_seed(base_seed, "lib_cont", state_tag, fork_replan_idx, cont_branch_id, replan_idx)
            chunk = infer_n_candidates_libero(engine, obs, language, [s])[0]
            ptr = 0
            replan_idx += 1
        obs, _, done, _ = env.step(chunk[ptr].tolist())
        ptr += 1
        steps += 1
        if env.check_success():
            return True, steps
        if done:
            return False, steps
    return False, steps


def summarize_pure_zero_audit(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact 1x pure_zero_n1 Veto-1 audit & paired two-sided McNemar tests vs centroid_det."""
    active = [r for r in records if not r.get("pre_fork_success", False)]

    def _pair_mc(a: List[int], b: List[int]) -> Dict[str, Any]:
        w = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
        l = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
        ci = paired_bootstrap_ci([100.0 * (x - y) for x, y in zip(a, b)])
        return {
            "wins": w,
            "losses": l,
            "mcnemar_p": round(exact_mcnemar_two_sided(w, l), 6),
            "ci95_pp": list(ci),
        }

    def _agg(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not recs:
            return {"n": 0}
        n = len(recs)
        pz = [int(r["pure_zero_n1"]) for r in recs]
        cent_det = [int(r["centroid_det_outcome"]) for r in recs]
        det_max = [int(any(r["det_cont_outcomes"])) for r in recs]
        det1 = [int(r["det_cont_outcomes"][0]) for r in recs]
        van = [int(r["vanilla_n1"]) for r in recs]

        sr_pz = 100.0 * sum(pz) / n
        sr_cd = 100.0 * sum(cent_det) / n
        sr_dmax = 100.0 * sum(det_max) / n
        sr_d1 = 100.0 * sum(det1) / n
        sr_van = 100.0 * sum(van) / n

        return {
            "n": n,
            "sr_pct": {
                "pure_zero_n1": round(sr_pz, 2),
                "centroid_selector_det": round(sr_cd, 2),
                "det_cont_n1": round(sr_d1, 2),
                "det_cont_oracle_n8": round(sr_dmax, 2),
                "vanilla_n1": round(sr_van, 2),
            },
            "delta_pp": {
                "centroid_det_minus_pure_zero": round(sr_cd - sr_pz, 2),
                "det_oracle_minus_pure_zero": round(sr_dmax - sr_pz, 2),
                "pure_zero_minus_vanilla": round(sr_pz - sr_van, 2),
                "centroid_det_minus_vanilla": round(sr_cd - sr_van, 2),
            },
            "paired_tests": {
                "centroid_det_vs_pure_zero": _pair_mc(cent_det, pz),
                "det_cont_oracle_vs_pure_zero": _pair_mc(det_max, pz),
                "pure_zero_vs_vanilla": _pair_mc(pz, van),
                "centroid_det_vs_vanilla": _pair_mc(cent_det, van),
            },
        }

    return {
        "all_states": _agg(records),
        "active_only": _agg(active),
    }


def build_libero_fork_summary(records: List[Dict[str, Any]], n_cand: int) -> Dict[str, Any]:
    """Combine standard P99 C-A1 summary with P0 pure_zero_n1 Veto-1 audit."""
    sm = summarize_fork_records(records, n_cand)
    pz = summarize_pure_zero_audit(records)
    sm["pure_zero_audit"] = pz
    for split in ("all_states", "active_only"):
        if sm.get(split, {}).get("n", 0) > 0 and pz.get(split, {}).get("n", 0) > 0:
            sm[split]["sr_pct"]["pure_zero_n1"] = pz[split]["sr_pct"]["pure_zero_n1"]
            sm[split]["decomposition_pp"]["delta_centroid_det_vs_pure_zero"] = pz[split]["delta_pp"][
                "centroid_det_minus_pure_zero"
            ]
            sm[split]["decomposition_pp"]["delta_pure_zero_vs_van"] = pz[split]["delta_pp"][
                "pure_zero_minus_vanilla"
            ]
            sm[split]["paired_tests"]["centroid_det_vs_pure_zero"] = pz[split]["paired_tests"][
                "centroid_det_vs_pure_zero"
            ]
            sm[split]["paired_tests"]["pure_zero_vs_vanilla"] = pz[split]["paired_tests"][
                "pure_zero_vs_vanilla"
            ]
    return sm


def run_unit_tests() -> None:
    print("[C-A1 LIBERO STAGE-2 UNIT TEST] Running U1-U5 (0-GPU SAC verification)...")

    # U1: Medoid outlier rejection & C-A1 decomposition
    cands = [np.zeros((50, 7), dtype=np.float32) + v for v in [0.0, 0.02, -0.01, 5.0]]
    assert select_medoid_index(cands) in (0, 1, 2), "U1 medoid picked outlier"
    recs = [{
        "pre_fork_success": False,
        "vanilla_n1": 0,
        "pure_zero_n1": 0,
        "naive_oracle_outcomes": [0, 1, 0, 0, 0, 0, 0, 0],
        "identical_clone_outcomes": [0, 1, 0, 0, 0, 0, 0, 0],
        "crn_locked_outcomes": [0] * 8,
        "det_cont_outcomes": [0] * 8,
        "centroid_crn_outcome": 0,
        "centroid_det_outcome": 1,
    }]
    sm1 = build_libero_fork_summary(recs, 8)
    assert sm1["all_states"]["decomposition_pp"]["delta_clone_mirage_vs_van"] == 100.0
    assert sm1["all_states"]["ratios"]["rho_mirage_cni_over_obs"] == 1.0
    print("  [PASS U1] Medoid & C-A1 decomposition verified.")

    # U2: P0 pure_zero_n1 Veto-1 baseline & exact paired two-sided McNemar test vs centroid_det
    pz_recs: List[Dict[str, Any]] = []
    for i in range(20):
        # pure_zero_n1 succeeds on 12/20 (60%); centroid_det succeeds on 10/20 (50%): 0 wins, 2 losses -> p=0.5
        pz_ok = int(i < 12)
        cd_ok = int(i < 10)
        van_ok = int(i < 6)
        pz_recs.append({
            "pre_fork_success": False,
            "vanilla_n1": van_ok,
            "pure_zero_n1": pz_ok,
            "naive_oracle_outcomes": [int(i < 16)] + [0] * 7,
            "identical_clone_outcomes": [int(i < 14)] + [0] * 7,
            "crn_locked_outcomes": [int(i < 10)] + [0] * 7,
            "det_cont_outcomes": [int(i < 14)] + [0] * 7,
            "centroid_crn_outcome": int(i < 9),
            "centroid_det_outcome": cd_ok,
        })
    sm2 = build_libero_fork_summary(pz_recs, 8)
    pza = sm2["pure_zero_audit"]["all_states"]
    assert pza["sr_pct"]["pure_zero_n1"] == 60.0
    assert pza["sr_pct"]["centroid_selector_det"] == 50.0
    assert pza["delta_pp"]["centroid_det_minus_pure_zero"] == -10.0
    mc_cd_pz = sm2["all_states"]["paired_tests"]["centroid_det_vs_pure_zero"]
    assert mc_cd_pz["wins"] == 0 and mc_cd_pz["losses"] == 2
    assert abs(mc_cd_pz["mcnemar_p"] - exact_mcnemar_two_sided(0, 2)) < 1e-9
    mc_pz_van = sm2["all_states"]["paired_tests"]["pure_zero_vs_vanilla"]
    assert mc_pz_van["wins"] == 6 and mc_pz_van["losses"] == 0
    assert abs(mc_pz_van["mcnemar_p"] - exact_mcnemar_two_sided(6, 0)) < 1e-9
    print(
        f"  [PASS U2] pure_zero_n1 Veto-1 audit verified (PureZ0={pza['sr_pct']['pure_zero_n1']}%, "
        f"CentDet={pza['sr_pct']['centroid_selector_det']}%, McNemar p={mc_cd_pz['mcnemar_p']})."
    )

    # U3: P1 evaluate_gate_a hard stop-loss fuse (both GO and STOP triggers at n=10)
    go_recs = pz_recs[:10]
    ga_go = evaluate_gate_a(build_libero_fork_summary(go_recs, 8))
    assert ga_go["passed"] is True, f"U3 expected Gate A GO, got {ga_go}"

    stop_recs = []
    for i in range(10):
        ok = int(i < 5)
        stop_recs.append({
            "pre_fork_success": False,
            "vanilla_n1": ok,
            "pure_zero_n1": ok,
            "naive_oracle_outcomes": [ok] * 8,
            "identical_clone_outcomes": [ok] * 8,
            "crn_locked_outcomes": [ok] * 8,
            "det_cont_outcomes": [ok] * 8,
            "centroid_crn_outcome": ok,
            "centroid_det_outcome": ok,
        })
    ga_stop = evaluate_gate_a(build_libero_fork_summary(stop_recs, 8))
    assert ga_stop["passed"] is False and ga_stop["verdict"] == "STOP_FALSIFIED_CNI_WEAK", f"U3 stop fail: {ga_stop}"
    print(f"  [PASS U3] Gate A fuse verified at n=10: go={ga_go['verdict']}, stop={ga_stop['verdict']}.")

    # U4: P1 Strict FP32 config + parameter + float-buffer validator (zero GPU required)
    class _FakeTensor:
        def __init__(self, dtype: str, is_fp: bool = True) -> None:
            self.dtype = dtype
            self._is_fp = is_fp

        def is_floating_point(self) -> bool:
            return self._is_fp

    class _FakeCfg:
        def __init__(self, dtype: str) -> None:
            self.dtype = dtype

    class _FakePolicy:
        def __init__(self, cfg_dtype: str, p_dtype: str, b_dtype: str) -> None:
            self.config = _FakeCfg(cfg_dtype)
            self.model = type("_M", (), {"config": _FakeCfg(cfg_dtype)})()
            self._p = [("w", _FakeTensor(p_dtype, True))]
            self._b = [("inv_freq", _FakeTensor(b_dtype, True)), ("idx", _FakeTensor("int64", False))]

        def named_parameters(self):
            return self._p

        def named_buffers(self):
            return self._b

    ok_audit = verify_strict_fp32_policy(_FakePolicy("float32", "float32", "float32"), "float32")
    assert ok_audit["fp32_verified"] is True and ok_audit["n_float_buffers_checked"] == 1
    for bad_case in [
        _FakePolicy("bfloat16", "float32", "float32"),
        _FakePolicy("float32", "bfloat16", "float32"),
        _FakePolicy("float32", "float32", "bfloat16"),
    ]:
        raised = False
        try:
            verify_strict_fp32_policy(bad_case, "float32")
        except RuntimeError:
            raised = True
        assert raised, "U4 failed to reject non-FP32 config/param/buffer!"
    print("  [PASS U4] Strict FP32 config + param + float-buffer validator verified.")

    # U5: Atomic BOM-free UTF-8 JSON write
    tmp_p = pathlib.Path(__file__).resolve().parent / "_unit_test_p104_libero_tmp.json"
    try:
        atomic_write_json(tmp_p, {"ok": True, "dtype": "float32"})
        raw = tmp_p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf") and not raw.startswith(b"\xff\xfe")
        assert json.loads(raw.decode("utf-8"))["dtype"] == "float32"
    finally:
        if tmp_p.exists():
            tmp_p.unlink()
    print("  [PASS U5] Atomic BOM-free UTF-8 JSON write verified.")
    print("[C-A1 LIBERO STAGE-2 UNIT TEST] ALL 5/5 PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="C-A1 Stage-2 Best-of-N Mirage on LIBERO-10 (Pi0.5 3.3B FP32)")
    ap.add_argument("--unit_test", action="store_true")
    ap.add_argument("--shared_root", type=str, default=SHARED_DEFAULT)
    ap.add_argument("--model_path", type=str, default=MODEL_DEFAULT)
    ap.add_argument("--tokenizer_path", type=str, default=TOKENIZER_DEFAULT)
    ap.add_argument("--suite", type=str, default="libero_10")
    ap.add_argument("--trials_per_task", type=int, default=2)
    ap.add_argument("--n_cand", type=int, default=8)
    ap.add_argument("--fork_indices", type=str, default="0,4")
    ap.add_argument("--mid_trials_per_task", type=int, default=1)
    ap.add_argument("--gate_a_states", type=int, default=10)
    ap.add_argument("--max_steps", type=int, default=400)
    ap.add_argument("--replan_steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--out_json",
        type=str,
        default="/root/gpufree-data/contrarian_2026/ca01_bon_mirage/results/p104_ca01_bon_mirage_libero10_pi05.json",
    )
    args = ap.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    shared = pathlib.Path(args.shared_root)
    for p in [shared / "VLA-CF", shared / "VLA-CF/eval"]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    t0 = time.perf_counter()
    engine = StrictFP32LiberoPi05Engine(args.model_path, args.tokenizer_path)
    print(f"[C-A1 LIBERO FP32 AUDIT] {json.dumps(engine.fp32_audit)}", flush=True)

    fork_list = [int(x.strip()) for x in args.fork_indices.split(",") if x.strip() != ""]
    out_path = pathlib.Path(args.out_json)

    cfg_record = dict(vars(args))
    cfg_record["dtype"] = "float32"
    payload: Dict[str, Any] = {
        "experiment": f"C-A1_BON_MIRAGE_LIBERO_{args.suite.upper()}_PI05",
        "config": cfg_record,
        "fp32_audit": engine.fp32_audit,
        "gate_a": None,
        "records_by_fork": {str(f): [] for f in fork_list},
        "summaries_by_fork": {},
        "status": "running",
    }
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if str(prev.get("status", "")).startswith("early_stopped_"):
            print(f"[C-A1 LIBERO RESUME] Already stopped at Gate A: {prev['status']}", flush=True)
            return
        payload["gate_a"] = prev.get("gate_a")
        for fk in fork_list:
            payload["records_by_fork"][str(fk)] = prev.get("records_by_fork", {}).get(str(fk), [])

    suite = benchmark.get_benchmark_dict()[args.suite]()
    for f_idx in fork_list:
        fk_str = str(f_idx)
        recs = payload["records_by_fork"].setdefault(fk_str, [])
        done_keys = {r["state_key"] for r in recs}
        n_trials = args.trials_per_task if f_idx == 0 else args.mid_trials_per_task

        for ep in range(n_trials):
            for tid in range(suite.n_tasks):
                task = suite.get_task(tid)
                init_states = suite.get_task_init_states(tid)
                if ep >= len(init_states):
                    continue
                skey = f"{args.suite}|t{tid:02d}|e{ep:02d}|f{f_idx:02d}"
                if skey in done_keys:
                    continue

                bddl = os.path.join(
                    str(shared / "VLA-CF/libero/libero/bddl_files"), task.problem_folder, task.bddl_file
                )
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
                env.seed(args.seed)
                t_ep = time.perf_counter()
                try:
                    obs = _reset_libero(env, init_states[ep])
                    prefix_actions: List[np.ndarray] = []
                    pre_done = False
                    pre_timeout = False
                    for r_idx in range(f_idx):
                        p_seed = stable_seed(args.seed, "lib_pref", skey, r_idx)
                        p_chunk = infer_n_candidates_libero(engine, obs, str(task.language), [p_seed])[0]
                        for ptr in range(args.replan_steps):
                            obs, _, done, _ = env.step(p_chunk[ptr].tolist())
                            prefix_actions.append(p_chunk[ptr].copy())
                            if env.check_success():
                                pre_done = True
                                break
                            if done:
                                pre_timeout = True
                                break
                        if pre_done or pre_timeout:
                            break

                    if pre_done:
                        rec = {
                            "state_key": skey,
                            "pre_fork_success": True,
                            "vanilla_n1": 1,
                            "pure_zero_n1": 1,
                            "pure_zero_steps": int(len(prefix_actions)),
                            "naive_oracle_outcomes": [1] * args.n_cand,
                            "identical_clone_outcomes": [1] * args.n_cand,
                            "crn_locked_outcomes": [1] * args.n_cand,
                            "det_cont_outcomes": [1] * args.n_cand,
                            "centroid_crn_outcome": 1,
                            "centroid_det_outcome": 1,
                            "elapsed_s": round(time.perf_counter() - t_ep, 2),
                        }
                    else:
                        eef_ref = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                        c_seeds = [stable_seed(args.seed, "lib_cand", skey, i) for i in range(args.n_cand)]
                        # Encode prefix ONCE for all N stochastic candidates + 1 deterministic z=0 baseline (-1)
                        all_cands = infer_n_candidates_libero(engine, obs, str(task.language), c_seeds + [-1])
                        cands = all_cands[: args.n_cand]
                        z0_chunk = all_cands[-1]
                        med_i = select_medoid_index(cands)

                        ok0, st0 = run_libero_branch(
                            env, init_states[ep], str(task.language), engine, prefix_actions, eef_ref,
                            cands[0], f_idx, 0, False, skey, args.max_steps, args.replan_steps, args.seed,
                        )
                        # 1x-compute Veto-1 baseline: deterministic z=0 at fork + deterministic z=0 continuation
                        ok_z0, st_z0 = run_libero_branch(
                            env, init_states[ep], str(task.language), engine, prefix_actions, eef_ref,
                            z0_chunk, f_idx, 0, True, skey, args.max_steps, args.replan_steps, args.seed,
                        )
                        naive, clone, crn, det = [int(ok0)], [int(ok0)], [int(ok0)], []
                        for i in range(1, args.n_cand):
                            ok_n, _ = run_libero_branch(
                                env, init_states[ep], str(task.language), engine, prefix_actions, eef_ref,
                                cands[i], f_idx, i, False, skey, args.max_steps, args.replan_steps, args.seed,
                            )
                            ok_cl, _ = run_libero_branch(
                                env, init_states[ep], str(task.language), engine, prefix_actions, eef_ref,
                                cands[0], f_idx, i, False, skey, args.max_steps, args.replan_steps, args.seed,
                            )
                            ok_crn, _ = run_libero_branch(
                                env, init_states[ep], str(task.language), engine, prefix_actions, eef_ref,
                                cands[i], f_idx, 0, False, skey, args.max_steps, args.replan_steps, args.seed,
                            )
                            naive.append(int(ok_n))
                            clone.append(int(ok_cl))
                            crn.append(int(ok_crn))
                        for i in range(args.n_cand):
                            ok_d, _ = run_libero_branch(
                                env, init_states[ep], str(task.language), engine, prefix_actions, eef_ref,
                                cands[i], f_idx, 0, True, skey, args.max_steps, args.replan_steps, args.seed,
                            )
                            det.append(int(ok_d))
                        rec = {
                            "state_key": skey,
                            "pre_fork_success": False,
                            "vanilla_n1": int(ok0),
                            "vanilla_steps": int(st0),
                            "pure_zero_n1": int(ok_z0),
                            "pure_zero_steps": int(st_z0),
                            "naive_oracle_outcomes": naive,
                            "identical_clone_outcomes": clone,
                            "crn_locked_outcomes": crn,
                            "det_cont_outcomes": det,
                            "centroid_idx": int(med_i),
                            "centroid_crn_outcome": int(crn[med_i]),
                            "centroid_det_outcome": int(det[med_i]),
                            "elapsed_s": round(time.perf_counter() - t_ep, 2),
                        }
                finally:
                    env.close()

                recs.append(rec)
                done_keys.add(skey)
                sm = build_libero_fork_summary(recs, args.n_cand)
                payload["summaries_by_fork"][fk_str] = sm
                a = sm["all_states"]["sr_pct"]
                dec = sm["all_states"]["decomposition_pp"]
                print(
                    f"  [LIBERO f={f_idx} {len(recs):2d} {skey}] Van={a['vanilla_n1']:5.1f}% | "
                    f"PureZ0={a['pure_zero_n1']:5.1f}% | CentDet={a['centroid_selector_det']:5.1f}% | "
                    f"Naive={a['naive_oracle_n8']:5.1f}% | Clone={a['identical_clone_n8']:5.1f}% "
                    f"({dec['delta_clone_mirage_vs_van']:+5.1f}pp) | CRN={a['crn_locked_n8']:5.1f}% | "
                    f"Det={a['det_cont_oracle_n8']:5.1f}% | {rec['elapsed_s']:.1f}s",
                    flush=True,
                )
                atomic_write_json(out_path, payload)

                # Hard Gate-A stop-loss fuse at f=0 after completing all suite.n_tasks tasks (default n=10)
                if (
                    f_idx == 0
                    and args.gate_a_states > 0
                    and len(recs) == args.gate_a_states
                    and payload.get("gate_a") is None
                ):
                    ga = evaluate_gate_a(sm)
                    ga["checked_at_n"] = len(recs)
                    payload["gate_a"] = ga
                    print(
                        f"[GATE A CHECK @ f=0 n={len(recs)}] verdict={ga['verdict']} passed={ga['passed']} | "
                        f"d_clone={ga['delta_clone_pp']:+.2f}pp d_obs={ga['delta_obs_pp']:+.2f}pp "
                        f"d_cni={ga['delta_cni_pp']:+.2f}pp rho={ga['rho_mirage']:.4f} "
                        f"p={ga['clone_vs_van_mcnemar_p']:.6f}",
                        flush=True,
                    )
                    if not ga["passed"]:
                        payload["status"] = f"early_stopped_{ga['verdict']}"
                        payload["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
                        atomic_write_json(out_path, payload)
                        print(f"[C-A1 LIBERO EARLY STOP] Gate A failed -> {out_path}", flush=True)
                        return
                    atomic_write_json(out_path, payload)

    payload["status"] = "completed"
    payload["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    atomic_write_json(out_path, payload)
    print(f"[C-A1 LIBERO DONE] elapsed={payload['total_elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
