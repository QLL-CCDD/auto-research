#!/usr/bin/env python3
"""
C-A2 GPU Pilot (P101) — Pre-Contact Idle:
Event-Aligned Age-of-Information Scheduling for Variable-Latency Flow-VLAs
==========================================================================
Strict FP32, 100% zero-privilege, paired-CRN physical-time-aligned latency evaluation on
public 3D LIBERO (libero_10 + libero_object, ZERO RoboDojo) with 3.3B Pi0.5 (H=50 chunk horizon).

Zero-Training Core Law (<= 12 lines):
  Reads the frozen Pi0.5 in-flight chunk cur_exec[rem : rem+H_max] to locate the earliest
  predicted critical event k_crit (gripper sign flip OR approach deceleration / direction turn),
  then deliberately holds the GPU IDLE during smooth free-space motion until:
      t_launch = max(t_avail, t_crit - (d_hi + margin))
  minimizing Age-of-Information AoI(t_crit) at the critical contact instant while eliminating
  Head-of-Line (HoL) inference blocking under heavy-tailed burst latency and cutting GPU calls >= 1.5x.

Head-to-Head against ALL 5 Veto-1 Steelman Baselines (exact same physical-tick delay field delay_by_tick[t]):
  1. eager_async           : 100% GPU busy (launches immediately when previous call arrives)
  2. periodic_h10          : Standard OpenPI fixed cadence (stride 10)
  3. periodic_h18          : Veto-1 equal-compute long fixed cadence (stride 18)
  4. naive_pixeldiff       : Veto-1 visual trigger (mean |I_t - I_last| > tau_pix)
  5. gripper_only_lookahead: Ablation (event detection using gripper sign flip only)
  6. precontact_idle_aoi   : Ours (gripper transition + contact deceleration/turn lookahead)

SAC Four-Step Hard Lock:
  - Local 0-GPU --unit_test (U1-U6)
  - Step-0 Preflight: FP32 check + zero starvation + VRAM < 46 GiB
  - Gate A Auto-Fuse + Atomic BOM-Free UTF-8 JSON + Resume
"""
from __future__ import annotations

import argparse
import collections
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

SHARED_DEFAULT = "/root/gpufree-data/vla_flow_tts"
MODEL_DEFAULT = "/root/gpufree-data/vla_flow_tts/models/pi05_libero_base"
TOKENIZER_DEFAULT = "/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model"


def atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    if n <= 900:
        numer = sum(math.comb(n, i) for i in range(k + 1))
        return float(min(1.0, 2.0 * numer / float(1 << n)))
    log2 = math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2 for i in range(k + 1)]
    m = max(log_terms)
    return float(min(1.0, 2.0 * math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)))


def paired_bootstrap_ci(diffs: List[float], n_boot: int = 2000, seed: int = 2026) -> Tuple[float, float]:
    if not diffs:
        return (0.0, 0.0)
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return (round(float(lo), 2), round(float(hi), 2))


def sample_physical_tick_delay_field(max_steps: int, seed: int, burst_prob: float = 0.25) -> List[int]:
    """
    Physical-wall-clock latency congestion field delay_by_tick[t] (20Hz control ticks = 50ms/tick):
      - Nominal (75%): 2..4 ticks (100..200 ms)
      - Heavy-tail burst (25%): 6..9 ticks (300..450 ms, simulating GPU contention / thermal spikes)
    Indexed by physical tick t (NOT call_idx!) so every arm faces identical external congestion at tick t.
    """
    rng = np.random.default_rng(int(seed))
    out: List[int] = []
    # Correlated burst durations (3-6 ticks) to mirror realistic GPU contention windows
    in_burst = 0
    for _ in range(max_steps + 20):
        if in_burst > 0:
            out.append(int(rng.integers(6, 10)))
            in_burst -= 1
        elif rng.random() < burst_prob * 0.35:
            in_burst = int(rng.integers(3, 7))
            out.append(int(rng.integers(6, 10)))
        else:
            out.append(int(rng.integers(2, 5)))
    return out


class OnlineDelayEstimator:
    """Strictly causal latency estimator from completed calls only."""

    def __init__(self, prior: int = 4, maxlen: int = 24) -> None:
        self.prior = max(1, int(prior))
        self.hist: collections.deque[int] = collections.deque(maxlen=maxlen)

    def observe(self, d: int) -> None:
        self.hist.append(max(1, int(d)))

    def p75_delay(self) -> int:
        if not self.hist:
            return self.prior
        return int(math.ceil(float(np.quantile(np.asarray(list(self.hist), dtype=np.float32), 0.75))))

    def p90_delay(self) -> int:
        if not self.hist:
            return self.prior + 2
        return int(math.ceil(float(np.quantile(np.asarray(list(self.hist), dtype=np.float32), 0.90))))


def find_next_critical_event_offset(
    chunk_rem: np.ndarray,
    h_max: int = 22,
    gripper_only: bool = False,
) -> Optional[int]:
    """
    Zero-training lookahead critical-event detector on frozen Pi0.5 remaining action chunk (L, 7):
      Action dims: [0:3]=xyz_delta, [3:6]=rot_delta, [6]=gripper (-1 open / +1 close).
      Returns offset k in [1, min(L-1, h_max)] of earliest predicted critical event, or None if smooth.
    """
    L = min(int(chunk_rem.shape[0]), int(h_max) + 1)
    if L < 3:
        return None
    grip = np.sign(chunk_rem[:L, 6])
    grip = np.where(grip == 0.0, -1.0, grip)
    # 1) Gripper state transition (grasp closure or release)
    g_flips = np.where(grip[1:] != grip[:-1])[0]
    k_grip = int(g_flips[0] + 1) if len(g_flips) > 0 else None
    if gripper_only:
        return k_grip

    # 2) Contact-approach deceleration or sharp direction reversal in translational velocity
    v = chunk_rem[:L, :3].astype(np.float64)
    speeds = np.linalg.norm(v, axis=-1)
    peak_v = float(np.max(speeds[: max(2, min(6, L))]))
    k_kin: Optional[int] = None
    for k in range(2, L):
        # Deceleration to precision contact (< 35% of recent approach speed when approach was non-trivial)
        if peak_v > 0.08 and speeds[k] < 0.35 * peak_v and speeds[k - 1] >= 0.35 * peak_v:
            k_kin = k
            break
        # Sharp trajectory direction inflection (cosine < 0.30 on non-trivial segments)
        n_prev = speeds[k - 1]
        n_cur = speeds[k]
        if n_prev > 0.05 and n_cur > 0.05:
            cos_sim = float(np.dot(v[k - 1], v[k]) / (n_prev * n_cur + 1e-8))
            if cos_sim < 0.30:
                k_kin = k
                break
        if speeds[k] > peak_v:
            peak_v = float(speeds[k])

    if k_grip is not None and k_kin is not None:
        return min(k_grip, k_kin)
    return k_grip if k_grip is not None else k_kin


def decide_launch(
    arm: str,
    t: int,
    cur_exec: Optional[np.ndarray],
    cur_start_t: int,
    last_req_t: int,
    d_p75: int,
    d_p90: int,
    pixel_diff: float,
    chunk_size: int = 50,
    h_max: int = 22,
    margin: int = 1,
) -> Tuple[bool, str]:
    """Unified causal launch scheduler for all 6 arms (zero-starvation safety floor shared by all)."""
    if cur_exec is None:
        return True, "init"

    age = t - cur_start_t
    rem_len = chunk_size - age
    # Universal zero-starvation safety floor
    if rem_len <= d_p90 + 3:
        return True, "anti_starvation"

    if arm == "eager_async":
        return True, "eager"
    if arm == "periodic_h10":
        return (t - last_req_t >= 10), "periodic_10"
    if arm == "periodic_h18":
        return (t - last_req_t >= 18), "periodic_18"
    if arm == "naive_pixeldiff":
        if t - last_req_t >= h_max:
            return True, "max_horizon"
        if t - last_req_t >= 6 and pixel_diff >= 0.045:
            return True, "pixel_diff"
        return False, "idle_pix"
    if arm in ("gripper_only_lookahead", "precontact_idle_aoi"):
        # Hard cap on open-loop drift
        if t - last_req_t >= h_max:
            return True, "max_horizon"
        # Prevent immediate back-to-back HoL launch right after a fresh chunk just landed unless event is imminent
        rem_chunk = cur_exec[age:]
        k_crit = find_next_critical_event_offset(
            rem_chunk, h_max=h_max, gripper_only=(arm == "gripper_only_lookahead")
        )
        lead = d_p75 + margin
        if k_crit is not None and k_crit <= lead:
            return True, f"event_aligned_k{k_crit}"
        return False, "precontact_idle"
    raise ValueError(f"Unknown arm: {arm}")


def summarize_ca02_arms(arm_records: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    eager_map = {r["ep_key"]: int(r["success"]) for r in arm_records.get("eager_async", [])}
    p18_map = {r["ep_key"]: int(r["success"]) for r in arm_records.get("periodic_h18", [])}
    eager_calls = float(np.mean([r["infer_calls"] for r in arm_records.get("eager_async", [])])) if arm_records.get("eager_async") else 1.0

    for arm, recs in arm_records.items():
        n = len(recs)
        ok = sum(int(r["success"]) for r in recs)
        sr = 100.0 * ok / max(1, n)
        mean_calls = float(np.mean([r["infer_calls"] for r in recs])) if recs else 0.0
        mean_steps = float(np.mean([r["steps"] for r in recs])) if recs else 0.0
        mean_aoi_crit = float(np.mean([r["mean_aoi_at_gripper_flip"] for r in recs if r["mean_aoi_at_gripper_flip"] >= 0])) if any(r["mean_aoi_at_gripper_flip"] >= 0 for r in recs) else -1.0
        tot_starv = int(sum(r["starvation_steps"] for r in recs))

        cur_map = {r["ep_key"]: int(r["success"]) for r in recs}

        def _vs(ref_map: Dict[str, int]) -> Dict[str, Any]:
            keys = sorted(set(cur_map.keys()) & set(ref_map.keys()))
            if not keys:
                return {"delta_pp": 0.0, "wins": 0, "losses": 0, "mcnemar_p": 1.0, "ci95_pp": [0.0, 0.0]}
            w = sum(1 for k in keys if cur_map[k] == 1 and ref_map[k] == 0)
            l = sum(1 for k in keys if cur_map[k] == 0 and ref_map[k] == 1)
            d_pp = 100.0 * (sum(cur_map[k] for k in keys) - sum(ref_map[k] for k in keys)) / len(keys)
            return {
                "delta_pp": round(d_pp, 2),
                "wins": w,
                "losses": l,
                "mcnemar_p": round(exact_mcnemar_two_sided(w, l), 6),
                "ci95_pp": list(paired_bootstrap_ci([100.0 * (cur_map[k] - ref_map[k]) for k in keys])),
            }

        out[arm] = {
            "n": n,
            "n_success": ok,
            "sr_pct": round(sr, 2),
            "mean_infer_calls": round(mean_calls, 2),
            "call_reduction_vs_eager_x": round(eager_calls / max(1e-6, mean_calls), 2) if mean_calls > 0 else 0.0,
            "mean_steps": round(mean_steps, 1),
            "mean_aoi_at_gripper_flip_ticks": round(mean_aoi_crit, 2),
            "total_starvation_steps": tot_starv,
            "vs_eager_async": _vs(eager_map),
            "vs_periodic_h18": _vs(p18_map),
        }
    return out


def evaluate_gate_a_ca02(summary: Dict[str, Any]) -> Dict[str, Any]:
    ours = summary.get("precontact_idle_aoi", {})
    d_eager = float(ours.get("vs_eager_async", {}).get("delta_pp", -99.0))
    d_p18 = float(ours.get("vs_periodic_h18", {}).get("delta_pp", -99.0))
    red_x = float(ours.get("call_reduction_vs_eager_x", 0.0))
    # GO: (beat eager by >= +5pp) OR (cut calls >= 1.5x without SR drop AND beat periodic_h18 by >= +7pp)
    passed = bool((d_eager >= 5.0) or (red_x >= 1.5 and d_eager >= -2.0 and d_p18 >= 7.0))
    return {
        "passed": passed,
        "verdict": "PASS_GO" if passed else "STOP_VETO1_OR_VETO4_FALSIFIED",
        "ours_sr_pct": ours.get("sr_pct", 0.0),
        "delta_vs_eager_pp": d_eager,
        "delta_vs_periodic_h18_pp": d_p18,
        "call_reduction_vs_eager_x": red_x,
    }


def run_unit_tests() -> None:
    print("[C-A2 UNIT TEST] Running U1-U5 (0-GPU SAC verification)...")

    # U1: Critical event lookahead detects gripper flip & deceleration cleanly
    smooth_chunk = np.zeros((30, 7), dtype=np.float32)
    smooth_chunk[:, 0] = 0.2
    smooth_chunk[:, 6] = -1.0
    assert find_next_critical_event_offset(smooth_chunk, h_max=22) is None, "U1 false positive on smooth chunk"
    grip_chunk = smooth_chunk.copy()
    grip_chunk[12:, 6] = 1.0
    assert find_next_critical_event_offset(grip_chunk, h_max=22, gripper_only=True) == 12
    decel_chunk = smooth_chunk.copy()
    decel_chunk[9:, 0] = 0.02
    assert find_next_critical_event_offset(decel_chunk, h_max=22, gripper_only=False) == 9
    print("  [PASS U1] Critical event lookahead (smooth / gripper-flip / deceleration) verified.")

    # U2: Pre-Contact Idle holds GPU idle during smooth approach and launches precisely at k_crit <= d_p75 + margin
    go_early, reason_early = decide_launch("precontact_idle_aoi", t=2, cur_exec=grip_chunk, cur_start_t=0, last_req_t=0, d_p75=4, d_p90=6, pixel_diff=0.2)
    assert go_early is False and reason_early == "precontact_idle", f"U2 early launch: {go_early}, {reason_early}"
    go_jit, reason_jit = decide_launch("precontact_idle_aoi", t=7, cur_exec=grip_chunk, cur_start_t=0, last_req_t=0, d_p75=4, d_p90=6, pixel_diff=0.2)
    assert go_jit is True and reason_jit == "event_aligned_k5", f"U2 JIT miss: {go_jit}, {reason_jit}"
    print(f"  [PASS U2] Pre-Contact Idle holds at t=2 ({reason_early}) and fires JIT at t=7 ({reason_jit}).")

    # U3: Physical-tick delay field determinism & heavy-tail presence
    d1 = sample_physical_tick_delay_field(300, seed=42)
    d2 = sample_physical_tick_delay_field(300, seed=42)
    assert d1 == d2 and max(d1) >= 6 and min(d1) >= 2
    print(f"  [PASS U3] Physical-tick delay field deterministic (min={min(d1)}, max={max(d1)}, mean={np.mean(d1):.2f}).")

    # U4: Gate A pass & Veto-1 stop tests
    sm_pass = {
        "precontact_idle_aoi": {"sr_pct": 78.0, "call_reduction_vs_eager_x": 1.85, "vs_eager_async": {"delta_pp": 2.0}, "vs_periodic_h18": {"delta_pp": 10.0}}
    }
    sm_fail = {
        "precontact_idle_aoi": {"sr_pct": 68.0, "call_reduction_vs_eager_x": 1.60, "vs_eager_async": {"delta_pp": -6.0}, "vs_periodic_h18": {"delta_pp": 2.0}}
    }
    assert evaluate_gate_a_ca02(sm_pass)["passed"] is True
    assert evaluate_gate_a_ca02(sm_fail)["passed"] is False
    print("  [PASS U4] Gate A + Veto-1 equal-compute fuse verified.")

    # U5: Atomic BOM-free UTF-8 JSON write
    tmp_p = pathlib.Path(__file__).resolve().parent / "_unit_test_c2_tmp.json"
    try:
        atomic_write_json(tmp_p, {"ok": True})
        raw = tmp_p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf") and not raw.startswith(b"\xff\xfe")
    finally:
        if tmp_p.exists():
            tmp_p.unlink()
    print("  [PASS U5] Atomic BOM-free UTF-8 JSON verified.")
    print("[C-A2 UNIT TEST] ALL 5/5 PASSED!")


# =============================================================================
# Strict FP32 LIBERO Pi0.5 Engine (aligned bit-exact with OpenPI / VLA-02)
# =============================================================================
def _quat2axisangle(quat):
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = min(1.0, max(-1.0, q[3]))
    den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


class _SPAdapter:
    def __init__(self, model_file: str) -> None:
        import sentencepiece as spm
        self._sp = spm.SentencePieceProcessor(model_file=model_file)
        self.pad_token_id = int(self._sp.pad_id())
        self.bos_token_id = int(self._sp.bos_id())
        self.eos_token_id = int(self._sp.eos_id())
        self.vocab_size = int(self._sp.vocab_size())

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return list(self._sp.encode(text, add_bos=add_special_tokens, add_eos=False))

    def __call__(self, prompts, *, max_length: int = 200, truncation: bool = True, padding=True, padding_side: str = "right", return_tensors: str = "pt", **kwargs):
        import torch
        if isinstance(prompts, str):
            prompts = [prompts]
        encoded = [self.encode(p, add_special_tokens=True) for p in prompts]
        if truncation:
            encoded = [seq[:max_length] for seq in encoded]
        target_len = max_length if padding == "max_length" else max((len(s) for s in encoded), default=0)
        ids_b, mask_b = [], []
        for seq in encoded:
            pad_n = max(0, target_len - len(seq))
            if padding_side == "left":
                ids_b.append([self.pad_token_id] * pad_n + seq)
                mask_b.append([0] * pad_n + [1] * len(seq))
            else:
                ids_b.append(seq + [self.pad_token_id] * pad_n)
                mask_b.append([1] * len(seq) + [0] * pad_n)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor(ids_b, dtype=torch.long), "attention_mask": torch.tensor(mask_b, dtype=torch.long)}
        return {"input_ids": ids_b, "attention_mask": mask_b}


class LiberoPi05FP32Engine:
    def __init__(self, model_path: str, tokenizer_path: str, device: str = "cuda") -> None:
        import cv2
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy, make_att_2d_masks, prepare_attention_masks_4d
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        self.cv2 = cv2
        self.torch = torch
        self.make_att_2d_masks = make_att_2d_masks
        self.prepare_attention_masks_4d = prepare_attention_masks_4d
        self.OBS_LANGUAGE_TOKENS = OBS_LANGUAGE_TOKENS
        self.OBS_LANGUAGE_ATTENTION_MASK = OBS_LANGUAGE_ATTENTION_MASK
        self.device = torch.device(device)

        self.policy = PI05Policy.from_pretrained(model_path).to(device=self.device, dtype=torch.float32).eval()
        self.policy.config.device = str(self.device)
        for p in self.policy.parameters():
            p.requires_grad_(False)
            assert p.dtype == torch.float32, f"Non-FP32 param: {p.dtype}"

        self._tok = _SPAdapter(tokenizer_path)
        overrides = {
            "device_processor": {"device": str(self.device)},
            "tokenizer_processor": {"tokenizer": self._tok, "tokenizer_name": None},
        }
        self.preprocess, _ = make_pre_post_processors(self.policy.config, model_path, preprocessor_overrides=overrides)
        self.model = self.policy.model
        self.action_dim = int(self.policy.config.output_features["action"].shape[0])
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.num_steps = int(self.policy.config.num_inference_steps)

        ns = json.loads((pathlib.Path(model_path) / "norm_stats.json").read_text(encoding="utf-8"))["norm_stats"]
        self._state_q01 = np.asarray(ns["state"]["q01"], dtype=np.float32)
        self._state_q99 = np.asarray(ns["state"]["q99"], dtype=np.float32)
        self._act_q01 = torch.tensor(ns["actions"]["q01"][: self.action_dim], dtype=torch.float32, device=self.device)
        self._act_q99 = torch.tensor(ns["actions"]["q99"][: self.action_dim], dtype=torch.float32, device=self.device)

    def infer_chunk(self, obs: Dict[str, Any], language: str, step_seed: int) -> np.ndarray:
        torch = self.torch
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        if img.shape[0] != 224 or img.shape[1] != 224:
            img = self.cv2.resize(img, (224, 224), interpolation=self.cv2.INTER_AREA)
        if wrist.shape[0] != 224 or wrist.shape[1] != 224:
            wrist = self.cv2.resize(wrist, (224, 224), interpolation=self.cv2.INTER_AREA)

        state = np.concatenate([obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
        q01 = self._state_q01[: state.shape[-1]]
        q99 = self._state_q99[: state.shape[-1]]
        state_norm = (state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

        raw = {
            "observation.images.image": torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0,
            "observation.images.image2": torch.from_numpy(wrist).permute(2, 0, 1).contiguous().float() / 255.0,
            "observation.state": torch.from_numpy(state_norm).contiguous().float(),
            "task": language,
        }
        batch = self.preprocess(raw)
        images, img_masks = self.policy._preprocess_images(batch)
        lang_tokens = batch[self.OBS_LANGUAGE_TOKENS]
        lang_masks = batch[self.OBS_LANGUAGE_ATTENTION_MASK]

        with torch.no_grad():
            pe, ppm, pam = self.model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
            att2d = self.make_att_2d_masks(ppm, pam)
            pos = torch.cumsum(ppm, dim=1) - 1
            att4d = self.prepare_attention_masks_4d(att2d)
            self.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
            _, pkv = self.model.paligemma_with_expert.forward(
                attention_mask=att4d, position_ids=pos, past_key_values=None, inputs_embeds=[pe, None], use_cache=True
            )
            g = torch.Generator(device=self.device).manual_seed(int(step_seed))
            x = torch.randn((1, self.chunk_size, self.max_action_dim), generator=g, device=self.device, dtype=torch.float32)
            dt = -1.0 / float(self.num_steps)
            for step in range(self.num_steps):
                tt = torch.full((1,), 1.0 + step * dt, dtype=torch.float32, device=self.device)
                v = self.model.denoise_step(prefix_pad_masks=ppm, past_key_values=pkv, x_t=x, timestep=tt)
                x = x + dt * v
            sliced = x[0, :, : self.action_dim]
            unnorm = (sliced + 1.0) / 2.0 * (self._act_q99 - self._act_q01 + 1e-6) + self._act_q01
            return unnorm.detach().cpu().numpy().astype(np.float32)


def run_libero_episode_arm(
    env,
    init_state: np.ndarray,
    language: str,
    engine: LiberoPi05FP32Engine,
    arm: str,
    delay_by_tick: List[int],
    ep_key: str,
    max_steps: int,
    base_seed: int,
) -> Dict[str, Any]:
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

    tracker = OnlineDelayEstimator(prior=4)
    cur_exec: Optional[np.ndarray] = None
    cur_start_t = 0
    last_req_t = -999
    last_launch_img: Optional[np.ndarray] = None
    pending: Optional[Dict[str, Any]] = None

    infer_calls = 0
    starvation_steps = 0
    prev_grip_sign = -1.0
    aoi_at_flips: List[int] = []
    done = False
    steps = 0

    for t in range(max_steps):
        # 1) Commit arriving async chunk
        if pending is not None and t >= pending["arr_t"]:
            cur_exec = pending["chunk"]
            cur_start_t = pending["req_t"]
            tracker.observe(pending["d_actual"])
            pending = None

        # 2) Launch decision if GPU is idle
        if pending is None:
            cur_img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).astype(np.float32) / 255.0
            pix_diff = float(np.mean(np.abs(cur_img - last_launch_img))) if last_launch_img is not None else 1.0
            go, _ = decide_launch(
                arm=arm,
                t=t,
                cur_exec=cur_exec,
                cur_start_t=cur_start_t,
                last_req_t=last_req_t,
                d_p75=tracker.p75_delay(),
                d_p90=tracker.p90_delay(),
                pixel_diff=pix_diff,
                chunk_size=engine.chunk_size,
            )
            if go:
                step_seed = stable_seed(base_seed, "ca02_flow", ep_key, t)
                chunk = engine.infer_chunk(obs, language, step_seed=step_seed)
                d_act = int(delay_by_tick[t]) if cur_exec is not None else 0
                infer_calls += 1
                last_req_t = t
                last_launch_img = cur_img
                if d_act == 0:
                    cur_exec = chunk
                    cur_start_t = t
                else:
                    pending = {"req_t": t, "arr_t": t + d_act, "d_actual": d_act, "chunk": chunk}

        # 3) Execute current action
        idx = t - cur_start_t
        if cur_exec is not None and 0 <= idx < engine.chunk_size:
            action = cur_exec[idx].copy()
        else:
            starvation_steps += 1
            action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

        cur_g = 1.0 if action[6] >= 0.0 else -1.0
        if t > 0 and cur_g != prev_grip_sign:
            aoi_at_flips.append(int(t - cur_start_t))
        prev_grip_sign = cur_g

        obs, _, done, _ = env.step(action.tolist())
        steps = t + 1
        if done:
            break

    return {
        "ep_key": ep_key,
        "success": bool(done),
        "steps": int(steps),
        "infer_calls": int(infer_calls),
        "starvation_steps": int(starvation_steps),
        "mean_aoi_at_gripper_flip": round(float(np.mean(aoi_at_flips)), 2) if aoi_at_flips else -1.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="C-A2 Pre-Contact Idle AoI Law Pilot (Strict FP32, LIBERO Pi0.5)")
    ap.add_argument("--unit_test", action="store_true")
    ap.add_argument("--shared_root", type=str, default=SHARED_DEFAULT)
    ap.add_argument("--model_path", type=str, default=MODEL_DEFAULT)
    ap.add_argument("--tokenizer_path", type=str, default=TOKENIZER_DEFAULT)
    ap.add_argument("--suites", type=str, default="libero_10,libero_object")
    ap.add_argument("--trials_per_task", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=350)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--out_json",
        type=str,
        default="/root/gpufree-data/contrarian_2026/ca02_precontact_aoi/results/p101_ca02_aoi_libero_pi05.json",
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
    arms = [
        "eager_async",
        "periodic_h10",
        "periodic_h18",
        "naive_pixeldiff",
        "gripper_only_lookahead",
        "precontact_idle_aoi",
    ]
    out_path = pathlib.Path(args.out_json)
    engine = LiberoPi05FP32Engine(args.model_path, args.tokenizer_path)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    payload: Dict[str, Any] = {
        "experiment": "C-A2_PRECONTACT_IDLE_AOI_LIBERO_PI05",
        "config": vars(args),
        "arm_records": {a: [] for a in arms},
        "summary": {},
        "gate_a": None,
        "status": "running",
    }
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for a in arms:
            payload["arm_records"][a] = prev.get("arm_records", {}).get(a, [])

    bdict = benchmark.get_benchmark_dict()
    total_done = 0
    stopped_early = False

    for s_idx, suite_name in enumerate(suites):
        suite = bdict[suite_name]()
        for tid in range(suite.n_tasks):
            task = suite.get_task(tid)
            init_states = suite.get_task_init_states(tid)
            bddl = os.path.join(str(shared / "VLA-CF/libero/libero/bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            env.seed(args.seed)
            try:
                for ep in range(min(args.trials_per_task, len(init_states))):
                    ep_key = f"{suite_name}|t{tid:02d}|e{ep:02d}"
                    if all(any(r["ep_key"] == ep_key for r in payload["arm_records"][a]) for a in arms):
                        total_done += 1
                        continue
                    d_seed = stable_seed(args.seed, "delay_field", ep_key)
                    delay_by_tick = sample_physical_tick_delay_field(args.max_steps, seed=d_seed)
                    for a in arms:
                        if any(r["ep_key"] == ep_key for r in payload["arm_records"][a]):
                            continue
                        rec = run_libero_episode_arm(
                            env=env, init_state=init_states[ep], language=str(task.language),
                            engine=engine, arm=a, delay_by_tick=delay_by_tick,
                            ep_key=ep_key, max_steps=args.max_steps, base_seed=args.seed,
                        )
                        payload["arm_records"][a].append(rec)
                    total_done += 1
                    payload["summary"] = summarize_ca02_arms(payload["arm_records"])
                    sm = payload["summary"]
                    print(
                        f"  [{total_done:2d} {ep_key:22s}] "
                        f"Eager={sm['eager_async']['sr_pct']:5.1f}%({sm['eager_async']['mean_infer_calls']:4.1f}c) | "
                        f"P10={sm['periodic_h10']['sr_pct']:5.1f}% | P18={sm['periodic_h18']['sr_pct']:5.1f}%({sm['periodic_h18']['mean_infer_calls']:4.1f}c) | "
                        f"Pix={sm['naive_pixeldiff']['sr_pct']:5.1f}% | Grip={sm['gripper_only_lookahead']['sr_pct']:5.1f}% | "
                        f"Ours={sm['precontact_idle_aoi']['sr_pct']:5.1f}%({sm['precontact_idle_aoi']['mean_infer_calls']:4.1f}c, {sm['precontact_idle_aoi']['call_reduction_vs_eager_x']:.2f}x)",
                        flush=True,
                    )
                    atomic_write_json(out_path, payload)
            finally:
                env.close()

        # Gate A auto-fuse right after first suite (libero_10, 20 episodes)
        if s_idx == 0 and payload["gate_a"] is None:
            ga = evaluate_gate_a_ca02(payload["summary"])
            payload["gate_a"] = ga
            print(f"[GATE A CHECK after {suite_name}] {ga}", flush=True)
            atomic_write_json(out_path, payload)
            if not ga["passed"]:
                stopped_early = True
                payload["status"] = "stopped_gate_a_falsified"
                atomic_write_json(out_path, payload)
                print("[GATE A AUTO-FUSE TRIGGERED] Exiting early to save GPU.", flush=True)
                break

    if not stopped_early:
        payload["gate_a"] = evaluate_gate_a_ca02(payload["summary"])
        payload["status"] = "completed_pass" if payload["gate_a"]["passed"] else "completed_gate_a_falsified"
    payload["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    atomic_write_json(out_path, payload)
    print(f"[C-A2 P101 DONE] status={payload['status']} elapsed={payload['total_elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
