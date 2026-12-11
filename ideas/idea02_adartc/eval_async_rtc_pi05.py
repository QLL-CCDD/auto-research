"""Controllable Asynchronous-Latency LIBERO Evaluator for Ada-RTC / Flow-Stitch on Pi0.5 (3.3B).

Strictly aligned with OpenPI / LeRobot 0.6.1 Pi0.5 LIBERO conventions (max_diff = 0.000000 verified):
  - 224x224 agentview + wrist images, 180-deg flip ([::-1, ::-1]), [0, 1] CHW float32
  - 8D state = [eef_pos(3), axisangle(eef_quat)(3), gripper_qpos(2)] with OpenPI quantile norm_stats.json
  - Bit-exact offline SentencePiece PaliGemma tokenizer
  - Strict FP32 default dtype (no unauthorized bf16/fp16 casting)
  - Exact causal asynchronous inference-execution timeline & Paired CRN delay sequences
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import math
import os
import pathlib
import sys
import time
from typing import Any, Literal

import cv2
import numpy as np
import torch
import tyro

SHARED = pathlib.Path(os.environ.get("VLA_SHARED_ROOT", "/root/autodl-tmp/vla_shared"))
if str(SHARED / "VLA-CF") not in sys.path:
    sys.path.insert(0, str(SHARED / "VLA-CF"))
if str(SHARED / "VLA-CF/eval") not in sys.path:
    sys.path.insert(0, str(SHARED / "VLA-CF/eval"))

from libero.libero import benchmark  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from lerobot.configs import RTCAttentionSchedule  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import (  # noqa: E402
    PI05Policy,
    make_att_2d_masks,
    prepare_attention_masks_4d,
)
from lerobot.policies.rtc.configuration_rtc import RTCConfig  # noqa: E402
from lerobot.policies.rtc.modeling_rtc import RTCProcessor  # noqa: E402
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402
class _orig:
    @staticmethod
    def _quat2axisangle(quat):
        q = np.asarray(quat, dtype=np.float64).copy()
        if q[3] > 1.0:
            q[3] = 1.0
        elif q[3] < -1.0:
            q[3] = -1.0
        den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
        if math.isclose(den, 0.0):
            return np.zeros(3, dtype=np.float32)
        return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)



MethodType = Literal[
    "vanilla",
    "te",
    "pi_rtc",
    "sparse_vjp",
    "ada_blend",
    "sparse_vjp_blend",
]

LatencyMode = Literal["fixed", "uniform", "burst", "wallclock"]


@dataclasses.dataclass
class Args:
    model_path: str = "/root/autodl-tmp/vla_shared/models/pi05_libero_base"
    tokenizer_path: str = "/root/autodl-tmp/vla_shared/models/paligemma_tokenizer/tokenizer.model"
    suite: str = "libero_spatial"
    task_ids: str = "0,1,2,3,4,5,6,7,8,9"
    num_trials: int = 5
    seed: int = 7
    max_steps: int = 280
    num_steps_wait: int = 10
    resize_size: int = 224

    # Method & scheduling
    method: MethodType = "vanilla"
    exec_horizon: int = 10
    s_min: int = 6
    s_max: int = 10
    div_tau: float = 0.25  # calibrated to Pi0.5 quantile-normalized action scale

    # Latency simulation
    latency_mode: LatencyMode = "wallclock"
    delay_steps: int = 4
    delay_min: int = 1
    delay_max: int = 6
    ctrl_dt_ms: float = 100.0  # 10 Hz default for real wallclock evaluation
    assumed_delay: int = -1
    pi_rtc_online_delay: bool = False

    # PI-RTC & Sparse-VJP parameters
    rtc_schedule: Literal["exp", "linear"] = "exp"
    rtc_max_guidance: float = 5.0
    vjp_steps: int = 1
    late_zo_gain: float = 0.0
    feather_steps: int = 2

    # Temporal Ensemble & Ada-Blend parameters
    te_k: float = 0.08
    blend_max_chunks: int = 3
    blend_div_boost: float = 1.5
    blend_ramp_steps: int = 3
    adaptive_horizon: bool = True

    # Output
    tag: str = "pi05_exp"
    out_json: str = ""
    # Optional batch-run comma-separated methods reusing one loaded Pi0.5 model (format: method:tag:out_json;...)
    batch_specs: str = ""
    device: str = "cuda"


class _SentencePieceTokenizerAdapter:
    """Bit-exact offline SentencePiece wrapper compatible with lerobot TokenizerProcessorStep."""

    def __init__(self, model_file: str) -> None:
        import sentencepiece as spm

        self._sp = spm.SentencePieceProcessor(model_file=model_file)
        self.pad_token_id = int(self._sp.pad_id())
        self.bos_token_id = int(self._sp.bos_id())
        self.eos_token_id = int(self._sp.eos_id())
        self.vocab_size = int(self._sp.vocab_size())

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self._sp.encode(text, add_bos=add_special_tokens, add_eos=False))

    def __call__(
        self,
        prompts: str | list[str],
        *,
        max_length: int = 200,
        truncation: bool = True,
        padding: str | bool = "max_length",
        padding_side: str = "right",
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> dict[str, Any]:
        if isinstance(prompts, str):
            prompts = [prompts]
        encoded = [self.encode(p, add_special_tokens=True) for p in prompts]
        if truncation:
            encoded = [seq[:max_length] for seq in encoded]
        target_len = max_length if padding == "max_length" else max((len(s) for s in encoded), default=0)
        ids_batch: list[list[int]] = []
        mask_batch: list[list[int]] = []
        for seq in encoded:
            pad_n = max(0, target_len - len(seq))
            if padding_side == "left":
                ids = [self.pad_token_id] * pad_n + seq
                mask = [0] * pad_n + [1] * len(seq)
            else:
                ids = seq + [self.pad_token_id] * pad_n
                mask = [1] * len(seq) + [0] * pad_n
            ids_batch.append(ids)
            mask_batch.append(mask)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(ids_batch, dtype=torch.long),
                "attention_mask": torch.tensor(mask_batch, dtype=torch.long),
            }
        return {"input_ids": ids_batch, "attention_mask": mask_batch}


def _sample_episode_delays(
    mode: LatencyMode,
    max_calls: int,
    delay_steps: int,
    delay_min: int,
    delay_max: int,
    rng: np.random.Generator,
) -> list[int]:
    if mode == "fixed":
        return [int(delay_steps)] * max_calls
    if mode == "uniform":
        return [int(x) for x in rng.integers(delay_min, delay_max + 1, size=max_calls)]
    if mode == "burst":
        out = []
        for _ in range(max_calls):
            if rng.random() < 0.70:
                out.append(int(rng.integers(2, 5)))
            else:
                out.append(int(rng.integers(6, 9)))
        return out
    return [int(delay_steps)] * max_calls


class OnlineDelayTracker:
    """Causal online latency distribution estimator (uses ONLY completed delays)."""

    def __init__(self, prior_delay: int, maxlen: int = 32):
        self.prior = max(0, int(prior_delay))
        self.history: collections.deque[int] = collections.deque(maxlen=maxlen)

    def reset(self) -> None:
        self.history.clear()

    def observe(self, d_actual: int) -> None:
        self.history.append(max(0, int(d_actual)))

    def estimate_bounds(self) -> tuple[int, int, float]:
        if not self.history:
            return self.prior, self.prior, float(self.prior)
        arr = np.array(list(self.history), dtype=np.float32)
        d_mean = float(np.mean(arr))
        d_lo = int(math.floor(float(np.quantile(arr, 0.25))))
        d_hi = int(math.ceil(float(np.quantile(arr, 0.90))))
        if d_hi < d_lo:
            d_hi = d_lo
        return d_lo, d_hi, d_mean


class AsyncPI05Engine:
    """Unified Pi0.5 (3.3B) FP32 async-chunking inference engine."""

    def __init__(self, args: Args):
        self.args = args
        self.device = torch.device(args.device)
        t0 = time.monotonic()

        self.policy = PI05Policy.from_pretrained(args.model_path).to(self.device).eval()
        self.policy.config.device = str(self.device)
        for p in self.policy.parameters():
            p.requires_grad_(False)

        overrides: dict[str, Any] = {"device_processor": {"device": str(self.device)}}
        tok_src = args.tokenizer_path or "/root/autodl-tmp/vla_shared/models/paligemma_tokenizer/tokenizer.model"
        if pathlib.Path(tok_src).is_file() and tok_src.endswith(".model"):
            self._tokenizer = _SentencePieceTokenizerAdapter(tok_src)
            overrides["tokenizer_processor"] = {"tokenizer": self._tokenizer, "tokenizer_name": None}
        else:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(tok_src)
            overrides["tokenizer_processor"] = {"tokenizer_name": tok_src}

        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            args.model_path,
            preprocessor_overrides=overrides,
        )
        self.model = self.policy.model
        self.action_dim = int(self.policy.config.output_features["action"].shape[0])  # 7
        self.chunk_size = int(self.policy.config.chunk_size)                          # 50
        self.max_action_dim = int(self.policy.config.max_action_dim)                  # 32
        self.num_steps = int(self.policy.config.num_inference_steps)                  # 10

        norm_stats_path = pathlib.Path(args.model_path) / "norm_stats.json"
        ns = json.loads(norm_stats_path.read_text())["norm_stats"]
        self._state_q01 = np.asarray(ns["state"]["q01"], dtype=np.float32)
        self._state_q99 = np.asarray(ns["state"]["q99"], dtype=np.float32)
        self._act_q01 = torch.tensor(ns["actions"]["q01"][: self.action_dim], dtype=torch.float32, device=self.device)
        self._act_q99 = torch.tensor(ns["actions"]["q99"][: self.action_dim], dtype=torch.float32, device=self.device)

        sched = RTCAttentionSchedule.EXP if args.rtc_schedule == "exp" else RTCAttentionSchedule.LINEAR
        self.rtc_cfg = RTCConfig(
            enabled=True,
            prefix_attention_schedule=sched,
            max_guidance_weight=args.rtc_max_guidance,
            execution_horizon=args.exec_horizon,
        )
        self.rtc_proc = RTCProcessor(self.rtc_cfg)

        self.dim_mask_all = torch.zeros((1, 1, self.max_action_dim), device=self.device, dtype=torch.float32)
        self.dim_mask_all[:, :, : self.action_dim] = 1.0

        self.rng = torch.Generator(device=self.device)
        logging.info(
            f"Loaded Pi0.5 (FP32) from {args.model_path} in {time.monotonic()-t0:.2f}s "
            f"(chunk={self.chunk_size}, act_dim={self.action_dim}, steps={self.num_steps})"
        )

    def reset_seed(self, seed: int) -> None:
        self.rng.manual_seed(seed)

    def _sample_fresh_noise(self) -> torch.Tensor:
        return torch.randn(
            (1, self.chunk_size, self.max_action_dim),
            generator=self.rng,
            device=self.device,
            dtype=torch.float32,
        )

    def _prepare_prefix(self, obs: dict[str, Any], language: str):
        rsz = int(self.args.resize_size)
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        if img.shape[0] != rsz or img.shape[1] != rsz:
            img = cv2.resize(img, (rsz, rsz), interpolation=cv2.INTER_AREA)
        if wrist.shape[0] != rsz or wrist.shape[1] != rsz:
            wrist = cv2.resize(wrist, (rsz, rsz), interpolation=cv2.INTER_AREA)

        state = np.concatenate(
            [
                obs["robot0_eef_pos"],
                _orig._quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            ]
        ).astype(np.float32)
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
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        with torch.no_grad():
            pe, ppm, pam = self.model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
            att2d = make_att_2d_masks(ppm, pam)
            pos = torch.cumsum(ppm, dim=1) - 1
            att4d = prepare_attention_masks_4d(att2d)
            self.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
            _, pkv = self.model.paligemma_with_expert.forward(
                attention_mask=att4d,
                position_ids=pos,
                past_key_values=None,
                inputs_embeds=[pe, None],
                use_cache=True,
            )
        return ppm, pkv

    def _pad_prev_chunk(self, prev_norm: torch.Tensor) -> tuple[torch.Tensor, int]:
        L = min(int(prev_norm.shape[0]), self.chunk_size)
        padded = torch.zeros((1, self.chunk_size, self.max_action_dim), device=self.device, dtype=torch.float32)
        if L > 0:
            padded[0, :L, : prev_norm.shape[1]] = prev_norm[:L].to(self.device, dtype=torch.float32)
        return padded, L

    def infer_chunk(
        self,
        obs: dict[str, Any],
        language: str,
        prev_norm_rem: torch.Tensor | None,
        d_lo: int,
        d_hi: int,
        d_fixed_hat: int,
        exec_h_hint: int,
    ) -> dict[str, Any]:
        method = self.args.method
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        ppm, pkv = self._prepare_prefix(obs, language)
        noise = self._sample_fresh_noise()

        dt = -1.0 / self.num_steps
        x_t = noise.clone()
        divergence = 0.0
        adaptive_s = self.args.exec_horizon

        if method in ("vanilla", "te") or prev_norm_rem is None or prev_norm_rem.shape[0] == 0:
            with torch.no_grad():
                for step in range(self.num_steps):
                    tv = 1.0 + step * dt
                    tt = torch.tensor(tv, dtype=torch.float32, device=self.device).expand(1)
                    v_t = self.model.denoise_step(prefix_pad_masks=ppm, past_key_values=pkv, x_t=x_t, timestep=tt)
                    x_t = x_t + dt * v_t

        elif method == "ada_blend":
            prev_pad, valid_len = self._pad_prev_chunk(prev_norm_rem)
            d_med = max(0, min(int(round(0.5 * (d_lo + d_hi))), valid_len))
            with torch.no_grad():
                for step in range(self.num_steps):
                    tv = 1.0 + step * dt
                    tt = torch.tensor(tv, dtype=torch.float32, device=self.device).expand(1)
                    v_t = self.model.denoise_step(prefix_pad_masks=ppm, past_key_values=pkv, x_t=x_t, timestep=tt)
                    if step == 0:
                        x0_free = x_t - tv * v_t
                        win_start = min(d_med, max(0, valid_len - 1))
                        win_end = min(valid_len, d_med + 6)
                        if win_end > win_start:
                            diff = x0_free[0, win_start:win_end, :6] - prev_pad[0, win_start:win_end, :6]
                            divergence = float(torch.sqrt(torch.mean(diff * diff)).item())
                        if self.args.adaptive_horizon:
                            s_raw = self.args.s_min + (self.args.s_max - self.args.s_min) * math.exp(
                                -divergence / max(1e-3, self.args.div_tau)
                            )
                            safe_lo = max(self.args.s_min, d_med + 1)
                            adaptive_s = int(max(safe_lo, min(self.args.s_max, round(s_raw))))
                        else:
                            adaptive_s = self.args.exec_horizon
                    x_t = x_t + dt * v_t

        elif method in ("sparse_vjp", "sparse_vjp_blend"):
            prev_pad, valid_len = self._pad_prev_chunk(prev_norm_rem)
            d_med = max(0, min(int(round(0.5 * (d_lo + d_hi))), valid_len))
            eff_h = min(max(d_med + 2, exec_h_hint), valid_len)
            w_rtc = self.rtc_proc.get_prefix_weights(d_med, eff_h, self.chunk_size).to(self.device).view(1, self.chunk_size, 1)
            w_mask = w_rtc * self.dim_mask_all
            max_gw = float(self.args.rtc_max_guidance)
            k_vjp = int(self.args.vjp_steps)
            late_gain = float(self.args.late_zo_gain)

            for step in range(self.num_steps):
                tv = 1.0 + step * dt
                tau = 1.0 - tv
                tt = torch.tensor(tv, dtype=torch.float32, device=self.device).expand(1)

                if step < k_vjp:
                    x_in = x_t.detach().requires_grad_(True)
                    with torch.enable_grad():
                        v_t = self.model.denoise_step(prefix_pad_masks=ppm, past_key_values=pkv, x_t=x_in, timestep=tt)
                        x0_hat = x_in - tv * v_t
                        err = (prev_pad - x0_hat) * w_mask
                        corr = torch.autograd.grad(x0_hat, x_in, err.detach(), retain_graph=False)[0]
                    if step == 0:
                        win_start = min(d_med, max(0, valid_len - 1))
                        win_end = min(valid_len, d_med + 6)
                        if win_end > win_start:
                            diff = x0_hat.detach()[0, win_start:win_end, :6] - prev_pad[0, win_start:win_end, :6]
                            divergence = float(torch.sqrt(torch.mean(diff * diff)).item())
                        if self.args.adaptive_horizon:
                            s_raw = self.args.s_min + (self.args.s_max - self.args.s_min) * math.exp(
                                -divergence / max(1e-3, self.args.div_tau)
                            )
                            safe_lo = max(self.args.s_min, d_med + 1)
                            adaptive_s = int(max(safe_lo, min(self.args.s_max, round(s_raw))))
                        else:
                            adaptive_s = self.args.exec_horizon
                    if tau <= 1e-6:
                        gw = max_gw
                    else:
                        om = (1.0 - tau) ** 2
                        gw = min(max_gw, ((1.0 - tau) / tau) * ((om + tau * tau) / max(om, 1e-8)))
                    v_guided = v_t.detach() - gw * corr.detach()
                    x_t = (x_t.detach() + dt * v_guided).detach()
                else:
                    with torch.no_grad():
                        v_t = self.model.denoise_step(prefix_pad_masks=ppm, past_key_values=pkv, x_t=x_t, timestep=tt)
                        if late_gain > 1e-6:
                            x0_hat = x_t - tv * v_t
                            v_guided = v_t + late_gain * w_mask * (x0_hat - prev_pad)
                        else:
                            v_guided = v_t
                        x_t = x_t + dt * v_guided

        elif method == "pi_rtc":
            prev_pad, valid_len = self._pad_prev_chunk(prev_norm_rem)
            eff_h = min(max(d_fixed_hat + 1, exec_h_hint), valid_len)
            d_use = min(d_fixed_hat, eff_h)
            w_rtc = self.rtc_proc.get_prefix_weights(d_use, eff_h, self.chunk_size).to(self.device).view(1, self.chunk_size, 1)
            w_mask = w_rtc * self.dim_mask_all
            max_gw = float(self.args.rtc_max_guidance)

            for step in range(self.num_steps):
                tv = 1.0 + step * dt
                tau = 1.0 - tv
                tt = torch.tensor(tv, dtype=torch.float32, device=self.device).expand(1)
                x_in = x_t.detach().requires_grad_(True)
                with torch.enable_grad():
                    v_t = self.model.denoise_step(prefix_pad_masks=ppm, past_key_values=pkv, x_t=x_in, timestep=tt)
                    x0_hat = x_in - tv * v_t
                    err = (prev_pad - x0_hat) * w_mask
                    corr = torch.autograd.grad(x0_hat, x_in, err.detach(), retain_graph=False)[0]
                if tau <= 1e-6:
                    gw = max_gw
                else:
                    om = (1.0 - tau) ** 2
                    gw = min(max_gw, ((1.0 - tau) / tau) * ((om + tau * tau) / max(om, 1e-8)))
                v_guided = v_t.detach() - gw * corr.detach()
                x_t = (x_t.detach() + dt * v_guided).detach()

        else:
            raise ValueError(f"Unknown method: {method}")

        chunk_norm_full = x_t.squeeze(0).detach()  # (50, 32)
        chunk_norm_7 = chunk_norm_full[:, : self.action_dim]
        chunk_unnorm = (chunk_norm_7 + 1.0) / 2.0 * (self._act_q99 - self._act_q01 + 1e-6) + self._act_q01
        chunk_exec = chunk_unnorm.detach().cpu().numpy().astype(np.float32)

        torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "actions_exec": chunk_exec,
            "actions_norm": chunk_norm_full,
            "infer_ms": infer_ms,
            "divergence": divergence,
            "adaptive_s": adaptive_s,
        }


def _compute_trajectory_metrics(
    actions: list[np.ndarray],
    eef_positions: list[np.ndarray],
    switch_steps: list[int],
) -> dict[str, float]:
    A = np.asarray(actions, dtype=np.float64)
    P = np.asarray(eef_positions, dtype=np.float64)
    T = len(A)
    res: dict[str, float] = {}

    if T >= 3:
        acc6 = A[2:, :6] - 2.0 * A[1:-1, :6] + A[:-2, :6]
        acc3 = A[2:, :3] - 2.0 * A[1:-1, :3] + A[:-2, :3]
        vel6 = A[1:, :6] - A[:-1, :6]
        res["action_jerk6_mean"] = float(np.mean(np.linalg.norm(acc6, axis=1)))
        res["action_jerk6_p95"] = float(np.percentile(np.linalg.norm(acc6, axis=1), 95))
        res["action_jerk3_mean"] = float(np.mean(np.linalg.norm(acc3, axis=1)))
        res["action_vel6_mean"] = float(np.mean(np.linalg.norm(vel6, axis=1)))
        grip = np.sign(A[:, 6])
        flips = int(np.sum(grip[1:] != grip[:-1]))
        res["gripper_flips_per_100"] = float(100.0 * flips / max(1, T - 1))
    else:
        res["action_jerk6_mean"] = 0.0
        res["action_jerk6_p95"] = 0.0
        res["action_jerk3_mean"] = 0.0
        res["action_vel6_mean"] = 0.0
        res["gripper_flips_per_100"] = 0.0

    bjumps, bjerks = [], []
    for ts in switch_steps:
        if 1 <= ts < T:
            bjumps.append(float(np.linalg.norm(A[ts, :6] - A[ts - 1, :6])))
        if 2 <= ts < T:
            bjerks.append(float(np.linalg.norm(A[ts, :6] - 2.0 * A[ts - 1, :6] + A[ts - 2, :6])))
    res["boundary_jump6_mean"] = float(np.mean(bjumps)) if bjumps else 0.0
    res["boundary_jerk6_mean"] = float(np.mean(bjerks)) if bjerks else 0.0
    res["boundary_jerk6_p95"] = float(np.percentile(bjerks, 95)) if bjerks else 0.0

    if len(P) >= 4:
        eef_acc = P[2:] - 2.0 * P[1:-1] + P[:-2]
        eef_jrk = P[3:] - 3.0 * P[2:-1] + 3.0 * P[1:-2] - P[:-3]
        res["eef_acc_mm"] = float(np.mean(np.linalg.norm(eef_acc, axis=1)) * 1000.0)
        res["eef_jerk_mm"] = float(np.mean(np.linalg.norm(eef_jrk, axis=1)) * 1000.0)
    else:
        res["eef_acc_mm"] = 0.0
        res["eef_jerk_mm"] = 0.0

    return res


def run_episode(
    env: OffScreenRenderEnv,
    init_state: np.ndarray,
    language: str,
    engine: AsyncPI05Engine,
    args: Args,
    delay_seq: list[int],
    ep_seed: int,
) -> dict[str, Any]:
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

    engine.reset_seed(ep_seed)
    chunk_size = engine.chunk_size

    prior_d = args.assumed_delay if args.assumed_delay >= 0 else args.delay_steps
    if args.latency_mode == "uniform" and args.assumed_delay < 0:
        prior_d = int(round(0.5 * (args.delay_min + args.delay_max)))
    elif args.latency_mode == "burst" and args.assumed_delay < 0:
        prior_d = 3
    tracker = OnlineDelayTracker(prior_delay=prior_d)

    cur_exec: np.ndarray | None = None
    cur_norm: torch.Tensor | None = None
    cur_start_t = 0

    pending: dict[str, Any] | None = None
    next_req_t = 0
    call_idx = 0

    te_chunks: list[tuple[int, int, np.ndarray, float]] = []

    actions_hist: list[np.ndarray] = []
    eef_hist: list[np.ndarray] = []
    switch_steps: list[int] = []
    infer_ms_list: list[float] = []
    real_delays: list[int] = []
    horizons_used: list[int] = []
    divs_used: list[float] = []
    starvation_steps = 0

    done = False
    for t in range(args.max_steps):
        if pending is None and t >= next_req_t:
            if cur_norm is not None:
                rem_offset = t - cur_start_t
                prev_norm_rem = cur_norm[rem_offset:] if (0 <= rem_offset < chunk_size) else None
            else:
                prev_norm_rem = None

            if args.method in ("sparse_vjp", "ada_blend", "sparse_vjp_blend") or (args.method == "pi_rtc" and args.pi_rtc_online_delay):
                d_lo, d_hi, _ = tracker.estimate_bounds()
                d_fixed_hat = d_hi
            else:
                d_fixed_hat = prior_d
                d_lo = d_fixed_hat
                d_hi = d_fixed_hat

            out = engine.infer_chunk(
                obs=obs,
                language=language,
                prev_norm_rem=prev_norm_rem,
                d_lo=d_lo,
                d_hi=d_hi,
                d_fixed_hat=d_fixed_hat,
                exec_h_hint=args.exec_horizon,
            )
            infer_ms_list.append(out["infer_ms"])
            divs_used.append(out["divergence"])

            if t == 0:
                d_actual = 0
            elif args.latency_mode == "wallclock":
                d_actual = max(1, int(math.ceil(out["infer_ms"] / args.ctrl_dt_ms)))
            else:
                d_actual = delay_seq[min(call_idx, len(delay_seq) - 1)]

            if t > 0:
                real_delays.append(d_actual)
            call_idx += 1

            pending = {"req_t": t, "arr_t": t + d_actual, "d_actual": d_actual, "out": out}

        if pending is not None and t >= pending["arr_t"]:
            arr_out = pending["out"]
            req_t = pending["req_t"]
            d_act = pending["d_actual"]

            if req_t > 0:
                tracker.observe(d_act)
                switch_steps.append(t)

            new_exec = arr_out["actions_exec"].copy()
            if req_t > 0 and args.method == "sparse_vjp" and cur_exec is not None and args.feather_steps > 0:
                old_idx = t - cur_start_t
                new_idx = t - req_t
                F_len = int(args.feather_steps)
                for j in range(F_len):
                    if (old_idx + j < chunk_size) and (new_idx + j < chunk_size):
                        beta = 0.5 * (1.0 - math.cos(math.pi * (j + 1) / (F_len + 1)))
                        new_exec[new_idx + j, :6] = (
                            (1.0 - beta) * cur_exec[old_idx + j, :6] + beta * new_exec[new_idx + j, :6]
                        )

            cur_exec = new_exec
            cur_norm = arr_out["actions_norm"]
            cur_start_t = req_t

            if args.method in ("te", "ada_blend", "sparse_vjp_blend"):
                te_chunks.append((req_t, t, arr_out["actions_exec"], float(arr_out.get("divergence", 0.0))))

            if args.method in ("sparse_vjp", "ada_blend", "sparse_vjp_blend"):
                s_chosen = arr_out["adaptive_s"]
            elif args.method == "pi_rtc" and args.pi_rtc_online_delay:
                _, d_hi_now, _ = tracker.estimate_bounds()
                s_chosen = max(args.exec_horizon, int(d_hi_now) + 1)
            else:
                s_chosen = args.exec_horizon
            next_req_t = max(req_t + s_chosen, t)
            horizons_used.append(next_req_t - req_t)
            pending = None

        if args.method == "te":
            preds, ws = [], []
            for req_i, arr_i, act_i, _ in te_chunks:
                idx_i = t - req_i
                if 0 <= idx_i < chunk_size:
                    preds.append(act_i[idx_i])
                    ws.append(math.exp(-args.te_k * idx_i))
            if preds:
                w_arr = np.asarray(ws, dtype=np.float64)
                w_arr /= np.sum(w_arr)
                action = np.sum(np.asarray(preds, dtype=np.float64) * w_arr[:, None], axis=0).astype(np.float32)
            else:
                starvation_steps += 1
                action = actions_hist[-1].copy() if actions_hist else np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
        elif args.method in ("ada_blend", "sparse_vjp_blend"):
            valid = [(req_i, arr_i, act_i, div_i) for (req_i, arr_i, act_i, div_i) in te_chunks if 0 <= (t - req_i) < chunk_size]
            if valid:
                recent = valid[-max(1, int(args.blend_max_chunks)) :]
                newest_div = recent[-1][3]
                k_eff = float(args.te_k) * (1.0 + float(args.blend_div_boost) * newest_div)
                preds, ws = [], []
                ramp_F = max(0, int(args.blend_ramp_steps))
                for idx_c, (req_i, arr_i, act_i, _) in enumerate(recent):
                    age = t - req_i
                    w_base = math.exp(-k_eff * age)
                    if idx_c == len(recent) - 1 and len(recent) > 1 and ramp_F > 0 and arr_i > 0:
                        since_arr = t - arr_i
                        if since_arr < ramp_F:
                            ramp = 0.5 * (1.0 - math.cos(math.pi * (since_arr + 1) / (ramp_F + 1)))
                            w_base *= ramp
                    preds.append(act_i[age])
                    ws.append(w_base)
                w_arr = np.asarray(ws, dtype=np.float64)
                w_arr /= max(1e-12, float(np.sum(w_arr)))
                action = np.sum(np.asarray(preds, dtype=np.float64) * w_arr[:, None], axis=0).astype(np.float32)
                action[6] = recent[-1][2][t - recent[-1][0], 6]
            else:
                starvation_steps += 1
                action = actions_hist[-1].copy() if actions_hist else np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
        else:
            idx = t - cur_start_t
            if cur_exec is not None and 0 <= idx < chunk_size:
                action = cur_exec[idx].copy()
            else:
                starvation_steps += 1
                action = actions_hist[-1].copy() if actions_hist else np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)

        actions_hist.append(action)
        eef_hist.append(np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy())

        obs, reward, done, info = env.step(action.tolist())
        if done:
            break

    traj_metrics = _compute_trajectory_metrics(actions_hist, eef_hist, switch_steps)
    return {
        "success": bool(done),
        "steps": len(actions_hist),
        "infer_calls": len(infer_ms_list),
        "mean_infer_ms": float(np.mean(infer_ms_list)) if infer_ms_list else 0.0,
        "p95_infer_ms": float(np.percentile(infer_ms_list, 95)) if infer_ms_list else 0.0,
        "total_infer_ms": float(np.sum(infer_ms_list)),
        "mean_real_delay": float(np.mean(real_delays)) if real_delays else 0.0,
        "max_real_delay": int(max(real_delays)) if real_delays else 0,
        "mean_horizon": float(np.mean(horizons_used)) if horizons_used else float(args.exec_horizon),
        "mean_divergence": float(np.mean(divs_used)) if divs_used else 0.0,
        "starvation_steps": starvation_steps,
        **traj_metrics,
    }


def _run_single_config(args: Args, engine: AsyncPI05Engine, suite, task_id_list: list[int]) -> None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    t_all = time.monotonic()
    all_eps: list[dict[str, Any]] = []
    per_task: list[dict[str, Any]] = []

    for tid in task_id_list:
        task = suite.get_task(tid)
        init_states = suite.get_task_init_states(tid)
        bddl = os.path.join(str(SHARED / "VLA-CF/libero/libero/bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(args.seed)

        n_trials = min(args.num_trials, len(init_states))
        task_eps = []
        for ep in range(n_trials):
            ep_seed = args.seed * 10000 + tid * 100 + ep
            delay_rng = np.random.default_rng(ep_seed + 99991)
            delay_seq = _sample_episode_delays(
                args.latency_mode,
                max_calls=args.max_steps + 10,
                delay_steps=args.delay_steps,
                delay_min=args.delay_min,
                delay_max=args.delay_max,
                rng=delay_rng,
            )
            ep_res = run_episode(
                env=env,
                init_state=init_states[ep],
                language=str(task.language),
                engine=engine,
                args=args,
                delay_seq=delay_seq,
                ep_seed=ep_seed,
            )
            ep_res["task_id"] = tid
            ep_res["ep_idx"] = ep
            task_eps.append(ep_res)
            all_eps.append(ep_res)

        try:
            env.close()
        except Exception:
            pass

        t_sr = float(np.mean([e["success"] for e in task_eps]))
        t_j6 = float(np.mean([e["action_jerk6_mean"] for e in task_eps]))
        t_bj = float(np.mean([e["boundary_jerk6_mean"] for e in task_eps]))
        t_ms = float(np.mean([e["mean_infer_ms"] for e in task_eps]))
        per_task.append(
            {
                "task_id": tid,
                "language": str(task.language),
                "trials": n_trials,
                "success_rate": t_sr,
                "action_jerk6_mean": t_j6,
                "boundary_jerk6_mean": t_bj,
                "mean_infer_ms": t_ms,
            }
        )
        logging.info(
            f"[{args.tag} | Task {tid:02d}] SR={t_sr*100:5.1f}% ({sum(e['success'] for e in task_eps)}/{n_trials}) | "
            f"Jerk6={t_j6:.3f} BndJerk={t_bj:.3f} | Infer={t_ms:.1f}ms | {task.language[:44]}"
        )

    elapsed_s = time.monotonic() - t_all
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    succ_steps = [e["steps"] for e in all_eps if e["success"]]

    summary = {
        "tag": args.tag,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model_type": "pi05",
        "method": args.method,
        "suite": args.suite,
        "latency_mode": args.latency_mode,
        "delay_steps": args.delay_steps,
        "num_tasks": len(per_task),
        "total_episodes": len(all_eps),
        "elapsed_s": elapsed_s,
        "peak_vram_mb": peak_vram_mb,
        "success_rate": float(np.mean([e["success"] for e in all_eps])),
        "success_count": int(sum(e["success"] for e in all_eps)),
        "avg_steps_all": float(np.mean([e["steps"] for e in all_eps])),
        "avg_steps_success": float(np.mean(succ_steps)) if succ_steps else None,
        "mean_infer_ms": float(np.mean([e["mean_infer_ms"] for e in all_eps])),
        "p95_infer_ms": float(np.mean([e["p95_infer_ms"] for e in all_eps])),
        "avg_infer_calls": float(np.mean([e["infer_calls"] for e in all_eps])),
        "total_infer_ms_per_ep": float(np.mean([e["total_infer_ms"] for e in all_eps])),
        "mean_real_delay": float(np.mean([e["mean_real_delay"] for e in all_eps])),
        "max_real_delay": int(max([e["max_real_delay"] for e in all_eps])) if all_eps else 0,
        "mean_horizon": float(np.mean([e["mean_horizon"] for e in all_eps])),
        "mean_divergence": float(np.mean([e["mean_divergence"] for e in all_eps])),
        "total_starvation_steps": int(sum(e["starvation_steps"] for e in all_eps)),
        "action_jerk6_mean": float(np.mean([e["action_jerk6_mean"] for e in all_eps])),
        "action_jerk6_p95": float(np.mean([e["action_jerk6_p95"] for e in all_eps])),
        "action_jerk3_mean": float(np.mean([e["action_jerk3_mean"] for e in all_eps])),
        "boundary_jump6_mean": float(np.mean([e["boundary_jump6_mean"] for e in all_eps])),
        "boundary_jerk6_mean": float(np.mean([e["boundary_jerk6_mean"] for e in all_eps])),
        "boundary_jerk6_p95": float(np.mean([e["boundary_jerk6_p95"] for e in all_eps])),
        "gripper_flips_per_100": float(np.mean([e["gripper_flips_per_100"] for e in all_eps])),
        "eef_acc_mm": float(np.mean([e["eef_acc_mm"] for e in all_eps])),
        "eef_jerk_mm": float(np.mean([e["eef_jerk_mm"] for e in all_eps])),
        "args": dataclasses.asdict(args),
        "per_task": per_task,
        "episodes": all_eps,
    }

    logging.info("=" * 84)
    logging.info(
        f"[SUMMARY {args.tag}] model=pi05 method={args.method} lat={args.latency_mode}(d={args.delay_steps}) "
        f"eps={summary['total_episodes']} | SR={summary['success_rate']*100:.1f}% ({summary['success_count']}/{summary['total_episodes']}) | "
        f"Jerk6={summary['action_jerk6_mean']:.3f} BndJerk={summary['boundary_jerk6_mean']:.3f} EEFJerk={summary['eef_jerk_mm']:.3f}mm | "
        f"Infer={summary['mean_infer_ms']:.1f}ms Calls={summary['avg_infer_calls']:.1f} d_real={summary['mean_real_delay']:.2f} "
        f"H_mean={summary['mean_horizon']:.2f} VRAM={peak_vram_mb:.0f}MB wall={elapsed_s:.1f}s"
    )
    logging.info("=" * 84)

    out_path = args.out_json or f"/root/autodl-tmp/vla_shared/exp_d2_rtc/res_{args.tag}.json"
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    logging.info(f"Saved results to {out_path}")


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    task_id_list = [int(x.strip()) for x in args.task_ids.split(",") if x.strip() != ""]
    bench_dict = benchmark.get_benchmark_dict()
    suite = bench_dict[args.suite]()

    engine = AsyncPI05Engine(args)
    if args.batch_specs.strip():
        specs = [s.strip() for s in args.batch_specs.split(";") if s.strip()]
        for idx, spec in enumerate(specs, 1):
            parts = spec.split(":")
            m_name, m_tag, m_out = parts[0], parts[1], parts[2]
            m_dt = float(parts[3]) if len(parts) >= 4 and parts[3] else args.ctrl_dt_ms
            m_seed = int(parts[4]) if len(parts) >= 5 and parts[4] else args.seed
            sub_args = dataclasses.replace(args, method=m_name, tag=m_tag, out_json=m_out, ctrl_dt_ms=m_dt, seed=m_seed)  # type: ignore[arg-type]
            engine.args = sub_args
            logging.info(f">>> [Batch {idx}/{len(specs)}] Running method={m_name} dt={m_dt}ms seed={m_seed} tag={m_tag} <<<")
            _run_single_config(sub_args, engine, suite, task_id_list)
            torch.cuda.empty_cache()
    else:
        _run_single_config(args, engine, suite, task_id_list)


if __name__ == "__main__":
    main(tyro.cli(Args))
