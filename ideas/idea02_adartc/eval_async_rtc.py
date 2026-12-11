"""Controllable Asynchronous-Latency LIBERO Evaluator for Ada-RTC / Flow-Stitch (Idea #2).

Strictly aligned with LeRobot 0.6.1 SmolVLA LIBERO conventions:
  - 256x256 agentview + wrist images, 180-deg flip ([::-1, ::-1])
  - state = [eef_pos(3), axisangle(eef_quat)(3), gripper_qpos(2)]
  - Default model dtype (no unauthorized bf16 casting)
  - Exact causal asynchronous inference-execution timeline (no future leakage)

Methods supported (--method):
  - vanilla          : Naive async chunking (independent noise, hard switch at arrival)
  - te               : Temporal Ensemble (ACT-style exponential weighting over arrived chunks)
  - pi_rtc           : Exact NeurIPS 2025 Physical Intelligence RTC (fixed grad order, true VJP)
  - lerobot_rtc_raw  : Unmodified LeRobot 0.6.1 RTCProcessor (for open-source bug audit)
  - flow_stitch      : Backprop-free closed-form velocity-field stitching + time-shifted latent noise coupling
  - ada_rtc          : Full Ada-RTC (Flow-Stitch + latent noise coupling + online stochastic latency
                       quantile soft-prefix + velocity-divergence adaptive execution horizon + arrival feathering)

Latency regimes (--latency-mode):
  - fixed            : Constant delay d = --delay-steps (e.g. 0, 2, 4, 6)
  - uniform          : d_k ~ Uniform{delay_min .. delay_max}
  - burst            : Heavy-tail bursty latency (70% in {2,3,4}, 30% spikes in {6,7,8})
  - wallclock        : Real wall-clock coupled delay d_k = max(1, ceil(infer_ms / ctrl_dt_ms))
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
from lerobot.policies.rtc.configuration_rtc import RTCConfig  # noqa: E402
from lerobot.policies.rtc.modeling_rtc import RTCProcessor  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks  # noqa: E402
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
    "lerobot_rtc_raw",
    "flow_stitch",
    "ada_rtc",
    "ada_rtc_v2",
    "sparse_vjp",
    "ada_blend",
    "sparse_vjp_blend",
]

LatencyMode = Literal["fixed", "uniform", "burst", "wallclock"]


@dataclasses.dataclass
class Args:
    model_path: str = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
    suite: str = "libero_spatial"
    task_ids: str = "0,1,2,3,4,5,6,7,8,9"
    num_trials: int = 10
    seed: int = 7
    max_steps: int = 280
    num_steps_wait: int = 10

    # Method & scheduling
    method: MethodType = "vanilla"
    exec_horizon: int = 10  # nominal s (steps between async requests)
    s_min: int = 6          # Ada-RTC min adaptive horizon
    s_max: int = 14         # Ada-RTC max adaptive horizon
    div_tau: float = 0.65   # Ada-RTC velocity divergence temperature

    # Latency simulation
    latency_mode: LatencyMode = "fixed"
    delay_steps: int = 4          # used for fixed mode, and as prior d_hat for non-adaptive methods
    delay_min: int = 1            # for uniform mode
    delay_max: int = 6            # for uniform mode
    ctrl_dt_ms: float = 50.0      # 20 Hz control period (50 ms/step) for wallclock mode
    assumed_delay: int = -1       # if >= 0, override fixed assumed d_hat passed to pi_rtc / flow_stitch
    pi_rtc_online_delay: bool = False  # SAC P0-1 fair baseline: enable causal OnlineDelayTracker + legal H>=d_hat+1 for pi_rtc

    # PI-RTC & Sparse-VJP parameters
    rtc_schedule: Literal["exp", "linear"] = "exp"
    rtc_max_guidance: float = 5.0
    vjp_steps: int = 2         # for sparse_vjp: run true VJP ONLY on first k high-noise steps (t=1.0, 0.9, ...)
    late_zo_gain: float = 0.0  # optional gentle zero-order continuation on remaining no-grad steps

    # Temporal Ensemble & Ada-Blend parameters
    te_k: float = 0.08         # exponential decay weight exp(-te_k * age_steps)
    blend_max_chunks: int = 3  # max recent chunks in ada_blend (prevents stale-chunk drag)
    blend_div_boost: float = 1.5  # divergence multiplier on decay rate (drops stale chunks fast under conflict)
    blend_ramp_steps: int = 3  # smooth cosine entry ramp for newly arrived chunk (eliminates boundary jump)

    # Flow-Stitch & Ada-RTC parameters
    rho_base: float = 0.85       # time-shifted latent noise coupling strength (0 = disabled)
    rho_decay: float = 0.5       # decay across chunk length
    stitch_alpha: float = 1.0    # closed-form velocity stitching gain in [0, 1]
    stitch_gain: float = 3.0     # v2 non-singular residual velocity feedback gain (0 = disable stitching)
    stitch_t_release: float = 0.35  # v2 flow time below which soft-zone guidance releases to free vision
    stitch_trans: int = 6        # transition band width beyond d_hi
    stitch_gripper: bool = True  # whether to also stitch dim 6 in hard prefix
    feather_steps: int = 2       # post-arrival boundary feathering steps (continuous dims 0..5)
    consensus_blend: float = 0.0 # optional 2-chunk mode-locked divergence-gated consensus weight in [0, 0.5]
    conflict_tau: float = 0.8    # divergence threshold above which transition band softens
    conflict_temp: float = 0.8   # softness temperature
    adaptive_horizon: bool = True  # whether ada_rtc_v2 adapts execution horizon using velocity divergence

    # Output
    tag: str = "exp"
    out_json: str = ""
    device: str = "cuda"


def _sample_episode_delays(
    mode: LatencyMode,
    max_calls: int,
    delay_steps: int,
    delay_min: int,
    delay_max: int,
    rng: np.random.Generator,
) -> list[int]:
    """Pre-sample paired CRN delay sequence for an episode (except wallclock mode)."""
    if mode == "fixed":
        return [int(delay_steps)] * max_calls
    if mode == "uniform":
        return [int(x) for x in rng.integers(delay_min, delay_max + 1, size=max_calls)]
    if mode == "burst":
        # 70% nominal {2,3,4}, 30% heavy-tail spikes {6,7,8} (mean ~ 4.2 steps)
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
        """Return (d_lo, d_hi, d_mean) causally estimated from past delays."""
        if not self.history:
            return self.prior, self.prior, float(self.prior)
        arr = np.array(list(self.history), dtype=np.float32)
        d_mean = float(np.mean(arr))
        d_lo = int(math.floor(float(np.quantile(arr, 0.25))))
        d_hi = int(math.ceil(float(np.quantile(arr, 0.90))))
        if d_hi < d_lo:
            d_hi = d_lo
        return d_lo, d_hi, d_mean


class AsyncVLAEngine:
    """Unified SmolVLA inference engine supporting all baselines and Ada-RTC."""

    def __init__(self, args: Args):
        self.args = args
        self.device = torch.device(args.device)
        t0 = time.monotonic()
        self.policy = SmolVLAPolicy.from_pretrained(args.model_path).to(self.device).eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            args.model_path,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self.model = self.policy.model
        self.chunk_size = int(self.policy.config.chunk_size)       # 50
        self.action_dim = int(self.policy.config.action_feature.shape[0])  # 7
        self.max_action_dim = int(self.policy.config.max_action_dim)       # 32
        self.num_steps = int(self.policy.config.num_steps)                 # 10

        sched = RTCAttentionSchedule.EXP if args.rtc_schedule == "exp" else RTCAttentionSchedule.LINEAR
        self.rtc_cfg = RTCConfig(
            enabled=True,
            prefix_attention_schedule=sched,
            max_guidance_weight=args.rtc_max_guidance,
            execution_horizon=args.exec_horizon,
        )
        self.rtc_proc = RTCProcessor(self.rtc_cfg)

        # Action-dimension mask (1 for valid action dims, 0 for padded dims)
        self.dim_mask_all = torch.zeros((1, 1, self.max_action_dim), device=self.device, dtype=torch.float32)
        self.dim_mask_all[:, :, : self.action_dim] = 1.0
        self.dim_mask_cont = torch.zeros((1, 1, self.max_action_dim), device=self.device, dtype=torch.float32)
        self.dim_mask_cont[:, :, : min(6, self.action_dim)] = 1.0

        # Precompute time-shifted latent coupling decay profile rho_i
        idx = torch.arange(self.chunk_size, device=self.device, dtype=torch.float32)
        self.rho_profile = (args.rho_base * torch.exp(-args.rho_decay * idx / float(self.chunk_size))).clamp(0.0, 0.995)

        self.rng = torch.Generator(device=self.device)
        logging.info(
            f"Loaded SmolVLA from {args.model_path} in {time.monotonic()-t0:.2f}s "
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

    def _sample_coupled_noise(self, prev_noise: torch.Tensor | None, delta_k: int) -> torch.Tensor:
        """Ornstein-Uhlenbeck time-shifted latent noise coupling (exact N(0, I) marginal)."""
        fresh = self._sample_fresh_noise()
        if prev_noise is None or self.args.rho_base <= 1e-6 or delta_k >= self.chunk_size:
            return fresh
        ov = self.chunk_size - delta_k
        shifted = prev_noise[:, delta_k : delta_k + ov, :]
        rho = self.rho_profile[:ov].view(1, ov, 1)
        sigma = torch.sqrt(torch.clamp(1.0 - rho * rho, min=0.0))
        coupled = fresh.clone()
        coupled[:, :ov, :] = rho * shifted + sigma * fresh[:, :ov, :]
        return coupled

    def _prepare_prefix(self, obs: dict[str, Any], language: str):
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
        state = np.concatenate(
            [
                obs["robot0_eef_pos"],
                _orig._quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            ]
        ).astype(np.float32)
        raw = {
            "observation.images.image": torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
            "observation.images.image2": torch.from_numpy(wrist).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(state),
            "task": language,
        }
        batch = self.preprocess(raw)
        images, img_masks = self.policy.prepare_images(batch)
        state_t = self.policy.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        with torch.no_grad():
            pe, ppm, pam = self.model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state_t)
            att2d = make_att_2d_masks(ppm, pam)
            pos = torch.cumsum(ppm, dim=1) - 1
            _, pkv = self.model.vlm_with_expert.forward(
                attention_mask=att2d,
                position_ids=pos,
                past_key_values=None,
                inputs_embeds=[pe, None],
                use_cache=self.model.config.use_cache,
            )
        return ppm, pkv

    def _pad_prev_chunk(self, prev_norm: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Pad (L, max_action_dim) residual chunk to (1, chunk_size, max_action_dim)."""
        L = min(int(prev_norm.shape[0]), self.chunk_size)
        padded = torch.zeros((1, self.chunk_size, self.max_action_dim), device=self.device, dtype=torch.float32)
        if L > 0:
            padded[0, :L, : prev_norm.shape[1]] = prev_norm[:L].to(self.device, dtype=torch.float32)
        return padded, L

    def _build_stochastic_prefix_weights(
        self, d_lo: int, d_hi: int, valid_len: int, trans_width: int, conflict_scale: float = 1.0
    ) -> torch.Tensor:
        """Build 3-zone smooth prefix weight curve w in [0, 1]^H.
        - [0, d_lo): hard stitched (1.0)
        - [d_lo, d_hi): latency uncertainty zone (cosine survival decay 1.0 -> 0.5)
        - [d_hi, d_hi + trans_width): soft transition (cosine 0.5*conflict_scale -> 0.0)
        """
        w = torch.zeros(self.chunk_size, device=self.device, dtype=torch.float32)
        d_lo = max(0, min(d_lo, valid_len))
        d_hi = max(d_lo, min(d_hi, valid_len))
        h_end = min(valid_len, d_hi + max(1, trans_width))

        if d_lo > 0:
            w[:d_lo] = 1.0

        if d_hi > d_lo:
            u = torch.linspace(0.0, 1.0, d_hi - d_lo + 1, device=self.device)[1:]  # (0, 1]
            # Smooth survival decay from 1.0 down to 0.55 across uncertain latency window
            w[d_lo:d_hi] = 0.55 + 0.45 * torch.cos(0.5 * math.pi * u)

        if h_end > d_hi:
            start_val = (0.55 if d_hi > d_lo else 1.0) * float(conflict_scale)
            u = torch.linspace(0.0, 1.0, h_end - d_hi + 1, device=self.device)[1:]
            w[d_hi:h_end] = start_val * 0.5 * (1.0 + torch.cos(math.pi * u))

        return w.view(1, self.chunk_size, 1)

    def infer_chunk(
        self,
        obs: dict[str, Any],
        language: str,
        prev_norm_rem: torch.Tensor | None,
        prev_noise: torch.Tensor | None,
        delta_k: int,
        d_lo: int,
        d_hi: int,
        d_fixed_hat: int,
        exec_h_hint: int,
    ) -> dict[str, Any]:
        """Generate a 50-step action chunk and return normalized/unnormalized chunks + telemetry."""
        method = self.args.method
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        ppm, pkv = self._prepare_prefix(obs, language)

        # Noise sampling
        if method in ("flow_stitch", "ada_rtc", "ada_rtc_v2") and prev_norm_rem is not None:
            noise = self._sample_coupled_noise(prev_noise, delta_k)
        else:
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
                    v_t = self.model.denoise_step(ppm, pkv, x_t, tt)
                    x_t = x_t + dt * v_t

        elif method == "ada_blend":
            # Pure no-grad on-manifold generation + free step-0 velocity divergence for adaptive horizon & gating
            prev_pad, valid_len = self._pad_prev_chunk(prev_norm_rem)
            d_med = max(0, min(int(round(0.5 * (d_lo + d_hi))), valid_len))
            with torch.no_grad():
                for step in range(self.num_steps):
                    tv = 1.0 + step * dt
                    tt = torch.tensor(tv, dtype=torch.float32, device=self.device).expand(1)
                    v_t = self.model.denoise_step(ppm, pkv, x_t, tt)
                    if step == 0:
                        x0_free = x_t - tv * v_t
                        win_start = min(d_med, max(0, valid_len - 1))
                        win_end = min(valid_len, d_med + 6)
                        if win_end > win_start:
                            diff = x0_free[0, win_start:win_end, :6] - prev_pad[0, win_start:win_end, :6]
                            divergence = float(torch.sqrt(torch.mean(diff * diff)).item())
                        else:
                            divergence = 0.0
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
            # Asymptotic-Jacobian Sparse-VJP Ada-RTC:
            # Since d(x0_hat)/d(x_t) = I - t * J_v -> I as t -> 0, run true VJP ONLY on the first
            # `vjp_steps` high-noise steps (t=1.0, 0.9, ...), and pure no-grad on remaining steps!
            # Cuts VJP overhead by 80%-90% while preserving full 7-DoF manifold cross-timestep coupling.
            prev_pad, valid_len = self._pad_prev_chunk(prev_norm_rem)
            d_med = max(0, min(int(round(0.5 * (d_lo + d_hi))), valid_len))
            eff_h = min(max(d_med + 2, exec_h_hint), valid_len)
            w_rtc = self.rtc_proc.get_prefix_weights(d_med, eff_h, self.chunk_size).to(self.device).view(1, self.chunk_size, 1)
            w_mask = w_rtc * self.dim_mask_all  # guide all 7 dims cleanly (preserves low gripper chatter!)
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
                        v_t = self.model.denoise_step(ppm, pkv, x_in, tt)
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
                        v_t = self.model.denoise_step(ppm, pkv, x_t, tt)
                        if late_gain > 1e-6:
                            x0_hat = x_t - tv * v_t
                            v_guided = v_t + late_gain * w_mask * (x0_hat - prev_pad)
                        else:
                            v_guided = v_t
                        x_t = x_t + dt * v_guided

        elif method == "lerobot_rtc_raw":
            prev_pad, valid_len = self._pad_prev_chunk(prev_norm_rem)
            eff_h = min(max(d_fixed_hat + 1, exec_h_hint), valid_len)
            for step in range(self.num_steps):
                tv = 1.0 + step * dt
                tt = torch.tensor(tv, dtype=torch.float32, device=self.device).expand(1)
                v_t = self.rtc_proc.denoise_step(
                    x_t=x_t,
                    prev_chunk_left_over=prev_pad,
                    inference_delay=min(d_fixed_hat, eff_h),
                    time=tv,
                    original_denoise_step_partial=lambda inp, ct=tt: self.model.denoise_step(ppm, pkv, inp, ct),
                    execution_horizon=eff_h,
                )
                x_t = (x_t + dt * v_t).detach()

        elif method == "pi_rtc":
            # Exact NeurIPS 2025 Physical Intelligence RTC: requires_grad BEFORE denoise_step -> true VJP
            prev_pad, valid_len = self._pad_prev_chunk(prev_norm_rem)
            eff_h = min(max(d_fixed_hat + 1, exec_h_hint), valid_len)
            d_use = min(d_fixed_hat, eff_h)
            w_rtc = self.rtc_proc.get_prefix_weights(d_use, eff_h, self.chunk_size).to(self.device).view(1, self.chunk_size, 1)
            w_mask = w_rtc * self.dim_mask_all  # guide valid 7 action dims only
            max_gw = float(self.args.rtc_max_guidance)

            for step in range(self.num_steps):
                tv = 1.0 + step * dt
                tau = 1.0 - tv
                tt = torch.tensor(tv, dtype=torch.float32, device=self.device).expand(1)
                x_in = x_t.detach().requires_grad_(True)
                with torch.enable_grad():
                    v_t = self.model.denoise_step(ppm, pkv, x_in, tt)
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

        elif method in ("flow_stitch", "ada_rtc"):
            prev_pad, valid_len = self._pad_prev_chunk(prev_norm_rem)
            alpha = float(self.args.stitch_alpha)
            dim_m = self.dim_mask_all if self.args.stitch_gripper else self.dim_mask_cont

            with torch.no_grad():
                w_stitch = None
                for step in range(self.num_steps):
                    tv = 1.0 + step * dt
                    tt = torch.tensor(tv, dtype=torch.float32, device=self.device).expand(1)
                    v_free = self.model.denoise_step(ppm, pkv, x_t, tt)

                    # On step 0 (t=1.0), compute free prefix-flow velocity divergence
                    if step == 0:
                        x0_free = x_t - tv * v_free
                        win_start = min(d_lo if method == "ada_rtc" else d_fixed_hat, max(0, valid_len - 1))
                        win_end = min(valid_len, (d_hi if method == "ada_rtc" else d_fixed_hat) + 6)
                        if win_end > win_start:
                            diff = x0_free[0, win_start:win_end, :6] - prev_pad[0, win_start:win_end, :6]
                            divergence = float(torch.sqrt(torch.mean(diff * diff)).item())
                        else:
                            divergence = 0.0

                        if method == "ada_rtc":
                            # Divergence-modulated transition softness & adaptive execution horizon
                            excess = max(0.0, divergence - self.args.conflict_tau)
                            conflict_scale = math.exp(-excess / max(1e-3, self.args.conflict_temp))
                            w_stitch = self._build_stochastic_prefix_weights(
                                d_lo=d_lo,
                                d_hi=d_hi,
                                valid_len=valid_len,
                                trans_width=self.args.stitch_trans,
                                conflict_scale=conflict_scale,
                            )
                            s_raw = self.args.s_min + (self.args.s_max - self.args.s_min) * math.exp(
                                -divergence / max(1e-3, self.args.div_tau)
                            )
                            safe_lo = max(self.args.s_min, d_hi + 1)
                            adaptive_s = int(max(safe_lo, min(self.args.s_max, round(s_raw))))
                        else:
                            # flow_stitch ablation: fixed d_fixed_hat and fixed exec_horizon
                            w_stitch = self._build_stochastic_prefix_weights(
                                d_lo=d_fixed_hat,
                                d_hi=d_fixed_hat,
                                valid_len=valid_len,
                                trans_width=self.args.stitch_trans,
                                conflict_scale=1.0,
                            )
                            adaptive_s = self.args.exec_horizon

                    # Closed-form rectified flow velocity stitching (no backprop!)
                    v_tgt = (x_t - prev_pad) / tv
                    gate = (alpha * w_stitch) * dim_m
                    v_mix = (1.0 - gate) * v_free + gate * v_tgt
                    x_t = x_t + dt * v_mix

        elif method == "ada_rtc_v2":
            # Integral-Calibrated Zero-Order Velocity Stitching (No 1/t singular over-clamping!)
            # + Median-Anchored Steep EXP Soft Prefix + Early-Mid Flow Annealing + Gripper Decoupling
            prev_pad, valid_len = self._pad_prev_chunk(prev_norm_rem)
            d_med = max(0, min(int(round(0.5 * (d_lo + d_hi))), valid_len))
            d_hard = max(0, min(d_lo, valid_len))
            h_end = min(valid_len, max(d_med + 1, min(d_hi + self.args.stitch_trans, self.args.exec_horizon)))

            # Build sharp EXP prefix weights anchored at d_med (not p90!) to avoid stale-action inertia
            w_exp = self.rtc_proc.get_prefix_weights(d_med, h_end, self.chunk_size).to(self.device).view(1, self.chunk_size, 1)
            # Hard-only mask for gripper (dim 6) so gripper reacts immediately to fresh vision after d_hard
            w_grip = torch.zeros((1, self.chunk_size, 1), device=self.device, dtype=torch.float32)
            if d_hard > 0:
                w_grip[:, :d_hard, :] = 1.0
            w_hard_zone = (w_exp >= 0.999).float()
            w_soft_zone = w_exp * (1.0 - w_hard_zone)

            gain = float(self.args.stitch_gain)
            t_rel = float(self.args.stitch_t_release)

            with torch.no_grad():
                conflict_scale = 1.0
                for step in range(self.num_steps):
                    tv = 1.0 + step * dt
                    tt = torch.tensor(tv, dtype=torch.float32, device=self.device).expand(1)
                    v_free = self.model.denoise_step(ppm, pkv, x_t, tt)
                    x0_free = x_t - tv * v_free

                    if step == 0:
                        win_start = min(d_med, max(0, valid_len - 1))
                        win_end = min(valid_len, d_med + 6)
                        if win_end > win_start:
                            diff = x0_free[0, win_start:win_end, :6] - prev_pad[0, win_start:win_end, :6]
                            divergence = float(torch.sqrt(torch.mean(diff * diff)).item())
                        else:
                            divergence = 0.0

                        excess = max(0.0, divergence - self.args.conflict_tau)
                        conflict_scale = math.exp(-excess / max(1e-3, self.args.conflict_temp))

                        if self.args.adaptive_horizon:
                            # Low divergence -> stretch horizon (fewer chunks & less jitter)
                            # High divergence -> tighten horizon (faster closed-loop reaction)
                            s_raw = self.args.s_min + (self.args.s_max - self.args.s_min) * math.exp(
                                -divergence / max(1e-3, self.args.div_tau)
                            )
                            safe_lo = max(self.args.s_min, d_med + 2)
                            adaptive_s = int(max(safe_lo, min(self.args.s_max, round(s_raw))))
                        else:
                            adaptive_s = self.args.exec_horizon

                    if gain > 1e-6:
                        # Early-mid annealing for soft zone: strong in t in [1.0, t_rel], smoothly releases to 0
                        if tv >= t_rel:
                            soft_anneal = min(1.0, (tv - t_rel) / max(1e-3, 1.0 - t_rel))
                        else:
                            soft_anneal = 0.0

                        # Non-singular zero-order velocity feedback: v_tilde = v_free + gain * w * (x0_free - prev)
                        # Hard zone stays active throughout to preserve exact prefix continuity;
                        # Soft zone anneals off in late steps so fresh visual detail refines the grasp!
                        w_cont = w_hard_zone + (conflict_scale * soft_anneal) * w_soft_zone
                        w_full = w_cont * self.dim_mask_cont
                        if self.args.stitch_gripper:
                            w_full = w_full + w_grip * (self.dim_mask_all - self.dim_mask_cont)

                        # Clamp per-step correction factor <= 1/tv for guaranteed Euler contraction stability
                        eff_gain = min(gain, 1.0 / max(tv, 1e-3))
                        v_mix = v_free + eff_gain * w_full * (x0_free - prev_pad)
                    else:
                        v_mix = v_free

                    x_t = x_t + dt * v_mix

        else:
            raise ValueError(f"Unknown method: {method}")

        chunk_norm_full = x_t.squeeze(0).detach()  # (50, 32)
        chunk_norm_7 = chunk_norm_full[:, : self.action_dim]
        chunk_exec = self.postprocess(chunk_norm_7).detach().cpu().numpy().astype(np.float32)  # (50, 7)

        torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "actions_exec": chunk_exec,          # (50, 7) numpy float32
            "actions_norm": chunk_norm_full,     # (50, 32) cuda float32
            "noise": noise.detach(),             # (1, 50, 32) cuda float32
            "infer_ms": infer_ms,
            "divergence": divergence,
            "adaptive_s": adaptive_s,
        }


def _compute_trajectory_metrics(
    actions: list[np.ndarray],
    eef_positions: list[np.ndarray],
    switch_steps: list[int],
) -> dict[str, float]:
    """Compute action jerk, boundary stitch discontinuity, gripper chattering, and physical EEF jerk."""
    A = np.asarray(actions, dtype=np.float64)        # (T, 7)
    P = np.asarray(eef_positions, dtype=np.float64)  # (T, 3)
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
        # Gripper sign flips per 100 steps
        grip = np.sign(A[:, 6])
        flips = int(np.sum(grip[1:] != grip[:-1]))
        res["gripper_flips_per_100"] = float(100.0 * flips / max(1, T - 1))
    else:
        res["action_jerk6_mean"] = 0.0
        res["action_jerk6_p95"] = 0.0
        res["action_jerk3_mean"] = 0.0
        res["action_vel6_mean"] = 0.0
        res["gripper_flips_per_100"] = 0.0

    # Boundary stitch jump & jerk specifically at chunk-switch instants
    bjumps = []
    bjerks = []
    for ts in switch_steps:
        if 1 <= ts < T:
            bjumps.append(float(np.linalg.norm(A[ts, :6] - A[ts - 1, :6])))
        if 2 <= ts < T:
            bjerks.append(float(np.linalg.norm(A[ts, :6] - 2.0 * A[ts - 1, :6] + A[ts - 2, :6])))
    res["boundary_jump6_mean"] = float(np.mean(bjumps)) if bjumps else 0.0
    res["boundary_jerk6_mean"] = float(np.mean(bjerks)) if bjerks else 0.0
    res["boundary_jerk6_p95"] = float(np.percentile(bjerks, 95)) if bjerks else 0.0

    # Physical EEF trajectory acceleration & jerk from MuJoCo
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
    engine: AsyncVLAEngine,
    args: Args,
    delay_seq: list[int],
    ep_seed: int,
) -> dict[str, Any]:
    """Run one causal asynchronous LIBERO episode with exact latency simulation."""
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

    engine.reset_seed(ep_seed)
    chunk_size = engine.chunk_size

    # Online delay tracker (only uses past observed delays!)
    prior_d = args.assumed_delay if args.assumed_delay >= 0 else args.delay_steps
    if args.latency_mode == "uniform" and args.assumed_delay < 0:
        prior_d = int(round(0.5 * (args.delay_min + args.delay_max)))
    elif args.latency_mode == "burst" and args.assumed_delay < 0:
        prior_d = 3
    tracker = OnlineDelayTracker(prior_delay=prior_d)

    # Active queue state
    cur_exec: np.ndarray | None = None    # (50, 7)
    cur_norm: torch.Tensor | None = None  # (50, 32)
    cur_noise: torch.Tensor | None = None # (1, 50, 32)
    cur_start_t = 0
    last_req_t = 0

    # Pending async inference (in-flight during [req_t, arr_t))
    pending: dict[str, Any] | None = None
    next_req_t = 0
    call_idx = 0

    # Temporal ensemble / Ada-Blend buffer: list of (req_t, arr_t, actions_exec, divergence)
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
        # 1) Check if an async request triggers at timestep t (when no request is currently in-flight)
        if pending is None and t >= next_req_t:
            if cur_norm is not None:
                rem_offset = t - cur_start_t
                if 0 <= rem_offset < chunk_size:
                    prev_norm_rem = cur_norm[rem_offset:]
                else:
                    prev_norm_rem = None
                delta_k = max(1, t - last_req_t)
            else:
                prev_norm_rem = None
                delta_k = 0

            # Causal delay estimate BEFORE inference finishes
            if args.method in ("ada_rtc", "ada_rtc_v2", "sparse_vjp", "ada_blend", "sparse_vjp_blend") or (args.method == "pi_rtc" and args.pi_rtc_online_delay):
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
                prev_noise=cur_noise,
                delta_k=delta_k,
                d_lo=d_lo,
                d_hi=d_hi,
                d_fixed_hat=d_fixed_hat,
                exec_h_hint=args.exec_horizon,
            )
            infer_ms_list.append(out["infer_ms"])
            divs_used.append(out["divergence"])

            # Determine realized delay d_actual for this call
            if t == 0:
                # Initial chunk at episode start (robot waits at rest for first plan)
                d_actual = 0
            elif args.latency_mode == "wallclock":
                d_actual = max(1, int(math.ceil(out["infer_ms"] / args.ctrl_dt_ms)))
            else:
                d_actual = delay_seq[min(call_idx, len(delay_seq) - 1)]

            if t > 0:
                real_delays.append(d_actual)
            call_idx += 1
            last_req_t = t

            pending = {
                "req_t": t,
                "arr_t": t + d_actual,
                "d_actual": d_actual,
                "out": out,
            }

        # 2) Check if in-flight chunk arrives at timestep t
        if pending is not None and t >= pending["arr_t"]:
            arr_out = pending["out"]
            req_t = pending["req_t"]
            d_act = pending["d_actual"]

            if req_t > 0:
                tracker.observe(d_act)
                switch_steps.append(t)

            new_exec = arr_out["actions_exec"].copy()
            # Post-arrival boundary feathering + optional divergence-gated 2-chunk mode-locked consensus
            if (
                req_t > 0
                and args.method in ("ada_rtc", "ada_rtc_v2", "flow_stitch", "sparse_vjp")
                and cur_exec is not None
            ):
                old_idx = t - cur_start_t
                new_idx = t - req_t  # == d_act
                # 1) Optional 2-chunk mode-locked consensus over overlap (continuous dims 0..5 only, never touches gripper)
                #    Gated by flow divergence: cancels Euler discretization noise when mode-consistent,
                #    drops to 0 immediately under high divergence (zero stale-chunk drag!)
                if args.method == "ada_rtc_v2" and args.consensus_blend > 1e-6:
                    div_val = float(arr_out.get("divergence", 0.0))
                    c_gate = math.exp(-max(0.0, div_val - 0.35) / max(1e-3, args.conflict_temp))
                    w_old_base = float(args.consensus_blend) * c_gate
                    max_ov = min(chunk_size - old_idx, chunk_size - new_idx, args.s_max + 4)
                    for j in range(max(0, max_ov)):
                        decay = math.exp(-0.12 * j)
                        w_old = w_old_base * decay
                        new_exec[new_idx + j, :6] = (
                            w_old * cur_exec[old_idx + j, :6] + (1.0 - w_old) * new_exec[new_idx + j, :6]
                        )

                # 2) Post-arrival short cosine boundary feathering (absorbs extreme tail spikes)
                if args.feather_steps > 0:
                    F = int(args.feather_steps)
                    for j in range(F):
                        if (old_idx + j < chunk_size) and (new_idx + j < chunk_size):
                            beta = 0.5 * (1.0 - math.cos(math.pi * (j + 1) / (F + 1)))
                            new_exec[new_idx + j, :6] = (
                                (1.0 - beta) * cur_exec[old_idx + j, :6] + beta * new_exec[new_idx + j, :6]
                            )

            cur_exec = new_exec
            cur_norm = arr_out["actions_norm"]
            cur_noise = arr_out["noise"]
            cur_start_t = req_t

            if args.method in ("te", "ada_blend", "sparse_vjp_blend"):
                te_chunks.append((req_t, t, arr_out["actions_exec"], float(arr_out.get("divergence", 0.0))))

            if args.method in ("ada_rtc", "ada_rtc_v2", "sparse_vjp", "ada_blend", "sparse_vjp_blend"):
                s_chosen = arr_out["adaptive_s"]
            elif args.method == "pi_rtc" and args.pi_rtc_online_delay:
                _, d_hi_now, _ = tracker.estimate_bounds()
                s_chosen = max(args.exec_horizon, int(d_hi_now) + 1)
            else:
                s_chosen = args.exec_horizon
            # Guarantee causal non-overlapping requests: next request >= max(req_t + s_chosen, arr_t)
            next_req_t = max(req_t + s_chosen, t)
            horizons_used.append(next_req_t - req_t)
            pending = None

        # 3) Select action to execute at timestep t
        if args.method == "te":
            # Temporal ensemble over ALL ARRIVED chunks covering timestep t
            preds = []
            ws = []
            for req_i, arr_i, act_i, _ in te_chunks:
                idx_i = t - req_i
                if 0 <= idx_i < chunk_size:
                    preds.append(act_i[idx_i])
                    age = t - req_i
                    ws.append(math.exp(-args.te_k * age))
            if preds:
                w_arr = np.asarray(ws, dtype=np.float64)
                w_arr /= np.sum(w_arr)
                action = np.sum(np.asarray(preds, dtype=np.float64) * w_arr[:, None], axis=0).astype(np.float32)
            else:
                starvation_steps += 1
                action = actions_hist[-1].copy() if actions_hist else np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
        elif args.method in ("ada_blend", "sparse_vjp_blend"):
            # Zero-backprop Divergence-Gated Short-Window Causal Blending + Smooth Cosine Entry Ramp
            # Only keeps most recent `blend_max_chunks` valid chunks (eliminates stale-chunk drag),
            # smoothly ramps in the newest chunk over `blend_ramp_steps` (eliminates boundary jerk spike),
            # and accelerates decay when flow divergence is high (instant reactivity on contact/grasping).
            valid = [(req_i, arr_i, act_i, div_i) for (req_i, arr_i, act_i, div_i) in te_chunks if 0 <= (t - req_i) < chunk_size]
            if valid:
                recent = valid[-max(1, int(args.blend_max_chunks)) :]
                newest_div = recent[-1][3]
                k_eff = float(args.te_k) * (1.0 + float(args.blend_div_boost) * newest_div)
                preds = []
                ws = []
                ramp_F = max(0, int(args.blend_ramp_steps))
                for idx_c, (req_i, arr_i, act_i, _) in enumerate(recent):
                    age = t - req_i
                    w_base = math.exp(-k_eff * age)
                    # Smooth cosine entry ramp ONLY on the newest arrived chunk when previous chunks exist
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
                # Keep gripper crisp from newest chunk once ramped past step 0 (or direct newest)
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


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    task_id_list = [int(x.strip()) for x in args.task_ids.split(",") if x.strip() != ""]
    bench_dict = benchmark.get_benchmark_dict()
    suite = bench_dict[args.suite]()

    engine = AsyncVLAEngine(args)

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
            # Paired Common Random Numbers: identical delay sequence & seed per (tid, ep) across all methods!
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
        f"[SUMMARY {args.tag}] method={args.method} lat={args.latency_mode}(d={args.delay_steps}) "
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


if __name__ == "__main__":
    main(tyro.cli(Args))
