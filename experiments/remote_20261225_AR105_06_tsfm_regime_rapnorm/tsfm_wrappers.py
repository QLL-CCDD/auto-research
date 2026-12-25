"""Strict-FP32 zero-shot frozen TSFM wrappers with native & bypass-scaler hooks (AR105-06).

Supports:
  - amazon/chronos-bolt-small (InstanceNorm hook)
  - amazon/chronos-t5-small (MeanScaleUniformBins hook + exact [-15, 15] clip rate)
  - google/timesfm-2.5-200m-pytorch (ForecastConfig normalize_inputs toggle)

All models run strictly frozen in torch.float32 with allow_tf32=False (G12).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import os

import numpy as np
import torch
import torch.nn as nn

QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def enforce_strict_fp32() -> Dict[str, object]:
    """Enforce strict FP32 (allow_tf32=False) per G12."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    return {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }


@dataclass
class ForecastBatchOutput:
    point: np.ndarray        # (B, H) float64
    quantiles: np.ndarray    # (B, 9, H) float64 for QUANTILE_LEVELS
    clip15_rate: np.ndarray  # (B,) float64 fraction of tokens with |z| >= 15.0


class _IdentityInstanceNorm(nn.Module):
    def forward(
        self,
        x: torch.Tensor,
        loc_scale: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        loc = torch.zeros((*x.shape[:-1], 1), dtype=x.dtype, device=x.device)
        scale = torch.ones((*x.shape[:-1], 1), dtype=x.dtype, device=x.device)
        return x, (loc, scale)

    def inverse(
        self, x: torch.Tensor, loc_scale: Tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        return x


class ChronosBoltWrapper:
    name = "chronos_bolt_small"

    def __init__(self, repo_id: str = "amazon/chronos-bolt-small", device: str = "cuda"):
        from chronos import ChronosBoltPipeline

        self.repo_id = repo_id
        self.device = device
        self.pipe = ChronosBoltPipeline.from_pretrained(
            repo_id,
            device_map=device,
            torch_dtype=torch.float32,
        )
        self.pipe.model.eval()
        self.pipe.model.float()
        assert all(p.dtype == torch.float32 for p in self.pipe.model.parameters()), "Non-FP32 param in Chronos-Bolt"

    @contextmanager
    def _maybe_bypass_scaler(self, bypass: bool):
        if not bypass:
            yield
            return
        orig = self.pipe.model.instance_norm
        self.pipe.model.instance_norm = _IdentityInstanceNorm()
        try:
            yield
        finally:
            self.pipe.model.instance_norm = orig

    @torch.no_grad()
    def forecast_batch(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        bypass_scaler: bool = False,
        batch_size: int = 64,
    ) -> ForecastBatchOutput:
        # Group by exact context length so zero padding is ever injected
        n = len(contexts)
        point_out = np.zeros((n, horizon), dtype=np.float64)
        quant_out = np.zeros((n, len(QUANTILE_LEVELS), horizon), dtype=np.float64)
        clip_out = np.zeros((n,), dtype=np.float64)

        by_len: Dict[int, List[int]] = {}
        for i, c in enumerate(contexts):
            by_len.setdefault(len(c), []).append(i)

        with self._maybe_bypass_scaler(bypass_scaler):
            for _, idxs in by_len.items():
                for start in range(0, len(idxs), batch_size):
                    sub = idxs[start : start + batch_size]
                    arr = np.stack([np.asarray(contexts[i], dtype=np.float32) for i in sub], axis=0)
                    ctx_t = torch.from_numpy(arr)
                    # Record effective |z| >= 15 rate entering patcher
                    if bypass_scaler:
                        z_eff = arr
                    else:
                        mu = np.mean(arr, axis=-1, keepdims=True)
                        sd = np.maximum(np.std(arr, axis=-1, keepdims=True), 1e-5)
                        z_eff = (arr - mu) / sd
                    clips = np.mean(np.abs(z_eff) >= 15.0, axis=-1)

                    # predict returns (B, 9, H) for training quantiles [0.1..0.9]
                    preds = self.pipe.predict(
                        ctx_t,
                        prediction_length=horizon,
                        limit_prediction_length=False,
                    )
                    preds_np = preds.detach().cpu().numpy().astype(np.float64)
                    # preds_np shape: (B, 9, H), index 4 is 0.5 median
                    for j, orig_i in enumerate(sub):
                        quant_out[orig_i] = preds_np[j]
                        point_out[orig_i] = preds_np[j, 4]
                        clip_out[orig_i] = float(clips[j])

        return ForecastBatchOutput(point=point_out, quantiles=quant_out, clip15_rate=clip_out)


class ChronosT5Wrapper:
    name = "chronos_t5_small"

    def __init__(
        self,
        repo_id: str = "amazon/chronos-t5-small",
        device: str = "cuda",
        num_samples: int = 20,
        seed: int = 0,
    ):
        from chronos import ChronosPipeline

        self.repo_id = repo_id
        self.device = device
        self.num_samples = num_samples
        self.seed = seed
        self.pipe = ChronosPipeline.from_pretrained(
            repo_id,
            device_map=device,
            torch_dtype=torch.float32,
        )
        self.pipe.model.model.eval()
        self.pipe.model.model.float()
        assert all(p.dtype == torch.float32 for p in self.pipe.model.model.parameters()), "Non-FP32 param in Chronos-T5"

    @contextmanager
    def _maybe_bypass_scaler(self, bypass: bool):
        if not bypass:
            yield
            return
        tok = self.pipe.tokenizer
        orig_fn = tok._input_transform

        def _unit_scale_input_transform(context: torch.Tensor, scale: Optional[torch.Tensor] = None):
            unit = torch.ones((context.shape[0],), dtype=torch.float32, device=context.device)
            return orig_fn(context=context, scale=unit)

        tok._input_transform = _unit_scale_input_transform
        try:
            yield
        finally:
            tok._input_transform = orig_fn

    @torch.no_grad()
    def forecast_batch(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        bypass_scaler: bool = False,
        batch_size: int = 32,
    ) -> ForecastBatchOutput:
        n = len(contexts)
        point_out = np.zeros((n, horizon), dtype=np.float64)
        quant_out = np.zeros((n, len(QUANTILE_LEVELS), horizon), dtype=np.float64)
        clip_out = np.zeros((n,), dtype=np.float64)

        by_len: Dict[int, List[int]] = {}
        for i, c in enumerate(contexts):
            by_len.setdefault(len(c), []).append(i)

        with self._maybe_bypass_scaler(bypass_scaler):
            for _, idxs in by_len.items():
                for start in range(0, len(idxs), batch_size):
                    sub = idxs[start : start + batch_size]
                    arr = np.stack([np.asarray(contexts[i], dtype=np.float32) for i in sub], axis=0)
                    ctx_t = torch.from_numpy(arr)

                    # Exact Chronos-T5 [-15, 15] tokenizer saturation rate
                    ctx_trunc = arr[:, -self.pipe.tokenizer.config.context_length :]
                    if bypass_scaler:
                        scaled = ctx_trunc
                    else:
                        sc = np.mean(np.abs(ctx_trunc), axis=-1, keepdims=True)
                        sc = np.where(sc > 0, sc, 1.0)
                        scaled = ctx_trunc / sc
                    clips = np.mean(np.abs(scaled) >= 15.0, axis=-1)

                    torch.manual_seed(self.seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(self.seed)

                    # samples shape: (B, num_samples, H)
                    samples = self.pipe.predict(
                        ctx_t,
                        prediction_length=horizon,
                        num_samples=self.num_samples,
                        limit_prediction_length=False,
                    )
                    samples_np = samples.detach().cpu().numpy().astype(np.float64)
                    qs = np.quantile(samples_np, QUANTILE_LEVELS, axis=1)  # (9, B, H)
                    qs = np.transpose(qs, (1, 0, 2))  # (B, 9, H)
                    for j, orig_i in enumerate(sub):
                        quant_out[orig_i] = qs[j]
                        point_out[orig_i] = qs[j, 4]  # median
                        clip_out[orig_i] = float(clips[j])

        return ForecastBatchOutput(point=point_out, quantiles=quant_out, clip15_rate=clip_out)


class TimesFM25Wrapper:
    """TimesFM-2.5-200M wrapper supporting BOTH official default (normalize_inputs=False,
    infer_is_positive=True; per-patch causal running RevIN) AND explicit global RevIN
    (normalize_inputs=True, infer_is_positive=False) per Audit #40 P0-1.
    """

    def __init__(
        self,
        repo_id: str = "google/timesfm-2.5-200m-pytorch",
        device: str = "cuda",
        max_context: int = 1024,
        max_horizon: int = 256,
        default_normalize_inputs: bool = False,
        default_infer_is_positive: bool = True,
        variant_name: Optional[str] = None,
    ):
        import timesfm

        self.repo_id = repo_id
        self.device = device
        self.max_context = max_context
        self.max_horizon = max_horizon
        self.default_normalize_inputs = default_normalize_inputs
        self.default_infer_is_positive = default_infer_is_positive
        self.name = variant_name or (
            "timesfm_2p5_global_revin" if default_normalize_inputs else "timesfm_2p5_default"
        )
        self.timesfm = timesfm
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            repo_id,
            torch_compile=False,
        )
        self.model.model.to(device)
        self.model.model.eval()
        self.model.model.float()
        assert all(p.dtype == torch.float32 for p in self.model.model.parameters()), "Non-FP32 param in TimesFM-2.5"
        self._current_cfg_key: Optional[Tuple[bool, bool]] = None
        self._compile(normalize_inputs=default_normalize_inputs, infer_is_positive=default_infer_is_positive)

    def _compile(self, normalize_inputs: bool, infer_is_positive: bool):
        key = (bool(normalize_inputs), bool(infer_is_positive))
        if self._current_cfg_key == key:
            return
        cfg = self.timesfm.ForecastConfig(
            max_context=self.max_context,
            max_horizon=self.max_horizon,
            normalize_inputs=normalize_inputs,
            use_continuous_quantile_head=True,
            force_flip_invariance=False,
            infer_is_positive=infer_is_positive,
            fix_quantile_crossing=True,
        )
        self.model.compile(cfg)
        self._current_cfg_key = key

    @torch.no_grad()
    def forecast_batch(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        bypass_scaler: bool = False,
        batch_size: int = 64,
    ) -> ForecastBatchOutput:
        norm_flag = False if bypass_scaler else self.default_normalize_inputs
        pos_flag = False if bypass_scaler else self.default_infer_is_positive
        self._compile(normalize_inputs=norm_flag, infer_is_positive=pos_flag)
        n = len(contexts)
        point_out = np.zeros((n, horizon), dtype=np.float64)
        quant_out = np.zeros((n, len(QUANTILE_LEVELS), horizon), dtype=np.float64)
        clip_out = np.zeros((n,), dtype=np.float64)

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_inputs = [np.asarray(contexts[i], dtype=np.float32) for i in range(start, end)]
            for j, arr in enumerate(batch_inputs):
                if bypass_scaler:
                    z_eff = arr
                else:
                    mu = float(np.mean(arr))
                    sd = max(float(np.std(arr)), 1e-5)
                    z_eff = (arr - mu) / sd
                clip_out[start + j] = float(np.mean(np.abs(z_eff) >= 15.0))

            pt, qt = self.model.forecast(horizon=horizon, inputs=batch_inputs)
            pt = np.asarray(pt, dtype=np.float64)
            qt = np.asarray(qt, dtype=np.float64)
            if qt.ndim == 3 and qt.shape[-1] == 10:
                q_deciles = np.transpose(qt[:, :horizon, 1:10], (0, 2, 1))  # (B, 9, H)
            elif qt.ndim == 3 and qt.shape[-1] == 9:
                q_deciles = np.transpose(qt[:, :horizon, :], (0, 2, 1))
            else:
                q_deciles = np.repeat(pt[:, None, :horizon], 9, axis=1)

            point_out[start:end] = pt[:, :horizon]
            quant_out[start:end] = q_deciles

        return ForecastBatchOutput(point=point_out, quantiles=quant_out, clip15_rate=clip_out)
