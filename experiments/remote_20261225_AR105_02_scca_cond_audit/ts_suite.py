"""Suite 2: Real Multivariate Probabilistic Time-Series Forecasting (ETTh1 & Weather).

Strictly enforces G29:
  - Chronological Train (60%) / Val (10%) / Test-Audit (30%) split with buffer gap >= H.
  - All audit evaluation windows are strictly NON-OVERLAPPING (stride = H), with
    2-fold cross-fitting using contiguous chronological blocks separated by gap >= H,
    and block-multiplier CvM / block-permutation HSIC (ts_block_len = 4) to guard
    against residual multi-day autocorrelation.

Datasets:
  - ETTh1: C=7 channels x H=24 horizon => D = 168
  - Weather: C=21 channels x H=12 horizon => D = 252

Real PyTorch FP32 (allow_tf32=False) 14-model checkpoint pool per dataset:
  - DeepAR-Diag (GRU + diagonal Gaussian): full, early, T=0.75, T=1.35
  - DeepAR-LowRank (GRU + low-rank r=8 + diag joint Gaussian): full, early, T=1.25
  - PatchTST-Prob (channel-independent patched Transformer, factorized Gaussian & Student-t):
      Gauss full, Student-t full, Gauss early
  - DLinear-Prob (trend-seasonal linear decomposition, factorized Gaussian): full, T=1.30
  - Temporal-Transformer-LR (multivariate Transformer + low-rank r=10 joint Gaussian): full, early

Ground-truth model-selection reference: exact held-out Joint Multivariate NLL
(strictly proper joint scoring rule via exact Woodbury matrix determinant/inverse).
"""

from __future__ import annotations

import io
import math
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scca_core import enforce_strict_fp32


DATA_URLS = {
    "ETTh1": [
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
        "https://huggingface.co/datasets/pkr7098/time-series-forecasting-datasets/resolve/main/ETTh1.csv",
    ],
    "Weather": [
        "https://huggingface.co/datasets/pkr7098/time-series-forecasting-datasets/resolve/main/weather.csv",
        "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/solar-energy/solar_AL.txt.gz",
    ],
}


def load_ts_dataset(name: str, cache_dir: Path | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Download and parse official ETTh1 or Weather CSV (numeric columns only)."""
    if cache_dir is None:
        cache_dir = Path(__file__).resolve().parent / "data_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_csv = cache_dir / f"{name}.csv"
    source_used = "cache"

    if not local_csv.exists():
        last_err = None
        for url in DATA_URLS[name]:
            if not url.endswith(".csv"):
                continue
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    raw = resp.read()
                local_csv.write_bytes(raw)
                source_used = url
                break
            except Exception as e:
                last_err = e
        if not local_csv.exists():
            # Secondary HuggingFace mirror for weather.csv (standard Autoformer 21-channel CSV)
            alt_urls = [
                "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/weather/weather.csv",
                "https://huggingface.co/datasets/AutoGluon/chronos_datasets/resolve/main/weather.csv",
                "https://raw.githubusercontent.com/thuml/Autoformer/main/dataset/weather/weather.csv",
            ]
            for url in alt_urls:
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        raw = resp.read()
                    if len(raw) > 100_000:
                        local_csv.write_bytes(raw)
                        source_used = url
                        break
                except Exception as e:
                    last_err = e
        if not local_csv.exists():
            raise RuntimeError(f"Failed to download {name}.csv: {last_err}")

    text = local_csv.read_text(encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    header = lines[0].split(",")
    # Drop timestamp column (col 0)
    rows = []
    for ln in lines[1:]:
        parts = ln.split(",")
        vals = [float(p) for p in parts[1:]]
        rows.append(vals)
    arr = np.asarray(rows, dtype=np.float32)
    return arr, {
        "dataset": name,
        "source": source_used,
        "n_rows": int(arr.shape[0]),
        "n_channels": int(arr.shape[1]),
        "columns": header[1:],
    }


def _woodbury_nll(
    target: torch.Tensor,
    mu: torch.Tensor,
    diag_std: torch.Tensor,
    factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact joint multivariate Gaussian NLL (.sum over D) for Sigma = D^2 + V V^T.

    target, mu, diag_std: (B, D); factor: (B, D, R) or None.
    Uses exact Matrix Determinant Lemma + Woodbury identity so O(B D R^2) instead of O(B D^3).
    """
    diff = target - mu  # (B, D)
    d_dim = target.shape[-1]
    inv_d2 = 1.0 / (diag_std * diag_std + 1e-6)  # (B, D)

    if factor is None:
        quad = torch.sum(diff * diff * inv_d2, dim=-1)
        log_det = 2.0 * torch.sum(torch.log(diag_std + 1e-6), dim=-1)
        return 0.5 * (quad + log_det + d_dim * math.log(2.0 * math.pi))

    r = factor.shape[-1]
    # M = I_R + V^T D^{-2} V  (B, R, R)
    v_scaled = factor * inv_d2.unsqueeze(-1)  # (B, D, R)
    eye_r = torch.eye(r, device=target.device, dtype=torch.float32).unsqueeze(0)
    m_mat = eye_r + torch.matmul(factor.transpose(-2, -1), v_scaled)  # (B, R, R)
    chol_m = torch.linalg.cholesky(m_mat + 1e-5 * eye_r)

    log_det = 2.0 * torch.sum(torch.log(diag_std + 1e-6), dim=-1) + 2.0 * torch.sum(
        torch.log(torch.diagonal(chol_m, dim1=-2, dim2=-1)), dim=-1
    )

    # Quad = diff^T D^{-2} diff - (V^T D^{-2} diff)^T M^{-1} (V^T D^{-2} diff)
    d_inv_diff = diff * inv_d2  # (B, D)
    proj = torch.matmul(factor.transpose(-2, -1), d_inv_diff.unsqueeze(-1))  # (B, R, 1)
    sol = torch.linalg.solve_triangular(chol_m, proj, upper=False).squeeze(-1)  # (B, R)
    quad = torch.sum(diff * d_inv_diff, dim=-1) - torch.sum(sol * sol, dim=-1)
    return 0.5 * (quad + log_det + d_dim * math.log(2.0 * math.pi))


def _student_t_nll(target: torch.Tensor, mu: torch.Tensor, scale: torch.Tensor, df: torch.Tensor) -> torch.Tensor:
    """Exact factorized Student-t joint NLL (.sum over D)."""
    z = (target - mu) / (scale + 1e-6)
    lp = (
        torch.lgamma(0.5 * (df + 1.0))
        - torch.lgamma(0.5 * df)
        - 0.5 * torch.log(df * math.pi)
        - torch.log(scale + 1e-6)
        - 0.5 * (df + 1.0) * torch.log1p((z * z) / df)
    )
    return -torch.sum(lp, dim=-1)


# ================================================================== Real Neural Forecasters
class DeepARForecaster(nn.Module):
    """DeepAR-Diag (rank=0) or DeepAR-LowRank (rank>0) GRU probabilistic forecaster."""

    def __init__(self, c_dim: int, lookback: int, horizon: int, hidden: int = 128, rank: int = 0):
        super().__init__()
        self.c_dim = c_dim
        self.horizon = horizon
        self.d_out = c_dim * horizon
        self.rank = rank
        self.gru = nn.GRU(input_size=c_dim, hidden_size=hidden, num_layers=2, batch_first=True)
        self.mu_head = nn.Linear(hidden, self.d_out)
        self.std_head = nn.Linear(hidden, self.d_out)
        if rank > 0:
            self.fac_head = nn.Linear(hidden, self.d_out * rank)

    def _params(self, x_hist: torch.Tensor):
        # x_hist: (B, W, C)
        out, _ = self.gru(x_hist)
        h = out[:, -1, :]
        # Residual connection from last observed value per channel
        last_val = x_hist[:, -1, :].unsqueeze(-1).expand(-1, self.c_dim, self.horizon).reshape(-1, self.d_out)
        mu = last_val + self.mu_head(h)
        std = F.softplus(self.std_head(h)) + 0.03
        fac = self.fac_head(h).reshape(-1, self.d_out, self.rank) * 0.25 if self.rank > 0 else None
        return mu, std, fac

    def nll(self, x_hist: torch.Tensor, y_fut: torch.Tensor) -> torch.Tensor:
        mu, std, fac = self._params(x_hist)
        return _woodbury_nll(y_fut, mu, std, fac)

    @torch.no_grad()
    def sample(self, x_hist: torch.Tensor, n_samples: int, gen: torch.Generator, temp: float = 1.0) -> torch.Tensor:
        mu, std, fac = self._params(x_hist)
        b = x_hist.shape[0]
        eps = temp * torch.randn((b, n_samples, self.d_out), device=x_hist.device, dtype=torch.float32, generator=gen)
        y = mu[:, None, :] + std[:, None, :] * eps
        if fac is not None:
            z_r = temp * torch.randn((b, n_samples, self.rank), device=x_hist.device, dtype=torch.float32, generator=gen)
            y = y + torch.matmul(z_r, fac.transpose(-2, -1))
        return y


class PatchTSTProbForecaster(nn.Module):
    """Channel-independent Patched Transformer probabilistic forecaster (Gaussian or Student-t)."""

    def __init__(self, c_dim: int, lookback: int, horizon: int, patch_len: int = 6, d_model: int = 48, student_t: bool = False):
        super().__init__()
        self.c_dim = c_dim
        self.horizon = horizon
        self.patch_len = patch_len
        self.n_patches = lookback // patch_len
        self.student_t = student_t
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=96, dropout=0.05, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        out_mult = 3 if student_t else 2
        self.head = nn.Linear(self.n_patches * d_model, out_mult * horizon)

    def _params(self, x_hist: torch.Tensor):
        b, w, c = x_hist.shape
        # Channel-independent processing: (B*C, n_patches, patch_len)
        x_ch = x_hist[:, -self.n_patches * self.patch_len :, :].transpose(1, 2).reshape(b * c, self.n_patches, self.patch_len)
        tok = self.patch_proj(x_ch) + self.pos_emb
        enc = self.encoder(tok).reshape(b * c, -1)
        h = self.head(enc)
        last_v = x_hist[:, -1, :].reshape(b * c, 1)
        if self.student_t:
            mu, ls, ldf = h.chunk(3, dim=-1)
            mu = (last_v + mu).reshape(b, c * self.horizon)
            sc = (F.softplus(ls) + 0.03).reshape(b, c * self.horizon)
            df = (F.softplus(ldf) + 3.0).reshape(b, c * self.horizon)
            return mu, sc, df
        mu, ls = h.chunk(2, dim=-1)
        mu = (last_v + mu).reshape(b, c * self.horizon)
        sc = (F.softplus(ls) + 0.03).reshape(b, c * self.horizon)
        return mu, sc, None

    def nll(self, x_hist: torch.Tensor, y_fut: torch.Tensor) -> torch.Tensor:
        mu, sc, df = self._params(x_hist)
        if self.student_t:
            return _student_t_nll(y_fut, mu, sc, df)
        return _woodbury_nll(y_fut, mu, sc, None)

    @torch.no_grad()
    def sample(self, x_hist: torch.Tensor, n_samples: int, gen: torch.Generator, temp: float = 1.0) -> torch.Tensor:
        mu, sc, df = self._params(x_hist)
        b, d = mu.shape
        eps = torch.randn((b, n_samples, d), device=x_hist.device, dtype=torch.float32, generator=gen)
        if self.student_t:
            # Sample Student-t via Gamma/Chi2 (approx via standard gamma on CPU/GPU)
            df_exp = df[:, None, :].expand(b, n_samples, d)
            gam = torch.distributions.Gamma(0.5 * df_exp, 0.5 * df_exp).sample()
            t_noise = eps / torch.sqrt(torch.clamp(gam, min=1e-4))
            return mu[:, None, :] + (temp * sc[:, None, :]) * t_noise
        return mu[:, None, :] + (temp * sc[:, None, :]) * eps


class DLinearProbForecaster(nn.Module):
    """Decomposition Linear probabilistic forecaster (factorized Gaussian)."""

    def __init__(self, c_dim: int, lookback: int, horizon: int, kernel_size: int = 9):
        super().__init__()
        self.c_dim = c_dim
        self.horizon = horizon
        self.pad = kernel_size // 2
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
        self.lin_trend = nn.Linear(lookback, horizon)
        self.lin_seas = nn.Linear(lookback, horizon)
        self.lin_logstd = nn.Linear(lookback, horizon)

    def _params(self, x_hist: torch.Tensor):
        # x_hist: (B, W, C) -> (B*C, W)
        b, w, c = x_hist.shape
        xc = x_hist.transpose(1, 2).reshape(b * c, 1, w)
        front = xc[:, :, :1].repeat(1, 1, self.pad)
        end = xc[:, :, -1:].repeat(1, 1, self.pad)
        trend = self.avg_pool(torch.cat([front, xc, end], dim=-1)).squeeze(1)
        seas = xc.squeeze(1) - trend
        mu = (self.lin_trend(trend) + self.lin_seas(seas)).reshape(b, c * self.horizon)
        sd = (F.softplus(self.lin_logstd(torch.abs(seas))) + 0.03).reshape(b, c * self.horizon)
        return mu, sd

    def nll(self, x_hist: torch.Tensor, y_fut: torch.Tensor) -> torch.Tensor:
        mu, sd = self._params(x_hist)
        return _woodbury_nll(y_fut, mu, sd, None)

    @torch.no_grad()
    def sample(self, x_hist: torch.Tensor, n_samples: int, gen: torch.Generator, temp: float = 1.0) -> torch.Tensor:
        mu, sd = self._params(x_hist)
        eps = temp * torch.randn((x_hist.shape[0], n_samples, mu.shape[1]), device=x_hist.device, dtype=torch.float32, generator=gen)
        return mu[:, None, :] + sd[:, None, :] * eps


class TemporalTransformerLR(nn.Module):
    """Multivariate Temporal Transformer with low-rank + diagonal joint covariance."""

    def __init__(self, c_dim: int, lookback: int, horizon: int, d_model: int = 96, rank: int = 10):
        super().__init__()
        self.c_dim = c_dim
        self.horizon = horizon
        self.d_out = c_dim * horizon
        self.rank = rank
        self.in_proj = nn.Linear(c_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, lookback, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=192, dropout=0.05, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.mu_head = nn.Linear(d_model, self.d_out)
        self.std_head = nn.Linear(d_model, self.d_out)
        self.fac_head = nn.Linear(d_model, self.d_out * rank)

    def _params(self, x_hist: torch.Tensor):
        tok = self.in_proj(x_hist) + self.pos_emb
        enc = self.encoder(tok)
        h = enc.mean(dim=1) + enc[:, -1, :]
        last_val = x_hist[:, -1, :].unsqueeze(-1).expand(-1, self.c_dim, self.horizon).reshape(-1, self.d_out)
        mu = last_val + self.mu_head(h)
        std = F.softplus(self.std_head(h)) + 0.03
        fac = self.fac_head(h).reshape(-1, self.d_out, self.rank) * 0.25
        return mu, std, fac

    def nll(self, x_hist: torch.Tensor, y_fut: torch.Tensor) -> torch.Tensor:
        mu, std, fac = self._params(x_hist)
        return _woodbury_nll(y_fut, mu, std, fac)

    @torch.no_grad()
    def sample(self, x_hist: torch.Tensor, n_samples: int, gen: torch.Generator, temp: float = 1.0) -> torch.Tensor:
        mu, std, fac = self._params(x_hist)
        b = x_hist.shape[0]
        eps = temp * torch.randn((b, n_samples, self.d_out), device=x_hist.device, dtype=torch.float32, generator=gen)
        z_r = temp * torch.randn((b, n_samples, self.rank), device=x_hist.device, dtype=torch.float32, generator=gen)
        return mu[:, None, :] + std[:, None, :] * eps + torch.matmul(z_r, fac.transpose(-2, -1))


def _make_windows(data: np.ndarray, lookback: int, horizon: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Create (X_hist: (L, W, C), Y_fut: (L, C*H)) with target ordered (C, H) flattened."""
    t_len, c_dim = data.shape
    xs, ys = [], []
    for start in range(0, t_len - lookback - horizon + 1, stride):
        xs.append(data[start : start + lookback])
        # Transpose future (H, C) -> (C, H) then flatten to C*H so ts_shape=(C, H) matches lag-1 diff!
        ys.append(data[start + lookback : start + lookback + horizon].T.reshape(c_dim * horizon))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def _train_forecaster(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 0,
) -> float:
    enforce_strict_fp32()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = x_tr.shape[0]
    gen = torch.Generator(device=x_tr.device)
    gen.manual_seed(seed)
    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen, device=x_tr.device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = model.nll(x_tr[idx], y_tr[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            last_loss = float(loss.item())
    model.eval()
    return last_loss


def build_ts_benchmark_pool(
    dataset_name: str,
    seed: int,
    device: torch.device,
    n_sim: int = 100,
) -> dict[str, Any]:
    """Load ETTh1 or Weather, build strict G29 non-overlapping audit windows, train 14 models."""
    enforce_strict_fp32()
    raw, meta = load_ts_dataset(dataset_name)
    t_total, c_dim = raw.shape
    if dataset_name == "ETTh1":
        lookback, horizon = 48, 24  # D = 7 * 24 = 168
        train_stride = 2
    elif dataset_name == "Weather":
        lookback, horizon = 36, 12  # D = 21 * 12 = 252
        train_stride = 4
    else:
        raise ValueError(dataset_name)

    # Strict chronological split: 60% train, 10% val, 30% test with gap >= horizon
    n_train = int(0.60 * t_total)
    n_val_end = int(0.70 * t_total)
    mu_tr = raw[:n_train].mean(axis=0, keepdims=True)
    sd_tr = np.where(raw[:n_train].std(axis=0, keepdims=True) < 1e-6, 1.0, raw[:n_train].std(axis=0, keepdims=True))
    normed = (raw - mu_tr) / sd_tr

    x_tr_np, y_tr_np = _make_windows(normed[:n_train], lookback, horizon, stride=train_stride)
    # Audit test windows: strictly NON-OVERLAPPING (stride = horizon) starting after buffer gap >= H!
    x_te_np, y_te_np = _make_windows(normed[n_val_end + horizon :], lookback, horizon, stride=horizon)
    # Cap Weather at 450 non-overlapping audit windows for uniform tractability (ETTh1 has ~215)
    if x_te_np.shape[0] > 450:
        x_te_np = x_te_np[:450]
        y_te_np = y_te_np[:450]

    # Conditioning context vector X_cond for X-conditional audit: summary of lookback window
    # (last value, window mean, window std per channel -> shape (L, 3*C))
    x_cond_np = np.hstack([
        x_te_np[:, -1, :],
        x_te_np.mean(axis=1),
        x_te_np.std(axis=1),
    ]).astype(np.float64)

    x_tr_t = torch.as_tensor(x_tr_np, device=device, dtype=torch.float32)
    y_tr_t = torch.as_tensor(y_tr_np, device=device, dtype=torch.float32)
    x_te_t = torch.as_tensor(x_te_np, device=device, dtype=torch.float32)
    y_te_t = torch.as_tensor(y_te_np, device=device, dtype=torch.float32)

    specs = [
        ("DeepAR-Diag_full", "deepar_diag", 24, 1.0),
        ("DeepAR-Diag_early", "deepar_diag", 5, 1.0),
        ("DeepAR-Diag_T075", "deepar_diag_reuse", 0, 0.75),
        ("DeepAR-Diag_T135", "deepar_diag_reuse", 0, 1.35),
        ("DeepAR-LR_full", "deepar_lr", 28, 1.0),
        ("DeepAR-LR_early", "deepar_lr", 6, 1.0),
        ("DeepAR-LR_T125", "deepar_lr_reuse", 0, 1.25),
        ("PatchTST-Gauss_full", "patch_g", 22, 1.0),
        ("PatchTST-StudentT_full", "patch_t", 22, 1.0),
        ("PatchTST-Gauss_early", "patch_g", 5, 1.0),
        ("DLinear-Prob_full", "dlinear", 24, 1.0),
        ("DLinear-Prob_T130", "dlinear_reuse", 0, 1.30),
        ("TempTrans-LR_full", "ttrans_lr", 28, 1.0),
        ("TempTrans-LR_early", "ttrans_lr", 6, 1.0),
    ]

    reuse: dict[str, nn.Module] = {}
    pool: dict[str, dict[str, Any]] = {}

    for idx_m, (m_name, kind, epochs, temp) in enumerate(specs):
        torch.manual_seed(4000 + 100 * seed + idx_m)
        if kind == "deepar_diag":
            mdl: nn.Module = DeepARForecaster(c_dim, lookback, horizon, hidden=128, rank=0).to(device)
            _train_forecaster(mdl, x_tr_t, y_tr_t, epochs=epochs, seed=4100 + 100 * seed + idx_m)
            if m_name == "DeepAR-Diag_full":
                reuse["deepar_diag_reuse"] = mdl
        elif kind == "deepar_diag_reuse":
            mdl = reuse["deepar_diag_reuse"]
        elif kind == "deepar_lr":
            mdl = DeepARForecaster(c_dim, lookback, horizon, hidden=128, rank=8).to(device)
            _train_forecaster(mdl, x_tr_t, y_tr_t, epochs=epochs, seed=4100 + 100 * seed + idx_m)
            if m_name == "DeepAR-LR_full":
                reuse["deepar_lr_reuse"] = mdl
        elif kind == "deepar_lr_reuse":
            mdl = reuse["deepar_lr_reuse"]
        elif kind == "patch_g":
            mdl = PatchTSTProbForecaster(c_dim, lookback, horizon, patch_len=6, d_model=48, student_t=False).to(device)
            _train_forecaster(mdl, x_tr_t, y_tr_t, epochs=epochs, seed=4100 + 100 * seed + idx_m)
        elif kind == "patch_t":
            mdl = PatchTSTProbForecaster(c_dim, lookback, horizon, patch_len=6, d_model=48, student_t=True).to(device)
            _train_forecaster(mdl, x_tr_t, y_tr_t, epochs=epochs, seed=4100 + 100 * seed + idx_m)
        elif kind == "dlinear":
            mdl = DLinearProbForecaster(c_dim, lookback, horizon).to(device)
            _train_forecaster(mdl, x_tr_t, y_tr_t, epochs=epochs, seed=4100 + 100 * seed + idx_m)
            reuse["dlinear_reuse"] = mdl
        elif kind == "dlinear_reuse":
            mdl = reuse["dlinear_reuse"]
        elif kind == "ttrans_lr":
            mdl = TemporalTransformerLR(c_dim, lookback, horizon, d_model=96, rank=10).to(device)
            _train_forecaster(mdl, x_tr_t, y_tr_t, epochs=epochs, seed=4100 + 100 * seed + idx_m)
        else:
            raise ValueError(kind)

        with torch.no_grad():
            # Exact held-out Joint NLL (scaled by temp if temperature-scaled!)
            if abs(temp - 1.0) < 1e-6:
                joint_nll = float(mdl.nll(x_te_t, y_te_t).mean().item())
            else:
                # Temperature scales covariance by temp^2 -> adjust std & fac by temp
                if hasattr(mdl, "rank") and getattr(mdl, "rank", 0) > 0:
                    mu_t, sd_t, fac_t = mdl._params(x_te_t)
                    joint_nll = float(_woodbury_nll(y_te_t, mu_t, sd_t * temp, fac_t * temp).mean().item())
                else:
                    p_out = mdl._params(x_te_t)
                    mu_t, sd_t = p_out[0], p_out[1]
                    joint_nll = float(_woodbury_nll(y_te_t, mu_t, sd_t * temp, None).mean().item())

            s_gen = torch.Generator(device=device)
            s_gen.manual_seed(8000 + 100 * seed + idx_m)
            y_s = mdl.sample(x_te_t, n_samples=n_sim, gen=s_gen, temp=temp).detach().cpu().numpy().astype(np.float64)
            y_s = np.clip(y_s, -25.0, 25.0)
            mse = float(np.mean((y_s.mean(axis=1) - y_te_np) ** 2))

        pool[m_name] = {
            "y_sim": y_s,
            "joint_nll": round(joint_nll, 4),
            "traj_rmse": round(math.sqrt(max(0.0, mse)), 4),
            "family": kind,
            "is_factorized": kind in ("deepar_diag", "deepar_diag_reuse", "patch_g", "patch_t", "dlinear", "dlinear_reuse"),
        }

    return {
        "dataset_name": dataset_name,
        "meta": meta,
        "c_dim": c_dim,
        "horizon": horizon,
        "d_total": c_dim * horizon,
        "n_audit_windows": int(y_te_np.shape[0]),
        "x_eval": x_cond_np,
        "y_true": y_te_np.astype(np.float64),
        "pool": pool,
    }
