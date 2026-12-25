"""Suite 2: Real Multivariate Probabilistic Time-Series Forecasting (ETTh1 & Weather) — v3 Gate 1 A4.

Strictly enforces G29:
  - Chronological Train (55%) / Val (15%, gap >= H) / Test-Audit (30%, gap >= H) split.
  - All audit evaluation windows are strictly NON-OVERLAPPING (stride = H), with contiguous
    2-fold cross-fitting separated by gap >= 2*H.

Constructs a 14-model real neural pool featuring 3 SHARED-BACKBONE Marginally-Recalibrated Pairs
(identical frozen mean backbone => identical point RMSE, well-calibrated 1D marginals via Val
empirical quantile recalibration, differing PURELY in cross-channel/cross-horizon covariance!):
  - Pair 1: PatchTST-Diag-MargCal  vs  PatchTST-LR-JointCal  (shared PatchTST mean backbone!)
  - Pair 2: DeepAR-Diag-MargCal    vs  DeepAR-LR-JointCal    (shared DeepAR mean backbone!)
  - Pair 3: DLinear-Diag-MargCal   vs  DLinear-LR-JointCal   (shared DLinear mean backbone!)
Plus 8 standard uncalibrated checkpoints across PatchTST, DeepAR, DLinear, and Temporal-Transformer-LR.
"""

from __future__ import annotations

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
    ],
}


def load_ts_dataset(name: str, cache_dir: Path | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    if cache_dir is None:
        cache_dir = Path(__file__).resolve().parent / "data_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_csv = cache_dir / f"{name}.csv"
    source_used = "cache"

    if not local_csv.exists():
        last_err = None
        for url in DATA_URLS[name]:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    local_csv.write_bytes(resp.read())
                source_used = url
                break
            except Exception as e:
                last_err = e
        if not local_csv.exists():
            raise RuntimeError(f"Failed to download {name}.csv: {last_err}")

    lines = [ln.strip() for ln in local_csv.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    header = lines[0].split(",")
    rows = [[float(p) for p in ln.split(",")[1:]] for ln in lines[1:]]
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
    """Exact joint multivariate Gaussian NLL (.sum over D) for Sigma = D^2 + V V^T."""
    diff = target - mu
    d_dim = target.shape[-1]
    inv_d2 = 1.0 / (diag_std * diag_std + 1e-6)
    if factor is None:
        quad = torch.sum(diff * diff * inv_d2, dim=-1)
        log_det = 2.0 * torch.sum(torch.log(diag_std + 1e-6), dim=-1)
        return 0.5 * (quad + log_det + d_dim * math.log(2.0 * math.pi))

    r = factor.shape[-1]
    v_scaled = factor * inv_d2.unsqueeze(-1)
    eye_r = torch.eye(r, device=target.device, dtype=torch.float32).unsqueeze(0)
    m_mat = eye_r + torch.matmul(factor.transpose(-2, -1), v_scaled)
    chol_m = torch.linalg.cholesky(m_mat + 1e-5 * eye_r)
    log_det = 2.0 * torch.sum(torch.log(diag_std + 1e-6), dim=-1) + 2.0 * torch.sum(
        torch.log(torch.diagonal(chol_m, dim1=-2, dim2=-1)), dim=-1
    )
    d_inv_diff = diff * inv_d2
    proj = torch.matmul(factor.transpose(-2, -1), d_inv_diff.unsqueeze(-1))
    sol = torch.linalg.solve_triangular(chol_m, proj, upper=False).squeeze(-1)
    quad = torch.sum(diff * d_inv_diff, dim=-1) - torch.sum(sol * sol, dim=-1)
    return 0.5 * (quad + log_det + d_dim * math.log(2.0 * math.pi))


def _student_t_nll(target: torch.Tensor, mu: torch.Tensor, scale: torch.Tensor, df: torch.Tensor) -> torch.Tensor:
    z = (target - mu) / (scale + 1e-6)
    lp = (
        torch.lgamma(0.5 * (df + 1.0))
        - torch.lgamma(0.5 * df)
        - 0.5 * torch.log(df * math.pi)
        - torch.log(scale + 1e-6)
        - 0.5 * (df + 1.0) * torch.log1p((z * z) / df)
    )
    return -torch.sum(lp, dim=-1)


# ================================================================== Forecasters
class DeepARForecaster(nn.Module):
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
        out, _ = self.gru(x_hist)
        h = out[:, -1, :]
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
        b, _, c = x_hist.shape
        x_ch = x_hist[:, -self.n_patches * self.patch_len :, :].transpose(1, 2).reshape(b * c, self.n_patches, self.patch_len)
        enc = self.encoder(self.patch_proj(x_ch) + self.pos_emb).reshape(b * c, -1)
        h = self.head(enc)
        last_v = x_hist[:, -1, :].reshape(b * c, 1)
        if self.student_t:
            mu, ls, ldf = h.chunk(3, dim=-1)
            return (
                (last_v + mu).reshape(b, c * self.horizon),
                (F.softplus(ls) + 0.03).reshape(b, c * self.horizon),
                (F.softplus(ldf) + 3.0).reshape(b, c * self.horizon),
            )
        mu, ls = h.chunk(2, dim=-1)
        return (last_v + mu).reshape(b, c * self.horizon), (F.softplus(ls) + 0.03).reshape(b, c * self.horizon), None

    def nll(self, x_hist: torch.Tensor, y_fut: torch.Tensor) -> torch.Tensor:
        mu, sc, df = self._params(x_hist)
        return _student_t_nll(y_fut, mu, sc, df) if self.student_t else _woodbury_nll(y_fut, mu, sc, None)

    @torch.no_grad()
    def sample(self, x_hist: torch.Tensor, n_samples: int, gen: torch.Generator, temp: float = 1.0) -> torch.Tensor:
        mu, sc, df = self._params(x_hist)
        b, d = mu.shape
        eps = torch.randn((b, n_samples, d), device=x_hist.device, dtype=torch.float32, generator=gen)
        if self.student_t:
            df_exp = df[:, None, :].expand(b, n_samples, d)
            gam = torch.distributions.Gamma(0.5 * df_exp, 0.5 * df_exp).sample()
            return mu[:, None, :] + (temp * sc[:, None, :]) * (eps / torch.sqrt(torch.clamp(gam, min=1e-4)))
        return mu[:, None, :] + (temp * sc[:, None, :]) * eps


class DLinearProbForecaster(nn.Module):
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
        b, w, c = x_hist.shape
        xc = x_hist.transpose(1, 2).reshape(b * c, 1, w)
        trend = self.avg_pool(torch.cat([xc[:, :, :1].repeat(1, 1, self.pad), xc, xc[:, :, -1:].repeat(1, 1, self.pad)], dim=-1)).squeeze(1)
        seas = xc.squeeze(1) - trend
        mu = (self.lin_trend(trend) + self.lin_seas(seas)).reshape(b, c * self.horizon)
        sd = (F.softplus(self.lin_logstd(torch.abs(seas))) + 0.03).reshape(b, c * self.horizon)
        return mu, sd, None

    def nll(self, x_hist: torch.Tensor, y_fut: torch.Tensor) -> torch.Tensor:
        mu, sd, _ = self._params(x_hist)
        return _woodbury_nll(y_fut, mu, sd, None)

    @torch.no_grad()
    def sample(self, x_hist: torch.Tensor, n_samples: int, gen: torch.Generator, temp: float = 1.0) -> torch.Tensor:
        mu, sd, _ = self._params(x_hist)
        eps = temp * torch.randn((x_hist.shape[0], n_samples, mu.shape[1]), device=x_hist.device, dtype=torch.float32, generator=gen)
        return mu[:, None, :] + sd[:, None, :] * eps


class TemporalTransformerLR(nn.Module):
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
        enc = self.encoder(self.in_proj(x_hist) + self.pos_emb)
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
    t_len, c_dim = data.shape
    xs, ys = [], []
    for start in range(0, t_len - lookback - horizon + 1, stride):
        xs.append(data[start : start + lookback])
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


def _fit_shared_backbone_recal_pair(
    base_model: nn.Module,
    x_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    x_te_t: torch.Tensor,
    y_te_t: torch.Tensor,
    n_sim: int,
    seed: int,
    rank: int = 16,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct an EXACT shared-backbone pair (Diag-MargCal vs LR-JointCal) strictly from Val split.

    Both models share the IDENTICAL frozen mean predictor mu(x) from base_model (identical RMSE!).
      - Diag-MargCal: per-coordinate empirical quantile recalibration on Val standardized residuals
        (every 1D marginal is non-parametrically calibrated, zero cross-channel/horizon correlation!).
      - LR-JointCal: exact same frozen mu(x) + joint low-rank+diag residual covariance fitted on Val
        standardized residuals (captures joint cross-channel & cross-horizon correlation!).
    Zero test-set leakage: all calibration parameters fitted strictly on chronological Val split!
    """
    with torch.no_grad():
        mu_v, sd_v, _ = base_model._params(x_val_t)
        mu_e, sd_e, _ = base_model._params(x_te_t)

    mu_v_np = mu_v.detach().cpu().numpy().astype(np.float64)
    sd_v_np = sd_v.detach().cpu().numpy().astype(np.float64)
    y_v_np = y_val_t.detach().cpu().numpy().astype(np.float64)
    mu_e_np = mu_e.detach().cpu().numpy().astype(np.float64)
    sd_e_np = sd_e.detach().cpu().numpy().astype(np.float64)
    y_e_np = y_te_t.detach().cpu().numpy().astype(np.float64)

    n_val, d = y_v_np.shape
    l_te = y_e_np.shape[0]
    # Standardized Val residuals r_val: (N_val, D)
    r_val = (y_v_np - mu_v_np) / np.maximum(sd_v_np, 0.03)
    # Center per-coordinate Val residual bias
    r_bias = r_val.mean(axis=0, keepdims=True)
    r_c = r_val - r_bias
    mu_e_cal = mu_e_np + sd_e_np * r_bias  # shared bias-corrected mean for BOTH arms!

    rng = np.random.default_rng(seed)

    # --- Arm 1: Diag-MargCal (independent per-coordinate empirical Val residual bootstrap!) ---
    # Every 1D coordinate marginal is calibrated non-parametrically; zero off-diagonal correlation!
    y_s_diag = np.empty((l_te, n_sim, d), dtype=np.float64)
    for j in range(d):
        draws_j = rng.choice(r_c[:, j], size=(l_te, n_sim), replace=True)
        y_s_diag[:, :, j] = mu_e_cal[:, None, j] + sd_e_np[:, None, j] * draws_j
    y_s_diag = np.clip(y_s_diag, -25.0, 25.0)
    # Analytical diagonal NLL using Val-recalibrated per-coordinate std
    sd_diag_val = np.maximum(np.std(r_c, axis=0), 0.05)
    sd_e_diag = sd_e_np * sd_diag_val[None, :]
    nll_diag = float(
        _woodbury_nll(
            y_te_t,
            torch.as_tensor(mu_e_cal, device=y_te_t.device, dtype=torch.float32),
            torch.as_tensor(sd_e_diag, device=y_te_t.device, dtype=torch.float32),
            None,
        ).mean().item()
    )
    rmse_shared = math.sqrt(float(np.mean((mu_e_cal - y_e_np) ** 2)))

    # --- Arm 2: LR-JointCal (EXACT same mu_e_cal & per-coordinate variance, + Val joint low-rank cov!) ---
    # Fit regularized joint covariance of r_c on Val (Ledoit-Wolf / ridge shrunk + top-R factor)
    cov_r = (r_c.T @ r_c) / float(max(1, n_val - 1))
    cov_r = 0.5 * (cov_r + cov_r.T)
    diag_var = np.maximum(np.diag(cov_r), 0.05**2)
    # Shrink slightly toward diagonal for out-of-sample stability on Val
    cov_shrunk = 0.85 * cov_r + 0.15 * np.diag(diag_var)
    evals, evecs = np.linalg.eigh(cov_shrunk)
    r_use = min(rank, d - 1)
    top_ev = np.maximum(evals[d - r_use :], 1e-5)
    top_ec = evecs[:, d - r_use :]  # (D, R)
    # Low-rank factor V_r in standardized space + residual diagonal so marginal variances match diag_var!
    v_std = top_ec * np.sqrt(top_ev)[None, :]  # (D, R)
    lr_diag = np.sum(v_std * v_std, axis=1)
    res_var = np.maximum(diag_var - lr_diag, 0.02**2)
    res_sd = np.sqrt(res_var)

    # Sample joint trajectories: r_sim = res_sd * eps_d + v_std @ z_r
    eps_d = rng.standard_normal((l_te, n_sim, d))
    z_r = rng.standard_normal((l_te, n_sim, r_use))
    r_joint = eps_d * res_sd[None, None, :] + np.einsum("lnr,dr->lnd", z_r, v_std)
    y_s_lr = np.clip(mu_e_cal[:, None, :] + sd_e_np[:, None, :] * r_joint, -25.0, 25.0)

    # Exact joint Woodbury NLL on Test
    sd_e_lr_res = torch.as_tensor(sd_e_np * res_sd[None, :], device=y_te_t.device, dtype=torch.float32)
    fac_e_lr = torch.as_tensor(sd_e_np[:, :, None] * v_std[None, :, :], device=y_te_t.device, dtype=torch.float32)
    nll_lr = float(
        _woodbury_nll(
            y_te_t,
            torch.as_tensor(mu_e_cal, device=y_te_t.device, dtype=torch.float32),
            sd_e_lr_res,
            fac_e_lr,
        ).mean().item()
    )

    diag_entry = {
        "y_sim": y_s_diag,
        "joint_nll": round(nll_diag, 4),
        "traj_rmse": round(rmse_shared, 4),
        "is_factorized": True,
        "is_margcal_pair": True,
    }
    lr_entry = {
        "y_sim": y_s_lr,
        "joint_nll": round(nll_lr, 4),
        "traj_rmse": round(rmse_shared, 4),
        "is_factorized": False,
        "is_margcal_pair": True,
    }
    return diag_entry, lr_entry


def build_ts_benchmark_pool(
    dataset_name: str,
    seed: int,
    device: torch.device,
    n_sim: int = 100,
) -> dict[str, Any]:
    """Load ETTh1 or Weather, build G29 non-overlapping audit windows, train 14 real models
    (including 3 exact shared-backbone MargCal Diag vs Joint-LR pairs!).
    """
    enforce_strict_fp32()
    raw, meta = load_ts_dataset(dataset_name)
    t_total, c_dim = raw.shape
    if dataset_name == "ETTh1":
        lookback, horizon = 48, 24  # D = 168
        train_stride = 2
        val_stride = 6
    elif dataset_name == "Weather":
        lookback, horizon = 36, 12  # D = 252
        train_stride = 4
        val_stride = 6
    else:
        raise ValueError(dataset_name)

    # Strict chronological split with gap >= H between Train / Val / Test
    n_train = int(0.55 * t_total)
    n_val_start = n_train + horizon
    n_val_end = int(0.70 * t_total)
    n_test_start = n_val_end + horizon

    mu_tr = raw[:n_train].mean(axis=0, keepdims=True)
    sd_tr = np.where(raw[:n_train].std(axis=0, keepdims=True) < 1e-6, 1.0, raw[:n_train].std(axis=0, keepdims=True))
    normed = (raw - mu_tr) / sd_tr

    x_tr_np, y_tr_np = _make_windows(normed[:n_train], lookback, horizon, stride=train_stride)
    x_val_np, y_val_np = _make_windows(normed[n_val_start:n_val_end], lookback, horizon, stride=val_stride)
    # Audit Test windows: strictly NON-OVERLAPPING (stride = horizon)
    x_te_np, y_te_np = _make_windows(normed[n_test_start:], lookback, horizon, stride=horizon)
    if x_te_np.shape[0] > 450:
        x_te_np, y_te_np = x_te_np[:450], y_te_np[:450]

    x_cond_np = np.hstack([x_te_np[:, -1, :], x_te_np.mean(axis=1), x_te_np.std(axis=1)]).astype(np.float64)

    x_tr_t = torch.as_tensor(x_tr_np, device=device, dtype=torch.float32)
    y_tr_t = torch.as_tensor(y_tr_np, device=device, dtype=torch.float32)
    x_val_t = torch.as_tensor(x_val_np, device=device, dtype=torch.float32)
    y_val_t = torch.as_tensor(y_val_np, device=device, dtype=torch.float32)
    x_te_t = torch.as_tensor(x_te_np, device=device, dtype=torch.float32)
    y_te_t = torch.as_tensor(y_te_np, device=device, dtype=torch.float32)

    pool: dict[str, dict[str, Any]] = {}

    # 1. Train 3 primary backbones (PatchTST, DeepAR-Diag, DLinear) + build exact Shared-Backbone Pairs!
    torch.manual_seed(4000 + 100 * seed + 1)
    patch_base = PatchTSTProbForecaster(c_dim, lookback, horizon, patch_len=6, d_model=48, student_t=False).to(device)
    _train_forecaster(patch_base, x_tr_t, y_tr_t, epochs=22, seed=4101 + 100 * seed)

    torch.manual_seed(4000 + 100 * seed + 2)
    deepar_base = DeepARForecaster(c_dim, lookback, horizon, hidden=128, rank=0).to(device)
    _train_forecaster(deepar_base, x_tr_t, y_tr_t, epochs=24, seed=4102 + 100 * seed)

    torch.manual_seed(4000 + 100 * seed + 3)
    dlin_base = DLinearProbForecaster(c_dim, lookback, horizon).to(device)
    _train_forecaster(dlin_base, x_tr_t, y_tr_t, epochs=24, seed=4103 + 100 * seed)

    for b_idx, (b_tag, b_mdl) in enumerate((("PatchTST", patch_base), ("DeepAR", deepar_base), ("DLinear", dlin_base))):
        diag_e, lr_e = _fit_shared_backbone_recal_pair(
            b_mdl, x_val_t, y_val_t, x_te_t, y_te_t, n_sim=n_sim, seed=8500 + 100 * seed + b_idx, rank=16
        )
        diag_e["family"] = f"{b_tag}_shared_diag_margcal"
        lr_e["family"] = f"{b_tag}_shared_lr_jointcal"
        pool[f"{b_tag}-Diag-MargCal"] = diag_e
        pool[f"{b_tag}-LR-JointCal"] = lr_e

    # 2. Additional 8 standard real checkpoints across families & temperatures
    extra_specs = [
        ("PatchTST-Gauss_full", "reuse_patch", 0, 1.0, True),
        ("PatchTST-StudentT_full", "patch_t", 22, 1.0, True),
        ("PatchTST-Gauss_early", "patch_g", 5, 1.0, True),
        ("DeepAR-Diag_full", "reuse_deepar", 0, 1.0, True),
        ("DeepAR-Diag_T075", "reuse_deepar", 0, 0.75, True),
        ("DeepAR-Diag_T135", "reuse_deepar", 0, 1.35, True),
        ("DLinear-Prob_full", "reuse_dlin", 0, 1.0, True),
        ("TempTrans-LR_full", "ttrans_lr", 26, 1.0, False),
    ]

    for idx_m, (m_name, kind, epochs, temp, is_fact) in enumerate(extra_specs):
        torch.manual_seed(4500 + 100 * seed + idx_m)
        if kind == "reuse_patch":
            mdl: nn.Module = patch_base
        elif kind == "reuse_deepar":
            mdl = deepar_base
        elif kind == "reuse_dlin":
            mdl = dlin_base
        elif kind == "patch_t":
            mdl = PatchTSTProbForecaster(c_dim, lookback, horizon, patch_len=6, d_model=48, student_t=True).to(device)
            _train_forecaster(mdl, x_tr_t, y_tr_t, epochs=epochs, seed=4600 + 100 * seed + idx_m)
        elif kind == "patch_g":
            mdl = PatchTSTProbForecaster(c_dim, lookback, horizon, patch_len=6, d_model=48, student_t=False).to(device)
            _train_forecaster(mdl, x_tr_t, y_tr_t, epochs=epochs, seed=4600 + 100 * seed + idx_m)
        elif kind == "ttrans_lr":
            mdl = TemporalTransformerLR(c_dim, lookback, horizon, d_model=96, rank=10).to(device)
            _train_forecaster(mdl, x_tr_t, y_tr_t, epochs=epochs, seed=4600 + 100 * seed + idx_m)
        else:
            raise ValueError(kind)

        with torch.no_grad():
            if abs(temp - 1.0) < 1e-6:
                joint_nll = float(mdl.nll(x_te_t, y_te_t).mean().item())
            else:
                mu_t, sd_t, fac_t = mdl._params(x_te_t)
                joint_nll = float(
                    _woodbury_nll(y_te_t, mu_t, sd_t * temp, None if fac_t is None else fac_t * temp).mean().item()
                )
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
            "is_factorized": is_fact,
            "is_margcal_pair": False,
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
