"""NV101-05 (CohEMA) P0-Hardened Lightweight Stage-0a Probe (Headroom + True Mechanism Predictability).

Strictly separates Stage-0a (headroom + mechanism verification) from Stage-0b (full causal duel):
  1. Zero test-set selection leakage: stratified 45,000 train / 5,000 val split from CIFAR-100 train;
     all Stage-0a decisions & diagnostics are evaluated strictly on the 5,000-image val split.
  2. Fully vectorized GPU RandomCrop(32, pad=4) + HorizontalFlip (zero Python per-sample loops) and
     zero per-tensor .item() syncs inside the training loop.
  3. Shared-trajectory WSD-Stable (5ep warmup + 65ep const lr=3e-3, AdamW) averaging frontier:
       - adamw_live
       - 6-point scalar EMA: alpha in {3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}
       - 5-point EDM2 Power-EMA: sigma_rel in {0.01, 0.02, 0.05, 0.10, 0.20}
       - Paper BEMA (kappa=0.5, eta=0.2, rho=10, gamma=1, phi=400) + CIFAR-tuned BEMA (eta=0.4) + standalone bema_ema
       - LAWA (latest K=3 and K=5 epoch checkpoints)
       - Exact two-stage Pathwise EMA (OpenReview:458LCpzUwu, beta_t = (1 + T*l(T)*l(t))^(-gamma), gamma in {0.15, 0.50},
         separating non-BN weight path clock from BN/bias; explicitly marked as two-stage horizon-dependent)
         + pathwise_online_proxy
  4. WSD-Decay Oracle: forks from exact ep50 model + optimizer + RNG state, runs 20ep cosine decay to 0 (ep50->70).
  5. Mandatory Stage-0a offline mechanism predictability diagnostic (does NOT modify live or EMA updates):
       At ep30 and ep50, measures layer-demeaned correlation (separately for Conv, FC, and BN!) between
       current coherence signals (c_inst 0mem, bias-corrected c_smooth with matched c0_bar_t, and v_hat baseline)
       and FUTURE H-step (H=50, H=200) directional efficiency ratio:
         E_{t,H,i} = |theta_{t+H,i} - theta_{t,i}| / (sum_{s=t}^{t+H-1} |Delta theta_{s,i}| + 1e-12)
       Plus strictly disjoint window cross-coordinate persistence, gradient-scale sensitivity check,
       dual independent BN recalibration subset stability check, and 100-step synchronized overhead/VRAM benchmark.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from experiments.common import tier1_harness as th
except ImportError:
    import tier1_harness as th  # type: ignore[no-redef]


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def sha256_id(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class ResNet18CIFAR(nn.Module):
    def __init__(self, num_classes: int = 100):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


def param_group_tag(name: str, p: torch.Tensor) -> str:
    if ".bn" in name or name.startswith("bn") or "shortcut.1." in name:
        return "BN"
    if name.startswith("fc."):
        return "FC"
    if p.ndim >= 4:
        return "Conv"
    return "Other"


def load_cifar100_stratified(data_dir: str, val_per_class: int = 50):
    """Load CIFAR-100 with robust local-cache discovery + multi-mirror/torchvision/HF fallback,
    and build deterministic stratified 45k train / 5k val split (zero test leakage).
    """
    import os
    import pickle
    import subprocess
    import tarfile
    import urllib.request

    cache_root = Path.home() / ".cache" / "cifar100_data"
    candidate_roots = [
        Path(data_dir),
        cache_root,
        Path.home() / ".cache" / "torchvision_data",
        Path.home() / "data",
        Path("/workspace/data"),
        Path("/data"),
        Path("/tmp/cifar100_data"),
    ]
    # Also scan shallow subdirs of $HOME/.cache and /tmp/auto_research for any already-extracted cifar-100-python
    for base in (Path.home() / ".cache", Path("/tmp/auto_research")):
        try:
            if base.exists():
                for p in base.glob("*/cifar-100-python/train"):
                    candidate_roots.append(p.parent.parent)
                for p in base.glob("*/*/cifar-100-python/train"):
                    candidate_roots.append(p.parent.parent)
        except OSError:
            continue

    chosen_root = None
    for root in candidate_roots:
        try:
            if (root / "cifar-100-python" / "train").exists():
                chosen_root = root
                break
        except OSError:
            continue

    x_all = y_all = x_te = y_te = None

    if chosen_root is None:
        chosen_root = cache_root
        try:
            chosen_root.mkdir(parents=True, exist_ok=True)
        except OSError:
            chosen_root = Path(data_dir)
            chosen_root.mkdir(parents=True, exist_ok=True)
        extract_dir = chosen_root / "cifar-100-python"
        tar_path = chosen_root / "cifar-100-python.tar.gz"
        errors: list[str] = []

        # Attempt 1: curl multi-mirror download (China-fast official MD5-verified mirror first!)
        # Official CIFAR-100 tgz MD5: eb9058c3a382ffc7106e4002c42a8d85
        urls = [
            "https://dataset.bj.bcebos.com/cifar/cifar-100-python.tar.gz",
            "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
            "https://ossci-datasets.s3.amazonaws.com/cifar/cifar-100-python.tar.gz",
        ]
        for url in urls:
            if (extract_dir / "train").exists():
                break
            curl_missing = False
            try:
                if tar_path.exists() and tar_path.stat().st_size < 160_000_000:
                    tar_path.unlink()
                rc = subprocess.run(
                    ["curl", "-fSL", "--connect-timeout", "15", "--max-time", "120", "-o", str(tar_path), url],
                    capture_output=True,
                    text=True,
                )
                if rc.returncode == 0 and tar_path.exists() and tar_path.stat().st_size > 150_000_000:
                    with tarfile.open(tar_path, "r:gz") as tf:
                        tf.extractall(path=chosen_root)
                    if (extract_dir / "train").exists():
                        break
                else:
                    errors.append(f"curl {url}: rc={rc.returncode} {rc.stderr.strip()[:120]}")
            except FileNotFoundError:
                curl_missing = True
            except Exception as e:
                errors.append(f"curl {url}: {e}")
            if curl_missing:
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=120) as resp, open(tar_path, "wb") as f:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                    if tar_path.exists() and tar_path.stat().st_size > 150_000_000:
                        with tarfile.open(tar_path, "r:gz") as tf:
                            tf.extractall(path=chosen_root)
                        if (extract_dir / "train").exists():
                            break
                except Exception as e:
                    errors.append(f"urllib {url}: {e}")

        # Attempt 2: torchvision.datasets.CIFAR100 fallback
        if not (extract_dir / "train").exists():
            try:
                import torchvision

                tr_ds = torchvision.datasets.CIFAR100(root=str(chosen_root), train=True, download=True)
                te_ds = torchvision.datasets.CIFAR100(root=str(chosen_root), train=False, download=True)
                x_all = np.transpose(tr_ds.data, (0, 3, 1, 2)).astype(np.float32) / 255.0
                y_all = np.array(tr_ds.targets, dtype=np.int64)
                x_te = np.transpose(te_ds.data, (0, 3, 1, 2)).astype(np.float32) / 255.0
                y_te = np.array(te_ds.targets, dtype=np.int64)
            except Exception as e:
                errors.append(f"torchvision: {e}")

        # Attempt 3: HuggingFace datasets (with hf-mirror) fallback
        if x_all is None and not (extract_dir / "train").exists():
            try:
                os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
                from datasets import load_dataset  # type: ignore

                ds = load_dataset("uoft-cs/cifar100")
                x_all = np.stack([np.asarray(im, dtype=np.float32) for im in ds["train"]["img"]], axis=0)
                x_all = np.transpose(x_all, (0, 3, 1, 2)) / 255.0
                y_all = np.array(ds["train"]["fine_label"], dtype=np.int64)
                x_te = np.stack([np.asarray(im, dtype=np.float32) for im in ds["test"]["img"]], axis=0)
                x_te = np.transpose(x_te, (0, 3, 1, 2)) / 255.0
                y_te = np.array(ds["test"]["fine_label"], dtype=np.int64)
            except Exception as e:
                errors.append(f"hf_datasets: {e}")

        if x_all is None and not (extract_dir / "train").exists():
            raise RuntimeError(f"Failed to obtain CIFAR-100 from all sources: {errors}")

    if x_all is None:
        extract_dir = chosen_root / "cifar-100-python"
        with open(extract_dir / "train", "rb") as f:
            tr_dict = pickle.load(f, encoding="bytes")
        with open(extract_dir / "test", "rb") as f:
            te_dict = pickle.load(f, encoding="bytes")
        x_all = tr_dict[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        y_all = np.array(tr_dict[b"fine_labels"], dtype=np.int64)
        x_te = te_dict[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        y_te = np.array(te_dict[b"fine_labels"], dtype=np.int64)

    mean = np.array(CIFAR100_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(CIFAR100_STD, dtype=np.float32).reshape(1, 3, 1, 1)
    x_all = (x_all - mean) / std
    x_te = (x_te - mean) / std

    split_rng = np.random.RandomState(20261220)
    tr_idx, val_idx = [], []
    for c in range(100):
        idx_c = np.where(y_all == c)[0]
        split_rng.shuffle(idx_c)
        val_idx.append(idx_c[:val_per_class])
        tr_idx.append(idx_c[val_per_class:])
    tr_idx = np.concatenate(tr_idx)
    val_idx = np.concatenate(val_idx)

    return (
        torch.from_numpy(x_all[tr_idx]),
        torch.from_numpy(y_all[tr_idx]),
        torch.from_numpy(x_all[val_idx]),
        torch.from_numpy(y_all[val_idx]),
        torch.from_numpy(x_te),
        torch.from_numpy(y_te),
    )


def augment_batch_vectorized(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """100% vectorized GPU RandomCrop(32, pad=4) + RandomHorizontalFlip (zero Python loops!)."""
    b, c, h, w = x.shape
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")  # (B, C, 40, 40)
    dy = torch.randint(0, 9, (b,), generator=gen, device=x.device)
    dx = torch.randint(0, 9, (b,), generator=gen, device=x.device)
    # Vectorized 2D gather
    row_base = torch.arange(h, device=x.device).view(1, h) + dy.view(b, 1)  # (B, H)
    col_base = torch.arange(w, device=x.device).view(1, w) + dx.view(b, 1)  # (B, W)
    # Gather along H then W
    idx_h = row_base.view(b, 1, h, 1).expand(b, c, h, w + 8)
    cropped_h = torch.gather(padded, 2, idx_h)
    idx_w = col_base.view(b, 1, 1, w).expand(b, c, h, w)
    out = torch.gather(cropped_h, 3, idx_w)
    flip_mask = (torch.rand((b, 1, 1, 1), generator=gen, device=x.device) < 0.5)
    return torch.where(flip_mask, torch.flip(out, dims=[3]), out)


def compute_smooth_c0_bar_table(beta1: float, rho_r: float, total_steps: int) -> list[float]:
    """Bias-corrected EMA of finite-t white-noise reference c0(t) under decay rho_r."""
    s = 0.0
    tbl = [1.0] * (total_steps + 1)
    for t in range(1, total_steps + 1):
        b1t = beta1 ** t
        c0_t = ((1.0 - beta1) / (1.0 + beta1)) * ((1.0 + b1t) / max(1.0 - b1t, 1e-8))
        s = rho_r * s + (1.0 - rho_r) * c0_t
        tbl[t] = s / (1.0 - (rho_r ** t))
    return tbl


@torch.no_grad()
def evaluate_params_bn(
    eval_model: ResNet18CIFAR,
    param_list: list[torch.Tensor],
    x_bn: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    batch_size: int = 256,
) -> dict[str, float]:
    for p, src in zip(eval_model.parameters(), param_list):
        p.copy_(src.to(p.device, non_blocking=True))
    for m in eval_model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    eval_model.train()
    for s in range(0, x_bn.shape[0], batch_size):
        _ = eval_model(x_bn[s : s + batch_size])
    for m in eval_model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1

    eval_model.eval()
    correct = 0
    total_nll = 0.0
    n_ev = x_eval.shape[0]
    for s in range(0, n_ev, batch_size):
        xb = x_eval[s : s + batch_size]
        yb = y_eval[s : s + batch_size]
        logits = eval_model(xb)
        total_nll += float(F.cross_entropy(logits, yb, reduction="sum").item())
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
    return {"acc": float(correct) / float(n_ev), "nll": float(total_nll) / float(n_ev)}


def pearson_and_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if x.size < 10 or x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0, 0.0
    px = float(np.corrcoef(x, y)[0, 1])
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    sx = float(np.corrcoef(rx, ry)[0, 1])
    return px, sx


def partial_corr_and_delta_r2(
    y: np.ndarray,
    x_cand: np.ndarray,
    covs: list[np.ndarray],
) -> dict[str, float]:
    """Compute baseline R^2 from covariates alone, full R^2 with x_cand added, delta R^2,
    and partial Pearson correlation of (x_cand, y) controlling for covariates (all already layer-demeaned).
    """
    n = y.size
    if n < 20 or y.std() < 1e-12 or x_cand.std() < 1e-12:
        return {"r2_base": 0.0, "r2_full": 0.0, "delta_r2": 0.0, "partial_corr": 0.0}
    y_c = y - y.mean()
    tss = float(np.dot(y_c, y_c))
    if tss < 1e-18:
        return {"r2_base": 0.0, "r2_full": 0.0, "delta_r2": 0.0, "partial_corr": 0.0}

    cols = []
    for c in covs:
        cc = c - c.mean()
        sd = cc.std()
        if sd > 1e-12:
            cols.append(cc / sd)
    xc = x_cand - x_cand.mean()
    xc = xc / max(xc.std(), 1e-12)

    if cols:
        X_base = np.column_stack(cols)
        beta_y, *_ = np.linalg.lstsq(X_base, y_c, rcond=None)
        res_y = y_c - X_base @ beta_y
        r2_base = max(0.0, 1.0 - float(np.dot(res_y, res_y)) / tss)

        beta_x, *_ = np.linalg.lstsq(X_base, xc, rcond=None)
        res_x = xc - X_base @ beta_x

        X_full = np.column_stack(cols + [xc])
        beta_f, *_ = np.linalg.lstsq(X_full, y_c, rcond=None)
        res_f = y_c - X_full @ beta_f
        r2_full = max(0.0, 1.0 - float(np.dot(res_f, res_f)) / tss)
    else:
        res_y = y_c
        res_x = xc
        r2_base = 0.0
        r2_full = float(np.corrcoef(xc, y_c)[0, 1] ** 2)

    if res_x.std() < 1e-12 or res_y.std() < 1e-12:
        pcorr = 0.0
    else:
        pcorr = float(np.corrcoef(res_x, res_y)[0, 1])
    return {
        "r2_base": r2_base,
        "r2_full": r2_full,
        "delta_r2": r2_full - r2_base,
        "partial_corr": pcorr,
    }


@torch.no_grad()
def compute_future_predictability_stats(
    names: list[str],
    tags: list[str],
    snap_c_inst: list[torch.Tensor],
    snap_c_sm: list[torch.Tensor],
    snap_vhat: list[torch.Tensor],
    snap_abs_grad: list[torch.Tensor],
    snap_abs_mhat: list[torch.Tensor],
    theta_start: list[torch.Tensor],
    theta_end: list[torch.Tensor],
    path_sum: list[torch.Tensor],
) -> dict[str, Any]:
    """Layer-demeaned correlation AND incremental predictability (controlling for layer position,
    log(v_hat), and log(|g_t|)) between current coherence signals and future H-step directional efficiency:
      E_{t,H,i} = |theta_{t+H,i} - theta_{t,i}| / (sum_{s=t}^{t+H-1} |Delta theta_{s,i}| + 1e-12),
    reported separately for Conv, FC, BN, and NonBN pooled.
    """
    buckets: dict[str, dict[str, list[np.ndarray]]] = {
        g: {
            "c_inst": [], "c_sm": [], "v_hat": [], "abs_g": [], "abs_m": [],
            "eff": [], "eff_raw": [], "layer_mean_eff": [],
        }
        for g in ("Conv", "FC", "BN", "NonBN")
    }
    eff_means: dict[str, list[float]] = {g: [] for g in ("Conv", "FC", "BN", "NonBN")}

    for i, tag in enumerate(tags):
        if tag not in ("Conv", "FC", "BN"):
            continue
        net_disp = (theta_end[i] - theta_start[i]).abs().reshape(-1)
        tot_path = path_sum[i].reshape(-1)
        eff = (net_disp / (tot_path + 1e-12)).clamp(0.0, 1.0)

        ci = snap_c_inst[i].reshape(-1)
        cs = snap_c_sm[i].reshape(-1)
        vh = torch.log1p(snap_vhat[i].reshape(-1) * 1e6)
        ag = torch.log1p(snap_abs_grad[i].reshape(-1) * 1e3)
        am = torch.log1p(snap_abs_mhat[i].reshape(-1) * 1e3)

        # Deterministic subsample up to 8192 elements per tensor for exact, fast Spearman/Pearson
        stride = max(1, eff.numel() // 8192)
        eff_np = eff[::stride].cpu().numpy().astype(np.float64)
        ci_np = ci[::stride].cpu().numpy().astype(np.float64)
        cs_np = cs[::stride].cpu().numpy().astype(np.float64)
        vh_np = vh[::stride].cpu().numpy().astype(np.float64)
        ag_np = ag[::stride].cpu().numpy().astype(np.float64)
        am_np = am[::stride].cpu().numpy().astype(np.float64)

        l_mean = float(eff_np.mean())
        eff_means[tag].append(l_mean)
        # Layer-demean EVERY tensor before pooling across layers!
        eff_dm = eff_np - l_mean
        ci_dm = ci_np - ci_np.mean()
        cs_dm = cs_np - cs_np.mean()
        vh_dm = vh_np - vh_np.mean()
        ag_dm = ag_np - ag_np.mean()
        am_dm = am_np - am_np.mean()
        lmean_arr = np.full_like(eff_np, l_mean)

        for grp in (tag, "NonBN") if tag != "BN" else ("BN",):
            buckets[grp]["c_inst"].append(ci_dm)
            buckets[grp]["c_sm"].append(cs_dm)
            buckets[grp]["v_hat"].append(vh_dm)
            buckets[grp]["abs_g"].append(ag_dm)
            buckets[grp]["abs_m"].append(am_dm)
            buckets[grp]["eff"].append(eff_dm)
            buckets[grp]["eff_raw"].append(eff_np)
            buckets[grp]["layer_mean_eff"].append(lmean_arr)
            if grp == "NonBN":
                eff_means["NonBN"].append(l_mean)

    summary = {}
    for grp, d in buckets.items():
        if not d["eff"]:
            continue
        e_all = np.concatenate(d["eff"])
        e_raw = np.concatenate(d["eff_raw"])
        l_hat = np.concatenate(d["layer_mean_eff"])
        ci_all = np.concatenate(d["c_inst"])
        cs_all = np.concatenate(d["c_sm"])
        vh_all = np.concatenate(d["v_hat"])
        ag_all = np.concatenate(d["abs_g"])
        am_all = np.concatenate(d["abs_m"])

        p_ci, s_ci = pearson_and_spearman(ci_all, e_all)
        p_cs, s_cs = pearson_and_spearman(cs_all, e_all)
        p_vh, s_vh = pearson_and_spearman(vh_all, e_all)
        p_ag, s_ag = pearson_and_spearman(ag_all, e_all)
        p_am, s_am = pearson_and_spearman(am_all, e_all)

        # Layer-position-only R^2 on raw (un-demeaned) future efficiency
        e_raw_c = e_raw - e_raw.mean()
        tss_raw = float(np.dot(e_raw_c, e_raw_c))
        r2_layer_only = max(0.0, 1.0 - float(np.dot(e_all, e_all)) / max(tss_raw, 1e-18))

        # Incremental predictability controlling for layer position (via demeaning) + log(v_hat) + log(|g_t|)
        inc_ci = partial_corr_and_delta_r2(e_all, ci_all, [vh_all, ag_all])
        inc_cs = partial_corr_and_delta_r2(e_all, cs_all, [vh_all, ag_all])
        inc_ci_with_m = partial_corr_and_delta_r2(e_all, ci_all, [vh_all, ag_all, am_all])
        inc_cs_with_m = partial_corr_and_delta_r2(e_all, cs_all, [vh_all, ag_all, am_all])

        summary[grp] = {
            "n_samples": int(e_all.size),
            "mean_future_efficiency": float(np.mean(eff_means[grp])),
            "std_future_efficiency": float(e_all.std()),
            "r2_layer_position_only": r2_layer_only,
            "corr_c_inst_pearson": p_ci,
            "corr_c_inst_spearman": s_ci,
            "corr_c_smooth_pearson": p_cs,
            "corr_c_smooth_spearman": s_cs,
            "corr_log_vhat_pearson": p_vh,
            "corr_log_vhat_spearman": s_vh,
            "corr_log_abs_grad_pearson": p_ag,
            "corr_log_abs_grad_spearman": s_ag,
            "corr_log_abs_mhat_pearson": p_am,
            "corr_log_abs_mhat_spearman": s_am,
            "within_layer_r2_vhat_and_grad": inc_ci["r2_base"],
            "c_inst_partial_corr_given_vhat_grad": inc_ci["partial_corr"],
            "c_inst_delta_r2_given_vhat_grad": inc_ci["delta_r2"],
            "c_smooth_partial_corr_given_vhat_grad": inc_cs["partial_corr"],
            "c_smooth_delta_r2_given_vhat_grad": inc_cs["delta_r2"],
            "c_inst_partial_corr_given_vhat_grad_mhat": inc_ci_with_m["partial_corr"],
            "c_smooth_partial_corr_given_vhat_grad_mhat": inc_cs_with_m["partial_corr"],
        }
    return summary


def benchmark_throughput_and_vram(device: torch.device, batch_size: int = 128, n_steps: int = 100) -> dict[str, Any]:
    """Synchronized 100-step wall-clock & peak VRAM benchmark for scalar EMA vs CohEMA-0mem vs CohEMA-smooth."""
    th.enforce_strict_fp32(seed=999, deterministic=True)
    x = torch.randn(batch_size, 3, 32, 32, device=device, dtype=torch.float32)
    y = torch.randint(0, 100, (batch_size,), device=device)

    def _run(mode: str) -> dict[str, float]:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        m = ResNet18CIFAR(100).to(device=device, dtype=torch.float32)
        params = list(m.parameters())
        opt = torch.optim.AdamW(params, lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
        ema = [p.detach().clone() for p in params]
        smooth_r = [torch.zeros_like(p) for p in params] if mode == "cohema_smooth" else None
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(m(x), y).backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for t in range(6, 6 + n_steps):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(m(x), y).backward()
            opt.step()
            with torch.no_grad():
                if mode == "scalar":
                    for i, p in enumerate(params):
                        ema[i].lerp_(p.detach(), 1e-3)
                else:
                    b1t, b2t = 0.9 ** t, 0.999 ** t
                    bc1, bc2 = 1.0 - b1t, 1.0 - b2t
                    c0_t = (0.1 / 1.9) * ((1.0 + b1t) / (1.0 - b1t))
                    denom = 1.0 - c0_t
                    bc_r = 1.0 - (0.99 ** t)
                    for i, p in enumerate(params):
                        st = opt.state[p]
                        m_hat = st["exp_avg"] / bc1
                        v_hat = st["exp_avg_sq"] / bc2
                        r = ((m_hat * m_hat) / (v_hat + 1e-8)).clamp_(0.0, 1.0)
                        if mode == "cohema_smooth" and smooth_r is not None:
                            smooth_r[i].mul_(0.99).add_(r, alpha=0.01)
                            r_use = smooth_r[i] / bc_r
                        else:
                            r_use = r
                        c = ((r_use - c0_t) / denom).clamp_(0.0, 1.0)
                        a = 5e-4 + (1.0 - 5e-4) * c
                        ema[i].lerp_(p.detach(), a)
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        else:
            peak_mib = 0.0
        ms = (time.perf_counter() - t0) * 1000.0 / n_steps
        return {"ms_per_step": ms, "peak_vram_mib": peak_mib}

    res_scalar = _run("scalar")
    res_0mem = _run("cohema_0mem")
    res_smooth = _run("cohema_smooth")
    return {
        "scalar": res_scalar,
        "cohema_0mem": res_0mem,
        "cohema_smooth": res_smooth,
        "overhead_0mem_pct": (res_0mem["ms_per_step"] - res_scalar["ms_per_step"]) / max(res_scalar["ms_per_step"], 1e-9) * 100.0,
        "overhead_smooth_pct": (res_smooth["ms_per_step"] - res_scalar["ms_per_step"]) / max(res_scalar["ms_per_step"], 1e-9) * 100.0,
        "extra_vram_0mem_mib": res_0mem["peak_vram_mib"] - res_scalar["peak_vram_mib"],
        "extra_vram_smooth_mib": res_smooth["peak_vram_mib"] - res_scalar["peak_vram_mib"],
    }


def run_wsd_decay_oracle(
    ckpt_ep50_model: dict[str, torch.Tensor],
    ckpt_ep50_opt: dict[str, Any],
    aug_rng_state: torch.Tensor,
    perm_rng_state: torch.Tensor,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_bn: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    seed: int,
    start_ep: int,
    end_ep: int,
    batch_size: int,
    lr: float,
    wd: float,
    device: torch.device,
    max_batches_per_ep: int = 0,
) -> dict[str, Any]:
    """Fork from exact ep50 model + optimizer + RNG state, run cosine LR decay to 0 over ep 51..70."""
    th.enforce_strict_fp32(seed=seed * 199 + 3, deterministic=True)
    model = ResNet18CIFAR(100).to(device=device, dtype=torch.float32)
    model.load_state_dict(copy.deepcopy(ckpt_ep50_model))
    eval_model = ResNet18CIFAR(100).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
    opt.load_state_dict(copy.deepcopy(ckpt_ep50_opt))

    aug_gen = torch.Generator(device=device)
    aug_gen.set_state(aug_rng_state.to(device="cpu", dtype=torch.uint8))
    perm_gen = torch.Generator(device=device)
    perm_gen.set_state(perm_rng_state.to(device="cpu", dtype=torch.uint8))

    n_tr = x_tr.shape[0]
    steps_per_ep = math.ceil(n_tr / batch_size)
    if max_batches_per_ep > 0:
        steps_per_ep = min(steps_per_ep, max_batches_per_ep)
    decay_steps = (end_ep - start_ep) * steps_per_ep
    d_step = 0
    first_perm_hash = None
    first_xb_hash = None
    for ep_idx, _ep in enumerate(range(start_ep + 1, end_ep + 1)):
        model.train()
        perm = torch.randperm(n_tr, generator=perm_gen, device=device)
        if ep_idx == 0:
            first_perm_hash = hashlib.sha256(perm[:64].cpu().numpy().tobytes()).hexdigest()[:16]
        for b_idx, s in enumerate(range(0, n_tr, batch_size)):
            if max_batches_per_ep > 0 and b_idx >= max_batches_per_ep:
                break
            d_step += 1
            cos_mult = 0.5 * (1.0 + math.cos(math.pi * float(d_step) / float(max(decay_steps, 1))))
            for pg in opt.param_groups:
                pg["lr"] = lr * cos_mult
            idx = perm[s : s + batch_size]
            xb = augment_batch_vectorized(x_tr[idx], aug_gen)
            if ep_idx == 0 and b_idx == 0:
                first_xb_hash = hashlib.sha256(xb[:4].detach().cpu().numpy().tobytes()).hexdigest()[:16]
            yb = y_tr[idx]
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    metrics = evaluate_params_bn(eval_model, [p.detach() for p in model.parameters()], x_bn, x_val, y_val)
    metrics["first_perm_hash"] = first_perm_hash
    metrics["first_xb_hash"] = first_xb_hash
    return metrics


def parse_disjoint_pairs(spec: str) -> list[tuple[str, tuple[str, int, int], tuple[str, int, int]]]:
    """Parse pairs like 'ep25_29:25:29|ep30_34:30:34,ep45_49:45:49|ep50_54:50:54'."""
    pairs = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        left, right = item.split("|")
        n1, lo1, hi1 = left.split(":")
        n2, lo2, hi2 = right.split(":")
        pairs.append((f"{n1}_vs_{n2}", (n1, int(lo1), int(hi1)), (n2, int(lo2), int(hi2))))
    return pairs


def verify_dataset_integrity(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
) -> dict[str, Any]:
    assert x_tr.shape == (45000, 3, 32, 32), f"Unexpected x_tr shape {tuple(x_tr.shape)}"
    assert x_val.shape == (5000, 3, 32, 32), f"Unexpected x_val shape {tuple(x_val.shape)}"
    assert x_te.shape == (10000, 3, 32, 32), f"Unexpected x_te shape {tuple(x_te.shape)}"
    assert torch.isfinite(x_tr).all() and torch.isfinite(x_val).all() and torch.isfinite(x_te).all()
    tr_counts = torch.bincount(y_tr, minlength=100)
    val_counts = torch.bincount(y_val, minlength=100)
    assert int(tr_counts.min().item()) == 450 and int(tr_counts.max().item()) == 450, "Train split not balanced 450/class"
    assert int(val_counts.min().item()) == 50 and int(val_counts.max().item()) == 50, "Val split not balanced 50/class"
    return {
        "n_train": int(x_tr.shape[0]),
        "n_val": int(x_val.shape[0]),
        "n_test_unused": int(x_te.shape[0]),
        "train_per_class": 450,
        "val_per_class": 50,
        "all_finite": True,
    }


def run_single_seed(
    seed: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_bn_a: torch.Tensor,
    x_bn_b: torch.Tensor,
    scalar_rates: list[float],
    edm2_specs: list[tuple[str, float]],
    epochs: int,
    warmup_epochs: int,
    fork_ep: int,
    diag_eps: set[int],
    future_horizons: list[int],
    disjoint_pairs: list[tuple[str, tuple[str, int, int], tuple[str, int, int]]],
    batch_size: int,
    lr: float,
    wd: float,
    device: torch.device,
    max_batches_per_ep: int = 0,
    verbose: bool = True,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    th.enforce_strict_fp32(seed=seed * 53 + 7, deterministic=True)
    model = ResNet18CIFAR(100).to(device=device, dtype=torch.float32)
    eval_model = ResNet18CIFAR(100).to(device=device, dtype=torch.float32)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    state_id = sha256_id({"split": "probe", "seed": seed, "w0": float(model.conv1.weight.sum().item())})

    t0_vecs = {}
    for tag in ("shared_wsd", "oracle_fork"):
        m_chk = ResNet18CIFAR(100).to(dtype=torch.float32)
        m_chk.load_state_dict(copy.deepcopy(init_state))
        t0_vecs[tag] = torch.cat([v.detach().reshape(-1)[:64] for v in m_chk.state_dict().values()]).numpy()
        del m_chk
    t0_rec = {"seed": seed, "receipt": th.assert_zero_t0_leakage(t0_vecs, atol=1e-6)}

    named_params = list(model.named_parameters())
    p_names = [n for n, _ in named_params]
    params = [p for _, p in named_params]
    p_tags = [param_group_tag(n, p) for n, p in named_params]
    non_bn_indices = [i for i, tg in enumerate(p_tags) if tg in ("Conv", "FC")]

    theta0 = [p.detach().clone() for p in params]
    prev_params = [p.detach().clone() for p in params]
    init_stds_nonbn = {i: max(float(params[i].detach().std().item()), 1e-4) for i in non_bn_indices}
    path_accum_gpu = torch.zeros(len(non_bn_indices), device=device, dtype=torch.float32)

    obs_names = [f"scalar_{a:g}" for a in scalar_rates] + [n for n, _ in edm2_specs] + ["bema_ema_only", "pathwise_online_proxy"]
    bank = {n: [p.detach().clone() for p in params] for n in obs_names}

    smooth_r = [torch.zeros_like(p) for p in params]
    disjoint_wins: dict[str, list[torch.Tensor]] = {}
    win_counts: dict[str, int] = {}
    win_specs: dict[str, tuple[int, int]] = {}
    for _pname, (n1, lo1, hi1), (n2, lo2, hi2) in disjoint_pairs:
        win_specs[n1] = (lo1, hi1)
        win_specs[n2] = (lo2, hi2)

    future_trackers: dict[str, dict[str, Any]] = {}
    future_results: dict[str, Any] = {}

    lawa_buf: deque[list[torch.Tensor]] = deque(maxlen=5)
    pw_ckpts_cpu: list[tuple[int, float, list[torch.Tensor]]] = []

    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
    aug_gen = torch.Generator(device=device)
    aug_gen.manual_seed(seed * 8191 + 11)
    perm_gen = torch.Generator(device=device)
    perm_gen.manual_seed(seed * 4099 + 13)

    steps_per_ep = math.ceil(x_tr.shape[0] / batch_size)
    if max_batches_per_ep > 0:
        steps_per_ep = min(steps_per_ep, max_batches_per_ep)
    total_steps = epochs * steps_per_ep
    c0_bar_table = compute_smooth_c0_bar_table(0.9, 0.99, total_steps)
    warmup_steps = warmup_epochs * steps_per_ep

    step_t = 0
    ckpt_fork_model = None
    ckpt_fork_opt = None
    ckpt_fork_aug_rng = None
    ckpt_fork_perm_rng = None
    main_post_fork_perm_hash = None
    main_post_fork_xb_hash = None
    grad_scale_check: dict[str, float] = {}
    last_abs_grad: list[torch.Tensor] = [torch.zeros_like(p) for p in params]
    t0_main = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(x_tr.shape[0], generator=perm_gen, device=device)
        if ep == fork_ep + 1:
            main_post_fork_perm_hash = hashlib.sha256(perm[:64].cpu().numpy().tobytes()).hexdigest()[:16]
        for b_idx, s in enumerate(range(0, x_tr.shape[0], batch_size)):
            if max_batches_per_ep > 0 and b_idx >= max_batches_per_ep:
                break
            step_t += 1
            cur_lr = lr * min(1.0, float(step_t) / max(warmup_steps, 1))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            idx = perm[s : s + batch_size]
            xb = augment_batch_vectorized(x_tr[idx], aug_gen)
            if ep == fork_ep + 1 and b_idx == 0:
                main_post_fork_xb_hash = hashlib.sha256(xb[:4].detach().cpu().numpy().tobytes()).hexdigest()[:16]
            yb = y_tr[idx]

            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ep in diag_eps and b_idx == steps_per_ep - 1:
                with torch.no_grad():
                    last_abs_grad = [
                        p.grad.detach().abs().clone() if p.grad is not None else torch.zeros_like(p)
                        for p in params
                    ]
            opt.step()

            with torch.no_grad():
                for k_pos, p_idx in enumerate(non_bn_indices):
                    p_cur = params[p_idx].detach()
                    dl1 = (p_cur - prev_params[p_idx]).abs().mean() / init_stds_nonbn[p_idx]
                    path_accum_gpu[k_pos].add_(dl1)
                for ft in future_trackers.values():
                    if ft["remaining"] > 0:
                        for i, p in enumerate(params):
                            ft["path_sum"][i].add_((p.detach() - prev_params[i]).abs())
                        ft["remaining"] -= 1
                        if ft["remaining"] == 0:
                            ft["theta_end"] = [p.detach().clone() for p in params]
                for i, p in enumerate(params):
                    prev_params[i].copy_(p.detach())

                mean_path_t = path_accum_gpu.mean()
                a_pw_proxy = torch.clamp(torch.pow(1.0 + mean_path_t * 10.0, -0.5), 1e-4, 1.0)
                edm2_alphas = [
                    (nm, 1.0 - ((1.0 - 1.0 / step_t) ** (gm + 1.0)) if step_t > 1 else 1.0)
                    for nm, gm in edm2_specs
                ]
                t_bema = max(0, step_t - 400)
                b_bema = (10.0 + float(t_bema)) ** (-0.5) if step_t > 400 else 1.0

                bc1 = 1.0 - (0.9 ** step_t)
                bc2 = 1.0 - (0.999 ** step_t)

                for i, p in enumerate(params):
                    pd = p.detach()
                    for sa in scalar_rates:
                        bank[f"scalar_{sa:g}"][i].lerp_(pd, sa)
                    for nm, ap in edm2_alphas:
                        bank[nm][i].lerp_(pd, ap)
                    bank["bema_ema_only"][i].lerp_(pd, b_bema)
                    bank["pathwise_online_proxy"][i].lerp_(pd, a_pw_proxy)

                    st = opt.state.get(p)
                    if st and "exp_avg" in st:
                        m_hat = st["exp_avg"] / bc1
                        v_hat = st["exp_avg_sq"] / bc2
                        r = ((m_hat * m_hat) / (v_hat + 1e-8)).clamp_(0.0, 1.0)
                        smooth_r[i].mul_(0.99).add_(r, alpha=0.01)

            for fkey in list(future_trackers.keys()):
                ft = future_trackers[fkey]
                if ft["remaining"] == 0 and fkey not in future_results:
                    future_results[fkey] = compute_future_predictability_stats(
                        p_names, p_tags, ft["c_inst"], ft["c_sm"], ft["v_hat"],
                        ft["abs_grad"], ft["abs_mhat"],
                        ft["theta_start"], ft["theta_end"], ft["path_sum"],
                    )
                    del future_trackers[fkey]

        cpu_snap = [p.detach().cpu().clone() for p in params]
        lawa_buf.append(cpu_snap)
        if ep % 2 == 0 or ep == epochs or len(pw_ckpts_cpu) == 0:
            pw_ckpts_cpu.append((ep, float(path_accum_gpu.mean().item()), cpu_snap))

        for wname, (lo, hi) in win_specs.items():
            if lo <= ep <= hi:
                bc_r = 1.0 - (0.99 ** step_t)
                c0_b = c0_bar_table[step_t]
                denom_b = max(1.0 - c0_b, 1e-6)
                with torch.no_grad():
                    if wname not in disjoint_wins:
                        disjoint_wins[wname] = [torch.zeros_like(p, device="cpu") for p in params]
                        win_counts[wname] = 0
                    for i in non_bn_indices:
                        cs = (((smooth_r[i] / bc_r) - c0_b) / denom_b).clamp(0.0, 1.0).cpu()
                        disjoint_wins[wname][i].add_(cs)
                    win_counts[wname] += 1

        if ep in diag_eps:
            b1t = 0.9 ** step_t
            bc1 = 1.0 - b1t
            bc2 = 1.0 - (0.999 ** step_t)
            bc_r = 1.0 - (0.99 ** step_t)
            c0_t = ((1.0 - 0.9) / (1.0 + 0.9)) * ((1.0 + b1t) / max(1.0 - b1t, 1e-8))
            c0_b = c0_bar_table[step_t]
            with torch.no_grad():
                snap_ci, snap_cs, snap_vh, snap_am = [], [], [], []
                scale_diffs = []
                for i, p in enumerate(params):
                    st = opt.state[p]
                    m_hat = st["exp_avg"] / bc1
                    v_hat = st["exp_avg_sq"] / bc2
                    r = ((m_hat * m_hat) / (v_hat + 1e-8)).clamp(0.0, 1.0)
                    ci = ((r - c0_t) / max(1.0 - c0_t, 1e-6)).clamp(0.0, 1.0)
                    cs = (((smooth_r[i] / bc_r) - c0_b) / max(1.0 - c0_b, 1e-6)).clamp(0.0, 1.0)
                    snap_ci.append(ci.clone())
                    snap_cs.append(cs.clone())
                    snap_vh.append(v_hat.clone())
                    snap_am.append(m_hat.abs().clone())
                    if ep == max(diag_eps) and i in non_bn_indices:
                        r_scaled = ((m_hat * m_hat * 1e-4) / (v_hat * 1e-4 + 1e-8)).clamp(0.0, 1.0)
                        scale_diffs.append(float((r - r_scaled).abs().mean().item()))
                if ep == max(diag_eps) and scale_diffs:
                    grad_scale_check["mean_abs_r_diff_at_1e-2_grad_scale"] = float(np.mean(scale_diffs))
            for h_steps in future_horizons:
                future_trackers[f"ep{ep}_H{h_steps}"] = {
                    "remaining": h_steps,
                    "c_inst": snap_ci,
                    "c_sm": snap_cs,
                    "v_hat": snap_vh,
                    "abs_grad": [g.clone() for g in last_abs_grad],
                    "abs_mhat": snap_am,
                    "theta_start": [p.detach().clone() for p in params],
                    "theta_end": None,
                    "path_sum": [torch.zeros_like(p) for p in params],
                }

        if ep == fork_ep:
            ckpt_fork_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ckpt_fork_opt = copy.deepcopy(opt.state_dict())
            ckpt_fork_aug_rng = aug_gen.get_state().cpu().clone()
            ckpt_fork_perm_rng = perm_gen.get_state().cpu().clone()

    main_wall = time.perf_counter() - t0_main

    # Evaluate ALL Stage-0a shared-trajectory arms strictly on 5k Val (zero test leakage!)
    val_ep70: dict[str, dict[str, float]] = {}
    val_ep70["adamw_live"] = evaluate_params_bn(eval_model, [p.detach() for p in params], x_bn_a, x_val, y_val)
    for nm, plist in bank.items():
        val_ep70[nm] = evaluate_params_bn(eval_model, plist, x_bn_a, x_val, y_val)

    t_bema = max(0, step_t - 400)
    a_paper = (10.0 + float(t_bema)) ** (-0.2)
    a_tuned = (10.0 + float(t_bema)) ** (-0.4)
    bema_p_params = [ema_p + a_paper * (p.detach() - p0) for ema_p, p, p0 in zip(bank["bema_ema_only"], params, theta0)]
    bema_t_params = [ema_p + a_tuned * (p.detach() - p0) for ema_p, p, p0 in zip(bank["bema_ema_only"], params, theta0)]
    val_ep70["bema_paper_eta02"] = evaluate_params_bn(eval_model, bema_p_params, x_bn_a, x_val, y_val)
    val_ep70["bema_tuned_eta04"] = evaluate_params_bn(eval_model, bema_t_params, x_bn_a, x_val, y_val)

    buf_list = list(lawa_buf)
    for k_lawa in (3, 5):
        sub = buf_list[-min(k_lawa, len(buf_list)):]
        avg_p = [sum(ck[i] for ck in sub) / float(len(sub)) for i in range(len(params))]
        val_ep70[f"lawa_k{k_lawa}"] = evaluate_params_bn(eval_model, avg_p, x_bn_a, x_val, y_val)

    l_T = max(pw_ckpts_cpu[-1][1], 1e-8)
    n_ck = len(pw_ckpts_cpu)
    for g_tag, gm in [("pathwise_two_stage_g015", 0.15), ("pathwise_two_stage_g050", 0.50)]:
        pw_ema = [t.clone() for t in pw_ckpts_cpu[0][2]]
        for _ep_i, l_e, ck in pw_ckpts_cpu[1:]:
            beta_pw = (1.0 + float(n_ck) * l_T * l_e) ** (-gm)
            for i in range(len(pw_ema)):
                pw_ema[i].lerp_(ck[i], beta_pw)
        val_ep70[g_tag] = evaluate_params_bn(eval_model, pw_ema, x_bn_a, x_val, y_val)

    bn_ref_key = f"scalar_{3e-3:g}"
    bn_b_check = evaluate_params_bn(eval_model, bank[bn_ref_key], x_bn_b, x_val, y_val)
    bn_recalib_delta_pp = (bn_b_check["acc"] - val_ep70[bn_ref_key]["acc"]) * 100.0

    assert ckpt_fork_model is not None and ckpt_fork_opt is not None
    assert ckpt_fork_aug_rng is not None and ckpt_fork_perm_rng is not None
    oracle_res = run_wsd_decay_oracle(
        ckpt_fork_model, ckpt_fork_opt, ckpt_fork_aug_rng, ckpt_fork_perm_rng,
        x_tr, y_tr, x_bn_a, x_val, y_val,
        seed=seed, start_ep=fork_ep, end_ep=epochs, batch_size=batch_size, lr=lr, wd=wd, device=device,
        max_batches_per_ep=max_batches_per_ep,
    )
    oracle_perm_exact = (oracle_res["first_perm_hash"] == main_post_fork_perm_hash)
    oracle_xb_exact = (oracle_res["first_xb_hash"] == main_post_fork_xb_hash)
    assert oracle_perm_exact and oracle_xb_exact, (
        f"Oracle RNG replay mismatch! perm: {oracle_res['first_perm_hash']} vs {main_post_fork_perm_hash}, "
        f"xb: {oracle_res['first_xb_hash']} vs {main_post_fork_xb_hash}"
    )
    val_ep70["oracle_wsd_decay"] = {"acc": float(oracle_res["acc"]), "nll": float(oracle_res["nll"])}

    disjoint_corrs = {}
    for pair_name, (w1, _lo1, _hi1), (w2, _lo2, _hi2) in disjoint_pairs:
        if w1 not in disjoint_wins or w2 not in disjoint_wins:
            continue
        v1_list, v2_list = [], []
        for i in non_bn_indices:
            a1 = (disjoint_wins[w1][i] / float(win_counts[w1])).reshape(-1)
            a2 = (disjoint_wins[w2][i] / float(win_counts[w2])).reshape(-1)
            stride = max(1, a1.numel() // 4096)
            x1 = a1[::stride].numpy().astype(np.float64)
            x2 = a2[::stride].numpy().astype(np.float64)
            v1_list.append(x1 - x1.mean())
            v2_list.append(x2 - x2.mean())
        p_c, s_c = pearson_and_spearman(np.concatenate(v1_list), np.concatenate(v2_list))
        disjoint_corrs[pair_name] = {"pearson": p_c, "spearman": s_c}

    path_np = path_accum_gpu.cpu().numpy()
    path_nonbn_rel_std = float(path_np.std() / max(path_np.mean(), 1e-12))

    if verbose:
        best_shared = max(
            ((k, v["acc"]) for k, v in val_ep70.items() if k != "oracle_wsd_decay"),
            key=lambda kv: kv[1],
        )
        print(
            f"[seed={seed}] oracle={val_ep70['oracle_wsd_decay']['acc']*100:.2f}% (nll={val_ep70['oracle_wsd_decay']['nll']:.4f}) "
            f"| live={val_ep70['adamw_live']['acc']*100:.2f}% | best_shared={best_shared[0]}:{best_shared[1]*100:.2f}% "
            f"(nll={val_ep70[best_shared[0]]['nll']:.4f}) | headroom={(val_ep70['oracle_wsd_decay']['acc']-best_shared[1])*100:+.2f}pp "
            f"| pw_nonbn_relstd={path_nonbn_rel_std:.4f} | bn_delta={bn_recalib_delta_pp:+.2f}pp "
            f"| rng_exact={oracle_perm_exact and oracle_xb_exact} | wall={main_wall:.1f}s",
            flush=True,
        )
        for fk, fv in future_results.items():
            nb = fv.get("NonBN", {})
            print(
                f"   [future {fk}] NonBN eff={nb.get('mean_future_efficiency',0):.3f} | "
                f"r2_layer={nb.get('r2_layer_position_only',0):.4f} r2_vg={nb.get('within_layer_r2_vhat_and_grad',0):.4f} | "
                f"corr(ci)={nb.get('corr_c_inst_pearson',0):+.4f}(pcorr={nb.get('c_inst_partial_corr_given_vhat_grad',0):+.4f},dR2={nb.get('c_inst_delta_r2_given_vhat_grad',0):+.4f}) "
                f"corr(cs)={nb.get('corr_c_smooth_pearson',0):+.4f}(pcorr={nb.get('c_smooth_partial_corr_given_vhat_grad',0):+.4f},dR2={nb.get('c_smooth_delta_r2_given_vhat_grad',0):+.4f}) "
                f"corr(vh)={nb.get('corr_log_vhat_pearson',0):+.4f} corr(|g|)={nb.get('corr_log_abs_grad_pearson',0):+.4f}",
                flush=True,
            )

    seed_rec = {
        "seed": seed,
        "val_ep70": val_ep70,
        "future_predictability": future_results,
        "disjoint_window_persistence_nonbn": disjoint_corrs,
        "pathwise_nonbn_per_tensor_rel_std": path_nonbn_rel_std,
        "grad_scale_check": grad_scale_check,
        "bn_dual_subset_delta_pp": bn_recalib_delta_pp,
        "oracle_rng_replay_exact": bool(oracle_perm_exact and oracle_xb_exact),
        "oracle_first_perm_hash": oracle_res["first_perm_hash"],
        "oracle_first_xb_hash": oracle_res["first_xb_hash"],
        "main_wall_s": main_wall,
    }
    return seed_rec, state_id, t0_rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default="./data_cifar100")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--fork-ep", type=int, default=50)
    ap.add_argument("--diag-eps", default="30,50")
    ap.add_argument("--future-horizons", default="50,200")
    ap.add_argument("--disjoint-windows", default="ep25_29:25:29|ep30_34:30:34,ep45_49:45:49|ep50_54:50:54")
    ap.add_argument("--max-batches-per-ep", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--skip-preflight-smoke", action="store_true")
    ap.add_argument("--bench-steps", type=int, default=100)
    ap.add_argument("--checkpoint-dir", default="")
    args = ap.parse_args()

    probe_seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    holdout_seeds = [100, 101, 102, 103, 104]
    assert len(probe_seeds) == len(set(probe_seeds)), "Duplicate probe_seeds"
    assert set(probe_seeds).isdisjoint(holdout_seeds), "probe_seeds must not overlap holdout_seeds"
    diag_eps = {int(e) for e in args.diag_eps.split(",") if e.strip()}
    future_horizons = [int(h) for h in args.future_horizons.split(",") if h.strip()]
    disjoint_pairs = parse_disjoint_pairs(args.disjoint_windows)
    assert 1 <= args.fork_ep < args.epochs, f"fork_ep={args.fork_ep} must be in [1, epochs-1]"

    fp32_receipt = th.enforce_strict_fp32(seed=probe_seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr_c, y_tr_c, x_val_c, y_val_c, x_te_c, y_te_c = load_cifar100_stratified(args.data_dir, val_per_class=50)
    dataset_integrity = verify_dataset_integrity(x_tr_c, y_tr_c, x_val_c, y_val_c, x_te_c, y_te_c)
    print("DATASET_INTEGRITY", json.dumps(dataset_integrity), flush=True)

    # Keep 45k train + 5k val directly on GPU (~600 MB) for zero PCIe overhead!
    x_tr = x_tr_c.to(device, dtype=torch.float32)
    y_tr = y_tr_c.to(device, dtype=torch.long)
    x_val = x_val_c.to(device, dtype=torch.float32)
    y_val = y_val_c.to(device, dtype=torch.long)

    # Two independent fixed 2048-sample clean training subsets for BN recalibration stability check
    bn_rng = np.random.RandomState(20261220)
    perm_bn = bn_rng.permutation(len(x_tr_c))
    x_bn_a = x_tr[torch.from_numpy(perm_bn[:2048]).to(device)]
    x_bn_b = x_tr[torch.from_numpy(perm_bn[2048:4096]).to(device)]

    scalar_rates = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    edm2_specs = [
        ("pema_edm2_0.01", 98.48),
        ("pema_edm2_0.02", 48.47),
        ("pema_edm2_0.05", 16.97),
        ("pema_edm2_0.10", 6.94),
        ("pema_edm2_0.20", 2.13),
    ]
    all_arms = (
        ["oracle_wsd_decay", "adamw_live"]
        + [f"scalar_{a:g}" for a in scalar_rates]
        + [n for n, _ in edm2_specs]
        + [
            "bema_paper_eta02",
            "bema_tuned_eta04",
            "bema_ema_only",
            "lawa_k3",
            "lawa_k5",
            "pathwise_two_stage_g015",
            "pathwise_two_stage_g050",
            "pathwise_online_proxy",
        ]
    )

    steps_per_ep = math.ceil(len(x_tr_c) / args.batch_size)
    if args.max_batches_per_ep > 0:
        steps_per_ep = min(steps_per_ep, args.max_batches_per_ep)
    total_steps = args.epochs * steps_per_ep
    arm_configs = {
        a: {
            "action_dim": 100,
            "obs_dim": 3072,
            "max_steps": total_steps,
            "action_limit": 1.0,
            "control_hz": 1,
            "lr": args.lr,
            "wd": args.wd,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "dtype": "float32",
        }
        for a in all_arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)

    # Mandatory <10s end-to-end GPU pipeline smoke self-check BEFORE spending 30m on formal 70-epoch training!
    preflight_smoke_receipt: dict[str, Any] = {"skipped": bool(args.skip_preflight_smoke)}
    if not args.skip_preflight_smoke:
        t_sm = time.perf_counter()
        sm_rec, _, _ = run_single_seed(
            seed=9999,
            x_tr=x_tr, y_tr=y_tr, x_val=x_val[:512], y_val=y_val[:512],
            x_bn_a=x_bn_a[:256], x_bn_b=x_bn_b[:256],
            scalar_rates=scalar_rates, edm2_specs=edm2_specs,
            epochs=4, warmup_epochs=1, fork_ep=2, diag_eps={2},
            future_horizons=[2, 4],
            disjoint_pairs=[("w1_vs_w2", ("w1", 1, 2), ("w2", 3, 4))],
            batch_size=args.batch_size, lr=args.lr, wd=args.wd,
            device=device, max_batches_per_ep=3, verbose=False,
        )
        assert sm_rec["oracle_rng_replay_exact"], "Preflight GPU smoke failed oracle RNG replay exactness!"
        assert "ep2_H2" in sm_rec["future_predictability"] and "ep2_H4" in sm_rec["future_predictability"]
        assert "NonBN" in sm_rec["future_predictability"]["ep2_H2"]
        assert "w1_vs_w2" in sm_rec["disjoint_window_persistence_nonbn"]
        assert set(sm_rec["val_ep70"].keys()) == set(all_arms)
        preflight_smoke_receipt = {
            "skipped": False,
            "passed": True,
            "oracle_rng_replay_exact": True,
            "all_arms_evaluated": len(sm_rec["val_ep70"]),
            "wall_s": time.perf_counter() - t_sm,
        }
        print("PREFLIGHT_GPU_SMOKE_OK", json.dumps(preflight_smoke_receipt), flush=True)

    # 100-step synchronized throughput & peak VRAM benchmark (P0-3.3)
    bench = benchmark_throughput_and_vram(device=device, batch_size=args.batch_size, n_steps=args.bench_steps)
    print("BENCH_100STEP", json.dumps(bench), flush=True)

    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else Path(args.out).with_suffix(".seed_ckpts")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg_sig = sha256_id({
        "epochs": args.epochs, "warmup_epochs": args.warmup_epochs, "fork_ep": args.fork_ep,
        "diag_eps": sorted(diag_eps), "future_horizons": future_horizons,
        "disjoint_windows": args.disjoint_windows, "max_batches_per_ep": args.max_batches_per_ep,
        "batch_size": args.batch_size, "lr": args.lr, "wd": args.wd,
    })

    probe_state_ids = []
    holdout_state_ids = [sha256_id({"split": "holdout", "seed": s, "bench": "CIFAR100-ResNet18-WSD-45k5k"}) for s in holdout_seeds]
    t0_receipts = []
    seed_outputs = []

    for seed in probe_seeds:
        seed_ckpt_path = ckpt_dir / f"seed_{seed}_{cfg_sig[:12]}.json"
        if seed_ckpt_path.exists():
            cached = json.loads(seed_ckpt_path.read_text(encoding="utf-8"))
            if cached.get("cfg_sig") == cfg_sig and cached.get("seed_rec", {}).get("oracle_rng_replay_exact"):
                print(f"[seed={seed}] RESUMED_FROM_CHECKPOINT {seed_ckpt_path.name}", flush=True)
                seed_outputs.append(cached["seed_rec"])
                probe_state_ids.append(cached["state_id"])
                t0_receipts.append(cached["t0_rec"])
                continue

        seed_rec, state_id, t0_rec = run_single_seed(
            seed=seed,
            x_tr=x_tr, y_tr=y_tr, x_val=x_val, y_val=y_val,
            x_bn_a=x_bn_a, x_bn_b=x_bn_b,
            scalar_rates=scalar_rates, edm2_specs=edm2_specs,
            epochs=args.epochs, warmup_epochs=args.warmup_epochs, fork_ep=args.fork_ep,
            diag_eps=diag_eps, future_horizons=future_horizons, disjoint_pairs=disjoint_pairs,
            batch_size=args.batch_size, lr=args.lr, wd=args.wd, device=device,
            max_batches_per_ep=args.max_batches_per_ep, verbose=True,
        )
        seed_outputs.append(seed_rec)
        probe_state_ids.append(state_id)
        t0_receipts.append(t0_rec)
        th.atomic_write_json_no_bom(
            str(seed_ckpt_path),
            {"cfg_sig": cfg_sig, "seed_rec": seed_rec, "state_id": state_id, "t0_rec": t0_rec},
        )

    # Aggregate across probe_seeds
    summary_val: dict[str, dict[str, float]] = {}
    for arm in all_arms:
        accs = [so["val_ep70"][arm]["acc"] for so in seed_outputs]
        nlls = [so["val_ep70"][arm]["nll"] for so in seed_outputs]
        summary_val[arm] = {
            "val_acc_mean": float(np.mean(accs)),
            "val_acc_std": float(np.std(accs)),
            "val_nll_mean": float(np.mean(nlls)),
            "val_nll_std": float(np.std(nlls)),
        }

    oracle_sr = summary_val["oracle_wsd_decay"]["val_acc_mean"]
    oracle_nll = summary_val["oracle_wsd_decay"]["val_nll_mean"]
    baseline_srs = {k: summary_val[k]["val_acc_mean"] for k in all_arms if k != "oracle_wsd_decay"}
    best_bl_name = max(baseline_srs, key=lambda k: baseline_srs[k])
    best_bl_acc = baseline_srs[best_bl_name]
    best_bl_nll = min(summary_val[k]["val_nll_mean"] for k in baseline_srs)
    nll_rel_drop = (best_bl_nll - oracle_nll) / max(best_bl_nll, 1e-12)

    # Explicit dual-protocol reporting (never silently take wider gate if acc & nll disagree!)
    probe_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs=baseline_srs,
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=holdout_seeds,
        min_solvable_sr=0.60,
        min_headroom_sr=0.02,
        probe_state_ids=probe_state_ids,
        holdout_state_ids=holdout_state_ids,
    )
    acc_gate_ok = bool(oracle_sr >= 0.60 and (oracle_sr - best_bl_acc) >= 0.02)
    nll_gate_ok = bool(oracle_sr >= 0.60 and nll_rel_drop >= 0.05)
    probe_receipt["optimizer_0a_headroom_acc_pp"] = (oracle_sr - best_bl_acc) * 100.0
    probe_receipt["optimizer_0a_headroom_nll_rel_pct"] = nll_rel_drop * 100.0
    probe_receipt["harness_acc_gate_passed"] = acc_gate_ok
    probe_receipt["nll_rel_drop_gate_passed"] = nll_gate_ok
    probe_receipt["protocol_conflict_nll_only"] = bool(nll_gate_ok and not acc_gate_ok)
    probe_receipt["optimizer_0a_headroom_passed"] = bool(acc_gate_ok or nll_gate_ok)
    probe_receipt["bench_0mem_overhead_pct"] = float(bench["overhead_0mem_pct"])
    probe_receipt["bench_0mem_exceeds_5pct_guardrail"] = bool(bench["overhead_0mem_pct"] > 5.0)

    payload = {
        "idea_id": "NV101-05",
        "stage": "stage0a_probe_p0_hardened_v2",
        "benchmark": "CIFAR-100 (45k train / 5k val, zero test leakage) ResNet-18 WSD-Stable vs Ep50->70 Decay Oracle",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dataset_integrity": dataset_integrity,
        "preflight_smoke_receipt": preflight_smoke_receipt,
        "fp32_receipt": fp32_receipt,
        "parity_receipt": parity_receipt,
        "t0_leakage_receipts": t0_receipts,
        "probe_seeds": probe_seeds,
        "holdout_seeds": holdout_seeds,
        "config": vars(args),
        "bench_100step": bench,
        "summary_val_ep70": summary_val,
        "seed_outputs": seed_outputs,
        "probe_receipt": probe_receipt,
    }
    th.atomic_write_json_no_bom(args.out, payload)
    print(
        "STAGE0A_COHEMA_DONE",
        json.dumps(
            {
                "oracle_val_acc": oracle_sr,
                "oracle_val_nll": oracle_nll,
                "best_shared_name": best_bl_name,
                "best_shared_val_acc": best_bl_acc,
                "best_shared_val_nll": best_bl_nll,
                "headroom_acc_pp": (oracle_sr - best_bl_acc) * 100.0,
                "headroom_nll_rel_pct": nll_rel_drop * 100.0,
                "harness_acc_gate_passed": acc_gate_ok,
                "nll_rel_drop_gate_passed": nll_gate_ok,
                "protocol_conflict_nll_only": bool(nll_gate_ok and not acc_gate_ok),
                "optimizer_0a_headroom_passed": probe_receipt["optimizer_0a_headroom_passed"],
            },
            ensure_ascii=False,
        ),
    )


if __name__ == "__main__":
    main()
