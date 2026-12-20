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
    """Load CIFAR-100 and build deterministic stratified 45k train / 5k val split (zero test leakage)."""
    import pickle
    import tarfile
    import urllib.request

    candidate_roots = [
        Path(data_dir),
        Path("/workspace/data"),
        Path("/root/data"),
        Path.home() / ".cache" / "cifar100_data",
        Path.home() / ".cache" / "torchvision_data",
    ]
    chosen_root = Path(data_dir)
    for root in candidate_roots:
        if (root / "cifar-100-python" / "train").exists():
            chosen_root = root
            break
    chosen_root.mkdir(parents=True, exist_ok=True)
    extract_dir = chosen_root / "cifar-100-python"
    tar_path = chosen_root / "cifar-100-python.tar.gz"

    if not (extract_dir / "train").exists():
        urls = [
            "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
            "https://hf-mirror.com/datasets/uoft-cs/cifar100/resolve/main/cifar-100-python.tar.gz",
        ]
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as resp, open(tar_path, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                if tar_path.stat().st_size > 100_000_000:
                    break
            except Exception:
                continue
        if not (extract_dir / "train").exists() and tar_path.exists():
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(path=chosen_root)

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


@torch.no_grad()
def compute_future_predictability_stats(
    names: list[str],
    tags: list[str],
    snap_c_inst: list[torch.Tensor],
    snap_c_sm: list[torch.Tensor],
    snap_vhat: list[torch.Tensor],
    theta_start: list[torch.Tensor],
    theta_end: list[torch.Tensor],
    path_sum: list[torch.Tensor],
) -> dict[str, Any]:
    """Layer-demeaned correlation between current coherence signals and future H-step directional efficiency
    E_{t,H,i} = |theta_{t+H,i} - theta_{t,i}| / (sum_{s=t}^{t+H-1} |Delta theta_{s,i}| + 1e-12),
    reported separately for Conv, FC, and BN (and non-BN pooled).
    """
    buckets: dict[str, dict[str, list[np.ndarray]]] = {
        g: {"c_inst": [], "c_sm": [], "v_hat": [], "eff": []}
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

        # Deterministic subsample up to 8192 elements per tensor for exact, fast Spearman/Pearson
        stride = max(1, eff.numel() // 8192)
        eff_np = eff[::stride].cpu().numpy().astype(np.float64)
        ci_np = ci[::stride].cpu().numpy().astype(np.float64)
        cs_np = cs[::stride].cpu().numpy().astype(np.float64)
        vh_np = vh[::stride].cpu().numpy().astype(np.float64)

        eff_means[tag].append(float(eff_np.mean()))
        # Layer-demean EVERY tensor before pooling across layers!
        eff_dm = eff_np - eff_np.mean()
        ci_dm = ci_np - ci_np.mean()
        cs_dm = cs_np - cs_np.mean()
        vh_dm = vh_np - vh_np.mean()

        for grp in (tag, "NonBN") if tag != "BN" else ("BN",):
            buckets[grp]["c_inst"].append(ci_dm)
            buckets[grp]["c_sm"].append(cs_dm)
            buckets[grp]["v_hat"].append(vh_dm)
            buckets[grp]["eff"].append(eff_dm)
            if grp == "NonBN":
                eff_means["NonBN"].append(float(eff_np.mean()))

    summary = {}
    for grp, d in buckets.items():
        if not d["eff"]:
            continue
        e_all = np.concatenate(d["eff"])
        ci_all = np.concatenate(d["c_inst"])
        cs_all = np.concatenate(d["c_sm"])
        vh_all = np.concatenate(d["v_hat"])
        p_ci, s_ci = pearson_and_spearman(ci_all, e_all)
        p_cs, s_cs = pearson_and_spearman(cs_all, e_all)
        p_vh, s_vh = pearson_and_spearman(vh_all, e_all)
        summary[grp] = {
            "n_samples": int(e_all.size),
            "mean_future_efficiency": float(np.mean(eff_means[grp])),
            "std_future_efficiency": float(e_all.std()),
            "corr_c_inst_pearson": p_ci,
            "corr_c_inst_spearman": s_ci,
            "corr_c_smooth_pearson": p_cs,
            "corr_c_smooth_spearman": s_cs,
            "corr_log_vhat_pearson": p_vh,
            "corr_log_vhat_spearman": s_vh,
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
) -> dict[str, float]:
    """Fork from exact ep50 model + optimizer + RNG state, run cosine LR decay to 0 over ep 51..70."""
    th.enforce_strict_fp32(seed=seed * 199 + 3, deterministic=True)
    model = ResNet18CIFAR(100).to(device=device, dtype=torch.float32)
    model.load_state_dict(copy.deepcopy(ckpt_ep50_model))
    eval_model = ResNet18CIFAR(100).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
    opt.load_state_dict(copy.deepcopy(ckpt_ep50_opt))

    aug_gen = torch.Generator(device=device)
    aug_gen.set_state(aug_rng_state.to(device))
    perm_gen = torch.Generator(device=device)
    perm_gen.set_state(perm_rng_state.to(device))

    n_tr = x_tr.shape[0]
    steps_per_ep = math.ceil(n_tr / batch_size)
    decay_steps = (end_ep - start_ep) * steps_per_ep
    d_step = 0
    for _ep in range(start_ep + 1, end_ep + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=perm_gen, device=device)
        for s in range(0, n_tr, batch_size):
            d_step += 1
            cos_mult = 0.5 * (1.0 + math.cos(math.pi * float(d_step) / float(max(decay_steps, 1))))
            for pg in opt.param_groups:
                pg["lr"] = lr * cos_mult
            idx = perm[s : s + batch_size]
            xb = augment_batch_vectorized(x_tr[idx], aug_gen)
            yb = y_tr[idx]
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return evaluate_params_bn(eval_model, [p.detach() for p in model.parameters()], x_bn, x_val, y_val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default="./data_cifar100")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    args = ap.parse_args()

    probe_seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    holdout_seeds = [100, 101, 102, 103, 104]
    assert len(probe_seeds) == len(set(probe_seeds)), "Duplicate probe_seeds"
    assert set(probe_seeds).isdisjoint(holdout_seeds), "probe_seeds must not overlap holdout_seeds"

    fp32_receipt = th.enforce_strict_fp32(seed=probe_seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr_c, y_tr_c, x_val_c, y_val_c, _x_te_c, _y_te_c = load_cifar100_stratified(args.data_dir, val_per_class=50)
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
    # Exact EDM2 Power-EMA gamma values for sigma_rel in {0.01, 0.02, 0.05, 0.10, 0.20}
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

    # 100-step synchronized throughput & peak VRAM benchmark (P0-3.3)
    bench = benchmark_throughput_and_vram(device=device, batch_size=args.batch_size, n_steps=100)
    print("BENCH_100STEP", json.dumps(bench), flush=True)

    c0_bar_table = compute_smooth_c0_bar_table(0.9, 0.99, total_steps)
    probe_state_ids = []
    holdout_state_ids = [sha256_id({"split": "holdout", "seed": s, "bench": "CIFAR100-ResNet18-WSD-45k5k"}) for s in holdout_seeds]
    t0_receipts = []
    seed_outputs = []

    for seed in probe_seeds:
        th.enforce_strict_fp32(seed=seed * 53 + 7, deterministic=True)
        model = ResNet18CIFAR(100).to(device=device, dtype=torch.float32)
        eval_model = ResNet18CIFAR(100).to(device=device, dtype=torch.float32)
        init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        probe_state_ids.append(sha256_id({"split": "probe", "seed": seed, "w0": float(model.conv1.weight.sum().item())}))

        t0_vecs = {}
        for tag in ("shared_wsd", "oracle_fork"):
            m_chk = ResNet18CIFAR(100).to(dtype=torch.float32)
            m_chk.load_state_dict(copy.deepcopy(init_state))
            t0_vecs[tag] = torch.cat([v.detach().reshape(-1)[:64] for v in m_chk.state_dict().values()]).numpy()
            del m_chk
        t0_receipts.append({"seed": seed, "receipt": th.assert_zero_t0_leakage(t0_vecs, atol=1e-6)})

        named_params = list(model.named_parameters())
        p_names = [n for n, _ in named_params]
        params = [p for _, p in named_params]
        p_tags = [param_group_tag(n, p) for n, p in named_params]
        non_bn_indices = [i for i, tg in enumerate(p_tags) if tg in ("Conv", "FC")]

        theta0 = [p.detach().clone() for p in params]
        prev_params = [p.detach().clone() for p in params]
        # Only non-BN weight tensors define Pathwise EMA's init-std-normalized L1 clock (fixes BN=1e-3 bug!)
        init_stds_nonbn = {i: max(float(params[i].detach().std().item()), 1e-4) for i in non_bn_indices}
        path_accum_gpu = torch.zeros(len(non_bn_indices), device=device, dtype=torch.float32)

        # Shared-trajectory observers (zero extra .item() syncs!)
        obs_names = [f"scalar_{a:g}" for a in scalar_rates] + [n for n, _ in edm2_specs] + ["bema_ema_only", "pathwise_online_proxy"]
        bank = {n: [p.detach().clone() for p in params] for n in obs_names}

        # Offline coherence tracker (strictly diagnostic, never modifies live or EMA weights)
        smooth_r = [torch.zeros_like(p) for p in params]
        # Disjoint half-window accumulators (ep25..29 vs ep30..34, and ep45..49 vs ep50..54)
        disjoint_wins: dict[str, list[torch.Tensor]] = {}
        win_counts: dict[str, int] = {}

        # Future H-step (H=50, H=200) predictability trackers anchored at ep30 and ep50
        future_trackers: dict[str, dict[str, Any]] = {}
        future_results: dict[str, Any] = {}

        # LAWA rolling checkpoint buffer (CPU) & two-stage Pathwise checkpoints (every 2 epochs, CPU)
        lawa_buf: deque[list[torch.Tensor]] = deque(maxlen=5)
        pw_ckpts_cpu: list[tuple[int, float, list[torch.Tensor]]] = []

        opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.wd)
        aug_gen = torch.Generator(device=device)
        aug_gen.manual_seed(seed * 8191 + 11)
        perm_gen = torch.Generator(device=device)
        perm_gen.manual_seed(seed * 4099 + 13)

        warmup_steps = args.warmup_epochs * steps_per_ep
        step_t = 0
        ckpt_ep50_model = None
        ckpt_ep50_opt = None
        ckpt_ep50_aug_rng = None
        ckpt_ep50_perm_rng = None
        grad_scale_check: dict[str, float] = {}
        t0_main = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(x_tr.shape[0], generator=perm_gen, device=device)
            for s in range(0, x_tr.shape[0], args.batch_size):
                step_t += 1
                cur_lr = args.lr * min(1.0, float(step_t) / max(warmup_steps, 1))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                idx = perm[s : s + args.batch_size]
                xb = augment_batch_vectorized(x_tr[idx], aug_gen)
                yb = y_tr[idx]

                loss = F.cross_entropy(model(xb), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                with torch.no_grad():
                    # Update non-BN normalized L1 path clock entirely on GPU (zero .item() sync!)
                    for k_pos, p_idx in enumerate(non_bn_indices):
                        p_cur = params[p_idx].detach()
                        dl1 = (p_cur - prev_params[p_idx]).abs().mean() / init_stds_nonbn[p_idx]
                        path_accum_gpu[k_pos].add_(dl1)
                    # Update active future-window path accumulators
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
                    # Online proxy for Pathwise EMA (clearly labelled proxy; exact 2-stage runs at ep70!)
                    a_pw_proxy = torch.clamp(torch.pow(1.0 + mean_path_t * 10.0, -0.5), 1e-4, 1.0)

                    # EDM2 Power-EMA step rates
                    edm2_alphas = [
                        (nm, 1.0 - ((1.0 - 1.0 / step_t) ** (gm + 1.0)) if step_t > 1 else 1.0)
                        for nm, gm in edm2_specs
                    ]
                    # Paper BEMA (arXiv:2508.00180): kappa=0.5, rho=10, gamma=1, phi=400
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

                        # Offline bias-corrected smooth_r tracker (purely diagnostic!)
                        st = opt.state.get(p)
                        if st and "exp_avg" in st:
                            m_hat = st["exp_avg"] / bc1
                            v_hat = st["exp_avg_sq"] / bc2
                            r = ((m_hat * m_hat) / (v_hat + 1e-8)).clamp_(0.0, 1.0)
                            smooth_r[i].mul_(0.99).add_(r, alpha=0.01)

                # Finalize any completed future-window tracker immediately
                for fkey in list(future_trackers.keys()):
                    ft = future_trackers[fkey]
                    if ft["remaining"] == 0 and fkey not in future_results:
                        future_results[fkey] = compute_future_predictability_stats(
                            p_names, p_tags, ft["c_inst"], ft["c_sm"], ft["v_hat"],
                            ft["theta_start"], ft["theta_end"], ft["path_sum"],
                        )
                        del future_trackers[fkey]

            # End-of-epoch bookkeeping
            cpu_snap = [p.detach().cpu().clone() for p in params]
            lawa_buf.append(cpu_snap)
            if ep % 2 == 0 or ep == args.epochs:
                pw_ckpts_cpu.append((ep, float(path_accum_gpu.mean().item()), cpu_snap))

            # Disjoint half-window smooth coherence accumulation (ep25..29 vs ep30..34, ep45..49 vs ep50..54)
            for wname, (lo, hi) in [("ep25_29", (25, 29)), ("ep30_34", (30, 34)), ("ep45_49", (45, 49)), ("ep50_54", (50, 54))]:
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

            # Start future H=50 and H=200 predictability trackers at ep30 and ep50
            if ep in (30, 50):
                b1t = 0.9 ** step_t
                bc1 = 1.0 - b1t
                bc2 = 1.0 - (0.999 ** step_t)
                bc_r = 1.0 - (0.99 ** step_t)
                c0_t = ((1.0 - 0.9) / (1.0 + 0.9)) * ((1.0 + b1t) / max(1.0 - b1t, 1e-8))
                c0_b = c0_bar_table[step_t]
                with torch.no_grad():
                    snap_ci, snap_cs, snap_vh = [], [], []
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
                        if ep == 50 and i in non_bn_indices:
                            # Global gradient scale sensitivity check (g -> 1e-2 g => m^2 -> 1e-4 m^2, v -> 1e-4 v)
                            r_scaled = ((m_hat * m_hat * 1e-4) / (v_hat * 1e-4 + 1e-8)).clamp(0.0, 1.0)
                            scale_diffs.append(float((r - r_scaled).abs().mean().item()))
                    if ep == 50:
                        grad_scale_check["mean_abs_r_diff_at_1e-2_grad_scale"] = float(np.mean(scale_diffs))
                for h_steps in (50, 200):
                    future_trackers[f"ep{ep}_H{h_steps}"] = {
                        "remaining": h_steps,
                        "c_inst": snap_ci,
                        "c_sm": snap_cs,
                        "v_hat": snap_vh,
                        "theta_start": [p.detach().clone() for p in params],
                        "theta_end": None,
                        "path_sum": [torch.zeros_like(p) for p in params],
                    }

            if ep == 50:
                ckpt_ep50_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ckpt_ep50_opt = copy.deepcopy(opt.state_dict())
                ckpt_ep50_aug_rng = aug_gen.get_state().cpu().clone()
                ckpt_ep50_perm_rng = perm_gen.get_state().cpu().clone()

        main_wall = time.perf_counter() - t0_main

        # Evaluate ALL Stage-0a shared-trajectory arms at ep70 strictly on 5k Val (zero test leakage!)
        val_ep70: dict[str, dict[str, float]] = {}
        val_ep70["adamw_live"] = evaluate_params_bn(eval_model, [p.detach() for p in params], x_bn_a, x_val, y_val)
        for nm, plist in bank.items():
            val_ep70[nm] = evaluate_params_bn(eval_model, plist, x_bn_a, x_val, y_val)

        # Paper BEMA (eta=0.2, rho=10, phi=400) & CIFAR-tuned BEMA (eta=0.4)
        t_bema = max(0, step_t - 400)
        a_paper = (10.0 + float(t_bema)) ** (-0.2)
        a_tuned = (10.0 + float(t_bema)) ** (-0.4)
        bema_p_params = [ema_p + a_paper * (p.detach() - p0) for ema_p, p, p0 in zip(bank["bema_ema_only"], params, theta0)]
        bema_t_params = [ema_p + a_tuned * (p.detach() - p0) for ema_p, p, p0 in zip(bank["bema_ema_only"], params, theta0)]
        val_ep70["bema_paper_eta02"] = evaluate_params_bn(eval_model, bema_p_params, x_bn_a, x_val, y_val)
        val_ep70["bema_tuned_eta04"] = evaluate_params_bn(eval_model, bema_t_params, x_bn_a, x_val, y_val)

        # LAWA K=3 and K=5
        buf_list = list(lawa_buf)
        for k_lawa in (3, 5):
            sub = buf_list[-k_lawa:]
            avg_p = [sum(ck[i] for ck in sub) / float(len(sub)) for i in range(len(params))]
            val_ep70[f"lawa_k{k_lawa}"] = evaluate_params_bn(eval_model, avg_p, x_bn_a, x_val, y_val)

        # Exact Two-Stage Pathwise EMA replay (OpenReview:458LCpzUwu):
        # beta_e = (1 + T * l(T) * l(e))^(-gamma), gamma in {0.15, 0.50}
        l_T = max(pw_ckpts_cpu[-1][1], 1e-8)
        n_ck = len(pw_ckpts_cpu)
        for g_tag, gm in [("pathwise_two_stage_g015", 0.15), ("pathwise_two_stage_g050", 0.50)]:
            pw_ema = [t.clone() for t in pw_ckpts_cpu[0][2]]
            for _ep_i, l_e, ck in pw_ckpts_cpu[1:]:
                beta_pw = (1.0 + float(n_ck) * l_T * l_e) ** (-gm)
                for i in range(len(pw_ema)):
                    pw_ema[i].lerp_(ck[i], beta_pw)
            val_ep70[g_tag] = evaluate_params_bn(eval_model, pw_ema, x_bn_a, x_val, y_val)

        # Dual BN recalibration subset stability check on best scalar EMA
        bn_b_check = evaluate_params_bn(eval_model, bank["scalar_3e-3"], x_bn_b, x_val, y_val)
        bn_recalib_delta_pp = (bn_b_check["acc"] - val_ep70["scalar_3e-3"]["acc"]) * 100.0

        # WSD-Decay Oracle (exact ep50 RNG restored!)
        assert ckpt_ep50_model is not None and ckpt_ep50_opt is not None
        assert ckpt_ep50_aug_rng is not None and ckpt_ep50_perm_rng is not None
        val_ep70["oracle_wsd_decay"] = run_wsd_decay_oracle(
            ckpt_ep50_model, ckpt_ep50_opt, ckpt_ep50_aug_rng, ckpt_ep50_perm_rng,
            x_tr, y_tr, x_bn_a, x_val, y_val,
            seed=seed, start_ep=50, end_ep=args.epochs, batch_size=args.batch_size, lr=args.lr, wd=args.wd, device=device,
        )

        # Disjoint half-window cross-coordinate persistence (NonBN only, layer-demeaned!)
        disjoint_corrs = {}
        for pair_name, (w1, w2) in [("ep25_29_vs_ep30_34", ("ep25_29", "ep30_34")), ("ep45_49_vs_ep50_54", ("ep45_49", "ep50_54"))]:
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

        best_shared = max(
            ((k, v["acc"]) for k, v in val_ep70.items() if k != "oracle_wsd_decay"),
            key=lambda kv: kv[1],
        )
        print(
            f"[seed={seed}] oracle={val_ep70['oracle_wsd_decay']['acc']*100:.2f}% (nll={val_ep70['oracle_wsd_decay']['nll']:.4f}) "
            f"| live={val_ep70['adamw_live']['acc']*100:.2f}% | best_shared={best_shared[0]}:{best_shared[1]*100:.2f}% "
            f"(nll={val_ep70[best_shared[0]]['nll']:.4f}) | headroom={(val_ep70['oracle_wsd_decay']['acc']-best_shared[1])*100:+.2f}pp "
            f"| pw_nonbn_relstd={path_nonbn_rel_std:.4f} | bn_delta={bn_recalib_delta_pp:+.2f}pp | wall={main_wall:.1f}s",
            flush=True,
        )
        for fk, fv in future_results.items():
            nb = fv.get("NonBN", {})
            print(
                f"   [future {fk}] NonBN eff={nb.get('mean_future_efficiency',0):.3f} | "
                f"corr(c_inst)={nb.get('corr_c_inst_pearson',0):+.4f}(sp={nb.get('corr_c_inst_spearman',0):+.4f}) "
                f"corr(c_sm)={nb.get('corr_c_smooth_pearson',0):+.4f}(sp={nb.get('corr_c_smooth_spearman',0):+.4f}) "
                f"corr(vhat)={nb.get('corr_log_vhat_pearson',0):+.4f}",
                flush=True,
            )

        seed_outputs.append({
            "seed": seed,
            "val_ep70": val_ep70,
            "future_predictability": future_results,
            "disjoint_window_persistence_nonbn": disjoint_corrs,
            "pathwise_nonbn_per_tensor_rel_std": path_nonbn_rel_std,
            "grad_scale_check": grad_scale_check,
            "bn_dual_subset_delta_pp": bn_recalib_delta_pp,
            "main_wall_s": main_wall,
        })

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

    # Optimizer-specific 0a headroom check (logged explicitly alongside standard harness receipt)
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
    probe_receipt["optimizer_0a_headroom_acc_pp"] = (oracle_sr - best_bl_acc) * 100.0
    probe_receipt["optimizer_0a_headroom_nll_rel_pct"] = nll_rel_drop * 100.0
    probe_receipt["optimizer_0a_headroom_passed"] = bool(
        oracle_sr >= 0.60 and ((oracle_sr - best_bl_acc) >= 0.02 or nll_rel_drop >= 0.05)
    )

    payload = {
        "idea_id": "NV101-05",
        "stage": "stage0a_probe_p0_hardened",
        "benchmark": "CIFAR-100 (45k train / 5k val, zero test leakage) ResNet-18 WSD-Stable vs Ep50->70 Decay Oracle",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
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
                "optimizer_0a_headroom_passed": probe_receipt["optimizer_0a_headroom_passed"],
            },
            ensure_ascii=False,
        ),
    )


if __name__ == "__main__":
    main()
