"""Stage-0a Part 2: Real ResNet-9 CIFAR-10 & CIFAR-10-LT (rho=10, 20) Empirical Proof.

Validates ALL Stage-0a hypotheses & hard stop gates on real deep networks (strict FP32):
  1. Official unstratified 50% Rand-LDS (dattri L246) vs exact Class-Stratified CS-LDS
     (M_sub=64 unstratified + M_sub=64 stratified retrains per suite) + Vary et al.
     (2611.19451) 2-seed Corrected-LDS & CR-Corrected-LDS.
  2. Zero-retrain CR-LDS(2) & CR-LDS(C) fidelity to true CS-LDS (Spearman r >= 0.90, MAE < 1.5 pp).
  3. G27 null calibration ([-2%, +2%]) & G37 twin-split calibration (within 2 SE).
  4. 0-Bit Class-Indicator & 0-Feat Class-Residual shortcut + imbalance majority/minority
     rank inversion on CIFAR-10-LT (rho=10, 20).
  5. Zero-hyperparameter, G29 test-label-free SED-GradDot vs full Hessian-free Veto-1
     (GradDot, GradCos, RelatIF, GlobalCenter-GradDot, ClassMeanSub-GradDot, UnsupSVD-GradDot).
  6. Zero-hyperparameter Post-SED-TRAK & Pre-SED-TRAK (identical total sketch dim d_proj)
     vs 7-point isotropic TRAK sweep (incl. oracle g*), CC-TRAK, UnsupSVD-TRAK, and EK-FAC.
  7. Downstream CM-TopK Counterfactual Removal (actual retrain after removing Top-k vs
     uniform random-k QLD RawDrop vs exact Class-Matched random-k CM-TopK Excess)
     and 10% Mislabeled Data Detection AUROC (vs Train-Loss).

Strict torch.float32 (allow_tf32=False, cudnn.allow_tf32=False), same-GPU all-arm parity.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.func import functional_call, grad, vmap
from torchvision import datasets

import sed_tda_core as core
from sed_tda_core import tier1_harness  # noqa: F401
from run_stage0a_dattri_audit import SparseJLProjector


# ---------------------------------------------------------------------------
# Official TRAK / DavidNet ResNet-9 (~6.57M params, strict FP32)
# ---------------------------------------------------------------------------
class Mul(nn.Module):
    def __init__(self, weight: float):
        super().__init__()
        self.weight = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class Residual(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.module(x)


def conv_bn(c_in: int, c_out: int, kernel_size: int = 3, stride: int = 1, padding: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class TRAKResNet9(nn.Module):
    """Standard TRAK CIFAR ResNet-9 (~6.57M params), strict FP32."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 64, kernel_size=3, stride=1, padding=1),
            conv_bn(64, 128, kernel_size=5, stride=2, padding=2),
            Residual(nn.Sequential(conv_bn(128, 128), conv_bn(128, 128))),
            conv_bn(128, 256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2),
            Residual(nn.Sequential(conv_bn(256, 256), conv_bn(256, 256))),
            conv_bn(256, 128, kernel_size=3, stride=1, padding=0),
            nn.AdaptiveMaxPool2d((1, 1)),
            nn.Flatten(),
        )
        self.fc = nn.Linear(128, num_classes, bias=True)
        self.mul = Mul(0.2)

    def penultimate(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mul(self.fc(self.features(x)))


# ---------------------------------------------------------------------------
# GPU-Resident CIFAR-10 / CIFAR-10-LT Data Loader & Fast Strict-FP32 Trainer
# ---------------------------------------------------------------------------
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.1999)


def load_cifar10_tensors(data_root: Path) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ds_tr = datasets.CIFAR10(str(data_root), train=True, download=True)
    ds_te = datasets.CIFAR10(str(data_root), train=False, download=True)

    mean = torch.tensor(CIFAR10_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, dtype=torch.float32).view(1, 3, 1, 1)

    X_tr = torch.from_numpy(ds_tr.data).permute(0, 3, 1, 2).to(torch.float32) / 255.0
    X_tr = (X_tr - mean) / std
    y_tr = torch.tensor(ds_tr.targets, dtype=torch.long)

    X_te = torch.from_numpy(ds_te.data).permute(0, 3, 1, 2).to(torch.float32) / 255.0
    X_te = (X_te - mean) / std
    y_te = torch.tensor(ds_te.targets, dtype=torch.long)
    return X_tr, y_tr, X_te, y_te


def build_cifar_suite(
    X_tr_all: torch.Tensor,
    y_tr_all: torch.Tensor,
    X_te_all: torch.Tensor,
    y_te_all: torch.Tensor,
    suite_name: str,
    n_test_per_class: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build deterministic CIFAR-10 balanced or exponential Long-Tail (rho=10, 20) split."""
    rng = np.random.default_rng(seed)
    num_classes = 10
    if suite_name == "cifar10_balanced":
        per_class = [1000] * num_classes
    elif suite_name == "cifar10_lt_rho10":
        # Exponential decay from N_0=2000 to N_9=200 (rho=10)
        per_class = [int(round(2000.0 * (0.1 ** (c / 9.0)))) for c in range(num_classes)]
    elif suite_name == "cifar10_lt_rho20":
        # Exponential decay from N_0=2000 to N_9=100 (rho=20)
        per_class = [int(round(2000.0 * (0.05 ** (c / 9.0)))) for c in range(num_classes)]
    else:
        raise ValueError(f"Unknown suite: {suite_name}")

    tr_indices = []
    for c in range(num_classes):
        idx_c = np.where(y_tr_all.numpy() == c)[0]
        chosen = rng.choice(idx_c, size=per_class[c], replace=False)
        tr_indices.append(chosen)
    tr_idx = np.concatenate(tr_indices)
    rng.shuffle(tr_idx)

    te_indices = []
    for c in range(num_classes):
        idx_c = np.where(y_te_all.numpy() == c)[0]
        chosen = rng.choice(idx_c, size=n_test_per_class, replace=False)
        te_indices.append(chosen)
    te_idx = np.concatenate(te_indices)

    return {
        "suite_name": suite_name,
        "num_classes": num_classes,
        "per_class_train": per_class,
        "X_tr": X_tr_all[tr_idx].contiguous(),
        "y_tr": y_tr_all[tr_idx].contiguous(),
        "X_te": X_te_all[te_idx].contiguous(),
        "y_te": y_te_all[te_idx].contiguous(),
        "majority_classes": [0, 1, 2],
        "minority_classes": [7, 8, 9],
    }


def _gpu_augment(xb: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Fast GPU random horizontal flip + pad-4 random crop in strict FP32."""
    B, C, H, W = xb.shape
    flip = torch.rand((B, 1, 1, 1), generator=gen, device=xb.device) < 0.5
    x = torch.where(flip, torch.flip(xb, dims=[3]), xb)
    x_pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    # Vectorized crop using random offsets per sample
    oy = torch.randint(0, 9, (B,), generator=gen, device=xb.device)
    ox = torch.randint(0, 9, (B,), generator=gen, device=xb.device)
    # Use grid indexing for zero-Python-loop GPU crop
    rows = oy[:, None, None] + torch.arange(H, device=xb.device)[None, :, None]
    cols = ox[:, None, None] + torch.arange(W, device=xb.device)[None, None, :]
    b_idx = torch.arange(B, device=xb.device)[:, None, None]
    # x_pad: [B, C, H+8, W+8] -> permute to [B, H+8, W+8, C]
    xp = x_pad.permute(0, 2, 3, 1)
    cropped = xp[b_idx, rows, cols]  # [B, H, W, C]
    return cropped.permute(0, 3, 1, 2).contiguous()


def train_resnet9_gpu(
    X_tr_gpu: torch.Tensor,
    y_tr_gpu: torch.Tensor,
    subset_idx: Optional[np.ndarray],
    num_classes: int,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    max_lr: float = 0.4,
    weight_decay: float = 5e-4,
) -> nn.Module:
    """Train TRAKResNet9 from scratch on GPU-resident tensors in strict FP32."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1337)

    if subset_idx is not None:
        idx_t = torch.from_numpy(np.asarray(subset_idx, dtype=np.int64)).to(device)
        X_sub = X_tr_gpu.index_select(0, idx_t)
        y_sub = y_tr_gpu.index_select(0, idx_t)
    else:
        X_sub = X_tr_gpu
        y_sub = y_tr_gpu

    N = X_sub.shape[0]
    model = TRAKResNet9(num_classes=num_classes).to(device, dtype=torch.float32)
    optimizer = torch.optim.SGD(model.parameters(), lr=max_lr, momentum=0.9, weight_decay=weight_decay)
    steps_per_epoch = max(1, (N + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, total_steps=total_steps, pct_start=0.25, anneal_strategy="linear"
    )

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen, device=device)
        for st in range(0, N, batch_size):
            b_idx = perm[st:st + batch_size]
            if b_idx.numel() < 2:
                continue
            xb = _gpu_augment(X_sub.index_select(0, b_idx), gen)
            yb = y_sub.index_select(0, b_idx)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
    model.eval()
    return model


@torch.no_grad()
def eval_model_margins_gpu(
    model: nn.Module,
    X_te_gpu: torch.Tensor,
    y_te_gpu: torch.Tensor,
) -> Tuple[np.ndarray, float]:
    """Compute TRAK log-odds margin f(theta; z) = log(p_y / (1 - p_y)) and test accuracy."""
    model.eval()
    N = X_te_gpu.shape[0]
    margins = np.empty(N, dtype=np.float64)
    correct = 0
    for st in range(0, N, 256):
        xb = X_te_gpu[st:st + 256]
        yb = y_te_gpu[st:st + 256]
        logits = model(xb).to(torch.float64)
        log_probs = F.log_softmax(logits, dim=1)
        log_py = log_probs.gather(1, yb.unsqueeze(1)).squeeze(1)
        # Stable log(1 - p_y) via logsumexp over wrong classes
        mask_other = torch.ones_like(logits, dtype=torch.bool)
        mask_other.scatter_(1, yb.unsqueeze(1), False)
        other_logits = logits.masked_fill(~mask_other, float("-inf"))
        log_not_py = torch.logsumexp(other_logits, dim=1) - torch.logsumexp(logits, dim=1)
        m_val = log_py - log_not_py
        margins[st:st + xb.shape[0]] = m_val.cpu().numpy()
        correct += int((logits.argmax(dim=1) == yb).sum().item())
    return margins, float(correct / N)


def extract_resnet9_features(
    model: nn.Module,
    X_tr_gpu: torch.Tensor,
    y_tr_gpu: torch.Tensor,
    X_te_gpu: torch.Tensor,
    y_te_gpu: torch.Tensor,
    num_classes: int,
    d_proj: int,
    batch_size: int,
    proj_seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Extract strict-FP32 per-sample full-network gradients, Pre-SED split, and EK-FAC factors."""
    model.eval()
    params = {k: v.detach().to(torch.float32) for k, v in model.named_parameters()}
    buffers = {k: v.detach().to(torch.float32) if v.is_floating_point() else v.detach() for k, v in model.named_buffers()}
    param_names = list(params.keys())
    n_params = sum(params[k].numel() for k in param_names)

    def single_loss_fn(p_dict, x_single, y_single):
        logits = functional_call(model, (p_dict, buffers), (x_single.unsqueeze(0),))
        return F.cross_entropy(logits, y_single.unsqueeze(0))

    grad_fn = vmap(grad(single_loss_fn), in_dims=(None, 0, 0))

    def flatten_grads(g_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([g_dict[k].reshape(g_dict[k].shape[0], -1) for k in param_names], dim=1)

    @torch.no_grad()
    def eval_fwd(X_all: torch.Tensor, y_all: torch.Tensor):
        N = X_all.shape[0]
        q_list, A_list, B_list, loss_list, probs_list = [], [], [], [], []
        correct = 0
        for st in range(0, N, 256):
            xb = X_all[st:st + 256]
            yb = y_all[st:st + 256]
            pen = model.penultimate(xb)
            logits = model(xb)
            ce = F.cross_entropy(logits, yb, reduction="none")
            probs = F.softmax(logits, dim=1)
            py = probs.gather(1, yb.unsqueeze(1)).squeeze(1)
            q = (1.0 - py).clamp(min=1e-7)
            one_hot = F.one_hot(yb, num_classes=num_classes).to(torch.float32)
            # dCE/d_fc_out = 0.2 * (probs - one_hot) because of Mul(0.2)
            b_grad = 0.2 * (probs - one_hot)
            a_aug = torch.cat([pen, torch.ones((xb.shape[0], 1), dtype=torch.float32, device=device)], dim=1)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            q_list.append(q.cpu().numpy())
            A_list.append(a_aug.cpu().numpy())
            B_list.append(b_grad.cpu().numpy())
            loss_list.append(ce.cpu().numpy())
            probs_list.append(probs.cpu().numpy())
        return (
            np.concatenate(q_list, axis=0),
            np.concatenate(A_list, axis=0),
            np.concatenate(B_list, axis=0),
            np.concatenate(loss_list, axis=0),
            np.concatenate(probs_list, axis=0),
            float(correct / N),
        )

    q_tr, A_tr, B_tr, loss_tr, probs_tr, tr_acc = eval_fwd(X_tr_gpu, y_tr_gpu)
    q_te, A_te, B_te, loss_te, probs_te, te_acc = eval_fwd(X_te_gpu, y_te_gpu)
    q_tr_t = torch.from_numpy(q_tr).to(device, dtype=torch.float32)
    q_te_t = torch.from_numpy(q_te).to(device, dtype=torch.float32)

    N_tr = X_tr_gpu.shape[0]

    # Pass 1 (TRAINING ONLY — strict G29!): exact full-param class means of margin gradients
    class_sum_phi = torch.zeros((num_classes, n_params), dtype=torch.float32, device=device)
    class_counts = np.zeros(num_classes, dtype=np.int64)
    for st in range(0, N_tr, batch_size):
        ed = min(st + batch_size, N_tr)
        xb = X_tr_gpu[st:ed]
        yb = y_tr_gpu[st:ed]
        qb = q_tr_t[st:ed]
        g_flat = flatten_grads(grad_fn(params, xb, yb)).detach()
        phi_flat = -g_flat / qb.unsqueeze(1)
        for c in range(num_classes):
            m = (yb == c)
            cnt = int(m.sum().item())
            if cnt > 0:
                class_sum_phi[c] += phi_flat[m].sum(dim=0)
                class_counts[c] += cnt
        del g_flat, phi_flat

    present = [c for c in range(num_classes) if class_counts[c] > 0]
    M_full = torch.stack([class_sum_phi[c] / float(class_counts[c]) for c in present], dim=0)
    gram_M = (M_full @ M_full.T).to(torch.float64).cpu().numpy()
    evals_M, evecs_M = np.linalg.eigh(gram_M)
    order = np.argsort(evals_M)[::-1]
    evals_M, evecs_M = evals_M[order], evecs_M[:, order]
    keep = evals_M > (1e-10 * max(float(evals_M[0]), 1e-14))
    r_full = int(np.sum(keep))
    inv_sqrt = torch.from_numpy((evecs_M[:, keep] / np.sqrt(evals_M[keep])[None, :]).T.astype(np.float32)).to(device)
    V_full = inv_sqrt @ M_full  # [r_full, P]
    del class_sum_phi, M_full

    d_perp = max(d_proj - r_full, 1)
    proj_full = SparseJLProjector(n_params, d_proj, sparsity=4, seed=proj_seed, device=device)
    proj_perp = SparseJLProjector(n_params, d_perp, sparsity=4, seed=proj_seed + 7919, device=device)

    def pass2(X_all: torch.Tensor, y_all: torch.Tensor, q_all_t: torch.Tensor):
        N = X_all.shape[0]
        G_jl = np.empty((N, d_proj), dtype=np.float32)
        Phi_jl = np.empty((N, d_proj), dtype=np.float32)
        Phi_par = np.empty((N, r_full), dtype=np.float32)
        Phi_perp = np.empty((N, d_perp), dtype=np.float32)
        for st in range(0, N, batch_size):
            ed = min(st + batch_size, N)
            xb = X_all[st:ed]
            yb = y_all[st:ed]
            qb = q_all_t[st:ed]
            g_flat = flatten_grads(grad_fn(params, xb, yb)).detach()
            phi_flat = -g_flat / qb.unsqueeze(1)
            G_jl[st:ed] = proj_full.project(g_flat).cpu().numpy()
            Phi_jl[st:ed] = proj_full.project(phi_flat).cpu().numpy()
            p_par = phi_flat @ V_full.T
            p_perp_full = phi_flat - p_par @ V_full
            Phi_par[st:ed] = p_par.cpu().numpy()
            Phi_perp[st:ed] = proj_perp.project(p_perp_full).cpu().numpy()
            del g_flat, phi_flat, p_par, p_perp_full
        return G_jl, Phi_jl, Phi_par, Phi_perp

    G_tr_jl, Phi_tr_jl, Phi_tr_par, Phi_tr_perp = pass2(X_tr_gpu, y_tr_gpu, q_tr_t)
    G_te_jl, Phi_te_jl, Phi_te_par, Phi_te_perp = pass2(X_te_gpu, y_te_gpu, q_te_t)
    del V_full, proj_full, proj_perp
    torch.cuda.empty_cache()

    return {
        "n_params": int(n_params),
        "r_full": int(r_full),
        "d_proj": int(d_proj),
        "train_acc": tr_acc,
        "test_acc": te_acc,
        "q_tr": q_tr,
        "loss_tr": loss_tr,
        "probs_te": probs_te,
        "A_tr": A_tr,
        "B_tr": B_tr,
        "A_te": A_te,
        "B_te": B_te,
        "G_tr_jl": G_tr_jl,
        "G_te_jl": G_te_jl,
        "Phi_tr_jl": Phi_tr_jl,
        "Phi_te_jl": Phi_te_jl,
        "Phi_tr_par": Phi_tr_par,
        "Phi_te_par": Phi_te_par,
        "Phi_tr_perp": Phi_tr_perp,
        "Phi_te_perp": Phi_te_perp,
    }


def run_one_suite(
    suite: Dict[str, Any],
    n_subsets: int,
    n_vary_subsets: int,
    n_ensemble: int,
    epochs: int,
    batch_size: int,
    grad_batch_size: int,
    d_proj: int,
    probe_seed: int,
    device: torch.device,
    run_cm_topk: bool = False,
    cm_topk_k: int = 50,
    cm_topk_queries: int = 12,
) -> Dict[str, Any]:
    t0 = time.time()
    sname = suite["suite_name"]
    num_classes = suite["num_classes"]
    X_tr_gpu = suite["X_tr"].to(device, dtype=torch.float32)
    y_tr_gpu = suite["y_tr"].to(device, dtype=torch.long)
    X_te_gpu = suite["X_te"].to(device, dtype=torch.float32)
    y_te_gpu = suite["y_te"].to(device, dtype=torch.long)
    y_tr_np = suite["y_tr"].numpy()
    y_te_np = suite["y_te"].numpy()
    N_tr, N_te = len(y_tr_np), len(y_te_np)

    print(f"\n================ [{sname}] N_tr={N_tr} N_te={N_te} M_sub={n_subsets} ================")

    # 1. Train full ensemble models & extract attribution score matrices
    acc_scores: Dict[str, np.ndarray] = {}
    q_tr_acc = np.zeros(N_tr, dtype=np.float64)
    probs_te_acc = np.zeros((N_te, num_classes), dtype=np.float64)
    full_models_info = []
    spectral_logs = []
    base_margins_full = np.zeros(N_te, dtype=np.float64)

    for e_idx in range(n_ensemble):
        t_m = time.time()
        model = train_resnet9_gpu(
            X_tr_gpu, y_tr_gpu, None, num_classes, epochs=epochs, batch_size=batch_size,
            seed=probe_seed * 10000 + e_idx, device=device,
        )
        m_full, acc_full = eval_model_margins_gpu(model, X_te_gpu, y_te_gpu)
        base_margins_full += m_full / n_ensemble
        feats = extract_resnet9_features(
            model, X_tr_gpu, y_tr_gpu, X_te_gpu, y_te_gpu, num_classes,
            d_proj=d_proj, batch_size=grad_batch_size, proj_seed=probe_seed * 100 + e_idx, device=device,
        )
        q_tr_acc += feats["q_tr"] / n_ensemble
        probs_te_acc += feats["probs_te"] / n_ensemble

        hf_scores, hf_meta = core.compute_hessian_free_family(
            feats["G_tr_jl"], feats["G_te_jl"], y_tr_np, num_classes
        )
        trak_scores, trak_meta = core.compute_trak_and_sed_family(
            feats["Phi_tr_jl"], feats["Phi_te_jl"], y_tr_np, feats["q_tr"], num_classes
        )
        presed_scores, presed_meta = core.compute_pre_sed_trak_sweep(
            feats["Phi_tr_par"], feats["Phi_te_par"],
            feats["Phi_tr_perp"], feats["Phi_te_perp"],
            feats["q_tr"],
            ref_gamma_anchor=trak_meta["gamma_anchor_lam_perp_eff"],
        )
        ekfac_scores, _ = core.compute_ekfac_lastlayer_scores(
            feats["A_tr"], feats["B_tr"], feats["A_te"], feats["B_te"]
        )

        merged = {}
        merged.update(hf_scores)
        merged.update(trak_scores)
        merged.update(presed_scores)
        merged.update(ekfac_scores)
        for k_name, mat in merged.items():
            if k_name not in acc_scores:
                acc_scores[k_name] = mat / n_ensemble
            else:
                acc_scores[k_name] += mat / n_ensemble

        full_models_info.append({
            "ensemble_idx": e_idx,
            "train_acc": feats["train_acc"],
            "test_acc": acc_full,
            "n_params": feats["n_params"],
            "r_full": feats["r_full"],
            "elapsed_s": float(time.time() - t_m),
        })
        spectral_logs.append({
            "ensemble_idx": e_idx,
            "hf_eig_ratio_eff": hf_meta["sed_graddot_spectral"]["eig_ratio_eff"],
            "hf_eig_ratio_raw": hf_meta["sed_graddot_spectral"]["eig_ratio_raw"],
            "trak_eig_ratio_eff": trak_meta["cls_spectral"]["eig_ratio_eff"],
            "trak_eig_ratio_raw": trak_meta["cls_spectral"]["eig_ratio_raw"],
            "unsup_eig_ratio_eff": trak_meta["unsup_spectral"]["eig_ratio_eff"],
            "presed_eig_ratio_eff": presed_meta["eig_ratio_eff"],
            "hf_energy_par_frac": hf_meta["sed_graddot_spectral"]["energy_par_frac"],
            "trak_energy_par_frac": trak_meta["cls_spectral"]["energy_par_frac"],
            "effective_rank_perp_trak": trak_meta["cls_spectral"]["effective_rank_perp"],
        })
        print(
            f"  full ckpt {e_idx+1}/{n_ensemble}: tr_acc={feats['train_acc']*100:.2f}% "
            f"te_acc={acc_full*100:.2f}% ({time.time()-t_m:.1f}s) | eig_ratio_eff(HF/TRAK/Unsup/PreSED)="
            f"{hf_meta['sed_graddot_spectral']['eig_ratio_eff']:.1f}x/"
            f"{trak_meta['cls_spectral']['eig_ratio_eff']:.1f}x/"
            f"{trak_meta['unsup_spectral']['eig_ratio_eff']:.1f}x/{presed_meta['eig_ratio_eff']:.1f}x"
        )
        del model
        torch.cuda.empty_cache()

    scores_all: Dict[str, np.ndarray] = {
        "Random-Null": np.random.default_rng(probe_seed).standard_normal((N_te, N_tr)),
        "0-Bit Class-Ind": core.score_0bit_class_indicator(y_tr_np, y_te_np, num_classes),
        "0-Feat Class-Res": core.score_0feat_class_residual(y_tr_np, y_te_np, q_tr_acc, num_classes),
    }
    scores_all.update(acc_scores)

    # 2. Ground-Truth Retraining: M_sub Unstratified (dattri L246) + M_sub Stratified (CS-LDS)
    masks_unstrat = core.make_unstratified_masks(N_tr, n_subsets, alpha=0.5, seed=probe_seed * 1000 + 11)
    masks_strat = core.make_stratified_masks(y_tr_np, n_subsets, alpha=0.5, seed=probe_seed * 1000 + 22)

    t_r = time.time()
    F_unstrat = np.empty((n_subsets, N_te), dtype=np.float64)
    F_unstrat_r2 = np.empty((n_vary_subsets, N_te), dtype=np.float64) if n_vary_subsets > 0 else None
    unstrat_accs = []
    for m in range(n_subsets):
        sub_idx = np.where(masks_unstrat[m] == 1)[0]
        mdl = train_resnet9_gpu(
            X_tr_gpu, y_tr_gpu, sub_idx, num_classes, epochs=epochs, batch_size=batch_size,
            seed=probe_seed * 100000 + 1000 + m, device=device,
        )
        F_unstrat[m], acc_m = eval_model_margins_gpu(mdl, X_te_gpu, y_te_gpu)
        unstrat_accs.append(acc_m)
        del mdl
        if F_unstrat_r2 is not None and m < n_vary_subsets:
            mdl2 = train_resnet9_gpu(
                X_tr_gpu, y_tr_gpu, sub_idx, num_classes, epochs=epochs, batch_size=batch_size,
                seed=probe_seed * 100000 + 5000 + m, device=device,
            )
            F_unstrat_r2[m], _ = eval_model_margins_gpu(mdl2, X_te_gpu, y_te_gpu)
            del mdl2
        if (m + 1) % 16 == 0 or (m + 1) == n_subsets:
            print(f"  [{sname}] unstrat retrains {m+1}/{n_subsets} (mean acc={np.mean(unstrat_accs)*100:.2f}%, {time.time()-t_r:.1f}s)")

    t_s = time.time()
    F_strat = np.empty((n_subsets, N_te), dtype=np.float64)
    strat_accs = []
    for m in range(n_subsets):
        sub_idx = np.where(masks_strat[m] == 1)[0]
        mdl = train_resnet9_gpu(
            X_tr_gpu, y_tr_gpu, sub_idx, num_classes, epochs=epochs, batch_size=batch_size,
            seed=probe_seed * 100000 + 2000 + m, device=device,
        )
        F_strat[m], acc_m = eval_model_margins_gpu(mdl, X_te_gpu, y_te_gpu)
        strat_accs.append(acc_m)
        del mdl
        if (m + 1) % 16 == 0 or (m + 1) == n_subsets:
            print(f"  [{sname}] strat retrains   {m+1}/{n_subsets} (mean acc={np.mean(strat_accs)*100:.2f}%, {time.time()-t_s:.1f}s)")

    # 3. Mask audits, G27 null, G37 twin-split
    mask_audit_unstrat = core.audit_mask_class_fluctuations(masks_unstrat, y_tr_np, num_classes)
    mask_audit_strat = core.audit_mask_class_fluctuations(masks_strat, y_tr_np, num_classes)
    g27_unstrat = core.verify_g27_null(masks_unstrat, F_unstrat, y_tr_np, y_te_np, num_classes, seed=probe_seed, is_stratified=False)
    g27_strat = core.verify_g27_null(masks_strat, F_strat, y_tr_np, y_te_np, num_classes, seed=probe_seed, is_stratified=True)

    # Compute base model top-2 competing classes (excluding y_te) for CR-LDS(1+2)
    probs_masked = probs_te_acc.copy()
    probs_masked[np.arange(N_te), y_te_np] = -1.0
    top2_comp = np.argsort(probs_masked, axis=1)[:, -2:][:, ::-1]

    # 4. Evaluate ALL arms under Rand-LDS, CR-LDS(2), CR-LDS(1+2), CR-LDS(C), CS-LDS (+ Vary Corrected-LDS)
    maj_c = suite["majority_classes"]
    min_c = suite["minority_classes"]
    results_by_arm: Dict[str, Any] = {}
    cr2_means: Dict[str, float] = {}
    cr12_means: Dict[str, float] = {}
    crc_means: Dict[str, float] = {}
    cs_means: Dict[str, float] = {}

    F_vary_pair = np.stack([F_unstrat[:n_vary_subsets], F_unstrat_r2], axis=0) if F_unstrat_r2 is not None else None

    for arm_name, S in scores_all.items():
        r_rand = core.compute_lds(S, masks_unstrat, F_unstrat, y_te=y_te_np, minority_classes=min_c, majority_classes=maj_c)
        r_cr2 = core.compute_cr_lds(S, masks_unstrat, F_unstrat, y_tr_np, y_te_np, num_classes, mode="cr2", minority_classes=min_c, majority_classes=maj_c)
        r_cr12 = core.compute_cr_lds(S, masks_unstrat, F_unstrat, y_tr_np, y_te_np, num_classes, mode="cr1k", top_competing_classes=top2_comp, minority_classes=min_c, majority_classes=maj_c)
        r_crc = core.compute_cr_lds(S, masks_unstrat, F_unstrat, y_tr_np, y_te_np, num_classes, mode="crc", minority_classes=min_c, majority_classes=maj_c)
        r_cs = core.compute_lds(S, masks_strat, F_strat, y_te=y_te_np, minority_classes=min_c, majority_classes=maj_c)
        entry = {
            "rand_lds": r_rand,
            "cr_lds_2": r_cr2,
            "cr_lds_1p2": r_cr12,
            "cr_lds_c": r_crc,
            "cs_lds": r_cs,
        }
        if F_vary_pair is not None and arm_name in (
            "0-Bit Class-Ind", "GradDot", "DeGMatch-Full", "SED-GradDot", "LoRIF-Woodbury(eff)",
            "TRAK(g=0.2)", "Post-SED-TRAK(g=0.2)", "Unsup-SED-TRAK(g=0.2)", "Pre-SED-TRAK(g=0.2)",
            "TRAK(g=0.01)", "Post-SED-TRAK(g=0.01)", "Pre-SED-TRAK(g=0.01)",
        ):
            entry["vary_corrected_rand"] = core.compute_vary_corrected_lds(
                S, masks_unstrat[:n_vary_subsets], F_vary_pair, cr_mode=None
            )
            entry["vary_cr2_corrected"] = core.compute_vary_corrected_lds(
                S, masks_unstrat[:n_vary_subsets], F_vary_pair,
                y_tr=y_tr_np, y_te=y_te_np, num_classes=num_classes, cr_mode="cr2",
            )
        results_by_arm[arm_name] = entry
        cr2_means[arm_name] = r_cr2["mean_pp"]
        cr12_means[arm_name] = r_cr12["mean_pp"]
        crc_means[arm_name] = r_crc["mean_pp"]
        cs_means[arm_name] = r_cs["mean_pp"]

    cr2_fidelity = core.evaluate_cr_fidelity(cr2_means, cs_means)
    cr12_fidelity = core.evaluate_cr_fidelity(cr12_means, cs_means)
    crc_fidelity = core.evaluate_cr_fidelity(crc_means, cs_means)

    twin_keys = [k for k in ["0-Bit Class-Ind", "GradDot", "DeGMatch-Full", "SED-GradDot", "TRAK(g=0.2)", "Post-SED-TRAK(g=0.2)", "Unsup-SED-TRAK(g=0.2)", "Pre-SED-TRAK(g=0.2)"] if k in scores_all]
    g37_cs = core.verify_g37_twin_split({k: scores_all[k] for k in twin_keys}, masks_strat, F_strat, y_tr_np, y_te_np, num_classes, mode="lds")
    g37_cr2 = core.verify_g37_twin_split({k: scores_all[k] for k in twin_keys}, masks_unstrat, F_unstrat, y_tr_np, y_te_np, num_classes, mode="cr2")

    # 5. Summary stats: Oracle TRAK(g*), damping spread, Hessian-free Veto-1 & Unsup Upgrade Check
    gammas_str = [f"{g:g}" for g in core.DEFAULT_GAMMA_REL_GRID]
    trak_cs_vals = [results_by_arm[f"TRAK(g={gs})"]["cs_lds"]["mean_pp"] for gs in gammas_str]
    post_cs_vals = [results_by_arm[f"Post-SED-TRAK(g={gs})"]["cs_lds"]["mean_pp"] for gs in gammas_str]
    unsup_cs_vals = [results_by_arm[f"Unsup-SED-TRAK(g={gs})"]["cs_lds"]["mean_pp"] for gs in gammas_str]
    pre_cs_vals = [results_by_arm[f"Pre-SED-TRAK(g={gs})"]["cs_lds"]["mean_pp"] for gs in gammas_str]
    oracle_idx = int(np.argmax(trak_cs_vals))
    oracle_g = gammas_str[oracle_idx]

    hf_veto_arms = [
        "GradDot", "GradCos", "RelatIF", "GlobalCenter-GradDot", "DeGMatch-Full",
        "ClassMeanSub-GradDot", "P_perp-GradDot", "GradDot-ScoreClassDemean",
        "UnsupSVD-GradDot", "LoRIF-Woodbury-HF(eff)",
    ]
    best_hf_arm = max(hf_veto_arms, key=lambda k: results_by_arm[k]["cs_lds"]["mean_pp"])
    best_hf_cs = results_by_arm[best_hf_arm]["cs_lds"]["mean_pp"]
    sed_gd_cs = results_by_arm["SED-GradDot"]["cs_lds"]["mean_pp"]

    summary_gates = {
        "zero_bit_rand_pp": results_by_arm["0-Bit Class-Ind"]["rand_lds"]["mean_pp"],
        "zero_bit_cs_pp": results_by_arm["0-Bit Class-Ind"]["cs_lds"]["mean_pp"],
        "zero_bit_cr2_pp": results_by_arm["0-Bit Class-Ind"]["cr_lds_2"]["mean_pp"],
        "cr2_vs_cs_spearman": cr2_fidelity["spearman_r"],
        "cr2_vs_cs_mae_pp": cr2_fidelity["mae_pp"],
        "cr12_vs_cs_spearman": cr12_fidelity["spearman_r"],
        "cr12_vs_cs_mae_pp": cr12_fidelity["mae_pp"],
        "crc_vs_cs_spearman": crc_fidelity["spearman_r"],
        "crc_vs_cs_mae_pp": crc_fidelity["mae_pp"],
        "best_hf_veto1_arm": best_hf_arm,
        "best_hf_veto1_cs_pp": best_hf_cs,
        "sed_graddot_cs_pp": sed_gd_cs,
        "sed_graddot_gain_over_best_hf_pp": float(sed_gd_cs - best_hf_cs),
        "degmatch_full_cs_pp": results_by_arm["DeGMatch-Full"]["cs_lds"]["mean_pp"],
        "lorif_woodbury_eff_cs_pp": results_by_arm["LoRIF-Woodbury(eff)"]["cs_lds"]["mean_pp"],
        "oracle_trak_gamma": oracle_g,
        "oracle_trak_cs_pp": float(trak_cs_vals[oracle_idx]),
        "trak_practical_g02_cs_pp": results_by_arm["TRAK(g=0.2)"]["cs_lds"]["mean_pp"],
        "post_sed_practical_g02_cs_pp": results_by_arm["Post-SED-TRAK(g=0.2)"]["cs_lds"]["mean_pp"],
        "unsup_sed_practical_g02_cs_pp": results_by_arm["Unsup-SED-TRAK(g=0.2)"]["cs_lds"]["mean_pp"],
        "pre_sed_practical_g02_cs_pp": results_by_arm["Pre-SED-TRAK(g=0.2)"]["cs_lds"]["mean_pp"],
        "post_sed_gain_at_g02_pp": float(results_by_arm["Post-SED-TRAK(g=0.2)"]["cs_lds"]["mean_pp"] - results_by_arm["TRAK(g=0.2)"]["cs_lds"]["mean_pp"]),
        "unsup_sed_gain_at_g02_pp": float(results_by_arm["Unsup-SED-TRAK(g=0.2)"]["cs_lds"]["mean_pp"] - results_by_arm["TRAK(g=0.2)"]["cs_lds"]["mean_pp"]),
        "pre_sed_gain_at_g02_pp": float(results_by_arm["Pre-SED-TRAK(g=0.2)"]["cs_lds"]["mean_pp"] - results_by_arm["TRAK(g=0.2)"]["cs_lds"]["mean_pp"]),
        "trak_damping_spread_pp": float(max(trak_cs_vals) - min(trak_cs_vals)),
        "post_sed_damping_spread_pp": float(max(post_cs_vals) - min(post_cs_vals)),
        "unsup_sed_damping_spread_pp": float(max(unsup_cs_vals) - min(unsup_cs_vals)),
        "pre_sed_damping_spread_pp": float(max(pre_cs_vals) - min(pre_cs_vals)),
        "spread_reduction_ratio_post": float((max(trak_cs_vals) - min(trak_cs_vals)) / max(max(post_cs_vals) - min(post_cs_vals), 1e-6)),
        "spread_reduction_ratio_unsup": float((max(trak_cs_vals) - min(trak_cs_vals)) / max(max(unsup_cs_vals) - min(unsup_cs_vals), 1e-6)),
        "spread_reduction_ratio_pre": float((max(trak_cs_vals) - min(trak_cs_vals)) / max(max(pre_cs_vals) - min(pre_cs_vals), 1e-6)),
    }

    # Print table
    print(f"\n--- [{sname}] Summary Table ({time.time()-t0:.1f}s) ---")
    print(f"G27 Null: Unstrat Rand={g27_unstrat['lds_mean_pp']:+.2f}pp CR2={g27_unstrat['cr2_mean_pp']:+.2f}pp | Strat CS={g27_strat['lds_mean_pp']:+.2f}pp")
    print(f"G37 Twin: CS pass={g37_cs['pass']} (max_z={g37_cs['max_z_score']:.2f}) | CR2 pass={g37_cr2['pass']} (max_z={g37_cr2['max_z_score']:.2f})")
    print(f"CR2 vs CS: r={cr2_fidelity['spearman_r']:.4f}, MAE={cr2_fidelity['mae_pp']:.2f}pp | CR(1+2): r={cr12_fidelity['spearman_r']:.4f}, MAE={cr12_fidelity['mae_pp']:.2f}pp | CRC: r={crc_fidelity['spearman_r']:.4f}, MAE={crc_fidelity['mae_pp']:.2f}pp")
    print(f"{'Arm':30s} | {'Rand-LDS':>8s} | {'CR-LDS2':>8s} | {'CS-LDS':>8s} | {'MinRand':>7s} | {'MinCS':>7s}")
    print("-" * 84)
    for arm_name, v in results_by_arm.items():
        mr = v["rand_lds"].get("minority_mean_pp", float("nan"))
        mc = v["cs_lds"].get("minority_mean_pp", float("nan"))
        print(
            f"{arm_name:30s} | {v['rand_lds']['mean_pp']:6.2f}% | {v['cr_lds_2']['mean_pp']:6.2f}% | "
            f"{v['cs_lds']['mean_pp']:6.2f}% | {mr:5.2f}% | {mc:5.2f}%"
        )

    # 6. Optional CM-TopK Counterfactual Removal (actual retrain after removing Top-k)
    cm_topk_result = None
    if run_cm_topk:
        t_cm = time.time()
        rng_cm = np.random.default_rng(probe_seed + 999)
        # Balanced selection of test queries: half majority, half minority (seeded random, NO outcome sorting G5!)
        q_maj = rng_cm.choice(np.where(np.isin(y_te_np, maj_c))[0], size=cm_topk_queries // 2, replace=False)
        q_min = rng_cm.choice(np.where(np.isin(y_te_np, min_c))[0], size=cm_topk_queries - cm_topk_queries // 2, replace=False)
        query_ids = np.concatenate([q_maj, q_min])
        cm_arms = [
            "0-Bit Class-Ind", "GradDot", "DeGMatch-Full", "SED-GradDot",
            "TRAK(g=0.2)", "CC-TRAK(g=0.2)", "Post-SED-TRAK(g=0.2)",
            "Unsup-SED-TRAK(g=0.2)", "Pre-SED-TRAK(g=0.2)",
        ]
        # Reference full margin from fresh deterministic seed
        mdl_ref = train_resnet9_gpu(X_tr_gpu, y_tr_gpu, None, num_classes, epochs=epochs, batch_size=batch_size, seed=probe_seed * 10000 + 777, device=device)
        m_ref, _ = eval_model_margins_gpu(mdl_ref, X_te_gpu, y_te_gpu)
        del mdl_ref

        # Uniform random-k control (QLD baseline) per query
        unif_drops = []
        for q_pos, qj in enumerate(query_ids):
            rem = rng_cm.choice(N_tr, size=cm_topk_k, replace=False)
            keep_mask = np.ones(N_tr, dtype=bool)
            keep_mask[rem] = False
            mdl_u = train_resnet9_gpu(
                X_tr_gpu, y_tr_gpu, np.where(keep_mask)[0], num_classes, epochs=epochs,
                batch_size=batch_size, seed=probe_seed * 10000 + 777, device=device,
            )
            m_u, _ = eval_model_margins_gpu(mdl_u, X_te_gpu, y_te_gpu)
            unif_drops.append(float(m_ref[qj] - m_u[qj]))
            del mdl_u

        cm_arm_stats = {}
        for a_idx, aname in enumerate(cm_arms):
            S = scores_all[aname]
            raw_drops, cm_ctrl_drops, cm_excesses, same_cls_fracs = [], [], [], []
            for q_pos, qj in enumerate(query_ids):
                # Top-k highest positive attribution training points
                topk_idx = np.argpartition(S[qj], -cm_topk_k)[-cm_topk_k:]
                same_frac = float(np.mean(y_tr_np[topk_idx] == y_te_np[qj]))
                same_cls_fracs.append(same_frac)

                keep_mask = np.ones(N_tr, dtype=bool)
                keep_mask[topk_idx] = False
                mdl_rem = train_resnet9_gpu(
                    X_tr_gpu, y_tr_gpu, np.where(keep_mask)[0], num_classes, epochs=epochs,
                    batch_size=batch_size, seed=probe_seed * 10000 + 777, device=device,
                )
                m_rem, _ = eval_model_margins_gpu(mdl_rem, X_te_gpu, y_te_gpu)
                raw_d = float(m_ref[qj] - m_rem[qj])
                raw_drops.append(raw_d)
                del mdl_rem

                # Exact Class-Matched random-k removal control (exact same per-class counts {k_c})
                cm_rem_list = []
                for c in range(num_classes):
                    k_c = int(np.sum(y_tr_np[topk_idx] == c))
                    if k_c > 0:
                        pool_c = np.where(y_tr_np == c)[0]
                        cm_rem_list.append(rng_cm.choice(pool_c, size=k_c, replace=False))
                cm_rem = np.concatenate(cm_rem_list)
                keep_cm = np.ones(N_tr, dtype=bool)
                keep_cm[cm_rem] = False
                mdl_cm = train_resnet9_gpu(
                    X_tr_gpu, y_tr_gpu, np.where(keep_cm)[0], num_classes, epochs=epochs,
                    batch_size=batch_size, seed=probe_seed * 10000 + 777, device=device,
                )
                m_cm, _ = eval_model_margins_gpu(mdl_cm, X_te_gpu, y_te_gpu)
                ctrl_d = float(m_ref[qj] - m_cm[qj])
                cm_ctrl_drops.append(ctrl_d)
                cm_excesses.append(raw_d - ctrl_d)
                del mdl_cm

            cm_arm_stats[aname] = {
                "raw_drop_mean": float(np.mean(raw_drops)),
                "qld_vs_unif_excess": float(np.mean(np.array(raw_drops) - np.array(unif_drops))),
                "cm_ctrl_drop_mean": float(np.mean(cm_ctrl_drops)),
                "cm_topk_excess_mean": float(np.mean(cm_excesses)),
                "cm_topk_excess_se": float(np.std(cm_excesses, ddof=1) / math.sqrt(len(cm_excesses))),
                "same_cls_pct": float(np.mean(same_cls_fracs) * 100.0),
            }
            print(
                f"  [CM-TopK {aname:22s}] RawDrop={cm_arm_stats[aname]['raw_drop_mean']:+.3f} "
                f"CM-Ctrl={cm_arm_stats[aname]['cm_ctrl_drop_mean']:+.3f} "
                f"CM-Excess={cm_arm_stats[aname]['cm_topk_excess_mean']:+.3f}±{cm_arm_stats[aname]['cm_topk_excess_se']:.3f} "
                f"SameCls={cm_arm_stats[aname]['same_cls_pct']:.1f}%"
            )
        cm_topk_result = {
            "k": int(cm_topk_k),
            "n_queries": int(len(query_ids)),
            "query_indices": [int(x) for x in query_ids],
            "unif_random_drop_mean": float(np.mean(unif_drops)),
            "elapsed_sec": float(time.time() - t_cm),
            "arms": cm_arm_stats,
        }

    return {
        "suite_name": sname,
        "n_train": int(N_tr),
        "n_test": int(N_te),
        "num_classes": int(num_classes),
        "per_class_train": suite["per_class_train"],
        "n_subsets": int(n_subsets),
        "n_vary_subsets": int(n_vary_subsets),
        "n_ensemble": int(n_ensemble),
        "d_proj": int(d_proj),
        "epochs": int(epochs),
        "elapsed_sec": float(time.time() - t0),
        "full_models": full_models_info,
        "spectral_logs": spectral_logs,
        "mean_unstrat_retrain_acc": float(np.mean(unstrat_accs)),
        "mean_strat_retrain_acc": float(np.mean(strat_accs)),
        "mask_audit_unstrat": mask_audit_unstrat,
        "mask_audit_strat": mask_audit_strat,
        "g27_unstrat": g27_unstrat,
        "g27_strat": g27_strat,
        "g37_cs": g37_cs,
        "g37_cr2": g37_cr2,
        "cr2_fidelity": cr2_fidelity,
        "cr12_fidelity": cr12_fidelity,
        "crc_fidelity": crc_fidelity,
        "summary_gates": summary_gates,
        "arms": results_by_arm,
        "cm_topk": cm_topk_result,
    }


def run_mislabeled_detection_auroc(
    suite: Dict[str, Any],
    epochs: int,
    batch_size: int,
    grad_batch_size: int,
    d_proj: int,
    noise_frac: float,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """10% Mislabeled Data Detection AUROC via self-influence vs Train-Loss baseline."""
    t0 = time.time()
    rng = np.random.default_rng(seed + 4242)
    X_tr_gpu = suite["X_tr"].to(device, dtype=torch.float32)
    y_clean = suite["y_tr"].numpy().copy()
    num_classes = suite["num_classes"]
    N = len(y_clean)
    n_flip = int(round(noise_frac * N))
    flip_idx = rng.choice(N, size=n_flip, replace=False)
    is_mislabeled = np.zeros(N, dtype=np.int64)
    is_mislabeled[flip_idx] = 1
    y_noisy = y_clean.copy()
    for i in flip_idx:
        choices = [c for c in range(num_classes) if c != y_clean[i]]
        y_noisy[i] = int(rng.choice(choices))

    y_noisy_gpu = torch.from_numpy(y_noisy).to(device, dtype=torch.long)
    # Train on noisy labels (slightly fewer epochs or standard epochs to avoid 100% memorization; use 18 epochs)
    mdl = train_resnet9_gpu(
        X_tr_gpu, y_noisy_gpu, None, num_classes, epochs=min(epochs, 18),
        batch_size=batch_size, seed=seed + 4242, device=device,
    )
    feats = extract_resnet9_features(
        mdl, X_tr_gpu, y_noisy_gpu, X_tr_gpu[:32], y_noisy_gpu[:32], num_classes,
        d_proj=d_proj, batch_size=grad_batch_size, proj_seed=seed + 4242, device=device,
    )
    del mdl
    torch.cuda.empty_cache()

    G = feats["G_tr_jl"].astype(np.float64)
    Phi = feats["Phi_tr_jl"].astype(np.float64)
    q = feats["q_tr"].astype(np.float64)
    loss_tr = feats["loss_tr"].astype(np.float64)

    # Self-influence diagonal for Hessian-free family
    auroc: Dict[str, float] = {}
    auroc["Train-Loss"] = float(roc_auc_score(is_mislabeled, loss_tr))
    auroc["GradDot-Self"] = float(roc_auc_score(is_mislabeled, np.sum(G * G, axis=1)))

    g_bar = G.mean(axis=0, keepdims=True)
    auroc["GlobalCenter-Self"] = float(roc_auc_score(is_mislabeled, np.sum((G - g_bar) ** 2, axis=1)))

    G_csub = G.copy()
    for c in range(num_classes):
        idx = (y_noisy == c)
        if np.any(idx):
            G_csub[idx] -= G[idx].mean(axis=0, keepdims=True)
    auroc["ClassMeanSub-Self"] = float(roc_auc_score(is_mislabeled, np.sum(G * G_csub, axis=1)))

    # SED-GradDot self-influence (P0 lam_eff ratio)
    V_cls, cls_stats = core.compute_class_centroid_basis(G, y_noisy, num_classes)
    G_par = G @ V_cls
    G_perp = G - G_par @ V_cls.T
    w_par = cls_stats["lam_perp_eff"] / max(cls_stats["lam_par_eff"], 1e-14)
    sed_gd_self = w_par * np.sum(G_par * G_par, axis=1) + np.sum(G_perp * G_perp, axis=1)
    auroc["SED-GradDot-Self"] = float(roc_auc_score(is_mislabeled, sed_gd_self))

    # Full DeGMatch self-influence
    G_c = G - g_bar
    U_deg, _, _ = core.compute_unsupervised_svd_basis(G_c, rank=num_classes, center=False)
    G_deg = G_c - (G_c @ U_deg) @ U_deg.T
    auroc["DeGMatch-Full-Self"] = float(roc_auc_score(is_mislabeled, np.sum(G_deg * G_deg, axis=1)))

    # TRAK vs Coupled Post-SED-TRAK vs Coupled Unsup-SED-TRAK vs Pre-SED-TRAK self-influence
    S_all = Phi.T @ Phi
    evals_all, evecs_all = np.linalg.eigh(S_all)
    evals_all = np.maximum(evals_all, 0.0)
    Phi_e = Phi @ evecs_all

    Vp, vp_stats = core.compute_class_centroid_basis(Phi, y_noisy, num_classes)
    Up, _, up_stats = core.compute_unsupervised_svd_basis(Phi, rank=max(int(vp_stats["rank"]), 1), center=False)
    gamma_anchor = float(vp_stats["lam_perp_eff"])

    # Pre-SED coupled joint representation
    Pre_par = feats["Phi_tr_par"].astype(np.float64)
    Pre_perp = feats["Phi_tr_perp"].astype(np.float64)
    lam_par_pre, _, _ = core._effective_mean_eig_from_gram(Pre_par.T @ Pre_par)
    lam_perp_pre, _, _ = core._effective_mean_eig_from_gram(Pre_perp.T @ Pre_perp)
    pre_ratio = lam_par_pre / max(lam_perp_pre, 1e-14)
    Pre_joint = np.concatenate([Pre_par, Pre_perp], axis=1)
    ej_pre, uj_pre = np.linalg.eigh(Pre_joint.T @ Pre_joint)
    ej_pre = np.maximum(ej_pre, 0.0)
    Pre_e = Pre_joint @ uj_pre
    V_canon = np.zeros((Pre_joint.shape[1], Pre_par.shape[1]), dtype=np.float64)
    V_canon[:Pre_par.shape[1], :Pre_par.shape[1]] = np.eye(Pre_par.shape[1], dtype=np.float64)

    def diag_coupled_woodbury(Pe, evals, evecs, V, gamma, g_par):
        inv_all = 1.0 / np.maximum(evals + gamma, 1e-14)
        base_diag = np.sum((Pe ** 2) * inv_all[None, :], axis=1)
        dg = float(g_par - gamma)
        if V.shape[1] == 0 or abs(dg) <= 1e-14 * max(abs(gamma), 1.0):
            return base_diag
        UtV = evecs.T @ V
        Ainv_V = UtV * inv_all[:, None]
        M = UtV.T @ Ainv_V + (1.0 / dg) * np.eye(V.shape[1], dtype=np.float64)
        W = Pe @ Ainv_V
        X = np.linalg.solve(M, W.T)
        corr_diag = np.sum(W * X.T, axis=1)
        return base_diag - corr_diag

    for g_rel in (0.01, 0.2, 1.0):
        gamma = g_rel * gamma_anchor
        si_trak = np.sum((Phi_e ** 2) / np.maximum(evals_all + gamma, 1e-14)[None, :], axis=1) * q
        auroc[f"TRAK(g={g_rel:g})-Self"] = float(roc_auc_score(is_mislabeled, si_trak))

        si_post = diag_coupled_woodbury(Phi_e, evals_all, evecs_all, Vp, gamma, gamma * vp_stats["eig_ratio_eff"]) * q
        auroc[f"Post-SED-TRAK(g={g_rel:g})-Self"] = float(roc_auc_score(is_mislabeled, si_post))

        si_unsup = diag_coupled_woodbury(Phi_e, evals_all, evecs_all, Up, gamma, gamma * up_stats["eig_ratio_eff"]) * q
        auroc[f"Unsup-SED-TRAK(g={g_rel:g})-Self"] = float(roc_auc_score(is_mislabeled, si_unsup))

        si_pre = diag_coupled_woodbury(Pre_e, ej_pre, uj_pre, V_canon, gamma, gamma * pre_ratio) * q
        auroc[f"Pre-SED-TRAK(g={g_rel:g})-Self"] = float(roc_auc_score(is_mislabeled, si_pre))

    print(f"\n=== 10% Mislabeled Data Detection AUROC ({time.time()-t0:.1f}s) ===")
    for k, v in auroc.items():
        print(f"  {k:28s}: {v*100:.2f}%")
    return {
        "noise_frac": float(noise_frac),
        "n_train": int(N),
        "n_flipped": int(n_flip),
        "elapsed_sec": float(time.time() - t0),
        "auroc": auroc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/root/qll/ar-exp/AR105-04/data")
    ap.add_argument("--out-json", type=str, default="/root/qll/ar-exp/AR105-04/results/stage0a_cifar_resnet9.json")
    ap.add_argument("--suites", type=str, default="cifar10_balanced,cifar10_lt_rho10,cifar10_lt_rho20")
    ap.add_argument("--n-subsets", type=int, default=64)
    ap.add_argument("--n-vary-subsets", type=int, default=32)
    ap.add_argument("--n-ensemble", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--grad-batch-size", type=int, default=32)
    ap.add_argument("--d-proj", type=int, default=2048)
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--cm-topk-k", type=int, default=50)
    ap.add_argument("--cm-topk-queries", type=int, default=12)
    args = ap.parse_args()

    fp32_info = core.setup_strict_fp32(seed=args.probe_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"AR105-04 Stage-0a CIFAR ResNet-9 | device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | strict_fp32={fp32_info}")

    X_tr_all, y_tr_all, X_te_all, y_te_all = load_cifar10_tensors(Path(args.data_root))
    suite_names = [s.strip() for s in args.suites.split(",") if s.strip()]

    t_all = time.time()
    out_payload: Dict[str, Any] = {
        "experiment": "AR105-04_stage0a_cifar_resnet9",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "fp32_guard": fp32_info,
        "config": vars(args),
        "suites": {},
        "mislabeled_detection": None,
    }

    bal_suite_cache = None
    for sname in suite_names:
        suite = build_cifar_suite(X_tr_all, y_tr_all, X_te_all, y_te_all, sname, n_test_per_class=50, seed=42)
        if sname == "cifar10_balanced":
            bal_suite_cache = suite
        do_cm = (sname == "cifar10_lt_rho10")
        n_vary = args.n_vary_subsets if sname in ("cifar10_balanced", "cifar10_lt_rho10") else 0
        out_payload["suites"][sname] = run_one_suite(
            suite,
            n_subsets=args.n_subsets,
            n_vary_subsets=n_vary,
            n_ensemble=args.n_ensemble,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_batch_size=args.grad_batch_size,
            d_proj=args.d_proj,
            probe_seed=args.probe_seed,
            device=device,
            run_cm_topk=do_cm,
            cm_topk_k=args.cm_topk_k,
            cm_topk_queries=args.cm_topk_queries,
        )
        # Checkpoint-save JSON after each suite so partial results are always persisted
        core.atomic_write_json(args.out_json, out_payload)

    if bal_suite_cache is not None:
        out_payload["mislabeled_detection"] = run_mislabeled_detection_auroc(
            bal_suite_cache,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_batch_size=args.grad_batch_size,
            d_proj=args.d_proj,
            noise_frac=0.10,
            seed=args.probe_seed,
            device=device,
        )

    out_payload["total_elapsed_sec"] = float(time.time() - t_all)
    sha = core.atomic_write_json(args.out_json, out_payload)
    print(f"\nALL DONE in {out_payload['total_elapsed_sec']/60.0:.2f} min | Saved {args.out_json} (sha256={sha[:16]})")


if __name__ == "__main__":
    main()
