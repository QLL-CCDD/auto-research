"""Stage-0a Part 1: Official trais-lab/dattri-benchmark Zero-Retrain Retroactive Audit.

Audits official HuggingFace ground-truth LDS checkpoints & subset masks
(`mnist_mlp`, `cifar2_resnet9`) with zero retraining:
  1. Verifies unstratified per-class count fluctuations vs hypergeometric theory.
  2. G27 null calibration & G37 twin-split calibration on official dattri masks.
  3. 0-Bit Class-Indicator & 0-Feat Class-Residual shortcut under official Rand-LDS
     vs zero-retrain CR-LDS(2) & CR-LDS(C).
  4. Full comparison of Hessian-free Veto-1 baselines (GradDot, GradCos, RelatIF,
     GlobalCenter-GradDot, ClassMeanSub-GradDot, UnsupSVD-GradDot) vs SED-GradDot,
     and Curvature baselines (7-pt Isotropic TRAK, CC-TRAK, UnsupSVD-TRAK, EK-FAC)
     vs Post-SED-TRAK & Pre-SED-TRAK (exact same total sketch dimension).

Strict torch.float32 (allow_tf32=False), G29 zero test-label leakage.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap
from torchvision import datasets, transforms

import sed_tda_core as core
from sed_tda_core import tier1_harness  # noqa: F401 (shared harness import)


# ---------------------------------------------------------------------------
# Official dattri Model Definitions (exact parity with TRAIS-Lab/dattri)
# ---------------------------------------------------------------------------
class MLPMnist(nn.Module):
    def __init__(self, dropout_rate: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 28 * 28)
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        return self.fc3(x)

    def penultimate(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 28 * 28)
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        return x


class DattriBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, dropout_rate: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
                nn.Dropout(dropout_rate),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout1(out)
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.dropout2(out)
        out = out + self.shortcut(x)
        return F.relu(out)


class DattriResNet9(nn.Module):
    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.0):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.layer1 = self._make_layer(DattriBasicBlock, 128, 1, stride=1, dropout_rate=dropout_rate)
        self.layer2 = self._make_layer(DattriBasicBlock, 256, 1, stride=2, dropout_rate=dropout_rate)
        self.layer3 = self._make_layer(DattriBasicBlock, 512, 1, stride=2, dropout_rate=dropout_rate)
        self.linear = nn.Linear(512, num_classes)

    def _make_layer(self, block, planes: int, num_blocks: int, stride: int, dropout_rate: float):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, dropout_rate))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def penultimate(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout1(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        return out.view(out.size(0), -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.penultimate(x))


# ---------------------------------------------------------------------------
# Fast Exact Sparse JL Projector (CountSketch / Kane-Nelson s=4, strict FP32)
# ---------------------------------------------------------------------------
class SparseJLProjector:
    """Deterministic s-sparse Johnson-Lindenstrauss projector (E[P^T P] = I)."""

    def __init__(self, n_params: int, d_proj: int, sparsity: int = 4, seed: int = 0, device: torch.device = torch.device("cpu")):
        self.n_params = int(n_params)
        self.d_proj = int(d_proj)
        self.sparsity = int(sparsity)
        self.device = device
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        # [sparsity, n_params] bucket indices & +/-1 signs
        self.buckets = torch.randint(0, d_proj, (sparsity, n_params), generator=gen, dtype=torch.int64).to(device)
        signs = torch.randint(0, 2, (sparsity, n_params), generator=gen, dtype=torch.int8)
        self.signs = (signs.to(torch.float32) * 2.0 - 1.0).to(device) * (1.0 / math.sqrt(sparsity))

    @torch.no_grad()
    def project(self, X_batch: torch.Tensor) -> torch.Tensor:
        """Project X_batch [B, P] -> [B, d_proj] in strict float32."""
        B = X_batch.shape[0]
        out = torch.zeros((B, self.d_proj), dtype=torch.float32, device=X_batch.device)
        for s in range(self.sparsity):
            idx = self.buckets[s].unsqueeze(0).expand(B, -1)
            vals = X_batch * self.signs[s].unsqueeze(0)
            out.scatter_add_(1, idx, vals)
        return out


# ---------------------------------------------------------------------------
# Per-sample Gradient Extraction (Exact Full-Param + Pre-SED + EK-FAC Factors)
# ---------------------------------------------------------------------------
def extract_per_sample_features(
    model: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    num_classes: int,
    d_proj: int,
    batch_size: int,
    proj_seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Extract strict-FP32 per-sample margin gradients (TRAK), loss gradients (GradDot),
    exact Pre-SED split (V_full from train class means only, G29), and last-layer EK-FAC factors.
    """
    model.eval()
    model.to(device)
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

    # First evaluate logits, probabilities, accuracy, and penultimate features (no grad)
    def eval_forward(X_all: torch.Tensor, y_all: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        N = X_all.shape[0]
        q_list, A_list, B_list = [], [], []
        correct = 0
        with torch.no_grad():
            for st in range(0, N, 256):
                xb = X_all[st:st + 256].to(device, dtype=torch.float32)
                yb = y_all[st:st + 256].to(device, dtype=torch.long)
                pen = model.penultimate(xb)
                logits = model(xb)
                probs = F.softmax(logits, dim=1)
                py = probs.gather(1, yb.unsqueeze(1)).squeeze(1)
                q = (1.0 - py).clamp(min=1e-7)
                one_hot = F.one_hot(yb, num_classes=num_classes).to(torch.float32)
                b_grad = probs - one_hot  # dCE/dlogit
                a_aug = torch.cat([pen, torch.ones((xb.shape[0], 1), dtype=torch.float32, device=device)], dim=1)
                correct += int((logits.argmax(dim=1) == yb).sum().item())
                q_list.append(q.cpu().numpy())
                A_list.append(a_aug.cpu().numpy())
                B_list.append(b_grad.cpu().numpy())
        return (
            np.concatenate(q_list, axis=0),
            np.concatenate(A_list, axis=0),
            np.concatenate(B_list, axis=0),
            float(correct / N),
        )

    q_tr, A_tr, B_tr, tr_acc = eval_forward(X_tr, y_tr)
    q_te, A_te, B_te, te_acc = eval_forward(X_te, y_te)
    q_tr_t = torch.from_numpy(q_tr).to(device, dtype=torch.float32)
    q_te_t = torch.from_numpy(q_te).to(device, dtype=torch.float32)

    N_tr = X_tr.shape[0]
    N_te = X_te.shape[0]
    y_tr_np = y_tr.cpu().numpy()

    # Pass 1 (training set ONLY — strict G29!): accumulate exact full-parameter class means
    # of margin gradients phi_i = -g_i / q_i (and loss gradients g_i)
    class_sum_phi = torch.zeros((num_classes, n_params), dtype=torch.float32, device=device)
    class_counts = np.zeros(num_classes, dtype=np.int64)
    for st in range(0, N_tr, batch_size):
        ed = min(st + batch_size, N_tr)
        xb = X_tr[st:ed].to(device, dtype=torch.float32)
        yb = y_tr[st:ed].to(device, dtype=torch.long)
        qb = q_tr_t[st:ed]
        g_flat = flatten_grads(grad_fn(params, xb, yb)).detach()  # [B, P]
        phi_flat = -g_flat / qb.unsqueeze(1)  # margin gradient grad_theta log(p/(1-p))
        for c in range(num_classes):
            m = (yb == c)
            cnt = int(m.sum().item())
            if cnt > 0:
                class_sum_phi[c] += phi_flat[m].sum(dim=0)
                class_counts[c] += cnt
        del g_flat, phi_flat

    present_classes = [c for c in range(num_classes) if class_counts[c] > 0]
    M_full = torch.stack([class_sum_phi[c] / float(class_counts[c]) for c in present_classes], dim=0)  # [C', P]
    # Exact orthonormal basis V_full [r, P] via C' x C' Gram matrix eigendecomposition (FP64 for precision)
    gram_M = (M_full @ M_full.T).to(torch.float64).cpu().numpy()
    evals_M, evecs_M = np.linalg.eigh(gram_M)
    order = np.argsort(evals_M)[::-1]
    evals_M = evals_M[order]
    evecs_M = evecs_M[:, order]
    keep = evals_M > (1e-10 * max(float(evals_M[0]), 1e-14))
    r_full = int(np.sum(keep))
    inv_sqrt = torch.from_numpy((evecs_M[:, keep] / np.sqrt(evals_M[keep])[None, :]).T.astype(np.float32)).to(device)
    V_full = inv_sqrt @ M_full  # [r_full, P], orthonormal rows
    del class_sum_phi, M_full

    # Projectors: exact same total sketch dim d_proj for standard TRAK vs Pre-SED-TRAK!
    d_perp = max(d_proj - r_full, 1)
    proj_full = SparseJLProjector(n_params, d_proj, sparsity=4, seed=proj_seed, device=device)
    proj_perp = SparseJLProjector(n_params, d_perp, sparsity=4, seed=proj_seed + 7919, device=device)

    # Pass 2: compute JL-projected loss & margin gradients AND exact Pre-SED split
    def pass2(X_all: torch.Tensor, y_all: torch.Tensor, q_all_t: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = X_all.shape[0]
        G_jl = np.empty((N, d_proj), dtype=np.float32)
        Phi_jl = np.empty((N, d_proj), dtype=np.float32)
        Phi_par = np.empty((N, r_full), dtype=np.float32)
        Phi_perp_jl = np.empty((N, d_perp), dtype=np.float32)
        for st in range(0, N, batch_size):
            ed = min(st + batch_size, N)
            xb = X_all[st:ed].to(device, dtype=torch.float32)
            yb = y_all[st:ed].to(device, dtype=torch.long)
            qb = q_all_t[st:ed]
            g_flat = flatten_grads(grad_fn(params, xb, yb)).detach()
            phi_flat = -g_flat / qb.unsqueeze(1)

            G_jl[st:ed] = proj_full.project(g_flat).cpu().numpy()
            Phi_jl[st:ed] = proj_full.project(phi_flat).cpu().numpy()

            # Pre-SED: exact projection onto V_full, JL sketch ONLY orthogonal complement
            p_par = phi_flat @ V_full.T  # [B, r_full]
            p_perp_full = phi_flat - p_par @ V_full
            Phi_par[st:ed] = p_par.cpu().numpy()
            Phi_perp_jl[st:ed] = proj_perp.project(p_perp_full).cpu().numpy()
            del g_flat, phi_flat, p_par, p_perp_full
        return G_jl, Phi_jl, Phi_par, Phi_perp_jl

    G_tr_jl, Phi_tr_jl, Phi_tr_par, Phi_tr_perp = pass2(X_tr, y_tr, q_tr_t)
    G_te_jl, Phi_te_jl, Phi_te_par, Phi_te_perp = pass2(X_te, y_te, q_te_t)
    del V_full, proj_full, proj_perp
    torch.cuda.empty_cache()

    return {
        "n_params": int(n_params),
        "r_full": int(r_full),
        "d_proj": int(d_proj),
        "train_acc": tr_acc,
        "test_acc": te_acc,
        "q_tr": q_tr,
        "q_te": q_te,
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


def load_dattri_dataset(name: str, data_root: Path) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Load exact official dattri first-5000 train and first-500 test samples."""
    if name == "mnist_mlp":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        ds_tr = datasets.MNIST(str(data_root), train=True, download=True, transform=tf)
        ds_te = datasets.MNIST(str(data_root), train=False, download=True, transform=tf)
        X_tr = torch.stack([ds_tr[i][0] for i in range(5000)], dim=0)
        y_tr = torch.tensor([int(ds_tr[i][1]) for i in range(5000)], dtype=torch.long)
        X_te = torch.stack([ds_te[i][0] for i in range(500)], dim=0)
        y_te = torch.tensor([int(ds_te[i][1]) for i in range(500)], dtype=torch.long)
        return X_tr, y_tr, X_te, y_te, 10
    elif name == "cifar2_resnet9":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        ds_tr_full = datasets.CIFAR10(str(data_root), train=True, download=True, transform=tf)
        ds_te_full = datasets.CIFAR10(str(data_root), train=False, download=True, transform=tf)

        def filter_cat_dog(ds, limit: int):
            xs, ys = [], []
            for i in range(len(ds)):
                t = int(ds.targets[i])
                if t == 3:
                    xs.append(ds[i][0])
                    ys.append(0)
                elif t == 5:
                    xs.append(ds[i][0])
                    ys.append(1)
                if len(ys) >= limit:
                    break
            return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)

        X_tr, y_tr = filter_cat_dog(ds_tr_full, 5000)
        X_te, y_te = filter_cat_dog(ds_te_full, 500)
        return X_tr, y_tr, X_te, y_te, 2
    else:
        raise ValueError(f"Unsupported dattri benchmark: {name}")


def audit_one_dattri_benchmark(
    name: str,
    cache_dir: Path,
    data_root: Path,
    n_ensemble: int,
    d_proj: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.time()
    idx_path = cache_dir / name / "lds" / "indices_lds.pt"
    tv_path = cache_dir / name / "lds" / "target_values_lds.pt"
    zip_path = cache_dir / name / f"{name}_full.zip"

    if not (idx_path.exists() and tv_path.exists()):
        return {"benchmark": name, "status": "missing_lds_files"}

    indices_lds = torch.load(idx_path, map_location="cpu", weights_only=False).numpy()  # [K, m]
    targets_lds = torch.load(tv_path, map_location="cpu", weights_only=False).numpy().astype(np.float64)  # [K, N_te]
    K, sub_len = indices_lds.shape
    X_tr, y_tr, X_te, y_te, num_classes = load_dattri_dataset(name, data_root)
    N_tr, N_te = len(y_tr), len(y_te)
    y_tr_np = y_tr.numpy()
    y_te_np = y_te.numpy()

    # Build binary mask matrix [K, N_tr]
    masks = np.zeros((K, N_tr), dtype=np.uint8)
    for m in range(K):
        masks[m, indices_lds[m]] = 1

    # 1. Audit mask stratification & G27 null
    mask_audit = core.audit_mask_class_fluctuations(masks, y_tr_np, num_classes)
    g27 = core.verify_g27_null(masks, targets_lds, y_tr_np, y_te_np, num_classes, seed=0, is_stratified=False)

    # 2. Zero-feature / zero-model shortcut baselines (require NO checkpoints!)
    scores_all: Dict[str, np.ndarray] = {}
    scores_all["Random-Null"] = np.random.default_rng(0).standard_normal((N_te, N_tr))
    scores_all["0-Bit Class-Ind"] = core.score_0bit_class_indicator(y_tr_np, y_te_np, num_classes)

    ckpt_meta: List[Dict[str, Any]] = []
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            weight_entries = sorted([e for e in zf.namelist() if e.endswith("model_weights_0.pt")])
            chosen = weight_entries[:n_ensemble]
            print(f"[{name}] Loaded {len(chosen)}/{len(weight_entries)} official full checkpoints from {zip_path.name}")

            acc_scores: Dict[str, np.ndarray] = {}
            q_tr_acc = np.zeros(N_tr, dtype=np.float64)
            spectral_logs = []

            for c_idx, entry in enumerate(chosen):
                sd = torch.load(io.BytesIO(zf.read(entry)), map_location="cpu", weights_only=False)
                model = MLPMnist(dropout_rate=0.1) if name == "mnist_mlp" else DattriResNet9(num_classes=2, dropout_rate=0.0)
                model.load_state_dict(sd)
                feats = extract_per_sample_features(
                    model, X_tr, y_tr, X_te, y_te, num_classes,
                    d_proj=d_proj, batch_size=batch_size, proj_seed=100 + c_idx, device=device,
                )
                q_tr_acc += feats["q_tr"] / len(chosen)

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
                ekfac_scores, ekfac_meta = core.compute_ekfac_lastlayer_scores(
                    feats["A_tr"], feats["B_tr"], feats["A_te"], feats["B_te"]
                )

                merged = {}
                merged.update(hf_scores)
                merged.update(trak_scores)
                merged.update(presed_scores)
                merged.update(ekfac_scores)
                for k_name, mat in merged.items():
                    if k_name not in acc_scores:
                        acc_scores[k_name] = mat / len(chosen)
                    else:
                        acc_scores[k_name] += mat / len(chosen)

                ckpt_meta.append({
                    "entry": entry,
                    "train_acc": feats["train_acc"],
                    "test_acc": feats["test_acc"],
                    "n_params": feats["n_params"],
                    "r_full": feats["r_full"],
                })
                spectral_logs.append({
                    "entry": entry,
                    "hf_eig_ratio_eff": hf_meta["sed_graddot_spectral"]["eig_ratio_eff"],
                    "hf_eig_ratio_raw": hf_meta["sed_graddot_spectral"]["eig_ratio_raw"],
                    "trak_eig_ratio_eff": trak_meta["cls_spectral"]["eig_ratio_eff"],
                    "trak_eig_ratio_raw": trak_meta["cls_spectral"]["eig_ratio_raw"],
                    "presed_eig_ratio_eff": presed_meta["eig_ratio_eff"],
                    "hf_energy_par_frac": hf_meta["sed_graddot_spectral"]["energy_par_frac"],
                    "trak_energy_par_frac": trak_meta["cls_spectral"]["energy_par_frac"],
                    "effective_rank_perp_trak": trak_meta["cls_spectral"]["effective_rank_perp"],
                })
                print(
                    f"  ckpt {c_idx+1}/{len(chosen)} ({entry}): tr_acc={feats['train_acc']*100:.2f}% "
                    f"te_acc={feats['test_acc']*100:.2f}% | eig_ratio_eff(HF/TRAK/PreSED)="
                    f"{hf_meta['sed_graddot_spectral']['eig_ratio_eff']:.1f}x/"
                    f"{trak_meta['cls_spectral']['eig_ratio_eff']:.1f}x/{presed_meta['eig_ratio_eff']:.1f}x"
                )

            scores_all["0-Feat Class-Res"] = core.score_0feat_class_residual(y_tr_np, y_te_np, q_tr_acc, num_classes)
            scores_all.update(acc_scores)
    else:
        spectral_logs = []
        print(f"[{name}] WARNING: {zip_path} not present; running zero-model 0-Bit audit only.")

    # 3. Evaluate ALL arms under Official Rand-LDS, CR-LDS(2), CR-LDS(C) on BOTH
    #    official -CrossEntropyLoss (log p_y) AND Logit-Margin log(p_y / (1 - p_y)) (P0 dual-target check!)
    t_clipped = np.clip(targets_lds, -30.0, -1e-7)
    targets_margin = t_clipped - np.log(-np.expm1(t_clipped))

    results_by_arm: Dict[str, Any] = {}
    for arm_name, S in scores_all.items():
        r_rand = core.compute_lds(S, masks, targets_lds, y_te=y_te_np)
        r_cr2 = core.compute_cr_lds(S, masks, targets_lds, y_tr_np, y_te_np, num_classes, mode="cr2")
        r_crc = core.compute_cr_lds(S, masks, targets_lds, y_tr_np, y_te_np, num_classes, mode="crc")
        r_cr2_margin = core.compute_cr_lds(S, masks, targets_margin, y_tr_np, y_te_np, num_classes, mode="cr2")
        results_by_arm[arm_name] = {
            "rand_lds": r_rand,
            "cr_lds_2": r_cr2,
            "cr_lds_c": r_crc,
            "cr_lds_2_logit_margin": r_cr2_margin,
            "delta_rand_minus_cr2_pp": float(r_rand["mean_pp"] - r_cr2["mean_pp"]),
        }

    # 4. G37 twin-split calibration on key arms
    twin_keys = [k for k in ["0-Bit Class-Ind", "GradDot", "DeGMatch-Full", "SED-GradDot", "TRAK(g=0.2)", "Post-SED-TRAK(g=0.2)", "Unsup-SED-TRAK(g=0.2)", "Pre-SED-TRAK(g=0.2)"] if k in scores_all]
    g37_rand = core.verify_g37_twin_split({k: scores_all[k] for k in twin_keys}, masks, targets_lds, y_tr_np, y_te_np, num_classes, mode="lds")
    g37_cr2 = core.verify_g37_twin_split({k: scores_all[k] for k in twin_keys}, masks, targets_lds, y_tr_np, y_te_np, num_classes, mode="cr2")

    # Print clean summary table
    print(f"\n=== [{name}] Official dattri Retroactive Audit ({time.time()-t0:.1f}s) ===")
    print(f"Mask audit: is_stratified={mask_audit['is_stratified']}, mean_emp_std={mask_audit['mean_emp_std']:.2f} vs hypergeom={mask_audit['mean_hg_expected_std']:.2f}")
    print(f"G27 Null: Rand={g27['lds_mean_pp']:+.2f}pp, CR2={g27['cr2_mean_pp']:+.2f}pp (pass={g27['pass']})")
    print(f"G37 Twin: Rand pass={g37_rand['pass']} (max_z={g37_rand['max_z_score']:.2f}), CR2 pass={g37_cr2['pass']} (max_z={g37_cr2['max_z_score']:.2f})")
    print(f"{'Arm':30s} | {'Rand-LDS':>9s} | {'CR2(-CE)':>9s} | {'CR2(Mrg)':>9s} | {'CR-LDS(C)':>9s}")
    print("-" * 80)
    for arm_name, v in results_by_arm.items():
        print(
            f"{arm_name:30s} | {v['rand_lds']['mean_pp']:7.2f}% | "
            f"{v['cr_lds_2']['mean_pp']:7.2f}% | {v['cr_lds_2_logit_margin']['mean_pp']:7.2f}% | "
            f"{v['cr_lds_c']['mean_pp']:7.2f}%"
        )

    return {
        "benchmark": name,
        "scope_boundary": "low_rank_binary_r1_stress_test" if num_classes == 2 else "main_multiclass_claim_zone",
        "status": "complete" if ckpt_meta else "zero_model_only",
        "n_train": int(N_tr),
        "n_test": int(N_te),
        "num_classes": int(num_classes),
        "n_subsets": int(K),
        "subset_size": int(sub_len),
        "n_ensemble_checkpoints": len(ckpt_meta),
        "d_proj": int(d_proj),
        "elapsed_sec": float(time.time() - t0),
        "mask_audit": mask_audit,
        "g27_null": g27,
        "g37_twin_rand": g37_rand,
        "g37_twin_cr2": g37_cr2,
        "checkpoints": ckpt_meta,
        "spectral_logs": spectral_logs,
        "arms": results_by_arm,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=str, default="/root/qll/ar-exp/AR105-04/dattri_cache")
    ap.add_argument("--data-root", type=str, default="/root/qll/ar-exp/AR105-04/data")
    ap.add_argument("--out-json", type=str, default="/root/qll/ar-exp/AR105-04/results/stage0a_dattri_audit.json")
    ap.add_argument("--benchmarks", type=str, default="mnist_mlp,cifar2_resnet9")
    ap.add_argument("--n-ensemble", type=int, default=5)
    ap.add_argument("--d-proj", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    fp32_info = core.setup_strict_fp32(seed=args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"AR105-04 Stage-0a dattri Audit | device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | strict_fp32={fp32_info}")

    cache_dir = Path(args.cache_dir)
    data_root = Path(args.data_root)
    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    out_payload: Dict[str, Any] = {
        "experiment": "AR105-04_stage0a_dattri_official_audit",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "fp32_guard": fp32_info,
        "config": vars(args),
        "benchmarks": {},
    }
    for b in bench_list:
        bs = args.batch_size if b == "mnist_mlp" else min(args.batch_size, 32)
        out_payload["benchmarks"][b] = audit_one_dattri_benchmark(
            b, cache_dir, data_root, args.n_ensemble, args.d_proj, bs, device
        )

    sha = core.atomic_write_json(args.out_json, out_payload)
    print(f"\nSaved {args.out_json} (sha256={sha[:16]})")


if __name__ == "__main__":
    main()
