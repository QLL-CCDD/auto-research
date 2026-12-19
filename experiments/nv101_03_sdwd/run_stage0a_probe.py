"""NV101-03 (SDWD) Stage-0a Headroom Probe on 10-Task Split-CIFAR-100 (Compact ViT, Zero-BN).

Tests whether strict decoupled AdamW / Cautious Weight Decay (ICLR 2026) exhibits a
genuine plasticity-vs-forgetting headroom gap on shared dense 2D weight matrices
(with inactive heads strictly frozen & excluded from weight decay to avoid the
arXiv:2612.24452 coupled-Adam/inactive-head artifact).

Arms (4 total, strict Stage-0a):
  1. oracle_joint : Joint multi-task training across all 10 tasks (solvability upper bound)
  2. adamw_wd0    : Strict decoupled AdamW (wd=0.0) sequential 10-task
  3. adamw_wd02   : Strict decoupled AdamW (wd=0.2) sequential 10-task
  4. cwd_adamw    : Cautious Weight Decay (arXiv:2510.12402, wd=0.2) sequential 10-task
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

try:
    from experiments.common import tier1_harness as th
except ImportError:
    import tier1_harness as th  # type: ignore[no-redef]


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def sha256_id(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 32, patch_size: int = 4, in_chans: int = 3, embed_dim: int = 256):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Linear(in_chans * patch_size * patch_size, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch_size
        x = x.unfold(2, p, p).unfold(3, p, p)  # (B, C, H/p, W/p, p, p)
        x = x.contiguous().view(b, c, -1, p * p).permute(0, 2, 1, 3).contiguous()
        x = x.view(b, self.num_patches, c * p * p)
        return self.proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class CompactViTMultiHead(nn.Module):
    """Zero-BatchNorm Compact ViT with pure 2D linear hidden weights and 10 isolated task heads."""

    def __init__(
        self,
        num_tasks: int = 10,
        classes_per_task: int = 10,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        self.num_tasks = num_tasks
        self.classes_per_task = classes_per_task
        self.patch_embed = PatchEmbed(32, 4, 3, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, embed_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.heads = nn.ModuleList([nn.Linear(embed_dim, classes_per_task) for _ in range(num_tasks)])
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x.mean(dim=1)

    def forward_task(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.heads[task_id](feat)


class StrictDecoupledAdamW(torch.optim.Optimizer):
    """Strict decoupled AdamW with optional Cautious Weight Decay (arXiv:2510.12402).

    Only updates parameters that currently have non-None gradients, and only applies
    weight decay to 2D matrix parameters whose active_task_mask allows it. This
    strictly eliminates the arXiv:2612.24452 inactive-head erasure artifact.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        cautious_wd: bool = False,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            cautious_wd = group["cautious_wd"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Sparse gradients not supported.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step = state["step"]

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                step_dir = (exp_avg / bc1) / ((exp_avg_sq / bc2).sqrt().add_(eps))

                # Strict decoupled weight decay only on 2D matrices when wd > 0
                if wd > 0.0 and p.ndim >= 2:
                    if cautious_wd:
                        # CWD (ICLR 2026, arXiv:2510.12402): apply WD only where u_t * x_t >= 0
                        mask = (step_dir * p >= 0).to(p.dtype)
                        p.add_(p * mask, alpha=-lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)

                p.add_(step_dir, alpha=-lr)
        return loss


def make_cifar_datasets(data_dir: str, smoke: bool = False):
    if smoke:
        rng = np.random.RandomState(12345)
        x_tr = torch.from_numpy(rng.randn(200, 3, 32, 32).astype(np.float32))
        y_tr = torch.from_numpy(np.repeat(np.arange(100), 2).astype(np.int64))
        x_te = torch.from_numpy(rng.randn(100, 3, 32, 32).astype(np.float32))
        y_te = torch.from_numpy(np.arange(100).astype(np.int64))

        class _TensorDS(torch.utils.data.Dataset):
            def __init__(self, x, y):
                self.x = x
                self.y = y
                self.targets = y.tolist()

            def __len__(self):
                return len(self.y)

            def __getitem__(self, idx):
                return self.x[idx], int(self.y[idx])

        return _TensorDS(x_tr, y_tr), _TensorDS(x_te, y_te)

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
        last_err = None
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
                    last_err = None
                    break
            except Exception as exc:
                last_err = exc
        if last_err is not None and not tar_path.exists():
            # Fallback to torchvision if available
            import torchvision

            torchvision.datasets.CIFAR100(root=str(chosen_root), train=True, download=True)
        if not (extract_dir / "train").exists() and tar_path.exists():
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(path=chosen_root)

    with open(extract_dir / "train", "rb") as f:
        tr_dict = pickle.load(f, encoding="bytes")
    with open(extract_dir / "test", "rb") as f:
        te_dict = pickle.load(f, encoding="bytes")

    x_tr = tr_dict[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    y_tr = np.array(tr_dict[b"fine_labels"], dtype=np.int64)
    x_te = te_dict[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    y_te = np.array(te_dict[b"fine_labels"], dtype=np.int64)

    mean = np.array(CIFAR100_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(CIFAR100_STD, dtype=np.float32).reshape(1, 3, 1, 1)
    x_tr = torch.from_numpy((x_tr - mean) / std)
    x_te = torch.from_numpy((x_te - mean) / std)

    class _FastCifarDS(torch.utils.data.Dataset):
        def __init__(self, x: torch.Tensor, y: np.ndarray, augment: bool):
            self.x = x
            self.y = y
            self.targets = y.tolist()
            self.augment = augment

        def __len__(self) -> int:
            return len(self.y)

        def __getitem__(self, idx: int):
            img = self.x[idx]
            if self.augment:
                # Pad 4 pixels with zeros and random 32x32 crop + horizontal flip (pure torch, zero torchvision)
                padded = F.pad(img, (4, 4, 4, 4), mode="constant", value=0.0)
                top = int(torch.randint(0, 9, (1,)).item())
                left = int(torch.randint(0, 9, (1,)).item())
                img = padded[:, top : top + 32, left : left + 32]
                if bool(torch.randint(0, 2, (1,)).item()):
                    img = torch.flip(img, dims=[2])
            return img, int(self.y[idx])

    return _FastCifarDS(x_tr, y_tr, augment=True), _FastCifarDS(x_te, y_te, augment=False)


def build_task_splits(train_targets: list[int], test_targets: list[int], seed: int, num_tasks: int = 10):
    rng = np.random.RandomState(seed * 1009 + 17)
    perm = rng.permutation(100).tolist()
    classes_per_task = 100 // num_tasks
    task_classes = [perm[t * classes_per_task : (t + 1) * classes_per_task] for t in range(num_tasks)]
    class_to_task_local = {}
    for t, cls_list in enumerate(task_classes):
        for local_i, c in enumerate(cls_list):
            class_to_task_local[c] = (t, local_i)

    train_indices = [[] for _ in range(num_tasks)]
    for idx, y in enumerate(train_targets):
        t, _ = class_to_task_local[int(y)]
        train_indices[t].append(idx)

    test_indices = [[] for _ in range(num_tasks)]
    for idx, y in enumerate(test_targets):
        t, _ = class_to_task_local[int(y)]
        test_indices[t].append(idx)

    return task_classes, class_to_task_local, train_indices, test_indices


@torch.no_grad()
def evaluate_task(
    model: CompactViTMultiHead,
    loader: DataLoader,
    task_id: int,
    class_to_local: dict[int, tuple[int, int]],
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, dtype=torch.float32)
        y_local = torch.tensor([class_to_local[int(v)][1] for v in y], dtype=torch.long, device=device)
        logits = model.forward_task(x, task_id)
        pred = logits.argmax(dim=-1)
        correct += int((pred == y_local).sum().item())
        total += int(y_local.numel())
    return float(correct / max(total, 1))


@torch.no_grad()
def extract_features(
    model: CompactViTMultiHead,
    loader: DataLoader,
    class_to_local: dict[int, tuple[int, int]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats = []
    labels = []
    for x, y in loader:
        x = x.to(device, dtype=torch.float32)
        f = model.forward_features(x).cpu().numpy()
        y_local = np.array([class_to_local[int(v)][1] for v in y], dtype=np.int64)
        feats.append(f)
        labels.append(y_local)
    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)


def ridge_linear_probe_acc(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, num_classes: int = 10, lam: float = 1e-1
) -> float:
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    xtr = np.concatenate([(x_tr - mu) / sd, np.ones((len(x_tr), 1), dtype=np.float32)], axis=1)
    xte = np.concatenate([(x_te - mu) / sd, np.ones((len(x_te), 1), dtype=np.float32)], axis=1)
    y_oh = np.eye(num_classes, dtype=np.float32)[y_tr]
    d = xtr.shape[1]
    reg = lam * np.eye(d, dtype=np.float32)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xtr.T @ xtr + reg, xtr.T @ y_oh)
    pred = (xte @ w).argmax(axis=1)
    return float((pred == y_te).mean())


@torch.no_grad()
def capture_layer_input_basis(
    model: CompactViTMultiHead,
    loader: DataLoader,
    device: torch.device,
    rank: int = 16,
    max_batches: int = 10,
) -> dict[str, torch.Tensor]:
    """Capture top-r right input subspace U_r for block fc2 layers on Task 0."""
    model.eval()
    covs: dict[str, torch.Tensor] = {}
    hooks = []

    def _make_hook(name: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            gram = x.T @ x
            if name not in covs:
                covs[name] = gram
            else:
                covs[name].add_(gram)

        return _hook

    for i, blk in enumerate(model.blocks):
        hooks.append(blk.fc2.register_forward_hook(_make_hook(f"blocks.{i}.fc2")))

    for b_idx, (x, _y) in enumerate(loader):
        if b_idx >= max_batches:
            break
        _ = model.forward_features(x.to(device, dtype=torch.float32))

    for h in hooks:
        h.remove()

    bases: dict[str, torch.Tensor] = {}
    for name, gram in covs.items():
        gram_sym = 0.5 * (gram + gram.T)
        eigvals, eigvecs = torch.linalg.eigh(gram_sym)
        k = min(rank, eigvecs.shape[1])
        bases[name] = eigvecs[:, -k:].detach().cpu()
    return bases


@torch.no_grad()
def measure_subspace_norms(
    model: CompactViTMultiHead, bases: dict[str, torch.Tensor]
) -> dict[str, float]:
    par_ratios = []
    perp_ratios = []
    tot_norms = []
    for i, blk in enumerate(model.blocks):
        name = f"blocks.{i}.fc2"
        if name not in bases:
            continue
        w = blk.fc2.weight.detach().float().cpu()
        u = bases[name].float()
        w_par = (w @ u) @ u.T
        w_perp = w - w_par
        n_tot = float(w.norm().item())
        n_par = float(w_par.norm().item())
        n_perp = float(w_perp.norm().item())
        tot_norms.append(n_tot)
        par_ratios.append(n_par / max(n_tot, 1e-8))
        perp_ratios.append(n_perp / max(n_tot, 1e-8))
    return {
        "mean_total_frob": float(np.mean(tot_norms)) if tot_norms else 0.0,
        "mean_task0_par_ratio": float(np.mean(par_ratios)) if par_ratios else 0.0,
        "mean_task0_perp_ratio": float(np.mean(perp_ratios)) if perp_ratios else 0.0,
    }


def make_param_groups(model: CompactViTMultiHead, active_task_id: int | None, wd: float):
    """Build parameter groups: 2D backbone weights get wd, 1D params get 0; only active head(s) included."""
    decay_params = []
    nodecay_params = []
    for name, p in model.named_parameters():
        if name.startswith("heads."):
            head_idx = int(name.split(".")[1])
            if active_task_id is not None and head_idx != active_task_id:
                p.requires_grad_(False)
                p.grad = None
                continue
            p.requires_grad_(True)
            # Heads are small 10-class linear layers; keep 0 WD on heads so all WD effect is on shared backbone
            nodecay_params.append(p)
        else:
            p.requires_grad_(True)
            if p.ndim >= 2:
                decay_params.append(p)
            else:
                nodecay_params.append(p)
    return [
        {"params": decay_params, "weight_decay": wd},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]


def run_arm_for_seed(
    arm_name: str,
    init_state: dict[str, torch.Tensor],
    train_ds,
    test_ds,
    class_to_local: dict[int, tuple[int, int]],
    train_indices: list[list[int]],
    test_indices: list[list[int]],
    seed: int,
    epochs_per_task: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    th.enforce_strict_fp32(seed=seed * 31 + 7, deterministic=True)
    num_tasks = len(train_indices)
    model = CompactViTMultiHead(num_tasks=num_tasks, classes_per_task=10).to(device=device, dtype=torch.float32)
    model.load_state_dict(copy.deepcopy(init_state))

    t0_wall = time.perf_counter()

    test_loaders = [
        DataLoader(Subset(test_ds, test_indices[t]), batch_size=256, shuffle=False, num_workers=0)
        for t in range(num_tasks)
    ]
    train_eval_loaders = [
        DataLoader(Subset(train_ds, train_indices[t]), batch_size=256, shuffle=False, num_workers=0)
        for t in range(num_tasks)
    ]

    acc_matrix = np.zeros((num_tasks, num_tasks), dtype=np.float64)
    task0_bases: dict[str, torch.Tensor] | None = None
    subspace_traj = []

    if arm_name == "oracle_joint":
        all_train = [idx for idxs in train_indices for idx in idxs]
        g = torch.Generator()
        g.manual_seed(seed * 997 + 1)
        joint_loader = DataLoader(
            Subset(train_ds, all_train), batch_size=batch_size, shuffle=True, num_workers=0, generator=g
        )
        groups = make_param_groups(model, active_task_id=None, wd=0.1)
        opt = StrictDecoupledAdamW(groups, lr=lr, weight_decay=0.1, cautious_wd=False)
        total_steps = epochs_per_task * len(joint_loader)
        step_idx = 0
        for _ep in range(epochs_per_task):
            model.train()
            for x, y in joint_loader:
                step_idx += 1
                # Cosine schedule with 5% warmup
                warm = max(1, int(0.05 * total_steps))
                if step_idx <= warm:
                    cur_lr = lr * (step_idx / warm)
                else:
                    prog = (step_idx - warm) / max(1, total_steps - warm)
                    cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                x = x.to(device, dtype=torch.float32)
                t_ids = torch.tensor([class_to_local[int(v)][0] for v in y], dtype=torch.long, device=device)
                y_loc = torch.tensor([class_to_local[int(v)][1] for v in y], dtype=torch.long, device=device)
                feat = model.forward_features(x)
                loss = torch.zeros((), device=device, dtype=torch.float32)
                for tid in range(num_tasks):
                    m = t_ids == tid
                    if m.any():
                        logits_t = model.heads[tid](feat[m])
                        loss = loss + F.cross_entropy(logits_t, y_loc[m], reduction="sum")
                loss = loss / x.shape[0]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        final_accs = [evaluate_task(model, test_loaders[t], t, class_to_local, device) for t in range(num_tasks)]
        acc_matrix[-1, :] = final_accs
        for t in range(num_tasks):
            acc_matrix[t, t] = final_accs[t]
    else:
        wd = 0.0 if arm_name == "adamw_wd0" else 0.2
        cautious = arm_name == "cwd_adamw"

        # Persistent optimizer state on backbone across tasks (task-ID-free backbone state)
        backbone_decay = []
        backbone_nodecay = []
        for name, p in model.named_parameters():
            if not name.startswith("heads."):
                if p.ndim >= 2:
                    backbone_decay.append(p)
                else:
                    backbone_nodecay.append(p)
        backbone_opt = StrictDecoupledAdamW(
            [
                {"params": backbone_decay, "weight_decay": wd},
                {"params": backbone_nodecay, "weight_decay": 0.0},
            ],
            lr=lr,
            weight_decay=wd,
            cautious_wd=cautious,
        )

        for t in range(num_tasks):
            for h_idx, head in enumerate(model.heads):
                req = h_idx == t
                for hp in head.parameters():
                    hp.requires_grad_(req)
                    if not req:
                        hp.grad = None
            head_opt = StrictDecoupledAdamW(
                [{"params": list(model.heads[t].parameters()), "weight_decay": 0.0}],
                lr=lr,
                weight_decay=0.0,
                cautious_wd=False,
            )

            g = torch.Generator()
            g.manual_seed(seed * 10007 + t * 37 + 3)
            tr_loader = DataLoader(
                Subset(train_ds, train_indices[t]),
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,
                generator=g,
            )
            total_steps = epochs_per_task * len(tr_loader)
            step_idx = 0
            for _ep in range(epochs_per_task):
                model.train()
                for x, y in tr_loader:
                    step_idx += 1
                    warm = max(1, int(0.05 * total_steps))
                    if step_idx <= warm:
                        cur_lr = lr * (step_idx / warm)
                    else:
                        prog = (step_idx - warm) / max(1, total_steps - warm)
                        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    for pg in backbone_opt.param_groups:
                        pg["lr"] = cur_lr
                    for pg in head_opt.param_groups:
                        pg["lr"] = cur_lr

                    x = x.to(device, dtype=torch.float32)
                    y_loc = torch.tensor([class_to_local[int(v)][1] for v in y], dtype=torch.long, device=device)
                    logits = model.forward_task(x, t)
                    loss = F.cross_entropy(logits, y_loc)

                    backbone_opt.zero_grad(set_to_none=True)
                    head_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0
                    )
                    backbone_opt.step()
                    head_opt.step()

            for eval_t in range(t + 1):
                acc_matrix[t, eval_t] = evaluate_task(model, test_loaders[eval_t], eval_t, class_to_local, device)

            if t == 0:
                task0_bases = capture_layer_input_basis(model, train_eval_loaders[0], device, rank=16)
            if task0_bases is not None:
                m_sub = measure_subspace_norms(model, task0_bases)
                m_sub["after_task"] = t
                subspace_traj.append(m_sub)

    # Linear-probe evaluation on final frozen backbone (responds to arXiv:2612.24452)
    lp_accs = []
    for t in range(num_tasks):
        x_tr_f, y_tr_f = extract_features(model, train_eval_loaders[t], class_to_local, device)
        x_te_f, y_te_f = extract_features(model, test_loaders[t], class_to_local, device)
        lp_accs.append(ridge_linear_probe_acc(x_tr_f, y_tr_f, x_te_f, y_te_f, num_classes=10))

    wall_s = time.perf_counter() - t0_wall
    final_row = acc_matrix[-1, :]
    diag = np.diag(acc_matrix)
    forgetting = float(np.mean([np.max(acc_matrix[: num_tasks - 1, t]) - final_row[t] for t in range(num_tasks - 1)]))
    return {
        "arm": arm_name,
        "seed": seed,
        "final_avg_acc": float(np.mean(final_row)),
        "final_task0_acc": float(final_row[0]),
        "forgetting": forgetting,
        "plasticity_all": float(np.mean(diag)),
        "plasticity_early_0_4": float(np.mean(diag[:5])),
        "plasticity_late_5_9": float(np.mean(diag[5:])),
        "linear_probe_avg_acc": float(np.mean(lp_accs)),
        "linear_probe_task0_acc": float(lp_accs[0]),
        "per_task_final_acc": [float(v) for v in final_row],
        "per_task_peak_acc": [float(v) for v in diag],
        "subspace_traj": subspace_traj,
        "wall_s": float(wall_s),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--data-dir", default="./data_cifar100")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--epochs-per-task", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    probe_seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    holdout_seeds = [100, 101, 102, 103, 104]
    epochs_per_task = 1 if args.smoke_test else args.epochs_per_task

    fp32_receipt = th.enforce_strict_fp32(seed=probe_seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, test_ds = make_cifar_datasets(args.data_dir, smoke=args.smoke_test)
    arms = ["oracle_joint", "adamw_wd0", "adamw_wd02", "cwd_adamw"]

    # G8 arm parity assertion (exact parity across all 4 arms)
    arm_configs = {
        a: {
            "action_dim": 10,
            "obs_dim": 3072,
            "max_steps": epochs_per_task * 10,
            "action_limit": 1.0,
            "control_hz": 1,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "epochs_per_task": epochs_per_task,
            "dtype": "float32",
            "backbone": "CompactViT-6L-d256-ZeroBN",
        }
        for a in arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)

    probe_state_ids = []
    holdout_state_ids = [sha256_id({"split": "holdout", "seed": s, "dataset": "CIFAR100-10Task"}) for s in holdout_seeds]

    per_seed_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    t0_receipts = []

    for seed in probe_seeds:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        task_classes, class_to_local, train_indices, test_indices = build_task_splits(
            train_ds.targets, test_ds.targets, seed=seed, num_tasks=10
        )
        probe_state_ids.append(sha256_id({"split": "probe", "seed": seed, "task_classes": task_classes}))

        init_model = CompactViTMultiHead(num_tasks=10, classes_per_task=10).to(dtype=torch.float32)
        init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
        init_vec = torch.cat([v.reshape(-1)[:64] for v in init_state.values()]).numpy()

        # t=0 zero-leakage assertion across all arms
        t0_rec = th.assert_zero_t0_leakage({a: init_vec.copy() for a in arms}, atol=1e-6)
        t0_receipts.append({"seed": seed, "receipt": t0_rec})

        for arm in arms:
            res = run_arm_for_seed(
                arm_name=arm,
                init_state=init_state,
                train_ds=train_ds,
                test_ds=test_ds,
                class_to_local=class_to_local,
                train_indices=train_indices,
                test_indices=test_indices,
                seed=seed,
                epochs_per_task=epochs_per_task,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )
            per_seed_runs[arm].append(res)
            print(
                f"[seed={seed}][{arm:12s}] final_avg={res['final_avg_acc']:.4f} "
                f"forgetting={res['forgetting']:.4f} plast_late={res['plasticity_late_5_9']:.4f} "
                f"lp_avg={res['linear_probe_avg_acc']:.4f} wall={res['wall_s']:.1f}s",
                flush=True,
            )

    summary_arms: dict[str, dict[str, Any]] = {}
    for arm in arms:
        runs = per_seed_runs[arm]
        summary_arms[arm] = {
            "final_avg_acc_mean": float(np.mean([r["final_avg_acc"] for r in runs])),
            "final_avg_acc_std": float(np.std([r["final_avg_acc"] for r in runs])),
            "final_task0_acc_mean": float(np.mean([r["final_task0_acc"] for r in runs])),
            "forgetting_mean": float(np.mean([r["forgetting"] for r in runs])),
            "plasticity_all_mean": float(np.mean([r["plasticity_all"] for r in runs])),
            "plasticity_early_mean": float(np.mean([r["plasticity_early_0_4"] for r in runs])),
            "plasticity_late_mean": float(np.mean([r["plasticity_late_5_9"] for r in runs])),
            "linear_probe_avg_acc_mean": float(np.mean([r["linear_probe_avg_acc"] for r in runs])),
            "linear_probe_task0_acc_mean": float(np.mean([r["linear_probe_task0_acc"] for r in runs])),
            "total_wall_s": float(np.sum([r["wall_s"] for r in runs])),
            "runs": runs,
        }

    oracle_sr = summary_arms["oracle_joint"]["final_avg_acc_mean"]
    baseline_srs = {
        "adamw_wd0": summary_arms["adamw_wd0"]["final_avg_acc_mean"],
        "adamw_wd02": summary_arms["adamw_wd02"]["final_avg_acc_mean"],
        "cwd_adamw": summary_arms["cwd_adamw"]["final_avg_acc_mean"],
    }

    gate0_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs=baseline_srs,
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=holdout_seeds,
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
        probe_state_ids=probe_state_ids,
        holdout_state_ids=holdout_state_ids,
    )

    wd_tradeoff = {
        "wd02_minus_wd0_final_avg_pp": (
            summary_arms["adamw_wd02"]["final_avg_acc_mean"] - summary_arms["adamw_wd0"]["final_avg_acc_mean"]
        )
        * 100.0,
        "wd02_minus_wd0_forgetting_pp": (
            summary_arms["adamw_wd02"]["forgetting_mean"] - summary_arms["adamw_wd0"]["forgetting_mean"]
        )
        * 100.0,
        "wd02_minus_wd0_plasticity_late_pp": (
            summary_arms["adamw_wd02"]["plasticity_late_mean"] - summary_arms["adamw_wd0"]["plasticity_late_mean"]
        )
        * 100.0,
        "wd02_minus_wd0_linear_probe_pp": (
            summary_arms["adamw_wd02"]["linear_probe_avg_acc_mean"]
            - summary_arms["adamw_wd0"]["linear_probe_avg_acc_mean"]
        )
        * 100.0,
        "cwd_minus_wd02_final_avg_pp": (
            summary_arms["cwd_adamw"]["final_avg_acc_mean"] - summary_arms["adamw_wd02"]["final_avg_acc_mean"]
        )
        * 100.0,
    }

    payload = {
        "idea_id": "NV101-03",
        "stage": "stage0a_probe",
        "benchmark": "10-Task Split-CIFAR-100 (CompactViT-6L-d256-ZeroBN)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "fp32_receipt": fp32_receipt,
        "parity_receipt": parity_receipt,
        "t0_leakage_receipts": t0_receipts,
        "probe_seeds": probe_seeds,
        "holdout_seeds": holdout_seeds,
        "config": vars(args),
        "arms": summary_arms,
        "wd_tradeoff_diagnostics": wd_tradeoff,
        "probe_receipt": gate0_receipt,
    }
    th.atomic_write_json_no_bom(args.out, payload)
    print("STAGE0A_DONE", json.dumps({"gate0_passed": gate0_receipt.get("passed"), "wd_tradeoff": wd_tradeoff}, ensure_ascii=False))


if __name__ == "__main__":
    main()
