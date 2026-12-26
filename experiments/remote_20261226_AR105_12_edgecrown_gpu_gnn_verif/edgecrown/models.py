"""Unmodified PyTorch Geometric GNN models, dataset loaders, exact subgraph extraction,
and strict unmodified-PyG + FP64 reference evaluators for AR105-12 (EdgeCROWN-GPU).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid, TUDataset
from torch_geometric.nn import GCNConv, GINConv, SAGEConv, global_add_pool
from torch_geometric.utils import to_undirected


def set_strict_fp32(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PyGNodeGNN(nn.Module):
    """Unmodified PyTorch Geometric 2-layer GNN for node classification."""

    def __init__(self, arch: str, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.arch = arch.lower()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        if self.arch == "gcn":
            self.conv1 = GCNConv(in_dim, hidden_dim, add_self_loops=True, normalize=True)
            self.conv2 = GCNConv(hidden_dim, out_dim, add_self_loops=True, normalize=True)
        elif self.arch == "sage":
            self.conv1 = SAGEConv(in_dim, hidden_dim, aggr="mean", root_weight=True)
            self.conv2 = SAGEConv(hidden_dim, out_dim, aggr="mean", root_weight=True)
        elif self.arch == "gin":
            self.conv1 = GINConv(nn.Linear(in_dim, hidden_dim), eps=0.0, train_eps=True)
            self.conv2 = GINConv(nn.Linear(hidden_dim, out_dim), eps=0.0, train_eps=True)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index))
        out = self.conv2(h, edge_index)
        return out


class PyGGraphGNN(nn.Module):
    """Unmodified PyTorch Geometric 2-layer GNN for graph classification."""

    def __init__(
        self,
        arch: str,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        relu_after_conv2: bool = False,
    ):
        super().__init__()
        self.arch = arch.lower()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.relu_after_conv2 = relu_after_conv2
        if self.arch == "gcn":
            self.conv1 = GCNConv(in_dim, hidden_dim, add_self_loops=True, normalize=True)
            self.conv2 = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
        elif self.arch == "sage":
            self.conv1 = SAGEConv(in_dim, hidden_dim, aggr="mean", root_weight=True)
            self.conv2 = SAGEConv(hidden_dim, hidden_dim, aggr="mean", root_weight=True)
        elif self.arch == "gin":
            self.conv1 = GINConv(nn.Linear(in_dim, hidden_dim), eps=0.0, train_eps=True)
            self.conv2 = GINConv(nn.Linear(hidden_dim, hidden_dim), eps=0.0, train_eps=True)
        else:
            raise ValueError(f"Unsupported arch: {arch}")
        self.readout = nn.Linear(hidden_dim, out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        h = F.relu(self.conv1(x, edge_index))
        h = self.conv2(h, edge_index)
        if self.relu_after_conv2:
            h = F.relu(h)
        g = global_add_pool(h, batch)
        return self.readout(g)


class PyGNodeGNN3L(nn.Module):
    """Unmodified PyTorch Geometric 3-layer GNN for node classification (P0-3)."""

    def __init__(self, arch: str, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.arch = arch.lower()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        if self.arch == "gcn":
            self.conv1 = GCNConv(in_dim, hidden_dim, add_self_loops=True, normalize=True)
            self.conv2 = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
            self.conv3 = GCNConv(hidden_dim, out_dim, add_self_loops=True, normalize=True)
        elif self.arch == "sage":
            self.conv1 = SAGEConv(in_dim, hidden_dim, aggr="mean", root_weight=True)
            self.conv2 = SAGEConv(hidden_dim, hidden_dim, aggr="mean", root_weight=True)
            self.conv3 = SAGEConv(hidden_dim, out_dim, aggr="mean", root_weight=True)
        elif self.arch == "gin":
            self.conv1 = GINConv(nn.Linear(in_dim, hidden_dim), eps=0.0, train_eps=True)
            self.conv2 = GINConv(nn.Linear(hidden_dim, hidden_dim), eps=0.0, train_eps=True)
            self.conv3 = GINConv(nn.Linear(hidden_dim, out_dim), eps=0.0, train_eps=True)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        return self.conv3(h, edge_index)


class PyGGIN_BN(nn.Module):
    """Unmodified PyG 2-layer GIN with BatchNorm1d inside conv1 MLP (eval-folded in verifier, P0-1)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, task_type: str = "graph"):
        super().__init__()
        self.arch = "gin"
        self.task_type = task_type
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.conv1 = GINConv(
            nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim)),
            eps=0.0,
            train_eps=True,
        )
        self.conv2 = GINConv(
            nn.Linear(hidden_dim, hidden_dim if task_type == "graph" else out_dim),
            eps=0.0,
            train_eps=True,
        )
        self.readout = nn.Linear(hidden_dim, out_dim) if task_type == "graph" else None

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index))
        h = self.conv2(h, edge_index)
        if self.task_type == "graph":
            if batch is None:
                batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            return self.readout(global_add_pool(h, batch))
        return h


@dataclass
class ExtractedWeights:
    """Clean weight representation extracted directly from an unmodified PyG model (2L or 3L)."""

    arch: str
    task_type: str  # "node" or "graph"
    W1: torch.Tensor  # [H, F]
    b1: torch.Tensor  # [H]
    W2: torch.Tensor  # [H2, H]
    b2: torch.Tensor  # [H2]
    W1_root: Optional[torch.Tensor] = None  # [H, F] for SAGE
    W2_root: Optional[torch.Tensor] = None  # [H2, H] for SAGE
    eps1: float = 0.0  # for GIN
    eps2: float = 0.0  # for GIN
    relu_after_conv2: bool = False
    W_out: Optional[torch.Tensor] = None  # [C, H2] for graph cls
    b_out: Optional[torch.Tensor] = None  # [C] for graph cls
    # Optional 3rd graph conv layer (L=3)
    W3: Optional[torch.Tensor] = None  # [H3, H2]
    b3: Optional[torch.Tensor] = None  # [H3]
    W3_root: Optional[torch.Tensor] = None  # [H3, H2] for SAGE
    eps3: float = 0.0

    @property
    def num_layers(self) -> int:
        return 3 if self.W3 is not None else 2

    def to(self, device: torch.device, dtype: torch.dtype) -> "ExtractedWeights":
        return ExtractedWeights(
            arch=self.arch,
            task_type=self.task_type,
            W1=self.W1.to(device=device, dtype=dtype),
            b1=self.b1.to(device=device, dtype=dtype),
            W2=self.W2.to(device=device, dtype=dtype),
            b2=self.b2.to(device=device, dtype=dtype),
            W1_root=None if self.W1_root is None else self.W1_root.to(device=device, dtype=dtype),
            W2_root=None if self.W2_root is None else self.W2_root.to(device=device, dtype=dtype),
            eps1=float(self.eps1),
            eps2=float(self.eps2),
            relu_after_conv2=self.relu_after_conv2,
            W_out=None if self.W_out is None else self.W_out.to(device=device, dtype=dtype),
            b_out=None if self.b_out is None else self.b_out.to(device=device, dtype=dtype),
            W3=None if self.W3 is None else self.W3.to(device=device, dtype=dtype),
            b3=None if self.b3 is None else self.b3.to(device=device, dtype=dtype),
            W3_root=None if self.W3_root is None else self.W3_root.to(device=device, dtype=dtype),
            eps3=float(self.eps3),
        )


def _fold_linear_bn(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact eval-mode BatchNorm1d folding into Linear(W, b) in FP64 then cast to W.dtype."""
    W = lin.weight.detach().to(torch.float64)
    b = lin.bias.detach().to(torch.float64)
    mean = bn.running_mean.detach().to(torch.float64)
    var = bn.running_var.detach().to(torch.float64)
    eps = float(bn.eps)
    gamma = bn.weight.detach().to(torch.float64) if bn.weight is not None else torch.ones_like(mean)
    beta = bn.bias.detach().to(torch.float64) if bn.bias is not None else torch.zeros_like(mean)
    scale = gamma / torch.sqrt(var + eps)
    W_fold = W * scale[:, None]
    b_fold = (b - mean) * scale + beta
    return W_fold.to(lin.weight.dtype), b_fold.to(lin.bias.dtype)


def extract_weights(model: nn.Module) -> ExtractedWeights:
    """Extract exact weights from unmodified PyGNodeGNN, PyGGraphGNN, PyGNodeGNN3L, or PyGGIN_BN."""
    model.eval()
    arch = model.arch
    if isinstance(model, PyGGIN_BN):
        task_type = model.task_type
        W1, b1 = _fold_linear_bn(model.conv1.nn[0], model.conv1.nn[1])
        W2 = model.conv2.nn.weight.detach().clone()
        b2 = model.conv2.nn.bias.detach().clone()
        eps1 = float(model.conv1.eps.detach().item())
        eps2 = float(model.conv2.eps.detach().item())
        W_out = model.readout.weight.detach().clone() if task_type == "graph" else None
        b_out = model.readout.bias.detach().clone() if task_type == "graph" else None
        return ExtractedWeights(
            arch="gin", task_type=task_type, W1=W1, b1=b1, W2=W2, b2=b2,
            eps1=eps1, eps2=eps2, relu_after_conv2=False, W_out=W_out, b_out=b_out,
        )

    task_type = "graph" if isinstance(model, PyGGraphGNN) else "node"
    W1_root = W2_root = W3 = b3 = W3_root = None
    eps1 = eps2 = eps3 = 0.0
    has_l3 = hasattr(model, "conv3")
    if arch == "gcn":
        W1, b1 = model.conv1.lin.weight.detach().clone(), model.conv1.bias.detach().clone()
        W2, b2 = model.conv2.lin.weight.detach().clone(), model.conv2.bias.detach().clone()
        if has_l3:
            W3, b3 = model.conv3.lin.weight.detach().clone(), model.conv3.bias.detach().clone()
    elif arch == "sage":
        W1, b1 = model.conv1.lin_l.weight.detach().clone(), model.conv1.lin_l.bias.detach().clone()
        W1_root = model.conv1.lin_r.weight.detach().clone()
        W2, b2 = model.conv2.lin_l.weight.detach().clone(), model.conv2.lin_l.bias.detach().clone()
        W2_root = model.conv2.lin_r.weight.detach().clone()
        if has_l3:
            W3, b3 = model.conv3.lin_l.weight.detach().clone(), model.conv3.lin_l.bias.detach().clone()
            W3_root = model.conv3.lin_r.weight.detach().clone()
    elif arch == "gin":
        W1, b1 = model.conv1.nn.weight.detach().clone(), model.conv1.nn.bias.detach().clone()
        eps1 = float(model.conv1.eps.detach().item())
        W2, b2 = model.conv2.nn.weight.detach().clone(), model.conv2.nn.bias.detach().clone()
        eps2 = float(model.conv2.eps.detach().item())
        if has_l3:
            W3, b3 = model.conv3.nn.weight.detach().clone(), model.conv3.nn.bias.detach().clone()
            eps3 = float(model.conv3.eps.detach().item())
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    relu_after_conv2 = bool(getattr(model, "relu_after_conv2", False)) or has_l3
    W_out = model.readout.weight.detach().clone() if task_type == "graph" else None
    b_out = model.readout.bias.detach().clone() if task_type == "graph" else None
    return ExtractedWeights(
        arch=arch, task_type=task_type, W1=W1, b1=b1, W2=W2, b2=b2,
        W1_root=W1_root, W2_root=W2_root, eps1=eps1, eps2=eps2,
        relu_after_conv2=relu_after_conv2, W_out=W_out, b_out=b_out,
        W3=W3, b3=b3, W3_root=W3_root, eps3=eps3,
    )


@dataclass
class VerificationInstance:
    """Self-contained exact verification instance (graph-level or node-level).

    For node classification on large graphs (e.g. Cora), `ext_deg` stores each
    node's exact external degree (edges to nodes outside this extracted subgraph)
    so that normalized GCN/SAGE degrees match the full unmodified PyG graph exactly.
    """

    instance_id: str
    task_type: str  # "graph" or "node"
    X: torch.Tensor  # [N, F] float32
    A0: torch.Tensor  # [N, N] float32 symmetric binary, zero diagonal
    ext_deg: torch.Tensor  # [N] float32 non-negative integer external degrees
    cand_u: torch.Tensor  # [M] long (u < v)
    cand_v: torch.Tensor  # [M] long
    cand_a0: torch.Tensor  # [M] float32 in {0, 1}
    cand_sign: torch.Tensor  # [M] float32 in {-1, +1}
    Q: int
    q_u: torch.Tensor  # [N] long per-node budget
    target_node: int  # 0..N-1 for node cls, -1 for graph cls
    target_class: int
    alt_class: int
    # Mapping back to full graph for unmodified-PyG verification on citation graphs:
    full_node_ids: Optional[torch.Tensor] = None
    full_target_node: int = -1


def clean_undirected_adj(num_nodes: int, edge_index: torch.Tensor) -> torch.Tensor:
    """Build clean symmetric binary adjacency matrix with zero diagonal."""
    A = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    if edge_index.numel() > 0:
        u = edge_index[0].long()
        v = edge_index[1].long()
        mask = u != v
        u, v = u[mask], v[mask]
        A[u, v] = 1.0
        A[v, u] = 1.0
    return A


def adj_to_edge_index(A: torch.Tensor) -> torch.Tensor:
    """Convert symmetric binary adjacency matrix (zero diagonal) to PyG edge_index."""
    idx = (A > 0.5).nonzero(as_tuple=False).t().contiguous()
    return idx.long()


def apply_delta_to_adj(inst: VerificationInstance, delta: torch.Tensor) -> torch.Tensor:
    """Apply binary perturbation vector delta in {0,1}^M to instance adjacency A0."""
    A = inst.A0.clone().to(dtype=delta.dtype, device=delta.device)
    if inst.cand_u.numel() > 0:
        u = inst.cand_u.to(device=delta.device)
        v = inst.cand_v.to(device=delta.device)
        vals = inst.cand_a0.to(dtype=delta.dtype, device=delta.device) + (
            inst.cand_sign.to(dtype=delta.dtype, device=delta.device) * delta
        )
        A[u, v] = vals
        A[v, u] = vals
    return A


def exact_margin_fp64(
    weights: ExtractedWeights,
    inst: VerificationInstance,
    delta: torch.Tensor,
) -> float:
    """Exact FP64 forward pass matching PyG GCN/SAGE/GIN identically (including ext_deg)."""
    w = weights.to(device=torch.device("cpu"), dtype=torch.float64)
    X = inst.X.to(device="cpu", dtype=torch.float64)
    d = delta.to(device="cpu", dtype=torch.float64)
    A = apply_delta_to_adj(inst, d)
    ext_deg = inst.ext_deg.to(device="cpu", dtype=torch.float64)
    N = X.size(0)
    eye = torch.eye(N, dtype=torch.float64)

    if w.arch == "gcn":
        deg = A.sum(dim=1) + ext_deg + 1.0
        inv_sqrt = deg.pow(-0.5)
        A_tilde = A + eye
        P = inv_sqrt[:, None] * A_tilde * inv_sqrt[None, :]
        H1 = F.relu(P @ (X @ w.W1.t()) + w.b1)
        Z2 = P @ (H1 @ w.W2.t()) + w.b2
        if w.W3 is not None:
            H2 = F.relu(Z2)
            Z_last = P @ (H2 @ w.W3.t()) + w.b3
        else:
            Z_last = Z2
    elif w.arch == "sage":
        deg = A.sum(dim=1) + ext_deg
        inv_deg = torch.where(deg > 0.0, 1.0 / deg, torch.zeros_like(deg))
        P = inv_deg[:, None] * A
        H1 = F.relu((P @ X) @ w.W1.t() + X @ w.W1_root.t() + w.b1)
        Z2 = (P @ H1) @ w.W2.t() + H1 @ w.W2_root.t() + w.b2
        if w.W3 is not None:
            H2 = F.relu(Z2)
            Z_last = (P @ H2) @ w.W3.t() + H2 @ w.W3_root.t() + w.b3
        else:
            Z_last = Z2
    elif w.arch == "gin":
        M1 = A + (1.0 + w.eps1) * eye
        M2 = A + (1.0 + w.eps2) * eye
        H1 = F.relu((M1 @ X) @ w.W1.t() + w.b1)
        Z2 = (M2 @ H1) @ w.W2.t() + w.b2
        if w.W3 is not None:
            M3 = A + (1.0 + w.eps3) * eye
            H2 = F.relu(Z2)
            Z_last = (M3 @ H2) @ w.W3.t() + w.b3
        else:
            Z_last = Z2
    else:
        raise ValueError(w.arch)

    if w.task_type == "graph":
        H_out = F.relu(Z_last) if (w.relu_after_conv2 and w.W3 is None) else Z_last
        logits = H_out.sum(dim=0) @ w.W_out.t() + w.b_out
    else:
        logits = Z_last[inst.target_node]

    return float((logits[inst.target_class] - logits[inst.alt_class]).item())


def exact_margin_batch_gpu(
    weights: ExtractedWeights,
    inst: VerificationInstance,
    deltas: torch.Tensor,  # [B, M] float32/float64
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Batched exact forward pass for B perturbations on GPU/CPU (supports 2L and 3L)."""
    device = deltas.device
    w = weights.to(device=device, dtype=dtype)
    X = inst.X.to(device=device, dtype=dtype)
    ext_deg = inst.ext_deg.to(device=device, dtype=dtype)
    B = deltas.size(0)
    N = X.size(0)
    A = inst.A0.to(device=device, dtype=dtype).unsqueeze(0).expand(B, N, N).clone()
    if inst.cand_u.numel() > 0:
        u = inst.cand_u.to(device=device)
        v = inst.cand_v.to(device=device)
        a0 = inst.cand_a0.to(device=device, dtype=dtype).unsqueeze(0)
        sgn = inst.cand_sign.to(device=device, dtype=dtype).unsqueeze(0)
        vals = a0 + sgn * deltas.to(dtype=dtype)
        A[:, u, v] = vals
        A[:, v, u] = vals

    eye = torch.eye(N, device=device, dtype=dtype).unsqueeze(0)
    if w.arch == "gcn":
        deg = A.sum(dim=2) + ext_deg.unsqueeze(0) + 1.0  # [B, N]
        inv_sqrt = deg.pow(-0.5)
        P = inv_sqrt.unsqueeze(2) * (A + eye) * inv_sqrt.unsqueeze(1)
        T1 = X @ w.W1.t()  # [N, H]
        H1 = F.relu(torch.matmul(P, T1.unsqueeze(0)) + w.b1)
        Z2 = torch.matmul(P, torch.matmul(H1, w.W2.t())) + w.b2
        if w.W3 is not None:
            H2 = F.relu(Z2)
            Z_last = torch.matmul(P, torch.matmul(H2, w.W3.t())) + w.b3
        else:
            Z_last = Z2
    elif w.arch == "sage":
        deg = A.sum(dim=2) + ext_deg.unsqueeze(0)
        inv_deg = torch.where(deg > 0.0, 1.0 / deg, torch.zeros_like(deg))
        P = inv_deg.unsqueeze(2) * A
        Xr = X @ w.W1_root.t()
        H1 = F.relu(torch.matmul(torch.matmul(P, X.unsqueeze(0)), w.W1.t()) + Xr.unsqueeze(0) + w.b1)
        Z2 = torch.matmul(torch.matmul(P, H1), w.W2.t()) + torch.matmul(H1, w.W2_root.t()) + w.b2
        if w.W3 is not None:
            H2 = F.relu(Z2)
            Z_last = torch.matmul(torch.matmul(P, H2), w.W3.t()) + torch.matmul(H2, w.W3_root.t()) + w.b3
        else:
            Z_last = Z2
    elif w.arch == "gin":
        M1 = A + (1.0 + w.eps1) * eye
        M2 = A + (1.0 + w.eps2) * eye
        H1 = F.relu(torch.matmul(torch.matmul(M1, X.unsqueeze(0)), w.W1.t()) + w.b1)
        Z2 = torch.matmul(torch.matmul(M2, H1), w.W2.t()) + w.b2
        if w.W3 is not None:
            M3 = A + (1.0 + w.eps3) * eye
            H2 = F.relu(Z2)
            Z_last = torch.matmul(torch.matmul(M3, H2), w.W3.t()) + w.b3
        else:
            Z_last = Z2
    else:
        raise ValueError(w.arch)

    if w.task_type == "graph":
        H_out = F.relu(Z_last) if (w.relu_after_conv2 and w.W3 is None) else Z_last
        logits = torch.matmul(H_out.sum(dim=1), w.W_out.t()) + w.b_out  # [B, C]
    else:
        logits = Z_last[:, inst.target_node, :]  # [B, C]
    return logits[:, inst.target_class] - logits[:, inst.alt_class]


def verify_witness_unmodified_pyg(
    model: nn.Module,
    inst: VerificationInstance,
    delta: torch.Tensor,
    full_data: Optional[Data] = None,
) -> dict[str, Any]:
    """Verify a candidate adversarial perturbation delta directly through the
    UNMODIFIED PyTorch Geometric model and check exact budget satisfaction.
    """
    d_cpu = delta.detach().cpu().round().to(torch.int64)
    M = inst.cand_u.numel()
    binary_ok = bool(((d_cpu == 0) | (d_cpu == 1)).all().item())
    total_flips = int(d_cpu.sum().item())
    global_ok = total_flips <= int(inst.Q)

    node_flips = torch.zeros(inst.X.size(0), dtype=torch.int64)
    if M > 0:
        for e in range(M):
            if d_cpu[e].item() == 1:
                node_flips[int(inst.cand_u[e].item())] += 1
                node_flips[int(inst.cand_v[e].item())] += 1
    local_ok = bool((node_flips <= inst.q_u.cpu()).all().item())
    budget_ok = binary_ok and global_ok and local_ok

    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        if inst.task_type == "graph" or full_data is None:
            A_prime = apply_delta_to_adj(inst, d_cpu.to(torch.float32))
            ei = adj_to_edge_index(A_prime).to(device)
            x = inst.X.to(device=device, dtype=torch.float32)
            logits = model(x, ei)
            if inst.task_type == "graph":
                logits = logits.squeeze(0)
            else:
                logits = logits[inst.target_node]
        else:
            # Apply flips directly onto the FULL unmodified citation graph (vectorized for fast 19k-node PubMed!)
            orig_ei = full_data.edge_index.cpu()
            fids = inst.full_node_ids.cpu().tolist()
            del_pairs: list[tuple[int, int]] = []
            add_u: list[int] = []
            add_v: list[int] = []
            for e in range(M):
                if d_cpu[e].item() == 1:
                    gu = fids[int(inst.cand_u[e].item())]
                    gv = fids[int(inst.cand_v[e].item())]
                    if inst.cand_a0[e].item() > 0.5:
                        del_pairs.append((gu, gv))
                    else:
                        add_u.extend([gu, gv])
                        add_v.extend([gv, gu])
            if del_pairs:
                u0, v0 = orig_ei[0], orig_ei[1]
                keep = torch.ones(orig_ei.size(1), dtype=torch.bool)
                for gu, gv in del_pairs:
                    keep &= ~(((u0 == gu) & (v0 == gv)) | ((u0 == gv) & (v0 == gu)))
                ei_mod = orig_ei[:, keep]
            else:
                ei_mod = orig_ei
            if add_u:
                ei_add = torch.tensor([add_u, add_v], dtype=torch.long)
                ei_mod = torch.cat([ei_mod, ei_add], dim=1)
            ei = ei_mod.to(device)
            logits = model(full_data.x.to(device=device, dtype=torch.float32), ei)[inst.full_target_node]

    pyg_margin = float((logits[inst.target_class] - logits[inst.alt_class]).item())
    fp64_margin = exact_margin_fp64(extract_weights(model), inst, d_cpu.to(torch.float64))
    return {
        "valid_counterexample": bool(budget_ok and pyg_margin <= 0.0),
        "budget_ok": budget_ok,
        "binary_ok": binary_ok,
        "global_ok": global_ok,
        "local_ok": local_ok,
        "total_flips": total_flips,
        "pyg_fp32_margin": pyg_margin,
        "exact_fp64_margin": fp64_margin,
        "fp32_fp64_diff": abs(pyg_margin - fp64_margin),
    }


def build_graph_instance(
    data: Data,
    instance_id: str,
    model: PyGGraphGNN,
    Q: int,
    mode: str = "del",  # "del" or "add_del"
    q_local: Optional[int] = None,
    max_add_candidates: Optional[int] = None,
) -> Optional[VerificationInstance]:
    """Build exact graph-level verification instance from a TUDataset graph."""
    N = int(data.num_nodes)
    A0 = clean_undirected_adj(N, data.edge_index.cpu())
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        ei = adj_to_edge_index(A0).to(device)
        logits = model(data.x.to(device=device, dtype=torch.float32), ei).squeeze(0).cpu()
    pred = int(logits.argmax().item())
    y_true = int(data.y.item())
    if pred != y_true:
        return None
    # Runner-up class (for binary classification MUTAG, this is the unique other class)
    tmp = logits.clone()
    tmp[pred] = -1e30
    alt = int(tmp.argmax().item())

    cand_u, cand_v, cand_a0, cand_sign = [], [], [], []
    for u in range(N):
        for v in range(u + 1, N):
            exists = A0[u, v].item() > 0.5
            if mode == "del":
                if exists:
                    cand_u.append(u)
                    cand_v.append(v)
                    cand_a0.append(1.0)
                    cand_sign.append(-1.0)
            elif mode == "add_del":
                cand_u.append(u)
                cand_v.append(v)
                cand_a0.append(1.0 if exists else 0.0)
                cand_sign.append(-1.0 if exists else 1.0)
            else:
                raise ValueError(mode)

    if mode == "add_del" and max_add_candidates is not None:
        # Keep ALL existing edges, cap non-edges only if explicitly requested
        del_idx = [i for i, a in enumerate(cand_a0) if a > 0.5]
        add_idx = [i for i, a in enumerate(cand_a0) if a < 0.5][:max_add_candidates]
        keep = del_idx + add_idx
        cand_u = [cand_u[i] for i in keep]
        cand_v = [cand_v[i] for i in keep]
        cand_a0 = [cand_a0[i] for i in keep]
        cand_sign = [cand_sign[i] for i in keep]

    ql = Q if q_local is None else int(q_local)
    return VerificationInstance(
        instance_id=instance_id,
        task_type="graph",
        X=data.x.cpu().to(torch.float32).clone(),
        A0=A0,
        ext_deg=torch.zeros(N, dtype=torch.float32),
        cand_u=torch.tensor(cand_u, dtype=torch.long),
        cand_v=torch.tensor(cand_v, dtype=torch.long),
        cand_a0=torch.tensor(cand_a0, dtype=torch.float32),
        cand_sign=torch.tensor(cand_sign, dtype=torch.float32),
        Q=int(Q),
        q_u=torch.full((N,), ql, dtype=torch.long),
        target_node=-1,
        target_class=pred,
        alt_class=alt,
    )


def build_node_instance(
    full_data: Data,
    target_node_full: int,
    instance_id: str,
    model: nn.Module,
    Q: int,
    mode: str = "del_2hop",  # "del_2hop", "indirect_add_del", "direct_and_2hop_add_del"
    q_local: Optional[int] = None,
    max_non_edges: int = 24,
    hops: Optional[int] = None,
    alt_class_override: Optional[int] = None,
    precomputed_logits: Optional[torch.Tensor] = None,
    precomputed_adj_sets: Optional[list[set[int]]] = None,
    exact_rf_closure: bool = False,
    rf_max_nodes: int = 60,
) -> Optional[VerificationInstance]:
    """Extract mathematically exact k-hop receptive-field verification instance
    from a full citation graph (e.g., Planetoid Cora / CiteSeer / PubMed), preserving exact
    full-graph degrees via `ext_deg` for zero mismatch against unmodified PyG.
    When `exact_rf_closure=True` and `mode=='direct_and_2hop_add_del'`, expands the subgraph
    by N_1(w) for candidate direct-add endpoints w in N_2(v0) and restricts direct-add edges
    strictly to endpoints with N_1(w) subset V_sub (ext_deg[w] == 0), guaranteeing exact
    full-graph PyG parity (<1e-5) under receptive-field entry on direct additions!
    """
    if hops is None:
        hops = 3 if hasattr(model, "conv3") else 2
    if precomputed_logits is None:
        device = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            logits_all = model(
                full_data.x.to(device=device, dtype=torch.float32),
                full_data.edge_index.to(device=device),
            ).cpu()
    else:
        logits_all = precomputed_logits
    logits = logits_all[target_node_full]
    pred = int(logits.argmax().item())
    y_true = int(full_data.y[target_node_full].item())
    if pred != y_true:
        return None
    if alt_class_override is not None:
        alt = int(alt_class_override)
        if alt == pred:
            return None
    else:
        tmp = logits.clone()
        tmp[pred] = -1e30
        alt = int(tmp.argmax().item())

    # Build adjacency list of clean undirected full graph (or reuse cached adj_sets for fast PubMed!)
    if precomputed_adj_sets is None:
        N_full = int(full_data.num_nodes)
        ei = full_data.edge_index.cpu()
        adj_sets: list[set[int]] = [set() for _ in range(N_full)]
        for uu, vv in zip(ei[0].tolist(), ei[1].tolist()):
            if uu != vv:
                adj_sets[uu].add(vv)
                adj_sets[vv].add(uu)
    else:
        adj_sets = precomputed_adj_sets

    n1 = sorted(adj_sets[target_node_full])
    frontier = set([target_node_full])
    visited = set([target_node_full])
    for _h in range(int(hops)):
        nxt = set()
        for u in frontier:
            nxt.update(adj_sets[u])
        visited.update(nxt)
        frontier = nxt

    v2_orig = set(visited)
    if exact_rf_closure and mode == "direct_and_2hop_add_del" and int(hops) == 2:
        # Close receptive field for direct additions (v0, w): include N_1(w) for deterministic
        # low-degree w in N_2(v0)\({v0} U N_1(v0)) while keeping |V_sub| <= rf_max_nodes!
        n2_only = sorted(
            (w for w in v2_orig if w != target_node_full and w not in adj_sets[target_node_full]),
            key=lambda w: (len(adj_sets[w]), w),
        )
        added_direct = 0
        for w in n2_only:
            extra = adj_sets[w] - visited
            if len(visited) + len(extra) <= rf_max_nodes:
                visited.update(extra)
                added_direct += 1
            if added_direct >= 12:
                break

    sub_nodes = sorted(visited)
    local_map = {g: i for i, g in enumerate(sub_nodes)}
    N = len(sub_nodes)

    A0 = torch.zeros((N, N), dtype=torch.float32)
    ext_deg = torch.zeros(N, dtype=torch.float32)
    for i, g in enumerate(sub_nodes):
        sub_d = 0
        for nb in adj_sets[g]:
            if nb in local_map:
                j = local_map[nb]
                A0[i, j] = 1.0
                sub_d += 1
        ext_deg[i] = float(len(adj_sets[g]) - sub_d)

    t_local = local_map[target_node_full]
    n1_local = {local_map[u] for u in n1}
    v2_local = {local_map[g] for g in v2_orig}

    cand_u, cand_v, cand_a0, cand_sign = [], [], [], []
    # 1. Existing edges within 2-hop receptive field (affecting v0 in 2 layers:
    #    direct edges (v0, u) and 2nd-hop edges (u, w) with u in N1(v0))
    for u in range(N):
        for v in range(u + 1, N):
            if A0[u, v].item() > 0.5:
                touches_n1 = (u == t_local) or (v == t_local) or (u in n1_local) or (v in n1_local)
                if not touches_n1:
                    continue
                if mode == "indirect_add_del" and (u == t_local or v == t_local):
                    continue
                cand_u.append(u)
                cand_v.append(v)
                cand_a0.append(1.0)
                cand_sign.append(-1.0)

    # 2. Candidate non-edges inside V_2 (transparent explicit threat model E_cand!)
    if mode in ("indirect_add_del", "direct_and_2hop_add_del"):
        non_edges = []
        for u in range(N):
            for v in range(u + 1, N):
                if A0[u, v].item() > 0.5:
                    continue
                if mode == "indirect_add_del":
                    if u == t_local or v == t_local:
                        continue
                    if (u in n1_local) or (v in n1_local):
                        non_edges.append((u, v))
                else:
                    if exact_rf_closure:
                        # Direct additions (v0, w) ONLY for RF-closed w (ext_deg[w] == 0 -> exact full-graph parity!)
                        if u == t_local or v == t_local:
                            other = v if u == t_local else u
                            if (other in v2_local) and (ext_deg[other].item() == 0.0):
                                non_edges.append((u, v))
                        elif ((u in n1_local) and (v in v2_local)) or ((v in n1_local) and (u in v2_local)):
                            non_edges.append((u, v))
                    else:
                        if (u == t_local) or (v == t_local) or (u in n1_local) or (v in n1_local):
                            non_edges.append((u, v))
        # Deterministic ordering (no outcome-based selection — G5 compliant!)
        for u, v in non_edges[:max_non_edges]:
            cand_u.append(u)
            cand_v.append(v)
            cand_a0.append(0.0)
            cand_sign.append(1.0)

    ql = Q if q_local is None else int(q_local)
    return VerificationInstance(
        instance_id=instance_id,
        task_type="node",
        X=full_data.x[sub_nodes].cpu().to(torch.float32).clone(),
        A0=A0,
        ext_deg=ext_deg,
        cand_u=torch.tensor(cand_u, dtype=torch.long),
        cand_v=torch.tensor(cand_v, dtype=torch.long),
        cand_a0=torch.tensor(cand_a0, dtype=torch.float32),
        cand_sign=torch.tensor(cand_sign, dtype=torch.float32),
        Q=int(Q),
        q_u=torch.full((N,), ql, dtype=torch.long),
        target_node=t_local,
        target_class=pred,
        alt_class=alt,
        full_node_ids=torch.tensor(sub_nodes, dtype=torch.long),
        full_target_node=int(target_node_full),
    )


def load_or_train_mutag_model(
    arch: str,
    data_root: Path,
    ckpt_dir: Path,
    hidden_dim: int = 32,
    seed: int = 42,
    relu_after_conv2: bool = False,
    device: Optional[torch.device] = None,
) -> tuple[PyGGraphGNN, list[Data], float]:
    """Load real TUDataset MUTAG and train/cache an unmodified PyGGraphGNN."""
    set_strict_fp32(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = TUDataset(root=str(data_root / "TUDataset"), name="MUTAG")
    graphs = [dataset[i] for i in range(len(dataset))]
    in_dim = dataset.num_features
    out_dim = dataset.num_classes

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = f"mutag_{arch}_h{hidden_dim}_r2{int(relu_after_conv2)}_s{seed}.pt"
    ckpt_path = ckpt_dir / tag
    model = PyGGraphGNN(arch, in_dim, hidden_dim, out_dim, relu_after_conv2=relu_after_conv2).to(device)

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(graphs))
    n_train = int(0.8 * len(graphs))
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]

    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        acc = float(state["test_acc"])
        model.eval()
        return model, graphs, acc

    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    model.train()
    for _epoch in range(120):
        rng.shuffle(train_idx)
        for i in train_idx:
            g = graphs[int(i)]
            x = g.x.to(device=device, dtype=torch.float32)
            A0 = clean_undirected_adj(g.num_nodes, g.edge_index)
            ei = adj_to_edge_index(A0).to(device)
            y = g.y.to(device=device, dtype=torch.long)
            opt.zero_grad()
            logits = model(x, ei)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

    model.eval()
    correct = 0
    with torch.no_grad():
        for i in test_idx:
            g = graphs[int(i)]
            A0 = clean_undirected_adj(g.num_nodes, g.edge_index)
            ei = adj_to_edge_index(A0).to(device)
            pred = int(model(g.x.to(device), ei).argmax(dim=-1).item())
            correct += int(pred == int(g.y.item()))
    acc = correct / max(len(test_idx), 1)
    torch.save({"model": model.state_dict(), "test_acc": acc}, ckpt_path)
    return model, graphs, acc


def load_or_train_cora_model(
    arch: str,
    data_root: Path,
    ckpt_dir: Path,
    hidden_dim: int = 32,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> tuple[PyGNodeGNN, Data, float]:
    """Load real Planetoid Cora and train/cache an unmodified PyGNodeGNN."""
    set_strict_fp32(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Planetoid(root=str(data_root / "Planetoid"), name="Cora")
    data = dataset[0]
    # Ensure clean undirected simple edge_index (no self-loops, no duplicates)
    ei = to_undirected(data.edge_index)
    ei = ei[:, ei[0] != ei[1]]
    data.edge_index = ei

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = f"cora_{arch}_h{hidden_dim}_s{seed}.pt"
    ckpt_path = ckpt_dir / tag
    model = PyGNodeGNN(arch, dataset.num_features, hidden_dim, dataset.num_classes).to(device)

    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        acc = float(state["test_acc"])
        model.eval()
        return model, data, acc

    x = data.x.to(device=device, dtype=torch.float32)
    edge_index = data.edge_index.to(device=device)
    y = data.y.to(device=device)
    train_mask = data.train_mask.to(device=device)
    test_mask = data.test_mask.to(device=device)

    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    model.train()
    for _epoch in range(200):
        opt.zero_grad()
        out = model(x, edge_index)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(x, edge_index).argmax(dim=-1)
        acc = float((pred[test_mask] == y[test_mask]).float().mean().item())
    torch.save({"model": model.state_dict(), "test_acc": acc}, ckpt_path)
    return model, data, acc


def load_or_train_tu_model(
    dataset_name: str,
    arch: str,
    data_root: Path,
    ckpt_dir: Path,
    hidden_dim: int = 32,
    seed: int = 42,
    relu_after_conv2: bool = False,
    device: Optional[torch.device] = None,
) -> tuple[PyGGraphGNN, list[Data], float]:
    """Load real TUDataset (MUTAG / PROTEINS / ENZYMES) and train/cache an unmodified PyGGraphGNN."""
    if dataset_name.upper() == "MUTAG":
        return load_or_train_mutag_model(
            arch, data_root, ckpt_dir, hidden_dim=hidden_dim, seed=seed,
            relu_after_conv2=relu_after_conv2, device=device,
        )
    from torch_geometric.loader import DataLoader

    set_strict_fp32(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = TUDataset(root=str(data_root / "TUDataset"), name=dataset_name)
    graphs: list[Data] = []
    for i in range(len(dataset)):
        g = dataset[i]
        A0 = clean_undirected_adj(g.num_nodes, g.edge_index)
        if g.x is not None and g.x.numel() > 0:
            x_clean = g.x.to(torch.float32).clone()
        else:
            # Standard fixed-X clean-degree one-hot features (dim=16) for featureless social graphs (IMDB-BINARY)
            deg0 = A0.sum(dim=1).long().clamp(0, 15)
            x_clean = F.one_hot(deg0, num_classes=16).to(torch.float32)
        g_clean = Data(
            x=x_clean,
            edge_index=adj_to_edge_index(A0),
            y=g.y.to(torch.long).clone(),
        )
        graphs.append(g_clean)
    in_dim = int(graphs[0].x.size(1))
    out_dim = int(dataset.num_classes)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset_name.lower()}_{arch}_h{hidden_dim}_r2{int(relu_after_conv2)}_s{seed}.pt"
    ckpt_path = ckpt_dir / tag
    model = PyGGraphGNN(arch, in_dim, hidden_dim, out_dim, relu_after_conv2=relu_after_conv2).to(device)

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(graphs))
    n_train = int(0.8 * len(graphs))
    train_graphs = [graphs[int(i)] for i in perm[:n_train]]
    test_graphs = [graphs[int(i)] for i in perm[n_train:]]

    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        acc = float(state["test_acc"])
        model.eval()
        return model, graphs, acc

    loader = DataLoader(train_graphs, batch_size=64, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    model.train()
    for _epoch in range(100):
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.batch)
            loss = F.cross_entropy(logits, batch.y.view(-1))
            loss.backward()
            opt.step()

    model.eval()
    correct = 0
    with torch.no_grad():
        for g in test_graphs:
            pred = int(model(g.x.to(device), g.edge_index.to(device)).argmax(dim=-1).item())
            correct += int(pred == int(g.y.item()))
    acc = correct / max(len(test_graphs), 1)
    torch.save({"model": model.state_dict(), "test_acc": acc}, ckpt_path)
    return model, graphs, acc


def load_or_train_planetoid_model(
    dataset_name: str,
    arch: str,
    data_root: Path,
    ckpt_dir: Path,
    hidden_dim: int = 32,
    seed: int = 42,
    num_layers: int = 2,
    device: Optional[torch.device] = None,
) -> tuple[nn.Module, Data, float]:
    """Load real Planetoid (Cora / CiteSeer) and train/cache an unmodified 2L or 3L PyG node GNN."""
    if dataset_name.lower() == "cora" and num_layers == 2:
        return load_or_train_cora_model(arch, data_root, ckpt_dir, hidden_dim=hidden_dim, seed=seed, device=device)

    set_strict_fp32(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Planetoid(root=str(data_root / "Planetoid"), name=dataset_name)
    data = dataset[0]
    ei = to_undirected(data.edge_index)
    ei = ei[:, ei[0] != ei[1]]
    data.edge_index = ei

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    l_tag = "3l" if num_layers == 3 else ""
    tag = f"{dataset_name.lower()}_{arch}{l_tag}_h{hidden_dim}_s{seed}.pt"
    ckpt_path = ckpt_dir / tag
    if num_layers == 3:
        model: nn.Module = PyGNodeGNN3L(arch, dataset.num_features, hidden_dim, dataset.num_classes).to(device)
    else:
        model = PyGNodeGNN(arch, dataset.num_features, hidden_dim, dataset.num_classes).to(device)

    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        acc = float(state["test_acc"])
        model.eval()
        return model, data, acc

    x = data.x.to(device=device, dtype=torch.float32)
    edge_index = data.edge_index.to(device=device)
    y = data.y.to(device=device)
    train_mask = data.train_mask.to(device=device)
    test_mask = data.test_mask.to(device=device)

    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    model.train()
    for _epoch in range(200):
        opt.zero_grad()
        out = model(x, edge_index)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(x, edge_index).argmax(dim=-1)
        acc = float((pred[test_mask] == y[test_mask]).float().mean().item())
    torch.save({"model": model.state_dict(), "test_acc": acc}, ckpt_path)
    return model, data, acc
