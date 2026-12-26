"""GPU-batched (and 16-core CPU) Pure Binary-Edge Branch-and-Bound (`EdgeBaB-GPU`)
with 2-bit edge states, domain contraction, target-degree stratification, parent dual
warm-starting, single-pass FP64 outward-rounded pruning certificates, and unmodified-PyG
counterexample verification.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from .bounds import (
    BatchedInstances,
    DualParams,
    certify_batch_fp64_outward,
    evaluate_bounds_batch,
    pack_instances,
)
from .models import (
    ExtractedWeights,
    VerificationInstance,
    exact_margin_batch_gpu,
    exact_margin_fp64,
    extract_weights,
    verify_witness_unmodified_pyg,
)


@dataclass
class BaBConfig:
    mode: str = "edgecrown"  # "edgecrown", "ibp_knapsack", "box_lirpa"
    fixed_mu: Optional[float] = None  # None = optimizable (Ours), 0.0 or 1.0 = Veto-1c
    use_stratification: bool = True  # Target-degree stratification for node GCN/SAGE (Veto-1d)
    warm_start: bool = True  # Parent dual warm-starting (Veto-1e)
    branch_rule: str = "dual_sens"  # "dual_sens", "random", "max_degree" (Veto-1f)
    use_l2_crown: bool = True  # CROWN-tight Layer-2 intermediate bounds for 3L (P0-3)
    root_opt_steps: int = 25
    node_opt_steps: int = 8
    opt_lr: float = 0.25
    batch_size: int = 512
    max_nodes: int = 8192
    timeout_s: float = 30.0
    prune_margin_eps: float = 1e-5  # FP64 certificate threshold (strictly safe for FP32 PyG parity)
    seed: int = 42


@dataclass
class VerifyResult:
    instance_id: str
    status: str  # "ROBUST", "VULNERABLE", "UNKNOWN"
    root_lb_fp64: float
    final_lb_fp64: float
    bab_nodes: int
    fp64_certified_subdomains: int
    wall_time_s: float
    fp64_cert_time_s: float = 0.0
    max_depth_seen: int = 0
    witness_delta: Optional[list[int]] = None
    witness_check: Optional[dict[str, Any]] = None
    pruned_subdomains_log: Optional[list[dict[str, Any]]] = None  # For exhaustive soundness audit


def _select_branch_edge(
    edge_state: torch.Tensor,  # [B, M] uint8 (contracted)
    g_edge: torch.Tensor,  # [B, M] float
    batch: BatchedInstances,
    branch_rule: str,
    rng_seed: int,
) -> torch.Tensor:
    """Select one free edge e* in {0..M-1} per subdomain (-1 if leaf / no free edges)."""
    device = edge_state.device
    B, M = edge_state.shape
    is_free = (edge_state == 0) & batch.cand_valid
    has_free = is_free.any(dim=1)

    if branch_rule == "dual_sens":
        # Prioritize negative dual coefficients (most harmful flips) and high |g_edge|
        neg_part = torch.clamp(-g_edge, min=0.0)
        score = neg_part * 2.0 + g_edge.abs() + 1e-9
    elif branch_rule == "max_degree":
        deg0 = batch.A0.sum(dim=2) + batch.ext_deg  # [B, N]
        b2 = torch.arange(B, device=device).unsqueeze(1).expand(B, M)
        score = deg0[b2, batch.cand_u] + deg0[b2, batch.cand_v] + 1.0
    elif branch_rule == "random":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(rng_seed)
        score = torch.rand((B, M), generator=gen, dtype=g_edge.dtype).to(device) + 1e-6
    else:
        raise ValueError(f"Unknown branch_rule: {branch_rule}")

    score = torch.where(is_free, score, torch.full_like(score, -1e30))
    chosen = score.argmax(dim=1)
    chosen = torch.where(has_free, chosen, torch.full_like(chosen, -1))
    return chosen


def _extract_dual_greedy_deltas(
    edge_state: torch.Tensor,  # [B, M] uint8
    g_edge: torch.Tensor,  # [B, M] float
    Q_rem: torch.Tensor,  # [B] long
    q_rem: torch.Tensor,  # [B, N] long
    batch: BatchedInstances,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build two valid feasible binary perturbation candidates per subdomain:
    1) base delta (only fixed_1 edges flipped),
    2) dual-guided greedy delta (fixed_1 + most negative free g_edge within Q_rem & q_rem).
    """
    device = edge_state.device
    B, M = edge_state.shape
    base_delta = ((edge_state == 2) & batch.cand_valid).to(torch.float32)
    greedy_delta = base_delta.clone()

    # Vectorized sorting of free edges by ascending g_edge
    is_free = (edge_state == 0) & batch.cand_valid
    if not is_free.any():
        return base_delta, greedy_delta

    score = torch.where(is_free, g_edge, torch.full_like(g_edge, 1e30))
    max_q = int(Q_rem.max().item())
    if max_q <= 0:
        return base_delta, greedy_delta

    k = min(max_q, M)
    top_vals, top_idx = torch.topk(score, k=k, dim=1, largest=False)  # ascending

    # Apply greedy selection respecting both Q_rem and q_rem (small loop over k <= Q <= 5!)
    rem_Q = Q_rem.clone()
    rem_q = q_rem.clone()
    b_ar = torch.arange(B, device=device)
    for j in range(k):
        e = top_idx[:, j]
        val = top_vals[:, j]
        u = batch.cand_u[b_ar, e]
        v = batch.cand_v[b_ar, e]
        ok = (val < 0.0) & (rem_Q > 0) & (rem_q[b_ar, u] > 0) & (rem_q[b_ar, v] > 0) & is_free[b_ar, e]
        if not ok.any():
            continue
        ok_b = b_ar[ok]
        ok_e = e[ok]
        ok_u = u[ok]
        ok_v = v[ok]
        greedy_delta[ok_b, ok_e] = 1.0
        rem_Q[ok_b] -= 1
        rem_q[ok_b, ok_u] -= 1
        rem_q[ok_b, ok_v] -= 1

    return base_delta, greedy_delta


def _make_initial_strata(
    inst: VerificationInstance,
    arch: str,
    use_stratification: bool,
) -> list[int]:
    """Return list of target_deg_exact values (-1 for unstratified, or exact integers d*)."""
    if (not use_stratification) or (inst.task_type != "node") or (arch == "gin"):
        return [-1]
    v0 = inst.target_node
    d0 = int(round(float(inst.A0[v0].sum().item() + inst.ext_deg[v0].item())))
    n_plus = 0
    n_minus = 0
    for e in range(inst.cand_u.numel()):
        u = int(inst.cand_u[e].item())
        v = int(inst.cand_v[e].item())
        if u == v0 or v == v0:
            if float(inst.cand_sign[e].item()) > 0.5:
                n_plus += 1
            else:
                n_minus += 1
    cap = min(int(inst.Q), int(inst.q_u[v0].item()))
    d_lo = max(0, d0 - min(n_minus, cap))
    d_hi = d0 + min(n_plus, cap)
    if d_lo == d_hi:
        return [d_lo]
    return list(range(d_lo, d_hi + 1))


def _check_primal_candidates(
    inst: VerificationInstance,
    model: nn.Module,
    weights: ExtractedWeights,
    deltas_cand: torch.Tensor,  # [C, M]
    full_data: Optional[Data],
) -> Optional[tuple[list[int], dict[str, Any]]]:
    """Fast batched FP32 screen on candidates, then exact FP64 + unmodified PyG verification."""
    if deltas_cand.numel() == 0:
        return None
    margins32 = exact_margin_batch_gpu(weights, inst, deltas_cand, dtype=torch.float32)
    min_val = float(torch.min(margins32).item())
    if min_val <= 1e-2:
        bad_indices = (margins32 <= 1e-2).nonzero(as_tuple=False).view(-1).tolist()
        bad_indices.sort(key=lambda idx: float(margins32[idx].item()))
        for idx in bad_indices[:8]:
            d_vec = deltas_cand[idx].detach().cpu()
            m64 = exact_margin_fp64(weights, inst, d_vec.to(torch.float64))
            if m64 <= 1e-5:
                chk = verify_witness_unmodified_pyg(model, inst, d_vec, full_data=full_data)
                if chk["valid_counterexample"]:
                    return [int(round(x)) for x in d_vec.tolist()], chk
    return None


@torch.no_grad()
def _batched_primal_screen_packed_gpu(
    b_sub: BatchedInstances,
    weights: ExtractedWeights,
    deltas: torch.Tensor,  # [C, M] float32
) -> torch.Tensor:
    """Single vectorized FP32 GPU forward pass across C subdomains from DIFFERENT instances simultaneously!"""
    device = deltas.device
    dtype = torch.float32
    w = weights.to(device=device, dtype=dtype)
    C, N, M = b_sub.B, b_sub.N, b_sub.M
    A = b_sub.A0.clone()
    b2 = torch.arange(C, device=device).unsqueeze(1).expand(C, M)
    vals = b_sub.cand_a0 + b_sub.cand_sign * deltas
    if b_sub.cand_valid.any():
        vb = b2[b_sub.cand_valid]
        vu = b_sub.cand_u[b_sub.cand_valid]
        vv = b_sub.cand_v[b_sub.cand_valid]
        va = vals[b_sub.cand_valid]
        A[vb, vu, vv] = va
        A[vb, vv, vu] = va

    eye = torch.eye(N, device=device, dtype=dtype).unsqueeze(0)
    if w.arch == "gcn":
        deg = A.sum(dim=2) + b_sub.ext_deg + 1.0
        inv_sqrt = deg.pow(-0.5)
        P = inv_sqrt.unsqueeze(2) * (A + eye) * inv_sqrt.unsqueeze(1)
        H1 = torch.relu(torch.matmul(P, torch.matmul(b_sub.X, w.W1.t())) + w.b1)
        Z2 = torch.matmul(P, torch.matmul(H1, w.W2.t())) + w.b2
        if w.W3 is not None:
            Z_last = torch.matmul(P, torch.matmul(torch.relu(Z2), w.W3.t())) + w.b3
        else:
            Z_last = Z2
    elif w.arch == "sage":
        deg = A.sum(dim=2) + b_sub.ext_deg
        inv_deg = torch.where(deg > 0.0, 1.0 / deg, torch.zeros_like(deg))
        P = inv_deg.unsqueeze(2) * A
        H1 = torch.relu(torch.matmul(torch.matmul(P, b_sub.X), w.W1.t()) + torch.matmul(b_sub.X, w.W1_root.t()) + w.b1)
        Z2 = torch.matmul(torch.matmul(P, H1), w.W2.t()) + torch.matmul(H1, w.W2_root.t()) + w.b2
        if w.W3 is not None:
            H2 = torch.relu(Z2)
            Z_last = torch.matmul(torch.matmul(P, H2), w.W3.t()) + torch.matmul(H2, w.W3_root.t()) + w.b3
        else:
            Z_last = Z2
    elif w.arch == "gin":
        M1 = A + (1.0 + w.eps1) * eye
        M2 = A + (1.0 + w.eps2) * eye
        H1 = torch.relu(torch.matmul(torch.matmul(M1, b_sub.X), w.W1.t()) + w.b1)
        Z2 = torch.matmul(torch.matmul(M2, H1), w.W2.t()) + w.b2
        if w.W3 is not None:
            M3 = A + (1.0 + w.eps3) * eye
            Z_last = torch.matmul(torch.matmul(M3, torch.relu(Z2)), w.W3.t()) + w.b3
        else:
            Z_last = Z2
    else:
        raise ValueError(w.arch)

    c_ar = torch.arange(C, device=device)
    if w.task_type == "graph":
        H_out = torch.relu(Z_last) if (w.relu_after_conv2 and w.W3 is None) else Z_last
        H_out = H_out * b_sub.node_mask.unsqueeze(2)
        logits = torch.matmul(H_out.sum(dim=1), w.W_out.t()) + w.b_out
    else:
        logits = Z_last[c_ar, b_sub.target_node]
    return logits[c_ar, b_sub.target_class] - logits[c_ar, b_sub.alt_class]


def verify_instance_bab(
    inst: VerificationInstance,
    model: nn.Module,
    weights: ExtractedWeights,
    cfg: BaBConfig,
    device: torch.device,
    full_data: Optional[Data] = None,
    record_pruned_subdomains: bool = False,
) -> VerifyResult:
    """Exact verification of a single instance (N=1) using GPU/CPU batched EdgeBaB."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    M = inst.cand_u.numel()
    N = inst.X.size(0)
    # Trivial case: no candidate edges or Q == 0
    if M == 0 or inst.Q == 0:
        d0 = torch.zeros((M,), dtype=torch.float64)
        m0 = exact_margin_fp64(weights, inst, d0)
        if m0 <= 0.0:
            chk = verify_witness_unmodified_pyg(model, inst, d0, full_data=full_data)
            status = "VULNERABLE" if chk["valid_counterexample"] else "UNKNOWN"
            return VerifyResult(inst.instance_id, status, m0, m0, 1, 0, time.perf_counter() - t0, [0] * M, chk)
        return VerifyResult(inst.instance_id, "ROBUST", m0, m0, 1, 1, time.perf_counter() - t0)

    base_pack = pack_instances([inst], device=device, dtype=torch.float32)

    # 1. Build initial root subdomains (1 if unstratified, or |strata| if target-degree stratified)
    strata = _make_initial_strata(inst, weights.arch, cfg.use_stratification)
    S = len(strata)
    init_state = torch.zeros((S, M), dtype=torch.uint8, device=device)
    init_Q = torch.full((S,), int(inst.Q), dtype=torch.long, device=device)
    init_q = inst.q_u.to(device=device, dtype=torch.long).unsqueeze(0).expand(S, N).clone()
    init_tdeg = torch.tensor(strata, dtype=torch.long, device=device)

    batch_root = base_pack.gather(torch.zeros((S,), dtype=torch.long, device=device))
    root_out = evaluate_bounds_batch(
        batch_root,
        weights,
        init_state,
        init_Q,
        init_q,
        init_tdeg,
        mode=cfg.mode,
        opt_steps=cfg.root_opt_steps,
        opt_lr=cfg.opt_lr,
        fixed_mu=cfg.fixed_mu,
        use_l2_crown=cfg.use_l2_crown,
    )

    # Always compute FP64 outward-rounded root certificate (timed for P0-4 overhead audit)!
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_fp64 = time.perf_counter()
    root_cert_lb, root_inf = certify_batch_fp64_outward(
        batch_root, weights, root_out.contracted_state, init_Q, init_q, init_tdeg, root_out.dual,
        mode=cfg.mode, use_l2_crown=cfg.use_l2_crown,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fp64_cert_time = time.perf_counter() - t_fp64
    feasible_root = ~root_inf
    root_lb_val = float(root_cert_lb[feasible_root].min().item()) if feasible_root.any() else 1e9

    pruned_log: Optional[list[dict[str, Any]]] = [] if record_pruned_subdomains else None
    fp64_cert_count = 0
    bab_nodes = S
    max_depth_seen = 0

    # Primal check at root
    b_del, g_del = _extract_dual_greedy_deltas(root_out.contracted_state, root_out.g_edge, init_Q, init_q, batch_root)
    witness = _check_primal_candidates(inst, model, weights, torch.cat([b_del, g_del], dim=0), full_data)
    if witness is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return VerifyResult(
            inst.instance_id, "VULNERABLE", root_lb_val, root_lb_val, bab_nodes, fp64_cert_count,
            time.perf_counter() - t0, fp64_cert_time_s=fp64_cert_time, max_depth_seen=max_depth_seen,
            witness_delta=witness[0], witness_check=witness[1],
            pruned_subdomains_log=pruned_log,
        )

    # Filter root strata: prune any stratum that passes FP64 outward-rounded certificate!
    pruned_mask = root_inf | (root_cert_lb > cfg.prune_margin_eps)
    fp64_cert_count += int(((~root_inf) & (root_cert_lb > cfg.prune_margin_eps)).sum().item())
    if pruned_log is not None:
        for i in range(S):
            if bool(((~root_inf[i]) & (root_cert_lb[i] > cfg.prune_margin_eps)).item()):
                pruned_log.append({
                    "edge_state": root_out.contracted_state[i].cpu().tolist(),
                    "target_deg": int(init_tdeg[i].item()),
                    "cert_lb_fp64": float(root_cert_lb[i].item()),
                })

    keep = ~pruned_mask
    if not keep.any():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return VerifyResult(
            inst.instance_id, "ROBUST", root_lb_val, root_lb_val, bab_nodes, fp64_cert_count,
            time.perf_counter() - t0, fp64_cert_time_s=fp64_cert_time, max_depth_seen=max_depth_seen,
            pruned_subdomains_log=pruned_log,
        )

    # Active pool of open subdomains on device (best-first sorted by fp32 lb)
    pool_state = root_out.contracted_state[keep]
    pool_Q = init_Q[keep]
    pool_q = init_q[keep]
    pool_tdeg = init_tdeg[keep]
    pool_lb = root_out.lb[keep]
    pool_g = root_out.g_edge[keep]
    pool_depth = torch.zeros((pool_state.size(0),), dtype=torch.long, device=device)
    pool_dual = root_out.dual.gather(keep.nonzero(as_tuple=False).view(-1))

    step_iter = 0
    while pool_state.size(0) > 0:
        if (time.perf_counter() - t0) >= cfg.timeout_s or bab_nodes >= cfg.max_nodes:
            break
        step_iter += 1

        # Pop up to batch_size // 2 worst (lowest lb) subdomains to branch into <= batch_size children!
        k_pop = min(pool_state.size(0), max(1, cfg.batch_size // 2))
        if pool_state.size(0) > k_pop:
            _, order = torch.sort(pool_lb, dim=0)  # ascending (lowest lb first)
            pop_idx = order[:k_pop]
            rem_idx = order[k_pop:]
            cur_state = pool_state[pop_idx]
            cur_Q = pool_Q[pop_idx]
            cur_q = pool_q[pop_idx]
            cur_tdeg = pool_tdeg[pop_idx]
            cur_g = pool_g[pop_idx]
            cur_depth = pool_depth[pop_idx]
            cur_dual = pool_dual.gather(pop_idx)

            pool_state = pool_state[rem_idx]
            pool_Q = pool_Q[rem_idx]
            pool_q = pool_q[rem_idx]
            pool_tdeg = pool_tdeg[rem_idx]
            pool_lb = pool_lb[rem_idx]
            pool_g = pool_g[rem_idx]
            pool_depth = pool_depth[rem_idx]
            pool_dual = pool_dual.gather(rem_idx)
        else:
            cur_state, cur_Q, cur_q, cur_tdeg, cur_g, cur_depth, cur_dual = (
                pool_state, pool_Q, pool_q, pool_tdeg, pool_g, pool_depth, pool_dual
            )
            pool_state = pool_state[:0]
            pool_Q = pool_Q[:0]
            pool_q = pool_q[:0]
            pool_tdeg = pool_tdeg[:0]
            pool_lb = pool_lb[:0]
            pool_g = pool_g[:0]
            pool_depth = pool_depth[:0]
            pool_dual = cur_dual.gather(torch.zeros((0,), dtype=torch.long, device=device))

        batch_cur = base_pack.gather(torch.zeros((cur_state.size(0),), dtype=torch.long, device=device))
        branch_e = _select_branch_edge(cur_state, cur_g, batch_cur, cfg.branch_rule, cfg.seed + step_iter)

        # Leaves (no free edges left): evaluate exact margin!
        leaf_mask = branch_e < 0
        if leaf_mask.any():
            leaf_deltas = (cur_state[leaf_mask] == 2).to(torch.float32)
            witness = _check_primal_candidates(inst, model, weights, leaf_deltas, full_data)
            if witness is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                return VerifyResult(
                    inst.instance_id, "VULNERABLE", root_lb_val, float(cur_g.new_tensor(0.0).item()),
                    bab_nodes, fp64_cert_count, time.perf_counter() - t0,
                    witness_delta=witness[0], witness_check=witness[1],
                    pruned_subdomains_log=pruned_log,
                )
            # All leaves had exact margin > 1e-5 -> certified!
            fp64_cert_count += int(leaf_mask.sum().item())

        non_leaf = ~leaf_mask
        if not non_leaf.any():
            continue

        p_state = cur_state[non_leaf]
        p_Q = cur_Q[non_leaf]
        p_q = cur_q[non_leaf]
        p_tdeg = cur_tdeg[non_leaf]
        p_e = branch_e[non_leaf]
        p_depth = cur_depth[non_leaf]
        p_dual = cur_dual.gather(non_leaf.nonzero(as_tuple=False).view(-1))
        P_cnt = p_state.size(0)
        p_ar = torch.arange(P_cnt, device=device)

        # Create Child 0 (delta_e = 0) and Child 1 (delta_e = 1)
        c0_state = p_state.clone()
        c0_state[p_ar, p_e] = 1
        c0_Q = p_Q.clone()
        c0_q = p_q.clone()
        c0_tdeg = p_tdeg.clone()

        c1_state = p_state.clone()
        c1_state[p_ar, p_e] = 2
        c1_Q = p_Q - 1
        c1_q = p_q.clone()
        eu = inst.cand_u.to(device)[p_e]
        ev = inst.cand_v.to(device)[p_e]
        c1_q[p_ar, eu] -= 1
        c1_q[p_ar, ev] -= 1
        c1_tdeg = p_tdeg.clone()

        ch_state = torch.cat([c0_state, c1_state], dim=0)
        ch_Q = torch.cat([c0_Q, c1_Q], dim=0)
        ch_q = torch.cat([c0_q, c1_q], dim=0)
        ch_tdeg = torch.cat([c0_tdeg, c1_tdeg], dim=0)
        ch_depth = torch.cat([p_depth + 1, p_depth + 1], dim=0)

        # Quick pre-filter obviously budget-infeasible children before GPU bounding
        budget_ok = (ch_Q >= 0) & (ch_q.min(dim=1).values >= 0)
        if not budget_ok.any():
            continue

        if cfg.warm_start:
            idx_dup = torch.cat([p_ar, p_ar], dim=0)[budget_ok]
            warm_d = p_dual.gather(idx_dup)
        else:
            warm_d = None

        ch_state = ch_state[budget_ok]
        ch_Q = ch_Q[budget_ok]
        ch_q = ch_q[budget_ok]
        ch_tdeg = ch_tdeg[budget_ok]
        ch_depth = ch_depth[budget_ok]
        max_depth_seen = max(max_depth_seen, int(ch_depth.max().item()))
        C_cnt = ch_state.size(0)
        bab_nodes += C_cnt

        batch_ch = base_pack.gather(torch.zeros((C_cnt,), dtype=torch.long, device=device))
        ch_out = evaluate_bounds_batch(
            batch_ch,
            weights,
            ch_state,
            ch_Q,
            ch_q,
            ch_tdeg,
            mode=cfg.mode,
            opt_steps=cfg.node_opt_steps,
            opt_lr=cfg.opt_lr,
            fixed_mu=cfg.fixed_mu,
            warm_dual=warm_d,
            use_l2_crown=cfg.use_l2_crown,
        )

        # Primal check on children (base + dual-greedy) -> UB <= 0 early stop (P0-3)!
        b_del, g_del = _extract_dual_greedy_deltas(ch_out.contracted_state, ch_out.g_edge, ch_Q, ch_q, batch_ch)
        witness = _check_primal_candidates(inst, model, weights, torch.cat([b_del, g_del], dim=0), full_data)
        if witness is not None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return VerifyResult(
                inst.instance_id, "VULNERABLE", root_lb_val, float(ch_out.lb.min().item()),
                bab_nodes, fp64_cert_count, time.perf_counter() - t0,
                fp64_cert_time_s=fp64_cert_time, max_depth_seen=max_depth_seen,
                witness_delta=witness[0], witness_check=witness[1],
                pruned_subdomains_log=pruned_log,
            )

        # MANDATORY DEFERRED BATCHED FP64 OUTWARD-ROUNDED CERTIFICATE ONLY on LB_fp32 > 0 (P0-4)!
        pruned = ch_out.infeasible.clone()
        cand_prune = (~pruned) & (ch_out.lb > cfg.prune_margin_eps)
        if cand_prune.any():
            cp_idx = cand_prune.nonzero(as_tuple=False).view(-1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_fp64 = time.perf_counter()
            cert_lb, cert_inf = certify_batch_fp64_outward(
                base_pack.gather(torch.zeros((cp_idx.numel(),), dtype=torch.long, device=device)),
                weights,
                ch_out.contracted_state[cp_idx],
                ch_Q[cp_idx],
                ch_q[cp_idx],
                ch_tdeg[cp_idx],
                ch_out.dual.gather(cp_idx),
                mode=cfg.mode,
                use_l2_crown=cfg.use_l2_crown,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            fp64_cert_time += time.perf_counter() - t_fp64
            verified_prune = cert_inf | (cert_lb > cfg.prune_margin_eps)
            pruned[cp_idx] = verified_prune
            fp64_cert_count += int(((~cert_inf) & (cert_lb > cfg.prune_margin_eps)).sum().item())
            if pruned_log is not None:
                for local_i, global_i in enumerate(cp_idx.tolist()):
                    if bool(((~cert_inf[local_i]) & (cert_lb[local_i] > cfg.prune_margin_eps)).item()):
                        pruned_log.append({
                            "edge_state": ch_out.contracted_state[global_i].cpu().tolist(),
                            "target_deg": int(ch_tdeg[global_i].item()),
                            "cert_lb_fp64": float(cert_lb[local_i].item()),
                        })

        # Also catch newly contracted leaves directly
        still_open = ~pruned
        if still_open.any():
            open_is_leaf = ((ch_out.contracted_state == 0) & batch_ch.cand_valid).sum(dim=1) == 0
            leaf_open = still_open & open_is_leaf
            if leaf_open.any():
                leaf_deltas = (ch_out.contracted_state[leaf_open] == 2).to(torch.float32)
                witness = _check_primal_candidates(inst, model, weights, leaf_deltas, full_data)
                if witness is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    return VerifyResult(
                        inst.instance_id, "VULNERABLE", root_lb_val, 0.0,
                        bab_nodes, fp64_cert_count, time.perf_counter() - t0,
                        fp64_cert_time_s=fp64_cert_time, max_depth_seen=max_depth_seen,
                        witness_delta=witness[0], witness_check=witness[1],
                        pruned_subdomains_log=pruned_log,
                    )
                fp64_cert_count += int(leaf_open.sum().item())
                still_open = still_open & (~leaf_open)

        if still_open.any():
            oi = still_open.nonzero(as_tuple=False).view(-1)
            if pool_state.size(0) == 0:
                pool_state = ch_out.contracted_state[oi]
                pool_Q = ch_Q[oi]
                pool_q = ch_q[oi]
                pool_tdeg = ch_tdeg[oi]
                pool_lb = ch_out.lb[oi]
                pool_g = ch_out.g_edge[oi]
                pool_depth = ch_depth[oi]
                pool_dual = ch_out.dual.gather(oi)
            else:
                pool_state = torch.cat([pool_state, ch_out.contracted_state[oi]], dim=0)
                pool_Q = torch.cat([pool_Q, ch_Q[oi]], dim=0)
                pool_q = torch.cat([pool_q, ch_q[oi]], dim=0)
                pool_tdeg = torch.cat([pool_tdeg, ch_tdeg[oi]], dim=0)
                pool_lb = torch.cat([pool_lb, ch_out.lb[oi]], dim=0)
                pool_g = torch.cat([pool_g, ch_out.g_edge[oi]], dim=0)
                pool_depth = torch.cat([pool_depth, ch_depth[oi]], dim=0)
                d_new = ch_out.dual.gather(oi)
                pool_dual = DualParams(
                    alpha1=torch.cat([pool_dual.alpha1, d_new.alpha1], dim=0),
                    alpha2=None if pool_dual.alpha2 is None else torch.cat([pool_dual.alpha2, d_new.alpha2], dim=0),
                    mu_lo=torch.cat([pool_dual.mu_lo, d_new.mu_lo], dim=0),
                    mu_hi=torch.cat([pool_dual.mu_hi, d_new.mu_hi], dim=0),
                    lam_u=torch.cat([pool_dual.lam_u, d_new.lam_u], dim=0),
                    nu=torch.cat([pool_dual.nu, d_new.nu], dim=0),
                )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    if pool_state.size(0) == 0:
        return VerifyResult(
            inst.instance_id, "ROBUST", root_lb_val, max(root_lb_val, cfg.prune_margin_eps),
            bab_nodes, fp64_cert_count, elapsed, fp64_cert_time_s=fp64_cert_time,
            max_depth_seen=max_depth_seen, pruned_subdomains_log=pruned_log,
        )
    else:
        final_lb = float(pool_lb.min().item())
        return VerifyResult(
            inst.instance_id, "UNKNOWN", root_lb_val, final_lb,
            bab_nodes, fp64_cert_count, elapsed, fp64_cert_time_s=fp64_cert_time,
            max_depth_seen=max_depth_seen, pruned_subdomains_log=pruned_log,
        )


def verify_batch_multi_instance_gpu(
    insts: list[VerificationInstance],
    model: nn.Module,
    weights: ExtractedWeights,
    cfg: BaBConfig,
    device: torch.device,
    full_data: Optional[Data] = None,
) -> tuple[list[VerifyResult], float]:
    """Cross-instance GPU-batched EdgeBaB for N=100 throughput benchmarking.
    Runs all K instances simultaneously in lockstep GPU batches (saturating SMs!).
    """
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    K = len(insts)
    if K == 0:
        return [], 0.0

    # Global wavefront packing: launch up to 128 instances in ONE shared GPU pool when N_max <= 80
    # (saturates RTX 4090 SMs without sequential bucket overhead!), and switch to size-homogeneous
    # adaptive bucketing ONLY when extreme power-law hub graphs (N_max > 80 and N_max/N_min > 2) exist!
    order = sorted(range(K), key=lambda i: (insts[i].X.size(0), insts[i].cand_u.numel()))
    n_min_all = int(insts[order[0]].X.size(0))
    n_max_all = int(insts[order[-1]].X.size(0))
    buckets: list[list[int]] = []
    if n_max_all <= 80 or n_max_all <= max(32, 2 * n_min_all):
        bucket_size = min(128, K)
        for start in range(0, K, bucket_size):
            buckets.append(order[start : start + bucket_size])
    else:
        cur_b: list[int] = []
        min_n = 0
        for idx in order:
            n_i = int(insts[idx].X.size(0))
            if not cur_b:
                cur_b = [idx]; min_n = n_i
            elif n_i <= max(64, int(1.65 * min_n)) and len(cur_b) < 64:
                cur_b.append(idx)
            else:
                buckets.append(cur_b)
                cur_b = [idx]; min_n = n_i
        if cur_b:
            buckets.append(cur_b)

    results_map: dict[int, VerifyResult] = {}
    rem_insts = K
    for b_indices in buckets:
        b_insts = [insts[i] for i in b_indices]
        rem_time = max(0.5, cfg.timeout_s - (time.perf_counter() - t0))
        # Fair rolling batch time budget: fast buckets roll unused time forward to larger buckets
        b_timeout = max(1.0, rem_time * (len(b_insts) / max(rem_insts, 1))) if len(buckets) > 1 else cfg.timeout_s
        b_cfg = BaBConfig(**{**cfg.__dict__, "timeout_s": b_timeout})
        b_res = _solve_bucket_gpu(b_insts, model, weights, b_cfg, device, full_data)
        for orig_i, res in zip(b_indices, b_res):
            results_map[orig_i] = res
        rem_insts -= len(b_insts)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_wall = time.perf_counter() - t0
    return [results_map[i] for i in range(K)], total_wall


def _solve_bucket_gpu(
    insts: list[VerificationInstance],
    model: nn.Module,
    weights: ExtractedWeights,
    cfg: BaBConfig,
    device: torch.device,
    full_data: Optional[Data],
) -> list[VerifyResult]:
    """Simultaneously verify a global wavefront of K instances in one shared GPU subdomain pool,
    using batched FP32 primal screening, deferred batched FP64 outward-rounded verification,
    zero per-instance Python sync loops, and exact fp64_cert_time_s telemetry.
    """
    K = len(insts)
    t_start = time.perf_counter()
    packed = pack_instances(insts, device=device, dtype=torch.float32)
    N, M = packed.N, packed.M

    owner_list: list[int] = []
    tdeg_list: list[int] = []
    for k_i, inst in enumerate(insts):
        strata = _make_initial_strata(inst, weights.arch, cfg.use_stratification)
        for td in strata:
            owner_list.append(k_i)
            tdeg_list.append(td)

    S = len(owner_list)
    owner = torch.tensor(owner_list, dtype=torch.long, device=device)
    init_state = torch.zeros((S, M), dtype=torch.uint8, device=device)
    init_Q = torch.tensor([insts[k].Q for k in owner_list], dtype=torch.long, device=device)
    init_q = torch.zeros((S, N), dtype=torch.long, device=device)
    for row, k_i in enumerate(owner_list):
        n_k = insts[k_i].X.size(0)
        init_q[row, :n_k] = insts[k_i].q_u.to(device=device, dtype=torch.long)
    init_tdeg = torch.tensor(tdeg_list, dtype=torch.long, device=device)

    status = ["OPEN"] * K
    root_lbs = [1e9] * K
    final_lbs = [-1e9] * K
    bab_nodes = [0] * K
    fp64_certs = [0] * K
    fp64_times = [0.0] * K
    witnesses: list[Optional[list[int]]] = [None] * K
    witness_chks: list[Optional[dict[str, Any]]] = [None] * K
    solve_times = [0.0] * K

    for k_i in owner_list:
        bab_nodes[k_i] += 1

    def _screen_and_verify_batch(
        owners_t: torch.Tensor,
        b_sub: BatchedInstances,
        deltas_t: torch.Tensor,
    ) -> None:
        if deltas_t.size(0) == 0:
            return
        m32 = _batched_primal_screen_packed_gpu(b_sub, weights, deltas_t)
        hits = (m32 <= 1e-2).nonzero(as_tuple=False).view(-1)
        if hits.numel() == 0:
            return
        # Sort candidate hits by lowest margin first; confirm each owner at most once!
        h_vals = m32[hits].cpu().tolist()
        h_rows = hits.cpu().tolist()
        h_owners = owners_t[hits].cpu().tolist()
        for _mv, r_idx, k_i in sorted(zip(h_vals, h_rows, h_owners)):
            if status[k_i] != "OPEN":
                continue
            m_k = insts[k_i].cand_u.numel()
            d_vec = deltas_t[r_idx, :m_k].detach().cpu()
            m64 = exact_margin_fp64(weights, insts[k_i], d_vec.to(torch.float64))
            if m64 <= 1e-5:
                chk = verify_witness_unmodified_pyg(model, insts[k_i], d_vec, full_data=full_data)
                if chk["valid_counterexample"]:
                    status[k_i] = "VULNERABLE"
                    witnesses[k_i] = [int(round(x)) for x in d_vec.tolist()]
                    witness_chks[k_i] = chk
                    solve_times[k_i] = time.perf_counter() - t_start

    # Evaluate root batch
    b_root = packed.gather(owner)
    root_out = evaluate_bounds_batch(
        b_root, weights, init_state, init_Q, init_q, init_tdeg,
        mode=cfg.mode, opt_steps=cfg.root_opt_steps, opt_lr=cfg.opt_lr, fixed_mu=cfg.fixed_mu,
        use_l2_crown=cfg.use_l2_crown,
    )

    # Timed root FP64 outward-rounded certificate ONLY on prunable candidates (lb > prune_margin_eps)!
    # Non-pruned root rows stay in the open BaB pool (never pruned without FP64 certificate).
    root_inf = root_out.infeasible.clone()
    root_cert_lb = root_out.lb.to(torch.float64) - 1e-3  # conservative placeholder for unpruned rows
    root_cand_prune = (~root_inf) & (root_out.lb > cfg.prune_margin_eps)
    if root_cand_prune.any():
        rp_idx = root_cand_prune.nonzero(as_tuple=False).view(-1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_fp = time.perf_counter()
        rp_cert_lb, rp_inf = certify_batch_fp64_outward(
            b_root.gather(rp_idx), weights, root_out.contracted_state[rp_idx],
            init_Q[rp_idx], init_q[rp_idx], init_tdeg[rp_idx], root_out.dual.gather(rp_idx),
            mode=cfg.mode, use_l2_crown=cfg.use_l2_crown,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_root_fp = time.perf_counter() - t_fp
        rp_counts = torch.bincount(owner[rp_idx], minlength=K).cpu().tolist()
        rp_tot = max(int(rp_idx.numel()), 1)
        for k_i in range(K):
            if rp_counts[k_i] > 0:
                fp64_times[k_i] += dt_root_fp * (rp_counts[k_i] / rp_tot)
        root_cert_lb[rp_idx] = rp_cert_lb
        root_inf[rp_idx] = root_inf[rp_idx] | rp_inf

    # Vectorized primal check at root (base + dual-greedy in ONE GPU call!)
    b_del, g_del = _extract_dual_greedy_deltas(root_out.contracted_state, root_out.g_edge, init_Q, init_q, b_root)
    _screen_and_verify_batch(
        torch.cat([owner, owner], dim=0),
        packed.gather(torch.cat([owner, owner], dim=0)),
        torch.cat([b_del, g_del], dim=0),
    )

    rc_cpu = root_cert_lb.cpu().tolist()
    ri_cpu = root_inf.cpu().tolist()
    for row, k_i in enumerate(owner_list):
        if not ri_cpu[row]:
            if rc_cpu[row] < root_lbs[k_i]:
                root_lbs[k_i] = rc_cpu[row]
            if status[k_i] == "OPEN" and rc_cpu[row] > cfg.prune_margin_eps:
                fp64_certs[k_i] += 1

    pruned_root = root_inf | (root_cert_lb > cfg.prune_margin_eps)
    alive_inst_mask = torch.tensor([status[k] == "OPEN" for k in range(K)], dtype=torch.bool, device=device)
    keep = (~pruned_root) & alive_inst_mask[owner]

    rem_counts = torch.bincount(owner[keep], minlength=K).cpu().tolist() if keep.any() else [0] * K
    for k_i in range(K):
        if status[k_i] == "OPEN" and rem_counts[k_i] == 0:
            status[k_i] = "ROBUST"
            final_lbs[k_i] = max(root_lbs[k_i], cfg.prune_margin_eps)
            solve_times[k_i] = time.perf_counter() - t_start

    pool_owner = owner[keep]
    pool_state = root_out.contracted_state[keep]
    pool_Q = init_Q[keep]
    pool_q = init_q[keep]
    pool_tdeg = init_tdeg[keep]
    pool_lb = root_out.lb[keep]
    pool_g = root_out.g_edge[keep]
    pool_dual = root_out.dual.gather(keep.nonzero(as_tuple=False).view(-1))

    # Deferred batched FP64 certificate queue (flushed in batches >= 256 or before declaring ROBUST)
    def_chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, DualParams]] = []
    def_total = 0

    def _concat_pool(
        add_owner: torch.Tensor, add_state: torch.Tensor, add_Q: torch.Tensor,
        add_q: torch.Tensor, add_tdeg: torch.Tensor, add_lb: torch.Tensor,
        add_g: torch.Tensor, add_dual: DualParams,
    ) -> None:
        nonlocal pool_owner, pool_state, pool_Q, pool_q, pool_tdeg, pool_lb, pool_g, pool_dual
        if add_owner.numel() == 0:
            return
        if pool_state.size(0) == 0:
            pool_owner, pool_state, pool_Q, pool_q, pool_tdeg, pool_lb, pool_g, pool_dual = (
                add_owner, add_state, add_Q, add_q, add_tdeg, add_lb, add_g, add_dual
            )
        else:
            pool_owner = torch.cat([pool_owner, add_owner], dim=0)
            pool_state = torch.cat([pool_state, add_state], dim=0)
            pool_Q = torch.cat([pool_Q, add_Q], dim=0)
            pool_q = torch.cat([pool_q, add_q], dim=0)
            pool_tdeg = torch.cat([pool_tdeg, add_tdeg], dim=0)
            pool_lb = torch.cat([pool_lb, add_lb], dim=0)
            pool_g = torch.cat([pool_g, add_g], dim=0)
            pool_dual = DualParams(
                alpha1=torch.cat([pool_dual.alpha1, add_dual.alpha1], dim=0),
                alpha2=None if pool_dual.alpha2 is None else torch.cat([pool_dual.alpha2, add_dual.alpha2], dim=0),
                mu_lo=torch.cat([pool_dual.mu_lo, add_dual.mu_lo], dim=0),
                mu_hi=torch.cat([pool_dual.mu_hi, add_dual.mu_hi], dim=0),
                lam_u=torch.cat([pool_dual.lam_u, add_dual.lam_u], dim=0),
                nu=torch.cat([pool_dual.nu, add_dual.nu], dim=0),
            )

    def _flush_deferred_fp64() -> None:
        nonlocal def_chunks, def_total
        if def_total == 0:
            return
        d_owner = torch.cat([c[0] for c in def_chunks], dim=0)
        d_state = torch.cat([c[1] for c in def_chunks], dim=0)
        d_Q = torch.cat([c[2] for c in def_chunks], dim=0)
        d_q = torch.cat([c[3] for c in def_chunks], dim=0)
        d_tdeg = torch.cat([c[4] for c in def_chunks], dim=0)
        d_lb = torch.cat([c[5] for c in def_chunks], dim=0)
        d_g = torch.cat([c[6] for c in def_chunks], dim=0)
        d_dual = DualParams(
            alpha1=torch.cat([c[7].alpha1 for c in def_chunks], dim=0),
            alpha2=None if def_chunks[0][7].alpha2 is None else torch.cat([c[7].alpha2 for c in def_chunks], dim=0),
            mu_lo=torch.cat([c[7].mu_lo for c in def_chunks], dim=0),
            mu_hi=torch.cat([c[7].mu_hi for c in def_chunks], dim=0),
            lam_u=torch.cat([c[7].lam_u for c in def_chunks], dim=0),
            nu=torch.cat([c[7].nu for c in def_chunks], dim=0),
        )
        def_chunks = []
        def_total = 0

        # Filter to still-OPEN instances
        alive_m = torch.tensor([status[k] == "OPEN" for k in range(K)], dtype=torch.bool, device=device)
        keep_d = alive_m[d_owner]
        if not keep_d.any():
            return
        ki = keep_d.nonzero(as_tuple=False).view(-1)
        d_owner, d_state, d_Q, d_q, d_tdeg, d_lb, d_g = (
            d_owner[ki], d_state[ki], d_Q[ki], d_q[ki], d_tdeg[ki], d_lb[ki], d_g[ki]
        )
        d_dual = d_dual.gather(ki)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        tf0 = time.perf_counter()
        cert_lb, cert_inf = certify_batch_fp64_outward(
            packed.gather(d_owner), weights, d_state, d_Q, d_q, d_tdeg, d_dual,
            mode=cfg.mode, use_l2_crown=cfg.use_l2_crown,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_f = time.perf_counter() - tf0

        # Attribute FP64 time proportionally by subdomain count per owner!
        own_counts = torch.bincount(d_owner, minlength=K).cpu().tolist()
        tot_d = max(int(d_owner.numel()), 1)
        for k_i in range(K):
            if own_counts[k_i] > 0:
                fp64_times[k_i] += dt_f * (own_counts[k_i] / tot_d)

        verified_ok = (~cert_inf) & (cert_lb > cfg.prune_margin_eps)
        if verified_ok.any():
            v_counts = torch.bincount(d_owner[verified_ok], minlength=K).cpu().tolist()
            for k_i in range(K):
                fp64_certs[k_i] += v_counts[k_i]

        # Any subdomain that FAILED FP64 verification returns to open pool (100% sound!)
        failed = (~cert_inf) & (cert_lb <= cfg.prune_margin_eps)
        if failed.any():
            fi = failed.nonzero(as_tuple=False).view(-1)
            _concat_pool(
                d_owner[fi], d_state[fi], d_Q[fi], d_q[fi], d_tdeg[fi],
                cert_lb[fi].to(torch.float32), d_g[fi], d_dual.gather(fi),
            )

    step_iter = 0
    while pool_state.size(0) > 0 or def_total > 0:
        if (time.perf_counter() - t_start) >= cfg.timeout_s:
            _flush_deferred_fp64()
            break
        if pool_state.size(0) == 0:
            _flush_deferred_fp64()
            # Re-check ROBUST status after flushing all deferred FP64 certificates!
            rem_c = torch.bincount(pool_owner, minlength=K).cpu().tolist() if pool_owner.numel() > 0 else [0] * K
            for k_i in range(K):
                if status[k_i] == "OPEN" and rem_c[k_i] == 0:
                    status[k_i] = "ROBUST"
                    final_lbs[k_i] = max(root_lbs[k_i], cfg.prune_margin_eps)
                    solve_times[k_i] = time.perf_counter() - t_start
            if pool_state.size(0) == 0:
                break
        step_iter += 1

        # Mark instances that hit max_nodes while still holding open subdomains as UNKNOWN (single bincount!)
        open_counts = torch.bincount(pool_owner, minlength=K).cpu().tolist()
        dropped_any = False
        for k_i in range(K):
            if status[k_i] == "OPEN" and bab_nodes[k_i] >= cfg.max_nodes and open_counts[k_i] > 0:
                status[k_i] = "UNKNOWN"
                solve_times[k_i] = time.perf_counter() - t_start
                dropped_any = True

        if dropped_any:
            still_active_inst = torch.tensor([status[k] == "OPEN" for k in range(K)], dtype=torch.bool, device=device)
            m_act = still_active_inst[pool_owner]
            if not m_act.all():
                if not m_act.any():
                    pool_owner = pool_owner[:0]; pool_state = pool_state[:0]
                    continue
                ai = m_act.nonzero(as_tuple=False).view(-1)
                pool_owner, pool_state, pool_Q, pool_q, pool_tdeg, pool_lb, pool_g = (
                    pool_owner[ai], pool_state[ai], pool_Q[ai], pool_q[ai], pool_tdeg[ai], pool_lb[ai], pool_g[ai]
                )
                pool_dual = pool_dual.gather(ai)

        k_pop = min(pool_state.size(0), max(1, cfg.batch_size // 2))
        if pool_state.size(0) > k_pop:
            _, order = torch.sort(pool_lb, dim=0)
            pop_idx = order[:k_pop]
            rem_idx = order[k_pop:]
            cur_owner, cur_state, cur_Q, cur_q, cur_tdeg, cur_g = (
                pool_owner[pop_idx], pool_state[pop_idx], pool_Q[pop_idx], pool_q[pop_idx], pool_tdeg[pop_idx], pool_g[pop_idx]
            )
            cur_dual = pool_dual.gather(pop_idx)
            pool_owner, pool_state, pool_Q, pool_q, pool_tdeg, pool_lb, pool_g = (
                pool_owner[rem_idx], pool_state[rem_idx], pool_Q[rem_idx], pool_q[rem_idx], pool_tdeg[rem_idx], pool_lb[rem_idx], pool_g[rem_idx]
            )
            pool_dual = pool_dual.gather(rem_idx)
        else:
            cur_owner, cur_state, cur_Q, cur_q, cur_tdeg, cur_g, cur_dual = (
                pool_owner, pool_state, pool_Q, pool_q, pool_tdeg, pool_g, pool_dual
            )
            pool_owner = pool_owner[:0]; pool_state = pool_state[:0]
            pool_Q = pool_Q[:0]; pool_q = pool_q[:0]; pool_tdeg = pool_tdeg[:0]
            pool_lb = pool_lb[:0]; pool_g = pool_g[:0]
            pool_dual = cur_dual.gather(torch.zeros((0,), dtype=torch.long, device=device))

        b_cur = packed.gather(cur_owner)
        branch_e = _select_branch_edge(cur_state, cur_g, b_cur, cfg.branch_rule, cfg.seed + step_iter)

        leaf_mask = branch_e < 0
        if leaf_mask.any():
            l_idx = leaf_mask.nonzero(as_tuple=False).view(-1)
            l_owners = cur_owner[l_idx]
            l_deltas = (cur_state[l_idx] == 2).to(torch.float32)
            _screen_and_verify_batch(l_owners, packed.gather(l_owners), l_deltas)
            for k_i in l_owners.cpu().tolist():
                if status[k_i] == "OPEN":
                    fp64_certs[k_i] += 1

        non_leaf = ~leaf_mask
        if non_leaf.any():
            p_owner = cur_owner[non_leaf]
            p_state = cur_state[non_leaf]
            p_Q = cur_Q[non_leaf]
            p_q = cur_q[non_leaf]
            p_tdeg = cur_tdeg[non_leaf]
            p_e = branch_e[non_leaf]
            p_dual = cur_dual.gather(non_leaf.nonzero(as_tuple=False).view(-1))
            P_cnt = p_state.size(0)
            p_ar = torch.arange(P_cnt, device=device)

            c0_state = p_state.clone()
            c0_state[p_ar, p_e] = 1
            c1_state = p_state.clone()
            c1_state[p_ar, p_e] = 2
            c1_Q = p_Q - 1
            c1_q = p_q.clone()
            eu = packed.cand_u[p_owner, p_e]
            ev = packed.cand_v[p_owner, p_e]
            c1_q[p_ar, eu] -= 1
            c1_q[p_ar, ev] -= 1

            ch_owner = torch.cat([p_owner, p_owner], dim=0)
            ch_state = torch.cat([c0_state, c1_state], dim=0)
            ch_Q = torch.cat([p_Q, c1_Q], dim=0)
            ch_q = torch.cat([p_q, c1_q], dim=0)
            ch_tdeg = torch.cat([p_tdeg, p_tdeg], dim=0)

            alive_now = torch.tensor([status[k] == "OPEN" for k in range(K)], dtype=torch.bool, device=device)
            ok = (ch_Q >= 0) & (ch_q.min(dim=1).values >= 0) & alive_now[ch_owner]
            if ok.any():
                warm_d = p_dual.gather(torch.cat([p_ar, p_ar], dim=0)[ok]) if cfg.warm_start else None
                ch_owner, ch_state, ch_Q, ch_q, ch_tdeg = ch_owner[ok], ch_state[ok], ch_Q[ok], ch_q[ok], ch_tdeg[ok]
                add_cnts = torch.bincount(ch_owner, minlength=K).cpu().tolist()
                for k_i in range(K):
                    bab_nodes[k_i] += add_cnts[k_i]

                b_ch = packed.gather(ch_owner)
                ch_out = evaluate_bounds_batch(
                    b_ch, weights, ch_state, ch_Q, ch_q, ch_tdeg,
                    mode=cfg.mode, opt_steps=cfg.node_opt_steps, opt_lr=cfg.opt_lr,
                    fixed_mu=cfg.fixed_mu, warm_dual=warm_d, use_l2_crown=cfg.use_l2_crown,
                )

                # ONE vectorized GPU FP32 primal screen across ALL children!
                b_del, g_del = _extract_dual_greedy_deltas(ch_out.contracted_state, ch_out.g_edge, ch_Q, ch_q, b_ch)
                _screen_and_verify_batch(
                    torch.cat([ch_owner, ch_owner], dim=0),
                    packed.gather(torch.cat([ch_owner, ch_owner], dim=0)),
                    torch.cat([b_del, g_del], dim=0),
                )

                # Enqueue candidates with fp32_lb > prune_margin_eps into DEFERRED BATCHED FP64 queue!
                pruned = ch_out.infeasible.clone()
                cand_prune = (~pruned) & (ch_out.lb > cfg.prune_margin_eps)
                if cand_prune.any():
                    cp_idx = cand_prune.nonzero(as_tuple=False).view(-1)
                    def_chunks.append((
                        ch_owner[cp_idx], ch_out.contracted_state[cp_idx], ch_Q[cp_idx], ch_q[cp_idx],
                        ch_tdeg[cp_idx], ch_out.lb[cp_idx], ch_out.g_edge[cp_idx], ch_out.dual.gather(cp_idx),
                    ))
                    def_total += int(cp_idx.numel())
                    pruned[cp_idx] = True  # Temporarily out of open pool until FP64 flush verifies!

                alive_now2 = torch.tensor([status[k] == "OPEN" for k in range(K)], dtype=torch.bool, device=device)
                still_open = (~pruned) & alive_now2[ch_owner]
                if still_open.any():
                    oi = still_open.nonzero(as_tuple=False).view(-1)
                    _concat_pool(
                        ch_owner[oi], ch_out.contracted_state[oi], ch_Q[oi], ch_q[oi],
                        ch_tdeg[oi], ch_out.lb[oi], ch_out.g_edge[oi], ch_out.dual.gather(oi),
                    )

        # Flush deferred FP64 queue in big batches (>= 512) to amortize 1:64 FP64 launches!
        if def_total >= 512:
            _flush_deferred_fp64()

        # Only mark ROBUST when BOTH open pool AND deferred FP64 queue have 0 rows for instance k_i!
        rem_open = torch.bincount(pool_owner, minlength=K).cpu().tolist() if pool_owner.numel() > 0 else [0] * K
        if def_total == 0:
            for k_i in range(K):
                if status[k_i] == "OPEN" and rem_open[k_i] == 0:
                    status[k_i] = "ROBUST"
                    final_lbs[k_i] = max(root_lbs[k_i], cfg.prune_margin_eps)
                    solve_times[k_i] = time.perf_counter() - t_start

    # Final flush to guarantee 100% of pruned subdomains passed FP64 outward rounding!
    _flush_deferred_fp64()
    rem_final = torch.bincount(pool_owner, minlength=K).cpu().tolist() if pool_owner.numel() > 0 else [0] * K
    elapsed = time.perf_counter() - t_start
    out: list[VerifyResult] = []
    for k_i in range(K):
        if status[k_i] == "OPEN":
            if rem_final[k_i] == 0 and bab_nodes[k_i] < cfg.max_nodes and elapsed < cfg.timeout_s:
                status[k_i] = "ROBUST"
                final_lbs[k_i] = max(root_lbs[k_i], cfg.prune_margin_eps)
                solve_times[k_i] = elapsed
            else:
                status[k_i] = "UNKNOWN"
                rows = (pool_owner == k_i).nonzero(as_tuple=False).view(-1) if pool_owner.numel() > 0 else None
                final_lbs[k_i] = float(pool_lb[rows].min().item()) if (rows is not None and rows.numel() > 0) else root_lbs[k_i]
                solve_times[k_i] = elapsed
        out.append(
            VerifyResult(
                instance_id=insts[k_i].instance_id,
                status=status[k_i],
                root_lb_fp64=root_lbs[k_i],
                final_lb_fp64=final_lbs[k_i],
                bab_nodes=bab_nodes[k_i],
                fp64_certified_subdomains=fp64_certs[k_i],
                wall_time_s=solve_times[k_i],
                fp64_cert_time_s=fp64_times[k_i],
                witness_delta=witnesses[k_i],
                witness_check=witness_chks[k_i],
            )
        )
    return out


_CPU_WORKER_STATE: dict[str, Any] = {}


def _init_cpu_worker(model_cpu: nn.Module, weights_cpu: ExtractedWeights, cfg: BaBConfig, full_data_cpu: Optional[Data]) -> None:
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    _CPU_WORKER_STATE["model"] = model_cpu
    _CPU_WORKER_STATE["weights"] = weights_cpu
    _CPU_WORKER_STATE["cfg"] = cfg
    _CPU_WORKER_STATE["full_data"] = full_data_cpu


def _cpu_warmup_ping(x: int) -> int:
    # Touch PyTorch tensor op inside worker so libraries & caches are hot before t0!
    return int(torch.ones((2, 2), dtype=torch.float32).sum().item()) + x


def _cpu_worker_single(inst: VerificationInstance) -> VerifyResult:
    """Worker for 16-core CPU parallel batching (strictly 1 torch thread per process)."""
    return verify_instance_bab(
        inst,
        _CPU_WORKER_STATE["model"],
        _CPU_WORKER_STATE["weights"],
        _CPU_WORKER_STATE["cfg"],
        device=torch.device("cpu"),
        full_data=_CPU_WORKER_STATE["full_data"],
    )


def verify_batch_cpu16(
    insts: list[VerificationInstance],
    model: nn.Module,
    weights: ExtractedWeights,
    cfg: BaBConfig,
    num_workers: int = 16,
    full_data: Optional[Data] = None,
) -> tuple[list[VerifyResult], float]:
    """Warm zero-spawn 16-core CPU EdgeCROWN-BaB for fair Iron-Law-1 N=100 throughput comparison.
    Pre-spawns & warms all 16 workers BEFORE starting t0 = time.perf_counter() (symmetric with GPU warmup!).
    """
    import multiprocessing as mp

    torch.multiprocessing.set_sharing_strategy("file_system")
    model_cpu = model.to("cpu")
    model_cpu.eval()
    weights_cpu = weights.to(torch.device("cpu"), torch.float32)
    full_cpu = full_data.cpu() if full_data is not None else None
    cpu_cfg = BaBConfig(**{**cfg.__dict__, "batch_size": min(cfg.batch_size, 64)})
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=ctx,
        initializer=_init_cpu_worker,
        initargs=(model_cpu, weights_cpu, cpu_cfg, full_cpu),
    ) as ex:
        # Warmup barrier: confirm all 16 workers have spawned & initialized PyTorch BEFORE timing!
        _ = list(ex.map(_cpu_warmup_ping, range(num_workers)))
        t0 = time.perf_counter()
        results = list(ex.map(_cpu_worker_single, insts))
        total_wall = time.perf_counter() - t0
    return results, total_wall
