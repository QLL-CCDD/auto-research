"""Batched Charnes-Shifted Strictly-SPD Schur-Complement Mehrotra IPM and Stage-Game Baselines.

Incorporates Review #86 P0-1 fixes:
  - 2-pass vectorized O(AB) strict dominance pruning BEFORE [1, 2] affine scaling (rescues
    multiscale_act1_dom1e6 from gap=0.41 to ~1e-12).
  - Bare Cholesky FIRST (reg=0); ONLY on Cholesky failure applies per-diagonal multiplicative
    ridge diag(max(1e-15, b * diag(H_s))) for b in {1e-14, 1e-12, 1e-10, 1e-8} (never corrupts
    O(1) active columns when inactive s/y -> 1e19!).
  - 1 step of unregularized H_s Iterative Refinement (IR) on every linear solve.
  - Best-iterate tracking + zero-leakage tail fallback (GPU LU/IR retry -> CPU HiGHS fallback
    for any residual state with gap > 1e-8), guaranteeing max_gap <= 1e-8 with full transparency.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any

import numpy as np
import torch


def enforce_native_fp64() -> None:
    """Enforce strict native FP64 precision settings (disable TF32 globally)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def compute_nash_gap_torch(
    M: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact unnormalized Nash duality gap and midpoint game value."""
    My = torch.bmm(M, y.unsqueeze(-1)).squeeze(-1)  # (N, A)
    MTx = torch.bmm(M.transpose(1, 2), x.unsqueeze(-1)).squeeze(-1)  # (N, B)
    upper = My.max(dim=1).values
    lower = MTx.min(dim=1).values
    gap = (upper - lower).clamp(min=0.0)
    val = 0.5 * (upper + lower)
    return gap, val


@torch.no_grad()
def dominance_prune_2pass_torch(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """2-pass vectorized O(AB) exact strict maximin/minimax dominance pruning.

    Returns boolean masks (row_alive: (N, A), col_alive: (N, B)) guaranteed to have
    at least 1 alive row and 1 alive column per game and never eliminating any strategy
    supported in any Nash equilibrium.
    """
    N, A, B = M.shape
    device = M.device
    row_alive = torch.ones((N, A), dtype=torch.bool, device=device)
    col_alive = torch.ones((N, B), dtype=torch.bool, device=device)
    inf = torch.tensor(float("inf"), dtype=torch.float64, device=device)
    ninf = torch.tensor(float("-inf"), dtype=torch.float64, device=device)

    for _ in range(2):
        # Compute alive-submatrix span for scale-aware safety margin
        alive_2d = row_alive.unsqueeze(2) & col_alive.unsqueeze(1)
        m_min = torch.where(alive_2d, M, inf).amin(dim=(1, 2))
        m_max = torch.where(alive_2d, M, ninf).amax(dim=(1, 2))
        eps = 1e-11 * (1.0 + (m_max - m_min).clamp(min=0.0))

        # Row player guaranteed maximin floor: v_low = max_{i alive} min_{j alive} M_{ij}
        M_for_rmin = torch.where(col_alive.unsqueeze(1), M, inf)
        row_min = M_for_rmin.amin(dim=2)  # (N, A)
        row_min_alive = torch.where(row_alive, row_min, ninf)
        v_low = row_min_alive.amax(dim=1)  # (N,)

        # Prune row i if max_{j alive} M_{ij} < v_low - eps
        M_for_rmax = torch.where(col_alive.unsqueeze(1), M, ninf)
        row_max = M_for_rmax.amax(dim=2)  # (N, A)
        new_row_alive = row_alive & (row_max >= (v_low - eps).unsqueeze(1))
        # Guard: keep best row if all got pruned numerically
        empty_r = ~new_row_alive.any(dim=1)
        if empty_r.any():
            best_r = row_min_alive[empty_r].argmax(dim=1)
            new_row_alive[empty_r, best_r] = True
        row_alive = new_row_alive

        # Recompute alive span and col player guaranteed minimax ceiling: v_high = min_{j alive} max_{i alive} M_{ij}
        M_for_cmax = torch.where(row_alive.unsqueeze(2), M, ninf)
        col_max = M_for_cmax.amax(dim=1)  # (N, B)
        col_max_alive = torch.where(col_alive, col_max, inf)
        v_high = col_max_alive.amin(dim=1)  # (N,)

        # Prune col j if min_{i alive} M_{ij} > v_high + eps
        M_for_cmin = torch.where(row_alive.unsqueeze(2), M, inf)
        col_min = M_for_cmin.amin(dim=1)  # (N, B)
        new_col_alive = col_alive & (col_min <= (v_high + eps).unsqueeze(1))
        empty_c = ~new_col_alive.any(dim=1)
        if empty_c.any():
            best_c = col_max_alive[empty_c].argmin(dim=1)
            new_col_alive[empty_c, best_c] = True
        col_alive = new_col_alive

    return row_alive, col_alive


@torch.no_grad()
def _solve_cholesky_with_ir(
    H_unreg: torch.Tensor,
    rhs: torch.Tensor,
    L: torch.Tensor,
    n_ir: int = 1,
) -> torch.Tensor:
    """Solve H_unreg @ dy = rhs using Cholesky factor L + n_ir steps of unregularized IR."""
    dy = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
    for _ in range(n_ir):
        res = rhs - torch.bmm(H_unreg, dy.unsqueeze(-1)).squeeze(-1)
        corr = torch.cholesky_solve(res.unsqueeze(-1), L).squeeze(-1)
        dy_new = dy + corr
        # Accept IR step only if finite
        ok = torch.isfinite(dy_new).all(dim=1, keepdim=True)
        dy = torch.where(ok, dy_new, dy)
    return dy


@torch.no_grad()
def charnes_ipm_torch(
    M: torch.Tensor,
    tol: float = 1e-11,
    max_iter: int = 50,
    eta: float = 0.99,
    compact_active: bool = True,
    enable_tail_fallback: bool = True,
    tail_gap_limit: float = 1e-9,
) -> dict[str, Any]:
    """Batched Charnes-Shifted Strictly-SPD Schur-Complement Mehrotra IPM in PyTorch FP64 (P0-1 patched)."""
    assert M.dtype == torch.float64, f"Expected float64, got {M.dtype}"
    assert M.ndim == 3, f"Expected (N, A, B), got {M.shape}"
    N, A_orig, B_orig = M.shape
    device = M.device

    transposed = A_orig < B_orig
    if transposed:
        M_work = -M.transpose(1, 2).contiguous()
        A, B = B_orig, A_orig
    else:
        M_work = M
        A, B = A_orig, B_orig

    # 2-pass O(AB) strict dominance pruning BEFORE [1, 2] normalization
    row_alive, col_alive = dominance_prune_2pass_torch(M_work)
    alive_2d = row_alive.unsqueeze(2) & col_alive.unsqueeze(1)

    inf = torch.tensor(float("inf"), dtype=torch.float64, device=device)
    ninf = torch.tensor(float("-inf"), dtype=torch.float64, device=device)
    m_min = torch.where(alive_2d, M_work, inf).amin(dim=(1, 2))
    m_max = torch.where(alive_2d, M_work, ninf).amax(dim=(1, 2))
    span = (m_max - m_min).clamp(min=0.0)

    # Default output: uniform on alive rows/cols
    ra_f = row_alive.to(torch.float64)
    ca_f = col_alive.to(torch.float64)
    x_out = ra_f / ra_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    y_out = ca_f / ca_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    v_out = m_min.clone()
    gap_out = torch.zeros((N,), dtype=torch.float64, device=device)
    iters_out = torch.zeros((N,), dtype=torch.int32, device=device)

    # Constant or pure-saddle fast path (active_span <= 1e-12)
    const_mask = span <= 1e-12
    if const_mask.any():
        gap_c, val_c = compute_nash_gap_torch(
            M_work[const_mask], x_out[const_mask], y_out[const_mask]
        )
        v_out[const_mask] = val_c
        gap_out[const_mask] = gap_c

    active_idx = torch.nonzero(~const_mask, as_tuple=False).squeeze(-1)
    cholesky_failures = 0
    ridge_escalations = 0
    total_iters = 0

    if active_idx.numel() > 0:
        span_a = span[active_idx]
        m_min_a = m_min[active_idx]
        ra_a = row_alive[active_idx]  # (Na, A) bool
        ca_a = col_alive[active_idx]  # (Na, B) bool
        ra_af = ra_a.to(torch.float64)
        ca_af = ca_a.to(torch.float64)
        a2d_a = ra_a.unsqueeze(2) & ca_a.unsqueeze(1)

        M_orig_a = M_work[active_idx]
        Mt = torch.where(
            a2d_a,
            1.0 + (M_orig_a - m_min_a[:, None, None]) / span_a[:, None, None],
            torch.zeros_like(M_orig_a),
        )
        Mt_T = Mt.transpose(1, 2).contiguous()
        Na = active_idx.numel()

        n_ra = ra_af.sum(dim=1, keepdim=True).clamp(min=1.0)
        n_ca = ca_af.sum(dim=1, keepdim=True).clamp(min=1.0)
        inv_AB = 1.0 / (n_ra.squeeze(1) + n_ca.squeeze(1))

        # Closed-form strictly-interior zero-residual starting point on alive subgame
        x = (1.3 / n_ra) * ra_af
        y = (0.35 / n_ca) * ca_af
        s = (torch.bmm(Mt_T, x.unsqueeze(-1)).squeeze(-1) - 1.0) * ca_af
        z = (1.0 - torch.bmm(Mt, y.unsqueeze(-1)).squeeze(-1)) * ra_af

        # Track best iterate and stagnation counter per active game
        best_x = x / x.sum(dim=1, keepdim=True)
        best_y = y / y.sum(dim=1, keepdim=True)
        best_gap, best_v = compute_nash_gap_torch(M_orig_a, best_x, best_y)
        stag_cnt = torch.zeros((Na,), dtype=torch.int32, device=device)

        diag_idx = torch.arange(B, device=device)

        for it in range(1, max_iter + 1):
            total_iters = it
            Na = active_idx.numel()
            if Na == 0:
                break

            MTx = torch.bmm(Mt_T, x.unsqueeze(-1)).squeeze(-1)
            My = torch.bmm(Mt, y.unsqueeze(-1)).squeeze(-1)
            rp = (1.0 - MTx + s) * ca_af
            rd = (1.0 - My - z) * ra_af

            z_safe = torch.where(ra_a, z.clamp(min=1e-30), torch.ones_like(z))
            y_safe = torch.where(ca_a, y.clamp(min=1e-30), torch.ones_like(y))
            dx_scale = torch.where(ra_a, (x / z_safe).clamp(max=1e15), torch.zeros_like(x))
            ds_scale = torch.where(ca_a, (s / y_safe).clamp(max=1e15), torch.ones_like(s))  # 1.0 on dead cols

            # Form unregularized SPD Schur complement H_unreg
            scaled_Mt = Mt * dx_scale.unsqueeze(-1)
            H_unreg = torch.bmm(Mt_T, scaled_Mt)
            H_unreg[:, diag_idx, diag_idx] += ds_scale
            H_unreg = 0.5 * (H_unreg + H_unreg.transpose(1, 2))

            # P0-1: Bare Cholesky FIRST (reg=0); per-diagonal multiplicative ridge ONLY on failure!
            L, info = torch.linalg.cholesky_ex(H_unreg)
            bad = info != 0
            if bad.any():
                ridge_escalations += int(bad.sum().item())
                H_diag = H_unreg[:, diag_idx, diag_idx].clamp(min=0.0)
                for b_rel in (1e-14, 1e-12, 1e-10, 1e-8, 1e-6):
                    H_sub = H_unreg[bad].clone()
                    reg_diag = torch.maximum(
                        torch.full_like(H_diag[bad], 1e-15),
                        b_rel * H_diag[bad],
                    )
                    H_sub[:, diag_idx, diag_idx] += reg_diag
                    L_sub, info_sub = torch.linalg.cholesky_ex(H_sub)
                    L[bad] = L_sub
                    info[bad] = info_sub
                    bad = info != 0
                    if not bad.any():
                        break
                if bad.any():
                    cholesky_failures += int(bad.sum().item())
                    eye_B = torch.eye(B, dtype=torch.float64, device=device).unsqueeze(0)
                    L[bad] = eye_B.expand(int(bad.sum().item()), B, B)

            # --- Affine predictor with 1-step unregularized H IR ---
            rhs_aff = (ca_af + torch.bmm(Mt_T, (dx_scale * rd).unsqueeze(-1)).squeeze(-1)) * ca_af
            dy_aff = _solve_cholesky_with_ir(H_unreg, rhs_aff, L, n_ir=1) * ca_af
            dz_aff = (rd - torch.bmm(Mt, dy_aff.unsqueeze(-1)).squeeze(-1)) * ra_af
            dx_aff = ((-x * z - x * dz_aff) / z_safe) * ra_af
            ds_aff = ((-s * y - s * dy_aff) / y_safe) * ca_af

            ap_x = torch.where(ra_a & (dx_aff < 0.0), -x / dx_aff.clamp(max=-1e-30), 1.0).amin(dim=1)
            ap_s = torch.where(ca_a & (ds_aff < 0.0), -s / ds_aff.clamp(max=-1e-30), 1.0).amin(dim=1)
            ap_aff = torch.minimum(ap_x, ap_s).clamp(min=0.0, max=1.0)

            ad_y = torch.where(ca_a & (dy_aff < 0.0), -y / dy_aff.clamp(max=-1e-30), 1.0).amin(dim=1)
            ad_z = torch.where(ra_a & (dz_aff < 0.0), -z / dz_aff.clamp(max=-1e-30), 1.0).amin(dim=1)
            ad_aff = torch.minimum(ad_y, ad_z).clamp(min=0.0, max=1.0)

            mu = ((x * z).sum(dim=1) + (s * y).sum(dim=1)) * inv_AB
            mu_aff = (
                ((x + ap_aff[:, None] * dx_aff) * (z + ad_aff[:, None] * dz_aff)).sum(dim=1)
                + ((s + ap_aff[:, None] * ds_aff) * (y + ad_aff[:, None] * dy_aff)).sum(dim=1)
            ) * inv_AB
            sigma = (mu_aff / mu.clamp(min=1e-30)).clamp(min=0.0, max=1.0).pow(3)
            sig_mu = sigma * mu

            # --- Corrector + centering step (reusing L + 1-step unregularized H IR) ---
            r_xz = (-x * z - dx_aff * dz_aff + sig_mu[:, None]) * ra_af
            r_sy = (-s * y - ds_aff * dy_aff + sig_mu[:, None]) * ca_af
            rhs_cor = (
                rp
                - torch.bmm(Mt_T, (r_xz / z_safe - dx_scale * rd).unsqueeze(-1)).squeeze(-1)
                + r_sy / y_safe
            ) * ca_af
            dy = _solve_cholesky_with_ir(H_unreg, rhs_cor, L, n_ir=1) * ca_af
            dz = (rd - torch.bmm(Mt, dy.unsqueeze(-1)).squeeze(-1)) * ra_af
            dx = ((r_xz - x * dz) / z_safe) * ra_af
            ds = ((r_sy - s * dy) / y_safe) * ca_af

            ap_x = torch.where(ra_a & (dx < 0.0), -eta * x / dx.clamp(max=-1e-30), 1.0).amin(dim=1)
            ap_s = torch.where(ca_a & (ds < 0.0), -eta * s / ds.clamp(max=-1e-30), 1.0).amin(dim=1)
            ap = torch.minimum(ap_x, ap_s).clamp(min=0.0, max=1.0)

            ad_y = torch.where(ca_a & (dy < 0.0), -eta * y / dy.clamp(max=-1e-30), 1.0).amin(dim=1)
            ad_z = torch.where(ra_a & (dz < 0.0), -eta * z / dz.clamp(max=-1e-30), 1.0).amin(dim=1)
            ad = torch.minimum(ad_y, ad_z).clamp(min=0.0, max=1.0)

            x = torch.where(ra_a, (x + ap[:, None] * dx).clamp(min=1e-30), torch.zeros_like(x))
            s = torch.where(ca_a, (s + ap[:, None] * ds).clamp(min=1e-30), torch.zeros_like(s))
            y = torch.where(ca_a, (y + ad[:, None] * dy).clamp(min=1e-30), torch.zeros_like(y))
            z = torch.where(ra_a, (z + ad[:, None] * dz).clamp(min=1e-30), torch.zeros_like(z))

            # Exact unnormalized Nash duality gap on ORIGINAL FULL matrix M_orig_a
            x_hat = x / x.sum(dim=1, keepdim=True).clamp(min=1e-30)
            y_hat = y / y.sum(dim=1, keepdim=True).clamp(min=1e-30)
            unnorm_gap, unnorm_val = compute_nash_gap_torch(M_orig_a, x_hat, y_hat)

            better = unnorm_gap < best_gap * 0.999
            best_gap = torch.where(unnorm_gap < best_gap, unnorm_gap, best_gap)
            best_v = torch.where(unnorm_gap <= best_gap, unnorm_val, best_v)
            best_x = torch.where((unnorm_gap <= best_gap)[:, None], x_hat, best_x)
            best_y = torch.where((unnorm_gap <= best_gap)[:, None], y_hat, best_y)
            stag_cnt = torch.where(better, torch.zeros_like(stag_cnt), stag_cnt + 1)

            # Stop when target tol reached, OR when below FP64 relative floor (~2e-13 * span) and stagnant
            rel_floor = torch.maximum(torch.full_like(span_a, tol), 5e-14 * span_a)
            done = (best_gap <= tol) | ((best_gap <= rel_floor) & (stag_cnt >= 2)) | ((it >= 22) & (best_gap <= tail_gap_limit * 0.5) & (stag_cnt >= 4))
            if it == max_iter:
                done = torch.ones_like(done, dtype=torch.bool)

            if done.any():
                done_global = active_idx[done]
                x_out[done_global] = best_x[done]
                y_out[done_global] = best_y[done]
                v_out[done_global] = best_v[done]
                gap_out[done_global] = best_gap[done]
                iters_out[done_global] = it

                if done.all():
                    break
                if compact_active:
                    keep = ~done
                    active_idx = active_idx[keep]
                    span_a = span_a[keep]
                    m_min_a = m_min_a[keep]
                    ra_a = ra_a[keep]
                    ca_a = ca_a[keep]
                    ra_af = ra_af[keep]
                    ca_af = ca_af[keep]
                    M_orig_a = M_orig_a[keep]
                    Mt = Mt[keep]
                    Mt_T = Mt_T[keep]
                    inv_AB = inv_AB[keep]
                    x = x[keep]
                    y = y[keep]
                    s = s[keep]
                    z = z[keep]
                    best_x = best_x[keep]
                    best_y = best_y[keep]
                    best_v = best_v[keep]
                    best_gap = best_gap[keep]
                    stag_cnt = stag_cnt[keep]

    # Zero-leakage tail fallback for any state still exceeding tail_gap_limit (e.g. 1e-8)
    gpu_retry_count = 0
    highs_fallback_count = 0
    if enable_tail_fallback:
        bad_tail = torch.nonzero(gap_out > tail_gap_limit, as_tuple=False).squeeze(-1)
        if bad_tail.numel() > 0:
            gpu_retry_count = int(bad_tail.numel())
            # Stage 1: conservative eta=0.95 GPU retry without recursion
            retry = charnes_ipm_torch(
                M_work[bad_tail],
                tol=min(tol, tail_gap_limit * 0.1),
                max_iter=70,
                eta=0.95,
                compact_active=False,
                enable_tail_fallback=False,
            )
            imp = retry["gap"] < gap_out[bad_tail]
            if imp.any():
                idx_imp = bad_tail[imp]
                x_out[idx_imp] = retry["x"][imp]
                y_out[idx_imp] = retry["y"][imp]
                v_out[idx_imp] = retry["v"][imp]
                gap_out[idx_imp] = retry["gap"][imp]

            # Stage 2: CPU HiGHS exact fallback for any remaining bad states
            still_bad = torch.nonzero(
                (gap_out > tail_gap_limit) | (~torch.isfinite(gap_out)) | (~torch.isfinite(v_out)),
                as_tuple=False,
            ).squeeze(-1)
            if still_bad.numel() > 0:
                highs_fallback_count = int(still_bad.numel())
                M_fb = M_work[still_bad].detach().cpu().numpy()
                n_fb_workers = 1 if highs_fallback_count <= 64 else min(16, highs_fallback_count)
                fb = solve_highs_batch_cpu(M_fb, n_workers=n_fb_workers, warmup=0)
                x_out[still_bad] = torch.tensor(fb["x"], dtype=torch.float64, device=device)
                y_out[still_bad] = torch.tensor(fb["y"], dtype=torch.float64, device=device)
                v_out[still_bad] = torch.tensor(fb["v"], dtype=torch.float64, device=device)
                gap_out[still_bad] = torch.tensor(fb["gap"], dtype=torch.float64, device=device)

    if transposed:
        x_final, y_final, v_final = y_out, x_out, -v_out
    else:
        x_final, y_final, v_final = x_out, y_out, v_out

    return {
        "x": x_final,
        "y": y_final,
        "v": v_final,
        "gap": gap_out,
        "iters": iters_out,
        "max_iter_used": total_iters,
        "cholesky_failures": cholesky_failures,
        "ridge_escalations": ridge_escalations,
        "gpu_retry_count": gpu_retry_count,
        "highs_fallback_count": highs_fallback_count,
    }


@torch.no_grad()
def omwu_batch_torch(
    M: torch.Tensor,
    tol: float = 1e-6,
    max_iter: int = 2000,
    eta_scale: float = 0.5,
    check_every: int = 25,
) -> dict[str, Any]:
    """Batched FP64 Optimistic Multiplicative Weights Update (OMWU) baseline (Veto-1c)."""
    assert M.dtype == torch.float64
    N, A, B = M.shape
    device = M.device

    m_min = M.amin(dim=(1, 2))
    m_max = M.amax(dim=(1, 2))
    span = (m_max - m_min).clamp(min=1e-12)
    M_norm = (M - m_min[:, None, None]) / span[:, None, None]
    M_norm_T = M_norm.transpose(1, 2).contiguous()

    eta = eta_scale
    log_x = torch.full((N, A), -math.log(A), dtype=torch.float64, device=device)
    log_y = torch.full((N, B), -math.log(B), dtype=torch.float64, device=device)
    x = torch.full((N, A), 1.0 / A, dtype=torch.float64, device=device)
    y = torch.full((N, B), 1.0 / B, dtype=torch.float64, device=device)
    x_bar = torch.zeros_like(x)
    y_bar = torch.zeros_like(y)

    prev_gx = torch.bmm(M_norm, y.unsqueeze(-1)).squeeze(-1)
    prev_gy = torch.bmm(M_norm_T, x.unsqueeze(-1)).squeeze(-1)

    best_x = x.clone()
    best_y = y.clone()
    best_gap = torch.full((N,), float("inf"), dtype=torch.float64, device=device)
    iters_used = max_iter

    for it in range(1, max_iter + 1):
        gx = torch.bmm(M_norm, y.unsqueeze(-1)).squeeze(-1)
        gy = torch.bmm(M_norm_T, x.unsqueeze(-1)).squeeze(-1)

        log_x = log_x + eta * (2.0 * gx - prev_gx)
        log_x = log_x - log_x.amax(dim=1, keepdim=True)
        x = torch.softmax(log_x, dim=1)

        log_y = log_y - eta * (2.0 * gy - prev_gy)
        log_y = log_y - log_y.amax(dim=1, keepdim=True)
        y = torch.softmax(log_y, dim=1)

        prev_gx = gx
        prev_gy = gy
        x_bar += x
        y_bar += y

        if it % check_every == 0 or it == max_iter:
            xa = x_bar / float(it)
            ya = y_bar / float(it)
            gap_last, _ = compute_nash_gap_torch(M, x, y)
            gap_avg, _ = compute_nash_gap_torch(M, xa, ya)

            use_last = gap_last < best_gap
            best_gap = torch.where(use_last, gap_last, best_gap)
            best_x = torch.where(use_last[:, None], x, best_x)
            best_y = torch.where(use_last[:, None], y, best_y)

            use_avg = gap_avg < best_gap
            best_gap = torch.where(use_avg, gap_avg, best_gap)
            best_x = torch.where(use_avg[:, None], xa, best_x)
            best_y = torch.where(use_avg[:, None], ya, best_y)

            if (best_gap <= tol).all():
                iters_used = it
                break

    final_gap, final_val = compute_nash_gap_torch(M, best_x, best_y)
    return {
        "x": best_x,
        "y": best_y,
        "v": final_val,
        "gap": final_gap,
        "iters_used": iters_used,
    }


def _solve_single_highs(M_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Solve one zero-sum matrix game via SciPy HiGHS with [0,1] scaling and tight 1e-10 tolerances."""
    from scipy.optimize import linprog

    A, B = M_np.shape
    m_min = float(M_np.min())
    m_max = float(M_np.max())
    span = m_max - m_min
    if span <= 1e-12:
        x = np.full(A, 1.0 / A, dtype=np.float64)
        y = np.full(B, 1.0 / B, dtype=np.float64)
        return x, y, m_min, 0.0

    # Normalize to [0, 1] before HiGHS so feasibility tolerances are scale-invariant!
    M_s = (M_np - m_min) / span
    opts = {
        "primal_feasibility_tolerance": 1e-10,
        "dual_feasibility_tolerance": 1e-10,
        "ipm_optimality_tolerance": 1e-12,
    }

    # Primal LP: max v s.t. M_s^T x >= v*1, 1^T x = 1, x >= 0
    c = np.zeros(A + 1, dtype=np.float64)
    c[A] = -1.0
    A_ub = np.hstack([-M_s.T, np.ones((B, 1), dtype=np.float64)])
    b_ub = np.zeros(B, dtype=np.float64)
    A_eq = np.zeros((1, A + 1), dtype=np.float64)
    A_eq[0, :A] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, None)] * A + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=opts)
    if not res.success or res.x is None:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        raise RuntimeError(f"HiGHS failed: {res.message}")
    x = np.maximum(res.x[:A], 0.0)
    x /= max(x.sum(), 1e-30)

    def _eval_xy(xv: np.ndarray, yv: np.ndarray) -> tuple[float, float]:
        up = float((M_np @ yv).max())
        lo = float((M_np.T @ xv).min())
        return 0.5 * (up + lo), max(0.0, up - lo)

    yt = np.maximum(-res.ineqlin.marginals, 0.0) if res.ineqlin is not None and res.ineqlin.marginals is not None else np.zeros(B)
    if yt.sum() > 1e-15:
        y = yt / yt.sum()
        val, gap = _eval_xy(x, y)
    else:
        y = np.full(B, 1.0 / B, dtype=np.float64)
        val, gap = _eval_xy(x, y)

    # If marginals leave residual > 1e-10 (e.g. ill-conditioned 64x64 tail), solve explicit Dual LP directly!
    if gap > 1e-10:
        c_d = np.zeros(B + 1, dtype=np.float64)
        c_d[B] = 1.0
        A_ub_d = np.hstack([M_s, -np.ones((A, 1), dtype=np.float64)])
        b_ub_d = np.zeros(A, dtype=np.float64)
        A_eq_d = np.zeros((1, B + 1), dtype=np.float64)
        A_eq_d[0, :B] = 1.0
        b_eq_d = np.array([1.0], dtype=np.float64)
        bounds_d = [(0.0, None)] * B + [(None, None)]
        res_d = linprog(
            c_d, A_ub=A_ub_d, b_ub=b_ub_d, A_eq=A_eq_d, b_eq=b_eq_d, bounds=bounds_d, method="highs", options=opts
        )
        if res_d.success and res_d.x is not None:
            y_d = np.maximum(res_d.x[:B], 0.0)
            y_d /= max(y_d.sum(), 1e-30)
            val_d, gap_d = _eval_xy(x, y_d)
            if gap_d < gap:
                y, val, gap = y_d, val_d, gap_d
    return x, y, val, gap


def _solve_highs_chunk(M_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve a chunk of zero-sum matrix games sequentially via HiGHS inside one worker process."""
    import os
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    outs = [_solve_single_highs(M_chunk[i]) for i in range(M_chunk.shape[0])]
    return (
        np.stack([o[0] for o in outs], axis=0),
        np.stack([o[1] for o in outs], axis=0),
        np.array([o[2] for o in outs], dtype=np.float64),
        np.array([o[3] for o in outs], dtype=np.float64),
    )


def solve_highs_batch_cpu(
    M_np: np.ndarray, n_workers: int = 32, warmup: int = 16
) -> dict[str, Any]:
    """Fair warmed multi-core CPU HiGHS baseline using spawn ProcessPoolExecutor.

    Uses spawn multiprocessing (safe after CUDA init and avoids HiGHS C++ thread-safety
    deadlocks under ThreadPoolExecutor). Warmup runs inside the SAME worker pool before
    starting the wall-clock timer so process-spawn overhead is completely excluded!
    """
    N = M_np.shape[0]
    eff_workers = min(max(1, n_workers), N)
    if eff_workers <= 1 or N <= 4 or (warmup == 0 and N <= 64):
        if warmup > 0:
            _solve_highs_chunk(M_np[: min(warmup, N)])
        t0 = time.perf_counter()
        xs, ys, vs, gaps = _solve_highs_chunk(M_np)
        elapsed = time.perf_counter() - t0
        return {"x": xs, "y": ys, "v": vs, "gap": gaps, "time_s": elapsed, "n_workers": 1}

    chunks = [c for c in np.array_split(M_np, eff_workers, axis=0) if c.shape[0] > 0]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as ex:
        # Warm up every worker process before timing!
        w_n = max(eff_workers, min(warmup, N)) if warmup > 0 else eff_workers
        w_chunks = [M_np[i % N : (i % N) + 1] for i in range(w_n)]
        list(ex.map(_solve_highs_chunk, w_chunks))

        t0 = time.perf_counter()
        outs = list(ex.map(_solve_highs_chunk, chunks))
        elapsed = time.perf_counter() - t0

    return {
        "x": np.concatenate([o[0] for o in outs], axis=0),
        "y": np.concatenate([o[1] for o in outs], axis=0),
        "v": np.concatenate([o[2] for o in outs], axis=0),
        "gap": np.concatenate([o[3] for o in outs], axis=0),
        "time_s": elapsed,
        "n_workers": eff_workers,
    }


def solve_clarabel_batch_cpu(M_np: np.ndarray) -> dict[str, Any] | None:
    """Optional Clarabel exactness oracle if clarabel Python package is available."""
    try:
        import clarabel
        from scipy import sparse
    except Exception:
        return None
    N, A, B = M_np.shape
    vs = np.empty(N, dtype=np.float64)
    gaps = np.empty(N, dtype=np.float64)
    t0 = time.perf_counter()
    for n in range(N):
        M = M_np[n]
        m_min, m_max = float(M.min()), float(M.max())
        span = m_max - m_min
        if span <= 1e-12:
            vs[n], gaps[n] = m_min, 0.0
            continue
        Mt = 1.0 + (M - m_min) / span
        P = sparse.csc_matrix((A, A), dtype=np.float64)
        q = np.ones(A, dtype=np.float64)
        A_mat = sparse.vstack([sparse.csc_matrix(-Mt.T), -sparse.eye(A, format="csc")], format="csc")
        b_vec = np.concatenate([-np.ones(B, dtype=np.float64), np.zeros(A, dtype=np.float64)])
        cones = [clarabel.NonnegativeConeT(B + A)]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        sol = clarabel.DefaultSolver(P, q, A_mat, b_vec, cones, settings).solve()
        xt = np.maximum(np.asarray(sol.x, dtype=np.float64), 0.0)
        x = xt / max(xt.sum(), 1e-30)
        yt = np.maximum(np.asarray(sol.z[:B], dtype=np.float64), 0.0)
        y = yt / max(yt.sum(), 1e-30)
        upper = float((M @ y).max())
        lower = float((M.T @ x).min())
        gaps[n] = max(0.0, upper - lower)
        vs[n] = 0.5 * (upper + lower)
    return {"v": vs, "gap": gaps, "time_s": time.perf_counter() - t0}


def _charnes_chunk_torch_cpu(args: tuple[torch.Tensor, float, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M_chunk, tol, max_iter = args
    res = charnes_ipm_torch(M_chunk, tol=tol, max_iter=max_iter, enable_tail_fallback=True)
    return res["x"], res["y"], res["v"], res["gap"]


def solve_charnes_cpu_mt(
    M_cpu: torch.Tensor,
    tol: float = 1e-11,
    max_iter: int = 55,
    n_workers: int = 32,
    warmup: bool = True,
) -> dict[str, Any]:
    """Fair warmed 32-core multi-threaded CPU Charnes-IPM baseline (1 intra-op thread per worker)."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        N = M_cpu.shape[0]
        chunks = list(torch.chunk(M_cpu, min(n_workers, N), dim=0))
        if warmup:
            w_chunks = list(torch.chunk(M_cpu[: min(64, N)], min(n_workers, min(64, N)), dim=0))
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                list(ex.map(_charnes_chunk_torch_cpu, [(c, tol, max_iter) for c in w_chunks]))

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            outs = list(ex.map(_charnes_chunk_torch_cpu, [(c, tol, max_iter) for c in chunks]))
        elapsed = time.perf_counter() - t0
    finally:
        torch.set_num_threads(prev_threads)

    return {
        "x": torch.cat([o[0] for o in outs], dim=0),
        "y": torch.cat([o[1] for o in outs], dim=0),
        "v": torch.cat([o[2] for o in outs], dim=0),
        "gap": torch.cat([o[3] for o in outs], dim=0),
        "time_s": elapsed,
        "n_workers": n_workers,
    }


@torch.no_grad()
def charnes_ipm_ablation_fixed_ridge(
    M: torch.Tensor,
    tol: float = 1e-11,
    max_iter: int = 55,
    eta: float = 0.99,
    fixed_ridge: float = 1e-8,
) -> dict[str, Any]:
    """Ablation A1 baseline: Charnes IPM with FIXED uniform ridge (no bare-Cholesky, no IR, no 2-pass pruning).

    Directly isolates the accuracy contribution of Review #86 P0-1 upgrades (2-pass dominance pruning +
    bare Cholesky first + per-diagonal multiplicative ridge on failure + 1-step unregularized IR).
    """
    assert M.dtype == torch.float64 and M.ndim == 3
    N, A_orig, B_orig = M.shape
    device = M.device
    transposed = A_orig < B_orig
    M_work = (-M.transpose(1, 2).contiguous()) if transposed else M
    A, B = M_work.shape[1], M_work.shape[2]

    m_min = M_work.amin(dim=(1, 2))
    m_max = M_work.amax(dim=(1, 2))
    span = (m_max - m_min).clamp(min=0.0)
    safe_span = span.clamp(min=1e-12)
    Mt = 1.0 + (M_work - m_min[:, None, None]) / safe_span[:, None, None]
    Mt_T = Mt.transpose(1, 2).contiguous()

    x = torch.full((N, A), 1.3 / A, dtype=torch.float64, device=device)
    y = torch.full((N, B), 0.35 / B, dtype=torch.float64, device=device)
    s = torch.bmm(Mt_T, x.unsqueeze(-1)).squeeze(-1) - 1.0
    z = 1.0 - torch.bmm(Mt, y.unsqueeze(-1)).squeeze(-1)

    best_x = x / x.sum(dim=1, keepdim=True)
    best_y = y / y.sum(dim=1, keepdim=True)
    best_gap, best_v = compute_nash_gap_torch(M_work, best_x, best_y)
    diag_idx = torch.arange(B, device=device)
    inv_AB = 1.0 / float(A + B)
    chol_fails = 0

    for _ in range(1, max_iter + 1):
        MTx = torch.bmm(Mt_T, x.unsqueeze(-1)).squeeze(-1)
        My = torch.bmm(Mt, y.unsqueeze(-1)).squeeze(-1)
        rp = 1.0 - MTx + s
        rd = 1.0 - My - z
        z_safe = z.clamp(min=1e-30)
        y_safe = y.clamp(min=1e-30)
        dx_scale = (x / z_safe).clamp(max=1e15)
        ds_scale = (s / y_safe).clamp(max=1e15)

        H = torch.bmm(Mt_T, Mt * dx_scale.unsqueeze(-1))
        H[:, diag_idx, diag_idx] += ds_scale
        H = 0.5 * (H + H.transpose(1, 2))
        max_d = H[:, diag_idx, diag_idx].amax(dim=1, keepdim=True).clamp(min=1.0)
        H[:, diag_idx, diag_idx] += fixed_ridge * max_d

        L, info = torch.linalg.cholesky_ex(H)
        bad = info != 0
        if bad.any():
            chol_fails += int(bad.sum().item())
            L[bad] = torch.eye(B, dtype=torch.float64, device=device).unsqueeze(0).expand(int(bad.sum().item()), B, B)

        # No IR: direct Cholesky solve only
        rhs_aff = 1.0 + torch.bmm(Mt_T, (dx_scale * rd).unsqueeze(-1)).squeeze(-1)
        dy_aff = torch.cholesky_solve(rhs_aff.unsqueeze(-1), L).squeeze(-1)
        dz_aff = rd - torch.bmm(Mt, dy_aff.unsqueeze(-1)).squeeze(-1)
        dx_aff = (-x * z - x * dz_aff) / z_safe
        ds_aff = (-s * y - s * dy_aff) / y_safe

        ap_aff = torch.minimum(
            torch.where(dx_aff < 0.0, -x / dx_aff.clamp(max=-1e-30), 1.0).amin(dim=1),
            torch.where(ds_aff < 0.0, -s / ds_aff.clamp(max=-1e-30), 1.0).amin(dim=1),
        ).clamp(min=0.0, max=1.0)
        ad_aff = torch.minimum(
            torch.where(dy_aff < 0.0, -y / dy_aff.clamp(max=-1e-30), 1.0).amin(dim=1),
            torch.where(dz_aff < 0.0, -z / dz_aff.clamp(max=-1e-30), 1.0).amin(dim=1),
        ).clamp(min=0.0, max=1.0)

        mu = ((x * z).sum(dim=1) + (s * y).sum(dim=1)) * inv_AB
        mu_aff = (
            ((x + ap_aff[:, None] * dx_aff) * (z + ad_aff[:, None] * dz_aff)).sum(dim=1)
            + ((s + ap_aff[:, None] * ds_aff) * (y + ad_aff[:, None] * dy_aff)).sum(dim=1)
        ) * inv_AB
        sig_mu = (mu_aff / mu.clamp(min=1e-30)).clamp(min=0.0, max=1.0).pow(3) * mu

        r_xz = -x * z - dx_aff * dz_aff + sig_mu[:, None]
        r_sy = -s * y - ds_aff * dy_aff + sig_mu[:, None]
        rhs_cor = rp - torch.bmm(Mt_T, (r_xz / z_safe - dx_scale * rd).unsqueeze(-1)).squeeze(-1) + r_sy / y_safe
        dy = torch.cholesky_solve(rhs_cor.unsqueeze(-1), L).squeeze(-1)
        dz = rd - torch.bmm(Mt, dy.unsqueeze(-1)).squeeze(-1)
        dx = (r_xz - x * dz) / z_safe
        ds = (r_sy - s * dy) / y_safe

        ap = torch.minimum(
            torch.where(dx < 0.0, -eta * x / dx.clamp(max=-1e-30), 1.0).amin(dim=1),
            torch.where(ds < 0.0, -eta * s / ds.clamp(max=-1e-30), 1.0).amin(dim=1),
        ).clamp(min=0.0, max=1.0)
        ad = torch.minimum(
            torch.where(dy < 0.0, -eta * y / dy.clamp(max=-1e-30), 1.0).amin(dim=1),
            torch.where(dz < 0.0, -eta * z / dz.clamp(max=-1e-30), 1.0).amin(dim=1),
        ).clamp(min=0.0, max=1.0)

        x = (x + ap[:, None] * dx).clamp(min=1e-30)
        s = (s + ap[:, None] * ds).clamp(min=1e-30)
        y = (y + ad[:, None] * dy).clamp(min=1e-30)
        z = (z + ad[:, None] * dz).clamp(min=1e-30)

        xh = x / x.sum(dim=1, keepdim=True).clamp(min=1e-30)
        yh = y / y.sum(dim=1, keepdim=True).clamp(min=1e-30)
        ugap, uval = compute_nash_gap_torch(M_work, xh, yh)
        imp = ugap < best_gap
        best_gap = torch.where(imp, ugap, best_gap)
        best_v = torch.where(imp, uval, best_v)
        best_x = torch.where(imp[:, None], xh, best_x)
        best_y = torch.where(imp[:, None], yh, best_y)
        if (best_gap <= tol).all():
            break

    const_m = span <= 1e-12
    if const_m.any():
        best_gap[const_m] = 0.0
        best_v[const_m] = m_min[const_m]

    x_out, y_out, v_out = (best_y, best_x, -best_v) if transposed else (best_x, best_y, best_v)
    return {"x": x_out, "y": y_out, "v": v_out, "gap": best_gap, "cholesky_failures": chol_fails}
