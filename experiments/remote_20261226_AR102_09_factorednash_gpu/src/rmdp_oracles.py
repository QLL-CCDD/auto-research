"""Exact Batched GPU FP64 Factor-Ball Oracles for Coupled Non-Rectangular r-Rectangular Robust MDPs.

Given value vector v in R^{|S|} and r nominal factor transition distributions Q_bar in Delta_{|S|}^r
(shape (r, |S|)), computes exact worst-case distributions Q*(v) = [q_1*(v), ..., q_r*(v)] in R^{r x |S|}
and reduced factor values w*(v) = Q*(v) @ v in R^r for three ambiguity sets:
  - TV / L1 ball: 0.5 * ||q_k - q_bar_k||_1 <= radius  (exact batched water-filling via 1 shared sort)
  - KL ball:      KL(q_k || q_bar_k) <= radius         (batched safeguarded Newton-bisection in beta)
  - L2 ball:      ||q_k - q_bar_k||_2 <= radius        (batched dual simplex-projection secant/bisection)
"""

from __future__ import annotations

import torch


@torch.no_grad()
def oracle_tv_l1_batch(
    v: torch.Tensor, Q_bar: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact batched TV/L1 worst-case oracle: min_{q in Delta, 0.5||q - q_bar||_1 <= radius} q^T v.

    Uses ONE shared argsort of v across all r factors: O(|S| log |S| + r |S|).
    """
    assert v.dtype == torch.float64 and Q_bar.dtype == torch.float64
    r, S = Q_bar.shape
    delta = float(max(0.0, min(1.0, radius)))
    if delta <= 0.0:
        return Q_bar.clone(), Q_bar @ v

    order = torch.argsort(v, dim=0, descending=False)  # (S,)
    Q_sorted = Q_bar[:, order]  # (r, S)
    Q_rev = torch.flip(Q_sorted, dims=[1])
    cs_rev = torch.cumsum(Q_rev, dim=1)
    prev_cs_rev = cs_rev - Q_rev
    rem_rev = (delta - prev_cs_rev).clamp(min=0.0)
    removed_rev = torch.minimum(Q_rev, rem_rev)
    total_removed = removed_rev.sum(dim=1)  # (r,)

    Q_new_sorted = Q_sorted - torch.flip(removed_rev, dims=[1])
    Q_new_sorted[:, 0] += total_removed
    # Re-normalize defensively for exact sum-to-1 in FP64
    Q_new_sorted = Q_new_sorted.clamp(min=0.0)
    Q_new_sorted = Q_new_sorted / Q_new_sorted.sum(dim=1, keepdim=True)

    Q_star = torch.empty_like(Q_bar)
    Q_star.scatter_(1, order.unsqueeze(0).expand(r, S), Q_new_sorted)
    w_star = Q_star @ v
    return Q_star, w_star


@torch.no_grad()
def oracle_kl_batch(
    v: torch.Tensor,
    Q_bar: torch.Tensor,
    radius: float,
    tol: float = 1e-13,
    max_iter: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact batched KL worst-case oracle: min_{q in Delta, KL(q || q_bar) <= radius} q^T v."""
    assert v.dtype == torch.float64 and Q_bar.dtype == torch.float64
    r, S = Q_bar.shape
    device = Q_bar.device
    kappa = float(max(0.0, radius))
    if kappa <= 0.0:
        return Q_bar.clone(), Q_bar @ v

    supp = Q_bar > 0.0
    log_qbar = torch.where(supp, torch.log(Q_bar.clamp(min=1e-300)), torch.full_like(Q_bar, -1e300))

    v_row = v.unsqueeze(0).expand(r, S)
    v_inf = torch.where(supp, v_row, torch.full_like(Q_bar, float("inf")))
    v_ninf = torch.where(supp, v_row, torch.full_like(Q_bar, float("-inf")))
    v_min = v_inf.amin(dim=1)  # (r,)
    v_max = v_ninf.amax(dim=1)  # (r,)
    span = (v_max - v_min).clamp(min=0.0)

    # Scale-invariant shifted values in [0, 1]
    safe_span = span.clamp(min=1e-15)
    v_hat = torch.where(supp, (v_row - v_min[:, None]) / safe_span[:, None], torch.zeros_like(Q_bar))

    # Boundary check: maximum achievable KL at beta -> infinity
    min_mask = supp & (v_hat <= 1e-14)
    p_min = (Q_bar * min_mask).sum(dim=1).clamp(min=1e-300)
    kl_max = -torch.log(p_min)

    flat_mask = span <= 1e-14
    sat_mask = (~flat_mask) & (kappa >= kl_max - 1e-13)
    solve_mask = (~flat_mask) & (~sat_mask)

    Q_star = Q_bar.clone()
    if sat_mask.any():
        q_sat = Q_bar[sat_mask] * min_mask[sat_mask]
        q_sat = q_sat / q_sat.sum(dim=1, keepdim=True)
        Q_star[sat_mask] = q_sat

    if solve_mask.any():
        idx = torch.nonzero(solve_mask, as_tuple=False).squeeze(-1)
        lq = log_qbar[idx]
        vh = v_hat[idx]
        sm = supp[idx]
        M = idx.numel()

        def eval_kl_and_deriv(beta_vec: torch.Tensor):
            logits = torch.where(sm, lq - beta_vec[:, None] * vh, torch.full_like(lq, float("-inf")))
            lse = torch.logsumexp(logits, dim=1)
            q = torch.exp(logits - lse[:, None])
            q = torch.where(sm, q, torch.zeros_like(q))
            mean_v = (q * vh).sum(dim=1)
            var_v = (q * (vh - mean_v[:, None]).pow(2)).sum(dim=1)
            kl = (-beta_vec * mean_v - lse).clamp(min=0.0)
            dkl = beta_vec * var_v
            return kl, dkl, q

        lo = torch.zeros(M, dtype=torch.float64, device=device)
        hi = torch.full((M,), 2.0, dtype=torch.float64, device=device)
        for _ in range(35):
            kl_hi, _, _ = eval_kl_and_deriv(hi)
            need = kl_hi < kappa
            if not need.any():
                break
            hi = torch.where(need, hi * 2.0, hi)

        beta = 0.5 * (lo + hi)
        q_cur = None
        for _ in range(max_iter):
            kl, dkl, q_cur = eval_kl_and_deriv(beta)
            g = kl - kappa
            lo = torch.where(g < 0.0, beta, lo)
            hi = torch.where(g >= 0.0, beta, hi)
            if g.abs().max().item() <= tol or (hi - lo).max().item() <= 1e-13 * (1.0 + hi.max().item()):
                break
            newton = beta - g / dkl.clamp(min=1e-30)
            mid = 0.5 * (lo + hi)
            inside = (newton > lo) & (newton < hi) & torch.isfinite(newton)
            beta = torch.where(inside, newton, mid)

        assert q_cur is not None
        q_cur = q_cur / q_cur.sum(dim=1, keepdim=True)
        Q_star[idx] = q_cur

    w_star = Q_star @ v
    return Q_star, w_star


@torch.no_grad()
def _project_simplex_exact_batch(U: torch.Tensor) -> torch.Tensor:
    """Exact batched Euclidean projection onto probability simplex Delta_S (Duchi et al. 2008).

    Zero Python loops, zero GPU-CPU syncs, exact to FP64 machine precision (~1e-16).
    """
    S = U.shape[1]
    u_sorted, _ = torch.sort(U, dim=1, descending=True)
    cssv = torch.cumsum(u_sorted, dim=1) - 1.0
    ind = torch.arange(1, S + 1, dtype=U.dtype, device=U.device).unsqueeze(0)
    cond = (u_sorted - cssv / ind) > 0.0
    rho_idx = cond.sum(dim=1).clamp(min=1) - 1
    theta = cssv.gather(1, rho_idx.unsqueeze(1)) / (rho_idx.unsqueeze(1).to(U.dtype) + 1.0)
    q = (U - theta).clamp(min=0.0)
    return q / q.sum(dim=1, keepdim=True)


@torch.no_grad()
def oracle_l2_batch(
    v: torch.Tensor,
    Q_bar: torch.Tensor,
    radius: float,
    tol: float = 1e-12,
    max_iter: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact batched L2 worst-case oracle: min_{q in Delta, ||q - q_bar||_2 <= radius} q^T v."""
    assert v.dtype == torch.float64 and Q_bar.dtype == torch.float64
    r, S = Q_bar.shape
    device = Q_bar.device
    rho = float(max(0.0, radius))
    if rho <= 0.0:
        return Q_bar.clone(), Q_bar @ v

    v_min = v.min()
    v_max = v.max()
    span = float((v_max - v_min).item())
    if span <= 1e-14:
        return Q_bar.clone(), Q_bar @ v

    v_hat = (v - v_min) / span  # in [0, 1]
    s_min = int(torch.argmin(v).item())

    # Check vertex limit q_lim = e_{s_min}
    q_lim = torch.zeros_like(Q_bar)
    q_lim[:, s_min] = 1.0
    dist_lim = (q_lim - Q_bar).norm(dim=1)  # (r,)

    sat_mask = dist_lim <= rho + 1e-13

    # Fast exact closed-form check: unconstrained ball optimum on hyperplane sum(q)=1
    v_cent = v_hat - v_hat.mean()
    v_cent_norm = float(v_cent.norm().item())
    Q_star = Q_bar.clone()
    if sat_mask.any():
        Q_star[sat_mask] = q_lim[sat_mask]

    interior_mask = torch.zeros(r, dtype=torch.bool, device=device)
    if v_cent_norm > 1e-15:
        q_uncon = Q_bar - (rho / v_cent_norm) * v_cent.unsqueeze(0)
        interior_mask = (~sat_mask) & (q_uncon.amin(dim=1) >= -1e-15)
        if interior_mask.any():
            qi = q_uncon[interior_mask].clamp(min=0.0)
            Q_star[interior_mask] = qi / qi.sum(dim=1, keepdim=True)

    solve_mask = (~sat_mask) & (~interior_mask)
    if solve_mask.any():
        idx = torch.nonzero(solve_mask, as_tuple=False).squeeze(-1)
        Qb = Q_bar[idx]
        M = idx.numel()
        vh = v_hat.unsqueeze(0)  # (1, S)

        t_lo = torch.zeros(M, dtype=torch.float64, device=device)
        t_hi = torch.full((M,), max(rho / max(v_cent_norm, 1e-6), 1e-3), dtype=torch.float64, device=device)
        for _ in range(30):
            q_hi = _project_simplex_exact_batch(Qb - t_hi[:, None] * vh)
            d_hi = (q_hi - Qb).norm(dim=1)
            need = d_hi < rho
            if not need.any():
                break
            t_hi = torch.where(need, t_hi * 2.0, t_hi)

        d_lo = torch.zeros(M, dtype=torch.float64, device=device)
        q_hi = _project_simplex_exact_batch(Qb - t_hi[:, None] * vh)
        d_hi = (q_hi - Qb).norm(dim=1)

        t = 0.5 * (t_lo + t_hi)
        q_cur = q_hi
        for it in range(max_iter):
            q_cur = _project_simplex_exact_batch(Qb - t[:, None] * vh)
            d = (q_cur - Qb).norm(dim=1)
            err = d - rho
            if (it % 4 == 3 or it == max_iter - 1) and (
                err.abs().max().item() <= tol * max(1.0, rho)
                or (t_hi - t_lo).max().item() <= 1e-13 * (1.0 + t_hi.max().item())
            ):
                break
            lt = err < 0.0
            t_lo = torch.where(lt, t, t_lo)
            d_lo = torch.where(lt, d, d_lo)
            t_hi = torch.where(~lt, t, t_hi)
            d_hi = torch.where(~lt, d, d_hi)

            # Illinois / regula-falsi secant safeguarded by bisection
            denom = (d_hi - d_lo).clamp(min=1e-30)
            t_sec = t_lo + (rho - d_lo) * (t_hi - t_lo) / denom
            t_mid = 0.5 * (t_lo + t_hi)
            margin = 0.05 * (t_hi - t_lo)
            use_sec = (it % 3 != 2) & (t_sec > t_lo + margin) & (t_sec < t_hi - margin) & torch.isfinite(t_sec)
            t = torch.where(use_sec, t_sec, t_mid)

        Q_star[idx] = q_cur

    w_star = Q_star @ v
    return Q_star, w_star


def dispatch_rmdp_oracle(
    v: torch.Tensor, Q_bar: torch.Tensor, ball_type: str, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch exact batched GPU factor-ball oracle by ball_type in {'tv', 'kl', 'l2'}."""
    bt = ball_type.lower()
    if bt in ("tv", "l1", "tv_l1"):
        return oracle_tv_l1_batch(v, Q_bar, radius)
    if bt == "kl":
        return oracle_kl_batch(v, Q_bar, radius)
    if bt == "l2":
        return oracle_l2_batch(v, Q_bar, radius)
    raise ValueError(f"Unknown RMDP ball_type: {ball_type}")
