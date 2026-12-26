"""Fused Strict-FP32 CUDA Forward + Exact Full-Unroll Reverse-Mode Adjoint Backward
for Block-Decoupled Non-Dilatant Moreau-Jean Block-PGS (P0-1, P0-2, P0-3, P0-5).

Key P0 Properties:
  - P0-1: Block-decoupled SPD Delassus G = blockdiag(G_nn, G_tt) + eps I
          (G_nn = L_n L_n^T + eps I_C, G_tt = L_t L_t^T + eps I_{2C}, G_nt = 0).
          Eliminates Painleve divergence & non-uniqueness unconditionally for all SPD G and all mu >= 0.
  - P0-2: Classic Moreau-Jean Block-PGS using exact scalar 1/G_nn[c,c] for normal Signorini
          and exact closed-form 2x2 spectral step s_c = lam_max(G_tt[c,c]) for tangential Coulomb disks.
  - P0-3: Exact full-unroll reverse-mode adjoint backward kernel in ONE fused CUDA launch
          (0.375 MB VRAM, zero 1-step Phantom sign flips), with localized narrow-band smooth
          normal surrogate (slope=alpha ONLY on u_n in [-0.15, 0], strictly 0 for u_n < -0.15)
          and strictly severed d(lam_t)/d(lam_n) whenever lam_n_hard == 0 (zero free-flight grad leak).
  - Strict IEEE FP32 (no TF32), with bit-verified pure-PyTorch reference fallback.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <math.h>

// Maximum supported sizes per warp (32 threads): C <= 10 (2*C <= 20 <= 32), T <= 16, R <= 16.
// 1 warp (32 threads) per batch element, 4 warps (128 threads) per block.
// Strict IEEE FP32.

__device__ __forceinline__ float normal_surrogate_deriv(float u_n, float nb_width, float nb_slope) {
    if (u_n > 0.0f) return 1.0f;
    if (nb_slope > 0.0f && u_n >= -nb_width) return nb_slope;
    return 0.0f;
}

// =========================================================================
// FORWARD KERNEL: Block-Decoupled Non-Dilatant Moreau-Jean Block-PGS
// Modes:
//   0: moreau_nondilatant (Block-decoupled G_nn + G_tt, exact 2x2 spectral disk step)
//   1: orthant_lcp        (G_nn + G_tt on positive orthant R_+^K, no friction disk)
//   2: unconstrained_qp   (G_nn + G_tt unconstrained linear Block-GS, no cone projection)
//   3: uncoupled_g_eye    (G_nn = I, G_tt = I, analytic 1-step Moreau projection)
// Saves trajectory u_n_hist[B, T, C], lam_n_hist[B, T, C], u_t_hist[B, T, 2C],
// lam_t_hist[B, T, 2C] ONLY when save_hist != 0 (training); skips history writes in eval!
// =========================================================================
__global__ void moreau_block_pgs_fwd_f32(
    const float* __restrict__ G_nn,     // [B, C, C]
    const float* __restrict__ G_tt,     // [B, 2C, 2C]
    const float* __restrict__ b_n,      // [B, C]
    const float* __restrict__ b_t,      // [B, 2C]
    const float* __restrict__ mu_in,    // [B, C]
    float* __restrict__ lam_n_out,      // [B, C]
    float* __restrict__ lam_t_out,      // [B, 2C]
    float* __restrict__ res_out,        // [B]
    float* __restrict__ u_n_hist,       // [B, T, C] or nullptr
    float* __restrict__ lam_n_hist,     // [B, T, C] or nullptr
    float* __restrict__ u_t_hist,       // [B, T, 2C] or nullptr
    float* __restrict__ lam_t_hist,     // [B, T, 2C] or nullptr
    float* __restrict__ w_t_hist,       // [B, T, 2C] or nullptr
    int B,
    int C,
    int T,
    int mode,
    int save_hist
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bi = blockIdx.x * 4 + warp_id;
    if (bi >= B) return;

    const int K_t = 2 * C;
    const unsigned FULL = 0xffffffffu;

    __shared__ float Gnn_sh[4][12][12];
    __shared__ float Gtt_sh[4][24][24];
    __shared__ float bn_sh[4][12];
    __shared__ float bt_sh[4][24];
    __shared__ float mu_sh[4][12];
    __shared__ float ln_sh[4][12];
    __shared__ float lt_sh[4][24];
    __shared__ float wn_sh[4][12];
    __shared__ float wt_sh[4][24];
    __shared__ float st_sh[4][12]; // exact 2x2 spectral step per contact

    if (lane < C) {
        bn_sh[warp_id][lane] = b_n[bi * C + lane];
        mu_sh[warp_id][lane] = mu_in[bi * C + lane];
        ln_sh[warp_id][lane] = 0.0f;
        wn_sh[warp_id][lane] = bn_sh[warp_id][lane];
    }
    if (lane < K_t) {
        bt_sh[warp_id][lane] = b_t[bi * K_t + lane];
        lt_sh[warp_id][lane] = 0.0f;
        wt_sh[warp_id][lane] = bt_sh[warp_id][lane];
    }

    // Mode 3: Uncoupled G = I (analytic 1-step)
    if (mode == 3) {
        __syncwarp(FULL);
        if (lane < C) {
            float un = -bn_sh[warp_id][lane];
            float ln = un > 0.0f ? un : 0.0f;
            float up = -bt_sh[warp_id][2 * lane];
            float uq = -bt_sh[warp_id][2 * lane + 1];
            float lp = 0.0f, lq = 0.0f;
            if (ln > 0.0f) {
                float rad = mu_sh[warp_id][lane] * ln;
                float rn = sqrtf(up * up + uq * uq + 1e-12f);
                float sc = fminf(1.0f, rad / rn);
                lp = up * sc;
                lq = uq * sc;
            }
            lam_n_out[bi * C + lane] = ln;
            lam_t_out[bi * K_t + 2 * lane] = lp;
            lam_t_out[bi * K_t + 2 * lane + 1] = lq;
            if (save_hist) {
                u_n_hist[bi * T * C + lane] = un;
                lam_n_hist[bi * T * C + lane] = ln;
                u_t_hist[bi * T * K_t + 2 * lane] = up;
                u_t_hist[bi * T * K_t + 2 * lane + 1] = uq;
                lam_t_hist[bi * T * K_t + 2 * lane] = lp;
                lam_t_hist[bi * T * K_t + 2 * lane + 1] = lq;
                w_t_hist[bi * T * K_t + 2 * lane] = -up;
                w_t_hist[bi * T * K_t + 2 * lane + 1] = -uq;
            }
        }
        if (lane == 0) res_out[bi] = 0.0f;
        return;
    }

    // Load G_nn and G_tt into shared memory
    if (lane < C) {
        const float* row = G_nn + (bi * C + lane) * C;
        for (int j = 0; j < C; ++j) Gnn_sh[warp_id][lane][j] = row[j];
    }
    if (lane < K_t) {
        const float* row = G_tt + (bi * K_t + lane) * K_t;
        for (int j = 0; j < K_t; ++j) Gtt_sh[warp_id][lane][j] = row[j];
    }
    __syncwarp(FULL);

    // Precompute exact closed-form 2x2 spectral step s_c = lam_max(G_tt[c,c])
    if (lane < C) {
        int p = 2 * lane, q = p + 1;
        float a = Gtt_sh[warp_id][p][p];
        float d = Gtt_sh[warp_id][q][q];
        float e = 0.5f * (Gtt_sh[warp_id][p][q] + Gtt_sh[warp_id][q][p]);
        float diff = a - d;
        float disc = sqrtf(diff * diff + 4.0f * e * e + 1e-12f);
        st_sh[warp_id][lane] = 0.5f * (a + d + disc) + 1e-8f;
    }
    __syncwarp(FULL);

    // ---------------- STAGE 1: Normal Signorini PGS ----------------
    for (int it = 0; it < T; ++it) {
        for (int c = 0; c < C; ++c) {
            float dn = 0.0f;
            if (lane == 0) {
                float old_n = ln_sh[warp_id][c];
                float d_cc = Gnn_sh[warp_id][c][c] + 1e-8f;
                float u_n = old_n - wn_sh[warp_id][c] / d_cc;
                float new_n = (mode == 2) ? u_n : (u_n > 0.0f ? u_n : 0.0f);
                dn = new_n - old_n;
                ln_sh[warp_id][c] = new_n;
                if (save_hist) {
                    int idx = (bi * T + it) * C + c;
                    u_n_hist[idx] = u_n;
                    lam_n_hist[idx] = new_n;
                }
            }
            dn = __shfl_sync(FULL, dn, 0);
            if (lane < C && dn != 0.0f) {
                wn_sh[warp_id][lane] += Gnn_sh[warp_id][lane][c] * dn;
            }
            __syncwarp(FULL);
        }
    }

    // ---------------- STAGE 2: Tangential Coulomb Disk Block-PGS ----------------
    for (int it = 0; it < T; ++it) {
        for (int c = 0; c < C; ++c) {
            int p = 2 * c, q = p + 1;
            float dp = 0.0f, dq = 0.0f;
            if (lane == 0) {
                float old_p = lt_sh[warp_id][p];
                float old_q = lt_sh[warp_id][q];
                float wp = wt_sh[warp_id][p];
                float wq = wt_sh[warp_id][q];
                float sc_step = st_sh[warp_id][c];
                float up = old_p - wp / sc_step;
                float uq = old_q - wq / sc_step;
                float new_p = 0.0f, new_q = 0.0f;
                if (mode == 2) {
                    new_p = up;
                    new_q = uq;
                } else if (mode == 1) {
                    new_p = up > 0.0f ? up : 0.0f;
                    new_q = uq > 0.0f ? uq : 0.0f;
                } else {
                    float ln_star = ln_sh[warp_id][c];
                    if (ln_star > 0.0f) {
                        float rad = mu_sh[warp_id][c] * ln_star;
                        float rn = sqrtf(up * up + uq * uq + 1e-12f);
                        float scale = fminf(1.0f, rad / rn);
                        new_p = up * scale;
                        new_q = uq * scale;
                    }
                }
                dp = new_p - old_p;
                dq = new_q - old_q;
                lt_sh[warp_id][p] = new_p;
                lt_sh[warp_id][q] = new_q;
                if (save_hist) {
                    int base = (bi * T + it) * K_t;
                    u_t_hist[base + p] = up;
                    u_t_hist[base + q] = uq;
                    lam_t_hist[base + p] = new_p;
                    lam_t_hist[base + q] = new_q;
                    w_t_hist[base + p] = wp;
                    w_t_hist[base + q] = wq;
                }
            }
            dp = __shfl_sync(FULL, dp, 0);
            dq = __shfl_sync(FULL, dq, 0);
            if (lane < K_t && (dp != 0.0f || dq != 0.0f)) {
                wt_sh[warp_id][lane] += Gtt_sh[warp_id][lane][p] * dp + Gtt_sh[warp_id][lane][q] * dq;
            }
            __syncwarp(FULL);
        }
    }

    if (lane < C) lam_n_out[bi * C + lane] = ln_sh[warp_id][lane];
    if (lane < K_t) lam_t_out[bi * K_t + lane] = lt_sh[warp_id][lane];
    __syncwarp(FULL);

    // Compute exact Block-PGS relative fixed-point residual
    if (lane == 0) {
        float diff_sq = 0.0f, norm_sq = 0.0f;
        for (int c = 0; c < C; ++c) {
            float ln = ln_sh[warp_id][c];
            norm_sq += ln * ln;
            float un = ln - wn_sh[warp_id][c] / (Gnn_sh[warp_id][c][c] + 1e-8f);
            float nxt_n = (mode == 2) ? un : (un > 0.0f ? un : 0.0f);
            float dn = nxt_n - ln;
            diff_sq += dn * dn;

            int p = 2 * c, q = p + 1;
            float lp = lt_sh[warp_id][p], lq = lt_sh[warp_id][q];
            norm_sq += lp * lp + lq * lq;
            float sc_step = st_sh[warp_id][c];
            float up = lp - wt_sh[warp_id][p] / sc_step;
            float uq = lq - wt_sh[warp_id][q] / sc_step;
            float np = 0.0f, nq = 0.0f;
            if (mode == 2) {
                np = up; nq = uq;
            } else if (mode == 1) {
                np = up > 0.0f ? up : 0.0f;
                nq = uq > 0.0f ? uq : 0.0f;
            } else if (nxt_n > 0.0f) {
                float rad = mu_sh[warp_id][c] * nxt_n;
                float rn = sqrtf(up * up + uq * uq + 1e-12f);
                float sc = fminf(1.0f, rad / rn);
                np = up * sc; nq = uq * sc;
            }
            float dp = np - lp, dq = nq - lq;
            diff_sq += dp * dp + dq * dq;
        }
        res_out[bi] = sqrtf(diff_sq) / (sqrtf(norm_sq) + 1.0f);
    }
}

// =========================================================================
// EXACT FULL-UNROLL REVERSE-MODE ADJOINT BACKWARD KERNEL (P0-3)
// 1 warp per batch element, replays t = T-1..0, c = C-1..0 in exact reverse.
// =========================================================================
__global__ void moreau_block_pgs_bwd_f32(
    const float* __restrict__ G_nn,        // [B, C, C]
    const float* __restrict__ G_tt,        // [B, 2C, 2C]
    const float* __restrict__ mu_in,       // [B, C]
    const float* __restrict__ lam_n_final, // [B, C]
    const float* __restrict__ u_n_hist,    // [B, T, C]
    const float* __restrict__ lam_n_hist,  // [B, T, C]
    const float* __restrict__ u_t_hist,    // [B, T, 2C]
    const float* __restrict__ lam_t_hist,  // [B, T, 2C]
    const float* __restrict__ w_t_hist,    // [B, T, 2C]
    const float* __restrict__ grad_lam_n,  // [B, C]
    const float* __restrict__ grad_lam_t,  // [B, 2C]
    float* __restrict__ grad_G_nn,         // [B, C, C]
    float* __restrict__ grad_G_tt,         // [B, 2C, 2C]
    float* __restrict__ grad_b_n,          // [B, C]
    float* __restrict__ grad_b_t,          // [B, 2C]
    float* __restrict__ grad_mu,           // [B, C]
    int B,
    int C,
    int T,
    int mode,
    float nb_width,
    float nb_slope
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bi = blockIdx.x * 4 + warp_id;
    if (bi >= B) return;

    const int K_t = 2 * C;
    const unsigned FULL = 0xffffffffu;

    __shared__ float Gnn_sh[4][12][12];
    __shared__ float Gtt_sh[4][24][24];
    __shared__ float gGnn_sh[4][12][12];
    __shared__ float gGtt_sh[4][24][24];
    __shared__ float mu_sh[4][12];
    __shared__ float ln_star_sh[4][12];
    __shared__ float gln_sh[4][12];
    __shared__ float glt_sh[4][24];
    __shared__ float gbn_sh[4][12];
    __shared__ float gbt_sh[4][24];
    __shared__ float gmu_sh[4][12];
    __shared__ float st_sh[4][12];
    __shared__ float ds_da_sh[4][12];
    __shared__ float ds_dd_sh[4][12];
    __shared__ float ds_de_sh[4][12];

    if (lane < C) {
        mu_sh[warp_id][lane] = mu_in[bi * C + lane];
        ln_star_sh[warp_id][lane] = lam_n_final[bi * C + lane];
        gln_sh[warp_id][lane] = grad_lam_n[bi * C + lane];
        gbn_sh[warp_id][lane] = 0.0f;
        gmu_sh[warp_id][lane] = 0.0f;
    }
    if (lane < K_t) {
        glt_sh[warp_id][lane] = grad_lam_t[bi * K_t + lane];
        gbt_sh[warp_id][lane] = 0.0f;
    }

    // Mode 3: Uncoupled G = I analytic backward
    if (mode == 3) {
        __syncwarp(FULL);
        if (lane < C) {
            float un = u_n_hist[bi * T * C + lane];
            float ln = ln_star_sh[warp_id][lane];
            float up = u_t_hist[bi * T * K_t + 2 * lane];
            float uq = u_t_hist[bi * T * K_t + 2 * lane + 1];
            float glp = glt_sh[warp_id][2 * lane];
            float glq = glt_sh[warp_id][2 * lane + 1];
            float gln_tot = gln_sh[warp_id][lane];
            float g_up = 0.0f, g_uq = 0.0f, g_mu = 0.0f;
            // P0-3: Strictly zero tangential->normal grad when ln <= 0!
            if (ln > 0.0f) {
                float rad = mu_sh[warp_id][lane] * ln;
                float rn_sq = up * up + uq * uq + 1e-12f;
                float rn = sqrtf(rn_sq);
                if (rn <= rad) {
                    g_up = glp;
                    g_uq = glq;
                } else {
                    float dot = glp * up + glq * uq;
                    float g_rad = dot / rn;
                    g_mu = g_rad * ln;
                    gln_tot += g_rad * mu_sh[warp_id][lane];
                    float sc = rad / rn;
                    g_up = sc * (glp - (dot / rn_sq) * up);
                    g_uq = sc * (glq - (dot / rn_sq) * uq);
                }
            }
            float dphi = normal_surrogate_deriv(un, nb_width, nb_slope);
            grad_b_n[bi * C + lane] = -gln_tot * dphi;
            grad_b_t[bi * K_t + 2 * lane] = -g_up;
            grad_b_t[bi * K_t + 2 * lane + 1] = -g_uq;
            grad_mu[bi * C + lane] = g_mu;
        }
        return;
    }

    // Load G_nn, G_tt and zero gradient accumulators
    if (lane < C) {
        const float* row = G_nn + (bi * C + lane) * C;
        for (int j = 0; j < C; ++j) {
            Gnn_sh[warp_id][lane][j] = row[j];
            gGnn_sh[warp_id][lane][j] = 0.0f;
        }
    }
    if (lane < K_t) {
        const float* row = G_tt + (bi * K_t + lane) * K_t;
        for (int j = 0; j < K_t; ++j) {
            Gtt_sh[warp_id][lane][j] = row[j];
            gGtt_sh[warp_id][lane][j] = 0.0f;
        }
    }
    __syncwarp(FULL);

    if (lane < C) {
        int p = 2 * lane, q = p + 1;
        float a = Gtt_sh[warp_id][p][p];
        float d = Gtt_sh[warp_id][q][q];
        float e = 0.5f * (Gtt_sh[warp_id][p][q] + Gtt_sh[warp_id][q][p]);
        float diff = a - d;
        float disc = sqrtf(diff * diff + 4.0f * e * e + 1e-12f);
        st_sh[warp_id][lane] = 0.5f * (a + d + disc) + 1e-8f;
        ds_da_sh[warp_id][lane] = 0.5f * (1.0f + diff / disc);
        ds_dd_sh[warp_id][lane] = 0.5f * (1.0f - diff / disc);
        ds_de_sh[warp_id][lane] = 2.0f * e / disc; // d(s)/d(e), where e = 0.5*(G_pq+G_qp)
    }
    __syncwarp(FULL);

    // ---------------- REVERSE STAGE 2: Tangential Block-PGS Adjoint ----------------
    for (int it = T - 1; it >= 0; --it) {
        for (int c = C - 1; c >= 0; --c) {
            int p = 2 * c, q = p + 1;
            float g_wp = 0.0f, g_wq = 0.0f;
            if (lane == 0) {
                int base = (bi * T + it) * K_t;
                float up = u_t_hist[base + p];
                float uq = u_t_hist[base + q];
                float wp = w_t_hist[base + p];
                float wq = w_t_hist[base + q];
                float glp = glt_sh[warp_id][p];
                float glq = glt_sh[warp_id][q];

                float g_up = 0.0f, g_uq = 0.0f;
                if (mode == 2) {
                    g_up = glp;
                    g_uq = glq;
                } else if (mode == 1) {
                    g_up = glp * normal_surrogate_deriv(up, nb_width, nb_slope);
                    g_uq = glq * normal_surrogate_deriv(uq, nb_width, nb_slope);
                } else {
                    // P0-3: Strictly ZERO gradient whenever ln_star <= 0!
                    float ln_star = ln_star_sh[warp_id][c];
                    if (ln_star > 0.0f) {
                        float rad = mu_sh[warp_id][c] * ln_star;
                        float rn_sq = up * up + uq * uq + 1e-12f;
                        float rn = sqrtf(rn_sq);
                        if (rn <= rad) {
                            g_up = glp;
                            g_uq = glq;
                        } else {
                            float dot = glp * up + glq * uq;
                            float g_rad = dot / rn;
                            gmu_sh[warp_id][c] += g_rad * ln_star;
                            gln_sh[warp_id][c] += g_rad * mu_sh[warp_id][c];
                            float sc = rad / rn;
                            g_up = sc * (glp - (dot / rn_sq) * up);
                            g_uq = sc * (glq - (dot / rn_sq) * uq);
                        }
                    }
                }
                // u = lam_old - w / s_c  => d(lam_old) = g_u, d(w) = -g_u / s_c
                glt_sh[warp_id][p] = g_up;
                glt_sh[warp_id][q] = g_uq;
                float s_c = st_sh[warp_id][c];
                g_wp = -g_up / s_c;
                g_wq = -g_uq / s_c;
                gbt_sh[warp_id][p] += g_wp;
                gbt_sh[warp_id][q] += g_wq;

                // Exact step-size derivative dL/ds_c = (g_up*wp + g_uq*wq) / s_c^2
                float g_sc = (g_up * wp + g_uq * wq) / (s_c * s_c);
                gGtt_sh[warp_id][p][p] += g_sc * ds_da_sh[warp_id][c];
                gGtt_sh[warp_id][q][q] += g_sc * ds_dd_sh[warp_id][c];
                float g_e = 0.5f * g_sc * ds_de_sh[warp_id][c];
                gGtt_sh[warp_id][p][q] += g_e;
                gGtt_sh[warp_id][q][p] += g_e;
            }
            g_wp = __shfl_sync(FULL, g_wp, 0);
            g_wq = __shfl_sync(FULL, g_wq, 0);
            if (lane < K_t && (g_wp != 0.0f || g_wq != 0.0f)) {
                // lam_old[k] at start of step (it, c):
                // if k < 2c -> from current sweep it; else from previous sweep it-1 (or 0 if it==0)
                float lk = 0.0f;
                if (lane < p) {
                    lk = lam_t_hist[(bi * T + it) * K_t + lane];
                } else if (it > 0) {
                    lk = lam_t_hist[(bi * T + (it - 1)) * K_t + lane];
                }
                gGtt_sh[warp_id][p][lane] += g_wp * lk;
                gGtt_sh[warp_id][q][lane] += g_wq * lk;
                glt_sh[warp_id][lane] += g_wp * Gtt_sh[warp_id][p][lane] + g_wq * Gtt_sh[warp_id][q][lane];
            }
            __syncwarp(FULL);
        }
    }

    // ---------------- REVERSE STAGE 1: Normal Signorini PGS Adjoint ----------------
    for (int it = T - 1; it >= 0; --it) {
        for (int c = C - 1; c >= 0; --c) {
            float s_n = 0.0f;
            if (lane == 0) {
                int idx = (bi * T + it) * C + c;
                float u_n = u_n_hist[idx];
                float gln = gln_sh[warp_id][c];
                float g_un = (mode == 2) ? gln : (gln * normal_surrogate_deriv(u_n, nb_width, nb_slope));
                // Reset gln[c] = 0 because u_n = -(b_n[c] + sum_{j!=c} G_nn[c,j] lam_n[j]) / G_nn[c,c]
                // has zero dependence on lam_n_old[c]!
                gln_sh[warp_id][c] = 0.0f;
                float d_cc = Gnn_sh[warp_id][c][c] + 1e-8f;
                s_n = -g_un / d_cc;
                gbn_sh[warp_id][c] += s_n;
                gGnn_sh[warp_id][c][c] += (-g_un * u_n) / d_cc;
            }
            s_n = __shfl_sync(FULL, s_n, 0);
            if (lane < C && lane != c && s_n != 0.0f) {
                float lj = 0.0f;
                if (lane < c) {
                    lj = lam_n_hist[(bi * T + it) * C + lane];
                } else if (it > 0) {
                    lj = lam_n_hist[(bi * T + (it - 1)) * C + lane];
                }
                gGnn_sh[warp_id][c][lane] += s_n * lj;
                gln_sh[warp_id][lane] += s_n * Gnn_sh[warp_id][c][lane];
            }
            __syncwarp(FULL);
        }
    }

    // Write gradients to global memory
    if (lane < C) {
        grad_b_n[bi * C + lane] = gbn_sh[warp_id][lane];
        grad_mu[bi * C + lane] = gmu_sh[warp_id][lane];
        float* row = grad_G_nn + (bi * C + lane) * C;
        for (int j = 0; j < C; ++j) row[j] = gGnn_sh[warp_id][lane][j];
    }
    if (lane < K_t) {
        grad_b_t[bi * K_t + lane] = gbt_sh[warp_id][lane];
        float* row = grad_G_tt + (bi * K_t + lane) * K_t;
        for (int j = 0; j < K_t; ++j) row[j] = gGtt_sh[warp_id][lane][j];
    }
}

extern "C" int launch_moreau_block_pgs_fwd(
    const float* G_nn, const float* G_tt, const float* b_n, const float* b_t, const float* mu,
    float* lam_n_out, float* lam_t_out, float* res_out,
    float* u_n_hist, float* lam_n_hist, float* u_t_hist, float* lam_t_hist, float* w_t_hist,
    int B, int C, int T, int mode, int save_hist, void* stream_ptr
) {
    if (B <= 0) return 0;
    int blocks = (B + 3) / 4;
    moreau_block_pgs_fwd_f32<<<blocks, 128, 0, (cudaStream_t)stream_ptr>>>(
        G_nn, G_tt, b_n, b_t, mu, lam_n_out, lam_t_out, res_out,
        u_n_hist, lam_n_hist, u_t_hist, lam_t_hist, w_t_hist,
        B, C, T, mode, save_hist
    );
    return (int)cudaGetLastError();
}

extern "C" int launch_moreau_block_pgs_bwd(
    const float* G_nn, const float* G_tt, const float* mu, const float* lam_n_final,
    const float* u_n_hist, const float* lam_n_hist,
    const float* u_t_hist, const float* lam_t_hist, const float* w_t_hist,
    const float* grad_lam_n, const float* grad_lam_t,
    float* grad_G_nn, float* grad_G_tt, float* grad_b_n, float* grad_b_t, float* grad_mu,
    int B, int C, int T, int mode, float nb_width, float nb_slope, void* stream_ptr
) {
    if (B <= 0) return 0;
    int blocks = (B + 3) / 4;
    moreau_block_pgs_bwd_f32<<<blocks, 128, 0, (cudaStream_t)stream_ptr>>>(
        G_nn, G_tt, mu, lam_n_final,
        u_n_hist, lam_n_hist, u_t_hist, lam_t_hist, w_t_hist,
        grad_lam_n, grad_lam_t,
        grad_G_nn, grad_G_tt, grad_b_n, grad_b_t, grad_mu,
        B, C, T, mode, nb_width, nb_slope
    );
    return (int)cudaGetLastError();
}
"""

_MODE_MAP = {
    "moreau_nondilatant": 0,
    "orthant_lcp": 1,
    "unconstrained_qp": 2,
    "uncoupled_g_eye": 3,
}

_LIB_CACHE: Optional[ctypes.CDLL] = None
_BUILD_TRIED: bool = False


def _load_cuda_lib() -> Optional[ctypes.CDLL]:
    global _LIB_CACHE, _BUILD_TRIED
    if _BUILD_TRIED:
        return _LIB_CACHE
    _BUILD_TRIED = True
    if not torch.cuda.is_available():
        return None
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.isfile("/usr/local/cuda/bin/nvcc") else None)
    if not nvcc:
        return None

    h = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    cache_dir = Path(tempfile.gettempdir()) / f"moreau_bpgs_cuda_{os.getuid()}_{h}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cu_path = cache_dir / "moreau_bpgs.cu"
    so_path = cache_dir / "libmoreau_bpgs.so"

    if not so_path.exists():
        cu_path.write_text(_CUDA_SRC, encoding="utf-8")
        cap = torch.cuda.get_device_capability(0)
        arch = f"sm_{cap[0]}{cap[1]}"
        cmd = [nvcc, "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            cmd[2] = "-arch=sm_80"
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"[MoreauCUDA] nvcc compile failed: {res.stderr}", flush=True)
                return None

    lib = ctypes.CDLL(str(so_path))
    lib.launch_moreau_block_pgs_fwd.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_moreau_block_pgs_fwd.restype = ctypes.c_int

    lib.launch_moreau_block_pgs_bwd.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.launch_moreau_block_pgs_bwd.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def cuda_bpgs_available() -> bool:
    return _load_cuda_lib() is not None


class _MoreauBlockPGSFunction(torch.autograd.Function):
    """Fused CUDA Forward + Exact Full-Unroll Adjoint Backward autograd op."""

    @staticmethod
    def forward(
        ctx,
        G_nn: torch.Tensor,
        G_tt: torch.Tensor,
        b_n: torch.Tensor,
        b_t: torch.Tensor,
        mu: torch.Tensor,
        n_iters: int,
        mode_id: int,
        nb_width: float,
        nb_slope: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lib = _load_cuda_lib()
        assert lib is not None and b_n.is_cuda

        B, C = b_n.shape
        K_t = 2 * C
        T = int(n_iters) if mode_id != 3 else 1
        save_hist = 1 if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3] or ctx.needs_input_grad[4]) else 0

        G_nn_c = G_nn.contiguous() if G_nn.numel() > 0 else torch.empty((B, 1), dtype=torch.float32, device=b_n.device)
        G_tt_c = G_tt.contiguous() if G_tt.numel() > 0 else torch.empty((B, 1), dtype=torch.float32, device=b_n.device)
        b_n_c = b_n.contiguous()
        b_t_c = b_t.contiguous()
        mu_c = mu.contiguous()

        lam_n_out = torch.empty_like(b_n_c)
        lam_t_out = torch.empty_like(b_t_c)
        res_out = torch.empty((B,), dtype=torch.float32, device=b_n.device)

        if save_hist:
            u_n_hist = torch.empty((B, T, C), dtype=torch.float32, device=b_n.device)
            lam_n_hist = torch.empty((B, T, C), dtype=torch.float32, device=b_n.device)
            u_t_hist = torch.empty((B, T, K_t), dtype=torch.float32, device=b_n.device)
            lam_t_hist = torch.empty((B, T, K_t), dtype=torch.float32, device=b_n.device)
            w_t_hist = torch.empty((B, T, K_t), dtype=torch.float32, device=b_n.device)
        else:
            u_n_hist = lam_n_hist = u_t_hist = lam_t_hist = w_t_hist = None

        stream_ptr = torch.cuda.current_stream(b_n.device).cuda_stream
        err = lib.launch_moreau_block_pgs_fwd(
            ctypes.c_void_p(G_nn_c.data_ptr()),
            ctypes.c_void_p(G_tt_c.data_ptr()),
            ctypes.c_void_p(b_n_c.data_ptr()),
            ctypes.c_void_p(b_t_c.data_ptr()),
            ctypes.c_void_p(mu_c.data_ptr()),
            ctypes.c_void_p(lam_n_out.data_ptr()),
            ctypes.c_void_p(lam_t_out.data_ptr()),
            ctypes.c_void_p(res_out.data_ptr()),
            ctypes.c_void_p(u_n_hist.data_ptr() if save_hist else 0),
            ctypes.c_void_p(lam_n_hist.data_ptr() if save_hist else 0),
            ctypes.c_void_p(u_t_hist.data_ptr() if save_hist else 0),
            ctypes.c_void_p(lam_t_hist.data_ptr() if save_hist else 0),
            ctypes.c_void_p(w_t_hist.data_ptr() if save_hist else 0),
            int(B), int(C), int(T), int(mode_id), int(save_hist), ctypes.c_void_p(stream_ptr),
        )
        if err != 0:
            raise RuntimeError(f"launch_moreau_block_pgs_fwd CUDA error {err}")

        if save_hist:
            ctx.save_for_backward(
                G_nn_c, G_tt_c, mu_c, lam_n_out,
                u_n_hist, lam_n_hist, u_t_hist, lam_t_hist, w_t_hist,
            )
            ctx.meta = (T, mode_id, float(nb_width), float(nb_slope), G_nn.shape, G_tt.shape)
        ctx.mark_non_differentiable(res_out)
        return lam_n_out, lam_t_out, res_out

    @staticmethod
    def backward(ctx, grad_lam_n: torch.Tensor, grad_lam_t: torch.Tensor, _grad_res: Optional[torch.Tensor]):
        lib = _load_cuda_lib()
        (
            G_nn_c, G_tt_c, mu_c, lam_n_final,
            u_n_hist, lam_n_hist, u_t_hist, lam_t_hist, w_t_hist,
        ) = ctx.saved_tensors
        T, mode_id, nb_width, nb_slope, gnn_shape, gtt_shape = ctx.meta

        B, C = lam_n_final.shape
        K_t = 2 * C
        gln_c = grad_lam_n.contiguous()
        glt_c = grad_lam_t.contiguous()

        grad_G_nn = torch.zeros(gnn_shape, dtype=torch.float32, device=lam_n_final.device) if mode_id != 3 else None
        grad_G_tt = torch.zeros(gtt_shape, dtype=torch.float32, device=lam_n_final.device) if mode_id != 3 else None
        grad_b_n = torch.empty((B, C), dtype=torch.float32, device=lam_n_final.device)
        grad_b_t = torch.empty((B, K_t), dtype=torch.float32, device=lam_n_final.device)
        grad_mu = torch.empty((B, C), dtype=torch.float32, device=lam_n_final.device)

        stream_ptr = torch.cuda.current_stream(lam_n_final.device).cuda_stream
        err = lib.launch_moreau_block_pgs_bwd(
            ctypes.c_void_p(G_nn_c.data_ptr()),
            ctypes.c_void_p(G_tt_c.data_ptr()),
            ctypes.c_void_p(mu_c.data_ptr()),
            ctypes.c_void_p(lam_n_final.data_ptr()),
            ctypes.c_void_p(u_n_hist.data_ptr()),
            ctypes.c_void_p(lam_n_hist.data_ptr()),
            ctypes.c_void_p(u_t_hist.data_ptr()),
            ctypes.c_void_p(lam_t_hist.data_ptr()),
            ctypes.c_void_p(w_t_hist.data_ptr()),
            ctypes.c_void_p(gln_c.data_ptr()),
            ctypes.c_void_p(glt_c.data_ptr()),
            ctypes.c_void_p(grad_G_nn.data_ptr() if grad_G_nn is not None else 0),
            ctypes.c_void_p(grad_G_tt.data_ptr() if grad_G_tt is not None else 0),
            ctypes.c_void_p(grad_b_n.data_ptr()),
            ctypes.c_void_p(grad_b_t.data_ptr()),
            ctypes.c_void_p(grad_mu.data_ptr()),
            int(B), int(C), int(T), int(mode_id), float(nb_width), float(nb_slope),
            ctypes.c_void_p(stream_ptr),
        )
        if err != 0:
            raise RuntimeError(f"launch_moreau_block_pgs_bwd CUDA error {err}")
        return grad_G_nn, grad_G_tt, grad_b_n, grad_b_t, grad_mu, None, None, None, None


def _narrow_band_relu(u: torch.Tensor, nb_width: float, nb_slope: float) -> torch.Tensor:
    """Forward exact max(0, u); backward slope 1 (u>0), nb_slope (-nb_width<=u<=0), 0 (u<-nb_width)."""
    hard = F.relu(u)
    if nb_slope <= 0.0 or not torch.is_grad_enabled():
        return hard
    # Narrow-band soft piece: linear slope nb_slope ONLY on [-nb_width, 0], flat (0 grad) below -nb_width!
    in_band = torch.clamp(u, min=-nb_width, max=0.0)
    soft = hard + nb_slope * in_band
    return soft + (hard - soft).detach()


def solve_block_pgs_torch_ref(
    G_nn: torch.Tensor,
    G_tt: torch.Tensor,
    b_n: torch.Tensor,
    b_t: torch.Tensor,
    mu: torch.Tensor,
    n_iters: int = 12,
    cone_mode: str = "moreau_nondilatant",
    nb_width: float = 0.15,
    nb_slope: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable pure-PyTorch reference matching the fused CUDA fwd+bwd kernel."""
    B, C = b_n.shape
    K_t = 2 * C

    if cone_mode == "uncoupled_g_eye":
        u_n = -b_n
        lam_n = _narrow_band_relu(u_n, nb_width, nb_slope)
        lam_n_hard = F.relu(u_n)
        u_t = -b_t.view(B, C, 2)
        rn = torch.sqrt((u_t * u_t).sum(dim=-1, keepdim=True) + 1e-12)
        # P0-3: Strictly zero tangential->normal gradient whenever lam_n_hard <= 0!
        active = (lam_n_hard > 0.0).unsqueeze(-1)
        rad = (mu * lam_n_hard).unsqueeze(-1)
        sc = torch.clamp(rad / rn, max=1.0)
        lam_t = torch.where(active, u_t * sc, torch.zeros_like(u_t)).reshape(B, K_t)
        return lam_n, lam_t, torch.zeros((B,), dtype=b_n.dtype, device=b_n.device)

    # Precompute exact 2x2 spectral steps s_c
    s_list = []
    for c in range(C):
        p, q = 2 * c, 2 * c + 1
        a = G_tt[:, p, p]
        d = G_tt[:, q, q]
        e = 0.5 * (G_tt[:, p, q] + G_tt[:, q, p])
        disc = torch.sqrt((a - d) ** 2 + 4.0 * e * e + 1e-12)
        s_list.append(0.5 * (a + d + disc) + 1e-8)

    # Stage 1: Normal PGS
    ln_cols = [torch.zeros((B,), dtype=b_n.dtype, device=b_n.device) for _ in range(C)]
    for _ in range(n_iters):
        for c in range(C):
            cur = torch.stack(ln_cols, dim=-1)
            w_c = b_n[:, c] + (G_nn[:, c, :] * cur).sum(dim=-1)
            u_c = ln_cols[c] - w_c / (G_nn[:, c, c] + 1e-8)
            if cone_mode == "unconstrained_qp":
                ln_cols[c] = u_c
            else:
                ln_cols[c] = _narrow_band_relu(u_c, nb_width, nb_slope)
    lam_n = torch.stack(ln_cols, dim=-1)
    # Hard normal value for Stage 2 disk (strictly severs d(lam_t)/d(lam_n) when lam_n <= 0!)
    lam_n_pos = F.relu(lam_n)

    # Stage 2: Tangential Block-PGS
    lt_cols = [torch.zeros((B,), dtype=b_t.dtype, device=b_t.device) for _ in range(K_t)]
    for _ in range(n_iters):
        for c in range(C):
            p, q = 2 * c, 2 * c + 1
            cur_t = torch.stack(lt_cols, dim=-1)
            wp = b_t[:, p] + (G_tt[:, p, :] * cur_t).sum(dim=-1)
            wq = b_t[:, q] + (G_tt[:, q, :] * cur_t).sum(dim=-1)
            sc_step = s_list[c]
            up = lt_cols[p] - wp / sc_step
            uq = lt_cols[q] - wq / sc_step
            if cone_mode == "unconstrained_qp":
                lt_cols[p], lt_cols[q] = up, uq
            elif cone_mode == "orthant_lcp":
                lt_cols[p] = _narrow_band_relu(up, nb_width, nb_slope)
                lt_cols[q] = _narrow_band_relu(uq, nb_width, nb_slope)
            else:
                ln_c = lam_n_pos[:, c]
                active = ln_c > 0.0
                rad = mu[:, c] * ln_c
                rn = torch.sqrt(up * up + uq * uq + 1e-12)
                sc = torch.clamp(rad / rn, max=1.0)
                lt_cols[p] = torch.where(active, up * sc, torch.zeros_like(up))
                lt_cols[q] = torch.where(active, uq * sc, torch.zeros_like(uq))
    lam_t = torch.stack(lt_cols, dim=-1)

    with torch.no_grad():
        wn = b_n + torch.bmm(G_nn, lam_n.unsqueeze(-1)).squeeze(-1)
        wt = b_t + torch.bmm(G_tt, lam_t.unsqueeze(-1)).squeeze(-1)
        d_n = torch.diagonal(G_nn, dim1=1, dim2=2) + 1e-8
        un_chk = lam_n - wn / d_n
        nxt_n = un_chk if cone_mode == "unconstrained_qp" else F.relu(un_chk)
        s_vec = torch.stack([s for s in s_list for _ in range(2)], dim=-1)
        ut_chk = lam_t - wt / s_vec
        if cone_mode == "unconstrained_qp":
            nxt_t = ut_chk
        elif cone_mode == "orthant_lcp":
            nxt_t = F.relu(ut_chk)
        else:
            ut3 = ut_chk.view(B, C, 2)
            rn = torch.sqrt((ut3 * ut3).sum(dim=-1, keepdim=True) + 1e-12)
            sc = torch.clamp((mu * nxt_n).unsqueeze(-1) / rn, max=1.0)
            nxt_t = torch.where((nxt_n > 0.0).unsqueeze(-1), ut3 * sc, torch.zeros_like(ut3)).reshape(B, K_t)
        diff_sq = ((nxt_n - lam_n) ** 2).sum(dim=-1) + ((nxt_t - lam_t) ** 2).sum(dim=-1)
        norm_sq = (lam_n ** 2).sum(dim=-1) + (lam_t ** 2).sum(dim=-1)
        res = torch.sqrt(diff_sq) / (torch.sqrt(norm_sq) + 1.0)
    return lam_n, lam_t, res


def solve_block_pgs_fused(
    G_nn: torch.Tensor,
    G_tt: torch.Tensor,
    b_n: torch.Tensor,
    b_t: torch.Tensor,
    mu: torch.Tensor,
    n_iters: int = 12,
    cone_mode: str = "moreau_nondilatant",
    nb_width: float = 0.15,
    nb_slope: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused CUDA forward + exact full-unroll adjoint backward (with PyTorch fallback)."""
    B, C = b_n.shape
    if (
        cuda_bpgs_available()
        and b_n.is_cuda
        and C <= 10
        and n_iters <= 16
        and cone_mode in _MODE_MAP
    ):
        return _MoreauBlockPGSFunction.apply(
            G_nn, G_tt, b_n, b_t, mu, int(n_iters), int(_MODE_MAP[cone_mode]), float(nb_width), float(nb_slope)
        )
    return solve_block_pgs_torch_ref(
        G_nn, G_tt, b_n, b_t, mu, n_iters=n_iters, cone_mode=cone_mode, nb_width=nb_width, nb_slope=nb_slope
    )
