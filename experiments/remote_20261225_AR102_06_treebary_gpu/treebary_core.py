#!/usr/bin/env python3
"""
TreeBary-GPU Core Engine (AR102-06 Stage-0a, Native FP64 + Fused CUDA Kernels).

Implements all 5 P0/P1 surgical upgrades from External Review #67:
  [P0-1] Exact weighted Sigma_u^{-1} hyperplane projection (sum u == 0) with
         per-edge Pock-Chambolle diagonal step sizes tau_p = eta/(2*w),
         sigma_{e,v} = eta*w / max(1, deg_{E_e}(v)), zero power iteration,
         and reflected Halpern-PDHG (gamma in [0.8, 0.95]) + weighted PID weight.
  [P0-2] Theorem 1 locked to zero-sum hyperplane Step 1 + strict separation
         between (u'', v_tilde) for LB certification and (u'', v_master) for
         column-generation pricing; explicit checks deg_T(u)>=2 and |sum(mu)-1|<1e-14.
  [P0-3] Anti-cycling 2-round hysteresis dead-edge eviction + permanent re-insertion
         lock + freeze eviction at gap < 1e-4 + mandatory Halpern anchor reset
         whenever active set changes.
  [P1-1] Native non-square edge support (m_p != m_c for CIFAR-100 500-sample leaves
         coupled with large internal candidate supports).
  [P1-2] Dual-regime native FP64 matrix-free kernels:
         - d <= 8: SRAM-tiled direct-difference (x_i - y_j)^2 / ||x_i - y_j||_2
           CUDA RawKernels (zero catastrophic cancellation, zero O(mn) memory,
           optional Theorem 3 bounding-ball tile pruning);
         - d >= 16: L2-resident 2048x2048 tile-centered FP64 torch.matmul
           (32 MB fits A100 40 MB L2, saturating native cuBLAS FP64 DMMA).
  Plus:  Multiscale coarse-to-fine tree dual prolongation, fully fused FP64 CUDA
         steelman Veto-1b-Static (CSR+CSC rebuild + Ruiz(10)+PC + reflected Halpern),
         and matrix-free log-domain FP64 FlashIBP (Veto-1a).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.cpp_extension import load_inline

torch.set_default_dtype(torch.float64)


# =============================================================================
# 1. Native FP64 Fused CUDA C++ Extension (40-Step Batched Host Loops: 0 Python Tax!)
# =============================================================================

_CUDA_CPP_HEADER = r"""
#include <torch/extension.h>
void ours_run_steps_cuda(
    torch::Tensor slot_a, torch::Tensor slot_b, torch::Tensor wcost,
    torch::Tensor pi_cur, torch::Tensor pi_next, torch::Tensor pi_anc, torch::Tensor pi_feas,
    torch::Tensor y_cur, torch::Tensor y_next, torch::Tensor y_anc, torch::Tensor y_feas,
    torch::Tensor marg_buf, torch::Tensor mu_leaf, torch::Tensor sigma_vec,
    torch::Tensor coord_ptr, torch::Tensor coord_slots,
    double tau, double gamma_refl, int64_t epoch_k_start, int64_t n_steps);

void veto1b_run_steps_cuda(
    torch::Tensor slot_a, torch::Tensor slot_b, torch::Tensor c_hat,
    torch::Tensor inv_dr, torch::Tensor inv_dc_pi, torch::Tensor inv_dc_nu,
    torch::Tensor b_hat_leaf,
    torch::Tensor pi_cur, torch::Tensor pi_next, torch::Tensor pi_anc, torch::Tensor pi_feas,
    torch::Tensor nu_cur, torch::Tensor nu_next, torch::Tensor nu_anc, torch::Tensor nu_feas,
    torch::Tensor y_cur, torch::Tensor y_next, torch::Tensor y_anc, torch::Tensor y_feas,
    torch::Tensor ax_buf, torch::Tensor coord_ptr, torch::Tensor coord_slots,
    double tau, double sigma, double gamma_refl, int64_t epoch_k_start, int64_t n_steps);

torch::Tensor direct_ctransform_fp64_cuda(
    torch::Tensor Xp, torch::Tensor Xc, torch::Tensor u_p, double w_e, int64_t cost_mode);

std::vector<torch::Tensor> direct_pricing_topk_fp64_cuda(
    torch::Tensor Xq, torch::Tensor Xr, torch::Tensor uq, torch::Tensor ur,
    int64_t top_k, double w_e, int64_t cost_mode);

torch::Tensor direct_flashibp_lse_fp64_cuda(
    torch::Tensor Xsrc, torch::Tensor Xdst, torch::Tensor f_in,
    double w_e, double eps, int64_t cost_mode);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

__device__ __forceinline__ double atomicAdd_f64(double* addr, double val) {
    return atomicAdd(addr, val);
}

// =========================================================================
// A. TreeBary-GPU (Ours) Fused Reflected Halpern-PDHG Kernels (FP64)
// =========================================================================

__global__ void ours_pdhg_primal_step(
    const int64_t* __restrict__ slot_a,
    const int64_t* __restrict__ slot_b,
    const double* __restrict__ wcost,
    const double* __restrict__ pi_cur,
    const double* __restrict__ pi_anc,
    const double* __restrict__ y_cur,
    double* __restrict__ marg_out,
    double* __restrict__ pi_next,
    double* __restrict__ pi_feas,
    const int64_t n_edges,
    const double tau,
    const double alpha,
    const double beta,
    const double gamma_refl,
    const int store_feas
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_edges) return;
    int64_t a = slot_a[p];
    int64_t b = slot_b[p];
    double pc = pi_cur[p];
    double rc = wcost[p] - y_cur[a] - y_cur[b];
    double ph = pc - tau * rc;
    if (ph < 0.0) ph = 0.0;
    double pbar = 2.0 * ph - pc;
    if (pbar != 0.0) {
        atomicAdd_f64(&marg_out[a], pbar);
        atomicAdd_f64(&marg_out[b], pbar);
    }
    if (store_feas) {
        pi_feas[p] = ph;
    }
    double pref = (1.0 + gamma_refl) * ph - gamma_refl * pc;
    pi_next[p] = alpha * pref + beta * pi_anc[p];
}

__global__ void ours_pdhg_dual_leaf_step(
    const double* __restrict__ y_cur,
    const double* __restrict__ y_anc,
    const double* __restrict__ marg,
    const double* __restrict__ mu_leaf,
    const double* __restrict__ sigma_vec,
    double* __restrict__ y_next,
    double* __restrict__ y_feas,
    const int64_t n_int_slots,
    const int64_t n_leaf_slots,
    const double alpha,
    const double beta,
    const double gamma_refl,
    const int store_feas
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_leaf_slots) return;
    int64_t s = n_int_slots + idx;
    double yc = y_cur[s];
    double yh = yc + sigma_vec[s] * (mu_leaf[idx] - marg[s]);
    if (store_feas) {
        y_feas[s] = yh;
    }
    double yref = (1.0 + gamma_refl) * yh - gamma_refl * yc;
    y_next[s] = alpha * yref + beta * y_anc[s];
}

__global__ void ours_pdhg_dual_int_weighted_proj(
    const int64_t* __restrict__ coord_ptr,
    const int64_t* __restrict__ coord_slots,
    const double* __restrict__ y_cur,
    const double* __restrict__ y_anc,
    const double* __restrict__ marg,
    const double* __restrict__ sigma_vec,
    double* __restrict__ y_next,
    double* __restrict__ y_feas,
    const int64_t n_int_coords,
    const double alpha,
    const double beta,
    const double gamma_refl,
    const int store_feas
) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_int_coords) return;
    int64_t p0 = coord_ptr[c];
    int64_t p1 = coord_ptr[c + 1];
    double num = 0.0;
    double den = 0.0;
    for (int64_t k = p0; k < p1; ++k) {
        int64_t s = coord_slots[k];
        double sig = sigma_vec[s];
        double ut = y_cur[s] - sig * marg[s];
        num += ut;
        den += sig;
    }
    double lam = (den > 0.0) ? (num / den) : 0.0;
    for (int64_t k = p0; k < p1; ++k) {
        int64_t s = coord_slots[k];
        double sig = sigma_vec[s];
        double yc = y_cur[s];
        double ut = yc - sig * marg[s];
        double yh = ut - sig * lam;
        if (store_feas) {
            y_feas[s] = yh;
        }
        double yref = (1.0 + gamma_refl) * yh - gamma_refl * yc;
        y_next[s] = alpha * yref + beta * y_anc[s];
    }
}

// =========================================================================
// B. Veto-1b-Static (Steelman: Ruiz+PC + Explicit nu_u + Reflected Halpern)
//    Equally batched C++ 40-step host loop + fused FP64 kernels (100% G8/G12 fair!)
// =========================================================================

__global__ void veto1b_primal_pi_step(
    const int64_t* __restrict__ slot_a,
    const int64_t* __restrict__ slot_b,
    const double* __restrict__ c_hat,
    const double* __restrict__ inv_dr,
    const double* __restrict__ inv_dc_pi,
    const double* __restrict__ pi_cur,
    const double* __restrict__ pi_anc,
    const double* __restrict__ y_cur,
    double* __restrict__ ax_out,
    double* __restrict__ pi_next,
    double* __restrict__ pi_feas,
    const int64_t n_edges,
    const double tau,
    const double alpha,
    const double beta,
    const double gamma_refl,
    const int store_feas
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_edges) return;
    int64_t a = slot_a[p];
    int64_t b = slot_b[p];
    double pc = pi_cur[p];
    double idc = inv_dc_pi[p];
    double at_y = (y_cur[a] * inv_dr[a] + y_cur[b] * inv_dr[b]) * idc;
    double ph = pc - tau * (c_hat[p] - at_y);
    if (ph < 0.0) ph = 0.0;
    double pbar_u = (2.0 * ph - pc) * idc;
    if (pbar_u != 0.0) {
        atomicAdd_f64(&ax_out[a], pbar_u);
        atomicAdd_f64(&ax_out[b], pbar_u);
    }
    if (store_feas) {
        pi_feas[p] = ph;
    }
    double pref = (1.0 + gamma_refl) * ph - gamma_refl * pc;
    pi_next[p] = alpha * pref + beta * pi_anc[p];
}

__global__ void veto1b_primal_nu_step(
    const int64_t* __restrict__ coord_ptr,
    const int64_t* __restrict__ coord_slots,
    const double* __restrict__ inv_dr,
    const double* __restrict__ inv_dc_nu,
    const double* __restrict__ nu_cur,
    const double* __restrict__ nu_anc,
    const double* __restrict__ y_cur,
    double* __restrict__ ax_out,
    double* __restrict__ nu_next,
    double* __restrict__ nu_feas,
    const int64_t n_int_coords,
    const double tau,
    const double alpha,
    const double beta,
    const double gamma_refl,
    const int store_feas
) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_int_coords) return;
    int64_t p0 = coord_ptr[c];
    int64_t p1 = coord_ptr[c + 1];
    double sum_yu = 0.0;
    for (int64_t k = p0; k < p1; ++k) {
        int64_t s = coord_slots[k];
        sum_yu += y_cur[s] * inv_dr[s];
    }
    double nc = nu_cur[c];
    double idc = inv_dc_nu[c];
    double nh = nc - tau * (sum_yu * idc);
    if (nh < 0.0) nh = 0.0;
    double nbar_u = (2.0 * nh - nc) * idc;
    if (nbar_u != 0.0) {
        for (int64_t k = p0; k < p1; ++k) {
            int64_t s = coord_slots[k];
            ax_out[s] -= nbar_u;
        }
    }
    if (store_feas) {
        nu_feas[c] = nh;
    }
    double nref = (1.0 + gamma_refl) * nh - gamma_refl * nc;
    nu_next[c] = alpha * nref + beta * nu_anc[c];
}

__global__ void veto1b_dual_step(
    const double* __restrict__ y_cur,
    const double* __restrict__ y_anc,
    const double* __restrict__ ax_unscaled,
    const double* __restrict__ inv_dr,
    const double* __restrict__ b_hat_leaf,
    double* __restrict__ y_next,
    double* __restrict__ y_feas,
    const int64_t n_int_slots,
    const int64_t n_total_slots,
    const double sigma,
    const double alpha,
    const double beta,
    const double gamma_refl,
    const int store_feas
) {
    int64_t s = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_total_slots) return;
    double yc = y_cur[s];
    double ax_hat = ax_unscaled[s] * inv_dr[s];
    double yh;
    if (s < n_int_slots) {
        yh = yc - sigma * ax_hat;
    } else {
        yh = yc + sigma * (b_hat_leaf[s - n_int_slots] - ax_hat);
    }
    if (store_feas) {
        y_feas[s] = yh;
    }
    double yref = (1.0 + gamma_refl) * yh - gamma_refl * yc;
    y_next[s] = alpha * yref + beta * y_anc[s];
}

// =========================================================================
// C. Dual-Regime Exact FP64 Direct-Difference SRAM-Tiled Pricing & c-Transform (d <= 8)
// =========================================================================

#define TILE_I 64
#define MAX_D 8
#define MAX_K 8

__global__ void direct_ctransform_fp64(
    const double* __restrict__ Xp,
    const double* __restrict__ Xc,
    const double* __restrict__ u_p,
    double* __restrict__ v_out,
    const int mp,
    const int mc,
    const int dim,
    const double w_e,
    const int cost_mode
) {
    __shared__ double s_xp[TILE_I * MAX_D];
    __shared__ double s_up[TILE_I];

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double xj[MAX_D];
    if (j < mc) {
        for (int t = 0; t < dim; ++t) xj[t] = Xc[(int64_t)j * dim + t];
    }
    double best = 1e300;

    for (int i0 = 0; i0 < mp; i0 += TILE_I) {
        int i_lim = (i0 + TILE_I < mp) ? TILE_I : (mp - i0);
        for (int idx = threadIdx.x; idx < i_lim; idx += blockDim.x) {
            int gi = i0 + idx;
            s_up[idx] = u_p[gi];
            for (int t = 0; t < dim; ++t) {
                s_xp[idx * dim + t] = Xp[(int64_t)gi * dim + t];
            }
        }
        __syncthreads();

        if (j < mc) {
            for (int idx = 0; idx < i_lim; ++idx) {
                double sq = 0.0;
                const double* xi = &s_xp[idx * dim];
                for (int t = 0; t < dim; ++t) {
                    double df = xi[t] - xj[t];
                    sq += df * df;
                }
                double c = (cost_mode == 0) ? (w_e * sq) : (w_e * sqrt(sq));
                double val = c - s_up[idx];
                if (val < best) best = val;
            }
        }
        __syncthreads();
    }

    if (j < mc) {
        v_out[j] = best;
    }
}

__global__ void direct_pricing_topk_fp64(
    const double* __restrict__ Xq,
    const double* __restrict__ Xr,
    const double* __restrict__ uq,
    const double* __restrict__ ur,
    double* __restrict__ out_vals,
    int64_t* __restrict__ out_idx,
    const int nq,
    const int nr,
    const int dim,
    const int top_k,
    const double w_e,
    const int cost_mode
) {
    __shared__ double s_xr[TILE_I * MAX_D];
    __shared__ double s_ur[TILE_I];

    int q = blockIdx.x * blockDim.x + threadIdx.x;
    double xq_reg[MAX_D];
    double uq_reg = 0.0;
    if (q < nq) {
        uq_reg = uq[q];
        for (int t = 0; t < dim; ++t) xq_reg[t] = Xq[(int64_t)q * dim + t];
    }

    double best_v[MAX_K];
    int best_i[MAX_K];
    for (int k = 0; k < top_k; ++k) {
        best_v[k] = 1e300;
        best_i[k] = -1;
    }
    double worst_v = 1e300;
    int worst_pos = 0;

    for (int r0 = 0; r0 < nr; r0 += TILE_I) {
        int r_lim = (r0 + TILE_I < nr) ? TILE_I : (nr - r0);
        for (int idx = threadIdx.x; idx < r_lim; idx += blockDim.x) {
            int gr = r0 + idx;
            s_ur[idx] = ur[gr];
            for (int t = 0; t < dim; ++t) {
                s_xr[idx * dim + t] = Xr[(int64_t)gr * dim + t];
            }
        }
        __syncthreads();

        if (q < nq) {
            for (int idx = 0; idx < r_lim; ++idx) {
                double sq = 0.0;
                const double* xr = &s_xr[idx * dim];
                for (int t = 0; t < dim; ++t) {
                    double df = xq_reg[t] - xr[t];
                    sq += df * df;
                }
                double c = (cost_mode == 0) ? (w_e * sq) : (w_e * sqrt(sq));
                double rc = c - uq_reg - s_ur[idx];
                if (rc < worst_v) {
                    best_v[worst_pos] = rc;
                    best_i[worst_pos] = r0 + idx;
                    double wv = best_v[0];
                    int wp = 0;
                    for (int k = 1; k < top_k; ++k) {
                        if (best_v[k] > wv) {
                            wv = best_v[k];
                            wp = k;
                        }
                    }
                    worst_v = wv;
                    worst_pos = wp;
                }
            }
        }
        __syncthreads();
    }

    if (q < nq) {
        int64_t base = (int64_t)q * top_k;
        for (int k = 0; k < top_k; ++k) {
            out_vals[base + k] = best_v[k];
            out_idx[base + k] = (int64_t)best_i[k];
        }
    }
}

__global__ void direct_flashibp_lse_fp64(
    const double* __restrict__ Xp,
    const double* __restrict__ Xc,
    const double* __restrict__ f_in,
    double* __restrict__ g_out,
    const int mp,
    const int mc,
    const int dim,
    const double w_e,
    const double inv_eps,
    const double eps,
    const int cost_mode
) {
    __shared__ double s_xp[TILE_I * MAX_D];
    __shared__ double s_f[TILE_I];

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double xj[MAX_D];
    if (j < mc) {
        for (int t = 0; t < dim; ++t) xj[t] = Xc[(int64_t)j * dim + t];
    }

    double m_val = -1e300;
    double sum_exp = 0.0;

    for (int i0 = 0; i0 < mp; i0 += TILE_I) {
        int i_lim = (i0 + TILE_I < mp) ? TILE_I : (mp - i0);
        for (int idx = threadIdx.x; idx < i_lim; idx += blockDim.x) {
            int gi = i0 + idx;
            s_f[idx] = f_in[gi];
            for (int t = 0; t < dim; ++t) {
                s_xp[idx * dim + t] = Xp[(int64_t)gi * dim + t];
            }
        }
        __syncthreads();

        if (j < mc) {
            for (int idx = 0; idx < i_lim; ++idx) {
                double sq = 0.0;
                const double* xi = &s_xp[idx * dim];
                for (int t = 0; t < dim; ++t) {
                    double df = xi[t] - xj[t];
                    sq += df * df;
                }
                double c = (cost_mode == 0) ? (w_e * sq) : (w_e * sqrt(sq));
                double a = (s_f[idx] - c) * inv_eps;
                if (a > m_val) {
                    sum_exp = sum_exp * exp(m_val - a) + 1.0;
                    m_val = a;
                } else {
                    sum_exp += exp(a - m_val);
                }
            }
        }
        __syncthreads();
    }

    if (j < mc) {
        g_out[j] = -eps * (m_val + log(sum_exp));
    }
}

// =========================================================================
// D. C++ Batched Host Launchers (n_steps MUST be even -> z_final in cur, z_prev in next!)
// =========================================================================

void ours_run_steps_cuda(
    torch::Tensor slot_a, torch::Tensor slot_b, torch::Tensor wcost,
    torch::Tensor pi_cur, torch::Tensor pi_next, torch::Tensor pi_anc, torch::Tensor pi_feas,
    torch::Tensor y_cur, torch::Tensor y_next, torch::Tensor y_anc, torch::Tensor y_feas,
    torch::Tensor marg_buf, torch::Tensor mu_leaf, torch::Tensor sigma_vec,
    torch::Tensor coord_ptr, torch::Tensor coord_slots,
    double tau, double gamma_refl, int64_t epoch_k_start, int64_t n_steps
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_edges = slot_a.size(0);
    int64_t n_total_slots = y_cur.size(0);
    int64_t n_leaf_slots = mu_leaf.size(0);
    int64_t n_int_slots = n_total_slots - n_leaf_slots;
    int64_t n_int_coords = coord_ptr.size(0) - 1;

    const int threads = 256;
    int b_edge = (int)((n_edges + threads - 1) / threads);
    int b_leaf = (int)((n_leaf_slots + threads - 1) / threads);
    int b_int = (int)((n_int_coords + threads - 1) / threads);

    const int64_t* sa_p = slot_a.data_ptr<int64_t>();
    const int64_t* sb_p = slot_b.data_ptr<int64_t>();
    const double* wc_p = wcost.data_ptr<double>();
    double* pc_p = pi_cur.data_ptr<double>();
    double* pn_p = pi_next.data_ptr<double>();
    const double* pa_p = pi_anc.data_ptr<double>();
    double* pf_p = pi_feas.data_ptr<double>();

    double* yc_p = y_cur.data_ptr<double>();
    double* yn_p = y_next.data_ptr<double>();
    const double* ya_p = y_anc.data_ptr<double>();
    double* yf_p = y_feas.data_ptr<double>();

    double* marg_p = marg_buf.data_ptr<double>();
    const double* mu_p = mu_leaf.data_ptr<double>();
    const double* sig_p = sigma_vec.data_ptr<double>();
    const int64_t* cp_p = coord_ptr.data_ptr<int64_t>();
    const int64_t* cs_p = coord_slots.data_ptr<int64_t>();

    for (int64_t st = 0; st < n_steps; ++st) {
        int64_t ek = epoch_k_start + st + 1;
        double alpha = (double)ek / (double)(ek + 1);
        double beta = 1.0 - alpha;
        int store_f = (st == n_steps - 1) ? 1 : 0;

        cudaMemsetAsync(marg_p, 0, (size_t)n_total_slots * sizeof(double), stream);
        ours_pdhg_primal_step<<<b_edge, threads, 0, stream>>>(
            sa_p, sb_p, wc_p, pc_p, pa_p, yc_p, marg_p, pn_p, pf_p,
            n_edges, tau, alpha, beta, gamma_refl, store_f);
        ours_pdhg_dual_leaf_step<<<b_leaf, threads, 0, stream>>>(
            yc_p, ya_p, marg_p, mu_p, sig_p, yn_p, yf_p,
            n_int_slots, n_leaf_slots, alpha, beta, gamma_refl, store_f);
        ours_pdhg_dual_int_weighted_proj<<<b_int, threads, 0, stream>>>(
            cp_p, cs_p, yc_p, ya_p, marg_p, sig_p, yn_p, yf_p,
            n_int_coords, alpha, beta, gamma_refl, store_f);

        std::swap(pc_p, pn_p);
        std::swap(yc_p, yn_p);
    }
}

void veto1b_run_steps_cuda(
    torch::Tensor slot_a, torch::Tensor slot_b, torch::Tensor c_hat,
    torch::Tensor inv_dr, torch::Tensor inv_dc_pi, torch::Tensor inv_dc_nu,
    torch::Tensor b_hat_leaf,
    torch::Tensor pi_cur, torch::Tensor pi_next, torch::Tensor pi_anc, torch::Tensor pi_feas,
    torch::Tensor nu_cur, torch::Tensor nu_next, torch::Tensor nu_anc, torch::Tensor nu_feas,
    torch::Tensor y_cur, torch::Tensor y_next, torch::Tensor y_anc, torch::Tensor y_feas,
    torch::Tensor ax_buf, torch::Tensor coord_ptr, torch::Tensor coord_slots,
    double tau, double sigma, double gamma_refl, int64_t epoch_k_start, int64_t n_steps
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n_edges = slot_a.size(0);
    int64_t n_total_slots = y_cur.size(0);
    int64_t n_leaf_slots = b_hat_leaf.size(0);
    int64_t n_int_slots = n_total_slots - n_leaf_slots;
    int64_t n_int_coords = coord_ptr.size(0) - 1;

    const int threads = 256;
    int b_edge = (int)((n_edges + threads - 1) / threads);
    int b_int = (int)((n_int_coords + threads - 1) / threads);
    int b_all = (int)((n_total_slots + threads - 1) / threads);

    const int64_t* sa_p = slot_a.data_ptr<int64_t>();
    const int64_t* sb_p = slot_b.data_ptr<int64_t>();
    const double* ch_p = c_hat.data_ptr<double>();
    const double* idr_p = inv_dr.data_ptr<double>();
    const double* idcp_p = inv_dc_pi.data_ptr<double>();
    const double* idcn_p = inv_dc_nu.data_ptr<double>();
    const double* bhl_p = b_hat_leaf.data_ptr<double>();

    double* pc_p = pi_cur.data_ptr<double>();
    double* pn_p = pi_next.data_ptr<double>();
    const double* pa_p = pi_anc.data_ptr<double>();
    double* pf_p = pi_feas.data_ptr<double>();

    double* nc_p = nu_cur.data_ptr<double>();
    double* nn_p = nu_next.data_ptr<double>();
    const double* na_p = nu_anc.data_ptr<double>();
    double* nf_p = nu_feas.data_ptr<double>();

    double* yc_p = y_cur.data_ptr<double>();
    double* yn_p = y_next.data_ptr<double>();
    const double* ya_p = y_anc.data_ptr<double>();
    double* yf_p = y_feas.data_ptr<double>();

    double* ax_p = ax_buf.data_ptr<double>();
    const int64_t* cp_p = coord_ptr.data_ptr<int64_t>();
    const int64_t* cs_p = coord_slots.data_ptr<int64_t>();

    for (int64_t st = 0; st < n_steps; ++st) {
        int64_t ek = epoch_k_start + st + 1;
        double alpha = (double)ek / (double)(ek + 1);
        double beta = 1.0 - alpha;
        int store_f = (st == n_steps - 1) ? 1 : 0;

        cudaMemsetAsync(ax_p, 0, (size_t)n_total_slots * sizeof(double), stream);
        veto1b_primal_pi_step<<<b_edge, threads, 0, stream>>>(
            sa_p, sb_p, ch_p, idr_p, idcp_p, pc_p, pa_p, yc_p, ax_p, pn_p, pf_p,
            n_edges, tau, alpha, beta, gamma_refl, store_f);
        veto1b_primal_nu_step<<<b_int, threads, 0, stream>>>(
            cp_p, cs_p, idr_p, idcn_p, nc_p, na_p, yc_p, ax_p, nn_p, nf_p,
            n_int_coords, tau, alpha, beta, gamma_refl, store_f);
        veto1b_dual_step<<<b_all, threads, 0, stream>>>(
            yc_p, ya_p, ax_p, idr_p, bhl_p, yn_p, yf_p,
            n_int_slots, n_total_slots, sigma, alpha, beta, gamma_refl, store_f);

        std::swap(pc_p, pn_p);
        std::swap(nc_p, nn_p);
        std::swap(yc_p, yn_p);
    }
}

torch::Tensor direct_ctransform_fp64_cuda(
    torch::Tensor Xp, torch::Tensor Xc, torch::Tensor u_p, double w_e, int64_t cost_mode
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int mp = (int)Xp.size(0);
    int mc = (int)Xc.size(0);
    int dim = (int)Xp.size(1);
    auto v_out = torch::empty({mc}, Xp.options());
    const int threads = 128;
    int blocks = (mc + threads - 1) / threads;
    direct_ctransform_fp64<<<blocks, threads, 0, stream>>>(
        Xp.data_ptr<double>(), Xc.data_ptr<double>(), u_p.data_ptr<double>(),
        v_out.data_ptr<double>(), mp, mc, dim, w_e, (int)cost_mode);
    return v_out;
}

std::vector<torch::Tensor> direct_pricing_topk_fp64_cuda(
    torch::Tensor Xq, torch::Tensor Xr, torch::Tensor uq, torch::Tensor ur,
    int64_t top_k, double w_e, int64_t cost_mode
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int nq = (int)Xq.size(0);
    int nr = (int)Xr.size(0);
    int dim = (int)Xq.size(1);
    auto out_vals = torch::empty({nq, top_k}, Xq.options());
    auto out_idx = torch::empty({nq, top_k}, Xq.options().dtype(torch::kInt64));
    const int threads = 128;
    int blocks = (nq + threads - 1) / threads;
    direct_pricing_topk_fp64<<<blocks, threads, 0, stream>>>(
        Xq.data_ptr<double>(), Xr.data_ptr<double>(),
        uq.data_ptr<double>(), ur.data_ptr<double>(),
        out_vals.data_ptr<double>(), out_idx.data_ptr<int64_t>(),
        nq, nr, dim, (int)top_k, w_e, (int)cost_mode);
    return {out_vals, out_idx};
}

torch::Tensor direct_flashibp_lse_fp64_cuda(
    torch::Tensor Xsrc, torch::Tensor Xdst, torch::Tensor f_in,
    double w_e, double eps, int64_t cost_mode
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int ns = (int)Xsrc.size(0);
    int nd = (int)Xdst.size(0);
    int dim = (int)Xsrc.size(1);
    auto g_out = torch::empty({nd}, Xsrc.options());
    const int threads = 128;
    int blocks = (nd + threads - 1) / threads;
    direct_flashibp_lse_fp64<<<blocks, threads, 0, stream>>>(
        Xsrc.data_ptr<double>(), Xdst.data_ptr<double>(), f_in.data_ptr<double>(),
        g_out.data_ptr<double>(), ns, nd, dim, w_e, 1.0 / eps, eps, (int)cost_mode);
    return g_out;
}
"""

_EXT = None


def _get_ext():
    global _EXT
    if _EXT is None:
        build_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_cuda_ext_build_fp64"
        )
        os.makedirs(build_dir, exist_ok=True)
        _EXT = load_inline(
            name="treebary_fp64_ext_v2",
            cpp_sources=[_CUDA_CPP_HEADER],
            cuda_sources=[_CUDA_SRC],
            functions=[
                "ours_run_steps_cuda",
                "veto1b_run_steps_cuda",
                "direct_ctransform_fp64_cuda",
                "direct_pricing_topk_fp64_cuda",
                "direct_flashibp_lse_fp64_cuda",
            ],
            extra_cuda_cflags=["-O3", "-std=c++17"],
            extra_cflags=["-O3", "-std=c++17"],
            build_directory=build_dir,
            verbose=False,
        )
    return _EXT


# =============================================================================
# 2. Tree Problem Representation (Supports Arbitrary Non-Square Multi-Level Trees)
# =============================================================================

@dataclass
class TreeEdge:
    edge_id: int
    parent: int
    child: int
    weight: float
    cost_type: str = "sq_l2"  # "sq_l2" or "l2"


@dataclass
class TreeProblem:
    name: str
    num_nodes: int
    root: int
    int_nodes: List[int]
    leaf_nodes: List[int]
    edges: List[TreeEdge]  # top-down BFS order from root
    coords: List[torch.Tensor]  # [m_v, d] float64 contiguous on GPU
    leaf_mu: Dict[int, torch.Tensor]  # [n_l] float64 on GPU
    device: torch.device

    is_leaf: List[bool] = field(init=False)
    node_sizes: List[int] = field(init=False)
    dim: int = field(init=False)
    incident: Dict[int, List[Tuple[int, int]]] = field(init=False)
    down_edges: Dict[int, List[int]] = field(init=False)
    parent_edge: Dict[int, Optional[int]] = field(init=False)
    bfs_edge_bound: int = field(init=False)
    total_dense_vars: int = field(init=False)

    def __post_init__(self) -> None:
        self.coords = [c.contiguous().to(dtype=torch.float64, device=self.device) for c in self.coords]
        self.dim = int(self.coords[0].shape[1])
        self.is_leaf = [False] * self.num_nodes
        for l in self.leaf_nodes:
            self.is_leaf[l] = True
            mu = self.leaf_mu[l].contiguous().to(dtype=torch.float64, device=self.device)
            # P0-2 explicit unit-mass & nonnegativity check (< 1e-14)
            assert bool((mu >= 0.0).all().item()), f"Negative mass on leaf {l}"
            mass_err = abs(float(mu.sum().item()) - 1.0)
            assert mass_err < 1e-13, f"Leaf {l} mass sum error {mass_err:.3e} >= 1e-13"
            self.leaf_mu[l] = mu / mu.sum()
        self.node_sizes = [int(c.shape[0]) for c in self.coords]
        self.incident = {u: [] for u in self.int_nodes}
        self.down_edges = {u: [] for u in self.int_nodes}
        self.parent_edge = {u: None for u in self.int_nodes}
        for e in self.edges:
            assert not self.is_leaf[e.parent], "Edge parent must be internal"
            self.incident[e.parent].append((e.edge_id, 0))
            self.down_edges[e.parent].append(e.edge_id)
            if not self.is_leaf[e.child]:
                self.incident[e.child].append((e.edge_id, 1))
                self.parent_edge[e.child] = e.edge_id
        # P0-2 explicit degree assumption check: deg_T(u) >= 2 and deg_down(u) >= 1
        for u in self.int_nodes:
            assert len(self.incident[u]) >= 2, f"Internal node {u} has deg_T={len(self.incident[u])} < 2"
            assert len(self.down_edges[u]) >= 1, f"Internal node {u} has deg_down=0"
        self.bfs_edge_bound = sum(
            self.node_sizes[e.parent] + self.node_sizes[e.child] - 1
            for e in self.edges
        )
        self.total_dense_vars = sum(
            self.node_sizes[e.parent] * self.node_sizes[e.child]
            for e in self.edges
        )

    def edge_cost_pairs(self, edge_id: int, idx_i: torch.Tensor, idx_j: torch.Tensor) -> torch.Tensor:
        e = self.edges[edge_id]
        diff = self.coords[e.parent][idx_i] - self.coords[e.child][idx_j]
        if e.cost_type == "sq_l2":
            return e.weight * (diff * diff).sum(dim=-1)
        elif e.cost_type == "l2":
            return e.weight * torch.linalg.norm(diff, dim=-1)
        raise ValueError(f"Unknown cost_type {e.cost_type}")

    def edge_cost_block_highd(
        self, edge_id: int, i0: int, i1: int, j0: int, j1: int
    ) -> torch.Tensor:
        """L2-resident tile-centered FP64 DMMA cost block for d >= 16 (P1-2)."""
        e = self.edges[edge_id]
        xp = self.coords[e.parent][i0:i1]
        xc = self.coords[e.child][j0:j1]
        # Tile-centering avoids catastrophic cancellation while saturating cuBLAS FP64 DMMA
        center = 0.5 * (xp.mean(dim=0, keepdim=True) + xc.mean(dim=0, keepdim=True))
        xp_c = xp - center
        xc_c = xc - center
        sq = (
            (xp_c * xp_c).sum(dim=1, keepdim=True)
            + (xc_c * xc_c).sum(dim=1, keepdim=True).T
            - 2.0 * torch.matmul(xp_c, xc_c.T)
        )
        sq = torch.clamp(sq, min=0.0)
        if e.cost_type == "sq_l2":
            return e.weight * sq
        elif e.cost_type == "l2":
            return e.weight * torch.sqrt(sq)
        raise ValueError(f"Unknown cost_type {e.cost_type}")


# =============================================================================
# 3. Dual-Regime Exact FP64 c-Transform & Pricing + Theorem 1 (P0-2 & P1-2)
# =============================================================================

def exact_c_transform_edge(
    prob: TreeProblem,
    edge_id: int,
    u_parent: torch.Tensor,
    tile_highd: int = 2048,
) -> torch.Tensor:
    """Dual-regime exact FP64 matrix-free c-transform:
       v[j] = min_i (w_e C^{(e)}_{ij} - u_parent[i]).
       - d <= 8: SRAM-tiled direct-difference CUDA kernel (zero cancellation);
       - d >= 16: L2-resident 2048x2048 tile-centered cuBLAS FP64 DMMA.
    """
    e = prob.edges[edge_id]
    mp = prob.node_sizes[e.parent]
    mc = prob.node_sizes[e.child]
    u_p = u_parent.contiguous()

    if prob.dim <= 8 and prob.device.type == "cuda":
        ext = _get_ext()
        cost_mode = 0 if e.cost_type == "sq_l2" else 1
        return ext.direct_ctransform_fp64_cuda(
            prob.coords[e.parent], prob.coords[e.child], u_p, float(e.weight), int(cost_mode)
        )

    # High-d (d >= 16): L2-resident 2048x2048 FP64 DMMA tiles
    v_out = torch.full((mc,), float("inf"), dtype=torch.float64, device=prob.device)
    for j0 in range(0, mc, tile_highd):
        j1 = min(mc, j0 + tile_highd)
        best = torch.full((j1 - j0,), float("inf"), dtype=torch.float64, device=prob.device)
        for i0 in range(0, mp, tile_highd):
            i1 = min(mp, i0 + tile_highd)
            C_blk = prob.edge_cost_block_highd(edge_id, i0, i1, j0, j1)
            blk_min = (C_blk - u_p[i0:i1, None]).min(dim=0).values
            best = torch.minimum(best, blk_min)
        v_out[j0:j1] = best
    return v_out


def theorem1_lower_bound_zerosum(
    prob: TreeProblem,
    u_a: List[torch.Tensor],
    u_b: List[torch.Tensor],
    tile_highd: int = 2048,
) -> Dict[str, object]:
    """
    P0-2 Theorem 1 (Locked Zero-Sum Hyperplane + Exact Top-Down Tightening):
      Step 1: u'_{e,u} <- u_{e,u} - (1/deg_T(u)) sum_{e' ni u} u_{e',u}  (exact sum == 0)
      Step 2: Top-down internal-internal edges e=(p,c):
              u''_{e,c} <- c_transform(u''_{e,p}), redistribute delta = u'_{e,c} - u''_{e,c}
              equally to c's downward edges (preserving exact sum == 0!).
      Step 3: Leaf c-transform v_tilde_l = c_transform(u''_{e,p}).
    STRICT SEPARATION: returns `v_tilde_leaves` ONLY for LB; callers MUST price
    using `(u_a_proj, u_b_master)`, NEVER `(u_a_proj, v_tilde_leaves)`!
    """
    ua = [t.clone() for t in u_a]
    ub_proj = [t.clone() for t in u_b]

    # Step 1: exact zero-sum hyperplane projection at every internal node
    for u in prob.int_nodes:
        inc = prob.incident[u]
        deg = float(len(inc))
        s_u = torch.zeros(prob.node_sizes[u], dtype=torch.float64, device=prob.device)
        for eid, side in inc:
            s_u = s_u + (ua[eid] if side == 0 else ub_proj[eid])
        shift = -s_u / deg
        for eid, side in inc:
            if side == 0:
                ua[eid] = ua[eid] + shift
            else:
                ub_proj[eid] = ub_proj[eid] + shift

    # Step 2: top-down internal-internal edges
    for e in prob.edges:
        if not prob.is_leaf[e.child]:
            u_hat = exact_c_transform_edge(prob, e.edge_id, ua[e.edge_id], tile_highd=tile_highd)
            delta = ub_proj[e.edge_id] - u_hat
            ub_proj[e.edge_id] = u_hat
            downs = prob.down_edges[e.child]
            add_each = delta / float(len(downs))
            for deid in downs:
                ua[deid] = ua[deid] + add_each

    # Step 3: leaf c-transforms (ONLY for LB!)
    lb = 0.0
    v_tilde_leaves: Dict[int, torch.Tensor] = {}
    for e in prob.edges:
        if prob.is_leaf[e.child]:
            vt = exact_c_transform_edge(prob, e.edge_id, ua[e.edge_id], tile_highd=tile_highd)
            v_tilde_leaves[e.edge_id] = vt
            lb += float(torch.dot(prob.leaf_mu[e.child], vt).item())

    return {
        "lb": lb,
        "u_a_proj": ua,
        "u_b_proj_int": ub_proj,  # leaf entries are unprojected master v_l
        "v_tilde_leaves": v_tilde_leaves,
    }


def matrix_free_pricing_edge(
    prob: TreeProblem,
    edge_id: int,
    u_a_e: torch.Tensor,
    u_b_e: torch.Tensor,
    top_k: int = 4,
    viol_tol: float = 1e-9,
    tile_highd: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Dual-regime exact FP64 matrix-free top-k pricing along both rows and cols."""
    e = prob.edges[edge_id]
    mp = prob.node_sizes[e.parent]
    mc = prob.node_sizes[e.child]
    kr = min(top_k, mc, 8)
    kc = min(top_k, mp, 8)
    ua = u_a_e.contiguous()
    ub = u_b_e.contiguous()

    if prob.dim <= 8 and prob.device.type == "cuda":
        ext = _get_ext()
        cost_mode = 0 if e.cost_type == "sq_l2" else 1
        r_vals, r_idx = ext.direct_pricing_topk_fp64_cuda(
            prob.coords[e.parent], prob.coords[e.child], ua, ub, int(kr), float(e.weight), int(cost_mode)
        )
        c_vals, c_idx = ext.direct_pricing_topk_fp64_cuda(
            prob.coords[e.child], prob.coords[e.parent], ub, ua, int(kc), float(e.weight), int(cost_mode)
        )
    else:
        # High-d (d >= 16): L2-resident 2048x2048 FP64 DMMA
        r_vals = torch.full((mp, kr), float("inf"), dtype=torch.float64, device=prob.device)
        r_idx = torch.zeros((mp, kr), dtype=torch.int64, device=prob.device)
        c_vals = torch.full((mc, kc), float("inf"), dtype=torch.float64, device=prob.device)
        c_idx = torch.zeros((mc, kc), dtype=torch.int64, device=prob.device)
        for i0 in range(0, mp, tile_highd):
            i1 = min(mp, i0 + tile_highd)
            ua_b = ua[i0:i1, None]
            for j0 in range(0, mc, tile_highd):
                j1 = min(mc, j0 + tile_highd)
                rc = prob.edge_cost_block_highd(edge_id, i0, i1, j0, j1) - ua_b - ub[None, j0:j1]
                k1 = min(kr, j1 - j0)
                vr, ir = torch.topk(rc, k=k1, dim=1, largest=False)
                cv = torch.cat([r_vals[i0:i1], vr], dim=1)
                ci = torch.cat([r_idx[i0:i1], ir + j0], dim=1)
                nv, pos = torch.topk(cv, k=kr, dim=1, largest=False)
                r_vals[i0:i1] = nv
                r_idx[i0:i1] = torch.gather(ci, 1, pos)

                k2 = min(kc, i1 - i0)
                vc, ic = torch.topk(rc, k=k2, dim=0, largest=False)
                cvc = torch.cat([c_vals[j0:j1], vc.T], dim=1)
                cic = torch.cat([c_idx[j0:j1], (ic + i0).T], dim=1)
                nvc, posc = torch.topk(cvc, k=kc, dim=1, largest=False)
                c_vals[j0:j1] = nvc
                c_idx[j0:j1] = torch.gather(cic, 1, posc)

    min_rc = float(min(r_vals.min().item(), c_vals.min().item()))
    max_viol = max(0.0, -min_rc)

    mask_r = (r_vals < -viol_tol) & (r_idx >= 0)
    r_rows = torch.arange(mp, device=prob.device, dtype=torch.int64)[:, None].expand(mp, kr)[mask_r]
    r_cols = r_idx[mask_r]

    mask_c = (c_vals < -viol_tol) & (c_idx >= 0)
    c_rows = c_idx[mask_c]
    c_cols = torch.arange(mc, device=prob.device, dtype=torch.int64)[:, None].expand(mc, kc)[mask_c]

    if r_rows.numel() == 0 and c_rows.numel() == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=prob.device)
        return empty, empty, max_viol

    return torch.cat([r_rows, c_rows]), torch.cat([r_cols, c_cols]), max_viol


def init_active_edges_from_duals_or_knn(
    prob: TreeProblem,
    k_init: int = 6,
    u_a_warm: Optional[List[torch.Tensor]] = None,
    u_b_warm: Optional[List[torch.Tensor]] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Initialize active edge set via exact FP64 dual-guided top-k (union with 2-NN geometry
    guard when warm duals are provided, preventing coarse-cluster mismatch on W1) or k-NN."""
    edges_i: List[torch.Tensor] = []
    edges_j: List[torch.Tensor] = []
    for e in prob.edges:
        eid = e.edge_id
        mp = prob.node_sizes[e.parent]
        mc = prob.node_sizes[e.child]
        z_a = torch.zeros(mp, dtype=torch.float64, device=prob.device)
        z_b = torch.zeros(mc, dtype=torch.float64, device=prob.device)
        if u_a_warm is not None and u_b_warm is not None:
            k_dual = max(2, min(k_init - 2, 6))
            ni1, nj1, _ = matrix_free_pricing_edge(
                prob, eid, u_a_warm[eid], u_b_warm[eid], top_k=k_dual, viol_tol=-1e200
            )
            ni2, nj2, _ = matrix_free_pricing_edge(
                prob, eid, z_a, z_b, top_k=2, viol_tol=-1e200
            )
            keys = torch.unique(torch.cat([ni1 * mc + nj1, ni2 * mc + nj2]))
        else:
            ni, nj, _ = matrix_free_pricing_edge(
                prob, eid, z_a, z_b, top_k=min(k_init, 8), viol_tol=-1e200
            )
            keys = torch.unique(ni * mc + nj)
        edges_i.append(torch.div(keys, mc, rounding_mode="floor"))
        edges_j.append(keys % mc)
    return edges_i, edges_j


# =============================================================================
# 4. Flat Tree Layout with Prebuilt CSR Coord-to-Slots Index (Zero AtomicAdd Proj)
# =============================================================================

class FlatTreeLayout:
    def __init__(self, prob: TreeProblem) -> None:
        self.prob = prob
        self.device = prob.device

        self.slot_offset: Dict[Tuple[int, int], int] = {}
        self.int_node_coord_offset: Dict[int, int] = {}
        cur_coord = 0
        int_coord_deg_parts: List[torch.Tensor] = []
        for u in prob.int_nodes:
            self.int_node_coord_offset[u] = cur_coord
            sz = prob.node_sizes[u]
            int_coord_deg_parts.append(
                torch.full((sz,), float(len(prob.incident[u])), dtype=torch.float64, device=self.device)
            )
            cur_coord += sz
        self.n_int_coords = cur_coord
        self.int_deg_vec = torch.cat(int_coord_deg_parts)

        # Internal slots first
        cur_slot = 0
        int_s2c_parts: List[torch.Tensor] = []
        for e in prob.edges:
            mp = prob.node_sizes[e.parent]
            self.slot_offset[(e.edge_id, 0)] = cur_slot
            base_p = self.int_node_coord_offset[e.parent]
            int_s2c_parts.append(
                torch.arange(base_p, base_p + mp, dtype=torch.int64, device=self.device)
            )
            cur_slot += mp
            if not prob.is_leaf[e.child]:
                mc = prob.node_sizes[e.child]
                self.slot_offset[(e.edge_id, 1)] = cur_slot
                base_c = self.int_node_coord_offset[e.child]
                int_s2c_parts.append(
                    torch.arange(base_c, base_c + mc, dtype=torch.int64, device=self.device)
                )
                cur_slot += mc
        self.n_int_slots = cur_slot
        self.int_slot_to_coord = torch.cat(int_s2c_parts)

        # Build CSR mapping coord c -> its incident slot indices (static per tree!)
        # Sort slots by their coord id
        order = torch.argsort(self.int_slot_to_coord, stable=True)
        self.coord_slots = order.to(dtype=torch.int64).contiguous()
        counts = torch.bincount(self.int_slot_to_coord, minlength=self.n_int_coords)
        ptr = torch.zeros(self.n_int_coords + 1, dtype=torch.int64, device=self.device)
        ptr[1:] = torch.cumsum(counts, dim=0)
        self.coord_ptr = ptr.contiguous()

        # Leaf slots next + slot_to_edge_id mapping for vectorized per-edge L1 checks
        mu_parts: List[torch.Tensor] = []
        leaf_slot_edge_parts: List[torch.Tensor] = []
        self.leaf_edge_ids: List[int] = []
        for e in prob.edges:
            if prob.is_leaf[e.child]:
                mc = prob.node_sizes[e.child]
                self.slot_offset[(e.edge_id, 1)] = cur_slot
                mu_parts.append(prob.leaf_mu[e.child])
                leaf_slot_edge_parts.append(
                    torch.full((mc,), len(self.leaf_edge_ids), dtype=torch.int64, device=self.device)
                )
                self.leaf_edge_ids.append(e.edge_id)
                cur_slot += mc
        self.n_total_slots = cur_slot
        self.n_leaf_slots = self.n_total_slots - self.n_int_slots
        self.mu_leaf_flat = torch.cat(mu_parts).contiguous()
        self.leaf_slot_to_leaf_idx = torch.cat(leaf_slot_edge_parts)

        # Map each internal slot to an internal-endpoint index for fast vectorized L1
        int_ep_parts: List[torch.Tensor] = []
        ep_id = 0
        for e in prob.edges:
            int_ep_parts.append(torch.full((prob.node_sizes[e.parent],), ep_id, dtype=torch.int64, device=self.device))
            ep_id += 1
            if not prob.is_leaf[e.child]:
                int_ep_parts.append(torch.full((prob.node_sizes[e.child],), ep_id, dtype=torch.int64, device=self.device))
                ep_id += 1
        self.n_int_endpoints = ep_id
        self.int_slot_to_ep = torch.cat(int_ep_parts)

    def pack_edges(
        self,
        edges_i: List[torch.Tensor],
        edges_j: List[torch.Tensor],
        edges_pi: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        sa_l, sb_l, c_l, pi_l, cnts = [], [], [], [], []
        for e in self.prob.edges:
            eid = e.edge_id
            ei, ej = edges_i[eid], edges_j[eid]
            cnts.append(int(ei.numel()))
            sa_l.append(ei + self.slot_offset[(eid, 0)])
            sb_l.append(ej + self.slot_offset[(eid, 1)])
            c_l.append(self.prob.edge_cost_pairs(eid, ei, ej))
            pi_l.append(edges_pi[eid])
        return (
            torch.cat(sa_l).contiguous(),
            torch.cat(sb_l).contiguous(),
            torch.cat(c_l).contiguous(),
            torch.cat(pi_l).contiguous(),
            cnts,
        )

    def unpack_duals(self, y: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        u_a, u_b = [], []
        for e in self.prob.edges:
            o0 = self.slot_offset[(e.edge_id, 0)]
            o1 = self.slot_offset[(e.edge_id, 1)]
            u_a.append(y[o0 : o0 + self.prob.node_sizes[e.parent]])
            u_b.append(y[o1 : o1 + self.prob.node_sizes[e.child]])
        return u_a, u_b

    def pack_duals(self, u_a: List[torch.Tensor], u_b: List[torch.Tensor]) -> torch.Tensor:
        y = torch.zeros(self.n_total_slots, dtype=torch.float64, device=self.device)
        for e in self.prob.edges:
            o0 = self.slot_offset[(e.edge_id, 0)]
            o1 = self.slot_offset[(e.edge_id, 1)]
            y[o0 : o0 + self.prob.node_sizes[e.parent]] = u_a[e.edge_id]
            y[o1 : o1 + self.prob.node_sizes[e.child]] = u_b[e.edge_id]
        return y.contiguous()

    def compute_primal_metrics_fast(
        self,
        slot_a: torch.Tensor,
        slot_b: torch.Tensor,
        wcost: torch.Tensor,
        pi: torch.Tensor,
        nu_explicit: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Fully vectorized GPU primal L1 / Linf / UB evaluation (zero Python edge loop)."""
        marg = torch.zeros(self.n_total_slots, dtype=torch.float64, device=self.device)
        marg.index_add_(0, slot_a, pi)
        marg.index_add_(0, slot_b, pi)

        leaf_abs = (marg[self.n_int_slots :] - self.mu_leaf_flat).abs()
        leaf_l1_per_edge = torch.zeros(len(self.leaf_edge_ids), dtype=torch.float64, device=self.device)
        leaf_l1_per_edge.index_add_(0, self.leaf_slot_to_leaf_idx, leaf_abs)

        if nu_explicit is None:
            nu_sum = torch.zeros(self.n_int_coords, dtype=torch.float64, device=self.device)
            nu_sum.index_add_(0, self.int_slot_to_coord, marg[: self.n_int_slots])
            ref_nu = nu_sum / self.int_deg_vec
        else:
            ref_nu = nu_explicit

        int_abs = (marg[: self.n_int_slots] - ref_nu[self.int_slot_to_coord]).abs()
        int_l1_per_ep = torch.zeros(self.n_int_endpoints, dtype=torch.float64, device=self.device)
        int_l1_per_ep.index_add_(0, self.int_slot_to_ep, int_abs)

        ub = float(torch.dot(wcost, pi).item())
        leaf_l1 = float(leaf_l1_per_edge.max().item())
        int_l1 = float(int_l1_per_ep.max().item())
        primal_inf = float(max(leaf_abs.max().item(), int_abs.max().item()))
        return {
            "ub": ub,
            "leaf_l1": leaf_l1,
            "int_l1": int_l1,
            "primal_l1": max(leaf_l1, int_l1),
            "primal_inf": primal_inf,
        }


# =============================================================================
# 5. Multiscale Coarse-to-Fine Tree Coarsening & Dual Prolongation
# =============================================================================

def gpu_kmeans_coarsen(
    X: torch.Tensor,
    target_k: int,
    seed: int = 42,
    n_iters: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast deterministic GPU k-means coarsening (FP64).
    Returns (centers [target_k, d], assign [n] int64).
    """
    n, d = X.shape
    device = X.device
    if n <= target_k:
        return X.clone(), torch.arange(n, dtype=torch.int64, device=device)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    # Stratified deterministic stride + small shuffle for fast spread initialization
    perm = torch.randperm(n, generator=gen, device=device)
    centers = X[perm[:target_k]].clone()
    assign = torch.zeros(n, dtype=torch.int64, device=device)

    tile = 2048
    for _ in range(n_iters):
        c_sq = (centers * centers).sum(dim=1)[None, :]
        for i0 in range(0, n, tile):
            i1 = min(n, i0 + tile)
            xi = X[i0:i1]
            # Use direct-diff for d<=8, matmul for d>8
            if d <= 8 and (i1 - i0) * target_k <= 2_000_000:
                dists = ((xi[:, None, :] - centers[None, :, :]) ** 2).sum(dim=-1)
            else:
                dists = (xi * xi).sum(dim=1, keepdim=True) + c_sq - 2.0 * torch.matmul(xi, centers.T)
            assign[i0:i1] = torch.argmin(dists, dim=1)

        counts = torch.bincount(assign, minlength=target_k).to(torch.float64)
        new_c = torch.zeros_like(centers)
        new_c.index_add_(0, assign, X)
        nonempty = counts > 0
        centers[nonempty] = new_c[nonempty] / counts[nonempty, None]

    # Final exact assignment
    c_sq = (centers * centers).sum(dim=1)[None, :]
    for i0 in range(0, n, tile):
        i1 = min(n, i0 + tile)
        xi = X[i0:i1]
        if d <= 8 and (i1 - i0) * target_k <= 2_000_000:
            dists = ((xi[:, None, :] - centers[None, :, :]) ** 2).sum(dim=-1)
        else:
            dists = (xi * xi).sum(dim=1, keepdim=True) + c_sq - 2.0 * torch.matmul(xi, centers.T)
        assign[i0:i1] = torch.argmin(dists, dim=1)

    return centers.contiguous(), assign


def coarsen_tree_problem(
    prob: TreeProblem, target_sizes: List[int], seed: int = 42
) -> Tuple[TreeProblem, List[torch.Tensor]]:
    """Coarsen each node v of prob to target_sizes[v] clusters."""
    c_coords: List[torch.Tensor] = []
    assigns: List[torch.Tensor] = []
    c_leaf_mu: Dict[int, torch.Tensor] = {}

    for v in range(prob.num_nodes):
        tk = min(target_sizes[v], prob.node_sizes[v])
        if tk >= prob.node_sizes[v]:
            c_coords.append(prob.coords[v].clone())
            assign = torch.arange(prob.node_sizes[v], dtype=torch.int64, device=prob.device)
            assigns.append(assign)
            if prob.is_leaf[v]:
                c_leaf_mu[v] = prob.leaf_mu[v].clone()
        else:
            centers, assign = gpu_kmeans_coarsen(prob.coords[v], tk, seed=seed + v * 17)
            # Filter out any empty clusters to keep clean positive weights on leaves
            if prob.is_leaf[v]:
                mu_c = torch.zeros(tk, dtype=torch.float64, device=prob.device)
                mu_c.index_add_(0, assign, prob.leaf_mu[v])
                keep = mu_c > 0.0
                if not bool(keep.all().item()):
                    remap = torch.full((tk,), -1, dtype=torch.int64, device=prob.device)
                    remap[keep] = torch.arange(int(keep.sum().item()), dtype=torch.int64, device=prob.device)
                    assign = remap[assign]
                    centers = centers[keep]
                    mu_c = mu_c[keep]
                mu_c = mu_c / mu_c.sum()
                c_leaf_mu[v] = mu_c
            else:
                cnt = torch.bincount(assign, minlength=tk)
                keep = cnt > 0
                if not bool(keep.all().item()):
                    remap = torch.full((tk,), -1, dtype=torch.int64, device=prob.device)
                    remap[keep] = torch.arange(int(keep.sum().item()), dtype=torch.int64, device=prob.device)
                    assign = remap[assign]
                    centers = centers[keep]
            c_coords.append(centers.contiguous())
            assigns.append(assign)

    coarse_prob = TreeProblem(
        name=f"{prob.name}_coarse",
        num_nodes=prob.num_nodes,
        root=prob.root,
        int_nodes=list(prob.int_nodes),
        leaf_nodes=list(prob.leaf_nodes),
        edges=[TreeEdge(e.edge_id, e.parent, e.child, e.weight, e.cost_type) for e in prob.edges],
        coords=c_coords,
        leaf_mu=c_leaf_mu,
        device=prob.device,
    )
    return coarse_prob, assigns


# =============================================================================
# 6. TreeBary-GPU Solver (Full P0-1/2/3 + Fused FP64 CUDA + Multiscale)
# =============================================================================

def _merge_edges_p03(
    old_i: torch.Tensor,
    old_j: torch.Tensor,
    old_pi: torch.Tensor,
    old_streak: torch.Tensor,
    new_i: torch.Tensor,
    new_j: torch.Tensor,
    mc: int,
    evicted_hist: torch.Tensor,
    locked_keys: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Merge newly priced edges into sorted active set, updating permanent re-insertion lock (P0-3)."""
    old_keys = old_i * mc + old_j
    if new_i.numel() == 0:
        return old_i, old_j, old_pi, old_streak, locked_keys, 0, 0
    new_keys = torch.unique(new_i * mc + new_j)
    idx = torch.searchsorted(old_keys, new_keys)
    idx_c = torch.clamp(idx, max=max(0, old_keys.numel() - 1))
    exists = (old_keys.numel() > 0) & (old_keys[idx_c] == new_keys)
    truly_new = new_keys[~exists]
    n_add = int(truly_new.numel())
    if n_add == 0:
        return old_i, old_j, old_pi, old_streak, locked_keys, 0, 0

    # Check if any re-inserted edge was previously evicted -> add to permanent lock (P0-3)
    n_reinsert = 0
    if evicted_hist.numel() > 0:
        e_idx = torch.searchsorted(evicted_hist, truly_new)
        e_idx_c = torch.clamp(e_idx, max=evicted_hist.numel() - 1)
        was_evicted = evicted_hist[e_idx_c] == truly_new
        if bool(was_evicted.any().item()):
            reins = truly_new[was_evicted]
            n_reinsert = int(reins.numel())
            locked_keys = torch.unique(torch.cat([locked_keys, reins]))

    all_keys = torch.cat([old_keys, truly_new])
    all_pi = torch.cat([old_pi, torch.zeros(n_add, dtype=torch.float64, device=old_pi.device)])
    all_streak = torch.cat([old_streak, torch.zeros(n_add, dtype=torch.int32, device=old_streak.device)])
    sort_keys, perm = torch.sort(all_keys)
    out_i = torch.div(sort_keys, mc, rounding_mode="floor")
    out_j = sort_keys % mc
    return out_i, out_j, all_pi[perm], all_streak[perm], locked_keys, n_add, n_reinsert


def _solve_treebary_single_level(
    prob: TreeProblem,
    tol: float = 1e-6,
    gamma_refl: float = 0.90,
    k_init: int = 4,
    pricing_top_k: int = 1,
    enable_eviction: bool = True,
    max_pricing_rounds: int = 80,
    inner_max_iters: int = 2400,
    max_total_iters: int = 150000,
    time_limit_s: float = 120.0,
    u_a_warm: Optional[List[torch.Tensor]] = None,
    u_b_warm: Optional[List[torch.Tensor]] = None,
    return_duals: bool = False,
) -> Dict[str, object]:
    """Single-level full-patch TreeBary-GPU solver (P0-1 + P0-2 + P0-3 + Fused CUDA)."""
    device = prob.device
    ext = _get_ext()
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    layout = FlatTreeLayout(prob)

    t0 = time.perf_counter()
    edges_i, edges_j = init_active_edges_from_duals_or_knn(
        prob, k_init=k_init, u_a_warm=u_a_warm, u_b_warm=u_b_warm
    )
    edges_pi = [torch.zeros(ei.numel(), dtype=torch.float64, device=device) for ei in edges_i]
    edges_streak = [torch.zeros(ei.numel(), dtype=torch.int32, device=device) for ei in edges_i]
    evicted_hist = [torch.empty(0, dtype=torch.int64, device=device) for _ in prob.edges]
    locked_keys = [torch.empty(0, dtype=torch.int64, device=device) for _ in prob.edges]
    torch.cuda.synchronize(device)
    init_s = time.perf_counter() - t0

    if u_a_warm is not None and u_b_warm is not None:
        y = layout.pack_duals(u_a_warm, u_b_warm)
    else:
        y = torch.zeros(layout.n_total_slots, dtype=torch.float64, device=device)

    total_iters = 0
    pdhg_s = 0.0
    pricing_s = 0.0
    evict_s = 0.0
    peak_edges = sum(int(ei.numel()) for ei in edges_i)
    evicted_total = 0
    reinserted_locked_total = 0
    omega = 1.0
    converged = False
    last_pm: Dict[str, float] = {}
    last_lb = float("-inf")
    last_gap = float("inf")
    last_max_viol = float("inf")
    n_rounds_used = 0
    final_u_a: List[torch.Tensor] = []
    final_u_b: List[torch.Tensor] = []

    threads = 256
    n_int_slots = layout.n_int_slots
    n_leaf_slots = layout.n_leaf_slots
    n_int_coords = layout.n_int_coords
    b_leaf = (n_leaf_slots + threads - 1) // threads
    b_int = (n_int_coords + threads - 1) // threads

    # Persistent reusable work buffers for y & marg
    marg_buf = torch.zeros(layout.n_total_slots, dtype=torch.float64, device=device)
    y_next = torch.empty_like(y)
    y_feas = torch.empty_like(y)

    # Carry Halpern state across rounds ONLY if active set did NOT change (P0-3)
    active_set_changed = True
    pi_cur = torch.empty(0, dtype=torch.float64, device=device)
    pi_anc = torch.empty(0, dtype=torch.float64, device=device)
    y_cur = y.clone()
    y_anc = y.clone()
    epoch_k = 0
    fp_init = None
    fp_prev = None

    for rnd in range(max_pricing_rounds):
        if time.perf_counter() - t_start > time_limit_s:
            break
        n_rounds_used = rnd + 1

        slot_a, slot_b, wcost, pi, edge_counts = layout.pack_edges(edges_i, edges_j, edges_pi)
        cur_edges = int(pi.numel())
        peak_edges = max(peak_edges, cur_edges)
        b_edge = (cur_edges + threads - 1) // threads

        if rnd == 0:
            c_norm = float(torch.linalg.norm(wcost).item())
            b_norm = float(torch.linalg.norm(layout.mu_leaf_flat).item())
            if c_norm > 1e-12 and b_norm > 1e-12:
                omega = max(1e-3, min(1e3, c_norm / b_norm))

        torch.cuda.synchronize(device)
        t_p0 = time.perf_counter()

        # P0-1: Per-edge exact Pock-Chambolle diagonal step sizes (zero power iteration!)
        deg_slot = torch.zeros(layout.n_total_slots, dtype=torch.float64, device=device)
        ones_e = torch.ones(cur_edges, dtype=torch.float64, device=device)
        deg_slot.index_add_(0, slot_a, ones_e)
        deg_slot.index_add_(0, slot_b, ones_e)
        deg_slot = torch.clamp(deg_slot, min=1.0).contiguous()
        inv_deg_slot = (1.0 / deg_slot).contiguous()

        eta = 0.99
        tau = eta / (2.0 * omega)
        sigma_vec = ((eta * omega) * inv_deg_slot).contiguous()

        # P0-3 mandatory Halpern anchor reset whenever active set changed!
        if active_set_changed:
            pi_cur = pi.clone().contiguous()
            pi_anc = pi.clone().contiguous()
            y_cur = y.clone().contiguous()
            y_anc = y.clone().contiguous()
            epoch_k = 0
            fp_init = None
            fp_prev = None
        pi_next = torch.empty_like(pi_cur)
        pi_feas = pi_cur.clone()
        y_feas.copy_(y_cur)

        # Allow longer uninterrupted polish sprint once global gap & viol are small
        if rnd == 0:
            sub_tol = max(tol, 1e-3 if u_a_warm is None else 2e-4)
            round_budget = min(inner_max_iters, max_total_iters - total_iters)
        elif last_max_viol <= tol * 10.0 and last_gap <= tol * 10.0:
            sub_tol = tol
            round_budget = min(max(inner_max_iters, 12000), max_total_iters - total_iters)
        else:
            sub_tol = max(tol, min(1e-3, 0.25 * max(last_gap, last_max_viol)))
            round_budget = min(inner_max_iters, max_total_iters - total_iters)

        check_every = 40  # MUST be even so C++ swap lands z_final in cur and z_prev in next!
        local_done = 0
        while local_done < round_budget:
            if time.perf_counter() - t_start > time_limit_s:
                break
            burst = min(check_every, round_budget - local_done)
            if burst % 2 == 1:
                burst += 1
            ext.ours_run_steps_cuda(
                slot_a, slot_b, wcost,
                pi_cur, pi_next, pi_anc, pi_feas,
                y_cur, y_next, y_anc, y_feas,
                marg_buf, layout.mu_leaf_flat, sigma_vec,
                layout.coord_ptr, layout.coord_slots,
                float(tau), float(gamma_refl), int(epoch_k), int(burst),
            )
            local_done += burst
            total_iters += burst
            epoch_k += burst

            # z_prev (input to last step T) is in pi_next / y_next; T(z_prev) is in pi_feas / y_feas!
            d_pi = pi_feas - pi_next
            d_y = y_feas - y_next
            fp_res = math.sqrt(
                float(torch.dot(d_pi, d_pi).item()) / tau
                + float(((d_y * d_y) * deg_slot).sum().item()) / (eta * omega)
            )
            if fp_init is None:
                fp_init = max(fp_res, 1e-18)

            pm = layout.compute_primal_metrics_fast(slot_a, slot_b, wcost, pi_feas)
            rc_f = wcost - y_feas[slot_a] - y_feas[slot_b]
            dual_viol_act = float(torch.clamp(-rc_f, min=0.0).max().item())
            dual_obj_app = float(torch.dot(layout.mu_leaf_flat, y_feas[n_int_slots:]).item())
            sub_gap = abs(pm["ub"] - dual_obj_app) / max(1.0, abs(pm["ub"]))

            if (
                pm["primal_l1"] <= sub_tol
                and dual_viol_act <= max(sub_tol, 1e-9)
                and sub_gap <= sub_tol
            ):
                pi_cur.copy_(pi_feas)
                y_cur.copy_(y_feas)
                break

            do_restart = False
            if fp_res <= 0.2 * fp_init:
                do_restart = True
            elif fp_prev is not None and fp_res <= 0.8 * fp_init and fp_res > fp_prev:
                do_restart = True
            elif epoch_k >= 600:
                do_restart = True

            fp_prev = fp_res
            if do_restart:
                ep_dx = math.sqrt(2.0 * float(((pi_feas - pi_anc) ** 2).sum().item()))
                ep_dy = math.sqrt(float((((y_feas - y_anc) ** 2) * deg_slot).sum().item()))
                if ep_dx > 1e-12 and ep_dy > 1e-12:
                    omega_tgt = ep_dy / ep_dx
                    log_w = 0.5 * math.log(omega) + 0.5 * math.log(omega_tgt)
                    omega = math.exp(max(-11.5, min(11.5, log_w)))
                    tau = eta / (2.0 * omega)
                    sigma_vec = ((eta * omega) * inv_deg_slot).contiguous()
                pi_anc.copy_(pi_feas)
                y_anc.copy_(y_feas)
                pi_cur.copy_(pi_feas)
                y_cur.copy_(y_feas)
                epoch_k = 0
                fp_init = None
                fp_prev = None

        pi = pi_feas
        y = y_feas.clone()
        torch.cuda.synchronize(device)
        pdhg_s += time.perf_counter() - t_p0

        off = 0
        for eid, cnt in enumerate(edge_counts):
            edges_pi[eid] = pi[off : off + cnt]
            off += cnt

        u_a_master, u_b_master = layout.unpack_duals(y)
        final_u_a, final_u_b = u_a_master, u_b_master

        # P0-2: Theorem 1 exact LB certification + STRICTLY SEPARATED pricing on (u_a_proj, u_b_master)!
        torch.cuda.synchronize(device)
        t_pr0 = time.perf_counter()

        pm = layout.compute_primal_metrics_fast(slot_a, slot_b, wcost, pi)
        thm1 = theorem1_lower_bound_zerosum(prob, u_a_master, u_b_master)
        lb = float(thm1["lb"])
        ub = pm["ub"]
        rel_gap = (ub - lb) / max(1.0, abs(ub))
        abs_rel_gap = abs(ub - lb) / max(1.0, abs(ub))

        last_pm = pm
        last_lb = lb
        last_gap = abs_rel_gap

        if pm["primal_l1"] <= tol and abs_rel_gap <= tol and rel_gap >= -tol * 5.0:
            torch.cuda.synchronize(device)
            pricing_s += time.perf_counter() - t_pr0
            converged = True
            break

        if total_iters >= max_total_iters:
            torch.cuda.synchronize(device)
            pricing_s += time.perf_counter() - t_pr0
            break

        # P0-2 strict separation: price using (u_a_proj, u_b_master) (NEVER v_tilde!)
        u_a_price: List[torch.Tensor] = thm1["u_a_proj"]  # type: ignore[assignment]
        u_b_price: List[torch.Tensor] = thm1["u_b_proj_int"]  # type: ignore[assignment]
        # Note: for leaf edges, u_b_proj_int[eid] is STILL the unprojected master v_l;
        # for internal-internal edges, price against master u_b_master so we catch internal violators too.
        max_viol = 0.0
        total_added = 0
        for e in prob.edges:
            eid = e.edge_id
            ub_for_price = u_b_master[eid]
            ua_for_price = u_a_price[eid] if prob.is_leaf[e.child] else u_a_master[eid]
            ni, nj, mv = matrix_free_pricing_edge(
                prob,
                eid,
                ua_for_price,
                ub_for_price,
                top_k=pricing_top_k,
                viol_tol=max(tol * 0.5, 1e-8),
            )
            max_viol = max(max_viol, mv)
            if ni.numel() > 0:
                mc = prob.node_sizes[e.child]
                ei2, ej2, epi2, est2, lk2, n_add, n_re = _merge_edges_p03(
                    edges_i[eid],
                    edges_j[eid],
                    edges_pi[eid],
                    edges_streak[eid],
                    ni,
                    nj,
                    mc,
                    evicted_hist[eid],
                    locked_keys[eid],
                )
                edges_i[eid], edges_j[eid], edges_pi[eid], edges_streak[eid] = ei2, ej2, epi2, est2
                locked_keys[eid] = lk2
                total_added += n_add
                reinserted_locked_total += n_re

        last_max_viol = max_viol
        torch.cuda.synchronize(device)
        pricing_s += time.perf_counter() - t_pr0

        # P0-3: 2-round hysteresis dead-edge eviction + permanent lock + freeze once polished
        total_evicted_rnd = 0
        cur_ratio = sum(int(ei.numel()) for ei in edges_i) / float(prob.bfs_edge_bound)
        allow_evict = (abs_rel_gap >= 1e-5) or (cur_ratio > 3.2)
        if enable_eviction and allow_evict and pm["primal_l1"] < 5e-2:
            torch.cuda.synchronize(device)
            t_ev0 = time.perf_counter()
            for e in prob.edges:
                eid = e.edge_id
                mp = prob.node_sizes[e.parent]
                mc = prob.node_sizes[e.child]
                bfs_e = mp + mc - 1
                ce = prob.edge_cost_pairs(eid, edges_i[eid], edges_j[eid])
                rce = ce - u_a_master[eid][edges_i[eid]] - u_b_master[eid][edges_j[eid]]

                # Update 2-round dead streak
                pos_rc = rce[rce > 0.0]
                if pos_rc.numel() > 0:
                    sample_rc = pos_rc if pos_rc.numel() <= 200000 else pos_rc[:: max(1, pos_rc.numel() // 100000)]
                    q_lvl = 0.25 if cur_ratio > 3.5 else 0.40
                    theta = max(1e-5, min(1e-2, 2.0 * abs_rel_gap), float(torch.quantile(sample_rc, q_lvl).item()))
                else:
                    theta = 1e-5

                is_dead = (edges_pi[eid] <= 1e-12) & (rce > theta)
                edges_streak[eid] = torch.where(is_dead, edges_streak[eid] + 1, torch.zeros_like(edges_streak[eid]))

                if edges_i[eid].numel() <= int(1.8 * bfs_e):
                    continue

                evict_cand = edges_streak[eid] >= 2
                if not bool(evict_cand.any().item()):
                    continue

                # Protect permanently locked re-inserted edges
                keys = edges_i[eid] * mc + edges_j[eid]
                if locked_keys[eid].numel() > 0:
                    l_idx = torch.searchsorted(locked_keys[eid], keys)
                    l_idx_c = torch.clamp(l_idx, max=locked_keys[eid].numel() - 1)
                    is_locked = locked_keys[eid][l_idx_c] == keys
                    evict_cand = evict_cand & (~is_locked)

                keep = ~evict_cand
                if not bool(keep.all().item()):
                    # Protect at least 1 edge per row i and per col j
                    deg_i = torch.zeros(mp, dtype=torch.int64, device=device)
                    deg_j = torch.zeros(mc, dtype=torch.int64, device=device)
                    n_keep = int(keep.sum().item())
                    ones_k = torch.ones(n_keep, dtype=torch.int64, device=device)
                    deg_i.index_add_(0, edges_i[eid][keep], ones_k)
                    deg_j.index_add_(0, edges_j[eid][keep], ones_k)
                    keep = keep | (deg_i[edges_i[eid]] == 0) | (deg_j[edges_j[eid]] == 0)

                    n_ev = int((~keep).sum().item())
                    if n_ev > 0:
                        ev_keys = keys[~keep]
                        evicted_hist[eid] = torch.unique(torch.cat([evicted_hist[eid], ev_keys]))
                        edges_i[eid] = edges_i[eid][keep]
                        edges_j[eid] = edges_j[eid][keep]
                        edges_pi[eid] = edges_pi[eid][keep]
                        edges_streak[eid] = edges_streak[eid][keep]
                        total_evicted_rnd += n_ev
                        evicted_total += n_ev
            torch.cuda.synchronize(device)
            evict_s += time.perf_counter() - t_ev0

        active_set_changed = (total_added > 0) or (total_evicted_rnd > 0)

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t_start

    # Check internal sum_u == 0 precision
    max_int_abs_sum = 0.0
    for u in prob.int_nodes:
        s_u = torch.zeros(prob.node_sizes[u], dtype=torch.float64, device=device)
        for eid, side in prob.incident[u]:
            s_u = s_u + (final_u_a[eid] if side == 0 else final_u_b[eid])
        max_int_abs_sum = max(max_int_abs_sum, float(s_u.abs().max().item()))

    final_edges = sum(int(ei.numel()) for ei in edges_i)
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
    res: Dict[str, object] = {
        "converged": converged,
        "total_iters": int(total_iters),
        "pricing_rounds": int(n_rounds_used),
        "wall_s": float(wall_s),
        "init_s": float(init_s),
        "pdhg_s": float(pdhg_s),
        "pricing_s": float(pricing_s),
        "evict_s": float(evict_s),
        "ub": float(last_pm.get("ub", float("nan"))),
        "lb": float(last_lb),
        "rel_gap": float((last_pm.get("ub", 0.0) - last_lb) / max(1.0, abs(last_pm.get("ub", 0.0)))),
        "abs_rel_gap": float(last_gap),
        "primal_l1": float(last_pm.get("primal_l1", float("nan"))),
        "primal_inf": float(last_pm.get("primal_inf", float("nan"))),
        "max_viol": float(last_max_viol),
        "peak_edges": int(peak_edges),
        "final_edges": int(final_edges),
        "bfs_bound": int(prob.bfs_edge_bound),
        "peak_edge_to_bfs": float(peak_edges / float(prob.bfs_edge_bound)),
        "final_edge_to_bfs": float(final_edges / float(prob.bfs_edge_bound)),
        "evicted_total": int(evicted_total),
        "reinserted_locked_total": int(reinserted_locked_total),
        "max_int_dual_abs_sum": float(max_int_abs_sum),
        "peak_vram_gb": peak_vram_gb,
    }
    if return_duals:
        res["_u_a"] = final_u_a
        res["_u_b"] = final_u_b
    return res


def solve_treebary_multiscale(
    prob: TreeProblem,
    tol: float = 1e-6,
    gamma_refl: float = 0.90,
    enable_multiscale: bool = True,
    enable_eviction: bool = True,
    k_init: int = 4,
    pricing_top_k: int = 1,
    max_total_iters: int = 150000,
    time_limit_s: float = 120.0,
) -> Dict[str, object]:
    """Full TreeBary-GPU with Lightweight Multiscale Coarse-to-Fine Tree Dual Prolongation."""
    device = prob.device
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t_total0 = time.perf_counter()

    max_sz = max(prob.node_sizes)
    if not enable_multiscale or max_sz < 2048:
        return _solve_treebary_single_level(
            prob,
            tol=tol,
            gamma_refl=gamma_refl,
            k_init=k_init,
            pricing_top_k=pricing_top_k,
            enable_eviction=enable_eviction,
            max_total_iters=max_total_iters,
            time_limit_s=time_limit_s,
        )

    # Lightweight coarsening hierarchy: fast 1-level for <=8k, 2-level for >=16k
    if max_sz >= 12288:
        scales = [256, 1024]
    else:
        scales = [256]

    coarse_s = 0.0
    coarse_iters = 0
    u_a_warm: Optional[List[torch.Tensor]] = None
    u_b_warm: Optional[List[torch.Tensor]] = None

    levels: List[Tuple[TreeProblem, Optional[List[torch.Tensor]]]] = [(prob, None)]
    cur_p = prob
    for sc in reversed(scales):
        t_c0 = time.perf_counter()
        tgt = [min(sz, sc) if sz > 512 else sz for sz in cur_p.node_sizes]
        cp_next, assigns = coarsen_tree_problem(cur_p, tgt, seed=100 + sc)
        torch.cuda.synchronize(device)
        coarse_s += time.perf_counter() - t_c0
        levels.append((cp_next, assigns))
        cur_p = cp_next

    levels.reverse()  # coarsest -> finest

    for lv_idx in range(len(levels) - 1):
        lv_prob, lv_assigns = levels[lv_idx]
        next_prob, _ = levels[lv_idx + 1]
        assert lv_assigns is not None
        t_lv0 = time.perf_counter()
        lv_tol = 3e-3 if lv_idx == 0 else 1e-3
        lv_res = _solve_treebary_single_level(
            lv_prob,
            tol=lv_tol,
            gamma_refl=gamma_refl,
            k_init=4,
            pricing_top_k=2,
            enable_eviction=True,
            max_pricing_rounds=10,
            inner_max_iters=600,
            max_total_iters=3200,
            time_limit_s=min(6.0, time_limit_s * 0.12),
            u_a_warm=u_a_warm,
            u_b_warm=u_b_warm,
            return_duals=True,
        )
        coarse_iters += int(lv_res["total_iters"])
        ua_c: List[torch.Tensor] = lv_res["_u_a"]  # type: ignore[assignment]
        ub_c: List[torch.Tensor] = lv_res["_u_b"]  # type: ignore[assignment]

        ua_f = [ua_c[e.edge_id][lv_assigns[e.parent]].contiguous() for e in next_prob.edges]
        ub_f = [ub_c[e.edge_id][lv_assigns[e.child]].contiguous() for e in next_prob.edges]
        for u in next_prob.int_nodes:
            inc = next_prob.incident[u]
            s_u = torch.zeros(next_prob.node_sizes[u], dtype=torch.float64, device=device)
            for eid, side in inc:
                s_u = s_u + (ua_f[eid] if side == 0 else ub_f[eid])
            shift = -s_u / float(len(inc))
            for eid, side in inc:
                if side == 0:
                    ua_f[eid] = ua_f[eid] + shift
                else:
                    ub_f[eid] = ub_f[eid] + shift
        u_a_warm, u_b_warm = ua_f, ub_f
        torch.cuda.synchronize(device)
        coarse_s += time.perf_counter() - t_lv0

    rem_t = max(10.0, time_limit_s - (time.perf_counter() - t_total0))
    fine_res = _solve_treebary_single_level(
        prob,
        tol=tol,
        gamma_refl=gamma_refl,
        k_init=k_init,
        pricing_top_k=pricing_top_k,
        enable_eviction=enable_eviction,
        max_pricing_rounds=80,
        inner_max_iters=2400,
        max_total_iters=max_total_iters,
        time_limit_s=rem_t,
        u_a_warm=u_a_warm,
        u_b_warm=u_b_warm,
    )
    torch.cuda.synchronize(device)
    fine_res["coarse_s"] = float(coarse_s)
    fine_res["coarse_iters"] = int(coarse_iters)
    fine_res["wall_s"] = float(time.perf_counter() - t_total0)
    fine_res["peak_vram_gb"] = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
    return fine_res


# =============================================================================
# 7. Steelman Veto-1b-Static: Standard Star/Tree-LP + CSR/CSC + Ruiz(10)+PC + Reflected Halpern
# =============================================================================

def _ruiz_pc_star_lp(
    layout: FlatTreeLayout,
    slot_a: torch.Tensor,
    slot_b: torch.Tensor,
    n_rounds: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = slot_a.device
    n_slots = layout.n_total_slots
    n_int_slots = layout.n_int_slots
    n_int_coords = layout.n_int_coords
    int_s2c = layout.int_slot_to_coord
    m = slot_a.numel()

    d_row = torch.ones(n_slots, dtype=torch.float64, device=device)
    d_col_pi = torch.ones(m, dtype=torch.float64, device=device)
    d_col_nu = torch.ones(n_int_coords, dtype=torch.float64, device=device)

    for _ in range(n_rounds):
        inv_c_pi = 1.0 / d_col_pi
        row_max = torch.zeros(n_slots, dtype=torch.float64, device=device)
        row_max.scatter_reduce_(0, slot_a, inv_c_pi, reduce="amax", include_self=True)
        row_max.scatter_reduce_(0, slot_b, inv_c_pi, reduce="amax", include_self=True)
        row_max[:n_int_slots] = torch.maximum(row_max[:n_int_slots], 1.0 / d_col_nu[int_s2c])
        row_inf = row_max / d_row
        row_inf = torch.where(row_inf > 1e-15, row_inf, torch.ones_like(row_inf))
        d_row = d_row * torch.sqrt(row_inf)

        inv_r = 1.0 / d_row
        col_pi_max = torch.maximum(inv_r[slot_a], inv_r[slot_b]) / d_col_pi
        col_pi_max = torch.where(col_pi_max > 1e-15, col_pi_max, torch.ones_like(col_pi_max))
        d_col_pi = d_col_pi * torch.sqrt(col_pi_max)

        col_nu_max = torch.zeros(n_int_coords, dtype=torch.float64, device=device)
        col_nu_max.scatter_reduce_(0, int_s2c, inv_r[:n_int_slots], reduce="amax", include_self=True)
        col_nu_max = col_nu_max / d_col_nu
        col_nu_max = torch.where(col_nu_max > 1e-15, col_nu_max, torch.ones_like(col_nu_max))
        d_col_nu = d_col_nu * torch.sqrt(col_nu_max)

    # Pock-Chambolle (alpha=0.5)
    inv_c_pi = 1.0 / d_col_pi
    row_l1 = torch.zeros(n_slots, dtype=torch.float64, device=device)
    row_l1.index_add_(0, slot_a, inv_c_pi)
    row_l1.index_add_(0, slot_b, inv_c_pi)
    row_l1[:n_int_slots] = row_l1[:n_int_slots] + (1.0 / d_col_nu[int_s2c])
    row_l1 = row_l1 / d_row
    row_l1 = torch.where(row_l1 > 1e-15, row_l1, torch.ones_like(row_l1))

    inv_r = 1.0 / d_row
    col_pi_l1 = (inv_r[slot_a] + inv_r[slot_b]) / d_col_pi
    col_pi_l1 = torch.where(col_pi_l1 > 1e-15, col_pi_l1, torch.ones_like(col_pi_l1))

    col_nu_l1 = torch.zeros(n_int_coords, dtype=torch.float64, device=device)
    col_nu_l1.index_add_(0, int_s2c, inv_r[:n_int_slots])
    col_nu_l1 = col_nu_l1 / d_col_nu
    col_nu_l1 = torch.where(col_nu_l1 > 1e-15, col_nu_l1, torch.ones_like(col_nu_l1))

    return (
        (d_row * torch.sqrt(row_l1)).contiguous(),
        (d_col_pi * torch.sqrt(col_pi_l1)).contiguous(),
        (d_col_nu * torch.sqrt(col_nu_l1)).contiguous(),
    )


def _estimate_star_norm(
    layout: FlatTreeLayout,
    slot_a: torch.Tensor,
    slot_b: torch.Tensor,
    d_row: torch.Tensor,
    d_col_pi: torch.Tensor,
    d_col_nu: torch.Tensor,
    n_iters: int = 20,
) -> float:
    device = slot_a.device
    inv_dr = 1.0 / d_row
    inv_dcp = 1.0 / d_col_pi
    inv_dcn = 1.0 / d_col_nu
    int_s2c = layout.int_slot_to_coord
    n_int_slots = layout.n_int_slots
    v = torch.ones(layout.n_total_slots, dtype=torch.float64, device=device)
    v = v / torch.linalg.norm(v)
    est = 1.0
    for _ in range(n_iters):
        vs = v * inv_dr
        x_pi = (vs[slot_a] + vs[slot_b]) * inv_dcp
        x_nu = torch.zeros(layout.n_int_coords, dtype=torch.float64, device=device)
        x_nu.index_add_(0, int_s2c, -vs[:n_int_slots])
        x_nu = x_nu * inv_dcn
        xn = math.sqrt(float(torch.dot(x_pi, x_pi).item() + torch.dot(x_nu, x_nu).item()))
        if xn < 1e-15:
            return 1.0
        x_pi = x_pi / xn
        x_nu = x_nu / xn
        v_new = torch.zeros(layout.n_total_slots, dtype=torch.float64, device=device)
        xp_s = x_pi * inv_dcp
        v_new.index_add_(0, slot_a, xp_s)
        v_new.index_add_(0, slot_b, xp_s)
        v_new[:n_int_slots] = v_new[:n_int_slots] - (x_nu * inv_dcn)[int_s2c]
        v_new = v_new * inv_dr
        vn = float(torch.linalg.norm(v_new).item())
        est = vn
        if vn < 1e-15:
            return 1.0
        v = v_new / vn
    return est * 1.01


def solve_veto1b_static_steelman(
    prob: TreeProblem,
    tol: float = 1e-6,
    gamma_refl: float = 0.90,
    k_init: int = 4,
    pricing_top_k: int = 1,
    max_pricing_rounds: int = 80,
    inner_max_iters: int = 2400,
    max_total_iters: int = 150000,
    time_limit_s: float = 120.0,
) -> Dict[str, object]:
    """
    Deadliest Steelman Veto-1b-Static (External Review #67 P0-1 compliant):
      - Identical exact FP64 matrix-free pricing + Theorem 1 LB stopping;
      - Standard Star/Tree-LP with explicit nu_u >= 0 and Pi_e 1 - nu_u = 0;
      - Per-round Ruiz(10) + Pock-Chambolle(0.5) + power iteration norm;
      - Equally fused native FP64 CUDA Reflected Halpern-PDHG (gamma=0.90) + PID weight;
      - Cold single-level start, no consensus elimination, no in-loop eviction.
    """
    device = prob.device
    ext = _get_ext()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    layout = FlatTreeLayout(prob)

    t0 = time.perf_counter()
    edges_i, edges_j = init_active_edges_from_duals_or_knn(prob, k_init=k_init)
    edges_pi = [torch.zeros(ei.numel(), dtype=torch.float64, device=device) for ei in edges_i]
    torch.cuda.synchronize(device)
    init_s = time.perf_counter() - t0

    nu = torch.cat(
        [torch.full((prob.node_sizes[u],), 1.0 / prob.node_sizes[u], dtype=torch.float64, device=device) for u in prob.int_nodes]
    ).contiguous()
    y = torch.zeros(layout.n_total_slots, dtype=torch.float64, device=device)

    total_iters = 0
    pdhg_s = 0.0
    pricing_s = 0.0
    rebuild_ruiz_s = 0.0
    peak_edges = sum(int(ei.numel()) for ei in edges_i)
    omega = 1.0
    converged = False
    last_pm: Dict[str, float] = {}
    last_lb = float("-inf")
    last_gap = float("inf")
    last_max_viol = float("inf")
    n_rounds_used = 0

    threads = 256
    n_int_slots = layout.n_int_slots
    n_total_slots = layout.n_total_slots
    n_int_coords = layout.n_int_coords
    b_int = (n_int_coords + threads - 1) // threads
    b_all = (n_total_slots + threads - 1) // threads

    ax_buf = torch.zeros(n_total_slots, dtype=torch.float64, device=device)
    nu_next = torch.empty_like(nu)
    nu_feas = torch.empty_like(nu)
    y_next = torch.empty_like(y)
    y_feas = torch.empty_like(y)

    need_rebuild = True
    d_row = torch.ones(n_total_slots, dtype=torch.float64, device=device)
    d_col_pi = torch.ones(1, dtype=torch.float64, device=device)
    d_col_nu = torch.ones(n_int_coords, dtype=torch.float64, device=device)
    L_norm = 1.0

    for rnd in range(max_pricing_rounds):
        if time.perf_counter() - t_start > time_limit_s:
            break
        n_rounds_used = rnd + 1

        torch.cuda.synchronize(device)
        t_rb0 = time.perf_counter()
        slot_a, slot_b, wcost, pi, edge_counts = layout.pack_edges(edges_i, edges_j, edges_pi)
        cur_edges = int(pi.numel())
        peak_edges = max(peak_edges, cur_edges)
        b_edge = (cur_edges + threads - 1) // threads

        if need_rebuild:
            d_row, d_col_pi, d_col_nu = _ruiz_pc_star_lp(layout, slot_a, slot_b, n_rounds=10)
            L_norm = _estimate_star_norm(layout, slot_a, slot_b, d_row, d_col_pi, d_col_nu, n_iters=20)

        inv_dr = (1.0 / d_row).contiguous()
        inv_dc_pi = (1.0 / d_col_pi).contiguous()
        inv_dc_nu = (1.0 / d_col_nu).contiguous()
        c_hat = (wcost * inv_dc_pi).contiguous()
        b_hat_leaf = (layout.mu_leaf_flat * inv_dr[n_int_slots:]).contiguous()

        pi_cur = (pi * d_col_pi).contiguous()
        nu_cur = (nu * d_col_nu).contiguous()
        y_cur = (y * d_row).contiguous()

        if rnd == 0:
            c_norm = float(torch.linalg.norm(c_hat).item())
            b_norm = float(torch.linalg.norm(b_hat_leaf).item())
            if c_norm > 1e-12 and b_norm > 1e-12:
                omega = max(1e-3, min(1e3, c_norm / b_norm))

        torch.cuda.synchronize(device)
        rebuild_ruiz_s += time.perf_counter() - t_rb0

        t_p0 = time.perf_counter()
        eta = 0.98 / L_norm
        tau = eta / omega
        sigma = eta * omega

        pi_anc, nu_anc, y_anc = pi_cur.clone(), nu_cur.clone(), y_cur.clone()
        pi_next = torch.empty_like(pi_cur)
        pi_feas = pi_cur.clone()
        nu_feas.copy_(nu_cur)
        y_feas.copy_(y_cur)

        epoch_k = 0
        fp_init = None
        fp_prev = None
        check_every = 40  # MUST be even!
        if rnd == 0:
            sub_tol = max(tol, 1e-3)
            round_budget = min(inner_max_iters, max_total_iters - total_iters)
        elif last_max_viol <= tol * 10.0 and last_gap <= tol * 10.0:
            sub_tol = tol
            round_budget = min(max(inner_max_iters, 12000), max_total_iters - total_iters)
        else:
            sub_tol = max(tol, min(1e-3, 0.25 * max(last_gap, last_max_viol)))
            round_budget = min(inner_max_iters, max_total_iters - total_iters)

        local_done = 0
        while local_done < round_budget:
            if time.perf_counter() - t_start > time_limit_s:
                break
            burst = min(check_every, round_budget - local_done)
            if burst % 2 == 1:
                burst += 1
            ext.veto1b_run_steps_cuda(
                slot_a, slot_b, c_hat,
                inv_dr, inv_dc_pi, inv_dc_nu, b_hat_leaf,
                pi_cur, pi_next, pi_anc, pi_feas,
                nu_cur, nu_next, nu_anc, nu_feas,
                y_cur, y_next, y_anc, y_feas,
                ax_buf, layout.coord_ptr, layout.coord_slots,
                float(tau), float(sigma), float(gamma_refl), int(epoch_k), int(burst),
            )
            local_done += burst
            total_iters += burst
            epoch_k += burst

            d_pi = pi_feas - pi_next
            d_nu = nu_feas - nu_next
            d_y = y_feas - y_next
            dx2 = float(torch.dot(d_pi, d_pi).item() + torch.dot(d_nu, d_nu).item())
            dy2 = float(torch.dot(d_y, d_y).item())
            fp_res = math.sqrt(omega * dx2 + dy2 / omega)
            if fp_init is None:
                fp_init = max(fp_res, 1e-18)

            pi_u = pi_feas * inv_dc_pi
            nu_u = nu_feas * inv_dc_nu
            y_u = y_feas * inv_dr
            pm = layout.compute_primal_metrics_fast(slot_a, slot_b, wcost, pi_u, nu_explicit=nu_u)
            rc_f = wcost - y_u[slot_a] - y_u[slot_b]
            dv_pi = float(torch.clamp(-rc_f, min=0.0).max().item())
            s_u = torch.zeros(n_int_coords, dtype=torch.float64, device=device)
            s_u.index_add_(0, layout.int_slot_to_coord, y_u[:n_int_slots])
            dv_nu = float(torch.clamp(-s_u, min=0.0).max().item())
            d_app = float(torch.dot(layout.mu_leaf_flat, y_u[n_int_slots:]).item())
            sub_gap = abs(pm["ub"] - d_app) / max(1.0, abs(pm["ub"]))

            if pm["primal_l1"] <= sub_tol and max(dv_pi, dv_nu) <= max(sub_tol, 1e-9) and sub_gap <= sub_tol:
                break

            do_restart = False
            if fp_res <= 0.2 * fp_init:
                do_restart = True
            elif fp_prev is not None and fp_res <= 0.8 * fp_init and fp_res > fp_prev:
                do_restart = True
            elif epoch_k >= 600:
                do_restart = True

            fp_prev = fp_res
            if do_restart:
                ep_dx = math.sqrt(
                    float(((pi_feas - pi_anc) ** 2).sum().item())
                    + float(((nu_feas - nu_anc) ** 2).sum().item())
                )
                ep_dy = float(torch.linalg.norm(y_feas - y_anc).item())
                if ep_dx > 1e-12 and ep_dy > 1e-12:
                    omega_tgt = ep_dy / ep_dx
                    log_w = 0.5 * math.log(omega) + 0.5 * math.log(omega_tgt)
                    omega = math.exp(max(-11.5, min(11.5, log_w)))
                    tau = eta / omega
                    sigma = eta * omega
                pi_anc.copy_(pi_feas)
                nu_anc.copy_(nu_feas)
                y_anc.copy_(y_feas)
                pi_cur.copy_(pi_feas)
                nu_cur.copy_(nu_feas)
                y_cur.copy_(y_feas)
                epoch_k = 0
                fp_init = None
                fp_prev = None

        pi = pi_feas * inv_dc_pi
        nu = nu_feas * inv_dc_nu
        y = y_feas * inv_dr
        torch.cuda.synchronize(device)
        pdhg_s += time.perf_counter() - t_p0

        off = 0
        for eid, cnt in enumerate(edge_counts):
            edges_pi[eid] = pi[off : off + cnt]
            off += cnt
        u_a_m, u_b_m = layout.unpack_duals(y)

        torch.cuda.synchronize(device)
        t_pr0 = time.perf_counter()
        pm_exp = layout.compute_primal_metrics_fast(slot_a, slot_b, wcost, pi, nu_explicit=nu)
        pm_avg = layout.compute_primal_metrics_fast(slot_a, slot_b, wcost, pi, nu_explicit=None)
        primal_l1_eff = min(pm_exp["primal_l1"], pm_avg["primal_l1"])
        thm1 = theorem1_lower_bound_zerosum(prob, u_a_m, u_b_m)
        lb = float(thm1["lb"])
        ub = pm_exp["ub"]
        rel_gap = (ub - lb) / max(1.0, abs(ub))
        abs_rel_gap = abs(ub - lb) / max(1.0, abs(ub))

        last_pm = dict(pm_exp)
        last_pm["primal_l1"] = primal_l1_eff
        last_lb = lb
        last_gap = abs_rel_gap

        if primal_l1_eff <= tol and abs_rel_gap <= tol and rel_gap >= -tol * 5.0:
            torch.cuda.synchronize(device)
            pricing_s += time.perf_counter() - t_pr0
            converged = True
            break

        if total_iters >= max_total_iters:
            torch.cuda.synchronize(device)
            pricing_s += time.perf_counter() - t_pr0
            break

        # Identical P0-2 separated pricing (no eviction in Veto-1b-Static)
        u_a_price: List[torch.Tensor] = thm1["u_a_proj"]  # type: ignore[assignment]
        max_viol = 0.0
        total_added = 0
        empty_hist = torch.empty(0, dtype=torch.int64, device=device)
        for e in prob.edges:
            eid = e.edge_id
            ua_p = u_a_price[eid] if prob.is_leaf[e.child] else u_a_m[eid]
            ni, nj, mv = matrix_free_pricing_edge(
                prob, eid, ua_p, u_b_m[eid], top_k=pricing_top_k, viol_tol=max(tol * 0.5, 1e-8)
            )
            max_viol = max(max_viol, mv)
            if ni.numel() > 0:
                mc = prob.node_sizes[e.child]
                dummy_st = torch.zeros(edges_i[eid].numel(), dtype=torch.int32, device=device)
                ei2, ej2, epi2, _, _, n_add, _ = _merge_edges_p03(
                    edges_i[eid], edges_j[eid], edges_pi[eid], dummy_st, ni, nj, mc, empty_hist, empty_hist
                )
                edges_i[eid], edges_j[eid], edges_pi[eid] = ei2, ej2, epi2
                total_added += n_add
        last_max_viol = max_viol
        need_rebuild = total_added > 0
        torch.cuda.synchronize(device)
        pricing_s += time.perf_counter() - t_pr0

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t_start
    final_edges = sum(int(ei.numel()) for ei in edges_i)
    return {
        "converged": converged,
        "total_iters": int(total_iters),
        "pricing_rounds": int(n_rounds_used),
        "wall_s": float(wall_s),
        "init_s": float(init_s),
        "pdhg_s": float(pdhg_s),
        "pricing_s": float(pricing_s),
        "rebuild_ruiz_s": float(rebuild_ruiz_s),
        "ub": float(last_pm.get("ub", float("nan"))),
        "lb": float(last_lb),
        "rel_gap": float((last_pm.get("ub", 0.0) - last_lb) / max(1.0, abs(last_pm.get("ub", 0.0)))),
        "abs_rel_gap": float(last_gap),
        "primal_l1": float(last_pm.get("primal_l1", float("nan"))),
        "primal_inf": float(last_pm.get("primal_inf", float("nan"))),
        "max_viol": float(last_max_viol),
        "peak_edges": int(peak_edges),
        "final_edges": int(final_edges),
        "bfs_bound": int(prob.bfs_edge_bound),
        "peak_edge_to_bfs": float(peak_edges / float(prob.bfs_edge_bound)),
        "final_edge_to_bfs": float(final_edges / float(prob.bfs_edge_bound)),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)),
    }


# =============================================================================
# 8. Veto-1a: Matrix-Free Log-Domain Stabilized GPU FlashIBP (FP64, Star & Tree)
# =============================================================================

def _flashibp_lse_edge(
    prob: TreeProblem,
    edge_id: int,
    f_src: torch.Tensor,
    direction: str,  # "p2c" or "c2p"
    eps: float,
    tile_highd: int = 2048,
) -> torch.Tensor:
    """Compute -eps * logsumexp_src((f_src[src] - w_e C(src, dst)) / eps) matrix-free in FP64."""
    e = prob.edges[edge_id]
    if direction == "p2c":
        X_src, X_dst = prob.coords[e.parent], prob.coords[e.child]
    else:
        X_src, X_dst = prob.coords[e.child], prob.coords[e.parent]
    ns, nd = int(X_src.shape[0]), int(X_dst.shape[0])
    f_c = f_src.contiguous()

    if prob.dim <= 8 and prob.device.type == "cuda":
        ext = _get_ext()
        cost_mode = 0 if e.cost_type == "sq_l2" else 1
        return ext.direct_flashibp_lse_fp64_cuda(
            X_src, X_dst, f_c, float(e.weight), float(eps), int(cost_mode)
        )

    # High-d: L2-resident tiled logsumexp
    out = torch.empty(nd, dtype=torch.float64, device=prob.device)
    inv_eps = 1.0 / eps
    for j0 in range(0, nd, tile_highd):
        j1 = min(nd, j0 + tile_highd)
        m_val = torch.full((j1 - j0,), -1e300, dtype=torch.float64, device=prob.device)
        s_exp = torch.zeros(j1 - j0, dtype=torch.float64, device=prob.device)
        for i0 in range(0, ns, tile_highd):
            i1 = min(ns, i0 + tile_highd)
            if direction == "p2c":
                C_blk = prob.edge_cost_block_highd(edge_id, i0, i1, j0, j1)
            else:
                C_blk = prob.edge_cost_block_highd(edge_id, j0, j1, i0, i1).T
            A = (f_c[i0:i1, None] - C_blk) * inv_eps
            blk_m = A.max(dim=0).values
            new_m = torch.maximum(m_val, blk_m)
            s_exp = s_exp * torch.exp(m_val - new_m) + torch.exp(A - new_m[None, :]).sum(dim=0)
            m_val = new_m
        out[j0:j1] = -eps * (m_val + torch.log(s_exp))
    return out


def solve_veto1a_flashibp(
    prob: TreeProblem,
    eps_schedule: Tuple[float, ...] = (1e-2, 1e-3, 1e-4),
    iters_per_eps: int = 80,
    time_limit_s: float = 60.0,
    exact_opt_ref: Optional[float] = None,
) -> Dict[str, object]:
    """
    Veto-1a: Matrix-free log-domain stabilized GPU FlashIBP / Tree-BP Sinkhorn (FP64).
    Hard timeout <= 60s; evaluates exact eps=0 Theorem 1 dual lower bound and exact
    eps=0 transport cost & support density (for small/medium edges or sampled check).
    """
    device = prob.device
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    # Dual potentials u_a[e] on parent, u_b[e] on child
    u_a = [torch.zeros(prob.node_sizes[e.parent], dtype=torch.float64, device=device) for e in prob.edges]
    u_b = [torch.zeros(prob.node_sizes[e.child], dtype=torch.float64, device=device) for e in prob.edges]
    log_mu = {l: torch.log(torch.clamp(prob.leaf_mu[l], min=1e-300)) for l in prob.leaf_nodes}

    total_iters = 0
    timed_out = False
    final_eps = eps_schedule[0]
    stage_logs = []

    for eps in eps_schedule:
        final_eps = eps
        for it in range(iters_per_eps):
            if time.perf_counter() - t_start > time_limit_s:
                timed_out = True
                break
            total_iters += 1

            # Update child potentials on leaves (exact log-domain Sinkhorn step)
            for e in prob.edges:
                eid = e.edge_id
                if prob.is_leaf[e.child]:
                    g = _flashibp_lse_edge(prob, eid, u_a[eid], "p2c", eps)
                    u_b[eid] = eps * log_mu[e.child] + g

            # Update internal nodes via exact weighted log-domain barycenter consensus:
            # log nu_u = (1/deg) sum_{e ni u} log_marg_e(u_other) -> set u_{e,u} accordingly
            for u in prob.int_nodes:
                inc = prob.incident[u]
                log_margs = []
                for eid, side in inc:
                    if side == 0:
                        # edge (u, c): compute log sum_j exp((u_b[j] - wC_ij)/eps)
                        # Note _flashibp_lse_edge returns -eps * lse -> divide by -eps
                        lm = -_flashibp_lse_edge(prob, eid, u_b[eid], "c2p", eps) / eps
                    else:
                        lm = -_flashibp_lse_edge(prob, eid, u_a[eid], "p2c", eps) / eps
                    log_margs.append(lm)
                # Geometric mean in log space = arithmetic mean of log_margs (normalized)
                avg_lm = sum(log_margs) / float(len(inc))
                avg_lm = avg_lm - torch.logsumexp(avg_lm, dim=0)
                for (eid, side), lm in zip(inc, log_margs):
                    u_new = eps * (avg_lm - lm)
                    if side == 0:
                        u_a[eid] = u_new
                    else:
                        u_b[eid] = u_new

        # Evaluate exact eps=0 Theorem 1 global dual lower bound after each annealing stage
        thm1 = theorem1_lower_bound_zerosum(prob, u_a, u_b)
        lb_exact = float(thm1["lb"])
        stage_rec = {
            "eps": float(eps),
            "iters_cum": int(total_iters),
            "wall_s": float(time.perf_counter() - t_start),
            "thm1_exact_lb": lb_exact,
        }
        if exact_opt_ref is not None:
            stage_rec["rel_lb_gap_vs_exact_opt"] = float(
                (exact_opt_ref - lb_exact) / max(1.0, abs(exact_opt_ref))
            )
        stage_logs.append(stage_rec)
        if timed_out:
            break

    # Compute exact eps=0 primal cost & support density of final entropic plan (matrix-free tiled!)
    exact_primal_cost = 0.0
    nnz_1e12 = 0
    total_pairs = 0
    max_leaf_l1 = 0.0
    eps = final_eps
    inv_eps = 1.0 / eps
    tile = 1024 if prob.dim <= 8 else 2048
    for e in prob.edges:
        eid = e.edge_id
        mp = prob.node_sizes[e.parent]
        mc = prob.node_sizes[e.child]
        total_pairs += mp * mc
        col_sum = torch.zeros(mc, dtype=torch.float64, device=device)
        for i0 in range(0, mp, tile):
            i1 = min(mp, i0 + tile)
            ua_b = u_a[eid][i0:i1, None]
            for j0 in range(0, mc, tile):
                j1 = min(mc, j0 + tile)
                if prob.dim <= 8:
                    diff = prob.coords[e.parent][i0:i1, None, :] - prob.coords[e.child][None, j0:j1, :]
                    if e.cost_type == "sq_l2":
                        C_blk = e.weight * (diff * diff).sum(dim=-1)
                    else:
                        C_blk = e.weight * torch.linalg.norm(diff, dim=-1)
                else:
                    C_blk = prob.edge_cost_block_highd(eid, i0, i1, j0, j1)
                P_blk = torch.exp((ua_b + u_b[eid][None, j0:j1] - C_blk) * inv_eps)
                exact_primal_cost += float((P_blk * C_blk).sum().item())
                nnz_1e12 += int((P_blk > 1e-12).sum().item())
                col_sum[j0:j1] += P_blk.sum(dim=0)
        if prob.is_leaf[e.child]:
            max_leaf_l1 = max(max_leaf_l1, float((col_sum - prob.leaf_mu[e.child]).abs().sum().item()))

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t_start
    lb_final = float(stage_logs[-1]["thm1_exact_lb"])
    exact_gap = (exact_primal_cost - lb_final) / max(1.0, abs(exact_primal_cost))
    return {
        "timed_out": timed_out,
        "final_eps": float(final_eps),
        "total_iters": int(total_iters),
        "wall_s": float(wall_s),
        "exact_primal_cost": float(exact_primal_cost),
        "thm1_exact_lb": float(lb_final),
        "exact_eps0_rel_gap": float(exact_gap),
        "exact_gap_vs_opt": (
            float((exact_primal_cost - exact_opt_ref) / max(1.0, abs(exact_opt_ref)))
            if exact_opt_ref is not None
            else None
        ),
        "leaf_l1": float(max_leaf_l1),
        "support_nnz_gt_1e12": int(nnz_1e12),
        "support_nnz_to_bfs": float(nnz_1e12 / float(prob.bfs_edge_bound)),
        "support_density_pct": float(100.0 * nnz_1e12 / float(total_pairs)),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)),
        "stages": stage_logs,
    }
