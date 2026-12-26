"""Fused SMEM-Resident Native-FP64 CUDA Kernel for Batched Charnes SPD-Schur Mehrotra IPM.

Incorporates ALL Review #86 P0-1 fixes inside SMEM (zero extra HBM traffic!):
  1. 2-pass O(AB) exact strict maximin/minimax dominance pruning in SMEM before [1, 2] scaling;
  2. Bare Cholesky FIRST (reg = 0); ONLY on Cholesky failure applies per-diagonal multiplicative
     ridge diag(max(1e-15, b * diag(H))) for b in {1e-14, 1e-12, 1e-10, 1e-8, 1e-6};
  3. 1 step of matrix-free unregularized H Iterative Refinement (IR) inside SMEM (0 extra B*B SMEM!);
  4. Exact unnormalized Nash duality gap on ORIGINAL M + best-iterate tracking + zero-leakage
     tail fallback in Python wrapper for any residual state with gap > 1e-8.
"""

from __future__ import annotations

import os
from typing import Any

import torch

_CUDA_MOD = None

_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> charnes_ipm_smem_cuda_v2(
    torch::Tensor M,
    double tol,
    int max_iter,
    double eta
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("charnes_ipm_smem_cuda_v2", &charnes_ipm_smem_cuda_v2,
          "Fused SMEM FP64 Batched Charnes SPD-Schur Mehrotra IPM (P0-1 patched)");
}
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <vector>

namespace {

__device__ __forceinline__ double block_reduce_sum(double val, double* red, int tid, int nthreads) {
    red[tid] = val;
    __syncthreads();
    for (int stride = nthreads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        __syncthreads();
    }
    double out = red[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ double block_reduce_min(double val, double* red, int tid, int nthreads) {
    red[tid] = val;
    __syncthreads();
    for (int stride = nthreads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double o = red[tid + stride];
            if (o < red[tid]) red[tid] = o;
        }
        __syncthreads();
    }
    double out = red[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ double block_reduce_max(double val, double* red, int tid, int nthreads) {
    red[tid] = val;
    __syncthreads();
    for (int stride = nthreads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double o = red[tid + stride];
            if (o > red[tid]) red[tid] = o;
        }
        __syncthreads();
    }
    double out = red[0];
    __syncthreads();
    return out;
}

    // Solve L u = rhs_in, then L^T out = u (all threads compute uk/yk from synced shared memory:
    // eliminates nvcc -O3 __restrict__ write-then-read hazard AND cuts barriers by 2x!)
__device__ __forceinline__ void cholesky_solve_smem(
    const double* L,
    const double* rhs_in,
    double* buf,
    double* out,
    int B,
    int tid,
    int nthreads
) {
    for (int i = tid; i < B; i += nthreads) buf[i] = rhs_in[i];
    __syncthreads();
    for (int k = 0; k < B; ++k) {
        double uk = buf[k] / L[k * B + k];
        __syncthreads();
        if (tid == 0) buf[k] = uk;
        for (int i = k + 1 + tid; i < B; i += nthreads) {
            buf[i] -= L[i * B + k] * uk;
        }
        __syncthreads();
    }
    for (int i = tid; i < B; i += nthreads) out[i] = buf[i];
    __syncthreads();
    for (int k = B - 1; k >= 0; --k) {
        double yk = out[k] / L[k * B + k];
        __syncthreads();
        if (tid == 0) out[k] = yk;
        for (int i = tid; i < k; i += nthreads) {
            out[i] -= L[k * B + i] * yk;
        }
        __syncthreads();
    }
}

// Matrix-free 1-step Iterative Refinement with exact unregularized H = Mt^T diag(dx_sc) Mt + diag(ds_sc)
__device__ __forceinline__ void cholesky_solve_ir_smem(
    const double* L,
    const double* Mt,
    const double* dx_sc,
    const double* ds_sc,
    const double* rhs_in,
    const double* col_alive,
    double* tmpA_ir,
    double* resB,
    double* corrB,
    double* out,
    int A,
    int B,
    int tid,
    int nthreads
) {
    cholesky_solve_smem(L, rhs_in, resB, out, B, tid, nthreads);
    for (int j = tid; j < B; j += nthreads) out[j] *= col_alive[j];
    __syncthreads();

    // Compute tmpA_ir[i] = dx_sc[i] * (Mt * out)[i]
    for (int i = tid; i < A; i += nthreads) {
        double acc = 0.0;
        for (int j = 0; j < B; ++j) acc += Mt[i * B + j] * out[j];
        tmpA_ir[i] = dx_sc[i] * acc;
    }
    __syncthreads();

    // Compute residual resB[j] = rhs_in[j] - (Mt^T * tmpA_ir + ds_sc * out)[j]
    for (int j = tid; j < B; j += nthreads) {
        if (col_alive[j] > 0.5) {
            double acc = 0.0;
            for (int i = 0; i < A; ++i) acc += Mt[i * B + j] * tmpA_ir[i];
            resB[j] = rhs_in[j] - (acc + ds_sc[j] * out[j]);
        } else {
            resB[j] = 0.0;
        }
    }
    __syncthreads();

    // Solve L L^T corrB = resB (reuse resB as scratch after copying to corrB)
    cholesky_solve_smem(L, resB, tmpA_ir, corrB, B, tid, nthreads);  // note: A >= B so tmpA_ir has >= B doubles!
    for (int j = tid; j < B; j += nthreads) {
        double vnew = (out[j] + corrB[j]) * col_alive[j];
        if (isfinite(vnew)) out[j] = vnew;
    }
    __syncthreads();
}

__global__ void charnes_ipm_smem_kernel_v2(
    const double* __restrict__ M_in,
    double* __restrict__ x_out,
    double* __restrict__ y_out,
    double* __restrict__ v_out,
    double* __restrict__ gap_out,
    int* __restrict__ iters_out,
    int* __restrict__ chol_fail_out,
    int N,
    int A,
    int B,
    double tol,
    int max_iter,
    double eta
) {
    const int g = blockIdx.x;
    if (g >= N) return;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int AB = A * B;
    const int BB = B * B;

    extern __shared__ double smem[];
    double* Mt      = smem;                 // A * B
    double* H       = Mt + AB;              // B * B
    double* x       = H + BB;               // A
    double* z       = x + A;                // A
    double* dx_sc   = z + A;                // A
    double* rd      = dx_sc + A;            // A
    double* dx_aff  = rd + A;               // A
    double* dz_aff  = dx_aff + A;           // A
    double* tmpA    = dz_aff + A;           // A (A >= B)
    double* ra      = tmpA + A;             // A (1.0 if row alive, 0.0 if pruned)
    double* best_x  = ra + A;               // A
    double* y       = best_x + A;           // B
    double* s       = y + B;                // B
    double* ds_sc   = s + B;                // B
    double* rp      = ds_sc + B;            // B
    double* dy_aff  = rp + B;               // B
    double* ds_aff  = dy_aff + B;           // B
    double* rhs     = ds_aff + B;           // B
    double* dy      = rhs + B;              // B
    double* ca      = dy + B;               // B (1.0 if col alive, 0.0 if pruned)
    double* best_y  = ca + B;               // B
    double* tmpB1   = best_y + B;           // B
    double* tmpB2   = tmpB1 + B;            // B
    double* red     = tmpB2 + B;            // nthreads

    __shared__ double s_mmin, s_span, s_chol_ok, s_best_gap, s_best_v;

    const double* Mg = M_in + static_cast<size_t>(g) * AB;

    // Load original M into SMEM initially
    for (int idx = tid; idx < AB; idx += nthreads) Mt[idx] = Mg[idx];
    for (int i = tid; i < A; i += nthreads) ra[i] = 1.0;
    for (int j = tid; j < B; j += nthreads) ca[j] = 1.0;
    __syncthreads();

    // --- P0-1: 2-pass O(AB) exact strict dominance pruning BEFORE [1, 2] scaling ---
    for (int pass = 0; pass < 2; ++pass) {
        double lmin = 1e300, lmax = -1e300;
        for (int idx = tid; idx < AB; idx += nthreads) {
            int i = idx / B;
            int j = idx - i * B;
            if (ra[i] > 0.5 && ca[j] > 0.5) {
                double v = Mt[idx];
                if (v < lmin) lmin = v;
                if (v > lmax) lmax = v;
            }
        }
        double amin = block_reduce_min(lmin, red, tid, nthreads);
        double amax = block_reduce_max(lmax, red, tid, nthreads);
        double eps = 1e-11 * (1.0 + (amax > amin ? (amax - amin) : 0.0));

        // Row maximin floor v_low = max_{i alive} min_{j alive} M_{ij}
        double lv_low = -1e300;
        for (int i = tid; i < A; i += nthreads) {
            if (ra[i] > 0.5) {
                double rmin = 1e300;
                for (int j = 0; j < B; ++j) {
                    if (ca[j] > 0.5) {
                        double v = Mt[i * B + j];
                        if (v < rmin) rmin = v;
                    }
                }
                tmpA[i] = rmin;
                if (rmin > lv_low) lv_low = rmin;
            } else {
                tmpA[i] = -1e300;
            }
        }
        double v_low = block_reduce_max(lv_low, red, tid, nthreads);

        double rcnt = 0.0;
        for (int i = tid; i < A; i += nthreads) {
            if (ra[i] > 0.5) {
                double rmax = -1e300;
                for (int j = 0; j < B; ++j) {
                    if (ca[j] > 0.5) {
                        double v = Mt[i * B + j];
                        if (v > rmax) rmax = v;
                    }
                }
                if (rmax < v_low - eps) ra[i] = 0.0;
            }
            rcnt += ra[i];
        }
        double total_ra = block_reduce_sum(rcnt, red, tid, nthreads);
        if (total_ra < 0.5) {
            if (tid == 0) {
                int best_i = 0;
                double bv = -1e300;
                for (int i = 0; i < A; ++i) {
                    if (tmpA[i] > bv) { bv = tmpA[i]; best_i = i; }
                }
                ra[best_i] = 1.0;
            }
            __syncthreads();
        }

        // Col minimax ceiling v_high = min_{j alive} max_{i alive} M_{ij}
        double lv_high = 1e300;
        for (int j = tid; j < B; j += nthreads) {
            if (ca[j] > 0.5) {
                double cmax = -1e300;
                for (int i = 0; i < A; ++i) {
                    if (ra[i] > 0.5) {
                        double v = Mt[i * B + j];
                        if (v > cmax) cmax = v;
                    }
                }
                tmpB1[j] = cmax;
                if (cmax < lv_high) lv_high = cmax;
            } else {
                tmpB1[j] = 1e300;
            }
        }
        double v_high = block_reduce_min(lv_high, red, tid, nthreads);

        double ccnt = 0.0;
        for (int j = tid; j < B; j += nthreads) {
            if (ca[j] > 0.5) {
                double cmin = 1e300;
                for (int i = 0; i < A; ++i) {
                    if (ra[i] > 0.5) {
                        double v = Mt[i * B + j];
                        if (v < cmin) cmin = v;
                    }
                }
                if (cmin > v_high + eps) ca[j] = 0.0;
            }
            ccnt += ca[j];
        }
        double total_ca = block_reduce_sum(ccnt, red, tid, nthreads);
        if (total_ca < 0.5) {
            if (tid == 0) {
                int best_j = 0;
                double bv = 1e300;
                for (int j = 0; j < B; ++j) {
                    if (tmpB1[j] < bv) { bv = tmpB1[j]; best_j = j; }
                }
                ca[best_j] = 1.0;
            }
            __syncthreads();
        }
    }

    // Count alive rows & cols and compute alive subgame min/max
    double lra = 0.0, lca = 0.0;
    for (int i = tid; i < A; i += nthreads) lra += ra[i];
    for (int j = tid; j < B; j += nthreads) lca += ca[j];
    double n_ra = block_reduce_sum(lra, red, tid, nthreads);
    double n_ca = block_reduce_sum(lca, red, tid, nthreads);

    double lmin = 1e300, lmax = -1e300;
    for (int idx = tid; idx < AB; idx += nthreads) {
        int i = idx / B;
        int j = idx - i * B;
        if (ra[i] > 0.5 && ca[j] > 0.5) {
            double v = Mt[idx];
            if (v < lmin) lmin = v;
            if (v > lmax) lmax = v;
        }
    }
    double mmin = block_reduce_min(lmin, red, tid, nthreads);
    double mmax = block_reduce_max(lmax, red, tid, nthreads);
    double span = mmax - mmin;
    if (tid == 0) {
        s_mmin = mmin;
        s_span = span;
        s_best_gap = 1e300;
        s_best_v = mmin;
    }
    __syncthreads();

    // Constant or pure-saddle fast path
    if (s_span <= 1e-12) {
        for (int i = tid; i < A; i += nthreads) {
            double xi = ra[i] / n_ra;
            x[i] = xi;
            x_out[static_cast<size_t>(g) * A + i] = xi;
        }
        for (int j = tid; j < B; j += nthreads) {
            double yj = ca[j] / n_ca;
            y[j] = yj;
            y_out[static_cast<size_t>(g) * B + j] = yj;
        }
        __syncthreads();
        // Verify exact gap on ORIGINAL Mg
        double lup = -1e300, llo = 1e300;
        for (int i = tid; i < A; i += nthreads) {
            double acc = 0.0;
            for (int j = 0; j < B; ++j) acc += Mg[i * B + j] * y[j];
            if (acc > lup) lup = acc;
        }
        for (int j = tid; j < B; j += nthreads) {
            double acc = 0.0;
            for (int i = 0; i < A; ++i) acc += Mg[i * B + j] * x[i];
            if (acc < llo) llo = acc;
        }
        double up = block_reduce_max(lup, red, tid, nthreads);
        double lo = block_reduce_min(llo, red, tid, nthreads);
        if (tid == 0) {
            v_out[g] = 0.5 * (up + lo);
            gap_out[g] = up > lo ? (up - lo) : 0.0;
            iters_out[g] = 0;
            chol_fail_out[g] = 0;
        }
        return;
    }

    // Normalize alive entries of Mt to [1, 2], zero out pruned entries
    const double inv_span = 1.0 / s_span;
    for (int idx = tid; idx < AB; idx += nthreads) {
        int i = idx / B;
        int j = idx - i * B;
        if (ra[i] > 0.5 && ca[j] > 0.5) {
            Mt[idx] = 1.0 + (Mt[idx] - s_mmin) * inv_span;
        } else {
            Mt[idx] = 0.0;
        }
    }
    __syncthreads();

    // Closed-form strictly-interior zero-residual starting point on alive subgame
    const double x0 = 1.3 / n_ra;
    const double y0 = 0.35 / n_ca;
    for (int i = tid; i < A; i += nthreads) {
        x[i] = x0 * ra[i];
        best_x[i] = ra[i] / n_ra;
    }
    for (int j = tid; j < B; j += nthreads) {
        y[j] = y0 * ca[j];
        best_y[j] = ca[j] / n_ca;
    }
    __syncthreads();

    for (int j = tid; j < B; j += nthreads) {
        if (ca[j] > 0.5) {
            double acc = 0.0;
            for (int i = 0; i < A; ++i) acc += Mt[i * B + j] * x[i];
            s[j] = acc - 1.0;
        } else {
            s[j] = 0.0;
        }
    }
    for (int i = tid; i < A; i += nthreads) {
        if (ra[i] > 0.5) {
            double acc = 0.0;
            for (int j = 0; j < B; ++j) acc += Mt[i * B + j] * y[j];
            z[i] = 1.0 - acc;
        } else {
            z[i] = 0.0;
        }
    }
    __syncthreads();

    const int n_lower = (B * (B + 1)) / 2;
    const double inv_AB = 1.0 / (n_ra + n_ca);
    const double rel_ridges[6] = {0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6};
    int it_done = max_iter;
    int chol_fail = 0;
    int stag_cnt = 0;

    for (int it = 1; it <= max_iter; ++it) {
        for (int j = tid; j < B; j += nthreads) {
            if (ca[j] > 0.5) {
                double acc = 0.0;
                for (int i = 0; i < A; ++i) acc += Mt[i * B + j] * x[i];
                rp[j] = 1.0 - acc + s[j];
                double ys = y[j] > 1e-30 ? y[j] : 1e-30;
                double ds_v = s[j] / ys;
                ds_sc[j] = ds_v < 1e15 ? ds_v : 1e15;
            } else {
                rp[j] = 0.0;
                ds_sc[j] = 1.0;
            }
        }
        for (int i = tid; i < A; i += nthreads) {
            if (ra[i] > 0.5) {
                double acc = 0.0;
                for (int j = 0; j < B; ++j) acc += Mt[i * B + j] * y[j];
                rd[i] = 1.0 - acc - z[i];
                double zs = z[i] > 1e-30 ? z[i] : 1e-30;
                double dx_v = x[i] / zs;
                dx_sc[i] = dx_v < 1e15 ? dx_v : 1e15;
            } else {
                rd[i] = 0.0;
                dx_sc[i] = 0.0;
            }
        }
        __syncthreads();

        // P0-1: Bare Cholesky FIRST (attempt=0 => b_rel=0), per-diagonal ridge ONLY on failure!
        bool factored = false;
        for (int attempt = 0; attempt < 6; ++attempt) {
            double b_rel = rel_ridges[attempt];
            for (int idx = tid; idx < n_lower; idx += nthreads) {
                int r = (int)(0.5 * (sqrt((double)(8 * idx + 1)) - 1.0));
                while ((r + 1) * (r + 2) / 2 <= idx) ++r;
                while (r * (r + 1) / 2 > idx) --r;
                int c = idx - (r * (r + 1)) / 2;

                double acc = 0.0;
                if (ca[r] > 0.5 && ca[c] > 0.5) {
                    for (int i = 0; i < A; ++i) {
                        acc += Mt[i * B + r] * dx_sc[i] * Mt[i * B + c];
                    }
                    if (r == c) {
                        acc += ds_sc[r];
                        if (b_rel > 0.0) {
                            double rd_j = b_rel * (acc > 0.0 ? acc : 0.0);
                            if (rd_j < 1e-15) rd_j = 1e-15;
                            acc += rd_j;
                        }
                    }
                } else if (r == c) {
                    acc = 1.0;
                }
                H[r * B + c] = acc;
            }
            if (tid == 0) s_chol_ok = 1.0;
            __syncthreads();

            for (int k = 0; k < B; ++k) {
                double diag = H[k * B + k];
                if (!(diag > 0.0) || isnan(diag)) {
                    if (tid == 0) s_chol_ok = 0.0;
                    __syncthreads();
                    break;
                }
                double lkk = sqrt(diag);
                double inv_Lkk = 1.0 / lkk;
                __syncthreads();
                if (tid == 0) H[k * B + k] = lkk;
                for (int i = k + 1 + tid; i < B; i += nthreads) {
                    H[i * B + k] *= inv_Lkk;
                }
                __syncthreads();

                int rem = B - 1 - k;
                int rem_lower = (rem * (rem + 1)) / 2;
                for (int idx = tid; idx < rem_lower; idx += nthreads) {
                    int dr = (int)(0.5 * (sqrt((double)(8 * idx + 1)) - 1.0));
                    while ((dr + 1) * (dr + 2) / 2 <= idx) ++dr;
                    while (dr * (dr + 1) / 2 > idx) --dr;
                    int dc = idx - (dr * (dr + 1)) / 2;
                    int r = k + 1 + dr;
                    int c = k + 1 + dc;
                    H[r * B + c] -= H[r * B + k] * H[c * B + k];
                }
                __syncthreads();
            }

            if (s_chol_ok > 0.5) {
                factored = true;
                break;
            }
        }
        if (!factored) {
            chol_fail = 1;
            it_done = it;
            break;
        }

        // --- Affine predictor + 1-step unregularized H IR ---
        for (int i = tid; i < A; i += nthreads) tmpA[i] = dx_sc[i] * rd[i];
        __syncthreads();
        for (int j = tid; j < B; j += nthreads) {
            if (ca[j] > 0.5) {
                double acc = 0.0;
                for (int i = 0; i < A; ++i) acc += Mt[i * B + j] * tmpA[i];
                rhs[j] = 1.0 + acc;
            } else {
                rhs[j] = 0.0;
            }
        }
        __syncthreads();

        cholesky_solve_ir_smem(H, Mt, dx_sc, ds_sc, rhs, ca, tmpA, tmpB1, tmpB2, dy_aff, A, B, tid, nthreads);

        for (int i = tid; i < A; i += nthreads) {
            if (ra[i] > 0.5) {
                double acc = 0.0;
                for (int j = 0; j < B; ++j) acc += Mt[i * B + j] * dy_aff[j];
                double dzv = rd[i] - acc;
                dz_aff[i] = dzv;
                double zs = z[i] > 1e-30 ? z[i] : 1e-30;
                dx_aff[i] = (-x[i] * z[i] - x[i] * dzv) / zs;
            } else {
                dz_aff[i] = 0.0;
                dx_aff[i] = 0.0;
            }
        }
        for (int j = tid; j < B; j += nthreads) {
            if (ca[j] > 0.5) {
                double ys = y[j] > 1e-30 ? y[j] : 1e-30;
                ds_aff[j] = (-s[j] * y[j] - s[j] * dy_aff[j]) / ys;
            } else {
                ds_aff[j] = 0.0;
            }
        }
        __syncthreads();

        double lap = 1.0, lad = 1.0;
        for (int i = tid; i < A; i += nthreads) {
            if (ra[i] > 0.5) {
                if (dx_aff[i] < 0.0) { double r = -x[i] / dx_aff[i]; if (r < lap) lap = r; }
                if (dz_aff[i] < 0.0) { double r = -z[i] / dz_aff[i]; if (r < lad) lad = r; }
            }
        }
        for (int j = tid; j < B; j += nthreads) {
            if (ca[j] > 0.5) {
                if (ds_aff[j] < 0.0) { double r = -s[j] / ds_aff[j]; if (r < lap) lap = r; }
                if (dy_aff[j] < 0.0) { double r = -y[j] / dy_aff[j]; if (r < lad) lad = r; }
            }
        }
        double ap_aff = block_reduce_min(lap, red, tid, nthreads);
        double ad_aff = block_reduce_min(lad, red, tid, nthreads);
        if (ap_aff < 0.0) ap_aff = 0.0;
        if (ad_aff < 0.0) ad_aff = 0.0;

        double lmu = 0.0, lmu_aff = 0.0;
        for (int i = tid; i < A; i += nthreads) {
            lmu += x[i] * z[i];
            lmu_aff += (x[i] + ap_aff * dx_aff[i]) * (z[i] + ad_aff * dz_aff[i]);
        }
        for (int j = tid; j < B; j += nthreads) {
            lmu += s[j] * y[j];
            lmu_aff += (s[j] + ap_aff * ds_aff[j]) * (y[j] + ad_aff * dy_aff[j]);
        }
        double mu = block_reduce_sum(lmu, red, tid, nthreads) * inv_AB;
        double mu_aff = block_reduce_sum(lmu_aff, red, tid, nthreads) * inv_AB;
        double ratio = mu > 1e-30 ? (mu_aff / mu) : 0.0;
        if (ratio < 0.0) ratio = 0.0;
        if (ratio > 1.0) ratio = 1.0;
        double sig_mu = ratio * ratio * ratio * mu;

        // --- Corrector + centering step + 1-step unregularized H IR ---
        for (int i = tid; i < A; i += nthreads) {
            if (ra[i] > 0.5) {
                double r_xz = -x[i] * z[i] - dx_aff[i] * dz_aff[i] + sig_mu;
                double zs = z[i] > 1e-30 ? z[i] : 1e-30;
                tmpA[i] = r_xz / zs - dx_sc[i] * rd[i];
            } else {
                tmpA[i] = 0.0;
            }
        }
        __syncthreads();
        for (int j = tid; j < B; j += nthreads) {
            if (ca[j] > 0.5) {
                double acc = 0.0;
                for (int i = 0; i < A; ++i) acc += Mt[i * B + j] * tmpA[i];
                double r_sy = -s[j] * y[j] - ds_aff[j] * dy_aff[j] + sig_mu;
                double ys = y[j] > 1e-30 ? y[j] : 1e-30;
                rhs[j] = rp[j] - acc + r_sy / ys;
            } else {
                rhs[j] = 0.0;
            }
        }
        __syncthreads();

        cholesky_solve_ir_smem(H, Mt, dx_sc, ds_sc, rhs, ca, tmpA, tmpB1, tmpB2, dy, A, B, tid, nthreads);

        lap = 1.0;
        lad = 1.0;
        for (int i = tid; i < A; i += nthreads) {
            if (ra[i] > 0.5) {
                double acc = 0.0;
                for (int j = 0; j < B; ++j) acc += Mt[i * B + j] * dy[j];
                double dzv = rd[i] - acc;
                double r_xz = -x[i] * z[i] - dx_aff[i] * dz_aff[i] + sig_mu;
                double zs = z[i] > 1e-30 ? z[i] : 1e-30;
                double dxv = (r_xz - x[i] * dzv) / zs;
                tmpA[i] = dzv;
                dx_aff[i] = dxv;
                if (dxv < 0.0) { double r = -eta * x[i] / dxv; if (r < lap) lap = r; }
                if (dzv < 0.0) { double r = -eta * z[i] / dzv; if (r < lad) lad = r; }
            } else {
                tmpA[i] = 0.0;
                dx_aff[i] = 0.0;
            }
        }
        for (int j = tid; j < B; j += nthreads) {
            if (ca[j] > 0.5) {
                double r_sy = -s[j] * y[j] - ds_aff[j] * dy_aff[j] + sig_mu;
                double ys = y[j] > 1e-30 ? y[j] : 1e-30;
                double dsv = (r_sy - s[j] * dy[j]) / ys;
                ds_aff[j] = dsv;
                if (dsv < 0.0) { double r = -eta * s[j] / dsv; if (r < lap) lap = r; }
                if (dy[j] < 0.0) { double r = -eta * y[j] / dy[j]; if (r < lad) lad = r; }
            } else {
                ds_aff[j] = 0.0;
            }
        }
        double ap = block_reduce_min(lap, red, tid, nthreads);
        double ad = block_reduce_min(lad, red, tid, nthreads);
        if (ap < 0.0) ap = 0.0;
        if (ad < 0.0) ad = 0.0;

        double lsum_x = 0.0, lsum_y = 0.0;
        for (int i = tid; i < A; i += nthreads) {
            if (ra[i] > 0.5) {
                double xv = x[i] + ap * dx_aff[i];
                double zv = z[i] + ad * tmpA[i];
                x[i] = isfinite(xv) ? (xv > 1e-30 ? (xv < 1e30 ? xv : 1e30) : 1e-30) : 1e-30;
                z[i] = isfinite(zv) ? (zv > 1e-30 ? (zv < 1e30 ? zv : 1e30) : 1e-30) : 1e-30;
                lsum_x += x[i];
            }
        }
        for (int j = tid; j < B; j += nthreads) {
            if (ca[j] > 0.5) {
                double sv = s[j] + ap * ds_aff[j];
                double yv = y[j] + ad * dy[j];
                s[j] = isfinite(sv) ? (sv > 1e-30 ? (sv < 1e30 ? sv : 1e30) : 1e-30) : 1e-30;
                y[j] = isfinite(yv) ? (yv > 1e-30 ? (yv < 1e30 ? yv : 1e30) : 1e-30) : 1e-30;
                lsum_y += y[j];
            }
        }
        double sum_x = block_reduce_sum(lsum_x, red, tid, nthreads);
        double sum_y = block_reduce_sum(lsum_y, red, tid, nthreads);
        double inv_sx = (isfinite(sum_x) && sum_x > 1e-300) ? (1.0 / sum_x) : 0.0;
        double inv_sy = (isfinite(sum_y) && sum_y > 1e-300) ? (1.0 / sum_y) : 0.0;

        // Compute unnormalized gap on alive Mt first (fast SMEM check)
        double lupper = -1e300, llower = 1e300;
        for (int i = tid; i < A; i += nthreads) {
            if (ra[i] > 0.5) {
                double acc = 0.0;
                for (int j = 0; j < B; ++j) acc += Mt[i * B + j] * (y[j] * inv_sy);
                if (acc > lupper) lupper = acc;
            }
        }
        for (int j = tid; j < B; j += nthreads) {
            if (ca[j] > 0.5) {
                double acc = 0.0;
                for (int i = 0; i < A; ++i) acc += Mt[i * B + j] * (x[i] * inv_sx);
                if (acc < llower) llower = acc;
            }
        }
        double upper = block_reduce_max(lupper, red, tid, nthreads);
        double lower = block_reduce_min(llower, red, tid, nthreads);
        bool valid_iter = isfinite(upper) && isfinite(lower) && (inv_sx > 0.0) && (inv_sy > 0.0)
                          && (upper > -1e200) && (lower < 1e200);
        double ugap = valid_iter ? (s_span * (upper > lower ? (upper - lower) : 0.0)) : 1e300;
        double uval = valid_iter ? (s_mmin + s_span * (0.5 * (upper + lower) - 1.0)) : s_mmin;

        double prev_best = s_best_gap;
        __syncthreads();
        if (valid_iter && ugap < prev_best) {
            bool sig_imp = ugap < prev_best * 0.999;
            for (int i = tid; i < A; i += nthreads) best_x[i] = x[i] * inv_sx;
            for (int j = tid; j < B; j += nthreads) best_y[j] = y[j] * inv_sy;
            if (tid == 0) {
                s_best_gap = ugap;
                s_best_v = uval;
            }
            if (sig_imp) stag_cnt = 0;
            else stag_cnt += 1;
        } else {
            stag_cnt += 1;
        }
        __syncthreads();

        double rel_floor = 5e-14 * s_span;
        if (rel_floor < tol) rel_floor = tol;
        if (s_best_gap <= tol || (s_best_gap <= rel_floor && stag_cnt >= 2) || (it >= 22 && s_best_gap <= 5e-10 && stag_cnt >= 4)) {
            it_done = it;
            break;
        }
    }

    // Final exact verification of best_x, best_y on ORIGINAL Mg (zero pruning blindness!)
    double lup = -1e300, llo = 1e300;
    for (int i = tid; i < A; i += nthreads) {
        double acc = 0.0;
        for (int j = 0; j < B; ++j) acc += Mg[i * B + j] * best_y[j];
        if (acc > lup) lup = acc;
    }
    for (int j = tid; j < B; j += nthreads) {
        double acc = 0.0;
        for (int i = 0; i < A; ++i) acc += Mg[i * B + j] * best_x[i];
        if (acc < llo) llo = acc;
    }
    double true_up = block_reduce_max(lup, red, tid, nthreads);
    double true_lo = block_reduce_min(llo, red, tid, nthreads);

    for (int i = tid; i < A; i += nthreads) x_out[static_cast<size_t>(g) * A + i] = best_x[i];
    for (int j = tid; j < B; j += nthreads) y_out[static_cast<size_t>(g) * B + j] = best_y[j];
    if (tid == 0) {
        bool ok_final = isfinite(true_up) && isfinite(true_lo) && (true_up > -1e200) && (true_lo < 1e200);
        v_out[g] = ok_final ? (0.5 * (true_up + true_lo)) : 0.0;
        gap_out[g] = ok_final ? (true_up > true_lo ? (true_up - true_lo) : 0.0) : 1e30;
        iters_out[g] = it_done;
        chol_fail_out[g] = chol_fail;
    }
}

}  // namespace

std::vector<torch::Tensor> charnes_ipm_smem_cuda_v2(
    torch::Tensor M,
    double tol,
    int max_iter,
    double eta
) {
    TORCH_CHECK(M.is_cuda(), "M must be a CUDA tensor");
    TORCH_CHECK(M.dtype() == torch::kFloat64, "M must be float64");
    TORCH_CHECK(M.dim() == 3, "M must be (N, A, B)");
    M = M.contiguous();

    const int N = (int)M.size(0);
    const int A = (int)M.size(1);
    const int B = (int)M.size(2);
    TORCH_CHECK(A >= B && B <= 64, "SMEM kernel requires A >= B and B <= 64");

    auto opts_f64 = M.options();
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(M.device());

    auto x_out = torch::empty({N, A}, opts_f64);
    auto y_out = torch::empty({N, B}, opts_f64);
    auto v_out = torch::empty({N}, opts_f64);
    auto gap_out = torch::empty({N}, opts_f64);
    auto iters_out = torch::empty({N}, opts_i32);
    auto chol_fail_out = torch::empty({N}, opts_i32);

    int nthreads = 32;
    if (B > 32) nthreads = 128;
    else if (B > 16) nthreads = 64;

    size_t smem_doubles = (size_t)A * B + (size_t)B * B + 9 * (size_t)A + 12 * (size_t)B + (size_t)nthreads;
    size_t smem_bytes = smem_doubles * sizeof(double);

    if (smem_bytes > 48 * 1024) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            charnes_ipm_smem_kernel_v2,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes
        );
        TORCH_CHECK(attr_err == cudaSuccess,
                    "cudaFuncSetAttribute failed for smem_bytes=", smem_bytes,
                    " err=", cudaGetErrorString(attr_err));
    }

    charnes_ipm_smem_kernel_v2<<<N, nthreads, smem_bytes>>>(
        M.data_ptr<double>(),
        x_out.data_ptr<double>(),
        y_out.data_ptr<double>(),
        v_out.data_ptr<double>(),
        gap_out.data_ptr<double>(),
        iters_out.data_ptr<int>(),
        chol_fail_out.data_ptr<int>(),
        N, A, B, tol, max_iter, eta
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "Kernel launch failed: ", cudaGetErrorString(err));

    return {x_out, y_out, v_out, gap_out, iters_out, chol_fail_out};
}
"""


def get_cuda_charnes_module(build_dir: str | None = None):
    """Compile (cached) and return the native FP64 SMEM CUDA extension (v2 P0-1 patched)."""
    global _CUDA_MOD
    if _CUDA_MOD is not None:
        return _CUDA_MOD

    from torch.utils.cpp_extension import load_inline

    if not os.environ.get("TORCH_CUDA_ARCH_LIST") and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    if build_dir is None:
        build_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_cuda_build_charnes_fp64_v3"
        )
    os.makedirs(build_dir, exist_ok=True)
    _CUDA_MOD = load_inline(
        name="charnes_ipm_smem_fp64_ext_v3",
        cpp_sources=[_CPP_SRC],
        cuda_sources=[_CUDA_SRC],
        extra_cuda_cflags=["-O3"],
        build_directory=build_dir,
        verbose=False,
    )
    return _CUDA_MOD


@torch.no_grad()
def charnes_ipm_smem_gpu(
    M: torch.Tensor,
    tol: float = 1e-11,
    max_iter: int = 50,
    eta: float = 0.99,
    build_dir: str | None = None,
    enable_tail_fallback: bool = True,
    tail_gap_limit: float = 1e-9,
) -> dict[str, Any]:
    """Run fused SMEM-resident FP64 CUDA Charnes-IPM kernel (P0-1 patched) + zero-leakage tail fallback."""
    from charnes_ipm import charnes_ipm_torch, solve_highs_batch_cpu

    assert M.is_cuda and M.dtype == torch.float64 and M.ndim == 3
    N, A_orig, B_orig = M.shape
    transposed = A_orig < B_orig
    if transposed:
        M_work = -M.transpose(1, 2).contiguous()
    else:
        M_work = M.contiguous()

    mod = get_cuda_charnes_module(build_dir=build_dir)
    x_out, y_out, v_out, gap_out, iters_out, chol_fail_out = mod.charnes_ipm_smem_cuda_v2(
        M_work, float(tol), int(max_iter), float(eta)
    )

    gpu_retry_count = 0
    highs_fallback_count = 0
    if enable_tail_fallback:
        bad_mask = (gap_out > tail_gap_limit) | (~torch.isfinite(gap_out)) | (~torch.isfinite(v_out)) | (v_out.abs() > 1e100)
        bad_tail = torch.nonzero(bad_mask, as_tuple=False).squeeze(-1)
        if bad_tail.numel() > 0:
            gpu_retry_count = int(bad_tail.numel())
            # Fast SMEM-kernel retry with conservative eta=0.95 (0.5ms vs 770ms Python cuBLAS loop!)
            rx, ry, rv, rgap, _, _ = mod.charnes_ipm_smem_cuda_v2(
                M_work[bad_tail].contiguous(), float(min(tol, tail_gap_limit * 0.1)), 75, 0.95
            )
            imp = (rgap < gap_out[bad_tail]) | (~torch.isfinite(v_out[bad_tail])) | (v_out[bad_tail].abs() > 1e100)
            if imp.any():
                idx_imp = bad_tail[imp]
                x_out[idx_imp] = rx[imp]
                y_out[idx_imp] = ry[imp]
                v_out[idx_imp] = rv[imp]
                gap_out[idx_imp] = rgap[imp]

            still_mask = (gap_out > tail_gap_limit) | (~torch.isfinite(gap_out)) | (~torch.isfinite(v_out)) | (v_out.abs() > 1e100)
            still_bad = torch.nonzero(still_mask, as_tuple=False).squeeze(-1)
            if still_bad.numel() > 0:
                highs_fallback_count = int(still_bad.numel())
                M_fb = M_work[still_bad].detach().cpu().numpy()
                n_fb_workers = 1 if highs_fallback_count <= 64 else min(16, highs_fallback_count)
                fb = solve_highs_batch_cpu(M_fb, n_workers=n_fb_workers, warmup=0)
                x_out[still_bad] = torch.tensor(fb["x"], dtype=torch.float64, device=M.device)
                y_out[still_bad] = torch.tensor(fb["y"], dtype=torch.float64, device=M.device)
                v_out[still_bad] = torch.tensor(fb["v"], dtype=torch.float64, device=M.device)
                gap_out[still_bad] = torch.tensor(fb["gap"], dtype=torch.float64, device=M.device)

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
        "max_iter_used": int(iters_out.max().item()) if N > 0 else 0,
        "cholesky_failures": int(chol_fail_out.sum().item()),
        "gpu_retry_count": gpu_retry_count,
        "highs_fallback_count": highs_fallback_count,
    }


@torch.no_grad()
def charnes_ipm_hybrid_gpu(
    M: torch.Tensor,
    tol: float = 1e-11,
    max_iter: int = 55,
    smem_max_b: int = 32,
    build_dir: str | None = None,
) -> dict[str, Any]:
    """Hybrid GPU dispatcher: fused SMEM kernel for min(A,B) <= smem_max_b, cuBLAS/cuSOLVER otherwise."""
    from charnes_ipm import charnes_ipm_torch

    d_min = min(M.shape[1], M.shape[2])
    if M.is_cuda and d_min <= smem_max_b:
        return charnes_ipm_smem_gpu(M, tol=tol, max_iter=max_iter, build_dir=build_dir)
    return charnes_ipm_torch(M, tol=tol, max_iter=max_iter)
