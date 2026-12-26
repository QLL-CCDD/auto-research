/*
 * dualtree_cuda.cu — GPU-Native Matrix-Free Compact Local-Bin Tree-Factor Dual Decomposition
 * & Batched Branch-and-Bound CUDA Kernels for AR105-11 (DualTree-GPU, P0-1..P0-5 upgraded).
 *
 * Key Architectural Properties (absorbing External Review #79 P0-1, P0-2, P0-3, P0-5):
 *   1. [P0-1] Strict IEEE-754 compliance (NO --use_fast_math, --fmad=false, allow_tf32=False).
 *      Inner MPLP runs in fast FP32 (or FP64 for A100/parity audit); EVERY pruning/certification
 *      bound is recomputed NON-INCREMENTALLY from scratch in FP64 with hardware IEEE-754
 *      outward rounding (__dadd_ru). Zero incremental drift can ever break soundness.
 *   2. [P0-2] Lossless Compact Local-Bin Dual Reparameterization (lambda_{t,j,r}):
 *      Each tree-feature edge e=(t,j) only stores R_e = k_{t,j} + 1 (~2-4) local-bin dual
 *      variables lambda_{e,r} instead of K_j (~50-256) global-interval messages.
 *        g_compact(lambda) = sum_t max_l (w_{t,l} + sum_{e of t} max_{r in I_loc} (-lambda_{e,r}))
 *                          + sum_j max_{k in [L_j,U_j]} sum_{e in E(j)} lambda_{e, bin_e(k)}
 *      Algebraically 100% equivalent to Exact TF-LP, ZERO zero-sum constraint (eps_res == 0),
 *      4x-50x lower VRAM, and eliminates the O(m_t K_j) inner loop.
 *      Supports arbitrary depth via W = ceil(max_leaves / 64) uint64 words (d<=6 -> 1, d=7 -> 2, d=8 -> 4).
 *   3. [P0-3] Supports both Hard GS-MPLP and Annealed Soft-MPLP (log-sum-exp tau > 0) for
 *      escaping non-smooth cyclic fixed points, always certified via hard g_compact_fp64_ru.
 *   4. [P0-5] Supports packed multi-query batching (Q=1..100+) and outputs per-feature
 *      disagreement scores for top-level 2^p multi-way expansion (breaking N=1 GPU starvation).
 */

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

static_assert(sizeof(unsigned long long) == 8, "64-bit unsigned long long required");
static_assert(sizeof(long long) == 8, "64-bit long long required");

namespace {

constexpr int BLOCK_SIZE = 128;
constexpr int MAX_REG_CLASSES = 64;
constexpr int MAX_REG_BINS = 64;

template <typename T>
__device__ __forceinline__ T neg_inf();

template <>
__device__ __forceinline__ float neg_inf<float>() { return -1e30f; }

template <>
__device__ __forceinline__ double neg_inf<double>() { return -1e300; }

template <typename T>
__device__ __forceinline__ T lse_pair(T a, T b, T inv_tau, T tau) {
    if (a <= neg_inf<T>() * (T)0.5) return b;
    if (b <= neg_inf<T>() * (T)0.5) return a;
    T m = a > b ? a : b;
    T d = a > b ? (b - a) : (a - b);
    return m + tau * (T)log1p((double)exp((double)(d * inv_tau)));
}

// ============================================================================
// Kernel 0: Directed Rounding Hardware Self-Test
// ============================================================================
__global__ void test_directed_rounding_kernel(double* out_results) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        double one = 1.0;
        double tiny = 1e-30;
        double up = __dadd_ru(one, tiny);
        double dn = __dadd_rd(one, -tiny);
        double exact_ru = __dadd_ru(1.0, 2.0);
        out_results[0] = (up > one) ? 1.0 : 0.0;
        out_results[1] = (dn < one) ? 1.0 : 0.0;
        out_results[2] = exact_ru;
    }
}

// ============================================================================
// Kernel 1: Initialize phi (per class) and S (per leaf) from compact lambda
// 1 block per B&B node b
// ============================================================================
template <typename scalar_t>
__global__ void init_scores_compact_kernel(
    const int B,
    const int D_max, const int T_max, const int R_stride, const int C_max,
    const int max_leaves, const int n_words,
    const int32_t* __restrict__ q_T,
    const int32_t* __restrict__ q_n_edges,
    const int32_t* __restrict__ q_tree_off,
    const int32_t* __restrict__ q_edge_off,
    const int32_t* __restrict__ q_class_off,
    const double*  __restrict__ leaf_weights_all,
    const int32_t* __restrict__ tree_edge_start,
    const int32_t* __restrict__ tree_edge_end,
    const int32_t* __restrict__ tree_edges_all,
    const int32_t* __restrict__ edge_feat_all,
    const int32_t* __restrict__ edge_m_global,
    const int32_t* __restrict__ edge_r_start,
    const int32_t* __restrict__ edge_class_start,
    const int32_t* __restrict__ edge_class_end,
    const int16_t* __restrict__ bin_of_k_all,
    const int32_t* __restrict__ class_r_lo_all,
    const int32_t* __restrict__ class_r_hi_all,
    const int16_t* __restrict__ leaf_class_all,
    // Dynamic state
    const int32_t* __restrict__ node_qid,
    const int32_t* __restrict__ node_box_lo,
    const int32_t* __restrict__ node_box_hi,
    const int64_t* __restrict__ node_leaf_mask,
    const scalar_t* __restrict__ node_lam,
    scalar_t* __restrict__ node_phi,
    scalar_t* __restrict__ node_S,
    const double tau
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int q = node_qid[b];
    const int T = q_T[q];
    const int n_edges = q_n_edges[q];
    const int t_off = q_tree_off[q];
    const int e_off = q_edge_off[q];
    const int c_off = q_class_off[q];

    const int32_t* box_lo = node_box_lo + (int64_t)b * D_max;
    const int32_t* box_hi = node_box_hi + (int64_t)b * D_max;
    const scalar_t* lam_ptr = node_lam + (int64_t)b * R_stride;
    scalar_t* phi_ptr = node_phi + (int64_t)b * C_max;
    scalar_t* S_ptr = node_S + (int64_t)b * T_max * max_leaves;
    const uint64_t* lmask_base = reinterpret_cast<const uint64_t*>(
        node_leaf_mask + (int64_t)b * T_max * n_words);

    const bool soft = (tau > 0.0);
    const scalar_t tau_t = (scalar_t)tau;
    const scalar_t inv_tau = soft ? (scalar_t)(1.0 / tau) : (scalar_t)0;

    // Step A: compute phi[b, c_loc] = max_{r in [max(cr_lo, r_lo), min(cr_hi, r_hi)]} (-lambda[e, r])
    for (int e_loc = threadIdx.x; e_loc < n_edges; e_loc += blockDim.x) {
        const int e_glob = e_off + e_loc;
        const int j = edge_feat_all[e_glob];
        const int L = box_lo[j];
        const int U = box_hi[j];
        const int mg = edge_m_global[e_glob];
        const int r_lo_box = (int)bin_of_k_all[mg + L];
        const int r_hi_box = (int)bin_of_k_all[mg + U];
        const int r_s = edge_r_start[e_glob];
        const int c0 = edge_class_start[e_glob];
        const int c1 = edge_class_end[e_glob];

        for (int c_loc = c0; c_loc < c1; ++c_loc) {
            const int cg = c_off + c_loc;
            int rl = class_r_lo_all[cg]; if (rl < r_lo_box) rl = r_lo_box;
            int rh = class_r_hi_all[cg]; if (rh > r_hi_box) rh = r_hi_box;
            scalar_t val = neg_inf<scalar_t>();
            if (rl <= rh) {
                if (!soft) {
                    for (int r = rl; r <= rh; ++r) {
                        scalar_t v = -lam_ptr[r_s + r];
                        if (v > val) val = v;
                    }
                } else {
                    scalar_t mx = neg_inf<scalar_t>();
                    for (int r = rl; r <= rh; ++r) {
                        scalar_t v = -lam_ptr[r_s + r];
                        if (v > mx) mx = v;
                    }
                    double se = 0.0;
                    for (int r = rl; r <= rh; ++r) {
                        se += exp((double)((-lam_ptr[r_s + r]) - mx) * (double)inv_tau);
                    }
                    val = mx + tau_t * (scalar_t)log(se);
                }
            }
            phi_ptr[c_loc] = val;
        }
    }
    __syncthreads();

    // Step B: S[b, t, l] = w[t, l] + sum_{e of t} phi[b, class(e, l)]
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const int t_glob = t_off + t;
        const int te0 = tree_edge_start[t_glob];
        const int te1 = tree_edge_end[t_glob];
        const double* w_ptr = leaf_weights_all + (int64_t)t_glob * max_leaves;
        scalar_t* St_ptr = S_ptr + (int64_t)t * max_leaves;
        const uint64_t* tmask = lmask_base + (int64_t)t * n_words;

        for (int w = 0; w < n_words; ++w) {
            uint64_t bits = tmask[w];
            while (bits) {
                int bit = __ffsll((long long)bits) - 1;
                bits &= (bits - 1ULL);
                int l = (w << 6) + bit;
                scalar_t acc = (scalar_t)w_ptr[l];
                for (int te = te0; te < te1; ++te) {
                    int e_glob = tree_edges_all[te];
                    int c0 = edge_class_start[e_glob];
                    int lc = (int)leaf_class_all[(int64_t)e_glob * max_leaves + l];
                    acc += phi_ptr[c0 + lc];
                }
                St_ptr[l] = acc;
            }
        }
    }
}

// ============================================================================
// Kernel 2: Fused Compact Local-Bin Gauss-Seidel MPLP (Hard or Soft)
// 1 block per B&B node b; loops over n_sweeps x D features in ONE kernel launch!
// ============================================================================
template <typename scalar_t>
__global__ void gs_mplp_compact_kernel(
    const int B,
    const int n_sweeps,
    const double tau, // <= 0 for Hard GS-MPLP, > 0 for Soft-MPLP
    const int D_max, const int T_max, const int R_stride, const int C_max,
    const int max_leaves, const int n_words,
    const int max_R_edge,
    const int64_t scratch_stride, // >= max_j(deg_j * max_R_edge + K_j)
    const int32_t* __restrict__ q_D,
    const int32_t* __restrict__ q_feat_off,
    const int32_t* __restrict__ q_class_off,
    const int32_t* __restrict__ feat_edge_start,
    const int32_t* __restrict__ feat_edge_end,
    const int32_t* __restrict__ edge_tree_all,
    const int32_t* __restrict__ edge_m_global,
    const int32_t* __restrict__ edge_r_start,
    const int32_t* __restrict__ edge_r_end,
    const int32_t* __restrict__ edge_class_start,
    const int32_t* __restrict__ edge_class_end,
    const int16_t* __restrict__ bin_of_k_all,
    const int32_t* __restrict__ class_r_lo_all,
    const int32_t* __restrict__ class_r_hi_all,
    const int16_t* __restrict__ leaf_class_all,
    // Dynamic state
    const int32_t* __restrict__ node_qid,
    const int32_t* __restrict__ node_box_lo,
    const int32_t* __restrict__ node_box_hi,
    const int64_t* __restrict__ node_leaf_mask,
    scalar_t* __restrict__ node_lam,
    scalar_t* __restrict__ node_phi,
    scalar_t* __restrict__ node_S,
    scalar_t* __restrict__ scratch
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int q = node_qid[b];
    const int D = q_D[q];
    const int f_off = q_feat_off[q];
    const int c_off = q_class_off[q];

    const int32_t* box_lo = node_box_lo + (int64_t)b * D_max;
    const int32_t* box_hi = node_box_hi + (int64_t)b * D_max;
    const uint64_t* lmask_base = reinterpret_cast<const uint64_t*>(
        node_leaf_mask + (int64_t)b * T_max * n_words);
    scalar_t* lam_ptr = node_lam + (int64_t)b * R_stride;
    scalar_t* phi_ptr = node_phi + (int64_t)b * C_max;
    scalar_t* S_ptr = node_S + (int64_t)b * T_max * max_leaves;
    scalar_t* b_scratch = scratch + (int64_t)b * scratch_stride;

    const bool soft = (tau > 0.0);
    const scalar_t tau_t = (scalar_t)tau;
    const scalar_t inv_tau = soft ? (scalar_t)(1.0 / tau) : (scalar_t)0;

    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
        const bool rev = (sweep & 1) != 0;
        for (int step_j = 0; step_j < D; ++step_j) {
            const int j = rev ? (D - 1 - step_j) : step_j;
            const int L = box_lo[j];
            const int U = box_hi[j];
            if (L >= U) continue;

            const int f_glob = f_off + j;
            const int e0 = feat_edge_start[f_glob];
            const int e1 = feat_edge_end[f_glob];
            const int deg = e1 - e0;
            if (deg <= 1) continue;

            const int len_k = U - L + 1;
            // Compact scratch layout:
            //   mu_buf:    [0 .. deg * max_R_edge - 1]
            //   mubar_buf: [deg * max_R_edge .. deg * max_R_edge + len_k - 1]
            scalar_t* mu_buf = b_scratch;
            scalar_t* mubar_buf = b_scratch + (int64_t)deg * max_R_edge;

            // Phase 1: parallel over trees idx=0..deg-1 -> compute local-bin marginals mu[idx, r]
            // ZERO loop over K_j! Only loops over active leaves + R_e (~2-4) local bins!
            for (int idx = threadIdx.x; idx < deg; idx += blockDim.x) {
                const int e_glob = e0 + idx;
                const int t = edge_tree_all[e_glob];
                const int mg = edge_m_global[e_glob];
                const int r_lo_box = (int)bin_of_k_all[mg + L];
                const int r_hi_box = (int)bin_of_k_all[mg + U];
                const int c0 = edge_class_start[e_glob];
                const int c1 = edge_class_end[e_glob];
                const int nc = c1 - c0;

                const uint64_t* tmask = lmask_base + (int64_t)t * n_words;
                const scalar_t* St_ptr = S_ptr + (int64_t)t * max_leaves;
                const int16_t* lclass = leaf_class_all + (int64_t)e_glob * max_leaves;
                scalar_t* my_mu = mu_buf + (int64_t)idx * max_R_edge;

                if (nc <= MAX_REG_CLASSES) {
                    scalar_t cval[MAX_REG_CLASSES];
                    for (int lc = 0; lc < nc; ++lc) cval[lc] = neg_inf<scalar_t>();

                    for (int w = 0; w < n_words; ++w) {
                        uint64_t bits = tmask[w];
                        while (bits) {
                            int bit = __ffsll((long long)bits) - 1;
                            bits &= (bits - 1ULL);
                            int l = (w << 6) + bit;
                            int lc = (int)lclass[l];
                            scalar_t r_val = St_ptr[l] - phi_ptr[c0 + lc];
                            if (!soft) {
                                if (r_val > cval[lc]) cval[lc] = r_val;
                            } else {
                                cval[lc] = lse_pair(cval[lc], r_val, inv_tau, tau_t);
                            }
                        }
                    }

                    for (int r = r_lo_box; r <= r_hi_box; ++r) {
                        scalar_t acc = neg_inf<scalar_t>();
                        for (int lc = 0; lc < nc; ++lc) {
                            const int cg = c_off + c0 + lc;
                            if (class_r_lo_all[cg] <= r && r <= class_r_hi_all[cg]) {
                                if (!soft) {
                                    if (cval[lc] > acc) acc = cval[lc];
                                } else {
                                    acc = lse_pair(acc, cval[lc], inv_tau, tau_t);
                                }
                            }
                        }
                        my_mu[r] = acc;
                    }
                } else {
                    for (int r = r_lo_box; r <= r_hi_box; ++r) my_mu[r] = neg_inf<scalar_t>();
                    for (int w = 0; w < n_words; ++w) {
                        uint64_t bits = tmask[w];
                        while (bits) {
                            int bit = __ffsll((long long)bits) - 1;
                            bits &= (bits - 1ULL);
                            int l = (w << 6) + bit;
                            int lc = (int)lclass[l];
                            const int cg = c_off + c0 + lc;
                            int rl = class_r_lo_all[cg]; if (rl < r_lo_box) rl = r_lo_box;
                            int rh = class_r_hi_all[cg]; if (rh > r_hi_box) rh = r_hi_box;
                            scalar_t r_val = St_ptr[l] - phi_ptr[c0 + lc];
                            for (int r = rl; r <= rh; ++r) {
                                if (!soft) {
                                    if (r_val > my_mu[r]) my_mu[r] = r_val;
                                } else {
                                    my_mu[r] = lse_pair(my_mu[r], r_val, inv_tau, tau_t);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();

            // Phase 2: parallel over k_rel = 0..len_k-1 -> mubar[k_rel] = (1/deg) sum_e mu[e, bin_e(k)]
            const double inv_deg = 1.0 / (double)deg;
            for (int k_rel = threadIdx.x; k_rel < len_k; k_rel += blockDim.x) {
                const int k = L + k_rel;
                double sum_k = 0.0;
                for (int idx = 0; idx < deg; ++idx) {
                    const int e_glob = e0 + idx;
                    const int r = (int)bin_of_k_all[edge_m_global[e_glob] + k];
                    sum_k += (double)mu_buf[(int64_t)idx * max_R_edge + r];
                }
                mubar_buf[k_rel] = (scalar_t)(sum_k * inv_deg);
            }
            __syncthreads();

            // Phase 3: parallel over trees idx=0..deg-1 -> update compact lambda[e, r], phi[e, c], S[t, l]
            for (int idx = threadIdx.x; idx < deg; idx += blockDim.x) {
                const int e_glob = e0 + idx;
                const int t = edge_tree_all[e_glob];
                const int mg = edge_m_global[e_glob];
                const int r_s = edge_r_start[e_glob];
                const int r_lo_box = (int)bin_of_k_all[mg + L];
                const int r_hi_box = (int)bin_of_k_all[mg + U];
                const int c0 = edge_class_start[e_glob];
                const int c1 = edge_class_end[e_glob];
                const int nc = c1 - c0;
                const scalar_t* my_mu = mu_buf + (int64_t)idx * max_R_edge;

                // Aggregate max_bar[r] = max_{k in [L,U]: bin_e(k)==r} mubar[k-L]
                // Single pass over k_rel, writing to small register array!
                const int n_act_r = r_hi_box - r_lo_box + 1;
                if (n_act_r <= MAX_REG_BINS) {
                    scalar_t mbar[MAX_REG_BINS];
                    int cnt_r[MAX_REG_BINS];
                    for (int dr = 0; dr < n_act_r; ++dr) { mbar[dr] = neg_inf<scalar_t>(); cnt_r[dr] = 0; }
                    for (int k_rel = 0; k_rel < len_k; ++k_rel) {
                        const int dr = (int)bin_of_k_all[mg + L + k_rel] - r_lo_box;
                        const scalar_t mb = mubar_buf[k_rel];
                        if (!soft) {
                            if (mb > mbar[dr]) mbar[dr] = mb;
                        } else {
                            mbar[dr] = lse_pair(mbar[dr], mb, inv_tau, tau_t);
                            cnt_r[dr] += 1;
                        }
                    }
                    for (int dr = 0; dr < n_act_r; ++dr) {
                        const int r = r_lo_box + dr;
                        scalar_t mb_eff = mbar[dr];
                        if (soft && cnt_r[dr] > 1) {
                            mb_eff -= tau_t * (scalar_t)log((double)cnt_r[dr]);
                        }
                        lam_ptr[r_s + r] = my_mu[r] - mb_eff;
                    }
                } else {
                    for (int r = r_lo_box; r <= r_hi_box; ++r) lam_ptr[r_s + r] = neg_inf<scalar_t>();
                    for (int k_rel = 0; k_rel < len_k; ++k_rel) {
                        const int r = (int)bin_of_k_all[mg + L + k_rel];
                        const scalar_t mb = mubar_buf[k_rel];
                        if (mb > lam_ptr[r_s + r]) lam_ptr[r_s + r] = mb;
                    }
                    for (int r = r_lo_box; r <= r_hi_box; ++r) {
                        lam_ptr[r_s + r] = my_mu[r] - lam_ptr[r_s + r];
                    }
                }

                // Update phi[e, c] and S[t, l] over ONLY R_e (~2-4) local bins!
                const uint64_t* tmask = lmask_base + (int64_t)t * n_words;
                scalar_t* St_ptr = S_ptr + (int64_t)t * max_leaves;
                const int16_t* lclass = leaf_class_all + (int64_t)e_glob * max_leaves;

                if (nc <= MAX_REG_CLASSES) {
                    scalar_t delta_phi[MAX_REG_CLASSES];
                    for (int lc = 0; lc < nc; ++lc) {
                        const int cg = c_off + c0 + lc;
                        int rl = class_r_lo_all[cg]; if (rl < r_lo_box) rl = r_lo_box;
                        int rh = class_r_hi_all[cg]; if (rh > r_hi_box) rh = r_hi_box;
                        scalar_t new_p = neg_inf<scalar_t>();
                        if (rl <= rh) {
                            if (!soft) {
                                for (int r = rl; r <= rh; ++r) {
                                    scalar_t v = -lam_ptr[r_s + r];
                                    if (v > new_p) new_p = v;
                                }
                            } else {
                                scalar_t mx = neg_inf<scalar_t>();
                                for (int r = rl; r <= rh; ++r) {
                                    scalar_t v = -lam_ptr[r_s + r];
                                    if (v > mx) mx = v;
                                }
                                double se = 0.0;
                                for (int r = rl; r <= rh; ++r) {
                                    se += exp((double)((-lam_ptr[r_s + r]) - mx) * (double)inv_tau);
                                }
                                new_p = mx + tau_t * (scalar_t)log(se);
                            }
                        }
                        scalar_t old_p = phi_ptr[c0 + lc];
                        phi_ptr[c0 + lc] = new_p;
                        delta_phi[lc] = (rl <= rh) ? (new_p - old_p) : (scalar_t)0;
                    }
                    for (int w = 0; w < n_words; ++w) {
                        uint64_t bits = tmask[w];
                        while (bits) {
                            int bit = __ffsll((long long)bits) - 1;
                            bits &= (bits - 1ULL);
                            int l = (w << 6) + bit;
                            int lc = (int)lclass[l];
                            St_ptr[l] += delta_phi[lc];
                        }
                    }
                } else {
                    for (int lc = 0; lc < nc; ++lc) {
                        const int cg = c_off + c0 + lc;
                        int rl = class_r_lo_all[cg]; if (rl < r_lo_box) rl = r_lo_box;
                        int rh = class_r_hi_all[cg]; if (rh > r_hi_box) rh = r_hi_box;
                        scalar_t new_p = neg_inf<scalar_t>();
                        if (rl <= rh) {
                            for (int r = rl; r <= rh; ++r) {
                                scalar_t v = -lam_ptr[r_s + r];
                                if (v > new_p) new_p = v;
                            }
                        }
                        scalar_t old_p = phi_ptr[c0 + lc];
                        phi_ptr[c0 + lc] = new_p;
                        scalar_t dp = (rl <= rh) ? (new_p - old_p) : (scalar_t)0;
                        for (int w = 0; w < n_words; ++w) {
                            uint64_t bits = tmask[w];
                            while (bits) {
                                int bit = __ffsll((long long)bits) - 1;
                                bits &= (bits - 1ULL);
                                int l = (w << 6) + bit;
                                if ((int)lclass[l] == lc) St_ptr[l] += dp;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Kernel 2b: Damped Jacobi Parallel MPLP in Compact Local-Bin Form (Veto-1c)
// ============================================================================
template <typename scalar_t>
__global__ void jacobi_mplp_compact_step_kernel(
    const int B,
    const double damping,
    const int D_max, const int T_max, const int R_stride, const int C_max,
    const int max_leaves, const int n_words, const int max_R_edge, const int64_t scratch_stride,
    const int32_t* __restrict__ q_D,
    const int32_t* __restrict__ q_feat_off,
    const int32_t* __restrict__ q_class_off,
    const int32_t* __restrict__ feat_edge_start,
    const int32_t* __restrict__ feat_edge_end,
    const int32_t* __restrict__ edge_tree_all,
    const int32_t* __restrict__ edge_m_global,
    const int32_t* __restrict__ edge_r_start,
    const int32_t* __restrict__ edge_class_start,
    const int32_t* __restrict__ edge_class_end,
    const int16_t* __restrict__ bin_of_k_all,
    const int32_t* __restrict__ class_r_lo_all,
    const int32_t* __restrict__ class_r_hi_all,
    const int16_t* __restrict__ leaf_class_all,
    const int32_t* __restrict__ node_qid,
    const int32_t* __restrict__ node_box_lo,
    const int32_t* __restrict__ node_box_hi,
    const int64_t* __restrict__ node_leaf_mask,
    const scalar_t* __restrict__ node_phi,
    const scalar_t* __restrict__ node_S,
    scalar_t* __restrict__ node_lam,
    scalar_t* __restrict__ scratch
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int q = node_qid[b];
    const int D = q_D[q];
    const int f_off = q_feat_off[q];
    const int c_off = q_class_off[q];

    const int32_t* box_lo = node_box_lo + (int64_t)b * D_max;
    const int32_t* box_hi = node_box_hi + (int64_t)b * D_max;
    const uint64_t* lmask_base = reinterpret_cast<const uint64_t*>(
        node_leaf_mask + (int64_t)b * T_max * n_words);
    const scalar_t* phi_ptr = node_phi + (int64_t)b * C_max;
    const scalar_t* S_ptr = node_S + (int64_t)b * T_max * max_leaves;
    scalar_t* lam_ptr = node_lam + (int64_t)b * R_stride;
    scalar_t* b_scratch = scratch + (int64_t)b * scratch_stride;

    const scalar_t alpha = (scalar_t)damping;
    const scalar_t one_m_alpha = (scalar_t)(1.0 - damping);

    for (int j = 0; j < D; ++j) {
        const int L = box_lo[j];
        const int U = box_hi[j];
        if (L >= U) continue;
        const int f_glob = f_off + j;
        const int e0 = feat_edge_start[f_glob];
        const int e1 = feat_edge_end[f_glob];
        const int deg = e1 - e0;
        if (deg <= 1) continue;

        const int len_k = U - L + 1;
        scalar_t* mu_buf = b_scratch;
        scalar_t* mubar_buf = b_scratch + (int64_t)deg * max_R_edge;

        for (int idx = threadIdx.x; idx < deg; idx += blockDim.x) {
            const int e_glob = e0 + idx;
            const int t = edge_tree_all[e_glob];
            const int mg = edge_m_global[e_glob];
            const int r_lo_box = (int)bin_of_k_all[mg + L];
            const int r_hi_box = (int)bin_of_k_all[mg + U];
            const int c0 = edge_class_start[e_glob];
            const int c1 = edge_class_end[e_glob];
            const int nc = c1 - c0;
            const uint64_t* tmask = lmask_base + (int64_t)t * n_words;
            const scalar_t* St_ptr = S_ptr + (int64_t)t * max_leaves;
            const int16_t* lclass = leaf_class_all + (int64_t)e_glob * max_leaves;
            scalar_t* my_mu = mu_buf + (int64_t)idx * max_R_edge;

            if (nc <= MAX_REG_CLASSES) {
                scalar_t cval[MAX_REG_CLASSES];
                for (int lc = 0; lc < nc; ++lc) cval[lc] = neg_inf<scalar_t>();
                for (int w = 0; w < n_words; ++w) {
                    uint64_t bits = tmask[w];
                    while (bits) {
                        int bit = __ffsll((long long)bits) - 1;
                        bits &= (bits - 1ULL);
                        int l = (w << 6) + bit;
                        int lc = (int)lclass[l];
                        scalar_t r_val = St_ptr[l] - phi_ptr[c0 + lc];
                        if (r_val > cval[lc]) cval[lc] = r_val;
                    }
                }
                for (int r = r_lo_box; r <= r_hi_box; ++r) {
                    scalar_t acc = neg_inf<scalar_t>();
                    for (int lc = 0; lc < nc; ++lc) {
                        const int cg = c_off + c0 + lc;
                        if (class_r_lo_all[cg] <= r && r <= class_r_hi_all[cg]) {
                            if (cval[lc] > acc) acc = cval[lc];
                        }
                    }
                    my_mu[r] = acc;
                }
            }
        }
        __syncthreads();

        const double inv_deg = 1.0 / (double)deg;
        for (int k_rel = threadIdx.x; k_rel < len_k; k_rel += blockDim.x) {
            const int k = L + k_rel;
            double s = 0.0;
            for (int idx = 0; idx < deg; ++idx) {
                const int e_glob = e0 + idx;
                const int r = (int)bin_of_k_all[edge_m_global[e_glob] + k];
                s += (double)mu_buf[(int64_t)idx * max_R_edge + r];
            }
            mubar_buf[k_rel] = (scalar_t)(s * inv_deg);
        }
        __syncthreads();

        for (int idx = threadIdx.x; idx < deg; idx += blockDim.x) {
            const int e_glob = e0 + idx;
            const int mg = edge_m_global[e_glob];
            const int r_s = edge_r_start[e_glob];
            const int r_lo_box = (int)bin_of_k_all[mg + L];
            const int r_hi_box = (int)bin_of_k_all[mg + U];
            const scalar_t* my_mu = mu_buf + (int64_t)idx * max_R_edge;
            const int n_act_r = r_hi_box - r_lo_box + 1;
            if (n_act_r <= MAX_REG_BINS) {
                scalar_t mbar[MAX_REG_BINS];
                for (int dr = 0; dr < n_act_r; ++dr) mbar[dr] = neg_inf<scalar_t>();
                for (int k_rel = 0; k_rel < len_k; ++k_rel) {
                    const int dr = (int)bin_of_k_all[mg + L + k_rel] - r_lo_box;
                    if (mubar_buf[k_rel] > mbar[dr]) mbar[dr] = mubar_buf[k_rel];
                }
                for (int dr = 0; dr < n_act_r; ++dr) {
                    const int r = r_lo_box + dr;
                    scalar_t target = my_mu[r] - mbar[dr];
                    lam_ptr[r_s + r] = one_m_alpha * lam_ptr[r_s + r] + alpha * target;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 3: [P0-1 + P0-2] NON-INCREMENTAL FRESH FP64 OUTWARD-ROUNDED SOUND UB
// Evaluates exact g_compact(lambda) from scratch in FP64 with hardware __dadd_ru.
// ZERO zero-sum constraint: 100% sound for ANY lambda!
// ============================================================================
template <typename scalar_t>
__global__ void sound_ub_compact_fp64_kernel(
    const int B,
    const int D_max, const int T_max, const int R_stride, const int C_max,
    const int max_leaves, const int n_words,
    const int32_t* __restrict__ q_D,
    const int32_t* __restrict__ q_T,
    const int32_t* __restrict__ q_n_edges,
    const int32_t* __restrict__ q_feat_off,
    const int32_t* __restrict__ q_tree_off,
    const int32_t* __restrict__ q_edge_off,
    const int32_t* __restrict__ q_class_off,
    const double*  __restrict__ leaf_weights_all,
    const int32_t* __restrict__ feat_edge_start,
    const int32_t* __restrict__ feat_edge_end,
    const int32_t* __restrict__ tree_edge_start,
    const int32_t* __restrict__ tree_edge_end,
    const int32_t* __restrict__ tree_edges_all,
    const int32_t* __restrict__ edge_feat_all,
    const int32_t* __restrict__ edge_m_global,
    const int32_t* __restrict__ edge_r_start,
    const int32_t* __restrict__ edge_class_start,
    const int32_t* __restrict__ edge_class_end,
    const int16_t* __restrict__ bin_of_k_all,
    const int32_t* __restrict__ class_r_lo_all,
    const int32_t* __restrict__ class_r_hi_all,
    const int16_t* __restrict__ leaf_class_all,
    // Dynamic node state
    const int32_t* __restrict__ node_qid,
    const int32_t* __restrict__ node_box_lo,
    const int32_t* __restrict__ node_box_hi,
    const int64_t* __restrict__ node_leaf_mask,
    const scalar_t* __restrict__ node_lam,
    double* __restrict__ phi64_buf,
    // Outputs
    double*  __restrict__ out_ub,
    int32_t* __restrict__ out_best_leaf,
    float*   __restrict__ out_tree_span
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int q = node_qid[b];
    const int D = q_D[q];
    const int T = q_T[q];
    const int n_edges = q_n_edges[q];
    const int f_off = q_feat_off[q];
    const int t_off = q_tree_off[q];
    const int e_off = q_edge_off[q];
    const int c_off = q_class_off[q];

    const int32_t* box_lo = node_box_lo + (int64_t)b * D_max;
    const int32_t* box_hi = node_box_hi + (int64_t)b * D_max;
    const uint64_t* lmask_base = reinterpret_cast<const uint64_t*>(
        node_leaf_mask + (int64_t)b * T_max * n_words);
    const scalar_t* lam_ptr = node_lam + (int64_t)b * R_stride;
    double* phi64 = phi64_buf + (int64_t)b * C_max;
    int32_t* best_leaf = out_best_leaf + (int64_t)b * T_max;
    float* tree_span = out_tree_span + (int64_t)b * T_max;

    // Step 1: Exact max over active local bins in FP64 (zero rounding error!)
    for (int e_loc = threadIdx.x; e_loc < n_edges; e_loc += blockDim.x) {
        const int e_glob = e_off + e_loc;
        const int j = edge_feat_all[e_glob];
        const int L = box_lo[j];
        const int U = box_hi[j];
        const int mg = edge_m_global[e_glob];
        const int r_lo_box = (int)bin_of_k_all[mg + L];
        const int r_hi_box = (int)bin_of_k_all[mg + U];
        const int r_s = edge_r_start[e_glob];
        const int c0 = edge_class_start[e_glob];
        const int c1 = edge_class_end[e_glob];
        for (int c_loc = c0; c_loc < c1; ++c_loc) {
            const int cg = c_off + c_loc;
            int rl = class_r_lo_all[cg]; if (rl < r_lo_box) rl = r_lo_box;
            int rh = class_r_hi_all[cg]; if (rh > r_hi_box) rh = r_hi_box;
            double mv_max = -1e300;
            for (int r = rl; r <= rh; ++r) {
                double mv = -(double)lam_ptr[r_s + r];
                if (mv > mv_max) mv_max = mv;
            }
            phi64[c_loc] = mv_max;
        }
    }
    __syncthreads();

    // Step 2: Fresh per-tree max with hardware FP64 round-UP (__dadd_ru)
    __shared__ double smem_tree_sum[BLOCK_SIZE];
    __shared__ double smem_feat_sum[BLOCK_SIZE];

    double local_tree_sum = 0.0;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const int t_glob = t_off + t;
        const int te0 = tree_edge_start[t_glob];
        const int te1 = tree_edge_end[t_glob];
        const double* w_ptr = leaf_weights_all + (int64_t)t_glob * max_leaves;
        const uint64_t* tmask = lmask_base + (int64_t)t * n_words;

        double best_val = -1e300;
        double min_val = 1e300;
        int best_l = -1;
        for (int w = 0; w < n_words; ++w) {
            uint64_t bits = tmask[w];
            while (bits) {
                int bit = __ffsll((long long)bits) - 1;
                bits &= (bits - 1ULL);
                int l = (w << 6) + bit;
                double val = w_ptr[l];
                for (int te = te0; te < te1; ++te) {
                    int e_glob = tree_edges_all[te];
                    int c0 = edge_class_start[e_glob];
                    int lc = (int)leaf_class_all[(int64_t)e_glob * max_leaves + l];
                    val = __dadd_ru(val, phi64[c0 + lc]);
                }
                if (val > best_val) { best_val = val; best_l = l; }
                if (val < min_val) min_val = val;
            }
        }
        best_leaf[t] = best_l;
        tree_span[t] = (best_val > min_val) ? (float)(best_val - min_val) : 0.0f;
        local_tree_sum = __dadd_ru(local_tree_sum, best_val);
    }
    smem_tree_sum[threadIdx.x] = local_tree_sum;

    // Step 3: Exact feature max_{k in [L,U]} sum_{e in E(j)} lambda_{e, bin_e(k)} with __dadd_ru
    double local_feat_sum = 0.0;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        const int f_glob = f_off + j;
        const int e0 = feat_edge_start[f_glob];
        const int e1 = feat_edge_end[f_glob];
        if (e1 <= e0) continue;
        const int L = box_lo[j];
        const int U = box_hi[j];
        double f_max = -1e300;
        for (int k = L; k <= U; ++k) {
            double s_up = 0.0;
            for (int e_glob = e0; e_glob < e1; ++e_glob) {
                const int r = (int)bin_of_k_all[edge_m_global[e_glob] + k];
                s_up = __dadd_ru(s_up, (double)lam_ptr[edge_r_start[e_glob] + r]);
            }
            if (s_up > f_max) f_max = s_up;
        }
        local_feat_sum = __dadd_ru(local_feat_sum, f_max);
    }
    smem_feat_sum[threadIdx.x] = local_feat_sum;
    __syncthreads();

    if (threadIdx.x == 0) {
        double tot_t = 0.0;
        double tot_f = 0.0;
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            tot_t = __dadd_ru(tot_t, smem_tree_sum[i]);
            tot_f = __dadd_ru(tot_f, smem_feat_sum[i]);
        }
        out_ub[b] = __dadd_ru(tot_t, tot_f);
    }
}

// ============================================================================
// Kernel 3b: NaiveBnB-GPU Independent Per-Tree Max Bound (Veto-1b Steelman)
// ============================================================================
__global__ void naive_ub_fp64_kernel(
    const int B,
    const int T_max, const int max_leaves, const int n_words,
    const int32_t* __restrict__ q_T,
    const int32_t* __restrict__ q_tree_off,
    const double*  __restrict__ leaf_weights_all,
    const int32_t* __restrict__ node_qid,
    const int64_t* __restrict__ node_leaf_mask,
    double*  __restrict__ out_ub,
    int32_t* __restrict__ out_best_leaf,
    float*   __restrict__ out_tree_span
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int q = node_qid[b];
    const int T = q_T[q];
    const int t_off = q_tree_off[q];
    const uint64_t* lmask_base = reinterpret_cast<const uint64_t*>(
        node_leaf_mask + (int64_t)b * T_max * n_words);
    int32_t* best_leaf = out_best_leaf + (int64_t)b * T_max;
    float* tree_span = out_tree_span + (int64_t)b * T_max;

    __shared__ double smem_sum[BLOCK_SIZE];
    double local_sum = 0.0;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const int t_glob = t_off + t;
        const double* w_ptr = leaf_weights_all + (int64_t)t_glob * max_leaves;
        const uint64_t* tmask = lmask_base + (int64_t)t * n_words;
        double best_v = -1e300;
        double min_v = 1e300;
        int best_l = -1;
        for (int w = 0; w < n_words; ++w) {
            uint64_t bits = tmask[w];
            while (bits) {
                int bit = __ffsll((long long)bits) - 1;
                bits &= (bits - 1ULL);
                int l = (w << 6) + bit;
                double v = w_ptr[l];
                if (v > best_v) { best_v = v; best_l = l; }
                if (v < min_v) min_v = v;
            }
        }
        best_leaf[t] = best_l;
        tree_span[t] = (best_v > min_v) ? (float)(best_v - min_v) : 0.0f;
        local_sum = __dadd_ru(local_sum, best_v);
    }
    smem_sum[threadIdx.x] = local_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int i = 0; i < BLOCK_SIZE; ++i) tot = __dadd_ru(tot, smem_sum[i]);
        out_ub[b] = tot;
    }
}

// ============================================================================
// Kernel 4: Primal Extraction (O(1) bitwise-AND) + Dual-Disagreement Branching
// Also writes per-feature disagreement score & best split (for P0-5 2^p root fanout!)
// ============================================================================
__global__ void primal_and_branch_kernel(
    const int B,
    const int D_max, const int T_max, const int max_leaves, const int n_words,
    const int branch_mode,
    const int32_t* __restrict__ q_D,
    const int32_t* __restrict__ q_T,
    const int32_t* __restrict__ q_feat_off,
    const int32_t* __restrict__ q_tree_off,
    const int32_t* __restrict__ q_class_off,
    const double*  __restrict__ leaf_weights_all,
    const int32_t* __restrict__ feat_edge_start,
    const int32_t* __restrict__ feat_edge_end,
    const int32_t* __restrict__ tree_edge_start,
    const int32_t* __restrict__ tree_edge_end,
    const int32_t* __restrict__ tree_edges_all,
    const int32_t* __restrict__ edge_tree_all,
    const int32_t* __restrict__ edge_feat_all,
    const int32_t* __restrict__ edge_m_global,
    const int32_t* __restrict__ edge_class_start,
    const int32_t* __restrict__ class_lo_all,
    const int32_t* __restrict__ class_hi_all,
    const int16_t* __restrict__ leaf_class_all,
    const int64_t* __restrict__ mask_le_all,
    const int64_t* __restrict__ mask_ge_all,
    const int32_t* __restrict__ node_qid,
    const int32_t* __restrict__ node_box_lo,
    const int32_t* __restrict__ node_box_hi,
    const int64_t* __restrict__ node_leaf_mask,
    const int32_t* __restrict__ best_leaf_in,
    const float*   __restrict__ tree_span_in,
    // Outputs
    double*  __restrict__ out_lb,
    int32_t* __restrict__ out_k_best,
    int32_t* __restrict__ out_branch_feat,
    int32_t* __restrict__ out_branch_split,
    float*   __restrict__ out_feat_score, // [B, D_max] for top-p 2^p fanout
    int32_t* __restrict__ out_feat_split  // [B, D_max]
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int q = node_qid[b];
    const int D = q_D[q];
    const int T = q_T[q];
    const int f_off = q_feat_off[q];
    const int t_off = q_tree_off[q];
    const int c_off = q_class_off[q];

    const int32_t* box_lo = node_box_lo + (int64_t)b * D_max;
    const int32_t* box_hi = node_box_hi + (int64_t)b * D_max;
    const uint64_t* lmask_base = reinterpret_cast<const uint64_t*>(
        node_leaf_mask + (int64_t)b * T_max * n_words);
    const int32_t* best_leaf = best_leaf_in + (int64_t)b * T_max;
    const float* tree_span = tree_span_in + (int64_t)b * T_max;
    int32_t* k_out = out_k_best + (int64_t)b * D_max;
    float* fscore_out = out_feat_score + (int64_t)b * D_max;
    int32_t* fsplit_out = out_feat_split + (int64_t)b * D_max;

    const uint64_t* mask_le = reinterpret_cast<const uint64_t*>(mask_le_all);
    const uint64_t* mask_ge = reinterpret_cast<const uint64_t*>(mask_ge_all);

    __shared__ float smem_bscore[BLOCK_SIZE];
    __shared__ float smem_btie[BLOCK_SIZE];
    __shared__ int32_t smem_bfeat[BLOCK_SIZE];
    __shared__ int32_t smem_bsplit[BLOCK_SIZE];

    float my_best_score = -1.0f;
    float my_best_tie = -1.0f;
    int32_t my_best_feat = -1;
    int32_t my_best_split = -1;

    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        const int L = box_lo[j];
        const int U = box_hi[j];
        fscore_out[j] = -1.0f;
        fsplit_out[j] = -1;
        if (L >= U) {
            k_out[j] = L;
            continue;
        }
        const int f_glob = f_off + j;
        const int e0 = feat_edge_start[f_glob];
        const int e1 = feat_edge_end[f_glob];
        const int deg = e1 - e0;
        if (deg == 0) {
            k_out[j] = L;
            continue;
        }

        int best_k = L;
        float best_k_vote = -1.0f;
        float feat_best_s_score = -1.0f;
        float feat_best_s_tie = -1.0f;
        int feat_best_s = (L + U) >> 1;

        for (int k = L; k <= U; ++k) {
            float vote_k = 0.0f;
            float w_left = 0.0f;
            float w_right = 0.0f;
            for (int e_glob = e0; e_glob < e1; ++e_glob) {
                const int t = edge_tree_all[e_glob];
                const int bl = best_leaf[t];
                const int c0 = edge_class_start[e_glob];
                const int lc = (int)leaf_class_all[(int64_t)e_glob * max_leaves + bl];
                const int cg = c_off + c0 + lc;
                const int a = class_lo_all[cg];
                const int hi_c = class_hi_all[cg];
                const float wt = tree_span[t] + 1e-4f;
                if (a <= k && k <= hi_c) vote_k += wt;
                if (k < U) {
                    if (hi_c <= k) w_left += wt;
                    else if (a >= k + 1) w_right += wt;
                }
            }
            if (vote_k > best_k_vote) {
                best_k_vote = vote_k;
                best_k = k;
            }
            if (k < U) {
                float sc, tie;
                if (branch_mode == 0) {
                    sc = (w_left < w_right) ? w_left : w_right;
                    tie = w_left + w_right + 1e-6f * (float)deg;
                } else {
                    sc = (k == ((L + U) >> 1)) ? (float)deg : -1.0f;
                    tie = (float)(U - L);
                }
                if (sc > feat_best_s_score || (sc == feat_best_s_score && tie > feat_best_s_tie)) {
                    feat_best_s_score = sc;
                    feat_best_s_tie = tie;
                    feat_best_s = k;
                }
            }
        }
        k_out[j] = best_k;

        if (feat_best_s_score <= 0.0f && branch_mode == 0) {
            int s_mid = (L + U) >> 1;
            int split_trees = 0;
            for (int e_glob = e0; e_glob < e1; ++e_glob) {
                const int t = edge_tree_all[e_glob];
                const uint64_t* tmask = lmask_base + (int64_t)t * n_words;
                const int mg_l = edge_m_global[e_glob] + s_mid;
                const int mg_r = edge_m_global[e_glob] + s_mid + 1;
                bool diff_l = false, diff_r = false;
                for (int w = 0; w < n_words; ++w) {
                    uint64_t cur = tmask[w];
                    if ((cur & mask_le[(int64_t)mg_l * n_words + w]) != cur) diff_l = true;
                    if ((cur & mask_ge[(int64_t)mg_r * n_words + w]) != cur) diff_r = true;
                }
                if (diff_l || diff_r) split_trees++;
            }
            if (split_trees > 0) {
                feat_best_s_score = 1e-9f * (float)split_trees;
                feat_best_s_tie = (float)split_trees;
                feat_best_s = s_mid;
            }
        }

        fscore_out[j] = feat_best_s_score;
        fsplit_out[j] = feat_best_s;

        if (feat_best_s_score > my_best_score ||
            (feat_best_s_score == my_best_score && feat_best_s_tie > my_best_tie)) {
            my_best_score = feat_best_s_score;
            my_best_tie = feat_best_s_tie;
            my_best_feat = j;
            my_best_split = feat_best_s;
        }
    }

    smem_bscore[threadIdx.x] = my_best_score;
    smem_btie[threadIdx.x] = my_best_tie;
    smem_bfeat[threadIdx.x] = my_best_feat;
    smem_bsplit[threadIdx.x] = my_best_split;
    __syncthreads();

    if (threadIdx.x == 0) {
        float bs = -1.0f, bt = -1.0f;
        int32_t bf = -1, bsp = -1;
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            if (smem_bfeat[i] >= 0) {
                if (smem_bscore[i] > bs || (smem_bscore[i] == bs && smem_btie[i] > bt)) {
                    bs = smem_bscore[i];
                    bt = smem_btie[i];
                    bf = smem_bfeat[i];
                    bsp = smem_bsplit[i];
                }
            }
        }
        out_branch_feat[b] = bf;
        out_branch_split[b] = bsp;
    }

    // Exact FP64 primal evaluation via O(1) bitwise AND per edge!
    __shared__ double smem_lb[BLOCK_SIZE];
    double local_lb = 0.0;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const int t_glob = t_off + t;
        const int te0 = tree_edge_start[t_glob];
        const int te1 = tree_edge_end[t_glob];
        const double* w_ptr = leaf_weights_all + (int64_t)t_glob * max_leaves;
        const uint64_t* tmask = lmask_base + (int64_t)t * n_words;

        int matched_l = -1;
        for (int w = 0; w < n_words; ++w) {
            uint64_t bits = tmask[w];
            for (int te = te0; te < te1; ++te) {
                const int e_glob = tree_edges_all[te];
                const int j = edge_feat_all[e_glob];
                const int kj = k_out[j];
                const int mg = edge_m_global[e_glob] + kj;
                bits &= (mask_le[(int64_t)mg * n_words + w] & mask_ge[(int64_t)mg * n_words + w]);
            }
            if (bits) {
                int bit = __ffsll((long long)bits) - 1;
                matched_l = (w << 6) + bit;
                break;
            }
        }
        if (matched_l >= 0) local_lb += w_ptr[matched_l];
    }
    smem_lb[threadIdx.x] = local_lb;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int i = 0; i < BLOCK_SIZE; ++i) tot += smem_lb[i];
        out_lb[b] = tot;
    }
}

// ============================================================================
// Kernel 5: Batched Branching with O(1) Bitwise AND + Compact Lambda Warm-Start
// Copies ONLY R_q (~5K floats) instead of M_q (~150K floats) per child!
// ============================================================================
template <typename scalar_t>
__global__ void branch_children_compact_kernel(
    const int P,
    const int warm_start,
    const int D_max, const int T_max, const int R_stride, const int n_words,
    const int32_t* __restrict__ q_D,
    const int32_t* __restrict__ q_T,
    const int32_t* __restrict__ q_R,
    const int32_t* __restrict__ q_feat_off,
    const int32_t* __restrict__ feat_edge_start,
    const int32_t* __restrict__ feat_edge_end,
    const int32_t* __restrict__ edge_tree_all,
    const int32_t* __restrict__ edge_m_global,
    const int64_t* __restrict__ mask_le_all,
    const int64_t* __restrict__ mask_ge_all,
    const int32_t* __restrict__ parent_idx,
    const int32_t* __restrict__ parent_branch_feat,
    const int32_t* __restrict__ parent_branch_split,
    const int32_t* __restrict__ src_qid,
    const int32_t* __restrict__ src_box_lo,
    const int32_t* __restrict__ src_box_hi,
    const int64_t* __restrict__ src_leaf_mask,
    const scalar_t* __restrict__ src_lam,
    int32_t* __restrict__ dst_qid,
    int32_t* __restrict__ dst_box_lo,
    int32_t* __restrict__ dst_box_hi,
    int64_t* __restrict__ dst_leaf_mask,
    scalar_t* __restrict__ dst_lam
) {
    const int p = blockIdx.x;
    if (p >= P) return;
    const int pid = parent_idx[p];
    const int q = src_qid[pid];
    const int D = q_D[q];
    const int T = q_T[q];
    const int R = q_R[q];
    const int f_off = q_feat_off[q];
    const int j_star = parent_branch_feat[p];
    const int s_star = parent_branch_split[p];

    const int c_left = 2 * p;
    const int c_right = 2 * p + 1;

    if (threadIdx.x == 0) {
        dst_qid[c_left] = q;
        dst_qid[c_right] = q;
    }

    const int32_t* p_lo = src_box_lo + (int64_t)pid * D_max;
    const int32_t* p_hi = src_box_hi + (int64_t)pid * D_max;
    int32_t* l_lo = dst_box_lo + (int64_t)c_left * D_max;
    int32_t* l_hi = dst_box_hi + (int64_t)c_left * D_max;
    int32_t* r_lo = dst_box_lo + (int64_t)c_right * D_max;
    int32_t* r_hi = dst_box_hi + (int64_t)c_right * D_max;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        l_lo[j] = p_lo[j];
        l_hi[j] = (j == j_star) ? s_star : p_hi[j];
        r_lo[j] = (j == j_star) ? (s_star + 1) : p_lo[j];
        r_hi[j] = p_hi[j];
    }

    const int64_t n_mask_elems = (int64_t)T * n_words;
    const uint64_t* p_mask = reinterpret_cast<const uint64_t*>(src_leaf_mask + (int64_t)pid * T_max * n_words);
    uint64_t* l_mask = reinterpret_cast<uint64_t*>(dst_leaf_mask + (int64_t)c_left * T_max * n_words);
    uint64_t* r_mask = reinterpret_cast<uint64_t*>(dst_leaf_mask + (int64_t)c_right * T_max * n_words);
    for (int64_t i = threadIdx.x; i < n_mask_elems; i += blockDim.x) {
        uint64_t v = p_mask[i];
        l_mask[i] = v;
        r_mask[i] = v;
    }
    __syncthreads();

    const int f_glob = f_off + j_star;
    const int e0 = feat_edge_start[f_glob];
    const int e1 = feat_edge_end[f_glob];
    const uint64_t* mask_le = reinterpret_cast<const uint64_t*>(mask_le_all);
    const uint64_t* mask_ge = reinterpret_cast<const uint64_t*>(mask_ge_all);

    for (int e_glob = e0 + threadIdx.x; e_glob < e1; e_glob += blockDim.x) {
        const int t = edge_tree_all[e_glob];
        const int mg_l = edge_m_global[e_glob] + s_star;
        const int mg_r = edge_m_global[e_glob] + s_star + 1;
        for (int w = 0; w < n_words; ++w) {
            l_mask[(int64_t)t * n_words + w] &= mask_le[(int64_t)mg_l * n_words + w];
            r_mask[(int64_t)t * n_words + w] &= mask_ge[(int64_t)mg_r * n_words + w];
        }
    }

    if (R > 0) {
        const scalar_t* p_l = src_lam + (int64_t)pid * R_stride;
        scalar_t* l_l = dst_lam + (int64_t)c_left * R_stride;
        scalar_t* r_l = dst_lam + (int64_t)c_right * R_stride;
        if (warm_start) {
            for (int i = threadIdx.x; i < R; i += blockDim.x) {
                scalar_t v = p_l[i];
                l_l[i] = v;
                r_l[i] = v;
            }
        } else {
            for (int i = threadIdx.x; i < R; i += blockDim.x) {
                l_l[i] = (scalar_t)0;
                r_l[i] = (scalar_t)0;
            }
        }
    }
}

} // namespace

// ============================================================================
// PyBind11 Entrypoints
// ============================================================================

torch::Tensor test_directed_rounding() {
    auto out = torch::zeros({3}, torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA));
    test_directed_rounding_kernel<<<1, 1>>>(out.data_ptr<double>());
    return out;
}

void launch_init_scores(
    int B, int D_max, int T_max, int R_stride, int C_max, int max_leaves, int n_words, double tau,
    torch::Tensor q_T, torch::Tensor q_n_edges,
    torch::Tensor q_tree_off, torch::Tensor q_edge_off, torch::Tensor q_class_off,
    torch::Tensor leaf_weights_all,
    torch::Tensor tree_edge_start, torch::Tensor tree_edge_end, torch::Tensor tree_edges_all,
    torch::Tensor edge_feat_all, torch::Tensor edge_m_global, torch::Tensor edge_r_start,
    torch::Tensor edge_class_start, torch::Tensor edge_class_end,
    torch::Tensor bin_of_k_all, torch::Tensor class_r_lo_all, torch::Tensor class_r_hi_all,
    torch::Tensor leaf_class_all,
    torch::Tensor node_qid, torch::Tensor node_box_lo, torch::Tensor node_box_hi,
    torch::Tensor node_leaf_mask, torch::Tensor node_lam, torch::Tensor node_phi, torch::Tensor node_S
) {
    if (B <= 0) return;
    AT_DISPATCH_FLOATING_TYPES(node_lam.scalar_type(), "init_scores_compact", [&] {
        init_scores_compact_kernel<scalar_t><<<B, BLOCK_SIZE>>>(
            B, D_max, T_max, R_stride, C_max, max_leaves, n_words,
            q_T.data_ptr<int32_t>(), q_n_edges.data_ptr<int32_t>(),
            q_tree_off.data_ptr<int32_t>(), q_edge_off.data_ptr<int32_t>(), q_class_off.data_ptr<int32_t>(),
            leaf_weights_all.data_ptr<double>(),
            tree_edge_start.data_ptr<int32_t>(), tree_edge_end.data_ptr<int32_t>(), tree_edges_all.data_ptr<int32_t>(),
            edge_feat_all.data_ptr<int32_t>(), edge_m_global.data_ptr<int32_t>(), edge_r_start.data_ptr<int32_t>(),
            edge_class_start.data_ptr<int32_t>(), edge_class_end.data_ptr<int32_t>(),
            bin_of_k_all.data_ptr<int16_t>(), class_r_lo_all.data_ptr<int32_t>(), class_r_hi_all.data_ptr<int32_t>(),
            leaf_class_all.data_ptr<int16_t>(),
            node_qid.data_ptr<int32_t>(), node_box_lo.data_ptr<int32_t>(), node_box_hi.data_ptr<int32_t>(),
            node_leaf_mask.data_ptr<int64_t>(),
            node_lam.data_ptr<scalar_t>(), node_phi.data_ptr<scalar_t>(), node_S.data_ptr<scalar_t>(), tau
        );
    });
}

void launch_gs_mplp(
    int B, int n_sweeps, double tau,
    int D_max, int T_max, int R_stride, int C_max, int max_leaves, int n_words,
    int max_R_edge, int64_t scratch_stride,
    torch::Tensor q_D, torch::Tensor q_feat_off, torch::Tensor q_class_off,
    torch::Tensor feat_edge_start, torch::Tensor feat_edge_end,
    torch::Tensor edge_tree_all, torch::Tensor edge_m_global,
    torch::Tensor edge_r_start, torch::Tensor edge_r_end,
    torch::Tensor edge_class_start, torch::Tensor edge_class_end,
    torch::Tensor bin_of_k_all, torch::Tensor class_r_lo_all, torch::Tensor class_r_hi_all,
    torch::Tensor leaf_class_all,
    torch::Tensor node_qid, torch::Tensor node_box_lo, torch::Tensor node_box_hi,
    torch::Tensor node_leaf_mask, torch::Tensor node_lam, torch::Tensor node_phi,
    torch::Tensor node_S, torch::Tensor scratch
) {
    if (B <= 0 || n_sweeps <= 0) return;
    AT_DISPATCH_FLOATING_TYPES(node_lam.scalar_type(), "gs_mplp_compact", [&] {
        gs_mplp_compact_kernel<scalar_t><<<B, BLOCK_SIZE>>>(
            B, n_sweeps, tau,
            D_max, T_max, R_stride, C_max, max_leaves, n_words, max_R_edge, scratch_stride,
            q_D.data_ptr<int32_t>(), q_feat_off.data_ptr<int32_t>(), q_class_off.data_ptr<int32_t>(),
            feat_edge_start.data_ptr<int32_t>(), feat_edge_end.data_ptr<int32_t>(),
            edge_tree_all.data_ptr<int32_t>(), edge_m_global.data_ptr<int32_t>(),
            edge_r_start.data_ptr<int32_t>(), edge_r_end.data_ptr<int32_t>(),
            edge_class_start.data_ptr<int32_t>(), edge_class_end.data_ptr<int32_t>(),
            bin_of_k_all.data_ptr<int16_t>(), class_r_lo_all.data_ptr<int32_t>(), class_r_hi_all.data_ptr<int32_t>(),
            leaf_class_all.data_ptr<int16_t>(),
            node_qid.data_ptr<int32_t>(), node_box_lo.data_ptr<int32_t>(), node_box_hi.data_ptr<int32_t>(),
            node_leaf_mask.data_ptr<int64_t>(),
            node_lam.data_ptr<scalar_t>(), node_phi.data_ptr<scalar_t>(),
            node_S.data_ptr<scalar_t>(), scratch.data_ptr<scalar_t>()
        );
    });
}

void launch_jacobi_mplp_step(
    int B, double damping,
    int D_max, int T_max, int R_stride, int C_max, int max_leaves, int n_words,
    int max_R_edge, int64_t scratch_stride,
    torch::Tensor q_D, torch::Tensor q_feat_off, torch::Tensor q_class_off,
    torch::Tensor feat_edge_start, torch::Tensor feat_edge_end,
    torch::Tensor edge_tree_all, torch::Tensor edge_m_global, torch::Tensor edge_r_start,
    torch::Tensor edge_class_start, torch::Tensor edge_class_end,
    torch::Tensor bin_of_k_all, torch::Tensor class_r_lo_all, torch::Tensor class_r_hi_all,
    torch::Tensor leaf_class_all,
    torch::Tensor node_qid, torch::Tensor node_box_lo, torch::Tensor node_box_hi,
    torch::Tensor node_leaf_mask, torch::Tensor node_phi, torch::Tensor node_S,
    torch::Tensor node_lam, torch::Tensor scratch
) {
    if (B <= 0) return;
    AT_DISPATCH_FLOATING_TYPES(node_lam.scalar_type(), "jacobi_mplp_compact", [&] {
        jacobi_mplp_compact_step_kernel<scalar_t><<<B, BLOCK_SIZE>>>(
            B, damping,
            D_max, T_max, R_stride, C_max, max_leaves, n_words, max_R_edge, scratch_stride,
            q_D.data_ptr<int32_t>(), q_feat_off.data_ptr<int32_t>(), q_class_off.data_ptr<int32_t>(),
            feat_edge_start.data_ptr<int32_t>(), feat_edge_end.data_ptr<int32_t>(),
            edge_tree_all.data_ptr<int32_t>(), edge_m_global.data_ptr<int32_t>(), edge_r_start.data_ptr<int32_t>(),
            edge_class_start.data_ptr<int32_t>(), edge_class_end.data_ptr<int32_t>(),
            bin_of_k_all.data_ptr<int16_t>(), class_r_lo_all.data_ptr<int32_t>(), class_r_hi_all.data_ptr<int32_t>(),
            leaf_class_all.data_ptr<int16_t>(),
            node_qid.data_ptr<int32_t>(), node_box_lo.data_ptr<int32_t>(), node_box_hi.data_ptr<int32_t>(),
            node_leaf_mask.data_ptr<int64_t>(),
            node_phi.data_ptr<scalar_t>(), node_S.data_ptr<scalar_t>(),
            node_lam.data_ptr<scalar_t>(), scratch.data_ptr<scalar_t>()
        );
    });
}

void launch_sound_ub_fp64(
    int B, int D_max, int T_max, int R_stride, int C_max, int max_leaves, int n_words,
    torch::Tensor q_D, torch::Tensor q_T, torch::Tensor q_n_edges,
    torch::Tensor q_feat_off, torch::Tensor q_tree_off, torch::Tensor q_edge_off, torch::Tensor q_class_off,
    torch::Tensor leaf_weights_all,
    torch::Tensor feat_edge_start, torch::Tensor feat_edge_end,
    torch::Tensor tree_edge_start, torch::Tensor tree_edge_end, torch::Tensor tree_edges_all,
    torch::Tensor edge_feat_all, torch::Tensor edge_m_global, torch::Tensor edge_r_start,
    torch::Tensor edge_class_start, torch::Tensor edge_class_end,
    torch::Tensor bin_of_k_all, torch::Tensor class_r_lo_all, torch::Tensor class_r_hi_all,
    torch::Tensor leaf_class_all,
    torch::Tensor node_qid, torch::Tensor node_box_lo, torch::Tensor node_box_hi,
    torch::Tensor node_leaf_mask, torch::Tensor node_lam, torch::Tensor phi64_buf,
    torch::Tensor out_ub, torch::Tensor out_best_leaf, torch::Tensor out_tree_span
) {
    if (B <= 0) return;
    AT_DISPATCH_FLOATING_TYPES(node_lam.scalar_type(), "sound_ub_compact_fp64", [&] {
        sound_ub_compact_fp64_kernel<scalar_t><<<B, BLOCK_SIZE>>>(
            B, D_max, T_max, R_stride, C_max, max_leaves, n_words,
            q_D.data_ptr<int32_t>(), q_T.data_ptr<int32_t>(), q_n_edges.data_ptr<int32_t>(),
            q_feat_off.data_ptr<int32_t>(), q_tree_off.data_ptr<int32_t>(),
            q_edge_off.data_ptr<int32_t>(), q_class_off.data_ptr<int32_t>(),
            leaf_weights_all.data_ptr<double>(),
            feat_edge_start.data_ptr<int32_t>(), feat_edge_end.data_ptr<int32_t>(),
            tree_edge_start.data_ptr<int32_t>(), tree_edge_end.data_ptr<int32_t>(), tree_edges_all.data_ptr<int32_t>(),
            edge_feat_all.data_ptr<int32_t>(), edge_m_global.data_ptr<int32_t>(), edge_r_start.data_ptr<int32_t>(),
            edge_class_start.data_ptr<int32_t>(), edge_class_end.data_ptr<int32_t>(),
            bin_of_k_all.data_ptr<int16_t>(), class_r_lo_all.data_ptr<int32_t>(), class_r_hi_all.data_ptr<int32_t>(),
            leaf_class_all.data_ptr<int16_t>(),
            node_qid.data_ptr<int32_t>(), node_box_lo.data_ptr<int32_t>(), node_box_hi.data_ptr<int32_t>(),
            node_leaf_mask.data_ptr<int64_t>(), node_lam.data_ptr<scalar_t>(), phi64_buf.data_ptr<double>(),
            out_ub.data_ptr<double>(), out_best_leaf.data_ptr<int32_t>(), out_tree_span.data_ptr<float>()
        );
    });
}

void launch_naive_ub_fp64(
    int B, int T_max, int max_leaves, int n_words,
    torch::Tensor q_T, torch::Tensor q_tree_off, torch::Tensor leaf_weights_all,
    torch::Tensor node_qid, torch::Tensor node_leaf_mask,
    torch::Tensor out_ub, torch::Tensor out_best_leaf, torch::Tensor out_tree_span
) {
    if (B <= 0) return;
    naive_ub_fp64_kernel<<<B, BLOCK_SIZE>>>(
        B, T_max, max_leaves, n_words,
        q_T.data_ptr<int32_t>(), q_tree_off.data_ptr<int32_t>(), leaf_weights_all.data_ptr<double>(),
        node_qid.data_ptr<int32_t>(), node_leaf_mask.data_ptr<int64_t>(),
        out_ub.data_ptr<double>(), out_best_leaf.data_ptr<int32_t>(), out_tree_span.data_ptr<float>()
    );
}

void launch_primal_and_branch(
    int B, int D_max, int T_max, int max_leaves, int n_words, int branch_mode,
    torch::Tensor q_D, torch::Tensor q_T,
    torch::Tensor q_feat_off, torch::Tensor q_tree_off, torch::Tensor q_class_off,
    torch::Tensor leaf_weights_all,
    torch::Tensor feat_edge_start, torch::Tensor feat_edge_end,
    torch::Tensor tree_edge_start, torch::Tensor tree_edge_end, torch::Tensor tree_edges_all,
    torch::Tensor edge_tree_all, torch::Tensor edge_feat_all, torch::Tensor edge_m_global,
    torch::Tensor edge_class_start, torch::Tensor class_lo_all, torch::Tensor class_hi_all,
    torch::Tensor leaf_class_all, torch::Tensor mask_le_all, torch::Tensor mask_ge_all,
    torch::Tensor node_qid, torch::Tensor node_box_lo, torch::Tensor node_box_hi,
    torch::Tensor node_leaf_mask, torch::Tensor best_leaf_in, torch::Tensor tree_span_in,
    torch::Tensor out_lb, torch::Tensor out_k_best,
    torch::Tensor out_branch_feat, torch::Tensor out_branch_split,
    torch::Tensor out_feat_score, torch::Tensor out_feat_split
) {
    if (B <= 0) return;
    primal_and_branch_kernel<<<B, BLOCK_SIZE>>>(
        B, D_max, T_max, max_leaves, n_words, branch_mode,
        q_D.data_ptr<int32_t>(), q_T.data_ptr<int32_t>(),
        q_feat_off.data_ptr<int32_t>(), q_tree_off.data_ptr<int32_t>(), q_class_off.data_ptr<int32_t>(),
        leaf_weights_all.data_ptr<double>(),
        feat_edge_start.data_ptr<int32_t>(), feat_edge_end.data_ptr<int32_t>(),
        tree_edge_start.data_ptr<int32_t>(), tree_edge_end.data_ptr<int32_t>(), tree_edges_all.data_ptr<int32_t>(),
        edge_tree_all.data_ptr<int32_t>(), edge_feat_all.data_ptr<int32_t>(), edge_m_global.data_ptr<int32_t>(),
        edge_class_start.data_ptr<int32_t>(), class_lo_all.data_ptr<int32_t>(), class_hi_all.data_ptr<int32_t>(),
        leaf_class_all.data_ptr<int16_t>(), mask_le_all.data_ptr<int64_t>(), mask_ge_all.data_ptr<int64_t>(),
        node_qid.data_ptr<int32_t>(), node_box_lo.data_ptr<int32_t>(), node_box_hi.data_ptr<int32_t>(),
        node_leaf_mask.data_ptr<int64_t>(), best_leaf_in.data_ptr<int32_t>(), tree_span_in.data_ptr<float>(),
        out_lb.data_ptr<double>(), out_k_best.data_ptr<int32_t>(),
        out_branch_feat.data_ptr<int32_t>(), out_branch_split.data_ptr<int32_t>(),
        out_feat_score.data_ptr<float>(), out_feat_split.data_ptr<int32_t>()
    );
}

void launch_branch_children(
    int P, int warm_start, int D_max, int T_max, int R_stride, int n_words,
    torch::Tensor q_D, torch::Tensor q_T, torch::Tensor q_R, torch::Tensor q_feat_off,
    torch::Tensor feat_edge_start, torch::Tensor feat_edge_end,
    torch::Tensor edge_tree_all, torch::Tensor edge_m_global,
    torch::Tensor mask_le_all, torch::Tensor mask_ge_all,
    torch::Tensor parent_idx, torch::Tensor parent_branch_feat, torch::Tensor parent_branch_split,
    torch::Tensor src_qid, torch::Tensor src_box_lo, torch::Tensor src_box_hi,
    torch::Tensor src_leaf_mask, torch::Tensor src_lam,
    torch::Tensor dst_qid, torch::Tensor dst_box_lo, torch::Tensor dst_box_hi,
    torch::Tensor dst_leaf_mask, torch::Tensor dst_lam
) {
    if (P <= 0) return;
    AT_DISPATCH_FLOATING_TYPES(src_lam.scalar_type(), "branch_children_compact", [&] {
        branch_children_compact_kernel<scalar_t><<<P, BLOCK_SIZE>>>(
            P, warm_start, D_max, T_max, R_stride, n_words,
            q_D.data_ptr<int32_t>(), q_T.data_ptr<int32_t>(), q_R.data_ptr<int32_t>(), q_feat_off.data_ptr<int32_t>(),
            feat_edge_start.data_ptr<int32_t>(), feat_edge_end.data_ptr<int32_t>(),
            edge_tree_all.data_ptr<int32_t>(), edge_m_global.data_ptr<int32_t>(),
            mask_le_all.data_ptr<int64_t>(), mask_ge_all.data_ptr<int64_t>(),
            parent_idx.data_ptr<int32_t>(), parent_branch_feat.data_ptr<int32_t>(), parent_branch_split.data_ptr<int32_t>(),
            src_qid.data_ptr<int32_t>(), src_box_lo.data_ptr<int32_t>(), src_box_hi.data_ptr<int32_t>(),
            src_leaf_mask.data_ptr<int64_t>(), src_lam.data_ptr<scalar_t>(),
            dst_qid.data_ptr<int32_t>(), dst_box_lo.data_ptr<int32_t>(), dst_box_hi.data_ptr<int32_t>(),
            dst_leaf_mask.data_ptr<int64_t>(), dst_lam.data_ptr<scalar_t>()
        );
    });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("test_directed_rounding", &test_directed_rounding, "Verify IEEE-754 __dadd_ru/__dadd_rd on GPU");
    m.def("init_scores", &launch_init_scores, "Initialize compact phi and S from lambda");
    m.def("gs_mplp", &launch_gs_mplp, "Fused Compact Local-Bin GS-MPLP (Hard or Soft)");
    m.def("jacobi_mplp_step", &launch_jacobi_mplp_step, "Compact Damped Jacobi MPLP step");
    m.def("sound_ub_fp64", &launch_sound_ub_fp64, "Non-Incremental FP64 Outward-Rounded Compact Dual UB");
    m.def("naive_ub_fp64", &launch_naive_ub_fp64, "NaiveBnB-GPU Independent-Tree FP64 UB");
    m.def("primal_and_branch", &launch_primal_and_branch, "Bitwise-AND Primal Eval & Dual-Disagreement Branching");
    m.def("branch_children", &launch_branch_children, "Batched Bitwise-AND Branching with Compact Lambda Warm-Start");
}
