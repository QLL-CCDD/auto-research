// Native FP64 CUDA C++ kernels for TriSOS (AR107-09)
// Implements:
//   1. Homogenized degree-4 3-split forward M*(R R^T) (zero atomics, coalesced)
//   2. Pure Zero-Atomic Pair-Grouped Gather adjoint M(y) R (6-region coalesced, bitwise deterministic)
//   3. 2-Read Hybrid adjoint M(y) R ((i,j)-block sweep + Region-1 gather, O(n^3) L2-resident atomics)
//   4. Naive O(n^4) atomic scatter adjoint (for Fig. 2 hardware roofline ablation)
//   5. Strict BQP degree-4 & degree-3 forward and zero-atomic / hybrid adjoint kernels
//   6. Sphere ideal operators S_sph(z) and S_sph^T(lambda)
//
// All tensors are native FP64 (double). R and G use SoA layout [r, N] for 100% coalesced warp loads.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ int64_t pair_idx_dev(int i, int j, int M) {
    return ((int64_t)i * (2 * M - i + 1)) / 2 + (j - i);
}

__device__ __forceinline__ int64_t idx4_base_dev(
    int i, int j, int k, int M, const int64_t* __restrict__ pair_off
) {
    int64_t p = pair_idx_dev(i, j, M);
    int64_t L = M - j;
    int64_t a = k - j;
    return pair_off[p] + (a * (2 * L - a + 1)) / 2;
}

__device__ __forceinline__ int64_t spair_idx_dev(int i, int j, int n) {
    return ((int64_t)i * (2 * n - i - 1)) / 2 + (j - i - 1);
}

__device__ __forceinline__ int64_t sidx4_base_dev(
    int i, int j, int k, int n, const int64_t* __restrict__ spair_off
) {
    int64_t p = spair_idx_dev(i, j, n);
    int64_t L = n - (j + 1);
    int64_t a = k - (j + 1);
    return spair_off[p] + (a * (2 * L - a - 1)) / 2;
}

__device__ __forceinline__ int64_t sidx3_base_dev(
    int i, int j, int n, const int64_t* __restrict__ s3_off
) {
    int64_t L = n - 1 - i;
    int64_t a = j - i - 1;
    return s3_off[i] + (a * (2 * L - a - 1)) / 2;
}

// Warp sum reduction for double
__device__ __forceinline__ double warp_reduce_sum(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// ============================================================================
// 1. HOMOGENIZED FORWARD KERNEL: u = M*(R_tilde R_tilde^T)
//    One warp per (i, j, k) triple (0 <= i <= j <= k < M), sweeping l = k..M-1.
//    R_tilde has shape [r, N] (contiguous in N).
//    Supports arbitrary r via R_TILE=16 chunking.
// ============================================================================
template <int R_TILE>
__global__ void hom_forward_kernel(
    const double* __restrict__ R,          // [r, N]
    const int64_t* __restrict__ pair_off,  // [N + 1]
    const int32_t* __restrict__ tri_i,     // [T]
    const int32_t* __restrict__ tri_j,     // [T]
    const int32_t* __restrict__ tri_k,     // [T]
    double* __restrict__ u,                // [m]
    int M, int64_t N, int r, int64_t T
) {
    int64_t warp_id = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= T) return;

    int i = tri_i[warp_id];
    int j = tri_j[warp_id];
    int k = tri_k[warp_id];

    int64_t p_ij = pair_idx_dev(i, j, M);
    int64_t p_ik = pair_idx_dev(i, k, M);
    int64_t p_jk = pair_idx_dev(j, k, M);

    int64_t p_k_row = pair_idx_dev(k, k, M) - k; // pair(k, l) = p_k_row + l
    int64_t p_j_row = pair_idx_dev(j, j, M) - j; // pair(j, l) = p_j_row + l
    int64_t p_i_row = pair_idx_dev(i, i, M) - i; // pair(i, l) = p_i_row + l

    int64_t u_base = idx4_base_dev(i, j, k, M, pair_off);
    int eq_ij = (i == j);
    int eq_jk = (j == k);

    // Fast path when i < j < k and r <= 4: hoist only <=12 doubles (zero register spilling!)
    if (!eq_ij && !eq_jk && r <= 4) {
        double r_ij[4], r_ik[4], r_jk[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < r) {
                const double* Rc = R + (int64_t)c * N;
                r_ij[c] = Rc[p_ij];
                r_ik[c] = Rc[p_ik];
                r_jk[c] = Rc[p_jk];
            }
        }
        for (int l = k + lane; l < M; l += 32) {
            int eq_kl = (k == l);
            double d1 = 0.0, d2 = 0.0, d3 = 0.0;
            int64_t p_kl = p_k_row + l;
            int64_t p_jl = p_j_row + l;
            int64_t p_il = p_i_row + l;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < r) {
                    const double* Rc = R + (int64_t)c * N;
                    d1 = fma(r_ij[c], Rc[p_kl], d1);
                    d2 = fma(r_ik[c], Rc[p_jl], d2);
                    if (!eq_kl) d3 = fma(r_jk[c], Rc[p_il], d3);
                }
            }
            u[u_base + (l - k)] = eq_kl ? (2.0 * (d1 + d2)) : (2.0 * (d1 + d2 + d3));
        }
        return;
    }

    // General path (boundary i==j or j==k, or r > R_TILE)
    for (int l = k + lane; l < M; l += 32) {
        int eq_kl = (k == l);
        double d1 = 0.0, d2 = 0.0, d3 = 0.0;

        int64_t p_kl = p_k_row + l;
        int64_t p_jl = p_j_row + l;
        int64_t p_il = p_i_row + l;

        if (!eq_ij && !eq_jk && !eq_kl) {
            for (int c0 = 0; c0 < r; c0 += R_TILE) {
                int c_end = (c0 + R_TILE < r) ? (c0 + R_TILE) : r;
                #pragma unroll 4
                for (int c = c0; c < c_end; ++c) {
                    const double* Rc = R + (int64_t)c * N;
                    d1 = fma(Rc[p_ij], Rc[p_kl], d1);
                    d2 = fma(Rc[p_ik], Rc[p_jl], d2);
                    d3 = fma(Rc[p_jk], Rc[p_il], d3);
                }
            }
            u[u_base + (l - k)] = 2.0 * (d1 + d2 + d3);
        } else {
            for (int c = 0; c < r; ++c) {
                const double* Rc = R + (int64_t)c * N;
                d1 = fma(Rc[p_ij], Rc[p_kl], d1);
                if (!eq_jk) {
                    d2 = fma(Rc[p_ik], Rc[p_jl], d2);
                }
                if (eq_jk && !eq_ij && !eq_kl) {
                    d3 = fma(Rc[p_jk], Rc[p_il], d3);
                }
            }
            double val = 0.0;
            if (!eq_ij && !eq_jk && eq_kl) {
                val = 2.0 * (d1 + d2);
            } else if (eq_ij && !eq_jk && !eq_kl) {
                val = 2.0 * (d1 + d2);
            } else if (!eq_ij && eq_jk && !eq_kl) {
                val = 2.0 * (d1 + d3);
            } else if (eq_ij && !eq_jk && eq_kl) {
                val = 2.0 * d1 + d2;
            } else if ((eq_ij && eq_jk && !eq_kl) || (!eq_ij && eq_jk && eq_kl)) {
                val = 2.0 * d1;
            } else {
                val = d1;
            }
            u[u_base + (l - k)] = val;
        }
    }
}

// ============================================================================
// 2A. BALANCED ZERO-ATOMIC PAIR-GROUPED GATHER ADJOINT — PASS 1 (Regions 3, 5, 6)
//     One BLOCK (4 warps = 128 threads) per pair a = (p, q), splitting u across warps!
//     Reduces across 4 warps in SMEM and writes directly to G[c, a] — ZERO global atomics!
// ============================================================================
template <int R_TILE>
__global__ void hom_adjoint_gather_pass1_kernel(
    const double* __restrict__ y,          // [m]
    const double* __restrict__ R,          // [r, N]
    const int64_t* __restrict__ pair_off,  // [N + 1]
    const int32_t* __restrict__ pair_p,    // [N]
    const int32_t* __restrict__ pair_q,    // [N]
    double* __restrict__ G,                // [r, N]
    int M, int64_t N, int r
) {
    __shared__ double smem_w[4][R_TILE];
    int64_t a = blockIdx.x;
    if (a >= N) return;

    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    int p = pair_p[a];
    int q = pair_q[a];

    for (int c0 = 0; c0 < r; c0 += R_TILE) {
        int c_cnt = (c0 + R_TILE <= r) ? R_TILE : (r - c0);
        double acc[R_TILE];
        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) acc[t] = 0.0;

        if (q + 1 < M) {
            // Regions 3 & 5: u in [0, q], split across 4 warps
            for (int u = warp_in_blk; u <= q; u += 4) {
                int64_t y_base = (u <= p)
                    ? idx4_base_dev(u, p, q, M, pair_off)
                    : idx4_base_dev(p, u, q, M, pair_off);
                int64_t r_row = pair_idx_dev(u, u, M) - u;
                for (int v = q + 1 + lane; v < M; v += 32) {
                    double yv = y[y_base + (v - q)];
                    int64_t pb = r_row + v;
                    #pragma unroll
                    for (int t = 0; t < R_TILE; ++t) {
                        if (t < c_cnt) {
                            acc[t] = fma(yv, R[(int64_t)(c0 + t) * N + pb], acc[t]);
                        }
                    }
                }
            }
            // Region 6: u in [q + 1, M - 1], split across 4 warps
            int64_t pq_off = pair_off[a];
            int64_t L_q = M - q;
            for (int u = q + 1 + warp_in_blk; u < M; u += 4) {
                int64_t du = u - q;
                int64_t y_base = pq_off + (du * (2 * L_q - du + 1)) / 2;
                int64_t r_row = pair_idx_dev(u, u, M) - u;
                for (int v = u + lane; v < M; v += 32) {
                    double yv = y[y_base + (v - u)];
                    int64_t pb = r_row + v;
                    #pragma unroll
                    for (int t = 0; t < R_TILE; ++t) {
                        if (t < c_cnt) {
                            acc[t] = fma(yv, R[(int64_t)(c0 + t) * N + pb], acc[t]);
                        }
                    }
                }
            }
        }

        // Warp reduce -> SMEM -> block reduce -> direct store (ZERO atomics!)
        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) {
            if (t < c_cnt) {
                double s = warp_reduce_sum(acc[t]);
                if (lane == 0) smem_w[warp_in_blk][t] = s;
            }
        }
        __syncthreads();
        if (tid < c_cnt) {
            double total = smem_w[0][tid] + smem_w[1][tid] + smem_w[2][tid] + smem_w[3][tid];
            G[(int64_t)(c0 + tid) * N + a] = total;
        }
        __syncthreads();
    }
}

// ============================================================================
// 2B. BALANCED ZERO-ATOMIC PAIR-GROUPED GATHER ADJOINT — PASS 2 (Regions 1, 2, 4)
//     One BLOCK (4 warps = 128 threads) per horizontal tile (p, q0..q0+31)!
//     Splits u across 4 warps, reduces in SMEM, direct add to G[c, pair(p, q)] — ZERO atomics!
// ============================================================================
template <int R_TILE>
__global__ void hom_adjoint_gather_pass2_kernel(
    const double* __restrict__ y,          // [m]
    const double* __restrict__ R,          // [r, N]
    const int64_t* __restrict__ pair_off,  // [N + 1]
    const int32_t* __restrict__ tile_p,    // [W]
    const int32_t* __restrict__ tile_q0,   // [W]
    double* __restrict__ G,                // [r, N] (accumulates onto Pass 1)
    int M, int64_t N, int r, int64_t W
) {
    __shared__ double smem_p2[4][32][R_TILE];
    int64_t wid = blockIdx.x;
    if (wid >= W) return;

    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    int p = tile_p[wid];
    int q0 = tile_q0[wid];
    int q = q0 + lane;
    int q_max = (q0 + 31 < M - 1) ? (q0 + 31) : (M - 1);
    bool active = (q < M);
    int64_t a = active ? pair_idx_dev(p, q, M) : 0;

    for (int c0 = 0; c0 < r; c0 += R_TILE) {
        int c_cnt = (c0 + R_TILE <= r) ? R_TILE : (r - c0);
        double acc[R_TILE];
        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) acc[t] = 0.0;

        // Region 1: 0 <= u <= v <= p, split u across 4 warps
        for (int u = warp_in_blk; u <= p; u += 4) {
            int64_t r_row = pair_idx_dev(u, u, M) - u;
            for (int v = u; v <= p; ++v) {
                int64_t y_base = idx4_base_dev(u, v, p, M, pair_off);
                double yv = active ? y[y_base + (q - p)] : 0.0;
                int64_t pb = r_row + v;
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) {
                        acc[t] = fma(yv, R[(int64_t)(c0 + t) * N + pb], acc[t]);
                    }
                }
            }
        }

        // Region 2: 0 <= u <= p < v <= q, split u across 4 warps
        for (int u = warp_in_blk; u <= p; u += 4) {
            int64_t r_row = pair_idx_dev(u, u, M) - u;
            int64_t up_off = pair_off[pair_idx_dev(u, p, M)];
            int64_t L_p = M - p;
            for (int v = p + 1; v <= q_max; ++v) {
                int64_t dv = v - p;
                int64_t y_base = up_off + (dv * (2 * L_p - dv + 1)) / 2;
                double yv = (active && v <= q) ? y[y_base + (q - v)] : 0.0;
                int64_t pb = r_row + v;
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) {
                        acc[t] = fma(yv, R[(int64_t)(c0 + t) * N + pb], acc[t]);
                    }
                }
            }
        }

        // Region 4: p < u <= v <= q, split u across 4 warps
        for (int u = p + 1 + warp_in_blk; u <= q_max; u += 4) {
            int64_t r_row = pair_idx_dev(u, u, M) - u;
            int64_t pu_off = pair_off[pair_idx_dev(p, u, M)];
            int64_t L_u = M - u;
            for (int v = u; v <= q_max; ++v) {
                int64_t dv = v - u;
                int64_t y_base = pu_off + (dv * (2 * L_u - dv + 1)) / 2;
                double yv = (active && v <= q) ? y[y_base + (q - v)] : 0.0;
                int64_t pb = r_row + v;
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) {
                        acc[t] = fma(yv, R[(int64_t)(c0 + t) * N + pb], acc[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) {
            if (t < c_cnt) smem_p2[warp_in_blk][lane][t] = acc[t];
        }
        __syncthreads();
        if (warp_in_blk == 0 && active) {
            #pragma unroll
            for (int t = 0; t < R_TILE; ++t) {
                if (t < c_cnt) {
                    double tot = smem_p2[0][lane][t] + smem_p2[1][lane][t]
                               + smem_p2[2][lane][t] + smem_p2[3][lane][t];
                    G[(int64_t)(c0 + t) * N + a] += tot;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 3. FAST 2-READ HYBRID ADJOINT (ZERO O(n^4) global atomics, ZERO SMEM atomics!)
//    Kernel A: One block (256 threads) per pair (i, j).
//      Each thread owns a fixed l (coalesced across warp lanes!) and loops k = j..l!
//      - g_il, g_jl live 100% in REGISTERS (zero SMEM atomics!) -> 1 atomicAdd per (i,j,l)
//      - g_ik, g_jk warp-reduced -> O(n^3) atomics
//      - g_ij warp-reduced -> 8 atomics per (i, j)
//    Kernel B: Balanced 4-warp Region-1 Zero-Atomic Gather for G[k, l] <- (u, v).
//    TOTAL HBM READS OF y = 2.0x (5.58 GB @ n=300)!
// ============================================================================
template <int R_TILE>
__global__ void hom_adjoint_hybrid_A_kernel(
    const double* __restrict__ y,          // [m]
    const double* __restrict__ R,          // [r, N]
    const int64_t* __restrict__ pair_off,  // [N + 1]
    const int32_t* __restrict__ pair_i,    // [N]
    const int32_t* __restrict__ pair_j,    // [N]
    double* __restrict__ G,                // [r, N] (must be zero-initialized)
    int M, int64_t N, int r
) {
    int64_t bid = blockIdx.x;
    if (bid >= N) return;

    int i = pair_i[bid];
    int j = pair_j[bid];
    int eq_ij = (i == j);

    int tid = threadIdx.x;
    int lane = tid & 31;

    int64_t p_ij = bid;
    int64_t ij_off = pair_off[p_ij];
    int64_t L_j = M - j;
    int64_t p_i_row = pair_idx_dev(i, i, M) - i;
    int64_t p_j_row = pair_idx_dev(j, j, M) - j;

    for (int c0 = 0; c0 < r; c0 += R_TILE) {
        int c_cnt = (c0 + R_TILE <= r) ? R_TILE : (r - c0);

        double g_ij[R_TILE];
        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) g_ij[t] = 0.0;

        // Tile l across 256 threads per block (at M=301, at most 2 chunks!)
        for (int l0 = j; l0 < M; l0 += 256) {
            int l = l0 + tid;
            int l_chunk_max = (l0 + 255 < M - 1) ? (l0 + 255) : (M - 1);
            bool l_valid = (l < M);
            int64_t p_jl = l_valid ? (p_j_row + l) : 0;
            int64_t p_il = l_valid ? (p_i_row + l) : 0;

            double r_jl[R_TILE], r_il[R_TILE], g_jl[R_TILE], g_il[R_TILE];
            #pragma unroll
            for (int t = 0; t < R_TILE; ++t) {
                r_jl[t] = (l_valid && t < c_cnt) ? R[(int64_t)(c0 + t) * N + p_jl] : 0.0;
                r_il[t] = (l_valid && t < c_cnt) ? R[(int64_t)(c0 + t) * N + p_il] : 0.0;
                g_jl[t] = 0.0;
                g_il[t] = 0.0;
            }

            // Sweep k from j to l_chunk_max; coalesced across l!
            for (int k = j; k <= l_chunk_max; ++k) {
                int eq_jk = (j == k);
                int64_t dk = k - j;
                int64_t y_base = ij_off + (dk * (2 * L_j - dk + 1)) / 2;
                int64_t p_k_row = pair_idx_dev(k, k, M) - k;
                int64_t p_ik = p_i_row + k;
                int64_t p_jk = p_j_row + k;

                bool act = l_valid && (l >= k);
                int eq_kl = (k == l);
                double yv = act ? y[y_base + (l - k)] : 0.0;
                int64_t p_kl = act ? (p_k_row + l) : 0;

                double g_ik_th[R_TILE], g_jk_th[R_TILE];
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    g_ik_th[t] = 0.0;
                    g_jk_th[t] = 0.0;
                }

                if (act) {
                    // Split 1: g_ij += yv * R[k, l]
                    #pragma unroll
                    for (int t = 0; t < R_TILE; ++t) {
                        if (t < c_cnt) g_ij[t] = fma(yv, R[(int64_t)(c0 + t) * N + p_kl], g_ij[t]);
                    }
                    // Split 2: active iff !eq_jk
                    if (!eq_jk) {
                        if (eq_ij && eq_kl) {
                            #pragma unroll
                            for (int t = 0; t < R_TILE; ++t) {
                                if (t < c_cnt) g_ik_th[t] = yv * R[(int64_t)(c0 + t) * N + p_ik];
                            }
                        } else {
                            #pragma unroll
                            for (int t = 0; t < R_TILE; ++t) {
                                if (t < c_cnt) {
                                    g_ik_th[t] = yv * r_jl[t];
                                    g_jl[t] = fma(yv, R[(int64_t)(c0 + t) * N + p_ik], g_jl[t]);
                                }
                            }
                        }
                    }
                    // Split 3: active iff !eq_ij && !eq_kl
                    if (!eq_ij && !eq_kl) {
                        #pragma unroll
                        for (int t = 0; t < R_TILE; ++t) {
                            if (t < c_cnt) {
                                g_jk_th[t] = yv * r_il[t];
                                g_il[t] = fma(yv, R[(int64_t)(c0 + t) * N + p_jk], g_il[t]);
                            }
                        }
                    }
                }

                // Warp-reduce g_ik_th and g_jk_th (only if warp has any active lane!)
                if (!eq_jk && (l0 + (tid & ~31) + 31 >= k)) {
                    #pragma unroll
                    for (int t = 0; t < R_TILE; ++t) {
                        if (t < c_cnt) {
                            double s = warp_reduce_sum(g_ik_th[t]);
                            if (lane == 0 && s != 0.0) atomicAdd(&G[(int64_t)(c0 + t) * N + p_ik], s);
                        }
                    }
                }
                if (!eq_ij && (l0 + (tid & ~31) + 31 > k)) {
                    #pragma unroll
                    for (int t = 0; t < R_TILE; ++t) {
                        if (t < c_cnt) {
                            double s = warp_reduce_sum(g_jk_th[t]);
                            if (lane == 0 && s != 0.0) atomicAdd(&G[(int64_t)(c0 + t) * N + p_jk], s);
                        }
                    }
                }
            }

            // Flush register-accumulated g_il and g_jl ONCE per (i, j, l) — O(n^3) atomics total!
            if (l_valid) {
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) {
                        if (g_il[t] != 0.0) atomicAdd(&G[(int64_t)(c0 + t) * N + p_il], g_il[t]);
                        if (g_jl[t] != 0.0) atomicAdd(&G[(int64_t)(c0 + t) * N + p_jl], g_jl[t]);
                    }
                }
            }
        }

        // Flush g_ij per warp
        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) {
            if (t < c_cnt) {
                double s = warp_reduce_sum(g_ij[t]);
                if (lane == 0 && s != 0.0) atomicAdd(&G[(int64_t)(c0 + t) * N + p_ij], s);
            }
        }
    }
}

// Kernel B of 2-Read Hybrid: Balanced 4-warp Zero-Atomic Region-1 Gather for G[k, l] <- (u, v)
template <int R_TILE>
__global__ void hom_adjoint_hybrid_B_kernel(
    const double* __restrict__ y,          // [m]
    const double* __restrict__ R,          // [r, N]
    const int64_t* __restrict__ pair_off,  // [N + 1]
    const int32_t* __restrict__ tile_k,    // [W]
    const int32_t* __restrict__ tile_l0,   // [W]
    double* __restrict__ G,                // [r, N] (adds into G from Kernel A)
    int M, int64_t N, int r, int64_t W
) {
    __shared__ double smem_hb[4][32][R_TILE];
    int64_t wid = blockIdx.x;
    if (wid >= W) return;

    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    int k = tile_k[wid];
    int l0 = tile_l0[wid];
    int l = l0 + lane;
    bool active = (l < M);
    int64_t p_kl = active ? pair_idx_dev(k, l, M) : 0;

    for (int c0 = 0; c0 < r; c0 += R_TILE) {
        int c_cnt = (c0 + R_TILE <= r) ? R_TILE : (r - c0);
        double acc[R_TILE];
        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) acc[t] = 0.0;

        for (int u = warp_in_blk; u <= k; u += 4) {
            int64_t r_row = pair_idx_dev(u, u, M) - u;
            for (int v = u; v <= k; ++v) {
                int64_t y_base = idx4_base_dev(u, v, k, M, pair_off);
                bool skip = (u == k && v == k && l == k);
                double yv = (active && !skip) ? y[y_base + (l - k)] : 0.0;
                int64_t pb = r_row + v;
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) {
                        acc[t] = fma(yv, R[(int64_t)(c0 + t) * N + pb], acc[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) {
            if (t < c_cnt) smem_hb[warp_in_blk][lane][t] = acc[t];
        }
        __syncthreads();
        if (warp_in_blk == 0 && active) {
            #pragma unroll
            for (int t = 0; t < R_TILE; ++t) {
                if (t < c_cnt) {
                    double tot = smem_hb[0][lane][t] + smem_hb[1][lane][t]
                               + smem_hb[2][lane][t] + smem_hb[3][lane][t];
                    G[(int64_t)(c0 + t) * N + p_kl] += tot;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 3C. 1-PASS STREAMING ADJOINT (P0-2 Patch: Reads y EXACTLY ONCE = 2.79 GB @ n=300!)
//     One block per pair (i, j); sweeps k in [j, M-1], l in [k, M-1] coalesced.
//     - G[i,j]: register/warp-reduced (4 atomics per block)
//     - G[i,k], G[j,k]: warp-reduced over l (O(n^3) atomics)
//     - G[i,l], G[j,l]: SMEM-reduced over k (O(n^3) atomics)
//     - G[k,l]: direct L2-resident FP64 atomicAdd (zero intra-block collision; G is <=2.9MB for r<=8!)
// ============================================================================
template <int R_TILE>
__global__ void hom_adjoint_1pass_kernel(
    const double* __restrict__ y,          // [m]
    const double* __restrict__ R,          // [r, N]
    const int64_t* __restrict__ pair_off,  // [N + 1]
    const int32_t* __restrict__ pair_i,    // [N]
    const int32_t* __restrict__ pair_j,    // [N]
    double* __restrict__ G,                // [r, N] (zero-initialized)
    int M, int64_t N, int r
) {
    extern __shared__ double smem[];
    double* smem_il = smem;
    double* smem_jl = smem + (size_t)M * R_TILE;

    int64_t bid = blockIdx.x;
    if (bid >= N) return;

    int i = pair_i[bid];
    int j = pair_j[bid];
    int eq_ij = (i == j);

    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int num_warps = blockDim.x >> 5;

    int64_t p_ij = bid;
    int64_t ij_off = pair_off[p_ij];
    int64_t L_j = M - j;
    int64_t p_i_row = pair_idx_dev(i, i, M) - i;
    int64_t p_j_row = pair_idx_dev(j, j, M) - j;

    for (int c0 = 0; c0 < r; c0 += R_TILE) {
        int c_cnt = (c0 + R_TILE <= r) ? R_TILE : (r - c0);

        for (int idx = tid; idx < (M - j) * R_TILE; idx += blockDim.x) {
            smem_il[idx] = 0.0;
            smem_jl[idx] = 0.0;
        }
        __syncthreads();

        double r_ij[R_TILE];
        double g_ij[R_TILE];
        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) {
            r_ij[t] = (t < c_cnt) ? R[(int64_t)(c0 + t) * N + p_ij] : 0.0;
            g_ij[t] = 0.0;
        }

        for (int k = j + warp_in_blk; k < M; k += num_warps) {
            int eq_jk = (j == k);
            int64_t dk = k - j;
            int64_t y_base = ij_off + (dk * (2 * L_j - dk + 1)) / 2;
            int64_t p_k_row = pair_idx_dev(k, k, M) - k;
            int64_t p_ik = p_i_row + k;
            int64_t p_jk = p_j_row + k;

            double r_ik[R_TILE], r_jk[R_TILE];
            #pragma unroll
            for (int t = 0; t < R_TILE; ++t) {
                r_ik[t] = (t < c_cnt) ? R[(int64_t)(c0 + t) * N + p_ik] : 0.0;
                r_jk[t] = (t < c_cnt) ? R[(int64_t)(c0 + t) * N + p_jk] : 0.0;
            }

            double g_ik[R_TILE], g_jk[R_TILE];
            #pragma unroll
            for (int t = 0; t < R_TILE; ++t) {
                g_ik[t] = 0.0;
                g_jk[t] = 0.0;
            }

            for (int l = k + lane; l < M; l += 32) {
                int eq_kl = (k == l);
                double yv = y[y_base + (l - k)];
                int64_t p_kl = p_k_row + l;
                int64_t p_jl = p_j_row + l;
                int64_t p_il = p_i_row + l;

                // Split 1: G[i,j] += yv * R[k,l]; and if p_ij != p_kl: G[k,l] += yv * R[i,j]
                bool same_s1 = (p_ij == p_kl);
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) {
                        g_ij[t] = fma(yv, R[(int64_t)(c0 + t) * N + p_kl], g_ij[t]);
                        if (!same_s1) {
                            atomicAdd(&G[(int64_t)(c0 + t) * N + p_kl], yv * r_ij[t]);
                        }
                    }
                }

                // Split 2: ((i,k), (j,l)) active iff !eq_jk
                if (!eq_jk) {
                    if (eq_ij && eq_kl) {
                        #pragma unroll
                        for (int t = 0; t < R_TILE; ++t) {
                            if (t < c_cnt) g_ik[t] = fma(yv, r_ik[t], g_ik[t]);
                        }
                    } else {
                        #pragma unroll
                        for (int t = 0; t < R_TILE; ++t) {
                            if (t < c_cnt) {
                                g_ik[t] = fma(yv, R[(int64_t)(c0 + t) * N + p_jl], g_ik[t]);
                                atomicAdd(&smem_jl[(l - j) * R_TILE + t], yv * r_ik[t]);
                            }
                        }
                    }
                }

                // Split 3: ((i,l), (j,k)) active iff !eq_ij && !eq_kl
                if (!eq_ij && !eq_kl) {
                    #pragma unroll
                    for (int t = 0; t < R_TILE; ++t) {
                        if (t < c_cnt) {
                            g_jk[t] = fma(yv, R[(int64_t)(c0 + t) * N + p_il], g_jk[t]);
                            atomicAdd(&smem_il[(l - j) * R_TILE + t], yv * r_jk[t]);
                        }
                    }
                }
            }

            if (!eq_jk) {
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) {
                        double s = warp_reduce_sum(g_ik[t]);
                        if (lane == 0 && s != 0.0) atomicAdd(&G[(int64_t)(c0 + t) * N + p_ik], s);
                    }
                }
            }
            if (!eq_ij) {
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) {
                        double s = warp_reduce_sum(g_jk[t]);
                        if (lane == 0 && s != 0.0) atomicAdd(&G[(int64_t)(c0 + t) * N + p_jk], s);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) {
            if (t < c_cnt) {
                double s = warp_reduce_sum(g_ij[t]);
                if (lane == 0 && s != 0.0) atomicAdd(&G[(int64_t)(c0 + t) * N + p_ij], s);
            }
        }

        __syncthreads();

        int span = M - j;
        for (int idx = tid; idx < span * c_cnt; idx += blockDim.x) {
            int dl = idx / c_cnt;
            int t = idx % c_cnt;
            int l = j + dl;
            double v_il = smem_il[dl * R_TILE + t];
            double v_jl = smem_jl[dl * R_TILE + t];
            if (v_il != 0.0) atomicAdd(&G[(int64_t)(c0 + t) * N + (p_i_row + l)], v_il);
            if (v_jl != 0.0) atomicAdd(&G[(int64_t)(c0 + t) * N + (p_j_row + l)], v_jl);
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. NAIVE O(n^4) ATOMIC SCATTER ADJOINT (for Fig. 2 roofline ablation only!)
// ============================================================================
__global__ void hom_adjoint_naive_atomic_kernel(
    const double* __restrict__ y,
    const double* __restrict__ R,
    const int64_t* __restrict__ pair_off,
    const int32_t* __restrict__ tri_i,
    const int32_t* __restrict__ tri_j,
    const int32_t* __restrict__ tri_k,
    double* __restrict__ G,
    int M, int64_t N, int r, int64_t T
) {
    int64_t warp_id = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= T) return;

    int i = tri_i[warp_id];
    int j = tri_j[warp_id];
    int k = tri_k[warp_id];

    int64_t p_ij = pair_idx_dev(i, j, M);
    int64_t p_ik = pair_idx_dev(i, k, M);
    int64_t p_jk = pair_idx_dev(j, k, M);
    int64_t p_k_row = pair_idx_dev(k, k, M) - k;
    int64_t p_j_row = pair_idx_dev(j, j, M) - j;
    int64_t p_i_row = pair_idx_dev(i, i, M) - i;
    int64_t y_base = idx4_base_dev(i, j, k, M, pair_off);

    int eq_ij = (i == j);
    int eq_jk = (j == k);

    for (int l = k + lane; l < M; l += 32) {
        int eq_kl = (k == l);
        double yv = y[y_base + (l - k)];
        int64_t p_kl = p_k_row + l;
        int64_t p_jl = p_j_row + l;
        int64_t p_il = p_i_row + l;

        for (int c = 0; c < r; ++c) {
            const double* Rc = R + (int64_t)c * N;
            double* Gc = G + (int64_t)c * N;
            // Split 1
            if (p_ij == p_kl) {
                atomicAdd(&Gc[p_ij], yv * Rc[p_kl]);
            } else {
                atomicAdd(&Gc[p_ij], yv * Rc[p_kl]);
                atomicAdd(&Gc[p_kl], yv * Rc[p_ij]);
            }
            // Split 2
            if (!eq_jk) {
                if (p_ik == p_jl) {
                    atomicAdd(&Gc[p_ik], yv * Rc[p_jl]);
                } else {
                    atomicAdd(&Gc[p_ik], yv * Rc[p_jl]);
                    atomicAdd(&Gc[p_jl], yv * Rc[p_ik]);
                }
            }
            // Split 3
            if (!eq_ij && !eq_kl) {
                atomicAdd(&Gc[p_jk], yv * Rc[p_il]);
                atomicAdd(&Gc[p_il], yv * Rc[p_jk]);
            }
        }
    }
}

// ============================================================================
// 5. STRICT BQP DEGREE-4 FORWARD & ZERO-ATOMIC GATHER ADJOINT
//    Strict indices 0 <= i < j < k < l < n; R2 has shape [r, N2] (strict pairs).
//    NO multiplicity cases at all!
// ============================================================================
template <int R_TILE>
__global__ void bqp4_forward_kernel(
    const double* __restrict__ R2,         // [r, N2]
    const int64_t* __restrict__ spair_off, // [N2 + 1]
    const int32_t* __restrict__ tri_i,     // [T3]
    const int32_t* __restrict__ tri_j,     // [T3]
    const int32_t* __restrict__ tri_k,     // [T3]
    double* __restrict__ u4,               // [m4]
    int n, int64_t N2, int r, int64_t T3
) {
    int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= T3) return;

    int i = tri_i[wid];
    int j = tri_j[wid];
    int k = tri_k[wid];
    if (k + 1 >= n) return;

    int64_t p_ij = spair_idx_dev(i, j, n);
    int64_t p_ik = spair_idx_dev(i, k, n);
    int64_t p_jk = spair_idx_dev(j, k, n);
    int64_t p_k_row = spair_idx_dev(k, k + 1, n) - (k + 1);
    int64_t p_j_row = spair_idx_dev(j, j + 1, n) - (j + 1);
    int64_t p_i_row = spair_idx_dev(i, i + 1, n) - (i + 1);
    int64_t u_base = sidx4_base_dev(i, j, k, n, spair_off);

    for (int l = k + 1 + lane; l < n; l += 32) {
        double d1 = 0.0, d2 = 0.0, d3 = 0.0;
        int64_t p_kl = p_k_row + l;
        int64_t p_jl = p_j_row + l;
        int64_t p_il = p_i_row + l;
        for (int c0 = 0; c0 < r; c0 += R_TILE) {
            int c_end = (c0 + R_TILE < r) ? (c0 + R_TILE) : r;
            #pragma unroll 4
            for (int c = c0; c < c_end; ++c) {
                const double* Rc = R2 + (int64_t)c * N2;
                d1 = fma(Rc[p_ij], Rc[p_kl], d1);
                d2 = fma(Rc[p_ik], Rc[p_jl], d2);
                d3 = fma(Rc[p_jk], Rc[p_il], d3);
            }
        }
        u4[u_base + (l - k - 1)] = 2.0 * (d1 + d2 + d3);
    }
}

// BQP4 Balanced 4-Warp Zero-Atomic Gather Pass 1 (Regions 3, 5, 6 with strict inequalities)
template <int R_TILE>
__global__ void bqp4_adjoint_gather_pass1_kernel(
    const double* __restrict__ y4,
    const double* __restrict__ R2,
    const int64_t* __restrict__ spair_off,
    const int32_t* __restrict__ spair_p,
    const int32_t* __restrict__ spair_q,
    double* __restrict__ G2,
    int n, int64_t N2, int r
) {
    __shared__ double smem_w[4][R_TILE];
    int64_t a = blockIdx.x;
    if (a >= N2) return;

    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    int p = spair_p[a];
    int q = spair_q[a];

    for (int c0 = 0; c0 < r; c0 += R_TILE) {
        int c_cnt = (c0 + R_TILE <= r) ? R_TILE : (r - c0);
        double acc[R_TILE];
        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) acc[t] = 0.0;

        if (q + 1 < n) {
            for (int u = warp_in_blk; u < p; u += 4) {
                int64_t y_base = sidx4_base_dev(u, p, q, n, spair_off);
                int64_t r_row = spair_idx_dev(u, u + 1, n) - (u + 1);
                for (int v = q + 1 + lane; v < n; v += 32) {
                    double yv = y4[y_base + (v - q - 1)];
                    int64_t pb = r_row + v;
                    #pragma unroll
                    for (int t = 0; t < R_TILE; ++t) {
                        if (t < c_cnt) acc[t] = fma(yv, R2[(int64_t)(c0 + t) * N2 + pb], acc[t]);
                    }
                }
            }
            for (int u = p + 1 + warp_in_blk; u < q; u += 4) {
                int64_t y_base = sidx4_base_dev(p, u, q, n, spair_off);
                int64_t r_row = spair_idx_dev(u, u + 1, n) - (u + 1);
                for (int v = q + 1 + lane; v < n; v += 32) {
                    double yv = y4[y_base + (v - q - 1)];
                    int64_t pb = r_row + v;
                    #pragma unroll
                    for (int t = 0; t < R_TILE; ++t) {
                        if (t < c_cnt) acc[t] = fma(yv, R2[(int64_t)(c0 + t) * N2 + pb], acc[t]);
                    }
                }
            }
            int64_t pq_off = spair_off[a];
            int64_t L_q = n - (q + 1);
            for (int u = q + 1 + warp_in_blk; u < n - 1; u += 4) {
                int64_t du = u - (q + 1);
                int64_t y_base = pq_off + (du * (2 * L_q - du - 1)) / 2;
                int64_t r_row = spair_idx_dev(u, u + 1, n) - (u + 1);
                for (int v = u + 1 + lane; v < n; v += 32) {
                    double yv = y4[y_base + (v - u - 1)];
                    int64_t pb = r_row + v;
                    #pragma unroll
                    for (int t = 0; t < R_TILE; ++t) {
                        if (t < c_cnt) acc[t] = fma(yv, R2[(int64_t)(c0 + t) * N2 + pb], acc[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) {
            if (t < c_cnt) {
                double s = warp_reduce_sum(acc[t]);
                if (lane == 0) smem_w[warp_in_blk][t] = s;
            }
        }
        __syncthreads();
        if (tid < c_cnt) {
            G2[(int64_t)(c0 + tid) * N2 + a] =
                smem_w[0][tid] + smem_w[1][tid] + smem_w[2][tid] + smem_w[3][tid];
        }
        __syncthreads();
    }
}

// BQP4 Balanced 4-Warp Zero-Atomic Gather Pass 2 (Regions 1, 2, 4 with strict inequalities)
template <int R_TILE>
__global__ void bqp4_adjoint_gather_pass2_kernel(
    const double* __restrict__ y4,
    const double* __restrict__ R2,
    const int64_t* __restrict__ spair_off,
    const int32_t* __restrict__ tile_p,
    const int32_t* __restrict__ tile_q0,
    double* __restrict__ G2,
    int n, int64_t N2, int r, int64_t W
) {
    __shared__ double smem_p2[4][32][R_TILE];
    int64_t wid = blockIdx.x;
    if (wid >= W) return;

    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    int p = tile_p[wid];
    int q0 = tile_q0[wid];
    int q = q0 + lane;
    int q_max = (q0 + 31 < n - 1) ? (q0 + 31) : (n - 1);
    bool active = (q < n);
    int64_t a = active ? spair_idx_dev(p, q, n) : 0;

    for (int c0 = 0; c0 < r; c0 += R_TILE) {
        int c_cnt = (c0 + R_TILE <= r) ? R_TILE : (r - c0);
        double acc[R_TILE];
        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) acc[t] = 0.0;

        for (int u = warp_in_blk; u < p; u += 4) {
            int64_t r_row = spair_idx_dev(u, u + 1, n) - (u + 1);
            for (int v = u + 1; v < p; ++v) {
                int64_t y_base = sidx4_base_dev(u, v, p, n, spair_off);
                double yv = active ? y4[y_base + (q - p - 1)] : 0.0;
                int64_t pb = r_row + v;
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) acc[t] = fma(yv, R2[(int64_t)(c0 + t) * N2 + pb], acc[t]);
                }
            }
        }
        for (int u = warp_in_blk; u < p; u += 4) {
            int64_t r_row = spair_idx_dev(u, u + 1, n) - (u + 1);
            int64_t up_off = spair_off[spair_idx_dev(u, p, n)];
            int64_t L_p = n - (p + 1);
            for (int v = p + 1; v < q_max; ++v) {
                int64_t dv = v - (p + 1);
                int64_t y_base = up_off + (dv * (2 * L_p - dv - 1)) / 2;
                double yv = (active && v < q) ? y4[y_base + (q - v - 1)] : 0.0;
                int64_t pb = r_row + v;
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) acc[t] = fma(yv, R2[(int64_t)(c0 + t) * N2 + pb], acc[t]);
                }
            }
        }
        for (int u = p + 1 + warp_in_blk; u < q_max; u += 4) {
            int64_t r_row = spair_idx_dev(u, u + 1, n) - (u + 1);
            int64_t pu_off = spair_off[spair_idx_dev(p, u, n)];
            int64_t L_u = n - (u + 1);
            for (int v = u + 1; v < q_max; ++v) {
                int64_t dv = v - (u + 1);
                int64_t y_base = pu_off + (dv * (2 * L_u - dv - 1)) / 2;
                double yv = (active && v < q) ? y4[y_base + (q - v - 1)] : 0.0;
                int64_t pb = r_row + v;
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) acc[t] = fma(yv, R2[(int64_t)(c0 + t) * N2 + pb], acc[t]);
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) {
            if (t < c_cnt) smem_p2[warp_in_blk][lane][t] = acc[t];
        }
        __syncthreads();
        if (warp_in_blk == 0 && active) {
            #pragma unroll
            for (int t = 0; t < R_TILE; ++t) {
                if (t < c_cnt) {
                    G2[(int64_t)(c0 + t) * N2 + a] +=
                        smem_p2[0][lane][t] + smem_p2[1][lane][t]
                      + smem_p2[2][lane][t] + smem_p2[3][lane][t];
                }
            }
        }
        __syncthreads();
    }
}

// BQP4 1-Pass Streaming Adjoint (reads y4 ONCE, SMEM reduces G[i,l]/G[j,l], L2 atomicAdd G[k,l])
template <int R_TILE>
__global__ void bqp4_adjoint_1pass_kernel(
    const double* __restrict__ y4,
    const double* __restrict__ R2,
    const int64_t* __restrict__ spair_off,
    const int32_t* __restrict__ spair_i,
    const int32_t* __restrict__ spair_j,
    double* __restrict__ G2,
    int n, int64_t N2, int r
) {
    extern __shared__ double smem[];
    double* smem_il = smem;
    double* smem_jl = smem + (size_t)n * R_TILE;

    int64_t bid = blockIdx.x;
    if (bid >= N2) return;

    int i = spair_i[bid];
    int j = spair_j[bid];
    if (j + 2 >= n) return;

    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int num_warps = blockDim.x >> 5;

    int64_t p_ij = bid;
    int64_t ij_off = spair_off[p_ij];
    int64_t L_j = n - (j + 1);
    int64_t p_i_row = spair_idx_dev(i, i + 1, n) - (i + 1);
    int64_t p_j_row = spair_idx_dev(j, j + 1, n) - (j + 1);

    int span = n - (j + 2);
    for (int c0 = 0; c0 < r; c0 += R_TILE) {
        int c_cnt = (c0 + R_TILE <= r) ? R_TILE : (r - c0);

        for (int idx = tid; idx < span * R_TILE; idx += blockDim.x) {
            smem_il[idx] = 0.0;
            smem_jl[idx] = 0.0;
        }
        __syncthreads();

        double r_ij[R_TILE], g_ij[R_TILE];
        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) {
            r_ij[t] = (t < c_cnt) ? R2[(int64_t)(c0 + t) * N2 + p_ij] : 0.0;
            g_ij[t] = 0.0;
        }

        for (int k = j + 1 + warp_in_blk; k < n - 1; k += num_warps) {
            int64_t dk = k - (j + 1);
            int64_t y_base = ij_off + (dk * (2 * L_j - dk - 1)) / 2;
            int64_t p_k_row = spair_idx_dev(k, k + 1, n) - (k + 1);
            int64_t p_ik = p_i_row + k;
            int64_t p_jk = p_j_row + k;

            double r_ik[R_TILE], r_jk[R_TILE], g_ik[R_TILE], g_jk[R_TILE];
            #pragma unroll
            for (int t = 0; t < R_TILE; ++t) {
                r_ik[t] = (t < c_cnt) ? R2[(int64_t)(c0 + t) * N2 + p_ik] : 0.0;
                r_jk[t] = (t < c_cnt) ? R2[(int64_t)(c0 + t) * N2 + p_jk] : 0.0;
                g_ik[t] = 0.0;
                g_jk[t] = 0.0;
            }

            for (int l = k + 1 + lane; l < n; l += 32) {
                double yv = y4[y_base + (l - k - 1)];
                int64_t p_kl = p_k_row + l;
                int64_t p_jl = p_j_row + l;
                int64_t p_il = p_i_row + l;
                int dl = l - (j + 2);
                #pragma unroll
                for (int t = 0; t < R_TILE; ++t) {
                    if (t < c_cnt) {
                        g_ij[t] = fma(yv, R2[(int64_t)(c0 + t) * N2 + p_kl], g_ij[t]);
                        atomicAdd(&G2[(int64_t)(c0 + t) * N2 + p_kl], yv * r_ij[t]);
                        g_ik[t] = fma(yv, R2[(int64_t)(c0 + t) * N2 + p_jl], g_ik[t]);
                        atomicAdd(&smem_jl[dl * R_TILE + t], yv * r_ik[t]);
                        g_jk[t] = fma(yv, R2[(int64_t)(c0 + t) * N2 + p_il], g_jk[t]);
                        atomicAdd(&smem_il[dl * R_TILE + t], yv * r_jk[t]);
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < R_TILE; ++t) {
                if (t < c_cnt) {
                    double s_ik = warp_reduce_sum(g_ik[t]);
                    double s_jk = warp_reduce_sum(g_jk[t]);
                    if (lane == 0) {
                        if (s_ik != 0.0) atomicAdd(&G2[(int64_t)(c0 + t) * N2 + p_ik], s_ik);
                        if (s_jk != 0.0) atomicAdd(&G2[(int64_t)(c0 + t) * N2 + p_jk], s_jk);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < R_TILE; ++t) {
            if (t < c_cnt) {
                double s_ij = warp_reduce_sum(g_ij[t]);
                if (lane == 0 && s_ij != 0.0) atomicAdd(&G2[(int64_t)(c0 + t) * N2 + p_ij], s_ij);
            }
        }

        __syncthreads();
        for (int idx = tid; idx < span * c_cnt; idx += blockDim.x) {
            int dl = idx / c_cnt;
            int t = idx % c_cnt;
            int l = j + 2 + dl;
            double v_il = smem_il[dl * R_TILE + t];
            double v_jl = smem_jl[dl * R_TILE + t];
            if (v_il != 0.0) atomicAdd(&G2[(int64_t)(c0 + t) * N2 + (p_i_row + l)], v_il);
            if (v_jl != 0.0) atomicAdd(&G2[(int64_t)(c0 + t) * N2 + (p_j_row + l)], v_jl);
        }
        __syncthreads();
    }
}

// BQP degree-3 forward & adjoint (0 <= i < j < k < n, O(n^3 r))
__global__ void bqp3_forward_kernel(
    const double* __restrict__ R1,     // [r, n]
    const double* __restrict__ R2,     // [r, N2]
    const int64_t* __restrict__ s3_off,// [n + 1]
    const int32_t* __restrict__ spair_i,// [N2]
    const int32_t* __restrict__ spair_j,// [N2]
    double* __restrict__ u3,           // [m3]
    int n, int64_t N2, int r
) {
    int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= N2) return;
    int i = spair_i[wid];
    int j = spair_j[wid];
    if (j + 1 >= n) return;

    int64_t p_ij = wid;
    int64_t p_j_row = spair_idx_dev(j, j + 1, n) - (j + 1);
    int64_t p_i_row = spair_idx_dev(i, i + 1, n) - (i + 1);
    int64_t u_base = sidx3_base_dev(i, j, n, s3_off);

    for (int k = j + 1 + lane; k < n; k += 32) {
        double s = 0.0;
        int64_t p_jk = p_j_row + k;
        int64_t p_ik = p_i_row + k;
        for (int c = 0; c < r; ++c) {
            const double* R1c = R1 + (int64_t)c * n;
            const double* R2c = R2 + (int64_t)c * N2;
            s = fma(R1c[i], R2c[p_jk], s);
            s = fma(R1c[j], R2c[p_ik], s);
            s = fma(R1c[k], R2c[p_ij], s);
        }
        u3[u_base + (k - j - 1)] = 2.0 * s;
    }
}

__global__ void bqp3_adjoint_kernel(
    const double* __restrict__ y3,
    const double* __restrict__ R1,
    const double* __restrict__ R2,
    const int64_t* __restrict__ s3_off,
    const int32_t* __restrict__ spair_i,
    const int32_t* __restrict__ spair_j,
    double* __restrict__ G1, // [r, n]
    double* __restrict__ G2, // [r, N2]
    int n, int64_t N2, int r
) {
    int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= N2) return;
    int i = spair_i[wid];
    int j = spair_j[wid];
    if (j + 1 >= n) return;

    int64_t p_ij = wid;
    int64_t p_j_row = spair_idx_dev(j, j + 1, n) - (j + 1);
    int64_t p_i_row = spair_idx_dev(i, i + 1, n) - (i + 1);
    int64_t y_base = sidx3_base_dev(i, j, n, s3_off);

    for (int c = 0; c < r; ++c) {
        const double* R1c = R1 + (int64_t)c * n;
        const double* R2c = R2 + (int64_t)c * N2;
        double* G1c = G1 + (int64_t)c * n;
        double* G2c = G2 + (int64_t)c * N2;

        double r1_i = R1c[i];
        double r1_j = R1c[j];
        double r2_ij = R2c[p_ij];
        double acc_g1_i = 0.0, acc_g1_j = 0.0, acc_g2_ij = 0.0;

        for (int k = j + 1 + lane; k < n; k += 32) {
            double yv = y3[y_base + (k - j - 1)];
            int64_t p_jk = p_j_row + k;
            int64_t p_ik = p_i_row + k;
            acc_g1_i = fma(yv, R2c[p_jk], acc_g1_i);
            acc_g1_j = fma(yv, R2c[p_ik], acc_g1_j);
            acc_g2_ij = fma(yv, R1c[k], acc_g2_ij);
            atomicAdd(&G1c[k], yv * r2_ij);
            atomicAdd(&G2c[p_jk], yv * r1_i);
            atomicAdd(&G2c[p_ik], yv * r1_j);
        }
        acc_g1_i = warp_reduce_sum(acc_g1_i);
        acc_g1_j = warp_reduce_sum(acc_g1_j);
        acc_g2_ij = warp_reduce_sum(acc_g2_ij);
        if (lane == 0) {
            atomicAdd(&G1c[i], acc_g1_i);
            atomicAdd(&G1c[j], acc_g1_j);
            atomicAdd(&G2c[p_ij], acc_g2_ij);
        }
    }
}

// ============================================================================
// 6. SPHERE IDEAL OPERATORS S_sph(z) AND S_sph^T(lambda)
//    M = n + 1 (index 0 is constant 1, indices 1..n are x_1..x_n).
//    For beta = (i <= j):
//      (S z)_beta = sum_{t=1}^{M-1} z[sort(t,t,i,j)] - z[idx4(0,0,i,j)]
// ============================================================================
__global__ void sphere_ideal_S_kernel(
    const double* __restrict__ z,          // [m]
    const int64_t* __restrict__ pair_off,  // [N + 1]
    const int32_t* __restrict__ pair_i,    // [N]
    const int32_t* __restrict__ pair_j,    // [N]
    double* __restrict__ out,              // [N]
    int M, int64_t N
) {
    int64_t beta = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (beta >= N) return;

    int i = pair_i[beta];
    int j = pair_j[beta];

    double acc = 0.0;
    for (int t = 1 + lane; t < M; t += 32) {
        int64_t idx;
        if (t <= i) {
            idx = idx4_base_dev(t, t, i, M, pair_off) + (j - i);
        } else if (t <= j) {
            idx = idx4_base_dev(i, t, t, M, pair_off) + (j - t);
        } else {
            idx = idx4_base_dev(i, j, t, M, pair_off); // l == t
        }
        acc += z[idx];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        int64_t idx0 = idx4_base_dev(0, 0, i, M, pair_off) + (j - i);
        out[beta] = acc - z[idx0];
    }
}

__global__ void sphere_ideal_ST_kernel(
    const double* __restrict__ lam,        // [N]
    const int64_t* __restrict__ pair_off,  // [N + 1]
    const int32_t* __restrict__ pair_i,    // [N]
    const int32_t* __restrict__ pair_j,    // [N]
    double* __restrict__ out,              // [m] (adds into out; zero-init if needed)
    int M, int64_t N
) {
    int64_t beta = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (beta >= N) return;

    int i = pair_i[beta];
    int j = pair_j[beta];
    double lv = lam[beta];
    if (lv == 0.0) return;

    if (lane == 0) {
        int64_t idx0 = idx4_base_dev(0, 0, i, M, pair_off) + (j - i);
        atomicAdd(&out[idx0], -lv);
    }
    for (int t = 1 + lane; t < M; t += 32) {
        int64_t idx;
        if (t <= i) {
            idx = idx4_base_dev(t, t, i, M, pair_off) + (j - i);
        } else if (t <= j) {
            idx = idx4_base_dev(i, t, t, M, pair_off) + (j - t);
        } else {
            idx = idx4_base_dev(i, j, t, M, pair_off);
        }
        atomicAdd(&out[idx], lv);
    }
}

} // namespace

// ============================================================================
// PyTorch C++ Bindings
// ============================================================================

void hom_forward_cuda(
    torch::Tensor R, torch::Tensor pair_off,
    torch::Tensor tri_i, torch::Tensor tri_j, torch::Tensor tri_k,
    torch::Tensor u, int64_t M
) {
    int64_t r = R.size(0);
    int64_t N = R.size(1);
    int64_t T = tri_i.size(0);
    int threads = 256;
    int warps_per_blk = threads / 32;
    int blocks = (int)((T + warps_per_blk - 1) / warps_per_blk);
    hom_forward_kernel<16><<<blocks, threads>>>(
        R.data_ptr<double>(), pair_off.data_ptr<int64_t>(),
        tri_i.data_ptr<int32_t>(), tri_j.data_ptr<int32_t>(), tri_k.data_ptr<int32_t>(),
        u.data_ptr<double>(), (int)M, N, (int)r, T
    );
}

void hom_adjoint_gather_cuda(
    torch::Tensor y, torch::Tensor R, torch::Tensor pair_off,
    torch::Tensor pair_p, torch::Tensor pair_q,
    torch::Tensor tile_p, torch::Tensor tile_q0,
    torch::Tensor G, int64_t M
) {
    int64_t r = R.size(0);
    int64_t N = R.size(1);
    int64_t W = tile_p.size(0);

    hom_adjoint_gather_pass1_kernel<8><<<(int)N, 128>>>(
        y.data_ptr<double>(), R.data_ptr<double>(), pair_off.data_ptr<int64_t>(),
        pair_p.data_ptr<int32_t>(), pair_q.data_ptr<int32_t>(),
        G.data_ptr<double>(), (int)M, N, (int)r
    );

    hom_adjoint_gather_pass2_kernel<8><<<(int)W, 128>>>(
        y.data_ptr<double>(), R.data_ptr<double>(), pair_off.data_ptr<int64_t>(),
        tile_p.data_ptr<int32_t>(), tile_q0.data_ptr<int32_t>(),
        G.data_ptr<double>(), (int)M, N, (int)r, W
    );
}

void hom_adjoint_hybrid_cuda(
    torch::Tensor y, torch::Tensor R, torch::Tensor pair_off,
    torch::Tensor pair_i, torch::Tensor pair_j,
    torch::Tensor tile_k, torch::Tensor tile_l0,
    torch::Tensor G, int64_t M
) {
    int64_t r = R.size(0);
    int64_t N = R.size(1);
    int64_t W = tile_k.size(0);
    G.zero_();

    hom_adjoint_hybrid_A_kernel<8><<<(int)N, 256>>>(
        y.data_ptr<double>(), R.data_ptr<double>(), pair_off.data_ptr<int64_t>(),
        pair_i.data_ptr<int32_t>(), pair_j.data_ptr<int32_t>(),
        G.data_ptr<double>(), (int)M, N, (int)r
    );

    hom_adjoint_hybrid_B_kernel<8><<<(int)W, 128>>>(
        y.data_ptr<double>(), R.data_ptr<double>(), pair_off.data_ptr<int64_t>(),
        tile_k.data_ptr<int32_t>(), tile_l0.data_ptr<int32_t>(),
        G.data_ptr<double>(), (int)M, N, (int)r, W
    );
}

void hom_adjoint_1pass_cuda(
    torch::Tensor y, torch::Tensor R, torch::Tensor pair_off,
    torch::Tensor pair_i, torch::Tensor pair_j,
    torch::Tensor G, int64_t M
) {
    int64_t r = R.size(0);
    int64_t N = R.size(1);
    G.zero_();
    constexpr int R_TILE = 8;
    size_t smem_bytes = (size_t)2 * (size_t)M * R_TILE * sizeof(double);
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            hom_adjoint_1pass_kernel<R_TILE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes
        );
    }
    hom_adjoint_1pass_kernel<R_TILE><<<(int)N, 128, smem_bytes>>>(
        y.data_ptr<double>(), R.data_ptr<double>(), pair_off.data_ptr<int64_t>(),
        pair_i.data_ptr<int32_t>(), pair_j.data_ptr<int32_t>(),
        G.data_ptr<double>(), (int)M, N, (int)r
    );
}

void bqp4_adjoint_1pass_cuda(
    torch::Tensor y4, torch::Tensor R2, torch::Tensor spair_off,
    torch::Tensor spair_i, torch::Tensor spair_j,
    torch::Tensor G2, int64_t n
) {
    int64_t r = R2.size(0);
    int64_t N2 = R2.size(1);
    G2.zero_();
    constexpr int R_TILE = 8;
    size_t smem_bytes = (size_t)2 * (size_t)n * R_TILE * sizeof(double);
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            bqp4_adjoint_1pass_kernel<R_TILE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes
        );
    }
    bqp4_adjoint_1pass_kernel<R_TILE><<<(int)N2, 128, smem_bytes>>>(
        y4.data_ptr<double>(), R2.data_ptr<double>(), spair_off.data_ptr<int64_t>(),
        spair_i.data_ptr<int32_t>(), spair_j.data_ptr<int32_t>(),
        G2.data_ptr<double>(), (int)n, N2, (int)r
    );
}

void hom_adjoint_naive_atomic_cuda(
    torch::Tensor y, torch::Tensor R, torch::Tensor pair_off,
    torch::Tensor tri_i, torch::Tensor tri_j, torch::Tensor tri_k,
    torch::Tensor G, int64_t M
) {
    int64_t r = R.size(0);
    int64_t N = R.size(1);
    int64_t T = tri_i.size(0);
    G.zero_();
    int threads = 256;
    int warps_per_blk = threads / 32;
    int blocks = (int)((T + warps_per_blk - 1) / warps_per_blk);
    hom_adjoint_naive_atomic_kernel<<<blocks, threads>>>(
        y.data_ptr<double>(), R.data_ptr<double>(), pair_off.data_ptr<int64_t>(),
        tri_i.data_ptr<int32_t>(), tri_j.data_ptr<int32_t>(), tri_k.data_ptr<int32_t>(),
        G.data_ptr<double>(), (int)M, N, (int)r, T
    );
}

void bqp4_forward_cuda(
    torch::Tensor R2, torch::Tensor spair_off,
    torch::Tensor tri_i, torch::Tensor tri_j, torch::Tensor tri_k,
    torch::Tensor u4, int64_t n
) {
    int64_t r = R2.size(0);
    int64_t N2 = R2.size(1);
    int64_t T3 = tri_i.size(0);
    int threads = 256;
    int warps_per_blk = threads / 32;
    int blocks = (int)((T3 + warps_per_blk - 1) / warps_per_blk);
    bqp4_forward_kernel<16><<<blocks, threads>>>(
        R2.data_ptr<double>(), spair_off.data_ptr<int64_t>(),
        tri_i.data_ptr<int32_t>(), tri_j.data_ptr<int32_t>(), tri_k.data_ptr<int32_t>(),
        u4.data_ptr<double>(), (int)n, N2, (int)r, T3
    );
}

void bqp4_adjoint_gather_cuda(
    torch::Tensor y4, torch::Tensor R2, torch::Tensor spair_off,
    torch::Tensor spair_p, torch::Tensor spair_q,
    torch::Tensor tile_p, torch::Tensor tile_q0,
    torch::Tensor G2, int64_t n
) {
    int64_t r = R2.size(0);
    int64_t N2 = R2.size(1);
    int64_t W = tile_p.size(0);

    bqp4_adjoint_gather_pass1_kernel<8><<<(int)N2, 128>>>(
        y4.data_ptr<double>(), R2.data_ptr<double>(), spair_off.data_ptr<int64_t>(),
        spair_p.data_ptr<int32_t>(), spair_q.data_ptr<int32_t>(),
        G2.data_ptr<double>(), (int)n, N2, (int)r
    );

    bqp4_adjoint_gather_pass2_kernel<8><<<(int)W, 128>>>(
        y4.data_ptr<double>(), R2.data_ptr<double>(), spair_off.data_ptr<int64_t>(),
        tile_p.data_ptr<int32_t>(), tile_q0.data_ptr<int32_t>(),
        G2.data_ptr<double>(), (int)n, N2, (int)r, W
    );
}

void bqp3_forward_cuda(
    torch::Tensor R1, torch::Tensor R2, torch::Tensor s3_off,
    torch::Tensor spair_i, torch::Tensor spair_j, torch::Tensor u3, int64_t n
) {
    int64_t r = R1.size(0);
    int64_t N2 = R2.size(1);
    int threads = 256;
    int warps_per_blk = threads / 32;
    int blocks = (int)((N2 + warps_per_blk - 1) / warps_per_blk);
    bqp3_forward_kernel<<<blocks, threads>>>(
        R1.data_ptr<double>(), R2.data_ptr<double>(), s3_off.data_ptr<int64_t>(),
        spair_i.data_ptr<int32_t>(), spair_j.data_ptr<int32_t>(),
        u3.data_ptr<double>(), (int)n, N2, (int)r
    );
}

void bqp3_adjoint_cuda(
    torch::Tensor y3, torch::Tensor R1, torch::Tensor R2, torch::Tensor s3_off,
    torch::Tensor spair_i, torch::Tensor spair_j,
    torch::Tensor G1, torch::Tensor G2, int64_t n
) {
    int64_t r = R1.size(0);
    int64_t N2 = R2.size(1);
    int threads = 256;
    int warps_per_blk = threads / 32;
    int blocks = (int)((N2 + warps_per_blk - 1) / warps_per_blk);
    bqp3_adjoint_kernel<<<blocks, threads>>>(
        y3.data_ptr<double>(), R1.data_ptr<double>(), R2.data_ptr<double>(),
        s3_off.data_ptr<int64_t>(), spair_i.data_ptr<int32_t>(), spair_j.data_ptr<int32_t>(),
        G1.data_ptr<double>(), G2.data_ptr<double>(), (int)n, N2, (int)r
    );
}

void sphere_ideal_S_cuda(
    torch::Tensor z, torch::Tensor pair_off,
    torch::Tensor pair_i, torch::Tensor pair_j,
    torch::Tensor out, int64_t M
) {
    int64_t N = pair_i.size(0);
    int threads = 256;
    int warps_per_blk = threads / 32;
    int blocks = (int)((N + warps_per_blk - 1) / warps_per_blk);
    sphere_ideal_S_kernel<<<blocks, threads>>>(
        z.data_ptr<double>(), pair_off.data_ptr<int64_t>(),
        pair_i.data_ptr<int32_t>(), pair_j.data_ptr<int32_t>(),
        out.data_ptr<double>(), (int)M, N
    );
}

void sphere_ideal_ST_cuda(
    torch::Tensor lam, torch::Tensor pair_off,
    torch::Tensor pair_i, torch::Tensor pair_j,
    torch::Tensor out, int64_t M
) {
    int64_t N = pair_i.size(0);
    int threads = 256;
    int warps_per_blk = threads / 32;
    int blocks = (int)((N + warps_per_blk - 1) / warps_per_blk);
    sphere_ideal_ST_kernel<<<blocks, threads>>>(
        lam.data_ptr<double>(), pair_off.data_ptr<int64_t>(),
        pair_i.data_ptr<int32_t>(), pair_j.data_ptr<int32_t>(),
        out.data_ptr<double>(), (int)M, N
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hom_forward", &hom_forward_cuda, "Homogenized 3-split M*(R R^T)");
    m.def("hom_adjoint_gather", &hom_adjoint_gather_cuda, "Zero-atomic pair-grouped gather M(y)R");
    m.def("hom_adjoint_hybrid", &hom_adjoint_hybrid_cuda, "2-Read hybrid M(y)R");
    m.def("hom_adjoint_1pass", &hom_adjoint_1pass_cuda, "1-Pass streaming M(y)R");
    m.def("hom_adjoint_naive_atomic", &hom_adjoint_naive_atomic_cuda, "Naive O(n^4) atomic scatter M(y)R");
    m.def("bqp4_forward", &bqp4_forward_cuda, "Strict BQP deg-4 M*(R2 R2^T)");
    m.def("bqp4_adjoint_gather", &bqp4_adjoint_gather_cuda, "Strict BQP deg-4 zero-atomic gather M(y4)R2");
    m.def("bqp4_adjoint_1pass", &bqp4_adjoint_1pass_cuda, "Strict BQP deg-4 1-pass streaming M(y4)R2");
    m.def("bqp3_forward", &bqp3_forward_cuda, "Strict BQP deg-3 forward");
    m.def("bqp3_adjoint", &bqp3_adjoint_cuda, "Strict BQP deg-3 adjoint");
    m.def("sphere_ideal_S", &sphere_ideal_S_cuda, "Sphere ideal operator S_sph(z)");
    m.def("sphere_ideal_ST", &sphere_ideal_ST_cuda, "Sphere ideal adjoint S_sph^T(lambda)");
}
