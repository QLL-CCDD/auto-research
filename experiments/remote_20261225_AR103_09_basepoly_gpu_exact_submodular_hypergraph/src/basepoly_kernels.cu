#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <math.h>
#include <float.h>
#include <stdint.h>

// ============================================================================
// BasePoly-GPU Native CUDA Kernels v2 (Exact FP64 & FP32)
// - 5-Tier CSR-Bucketed Segmented Sort + Parallel Divide-and-Conquer Merge-Hull
//   Exact 1D PAVA (p=1) & Single-Sort Semismooth Newton-PAVA (p=2)
//   * Tier 1:  k <= 8      (1 thread/edge, 100% registers, zero inner div)
//   * Tier 2:  9 <= k <= 32 (1 warp/edge, warp bitonic sort + 8-way warp merge-hull)
//   * Tier 3a: 33 <= k <= 128 (64-thread CTA/edge, BlockRadixSort + 64-way merge-hull)
//   * Tier 3b: 129 <= k <= 512 (128-thread CTA/edge, BlockRadixSort + 128-way merge-hull)
//   * Tier 4:  k > 512     (CUB DeviceSegmentedRadixSort + 256-thread CTA merge-hull)
// - Parallel prefix-max unpack (zero serial unpack loop across Tiers 2/3a/3b/4)
// - Zero-atomic-contention K^T y + Exact FP64 Lovasz Evaluation + Warp MNP (k<=16)
// ============================================================================

struct IntMaxOp {
    __device__ __forceinline__ int operator()(const int& a, const int& b) const {
        return (a > b) ? a : b;
    }
};

template <typename T>
__device__ __forceinline__ T cut_g(int k, int j1, int cut_type, T w);

template <>
__device__ __forceinline__ double cut_g<double>(int k, int j1, int cut_type, double w) {
    if (j1 <= 0) return 0.0;
    if (cut_type == 0) {
        int g = (j1 < k - j1) ? j1 : (k - j1);
        return w * (double)g;
    } else if (cut_type == 1) {
        return w * sqrt((double)j1 * (double)(k - j1));
    } else if (cut_type == 2) {
        return w * sqrt((double)j1);
    } else {
        return w * log(1.0 + (double)j1);
    }
}

template <>
__device__ __forceinline__ float cut_g<float>(int k, int j1, int cut_type, float w) {
    if (j1 <= 0) return 0.0f;
    if (cut_type == 0) {
        int g = (j1 < k - j1) ? j1 : (k - j1);
        return w * (float)g;
    } else if (cut_type == 1) {
        return w * sqrtf((float)j1 * (float)(k - j1));
    } else if (cut_type == 2) {
        return w * sqrtf((float)j1);
    } else {
        return w * logf(1.0f + (float)j1);
    }
}

template <typename T>
__device__ __forceinline__ T cut_delta(int k, int j1, int cut_type, T w, const T* __restrict__ delta_csr, int64_t edge_start) {
    if (cut_type == 4) {
        return delta_csr[edge_start + (j1 - 1)];
    }
    return cut_g<T>(k, j1, cut_type, w) - cut_g<T>(k, j1 - 1, cut_type, w);
}

template <typename T>
__device__ __forceinline__ T neg_inf();
template <>
__device__ __forceinline__ double neg_inf<double>() { return -DBL_MAX; }
template <>
__device__ __forceinline__ float neg_inf<float>() { return -FLT_MAX; }

template <typename T>
__device__ __forceinline__ T pos_inf();
template <>
__device__ __forceinline__ double pos_inf<double>() { return DBL_MAX; }
template <>
__device__ __forceinline__ float pos_inf<float>() { return FLT_MAX; }

// ============================================================================
// Tier 1 Kernel: k_r <= 8 (1 thread per hyperedge, 100% registers, zero div)
// ============================================================================
template <typename T>
__global__ void proj_tier1_kernel(
    int num_edges,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ y_in,
    const T* __restrict__ x_bar,
    const T* __restrict__ a_y,
    const T* __restrict__ a_x,
    const T* __restrict__ weights,
    const T* __restrict__ c_shift,
    const T* __restrict__ delta_csr,
    int cut_type,
    T* __restrict__ y_out,
    T* __restrict__ u_out,
    const T* __restrict__ drs_inv_a
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_edges) return;

    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > 8) return;

    T ay = a_y ? a_y[r] : (T)1.0;
    T ax = a_x ? a_x[r] : (T)0.0;
    T w = weights ? weights[r] : (T)1.0;

    T vals[8];
    int idxs[8];
    T cs[8];
    T xs[8];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < k) {
            int64_t e = start + i;
            T v = ay * y_in[e];
            T xv = x_bar ? x_bar[node_idx[e]] : (T)0.0;
            xs[i] = xv;
            if (x_bar) v += ax * xv;
            T c = c_shift ? c_shift[e] : (T)0.0;
            cs[i] = c;
            vals[i] = v - c;
            idxs[i] = i;
        }
    }

    // Insertion sort descending
    for (int i = 1; i < k; ++i) {
        T key_v = vals[i];
        int key_i = idxs[i];
        int j = i - 1;
        while (j >= 0 && (vals[j] < key_v || (vals[j] == key_v && idxs[j] > key_i))) {
            vals[j + 1] = vals[j];
            idxs[j + 1] = idxs[j];
            j--;
        }
        vals[j + 1] = key_v;
        idxs[j + 1] = key_i;
    }

    // Exact non-increasing PAVA in registers: 1 cut_g per elem + zero division in inner loop
    T p_sum[8];
    int p_cnt[8];
    int top = 0;
    T prev_g = (T)0.0;
    for (int j = 0; j < k; ++j) {
        T dj;
        if (cut_type == 4) {
            dj = delta_csr[start + j];
        } else {
            T cur_g = cut_g<T>(k, j + 1, cut_type, w);
            dj = cur_g - prev_g;
            prev_g = cur_g;
        }
        T s = vals[j] - dj;
        int c = 1;
        while (top > 0 && p_sum[top - 1] * (T)c < s * (T)p_cnt[top - 1]) {
            top--;
            s += p_sum[top];
            c += p_cnt[top];
        }
        p_sum[top] = s;
        p_cnt[top] = c;
        top++;
    }

    T inv_a = drs_inv_a ? drs_inv_a[r] : (T)0.0;
    int pos = 0;
    for (int b = 0; b < top; ++b) {
        T mean = p_sum[b] / (T)p_cnt[b];
        for (int t = 0; t < p_cnt[b]; ++t) {
            int orig = idxs[pos];
            T yv = (vals[pos] - mean) + cs[orig];
            int64_t e = start + orig;
            y_out[e] = yv;
            if (u_out) {
                u_out[e] = xs[orig] - inv_a * yv;
            }
            pos++;
        }
    }
}

// ============================================================================
// Tier 2 Kernel: 9 <= k_r <= 32 (1 warp = 32 lanes/edge)
// Warp bitonic sort + parallel cut_g + 8-way parallel merge-hull + warp max-scan unpack
// ============================================================================
template <typename T>
__global__ void proj_tier2_kernel(
    int num_edges,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ y_in,
    const T* __restrict__ x_bar,
    const T* __restrict__ a_y,
    const T* __restrict__ a_x,
    const T* __restrict__ weights,
    const T* __restrict__ c_shift,
    const T* __restrict__ delta_csr,
    int cut_type,
    T* __restrict__ y_out,
    T* __restrict__ u_out,
    const T* __restrict__ drs_inv_a
) {
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (r >= num_edges) return;

    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > 32) return;

    T ay = a_y ? a_y[r] : (T)1.0;
    T ax = a_x ? a_x[r] : (T)0.0;
    T w = weights ? weights[r] : (T)1.0;

    T val = neg_inf<T>();
    int idx = lane;
    if (lane < k) {
        int64_t e = start + lane;
        T v = ay * y_in[e];
        if (x_bar) v += ax * x_bar[node_idx[e]];
        if (c_shift) v -= c_shift[e];
        val = v;
    }

    // 32-lane warp bitonic sort descending
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        bool dir_desc = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            T other_val = __shfl_xor_sync(0xffffffff, val, stride);
            int other_idx = __shfl_xor_sync(0xffffffff, idx, stride);
            bool is_upper = (lane & stride) != 0;
            bool gt = (other_val > val) || (other_val == val && other_idx < idx);
            bool lt = (other_val < val) || (other_val == val && other_idx > idx);
            bool swap = dir_desc ? (is_upper ? lt : gt) : (is_upper ? gt : lt);
            if (swap) {
                val = other_val;
                idx = other_idx;
            }
        }
    }

    // Parallel cut_g across all 32 lanes (only 1 sqrt per lane!)
    T dj = (T)0.0;
    if (cut_type == 4) {
        if (lane < k) dj = delta_csr[start + lane];
    } else {
        T g_hi = (lane < k) ? cut_g<T>(k, lane + 1, cut_type, w) : (T)0.0;
        T g_lo = __shfl_up_sync(0xffffffff, g_hi, 1);
        if (lane == 0) g_lo = (T)0.0;
        dj = g_hi - g_lo;
    }

    __shared__ T s_sum[4][32];
    __shared__ int16_t s_cnt[4][32];
    __shared__ int16_t s_prev[4][32];
    __shared__ int16_t s_next[4][32];
    __shared__ int16_t s_tail[4][8];

    if (lane < k) {
        s_sum[warp_in_block][lane] = val - dj;
    }
    __syncwarp();

    // Phase 1: 8 lanes run 4-element local PAVA in parallel
    if (lane < 8) {
        int L = lane * 4;
        if (L >= k) {
            s_tail[warp_in_block][lane] = -1;
        } else {
            int R = (L + 4 < k) ? (L + 4) : k;
            int top = L;
            s_cnt[warp_in_block][L] = 1;
            s_prev[warp_in_block][L] = -1;
            s_next[warp_in_block][L] = -1;
            for (int j = L + 1; j < R; ++j) {
                T cur_s = s_sum[warp_in_block][j];
                if (s_sum[warp_in_block][top] < cur_s * (T)s_cnt[warp_in_block][top]) {
                    s_cnt[warp_in_block][j] = 0;
                    s_sum[warp_in_block][top] += cur_s;
                    s_cnt[warp_in_block][top] += 1;
                    while (s_prev[warp_in_block][top] != -1) {
                        int p = s_prev[warp_in_block][top];
                        if (s_sum[warp_in_block][p] * (T)s_cnt[warp_in_block][top] < s_sum[warp_in_block][top] * (T)s_cnt[warp_in_block][p]) {
                            s_sum[warp_in_block][p] += s_sum[warp_in_block][top];
                            s_cnt[warp_in_block][p] += s_cnt[warp_in_block][top];
                            s_cnt[warp_in_block][top] = 0;
                            top = p;
                        } else {
                            break;
                        }
                    }
                    s_next[warp_in_block][top] = -1;
                } else {
                    s_cnt[warp_in_block][j] = 1;
                    s_prev[warp_in_block][j] = (int16_t)top;
                    s_next[warp_in_block][j] = -1;
                    s_next[warp_in_block][top] = (int16_t)j;
                    top = j;
                }
            }
            s_tail[warp_in_block][lane] = (int16_t)top;
        }
    }
    __syncwarp();

    // Phase 2: 3 binary-tree merge rounds (stride = 1, 2, 4)
    #pragma unroll
    for (int stride = 1; stride < 8; stride <<= 1) {
        if (lane < 8 && (lane & ((stride << 1) - 1)) == 0) {
            int lt = s_tail[warp_in_block][lane];
            int rt = s_tail[warp_in_block][lane + stride];
            if (lt != -1 && rt != -1) {
                int top = lt;
                int cur = (lane + stride) * 4;
                while (cur != -1 && s_sum[warp_in_block][top] * (T)s_cnt[warp_in_block][cur] < s_sum[warp_in_block][cur] * (T)s_cnt[warp_in_block][top]) {
                    int nxt = s_next[warp_in_block][cur];
                    s_sum[warp_in_block][top] += s_sum[warp_in_block][cur];
                    s_cnt[warp_in_block][top] += s_cnt[warp_in_block][cur];
                    s_cnt[warp_in_block][cur] = 0;
                    while (s_prev[warp_in_block][top] != -1) {
                        int p = s_prev[warp_in_block][top];
                        if (s_sum[warp_in_block][p] * (T)s_cnt[warp_in_block][top] < s_sum[warp_in_block][top] * (T)s_cnt[warp_in_block][p]) {
                            s_sum[warp_in_block][p] += s_sum[warp_in_block][top];
                            s_cnt[warp_in_block][p] += s_cnt[warp_in_block][top];
                            s_cnt[warp_in_block][top] = 0;
                            top = p;
                        } else {
                            break;
                        }
                    }
                    cur = nxt;
                }
                s_next[warp_in_block][top] = (int16_t)cur;
                if (cur != -1) {
                    s_prev[warp_in_block][cur] = (int16_t)top;
                    s_tail[warp_in_block][lane] = (int16_t)rt;
                } else {
                    s_tail[warp_in_block][lane] = (int16_t)top;
                }
            }
        }
        __syncwarp();
    }

    // Phase 3: Parallel warp inclusive-max scan unpack
    int own = (lane < k && s_cnt[warp_in_block][lane] > 0) ? lane : -1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xffffffff, own, off);
        if (lane >= off && up > own) own = up;
    }

    if (lane < k) {
        T mean = s_sum[warp_in_block][own] / (T)s_cnt[warp_in_block][own];
        int64_t e = start + idx;
        T c_orig = c_shift ? c_shift[e] : (T)0.0;
        T yv = (val - mean) + c_orig;
        y_out[e] = yv;
        if (u_out) {
            T inv_a = drs_inv_a ? drs_inv_a[r] : (T)0.0;
            T xv = x_bar ? x_bar[node_idx[e]] : (T)0.0;
            u_out[e] = xv - inv_a * yv;
        }
    }
}

// ============================================================================
// Tier 3a (33..128: 64x2) & Tier 3b (129..512: 128x4) Templated Parallel Merge-Hull
// ============================================================================
template <typename T, int BLOCK_THREADS, int ITEMS>
__global__ void proj_tier3_tpl_kernel(
    int num_edges,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ y_in,
    const T* __restrict__ x_bar,
    const T* __restrict__ a_y,
    const T* __restrict__ a_x,
    const T* __restrict__ weights,
    const T* __restrict__ c_shift,
    const T* __restrict__ delta_csr,
    int cut_type,
    T* __restrict__ y_out,
    T* __restrict__ u_out,
    const T* __restrict__ drs_inv_a
) {
    constexpr int CAP = BLOCK_THREADS * ITEMS;
    int r = blockIdx.x;
    if (r >= num_edges) return;

    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > CAP) return;

    T ay = a_y ? a_y[r] : (T)1.0;
    T ax = a_x ? a_x[r] : (T)0.0;
    T w = weights ? weights[r] : (T)1.0;

    using BlockSort = cub::BlockRadixSort<T, BLOCK_THREADS, ITEMS, int>;
    using BlockScanInt = cub::BlockScan<int, BLOCK_THREADS>;
    __shared__ union {
        typename BlockSort::TempStorage sort_storage;
        typename BlockScanInt::TempStorage scan_storage;
    } temp;

    __shared__ T s_vals[CAP];
    __shared__ int s_idxs[CAP];
    __shared__ T s_sum[CAP];
    __shared__ T s_g[CAP + 1];
    __shared__ int16_t s_cnt[CAP];
    __shared__ int16_t s_prev[CAP];
    __shared__ int16_t s_next[CAP];
    __shared__ int16_t s_tail[BLOCK_THREADS];

    T keys[ITEMS];
    int vals[ITEMS];
    int base = threadIdx.x * ITEMS;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int idx = base + i;
        if (idx < k) {
            int64_t e = start + idx;
            T v = ay * y_in[e];
            if (x_bar) v += ax * x_bar[node_idx[e]];
            if (c_shift) v -= c_shift[e];
            keys[i] = v;
            vals[i] = idx;
        } else {
            keys[i] = neg_inf<T>();
            vals[i] = -1;
        }
    }

    BlockSort(temp.sort_storage).SortDescending(keys, vals);
    __syncthreads();

    if (threadIdx.x == 0) s_g[0] = (T)0.0;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int pos = base + i;
        if (pos < k) {
            s_vals[pos] = keys[i];
            s_idxs[pos] = vals[i];
            if (cut_type != 4) {
                s_g[pos + 1] = cut_g<T>(k, pos + 1, cut_type, w);
            }
        }
    }
    __syncthreads();

    // Parallel delta subtraction + Phase 1: BLOCK_THREADS-way local PAVA
    int L = base;
    if (L >= k) {
        s_tail[threadIdx.x] = -1;
    } else {
        int R = (L + ITEMS < k) ? (L + ITEMS) : k;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            int pos = L + i;
            if (pos < R) {
                T dj = (cut_type == 4) ? delta_csr[start + pos] : (s_g[pos + 1] - s_g[pos]);
                s_sum[pos] = s_vals[pos] - dj;
            }
        }
        int top = L;
        s_cnt[L] = 1;
        s_prev[L] = -1;
        s_next[L] = -1;
        for (int j = L + 1; j < R; ++j) {
            T cur_s = s_sum[j];
            if (s_sum[top] < cur_s * (T)s_cnt[top]) {
                s_cnt[j] = 0;
                s_sum[top] += cur_s;
                s_cnt[top] += 1;
                while (s_prev[top] != -1) {
                    int p = s_prev[top];
                    if (s_sum[p] * (T)s_cnt[top] < s_sum[top] * (T)s_cnt[p]) {
                        s_sum[p] += s_sum[top];
                        s_cnt[p] += s_cnt[top];
                        s_cnt[top] = 0;
                        top = p;
                    } else {
                        break;
                    }
                }
                s_next[top] = -1;
            } else {
                s_cnt[j] = 1;
                s_prev[j] = (int16_t)top;
                s_next[j] = -1;
                s_next[top] = (int16_t)j;
                top = j;
            }
        }
        s_tail[threadIdx.x] = (int16_t)top;
    }
    __syncthreads();

    // Phase 2: log2(BLOCK_THREADS) parallel binary-tree merge rounds
    for (int stride = 1; stride < BLOCK_THREADS; stride <<= 1) {
        if ((threadIdx.x & ((stride << 1) - 1)) == 0) {
            int lt = s_tail[threadIdx.x];
            int rt = s_tail[threadIdx.x + stride];
            if (lt != -1 && rt != -1) {
                int top = lt;
                int cur = (threadIdx.x + stride) * ITEMS;
                while (cur != -1 && s_sum[top] * (T)s_cnt[cur] < s_sum[cur] * (T)s_cnt[top]) {
                    int nxt = s_next[cur];
                    s_sum[top] += s_sum[cur];
                    s_cnt[top] += s_cnt[cur];
                    s_cnt[cur] = 0;
                    while (s_prev[top] != -1) {
                        int p = s_prev[top];
                        if (s_sum[p] * (T)s_cnt[top] < s_sum[top] * (T)s_cnt[p]) {
                            s_sum[p] += s_sum[top];
                            s_cnt[p] += s_cnt[top];
                            s_cnt[top] = 0;
                            top = p;
                        } else {
                            break;
                        }
                    }
                    cur = nxt;
                }
                s_next[top] = (int16_t)cur;
                if (cur != -1) {
                    s_prev[cur] = (int16_t)top;
                    s_tail[threadIdx.x] = (int16_t)rt;
                } else {
                    s_tail[threadIdx.x] = (int16_t)top;
                }
            }
        }
        __syncthreads();
    }

    // Phase 3: Parallel BlockScan(Max) unpack + scatter
    int loc_own[ITEMS];
    int rmax = -1;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int pos = base + i;
        if (pos < k && s_cnt[pos] > 0) rmax = pos;
        loc_own[i] = rmax;
    }
    int prefix_max = -1;
    BlockScanInt(temp.scan_storage).ExclusiveScan(rmax, prefix_max, -1, IntMaxOp());
    __syncthreads();

    T inv_a = drs_inv_a ? drs_inv_a[r] : (T)0.0;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int pos = base + i;
        if (pos < k) {
            int own = (loc_own[i] > prefix_max) ? loc_own[i] : prefix_max;
            T mean = s_sum[own] / (T)s_cnt[own];
            int orig = s_idxs[pos];
            int64_t e = start + orig;
            T c_orig = c_shift ? c_shift[e] : (T)0.0;
            T yv = (s_vals[pos] - mean) + c_orig;
            y_out[e] = yv;
            if (u_out) {
                T xv = x_bar ? x_bar[node_idx[e]] : (T)0.0;
                u_out[e] = xv - inv_a * yv;
            }
        }
    }
}

// ============================================================================
// Tier 4 Kernels: k_r > 512 (CUB DeviceSegmentedRadixSort + 256-thr CTA Merge-Hull)
// ============================================================================
template <typename T>
__global__ void tier4_prep_kernel(
    int64_t nnz_t4,
    int64_t base_offset,
    const int32_t* __restrict__ edge_of_elem,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ y_in,
    const T* __restrict__ x_bar,
    const T* __restrict__ a_y,
    const T* __restrict__ a_x,
    const T* __restrict__ c_shift,
    T* __restrict__ keys_in,
    int32_t* __restrict__ idxs_in
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nnz_t4) return;
    int64_t e = base_offset + tid;
    int r = edge_of_elem[tid];
    T ay = a_y ? a_y[r] : (T)1.0;
    T ax = a_x ? a_x[r] : (T)0.0;
    T v = ay * y_in[e];
    if (x_bar) v += ax * x_bar[node_idx[e]];
    if (c_shift) v -= c_shift[e];
    keys_in[tid] = v;
    idxs_in[tid] = (int32_t)(e - ptr[r]);
}

template <typename T>
__global__ void tier4_pava_cta_kernel(
    int num_edges_t4,
    int64_t base_offset,
    const int64_t* __restrict__ ptr_t4,
    const T* __restrict__ keys_sorted,
    const T* __restrict__ weights_t4,
    const T* __restrict__ delta_csr,
    int cut_type,
    T* __restrict__ scratch_sum,
    int32_t* __restrict__ scratch_cnt,
    int32_t* __restrict__ scratch_prev,
    int32_t* __restrict__ scratch_next,
    T* __restrict__ x_pava_out
) {
    int r = blockIdx.x;
    if (r >= num_edges_t4) return;
    int64_t gstart = ptr_t4[r];
    int64_t lstart = gstart - base_offset;
    int k = (int)(ptr_t4[r + 1] - gstart);
    if (k <= 0) return;
    T w = weights_t4 ? weights_t4[r] : (T)1.0;

    const T* vals = keys_sorted + lstart;
    T* sum = scratch_sum + lstart;
    int32_t* cnt = scratch_cnt + lstart;
    int32_t* prev = scratch_prev + lstart;
    int32_t* next = scratch_next + lstart;
    T* xout = x_pava_out + lstart;

    using BlockScanInt = cub::BlockScan<int, 256>;
    __shared__ typename BlockScanInt::TempStorage scan_storage;
    __shared__ T s_g[257];
    __shared__ int s_head[256];
    __shared__ int s_tail[256];
    __shared__ int s_carry;

    // Step 1: Coalesced parallel delta subtraction -> sum[pos] = vals[pos] - delta_pos
    T prev_chunk_g = (T)0.0;
    for (int chunk = 0; chunk < k; chunk += 256) {
        int pos = chunk + threadIdx.x;
        if (cut_type == 4) {
            if (pos < k) sum[pos] = vals[pos] - delta_csr[gstart + pos];
        } else {
            if (threadIdx.x == 0) s_g[0] = prev_chunk_g;
            T my_g = (pos < k) ? cut_g<T>(k, pos + 1, cut_type, w) : (T)0.0;
            s_g[threadIdx.x + 1] = my_g;
            __syncthreads();
            if (pos < k) {
                sum[pos] = vals[pos] - (s_g[threadIdx.x + 1] - s_g[threadIdx.x]);
            }
            int end_in_chunk = (chunk + 256 <= k) ? 256 : (k - chunk);
            prev_chunk_g = s_g[end_in_chunk];
            __syncthreads();
        }
    }
    __syncthreads();

    // Step 2: 256-way parallel local PAVA on contiguous tiles [L, R)
    int t = threadIdx.x;
    int L = (int)(((int64_t)t * (int64_t)k) / 256);
    int R = (int)(((int64_t)(t + 1) * (int64_t)k) / 256);
    if (L >= R) {
        s_head[t] = -1;
        s_tail[t] = -1;
    } else {
        int top = L;
        cnt[L] = 1;
        prev[L] = -1;
        next[L] = -1;
        for (int j = L + 1; j < R; ++j) {
            T cur_s = sum[j];
            if (sum[top] < cur_s * (T)cnt[top]) {
                cnt[j] = 0;
                sum[top] += cur_s;
                cnt[top] += 1;
                while (prev[top] != -1) {
                    int p = prev[top];
                    if (sum[p] * (T)cnt[top] < sum[top] * (T)cnt[p]) {
                        sum[p] += sum[top];
                        cnt[p] += cnt[top];
                        cnt[top] = 0;
                        top = p;
                    } else {
                        break;
                    }
                }
                next[top] = -1;
            } else {
                cnt[j] = 1;
                prev[j] = top;
                next[j] = -1;
                next[top] = j;
                top = j;
            }
        }
        s_head[t] = L;
        s_tail[t] = top;
    }
    __syncthreads();

    // Step 3: 8 parallel binary-tree merge rounds (stride = 1..128)
    for (int stride = 1; stride < 256; stride <<= 1) {
        if ((t & ((stride << 1) - 1)) == 0) {
            int lt = s_tail[t];
            int rh = s_head[t + stride];
            int rt = s_tail[t + stride];
            if (lt != -1 && rt != -1) {
                int top = lt;
                int cur = rh;
                while (cur != -1 && sum[top] * (T)cnt[cur] < sum[cur] * (T)cnt[top]) {
                    int nxt = next[cur];
                    sum[top] += sum[cur];
                    cnt[top] += cnt[cur];
                    cnt[cur] = 0;
                    while (prev[top] != -1) {
                        int p = prev[top];
                        if (sum[p] * (T)cnt[top] < sum[top] * (T)cnt[p]) {
                            sum[p] += sum[top];
                            cnt[p] += cnt[top];
                            cnt[top] = 0;
                            top = p;
                        } else {
                            break;
                        }
                    }
                    cur = nxt;
                }
                next[top] = cur;
                if (cur != -1) {
                    prev[cur] = top;
                    s_tail[t] = rt;
                } else {
                    s_tail[t] = top;
                }
            }
        }
        __syncthreads();
    }

    // Step 4: Coalesced 256-thread chunked parallel InclusiveScan(Max) unpack
    int carry = -1;
    for (int chunk = 0; chunk < k; chunk += 256) {
        int pos = chunk + t;
        int v = (pos < k && cnt[pos] > 0) ? pos : -1;
        int own;
        BlockScanInt(scan_storage).InclusiveScan(v, own, IntMaxOp());
        __syncthreads();
        int final_own = (own > carry) ? own : carry;
        if (pos < k) {
            xout[pos] = sum[final_own] / (T)cnt[final_own];
        }
        if (t == 255) s_carry = final_own;
        __syncthreads();
        carry = s_carry;
    }
}

template <typename T>
__global__ void tier4_scatter_kernel(
    int64_t nnz_t4,
    int64_t base_offset,
    const int32_t* __restrict__ edge_of_elem,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ keys_sorted,
    const int32_t* __restrict__ idxs_sorted,
    const T* __restrict__ x_pava,
    const T* __restrict__ x_bar,
    const T* __restrict__ c_shift,
    T* __restrict__ y_out,
    T* __restrict__ u_out,
    const T* __restrict__ drs_inv_a
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nnz_t4) return;
    int r = edge_of_elem[tid];
    int64_t e = ptr[r] + idxs_sorted[tid];
    T c_orig = c_shift ? c_shift[e] : (T)0.0;
    T yv = (keys_sorted[tid] - x_pava[tid]) + c_orig;
    y_out[e] = yv;
    if (u_out) {
        T inv_a = drs_inv_a ? drs_inv_a[r] : (T)0.0;
        T xv = x_bar ? x_bar[node_idx[e]] : (T)0.0;
        u_out[e] = xv - inv_a * yv;
    }
}

// ============================================================================
// Exact Lovasz Extension Evaluation Kernels (FP64 Accumulation, 5-Tier Parallel)
// ============================================================================
template <typename T>
__global__ void lovasz_tier1_kernel(
    int num_edges,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ x,
    const T* __restrict__ weights,
    const T* __restrict__ c_shift,
    const T* __restrict__ delta_csr,
    int cut_type,
    double* __restrict__ out_edge_val
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_edges) return;
    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > 8) return;
    T w = weights ? weights[r] : (T)1.0;

    T vals[8];
    double mod_term = 0.0;
    for (int i = 0; i < k; ++i) {
        int64_t e = start + i;
        T xv = x[node_idx[e]];
        vals[i] = xv;
        if (c_shift) mod_term += (double)c_shift[e] * (double)xv;
    }
    for (int i = 1; i < k; ++i) {
        T kv = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] < kv) {
            vals[j + 1] = vals[j];
            j--;
        }
        vals[j + 1] = kv;
    }
    double acc = mod_term;
    double prev_g = 0.0;
    for (int j = 0; j < k; ++j) {
        double dj;
        if (cut_type == 4) {
            dj = (double)delta_csr[start + j];
        } else {
            double cur_g = cut_g<double>(k, j + 1, cut_type, (double)w);
            dj = cur_g - prev_g;
            prev_g = cur_g;
        }
        acc += dj * (double)vals[j];
    }
    out_edge_val[r] = acc;
}

template <typename T>
__global__ void lovasz_tier2_kernel(
    int num_edges,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ x,
    const T* __restrict__ weights,
    const T* __restrict__ c_shift,
    const T* __restrict__ delta_csr,
    int cut_type,
    double* __restrict__ out_edge_val
) {
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (r >= num_edges) return;
    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > 32) return;
    T w = weights ? weights[r] : (T)1.0;

    T val = neg_inf<T>();
    double mod_term = 0.0;
    if (lane < k) {
        int64_t e = start + lane;
        val = x[node_idx[e]];
        if (c_shift) mod_term = (double)c_shift[e] * (double)val;
    }
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        bool dir_desc = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            T other_val = __shfl_xor_sync(0xffffffff, val, stride);
            bool is_upper = (lane & stride) != 0;
            bool swap = dir_desc ? (is_upper ? (other_val < val) : (other_val > val))
                                 : (is_upper ? (other_val > val) : (other_val < val));
            if (swap) val = other_val;
        }
    }
    double dj = 0.0;
    if (cut_type == 4) {
        if (lane < k) dj = (double)delta_csr[start + lane];
    } else {
        double g_hi = (lane < k) ? cut_g<double>(k, lane + 1, cut_type, (double)w) : 0.0;
        double g_lo = __shfl_up_sync(0xffffffff, g_hi, 1);
        if (lane == 0) g_lo = 0.0;
        dj = g_hi - g_lo;
    }
    double contrib = mod_term;
    if (lane < k) contrib += dj * (double)val;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        contrib += __shfl_down_sync(0xffffffff, contrib, offset);
    }
    if (lane == 0) out_edge_val[r] = contrib;
}

template <typename T, int BLOCK_THREADS, int ITEMS>
__global__ void lovasz_tier3_tpl_kernel(
    int num_edges,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ x,
    const T* __restrict__ weights,
    const T* __restrict__ c_shift,
    const T* __restrict__ delta_csr,
    int cut_type,
    double* __restrict__ out_edge_val
) {
    constexpr int CAP = BLOCK_THREADS * ITEMS;
    int r = blockIdx.x;
    if (r >= num_edges) return;
    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > CAP) return;
    T w = weights ? weights[r] : (T)1.0;

    using BlockSort = cub::BlockRadixSort<T, BLOCK_THREADS, ITEMS>;
    using BlockReduce = cub::BlockReduce<double, BLOCK_THREADS>;
    __shared__ union {
        typename BlockSort::TempStorage sort_storage;
        typename BlockReduce::TempStorage red_storage;
    } temp;
    __shared__ double s_g[CAP + 1];

    T keys[ITEMS];
    double local_mod = 0.0;
    int base = threadIdx.x * ITEMS;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int idx = base + i;
        if (idx < k) {
            int64_t e = start + idx;
            T xv = x[node_idx[e]];
            keys[i] = xv;
            if (c_shift) local_mod += (double)c_shift[e] * (double)xv;
        } else {
            keys[i] = neg_inf<T>();
        }
    }
    BlockSort(temp.sort_storage).SortDescending(keys);
    __syncthreads();

    if (threadIdx.x == 0) s_g[0] = 0.0;
    if (cut_type != 4) {
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            int pos = base + i;
            if (pos < k) s_g[pos + 1] = cut_g<double>(k, pos + 1, cut_type, (double)w);
        }
    }
    __syncthreads();

    double local_sum = local_mod;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int pos = base + i;
        if (pos < k) {
            double dj = (cut_type == 4) ? (double)delta_csr[start + pos] : (s_g[pos + 1] - s_g[pos]);
            local_sum += dj * (double)keys[i];
        }
    }
    double total = BlockReduce(temp.red_storage).Sum(local_sum);
    if (threadIdx.x == 0) out_edge_val[r] = total;
}

template <typename T>
__global__ void lovasz_tier4_gather_kernel(
    int64_t nnz_t4,
    int64_t base_offset,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ x,
    T* __restrict__ keys_in
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nnz_t4) return;
    keys_in[tid] = x[node_idx[base_offset + tid]];
}

template <typename T>
__global__ void lovasz_tier4_reduce_cta_kernel(
    int num_edges_t4,
    int64_t base_offset,
    const int64_t* __restrict__ ptr_t4,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ x,
    const T* __restrict__ keys_sorted,
    const T* __restrict__ weights_t4,
    const T* __restrict__ c_shift,
    const T* __restrict__ delta_csr,
    int cut_type,
    double* __restrict__ out_edge_val_t4
) {
    int r = blockIdx.x;
    if (r >= num_edges_t4) return;
    int64_t gstart = ptr_t4[r];
    int64_t lstart = gstart - base_offset;
    int k = (int)(ptr_t4[r + 1] - gstart);
    T w = weights_t4 ? weights_t4[r] : (T)1.0;

    using BlockReduce = cub::BlockReduce<double, 256>;
    __shared__ typename BlockReduce::TempStorage red_storage;
    __shared__ double s_g[257];

    double acc = 0.0;
    double prev_chunk_g = 0.0;
    for (int chunk = 0; chunk < k; chunk += 256) {
        int pos = chunk + threadIdx.x;
        double dj = 0.0;
        if (cut_type == 4) {
            if (pos < k) dj = (double)delta_csr[gstart + pos];
        } else {
            if (threadIdx.x == 0) s_g[0] = prev_chunk_g;
            s_g[threadIdx.x + 1] = (pos < k) ? cut_g<double>(k, pos + 1, cut_type, (double)w) : 0.0;
            __syncthreads();
            if (pos < k) dj = s_g[threadIdx.x + 1] - s_g[threadIdx.x];
            int end_in_chunk = (chunk + 256 <= k) ? 256 : (k - chunk);
            prev_chunk_g = s_g[end_in_chunk];
            __syncthreads();
        }
        if (pos < k) {
            acc += dj * (double)keys_sorted[lstart + pos];
            if (c_shift) acc += (double)c_shift[gstart + pos] * (double)x[node_idx[gstart + pos]];
        }
    }
    double total = BlockReduce(red_storage).Sum(acc);
    if (threadIdx.x == 0) out_edge_val_t4[r] = total;
}

// ============================================================================
// Batched Warp-Level Register-Resident Fujishige-Wolfe MNP (k_r <= 16, FP64)
// (Optional decoupled extension — retained intact for Part 0 compatibility)
// ============================================================================
__device__ __forceinline__ double psi_eval(double s, double W, int mnp_type) {
    if (s <= 0.0) return 0.0;
    if (mnp_type == 0) return sqrt(s);
    if (mnp_type == 1) return log1p(s);
    if (mnp_type == 2) {
        double rem = W - s;
        return (rem > 1e-14 * W) ? sqrt(s * rem) : 0.0;
    }
    double rem = W - s;
    return (s < rem) ? s : ((rem > 0.0) ? rem : 0.0);
}

__global__ void mnp_warp_fp64_kernel(
    int num_cliques,
    const int64_t* __restrict__ ptr,
    const double* __restrict__ v_in,
    const double* __restrict__ elem_w,
    const double* __restrict__ clique_w,
    int mnp_type,
    int max_iters,
    double tol_gap,
    double* __restrict__ y_out,
    int32_t* __restrict__ iters_out
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (r >= num_cliques) return;

    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > 16) return;

    double w_r = clique_w ? clique_w[r] : 1.0;
    double v_i = (lane < k) ? v_in[start + lane] : 0.0;
    double a_i = (lane < k) ? elem_w[start + lane] : 0.0;

    double W_r = a_i;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        W_r += __shfl_xor_sync(0xffffffff, W_r, off);
    }

    __shared__ double s_Q[4][17][16];
    __shared__ double s_lam[4][17];
    __shared__ double s_alpha[4][17];
    __shared__ double s_G[4][16][16];
    __shared__ double s_rhs[4][16];
    __shared__ int s_m[4];
    __shared__ int s_done[4];

    double x_i = 0.0;
    double q_i = 0.0;
    {
        double pref = a_i;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            double up = __shfl_up_sync(0xffffffff, pref, off);
            if (lane >= off && lane < k) pref += up;
        }
        double prev = __shfl_up_sync(0xffffffff, pref, 1);
        if (lane == 0) prev = 0.0;
        if (lane < k) {
            double p_hi = (lane == k - 1) ? W_r : pref;
            double f_hi = (lane == k - 1 && mnp_type >= 2) ? 0.0 : psi_eval(p_hi, W_r, mnp_type);
            double f_lo = (lane == 0) ? 0.0 : psi_eval(prev, W_r, mnp_type);
            q_i = w_r * (f_hi - f_lo) - v_i;
            x_i = q_i;
            s_Q[warp_id][0][lane] = q_i;
        }
        if (lane == 0) {
            s_lam[warp_id][0] = 1.0;
            s_m[warp_id] = 1;
            s_done[warp_id] = 0;
        }
    }
    __syncwarp();

    int iter = 0;
    for (; iter < max_iters; ++iter) {
        double skey = (lane < k) ? x_i : DBL_MAX;
        double sw = (lane < k) ? a_i : 0.0;
        double sv = (lane < k) ? v_i : 0.0;
        int sidx = lane;

        #pragma unroll
        for (int size = 2; size <= 16; size <<= 1) {
            bool dir_asc = ((lane & size) == 0);
            #pragma unroll
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                double ov = __shfl_xor_sync(0xffffffff, skey, stride);
                double ow = __shfl_xor_sync(0xffffffff, sw, stride);
                double ov_in = __shfl_xor_sync(0xffffffff, sv, stride);
                int oi = __shfl_xor_sync(0xffffffff, sidx, stride);
                bool is_upper = (lane & stride) != 0;
                bool lt = (ov < skey) || (ov == skey && oi < sidx);
                bool gt = (ov > skey) || (ov == skey && oi > sidx);
                bool swap = dir_asc ? (is_upper ? gt : lt) : (is_upper ? lt : gt);
                if (lane < 16 && swap) {
                    skey = ov; sw = ow; sv = ov_in; sidx = oi;
                }
            }
        }

        double pref = (lane < k) ? sw : 0.0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            double up = __shfl_up_sync(0xffffffff, pref, off);
            if (lane >= off && lane < k) pref += up;
        }
        double prev = __shfl_up_sync(0xffffffff, pref, 1);
        if (lane == 0) prev = 0.0;

        if (lane < k) {
            double p_hi = (lane == k - 1) ? W_r : pref;
            double f_hi = (lane == k - 1 && mnp_type >= 2) ? 0.0 : psi_eval(p_hi, W_r, mnp_type);
            double f_lo = (lane == 0) ? 0.0 : psi_eval(prev, W_r, mnp_type);
            s_rhs[warp_id][sidx] = w_r * (f_hi - f_lo) - sv;
        }
        __syncwarp();
        q_i = (lane < k) ? s_rhs[warp_id][lane] : 0.0;

        double x2 = (lane < k) ? (x_i * x_i) : 0.0;
        double gap = (lane < k) ? (x_i * (x_i - q_i)) : 0.0;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            x2 += __shfl_xor_sync(0xffffffff, x2, off);
            gap += __shfl_xor_sync(0xffffffff, gap, off);
        }
        double scale = (x2 > 1.0) ? x2 : 1.0;
        if (gap <= tol_gap * scale) break;

        int m = s_m[warp_id];
        if (m >= k + 1 || m >= 17) break;
        if (lane < k) s_Q[warp_id][m][lane] = q_i;
        if (lane == 0) {
            s_lam[warp_id][m] = 0.0;
            s_m[warp_id] = m + 1;
        }
        __syncwarp();

        for (int minor = 0; minor < 32; ++minor) {
            int cur_m = s_m[warp_id];
            if (cur_m <= 1) {
                if (lane == 0) s_lam[warp_id][0] = 1.0;
                break;
            }
            int d = cur_m - 1;
            double q0_l = (lane < k) ? s_Q[warp_id][0][lane] : 0.0;
            for (int a = 0; a < d; ++a) {
                double da_l = (lane < k) ? (s_Q[warp_id][a + 1][lane] - q0_l) : 0.0;
                double dot_r = -da_l * q0_l;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) dot_r += __shfl_xor_sync(0xffffffff, dot_r, off);
                if (lane == 0) s_rhs[warp_id][a] = dot_r;
                for (int b = a; b < d; ++b) {
                    double db_l = (lane < k) ? (s_Q[warp_id][b + 1][lane] - q0_l) : 0.0;
                    double dot_ab = da_l * db_l;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) dot_ab += __shfl_xor_sync(0xffffffff, dot_ab, off);
                    if (lane == 0) {
                        s_G[warp_id][a][b] = dot_ab;
                        s_G[warp_id][b][a] = dot_ab;
                    }
                }
            }
            __syncwarp();

            if (lane == 0) {
                double G_orig[16][16];
                double diag_max = 0.0;
                for (int i = 0; i < d; ++i) {
                    if (s_G[warp_id][i][i] > diag_max) diag_max = s_G[warp_id][i][i];
                    for (int j = 0; j < d; ++j) G_orig[i][j] = s_G[warp_id][i][j];
                }
                bool ok = false;
                double jitters[2] = {0.0, 1e-22 * (diag_max + 1.0)};
                for (int attempt = 0; attempt < 2 && !ok; ++attempt) {
                    double jit = jitters[attempt];
                    for (int i = 0; i < d; ++i)
                        for (int j = 0; j <= i; ++j)
                            s_G[warp_id][i][j] = G_orig[i][j] + ((i == j) ? jit : 0.0);
                    ok = true;
                    for (int i = 0; i < d; ++i) {
                        for (int j = 0; j <= i; ++j) {
                            double sum = s_G[warp_id][i][j];
                            for (int t = 0; t < j; ++t) sum -= s_G[warp_id][i][t] * s_G[warp_id][j][t];
                            if (i == j) {
                                if (sum <= 1e-28) { ok = false; break; }
                                s_G[warp_id][i][i] = sqrt(sum);
                            } else {
                                s_G[warp_id][i][j] = sum / s_G[warp_id][j][j];
                            }
                        }
                        if (!ok) break;
                    }
                }
                if (!ok) {
                    s_m[warp_id] = cur_m - 1;
                    s_done[warp_id] = 1;
                } else {
                    double beta[16];
                    for (int i = 0; i < d; ++i) {
                        double sum = s_rhs[warp_id][i];
                        for (int t = 0; t < i; ++t) sum -= s_G[warp_id][i][t] * beta[t];
                        beta[i] = sum / s_G[warp_id][i][i];
                    }
                    for (int i = d - 1; i >= 0; --i) {
                        double sum = beta[i];
                        for (int t = i + 1; t < d; ++t) sum -= s_G[warp_id][t][i] * beta[t];
                        beta[i] = sum / s_G[warp_id][i][i];
                    }
                    double sum_b = 0.0;
                    for (int i = 0; i < d; ++i) {
                        s_alpha[warp_id][i + 1] = beta[i];
                        sum_b += beta[i];
                    }
                    s_alpha[warp_id][0] = 1.0 - sum_b;
                    double min_a = s_alpha[warp_id][0];
                    for (int i = 1; i < cur_m; ++i)
                        if (s_alpha[warp_id][i] < min_a) min_a = s_alpha[warp_id][i];
                    if (min_a > 1e-15) {
                        for (int i = 0; i < cur_m; ++i) s_lam[warp_id][i] = s_alpha[warp_id][i];
                        s_done[warp_id] = 2;
                    } else {
                        double theta = 1.0;
                        for (int i = 0; i < cur_m; ++i) {
                            double ai = s_alpha[warp_id][i];
                            double li = s_lam[warp_id][i];
                            if (ai <= 1e-15) {
                                double denom = li - ai;
                                if (denom > 0.0) {
                                    double cand = li / denom;
                                    if (cand < theta) theta = cand;
                                }
                            }
                        }
                        int new_m = 0;
                        double lam_sum = 0.0;
                        for (int i = 0; i < cur_m; ++i) {
                            double nl = s_lam[warp_id][i] + theta * (s_alpha[warp_id][i] - s_lam[warp_id][i]);
                            if (nl > 1e-15) {
                                if (new_m != i) {
                                    for (int c = 0; c < k; ++c) s_Q[warp_id][new_m][c] = s_Q[warp_id][i][c];
                                }
                                s_lam[warp_id][new_m] = nl;
                                lam_sum += nl;
                                new_m++;
                            }
                        }
                        if (new_m == 0) { new_m = 1; s_lam[warp_id][0] = 1.0; }
                        else { for (int i = 0; i < new_m; ++i) s_lam[warp_id][i] /= lam_sum; }
                        s_m[warp_id] = new_m;
                        s_done[warp_id] = 0;
                    }
                }
            }
            __syncwarp();
            if (s_done[warp_id] != 0) break;
        }

        int cur_m = s_m[warp_id];
        if (lane < k) {
            double acc = 0.0;
            for (int j = 0; j < cur_m; ++j) acc += s_lam[warp_id][j] * s_Q[warp_id][j][lane];
            x_i = acc;
        }
        if (s_done[warp_id] == 1) break;
        if (lane == 0) s_done[warp_id] = 0;
        __syncwarp();
    }

    if (lane < k) y_out[start + lane] = x_i + v_i;
    if (lane == 0 && iters_out) iters_out[r] = iter;
}

// ============================================================================
// Zero-Atomic-Contention K^T y (and K^T (w * u)) Gather-Reduce Kernels
// ============================================================================
template <typename T>
__global__ void kt_mul_small_kernel(
    int num_nodes,
    const int32_t* __restrict__ node_ids,
    const int64_t* __restrict__ node_ptr,
    const int32_t* __restrict__ elem_idx,
    const T* __restrict__ y,
    const T* __restrict__ elem_w,
    T* __restrict__ out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;
    int node = node_ids[idx];
    int64_t start = node_ptr[node];
    int64_t end = node_ptr[node + 1];
    T acc = (T)0.0;
    if (elem_w) {
        for (int64_t p = start; p < end; ++p) {
            int32_t e = elem_idx[p];
            acc += elem_w[e] * y[e];
        }
    } else {
        for (int64_t p = start; p < end; ++p) acc += y[elem_idx[p]];
    }
    out[node] = acc;
}

template <typename T>
__global__ void kt_mul_hub_kernel(
    int num_hubs,
    const int32_t* __restrict__ hub_ids,
    const int64_t* __restrict__ node_ptr,
    const int32_t* __restrict__ elem_idx,
    const T* __restrict__ y,
    const T* __restrict__ elem_w,
    T* __restrict__ out
) {
    int h = blockIdx.x;
    if (h >= num_hubs) return;
    int node = hub_ids[h];
    int64_t start = node_ptr[node];
    int64_t end = node_ptr[node + 1];

    using BlockReduce = cub::BlockReduce<T, 256>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    T acc = (T)0.0;
    if (elem_w) {
        for (int64_t p = start + threadIdx.x; p < end; p += 256) {
            int32_t e = elem_idx[p];
            acc += elem_w[e] * y[e];
        }
    } else {
        for (int64_t p = start + threadIdx.x; p < end; p += 256) acc += y[elem_idx[p]];
    }
    T total = BlockReduce(temp_storage).Sum(acc);
    if (threadIdx.x == 0) out[node] = total;
}

// ============================================================================
// Single-Sort Exact Semismooth Newton-PAVA Kernels for True QDSFM (p=2)
// Upgraded v2: Parallel Divide-and-Conquer Merge-Hull + Zero Inner Div + Single cut_g
// ============================================================================

template <typename AccT> __device__ __forceinline__ AccT acc_abs(AccT x);
template <> __device__ __forceinline__ double acc_abs<double>(double x) { return fabs(x); }
template <> __device__ __forceinline__ float acc_abs<float>(float x) { return fabsf(x); }
template <typename AccT> __device__ __forceinline__ AccT newton_tol();
template <> __device__ __forceinline__ double newton_tol<double>() { return 1e-14; }
template <> __device__ __forceinline__ float newton_tol<float>() { return 1e-6f; }

template <typename T, typename AccT = double>
__global__ void newton_pava_tier1_kernel(
    int num_edges,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ y_in,
    const T* __restrict__ x_bar,
    const T* __restrict__ a_y,
    const T* __restrict__ a_x,
    const T* __restrict__ alpha_r,
    const T* __restrict__ delta_csr,
    int cut_type,
    T* __restrict__ y_out,
    T* __restrict__ t_out
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_edges) return;
    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > 8) return;

    T ay = a_y ? a_y[r] : (T)1.0;
    T ax = a_x ? a_x[r] : (T)0.0;
    AccT alph = (AccT)alpha_r[r];

    T u[8];
    int idxs[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < k) {
            int64_t e = start + i;
            T v = ay * y_in[e];
            if (x_bar) v += ax * x_bar[node_idx[e]];
            u[i] = v;
            idxs[i] = i;
        }
    }
    for (int i = 1; i < k; ++i) {
        T kv = u[i];
        int ki = idxs[i];
        int j = i - 1;
        while (j >= 0 && (u[j] < kv || (u[j] == kv && idxs[j] > ki))) {
            u[j + 1] = u[j];
            idxs[j + 1] = idxs[j];
            j--;
        }
        u[j + 1] = kv;
        idxs[j + 1] = ki;
    }

    AccT d[8];
    AccT A0 = 0.0, C0 = 0.0;
    AccT prev_g = 0.0;
    for (int j = 0; j < k; ++j) {
        AccT dj;
        if (cut_type == 4) {
            dj = (AccT)delta_csr[start + j];
        } else {
            AccT cur_g = cut_g<AccT>(k, j + 1, cut_type, (AccT)1.0);
            dj = cur_g - prev_g;
            prev_g = cur_g;
        }
        d[j] = dj;
        A0 += dj * (AccT)u[j];
        C0 += dj * dj;
    }
    if (A0 <= 0.0 || alph <= 0.0) {
        for (int j = 0; j < k; ++j) y_out[start + j] = (T)0.0;
        if (t_out) t_out[r] = (T)0.0;
        return;
    }

    AccT t = (alph * A0) / ((AccT)1.0 + alph * C0);
    AccT t_lo = 0.0;
    AccT su[8], sd[8];
    int sc[8];
    int top = 0;

    for (int it = 0; it < 16; ++it) {
        top = 0;
        for (int j = 0; j < k; ++j) {
            AccT cu = (AccT)u[j];
            AccT cd = d[j];
            int cc = 1;
            while (top > 0 && (su[top - 1] - t * sd[top - 1]) * (AccT)cc < (cu - t * cd) * (AccT)sc[top - 1]) {
                top--;
                cu += su[top];
                cd += sd[top];
                cc += sc[top];
            }
            su[top] = cu;
            sd[top] = cd;
            sc[top] = cc;
            top++;
        }
        AccT A = 0.0, C = 0.0;
        for (int b = 0; b < top; ++b) {
            AccT inv_c = (AccT)1.0 / (AccT)sc[b];
            A += sd[b] * su[b] * inv_c;
            C += sd[b] * sd[b] * inv_c;
        }
        AccT t_new = (alph * A) / ((AccT)1.0 + alph * C);
        if (t_new < t_lo) { t = (AccT)0.5 * (t_lo + t); continue; }
        if (acc_abs<AccT>(t_new - t) <= newton_tol<AccT>() * ((AccT)1.0 + t)) { t = t_new; break; }
        if (t_new > t) t_lo = t;
        t = t_new;
    }

    int pos = 0;
    for (int b = 0; b < top; ++b) {
        AccT mean = (su[b] - t * sd[b]) / (AccT)sc[b];
        for (int q = 0; q < sc[b]; ++q) {
            int orig = idxs[pos];
            y_out[start + orig] = (T)((AccT)u[pos] - mean);
            pos++;
        }
    }
    if (t_out) t_out[r] = (T)t;
}

// Tier 2 Newton-PAVA: 9 <= k <= 32 (8-way parallel warp merge-hull!)
template <typename T, typename AccT = double>
__global__ void newton_pava_tier2_kernel(
    int num_edges,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ y_in,
    const T* __restrict__ x_bar,
    const T* __restrict__ a_y,
    const T* __restrict__ a_x,
    const T* __restrict__ alpha_r,
    const T* __restrict__ delta_csr,
    int cut_type,
    T* __restrict__ y_out,
    T* __restrict__ t_out
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (r >= num_edges) return;
    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > 32) return;

    T ay = a_y ? a_y[r] : (T)1.0;
    T ax = a_x ? a_x[r] : (T)0.0;
    AccT alph = (AccT)alpha_r[r];

    T val = neg_inf<T>();
    int idx = lane;
    if (lane < k) {
        int64_t e = start + lane;
        T v = ay * y_in[e];
        if (x_bar) v += ax * x_bar[node_idx[e]];
        val = v;
    }

    // Single 32-lane warp bitonic sort descending
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        bool dir_desc = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            T ov = __shfl_xor_sync(0xffffffff, val, stride);
            int oi = __shfl_xor_sync(0xffffffff, idx, stride);
            bool is_upper = (lane & stride) != 0;
            bool gt = (ov > val) || (ov == val && oi < idx);
            bool lt = (ov < val) || (ov == val && oi > idx);
            bool swap = dir_desc ? (is_upper ? lt : gt) : (is_upper ? gt : lt);
            if (swap) { val = ov; idx = oi; }
        }
    }

    AccT dj = 0.0;
    if (cut_type == 4) {
        if (lane < k) dj = (AccT)delta_csr[start + lane];
    } else {
        AccT g_hi = (lane < k) ? cut_g<AccT>(k, lane + 1, cut_type, (AccT)1.0) : 0.0;
        AccT g_lo = __shfl_up_sync(0xffffffff, g_hi, 1);
        if (lane == 0) g_lo = 0.0;
        dj = g_hi - g_lo;
    }

    AccT u_my = (lane < k) ? (AccT)val : 0.0;
    AccT A0 = (lane < k) ? (dj * u_my) : 0.0;
    AccT C0 = (lane < k) ? (dj * dj) : 0.0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        A0 += __shfl_xor_sync(0xffffffff, A0, off);
        C0 += __shfl_xor_sync(0xffffffff, C0, off);
    }

    if (A0 <= 0.0 || alph <= 0.0) {
        if (lane < k) y_out[start + idx] = (T)0.0;
        if (lane == 0 && t_out) t_out[r] = (T)0.0;
        return;
    }

    __shared__ AccT s_u[4][32];
    __shared__ AccT s_d[4][32];
    __shared__ AccT s_su[4][32];
    __shared__ AccT s_sd[4][32];
    __shared__ int16_t s_cnt[4][32];
    __shared__ int16_t s_prev[4][32];
    __shared__ int16_t s_next[4][32];
    __shared__ int16_t s_tail[4][8];

    if (lane < k) {
        s_u[warp_id][lane] = u_my;
        s_d[warp_id][lane] = dj;
    }
    __syncwarp();

    AccT t = (alph * A0) / ((AccT)1.0 + alph * C0);
    AccT t_lo = 0.0;

    for (int it = 0; it < 20; ++it) {
        // Phase 1: 8-way local PAVA
        if (lane < 8) {
            int L = lane * 4;
            if (L >= k) {
                s_tail[warp_id][lane] = -1;
            } else {
                int R = (L + 4 < k) ? (L + 4) : k;
                int top = L;
                s_su[warp_id][L] = s_u[warp_id][L];
                s_sd[warp_id][L] = s_d[warp_id][L];
                s_cnt[warp_id][L] = 1;
                s_prev[warp_id][L] = -1;
                s_next[warp_id][L] = -1;
                for (int j = L + 1; j < R; ++j) {
                    AccT cu = s_u[warp_id][j];
                    AccT cd = s_d[warp_id][j];
                    if ((s_su[warp_id][top] - t * s_sd[warp_id][top]) < (cu - t * cd) * (AccT)s_cnt[warp_id][top]) {
                        s_cnt[warp_id][j] = 0;
                        s_su[warp_id][top] += cu;
                        s_sd[warp_id][top] += cd;
                        s_cnt[warp_id][top] += 1;
                        while (s_prev[warp_id][top] != -1) {
                            int p = s_prev[warp_id][top];
                            if ((s_su[warp_id][p] - t * s_sd[warp_id][p]) * (AccT)s_cnt[warp_id][top] <
                                (s_su[warp_id][top] - t * s_sd[warp_id][top]) * (AccT)s_cnt[warp_id][p]) {
                                s_su[warp_id][p] += s_su[warp_id][top];
                                s_sd[warp_id][p] += s_sd[warp_id][top];
                                s_cnt[warp_id][p] += s_cnt[warp_id][top];
                                s_cnt[warp_id][top] = 0;
                                top = p;
                            } else {
                                break;
                            }
                        }
                        s_next[warp_id][top] = -1;
                    } else {
                        s_su[warp_id][j] = cu;
                        s_sd[warp_id][j] = cd;
                        s_cnt[warp_id][j] = 1;
                        s_prev[warp_id][j] = (int16_t)top;
                        s_next[warp_id][j] = -1;
                        s_next[warp_id][top] = (int16_t)j;
                        top = j;
                    }
                }
                s_tail[warp_id][lane] = (int16_t)top;
            }
        }
        __syncwarp();

        // Phase 2: 3 binary-tree merge rounds
        #pragma unroll
        for (int stride = 1; stride < 8; stride <<= 1) {
            if (lane < 8 && (lane & ((stride << 1) - 1)) == 0) {
                int lt = s_tail[warp_id][lane];
                int rt = s_tail[warp_id][lane + stride];
                if (lt != -1 && rt != -1) {
                    int top = lt;
                    int cur = (lane + stride) * 4;
                    while (cur != -1 &&
                           (s_su[warp_id][top] - t * s_sd[warp_id][top]) * (AccT)s_cnt[warp_id][cur] <
                           (s_su[warp_id][cur] - t * s_sd[warp_id][cur]) * (AccT)s_cnt[warp_id][top]) {
                        int nxt = s_next[warp_id][cur];
                        s_su[warp_id][top] += s_su[warp_id][cur];
                        s_sd[warp_id][top] += s_sd[warp_id][cur];
                        s_cnt[warp_id][top] += s_cnt[warp_id][cur];
                        s_cnt[warp_id][cur] = 0;
                        while (s_prev[warp_id][top] != -1) {
                            int p = s_prev[warp_id][top];
                            if ((s_su[warp_id][p] - t * s_sd[warp_id][p]) * (AccT)s_cnt[warp_id][top] <
                                (s_su[warp_id][top] - t * s_sd[warp_id][top]) * (AccT)s_cnt[warp_id][p]) {
                                s_su[warp_id][p] += s_su[warp_id][top];
                                s_sd[warp_id][p] += s_sd[warp_id][top];
                                s_cnt[warp_id][p] += s_cnt[warp_id][top];
                                s_cnt[warp_id][top] = 0;
                                top = p;
                            } else {
                                break;
                            }
                        }
                        cur = nxt;
                    }
                    s_next[warp_id][top] = (int16_t)cur;
                    if (cur != -1) {
                        s_prev[warp_id][cur] = (int16_t)top;
                        s_tail[warp_id][lane] = (int16_t)rt;
                    } else {
                        s_tail[warp_id][lane] = (int16_t)top;
                    }
                }
            }
            __syncwarp();
        }

        // Parallel warp reduction of (A, C) over block heads (cnt > 0)
        AccT A = 0.0, C = 0.0;
        if (lane < k && s_cnt[warp_id][lane] > 0) {
            AccT inv_c = (AccT)1.0 / (AccT)s_cnt[warp_id][lane];
            A = s_sd[warp_id][lane] * s_su[warp_id][lane] * inv_c;
            C = s_sd[warp_id][lane] * s_sd[warp_id][lane] * inv_c;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            A += __shfl_xor_sync(0xffffffff, A, off);
            C += __shfl_xor_sync(0xffffffff, C, off);
        }
        AccT t_new = (alph * A) / ((AccT)1.0 + alph * C);
        if (t_new < t_lo) { t = (AccT)0.5 * (t_lo + t); continue; }
        if (acc_abs<AccT>(t_new - t) <= newton_tol<AccT>() * ((AccT)1.0 + t)) { t = t_new; break; }
        if (t_new > t) t_lo = t;
        t = t_new;
    }

    // Parallel warp inclusive-max scan unpack
    int own = (lane < k && s_cnt[warp_id][lane] > 0) ? lane : -1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xffffffff, own, off);
        if (lane >= off && up > own) own = up;
    }
    if (lane < k) {
        AccT mean = (s_su[warp_id][own] - t * s_sd[warp_id][own]) / (AccT)s_cnt[warp_id][own];
        y_out[start + idx] = (T)(u_my - mean);
    }
    if (lane == 0 && t_out) t_out[r] = (T)t;
}

// Tier 3a (33..128: 64x2) & Tier 3b (129..512: 128x4) Parallel Merge-Hull Newton-PAVA
template <typename T, int BLOCK_THREADS, int ITEMS, typename AccT = double>
__global__ void newton_pava_tier3_tpl_kernel(
    int num_edges,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ y_in,
    const T* __restrict__ x_bar,
    const T* __restrict__ a_y,
    const T* __restrict__ a_x,
    const T* __restrict__ alpha_r,
    const T* __restrict__ delta_csr,
    int cut_type,
    T* __restrict__ y_out,
    T* __restrict__ t_out
) {
    constexpr int CAP = BLOCK_THREADS * ITEMS;
    int r = blockIdx.x;
    if (r >= num_edges) return;
    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > CAP) return;

    T ay = a_y ? a_y[r] : (T)1.0;
    T ax = a_x ? a_x[r] : (T)0.0;
    AccT alph = (AccT)alpha_r[r];

    using BlockSort = cub::BlockRadixSort<T, BLOCK_THREADS, ITEMS, int>;
    using BlockReduceD = cub::BlockReduce<AccT, BLOCK_THREADS>;
    using BlockScanInt = cub::BlockScan<int, BLOCK_THREADS>;
    __shared__ union {
        typename BlockSort::TempStorage sort_storage;
        typename BlockReduceD::TempStorage red_storage;
        typename BlockScanInt::TempStorage scan_storage;
    } temp;

    __shared__ AccT s_u[CAP];
    __shared__ AccT s_d[CAP];
    __shared__ AccT s_su[CAP];
    __shared__ AccT s_sd[CAP];
    __shared__ int s_idxs[CAP];
    __shared__ int16_t s_cnt[CAP];
    __shared__ int16_t s_prev[CAP];
    __shared__ int16_t s_next[CAP];
    __shared__ int16_t s_tail[BLOCK_THREADS];
    __shared__ AccT s_t;
    __shared__ int s_stop;
    __shared__ AccT s_A0;
    __shared__ AccT s_C0;

    T keys[ITEMS];
    int vals[ITEMS];
    int base = threadIdx.x * ITEMS;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int idx = base + i;
        if (idx < k) {
            int64_t e = start + idx;
            T v = ay * y_in[e];
            if (x_bar) v += ax * x_bar[node_idx[e]];
            keys[i] = v;
            vals[i] = idx;
        } else {
            keys[i] = neg_inf<T>();
            vals[i] = -1;
        }
    }
    BlockSort(temp.sort_storage).SortDescending(keys, vals);
    __syncthreads();

    // Compute g(pos+1) into s_su temporarily (s_su has CAP doubles; g(0)=0 handled via pos==0 check)
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int pos = base + i;
        if (pos < k) {
            s_u[pos] = (AccT)keys[i];
            s_idxs[pos] = vals[i];
            if (cut_type != 4) {
                s_su[pos] = cut_g<AccT>(k, pos + 1, cut_type, (AccT)1.0);
            }
        }
    }
    __syncthreads();

    AccT a0_loc = 0.0, c0_loc = 0.0;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int pos = base + i;
        if (pos < k) {
            AccT dj;
            if (cut_type == 4) {
                dj = (AccT)delta_csr[start + pos];
            } else {
                AccT g_lo = (pos == 0) ? 0.0 : s_su[pos - 1];
                dj = s_su[pos] - g_lo;
            }
            s_d[pos] = dj;
            a0_loc += dj * s_u[pos];
            c0_loc += dj * dj;
        }
    }
    __syncthreads();

    AccT A0 = BlockReduceD(temp.red_storage).Sum(a0_loc);
    __syncthreads();
    AccT C0 = BlockReduceD(temp.red_storage).Sum(c0_loc);
    if (threadIdx.x == 0) { s_A0 = A0; s_C0 = C0; }
    __syncthreads();
    A0 = s_A0; C0 = s_C0;

    if (A0 <= 0.0 || alph <= 0.0) {
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            int pos = base + i;
            if (pos < k) y_out[start + s_idxs[pos]] = (T)0.0;
        }
        if (threadIdx.x == 0 && t_out) t_out[r] = (T)0.0;
        return;
    }

    AccT t = (alph * A0) / ((AccT)1.0 + alph * C0);
    AccT t_lo = 0.0;
    int L = base;
    int R = (L + ITEMS < k) ? (L + ITEMS) : k;

    for (int it = 0; it < 24; ++it) {
        // Phase 1: BLOCK_THREADS-way local PAVA
        if (L >= k) {
            s_tail[threadIdx.x] = -1;
        } else {
            int top = L;
            s_su[L] = s_u[L];
            s_sd[L] = s_d[L];
            s_cnt[L] = 1;
            s_prev[L] = -1;
            s_next[L] = -1;
            for (int j = L + 1; j < R; ++j) {
                AccT cu = s_u[j];
                AccT cd = s_d[j];
                if ((s_su[top] - t * s_sd[top]) < (cu - t * cd) * (AccT)s_cnt[top]) {
                    s_cnt[j] = 0;
                    s_su[top] += cu;
                    s_sd[top] += cd;
                    s_cnt[top] += 1;
                    while (s_prev[top] != -1) {
                        int p = s_prev[top];
                        if ((s_su[p] - t * s_sd[p]) * (AccT)s_cnt[top] <
                            (s_su[top] - t * s_sd[top]) * (AccT)s_cnt[p]) {
                            s_su[p] += s_su[top];
                            s_sd[p] += s_sd[top];
                            s_cnt[p] += s_cnt[top];
                            s_cnt[top] = 0;
                            top = p;
                        } else {
                            break;
                        }
                    }
                    s_next[top] = -1;
                } else {
                    s_su[j] = cu;
                    s_sd[j] = cd;
                    s_cnt[j] = 1;
                    s_prev[j] = (int16_t)top;
                    s_next[j] = -1;
                    s_next[top] = (int16_t)j;
                    top = j;
                }
            }
            s_tail[threadIdx.x] = (int16_t)top;
        }
        __syncthreads();

        // Phase 2: log2(BLOCK_THREADS) parallel binary-tree merge rounds
        for (int stride = 1; stride < BLOCK_THREADS; stride <<= 1) {
            if ((threadIdx.x & ((stride << 1) - 1)) == 0) {
                int lt = s_tail[threadIdx.x];
                int rt = s_tail[threadIdx.x + stride];
                if (lt != -1 && rt != -1) {
                    int top = lt;
                    int cur = (threadIdx.x + stride) * ITEMS;
                    while (cur != -1 &&
                           (s_su[top] - t * s_sd[top]) * (AccT)s_cnt[cur] <
                           (s_su[cur] - t * s_sd[cur]) * (AccT)s_cnt[top]) {
                        int nxt = s_next[cur];
                        s_su[top] += s_su[cur];
                        s_sd[top] += s_sd[cur];
                        s_cnt[top] += s_cnt[cur];
                        s_cnt[cur] = 0;
                        while (s_prev[top] != -1) {
                            int p = s_prev[top];
                            if ((s_su[p] - t * s_sd[p]) * (AccT)s_cnt[top] <
                                (s_su[top] - t * s_sd[top]) * (AccT)s_cnt[p]) {
                                s_su[p] += s_su[top];
                                s_sd[p] += s_sd[top];
                                s_cnt[p] += s_cnt[top];
                                s_cnt[top] = 0;
                                top = p;
                            } else {
                                break;
                            }
                        }
                        cur = nxt;
                    }
                    s_next[top] = (int16_t)cur;
                    if (cur != -1) {
                        s_prev[cur] = (int16_t)top;
                        s_tail[threadIdx.x] = (int16_t)rt;
                    } else {
                        s_tail[threadIdx.x] = (int16_t)top;
                    }
                }
            }
            __syncthreads();
        }

        // Parallel BlockReduce of (A, C) over surviving block heads
        AccT a_loc = 0.0, c_loc = 0.0;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            int pos = base + i;
            if (pos < k && s_cnt[pos] > 0) {
                AccT inv_c = (AccT)1.0 / (AccT)s_cnt[pos];
                a_loc += s_sd[pos] * s_su[pos] * inv_c;
                c_loc += s_sd[pos] * s_sd[pos] * inv_c;
            }
        }
        AccT A = BlockReduceD(temp.red_storage).Sum(a_loc);
        __syncthreads();
        AccT C = BlockReduceD(temp.red_storage).Sum(c_loc);
        if (threadIdx.x == 0) {
            AccT t_new = (alph * A) / ((AccT)1.0 + alph * C);
            if (t_new < t_lo) {
                s_t = (AccT)0.5 * (t_lo + t);
                s_stop = 0;
            } else if (acc_abs<AccT>(t_new - t) <= newton_tol<AccT>() * ((AccT)1.0 + t)) {
                s_t = t_new;
                s_stop = 1;
            } else {
                if (t_new > t) t_lo = t;
                s_t = t_new;
                s_stop = 0;
            }
        }
        __syncthreads();
        t = s_t;
        if (s_stop) break;
    }

    // Phase 3: Parallel BlockScan(Max) unpack + scatter
    int loc_own[ITEMS];
    int rmax = -1;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int pos = base + i;
        if (pos < k && s_cnt[pos] > 0) rmax = pos;
        loc_own[i] = rmax;
    }
    int prefix_max = -1;
    BlockScanInt(temp.scan_storage).ExclusiveScan(rmax, prefix_max, -1, IntMaxOp());
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int pos = base + i;
        if (pos < k) {
            int own = (loc_own[i] > prefix_max) ? loc_own[i] : prefix_max;
            AccT mean = (s_su[own] - t * s_sd[own]) / (AccT)s_cnt[own];
            y_out[start + s_idxs[pos]] = (T)(s_u[pos] - mean);
        }
    }
    if (threadIdx.x == 0 && t_out) t_out[r] = (T)t;
}

// Tier 4 Newton-PAVA: k > 512 (1 CTA = 256 threads per edge, single delta_buf pass, 256-way Merge-Hull!)
template <typename T, typename AccT = double>
__global__ void newton_pava_tier4_cta_kernel(
    int num_edges_t4,
    int64_t base_offset,
    const int64_t* __restrict__ ptr_t4,
    const T* __restrict__ keys_sorted,
    const T* __restrict__ alpha_t4,
    const T* __restrict__ delta_csr,
    int cut_type,
    AccT* __restrict__ delta_buf,      // reuses dead keys_in!
    AccT* __restrict__ scratch_su,
    AccT* __restrict__ scratch_sd,
    int32_t* __restrict__ scratch_sc,
    int32_t* __restrict__ scratch_prev,  // reuses dead idxs_in!
    int32_t* __restrict__ scratch_next,
    T* __restrict__ x_pava_out,
    T* __restrict__ t_out_t4
) {
    int r = blockIdx.x;
    if (r >= num_edges_t4) return;
    int64_t gstart = ptr_t4[r];
    int64_t lstart = gstart - base_offset;
    int k = (int)(ptr_t4[r + 1] - gstart);
    if (k <= 0) return;
    AccT alph = (AccT)alpha_t4[r];

    const T* vals = keys_sorted + lstart;
    AccT* dbuf = delta_buf + lstart;
    AccT* su = scratch_su + lstart;
    AccT* sd = scratch_sd + lstart;
    int32_t* sc = scratch_sc + lstart;
    int32_t* prev = scratch_prev + lstart;
    int32_t* next = scratch_next + lstart;
    T* xout = x_pava_out + lstart;

    using BlockReduceD = cub::BlockReduce<AccT, 256>;
    using BlockScanInt = cub::BlockScan<int, 256>;
    __shared__ union {
        typename BlockReduceD::TempStorage red_storage;
        typename BlockScanInt::TempStorage scan_storage;
    } temp;
    __shared__ AccT s_g[257];
    __shared__ int s_head[256];
    __shared__ int s_tail[256];
    __shared__ AccT s_t;
    __shared__ int s_stop;
    __shared__ AccT s_A0;
    __shared__ AccT s_C0;
    __shared__ int s_carry;

    int tid = threadIdx.x;

    // Step 1: Compute delta_buf[pos] ONCE + accumulate (A0, C0) in coalesced 256-thread chunks
    AccT a0_loc = 0.0, c0_loc = 0.0;
    AccT prev_chunk_g = 0.0;
    for (int chunk = 0; chunk < k; chunk += 256) {
        int pos = chunk + tid;
        AccT dj = 0.0;
        if (cut_type == 4) {
            if (pos < k) dj = (AccT)delta_csr[gstart + pos];
        } else {
            if (tid == 0) s_g[0] = prev_chunk_g;
            s_g[tid + 1] = (pos < k) ? cut_g<AccT>(k, pos + 1, cut_type, (AccT)1.0) : 0.0;
            __syncthreads();
            if (pos < k) dj = s_g[tid + 1] - s_g[tid];
            int end_in_chunk = (chunk + 256 <= k) ? 256 : (k - chunk);
            prev_chunk_g = s_g[end_in_chunk];
            __syncthreads();
        }
        if (pos < k) {
            dbuf[pos] = dj;
            AccT uv = (AccT)vals[pos];
            a0_loc += dj * uv;
            c0_loc += dj * dj;
        }
    }
    AccT A0 = BlockReduceD(temp.red_storage).Sum(a0_loc);
    __syncthreads();
    AccT C0 = BlockReduceD(temp.red_storage).Sum(c0_loc);
    if (tid == 0) { s_A0 = A0; s_C0 = C0; }
    __syncthreads();
    A0 = s_A0; C0 = s_C0;

    if (A0 <= 0.0 || alph <= 0.0) {
        for (int pos = tid; pos < k; pos += 256) xout[pos] = vals[pos];
        if (tid == 0 && t_out_t4) t_out_t4[r] = (T)0.0;
        return;
    }

    AccT t = (alph * A0) / ((AccT)1.0 + alph * C0);
    AccT t_lo = 0.0;
    int L = (int)(((int64_t)tid * (int64_t)k) / 256);
    int R = (int)(((int64_t)(tid + 1) * (int64_t)k) / 256);

    for (int it = 0; it < 28; ++it) {
        // Phase 1: 256-way parallel local PAVA on [L, R)
        if (L >= R) {
            s_head[tid] = -1;
            s_tail[tid] = -1;
        } else {
            int top = L;
            su[L] = (AccT)vals[L];
            sd[L] = dbuf[L];
            sc[L] = 1;
            prev[L] = -1;
            next[L] = -1;
            for (int j = L + 1; j < R; ++j) {
                AccT cu = (AccT)vals[j];
                AccT cd = dbuf[j];
                if ((su[top] - t * sd[top]) < (cu - t * cd) * (AccT)sc[top]) {
                    sc[j] = 0;
                    su[top] += cu;
                    sd[top] += cd;
                    sc[top] += 1;
                    while (prev[top] != -1) {
                        int p = prev[top];
                        if ((su[p] - t * sd[p]) * (AccT)sc[top] <
                            (su[top] - t * sd[top]) * (AccT)sc[p]) {
                            su[p] += su[top];
                            sd[p] += sd[top];
                            sc[p] += sc[top];
                            sc[top] = 0;
                            top = p;
                        } else {
                            break;
                        }
                    }
                    next[top] = -1;
                } else {
                    su[j] = cu;
                    sd[j] = cd;
                    sc[j] = 1;
                    prev[j] = top;
                    next[j] = -1;
                    next[top] = j;
                    top = j;
                }
            }
            s_head[tid] = L;
            s_tail[tid] = top;
        }
        __syncthreads();

        // Phase 2: 8 binary-tree merge rounds
        for (int stride = 1; stride < 256; stride <<= 1) {
            if ((tid & ((stride << 1) - 1)) == 0) {
                int lt = s_tail[tid];
                int rh = s_head[tid + stride];
                int rt = s_tail[tid + stride];
                if (lt != -1 && rt != -1) {
                    int top = lt;
                    int cur = rh;
                    while (cur != -1 &&
                           (su[top] - t * sd[top]) * (AccT)sc[cur] <
                           (su[cur] - t * sd[cur]) * (AccT)sc[top]) {
                        int nxt = next[cur];
                        su[top] += su[cur];
                        sd[top] += sd[cur];
                        sc[top] += sc[cur];
                        sc[cur] = 0;
                        while (prev[top] != -1) {
                            int p = prev[top];
                            if ((su[p] - t * sd[p]) * (AccT)sc[top] <
                                (su[top] - t * sd[top]) * (AccT)sc[p]) {
                                su[p] += su[top];
                                sd[p] += sd[top];
                                sc[p] += sc[top];
                                sc[top] = 0;
                                top = p;
                            } else {
                                break;
                            }
                        }
                        cur = nxt;
                    }
                    next[top] = cur;
                    if (cur != -1) {
                        prev[cur] = top;
                        s_tail[tid] = rt;
                    } else {
                        s_tail[tid] = top;
                    }
                }
            }
            __syncthreads();
        }

        // Parallel BlockReduce of (A, C) over block heads (coalesced stride-256!)
        AccT a_loc = 0.0, c_loc = 0.0;
        for (int pos = tid; pos < k; pos += 256) {
            int c = sc[pos];
            if (c > 0) {
                AccT inv_c = (AccT)1.0 / (AccT)c;
                a_loc += sd[pos] * su[pos] * inv_c;
                c_loc += sd[pos] * sd[pos] * inv_c;
            }
        }
        AccT A = BlockReduceD(temp.red_storage).Sum(a_loc);
        __syncthreads();
        AccT C = BlockReduceD(temp.red_storage).Sum(c_loc);
        if (tid == 0) {
            AccT t_new = (alph * A) / ((AccT)1.0 + alph * C);
            if (t_new < t_lo) {
                s_t = (AccT)0.5 * (t_lo + t);
                s_stop = 0;
            } else if (acc_abs<AccT>(t_new - t) <= newton_tol<AccT>() * ((AccT)1.0 + t)) {
                s_t = t_new;
                s_stop = 1;
            } else {
                if (t_new > t) t_lo = t;
                s_t = t_new;
                s_stop = 0;
            }
        }
        __syncthreads();
        t = s_t;
        if (s_stop) break;
    }

    // Coalesced 256-thread chunked InclusiveScan(Max) unpack
    int carry = -1;
    for (int chunk = 0; chunk < k; chunk += 256) {
        int pos = chunk + tid;
        int v = (pos < k && sc[pos] > 0) ? pos : -1;
        int own;
        BlockScanInt(temp.scan_storage).InclusiveScan(v, own, IntMaxOp());
        __syncthreads();
        int final_own = (own > carry) ? own : carry;
        if (pos < k) {
            xout[pos] = (T)((su[final_own] - t * sd[final_own]) / (AccT)sc[final_own]);
        }
        if (tid == 255) s_carry = final_own;
        __syncthreads();
        carry = s_carry;
    }
    if (tid == 0 && t_out_t4) t_out_t4[r] = (T)t;
}

// ============================================================================
// Extern "C" C-API Wrappers for Python ctypes
// ============================================================================
extern "C" {

void launch_newton_pava_tier1_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* alpha_r, const double* delta_csr, int cut_type,
    double* y_out, double* t_out, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    int blocks = (num_edges + 255) / 256;
    newton_pava_tier1_kernel<double><<<blocks, 256, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out
    );
}

void launch_newton_pava_tier2_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* alpha_r, const double* delta_csr, int cut_type,
    double* y_out, double* t_out, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    int blocks = (num_edges + 3) / 4;
    newton_pava_tier2_kernel<double><<<blocks, 128, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out
    );
}

void launch_newton_pava_tier3a_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* alpha_r, const double* delta_csr, int cut_type,
    double* y_out, double* t_out, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    newton_pava_tier3_tpl_kernel<double, 64, 2><<<num_edges, 64, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out
    );
}

void launch_newton_pava_tier3b_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* alpha_r, const double* delta_csr, int cut_type,
    double* y_out, double* t_out, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    newton_pava_tier3_tpl_kernel<double, 128, 4><<<num_edges, 128, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out
    );
}

void launch_newton_pava_tier3_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* alpha_r, const double* delta_csr, int cut_type,
    double* y_out, double* t_out, cudaStream_t stream
) {
    launch_newton_pava_tier3b_f64(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out, stream
    );
}

void launch_newton_pava_tier4_f64(
    int num_edges_t4, int64_t nnz_t4, int64_t base_offset,
    const int64_t* ptr_all, const int64_t* ptr_t4, const int32_t* rel_offsets_t4,
    const int32_t* edge_of_elem, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* alpha_t4, const double* delta_csr, int cut_type,
    double* y_out, double* t_out_t4,
    void* d_temp, size_t temp_bytes,
    double* keys_in, double* keys_out, int32_t* idxs_in, int32_t* idxs_out,
    double* scratch_su, double* scratch_sd, int32_t* scratch_sc, int32_t* scratch_next, double* x_pava,
    cudaStream_t stream
) {
    if (num_edges_t4 <= 0 || nnz_t4 <= 0) return;
    int threads = 256;
    int blocks_e = (int)((nnz_t4 + threads - 1) / threads);
    tier4_prep_kernel<double><<<blocks_e, threads, 0, stream>>>(
        nnz_t4, base_offset, edge_of_elem, ptr_all, node_idx, y_in, x_bar, a_y, a_x, nullptr, keys_in, idxs_in
    );
    cub::DeviceSegmentedRadixSort::SortPairsDescending(
        d_temp, temp_bytes, keys_in, keys_out, idxs_in, idxs_out,
        (int)nnz_t4, num_edges_t4, rel_offsets_t4, rel_offsets_t4 + 1, 0, sizeof(double) * 8, stream
    );
    // Reuse dead keys_in as delta_buf and dead idxs_in as scratch_prev!
    newton_pava_tier4_cta_kernel<double><<<num_edges_t4, 256, 0, stream>>>(
        num_edges_t4, base_offset, ptr_t4, keys_out, alpha_t4, delta_csr, cut_type,
        keys_in, scratch_su, scratch_sd, scratch_sc, idxs_in, scratch_next, x_pava, t_out_t4
    );
    tier4_scatter_kernel<double><<<blocks_e, threads, 0, stream>>>(
        nnz_t4, base_offset, edge_of_elem, ptr_all, node_idx, keys_out, idxs_out, x_pava, nullptr, nullptr, y_out, nullptr, nullptr
    );
}

void launch_kt_mul_f64(
    int num_small, const int32_t* small_ids,
    int num_hubs, const int32_t* hub_ids,
    const int64_t* node_ptr, const int32_t* elem_idx,
    const double* y, const double* elem_w, double* out, cudaStream_t stream
) {
    if (num_small > 0) {
        int blocks = (num_small + 255) / 256;
        kt_mul_small_kernel<double><<<blocks, 256, 0, stream>>>(
            num_small, small_ids, node_ptr, elem_idx, y, elem_w, out
        );
    }
    if (num_hubs > 0) {
        kt_mul_hub_kernel<double><<<num_hubs, 256, 0, stream>>>(
            num_hubs, hub_ids, node_ptr, elem_idx, y, elem_w, out
        );
    }
}

void launch_kt_mul_f32(
    int num_small, const int32_t* small_ids,
    int num_hubs, const int32_t* hub_ids,
    const int64_t* node_ptr, const int32_t* elem_idx,
    const float* y, const float* elem_w, float* out, cudaStream_t stream
) {
    if (num_small > 0) {
        int blocks = (num_small + 255) / 256;
        kt_mul_small_kernel<float><<<blocks, 256, 0, stream>>>(
            num_small, small_ids, node_ptr, elem_idx, y, elem_w, out
        );
    }
    if (num_hubs > 0) {
        kt_mul_hub_kernel<float><<<num_hubs, 256, 0, stream>>>(
            num_hubs, hub_ids, node_ptr, elem_idx, y, elem_w, out
        );
    }
}

size_t tier4_sort_keys_temp_bytes_f64(int num_edges_t4, int64_t nnz_t4) {
    size_t temp_bytes = 0;
    cub::DeviceSegmentedRadixSort::SortKeysDescending(
        nullptr, temp_bytes,
        (const double*)nullptr, (double*)nullptr,
        (int)nnz_t4, num_edges_t4,
        (const int32_t*)nullptr, (const int32_t*)nullptr
    );
    return temp_bytes;
}

void launch_proj_tier1_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* weights, const double* c_shift, const double* delta_csr, int cut_type,
    double* y_out, double* u_out, const double* drs_inv_a, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    int blocks = (num_edges + 255) / 256;
    proj_tier1_kernel<double><<<blocks, 256, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier1_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* weights, const float* c_shift, const float* delta_csr, int cut_type,
    float* y_out, float* u_out, const float* drs_inv_a, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    int blocks = (num_edges + 255) / 256;
    proj_tier1_kernel<float><<<blocks, 256, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier2_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* weights, const double* c_shift, const double* delta_csr, int cut_type,
    double* y_out, double* u_out, const double* drs_inv_a, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    int blocks = (num_edges + 3) / 4;
    proj_tier2_kernel<double><<<blocks, 128, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier2_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* weights, const float* c_shift, const float* delta_csr, int cut_type,
    float* y_out, float* u_out, const float* drs_inv_a, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    int blocks = (num_edges + 3) / 4;
    proj_tier2_kernel<float><<<blocks, 128, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier3a_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* weights, const double* c_shift, const double* delta_csr, int cut_type,
    double* y_out, double* u_out, const double* drs_inv_a, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    proj_tier3_tpl_kernel<double, 64, 2><<<num_edges, 64, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier3a_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* weights, const float* c_shift, const float* delta_csr, int cut_type,
    float* y_out, float* u_out, const float* drs_inv_a, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    proj_tier3_tpl_kernel<float, 64, 2><<<num_edges, 64, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier3b_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* weights, const double* c_shift, const double* delta_csr, int cut_type,
    double* y_out, double* u_out, const double* drs_inv_a, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    proj_tier3_tpl_kernel<double, 128, 4><<<num_edges, 128, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier3b_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* weights, const float* c_shift, const float* delta_csr, int cut_type,
    float* y_out, float* u_out, const float* drs_inv_a, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    proj_tier3_tpl_kernel<float, 128, 4><<<num_edges, 128, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier3_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* weights, const double* c_shift, const double* delta_csr, int cut_type,
    double* y_out, double* u_out, const double* drs_inv_a, cudaStream_t stream
) {
    launch_proj_tier3b_f64(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a, stream
    );
}

void launch_proj_tier3_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* weights, const float* c_shift, const float* delta_csr, int cut_type,
    float* y_out, float* u_out, const float* drs_inv_a, cudaStream_t stream
) {
    launch_proj_tier3b_f32(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a, stream
    );
}

size_t tier4_sort_temp_bytes_f64(int num_edges_t4, int64_t nnz_t4) {
    size_t temp_bytes = 0;
    cub::DeviceSegmentedRadixSort::SortPairsDescending(
        nullptr, temp_bytes,
        (const double*)nullptr, (double*)nullptr,
        (const int32_t*)nullptr, (int32_t*)nullptr,
        (int)nnz_t4, num_edges_t4,
        (const int32_t*)nullptr, (const int32_t*)nullptr
    );
    return temp_bytes;
}

size_t tier4_sort_temp_bytes_f32(int num_edges_t4, int64_t nnz_t4) {
    size_t temp_bytes = 0;
    cub::DeviceSegmentedRadixSort::SortPairsDescending(
        nullptr, temp_bytes,
        (const float*)nullptr, (float*)nullptr,
        (const int32_t*)nullptr, (int32_t*)nullptr,
        (int)nnz_t4, num_edges_t4,
        (const int32_t*)nullptr, (const int32_t*)nullptr
    );
    return temp_bytes;
}

void launch_proj_tier4_f64(
    int num_edges_t4, int64_t nnz_t4, int64_t base_offset,
    const int64_t* ptr_all, const int64_t* ptr_t4, const int32_t* rel_offsets_t4,
    const int32_t* edge_of_elem, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* weights_t4, const double* c_shift, const double* delta_csr, int cut_type,
    double* y_out, double* u_out, const double* drs_inv_a,
    void* d_temp, size_t temp_bytes,
    double* keys_in, double* keys_out, int32_t* idxs_in, int32_t* idxs_out,
    double* scratch_sum, int32_t* scratch_cnt, int32_t* scratch_next, double* x_pava,
    cudaStream_t stream
) {
    if (num_edges_t4 <= 0 || nnz_t4 <= 0) return;
    int threads = 256;
    int blocks_e = (int)((nnz_t4 + threads - 1) / threads);
    tier4_prep_kernel<double><<<blocks_e, threads, 0, stream>>>(
        nnz_t4, base_offset, edge_of_elem, ptr_all, node_idx, y_in, x_bar, a_y, a_x, c_shift, keys_in, idxs_in
    );
    cub::DeviceSegmentedRadixSort::SortPairsDescending(
        d_temp, temp_bytes, keys_in, keys_out, idxs_in, idxs_out,
        (int)nnz_t4, num_edges_t4, rel_offsets_t4, rel_offsets_t4 + 1, 0, sizeof(double) * 8, stream
    );
    // Reuse dead idxs_in as scratch_prev!
    tier4_pava_cta_kernel<double><<<num_edges_t4, 256, 0, stream>>>(
        num_edges_t4, base_offset, ptr_t4, keys_out, weights_t4, delta_csr, cut_type,
        scratch_sum, scratch_cnt, idxs_in, scratch_next, x_pava
    );
    tier4_scatter_kernel<double><<<blocks_e, threads, 0, stream>>>(
        nnz_t4, base_offset, edge_of_elem, ptr_all, node_idx, keys_out, idxs_out, x_pava, x_bar, c_shift, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier4_f32(
    int num_edges_t4, int64_t nnz_t4, int64_t base_offset,
    const int64_t* ptr_all, const int64_t* ptr_t4, const int32_t* rel_offsets_t4,
    const int32_t* edge_of_elem, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* weights_t4, const float* c_shift, const float* delta_csr, int cut_type,
    float* y_out, float* u_out, const float* drs_inv_a,
    void* d_temp, size_t temp_bytes,
    float* keys_in, float* keys_out, int32_t* idxs_in, int32_t* idxs_out,
    float* scratch_sum, int32_t* scratch_cnt, int32_t* scratch_next, float* x_pava,
    cudaStream_t stream
) {
    if (num_edges_t4 <= 0 || nnz_t4 <= 0) return;
    int threads = 256;
    int blocks_e = (int)((nnz_t4 + threads - 1) / threads);
    tier4_prep_kernel<float><<<blocks_e, threads, 0, stream>>>(
        nnz_t4, base_offset, edge_of_elem, ptr_all, node_idx, y_in, x_bar, a_y, a_x, c_shift, keys_in, idxs_in
    );
    cub::DeviceSegmentedRadixSort::SortPairsDescending(
        d_temp, temp_bytes, keys_in, keys_out, idxs_in, idxs_out,
        (int)nnz_t4, num_edges_t4, rel_offsets_t4, rel_offsets_t4 + 1, 0, sizeof(float) * 8, stream
    );
    tier4_pava_cta_kernel<float><<<num_edges_t4, 256, 0, stream>>>(
        num_edges_t4, base_offset, ptr_t4, keys_out, weights_t4, delta_csr, cut_type,
        scratch_sum, scratch_cnt, idxs_in, scratch_next, x_pava
    );
    tier4_scatter_kernel<float><<<blocks_e, threads, 0, stream>>>(
        nnz_t4, base_offset, edge_of_elem, ptr_all, node_idx, keys_out, idxs_out, x_pava, x_bar, c_shift, y_out, u_out, drs_inv_a
    );
}

void launch_lovasz_tiers_v2_f64(
    int n_t1, int n_t2, int n_t3a, int n_t3b, int n_t4, int64_t nnz_t4, int64_t base_offset_t4,
    const int64_t* ptr, const int32_t* rel_offsets_t4, const int32_t* node_idx,
    const double* x, const double* weights, const double* c_shift, const double* delta_csr, int cut_type,
    double* out_edge_val,
    void* d_temp, size_t temp_bytes, double* keys_in, double* keys_out,
    cudaStream_t stream
) {
    if (n_t1 > 0) {
        int blocks = (n_t1 + 255) / 256;
        lovasz_tier1_kernel<double><<<blocks, 256, 0, stream>>>(
            n_t1, ptr, node_idx, x, weights, c_shift, delta_csr, cut_type, out_edge_val
        );
    }
    int off2 = n_t1;
    if (n_t2 > 0) {
        int blocks = (n_t2 + 3) / 4;
        lovasz_tier2_kernel<double><<<blocks, 128, 0, stream>>>(
            n_t2, ptr + off2, node_idx, x, weights ? weights + off2 : nullptr, c_shift, delta_csr, cut_type, out_edge_val + off2
        );
    }
    int off3a = off2 + n_t2;
    if (n_t3a > 0) {
        lovasz_tier3_tpl_kernel<double, 64, 2><<<n_t3a, 64, 0, stream>>>(
            n_t3a, ptr + off3a, node_idx, x, weights ? weights + off3a : nullptr, c_shift, delta_csr, cut_type, out_edge_val + off3a
        );
    }
    int off3b = off3a + n_t3a;
    if (n_t3b > 0) {
        lovasz_tier3_tpl_kernel<double, 128, 4><<<n_t3b, 128, 0, stream>>>(
            n_t3b, ptr + off3b, node_idx, x, weights ? weights + off3b : nullptr, c_shift, delta_csr, cut_type, out_edge_val + off3b
        );
    }
    int off4 = off3b + n_t3b;
    if (n_t4 > 0 && nnz_t4 > 0) {
        int blocks_e = (int)((nnz_t4 + 255) / 256);
        lovasz_tier4_gather_kernel<double><<<blocks_e, 256, 0, stream>>>(
            nnz_t4, base_offset_t4, node_idx, x, keys_in
        );
        cub::DeviceSegmentedRadixSort::SortKeysDescending(
            d_temp, temp_bytes, keys_in, keys_out,
            (int)nnz_t4, n_t4, rel_offsets_t4, rel_offsets_t4 + 1, 0, sizeof(double) * 8, stream
        );
        lovasz_tier4_reduce_cta_kernel<double><<<n_t4, 256, 0, stream>>>(
            n_t4, base_offset_t4, ptr + off4, node_idx, x, keys_out,
            weights ? weights + off4 : nullptr, c_shift, delta_csr, cut_type, out_edge_val + off4
        );
    }
}

void launch_lovasz_tiers_f64(
    int n_t1, int n_t2, int n_t3, int n_t4, int64_t nnz_t4, int64_t base_offset_t4,
    const int64_t* ptr, const int32_t* rel_offsets_t4, const int32_t* node_idx,
    const double* x, const double* weights, const double* c_shift, const double* delta_csr, int cut_type,
    double* out_edge_val,
    void* d_temp, size_t temp_bytes, double* keys_in, double* keys_out,
    cudaStream_t stream
) {
    launch_lovasz_tiers_v2_f64(
        n_t1, n_t2, 0, n_t3, n_t4, nnz_t4, base_offset_t4,
        ptr, rel_offsets_t4, node_idx, x, weights, c_shift, delta_csr, cut_type,
        out_edge_val, d_temp, temp_bytes, keys_in, keys_out, stream
    );
}

void launch_mnp_warp_f64(
    int num_cliques, const int64_t* ptr, const double* v_in,
    const double* elem_w, const double* clique_w, int mnp_type,
    int max_iters, double tol_gap, double* y_out, int32_t* iters_out,
    cudaStream_t stream
) {
    if (num_cliques <= 0) return;
    int warps_per_block = 4;
    int blocks = (num_cliques + warps_per_block - 1) / warps_per_block;
    mnp_warp_fp64_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(
        num_cliques, ptr, v_in, elem_w, clique_w, mnp_type, max_iters, tol_gap, y_out, iters_out
    );
}

// Single-pass in-place fused reflected Halpern update:
//   v[i] = c_v * v[i] + c_vn * v_next[i] + c_va * v_anch[i]
// Eliminates 4 temporary allocations per PDHG step on million-scale arrays (e.g., 73M nnz)!
__global__ void halpern_update_f64_kernel(
    int64_t n,
    double* __restrict__ v,
    const double* __restrict__ v_next,
    const double* __restrict__ v_anch,
    double c_v,
    double c_vn,
    double c_va
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        v[i] = c_v * v[i] + c_vn * v_next[i] + c_va * v_anch[i];
    }
}

void launch_halpern_update_f64(
    int64_t n, double* v, const double* v_next, const double* v_anch,
    double c_v, double c_vn, double c_va, cudaStream_t stream
) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    halpern_update_f64_kernel<<<blocks, threads, 0, stream>>>(n, v, v_next, v_anch, c_v, c_vn, c_va);
}

// Single-pass fused Over-Relaxed ADMM prep kernel (G12 parity with fused Halpern PDHG):
//   q[e] = omega * x[node_idx[e]] + (1 - omega) * z[e] - u[e]
//   v[e] = rho * q[e]
__global__ void admm_prep_f64_kernel(
    int64_t nnz,
    const int32_t* __restrict__ node_idx,
    const double* __restrict__ x,
    const double* __restrict__ z,
    const double* __restrict__ u,
    double omega,
    double one_minus_omega,
    double rho,
    double* __restrict__ q_out,
    double* __restrict__ v_out
) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < nnz) {
        double q_i = omega * x[node_idx[e]] + one_minus_omega * z[e] - u[e];
        q_out[e] = q_i;
        v_out[e] = rho * q_i;
    }
}

// Single-pass fused Over-Relaxed ADMM post-prox & (z+u) accumulator kernel:
//   u_new = -inv_rho * y[e]; z_new = q[e] + u_new; zu[e] = z_new + u_new
__global__ void admm_post_zu_f64_kernel(
    int64_t nnz,
    const double* __restrict__ q,
    const double* __restrict__ y,
    double inv_rho,
    double* __restrict__ z,
    double* __restrict__ u,
    double* __restrict__ zu_out
) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < nnz) {
        double u_new = -inv_rho * y[e];
        double z_new = q[e] + u_new;
        u[e] = u_new;
        z[e] = z_new;
        zu_out[e] = z_new + u_new;
    }
}

void launch_admm_prep_f64(
    int64_t nnz, const int32_t* node_idx, const double* x, const double* z, const double* u,
    double omega, double rho, double* q_out, double* v_out, cudaStream_t stream
) {
    if (nnz <= 0) return;
    int threads = 256;
    int blocks = (int)((nnz + threads - 1) / threads);
    admm_prep_f64_kernel<<<blocks, threads, 0, stream>>>(
        nnz, node_idx, x, z, u, omega, 1.0 - omega, rho, q_out, v_out
    );
}

void launch_admm_post_zu_f64(
    int64_t nnz, const double* q, const double* y, double inv_rho,
    double* z, double* u, double* zu_out, cudaStream_t stream
) {
    if (nnz <= 0) return;
    int threads = 256;
    int blocks = (int)((nnz + threads - 1) / threads);
    admm_post_zu_f64_kernel<<<blocks, threads, 0, stream>>>(
        nnz, q, y, inv_rho, z, u, zu_out
    );
}


// ============================================================================
// Pure-FP32 Newton-PAVA + Fused Halpern + Fused ADMM Wrappers (Warm-Start!)
// ============================================================================
void launch_newton_pava_tier1_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* alpha_r, const float* delta_csr, int cut_type,
    float* y_out, float* t_out, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    int blocks = (num_edges + 255) / 256;
    newton_pava_tier1_kernel<float, float><<<blocks, 256, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out
    );
}

void launch_newton_pava_tier2_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* alpha_r, const float* delta_csr, int cut_type,
    float* y_out, float* t_out, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    int blocks = (num_edges + 3) / 4;
    newton_pava_tier2_kernel<float, float><<<blocks, 128, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out
    );
}

void launch_newton_pava_tier3a_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* alpha_r, const float* delta_csr, int cut_type,
    float* y_out, float* t_out, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    newton_pava_tier3_tpl_kernel<float, 64, 2, float><<<num_edges, 64, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out
    );
}

void launch_newton_pava_tier3b_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* alpha_r, const float* delta_csr, int cut_type,
    float* y_out, float* t_out, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    newton_pava_tier3_tpl_kernel<float, 128, 4, float><<<num_edges, 128, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out
    );
}

void launch_newton_pava_tier3_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* alpha_r, const float* delta_csr, int cut_type,
    float* y_out, float* t_out, cudaStream_t stream
) {
    launch_newton_pava_tier3b_f32(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out, stream
    );
}

void launch_newton_pava_tier4_f32(
    int num_edges_t4, int64_t nnz_t4, int64_t base_offset,
    const int64_t* ptr_all, const int64_t* ptr_t4, const int32_t* rel_offsets_t4,
    const int32_t* edge_of_elem, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* alpha_t4, const float* delta_csr, int cut_type,
    float* y_out, float* t_out_t4,
    void* d_temp, size_t temp_bytes,
    float* keys_in, float* keys_out, int32_t* idxs_in, int32_t* idxs_out,
    float* scratch_su, float* scratch_sd, int32_t* scratch_sc, int32_t* scratch_next, float* x_pava,
    cudaStream_t stream
) {
    if (num_edges_t4 <= 0 || nnz_t4 <= 0) return;
    int threads = 256;
    int blocks_e = (int)((nnz_t4 + threads - 1) / threads);
    tier4_prep_kernel<float><<<blocks_e, threads, 0, stream>>>(
        nnz_t4, base_offset, edge_of_elem, ptr_all, node_idx, y_in, x_bar, a_y, a_x, nullptr, keys_in, idxs_in
    );
    cub::DeviceSegmentedRadixSort::SortPairsDescending(
        d_temp, temp_bytes, keys_in, keys_out, idxs_in, idxs_out,
        (int)nnz_t4, num_edges_t4, rel_offsets_t4, rel_offsets_t4 + 1, 0, sizeof(float) * 8, stream
    );
    newton_pava_tier4_cta_kernel<float, float><<<num_edges_t4, 256, 0, stream>>>(
        num_edges_t4, base_offset, ptr_t4, keys_out, alpha_t4, delta_csr, cut_type,
        keys_in, scratch_su, scratch_sd, scratch_sc, idxs_in, scratch_next, x_pava, t_out_t4
    );
    tier4_scatter_kernel<float><<<blocks_e, threads, 0, stream>>>(
        nnz_t4, base_offset, edge_of_elem, ptr_all, node_idx, keys_out, idxs_out, x_pava, nullptr, nullptr, y_out, nullptr, nullptr
    );
}

__global__ void halpern_update_f32_kernel(
    int64_t n, float* __restrict__ v, const float* __restrict__ v_next, const float* __restrict__ v_anch,
    float c_v, float c_vn, float c_va
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = c_v * v[i] + c_vn * v_next[i] + c_va * v_anch[i];
}

void launch_halpern_update_f32(
    int64_t n, float* v, const float* v_next, const float* v_anch,
    float c_v, float c_vn, float c_va, cudaStream_t stream
) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    halpern_update_f32_kernel<<<blocks, threads, 0, stream>>>(n, v, v_next, v_anch, c_v, c_vn, c_va);
}

__global__ void admm_prep_f32_kernel(
    int64_t nnz, const int32_t* __restrict__ node_idx,
    const float* __restrict__ x, const float* __restrict__ z, const float* __restrict__ u,
    float omega, float one_minus_omega, float rho, float* __restrict__ q_out, float* __restrict__ v_out
) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < nnz) {
        float q_i = omega * x[node_idx[e]] + one_minus_omega * z[e] - u[e];
        q_out[e] = q_i;
        v_out[e] = rho * q_i;
    }
}

__global__ void admm_post_zu_f32_kernel(
    int64_t nnz, const float* __restrict__ q, const float* __restrict__ y, float inv_rho,
    float* __restrict__ z, float* __restrict__ u, float* __restrict__ zu_out
) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < nnz) {
        float u_new = -inv_rho * y[e];
        float z_new = q[e] + u_new;
        u[e] = u_new;
        z[e] = z_new;
        zu_out[e] = z_new + u_new;
    }
}

void launch_admm_prep_f32(
    int64_t nnz, const int32_t* node_idx, const float* x, const float* z, const float* u,
    float omega, float rho, float* q_out, float* v_out, cudaStream_t stream
) {
    if (nnz <= 0) return;
    int threads = 256;
    int blocks = (int)((nnz + threads - 1) / threads);
    admm_prep_f32_kernel<<<blocks, threads, 0, stream>>>(nnz, node_idx, x, z, u, omega, 1.0f - omega, rho, q_out, v_out);
}

void launch_admm_post_zu_f32(
    int64_t nnz, const float* q, const float* y, float inv_rho,
    float* z, float* u, float* zu_out, cudaStream_t stream
) {
    if (nnz <= 0) return;
    int threads = 256;
    int blocks = (int)((nnz + threads - 1) / threads);
    admm_post_zu_f32_kernel<<<blocks, threads, 0, stream>>>(nnz, q, y, inv_rho, z, u, zu_out);
}

} // extern "C"
