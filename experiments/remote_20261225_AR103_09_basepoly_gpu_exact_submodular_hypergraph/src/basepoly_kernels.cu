#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <math.h>
#include <float.h>
#include <stdint.h>

// ============================================================================
// BasePoly-GPU Native CUDA Kernels (Exact FP64 & FP32)
// - 4-Tier CSR-Bucketed Segmented Sort + Exact 1D PAVA Base-Polytope Projection
// - Fused Dual Update + Projection + Exact Lovasz Extension / Gap Evaluation
// - Batched Warp-Level Register-Resident Fujishige-Wolfe MNP (k_r <= 16)
// ============================================================================

template <typename T>
__device__ __forceinline__ T cut_delta(int k, int j1, int cut_type, T w, const T* __restrict__ delta_csr, int64_t edge_start) {
    // j1 is 1-indexed in [1, k]
    if (cut_type == 4) {
        return delta_csr[edge_start + (j1 - 1)];
    }
    if (cut_type == 0) {
        // g(j) = w * min(j, k - j)
        int g1 = (j1 < k - j1) ? j1 : (k - j1);
        int j0 = j1 - 1;
        int g0 = (j0 < k - j0) ? j0 : (k - j0);
        return w * (T)(g1 - g0);
    } else if (cut_type == 1) {
        // g(j) = w * sqrt(j * (k - j))
        double d1 = sqrt((double)j1 * (double)(k - j1));
        double d0 = sqrt((double)(j1 - 1) * (double)(k - j1 + 1));
        return (T)((double)w * (d1 - d0));
    } else if (cut_type == 2) {
        // g(j) = w * sqrt(j)
        double d1 = sqrt((double)j1);
        double d0 = sqrt((double)(j1 - 1));
        return (T)((double)w * (d1 - d0));
    } else {
        // cut_type == 3: g(j) = w * log(1 + j)
        double d1 = log(1.0 + (double)j1);
        double d0 = log(1.0 + (double)(j1 - 1));
        return (T)((double)w * (d1 - d0));
    }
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
// Tier 1 Kernel: k_r <= 8 (1 thread per hyperedge, 100% in registers)
// ============================================================================
template <typename T>
__global__ void proj_tier1_kernel(
    int num_edges,
    const int64_t* __restrict__ ptr,
    const int32_t* __restrict__ node_idx,
    const T* __restrict__ y_in,
    const T* __restrict__ x_bar,      // nullable
    const T* __restrict__ a_y,        // nullable (defaults to 1.0)
    const T* __restrict__ a_x,        // nullable (defaults to 0.0)
    const T* __restrict__ weights,    // nullable (defaults to 1.0)
    const T* __restrict__ c_shift,    // nullable (defaults to 0.0)
    const T* __restrict__ delta_csr,  // nullable unless cut_type == 4
    int cut_type,
    T* __restrict__ y_out,
    T* __restrict__ u_out,            // nullable (if set: u_out = x_bar - inv_a * y_out)
    const T* __restrict__ drs_inv_a   // nullable (gamma / w_r for DRS u_out)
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

    // Exact non-increasing PAVA in registers on (vals[j] - delta_{j+1})
    T p_sum[8];
    int p_cnt[8];
    int top = 0;
    for (int j = 0; j < k; ++j) {
        T s = vals[j] - cut_delta<T>(k, j + 1, cut_type, w, delta_csr, start);
        int c = 1;
        while (top > 0 && (p_sum[top - 1] / (T)p_cnt[top - 1]) < (s / (T)c)) {
            top--;
            s += p_sum[top];
            c += p_cnt[top];
        }
        p_sum[top] = s;
        p_cnt[top] = c;
        top++;
    }

    // Unpack & scatter back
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
// Tier 2 Kernel: 9 <= k_r <= 32 (1 warp = 32 lanes per hyperedge)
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
    T c_my = (T)0.0;
    T x_my = (T)0.0;
    if (lane < k) {
        int64_t e = start + lane;
        T v = ay * y_in[e];
        if (x_bar) {
            x_my = x_bar[node_idx[e]];
            v += ax * x_my;
        }
        if (c_shift) c_my = c_shift[e];
        val = v - c_my;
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

    // Shared memory per warp (blockDim.x = 128 => 4 warps/block)
    __shared__ T s_w[4][32];
    __shared__ T s_x[4][32];

    if (lane < k) {
        s_w[warp_in_block][lane] = val - cut_delta<T>(k, lane + 1, cut_type, w, delta_csr, start);
    }
    __syncwarp();

    if (lane == 0) {
        T p_sum[32];
        int p_cnt[32];
        int top = 0;
        for (int j = 0; j < k; ++j) {
            T s = s_w[warp_in_block][j];
            int c = 1;
            while (top > 0 && (p_sum[top - 1] / (T)p_cnt[top - 1]) < (s / (T)c)) {
                top--;
                s += p_sum[top];
                c += p_cnt[top];
            }
            p_sum[top] = s;
            p_cnt[top] = c;
            top++;
        }
        int pos = 0;
        for (int b = 0; b < top; ++b) {
            T mean = p_sum[b] / (T)p_cnt[b];
            for (int t = 0; t < p_cnt[b]; ++t) {
                s_x[warp_in_block][pos++] = mean;
            }
        }
    }
    __syncwarp();

    if (lane < k) {
        int64_t e = start + idx;
        T c_orig = c_shift ? c_shift[e] : (T)0.0;
        T yv = (val - s_x[warp_in_block][lane]) + c_orig;
        y_out[e] = yv;
        if (u_out) {
            T inv_a = drs_inv_a ? drs_inv_a[r] : (T)0.0;
            T xv = x_bar ? x_bar[node_idx[e]] : (T)0.0;
            u_out[e] = xv - inv_a * yv;
        }
    }
}

// ============================================================================
// Tier 3 Kernel: 33 <= k_r <= 1024 (1 CTA = 256 threads per hyperedge, CUB)
// ============================================================================
template <typename T>
__global__ void proj_tier3_kernel(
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
    int r = blockIdx.x;
    if (r >= num_edges) return;

    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > 1024) return;

    T ay = a_y ? a_y[r] : (T)1.0;
    T ax = a_x ? a_x[r] : (T)0.0;
    T w = weights ? weights[r] : (T)1.0;

    using BlockSort = cub::BlockRadixSort<T, 256, 4, int>;
    __shared__ union {
        typename BlockSort::TempStorage sort_storage;
        struct {
            T p_sum[1024];
            int p_cnt[1024];
        } pava;
    } temp;

    __shared__ T s_vals[1024];
    __shared__ int s_idxs[1024];
    __shared__ T s_xout[1024];

    T keys[4];
    int vals[4];
    int base = threadIdx.x * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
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

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int pos = base + i;
        if (pos < k) {
            s_vals[pos] = keys[i];
            s_idxs[pos] = vals[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int top = 0;
        for (int j = 0; j < k; ++j) {
            T s = s_vals[j] - cut_delta<T>(k, j + 1, cut_type, w, delta_csr, start);
            int c = 1;
            while (top > 0 && (temp.pava.p_sum[top - 1] / (T)temp.pava.p_cnt[top - 1]) < (s / (T)c)) {
                top--;
                s += temp.pava.p_sum[top];
                c += temp.pava.p_cnt[top];
            }
            temp.pava.p_sum[top] = s;
            temp.pava.p_cnt[top] = c;
            top++;
        }
        int pos = 0;
        for (int b = 0; b < top; ++b) {
            T mean = temp.pava.p_sum[b] / (T)temp.pava.p_cnt[b];
            for (int t = 0; t < temp.pava.p_cnt[b]; ++t) {
                s_xout[pos++] = mean;
            }
        }
    }
    __syncthreads();

    T inv_a = drs_inv_a ? drs_inv_a[r] : (T)0.0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int pos = base + i;
        if (pos < k) {
            int orig = s_idxs[pos];
            int64_t e = start + orig;
            T c_orig = c_shift ? c_shift[e] : (T)0.0;
            T yv = (s_vals[pos] - s_xout[pos]) + c_orig;
            y_out[e] = yv;
            if (u_out) {
                T xv = x_bar ? x_bar[node_idx[e]] : (T)0.0;
                u_out[e] = xv - inv_a * yv;
            }
        }
    }
}

// ============================================================================
// Tier 4 Kernels: k_r > 1024 (CUB DeviceSegmentedRadixSort + global PAVA)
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
__global__ void tier4_pava_kernel(
    int num_edges_t4,
    int64_t base_offset,
    const int64_t* __restrict__ ptr_t4,
    const T* __restrict__ keys_sorted,
    const T* __restrict__ weights_t4,
    const T* __restrict__ delta_csr,
    int cut_type,
    T* __restrict__ scratch_sum,
    int32_t* __restrict__ scratch_cnt,
    T* __restrict__ x_pava_out
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_edges_t4) return;
    int64_t gstart = ptr_t4[r];
    int64_t lstart = gstart - base_offset;
    int k = (int)(ptr_t4[r + 1] - gstart);
    T w = weights_t4 ? weights_t4[r] : (T)1.0;

    T* p_sum = scratch_sum + lstart;
    int32_t* p_cnt = scratch_cnt + lstart;
    const T* vals = keys_sorted + lstart;
    T* xout = x_pava_out + lstart;

    int top = 0;
    for (int j = 0; j < k; ++j) {
        T s = vals[j] - cut_delta<T>(k, j + 1, cut_type, w, delta_csr, gstart);
        int c = 1;
        while (top > 0 && (p_sum[top - 1] / (T)p_cnt[top - 1]) < (s / (T)c)) {
            top--;
            s += p_sum[top];
            c += p_cnt[top];
        }
        p_sum[top] = s;
        p_cnt[top] = c;
        top++;
    }
    int pos = 0;
    for (int b = 0; b < top; ++b) {
        T mean = p_sum[b] / (T)p_cnt[b];
        for (int t = 0; t < p_cnt[b]; ++t) {
            xout[pos++] = mean;
        }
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
// Exact Lovasz Extension Evaluation Kernels (FP64 Accumulation)
// Computes per-edge lovasz[r] = hat_f_r(x_{S_r})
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
    for (int j = 0; j < k; ++j) {
        acc += (double)cut_delta<T>(k, j + 1, cut_type, w, delta_csr, start) * (double)vals[j];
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
    double contrib = mod_term;
    if (lane < k) {
        contrib += (double)cut_delta<T>(k, lane + 1, cut_type, w, delta_csr, start) * (double)val;
    }
    // Warp sum reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        contrib += __shfl_down_sync(0xffffffff, contrib, offset);
    }
    if (lane == 0) out_edge_val[r] = contrib;
}

template <typename T>
__global__ void lovasz_tier3_kernel(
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
    int r = blockIdx.x;
    if (r >= num_edges) return;
    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > 1024) return;
    T w = weights ? weights[r] : (T)1.0;

    using BlockSort = cub::BlockRadixSort<T, 256, 4>;
    using BlockReduce = cub::BlockReduce<double, 256>;
    __shared__ union {
        typename BlockSort::TempStorage sort_storage;
        typename BlockReduce::TempStorage red_storage;
    } temp;

    T keys[4];
    double local_mod = 0.0;
    int base = threadIdx.x * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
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

    double local_sum = local_mod;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int pos = base + i;
        if (pos < k) {
            local_sum += (double)cut_delta<T>(k, pos + 1, cut_type, w, delta_csr, start) * (double)keys[i];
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
__global__ void lovasz_tier4_reduce_kernel(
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
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_edges_t4) return;
    int64_t gstart = ptr_t4[r];
    int64_t lstart = gstart - base_offset;
    int k = (int)(ptr_t4[r + 1] - gstart);
    T w = weights_t4 ? weights_t4[r] : (T)1.0;

    double acc = 0.0;
    for (int j = 0; j < k; ++j) {
        acc += (double)cut_delta<T>(k, j + 1, cut_type, w, delta_csr, gstart) * (double)keys_sorted[lstart + j];
        if (c_shift) {
            acc += (double)c_shift[gstart + j] * (double)x[node_idx[gstart + j]];
        }
    }
    out_edge_val_t4[r] = acc;
}

// ============================================================================
// Batched Warp-Level Register-Resident Fujishige-Wolfe MNP (k_r <= 16, FP64)
// General non-cardinality weighted submodular functions:
//   f_r(A) = w_r * psi(sum_{i in A} a_{r,i})
//   mnp_type: 0 = sqrt(s), 1 = log(1+s), 2 = sqrt(s*(W-s)), 3 = min(s, W-s)
// Projects v onto B(f_r) to < 1e-13 KKT precision via shifted MNP (f'(A)=f(A)-v(A))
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

// Warp-level (1 warp = 32 lanes per clique, lanes 0..k-1 active, k <= 16)
// Uses 4 warps/block => 128 threads/block
__global__ void mnp_warp_fp64_kernel(
    int num_cliques,
    const int64_t* __restrict__ ptr,
    const double* __restrict__ v_in,
    const double* __restrict__ elem_w,     // a_{r,i} > 0
    const double* __restrict__ clique_w,   // w_r > 0
    int mnp_type,
    int max_iters,
    double tol_gap,
    double* __restrict__ y_out,
    int32_t* __restrict__ iters_out        // nullable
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

    // Total weight W_r via warp sum
    double W_r = a_i;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        W_r += __shfl_xor_sync(0xffffffff, W_r, off);
    }

    // Shared memory per warp: active set Q[17][16] (17 vertices x k coords), Gram G[16][16], etc.
    // 4 warps/block * (17*16 + 16*16 + 64) * 8 bytes = 4 * 592 * 8 = 18.9 KB!
    __shared__ double s_Q[4][17][16];
    __shared__ double s_lam[4][17];
    __shared__ double s_alpha[4][17];
    __shared__ double s_G[4][16][16];
    __shared__ double s_rhs[4][16];
    __shared__ int s_m[4];
    __shared__ int s_done[4];

    // Helper lambda-like macro for Edmonds greedy LMO on current x_i (lanes 0..k-1):
    // Returns extreme point q_i in lane i minimizing <x, q> over B(f')
    // Step 0: initialize with greedy extreme point at x = 0 (arbitrary order 0..k-1)
    double x_i = 0.0;
    double q_i = 0.0;
    {
        // Prefix sum of a_i across lanes 0..k-1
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
        // 1. Edmonds' greedy LMO: sort x_i ascending across lanes 0..15 (pad >=k with +DBL_MAX)
        double skey = (lane < k) ? x_i : DBL_MAX;
        double sw = (lane < k) ? a_i : 0.0;
        double sv = (lane < k) ? v_i : 0.0;
        int sidx = lane;

        // 16-lane bitonic sort ascending on lanes 0..15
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
                    skey = ov;
                    sw = ow;
                    sv = ov_in;
                    sidx = oi;
                }
            }
        }

        // Inclusive scan of sw across lanes 0..15
        double pref = (lane < k) ? sw : 0.0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            double up = __shfl_up_sync(0xffffffff, pref, off);
            if (lane >= off && lane < k) pref += up;
        }
        double prev = __shfl_up_sync(0xffffffff, pref, 1);
        if (lane == 0) prev = 0.0;

        // Scatter q_sorted back to original coordinate sidx via shared buffer s_rhs (temp)
        double q_sorted = 0.0;
        if (lane < k) {
            double p_hi = (lane == k - 1) ? W_r : pref;
            double f_hi = (lane == k - 1 && mnp_type >= 2) ? 0.0 : psi_eval(p_hi, W_r, mnp_type);
            double f_lo = (lane == 0) ? 0.0 : psi_eval(prev, W_r, mnp_type);
            q_sorted = w_r * (f_hi - f_lo) - sv;
            s_rhs[warp_id][sidx] = q_sorted;
        }
        __syncwarp();
        q_i = (lane < k) ? s_rhs[warp_id][lane] : 0.0;

        // Compute ||x||^2 and cancellation-free gap = <x, x - q> via warp reduction
        double x2 = (lane < k) ? (x_i * x_i) : 0.0;
        double gap = (lane < k) ? (x_i * (x_i - q_i)) : 0.0;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            x2 += __shfl_xor_sync(0xffffffff, x2, off);
            gap += __shfl_xor_sync(0xffffffff, gap, off);
        }
        double scale = (x2 > 1.0) ? x2 : 1.0;
        if (gap <= tol_gap * scale) {
            break;
        }

        // Major cycle: add q to active set S (cap at k+1 <= 17)
        int m = s_m[warp_id];
        if (m >= k + 1 || m >= 17) break;
        if (lane < k) {
            s_Q[warp_id][m][lane] = q_i;
        }
        if (lane == 0) {
            s_lam[warp_id][m] = 0.0;
            s_m[warp_id] = m + 1;
        }
        __syncwarp();

        // Minor cycle loop (affine minimizer + drop zero weights)
        for (int minor = 0; minor < 32; ++minor) {
            int cur_m = s_m[warp_id];
            if (cur_m <= 1) {
                if (lane == 0) s_lam[warp_id][0] = 1.0;
                break;
            }
            int d = cur_m - 1; // dimension of D = [q_1 - q_0, ..., q_{m-1} - q_0]
            // Parallel compute Gram matrix G[a][b] = <q_{a+1}-q_0, q_{b+1}-q_0> and rhs[a] = -<q_{a+1}-q_0, q_0>
            // Using lane 0..k-1 for inner product via warp shuffle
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

            // Lane 0 solves SPD system G * beta = rhs via Cholesky (d <= 16), with tiny diagonal fallback on near-singular flat faces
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
                    for (int i = 0; i < d; ++i) {
                        for (int j = 0; j <= i; ++j) {
                            s_G[warp_id][i][j] = G_orig[i][j] + ((i == j) ? jit : 0.0);
                        }
                    }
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
                    // Revert last added vertex and finish
                    s_m[warp_id] = cur_m - 1;
                    s_done[warp_id] = 1;
                } else {
                    // Forward subst L * z = rhs
                    double beta[16];
                    for (int i = 0; i < d; ++i) {
                        double sum = s_rhs[warp_id][i];
                        for (int t = 0; t < i; ++t) sum -= s_G[warp_id][i][t] * beta[t];
                        beta[i] = sum / s_G[warp_id][i][i];
                    }
                    // Back subst L^T * beta = z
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
                    for (int i = 1; i < cur_m; ++i) {
                        if (s_alpha[warp_id][i] < min_a) min_a = s_alpha[warp_id][i];
                    }
                    if (min_a > 1e-15) {
                        for (int i = 0; i < cur_m; ++i) s_lam[warp_id][i] = s_alpha[warp_id][i];
                        s_done[warp_id] = 2; // minor done
                    } else {
                        // Line search back into simplex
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
                        if (new_m == 0) {
                            new_m = 1;
                            s_lam[warp_id][0] = 1.0;
                        } else {
                            for (int i = 0; i < new_m; ++i) s_lam[warp_id][i] /= lam_sum;
                        }
                        s_m[warp_id] = new_m;
                        s_done[warp_id] = 0; // continue minor
                    }
                }
            }
            __syncwarp();
            if (s_done[warp_id] != 0) break;
        }

        // Recompute x_i = sum_j lam_j * Q[j][lane]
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

    // y* = x* + v
    if (lane < k) {
        y_out[start + lane] = x_i + v_i;
    }
    if (lane == 0 && iters_out) {
        iters_out[r] = iter;
    }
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
    const T* __restrict__ elem_w, // nullable (for K^T W u in DRS)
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
        for (int64_t p = start; p < end; ++p) {
            acc += y[elem_idx[p]];
        }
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
        for (int64_t p = start + threadIdx.x; p < end; p += 256) {
            acc += y[elem_idx[p]];
        }
    }
    T total = BlockReduce(temp_storage).Sum(acc);
    if (threadIdx.x == 0) out[node] = total;
}

// ============================================================================
// Single-Sort Exact Semismooth Newton-PAVA Kernels for True QDSFM (p=2)
// Solves prox_{sigma_r * phi_r^*}(v) where phi_r(z) = (w_r / 2) * [hat_f_r(z)]_+^2:
//   min_{t >= 0, y in t B(f_r)} 0.5*||y - v||^2 + (1 / (2*alpha_r)) * t^2
// with alpha_r = w_r / sigma_r > 0.
// Single descending sort of v -> 2-8 exact monotone Newton-PAVA steps -> outputs (y_out, t_out).
// ============================================================================

template <typename T>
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
    T alph = alpha_r[r];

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
    // Single insertion sort descending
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

    T d[8];
    double A0 = 0.0, C0 = 0.0;
    for (int j = 0; j < k; ++j) {
        T dj = cut_delta<T>(k, j + 1, cut_type, (T)1.0, delta_csr, start);
        d[j] = dj;
        A0 += (double)dj * (double)u[j];
        C0 += (double)dj * (double)dj;
    }
    if (A0 <= 0.0 || (double)alph <= 0.0) {
        for (int j = 0; j < k; ++j) y_out[start + j] = (T)0.0;
        if (t_out) t_out[r] = (T)0.0;
        return;
    }

    double t = ((double)alph * A0) / (1.0 + (double)alph * C0);
    double t_lo = 0.0;
    double su[8], sd[8];
    int sc[8];
    int top = 0;

    for (int it = 0; it < 16; ++it) {
        top = 0;
        for (int j = 0; j < k; ++j) {
            double cu = (double)u[j];
            double cd = (double)d[j];
            int cc = 1;
            while (top > 0 && ((su[top - 1] - t * sd[top - 1]) / (double)sc[top - 1]) < ((cu - t * cd) / (double)cc)) {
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
        double A = 0.0, C = 0.0;
        for (int b = 0; b < top; ++b) {
            double inv_c = 1.0 / (double)sc[b];
            A += sd[b] * su[b] * inv_c;
            C += sd[b] * sd[b] * inv_c;
        }
        double t_new = ((double)alph * A) / (1.0 + (double)alph * C);
        if (t_new < t_lo) {
            t = 0.5 * (t_lo + t);
            continue;
        }
        if (fabs(t_new - t) <= 1e-14 * (1.0 + t)) {
            t = t_new;
            break;
        }
        if (t_new > t) t_lo = t;
        t = t_new;
    }

    int pos = 0;
    for (int b = 0; b < top; ++b) {
        double mean = (su[b] - t * sd[b]) / (double)sc[b];
        for (int q = 0; q < sc[b]; ++q) {
            int orig = idxs[pos];
            y_out[start + orig] = (T)((double)u[pos] - mean);
            pos++;
        }
    }
    if (t_out) t_out[r] = (T)t;
}

template <typename T>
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
    double alph = (double)alpha_r[r];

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

    __shared__ double s_u[4][32];
    __shared__ double s_d[4][32];
    __shared__ double s_x[4][32];

    if (lane < k) {
        s_u[warp_id][lane] = (double)val;
        s_d[warp_id][lane] = (double)cut_delta<T>(k, lane + 1, cut_type, (T)1.0, delta_csr, start);
    }
    __syncwarp();

    if (lane == 0) {
        double A0 = 0.0, C0 = 0.0;
        for (int j = 0; j < k; ++j) {
            A0 += s_d[warp_id][j] * s_u[warp_id][j];
            C0 += s_d[warp_id][j] * s_d[warp_id][j];
        }
        if (A0 <= 0.0 || alph <= 0.0) {
            for (int j = 0; j < k; ++j) s_x[warp_id][j] = s_u[warp_id][j];
            if (t_out) t_out[r] = (T)0.0;
        } else {
            double t = (alph * A0) / (1.0 + alph * C0);
            double t_lo = 0.0;
            double su[32], sd[32];
            int sc[32];
            int top = 0;
            for (int it = 0; it < 20; ++it) {
                top = 0;
                for (int j = 0; j < k; ++j) {
                    double cu = s_u[warp_id][j];
                    double cd = s_d[warp_id][j];
                    int cc = 1;
                    while (top > 0 && ((su[top - 1] - t * sd[top - 1]) / (double)sc[top - 1]) < ((cu - t * cd) / (double)cc)) {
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
                double A = 0.0, C = 0.0;
                for (int b = 0; b < top; ++b) {
                    double inv_c = 1.0 / (double)sc[b];
                    A += sd[b] * su[b] * inv_c;
                    C += sd[b] * sd[b] * inv_c;
                }
                double t_new = (alph * A) / (1.0 + alph * C);
                if (t_new < t_lo) { t = 0.5 * (t_lo + t); continue; }
                if (fabs(t_new - t) <= 1e-14 * (1.0 + t)) { t = t_new; break; }
                if (t_new > t) t_lo = t;
                t = t_new;
            }
            int pos = 0;
            for (int b = 0; b < top; ++b) {
                double mean = (su[b] - t * sd[b]) / (double)sc[b];
                for (int q = 0; q < sc[b]; ++q) s_x[warp_id][pos++] = mean;
            }
            if (t_out) t_out[r] = (T)t;
        }
    }
    __syncwarp();

    if (lane < k) {
        y_out[start + idx] = (T)((double)val - s_x[warp_id][lane]);
    }
}

template <typename T>
__global__ void newton_pava_tier3_kernel(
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
    int r = blockIdx.x;
    if (r >= num_edges) return;
    int64_t start = ptr[r];
    int k = (int)(ptr[r + 1] - start);
    if (k <= 0 || k > 1024) return;

    T ay = a_y ? a_y[r] : (T)1.0;
    T ax = a_x ? a_x[r] : (T)0.0;
    double alph = (double)alpha_r[r];

    using BlockSort = cub::BlockRadixSort<T, 256, 4, int>;
    __shared__ union {
        typename BlockSort::TempStorage sort_storage;
        struct {
            double su[1024];
            double sd[1024];
            int sc[1024];
        } pava;
    } temp;

    __shared__ double s_u[1024];
    __shared__ int s_idxs[1024];
    __shared__ double s_x[1024];

    T keys[4];
    int vals[4];
    int base = threadIdx.x * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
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

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int pos = base + i;
        if (pos < k) {
            s_u[pos] = (double)keys[i];
            s_idxs[pos] = vals[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        // Compute delta into s_x temporarily? Compute on-the-fly in loop or store in s_x first
        double A0 = 0.0, C0 = 0.0;
        for (int j = 0; j < k; ++j) {
            double dj = (double)cut_delta<T>(k, j + 1, cut_type, (T)1.0, delta_csr, start);
            s_x[j] = dj;
            A0 += dj * s_u[j];
            C0 += dj * dj;
        }
        if (A0 <= 0.0 || alph <= 0.0) {
            for (int j = 0; j < k; ++j) s_x[j] = s_u[j];
            if (t_out) t_out[r] = (T)0.0;
        } else {
            double t = (alph * A0) / (1.0 + alph * C0);
            double t_lo = 0.0;
            int top = 0;
            for (int it = 0; it < 24; ++it) {
                top = 0;
                for (int j = 0; j < k; ++j) {
                    double cu = s_u[j];
                    double cd = s_x[j]; // delta_j
                    int cc = 1;
                    while (top > 0 && ((temp.pava.su[top - 1] - t * temp.pava.sd[top - 1]) / (double)temp.pava.sc[top - 1]) < ((cu - t * cd) / (double)cc)) {
                        top--;
                        cu += temp.pava.su[top];
                        cd += temp.pava.sd[top];
                        cc += temp.pava.sc[top];
                    }
                    temp.pava.su[top] = cu;
                    temp.pava.sd[top] = cd;
                    temp.pava.sc[top] = cc;
                    top++;
                }
                double A = 0.0, C = 0.0;
                for (int b = 0; b < top; ++b) {
                    double inv_c = 1.0 / (double)temp.pava.sc[b];
                    A += temp.pava.sd[b] * temp.pava.su[b] * inv_c;
                    C += temp.pava.sd[b] * temp.pava.sd[b] * inv_c;
                }
                double t_new = (alph * A) / (1.0 + alph * C);
                if (t_new < t_lo) { t = 0.5 * (t_lo + t); continue; }
                if (fabs(t_new - t) <= 1e-14 * (1.0 + t)) { t = t_new; break; }
                if (t_new > t) t_lo = t;
                t = t_new;
            }
            int pos = 0;
            for (int b = 0; b < top; ++b) {
                double mean = (temp.pava.su[b] - t * temp.pava.sd[b]) / (double)temp.pava.sc[b];
                for (int q = 0; q < temp.pava.sc[b]; ++q) s_x[pos++] = mean;
            }
            if (t_out) t_out[r] = (T)t;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int pos = base + i;
        if (pos < k) {
            y_out[start + s_idxs[pos]] = (T)(s_u[pos] - s_x[pos]);
        }
    }
}

template <typename T>
__global__ void newton_pava_tier4_kernel(
    int num_edges_t4,
    int64_t base_offset,
    const int64_t* __restrict__ ptr_t4,
    const T* __restrict__ keys_sorted,
    const T* __restrict__ alpha_t4,
    const T* __restrict__ delta_csr,
    int cut_type,
    double* __restrict__ scratch_su,
    double* __restrict__ scratch_sd,
    int32_t* __restrict__ scratch_sc,
    T* __restrict__ x_pava_out,
    T* __restrict__ t_out_t4
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_edges_t4) return;
    int64_t gstart = ptr_t4[r];
    int64_t lstart = gstart - base_offset;
    int k = (int)(ptr_t4[r + 1] - gstart);
    double alph = (double)alpha_t4[r];

    const T* vals = keys_sorted + lstart;
    double* su = scratch_su + lstart;
    double* sd = scratch_sd + lstart;
    int32_t* sc = scratch_sc + lstart;
    T* xout = x_pava_out + lstart;

    double A0 = 0.0, C0 = 0.0;
    for (int j = 0; j < k; ++j) {
        double dj = (double)cut_delta<T>(k, j + 1, cut_type, (T)1.0, delta_csr, gstart);
        A0 += dj * (double)vals[j];
        C0 += dj * dj;
    }
    if (A0 <= 0.0 || alph <= 0.0) {
        for (int j = 0; j < k; ++j) xout[j] = vals[j];
        if (t_out_t4) t_out_t4[r] = (T)0.0;
        return;
    }

    double t = (alph * A0) / (1.0 + alph * C0);
    double t_lo = 0.0;
    int top = 0;
    for (int it = 0; it < 28; ++it) {
        top = 0;
        for (int j = 0; j < k; ++j) {
            double cu = (double)vals[j];
            double cd = (double)cut_delta<T>(k, j + 1, cut_type, (T)1.0, delta_csr, gstart);
            int cc = 1;
            while (top > 0 && ((su[top - 1] - t * sd[top - 1]) / (double)sc[top - 1]) < ((cu - t * cd) / (double)cc)) {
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
        double A = 0.0, C = 0.0;
        for (int b = 0; b < top; ++b) {
            double inv_c = 1.0 / (double)sc[b];
            A += sd[b] * su[b] * inv_c;
            C += sd[b] * sd[b] * inv_c;
        }
        double t_new = (alph * A) / (1.0 + alph * C);
        if (t_new < t_lo) { t = 0.5 * (t_lo + t); continue; }
        if (fabs(t_new - t) <= 1e-14 * (1.0 + t)) { t = t_new; break; }
        if (t_new > t) t_lo = t;
        t = t_new;
    }
    int pos = 0;
    for (int b = 0; b < top; ++b) {
        double mean = (su[b] - t * sd[b]) / (double)sc[b];
        for (int q = 0; q < sc[b]; ++q) xout[pos++] = (T)mean;
    }
    if (t_out_t4) t_out_t4[r] = (T)t;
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

void launch_newton_pava_tier3_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* alpha_r, const double* delta_csr, int cut_type,
    double* y_out, double* t_out, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    newton_pava_tier3_kernel<double><<<num_edges, 256, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, alpha_r, delta_csr, cut_type, y_out, t_out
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
    double* scratch_su, double* scratch_sd, int32_t* scratch_sc, double* x_pava,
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
    int blocks_r = (num_edges_t4 + threads - 1) / threads;
    newton_pava_tier4_kernel<double><<<blocks_r, threads, 0, stream>>>(
        num_edges_t4, base_offset, ptr_t4, keys_out, alpha_t4, delta_csr, cut_type,
        scratch_su, scratch_sd, scratch_sc, x_pava, t_out_t4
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
    int threads = 256;
    int blocks = (num_edges + threads - 1) / threads;
    proj_tier1_kernel<double><<<blocks, threads, 0, stream>>>(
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
    int threads = 256;
    int blocks = (num_edges + threads - 1) / threads;
    proj_tier1_kernel<float><<<blocks, threads, 0, stream>>>(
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
    int warps_per_block = 4;
    int threads = warps_per_block * 32;
    int blocks = (num_edges + warps_per_block - 1) / warps_per_block;
    proj_tier2_kernel<double><<<blocks, threads, 0, stream>>>(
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
    int warps_per_block = 4;
    int threads = warps_per_block * 32;
    int blocks = (num_edges + warps_per_block - 1) / warps_per_block;
    proj_tier2_kernel<float><<<blocks, threads, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier3_f64(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const double* y_in, const double* x_bar, const double* a_y, const double* a_x,
    const double* weights, const double* c_shift, const double* delta_csr, int cut_type,
    double* y_out, double* u_out, const double* drs_inv_a, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    proj_tier3_kernel<double><<<num_edges, 256, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
    );
}

void launch_proj_tier3_f32(
    int num_edges, const int64_t* ptr, const int32_t* node_idx,
    const float* y_in, const float* x_bar, const float* a_y, const float* a_x,
    const float* weights, const float* c_shift, const float* delta_csr, int cut_type,
    float* y_out, float* u_out, const float* drs_inv_a, cudaStream_t stream
) {
    if (num_edges <= 0) return;
    proj_tier3_kernel<float><<<num_edges, 256, 0, stream>>>(
        num_edges, ptr, node_idx, y_in, x_bar, a_y, a_x, weights, c_shift, delta_csr, cut_type, y_out, u_out, drs_inv_a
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
    double* scratch_sum, int32_t* scratch_cnt, double* x_pava,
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
    int blocks_r = (num_edges_t4 + threads - 1) / threads;
    tier4_pava_kernel<double><<<blocks_r, threads, 0, stream>>>(
        num_edges_t4, base_offset, ptr_t4, keys_out, weights_t4, delta_csr, cut_type, scratch_sum, scratch_cnt, x_pava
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
    float* scratch_sum, int32_t* scratch_cnt, float* x_pava,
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
    int blocks_r = (num_edges_t4 + threads - 1) / threads;
    tier4_pava_kernel<float><<<blocks_r, threads, 0, stream>>>(
        num_edges_t4, base_offset, ptr_t4, keys_out, weights_t4, delta_csr, cut_type, scratch_sum, scratch_cnt, x_pava
    );
    tier4_scatter_kernel<float><<<blocks_e, threads, 0, stream>>>(
        nnz_t4, base_offset, edge_of_elem, ptr_all, node_idx, keys_out, idxs_out, x_pava, x_bar, c_shift, y_out, u_out, drs_inv_a
    );
}

void launch_lovasz_tiers_f64(
    int n_t1, int n_t2, int n_t3, int n_t4, int64_t nnz_t4, int64_t base_offset_t4,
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
    int off3 = off2 + n_t2;
    if (n_t3 > 0) {
        lovasz_tier3_kernel<double><<<n_t3, 256, 0, stream>>>(
            n_t3, ptr + off3, node_idx, x, weights ? weights + off3 : nullptr, c_shift, delta_csr, cut_type, out_edge_val + off3
        );
    }
    int off4 = off3 + n_t3;
    if (n_t4 > 0 && nnz_t4 > 0) {
        int blocks_e = (int)((nnz_t4 + 255) / 256);
        lovasz_tier4_gather_kernel<double><<<blocks_e, 256, 0, stream>>>(
            nnz_t4, base_offset_t4, node_idx, x, keys_in
        );
        cub::DeviceSegmentedRadixSort::SortKeysDescending(
            d_temp, temp_bytes, keys_in, keys_out,
            (int)nnz_t4, n_t4, rel_offsets_t4, rel_offsets_t4 + 1, 0, sizeof(double) * 8, stream
        );
        int blocks_r = (n_t4 + 255) / 256;
        lovasz_tier4_reduce_kernel<double><<<blocks_r, 256, 0, stream>>>(
            n_t4, base_offset_t4, ptr + off4, node_idx, x, keys_out,
            weights ? weights + off4 : nullptr, c_shift, delta_csr, cut_type, out_edge_val + off4
        );
    }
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

} // extern "C"
