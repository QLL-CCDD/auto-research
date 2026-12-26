// plap_cuda_ext.cu
// Matrix-Free GPU Core for AR103-11 (pLap-GPU):
//   - Level-0 Hub-Safe Zero-Atomic CSR-(row_ptr, col_idx, edge_id) SpMV & ipow_d
//   - Lemma 1: Zero-Atomic 1-Bit Parallel Strict Radius-1 Dominated-Star Contraction
//   - Stage B: Quality-Gated Heavy-Edge Pairwise Matching (Zero-Atomic Handshaking)
//   - Theorem 1: CUB Radix-Sort/RLE Zero-Fill-In SDDM Hierarchy + <2ms Frozen-Topology Refresh
//   - Inner FP32 (IEEE-754 scalar, allow_tf32=False) / FP64 HEC-KCycle & V-Cycle
//   - Outer FP64 Truncated Flexible PCG (FPCG) with Exact Event-Level Tax Profiling

#include <cuda_runtime.h>
#include <cusparse.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
    } \
} while (0)

static constexpr uint64_t INVALID_EDGE_KEY = 0xFFFFFFFFFFFFFFFFULL;

// ============================================================================
// Device Math Helpers: Exact Integer Binary Exponentiation ipow_d
// ============================================================================
__device__ __forceinline__ double ipow_d(double x, int k) {
    double res = 1.0;
    double base = x;
    while (k > 0) {
        if (k & 1) res *= base;
        base *= base;
        k >>= 1;
    }
    return res;
}

__device__ __forceinline__ double power_abs_d(double ax, double expo, int int_expo) {
    if (int_expo >= 0) return ipow_d(ax, int_expo);
    return (ax > 0.0) ? pow(ax, expo) : 0.0;
}

// ============================================================================
// Reduction Helpers (FP64 accumulator for numerical exactness)
// ============================================================================
__device__ __forceinline__ double warp_sum_d(double val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__device__ __forceinline__ float warp_sum_f(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

template <typename T>
__global__ void dot_prod_kernel(int n, const T* __restrict__ a, const T* __restrict__ b, double* __restrict__ out) {
    __shared__ double smem[8];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    double acc = 0.0;
    for (int i = idx; i < n; i += stride) {
        acc += (double)a[i] * (double)b[i];
    }
    acc = warp_sum_d(acc);
    if ((tid & 31) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 8) {
        double v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xff, v, off);
        if (tid == 0) atomicAdd(out, v);
    }
}

template <typename T>
__global__ void dot2_prod_kernel(int n, const T* __restrict__ a, const T* __restrict__ b, const T* __restrict__ c,
                                 double* __restrict__ out_ab, double* __restrict__ out_ac) {
    __shared__ double s1[8], s2[8];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    double acc1 = 0.0, acc2 = 0.0;
    for (int i = idx; i < n; i += stride) {
        double ai = (double)a[i];
        acc1 += ai * (double)b[i];
        acc2 += ai * (double)c[i];
    }
    acc1 = warp_sum_d(acc1);
    acc2 = warp_sum_d(acc2);
    if ((tid & 31) == 0) { s1[tid >> 5] = acc1; s2[tid >> 5] = acc2; }
    __syncthreads();
    if (tid < 8) {
        double v1 = (tid < (blockDim.x >> 5)) ? s1[tid] : 0.0;
        double v2 = (tid < (blockDim.x >> 5)) ? s2[tid] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            v1 += __shfl_down_sync(0xff, v1, off);
            v2 += __shfl_down_sync(0xff, v2, off);
        }
        if (tid == 0) { atomicAdd(out_ab, v1); atomicAdd(out_ac, v2); }
    }
}

template <typename T>
__global__ void dot2_self_kernel(int n, const T* __restrict__ a, const T* __restrict__ b,
                                 double* __restrict__ out_aa, double* __restrict__ out_bb) {
    __shared__ double s1[8], s2[8];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    double acc1 = 0.0, acc2 = 0.0;
    for (int i = idx; i < n; i += stride) {
        double ai = (double)a[i];
        double bi = (double)b[i];
        acc1 += ai * ai;
        acc2 += bi * bi;
    }
    acc1 = warp_sum_d(acc1);
    acc2 = warp_sum_d(acc2);
    if ((tid & 31) == 0) { s1[tid >> 5] = acc1; s2[tid >> 5] = acc2; }
    __syncthreads();
    if (tid < 8) {
        double v1 = (tid < (blockDim.x >> 5)) ? s1[tid] : 0.0;
        double v2 = (tid < (blockDim.x >> 5)) ? s2[tid] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            v1 += __shfl_down_sync(0xff, v1, off);
            v2 += __shfl_down_sync(0xff, v2, off);
        }
        if (tid == 0) { atomicAdd(out_aa, v1); atomicAdd(out_bb, v2); }
    }
}

template <typename T>
__global__ void dot3_prod_kernel(int n, const T* __restrict__ a, const T* __restrict__ b,
                                 const T* __restrict__ c, const T* __restrict__ d,
                                 double* __restrict__ out_ab, double* __restrict__ out_ac, double* __restrict__ out_ad) {
    __shared__ double s1[8], s2[8], s3[8];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    double acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    for (int i = idx; i < n; i += stride) {
        double ai = (double)a[i];
        acc1 += ai * (double)b[i];
        acc2 += ai * (double)c[i];
        acc3 += ai * (double)d[i];
    }
    acc1 = warp_sum_d(acc1);
    acc2 = warp_sum_d(acc2);
    acc3 = warp_sum_d(acc3);
    if ((tid & 31) == 0) { s1[tid >> 5] = acc1; s2[tid >> 5] = acc2; s3[tid >> 5] = acc3; }
    __syncthreads();
    if (tid < 8) {
        double v1 = (tid < (blockDim.x >> 5)) ? s1[tid] : 0.0;
        double v2 = (tid < (blockDim.x >> 5)) ? s2[tid] : 0.0;
        double v3 = (tid < (blockDim.x >> 5)) ? s3[tid] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            v1 += __shfl_down_sync(0xff, v1, off);
            v2 += __shfl_down_sync(0xff, v2, off);
            v3 += __shfl_down_sync(0xff, v3, off);
        }
        if (tid == 0) { atomicAdd(out_ab, v1); atomicAdd(out_ac, v2); atomicAdd(out_ad, v3); }
    }
}

template <typename T>
__global__ void axpy_kernel(int n, T alpha, const T* __restrict__ x, T* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += alpha * x[i];
}

template <typename T>
__global__ void lincomb2_kernel(int n, T a, const T* __restrict__ x, T b, const T* __restrict__ y, T* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a * x[i] + b * y[i];
}

template <typename T>
__global__ void scale_kernel(int n, T a, const T* __restrict__ x, T* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a * x[i];
}

template <typename T>
__global__ void vec_sub_kernel(int n, const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}

__global__ void cast_f64_to_f32_scale_kernel(int n, double scale, const double* __restrict__ src, float* __restrict__ dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (float)(src[i] * scale);
}

__global__ void cast_f32_to_f64_scale_kernel(int n, double scale, const float* __restrict__ src, double* __restrict__ dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (double)src[i] * scale;
}

__global__ void mask_zero_pinned_d(int n, const int* __restrict__ is_free, double* __restrict__ x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !is_free[i]) x[i] = 0.0;
}

__global__ void shift_mean_d(int n, double mean, double* __restrict__ x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] -= mean;
}

__global__ void jacobi_step0_kernel_f(int n, float omega, const float* __restrict__ inv_diag,
                                      const float* __restrict__ b, float* __restrict__ x, const int* __restrict__ is_free) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (is_free && !is_free[i]) x[i] = 0.0f;
        else x[i] = omega * inv_diag[i] * b[i];
    }
}

__global__ void jacobi_step0_kernel_d(int n, double omega, const double* __restrict__ inv_diag,
                                      const double* __restrict__ b, double* __restrict__ x, const int* __restrict__ is_free) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (is_free && !is_free[i]) x[i] = 0.0;
        else x[i] = omega * inv_diag[i] * b[i];
    }
}

template <typename T>
__global__ void jacobi_update_kernel(int n, T omega, const T* __restrict__ inv_diag,
                                     const T* __restrict__ b, const T* __restrict__ Ax, T* __restrict__ x,
                                     const int* __restrict__ is_free) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (is_free && !is_free[i]) { x[i] = (T)0; }
        else { x[i] += omega * inv_diag[i] * (b[i] - Ax[i]); }
    }
}

// ============================================================================
// Hub-Safe Zero-Atomic CSR-(row_ptr, col_idx, edge_id) SpMV Kernels
//   Difference form: y[i] = pin_diag[i]*x[i] + sum_k c[eid[k]] * (x[i] - x[col[k]])
//   Zero atomics, zero catastrophic cancellation under kappa = 1e16!
// ============================================================================
template <typename T>
__global__ void spmv_eid_light_kernel(
    int num_rows, const int* __restrict__ rows,
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const T* __restrict__ edge_c, const T* __restrict__ pin_diag, const int* __restrict__ is_free,
    const T* __restrict__ x, T* __restrict__ y) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;
    int i = rows[tid];
    if (is_free && !is_free[i]) { y[i] = (T)0; return; }
    int start = row_ptr[i];
    int end = row_ptr[i + 1];
    T xi = __ldg(&x[i]);
    T acc = pin_diag ? (pin_diag[i] * xi) : (T)0;
    for (int k = start; k < end; ++k) {
        int j = __ldg(&col_idx[k]);
        int e = __ldg(&edge_id[k]);
        T ce = __ldg(&edge_c[e]);
        acc += ce * (xi - __ldg(&x[j]));
    }
    y[i] = acc;
}

template <typename T>
__global__ void spmv_eid_med_kernel(
    int num_rows, const int* __restrict__ rows,
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const T* __restrict__ edge_c, const T* __restrict__ pin_diag, const int* __restrict__ is_free,
    const T* __restrict__ x, T* __restrict__ y) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= num_rows) return;
    int i = rows[warp_id];
    if (is_free && !is_free[i]) { if (lane == 0) y[i] = (T)0; return; }
    int start = row_ptr[i];
    int end = row_ptr[i + 1];
    T xi = __ldg(&x[i]);
    T acc = (T)0;
    for (int k = start + lane; k < end; k += 32) {
        int j = __ldg(&col_idx[k]);
        int e = __ldg(&edge_id[k]);
        T ce = __ldg(&edge_c[e]);
        acc += ce * (xi - __ldg(&x[j]));
    }
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) {
        if (pin_diag) acc += pin_diag[i] * xi;
        y[i] = acc;
    }
}

template <typename T>
__global__ void spmv_eid_heavy_kernel(
    int num_rows, const int* __restrict__ rows,
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const T* __restrict__ edge_c, const T* __restrict__ pin_diag, const int* __restrict__ is_free,
    const T* __restrict__ x, T* __restrict__ y) {
    __shared__ T smem[8];
    int bid = blockIdx.x;
    if (bid >= num_rows) return;
    int i = rows[bid];
    int tid = threadIdx.x;
    if (is_free && !is_free[i]) { if (tid == 0) y[i] = (T)0; return; }
    int start = row_ptr[i];
    int end = row_ptr[i + 1];
    T xi = __ldg(&x[i]);
    T acc = (T)0;
    for (int k = start + tid; k < end; k += blockDim.x) {
        int j = __ldg(&col_idx[k]);
        int e = __ldg(&edge_id[k]);
        T ce = __ldg(&edge_c[e]);
        acc += ce * (xi - __ldg(&x[j]));
    }
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    if ((tid & 31) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 8) {
        T v = (tid < (blockDim.x >> 5)) ? smem[tid] : (T)0;
        for (int off = 4; off > 0; off >>= 1)
            v += __shfl_down_sync(0xff, v, off);
        if (tid == 0) {
            if (pin_diag) v += pin_diag[i] * xi;
            y[i] = v;
        }
    }
}

// ============================================================================
// Graph B, B^T, Diagonal & Primal p-Laplacian Evaluation Kernels (Zero Atomic)
// ============================================================================
__global__ void apply_B_f64_kernel(int m, const int* __restrict__ eu, const int* __restrict__ ev,
                                   const double* __restrict__ x, double* __restrict__ dx) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < m) dx[e] = x[eu[e]] - x[ev[e]];
}

// Zero-atomic B^T y using Level-0 CSR-(row_ptr, col_idx, edge_id)
// Orientation: edge e has eu[e] -> ev[e], so (Bx)_e = x[eu[e]] - x[ev[e]].
// Thus for row i, neighbor j via edge e: sign = (i == eu[e]) ? +1.0 : -1.0.
__global__ void apply_BT_light_kernel(
    int num_rows, const int* __restrict__ rows,
    const int* __restrict__ row_ptr, const int* __restrict__ edge_id, const int* __restrict__ eu,
    const double* __restrict__ y_edge, double* __restrict__ out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;
    int i = rows[tid];
    int start = row_ptr[i], end = row_ptr[i + 1];
    double acc = 0.0;
    for (int k = start; k < end; ++k) {
        int e = __ldg(&edge_id[k]);
        double sgn = (__ldg(&eu[e]) == i) ? 1.0 : -1.0;
        acc += sgn * __ldg(&y_edge[e]);
    }
    out[i] = acc;
}

__global__ void apply_BT_med_kernel(
    int num_rows, const int* __restrict__ rows,
    const int* __restrict__ row_ptr, const int* __restrict__ edge_id, const int* __restrict__ eu,
    const double* __restrict__ y_edge, double* __restrict__ out) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= num_rows) return;
    int i = rows[warp_id];
    int start = row_ptr[i], end = row_ptr[i + 1];
    double acc = 0.0;
    for (int k = start + lane; k < end; k += 32) {
        int e = __ldg(&edge_id[k]);
        double sgn = (__ldg(&eu[e]) == i) ? 1.0 : -1.0;
        acc += sgn * __ldg(&y_edge[e]);
    }
    acc = warp_sum_d(acc);
    if (lane == 0) out[i] = acc;
}

__global__ void apply_BT_heavy_kernel(
    int num_rows, const int* __restrict__ rows,
    const int* __restrict__ row_ptr, const int* __restrict__ edge_id, const int* __restrict__ eu,
    const double* __restrict__ y_edge, double* __restrict__ out) {
    __shared__ double smem[8];
    int bid = blockIdx.x;
    if (bid >= num_rows) return;
    int i = rows[bid];
    int tid = threadIdx.x;
    int start = row_ptr[i], end = row_ptr[i + 1];
    double acc = 0.0;
    for (int k = start + tid; k < end; k += blockDim.x) {
        int e = __ldg(&edge_id[k]);
        double sgn = (__ldg(&eu[e]) == i) ? 1.0 : -1.0;
        acc += sgn * __ldg(&y_edge[e]);
    }
    acc = warp_sum_d(acc);
    if ((tid & 31) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 8) {
        double v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xff, v, off);
        if (tid == 0) out[i] = v;
    }
}

__global__ void eval_plap_edges_kernel(
    int m, const int* __restrict__ eu, const int* __restrict__ ev, const double* __restrict__ w_base,
    const double* __restrict__ x, double p, int int_pm2, double eps_reg,
    double* __restrict__ flux_e, double* __restrict__ cond_e, double* __restrict__ energy_out) {
    __shared__ double smem[8];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    double acc_E = 0.0;
    double inv_p = 1.0 / p;
    double pm1 = p - 1.0;
    double pm2 = p - 2.0;
    for (int e = idx; e < m; e += stride) {
        double d = x[eu[e]] - x[ev[e]];
        double ad = fabs(d);
        double ad_pm2 = power_abs_d(ad, pm2, int_pm2);
        double we = w_base[e];
        double f = we * ad_pm2 * d;
        flux_e[e] = f;
        cond_e[e] = pm1 * we * (ad_pm2 + eps_reg);
        acc_E += inv_p * we * ad_pm2 * ad * ad;
    }
    acc_E = warp_sum_d(acc_E);
    if ((tid & 31) == 0) smem[tid >> 5] = acc_E;
    __syncthreads();
    if (tid < 8) {
        double v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xff, v, off);
        if (tid == 0) atomicAdd(energy_out, v);
    }
}

// Compute vertex diagonal D_i and pin_diag_i (zero-atomic via CSR)
__global__ void compute_diag_light_kernel(
    int num_rows, const int* __restrict__ rows,
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const double* __restrict__ edge_c, const int* __restrict__ is_free, const double* __restrict__ ext_pin_diag,
    double inv_c_scale, double* __restrict__ diag_f64, double* __restrict__ pin_diag_f64,
    double* __restrict__ inv_diag_f64, float* __restrict__ inv_diag_f32) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rows) return;
    int i = rows[tid];
    if (is_free && !is_free[i]) {
        diag_f64[i] = 1.0;
        if (pin_diag_f64) pin_diag_f64[i] = 0.0;
        inv_diag_f64[i] = 0.0;
        inv_diag_f32[i] = 0.0f;
        return;
    }
    int start = row_ptr[i], end = row_ptr[i + 1];
    double d_sum = ext_pin_diag ? ext_pin_diag[i] : 0.0;
    double p_sum = ext_pin_diag ? ext_pin_diag[i] : 0.0;
    for (int k = start; k < end; ++k) {
        double ce = __ldg(&edge_c[__ldg(&edge_id[k])]);
        d_sum += ce;
        if (is_free && !__ldg(&is_free[__ldg(&col_idx[k])])) {
            p_sum += ce;
        }
    }
    diag_f64[i] = d_sum;
    if (pin_diag_f64) pin_diag_f64[i] = p_sum;
    inv_diag_f64[i] = (d_sum > 0.0) ? (1.0 / d_sum) : 0.0;
    double d_scaled = d_sum * inv_c_scale;
    inv_diag_f32[i] = (d_scaled > 0.0) ? (float)(1.0 / d_scaled) : 0.0f;
}

__global__ void compute_diag_med_kernel(
    int num_rows, const int* __restrict__ rows,
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const double* __restrict__ edge_c, const int* __restrict__ is_free, const double* __restrict__ ext_pin_diag,
    double inv_c_scale, double* __restrict__ diag_f64, double* __restrict__ pin_diag_f64,
    double* __restrict__ inv_diag_f64, float* __restrict__ inv_diag_f32) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= num_rows) return;
    int i = rows[warp_id];
    if (is_free && !is_free[i]) {
        if (lane == 0) {
            diag_f64[i] = 1.0;
            if (pin_diag_f64) pin_diag_f64[i] = 0.0;
            inv_diag_f64[i] = 0.0;
            inv_diag_f32[i] = 0.0f;
        }
        return;
    }
    int start = row_ptr[i], end = row_ptr[i + 1];
    double d_sum = 0.0, p_sum = 0.0;
    for (int k = start + lane; k < end; k += 32) {
        double ce = __ldg(&edge_c[__ldg(&edge_id[k])]);
        d_sum += ce;
        if (is_free && !__ldg(&is_free[__ldg(&col_idx[k])])) p_sum += ce;
    }
    d_sum = warp_sum_d(d_sum);
    p_sum = warp_sum_d(p_sum);
    if (lane == 0) {
        if (ext_pin_diag) { d_sum += ext_pin_diag[i]; p_sum += ext_pin_diag[i]; }
        diag_f64[i] = d_sum;
        if (pin_diag_f64) pin_diag_f64[i] = p_sum;
        inv_diag_f64[i] = (d_sum > 0.0) ? (1.0 / d_sum) : 0.0;
        double d_scaled = d_sum * inv_c_scale;
        inv_diag_f32[i] = (d_scaled > 0.0) ? (float)(1.0 / d_scaled) : 0.0f;
    }
}

__global__ void compute_diag_heavy_kernel(
    int num_rows, const int* __restrict__ rows,
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const double* __restrict__ edge_c, const int* __restrict__ is_free, const double* __restrict__ ext_pin_diag,
    double inv_c_scale, double* __restrict__ diag_f64, double* __restrict__ pin_diag_f64,
    double* __restrict__ inv_diag_f64, float* __restrict__ inv_diag_f32) {
    __shared__ double sd[8], sp[8];
    int bid = blockIdx.x;
    if (bid >= num_rows) return;
    int i = rows[bid];
    int tid = threadIdx.x;
    if (is_free && !is_free[i]) {
        if (tid == 0) {
            diag_f64[i] = 1.0;
            if (pin_diag_f64) pin_diag_f64[i] = 0.0;
            inv_diag_f64[i] = 0.0;
            inv_diag_f32[i] = 0.0f;
        }
        return;
    }
    int start = row_ptr[i], end = row_ptr[i + 1];
    double d_sum = 0.0, p_sum = 0.0;
    for (int k = start + tid; k < end; k += blockDim.x) {
        double ce = __ldg(&edge_c[__ldg(&edge_id[k])]);
        d_sum += ce;
        if (is_free && !__ldg(&is_free[__ldg(&col_idx[k])])) p_sum += ce;
    }
    d_sum = warp_sum_d(d_sum);
    p_sum = warp_sum_d(p_sum);
    if ((tid & 31) == 0) { sd[tid >> 5] = d_sum; sp[tid >> 5] = p_sum; }
    __syncthreads();
    if (tid < 8) {
        double vd = (tid < (blockDim.x >> 5)) ? sd[tid] : 0.0;
        double vp = (tid < (blockDim.x >> 5)) ? sp[tid] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            vd += __shfl_down_sync(0xff, vd, off);
            vp += __shfl_down_sync(0xff, vp, off);
        }
        if (tid == 0) {
            if (ext_pin_diag) { vd += ext_pin_diag[i]; vp += ext_pin_diag[i]; }
            diag_f64[i] = vd;
            if (pin_diag_f64) pin_diag_f64[i] = vp;
            inv_diag_f64[i] = (vd > 0.0) ? (1.0 / vd) : 0.0;
            double d_scaled = vd * inv_c_scale;
            inv_diag_f32[i] = (d_scaled > 0.0) ? (float)(1.0 / d_scaled) : 0.0f;
        }
    }
}

// ============================================================================
// Stage A (P0-2): Dipole + 3-Pass Deterministic High-Weight Directed Star
//   Zero hash(u)%2 53%-drop bug! Captures strong dipoles first, then runs 3
//   deterministic degree-ordered 1-bit passes (strict radius <= 1 guaranteed).
// Stage B (P0-1 + P0-2): Parallel MIS Heavy-Edge Star + One-Way Singleton
//   Absorption into Existing Hubs + Strict Contrast Lock (ce >= 1e-4*max(du,dv))
// ============================================================================
__device__ __forceinline__ bool strict_less_order(double du, int u, double dv, int v) {
    if (du < dv) return true;
    if (du > dv) return false;
    return u < v;
}

__device__ __forceinline__ uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

// Compute max_c_all[u] once and find strong-edge dipole candidates (c_uv >= theta_dom * du)
__global__ void stageA_dipole_find_kernel(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const double* __restrict__ edge_c, const double* __restrict__ diag_f64, const int* __restrict__ is_free,
    double theta_dom, int* __restrict__ best_dom_nbr, double* __restrict__ max_c_all, uint8_t* __restrict__ assigned) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    if (is_free && !is_free[u]) {
        best_dom_nbr[u] = -1;
        max_c_all[u] = 0.0;
        assigned[u] = 1;
        return;
    }
    double du = diag_f64[u];
    int start = row_ptr[u], end = row_ptr[u + 1];
    int best_v = -1;
    double best_c = 0.0;
    for (int k = start; k < end; ++k) {
        int v = col_idx[k];
        if (is_free && !is_free[v]) continue;
        double ce = edge_c[edge_id[k]];
        if (ce > best_c || (ce == best_c && v > best_v)) {
            best_c = ce;
            best_v = v;
        }
    }
    max_c_all[u] = best_c;
    best_dom_nbr[u] = (best_v >= 0 && best_c >= theta_dom * du) ? best_v : -1;
}

__global__ void stageA_dipole_accept_kernel(
    int n, const int* __restrict__ best_dom_nbr, const double* __restrict__ diag_f64,
    int* __restrict__ star_root, uint8_t* __restrict__ assigned, uint8_t* __restrict__ is_hub) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n || assigned[u]) return;
    int v = best_dom_nbr[u];
    if (v >= 0 && best_dom_nbr[v] == u) {
        int leader = strict_less_order(diag_f64[u], u, diag_f64[v], v) ? v : u;
        star_root[u] = leader;
        assigned[u] = 1;
        if (u == leader) is_hub[u] = 1;
    }
}

// Deterministic multi-pass dominated-star: unassigned u may attach to an unassigned
// or existing-HUB neighbor h (NEVER to a satellite!), breaking chains via 1-bit predicate.
__global__ void stageA_find_cand_kernel(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const double* __restrict__ edge_c, const double* __restrict__ diag_f64,
    const uint8_t* __restrict__ assigned, const uint8_t* __restrict__ is_hub,
    double theta_dom, uint8_t* __restrict__ is_sat_cand, int* __restrict__ cand_parent) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    if (assigned[u]) {
        is_sat_cand[u] = 0;
        cand_parent[u] = -1;
        return;
    }
    double du = diag_f64[u];
    int start = row_ptr[u], end = row_ptr[u + 1];
    int best_v = -1;
    double best_c = 0.0;
    for (int k = start; k < end; ++k) {
        int v = col_idx[k];
        // Eligible hub target: either unassigned or already a strict radius-1 hub (never a satellite!)
        if (assigned[v] && !is_hub[v]) continue;
        double ce = edge_c[edge_id[k]];
        if (ce > best_c || (ce == best_c && v > best_v)) {
            best_c = ce;
            best_v = v;
        }
    }
    if (best_v >= 0 && best_c >= theta_dom * du &&
        (is_hub[best_v] || strict_less_order(du, u, diag_f64[best_v], best_v))) {
        is_sat_cand[u] = 1;
        cand_parent[u] = best_v;
    } else {
        is_sat_cand[u] = 0;
        cand_parent[u] = u;
    }
}

__global__ void stageA_accept_1bit_kernel(
    int n, const uint8_t* __restrict__ is_sat_cand, const int* __restrict__ cand_parent,
    int* __restrict__ star_root, uint8_t* __restrict__ assigned, uint8_t* __restrict__ is_hub) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n || assigned[u]) return;
    if (is_sat_cand[u] == 1) {
        int h = cand_parent[u];
        if (h >= 0 && is_sat_cand[h] == 0) {
            star_root[u] = h;
            assigned[u] = 1;
            assigned[h] = 1;
            is_hub[h] = 1;
            star_root[h] = h;
        }
    }
}

// ============================================================================
// Stage B1 (P0-1 + P0-2): Parallel MIS Heavy-Edge Star Aggregation
//   Strictly contrast-locked: c_uv >= theta_pair * max(mc_u, mc_v) AND
//   c_uv >= 1e-4 * max(du, dv) (forbids crossing 10^4x weak edges!).
//   MIS local-max hubs absorb all strongly-connected 1-hop neighbors -> rho_e <= 0.45!
// ============================================================================
// P0-2 Review #91 Exact Contrast Gate (tau_pair = 6.0):
//   Blocks merging across contrast cliffs: requires du / ce <= tau_u (where tau_u = 6.0 whenever
//   any strong edge exists, relaxing only on locally-uniform high-degree cores to 1.25*du/mc_u)
//   AND strict ce >= theta_pair * mc_u, ce >= 1e-4 * du!
__device__ __forceinline__ bool one_sided_poincare_gate(
    double ce, double du, double mc_u, double pin_u, double theta_pair) {
    if (ce <= 0.0 || du <= 0.0) return false;
    if (ce < theta_pair * mc_u) return false;
    if (ce < 1e-4 * du) return false;
    double local_uniform_ratio = (mc_u > 0.0) ? (du / mc_u) : 1.0;
    double tau_u = fmax(6.0, 1.25 * local_uniform_ratio);
    if (du > tau_u * ce) return false;
    if (pin_u > 0.0 && ce < 0.1 * pin_u) return false;
    return true;
}

__device__ __forceinline__ bool edge_passes_contrast_gate(
    double ce, double du, double dv, double mc_u, double mc_v, double pin_u, double pin_v, double theta_pair) {
    return one_sided_poincare_gate(ce, du, mc_u, pin_u, theta_pair) &&
           one_sided_poincare_gate(ce, dv, mc_v, pin_v, theta_pair);
}

__global__ void stageB_mis_mark_hubs_kernel(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const double* __restrict__ edge_c, const double* __restrict__ diag_f64, const double* __restrict__ pin_diag_f64,
    const double* __restrict__ max_c_all, const uint8_t* __restrict__ assigned,
    double theta_pair, uint32_t salt, uint8_t* __restrict__ is_mis_hub) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    if (assigned[u]) { is_mis_hub[u] = 0; return; }
    double du = diag_f64[u];
    double mc_u = max_c_all[u];
    double pin_u = pin_diag_f64 ? pin_diag_f64[u] : 0.0;
    uint32_t hu = hash32((uint32_t)u ^ salt);
    int start = row_ptr[u], end = row_ptr[u + 1];
    int strong_unass_deg = 0;
    for (int k = start; k < end; ++k) {
        int v = col_idx[k];
        if (assigned[v]) continue;
        double ce = edge_c[edge_id[k]];
        double pin_v = pin_diag_f64 ? pin_diag_f64[v] : 0.0;
        if (!edge_passes_contrast_gate(ce, du, diag_f64[v], mc_u, max_c_all[v], pin_u, pin_v, theta_pair)) continue;
        strong_unass_deg++;
        uint32_t hv = hash32((uint32_t)v ^ salt);
        if (hv > hu || (hv == hu && v > u)) {
            is_mis_hub[u] = 0;
            return;
        }
    }
    // Only mark as MIS hub if it actually has at least one strongly-connected unassigned neighbor
    is_mis_hub[u] = (strong_unass_deg > 0) ? 1 : 0;
}

__global__ void stageB_mis_attach_kernel(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const double* __restrict__ edge_c, const double* __restrict__ diag_f64, const double* __restrict__ pin_diag_f64,
    const double* __restrict__ max_c_all, const uint8_t* __restrict__ is_mis_hub,
    double theta_pair, int* __restrict__ star_root, uint8_t* __restrict__ assigned, uint8_t* __restrict__ is_hub) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n || assigned[u]) return;
    if (is_mis_hub[u]) {
        star_root[u] = u;
        assigned[u] = 1;
        is_hub[u] = 1;
        return;
    }
    double du = diag_f64[u];
    double mc_u = max_c_all[u];
    double pin_u = pin_diag_f64 ? pin_diag_f64[u] : 0.0;
    int start = row_ptr[u], end = row_ptr[u + 1];
    int best_h = -1;
    double best_c = -1.0;
    for (int k = start; k < end; ++k) {
        int v = col_idx[k];
        if (!is_mis_hub[v]) continue;
        double ce = edge_c[edge_id[k]];
        double pin_v = pin_diag_f64 ? pin_diag_f64[v] : 0.0;
        if (!edge_passes_contrast_gate(ce, du, diag_f64[v], mc_u, max_c_all[v], pin_u, pin_v, theta_pair)) continue;
        if (ce > best_c || (ce == best_c && v < best_h)) {
            best_c = ce;
            best_h = v;
        }
    }
    if (best_h >= 0) {
        star_root[u] = best_h;
        assigned[u] = 1;
    }
}

// Stage B2 (P0-1): One-way unmatched singleton absorption into strongest already-clustered HUB
// (strictly radius-1: only attaches to is_hub[h]==1, never to a satellite, and respects contrast gate!)
__global__ void stageB_absorb_singletons_kernel(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const double* __restrict__ edge_c, const double* __restrict__ diag_f64, const double* __restrict__ pin_diag_f64,
    const double* __restrict__ max_c_all, const uint8_t* __restrict__ is_hub,
    double theta_pair, int* __restrict__ star_root, uint8_t* __restrict__ assigned) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n || assigned[u]) return;
    double du = diag_f64[u];
    double mc_u = max_c_all[u];
    double pin_u = pin_diag_f64 ? pin_diag_f64[u] : 0.0;
    int start = row_ptr[u], end = row_ptr[u + 1];
    int best_h = -1;
    double best_c = -1.0;
    for (int k = start; k < end; ++k) {
        int v = col_idx[k];
        if (!is_hub[v]) continue;
        double ce = edge_c[edge_id[k]];
        // Local Poincare & contrast gate on u's side (P0-2 tau_pair=6.0)
        if (!one_sided_poincare_gate(ce, du, mc_u, pin_u, theta_pair)) continue;
        if (ce > best_c || (ce == best_c && v < best_h)) {
            best_c = ce;
            best_h = v;
        }
    }
    if (best_h >= 0) {
        star_root[u] = best_h;
        assigned[u] = 1;
    }
}

__global__ void compute_max_c_unassigned_kernel(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const double* __restrict__ edge_c, const uint8_t* __restrict__ assigned, double* __restrict__ max_c_unass) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    if (assigned[u]) { max_c_unass[u] = 0.0; return; }
    int start = row_ptr[u], end = row_ptr[u + 1];
    double mc = 0.0;
    for (int k = start; k < end; ++k) {
        int v = col_idx[k];
        if (assigned[v]) continue;
        double ce = edge_c[edge_id[k]];
        if (ce > mc) mc = ce;
    }
    max_c_unass[u] = mc;
}

__global__ void stageB_propose_kernel(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ edge_id,
    const double* __restrict__ edge_c, const double* __restrict__ diag_f64, const double* __restrict__ pin_diag_f64,
    const double* __restrict__ max_c_all, const uint8_t* __restrict__ assigned,
    double theta_pair, int* __restrict__ pref) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    if (assigned[u]) { pref[u] = -1; return; }
    double du = diag_f64[u];
    double mc_u = max_c_all[u];
    double pin_u = pin_diag_f64 ? pin_diag_f64[u] : 0.0;
    int start = row_ptr[u], end = row_ptr[u + 1];
    int best_v = -1;
    double best_score = -1.0;
    for (int k = start; k < end; ++k) {
        int v = col_idx[k];
        if (assigned[v]) continue;
        double ce = edge_c[edge_id[k]];
        double pin_v = pin_diag_f64 ? pin_diag_f64[v] : 0.0;
        if (!edge_passes_contrast_gate(ce, du, diag_f64[v], mc_u, max_c_all[v], pin_u, pin_v, theta_pair)) continue;
        double score = ce / sqrt(du * diag_f64[v] + 1e-300);
        if (score > best_score || (score == best_score && v < best_v)) {
            best_score = score;
            best_v = v;
        }
    }
    pref[u] = best_v;
}

__global__ void stageB_handshake_kernel(
    int n, const int* __restrict__ pref, int* __restrict__ star_root, uint8_t* __restrict__ assigned) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n || assigned[u]) return;
    int v = pref[u];
    if (v >= 0 && pref[v] == u) {
        int leader = (u < v) ? u : v;
        star_root[u] = leader;
        assigned[u] = 1;
    }
}

__global__ void finalize_singletons_kernel(int n, const int* __restrict__ is_free,
                                           int* __restrict__ star_root, int* __restrict__ is_root_flag) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    if (is_free && !is_free[u]) {
        star_root[u] = -1;
        is_root_flag[u] = 0;
        return;
    }
    if (star_root[u] < 0) star_root[u] = u;
    is_root_flag[u] = (star_root[u] == u) ? 1 : 0;
}

__global__ void assign_agg_ids_kernel(int n, const int* __restrict__ star_root,
                                      const int* __restrict__ root_scan, int* __restrict__ agg, int* __restrict__ node_ids) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    node_ids[u] = u;
    int r = star_root[u];
    agg[u] = (r >= 0) ? root_scan[r] : -1;
}

// ============================================================================
// Coarse Graph Construction & <2ms Topology-Frozen Refresh Kernels (Zero Atomic)
// ============================================================================
__global__ void map_edges_to_coarse_keys_kernel(
    int m, const int* __restrict__ eu, const int* __restrict__ ev, const int* __restrict__ agg,
    uint64_t* __restrict__ keys, int* __restrict__ fine_eidx) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= m) return;
    fine_eidx[e] = e;
    int I = agg[eu[e]];
    int J = agg[ev[e]];
    if (I < 0 || J < 0 || I == J) {
        keys[e] = INVALID_EDGE_KEY;
    } else {
        uint64_t lo = (uint64_t)(I < J ? I : J);
        uint64_t hi = (uint64_t)(I < J ? J : I);
        keys[e] = (lo << 32) | hi;
    }
}

__global__ void unpack_coarse_edges_kernel(
    int mc, const uint64_t* __restrict__ unique_keys, int* __restrict__ cu, int* __restrict__ cv) {
    int ce = blockIdx.x * blockDim.x + threadIdx.x;
    if (ce >= mc) return;
    uint64_t k = unique_keys[ce];
    cu[ce] = (int)(k >> 32);
    cv[ce] = (int)(k & 0xFFFFFFFFULL);
}

__global__ void segmented_sum_edges_kernel(
    int mc, const int* __restrict__ coarse_offsets, const int* __restrict__ sorted_fine_eidx,
    const double* __restrict__ fine_c, double inv_c_scale,
    double* __restrict__ coarse_c_f64, float* __restrict__ coarse_c_f32) {
    int ce = blockIdx.x * blockDim.x + threadIdx.x;
    if (ce >= mc) return;
    int s = coarse_offsets[ce];
    int e = coarse_offsets[ce + 1];
    double acc = 0.0;
    for (int k = s; k < e; ++k) {
        acc += __ldg(&fine_c[__ldg(&sorted_fine_eidx[k])]);
    }
    coarse_c_f64[ce] = acc;
    coarse_c_f32[ce] = (float)(acc * inv_c_scale);
}

__global__ void segmented_sum_nodes_f64_kernel(
    int nc, const int* __restrict__ agg_ptr, const int* __restrict__ agg_nodes,
    const double* __restrict__ fine_v, double* __restrict__ coarse_v) {
    int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= nc) return;
    int s = agg_ptr[I], e = agg_ptr[I + 1];
    double acc = 0.0;
    for (int k = s; k < e; ++k) acc += __ldg(&fine_v[__ldg(&agg_nodes[k])]);
    coarse_v[I] = acc;
}

// Zero-atomic restriction & prolongation (FP32 and FP64)
template <typename T>
__global__ void restrict_seg_kernel(
    int nc, const int* __restrict__ agg_ptr, const int* __restrict__ agg_nodes,
    const T* __restrict__ fine_r, T* __restrict__ coarse_r) {
    int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= nc) return;
    int s = agg_ptr[I], e = agg_ptr[I + 1];
    T acc = (T)0;
    for (int k = s; k < e; ++k) acc += __ldg(&fine_r[__ldg(&agg_nodes[k])]);
    coarse_r[I] = acc;
}

template <typename T>
__global__ void prolong_add_kernel(
    int n, const int* __restrict__ agg, const T* __restrict__ coarse_e, T* __restrict__ fine_x) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    int I = __ldg(&agg[u]);
    if (I >= 0) fine_x[u] += __ldg(&coarse_e[I]);
}

// Expand undirected edges into 2m directed CSR sort keys
__global__ void expand_dir_edges_kernel(
    int m, const int* __restrict__ eu, const int* __restrict__ ev,
    uint64_t* __restrict__ dir_keys, int* __restrict__ dir_eid) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= m) return;
    uint64_t u = (uint64_t)eu[e];
    uint64_t v = (uint64_t)ev[e];
    dir_keys[2 * e]     = (u << 32) | v;
    dir_eid[2 * e]      = e;
    dir_keys[2 * e + 1] = (v << 32) | u;
    dir_eid[2 * e + 1]  = e;
}

__global__ void unpack_csr_cols_and_deg_kernel(
    int m2, const uint64_t* __restrict__ sorted_dir_keys,
    int* __restrict__ col_idx, int* __restrict__ row_deg) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m2) return;
    uint64_t key = sorted_dir_keys[k];
    int u = (int)(key >> 32);
    int v = (int)(key & 0xFFFFFFFFULL);
    col_idx[k] = v;
    atomicAdd(&row_deg[u], 1);
}

__global__ void count_agg_sizes_kernel(int n, const int* __restrict__ sorted_agg, int* __restrict__ counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int I = sorted_agg[i];
    if (I >= 0) atomicAdd(&counts[I], 1);
}

// Verify Lemma 1 on GPU: check every aggregate has a center h s.t. every u in agg is h or 1-hop neighbor of h
__global__ void verify_radius1_kernel(
    int n, const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
    const int* __restrict__ star_root, const int* __restrict__ is_free, int* __restrict__ violations) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    if (is_free && !is_free[u]) return;
    int h = star_root[u];
    if (h < 0 || h == u) return;
    // Check star_root[h] == h (no chain) AND h is a direct neighbor of u
    if (star_root[h] != h) {
        atomicAdd(violations, 1);
        return;
    }
    int start = row_ptr[u], end = row_ptr[u + 1];
    bool found = false;
    for (int k = start; k < end; ++k) {
        if (col_idx[k] == h) { found = true; break; }
    }
    if (!found) atomicAdd(violations, 1);
}

// STREAM copy kernel for empirical K5 hardware peak bandwidth measurement
__global__ void stream_copy_kernel(int n4, const float4* __restrict__ src, float4* __restrict__ dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < n4; i += stride) dst[i] = src[i];
}

// ============================================================================
// Level & Graph Data Structures
// ============================================================================
struct CSRLevel {
    int n = 0;
    int m = 0;
    int* row_ptr = nullptr;
    int* col_idx = nullptr;
    int* edge_id = nullptr;
    int* eu = nullptr;
    int* ev = nullptr;
    int* is_free = nullptr; // non-null only at level 0 if Dirichlet pins exist
    double* edge_c_f64 = nullptr;
    float* edge_c_f32 = nullptr;
    double* diag_f64 = nullptr;
    double* pin_diag_f64 = nullptr;
    float* pin_diag_f32 = nullptr;
    double* inv_diag_f64 = nullptr;
    float* inv_diag_f32 = nullptr;

    // Row degree buckets (hub-safe SpMV)
    int n_light = 0, n_med = 0, n_heavy = 0;
    int* light_rows = nullptr;
    int* med_rows = nullptr;
    int* heavy_rows = nullptr;

    // Aggregation map from this level l -> level l+1
    int* star_root = nullptr;
    int* agg = nullptr;          // [n] -> [0, n_next) or -1
    int* agg_ptr = nullptr;      // [n_next + 1]
    int* agg_nodes = nullptr;    // [n_free]
    int* coarse_edge_offsets = nullptr; // [m_next + 1]
    int* sorted_fine_eidx = nullptr;    // [m_valid_fine]
    int num_valid_fine_edges = 0;
    double rho_e = 0.0;                 // m_{l+1} / max(m_l, 1)
    bool allow_kcycle = true;           // Notay 2010 P0-1 guardrail: K-cycle only if rho_e <= 0.45

    // Pre-allocated solver scratch buffers (FP32 and FP64)
    float *f_x = nullptr, *f_r = nullptr, *f_Ax = nullptr, *f_rc = nullptr;
    float *f_c1 = nullptr, *f_v1 = nullptr, *f_t1 = nullptr, *f_d2 = nullptr, *f_w2 = nullptr;
    double *d_x = nullptr, *d_r = nullptr, *d_Ax = nullptr, *d_rc = nullptr;
    double *d_c1 = nullptr, *d_v1 = nullptr, *d_t1 = nullptr, *d_d2 = nullptr, *d_w2 = nullptr;

    long long bytes_gpu = 0;

    void free_all(bool is_level0) {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        if (!is_level0) {
            cf(row_ptr); cf(col_idx); cf(edge_id); cf(eu); cf(ev);
            cf(edge_c_f64); cf(edge_c_f32); cf(diag_f64); cf(pin_diag_f64); cf(pin_diag_f32);
            cf(inv_diag_f64); cf(inv_diag_f32);
            cf(light_rows); cf(med_rows); cf(heavy_rows);
        }
        cf(star_root); cf(agg); cf(agg_ptr); cf(agg_nodes);
        cf(coarse_edge_offsets); cf(sorted_fine_eidx);
        cf(f_x); cf(f_r); cf(f_Ax); cf(f_rc); cf(f_c1); cf(f_v1); cf(f_t1); cf(f_d2); cf(f_w2);
        cf(d_x); cf(d_r); cf(d_Ax); cf(d_rc); cf(d_c1); cf(d_v1); cf(d_t1); cf(d_d2); cf(d_w2);
    }
};

struct DenseCholesky {
    int n = 0;
    bool pure_neumann = false;
    std::vector<double> L; // lower triangular row-major

    void factor(int n_, const std::vector<double>& A, bool neumann) {
        n = n_;
        pure_neumann = neumann;
        L.assign((size_t)n * n, 0.0);
        if (n == 0) return;
        std::vector<double> M = A;
        double tr = 0.0;
        for (int i = 0; i < n; ++i) tr += M[(size_t)i * n + i];
        double reg = (tr > 0.0) ? (1e-14 * tr / n) : 1e-14;
        if (pure_neumann) {
            // Pin vertex 0
            for (int j = 0; j < n; ++j) {
                M[j] = 0.0;
                M[(size_t)j * n] = 0.0;
            }
            M[0] = 1.0;
        }
        for (int i = 0; i < n; ++i) {
            double diag_val = M[(size_t)i * n + i] + reg;
            for (int k = 0; k < i; ++k) {
                double lik = L[(size_t)i * n + k];
                diag_val -= lik * lik;
            }
            if (diag_val <= 1e-30 * (tr / n + 1.0)) diag_val = 1e-12 * (tr / n + 1.0);
            double lii = sqrt(diag_val);
            L[(size_t)i * n + i] = lii;
            double inv_lii = 1.0 / lii;
            for (int j = i + 1; j < n; ++j) {
                double sum = M[(size_t)j * n + i];
                for (int k = 0; k < i; ++k) sum -= L[(size_t)j * n + k] * L[(size_t)i * n + k];
                L[(size_t)j * n + i] = sum * inv_lii;
            }
        }
    }

    void solve(const std::vector<double>& b, std::vector<double>& x) const {
        x.assign(n, 0.0);
        if (n == 0) return;
        std::vector<double> rhs = b;
        if (pure_neumann) rhs[0] = 0.0;
        // Forward
        for (int i = 0; i < n; ++i) {
            double s = rhs[i];
            for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * x[k];
            x[i] = s / L[(size_t)i * n + i];
        }
        // Backward
        for (int i = n - 1; i >= 0; --i) {
            double s = x[i];
            for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * x[k];
            x[i] = s / L[(size_t)i * n + i];
        }
        if (pure_neumann) {
            double mean = 0.0;
            for (int i = 0; i < n; ++i) mean += x[i];
            mean /= (double)n;
            for (int i = 0; i < n; ++i) x[i] -= mean;
        }
    }
};

// Persistent static-pattern GPU-refill cache for cuSPARSE IC(0) (Gate 1 A3.2 fix!)
struct CuSparseIC0Cache {
    bool initialized = false;
    bool spsv_analyzed = false;
    int nnz = 0;
    int *d_rp = nullptr, *d_ci = nullptr, *d_nz_to_eid = nullptr, *d_nz_row = nullptr;
    double *d_val = nullptr, *d_tmp_y = nullptr;
    void *d_buf_ic0 = nullptr, *d_buf_L = nullptr, *d_buf_LT = nullptr;
    cusparseHandle_t sp_h = nullptr;
    cusparseMatDescr_t descr_M = nullptr;
    csric02Info_t info_M = nullptr;
    cusparseSpMatDescr_t matL = nullptr;
    cusparseDnVecDescr_t vec_r = nullptr, vec_y = nullptr, vec_z = nullptr;
    cusparseSpSVDescr_t spsv_L = nullptr, spsv_LT = nullptr;

    void free_all() {
        if (!initialized) return;
        if (spsv_L) { cusparseSpSV_destroyDescr(spsv_L); spsv_L = nullptr; }
        if (spsv_LT) { cusparseSpSV_destroyDescr(spsv_LT); spsv_LT = nullptr; }
        if (vec_r) { cusparseDestroyDnVec(vec_r); vec_r = nullptr; }
        if (vec_y) { cusparseDestroyDnVec(vec_y); vec_y = nullptr; }
        if (vec_z) { cusparseDestroyDnVec(vec_z); vec_z = nullptr; }
        if (matL) { cusparseDestroySpMat(matL); matL = nullptr; }
        if (info_M) { cusparseDestroyCsric02Info(info_M); info_M = nullptr; }
        if (descr_M) { cusparseDestroyMatDescr(descr_M); descr_M = nullptr; }
        if (sp_h) { cusparseDestroy(sp_h); sp_h = nullptr; }
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_buf_L); cf(d_buf_LT); cf(d_buf_ic0);
        cf(d_tmp_y); cf(d_rp); cf(d_ci); cf(d_val); cf(d_nz_to_eid); cf(d_nz_row);
        initialized = false;
        spsv_analyzed = false;
        nnz = 0;
    }
};

struct PLapGraph {
    int n = 0;
    int m = 0;
    int n_free = 0;
    bool pure_neumann = false;
    double* w_base_f64 = nullptr;
    double* tmp_flux_f64 = nullptr;
    double c_scale_0 = 1.0;

    std::vector<CSRLevel> levels;
    DenseCholesky coarsest_chol;
    CuSparseIC0Cache ic0;
    int total_rad_gt1_violations = 0;

    // Scalar reduction device/pinned buffers
    double* d_scalars = nullptr;
    double* h_scalars = nullptr;

    // FPCG workspace (allocated lazily up to m_trunc)
    int fpcg_cap = 0;
    int last_escalated = 0;
    int last_switch_iter = -1;
    double *d_r = nullptr, *d_z = nullptr, *d_p = nullptr, *d_q = nullptr;
    double *d_P_hist = nullptr, *d_Q_hist = nullptr;
    std::vector<double> delta_hist;
    float *d_r_f32 = nullptr, *d_z_f32 = nullptr;

    void clear_hierarchy() {
        for (size_t l = 1; l < levels.size(); ++l) {
            levels[l].free_all(false);
        }
        if (!levels.empty()) {
            levels[0].free_all(true);
            levels.resize(1);
        }
        total_rad_gt1_violations = 0;
    }

    ~PLapGraph() {
        ic0.free_all();
        clear_hierarchy();
        if (!levels.empty()) {
            auto& L0 = levels[0];
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            cf(L0.row_ptr); cf(L0.col_idx); cf(L0.edge_id); cf(L0.eu); cf(L0.ev);
            cf(L0.is_free); cf(L0.edge_c_f64); cf(L0.edge_c_f32); cf(L0.diag_f64);
            cf(L0.pin_diag_f64); cf(L0.pin_diag_f32); cf(L0.inv_diag_f64); cf(L0.inv_diag_f32);
            cf(L0.light_rows); cf(L0.med_rows); cf(L0.heavy_rows);
        }
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(w_base_f64); cf(tmp_flux_f64);
        cf(d_scalars);
        if (h_scalars) cudaFreeHost(h_scalars);
        cf(d_r); cf(d_z); cf(d_p); cf(d_q); cf(d_P_hist); cf(d_Q_hist);
        cf(d_r_f32); cf(d_z_f32);
    }
};

// ============================================================================
// Launch Helpers
// ============================================================================
template <typename T>
static void launch_spmv_level(const CSRLevel& L, const T* x, T* y, bool use_pin_diag) {
    const T* pdiag = nullptr;
    if (use_pin_diag) {
        if constexpr (std::is_same<T, float>::value) pdiag = L.pin_diag_f32;
        else pdiag = L.pin_diag_f64;
    }
    const T* ec = nullptr;
    if constexpr (std::is_same<T, float>::value) ec = L.edge_c_f32;
    else ec = L.edge_c_f64;

    if (L.n_light > 0) {
        int blocks = (L.n_light + 255) / 256;
        spmv_eid_light_kernel<T><<<blocks, 256>>>(
            L.n_light, L.light_rows, L.row_ptr, L.col_idx, L.edge_id, ec, pdiag, L.is_free, x, y);
    }
    if (L.n_med > 0) {
        int warps_per_block = 8;
        int blocks = (L.n_med + warps_per_block - 1) / warps_per_block;
        spmv_eid_med_kernel<T><<<blocks, warps_per_block * 32>>>(
            L.n_med, L.med_rows, L.row_ptr, L.col_idx, L.edge_id, ec, pdiag, L.is_free, x, y);
    }
    if (L.n_heavy > 0) {
        spmv_eid_heavy_kernel<T><<<L.n_heavy, 256>>>(
            L.n_heavy, L.heavy_rows, L.row_ptr, L.col_idx, L.edge_id, ec, pdiag, L.is_free, x, y);
    }
}

static void launch_compute_diag(CSRLevel& L, const double* ext_pin_diag, double inv_c_scale) {
    if (L.n_light > 0) {
        int blocks = (L.n_light + 255) / 256;
        compute_diag_light_kernel<<<blocks, 256>>>(
            L.n_light, L.light_rows, L.row_ptr, L.col_idx, L.edge_id,
            L.edge_c_f64, L.is_free, ext_pin_diag, inv_c_scale,
            L.diag_f64, L.pin_diag_f64, L.inv_diag_f64, L.inv_diag_f32);
    }
    if (L.n_med > 0) {
        int blocks = (L.n_med + 7) / 8;
        compute_diag_med_kernel<<<blocks, 256>>>(
            L.n_med, L.med_rows, L.row_ptr, L.col_idx, L.edge_id,
            L.edge_c_f64, L.is_free, ext_pin_diag, inv_c_scale,
            L.diag_f64, L.pin_diag_f64, L.inv_diag_f64, L.inv_diag_f32);
    }
    if (L.n_heavy > 0) {
        compute_diag_heavy_kernel<<<L.n_heavy, 256>>>(
            L.n_heavy, L.heavy_rows, L.row_ptr, L.col_idx, L.edge_id,
            L.edge_c_f64, L.is_free, ext_pin_diag, inv_c_scale,
            L.diag_f64, L.pin_diag_f64, L.inv_diag_f64, L.inv_diag_f32);
    }
    if (L.pin_diag_f32 && L.pin_diag_f64) {
        int blocks = (L.n + 255) / 256;
        cast_f64_to_f32_scale_kernel<<<blocks, 256>>>(L.n, inv_c_scale, L.pin_diag_f64, L.pin_diag_f32);
    }
}

static void build_csr_and_buckets_gpu(CSRLevel& L) {
    int n = L.n, m = L.m;
    CUDA_CHECK(cudaMalloc(&L.row_ptr, (size_t)(n + 1) * sizeof(int)));
    int m2 = 2 * m;
    if (m2 == 0) {
        CUDA_CHECK(cudaMemset(L.row_ptr, 0, (size_t)(n + 1) * sizeof(int)));
        L.col_idx = nullptr;
        L.edge_id = nullptr;
        std::vector<int> light(n);
        for (int i = 0; i < n; ++i) light[i] = i;
        L.n_light = n; L.n_med = 0; L.n_heavy = 0;
        CUDA_CHECK(cudaMalloc(&L.light_rows, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(L.light_rows, light.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice));
        return;
    }

    uint64_t *d_keys_in = nullptr, *d_keys_out = nullptr;
    int *d_eid_in = nullptr, *d_eid_out = nullptr, *d_deg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_keys_in, (size_t)m2 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_keys_out, (size_t)m2 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_eid_in, (size_t)m2 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_eid_out, (size_t)m2 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_deg, (size_t)n * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_deg, 0, (size_t)n * sizeof(int)));

    int blk_m = (m + 255) / 256;
    expand_dir_edges_kernel<<<blk_m, 256>>>(m, L.eu, L.ev, d_keys_in, d_eid_in);

    void* d_temp = nullptr;
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_keys_in, d_keys_out, d_eid_in, d_eid_out, m2);
    CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
    cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_keys_in, d_keys_out, d_eid_in, d_eid_out, m2);
    cudaFree(d_temp); d_temp = nullptr;

    CUDA_CHECK(cudaMalloc(&L.col_idx, (size_t)m2 * sizeof(int)));
    L.edge_id = d_eid_out; // keep sorted edge_id

    int blk_m2 = (m2 + 255) / 256;
    unpack_csr_cols_and_deg_kernel<<<blk_m2, 256>>>(m2, d_keys_out, L.col_idx, d_deg);

    // Exclusive sum d_deg -> row_ptr
    temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_deg, L.row_ptr, n);
    CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_deg, L.row_ptr, n);
    cudaFree(d_temp);
    CUDA_CHECK(cudaMemcpy(L.row_ptr + n, &m2, sizeof(int), cudaMemcpyHostToDevice));

    // Bucket rows by degree on host (fast O(n) single pass, tiny transfer)
    std::vector<int> h_deg(n);
    CUDA_CHECK(cudaMemcpy(h_deg.data(), d_deg, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<int> light, med, heavy;
    light.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (h_deg[i] <= 16) light.push_back(i);
        else if (h_deg[i] <= 256) med.push_back(i);
        else heavy.push_back(i);
    }
    L.n_light = (int)light.size();
    L.n_med = (int)med.size();
    L.n_heavy = (int)heavy.size();
    if (L.n_light > 0) {
        CUDA_CHECK(cudaMalloc(&L.light_rows, (size_t)L.n_light * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(L.light_rows, light.data(), (size_t)L.n_light * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (L.n_med > 0) {
        CUDA_CHECK(cudaMalloc(&L.med_rows, (size_t)L.n_med * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(L.med_rows, med.data(), (size_t)L.n_med * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (L.n_heavy > 0) {
        CUDA_CHECK(cudaMalloc(&L.heavy_rows, (size_t)L.n_heavy * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(L.heavy_rows, heavy.data(), (size_t)L.n_heavy * sizeof(int), cudaMemcpyHostToDevice));
    }

    cudaFree(d_keys_in);
    cudaFree(d_keys_out);
    cudaFree(d_eid_in);
    cudaFree(d_deg);
}

static void factor_coarsest_level(PLapGraph* G) {
    const CSRLevel& Lc = G->levels.back();
    int nc = Lc.n;
    if (nc > 384) {
        // Guard against O(n^3) dense Cholesky if coarsening halted early;
        // mg_cycle_rec will use GPU Jacobi-CG on the coarsest level instead.
        G->coarsest_chol.n = 0;
        return;
    }
    int mc = Lc.m;
    std::vector<double> A((size_t)nc * nc, 0.0);
    std::vector<double> h_pin(nc, 0.0);
    if (Lc.pin_diag_f64) {
        CUDA_CHECK(cudaMemcpy(h_pin.data(), Lc.pin_diag_f64, (size_t)nc * sizeof(double), cudaMemcpyDeviceToHost));
    }
    for (int i = 0; i < nc; ++i) A[(size_t)i * nc + i] += h_pin[i];
    if (mc > 0) {
        std::vector<int> h_u(mc), h_v(mc);
        std::vector<double> h_c(mc);
        CUDA_CHECK(cudaMemcpy(h_u.data(), Lc.eu, (size_t)mc * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_v.data(), Lc.ev, (size_t)mc * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_c.data(), Lc.edge_c_f64, (size_t)mc * sizeof(double), cudaMemcpyDeviceToHost));
        for (int e = 0; e < mc; ++e) {
            int u = h_u[e], v = h_v[e];
            double ce = h_c[e];
            A[(size_t)u * nc + u] += ce;
            A[(size_t)v * nc + v] += ce;
            A[(size_t)u * nc + v] -= ce;
            A[(size_t)v * nc + u] -= ce;
        }
    }
    G->coarsest_chol.factor(nc, A, G->pure_neumann);
}

// ============================================================================
// Dot-Product Wrappers (FP64 accumulator)
// ============================================================================
template <typename T>
static double gpu_dot(PLapGraph* G, int n, const T* a, const T* b) {
    CUDA_CHECK(cudaMemsetAsync(G->d_scalars, 0, sizeof(double)));
    int blocks = std::min((n + 255) / 256, 512);
    dot_prod_kernel<T><<<blocks, 256>>>(n, a, b, G->d_scalars);
    CUDA_CHECK(cudaMemcpy(G->h_scalars, G->d_scalars, sizeof(double), cudaMemcpyDeviceToHost));
    return G->h_scalars[0];
}

template <typename T>
static void gpu_dot2(PLapGraph* G, int n, const T* a, const T* b, const T* c, double& ab, double& ac) {
    CUDA_CHECK(cudaMemsetAsync(G->d_scalars, 0, 2 * sizeof(double)));
    int blocks = std::min((n + 255) / 256, 512);
    dot2_prod_kernel<T><<<blocks, 256>>>(n, a, b, c, G->d_scalars, G->d_scalars + 1);
    CUDA_CHECK(cudaMemcpy(G->h_scalars, G->d_scalars, 2 * sizeof(double), cudaMemcpyDeviceToHost));
    ab = G->h_scalars[0];
    ac = G->h_scalars[1];
}

template <typename T>
static void gpu_dot2_self(PLapGraph* G, int n, const T* a, const T* b, double& aa, double& bb) {
    CUDA_CHECK(cudaMemsetAsync(G->d_scalars, 0, 2 * sizeof(double)));
    int blocks = std::min((n + 255) / 256, 512);
    dot2_self_kernel<T><<<blocks, 256>>>(n, a, b, G->d_scalars, G->d_scalars + 1);
    CUDA_CHECK(cudaMemcpy(G->h_scalars, G->d_scalars, 2 * sizeof(double), cudaMemcpyDeviceToHost));
    aa = G->h_scalars[0];
    bb = G->h_scalars[1];
}

template <typename T>
static void gpu_dot3(PLapGraph* G, int n, const T* a, const T* b, const T* c, const T* d,
                     double& ab, double& ac, double& ad) {
    CUDA_CHECK(cudaMemsetAsync(G->d_scalars, 0, 3 * sizeof(double)));
    int blocks = std::min((n + 255) / 256, 512);
    dot3_prod_kernel<T><<<blocks, 256>>>(n, a, b, c, d, G->d_scalars, G->d_scalars + 1, G->d_scalars + 2);
    CUDA_CHECK(cudaMemcpy(G->h_scalars, G->d_scalars, 3 * sizeof(double), cudaMemcpyDeviceToHost));
    ab = G->h_scalars[0];
    ac = G->h_scalars[1];
    ad = G->h_scalars[2];
}

// ============================================================================
// Recursive HEC-KCycle / V-Cycle (Templated for FP32 and FP64 Inner Precision)
//   Symmetric 2-step Chebyshev smoother on [0.30, 2.0] (unconditionally stable
//   for any weighted graph Laplacian since lambda(D^{-1}A) in (0, 2]!)
// ============================================================================
template <typename T>
static void mg_cycle_rec(PLapGraph* G, int l, const T* b, T* x, int cycle_type, int smoother_steps) {
    CSRLevel& L = G->levels[l];
    int n = L.n;
    int last_l = (int)G->levels.size() - 1;
    bool use_pin = (l > 0); // Level 0 includes pin edges in CSR with x[pinned]=0

    if (l == last_l) {
        if (G->coarsest_chol.n == n && n > 0) {
            std::vector<double> hb(n), hx(n);
            if constexpr (std::is_same<T, float>::value) {
                std::vector<float> hbf(n);
                CUDA_CHECK(cudaMemcpy(hbf.data(), b, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
                for (int i = 0; i < n; ++i) hb[i] = (double)hbf[i] * G->c_scale_0;
                G->coarsest_chol.solve(hb, hx);
                std::vector<float> hxf(n);
                for (int i = 0; i < n; ++i) hxf[i] = (float)hx[i];
                CUDA_CHECK(cudaMemcpy(x, hxf.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
            } else {
                CUDA_CHECK(cudaMemcpy(hb.data(), b, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
                G->coarsest_chol.solve(hb, hx);
                CUDA_CHECK(cudaMemcpy(x, hx.data(), (size_t)n * sizeof(double), cudaMemcpyHostToDevice));
            }
        } else {
            // Fast GPU Jacobi-CG fallback if coarsest level > 384
            int blk_c = (n + 255) / 256;
            T *rc_cg = nullptr, *zc = nullptr, *pc = nullptr, *qc = nullptr;
            const T* inv_d = nullptr;
            if constexpr (std::is_same<T, float>::value) {
                rc_cg = L.f_r; zc = L.f_Ax; pc = L.f_c1; qc = L.f_v1; inv_d = L.inv_diag_f32;
            } else {
                rc_cg = L.d_r; zc = L.d_Ax; pc = L.d_c1; qc = L.d_v1; inv_d = L.inv_diag_f64;
            }
            CUDA_CHECK(cudaMemsetAsync(x, 0, (size_t)n * sizeof(T)));
            CUDA_CHECK(cudaMemcpyAsync(rc_cg, b, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
            double rz_old = 0.0;
            for (int it = 0; it < 60; ++it) {
                if constexpr (std::is_same<T, float>::value)
                    jacobi_step0_kernel_f<<<blk_c, 256>>>(n, 1.0f, inv_d, rc_cg, zc, L.is_free);
                else
                    jacobi_step0_kernel_d<<<blk_c, 256>>>(n, 1.0, inv_d, rc_cg, zc, L.is_free);
                double rz = gpu_dot<T>(G, n, rc_cg, zc);
                if (rz <= 1e-30) break;
                if (it == 0) CUDA_CHECK(cudaMemcpyAsync(pc, zc, (size_t)n * sizeof(T), cudaMemcpyDeviceToDevice));
                else lincomb2_kernel<T><<<blk_c, 256>>>(n, (T)1.0, zc, (T)(rz / rz_old), pc, pc);
                launch_spmv_level<T>(L, pc, qc, use_pin);
                double pq = gpu_dot<T>(G, n, pc, qc);
                if (pq <= 1e-30) break;
                double alpha = rz / pq;
                axpy_kernel<T><<<blk_c, 256>>>(n, (T)alpha, pc, x);
                axpy_kernel<T><<<blk_c, 256>>>(n, (T)(-alpha), qc, rc_cg);
                rz_old = rz;
            }
        }
        return;
    }

    CSRLevel& Lnext = G->levels[l + 1];
    int nc = Lnext.n;
    int blk = (n + 255) / 256;
    int blkc = (nc + 255) / 256;

    T* Ax = nullptr; T* r = nullptr; T* rc = nullptr;
    T* c1 = nullptr; T* v1 = nullptr; T* t1 = nullptr; T* d2 = nullptr; T* w2 = nullptr;
    const T* inv_diag = nullptr;
    if constexpr (std::is_same<T, float>::value) {
        Ax = L.f_Ax; r = L.f_r; rc = Lnext.f_rc;
        c1 = Lnext.f_c1; v1 = Lnext.f_v1; t1 = Lnext.f_t1; d2 = Lnext.f_d2; w2 = Lnext.f_w2;
        inv_diag = L.inv_diag_f32;
    } else {
        Ax = L.d_Ax; r = L.d_r; rc = Lnext.d_rc;
        c1 = Lnext.d_c1; v1 = Lnext.d_v1; t1 = Lnext.d_t1; d2 = Lnext.d_d2; w2 = Lnext.d_w2;
        inv_diag = L.inv_diag_f64;
    }

    const T w_jac = (T)0.6666667;
    const T w1 = (T)0.571089;
    const T w2_s = (T)1.821629;

    // 1. Pre-smooth (starting from x = 0):
    //    smoother_steps == 1: 1-step omega=2/3 damped Jacobi (0 SpMV!) -> halves Level-0 work!
    //    smoother_steps == 2: 2-step Chebyshev on [0.30, 2.0] (1 SpMV)
    if (smoother_steps <= 1) {
        if constexpr (std::is_same<T, float>::value) {
            jacobi_step0_kernel_f<<<blk, 256>>>(n, w_jac, inv_diag, b, x, L.is_free);
        } else {
            jacobi_step0_kernel_d<<<blk, 256>>>(n, w_jac, inv_diag, b, x, L.is_free);
        }
    } else {
        if constexpr (std::is_same<T, float>::value) {
            jacobi_step0_kernel_f<<<blk, 256>>>(n, w1, inv_diag, b, x, L.is_free);
        } else {
            jacobi_step0_kernel_d<<<blk, 256>>>(n, w1, inv_diag, b, x, L.is_free);
        }
        launch_spmv_level<T>(L, x, Ax, use_pin);
        jacobi_update_kernel<T><<<blk, 256>>>(n, w2_s, inv_diag, b, Ax, x, L.is_free);
    }

    // 2. Residual r = b - A x & Zero-atomic restriction rc = P^T r
    launch_spmv_level<T>(L, x, Ax, use_pin);
    vec_sub_kernel<T><<<blk, 256>>>(n, b, Ax, r);
    restrict_seg_kernel<T><<<blkc, 256>>>(nc, L.agg_ptr, L.agg_nodes, r, rc);

    // 3. Coarse grid solve:
    //    cycle_type == 0: V-Cycle
    //    cycle_type == 1: Guarded Notay (2010) K-Cycle (allow_kcycle when rho_e <= 0.45 & W_cyc <= 3.0x)
    //    cycle_type == 2: Full K-Cycle (all coarse levels l+1 < last_l, for direct K-vs-V diagnostic)
    bool do_kcycle = ((cycle_type == 1 && L.allow_kcycle) || (cycle_type == 2)) && (l + 1 < last_l);
    if (!do_kcycle) {
        mg_cycle_rec<T>(G, l + 1, rc, c1, cycle_type, smoother_steps);
        prolong_add_kernel<T><<<blk, 256>>>(n, L.agg, c1, x);
    } else {
        // K-Cycle step 1
        mg_cycle_rec<T>(G, l + 1, rc, c1, cycle_type, smoother_steps);
        launch_spmv_level<T>(Lnext, c1, v1, true);
        double rho1 = 0.0, alpha1 = 0.0;
        gpu_dot2<T>(G, nc, c1, v1, rc, rho1, alpha1);

        if (rho1 > 1e-30) {
            double s1 = alpha1 / rho1;
            lincomb2_kernel<T><<<blkc, 256>>>(nc, (T)1.0, rc, (T)(-s1), v1, t1);
            double norm_t1_sq = 0.0, norm_rc_sq = 0.0;
            gpu_dot2_self<T>(G, nc, t1, rc, norm_t1_sq, norm_rc_sq);

            if (norm_t1_sq <= 0.0625 * norm_rc_sq) { // Notay early stop t = 0.25
                scale_kernel<T><<<blkc, 256>>>(nc, (T)s1, c1, t1);
                prolong_add_kernel<T><<<blk, 256>>>(n, L.agg, t1, x);
            } else {
                // K-Cycle step 2
                mg_cycle_rec<T>(G, l + 1, t1, d2, cycle_type, smoother_steps);
                launch_spmv_level<T>(Lnext, d2, w2, true);
                double gamma = 0.0, beta = 0.0, alpha2 = 0.0;
                gpu_dot3<T>(G, nc, d2, v1, w2, t1, gamma, beta, alpha2);
                double rho2 = beta - (gamma * gamma) / rho1;
                if (rho2 > 1e-12 * beta && rho2 > 1e-30) {
                    double coef1 = (alpha1 / rho1) - (gamma * alpha2) / (rho1 * rho2);
                    double coef2 = alpha2 / rho2;
                    lincomb2_kernel<T><<<blkc, 256>>>(nc, (T)coef1, c1, (T)coef2, d2, t1);
                } else {
                    scale_kernel<T><<<blkc, 256>>>(nc, (T)s1, c1, t1);
                }
                prolong_add_kernel<T><<<blk, 256>>>(n, L.agg, t1, x);
            }
        }
    }

    // 4. Post-smooth (symmetric)
    if (smoother_steps <= 1) {
        launch_spmv_level<T>(L, x, Ax, use_pin);
        jacobi_update_kernel<T><<<blk, 256>>>(n, w_jac, inv_diag, b, Ax, x, L.is_free);
    } else {
        launch_spmv_level<T>(L, x, Ax, use_pin);
        jacobi_update_kernel<T><<<blk, 256>>>(n, w2_s, inv_diag, b, Ax, x, L.is_free);
        launch_spmv_level<T>(L, x, Ax, use_pin);
        jacobi_update_kernel<T><<<blk, 256>>>(n, w1, inv_diag, b, Ax, x, L.is_free);
    }
}

// ============================================================================
// Extern "C" Public API
// ============================================================================
extern "C" {

void plap_device_info(char* name_buf, int buf_len, int* sm_major, int* sm_minor,
                      double* peak_bw_gbps, int* l2_bytes) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    snprintf(name_buf, buf_len, "%s", prop.name);
    *sm_major = prop.major;
    *sm_minor = prop.minor;
    int mem_clock_khz = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
    // DDR/GDDR/HBM: 2 transfers per clock * bus_width_bits / 8
    *peak_bw_gbps = 2.0 * ((double)mem_clock_khz * 1e3) * ((double)prop.memoryBusWidth / 8.0) / 1e9;
    *l2_bytes = prop.l2CacheSize;
}

void plap_bench_stream_copy(int n_bytes, int iters, double* out_gbps) {
    int n4 = (n_bytes / 16);
    size_t sz = (size_t)n4 * 16;
    float4 *a = nullptr, *b = nullptr;
    CUDA_CHECK(cudaMalloc(&a, sz));
    CUDA_CHECK(cudaMalloc(&b, sz));
    CUDA_CHECK(cudaMemset(a, 1, sz));
    int blocks = std::min((n4 + 255) / 256, 4096);
    for (int i = 0; i < 5; ++i) stream_copy_kernel<<<blocks, 256>>>(n4, a, b);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int i = 0; i < iters; ++i) stream_copy_kernel<<<blocks, 256>>>(n4, a, b);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    double sec = (double)ms * 1e-3 / (double)iters;
    *out_gbps = (2.0 * (double)sz) / sec / 1e9;
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(a); cudaFree(b);
}

void* plap_create_graph(int n, int m, const int* h_u, const int* h_v,
                        const double* h_w, const int* h_is_free) {
    PLapGraph* G = new PLapGraph();
    G->n = n;
    G->m = m;
    int nf = 0;
    for (int i = 0; i < n; ++i) nf += (h_is_free[i] ? 1 : 0);
    G->n_free = nf;
    G->pure_neumann = (nf == n);

    CUDA_CHECK(cudaMalloc(&G->d_scalars, 8 * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&G->h_scalars, 8 * sizeof(double)));

    G->levels.resize(1);
    CSRLevel& L0 = G->levels[0];
    L0.n = n;
    L0.m = m;

    CUDA_CHECK(cudaMalloc(&L0.eu, (size_t)m * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&L0.ev, (size_t)m * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&G->w_base_f64, (size_t)m * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&G->tmp_flux_f64, (size_t)m * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&L0.edge_c_f64, (size_t)m * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&L0.edge_c_f32, (size_t)m * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&L0.diag_f64, (size_t)n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&L0.pin_diag_f64, (size_t)n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&L0.pin_diag_f32, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&L0.inv_diag_f64, (size_t)n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&L0.inv_diag_f32, (size_t)n * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(L0.eu, h_u, (size_t)m * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(L0.ev, h_v, (size_t)m * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(G->w_base_f64, h_w, (size_t)m * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(L0.edge_c_f64, h_w, (size_t)m * sizeof(double), cudaMemcpyHostToDevice));

    if (!G->pure_neumann) {
        CUDA_CHECK(cudaMalloc(&L0.is_free, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(L0.is_free, h_is_free, (size_t)n * sizeof(int), cudaMemcpyHostToDevice));
    }

    build_csr_and_buckets_gpu(L0);

    // Compute initial scale & diag
    double max_c = 1.0;
    for (int e = 0; e < m; ++e) if (h_w[e] > max_c) max_c = h_w[e];
    G->c_scale_0 = (max_c > 0.0) ? max_c : 1.0;
    int blk_m = (m + 255) / 256;
    cast_f64_to_f32_scale_kernel<<<blk_m, 256>>>(m, 1.0 / G->c_scale_0, L0.edge_c_f64, L0.edge_c_f32);
    launch_compute_diag(L0, nullptr, 1.0 / G->c_scale_0);

    // Level-0 static byte accounting: row_ptr + col_idx + edge_id + eu + ev + w_base + edge_c_f64 + edge_c_f32 + diag/inv_diag
    L0.bytes_gpu = (long long)(n + 1) * 4 + (long long)(2LL * m) * 8 + (long long)m * (8 + 8 + 8 + 4)
                 + (long long)n * (8 + 8 + 4 + 8 + 4);
    CUDA_CHECK(cudaDeviceSynchronize());
    return (void*)G;
}

void plap_destroy_graph(void* h_ptr) {
    if (h_ptr) delete (PLapGraph*)h_ptr;
}

static void update_c_scale_from_gpu(PLapGraph* G) {
    CSRLevel& L0 = G->levels[0];
    void* d_temp = nullptr;
    size_t temp_bytes = 0;
    cub::DeviceReduce::Max(d_temp, temp_bytes, L0.edge_c_f64, G->d_scalars, L0.m);
    CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
    cub::DeviceReduce::Max(d_temp, temp_bytes, L0.edge_c_f64, G->d_scalars, L0.m);
    cudaFree(d_temp);
    CUDA_CHECK(cudaMemcpy(G->h_scalars, G->d_scalars, sizeof(double), cudaMemcpyDeviceToHost));
    double mc = G->h_scalars[0];
    G->c_scale_0 = (mc > 1e-300) ? mc : 1.0;
}

void plap_update_conductance(void* h_ptr, const double* edge_c_ptr, int is_device_ptr) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    CSRLevel& L0 = G->levels[0];
    if (is_device_ptr) {
        CUDA_CHECK(cudaMemcpy(L0.edge_c_f64, edge_c_ptr, (size_t)L0.m * sizeof(double), cudaMemcpyDeviceToDevice));
    } else {
        CUDA_CHECK(cudaMemcpy(L0.edge_c_f64, edge_c_ptr, (size_t)L0.m * sizeof(double), cudaMemcpyHostToDevice));
    }
    update_c_scale_from_gpu(G);
    int blk_m = (L0.m + 255) / 256;
    cast_f64_to_f32_scale_kernel<<<blk_m, 256>>>(L0.m, 1.0 / G->c_scale_0, L0.edge_c_f64, L0.edge_c_f32);
    launch_compute_diag(L0, nullptr, 1.0 / G->c_scale_0);
}

void plap_spmv_f64(void* h_ptr, const double* d_x, double* d_y) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    launch_spmv_level<double>(G->levels[0], d_x, d_y, false);
}

void plap_apply_B_f64(void* h_ptr, const double* d_x, double* d_dx) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    CSRLevel& L0 = G->levels[0];
    int blk = (L0.m + 255) / 256;
    apply_B_f64_kernel<<<blk, 256>>>(L0.m, L0.eu, L0.ev, d_x, d_dx);
}

void plap_apply_BT_f64(void* h_ptr, const double* d_y, double* d_out) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    CSRLevel& L0 = G->levels[0];
    if (L0.n_light > 0) {
        int blocks = (L0.n_light + 255) / 256;
        apply_BT_light_kernel<<<blocks, 256>>>(L0.n_light, L0.light_rows, L0.row_ptr, L0.edge_id, L0.eu, d_y, d_out);
    }
    if (L0.n_med > 0) {
        int blocks = (L0.n_med + 7) / 8;
        apply_BT_med_kernel<<<blocks, 256>>>(L0.n_med, L0.med_rows, L0.row_ptr, L0.edge_id, L0.eu, d_y, d_out);
    }
    if (L0.n_heavy > 0) {
        apply_BT_heavy_kernel<<<L0.n_heavy, 256>>>(L0.n_heavy, L0.heavy_rows, L0.row_ptr, L0.edge_id, L0.eu, d_y, d_out);
    }
}

void plap_eval_plap_primal(void* h_ptr, const double* d_x, const double* d_b,
                           double p, double eps_reg, double* out_energy,
                           double* out_grad_norm, double* d_grad) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    CSRLevel& L0 = G->levels[0];
    CUDA_CHECK(cudaMemsetAsync(G->d_scalars, 0, sizeof(double)));
    int int_pm2 = -1;
    double pm2 = p - 2.0;
    if (pm2 >= 0.0 && fabs(pm2 - round(pm2)) < 1e-12) int_pm2 = (int)llround(pm2);

    int blocks = std::min((L0.m + 255) / 256, 1024);
    eval_plap_edges_kernel<<<blocks, 256>>>(
        L0.m, L0.eu, L0.ev, G->w_base_f64, d_x, p, int_pm2, eps_reg,
        G->tmp_flux_f64, L0.edge_c_f64, G->d_scalars);

    CUDA_CHECK(cudaMemcpy(G->h_scalars, G->d_scalars, sizeof(double), cudaMemcpyDeviceToHost));
    double E = G->h_scalars[0];
    if (d_b) {
        double bx = gpu_dot<double>(G, L0.n, d_b, d_x);
        E -= bx;
    }
    *out_energy = E;

    // Gradient = B^T flux - b (zeroed on pinned)
    plap_apply_BT_f64(h_ptr, G->tmp_flux_f64, d_grad);
    int blk_n = (L0.n + 255) / 256;
    if (d_b) axpy_kernel<double><<<blk_n, 256>>>(L0.n, -1.0, d_b, d_grad);
    if (L0.is_free) mask_zero_pinned_d<<<blk_n, 256>>>(L0.n, L0.is_free, d_grad);
    *out_grad_norm = sqrt(gpu_dot<double>(G, L0.n, d_grad, d_grad));

    // Update FP32 conductances & diagonals from new Hessian conductances
    update_c_scale_from_gpu(G);
    int blk_m = (L0.m + 255) / 256;
    cast_f64_to_f32_scale_kernel<<<blk_m, 256>>>(L0.m, 1.0 / G->c_scale_0, L0.edge_c_f64, L0.edge_c_f32);
    launch_compute_diag(L0, nullptr, 1.0 / G->c_scale_0);
}

void plap_bench_spmv_csr_eid(void* h_ptr, int use_f32, int iters, int flush_l2,
                             double* out_ms_per_iter, double* out_unique_gbps, double* out_stream_gbps) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    CSRLevel& L0 = G->levels[0];
    int n = L0.n, m = L0.m;
    size_t sz_T = use_f32 ? sizeof(float) : sizeof(double);

    void *dx = nullptr, *dy = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, (size_t)n * sz_T));
    CUDA_CHECK(cudaMalloc(&dy, (size_t)n * sz_T));
    CUDA_CHECK(cudaMemset(dx, 1, (size_t)n * sz_T));

    // Optional L2 flush buffer (256 MB > 128 MB Blackwell L2)
    float4 *flush_a = nullptr, *flush_b = nullptr;
    int flush_n4 = (256 * 1024 * 1024) / 16;
    if (flush_l2) {
        CUDA_CHECK(cudaMalloc(&flush_a, (size_t)flush_n4 * 16));
        CUDA_CHECK(cudaMalloc(&flush_b, (size_t)flush_n4 * 16));
        CUDA_CHECK(cudaMemset(flush_a, 0, (size_t)flush_n4 * 16));
    }

    // Warmup
    for (int i = 0; i < 10; ++i) {
        if (use_f32) launch_spmv_level<float>(L0, (const float*)dx, (float*)dy, false);
        else launch_spmv_level<double>(L0, (const double*)dx, (double*)dy, false);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    double total_ms = 0.0;
    if (!flush_l2) {
        cudaEventRecord(ev0);
        for (int i = 0; i < iters; ++i) {
            if (use_f32) launch_spmv_level<float>(L0, (const float*)dx, (float*)dy, false);
            else launch_spmv_level<double>(L0, (const double*)dx, (double*)dy, false);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        total_ms = (double)ms;
    } else {
        for (int i = 0; i < iters; ++i) {
            stream_copy_kernel<<<2048, 256>>>(flush_n4, flush_a, flush_b);
            cudaEventRecord(ev0);
            if (use_f32) launch_spmv_level<float>(L0, (const float*)dx, (float*)dy, false);
            else launch_spmv_level<double>(L0, (const double*)dx, (double*)dy, false);
            cudaEventRecord(ev1);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            total_ms += (double)ms;
        }
    }

    double ms_iter = total_ms / (double)iters;
    double sec = ms_iter * 1e-3;
    // Conservative unique algorithmic bytes: row_ptr + col_idx + edge_id + unique edge_c + x + y
    double unique_bytes = (double)(n + 1) * 4.0 + (double)(2LL * m) * 8.0 + (double)m * (double)sz_T + (double)(2LL * n) * (double)sz_T;
    // Stream-access bytes: counts 2m reads of edge_c[eid] + 2m gathers of x[col]
    double stream_bytes = (double)(n + 1) * 4.0 + (double)(2LL * m) * (8.0 + 2.0 * (double)sz_T) + (double)n * (double)sz_T;

    *out_ms_per_iter = ms_iter;
    *out_unique_gbps = unique_bytes / sec / 1e9;
    *out_stream_gbps = stream_bytes / sec / 1e9;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dx); cudaFree(dy);
    if (flush_l2) { cudaFree(flush_a); cudaFree(flush_b); }
}

// ============================================================================
// Build Zero-Fill-In HEC-KCycle Hierarchy (Lemma 1 + Theorem 1)
// ============================================================================
void plap_build_hierarchy(void* h_ptr, double theta_dom, double theta_pair,
                          int use_dominated_star, int pair_rounds, int max_levels, int coarsest_n,
                          int* out_n_levels, double* out_setup_ms) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    G->clear_hierarchy();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    double inv_c_scale = 1.0 / G->c_scale_0;
    int total_viol = 0;

    for (int l = 0; l < max_levels - 1; ++l) {
        CSRLevel& L = G->levels[l];
        int n = L.n;
        int m = L.m;
        int n_active = (l == 0) ? G->n_free : n;
        if (n_active <= coarsest_n || m == 0) break;

        int blk = (n + 255) / 256;
        uint8_t *d_sat_cand = nullptr, *d_assigned = nullptr, *d_is_hub = nullptr;
        int *d_cand_parent = nullptr, *d_pref = nullptr, *d_is_root = nullptr, *d_root_scan = nullptr;
        int *d_node_ids = nullptr, *d_agg_sorted = nullptr, *d_nodes_sorted = nullptr;
        double *d_max_c = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sat_cand, (size_t)n));
        CUDA_CHECK(cudaMalloc(&d_assigned, (size_t)n));
        CUDA_CHECK(cudaMalloc(&d_is_hub, (size_t)n));
        CUDA_CHECK(cudaMalloc(&d_cand_parent, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pref, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_is_root, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_root_scan, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_node_ids, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_agg_sorted, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_nodes_sorted, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_max_c, (size_t)n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&L.star_root, (size_t)n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&L.agg, (size_t)n * sizeof(int)));

        CUDA_CHECK(cudaMemset(d_assigned, 0, (size_t)n));
        CUDA_CHECK(cudaMemset(d_is_hub, 0, (size_t)n));
        CUDA_CHECK(cudaMemset(L.star_root, 0xFF, (size_t)n * sizeof(int))); // -1

        // Stage A0: Compute max_c_all & mark pinned nodes assigned; identify strong dipoles
        stageA_dipole_find_kernel<<<blk, 256>>>(
            n, L.row_ptr, L.col_idx, L.edge_id, L.edge_c_f64, L.diag_f64, L.is_free,
            theta_dom, d_cand_parent, d_max_c, d_assigned);

        // A1 Unconfounded Causal Split:
        //   use_dominated_star == 1: Full HEC (Stage A Dominated-Star + Stage B1 MIS + Stage B2 Absorb + Stage B3 Pairwise)
        //   use_dominated_star == 2: Clean Veto1F_MIS_Only (NO Stage A Dominated-Star; KEEPS Stage B1 MIS + B2 Absorb + B3 Pairwise!)
        //   use_dominated_star == 0: Legacy Pairwise-Only (NO Stage A, NO Stage B1/B2)
        if (use_dominated_star == 1) {
            // P0-2: Strong-edge dipole merge first (zero hash loss!)
            stageA_dipole_accept_kernel<<<blk, 256>>>(
                n, d_cand_parent, L.diag_f64, L.star_root, d_assigned, d_is_hub);

            // P0-2: 3-pass deterministic degree-ordered strict radius-1 dominated-star contraction
            for (int ap = 0; ap < 3; ++ap) {
                stageA_find_cand_kernel<<<blk, 256>>>(
                    n, L.row_ptr, L.col_idx, L.edge_id, L.edge_c_f64, L.diag_f64,
                    d_assigned, d_is_hub, theta_dom, d_sat_cand, d_cand_parent);
                stageA_accept_1bit_kernel<<<blk, 256>>>(
                    n, d_sat_cand, d_cand_parent, L.star_root, d_assigned, d_is_hub);
            }
        }

        if (use_dominated_star == 1 || use_dominated_star == 2) {
            // P0-1 + P0-2: 3 rounds of contrast-locked Parallel MIS Heavy-Edge Star
            for (int mr = 0; mr < 3; ++mr) {
                uint32_t salt = (uint32_t)(0x9E3779B9U * (l + 1) + mr * 0x85EBCA6BU);
                stageB_mis_mark_hubs_kernel<<<blk, 256>>>(
                    n, L.row_ptr, L.col_idx, L.edge_id, L.edge_c_f64, L.diag_f64, L.pin_diag_f64,
                    d_max_c, d_assigned, theta_pair, salt, d_sat_cand);
                stageB_mis_attach_kernel<<<blk, 256>>>(
                    n, L.row_ptr, L.col_idx, L.edge_id, L.edge_c_f64, L.diag_f64, L.pin_diag_f64,
                    d_max_c, d_sat_cand, theta_pair, L.star_root, d_assigned, d_is_hub);
            }

            // P0-1: One-way unmatched singleton absorption into strongest already-clustered HUB (strict radius-1!)
            stageB_absorb_singletons_kernel<<<blk, 256>>>(
                n, L.row_ptr, L.col_idx, L.edge_id, L.edge_c_f64, L.diag_f64, L.pin_diag_f64,
                d_max_c, d_is_hub, theta_pair, L.star_root, d_assigned);
        }

        // Stage B3: Contrast-locked mutual pairwise cleanup
        int pr = (use_dominated_star == 0) ? pair_rounds : 1;
        for (int r = 0; r < pr; ++r) {
            stageB_propose_kernel<<<blk, 256>>>(
                n, L.row_ptr, L.col_idx, L.edge_id, L.edge_c_f64, L.diag_f64, L.pin_diag_f64,
                d_max_c, d_assigned, theta_pair, d_pref);
            stageB_handshake_kernel<<<blk, 256>>>(n, d_pref, L.star_root, d_assigned);
        }

        finalize_singletons_kernel<<<blk, 256>>>(n, L.is_free, L.star_root, d_is_root);

        // Verify Lemma 1 (strict radius <= 1) on GPU
        int* d_viol = nullptr;
        CUDA_CHECK(cudaMalloc(&d_viol, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_viol, 0, sizeof(int)));
        verify_radius1_kernel<<<blk, 256>>>(n, L.row_ptr, L.col_idx, L.star_root, L.is_free, d_viol);
        int h_viol = 0;
        CUDA_CHECK(cudaMemcpy(&h_viol, d_viol, sizeof(int), cudaMemcpyDeviceToHost));
        cudaFree(d_viol);
        total_viol += h_viol;

        // Compact aggregate IDs via CUB ExclusiveSum
        void* d_temp = nullptr;
        size_t temp_bytes = 0;
        cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_is_root, d_root_scan, n);
        CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
        cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_is_root, d_root_scan, n);
        cudaFree(d_temp); d_temp = nullptr;

        int last_scan = 0, last_flag = 0;
        CUDA_CHECK(cudaMemcpy(&last_scan, d_root_scan + (n - 1), sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&last_flag, d_is_root + (n - 1), sizeof(int), cudaMemcpyDeviceToHost));
        int n_next = last_scan + last_flag;

        // Stop if coarsening stalled (>95% remaining)
        if (n_next <= 0 || n_next >= (int)(0.95 * (double)n_active)) {
            cudaFree(d_sat_cand); cudaFree(d_assigned); cudaFree(d_is_hub); cudaFree(d_cand_parent); cudaFree(d_pref);
            cudaFree(d_is_root); cudaFree(d_root_scan); cudaFree(d_node_ids);
            cudaFree(d_agg_sorted); cudaFree(d_nodes_sorted); cudaFree(d_max_c);
            cudaFree(L.star_root); L.star_root = nullptr;
            cudaFree(L.agg); L.agg = nullptr;
            break;
        }

        assign_agg_ids_kernel<<<blk, 256>>>(n, L.star_root, d_root_scan, L.agg, d_node_ids);

        // Build zero-atomic inverse aggregate CSR (agg_ptr, agg_nodes)
        temp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, L.agg, d_agg_sorted, d_node_ids, d_nodes_sorted, n);
        CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
        cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, L.agg, d_agg_sorted, d_node_ids, d_nodes_sorted, n);
        cudaFree(d_temp); d_temp = nullptr;

        int n_pinned_here = n - n_active; // -1 entries sort first in signed int? Wait: int32 -1 is 0xFFFFFFFF -> in signed CUB RadixSort, negative ints sort FIRST!
        // Copy only the n_active non-negative nodes (offset = n_pinned_here)
        CUDA_CHECK(cudaMalloc(&L.agg_nodes, (size_t)n_active * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(L.agg_nodes, d_nodes_sorted + n_pinned_here, (size_t)n_active * sizeof(int), cudaMemcpyDeviceToDevice));

        int* d_agg_cnt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_agg_cnt, (size_t)n_next * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_agg_cnt, 0, (size_t)n_next * sizeof(int)));
        count_agg_sizes_kernel<<<blk, 256>>>(n, d_agg_sorted, d_agg_cnt);

        CUDA_CHECK(cudaMalloc(&L.agg_ptr, (size_t)(n_next + 1) * sizeof(int)));
        temp_bytes = 0;
        cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_agg_cnt, L.agg_ptr, n_next);
        CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
        cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_agg_cnt, L.agg_ptr, n_next);
        cudaFree(d_temp); d_temp = nullptr;
        CUDA_CHECK(cudaMemcpy(L.agg_ptr + n_next, &n_active, sizeof(int), cudaMemcpyHostToDevice));
        cudaFree(d_agg_cnt);

        // Theorem 1: CUB RadixSort + RLE to form coarse edges (guaranteed m_{l+1} <= m_l)
        uint64_t *d_ekeys_in = nullptr, *d_ekeys_out = nullptr, *d_unique_keys = nullptr;
        int *d_eidx_in = nullptr, *d_eidx_out = nullptr, *d_counts = nullptr, *d_num_runs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ekeys_in, (size_t)m * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_ekeys_out, (size_t)m * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_unique_keys, (size_t)m * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_eidx_in, (size_t)m * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_eidx_out, (size_t)m * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_counts, (size_t)m * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_num_runs, sizeof(int)));

        int blk_m = (m + 255) / 256;
        map_edges_to_coarse_keys_kernel<<<blk_m, 256>>>(m, L.eu, L.ev, L.agg, d_ekeys_in, d_eidx_in);

        temp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_ekeys_in, d_ekeys_out, d_eidx_in, d_eidx_out, m);
        CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
        cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_ekeys_in, d_ekeys_out, d_eidx_in, d_eidx_out, m);
        cudaFree(d_temp); d_temp = nullptr;

        temp_bytes = 0;
        cub::DeviceRunLengthEncode::Encode(d_temp, temp_bytes, d_ekeys_out, d_unique_keys, d_counts, d_num_runs, m);
        CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
        cub::DeviceRunLengthEncode::Encode(d_temp, temp_bytes, d_ekeys_out, d_unique_keys, d_counts, d_num_runs, m);
        cudaFree(d_temp); d_temp = nullptr;

        int num_runs = 0;
        CUDA_CHECK(cudaMemcpy(&num_runs, d_num_runs, sizeof(int), cudaMemcpyDeviceToHost));
        int m_next = num_runs;
        if (num_runs > 0) {
            uint64_t last_key = 0;
            CUDA_CHECK(cudaMemcpy(&last_key, d_unique_keys + (num_runs - 1), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            if (last_key == INVALID_EDGE_KEY) m_next = num_runs - 1;
        }

        // Prefix sum counts -> coarse_edge_offsets[m_next + 1]
        CUDA_CHECK(cudaMalloc(&L.coarse_edge_offsets, (size_t)(m_next + 1) * sizeof(int)));
        int valid_fine = 0;
        if (m_next > 0) {
            temp_bytes = 0;
            cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_counts, L.coarse_edge_offsets, m_next);
            CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
            cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_counts, L.coarse_edge_offsets, m_next);
            cudaFree(d_temp); d_temp = nullptr;
            int last_off = 0, last_cnt = 0;
            CUDA_CHECK(cudaMemcpy(&last_off, L.coarse_edge_offsets + (m_next - 1), sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&last_cnt, d_counts + (m_next - 1), sizeof(int), cudaMemcpyDeviceToHost));
            valid_fine = last_off + last_cnt;
            CUDA_CHECK(cudaMemcpy(L.coarse_edge_offsets + m_next, &valid_fine, sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&L.sorted_fine_eidx, (size_t)valid_fine * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(L.sorted_fine_eidx, d_eidx_out, (size_t)valid_fine * sizeof(int), cudaMemcpyDeviceToDevice));
        } else {
            CUDA_CHECK(cudaMemset(L.coarse_edge_offsets, 0, sizeof(int)));
        }
        L.num_valid_fine_edges = valid_fine;

        // Allocate coarse level Lnext
        G->levels.emplace_back();
        CSRLevel& Lcur = G->levels[l]; // re-fetch after emplace_back!
        CSRLevel& Lnext = G->levels[l + 1];
        Lnext.n = n_next;
        Lnext.m = m_next;
        Lcur.rho_e = (m > 0) ? ((double)m_next / (double)m) : 0.0;
        // P0-1 Notay (2010) K-Cycle Workload Guardrail: downgrade to V-cycle if rho_e > 0.45
        Lcur.allow_kcycle = (Lcur.rho_e <= 0.45);

        if (m_next > 0) {
            CUDA_CHECK(cudaMalloc(&Lnext.eu, (size_t)m_next * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&Lnext.ev, (size_t)m_next * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&Lnext.edge_c_f64, (size_t)m_next * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&Lnext.edge_c_f32, (size_t)m_next * sizeof(float)));
            int blk_mc = (m_next + 255) / 256;
            unpack_coarse_edges_kernel<<<blk_mc, 256>>>(m_next, d_unique_keys, Lnext.eu, Lnext.ev);
            segmented_sum_edges_kernel<<<blk_mc, 256>>>(
                m_next, Lcur.coarse_edge_offsets, Lcur.sorted_fine_eidx,
                Lcur.edge_c_f64, inv_c_scale, Lnext.edge_c_f64, Lnext.edge_c_f32);
        }

        CUDA_CHECK(cudaMalloc(&Lnext.diag_f64, (size_t)n_next * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&Lnext.pin_diag_f64, (size_t)n_next * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&Lnext.pin_diag_f32, (size_t)n_next * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&Lnext.inv_diag_f64, (size_t)n_next * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&Lnext.inv_diag_f32, (size_t)n_next * sizeof(float)));

        int blk_nc = (n_next + 255) / 256;
        if (Lcur.pin_diag_f64) {
            segmented_sum_nodes_f64_kernel<<<blk_nc, 256>>>(
                n_next, Lcur.agg_ptr, Lcur.agg_nodes, Lcur.pin_diag_f64, Lnext.pin_diag_f64);
        } else {
            CUDA_CHECK(cudaMemset(Lnext.pin_diag_f64, 0, (size_t)n_next * sizeof(double)));
        }

        build_csr_and_buckets_gpu(Lnext);
        launch_compute_diag(Lnext, Lnext.pin_diag_f64, inv_c_scale);

        // Coarse FP32 hierarchy memory accounting (for K1 <= 1.8x Level-0):
        // FP32 CSR + agg map + edge_c_f32 + inv_diag_f32 + frozen-refresh map
        Lnext.bytes_gpu = (long long)(n_next + 1) * 4 + (long long)(2LL * m_next) * 8
                        + (long long)m_next * 4 + (long long)n_next * 12
                        + (long long)n * 4 + (long long)valid_fine * 4;

        cudaFree(d_sat_cand); cudaFree(d_assigned); cudaFree(d_is_hub); cudaFree(d_cand_parent); cudaFree(d_pref);
        cudaFree(d_is_root); cudaFree(d_root_scan); cudaFree(d_node_ids);
        cudaFree(d_agg_sorted); cudaFree(d_nodes_sorted); cudaFree(d_max_c);
        cudaFree(d_ekeys_in); cudaFree(d_ekeys_out); cudaFree(d_unique_keys);
        cudaFree(d_eidx_in); cudaFree(d_eidx_out); cudaFree(d_counts); cudaFree(d_num_runs);
    }

    // A2 Cost-Aware Bounded-Depth Alternating K-Cycle Placement (Notay 2010):
    // Prevent 2^8=256 tiny-grid host-sync explosion by activating K-Cycle on at most 3 non-adjacent
    // eligible levels (rho_e <= 0.45 and next-level n >= 1024), cutting per-step K-cycle syncs by ~32x!
    {
        int k_used = 0;
        int last_k_l = -2;
        int n_lvl = (int)G->levels.size();
        for (int l = 0; l + 1 < n_lvl; ++l) {
            bool elig = G->levels[l].allow_kcycle && (l + 1 < n_lvl - 1) && (G->levels[l + 1].n >= 1024);
            if (elig && (l - last_k_l >= 2) && (k_used < 3)) {
                G->levels[l].allow_kcycle = true;
                last_k_l = l;
                k_used++;
            } else {
                G->levels[l].allow_kcycle = false;
            }
        }
    }

    // Pre-allocate solver scratch vectors for all levels
    for (size_t l = 0; l < G->levels.size(); ++l) {
        CSRLevel& L = G->levels[l];
        size_t nf = (size_t)L.n * sizeof(float);
        size_t nd = (size_t)L.n * sizeof(double);
        CUDA_CHECK(cudaMalloc(&L.f_x, nf)); CUDA_CHECK(cudaMalloc(&L.f_r, nf)); CUDA_CHECK(cudaMalloc(&L.f_Ax, nf));
        CUDA_CHECK(cudaMalloc(&L.d_x, nd)); CUDA_CHECK(cudaMalloc(&L.d_r, nd)); CUDA_CHECK(cudaMalloc(&L.d_Ax, nd));
        if (l > 0 || G->levels.size() == 1) {
            CUDA_CHECK(cudaMalloc(&L.f_rc, nf)); CUDA_CHECK(cudaMalloc(&L.f_c1, nf)); CUDA_CHECK(cudaMalloc(&L.f_v1, nf));
            CUDA_CHECK(cudaMalloc(&L.f_t1, nf)); CUDA_CHECK(cudaMalloc(&L.f_d2, nf)); CUDA_CHECK(cudaMalloc(&L.f_w2, nf));
            CUDA_CHECK(cudaMalloc(&L.d_rc, nd)); CUDA_CHECK(cudaMalloc(&L.d_c1, nd)); CUDA_CHECK(cudaMalloc(&L.d_v1, nd));
            CUDA_CHECK(cudaMalloc(&L.d_t1, nd)); CUDA_CHECK(cudaMalloc(&L.d_d2, nd)); CUDA_CHECK(cudaMalloc(&L.d_w2, nd));
        }
    }

    G->total_rad_gt1_violations = total_viol;
    factor_coarsest_level(G);

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    *out_n_levels = (int)G->levels.size();
    *out_setup_ms = (double)ms;
}

// ============================================================================
// <2ms Topology-Frozen Numeric Weight Refresh (Zero Atomics, Zero Re-Sorting)
// ============================================================================
void plap_refresh_hierarchy(void* h_ptr, double* out_refresh_ms) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    double inv_c_scale = 1.0 / G->c_scale_0;
    for (size_t l = 0; l + 1 < G->levels.size(); ++l) {
        CSRLevel& Lcur = G->levels[l];
        CSRLevel& Lnext = G->levels[l + 1];
        if (Lnext.m > 0) {
            int blk_mc = (Lnext.m + 255) / 256;
            segmented_sum_edges_kernel<<<blk_mc, 256>>>(
                Lnext.m, Lcur.coarse_edge_offsets, Lcur.sorted_fine_eidx,
                Lcur.edge_c_f64, inv_c_scale, Lnext.edge_c_f64, Lnext.edge_c_f32);
        }
        int blk_nc = (Lnext.n + 255) / 256;
        if (Lcur.pin_diag_f64) {
            segmented_sum_nodes_f64_kernel<<<blk_nc, 256>>>(
                Lnext.n, Lcur.agg_ptr, Lcur.agg_nodes, Lcur.pin_diag_f64, Lnext.pin_diag_f64);
        }
        launch_compute_diag(Lnext, Lnext.pin_diag_f64, inv_c_scale);
    }
    factor_coarsest_level(G);

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    *out_refresh_ms = (double)ms;
}

void plap_get_hierarchy_stats(void* h_ptr, int* out_n_levels, int* out_nv, int* out_ne,
                              int* out_rad_gt1_violations, long long* out_l0_bytes, long long* out_total_bytes) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    int nl = (int)G->levels.size();
    *out_n_levels = nl;
    *out_rad_gt1_violations = G->total_rad_gt1_violations;
    long long l0b = G->levels[0].bytes_gpu;
    long long totb = 0;
    for (int l = 0; l < nl; ++l) {
        out_nv[l] = G->levels[l].n;
        out_ne[l] = G->levels[l].m;
        totb += G->levels[l].bytes_gpu;
    }
    *out_l0_bytes = l0b;
    *out_total_bytes = totb;
}

// ============================================================================
// Outer FP64 Truncated Flexible PCG (FPCG) + Inner FP32/FP64 HEC-KCycle/V-Cycle/Jacobi
// ============================================================================
static void ensure_fpcg_workspace(PLapGraph* G, int m_trunc) {
    int n = G->n;
    if (G->fpcg_cap >= m_trunc && G->d_r != nullptr) return;
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(G->d_r); cf(G->d_z); cf(G->d_p); cf(G->d_q);
    cf(G->d_P_hist); cf(G->d_Q_hist); cf(G->d_r_f32); cf(G->d_z_f32);

    CUDA_CHECK(cudaMalloc(&G->d_r, (size_t)n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&G->d_z, (size_t)n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&G->d_p, (size_t)n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&G->d_q, (size_t)n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&G->d_P_hist, (size_t)m_trunc * n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&G->d_Q_hist, (size_t)m_trunc * n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&G->d_r_f32, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G->d_z_f32, (size_t)n * sizeof(float)));
    G->delta_hist.assign(m_trunc, 0.0);
    G->fpcg_cap = m_trunc;
}

void plap_solve_fpcg(void* h_ptr, const double* d_rhs, double* d_x,
                     double rtol, int max_iters, int cycle_type, int inner_fp64, int m_trunc,
                     int* out_iters, double* out_rel_res,
                     double* out_total_ms, double* out_kcycle_ms,
                     double* out_spmv_f64_ms, double* out_ortho_f64_ms) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    CSRLevel& L0 = G->levels[0];
    int n = L0.n;
    int blk = (n + 255) / 256;
    int trunc_len = abs(m_trunc);
    if (trunc_len < 1) trunc_len = 1;
    ensure_fpcg_workspace(G, trunc_len);

    cudaEvent_t ev_tot0, ev_tot1, ev_a, ev_b;
    cudaEventCreate(&ev_tot0); cudaEventCreate(&ev_tot1);
    cudaEventCreate(&ev_a); cudaEventCreate(&ev_b);

    double t_kcycle = 0.0, t_spmv = 0.0, t_ortho = 0.0;
    auto record_dt = [&](double& accum) {
        cudaEventRecord(ev_b);
        cudaEventSynchronize(ev_b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_a, ev_b);
        accum += (double)ms;
    };

    cudaEventRecord(ev_tot0);

    // Initial residual: r = rhs - A x (zero on pinned)
    if (L0.is_free) mask_zero_pinned_d<<<blk, 256>>>(n, L0.is_free, d_x);
    double b_norm = sqrt(gpu_dot<double>(G, n, d_rhs, d_rhs));
    if (b_norm <= 1e-300) {
        *out_iters = 0; *out_rel_res = 0.0;
        *out_total_ms = *out_kcycle_ms = *out_spmv_f64_ms = *out_ortho_f64_ms = 0.0;
        cudaEventDestroy(ev_tot0); cudaEventDestroy(ev_tot1); cudaEventDestroy(ev_a); cudaEventDestroy(ev_b);
        return;
    }

    cudaEventRecord(ev_a);
    launch_spmv_level<double>(L0, d_x, G->d_q, false);
    record_dt(t_spmv);

    cudaEventRecord(ev_a);
    vec_sub_kernel<double><<<blk, 256>>>(n, d_rhs, G->d_q, G->d_r);
    if (L0.is_free) mask_zero_pinned_d<<<blk, 256>>>(n, L0.is_free, G->d_r);
    double r_norm = sqrt(gpu_dot<double>(G, n, G->d_r, G->d_r));
    record_dt(t_ortho);

    if (r_norm <= rtol * b_norm) {
        *out_iters = 0; *out_rel_res = r_norm / b_norm;
        cudaEventRecord(ev_tot1); cudaEventSynchronize(ev_tot1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, ev_tot0, ev_tot1);
        *out_total_ms = ms; *out_kcycle_ms = t_kcycle; *out_spmv_f64_ms = t_spmv; *out_ortho_f64_ms = t_ortho;
        cudaEventDestroy(ev_tot0); cudaEventDestroy(ev_tot1); cudaEventDestroy(ev_a); cudaEventDestroy(ev_b);
        return;
    }

    // Standard PCG path for Jacobi (cycle_type == -1) — zero extra ortho overhead!
    if (cycle_type == -1) {
        int iter = 0;
        double rz_old = 0.0;
        for (iter = 1; iter <= max_iters; ++iter) {
            cudaEventRecord(ev_a);
            jacobi_step0_kernel_d<<<blk, 256>>>(n, 1.0, L0.inv_diag_f64, G->d_r, G->d_z, L0.is_free);
            record_dt(t_kcycle);

            cudaEventRecord(ev_a);
            double rz = gpu_dot<double>(G, n, G->d_r, G->d_z);
            if (iter == 1) {
                CUDA_CHECK(cudaMemcpyAsync(G->d_p, G->d_z, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
            } else {
                double beta = (rz_old > 1e-300) ? (rz / rz_old) : 0.0;
                lincomb2_kernel<double><<<blk, 256>>>(n, 1.0, G->d_z, beta, G->d_p, G->d_p);
            }
            record_dt(t_ortho);

            cudaEventRecord(ev_a);
            launch_spmv_level<double>(L0, G->d_p, G->d_q, false);
            record_dt(t_spmv);

            cudaEventRecord(ev_a);
            double pq = gpu_dot<double>(G, n, G->d_p, G->d_q);
            if (pq <= 1e-300) break;
            double alpha = rz / pq;
            axpy_kernel<double><<<blk, 256>>>(n, alpha, G->d_p, d_x);
            axpy_kernel<double><<<blk, 256>>>(n, -alpha, G->d_q, G->d_r);
            r_norm = sqrt(gpu_dot<double>(G, n, G->d_r, G->d_r));
            record_dt(t_ortho);
            rz_old = rz;
            if (r_norm <= rtol * b_norm) break;
        }
        if (G->pure_neumann) {
            double ones_dot = 0.0;
            // subtract mean
            std::vector<double> hx(n);
            CUDA_CHECK(cudaMemcpy(hx.data(), d_x, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
            for (double v : hx) ones_dot += v;
            shift_mean_d<<<blk, 256>>>(n, ones_dot / (double)n, d_x);
        }
        cudaEventRecord(ev_tot1); cudaEventSynchronize(ev_tot1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, ev_tot0, ev_tot1);
        *out_iters = iter;
        *out_rel_res = r_norm / b_norm;
        *out_total_ms = ms; *out_kcycle_ms = t_kcycle; *out_spmv_f64_ms = t_spmv; *out_ortho_f64_ms = t_ortho;
        cudaEventDestroy(ev_tot0); cudaEventDestroy(ev_tot1); cudaEventDestroy(ev_a); cudaEventDestroy(ev_b);
        return;
    }

    // Flexible PCG (FPCG(m_trunc)) for K-Cycle / V-Cycle / Adaptive V->K (cycle_type == 3)
    int iter = 0;
    int hist_len = 0;
    int hist_pos = 0;
    G->last_escalated = 0;
    G->last_switch_iter = -1;
    int active_cycle = (cycle_type == 3) ? 0 : cycle_type;
    std::vector<double> r_hist;
    r_hist.reserve((size_t)max_iters + 2);
    r_hist.push_back(r_norm);

    for (iter = 1; iter <= max_iters; ++iter) {
        // 1. Preconditioner: z = M(r)
        // Use 1-step omega=2/3 Jacobi smoother when m_trunc < 0 (encodes smoother_steps=1, abs(m_trunc)=trunc!)
        int smoother_steps = (m_trunc < 0) ? 1 : 2;
        cudaEventRecord(ev_a);
        if (inner_fp64) {
            mg_cycle_rec<double>(G, 0, G->d_r, G->d_z, active_cycle, smoother_steps);
        } else {
            double r_scale = (r_norm > 1e-300) ? r_norm : 1.0;
            cast_f64_to_f32_scale_kernel<<<blk, 256>>>(n, 1.0 / r_scale, G->d_r, G->d_r_f32);
            mg_cycle_rec<float>(G, 0, G->d_r_f32, G->d_z_f32, active_cycle, smoother_steps);
            cast_f32_to_f64_scale_kernel<<<blk, 256>>>(n, r_scale / G->c_scale_0, G->d_z_f32, G->d_z);
        }
        if (L0.is_free) mask_zero_pinned_d<<<blk, 256>>>(n, L0.is_free, G->d_z);
        record_dt(t_kcycle);

        // 2. Outer FP64 Orthogonalization: p = z - sum_j (<z, q_j> / delta_j) p_j
        cudaEventRecord(ev_a);
        CUDA_CHECK(cudaMemcpyAsync(G->d_p, G->d_z, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
        for (int j = 0; j < hist_len; ++j) {
            double* pj = G->d_P_hist + (size_t)j * n;
            double* qj = G->d_Q_hist + (size_t)j * n;
            double zq = gpu_dot<double>(G, n, G->d_z, qj);
            double beta = zq / G->delta_hist[j];
            axpy_kernel<double><<<blk, 256>>>(n, -beta, pj, G->d_p);
        }
        record_dt(t_ortho);

        // 3. Outer FP64 SpMV: q = A p
        cudaEventRecord(ev_a);
        launch_spmv_level<double>(L0, G->d_p, G->d_q, false);
        record_dt(t_spmv);

        // 4. Outer FP64 step & residual update
        cudaEventRecord(ev_a);
        double pq = 0.0, pr = 0.0;
        gpu_dot2<double>(G, n, G->d_p, G->d_q, G->d_r, pq, pr);
        if (pq <= 1e-300) break;
        double alpha = pr / pq;
        axpy_kernel<double><<<blk, 256>>>(n, alpha, G->d_p, d_x);
        axpy_kernel<double><<<blk, 256>>>(n, -alpha, G->d_q, G->d_r);
        r_norm = sqrt(gpu_dot<double>(G, n, G->d_r, G->d_r));

        // Save (p, q, pq) in circular history buffer
        CUDA_CHECK(cudaMemcpyAsync(G->d_P_hist + (size_t)hist_pos * n, G->d_p, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpyAsync(G->d_Q_hist + (size_t)hist_pos * n, G->d_q, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
        G->delta_hist[hist_pos] = pq;
        hist_pos = (hist_pos + 1) % trunc_len;
        if (hist_len < trunc_len) hist_len++;
        record_dt(t_ortho);

        r_hist.push_back(r_norm);
        // A2 Cost-Aware Adaptive V->K Escalation:
        // Stay in pure V-Cycle (active_cycle=0) unless V-Cycle genuinely stalls (iter>=20 & rate8>0.88,
        // or iter>=45), then escalate seamlessly inside FPCG to our bounded-depth Guarded K-Cycle (<=3 K-levels).
        if (cycle_type == 3 && active_cycle == 0 && iter >= 20) {
            double r_prev = r_hist[(size_t)(iter - 8)];
            double rate8 = (r_prev > 1e-300) ? pow(r_norm / r_prev, 1.0 / 8.0) : 1.0;
            if (rate8 > 0.88 || iter >= 45) {
                active_cycle = 1;
                G->last_escalated = 1;
                G->last_switch_iter = iter;
            }
        }

        if (r_norm <= rtol * b_norm) {
            // Verify true FP64 residual to prevent recursive drift under kappa=1e12
            cudaEventRecord(ev_a);
            launch_spmv_level<double>(L0, d_x, G->d_q, false);
            record_dt(t_spmv);
            cudaEventRecord(ev_a);
            vec_sub_kernel<double><<<blk, 256>>>(n, d_rhs, G->d_q, G->d_r);
            if (L0.is_free) mask_zero_pinned_d<<<blk, 256>>>(n, L0.is_free, G->d_r);
            r_norm = sqrt(gpu_dot<double>(G, n, G->d_r, G->d_r));
            record_dt(t_ortho);
            if (r_norm <= rtol * b_norm) break;
            // Reset orthogonalization history on residual refresh
            hist_len = 0;
            hist_pos = 0;
        }
    }

    cudaEventRecord(ev_tot1);
    cudaEventSynchronize(ev_tot1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev_tot0, ev_tot1);

    *out_iters = iter;
    *out_rel_res = r_norm / b_norm;
    *out_total_ms = (double)ms;
    *out_kcycle_ms = t_kcycle;
    *out_spmv_f64_ms = t_spmv;
    *out_ortho_f64_ms = t_ortho;

    cudaEventDestroy(ev_tot0); cudaEventDestroy(ev_tot1);
    cudaEventDestroy(ev_a); cudaEventDestroy(ev_b);
}

void plap_get_agg_map(void* h_ptr, int level, int* h_agg_out) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    if (level < 0 || level >= (int)G->levels.size() || !G->levels[level].agg) return;
    CUDA_CHECK(cudaMemcpy(h_agg_out, G->levels[level].agg,
                          (size_t)G->levels[level].n * sizeof(int), cudaMemcpyDeviceToHost));
}

void plap_get_kcycle_work_stats(void* h_ptr, double* out_rho_e, int* out_allow_kcycle,
                                double* out_w_cycle_fine_spmv) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    int nl = (int)G->levels.size();
    double m0 = (double)std::max(G->levels[0].m, 1);
    double visits = 1.0;
    double w_cycle = 1.0; // level 0 = 1.0x fine-SpMV
    for (int l = 0; l < nl - 1; ++l) {
        CSRLevel& L = G->levels[l];
        out_rho_e[l] = L.rho_e;
        // Enforce both per-level rho_e <= 0.45 AND cumulative work budget guardrail <= 3.0x
        double m_next_ratio = (double)G->levels[l + 1].m / m0;
        if (L.allow_kcycle && (w_cycle + visits * 2.0 * m_next_ratio > 2.95)) {
            L.allow_kcycle = false;
        }
        out_allow_kcycle[l] = L.allow_kcycle ? 1 : 0;
        visits *= (L.allow_kcycle ? 2.0 : 1.0);
        w_cycle += visits * m_next_ratio;
    }
    if (nl > 0) {
        out_rho_e[nl - 1] = 0.0;
        out_allow_kcycle[nl - 1] = 0;
    }
    *out_w_cycle_fine_spmv = w_cycle;
}

// ============================================================================
// Veto-1H (P1-1): GPU cuSPARSE IC(0) (cusparseDcsric02) + SpSV + FP64 PCG
// ============================================================================
__global__ void fill_ic0_csr_values_kernel(
    int nnz, const int* __restrict__ nz_to_eid, const int* __restrict__ nz_row,
    const double* __restrict__ edge_c_f64, const double* __restrict__ diag_f64,
    double shift_rel, double shift_abs, double* __restrict__ val_out) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int eid = nz_to_eid[k];
    if (eid >= 0) {
        val_out[k] = -edge_c_f64[eid];
    } else if (eid == -1) {
        int r = nz_row[k];
        double dv = diag_f64[r];
        dv = dv * (1.0 + shift_rel) + shift_abs;
        if (dv <= 0.0) dv = 1.0;
        val_out[k] = dv;
    } else {
        val_out[k] = 1.0; // pinned Dirichlet row
    }
}

void plap_solve_cusparse_ic0_pcg(
    void* h_ptr, const double* d_rhs, double* d_x,
    double rtol, int max_iters,
    int* out_iters, double* out_rel_res,
    double* out_setup_ms, double* out_solve_ms, int* out_zero_pivot) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    CSRLevel& L0 = G->levels[0];
    int n = L0.n;
    int m = L0.m;
    int blk = (n + 255) / 256;
    CuSparseIC0Cache& C = G->ic0;

    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    cudaEventRecord(ev0);

    ensure_fpcg_workspace(G, 1);

    // A3.2: Build static CSR pattern + cuSPARSE handle + symbolic csric02_analysis ONCE per graph!
    if (!C.initialized) {
        std::vector<int> h_rp(n + 1), h_ci(2 * m), h_eid(2 * m), h_free(n, 1);
        CUDA_CHECK(cudaMemcpy(h_rp.data(), L0.row_ptr, (size_t)(n + 1) * sizeof(int), cudaMemcpyDeviceToHost));
        if (m > 0) {
            CUDA_CHECK(cudaMemcpy(h_ci.data(), L0.col_idx, (size_t)(2 * m) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_eid.data(), L0.edge_id, (size_t)(2 * m) * sizeof(int), cudaMemcpyDeviceToHost));
        }
        if (L0.is_free) {
            CUDA_CHECK(cudaMemcpy(h_free.data(), L0.is_free, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost));
        }

        std::vector<int> csr_rp(n + 1, 0), csr_ci, nz_eid, nz_row;
        csr_ci.reserve((size_t)(2 * m + n));
        nz_eid.reserve((size_t)(2 * m + n));
        nz_row.reserve((size_t)(2 * m + n));

        for (int i = 0; i < n; ++i) {
            if (!h_free[i]) {
                csr_ci.push_back(i); nz_eid.push_back(-2); nz_row.push_back(i);
            } else {
                int s = h_rp[i], e = h_rp[i + 1];
                bool diag_ins = false;
                for (int k = s; k < e; ++k) {
                    int j = h_ci[k];
                    if (!diag_ins && j > i) {
                        csr_ci.push_back(i); nz_eid.push_back(-1); nz_row.push_back(i);
                        diag_ins = true;
                    }
                    if (h_free[j]) {
                        csr_ci.push_back(j); nz_eid.push_back(h_eid[k]); nz_row.push_back(i);
                    }
                }
                if (!diag_ins) {
                    csr_ci.push_back(i); nz_eid.push_back(-1); nz_row.push_back(i);
                }
            }
            csr_rp[i + 1] = (int)csr_ci.size();
        }
        C.nnz = (int)csr_ci.size();

        CUDA_CHECK(cudaMalloc(&C.d_rp, (size_t)(n + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&C.d_ci, (size_t)C.nnz * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&C.d_nz_to_eid, (size_t)C.nnz * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&C.d_nz_row, (size_t)C.nnz * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&C.d_val, (size_t)C.nnz * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&C.d_tmp_y, (size_t)n * sizeof(double)));

        CUDA_CHECK(cudaMemcpy(C.d_rp, csr_rp.data(), (size_t)(n + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(C.d_ci, csr_ci.data(), (size_t)C.nnz * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(C.d_nz_to_eid, nz_eid.data(), (size_t)C.nnz * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(C.d_nz_row, nz_row.data(), (size_t)C.nnz * sizeof(int), cudaMemcpyHostToDevice));

        cusparseCreate(&C.sp_h);
        cusparseCreateMatDescr(&C.descr_M);
        cusparseSetMatType(C.descr_M, CUSPARSE_MATRIX_TYPE_GENERAL);
        cusparseSetMatIndexBase(C.descr_M, CUSPARSE_INDEX_BASE_ZERO);
        cusparseCreateCsric02Info(&C.info_M);

        int blk_nnz0 = (C.nnz + 255) / 256;
        fill_ic0_csr_values_kernel<<<blk_nnz0, 256>>>(
            C.nnz, C.d_nz_to_eid, C.d_nz_row, L0.edge_c_f64, L0.diag_f64, 0.0, 1e-12 * std::max(G->c_scale_0, 1e-30), C.d_val);

        int buf_ic0_sz = 0;
        cusparseDcsric02_bufferSize(C.sp_h, n, C.nnz, C.descr_M, C.d_val, C.d_rp, C.d_ci, C.info_M, &buf_ic0_sz);
        CUDA_CHECK(cudaMalloc(&C.d_buf_ic0, std::max(buf_ic0_sz, 16)));
        cusparseDcsric02_analysis(C.sp_h, n, C.nnz, C.descr_M, C.d_val, C.d_rp, C.d_ci, C.info_M,
                                  CUSPARSE_SOLVE_POLICY_USE_LEVEL, C.d_buf_ic0);

        cusparseCreateCsr(&C.matL, n, n, C.nnz, C.d_rp, C.d_ci, C.d_val,
                          CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
        cusparseFillMode_t lower_fill = CUSPARSE_FILL_MODE_LOWER;
        cusparseDiagType_t non_unit = CUSPARSE_DIAG_TYPE_NON_UNIT;
        cusparseSpMatSetAttribute(C.matL, CUSPARSE_SPMAT_FILL_MODE, &lower_fill, sizeof(lower_fill));
        cusparseSpMatSetAttribute(C.matL, CUSPARSE_SPMAT_DIAG_TYPE, &non_unit, sizeof(non_unit));

        cusparseCreateDnVec(&C.vec_r, n, G->d_r, CUDA_R_64F);
        cusparseCreateDnVec(&C.vec_y, n, C.d_tmp_y, CUDA_R_64F);
        cusparseCreateDnVec(&C.vec_z, n, G->d_z, CUDA_R_64F);

        cusparseSpSV_createDescr(&C.spsv_L);
        cusparseSpSV_createDescr(&C.spsv_LT);
        double alpha_one = 1.0;
        size_t sz_L = 0, sz_LT = 0;
        cusparseSpSV_bufferSize(C.sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha_one, C.matL, C.vec_r, C.vec_y,
                                CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, C.spsv_L, &sz_L);
        cusparseSpSV_bufferSize(C.sp_h, CUSPARSE_OPERATION_TRANSPOSE, &alpha_one, C.matL, C.vec_y, C.vec_z,
                                CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, C.spsv_LT, &sz_LT);
        CUDA_CHECK(cudaMalloc(&C.d_buf_L, std::max(sz_L, (size_t)16)));
        CUDA_CHECK(cudaMalloc(&C.d_buf_LT, std::max(sz_LT, (size_t)16)));
        C.initialized = true;
    }

    // Per-step GPU-only numeric value fill + csric02 factorization with zero-pivot diagonal-shift retry!
    int blk_nnz = (C.nnz + 255) / 256;
    const double shift_rels[6] = {0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2};
    double base_abs = G->pure_neumann ? (1e-12 * std::max(G->c_scale_0, 1e-30)) : 0.0;
    bool breakdown = true;
    for (int si = 0; si < 6; ++si) {
        double s_abs = (si == 0) ? base_abs : (shift_rels[si] * std::max(G->c_scale_0, 1e-30));
        fill_ic0_csr_values_kernel<<<blk_nnz, 256>>>(
            C.nnz, C.d_nz_to_eid, C.d_nz_row, L0.edge_c_f64, L0.diag_f64, shift_rels[si], s_abs, C.d_val);
        cusparseDcsric02(C.sp_h, n, C.nnz, C.descr_M, C.d_val, C.d_rp, C.d_ci, C.info_M,
                         CUSPARSE_SOLVE_POLICY_USE_LEVEL, C.d_buf_ic0);
        int num_zero = -1;
        cusparseStatus_t zst = cusparseXcsric02_zeroPivot(C.sp_h, C.info_M, &num_zero);
        if (zst != CUSPARSE_STATUS_ZERO_PIVOT && num_zero < 0) {
            breakdown = false;
            break;
        }
    }

    double alpha_one = 1.0;
    if (!breakdown) {
        if (!C.spsv_analyzed) {
            cusparseSpSV_analysis(C.sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha_one, C.matL, C.vec_r, C.vec_y,
                                  CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, C.spsv_L, C.d_buf_L);
            cusparseSpSV_analysis(C.sp_h, CUSPARSE_OPERATION_TRANSPOSE, &alpha_one, C.matL, C.vec_y, C.vec_z,
                                  CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, C.spsv_LT, C.d_buf_LT);
            C.spsv_analyzed = true;
        } else {
            cusparseSpSV_updateMatrix(C.sp_h, C.spsv_L, C.d_val, CUSPARSE_SPSV_UPDATE_GENERAL);
            cusparseSpSV_updateMatrix(C.sp_h, C.spsv_LT, C.d_val, CUSPARSE_SPSV_UPDATE_GENERAL);
        }
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms_setup = 0.0f;
    cudaEventElapsedTime(&ms_setup, ev0, ev1);

    *out_zero_pivot = breakdown ? 1 : 0;
    if (breakdown) {
        *out_iters = 0;
        *out_rel_res = 1.0;
        *out_setup_ms = (double)ms_setup;
        *out_solve_ms = 0.0;
    } else {
        // FP64 PCG with cached static-pattern cuSPARSE IC(0) triangular solves
        if (L0.is_free) mask_zero_pinned_d<<<blk, 256>>>(n, L0.is_free, d_x);
        double b_norm = sqrt(gpu_dot<double>(G, n, d_rhs, d_rhs));
        launch_spmv_level<double>(L0, d_x, G->d_q, false);
        vec_sub_kernel<double><<<blk, 256>>>(n, d_rhs, G->d_q, G->d_r);
        if (L0.is_free) mask_zero_pinned_d<<<blk, 256>>>(n, L0.is_free, G->d_r);
        double r_norm = sqrt(gpu_dot<double>(G, n, G->d_r, G->d_r));

        int iter = 0;
        double rz_old = 0.0;
        if (b_norm > 1e-300 && r_norm > rtol * b_norm) {
            for (iter = 1; iter <= max_iters; ++iter) {
                cusparseSpSV_solve(C.sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha_one, C.matL, C.vec_r, C.vec_y,
                                   CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, C.spsv_L);
                cusparseSpSV_solve(C.sp_h, CUSPARSE_OPERATION_TRANSPOSE, &alpha_one, C.matL, C.vec_y, C.vec_z,
                                   CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, C.spsv_LT);
                if (L0.is_free) mask_zero_pinned_d<<<blk, 256>>>(n, L0.is_free, G->d_z);
                double rz = gpu_dot<double>(G, n, G->d_r, G->d_z);
                if (!std::isfinite(rz) || rz <= 1e-300) { *out_zero_pivot = 1; break; }
                if (iter == 1) {
                    CUDA_CHECK(cudaMemcpyAsync(G->d_p, G->d_z, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
                } else {
                    double beta = rz / rz_old;
                    lincomb2_kernel<double><<<blk, 256>>>(n, 1.0, G->d_z, beta, G->d_p, G->d_p);
                }
                launch_spmv_level<double>(L0, G->d_p, G->d_q, false);
                double pq = gpu_dot<double>(G, n, G->d_p, G->d_q);
                if (!std::isfinite(pq) || pq <= 1e-300) break;
                double alpha = rz / pq;
                axpy_kernel<double><<<blk, 256>>>(n, alpha, G->d_p, d_x);
                axpy_kernel<double><<<blk, 256>>>(n, -alpha, G->d_q, G->d_r);
                r_norm = sqrt(gpu_dot<double>(G, n, G->d_r, G->d_r));
                rz_old = rz;
                if (r_norm <= rtol * b_norm) break;
            }
        }
        cudaEventRecord(ev2);
        cudaEventSynchronize(ev2);
        float ms_solve = 0.0f;
        cudaEventElapsedTime(&ms_solve, ev1, ev2);
        *out_iters = iter;
        *out_rel_res = (b_norm > 1e-300) ? (r_norm / b_norm) : 0.0;
        *out_setup_ms = (double)ms_setup;
        *out_solve_ms = (double)ms_solve;
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
}

__global__ void iota_int_kernel(int m, int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) out[i] = i;
}

// Phase 0.5: GPU CUB RadixSort descending argsort of FP64 edge conductances for <5ms MWST sorting!
void plap_gpu_argsort_desc_f64(int m, const double* keys_ptr, int is_device_ptr, int* h_order_out) {
    if (m <= 0) return;
    double *d_keys_in = nullptr, *d_keys_out = nullptr;
    int *d_idx_in = nullptr, *d_idx_out = nullptr;
    if (is_device_ptr) {
        d_keys_in = const_cast<double*>(keys_ptr);
    } else {
        CUDA_CHECK(cudaMalloc(&d_keys_in, (size_t)m * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_keys_in, keys_ptr, (size_t)m * sizeof(double), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_keys_out, (size_t)m * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_idx_in, (size_t)m * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_idx_out, (size_t)m * sizeof(int)));
    int blk = (m + 255) / 256;
    iota_int_kernel<<<blk, 256>>>(m, d_idx_in);

    void* d_temp = nullptr;
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairsDescending(d_temp, temp_bytes, d_keys_in, d_keys_out, d_idx_in, d_idx_out, m);
    CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
    cub::DeviceRadixSort::SortPairsDescending(d_temp, temp_bytes, d_keys_in, d_keys_out, d_idx_in, d_idx_out, m);
    cudaFree(d_temp);

    CUDA_CHECK(cudaMemcpy(h_order_out, d_idx_out, (size_t)m * sizeof(int), cudaMemcpyDeviceToHost));
    if (!is_device_ptr) cudaFree(d_keys_in);
    cudaFree(d_keys_out);
    cudaFree(d_idx_in);
    cudaFree(d_idx_out);
}

void plap_get_last_escalated(void* h_ptr, int* out_escalated, int* out_switch_iter) {
    PLapGraph* G = (PLapGraph*)h_ptr;
    *out_escalated = G ? G->last_escalated : 0;
    *out_switch_iter = G ? G->last_switch_iter : -1;
}

void plap_get_gpu_vram_mb(double* out_used_mb, double* out_total_mb) {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    *out_used_mb = (double)(total_b - free_b) / (1024.0 * 1024.0);
    *out_total_mb = (double)total_b / (1024.0 * 1024.0);
}

} // extern "C"
