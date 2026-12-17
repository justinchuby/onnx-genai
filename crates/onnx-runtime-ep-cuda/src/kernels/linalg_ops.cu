#if __has_include(<cuda_fp16.h>) && __has_include(<cuda_bf16.h>)
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define NXRT_HAS_HALF_HEADERS
#endif

using index_t = unsigned long long;

// Fixed-width status record per block (4 x u64 = 32 bytes):
//   [0] = err_code (0 = ok, 1 = non_finite, 2 = singular, 3 = not_spd, 4 = bad_pivot, 5 = did_not_converge)
//   [1] = batch index (first failing batch encountered by this block)
//   [2] = aux0 (row / pivot / leading_minor / piv_idx / block_start)
//   [3] = aux1 (col / bad_pivot_i32_bits / block_end)
constexpr unsigned long long ERR_OK = 0ull;
constexpr unsigned long long ERR_NON_FINITE = 1ull;
constexpr unsigned long long ERR_SINGULAR = 2ull;
constexpr unsigned long long ERR_NOT_SPD = 3ull;
constexpr unsigned long long ERR_BAD_PIVOT = 4ull;
constexpr unsigned long long ERR_NO_CONVERGE = 5ull;

constexpr unsigned int LINALG_BLOCK_THREADS = 256u;
constexpr unsigned int MAX_BATCH_DIMS = 16u;

struct BatchBroadcast2 {
    unsigned long long dims[MAX_BATCH_DIMS];
    unsigned long long a_strides[MAX_BATCH_DIMS];
    unsigned long long b_strides[MAX_BATCH_DIMS];
    unsigned int rank;
    unsigned int pad;
};

struct BatchBroadcast3 {
    unsigned long long dims[MAX_BATCH_DIMS];
    unsigned long long lu_strides[MAX_BATCH_DIMS];
    unsigned long long piv_strides[MAX_BATCH_DIMS];
    unsigned long long b_strides[MAX_BATCH_DIMS];
    unsigned int rank;
    unsigned int pad;
};

template <typename S>
struct ScalarTraits;

template <>
struct ScalarTraits<float> {
    __device__ static inline float epsilon() { return 1.1920928955078125e-7f; }
    __device__ static inline float min_positive() { return 1.1754943508222875e-38f; }
    __device__ static inline float safe_scale_max() { return 1e15f; }
    __device__ static inline float safe_scale_min() { return 1e-15f; }
    __device__ static inline float bdiag_scale_max() { return 1e35f; }
    __device__ static inline float bdiag_scale_min() { return 1e-35f; }
    __device__ static inline float abs(float x) { return fabsf(x); }
    __device__ static inline float sqrt(float x) { return sqrtf(x); }
    __device__ static inline float hypot(float a, float b) { return hypotf(a, b); }
    __device__ static inline float copysign(float a, float b) { return copysignf(a, b); }
    __device__ static inline float fma(float a, float b, float c) { return fmaf(a, b, c); }
    __device__ static inline float mul_sub_rn(float acc, float a, float b) {
        return __fsub_rn(acc, __fmul_rn(a, b));
    }
    __device__ static inline float max(float a, float b) { return a > b ? a : b; }
    __device__ static inline bool is_finite(float x) { return isfinite(x); }
    __device__ static inline float quiet_nan() { return nanf(""); }
};

template <>
struct ScalarTraits<double> {
    __device__ static inline double epsilon() { return 2.2204460492503131e-16; }
    __device__ static inline double min_positive() { return 2.2250738585072014e-308; }
    __device__ static inline double safe_scale_max() { return 1e140; }
    __device__ static inline double safe_scale_min() { return 1e-140; }
    __device__ static inline double bdiag_scale_max() { return 1e300; }
    __device__ static inline double bdiag_scale_min() { return 1e-300; }
    __device__ static inline double abs(double x) { return fabs(x); }
    __device__ static inline double sqrt(double x) { return ::sqrt(x); }
    __device__ static inline double hypot(double a, double b) { return ::hypot(a, b); }
    __device__ static inline double copysign(double a, double b) { return ::copysign(a, b); }
    __device__ static inline double fma(double a, double b, double c) { return ::fma(a, b, c); }
    __device__ static inline double mul_sub_rn(double acc, double a, double b) {
        return __dsub_rn(acc, __dmul_rn(a, b));
    }
    __device__ static inline double max(double a, double b) { return a > b ? a : b; }
    __device__ static inline bool is_finite(double x) { return isfinite(x); }
    __device__ static inline double quiet_nan() { return nan(""); }
};

template <typename S, typename T>
__device__ inline S load_scalar(T x) {
    return static_cast<S>(x);
}

template <typename T, typename S>
__device__ inline T store_scalar(S x) {
    return static_cast<T>(x);
}

#ifdef NXRT_HAS_HALF_HEADERS
template <>
__device__ inline float load_scalar<float, __half>(__half x) {
    return __half2float(x);
}
template <>
__device__ inline float load_scalar<float, __nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}
template <>
__device__ inline __half store_scalar<__half, float>(float x) {
    return __float2half_rn(x);
}
template <>
__device__ inline __nv_bfloat16 store_scalar<__nv_bfloat16, float>(float x) {
    return __float2bfloat16_rn(x);
}
#endif

__device__ inline void record_block_error(
    unsigned long long* status,
    unsigned long long code,
    unsigned long long batch,
    unsigned long long aux0,
    unsigned long long aux1) {
    if (status == nullptr) return;
    unsigned long long* slot = status + (index_t)blockIdx.x * 4ull;
    if (slot[0] == ERR_OK) {
        slot[0] = code;
        slot[1] = batch;
        slot[2] = aux0;
        slot[3] = aux1;
    }
}

__device__ inline void decode_batch2(
    index_t flat,
    const BatchBroadcast2& desc,
    index_t& a_idx,
    index_t& b_idx) {
    if (desc.rank == 0u) {
        a_idx = flat;
        b_idx = flat;
        return;
    }
    index_t rem = flat;
    a_idx = 0ull;
    b_idx = 0ull;
    for (int i = (int)desc.rank - 1; i >= 0; --i) {
        index_t dim = desc.dims[i];
        index_t coord = rem % dim;
        rem /= dim;
        a_idx += coord * desc.a_strides[i];
        b_idx += coord * desc.b_strides[i];
    }
}

__device__ inline void decode_batch3(
    index_t flat,
    const BatchBroadcast3& desc,
    index_t& lu_idx,
    index_t& piv_idx,
    index_t& b_idx) {
    if (desc.rank == 0u) {
        lu_idx = flat;
        piv_idx = flat;
        b_idx = flat;
        return;
    }
    index_t rem = flat;
    lu_idx = 0ull;
    piv_idx = 0ull;
    b_idx = 0ull;
    for (int i = (int)desc.rank - 1; i >= 0; --i) {
        index_t dim = desc.dims[i];
        index_t coord = rem % dim;
        rem /= dim;
        lu_idx += coord * desc.lu_strides[i];
        piv_idx += coord * desc.piv_strides[i];
        b_idx += coord * desc.b_strides[i];
    }
}

// ─── Shared block reductions ─────────────────────────────────────────────────

template <typename S>
__device__ inline S block_reduce_sum(S val, S* s_buf) {
    const unsigned int lane = threadIdx.x;
    s_buf[lane] = val;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (lane < s) {
            s_buf[lane] += s_buf[lane + s];
        }
        __syncthreads();
    }
    S res = s_buf[0];
    __syncthreads();
    return res;
}

template <typename S>
__device__ inline S block_reduce_max(S val, S* s_buf) {
    const unsigned int lane = threadIdx.x;
    s_buf[lane] = val;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (lane < s) {
            if (s_buf[lane + s] > s_buf[lane]) {
                s_buf[lane] = s_buf[lane + s];
            }
        }
        __syncthreads();
    }
    S res = s_buf[0];
    __syncthreads();
    return res;
}

__device__ inline index_t block_reduce_min_index(index_t val, index_t* s_idx) {
    const unsigned int lane = threadIdx.x;
    s_idx[lane] = val;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (lane < s) {
            if (s_idx[lane + s] < s_idx[lane]) {
                s_idx[lane] = s_idx[lane + s];
            }
        }
        __syncthreads();
    }
    index_t res = s_idx[0];
    __syncthreads();
    return res;
}

// Tie-break: smallest index wins (matching CPU strict `cand > best`).
template <typename S>
__device__ inline index_t block_argmax_abs(S val, index_t idx, S* s_val, index_t* s_idx) {
    const unsigned int lane = threadIdx.x;
    s_val[lane] = val;
    s_idx[lane] = idx;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (lane < s) {
            S v_other = s_val[lane + s];
            index_t i_other = s_idx[lane + s];
            S v_mine = s_val[lane];
            index_t i_mine = s_idx[lane];
            if (v_other > v_mine || (v_other == v_mine && i_other < i_mine)) {
                s_val[lane] = v_other;
                s_idx[lane] = i_other;
            }
        }
        __syncthreads();
    }
    index_t best = s_idx[0];
    __syncthreads();
    return best;
}

// ─── Overflow/underflow-safe math primitives ─────────────────────────────────

template <typename S>
__device__ inline void div_by_scale_block(S* vals, index_t len, S scale) {
    const S inv = S(1) / scale;
    const bool inv_ok = ScalarTraits<S>::is_finite(inv);
    for (index_t i = threadIdx.x; i < len; i += blockDim.x) {
        vals[i] = inv_ok ? (vals[i] * inv) : (vals[i] / scale);
    }
    __syncthreads();
}

// Compute overflow/underflow-safe Householder reflector (beta, tau) for strided
// vector of length `len` at `vec[k * stride]`, writing normalized tail v[1..len]
// back into `vec[k * stride]` for k >= 1 (with implicit v[0] = 1).
// Returns (beta, tau) identically to all threads in the block.
template <typename S>
__device__ inline void householder_vec_block(
    S* vec,
    index_t len,
    index_t stride,
    S* s_buf,
    S& out_beta,
    S& out_tau) {
    if (len <= 1ull) {
        out_beta = len == 1ull ? vec[0] : S(0);
        out_tau = S(0);
        __syncthreads();
        return;
    }
    const unsigned int lane = threadIdx.x;
    const S x0 = vec[0];
    S local_max = S(0);
    int local_nan = 0;
    for (index_t k = lane; k < len; k += blockDim.x) {
        S v = vec[k * stride];
        if (isnan(v)) {
            local_nan = 1;
        } else {
            S av = ScalarTraits<S>::abs(v);
            if (av > local_max) local_max = av;
        }
    }
    if (__syncthreads_or(local_nan)) {
        S qnan = ScalarTraits<S>::quiet_nan();
        for (index_t k = 1ull + lane; k < len; k += blockDim.x) {
            vec[k * stride] = qnan;
        }
        __syncthreads();
        out_beta = qnan;
        out_tau = qnan;
        return;
    }
    S scale = block_reduce_max(local_max, s_buf);
    if (scale == S(0)) {
        out_beta = S(0);
        out_tau = S(0);
        return;
    }
    S inv_scale = S(1) / scale;
    bool inv_ok = ScalarTraits<S>::is_finite(inv_scale);
    S local_sigma = S(0);
    for (index_t k = 1ull + lane; k < len; k += blockDim.x) {
        S v = vec[k * stride];
        S sv = inv_ok ? (v * inv_scale) : (v / scale);
        local_sigma += sv * sv;
    }
    S sigma = block_reduce_sum(local_sigma, s_buf);
    if (sigma == S(0)) {
        out_beta = x0;
        out_tau = S(0);
        return;
    }
    S x0_s = inv_ok ? (x0 * inv_scale) : (x0 / scale);
    S norm_s = ScalarTraits<S>::hypot(x0_s, ScalarTraits<S>::sqrt(sigma));
    S beta_s = -ScalarTraits<S>::copysign(norm_s, x0_s);
    S tau = (beta_s - x0_s) / beta_s;
    S inv_v0_s = S(1) / (x0_s - beta_s);
    if (inv_ok) {
        S factor = inv_scale * inv_v0_s;
        if (ScalarTraits<S>::is_finite(factor)) {
            for (index_t k = 1ull + lane; k < len; k += blockDim.x) {
                vec[k * stride] *= factor;
            }
        } else {
            for (index_t k = 1ull + lane; k < len; k += blockDim.x) {
                vec[k * stride] = (vec[k * stride] * inv_scale) * inv_v0_s;
            }
        }
    } else {
        for (index_t k = 1ull + lane; k < len; k += blockDim.x) {
            vec[k * stride] = (vec[k * stride] / scale) * inv_v0_s;
        }
    }
    __syncthreads();
    out_beta = beta_s * scale;
    out_tau = tau;
}

// Apply Householder reflector (I - tau * [1; v_tail] * [1; v_tail]^T) to a single
// strided vector `y[0..len]` using vector-local scaling so extreme magnitudes in
// one column/row cannot overflow or underflow independent columns/rows.
template <typename S>
__device__ inline void apply_householder_vec_scaled(
    const S* v_tail,
    index_t v_stride,
    S* y,
    index_t y_stride,
    index_t len,
    S tau) {
    S y_max = S(0);
    bool nonfinite = isnan(tau) || !ScalarTraits<S>::is_finite(tau);
    if (!nonfinite) {
        for (index_t k = 0ull; k < len; ++k) {
            S val = y[k * y_stride];
            if (!ScalarTraits<S>::is_finite(val)) {
                nonfinite = true;
                break;
            }
            S av = ScalarTraits<S>::abs(val);
            if (av > y_max) y_max = av;
        }
    }
    if (nonfinite) {
        S dot = y[0];
        for (index_t k = 1ull; k < len; ++k) {
            dot = ScalarTraits<S>::fma(v_tail[(k - 1ull) * v_stride], y[k * y_stride], dot);
        }
        S w = tau * dot;
        y[0] -= w;
        for (index_t k = 1ull; k < len; ++k) {
            y[k * y_stride] -= w * v_tail[(k - 1ull) * v_stride];
        }
        return;
    }
    if (y_max == S(0)) return;
    bool need_scale = y_max > ScalarTraits<S>::safe_scale_max()
                      || y_max < ScalarTraits<S>::safe_scale_min();
    if (!need_scale) {
        S dot = y[0];
        for (index_t k = 1ull; k < len; ++k) {
            dot = ScalarTraits<S>::fma(v_tail[(k - 1ull) * v_stride], y[k * y_stride], dot);
        }
        S w = tau * dot;
        y[0] -= w;
        for (index_t k = 1ull; k < len; ++k) {
            y[k * y_stride] -= w * v_tail[(k - 1ull) * v_stride];
        }
    } else {
        S inv = S(1) / y_max;
        bool inv_ok = ScalarTraits<S>::is_finite(inv);
        S y0_s = inv_ok ? (y[0] * inv) : (y[0] / y_max);
        S dot_s = y0_s;
        for (index_t k = 1ull; k < len; ++k) {
            S yk = y[k * y_stride];
            S yk_s = inv_ok ? (yk * inv) : (yk / y_max);
            dot_s = ScalarTraits<S>::fma(v_tail[(k - 1ull) * v_stride], yk_s, dot_s);
        }
        S w_s = tau * dot_s;
        S w = w_s * y_max;
        if (ScalarTraits<S>::is_finite(w)) {
            // Apply correction to original entries without normalizing/rescaling them,
            // preserving small entries on coordinates with zero or small reflector weight.
            y[0] -= w;
            for (index_t k = 1ull; k < len; ++k) {
                S vk = v_tail[(k - 1ull) * v_stride];
                if (vk != S(0)) {
                    y[k * y_stride] -= w * vk;
                }
            }
        } else {
            y[0] = (y0_s - w_s) * y_max;
            for (index_t k = 1ull; k < len; ++k) {
                S vk = v_tail[(k - 1ull) * v_stride];
                if (vk != S(0)) {
                    S yk = y[k * y_stride];
                    S yk_s = inv_ok ? (yk * inv) : (yk / y_max);
                    y[k * y_stride] = (yk_s - w_s * vk) * y_max;
                }
            }
        }
    }
}

template <typename S>
__device__ inline void givens(S f, S g, S& c, S& s, S& r) {
    if (g == S(0)) {
        c = S(1);
        s = S(0);
        r = f;
    } else if (f == S(0)) {
        c = S(0);
        s = ScalarTraits<S>::copysign(S(1), g);
        r = ScalarTraits<S>::abs(g);
    } else {
        S h = ScalarTraits<S>::hypot(f, g);
        S r_signed = ScalarTraits<S>::copysign(h, f);
        c = f / r_signed;
        s = g / r_signed;
        r = r_signed;
    }
}

template <typename S>
__device__ inline void apply_givens_rows_block(
    S* mat,
    index_t width,
    index_t r0,
    index_t r1,
    S c,
    S s) {
    S* row0 = mat + r0 * width;
    S* row1 = mat + r1 * width;
    for (index_t col = threadIdx.x; col < width; col += blockDim.x) {
        S vx = row0[col];
        S vy = row1[col];
        row0[col] = ScalarTraits<S>::fma(c, vx, s * vy);
        row1[col] = ScalarTraits<S>::fma(-s, vx, c * vy);
    }
    __syncthreads();
}

// Smallest singular value of 2x2 upper bidiagonal [[f, g], [0, h]] (LAPACK DLAS2).
template <typename S>
__device__ inline S las2_min(S f, S g, S h) {
    S fa = ScalarTraits<S>::abs(f);
    S ga = ScalarTraits<S>::abs(g);
    S ha = ScalarTraits<S>::abs(h);
    S fhmn = fa < ha ? fa : ha;
    S fhmx = fa < ha ? ha : fa;
    if (fhmn == S(0)) return S(0);
    if (ga < fhmx) {
        S as_ = S(1) + fhmn / fhmx;
        S at = (fhmx - fhmn) / fhmx;
        S au = (ga / fhmx) * (ga / fhmx);
        S c = S(2) / (ScalarTraits<S>::sqrt(as_ * as_ + au) + ScalarTraits<S>::sqrt(at * at + au));
        return fhmn * c;
    } else {
        S au = fhmx / ga;
        if (au == S(0)) {
            return (fhmn * fhmx) / ga;
        }
        S as_ = S(1) + fhmn / fhmx;
        S at = (fhmx - fhmn) / fhmx;
        S c = S(1) / (ScalarTraits<S>::sqrt(S(1) + (as_ * au) * (as_ * au))
                      + ScalarTraits<S>::sqrt(S(1) + (at * au) * (at * au)));
        return (fhmn * c) * au * S(2);
    }
}

// ─── Batched identity helper (zero-area QR/SVD full_matrices) ────────────────

template <typename T, typename S>
__device__ void batched_identity_impl(T* out, index_t batch_count, index_t order) {
    const index_t mat_len = order * order;
    const index_t total = batch_count * mat_len;
    const T zero = store_scalar<T, S>(S(0));
    const T one = store_scalar<T, S>(S(1));
    for (index_t idx = (index_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (index_t)gridDim.x * blockDim.x) {
        index_t rem = idx % mat_len;
        index_t r = rem / order;
        index_t c = rem % order;
        out[idx] = (r == c) ? one : zero;
    }
}

// ─── Op 1: linalg_inv ────────────────────────────────────────────────────────

template <typename T, typename S>
__device__ void linalg_inv_impl(
    const T* a_in,
    T* x_out,
    unsigned long long* status,
    S* lu_pool,
    S* work_pool,
    int* piv_pool,
    int* perm_pool,
    index_t n,
    index_t batch_count) {
    const unsigned int lane = threadIdx.x;
    const index_t mat_len = n * n;
    __shared__ S s_val[LINALG_BLOCK_THREADS];
    __shared__ index_t s_idx[LINALG_BLOCK_THREADS];
    __shared__ int s_singular;

    if (n == 1ull) {
        for (index_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
            if (lane == 0u) {
                S v = load_scalar<S, T>(a_in[b]);
                if (!ScalarTraits<S>::is_finite(v)) {
                    record_block_error(status, ERR_NON_FINITE, b, 0ull, 0ull);
                } else if (v == S(0)) {
                    record_block_error(status, ERR_SINGULAR, b, 0ull, 0ull);
                } else {
                    x_out[b] = store_scalar<T, S>(S(1) / v);
                }
            }
            __syncthreads();
        }
        return;
    }

    S* lu = lu_pool + (index_t)blockIdx.x * mat_len;
    S* work = work_pool + (index_t)blockIdx.x * mat_len;
    int* piv = piv_pool + (index_t)blockIdx.x * n;
    int* perm = perm_pool + (index_t)blockIdx.x * n;

    for (index_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
        const T* src = a_in + b * mat_len;
        T* dst = x_out + b * mat_len;

        // 1. Load and check finiteness.
        index_t bad_idx = mat_len;
        for (index_t i = lane; i < mat_len; i += blockDim.x) {
            S v = load_scalar<S, T>(src[i]);
            lu[i] = v;
            if (!ScalarTraits<S>::is_finite(v) && i < bad_idx) {
                bad_idx = i;
            }
        }
        index_t first_bad = block_reduce_min_index(bad_idx, s_idx);
        if (first_bad < mat_len) {
            if (lane == 0u) {
                record_block_error(status, ERR_NON_FINITE, b, first_bad / n, first_bad % n);
            }
            __syncthreads();
            continue;
        }

        // 2. Partial-pivot LU factorization.
        if (lane == 0u) s_singular = 0;
        __syncthreads();

        for (index_t k = 0ull; k < n; ++k) {
            S local_best = S(-1);
            index_t local_row = n;
            for (index_t r = k + lane; r < n; r += blockDim.x) {
                S cand = ScalarTraits<S>::abs(lu[r * n + k]);
                if (cand > local_best || (cand == local_best && r < local_row)) {
                    local_best = cand;
                    local_row = r;
                }
            }
            index_t best_r = block_argmax_abs(local_best, local_row, s_val, s_idx);
            if (best_r >= n) best_r = k;
            if (lane == 0u) {
                piv[k] = (int)best_r;
                if (lu[best_r * n + k] == S(0)) {
                    s_singular = 1;
                    record_block_error(status, ERR_SINGULAR, b, k, 0ull);
                }
            }
            __syncthreads();
            if (s_singular) break;

            if (best_r != k) {
                for (index_t c = lane; c < n; c += blockDim.x) {
                    S tmp = lu[k * n + c];
                    lu[k * n + c] = lu[best_r * n + c];
                    lu[best_r * n + c] = tmp;
                }
                __syncthreads();
            }

            S diag = lu[k * n + k];
            for (index_t r = k + 1ull + lane; r < n; r += blockDim.x) {
                lu[r * n + k] /= diag;
            }
            __syncthreads();

            index_t rem = n - (k + 1ull);
            index_t rem2 = rem * rem;
            for (index_t idx = lane; idx < rem2; idx += blockDim.x) {
                index_t r = k + 1ull + idx / rem;
                index_t c = k + 1ull + idx % rem;
                S factor = lu[r * n + k];
                if (factor != S(0)) {
                    lu[r * n + c] =
                        ScalarTraits<S>::mul_sub_rn(lu[r * n + c], factor, lu[k * n + c]);
                }
            }
            __syncthreads();
        }
        if (s_singular) continue;

        // 3. Build P @ I in `work`.
        for (index_t i = lane; i < mat_len; i += blockDim.x) {
            work[i] = S(0);
        }
        if (lane == 0u) {
            for (index_t i = 0ull; i < n; ++i) perm[i] = (int)i;
            for (index_t k = 0ull; k < n; ++k) {
                int p = piv[k];
                if (p != (int)k) {
                    int tmp = perm[k];
                    perm[k] = perm[p];
                    perm[p] = tmp;
                }
            }
        }
        __syncthreads();
        for (index_t r = lane; r < n; r += blockDim.x) {
            work[r * n + (index_t)perm[r]] = S(1);
        }
        __syncthreads();

        // 4. Solve L @ Y = P @ I, then U @ X = Y across independent columns.
        for (index_t c = lane; c < n; c += blockDim.x) {
            for (index_t r = 1ull; r < n; ++r) {
                S sum = work[r * n + c];
                for (index_t k = 0ull; k < r; ++k) {
                    S coeff = lu[r * n + k];
                    if (coeff != S(0)) sum -= coeff * work[k * n + c];
                }
                work[r * n + c] = sum;
            }
            for (index_t rr = n; rr > 0ull; --rr) {
                index_t r = rr - 1ull;
                S sum = work[r * n + c];
                for (index_t k = r + 1ull; k < n; ++k) {
                    S coeff = lu[r * n + k];
                    if (coeff != S(0)) sum -= coeff * work[k * n + c];
                }
                work[r * n + c] = sum / lu[r * n + r];
            }
        }
        __syncthreads();

        // 5. Store result.
        for (index_t i = lane; i < mat_len; i += blockDim.x) {
            dst[i] = store_scalar<T, S>(work[i]);
        }
        __syncthreads();
    }
}

// ─── Op 2: linalg_cholesky_ex ────────────────────────────────────────────────

template <typename T, typename S>
__device__ void linalg_cholesky_impl(
    const T* a_in,
    T* l_out,
    int* info_out,
    unsigned long long* status,
    S* work_pool,
    index_t n,
    index_t batch_count,
    unsigned int upper) {
    const unsigned int lane = threadIdx.x;
    const index_t mat_len = n * n;
    __shared__ int s_info;
    __shared__ S s_diag;

    S* a = work_pool + (index_t)blockIdx.x * mat_len;

    for (index_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
        const T* src = a_in + b * mat_len;
        T* dst = l_out + b * mat_len;
        for (index_t i = lane; i < mat_len; i += blockDim.x) {
            a[i] = load_scalar<S, T>(src[i]);
        }
        if (lane == 0u) s_info = 0;
        __syncthreads();

        if (!upper) {
            for (index_t k = 0ull; k < n; ++k) {
                if (lane == 0u) {
                    S diag_val = a[k * n + k];
                    if (!(diag_val > S(0) && ScalarTraits<S>::is_finite(diag_val))) {
                        s_info = (int)(k + 1ull);
                    } else {
                        S d = ScalarTraits<S>::sqrt(diag_val);
                        a[k * n + k] = d;
                        s_diag = d;
                    }
                }
                __syncthreads();
                if (s_info != 0) break;

                S diag = s_diag;
                for (index_t r = k + 1ull + lane; r < n; r += blockDim.x) {
                    a[r * n + k] /= diag;
                }
                __syncthreads();

                index_t rem = n - (k + 1ull);
                index_t rem2 = rem * rem;
                for (index_t idx = lane; idx < rem2; idx += blockDim.x) {
                    index_t rr = idx / rem;
                    index_t cc = idx % rem;
                    if (cc <= rr) {
                        index_t r = k + 1ull + rr;
                        index_t c = k + 1ull + cc;
                        a[r * n + c] =
                            ScalarTraits<S>::mul_sub_rn(a[r * n + c], a[r * n + k], a[c * n + k]);
                    }
                }
                __syncthreads();
            }
            if (s_info == 0) {
                for (index_t idx = lane; idx < mat_len; idx += blockDim.x) {
                    index_t r = idx / n;
                    index_t c = idx % n;
                    if (c > r) a[idx] = S(0);
                }
                __syncthreads();
            }
        } else {
            for (index_t k = 0ull; k < n; ++k) {
                if (lane == 0u) {
                    S diag_val = a[k * n + k];
                    if (!(diag_val > S(0) && ScalarTraits<S>::is_finite(diag_val))) {
                        s_info = (int)(k + 1ull);
                    } else {
                        S d = ScalarTraits<S>::sqrt(diag_val);
                        a[k * n + k] = d;
                        s_diag = d;
                    }
                }
                __syncthreads();
                if (s_info != 0) break;

                S diag = s_diag;
                for (index_t c = k + 1ull + lane; c < n; c += blockDim.x) {
                    a[k * n + c] /= diag;
                }
                __syncthreads();

                index_t rem = n - (k + 1ull);
                index_t rem2 = rem * rem;
                for (index_t idx = lane; idx < rem2; idx += blockDim.x) {
                    index_t rr = idx / rem;
                    index_t cc = idx % rem;
                    if (rr <= cc) {
                        index_t r = k + 1ull + rr;
                        index_t c = k + 1ull + cc;
                        a[r * n + c] =
                            ScalarTraits<S>::mul_sub_rn(a[r * n + c], a[k * n + r], a[k * n + c]);
                    }
                }
                __syncthreads();
            }
            if (s_info == 0) {
                for (index_t idx = lane; idx < mat_len; idx += blockDim.x) {
                    index_t r = idx / n;
                    index_t c = idx % n;
                    if (r > c) a[idx] = S(0);
                }
                __syncthreads();
            }
        }

        for (index_t i = lane; i < mat_len; i += blockDim.x) {
            dst[i] = store_scalar<T, S>(a[i]);
        }
        if (lane == 0u) {
            if (info_out != nullptr) {
                info_out[b] = s_info;
            } else if (s_info != 0) {
                record_block_error(status, ERR_NOT_SPD, b, (unsigned long long)s_info, 0ull);
            }
        }
        __syncthreads();
    }
}

// ─── Op 3: linalg_solve_triangular ───────────────────────────────────────────

template <typename T, typename S>
__device__ void linalg_solve_triangular_impl(
    const T* a_in,
    const T* b_in,
    T* x_out,
    S* x_pool,
    index_t n,
    index_t rhs,
    index_t batch_count,
    unsigned int upper,
    unsigned int left,
    unsigned int unitriangular,
    BatchBroadcast2 desc) {
    const unsigned int lane = threadIdx.x;
    const index_t a_len = n * n;
    const index_t b_len = n * rhs;
    S* x_work = x_pool + (index_t)blockIdx.x * b_len;

    for (index_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
        index_t a_idx, b_idx;
        decode_batch2(b, desc, a_idx, b_idx);
        const T* a_mat = a_in + a_idx * a_len;
        const T* b_mat = b_in + b_idx * b_len;
        T* dst = x_out + b * b_len;

        for (index_t i = lane; i < b_len; i += blockDim.x) {
            x_work[i] = load_scalar<S, T>(b_mat[i]);
        }
        __syncthreads();

        if (left) {
            if (!upper) {
                for (index_t c = lane; c < rhs; c += blockDim.x) {
                    for (index_t r = 0ull; r < n; ++r) {
                        S sum = x_work[r * rhs + c];
                        for (index_t k = 0ull; k < r; ++k) {
                            S coeff = load_scalar<S, T>(a_mat[r * n + k]);
                            if (coeff != S(0)) sum -= coeff * x_work[k * rhs + c];
                        }
                        x_work[r * rhs + c] =
                            unitriangular ? sum : (sum / load_scalar<S, T>(a_mat[r * n + r]));
                    }
                }
            } else {
                for (index_t c = lane; c < rhs; c += blockDim.x) {
                    for (index_t rr = n; rr > 0ull; --rr) {
                        index_t r = rr - 1ull;
                        S sum = x_work[r * rhs + c];
                        for (index_t k = r + 1ull; k < n; ++k) {
                            S coeff = load_scalar<S, T>(a_mat[r * n + k]);
                            if (coeff != S(0)) sum -= coeff * x_work[k * rhs + c];
                        }
                        x_work[r * rhs + c] =
                            unitriangular ? sum : (sum / load_scalar<S, T>(a_mat[r * n + r]));
                    }
                }
            }
        } else {
            if (!upper) {
                for (index_t r = lane; r < rhs; r += blockDim.x) {
                    for (index_t cc = n; cc > 0ull; --cc) {
                        index_t c = cc - 1ull;
                        S sum = x_work[r * n + c];
                        for (index_t k = c + 1ull; k < n; ++k) {
                            S coeff = load_scalar<S, T>(a_mat[k * n + c]);
                            if (coeff != S(0)) sum -= x_work[r * n + k] * coeff;
                        }
                        x_work[r * n + c] =
                            unitriangular ? sum : (sum / load_scalar<S, T>(a_mat[c * n + c]));
                    }
                }
            } else {
                for (index_t r = lane; r < rhs; r += blockDim.x) {
                    for (index_t c = 0ull; c < n; ++c) {
                        S sum = x_work[r * n + c];
                        for (index_t k = 0ull; k < c; ++k) {
                            S coeff = load_scalar<S, T>(a_mat[k * n + c]);
                            if (coeff != S(0)) sum -= x_work[r * n + k] * coeff;
                        }
                        x_work[r * n + c] =
                            unitriangular ? sum : (sum / load_scalar<S, T>(a_mat[c * n + c]));
                    }
                }
            }
        }
        __syncthreads();

        for (index_t i = lane; i < b_len; i += blockDim.x) {
            dst[i] = store_scalar<T, S>(x_work[i]);
        }
        __syncthreads();
    }
}

// ─── Op 4: linalg_lu_factor_ex ───────────────────────────────────────────────

template <typename T, typename S>
__device__ void linalg_lu_factor_impl(
    const T* a_in,
    T* lu_out,
    int* piv_out,
    int* info_out,
    unsigned long long* status,
    S* lu_pool,
    index_t m,
    index_t n,
    index_t batch_count,
    unsigned int do_pivot) {
    const unsigned int lane = threadIdx.x;
    const index_t mat_len = m * n;
    const index_t k_min = m < n ? m : n;
    __shared__ S s_val[LINALG_BLOCK_THREADS];
    __shared__ index_t s_idx[LINALG_BLOCK_THREADS];
    __shared__ int s_info;

    S* lu = lu_pool + (index_t)blockIdx.x * mat_len;

    for (index_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
        const T* src = a_in + b * mat_len;
        T* dst = lu_out + b * mat_len;
        int* pivs = piv_out + b * k_min;

        for (index_t i = lane; i < mat_len; i += blockDim.x) {
            lu[i] = load_scalar<S, T>(src[i]);
        }
        if (lane == 0u) s_info = 0;
        __syncthreads();

        for (index_t col = 0ull; col < k_min; ++col) {
            index_t best_r = col;
            if (do_pivot) {
                S local_best = S(-1);
                index_t local_row = m;
                for (index_t r = col + lane; r < m; r += blockDim.x) {
                    S cand = ScalarTraits<S>::abs(lu[r * n + col]);
                    if (cand > local_best || (cand == local_best && r < local_row)) {
                        local_best = cand;
                        local_row = r;
                    }
                }
                best_r = block_argmax_abs(local_best, local_row, s_val, s_idx);
                if (best_r >= m) best_r = col;
            }
            if (lane == 0u) {
                pivs[col] = (int)(best_r + 1ull);
            }
            if (best_r != col) {
                for (index_t c = lane; c < n; c += blockDim.x) {
                    S tmp = lu[col * n + c];
                    lu[col * n + c] = lu[best_r * n + c];
                    lu[best_r * n + c] = tmp;
                }
            }
            __syncthreads();

            S diag = lu[col * n + col];
            if (diag == S(0)) {
                if (lane == 0u && s_info == 0) {
                    s_info = (int)(col + 1ull);
                }
                __syncthreads();
                continue;
            }

            for (index_t r = col + 1ull + lane; r < m; r += blockDim.x) {
                lu[r * n + col] /= diag;
            }
            __syncthreads();

            index_t rem_r = m - (col + 1ull);
            index_t rem_c = n - (col + 1ull);
            index_t rem_total = rem_r * rem_c;
            for (index_t idx = lane; idx < rem_total; idx += blockDim.x) {
                index_t r = col + 1ull + idx / rem_c;
                index_t c = col + 1ull + idx % rem_c;
                S factor = lu[r * n + col];
                if (factor != S(0)) {
                    lu[r * n + c] =
                        ScalarTraits<S>::mul_sub_rn(lu[r * n + c], factor, lu[col * n + c]);
                }
            }
            __syncthreads();
        }

        for (index_t i = lane; i < mat_len; i += blockDim.x) {
            dst[i] = store_scalar<T, S>(lu[i]);
        }
        if (lane == 0u) {
            if (info_out != nullptr) {
                info_out[b] = s_info;
            } else if (s_info != 0) {
                record_block_error(status, ERR_SINGULAR, b, (unsigned long long)s_info, 0ull);
            }
        }
        __syncthreads();
    }
}

// ─── Op 5: linalg_lu_solve ───────────────────────────────────────────────────

template <typename T, typename S>
__device__ void linalg_lu_solve_impl(
    const T* lu_in,
    const int* piv_in,
    const T* b_in,
    T* x_out,
    unsigned long long* status,
    S* x_pool,
    index_t n,
    index_t rhs,
    index_t batch_count,
    unsigned int left,
    unsigned int adjoint,
    BatchBroadcast3 desc) {
    const unsigned int lane = threadIdx.x;
    const index_t lu_len = n * n;
    const index_t b_len = n * rhs;
    __shared__ index_t s_idx[LINALG_BLOCK_THREADS];

    S* x_work = x_pool + (index_t)blockIdx.x * b_len;

    for (index_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
        index_t lu_idx, piv_idx, b_idx;
        decode_batch3(b, desc, lu_idx, piv_idx, b_idx);
        const T* lu = lu_in + lu_idx * lu_len;
        const int* piv = piv_in + piv_idx * n;
        const T* b_mat = b_in + b_idx * b_len;
        T* dst = x_out + b * b_len;

        // 1. Validate 1-based pivots in 1..=n.
        index_t bad_piv = n;
        for (index_t i = lane; i < n; i += blockDim.x) {
            int p = piv[i];
            if ((p < 1 || (index_t)p > n) && i < bad_piv) {
                bad_piv = i;
            }
        }
        index_t first_bad = block_reduce_min_index(bad_piv, s_idx);
        if (first_bad < n) {
            if (lane == 0u) {
                unsigned int bits = (unsigned int)piv[first_bad];
                record_block_error(status, ERR_BAD_PIVOT, b, first_bad, (unsigned long long)bits);
            }
            __syncthreads();
            continue;
        }

        // 2. Load B into x_work.
        for (index_t i = lane; i < b_len; i += blockDim.x) {
            x_work[i] = load_scalar<S, T>(b_mat[i]);
        }
        __syncthreads();

        // 3. Solve according to (left, adjoint).
        if (left) {
            if (!adjoint) {
                // L U X = P B
                for (index_t k = 0ull; k < n; ++k) {
                    index_t p = (index_t)(piv[k] - 1);
                    if (p != k) {
                        for (index_t c = lane; c < rhs; c += blockDim.x) {
                            S tmp = x_work[k * rhs + c];
                            x_work[k * rhs + c] = x_work[p * rhs + c];
                            x_work[p * rhs + c] = tmp;
                        }
                        __syncthreads();
                    }
                }
                for (index_t c = lane; c < rhs; c += blockDim.x) {
                    for (index_t r = 1ull; r < n; ++r) {
                        S sum = x_work[r * rhs + c];
                        for (index_t k = 0ull; k < r; ++k) {
                            S coeff = load_scalar<S, T>(lu[r * n + k]);
                            if (coeff != S(0)) sum -= coeff * x_work[k * rhs + c];
                        }
                        x_work[r * rhs + c] = sum;
                    }
                    for (index_t rr = n; rr > 0ull; --rr) {
                        index_t r = rr - 1ull;
                        S sum = x_work[r * rhs + c];
                        for (index_t k = r + 1ull; k < n; ++k) {
                            S coeff = load_scalar<S, T>(lu[r * n + k]);
                            if (coeff != S(0)) sum -= coeff * x_work[k * rhs + c];
                        }
                        x_work[r * rhs + c] = sum / load_scalar<S, T>(lu[r * n + r]);
                    }
                }
                __syncthreads();
            } else {
                // U^T L^T P X = B
                for (index_t c = lane; c < rhs; c += blockDim.x) {
                    for (index_t r = 0ull; r < n; ++r) {
                        S sum = x_work[r * rhs + c];
                        for (index_t k = 0ull; k < r; ++k) {
                            S coeff = load_scalar<S, T>(lu[k * n + r]);
                            if (coeff != S(0)) sum -= coeff * x_work[k * rhs + c];
                        }
                        x_work[r * rhs + c] = sum / load_scalar<S, T>(lu[r * n + r]);
                    }
                    for (index_t rr = n; rr > 0ull; --rr) {
                        index_t r = rr - 1ull;
                        S sum = x_work[r * rhs + c];
                        for (index_t k = r + 1ull; k < n; ++k) {
                            S coeff = load_scalar<S, T>(lu[k * n + r]);
                            if (coeff != S(0)) sum -= coeff * x_work[k * rhs + c];
                        }
                        x_work[r * rhs + c] = sum;
                    }
                }
                __syncthreads();
                for (index_t kk = n; kk > 0ull; --kk) {
                    index_t k = kk - 1ull;
                    index_t p = (index_t)(piv[k] - 1);
                    if (p != k) {
                        for (index_t c = lane; c < rhs; c += blockDim.x) {
                            S tmp = x_work[k * rhs + c];
                            x_work[k * rhs + c] = x_work[p * rhs + c];
                            x_work[p * rhs + c] = tmp;
                        }
                        __syncthreads();
                    }
                }
            }
        } else {
            if (!adjoint) {
                // X P^T L U = B
                for (index_t r = lane; r < rhs; r += blockDim.x) {
                    for (index_t c = 0ull; c < n; ++c) {
                        S sum = x_work[r * n + c];
                        for (index_t k = 0ull; k < c; ++k) {
                            S coeff = load_scalar<S, T>(lu[k * n + c]);
                            if (coeff != S(0)) sum -= x_work[r * n + k] * coeff;
                        }
                        x_work[r * n + c] = sum / load_scalar<S, T>(lu[c * n + c]);
                    }
                    for (index_t cc = n; cc > 0ull; --cc) {
                        index_t c = cc - 1ull;
                        S sum = x_work[r * n + c];
                        for (index_t k = c + 1ull; k < n; ++k) {
                            S coeff = load_scalar<S, T>(lu[k * n + c]);
                            if (coeff != S(0)) sum -= x_work[r * n + k] * coeff;
                        }
                        x_work[r * n + c] = sum;
                    }
                    for (index_t kk = n; kk > 0ull; --kk) {
                        index_t k = kk - 1ull;
                        index_t p = (index_t)(piv[k] - 1);
                        if (p != k) {
                            S tmp = x_work[r * n + k];
                            x_work[r * n + k] = x_work[r * n + p];
                            x_work[r * n + p] = tmp;
                        }
                    }
                }
                __syncthreads();
            } else {
                // X U^T L^T P = B
                for (index_t r = lane; r < rhs; r += blockDim.x) {
                    for (index_t k = 0ull; k < n; ++k) {
                        index_t p = (index_t)(piv[k] - 1);
                        if (p != k) {
                            S tmp = x_work[r * n + k];
                            x_work[r * n + k] = x_work[r * n + p];
                            x_work[r * n + p] = tmp;
                        }
                    }
                    for (index_t c = 0ull; c < n; ++c) {
                        S sum = x_work[r * n + c];
                        for (index_t k = 0ull; k < c; ++k) {
                            S coeff = load_scalar<S, T>(lu[c * n + k]);
                            if (coeff != S(0)) sum -= x_work[r * n + k] * coeff;
                        }
                        x_work[r * n + c] = sum;
                    }
                    for (index_t cc = n; cc > 0ull; --cc) {
                        index_t c = cc - 1ull;
                        S sum = x_work[r * n + c];
                        for (index_t k = c + 1ull; k < n; ++k) {
                            S coeff = load_scalar<S, T>(lu[c * n + k]);
                            if (coeff != S(0)) sum -= x_work[r * n + k] * coeff;
                        }
                        x_work[r * n + c] = sum / load_scalar<S, T>(lu[c * n + c]);
                    }
                }
                __syncthreads();
            }
        }

        for (index_t i = lane; i < b_len; i += blockDim.x) {
            dst[i] = store_scalar<T, S>(x_work[i]);
        }
        __syncthreads();
    }
}

// ─── Op 6: linalg_qr ─────────────────────────────────────────────────────────

template <typename T, typename S>
__device__ void linalg_qr_impl(
    const T* a_in,
    T* q_out,
    T* r_out,
    S* a_pool,
    S* q_pool,
    S* tau_pool,
    index_t m,
    index_t n,
    index_t q_cols,
    index_t r_rows,
    index_t batch_count) {
    const unsigned int lane = threadIdx.x;
    const index_t a_len = m * n;
    const index_t k_min = m < n ? m : n;
    const index_t q_len = m * q_cols;
    const index_t r_len = r_rows * n;
    __shared__ S s_buf[LINALG_BLOCK_THREADS];

    S* a = a_pool + (index_t)blockIdx.x * a_len;
    S* q = (q_out != nullptr && q_cols > 0ull) ? (q_pool + (index_t)blockIdx.x * q_len) : nullptr;
    S* taus = tau_pool + (index_t)blockIdx.x * k_min;

    for (index_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
        const T* src = a_in + b * a_len;

        // 1. Load A directly without whole-matrix scaling so columns with widely
        //    different magnitudes (e.g. diag(1e30, 1e-35)) cannot underflow each other.
        for (index_t i = lane; i < a_len; i += blockDim.x) {
            a[i] = load_scalar<S, T>(src[i]);
        }
        __syncthreads();

        // 2. Householder QR factorization with column-local scaling.
        for (index_t col = 0ull; col < k_min; ++col) {
            S beta, tau;
            householder_vec_block(a + col * n + col, m - col, n, s_buf, beta, tau);
            if (lane == 0u) {
                a[col * n + col] = beta;
                taus[col] = tau;
            }
            __syncthreads();

            if (tau != S(0)) {
                for (index_t c = col + 1ull + lane; c < n; c += blockDim.x) {
                    apply_householder_vec_scaled(
                        a + (col + 1ull) * n + col,
                        n,
                        a + col * n + c,
                        n,
                        m - col,
                        tau);
                }
                __syncthreads();
            }
        }

        // 3. Extract R.
        if (r_out != nullptr) {
            T* r_dst = r_out + b * r_len;
            for (index_t idx = lane; idx < r_len; idx += blockDim.x) {
                index_t r = idx / n;
                index_t c = idx % n;
                S val = (c >= r && r < m) ? a[r * n + c] : S(0);
                r_dst[idx] = store_scalar<T, S>(val);
            }
            __syncthreads();
        }

        // 4. Accumulate Q in reverse reflector order.
        if (q != nullptr) {
            for (index_t idx = lane; idx < q_len; idx += blockDim.x) {
                index_t r = idx / q_cols;
                index_t c = idx % q_cols;
                q[idx] = (r == c) ? S(1) : S(0);
            }
            __syncthreads();

            for (index_t kk = k_min; kk > 0ull; --kk) {
                index_t col = kk - 1ull;
                S tau = taus[col];
                if (tau == S(0)) continue;
                for (index_t c = col + lane; c < q_cols; c += blockDim.x) {
                    S dot = q[col * q_cols + c];
                    for (index_t r = col + 1ull; r < m; ++r) {
                        dot = ScalarTraits<S>::fma(a[r * n + col], q[r * q_cols + c], dot);
                    }
                    S w = tau * dot;
                    q[col * q_cols + c] -= w;
                    for (index_t r = col + 1ull; r < m; ++r) {
                        q[r * q_cols + c] -= w * a[r * n + col];
                    }
                }
                __syncthreads();
            }

            T* q_dst = q_out + b * q_len;
            for (index_t idx = lane; idx < q_len; idx += blockDim.x) {
                q_dst[idx] = store_scalar<T, S>(q[idx]);
            }
            __syncthreads();
        }
    }
}

// ─── Op 7: linalg_eigh ───────────────────────────────────────────────────────

// Solve a single connected symmetric component `z[n, n]` in place.
// Writes sorted ascending eigenvalues into `w_dst[n]`, and if `qt != nullptr`
// writes orthonormal eigenvectors as contiguous rows `qt[i, 0..n]` matching `w_dst[i]`.
// Returns true on success; on convergence failure writes `fail_start`/`fail_end` and returns false.
template <typename S>
__device__ bool eigh_connected_block(
    S* z,
    S* qt,
    S* d,
    S* e,
    S* taus,
    S* y_vec,
    int* order,
    S* s_buf,
    index_t n,
    index_t& fail_start,
    index_t& fail_end) {
    const unsigned int lane = threadIdx.x;
    const index_t mat_len = n * n;

    __shared__ int s_ctrl;
    __shared__ index_t s_m;
    __shared__ index_t s_b_start;
    __shared__ index_t s_b_end;
    __shared__ S s_c;
    __shared__ S s_s;
    __shared__ S s_g;
    __shared__ S s_p;
    __shared__ S s_bscale;

    // 1. Scale matrix by max_abs.
    S local_max = S(0);
    for (index_t i = lane; i < mat_len; i += blockDim.x) {
        S av = ScalarTraits<S>::abs(z[i]);
        if (av > local_max) local_max = av;
    }
    S scale = block_reduce_max(local_max, s_buf);
    if (scale == S(0)) {
        for (index_t i = lane; i < n; i += blockDim.x) {
            d[i] = S(0);
            order[i] = (int)i;
        }
        if (qt != nullptr) {
            for (index_t i = lane; i < mat_len; i += blockDim.x) {
                qt[i] = (i / n == i % n) ? S(1) : S(0);
            }
        }
        __syncthreads();
        return true;
    }
    div_by_scale_block(z, mat_len, scale);

    // 2. Symmetric Householder tridiagonalization.
    for (index_t i = 0ull; i + 1ull < n; ++i) {
        if (lane == 0u) d[i] = z[i * n + i];
        index_t m_sub = n - (i + 1ull);
        if (m_sub <= 1ull) {
            if (lane == 0u) {
                e[i] = z[(i + 1ull) * n + i];
                taus[i] = S(0);
            }
            __syncthreads();
            continue;
        }
        S beta, tau;
        householder_vec_block(z + (i + 1ull) * n + i, m_sub, n, s_buf, beta, tau);
        if (lane == 0u) {
            e[i] = beta;
            taus[i] = tau;
            z[(i + 1ull) * n + i] = S(1);
        }
        __syncthreads();

        if (tau != S(0)) {
            // y = tau * Z[i+1..n, i+1..n] @ v
            for (index_t r = lane; r < m_sub; r += blockDim.x) {
                const S* row = z + (i + 1ull + r) * n + (i + 1ull);
                S sum = row[0];
                for (index_t c = 1ull; c < m_sub; ++c) {
                    sum = ScalarTraits<S>::fma(row[c], z[(i + 1ull + c) * n + i], sum);
                }
                y_vec[r] = tau * sum;
            }
            __syncthreads();

            S local_dot = S(0);
            for (index_t r = lane; r < m_sub; r += blockDim.x) {
                S vr = (r == 0ull) ? S(1) : z[(i + 1ull + r) * n + i];
                local_dot = ScalarTraits<S>::fma(y_vec[r], vr, local_dot);
            }
            S dot = block_reduce_sum(local_dot, s_buf);
            S alpha = S(-0.5) * tau * dot;
            for (index_t r = lane; r < m_sub; r += blockDim.x) {
                S vr = (r == 0ull) ? S(1) : z[(i + 1ull + r) * n + i];
                y_vec[r] += alpha * vr;
            }
            __syncthreads();

            // Symmetric rank-2 update on trailing block Z[i+1..n, i+1..n].
            index_t sub2 = m_sub * m_sub;
            for (index_t idx = lane; idx < sub2; idx += blockDim.x) {
                index_t r = idx / m_sub;
                index_t c = idx % m_sub;
                S vr = (r == 0ull) ? S(1) : z[(i + 1ull + r) * n + i];
                S vc = (c == 0ull) ? S(1) : z[(i + 1ull + c) * n + i];
                z[(i + 1ull + r) * n + (i + 1ull + c)] -= vr * y_vec[c] + y_vec[r] * vc;
            }
            __syncthreads();
        }
    }
    if (lane == 0u) {
        d[n - 1ull] = z[(n - 1ull) * n + (n - 1ull)];
        e[n - 1ull] = S(0);
    }
    __syncthreads();

    // 3. Accumulate Qt = Q^T = I Q_{n-3} ... Q_0 directly from the right so rows are contiguous.
    if (qt != nullptr) {
        for (index_t idx = lane; idx < mat_len; idx += blockDim.x) {
            qt[idx] = (idx / n == idx % n) ? S(1) : S(0);
        }
        __syncthreads();

        if (n > 2ull) {
            for (index_t ii = n - 2ull; ii > 0ull; --ii) {
                index_t i = ii - 1ull;
                S tau = taus[i];
                if (tau == S(0)) continue;
                index_t row0 = i + 1ull;
                for (index_t r = row0 + lane; r < n; r += blockDim.x) {
                    S* qrow = qt + r * n;
                    S dot = qrow[row0];
                    for (index_t c = row0 + 1ull; c < n; ++c) {
                        dot = ScalarTraits<S>::fma(qrow[c], z[c * n + i], dot);
                    }
                    S w = tau * dot;
                    qrow[row0] -= w;
                    for (index_t c = row0 + 1ull; c < n; ++c) {
                        qrow[c] -= w * z[c * n + i];
                    }
                }
                __syncthreads();
            }
        }
    }

    // 4. Implicit symmetric tridiagonal QL with Wilkinson shift and per-block scaling.
    if (lane == 0u) s_b_start = 0ull;
    __syncthreads();

    while (s_b_start < n) {
        if (lane == 0u) {
            index_t bs = s_b_start;
            index_t be = bs;
            while (be + 1ull < n) {
                S tol = ScalarTraits<S>::epsilon()
                        * (ScalarTraits<S>::abs(d[be]) + ScalarTraits<S>::abs(d[be + 1ull]));
                if (ScalarTraits<S>::abs(e[be]) <= tol) {
                    e[be] = S(0);
                    break;
                }
                be += 1ull;
            }
            s_b_end = be;
            S bscale = S(0);
            if (be > bs) {
                for (index_t i = bs; i <= be; ++i) {
                    S ad = ScalarTraits<S>::abs(d[i]);
                    if (ad > bscale) bscale = ad;
                    if (i < be) {
                        S ae = ScalarTraits<S>::abs(e[i]);
                        if (ae > bscale) bscale = ae;
                    }
                }
                if (bscale > S(0)) {
                    S inv = S(1) / bscale;
                    bool inv_ok = ScalarTraits<S>::is_finite(inv);
                    for (index_t i = bs; i <= be; ++i) {
                        d[i] = inv_ok ? (d[i] * inv) : (d[i] / bscale);
                        if (i < be) e[i] = inv_ok ? (e[i] * inv) : (e[i] / bscale);
                    }
                }
            }
            s_bscale = bscale;
        }
        __syncthreads();

        index_t bs = s_b_start;
        index_t be = s_b_end;
        S bscale = s_bscale;
        __syncthreads();
        if (be == bs || bscale == S(0)) {
            if (lane == 0u) s_b_start = be + 1ull;
            __syncthreads();
            continue;
        }

        for (index_t l = bs; l <= be; ++l) {
            bool converged = false;
            for (int iter = 0; iter < 60; ++iter) {
                if (lane == 0u) {
                    index_t m_idx = l;
                    while (m_idx < be) {
                        S tol = ScalarTraits<S>::epsilon()
                                * (ScalarTraits<S>::abs(d[m_idx])
                                   + ScalarTraits<S>::abs(d[m_idx + 1ull]));
                        if (ScalarTraits<S>::abs(e[m_idx]) <= tol
                            || (d[m_idx] == S(0) && d[m_idx + 1ull] == S(0)
                                && ScalarTraits<S>::abs(e[m_idx])
                                       <= ScalarTraits<S>::min_positive())) {
                            e[m_idx] = S(0);
                            break;
                        }
                        m_idx += 1ull;
                    }
                    s_m = m_idx;
                    if (m_idx > l) {
                        S g0 = (d[l + 1ull] - d[l]) / (S(2) * e[l]);
                        S r0 = ScalarTraits<S>::hypot(g0, S(1));
                        s_g = d[m_idx] - d[l] + e[l] / (g0 + ScalarTraits<S>::copysign(r0, g0));
                        s_s = S(1);
                        s_c = S(1);
                        s_p = S(0);
                        s_ctrl = 0; // broke_zero = false
                    }
                }
                __syncthreads();

                index_t m_idx = s_m;
                __syncthreads();
                if (m_idx == l) {
                    converged = true;
                    break;
                }

                for (index_t ii = m_idx; ii > l; --ii) {
                    index_t i = ii - 1ull;
                    if (lane == 0u) {
                        S f = s_s * e[i];
                        S b_val = s_c * e[i];
                        S r = ScalarTraits<S>::hypot(f, s_g);
                        e[i + 1ull] = r;
                        if (r == S(0)) {
                            d[i + 1ull] -= s_p;
                            e[m_idx] = S(0);
                            s_ctrl = 1;
                        } else {
                            S s_new = f / r;
                            S c_new = s_g / r;
                            S g_cur = d[i + 1ull] - s_p;
                            S r2 = (d[i] - g_cur) * s_new + S(2) * c_new * b_val;
                            S p_new = s_new * r2;
                            d[i + 1ull] = g_cur + p_new;
                            s_g = c_new * r2 - b_val;
                            s_s = s_new;
                            s_c = c_new;
                            s_p = p_new;
                        }
                    }
                    __syncthreads();
                    int ctrl = s_ctrl;
                    S c_rot = s_c;
                    S s_rot = s_s;
                    __syncthreads();
                    if (ctrl != 0) break;
                    if (qt != nullptr) {
                        apply_givens_rows_block(qt, n, i, i + 1ull, c_rot, -s_rot);
                    }
                }

                if (lane == 0u && s_ctrl == 0) {
                    d[l] -= s_p;
                    e[l] = s_g;
                    e[m_idx] = S(0);
                }
                __syncthreads();
            }

            if (!converged) {
                fail_start = bs;
                fail_end = be;
                return false;
            }
        }

        if (lane == 0u) {
            for (index_t i = bs; i <= be; ++i) d[i] *= bscale;
            s_b_start = be + 1ull;
        }
        __syncthreads();
    }

    // 5. Rescale eigenvalues by outer `scale` and build ascending sort permutation.
    if (lane == 0u) {
        for (index_t i = 0ull; i < n; ++i) {
            d[i] *= scale;
            order[i] = (int)i;
        }
        for (index_t i = 1ull; i < n; ++i) {
            int key = order[i];
            S kval = d[key];
            index_t j = i;
            while (j > 0ull && d[order[j - 1ull]] > kval) {
                order[j] = order[j - 1ull];
                j -= 1ull;
            }
            order[j] = key;
        }
    }
    __syncthreads();
    return true;
}

template <typename T, typename S>
__device__ void linalg_eigh_impl(
    const T* a_in,
    T* w_out,
    T* v_out,
    unsigned long long* status,
    S* z_pool,
    S* qt_pool,
    S* sub_pool,
    S* sub_qt_pool,
    S* vec_pool,
    int* int_pool,
    index_t n,
    index_t batch_count,
    unsigned int upper) {
    const unsigned int lane = threadIdx.x;
    const index_t mat_len = n * n;
    __shared__ S s_buf[LINALG_BLOCK_THREADS];
    __shared__ index_t s_idx[LINALG_BLOCK_THREADS];
    __shared__ index_t s_comp_count;
    __shared__ int s_failed;

    if (n == 1ull) {
        for (index_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
            if (lane == 0u) {
                S v = load_scalar<S, T>(a_in[b]);
                if (!ScalarTraits<S>::is_finite(v)) {
                    record_block_error(status, ERR_NON_FINITE, b, 0ull, 0ull);
                } else {
                    w_out[b] = store_scalar<T, S>(v);
                    if (v_out != nullptr) v_out[b] = store_scalar<T, S>(S(1));
                }
            }
            __syncthreads();
        }
        return;
    }

    S* z = z_pool + (index_t)blockIdx.x * mat_len;
    S* qt = (v_out != nullptr) ? (qt_pool + (index_t)blockIdx.x * mat_len) : nullptr;
    S* sub = sub_pool + (index_t)blockIdx.x * mat_len;
    S* sub_qt = (v_out != nullptr) ? (sub_qt_pool + (index_t)blockIdx.x * mat_len) : nullptr;
    S* vbase = vec_pool + (index_t)blockIdx.x * (5ull * n);
    S* d = vbase;
    S* e = vbase + n;
    S* taus = vbase + 2ull * n;
    S* y_vec = vbase + 3ull * n;
    S* all_w = vbase + 4ull * n;

    int* ibase = int_pool + (index_t)blockIdx.x * (5ull * n);
    int* visited = ibase;
    int* queue = ibase + n;
    int* comp_nodes = ibase + 2ull * n;
    int* comp_offsets = ibase + 3ull * n;
    int* order = ibase + 4ull * n;

    for (index_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
        const T* src = a_in + b * mat_len;

        // 1. Validate finiteness of the selected triangle and symmetrize into z.
        index_t bad_idx = mat_len;
        for (index_t idx = lane; idx < mat_len; idx += blockDim.x) {
            index_t r = idx / n;
            index_t c = idx % n;
            bool in_tri = upper ? (c >= r) : (c <= r);
            if (in_tri) {
                S v = load_scalar<S, T>(src[idx]);
                if (!ScalarTraits<S>::is_finite(v) && idx < bad_idx) {
                    bad_idx = idx;
                }
                z[idx] = v;
                if (r != c) z[c * n + r] = v;
            }
        }
        index_t first_bad = block_reduce_min_index(bad_idx, s_idx);
        if (first_bad < mat_len) {
            if (lane == 0u) {
                record_block_error(status, ERR_NON_FINITE, b, first_bad / n, first_bad % n);
            }
            __syncthreads();
            continue;
        }

        // 2. Split exact decoupled connected components before scaling.
        if (lane == 0u) {
            for (index_t i = 0ull; i < n; ++i) visited[i] = 0;
            index_t num_comps = 0ull;
            index_t cursor = 0ull;
            for (index_t start = 0ull; start < n; ++start) {
                if (visited[start]) continue;
                comp_offsets[num_comps] = (int)cursor;
                visited[start] = 1;
                index_t qh = 0ull, qt_idx = 0ull;
                queue[qt_idx++] = (int)start;
                index_t comp_start = cursor;
                comp_nodes[cursor++] = (int)start;
                while (qh < qt_idx) {
                    int u = queue[qh++];
                    const S* row = z + (index_t)u * n;
                    for (index_t v = 0ull; v < n; ++v) {
                        if (!visited[v] && v != (index_t)u && row[v] != S(0)) {
                            visited[v] = 1;
                            queue[qt_idx++] = (int)v;
                            comp_nodes[cursor++] = (int)v;
                        }
                    }
                }
                // Sort component indices ascending for determinism.
                for (index_t i = comp_start + 1ull; i < cursor; ++i) {
                    int key = comp_nodes[i];
                    index_t j = i;
                    while (j > comp_start && comp_nodes[j - 1ull] > key) {
                        comp_nodes[j] = comp_nodes[j - 1ull];
                        j -= 1ull;
                    }
                    comp_nodes[j] = key;
                }
                num_comps += 1ull;
            }
            s_comp_count = num_comps;
            s_failed = 0;
        }
        __syncthreads();

        if (s_comp_count == 1ull) {
            index_t fs = 0ull, fe = 0ull;
            bool ok = eigh_connected_block(z, qt, d, e, taus, y_vec, order, s_buf, n, fs, fe);
            if (!ok) {
                if (lane == 0u) {
                    record_block_error(status, ERR_NO_CONVERGE, b, fs, fe);
                }
                __syncthreads();
                continue;
            }
            T* w_dst = w_out + b * n;
            for (index_t i = lane; i < n; i += blockDim.x) {
                w_dst[i] = store_scalar<T, S>(d[order[i]]);
            }
            if (v_out != nullptr) {
                T* v_dst = v_out + b * mat_len;
                for (index_t idx = lane; idx < mat_len; idx += blockDim.x) {
                    index_t row = idx / n;
                    index_t col = idx % n;
                    int src_row = order[col];
                    v_dst[idx] = store_scalar<T, S>(qt[(index_t)src_row * n + row]);
                }
            }
            __syncthreads();
        } else {
            // Multiple decoupled blocks: solve each independently with its own scale.
            if (qt != nullptr) {
                for (index_t idx = lane; idx < mat_len; idx += blockDim.x) qt[idx] = S(0);
            }
            __syncthreads();

            index_t ncomp = s_comp_count;
            for (index_t ci = 0ull; ci < ncomp; ++ci) {
                index_t c_start = (index_t)comp_offsets[ci];
                index_t c_end = (ci + 1ull < ncomp) ? (index_t)comp_offsets[ci + 1ull] : n;
                index_t mc = c_end - c_start;
                if (mc == 1ull) {
                    if (lane == 0u) {
                        int orig = comp_nodes[c_start];
                        all_w[c_start] = z[(index_t)orig * n + (index_t)orig];
                        if (qt != nullptr) qt[c_start * n + (index_t)orig] = S(1);
                    }
                    __syncthreads();
                } else {
                    for (index_t idx = lane; idx < mc * mc; idx += blockDim.x) {
                        index_t ri = idx / mc;
                        index_t cj = idx % mc;
                        int r_orig = comp_nodes[c_start + ri];
                        int c_orig = comp_nodes[c_start + cj];
                        sub[idx] = z[(index_t)r_orig * n + (index_t)c_orig];
                    }
                    __syncthreads();

                    index_t fs = 0ull, fe = 0ull;
                    bool ok = eigh_connected_block(
                        sub, sub_qt, d, e, taus, y_vec, order, s_buf, mc, fs, fe);
                    if (!ok) {
                        if (lane == 0u) {
                            s_failed = 1;
                            record_block_error(status, ERR_NO_CONVERGE, b, fs, fe);
                        }
                        __syncthreads();
                        break;
                    }
                    for (index_t k = lane; k < mc; k += blockDim.x) {
                        all_w[c_start + k] = d[order[k]];
                    }
                    if (qt != nullptr) {
                        for (index_t idx = lane; idx < mc * mc; idx += blockDim.x) {
                            index_t k = idx / mc;
                            index_t ri = idx % mc;
                            int src_k = order[k];
                            int r_orig = comp_nodes[c_start + ri];
                            qt[(c_start + k) * n + (index_t)r_orig] =
                                sub_qt[(index_t)src_k * mc + ri];
                        }
                    }
                    __syncthreads();
                }
            }
            if (s_failed) continue;

            if (lane == 0u) {
                for (index_t i = 0ull; i < n; ++i) order[i] = (int)i;
                for (index_t i = 1ull; i < n; ++i) {
                    int key = order[i];
                    S kval = all_w[key];
                    index_t j = i;
                    while (j > 0ull && all_w[order[j - 1ull]] > kval) {
                        order[j] = order[j - 1ull];
                        j -= 1ull;
                    }
                    order[j] = key;
                }
            }
            __syncthreads();

            T* w_dst = w_out + b * n;
            for (index_t i = lane; i < n; i += blockDim.x) {
                w_dst[i] = store_scalar<T, S>(all_w[order[i]]);
            }
            if (v_out != nullptr) {
                T* v_dst = v_out + b * mat_len;
                for (index_t idx = lane; idx < mat_len; idx += blockDim.x) {
                    index_t row = idx / n;
                    index_t col = idx % n;
                    int src_row = order[col];
                    v_dst[idx] = store_scalar<T, S>(qt[(index_t)src_row * n + row]);
                }
            }
            __syncthreads();
        }
    }
}

// ─── Op 8: linalg_svd ────────────────────────────────────────────────────────

template <typename S>
__device__ inline bool svd_demmel_kahan_split(S* d, S* e, index_t l, index_t k) {
    const S eps = ScalarTraits<S>::epsilon();
    bool split = false;
    S mu = ScalarTraits<S>::abs(d[l]);
    for (index_t i = l; i < k; ++i) {
        S ae = ScalarTraits<S>::abs(e[i]);
        if (ae <= eps * mu) {
            e[i] = S(0);
            split = true;
            mu = ScalarTraits<S>::abs(d[i + 1ull]);
        } else {
            S ratio = (ae > mu)
                          ? ((mu / ae) / (S(1) + mu / ae))
                          : ((mu > S(0)) ? (S(1) / (S(1) + ae / mu)) : S(0));
            mu = ScalarTraits<S>::abs(d[i + 1ull]) * ratio;
        }
    }
    S lam = ScalarTraits<S>::abs(d[k]);
    for (index_t ii = k; ii > l; --ii) {
        index_t i = ii - 1ull;
        S ae = ScalarTraits<S>::abs(e[i]);
        if (ae <= eps * lam) {
            e[i] = S(0);
            split = true;
            lam = ScalarTraits<S>::abs(d[i]);
        } else {
            S ratio = (ae > lam)
                          ? ((lam / ae) / (S(1) + lam / ae))
                          : ((lam > S(0)) ? (S(1) / (S(1) + ae / lam)) : S(0));
            lam = ScalarTraits<S>::abs(d[i]) * ratio;
        }
    }
    return split;
}

template <typename T, typename S>
__device__ void linalg_svd_impl(
    const T* a_in,
    T* u_out,
    T* s_out,
    T* vh_out,
    unsigned long long* status,
    S* a_pool,
    S* ut_pool,
    S* vh_pool,
    S* vec_pool,
    int* order_pool,
    index_t m_orig,
    index_t n_orig,
    index_t batch_count,
    unsigned int full_matrices) {
    const unsigned int lane = threadIdx.x;
    const bool wide = m_orig < n_orig;
    const index_t m = wide ? n_orig : m_orig; // m >= n >= 1
    const index_t n = wide ? m_orig : n_orig;
    const index_t a_len = m * n;
    const index_t u_cols = full_matrices ? m : n;
    const index_t ut_len = u_cols * m;
    const index_t vh_len = n * n;

    // When `wide`, A^T = U_t S Vh_t => U = (Vh_t)^T, Vh = (U_t)^T.
    const bool need_ut = wide ? (vh_out != nullptr) : (u_out != nullptr);
    const bool need_vh = wide ? (u_out != nullptr) : (vh_out != nullptr);

    __shared__ S s_buf[LINALG_BLOCK_THREADS];
    __shared__ index_t s_idx[LINALG_BLOCK_THREADS];
    __shared__ int s_action; // 0=done, 1=split, 2=zero_diag_left, 3=zero_diag_right, 4=zero_shift, 5=shifted, 6=fail
    __shared__ index_t s_bs;
    __shared__ index_t s_be;
    __shared__ S s_bfactor;
    __shared__ index_t s_l;
    __shared__ index_t s_k;
    __shared__ index_t s_zi;
    __shared__ S s_c1;
    __shared__ S s_s1;
    __shared__ S s_c2;
    __shared__ S s_s2;
    __shared__ S s_f;
    __shared__ S s_g;
    __shared__ S s_old_cs;
    __shared__ S s_old_sn;
    __shared__ S s_cs;

    S* a = a_pool + (index_t)blockIdx.x * a_len;
    S* ut = need_ut ? (ut_pool + (index_t)blockIdx.x * ut_len) : nullptr;
    S* vh = need_vh ? (vh_pool + (index_t)blockIdx.x * vh_len) : nullptr;
    S* vbase = vec_pool + (index_t)blockIdx.x * (4ull * n);
    S* d = vbase;
    S* e = vbase + n;
    S* tau_q = vbase + 2ull * n;
    S* tau_p = vbase + 3ull * n;
    int* order = order_pool + (index_t)blockIdx.x * n;

    for (index_t b = blockIdx.x; b < batch_count; b += gridDim.x) {
        const T* src = a_in + b * a_len;

        // 1. Non-finite check in original row-major order, while loading A (or A^T if wide).
        index_t bad_idx = a_len;
        S local_max = S(0);
        for (index_t idx = lane; idx < a_len; idx += blockDim.x) {
            S v = load_scalar<S, T>(src[idx]);
            if (!ScalarTraits<S>::is_finite(v) && idx < bad_idx) {
                bad_idx = idx;
            }
            if (wide) {
                index_t r = idx / n_orig;
                index_t c = idx % n_orig;
                a[c * m_orig + r] = v;
            } else {
                a[idx] = v;
            }
            S av = ScalarTraits<S>::abs(v);
            if (av > local_max) local_max = av;
        }
        index_t first_bad = block_reduce_min_index(bad_idx, s_idx);
        if (first_bad < a_len) {
            if (lane == 0u) {
                record_block_error(
                    status, ERR_NON_FINITE, b, first_bad / n_orig, first_bad % n_orig);
            }
            __syncthreads();
            continue;
        }

        S scale = block_reduce_max(local_max, s_buf);

        // Zero matrix fast path.
        if (scale == S(0)) {
            if (s_out != nullptr) {
                T* s_dst = s_out + b * n;
                for (index_t i = lane; i < n; i += blockDim.x) {
                    s_dst[i] = store_scalar<T, S>(S(0));
                }
            }
            if (u_out != nullptr) {
                index_t u_c = full_matrices ? m_orig : n;
                index_t u_len = m_orig * u_c;
                T* u_dst = u_out + b * u_len;
                for (index_t idx = lane; idx < u_len; idx += blockDim.x) {
                    index_t r = idx / u_c;
                    index_t c = idx % u_c;
                    u_dst[idx] = store_scalar<T, S>((r == c) ? S(1) : S(0));
                }
            }
            if (vh_out != nullptr) {
                index_t vh_r = full_matrices ? n_orig : n;
                index_t v_len = vh_r * n_orig;
                T* v_dst = vh_out + b * v_len;
                for (index_t idx = lane; idx < v_len; idx += blockDim.x) {
                    index_t r = idx / n_orig;
                    index_t c = idx % n_orig;
                    v_dst[idx] = store_scalar<T, S>((r == c) ? S(1) : S(0));
                }
            }
            __syncthreads();
            continue;
        }

        // Fast path for n == 1 (tall vector or row vector).
        if (n == 1ull) {
            div_by_scale_block(a, m, scale);
            S local_ss = S(0);
            for (index_t r = lane; r < m; r += blockDim.x) {
                local_ss += a[r] * a[r];
            }
            S sum_sq = block_reduce_sum(local_ss, s_buf);
            S norm_s = ScalarTraits<S>::sqrt(sum_sq);
            S norm = scale * norm_s;

            if (s_out != nullptr && lane == 0u) {
                s_out[b] = store_scalar<T, S>(norm);
            }
            if (need_vh) {
                // Vh_t is 1x1 = [1].
                if (lane == 0u) {
                    if (wide) {
                        u_out[b] = store_scalar<T, S>(S(1));
                    } else {
                        vh_out[b] = store_scalar<T, S>(S(1));
                    }
                }
            }
            if (need_ut) {
                if (!full_matrices) {
                    // U_t is m x 1 = a / norm_s.
                    T* dst_u = wide ? (vh_out + b * m) : (u_out + b * m);
                    for (index_t r = lane; r < m; r += blockDim.x) {
                        dst_u[r] = store_scalar<T, S>(a[r] / norm_s);
                    }
                } else {
                    // Full m x m orthonormal matrix whose first column is a / norm_s.
                    S beta, tau;
                    householder_vec_block(a, m, 1ull, s_buf, beta, tau);
                    // Build U_t = H_0 (m x m), flipping column 0 if beta < 0.
                    S sign0 = (beta < S(0)) ? S(-1) : S(1);
                    for (index_t idx = lane; idx < m * m; idx += blockDim.x) {
                        index_t r = idx / m;
                        index_t c = idx % m;
                        S vr = (r == 0ull) ? S(1) : a[r];
                        S vc = (c == 0ull) ? S(1) : a[c];
                        S val = ((r == c) ? S(1) : S(0)) - tau * vr * vc;
                        if (c == 0ull) val *= sign0;
                        if (wide) {
                            // Vh = (U_t)^T: Vh[c, r] = U_t[r, c]
                            vh_out[b * (m * m) + c * m + r] = store_scalar<T, S>(val);
                        } else {
                            u_out[b * (m * m) + r * m + c] = store_scalar<T, S>(val);
                        }
                    }
                }
            }
            __syncthreads();
            continue;
        }

        // 2. Mild overflow/subnormal pre-scale ONLY when entries sit near MAX (avoiding
        //    Inf in bidiagonalization without underflowing normal entries) or all entries
        //    are subnormal-range (< bdiag_scale_min). Graded matrices like diag(1e30, 1e-35)
        //    or [[2^-120, 2^100], [0, 2^100]] keep pre_scale = 1.
        S pre_scale = S(1);
        if (scale > ScalarTraits<S>::bdiag_scale_max()) {
            S cand = scale / ScalarTraits<S>::bdiag_scale_max();
            S local_min_nz = scale;
            for (index_t idx = lane; idx < a_len; idx += blockDim.x) {
                S av = ScalarTraits<S>::abs(a[idx]);
                if (av > S(0) && av < local_min_nz) local_min_nz = av;
            }
            // Reduce min via negated max on shared buffer.
            S min_nz = -block_reduce_max(-local_min_nz, s_buf);
            if (min_nz / cand >= ScalarTraits<S>::min_positive()) {
                pre_scale = cand;
                div_by_scale_block(a, a_len, pre_scale);
            }
        } else if (scale < ScalarTraits<S>::bdiag_scale_min()) {
            pre_scale = scale;
            div_by_scale_block(a, a_len, pre_scale);
        }

        // 3. Householder bidiagonalization (m >= n >= 2) using vector-local scaling
        //    so extreme magnitudes in one column/row cannot underflow independent blocks.
        for (index_t i = 0ull; i < n; ++i) {
            S beta_d, tq;
            householder_vec_block(a + i * n + i, m - i, n, s_buf, beta_d, tq);
            if (lane == 0u) {
                d[i] = beta_d;
                tau_q[i] = tq;
            }
            __syncthreads();

            if (tq != S(0) && i + 1ull < n) {
                for (index_t c = i + 1ull + lane; c < n; c += blockDim.x) {
                    apply_householder_vec_scaled(
                        a + (i + 1ull) * n + i,
                        n,
                        a + i * n + c,
                        n,
                        m - i,
                        tq);
                }
                __syncthreads();
            }

            if (i + 1ull < n) {
                S beta_e, tp;
                householder_vec_block(a + i * n + i + 1ull, n - (i + 1ull), 1ull, s_buf, beta_e, tp);
                if (lane == 0u) {
                    e[i] = beta_e;
                    tau_p[i] = tp;
                }
                __syncthreads();

                if (tp != S(0) && i + 1ull < m) {
                    for (index_t r = i + 1ull + lane; r < m; r += blockDim.x) {
                        apply_householder_vec_scaled(
                            a + i * n + i + 2ull,
                            1ull,
                            a + r * n + i + 1ull,
                            1ull,
                            n - (i + 1ull),
                            tp);
                    }
                    __syncthreads();
                }
            }
        }
        if (lane == 0u) e[n - 1ull] = S(0);
        __syncthreads();

        // 4. Accumulate Ut = U_t^T (u_cols x m) and Vh = V_t^T (n x n) directly from the right.
        if (ut != nullptr) {
            for (index_t idx = lane; idx < ut_len; idx += blockDim.x) {
                index_t r = idx / m;
                index_t c = idx % m;
                ut[idx] = (r == c) ? S(1) : S(0);
            }
            __syncthreads();
            for (index_t ii = n; ii > 0ull; --ii) {
                index_t i = ii - 1ull;
                S tq = tau_q[i];
                if (tq == S(0)) continue;
                for (index_t r = i + lane; r < u_cols; r += blockDim.x) {
                    S* urow = ut + r * m;
                    S dot = urow[i];
                    for (index_t c = i + 1ull; c < m; ++c) {
                        dot = ScalarTraits<S>::fma(urow[c], a[c * n + i], dot);
                    }
                    S w = tq * dot;
                    urow[i] -= w;
                    for (index_t c = i + 1ull; c < m; ++c) {
                        urow[c] -= w * a[c * n + i];
                    }
                }
                __syncthreads();
            }
        }

        if (vh != nullptr) {
            for (index_t idx = lane; idx < vh_len; idx += blockDim.x) {
                index_t r = idx / n;
                index_t c = idx % n;
                vh[idx] = (r == c) ? S(1) : S(0);
            }
            __syncthreads();
            if (n > 2ull) {
                for (index_t ii = n - 2ull; ii > 0ull; --ii) {
                    index_t i = ii - 1ull;
                    S tp = tau_p[i];
                    if (tp == S(0)) continue;
                    index_t row0 = i + 1ull;
                    for (index_t r = row0 + lane; r < n; r += blockDim.x) {
                        S* vrow = vh + r * n;
                        S dot = vrow[row0];
                        for (index_t c = row0 + 1ull; c < n; ++c) {
                            dot = ScalarTraits<S>::fma(vrow[c], a[i * n + c], dot);
                        }
                        S w = tp * dot;
                        vrow[row0] -= w;
                        for (index_t c = row0 + 1ull; c < n; ++c) {
                            vrow[c] -= w * a[i * n + c];
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // 5. Demmel-Kahan / Golub-Kahan implicit QR iteration on (d, e),
        //    splitting independent bidiagonal blocks and scaling each coupled block
        //    locally so huge blocks never underflow tiny decoupled singular values.
        const index_t max_total_iters = 60ull * n;
        index_t total_iters = 0ull;
        if (lane == 0u) {
            index_t run_l = 0ull;
            while (run_l + 1ull < n) {
                while (run_l + 1ull < n && e[run_l] == S(0)) run_l += 1ull;
                if (run_l + 1ull >= n) break;
                index_t run_k = run_l + 1ull;
                while (run_k + 1ull < n && e[run_k] != S(0)) run_k += 1ull;
                svd_demmel_kahan_split(d, e, run_l, run_k);
                run_l = run_k + 1ull;
            }
            s_bs = 0ull;
        }
        __syncthreads();

        bool svd_failed = false;
        while (true) {
            if (lane == 0u) {
                index_t bs = s_bs;
                while (bs < n && (bs + 1ull == n || e[bs] == S(0))) {
                    bs += 1ull;
                }
                if (bs >= n) {
                    s_bs = n;
                    s_be = n;
                    s_bfactor = S(1);
                } else {
                    index_t be = bs + 1ull;
                    while (be + 1ull < n && e[be] != S(0)) be += 1ull;
                    S bscale = S(0);
                    for (index_t i = bs; i <= be; ++i) {
                        S ad = ScalarTraits<S>::abs(d[i]);
                        if (ad > bscale) bscale = ad;
                        if (i < be) {
                            S ae = ScalarTraits<S>::abs(e[i]);
                            if (ae > bscale) bscale = ae;
                        }
                    }
                    S bfactor = S(1);
                    if (bscale > ScalarTraits<S>::bdiag_scale_max()) {
                        S cand = bscale / ScalarTraits<S>::bdiag_scale_max();
                        S min_nz = bscale;
                        for (index_t i = bs; i <= be; ++i) {
                            S ad = ScalarTraits<S>::abs(d[i]);
                            if (ad > S(0) && ad < min_nz) min_nz = ad;
                            if (i < be) {
                                S ae = ScalarTraits<S>::abs(e[i]);
                                if (ae > S(0) && ae < min_nz) min_nz = ae;
                            }
                        }
                        if (min_nz / cand >= ScalarTraits<S>::min_positive()) {
                            bfactor = cand;
                        }
                    } else if (bscale > S(0) && bscale < ScalarTraits<S>::bdiag_scale_min()) {
                        bfactor = bscale;
                    }
                    if (bfactor != S(1)) {
                        S inv = S(1) / bfactor;
                        bool inv_ok = ScalarTraits<S>::is_finite(inv);
                        for (index_t i = bs; i <= be; ++i) {
                            d[i] = inv_ok ? (d[i] * inv) : (d[i] / bfactor);
                            if (i < be) e[i] = inv_ok ? (e[i] * inv) : (e[i] / bfactor);
                        }
                    }
                    s_bs = bs;
                    s_be = be;
                    s_bfactor = bfactor;
                    s_k = be;
                }
            }
            __syncthreads();
            index_t bs = s_bs;
            index_t be = s_be;
            S bfactor = s_bfactor;
            __syncthreads();
            if (bs >= n) break;

            while (true) {
                if (lane == 0u) {
                    index_t k = s_k;
                    while (k > bs && e[k - 1ull] == S(0)) k -= 1ull;
                    s_k = k;
                    if (k <= bs) {
                        s_action = 0;
                    } else {
                        index_t l = k;
                        while (l > bs && e[l - 1ull] != S(0)) l -= 1ull;
                        s_l = l;

                        if (svd_demmel_kahan_split(d, e, l, k)) {
                            s_action = 1;
                        } else if (total_iters >= max_total_iters) {
                            s_action = 6;
                        } else {
                            index_t zi = k + 1ull;
                            for (index_t i = l; i <= k; ++i) {
                                if (d[i] == S(0)) {
                                    zi = i;
                                    break;
                                }
                            }
                            if (zi <= k) {
                                s_zi = zi;
                                if (zi < k) {
                                    s_f = e[zi];
                                    e[zi] = S(0);
                                    s_action = 2;
                                } else {
                                    s_f = e[k - 1ull];
                                    e[k - 1ull] = S(0);
                                    s_action = 3;
                                }
                            } else {
                                S bscale = S(0);
                                for (index_t i = l; i <= k; ++i) {
                                    S ad = ScalarTraits<S>::abs(d[i]);
                                    if (ad > bscale) bscale = ad;
                                    if (i < k) {
                                        S ae = ScalarTraits<S>::abs(e[i]);
                                        if (ae > bscale) bscale = ae;
                                    }
                                }
                                S dkm1_s = d[k - 1ull] / bscale;
                                S ekm1_s = e[k - 1ull] / bscale;
                                S dk_s = d[k] / bscale;
                                S sll = las2_min(dkm1_s, ekm1_s, dk_s);
                                S dl_s = d[l] / bscale;
                                S el_s = e[l] / bscale;
                                bool use_zero = (sll == S(0))
                                                || (sll <= S(1e-3))
                                                || (ScalarTraits<S>::abs(dl_s) < S(1e-3))
                                                || (total_iters % 15ull == 14ull);
                                if (use_zero) {
                                    s_old_cs = S(1);
                                    s_old_sn = S(0);
                                    s_cs = S(1);
                                    s_action = 4;
                                } else {
                                    s_f = dl_s * dl_s - sll * sll;
                                    s_g = dl_s * el_s;
                                    s_action = 5;
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                int action = s_action;
                index_t l = s_l;
                index_t k = s_k;
                index_t zi = s_zi;
                __syncthreads();

                if (action == 0) break;
                if (action == 1) continue;
                if (action == 6) {
                    svd_failed = true;
                    if (lane == 0u) {
                        record_block_error(status, ERR_NO_CONVERGE, b, l, k);
                    }
                    __syncthreads();
                    break;
                }

                if (action == 2) {
                    for (index_t jj = zi + 1ull; jj <= k; ++jj) {
                        if (lane == 0u) {
                            S c, s, r;
                            givens(d[jj], s_f, c, s, r);
                            d[jj] = r;
                            if (jj < k) {
                                s_f = -s * e[jj];
                                e[jj] = c * e[jj];
                            }
                            s_c1 = c;
                            s_s1 = s;
                        }
                        __syncthreads();
                        S c1 = s_c1;
                        S s1 = s_s1;
                        __syncthreads();
                        if (ut != nullptr) {
                            apply_givens_rows_block(ut, m, jj, zi, c1, s1);
                        }
                    }
                } else if (action == 3) {
                    for (index_t jjj = k; jjj > l; --jjj) {
                        index_t jj = jjj - 1ull;
                        if (lane == 0u) {
                            S c, s, r;
                            givens(d[jj], s_f, c, s, r);
                            d[jj] = r;
                            if (jj > l) {
                                s_f = -s * e[jj - 1ull];
                                e[jj - 1ull] = c * e[jj - 1ull];
                            }
                            s_c1 = c;
                            s_s1 = s;
                        }
                        __syncthreads();
                        S c1 = s_c1;
                        S s1 = s_s1;
                        __syncthreads();
                        if (vh != nullptr) {
                            apply_givens_rows_block(vh, n, jj, k, c1, s1);
                        }
                    }
                } else if (action == 4) {
                    for (index_t jj = l; jj < k; ++jj) {
                        if (lane == 0u) {
                            S c1, s1, r1;
                            givens(d[jj] * s_cs, e[jj], c1, s1, r1);
                            s_cs = c1;
                            if (jj > l) e[jj - 1ull] = s_old_sn * r1;
                            S c2, s2, r2;
                            givens(s_old_cs * r1, d[jj + 1ull] * s1, c2, s2, r2);
                            s_old_cs = c2;
                            s_old_sn = s2;
                            d[jj] = r2;
                            s_c1 = c1;
                            s_s1 = s1;
                            s_c2 = c2;
                            s_s2 = s2;
                        }
                        __syncthreads();
                        S c1 = s_c1;
                        S s1 = s_s1;
                        S c2 = s_c2;
                        S s2 = s_s2;
                        __syncthreads();
                        if (vh != nullptr) {
                            apply_givens_rows_block(vh, n, jj, jj + 1ull, c1, s1);
                        }
                        if (ut != nullptr) {
                            apply_givens_rows_block(ut, m, jj, jj + 1ull, c2, s2);
                        }
                    }
                    if (lane == 0u) {
                        S h = d[k] * s_cs;
                        e[k - 1ull] = h * s_old_sn;
                        d[k] = h * s_old_cs;
                    }
                    __syncthreads();
                } else if (action == 5) {
                    for (index_t jj = l; jj < k; ++jj) {
                        if (lane == 0u) {
                            S cr, sr, rr;
                            givens(s_f, s_g, cr, sr, rr);
                            if (jj > l) e[jj - 1ull] = rr;
                            S f_val = cr * d[jj] + sr * e[jj];
                            e[jj] = -sr * d[jj] + cr * e[jj];
                            S g_val = sr * d[jj + 1ull];
                            d[jj + 1ull] = cr * d[jj + 1ull];

                            S cl, sl, rl;
                            givens(f_val, g_val, cl, sl, rl);
                            d[jj] = rl;
                            s_f = cl * e[jj] + sl * d[jj + 1ull];
                            d[jj + 1ull] = -sl * e[jj] + cl * d[jj + 1ull];
                            if (jj + 1ull < k) {
                                s_g = sl * e[jj + 1ull];
                                e[jj + 1ull] = cl * e[jj + 1ull];
                            }
                            s_c1 = cr;
                            s_s1 = sr;
                            s_c2 = cl;
                            s_s2 = sl;
                        }
                        __syncthreads();
                        S c1 = s_c1;
                        S s1 = s_s1;
                        S c2 = s_c2;
                        S s2 = s_s2;
                        __syncthreads();
                        if (vh != nullptr) {
                            apply_givens_rows_block(vh, n, jj, jj + 1ull, c1, s1);
                        }
                        if (ut != nullptr) {
                            apply_givens_rows_block(ut, m, jj, jj + 1ull, c2, s2);
                        }
                    }
                    if (lane == 0u) {
                        e[k - 1ull] = s_f;
                    }
                    __syncthreads();
                }
                total_iters += 1ull;
            }
            if (svd_failed) break;
            if (lane == 0u) {
                if (bfactor != S(1)) {
                    for (index_t i = bs; i <= be; ++i) d[i] *= bfactor;
                }
                s_bs = be + 1ull;
            }
            __syncthreads();
        }
        if (svd_failed) continue;

        // 6. Make singular values non-negative and sort descending.
        for (index_t i = 0ull; i < n; ++i) {
            if (d[i] < S(0)) {
                if (ut != nullptr) {
                    S* urow = ut + i * m;
                    for (index_t c = lane; c < m; c += blockDim.x) urow[c] = -urow[c];
                } else if (vh != nullptr) {
                    S* vrow = vh + i * n;
                    for (index_t c = lane; c < n; c += blockDim.x) vrow[c] = -vrow[c];
                }
                __syncthreads();
                if (lane == 0u) d[i] = -d[i];
                __syncthreads();
            }
        }
        __syncthreads();
        if (lane == 0u) {
            for (index_t i = 0ull; i < n; ++i) {
                d[i] *= pre_scale;
                order[i] = (int)i;
            }
            for (index_t i = 1ull; i < n; ++i) {
                int key = order[i];
                S kval = d[key];
                index_t j = i;
                while (j > 0ull && d[order[j - 1ull]] < kval) {
                    order[j] = order[j - 1ull];
                    j -= 1ull;
                }
                order[j] = key;
            }
        }
        __syncthreads();

        if (s_out != nullptr) {
            T* s_dst = s_out + b * n;
            for (index_t i = lane; i < n; i += blockDim.x) {
                s_dst[i] = store_scalar<T, S>(d[order[i]]);
            }
        }
        if (!wide) {
            // U[m, u_cols] = (Ut)^T with columns [0..n] permuted by `order`, [n..u_cols] unchanged.
            if (u_out != nullptr) {
                T* u_dst = u_out + b * (m * u_cols);
                for (index_t idx = lane; idx < m * u_cols; idx += blockDim.x) {
                    index_t r = idx / u_cols;
                    index_t c = idx % u_cols;
                    index_t src_row = (c < n) ? (index_t)order[c] : c;
                    u_dst[idx] = store_scalar<T, S>(ut[src_row * m + r]);
                }
            }
            // Vh[n, n] with rows permuted by `order`.
            if (vh_out != nullptr) {
                T* v_dst = vh_out + b * (n * n);
                for (index_t idx = lane; idx < n * n; idx += blockDim.x) {
                    index_t r = idx / n;
                    index_t c = idx % n;
                    index_t src_row = (index_t)order[r];
                    v_dst[idx] = store_scalar<T, S>(vh[src_row * n + c]);
                }
            }
        } else {
            // Wide (m_orig < n_orig): A^T = U_t S Vh_t => U = (Vh_t)^T [m_orig, m_orig], Vh = (U_t)^T [u_cols, n_orig].
            // Note: here n == m_orig and m == n_orig.
            if (u_out != nullptr) {
                // U[r, c] = Vh_t_sorted[c, r] = vh[order[c] * n + r]
                T* u_dst = u_out + b * (n * n);
                for (index_t idx = lane; idx < n * n; idx += blockDim.x) {
                    index_t r = idx / n;
                    index_t c = idx % n;
                    index_t src_row = (index_t)order[c];
                    u_dst[idx] = store_scalar<T, S>(vh[src_row * n + r]);
                }
            }
            if (vh_out != nullptr) {
                // Vh[r, c] = Ut_sorted[r, c] (rows [0..n] permuted by `order`, [n..u_cols] unchanged).
                T* v_dst = vh_out + b * (u_cols * m);
                for (index_t idx = lane; idx < u_cols * m; idx += blockDim.x) {
                    index_t r = idx / m;
                    index_t c = idx % m;
                    index_t src_row = (r < n) ? (index_t)order[r] : r;
                    v_dst[idx] = store_scalar<T, S>(ut[src_row * m + c]);
                }
            }
        }
        __syncthreads();
    }
}

// ─── Typed extern "C" entry points ───────────────────────────────────────────

#define DEFINE_LINALG_KERNELS(T, S, suffix) \
extern "C" __global__ void batched_identity_##suffix( \
    T* out, index_t batch_count, index_t order) { \
    batched_identity_impl<T, S>(out, batch_count, order); \
} \
extern "C" __global__ void linalg_inv_##suffix( \
    const T* a_in, T* x_out, unsigned long long* status, \
    S* lu_pool, S* work_pool, int* piv_pool, int* perm_pool, \
    index_t n, index_t batch_count) { \
    linalg_inv_impl<T, S>(a_in, x_out, status, lu_pool, work_pool, piv_pool, perm_pool, n, batch_count); \
} \
extern "C" __global__ void linalg_cholesky_##suffix( \
    const T* a_in, T* l_out, int* info_out, unsigned long long* status, \
    S* work_pool, index_t n, index_t batch_count, unsigned int upper) { \
    linalg_cholesky_impl<T, S>(a_in, l_out, info_out, status, work_pool, n, batch_count, upper); \
} \
extern "C" __global__ void linalg_solve_triangular_##suffix( \
    const T* a_in, const T* b_in, T* x_out, S* x_pool, \
    index_t n, index_t rhs, index_t batch_count, \
    unsigned int upper, unsigned int left, unsigned int unitriangular, \
    BatchBroadcast2 desc) { \
    linalg_solve_triangular_impl<T, S>( \
        a_in, b_in, x_out, x_pool, n, rhs, batch_count, upper, left, unitriangular, desc); \
} \
extern "C" __global__ void linalg_lu_factor_##suffix( \
    const T* a_in, T* lu_out, int* piv_out, int* info_out, unsigned long long* status, \
    S* lu_pool, index_t m, index_t n, index_t batch_count, unsigned int do_pivot) { \
    linalg_lu_factor_impl<T, S>( \
        a_in, lu_out, piv_out, info_out, status, lu_pool, m, n, batch_count, do_pivot); \
} \
extern "C" __global__ void linalg_lu_solve_##suffix( \
    const T* lu_in, const int* piv_in, const T* b_in, T* x_out, unsigned long long* status, \
    S* x_pool, index_t n, index_t rhs, index_t batch_count, \
    unsigned int left, unsigned int adjoint, BatchBroadcast3 desc) { \
    linalg_lu_solve_impl<T, S>( \
        lu_in, piv_in, b_in, x_out, status, x_pool, n, rhs, batch_count, left, adjoint, desc); \
} \
extern "C" __global__ void linalg_qr_##suffix( \
    const T* a_in, T* q_out, T* r_out, S* a_pool, S* q_pool, S* tau_pool, \
    index_t m, index_t n, index_t q_cols, index_t r_rows, index_t batch_count) { \
    linalg_qr_impl<T, S>(a_in, q_out, r_out, a_pool, q_pool, tau_pool, m, n, q_cols, r_rows, batch_count); \
} \
extern "C" __global__ void linalg_eigh_##suffix( \
    const T* a_in, T* w_out, T* v_out, unsigned long long* status, \
    S* z_pool, S* qt_pool, S* sub_pool, S* sub_qt_pool, S* vec_pool, int* int_pool, \
    index_t n, index_t batch_count, unsigned int upper) { \
    linalg_eigh_impl<T, S>( \
        a_in, w_out, v_out, status, z_pool, qt_pool, sub_pool, sub_qt_pool, vec_pool, int_pool, \
        n, batch_count, upper); \
} \
extern "C" __global__ void linalg_svd_##suffix( \
    const T* a_in, T* u_out, T* s_out, T* vh_out, unsigned long long* status, \
    S* a_pool, S* ut_pool, S* vh_pool, S* vec_pool, int* order_pool, \
    index_t m_orig, index_t n_orig, index_t batch_count, unsigned int full_matrices) { \
    linalg_svd_impl<T, S>( \
        a_in, u_out, s_out, vh_out, status, a_pool, ut_pool, vh_pool, vec_pool, order_pool, \
        m_orig, n_orig, batch_count, full_matrices); \
}

DEFINE_LINALG_KERNELS(float, float, f32)
DEFINE_LINALG_KERNELS(double, double, f64)
#ifdef NXRT_HAS_HALF_HEADERS
DEFINE_LINALG_KERNELS(__half, float, f16)
DEFINE_LINALG_KERNELS(__nv_bfloat16, float, bf16)
#endif
