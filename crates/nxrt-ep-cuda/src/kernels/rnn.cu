// One block owns the entire recurrence of each (direction, batch) lane.
using Index = unsigned long long;

struct Half {
    using Storage = unsigned short;
    using Acc = float;
    static __device__ float load(Storage bits) {
        float x;
        asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
        return x;
    }
    static __device__ Storage store(float x) {
        Storage bits;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(x));
        return bits;
    }
};

struct BFloat {
    using Storage = unsigned short;
    using Acc = float;
    static __device__ float load(Storage bits) {
        return __uint_as_float((unsigned int)bits << 16);
    }
    static __device__ Storage store(float x) {
        unsigned int bits = __float_as_uint(x);
        if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 0x40u;
        return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    }
};

template <typename T> struct Native {
    using Storage = T;
    using Acc = T;
    static __device__ T load(T x) { return x; }
    static __device__ T store(T x) { return x; }
};

template <typename T> __device__ T activate(T x, int kind, T a, T b) {
    // Discriminants match onnx_runtime_ep_api::rnn::ActivationKind.
    switch (kind) {
    case 0: return tanh(x);
    case 1: return x < T(0) ? T(0) : x;
    case 2: return T(1) / (T(1) + exp(-x));
    case 3: return a*x + b;
    case 4: return x >= T(0) ? x : a*x;
    case 5: return x >= a ? x : T(0);
    case 6: return a*tanh(b*x);
    case 7: {
        T z = a*x + b;
        return z < T(0) ? T(0) : (z > T(1) ? T(1) : z);
    }
    case 8: return x >= T(0) ? x : a*expm1(x);
    case 9: return isinf(x) ? copysign(T(1), x) : x / (T(1) + fabs(x));
    case 10: return x > T(0) ? x + log1p(exp(-x)) : log1p(exp(x));
    default: return x;
    }
}

template <typename T> __device__ __forceinline__ T apply_clip(T v, float clip) {
    if (clip >= 0.0f) {
        T lo = T(-clip), hi = T(clip);
        v = v < lo ? lo : (v > hi ? hi : v);
    }
    return v;
}

#define ARGS(Storage) \
    const Storage* x, const Storage* w, const Storage* r, const Storage* bias, \
    const int* lengths, const Storage* initial, Storage* y, Storage* yh, \
    void* scratch, Index batches, Index time, Index inputs, Index hidden, \
    int dirs, int batch_first, int reverse_first, float clip, \
    int act0, float alpha0, float beta0, int act1, float alpha1, float beta1

template <typename D> __device__ void recurrence(ARGS(typename D::Storage)) {
    using Acc = typename D::Acc;
    for (Index lane = blockIdx.x; lane < batches * dirs; lane += gridDim.x) {
        Index dir = lane / batches, batch = lane % batches;
        Index len = lengths ? (Index)lengths[batch] : time;
        Index state = (batch_first ? batch * dirs + dir : lane) * hidden;
        if (len == 0) {
            if (yh)
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    yh[state+h] = D::store(Acc(0));
        } else {
            auto prev = static_cast<Acc*>(scratch) + lane * 2 * hidden;
            auto next = prev + hidden;
            for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                prev[h] = initial ? D::load(initial[state+h]) : Acc(0);
            __syncthreads();
            bool reverse = reverse_first || dir == 1;
            for (Index step = 0; step < len; ++step) {
                Index t = reverse ? len - 1 - step : step;
                Index xi = (batch_first ? batch*time + t : t*batches + batch) * inputs;
                Index yi = (batch_first ? (batch*time + t)*dirs + dir :
                            (t*dirs + dir)*batches + batch) * hidden;
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x) {
                    Index row = dir*hidden + h;
                    Acc xw = 0, hr = 0;
                    for (Index i = 0; i < inputs; ++i)
                        xw += D::load(x[xi+i]) * D::load(w[row*inputs+i]);
                    for (Index j = 0; j < hidden; ++j)
                        hr += prev[j] * D::load(r[row*hidden+j]);
                    Index bi = dir*2*hidden + h;
                    Acc b = bias ? D::load(bias[bi]) + D::load(bias[bi+hidden]) : Acc(0);
                    Acc v = apply_clip(xw + hr + b, clip);
                    v = activate(v, dir ? act1 : act0, Acc(dir ? alpha1 : alpha0), Acc(dir ? beta1 : beta0));
                    next[h] = v;
                    if (y) y[yi+h] = D::store(v);
                }
                __syncthreads();
                auto tmp = prev;
                prev = next;
                next = tmp;
            }
            if (yh)
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    yh[state+h] = D::store(prev[h]);
        }
        if (y)
            for (Index t = len; t < time; ++t) {
                Index yi = (batch_first ? (batch*time + t)*dirs + dir :
                            (t*dirs + dir)*batches + batch) * hidden;
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    y[yi+h] = D::store(Acc(0));
            }
    }
}

#define GRU_ARGS(Storage) \
    const Storage* x, const Storage* w, const Storage* r, const Storage* bias, \
    const int* lengths, const Storage* initial, Storage* y, Storage* yh, \
    void* scratch, Index batches, Index time, Index inputs, Index hidden, \
    int dirs, int batch_first, int reverse_first, int linear_before_reset, float clip, \
    int f0, float fa0, float fb0, int g0, float ga0, float gb0, \
    int f1, float fa1, float fb1, int g1, float ga1, float gb1

template <typename D> __device__ void gru_recurrence(GRU_ARGS(typename D::Storage)) {
    using Acc = typename D::Acc;
    const Index slots = linear_before_reset ? 2 : 4;
    for (Index lane = blockIdx.x; lane < batches * dirs; lane += gridDim.x) {
        Index dir = lane / batches, batch = lane % batches;
        Index len = lengths ? (Index)lengths[batch] : time;
        Index state = (batch_first ? batch * dirs + dir : lane) * hidden;
        int af = dir ? f1 : f0;
        Acc afa = Acc(dir ? fa1 : fa0), afb = Acc(dir ? fb1 : fb0);
        int ag = dir ? g1 : g0;
        Acc aga = Acc(dir ? ga1 : ga0), agb = Acc(dir ? gb1 : gb0);
        if (len == 0) {
            if (yh)
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    yh[state+h] = D::store(Acc(0));
        } else {
            auto base = static_cast<Acc*>(scratch) + lane * slots * hidden;
            auto prev = base;
            auto next = base + hidden;
            for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                prev[h] = initial ? D::load(initial[state+h]) : Acc(0);
            __syncthreads();
            bool reverse = reverse_first || dir == 1;
            Index w_dir = dir * 3 * hidden * inputs;
            Index r_dir = dir * 3 * hidden * hidden;
            Index b_dir = dir * 6 * hidden;
            for (Index step = 0; step < len; ++step) {
                Index t = reverse ? len - 1 - step : step;
                Index xi = (batch_first ? batch*time + t : t*batches + batch) * inputs;
                Index yi = (batch_first ? (batch*time + t)*dirs + dir :
                            (t*dirs + dir)*batches + batch) * hidden;
                if (linear_before_reset) {
                    for (Index h = threadIdx.x; h < hidden; h += blockDim.x) {
                        Acc xwz = 0, xwr = 0, xwh = 0;
                        Index wz_row = w_dir + h * inputs;
                        Index wr_row = w_dir + (hidden + h) * inputs;
                        Index wh_row = w_dir + (2 * hidden + h) * inputs;
                        for (Index i = 0; i < inputs; ++i) {
                            Acc xv = D::load(x[xi+i]);
                            xwz += xv * D::load(w[wz_row+i]);
                            xwr += xv * D::load(w[wr_row+i]);
                            xwh += xv * D::load(w[wh_row+i]);
                        }
                        Acc hrz = 0, hrr = 0, hrh = 0;
                        Index rz_row = r_dir + h * hidden;
                        Index rr_row = r_dir + (hidden + h) * hidden;
                        Index rh_row = r_dir + (2 * hidden + h) * hidden;
                        for (Index j = 0; j < hidden; ++j) {
                            Acc pv = prev[j];
                            hrz += pv * D::load(r[rz_row+j]);
                            hrr += pv * D::load(r[rr_row+j]);
                            hrh += pv * D::load(r[rh_row+j]);
                        }
                        Acc wbz = bias ? D::load(bias[b_dir + h]) : Acc(0);
                        Acc wbr = bias ? D::load(bias[b_dir + hidden + h]) : Acc(0);
                        Acc wbh = bias ? D::load(bias[b_dir + 2 * hidden + h]) : Acc(0);
                        Acc rbz = bias ? D::load(bias[b_dir + 3 * hidden + h]) : Acc(0);
                        Acc rbr = bias ? D::load(bias[b_dir + 4 * hidden + h]) : Acc(0);
                        Acc rbh = bias ? D::load(bias[b_dir + 5 * hidden + h]) : Acc(0);
                        Acc z = activate(apply_clip(xwz + hrz + wbz + rbz, clip), af, afa, afb);
                        Acc rg = activate(apply_clip(xwr + hrr + wbr + rbr, clip), af, afa, afb);
                        Acc h_cand = activate(apply_clip(xwh + rg * (hrh + rbh) + wbh, clip), ag, aga, agb);
                        Acc h_new = (Acc(1) - z) * h_cand + z * prev[h];
                        next[h] = h_new;
                        if (y) y[yi+h] = D::store(h_new);
                    }
                } else {
                    auto r_h = base + 2 * hidden;
                    auto z_buf = base + 3 * hidden;
                    for (Index h = threadIdx.x; h < hidden; h += blockDim.x) {
                        Acc xwz = 0, xwr = 0;
                        Index wz_row = w_dir + h * inputs;
                        Index wr_row = w_dir + (hidden + h) * inputs;
                        for (Index i = 0; i < inputs; ++i) {
                            Acc xv = D::load(x[xi+i]);
                            xwz += xv * D::load(w[wz_row+i]);
                            xwr += xv * D::load(w[wr_row+i]);
                        }
                        Acc hrz = 0, hrr = 0;
                        Index rz_row = r_dir + h * hidden;
                        Index rr_row = r_dir + (hidden + h) * hidden;
                        for (Index j = 0; j < hidden; ++j) {
                            Acc pv = prev[j];
                            hrz += pv * D::load(r[rz_row+j]);
                            hrr += pv * D::load(r[rr_row+j]);
                        }
                        Acc wbz = bias ? D::load(bias[b_dir + h]) : Acc(0);
                        Acc wbr = bias ? D::load(bias[b_dir + hidden + h]) : Acc(0);
                        Acc rbz = bias ? D::load(bias[b_dir + 3 * hidden + h]) : Acc(0);
                        Acc rbr = bias ? D::load(bias[b_dir + 4 * hidden + h]) : Acc(0);
                        Acc z = activate(apply_clip(xwz + hrz + wbz + rbz, clip), af, afa, afb);
                        Acc rg = activate(apply_clip(xwr + hrr + wbr + rbr, clip), af, afa, afb);
                        z_buf[h] = z;
                        r_h[h] = rg * prev[h];
                    }
                    __syncthreads();
                    for (Index h = threadIdx.x; h < hidden; h += blockDim.x) {
                        Acc xwh = 0;
                        Index wh_row = w_dir + (2 * hidden + h) * inputs;
                        for (Index i = 0; i < inputs; ++i)
                            xwh += D::load(x[xi+i]) * D::load(w[wh_row+i]);
                        Acc hrh = 0;
                        Index rh_row = r_dir + (2 * hidden + h) * hidden;
                        for (Index j = 0; j < hidden; ++j)
                            hrh += r_h[j] * D::load(r[rh_row+j]);
                        Acc wbh = bias ? D::load(bias[b_dir + 2 * hidden + h]) : Acc(0);
                        Acc rbh = bias ? D::load(bias[b_dir + 5 * hidden + h]) : Acc(0);
                        Acc h_cand = activate(apply_clip(xwh + hrh + wbh + rbh, clip), ag, aga, agb);
                        Acc z = z_buf[h];
                        Acc h_new = (Acc(1) - z) * h_cand + z * prev[h];
                        next[h] = h_new;
                        if (y) y[yi+h] = D::store(h_new);
                    }
                }
                __syncthreads();
                auto tmp = prev;
                prev = next;
                next = tmp;
            }
            if (yh)
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    yh[state+h] = D::store(prev[h]);
        }
        if (y)
            for (Index t = len; t < time; ++t) {
                Index yi = (batch_first ? (batch*time + t)*dirs + dir :
                            (t*dirs + dir)*batches + batch) * hidden;
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    y[yi+h] = D::store(Acc(0));
            }
    }
}

#define LSTM_ARGS(Storage) \
    const Storage* x, const Storage* w, const Storage* r, const Storage* bias, \
    const int* lengths, const Storage* initial_h, const Storage* initial_c, \
    const Storage* peephole, Storage* y, Storage* yh, Storage* yc, \
    void* scratch, Index batches, Index time, Index inputs, Index hidden, \
    int dirs, int batch_first, int reverse_first, int input_forget, float clip, \
    int f0, float fa0, float fb0, int g0, float ga0, float gb0, int h0, float ha0, float hb0, \
    int f1, float fa1, float fb1, int g1, float ga1, float gb1, int h1, float ha1, float hb1

template <typename D> __device__ void lstm_recurrence(LSTM_ARGS(typename D::Storage)) {
    using Acc = typename D::Acc;
    for (Index lane = blockIdx.x; lane < batches * dirs; lane += gridDim.x) {
        Index dir = lane / batches, batch = lane % batches;
        Index len = lengths ? (Index)lengths[batch] : time;
        Index state = (batch_first ? batch * dirs + dir : lane) * hidden;
        int af = dir ? f1 : f0;
        Acc afa = Acc(dir ? fa1 : fa0), afb = Acc(dir ? fb1 : fb0);
        int ag = dir ? g1 : g0;
        Acc aga = Acc(dir ? ga1 : ga0), agb = Acc(dir ? gb1 : gb0);
        int ah = dir ? h1 : h0;
        Acc aha = Acc(dir ? ha1 : ha0), ahb = Acc(dir ? hb1 : hb0);
        if (len == 0) {
            if (yh)
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    yh[state+h] = D::store(Acc(0));
            if (yc)
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    yc[state+h] = D::store(Acc(0));
        } else {
            auto base = static_cast<Acc*>(scratch) + lane * 3 * hidden;
            auto prev = base;
            auto next = base + hidden;
            auto cell_c = base + 2 * hidden;
            for (Index h = threadIdx.x; h < hidden; h += blockDim.x) {
                prev[h] = initial_h ? D::load(initial_h[state+h]) : Acc(0);
                cell_c[h] = initial_c ? D::load(initial_c[state+h]) : Acc(0);
            }
            __syncthreads();
            bool reverse = reverse_first || dir == 1;
            Index w_dir = dir * 4 * hidden * inputs;
            Index r_dir = dir * 4 * hidden * hidden;
            Index b_dir = dir * 8 * hidden;
            Index p_dir = dir * 3 * hidden;
            for (Index step = 0; step < len; ++step) {
                Index t = reverse ? len - 1 - step : step;
                Index xi = (batch_first ? batch*time + t : t*batches + batch) * inputs;
                Index yi = (batch_first ? (batch*time + t)*dirs + dir :
                            (t*dirs + dir)*batches + batch) * hidden;
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x) {
                    Acc xwi = 0, xwo = 0, xwf = 0, xwc = 0;
                    Index wi_row = w_dir + h * inputs;
                    Index wo_row = w_dir + (hidden + h) * inputs;
                    Index wf_row = w_dir + (2 * hidden + h) * inputs;
                    Index wc_row = w_dir + (3 * hidden + h) * inputs;
                    for (Index i = 0; i < inputs; ++i) {
                        Acc xv = D::load(x[xi+i]);
                        xwi += xv * D::load(w[wi_row+i]);
                        xwo += xv * D::load(w[wo_row+i]);
                        xwf += xv * D::load(w[wf_row+i]);
                        xwc += xv * D::load(w[wc_row+i]);
                    }
                    Acc hri = 0, hro = 0, hrf = 0, hrc = 0;
                    Index ri_row = r_dir + h * hidden;
                    Index ro_row = r_dir + (hidden + h) * hidden;
                    Index rf_row = r_dir + (2 * hidden + h) * hidden;
                    Index rc_row = r_dir + (3 * hidden + h) * hidden;
                    for (Index j = 0; j < hidden; ++j) {
                        Acc pv = prev[j];
                        hri += pv * D::load(r[ri_row+j]);
                        hro += pv * D::load(r[ro_row+j]);
                        hrf += pv * D::load(r[rf_row+j]);
                        hrc += pv * D::load(r[rc_row+j]);
                    }
                    Acc bi = bias ? D::load(bias[b_dir + h]) + D::load(bias[b_dir + 4 * hidden + h]) : Acc(0);
                    Acc bo = bias ? D::load(bias[b_dir + hidden + h]) + D::load(bias[b_dir + 5 * hidden + h]) : Acc(0);
                    Acc bf = bias ? D::load(bias[b_dir + 2 * hidden + h]) + D::load(bias[b_dir + 6 * hidden + h]) : Acc(0);
                    Acc bc = bias ? D::load(bias[b_dir + 3 * hidden + h]) + D::load(bias[b_dir + 7 * hidden + h]) : Acc(0);
                    Acc c_prev = cell_c[h];
                    Acc it_arg = xwi + hri + bi;
                    Acc ft_arg = xwf + hrf + bf;
                    Acc ot_arg = xwo + hro + bo;
                    if (peephole) {
                        it_arg += D::load(peephole[p_dir + h]) * c_prev;
                        if (!input_forget) ft_arg += D::load(peephole[p_dir + 2 * hidden + h]) * c_prev;
                    }
                    Acc it = activate(apply_clip(it_arg, clip), af, afa, afb);
                    Acc ft = input_forget ? (Acc(1) - it) : activate(apply_clip(ft_arg, clip), af, afa, afb);
                    Acc ct_cand = activate(apply_clip(xwc + hrc + bc, clip), ag, aga, agb);
                    Acc c_new = ft * c_prev + it * ct_cand;
                    if (peephole) ot_arg += D::load(peephole[p_dir + hidden + h]) * c_new;
                    Acc ot = activate(apply_clip(ot_arg, clip), af, afa, afb);
                    Acc h_new = ot * activate(apply_clip(c_new, clip), ah, aha, ahb);
                    cell_c[h] = c_new;
                    next[h] = h_new;
                    if (y) y[yi+h] = D::store(h_new);
                }
                __syncthreads();
                auto tmp = prev;
                prev = next;
                next = tmp;
            }
            if (yh)
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    yh[state+h] = D::store(prev[h]);
            if (yc)
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    yc[state+h] = D::store(cell_c[h]);
        }
        if (y)
            for (Index t = len; t < time; ++t) {
                Index yi = (batch_first ? (batch*time + t)*dirs + dir :
                            (t*dirs + dir)*batches + batch) * hidden;
                for (Index h = threadIdx.x; h < hidden; h += blockDim.x)
                    y[yi+h] = D::store(Acc(0));
            }
    }
}

#define ENTRY(name, Codec) \
extern "C" __global__ void name(ARGS(Codec::Storage)) { \
    recurrence<Codec>(x, w, r, bias, lengths, initial, y, yh, scratch, batches, \
                      time, inputs, hidden, dirs, batch_first, reverse_first, clip, \
                      act0, alpha0, beta0, act1, alpha1, beta1); \
}
ENTRY(rnn_f16, Half)
ENTRY(rnn_bf16, BFloat)
ENTRY(rnn_f32, Native<float>)
ENTRY(rnn_f64, Native<double>)

#define GRU_ENTRY(name, Codec) \
extern "C" __global__ void name(GRU_ARGS(Codec::Storage)) { \
    gru_recurrence<Codec>(x, w, r, bias, lengths, initial, y, yh, scratch, batches, \
                          time, inputs, hidden, dirs, batch_first, reverse_first, \
                          linear_before_reset, clip, \
                          f0, fa0, fb0, g0, ga0, gb0, f1, fa1, fb1, g1, ga1, gb1); \
}
GRU_ENTRY(gru_f16, Half)
GRU_ENTRY(gru_bf16, BFloat)
GRU_ENTRY(gru_f32, Native<float>)
GRU_ENTRY(gru_f64, Native<double>)

#define LSTM_ENTRY(name, Codec) \
extern "C" __global__ void name(LSTM_ARGS(Codec::Storage)) { \
    lstm_recurrence<Codec>(x, w, r, bias, lengths, initial_h, initial_c, peephole, \
                           y, yh, yc, scratch, batches, time, inputs, hidden, dirs, \
                           batch_first, reverse_first, input_forget, clip, \
                           f0, fa0, fb0, g0, ga0, gb0, h0, ha0, hb0, \
                           f1, fa1, fb1, g1, ga1, gb1, h1, ha1, hb1); \
}
LSTM_ENTRY(lstm_f16, Half)
LSTM_ENTRY(lstm_bf16, BFloat)
LSTM_ENTRY(lstm_f32, Native<float>)
LSTM_ENTRY(lstm_f64, Native<double>)
