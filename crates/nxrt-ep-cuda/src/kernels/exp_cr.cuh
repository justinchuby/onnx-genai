// Correctly rounded binary32 exp from FP32 arithmetic.
//
// `nxrt_exp_cr(x)` returns exactly `(float)exp((double)x)`, the double-precision
// evaluation CUDA kernels use to match the CPU EP's correctly rounded `expf`
// bit for bit, without paying for FP64 on every element (consumer GPUs run
// FP64 at 1/32-1/64 of FP32 rate). Results in the normal range come from a
// float-float evaluation whose relative error is far below 2^-40; a result is
// accepted only when that error cannot move it across a rounding boundary.
// Everything else (NaN, infinities, subnormal or overflowing results, and the
// rare boundary-adjacent case) takes the double-precision path. The exhaustive
// GPU test `exp_cr_matches_double_evaluation_for_every_float` pins equality.
#ifndef NXRT_EXP_CR_CUH
#define NXRT_EXP_CR_CUH

// 2^(j/64) as (hi, lo): hi = RN(2^(j/64)), lo = RN(2^(j/64) - hi).
__device__ const float nxrt_exp_cr_table[128] = {
    0x1.0p+0f, 0x0.0p+0f, 0x1.02c9a4p+0f, -0x1.887fap-28f,
    0x1.059b0ep+0f, -0x1.9d4f52p-25f, 0x1.087452p+0f, -0x1.e2990ep-26f,
    0x1.0b5586p+0f, 0x1.9f3122p-25f, 0x1.0e3ec4p+0f, -0x1.a585ccp-25f,
    0x1.11301ep+0f, -0x1.fdb496p-25f, 0x1.1429aap+0f, 0x1.d525bcp-25f,
    0x1.172b84p+0f, -0x1.c15742p-27f, 0x1.1a35bep+0f, 0x1.6df96ep-25f,
    0x1.1d4874p+0f, -0x1.d2e8cap-25f, 0x1.2063b8p+0f, 0x1.0c519ap-25f,
    0x1.2387a6p+0f, 0x1.ceac48p-25f, 0x1.26b456p+0f, 0x1.789f38p-26f,
    0x1.29e9ep+0f, -0x1.5c0424p-25f, 0x1.2d285ap+0f, 0x1.b900c2p-26f,
    0x1.306fep+0f, 0x1.4636e2p-25f, 0x1.33c08cp+0f, -0x1.b37d2p-25f,
    0x1.371a74p+0f, -0x1.18aac6p-25f, 0x1.3a7db4p+0f, -0x1.634c02p-25f,
    0x1.3dea64p+0f, 0x1.824684p-25f, 0x1.4160a2p+0f, 0x1.f72e2ap-28f,
    0x1.44e086p+0f, 0x1.8624b4p-30f, 0x1.486a2cp+0f, -0x1.47d866p-25f,
    0x1.4bfdaep+0f, -0x1.593abcp-25f, 0x1.4f9b28p+0f, -0x1.2c5a6cp-25f,
    0x1.5342b6p+0f, -0x1.2c561p-25f, 0x1.56f474p+0f, -0x1.295b04p-25f,
    0x1.5ab07ep+0f, -0x1.5bd5ecp-27f, 0x1.5e76f2p+0f, -0x1.4a5bd6p-25f,
    0x1.6247ecp+0f, -0x1.f8b55p-25f, 0x1.662388p+0f, 0x1.2a9112p-27f,
    0x1.6a09e6p+0f, 0x1.9fcef4p-26f, 0x1.6dfb24p+0f, -0x1.cd72e8p-27f,
    0x1.71f75ep+0f, 0x1.1d8beep-25f, 0x1.75feb6p+0f, -0x1.37b306p-25f,
    0x1.7a1148p+0f, -0x1.829fdp-25f, 0x1.7e2f34p+0f, -0x1.261634p-25f,
    0x1.82589ap+0f, -0x1.accc7cp-26f, 0x1.868d9ap+0f, -0x1.2edb44p-26f,
    0x1.8ace54p+0f, 0x1.15506ep-27f, 0x1.8f1aeap+0f, -0x1.baa232p-26f,
    0x1.93737cp+0f, -0x1.e64744p-25f, 0x1.97d82ap+0f, -0x1.0d8d84p-31f,
    0x1.9c4918p+0f, 0x1.51f848p-27f, 0x1.a0c668p+0f, -0x1.2886a6p-26f,
    0x1.a5503cp+0f, -0x1.b83b54p-25f, 0x1.a9e6b6p+0f, -0x1.50c048p-25f,
    0x1.ae89fap+0f, -0x1.a94b14p-26f, 0x1.b33a2cp+0f, -0x1.ec3a82p-26f,
    0x1.b7f77p+0f, -0x1.a09438p-25f, 0x1.bcc1eap+0f, -0x1.f687c6p-25f,
    0x1.c199bep+0f, -0x1.3d56b2p-27f, 0x1.c67f12p+0f, 0x1.cafa2ap-25f,
    0x1.cb720ep+0f, -0x1.8837ccp-27f, 0x1.d072d4p+0f, 0x1.40f13p-25f,
    0x1.d5818ep+0f, -0x1.822dbcp-27f, 0x1.da9e6p+0f, 0x1.ed9942p-27f,
    0x1.dfc974p+0f, -0x1.908c94p-25f, 0x1.e502eep+0f, 0x1.e2cffep-26f,
    0x1.ea4afap+0f, 0x1.52486cp-27f, 0x1.efa1bep+0f, 0x1.cc2b44p-25f,
    0x1.f50766p+0f, -0x1.246ebp-26f, 0x1.fa7c18p+0f, 0x1.9e90d8p-28f,
};

// Exact a + b = s + e (Knuth), independent of operand magnitudes.
__device__ __forceinline__ void nxrt_exp_cr_two_sum(float a, float b, float& s, float& e) {
    s = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}

__device__ __forceinline__ float nxrt_exp_cr(float x) {
    // exp(x) is normal and finite on (-87, 88.5); NaN fails the comparison.
    if (!(x > -87.0f && x < 88.5f)) {
        return (float)exp((double)x);
    }
    // x = n*ln2/64 + r, n = 64*m + j. ln2/64 = C1 + C2 + C3 + C4 with C1 and C2
    // at most 10 significant bits, so n*C1 and n*C2 are exact for |n| < 2^14.
    const float n = rintf(__fmul_rn(x, 0x1.715476p+6f));
    float t, t_err;
    nxrt_exp_cr_two_sum(x, -__fmul_rn(n, 0x1.63p-7f), t, t_err);
    float r_hi, r_lo;
    nxrt_exp_cr_two_sum(t, __fmul_rn(n, 0x1.bdp-19f), r_hi, r_lo);
    r_lo = __fadd_rn(r_lo, t_err);
    r_lo = __fmaf_rn(n, 0x1.05c61p-35f, r_lo);
    r_lo = __fmaf_rn(n, 0x1.950d88p-60f, r_lo);
    // The C3 correction reaches ~2^-22 for large |n|; renormalize so r_lo is
    // below half an ulp of r_hi before the polynomial drops r_lo cross terms.
    nxrt_exp_cr_two_sum(r_hi, r_lo, r_hi, r_lo);

    // exp(r) = 1 + r_hi + h + small with h = r_hi^2/2 split exactly; |r| < 2^-7.5.
    const float half_r = __fmul_rn(0.5f, r_hi);
    const float h = __fmul_rn(half_r, r_hi);
    const float h_err = __fmaf_rn(half_r, r_hi, -h);
    float poly = __fmaf_rn(r_hi, 0x1.111112p-7f, 0x1.555556p-5f);
    poly = __fmaf_rn(r_hi, poly, 0x1.555556p-3f);
    const float cube = __fmul_rn(__fmul_rn(r_hi, r_hi), r_hi);
    const float small = __fmaf_rn(
        r_hi, r_lo, __fadd_rn(__fadd_rn(r_lo, h_err), __fmul_rn(cube, poly)));

    const int ni = (int)n;
    const int j = ni & 63;
    const int m = (ni - j) >> 6;
    const float th = nxrt_exp_cr_table[2 * j];
    const float tl = nxrt_exp_cr_table[2 * j + 1];
    // (th + tl) * (1 + r_hi + h + small) as hi + lo.
    const float a1 = __fmul_rn(th, r_hi);
    const float e1 = __fmaf_rn(th, r_hi, -a1);
    const float a2 = __fmul_rn(th, h);
    const float e2 = __fmaf_rn(th, h, -a2);
    float s1, t1, s2, t2;
    nxrt_exp_cr_two_sum(th, a1, s1, t1);
    nxrt_exp_cr_two_sum(s1, a2, s2, t2);
    float tail = __fadd_rn(__fadd_rn(t1, t2), __fadd_rn(e1, e2));
    tail = __fmaf_rn(th, small, tail);
    tail = __fmaf_rn(tl, __fadd_rn(r_hi, h), __fadd_rn(tail, tl));
    const float hi = __fadd_rn(s2, tail);
    const float lo = __fsub_rn(tail, __fsub_rn(hi, s2));

    // hi is the correctly rounded result when the error bound keeps
    // hi + lo strictly inside hi's rounding interval. Below a power of two
    // the interval's lower half is half as wide.
    const unsigned int bits = __float_as_uint(hi);
    float half = __uint_as_float((bits & 0x7f800000u) - (24u << 23));
    if ((bits & 0x007fffffu) == 0u && lo < 0.0f) {
        half = __fmul_rn(half, 0.5f);
    }
    if (__fadd_rn(fabsf(lo), __fmul_rn(hi, 0x1p-40f)) < half) {
        return __fmul_rn(hi, __int_as_float((m + 127) << 23));
    }
    return (float)exp((double)x);
}

#endif
