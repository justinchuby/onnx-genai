//! Lowering for PyTorch special functions (`aten.special_*`, `aten.erf*`, `aten.i0`,
//! `aten.lgamma`, `aten.digamma`, `aten.polygamma`, `aten.mvlgamma`, `aten.sinc`, `aten.xlogy`,
//! `aten.logit`, `aten.igamma*`, and `prims.*` special spellings) using native ONNX opset 29
//! `Erf`, `Expm1`, `Log1p`, and `Sigmoid` where available.

#![allow(clippy::excessive_precision, clippy::approx_constant)]

use std::f64::consts::{FRAC_2_PI, LN_2, PI, SQRT_2};

use onnx_runtime_ir::{DataType, Graph, ValueId};

use crate::builder::IrBuilder;
use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx};
use crate::promotion::PromotionKind;
use crate::{DEFAULT_IMPORT_IR_VERSION, DEFAULT_IMPORT_OPSET_VERSION};

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        // Native opset 29 single-op specials
        "aten.special_erf.default"
            | "aten.special_expm1.default"
            | "aten.special_log1p.default"
            | "aten.special_expit.default"
            | "aten.special_exp2.default"
            // Error & normal distribution functions
            | "aten.erfc.default"
            | "aten.special_erfc.default"
            | "aten.special_erfcx.default"
            | "aten.erfinv.default"
            | "aten.special_erfinv.default"
            | "prims.erf_inv.default"
            | "aten.special_ndtr.default"
            | "aten.special_ndtri.default"
            | "prims.ndtri.default"
            | "aten.special_log_ndtr.default"
            // Bessel & modified Bessel functions
            | "aten.i0.default"
            | "aten.special_i0.default"
            | "aten.special_modified_bessel_i0.default"
            | "prims.bessel_i0.default"
            | "aten.special_i0e.default"
            | "aten.special_scaled_modified_bessel_i0.default"
            | "aten.special_i1.default"
            | "aten.special_modified_bessel_i1.default"
            | "prims.bessel_i1.default"
            | "aten.special_i1e.default"
            | "aten.special_scaled_modified_bessel_i1.default"
            | "aten.special_bessel_j0.default"
            | "prims.bessel_j0.default"
            | "aten.special_bessel_j1.default"
            | "prims.bessel_j1.default"
            | "aten.special_bessel_y0.default"
            | "aten.special_bessel_y1.default"
            | "aten.special_modified_bessel_k0.default"
            | "aten.special_modified_bessel_k1.default"
            | "aten.special_scaled_modified_bessel_k0.default"
            | "aten.special_scaled_modified_bessel_k1.default"
            | "aten.special_spherical_bessel_j0.default"
            | "prims.spherical_bessel_j0.default"
            // Gamma, Digamma, Polygamma, Zeta, Incomplete Gamma
            | "aten.lgamma.default"
            | "aten.special_gammaln.default"
            | "prims.lgamma.default"
            | "aten.digamma.default"
            | "aten.special_digamma.default"
            | "prims.digamma.default"
            | "aten.polygamma.default"
            | "aten.special_polygamma.default"
            | "aten.special_multigammaln.default"
            | "aten.mvlgamma.default"
            | "aten.special_zeta.default"
            | "prims.zeta.default"
            | "aten.igamma.default"
            | "aten.special_gammainc.default"
            | "prims.igamma.default"
            | "aten.igammac.default"
            | "aten.special_gammaincc.default"
            | "prims.igammac.default"
            // Misc specials
            | "aten.sinc.default"
            | "aten.special_sinc.default"
            | "aten.xlogy.Tensor"
            | "aten.xlogy.Scalar_Self"
            | "aten.xlogy.Scalar_Other"
            | "aten.special_xlogy.default"
            | "aten.special_xlog1py.default"
            | "aten.special_xlog1py.other_scalar"
            | "aten.special_xlog1py.self_scalar"
            | "aten.special_entr.default"
            | "aten.logit.default"
            | "aten.special_logit.default"
    )
}

pub fn try_lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Option<DispatchOutcome> {
    if !supports(target) {
        return None;
    }
    Some(lower(ctx, target).into())
}

// ── Polynomial & Chebyshev tables (PyTorch ATen/native/Math.h & Cephes) ────

const I0_A_F32: &[f64] = &[
    -1.300025009986248e-08,
    6.046995022541919e-08,
    -2.670793853940612e-07,
    1.1173875391201037e-06,
    -4.4167383584587505e-06,
    1.6448448070728896e-05,
    -5.754195010082104e-05,
    0.00018850288509584165,
    -0.0005763755745385824,
    0.0016394756169413357,
    -0.004324309995050576,
    0.010546460394594998,
    -0.02373741480589947,
    0.04930528423967071,
    -0.09490109704804764,
    0.17162090152220877,
    -0.3046826723431984,
    0.6767952744094761,
];

const I0_B_F32: &[f64] = &[
    3.3962320257083865e-09,
    2.266668990498178e-08,
    2.0489185894690638e-07,
    2.8913705208347567e-06,
    6.889758346916825e-05,
    0.0033691164782556943,
    0.8044904110141088,
];

const I1_A_F32: &[f64] = &[
    9.381537386495773e-09,
    -4.445059128796328e-08,
    2.0032947535521353e-07,
    -8.568720264695455e-07,
    3.4702513081376785e-06,
    -1.3273163656039436e-05,
    4.781565107550054e-05,
    -0.00016176081582589674,
    0.0005122859561685758,
    -0.0015135724506312532,
    0.004156422944312888,
    -0.010564084894626197,
    0.024726449030626516,
    -0.05294598120809499,
    0.1026436586898471,
    -0.17641651835783406,
    0.25258718644363365,
];

const I1_B_F32: &[f64] = &[
    -3.835380385964237e-09,
    -2.6314688468895196e-08,
    -2.512236237870209e-07,
    -3.882564808877691e-06,
    -0.00011058893876262371,
    -0.009761097491361469,
    0.7785762350182801,
];

const J0_PP: &[f64] = &[
    0.0007969367292973471,
    0.08283523921074408,
    1.239533716464143,
    5.447250030587687,
    8.74716500199817,
    5.303240382353949,
    1.0,
];
const J0_PQ: &[f64] = &[
    0.0009244088105588637,
    0.08562884743544745,
    1.2535274390105895,
    5.470977403304171,
    8.761908832370695,
    5.306052882353947,
    1.0,
];
const J0_QP: &[f64] = &[
    -0.011366383889846916,
    -1.2825271867050931,
    -19.553954425773597,
    -93.20601521237683,
    -177.68116798048806,
    -147.07750515495118,
    -51.41053267665993,
    -6.050143506007285,
];
const J0_QQ: &[f64] = &[
    64.3178256118178,
    856.4300259769806,
    3882.4018360540163,
    7240.467741956525,
    5930.727011873169,
    2062.0933166032783,
    242.0057402402914,
];
const J0_RP: &[f64] = &[
    -4794432209.782018,
    1956174919465.5657,
    -249248344360967.72,
    9708622510473064.0,
];
const J0_RQ: &[f64] = &[
    499.563147152651,
    173785.4016763747,
    48440965.83399621,
    11185553704.535683,
    2112775201154.892,
    310518229857422.56,
    3.1812195594320496e16,
    1.7108629408104315e18,
];

const J1_PP: &[f64] = &[
    0.0007621256162081731,
    0.07313970569409176,
    1.1271960812968493,
    5.112079511468076,
    8.424045901417724,
    5.214515986823615,
    1.0,
];
const J1_PQ: &[f64] = &[
    0.0005713231280725487,
    0.06884559087544954,
    1.105142326340617,
    5.073863861286015,
    8.399855543276042,
    5.209828486823619,
    1.0,
];
const J1_QP: &[f64] = &[
    0.05108625947501766,
    4.982138729512334,
    75.82382841325453,
    366.7796093601508,
    710.8563049989261,
    597.4896124006136,
    211.68875710057213,
    25.207020585802372,
];
const J1_QQ: &[f64] = &[
    74.23732770356752,
    1056.4488603826283,
    4986.410583376536,
    9562.318924047562,
    7997.041604473507,
    2826.1927851763908,
    336.0936078106983,
];
const J1_RP: &[f64] = &[
    -899971225.7055594,
    452228297998.19403,
    -72749424522181.83,
    3682957328638529.0,
];
const J1_RQ: &[f64] = &[
    620.8364781180543,
    256987.25675774884,
    83514679.14319493,
    22151159547.97925,
    4749141220799.914,
    784369607876235.9,
    8.952223361846274e16,
    5.322786203326801e18,
];

const LANCZOS_NUM_REV: &[f64] = &[
    56906521.913471565,
    103794043.11634454,
    86363131.2881386,
    43338889.32467614,
    14605578.087685067,
    3481712.154980646,
    601859.6171681099,
    75999.29304014542,
    6955.999602515376,
    449.9445569063168,
    19.519927882476175,
    0.5098416655656676,
    0.006061842346248907,
];
const LANCZOS_DENOM_REV: &[f64] = &[
    0.0,
    39916800.0,
    120543840.0,
    150917976.0,
    105258076.0,
    45995730.0,
    13339535.0,
    2637558.0,
    357423.0,
    32670.0,
    1925.0,
    66.0,
    1.0,
];

const NDTRI_P0: &[f64] = &[
    -59.96335010141079,
    98.00107541859997,
    -56.67628574690703,
    13.931260938727968,
    -1.2391658386738125,
];
const NDTRI_Q0: &[f64] = &[
    1.0,
    1.9544885833814176,
    4.676279128988815,
    86.36024213908905,
    -225.46268785411937,
    200.26021238006066,
    -82.03722561683334,
    15.90562251262117,
    -1.1833162112133,
];
const NDTRI_P1: &[f64] = &[
    4.0554489230596245,
    31.525109459989388,
    57.16281922464213,
    44.08050738932008,
    14.684956192885803,
    2.1866330685079025,
    -0.1402560791713545,
    -0.03504246268278482,
    -0.0008574567851546854,
];
const NDTRI_Q1: &[f64] = &[
    1.0,
    15.779988325646675,
    45.39076351288792,
    41.3172038254672,
    15.04253856929075,
    2.504649462083094,
    -0.14218292285478779,
    -0.03808064076915783,
    -0.0009332594808954574,
];
const NDTRI_P2: &[f64] = &[
    3.2377489177694603,
    6.915228890689842,
    3.9388102529247444,
    1.3330346081580755,
    0.20148538954917908,
    0.012371663481782003,
    0.00030158155350823543,
    2.6580697468673755e-06,
    6.239745391849833e-09,
];
const NDTRI_Q2: &[f64] = &[
    1.0,
    6.02427039364742,
    3.6798356385616087,
    1.3770209948908132,
    0.21623699359449663,
    0.013420400608854318,
    0.00032801446468212774,
    2.8924786474538068e-06,
    6.790194080099813e-09,
];

const ERFC_P: &[f64] = &[
    2.461969814735305e-10,
    0.5641895648310689,
    7.463210564422699,
    48.63719709856814,
    196.5208329560771,
    526.4451949954773,
    934.5285271719576,
    1027.5518868951572,
    557.5353353693994,
];
const ERFC_Q: &[f64] = &[
    1.0,
    13.228195115474499,
    86.70721408859897,
    354.9377788878199,
    975.7085017432055,
    1823.9091668790973,
    2246.3376081871097,
    1656.6630919416134,
    557.5353408177277,
];
const ERFC_R_REV: &[f64] = &[
    2.9788666537210022,
    7.4097426995044895,
    6.160210979930536,
    5.019050422511805,
    1.275366707599781,
    0.5641895835477551,
];
const ERFC_S_REV: &[f64] = &[
    3.369076451000815,
    9.608968090632859,
    17.08144507475659,
    12.048953980809666,
    9.396035249380015,
    2.2605286322011726,
    1.0,
];

// ── Building blocks ─────────────────────────────────────────────────────────

fn float_input(
    ctx: &mut LoweringCtx<'_, '_>,
    name: &str,
    pos: usize,
) -> Result<(ValueId, DataType)> {
    let x = ctx.tensor_arg(name, pos)?;
    let orig_dt = ctx.builder.dtype(x);
    let target_dt = if orig_dt.is_float() {
        orig_dt
    } else {
        DataType::Float32
    };
    let compute_dt = match target_dt {
        DataType::Float64 => DataType::Float64,
        _ => DataType::Float32,
    };
    Ok((ctx.builder.cast(x, compute_dt), target_dt))
}

fn poly(builder: &mut IrBuilder<'_>, x: ValueId, coeffs: &[f64]) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let mut acc = builder.const_scalar(coeffs[0], dt)?;
    for &c in &coeffs[1..] {
        let p = builder.mul(acc, x);
        let cv = builder.const_scalar(c, dt)?;
        acc = builder.add(p, cv);
    }
    Ok(acc)
}

fn chebyshev(builder: &mut IrBuilder<'_>, x: ValueId, coeffs: &[f64]) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let mut current = builder.const_scalar(coeffs[0], dt)?;
    let mut previous = builder.const_scalar(0.0, dt)?;
    let mut older = previous;
    for &c in &coeffs[1..] {
        older = previous;
        previous = current;
        let xc = builder.mul(x, current);
        let diff = builder.sub(xc, older);
        let cv = builder.const_scalar(c, dt)?;
        current = builder.add(diff, cv);
    }
    let span = builder.sub(current, older);
    let half = builder.const_scalar(0.5, dt)?;
    Ok(builder.mul(span, half))
}

fn emit_erfc_scaled_pos(builder: &mut IrBuilder<'_>, abs_x: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(abs_x);
    let eight = builder.const_scalar(8.0, dt)?;
    let small_x = builder.min2(abs_x, eight);
    let large_x = builder.max2(abs_x, eight);
    let p_sm = poly(builder, small_x, ERFC_P)?;
    let q_sm = poly(builder, small_x, ERFC_Q)?;
    let medium = builder.div(p_sm, q_sm);
    let inv = builder.reciprocal(large_x);
    let r_lg = poly(builder, inv, ERFC_R_REV)?;
    let s_lg = poly(builder, inv, ERFC_S_REV)?;
    let v_1 = builder.div(r_lg, s_lg);
    let large = builder.mul(inv, v_1);
    let lt8 = builder.less(abs_x, eight);
    let res = builder.where_op(lt8, medium, large);
    let is_inf = builder.emit1("IsInf", vec![Some(abs_x)], DataType::Bool, Vec::new());
    let zero = builder.const_scalar(0.0, dt)?;
    Ok(builder.where_op(is_inf, zero, res))
}

fn emit_erfc(builder: &mut IrBuilder<'_>, x: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let abs_x = builder.abs(x);
    let scaled = emit_erfc_scaled_pos(builder, abs_x)?;
    let x_f64 = builder.cast(abs_x, DataType::Float64);
    let sc_f64 = builder.cast(scaled, DataType::Float64);
    let sq = builder.mul(x_f64, x_f64);
    let neg_sq = builder.neg(sq);
    let exp_neg = builder.exp(neg_sq);
    let tail_f64 = builder.mul(exp_neg, sc_f64);
    let tail = builder.cast(tail_f64, dt);

    let one = builder.const_scalar(1.0, dt)?;
    let two = builder.const_scalar(2.0, dt)?;
    let zero = builder.const_scalar(0.0, dt)?;
    let erf_abs = builder.erf(abs_x);
    let one_m_erf = builder.sub(one, erf_abs);
    let lt1 = builder.less(abs_x, one);
    let pos_res = builder.where_op(lt1, one_m_erf, tail);
    let neg_res = builder.sub(two, pos_res);
    let x_lt_0 = builder.less(x, zero);
    Ok(builder.where_op(x_lt_0, neg_res, pos_res))
}

fn emit_erfcx(builder: &mut IrBuilder<'_>, x: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let abs_x = builder.abs(x);
    let scaled = emit_erfc_scaled_pos(builder, abs_x)?;
    let one = builder.const_scalar(1.0, dt)?;
    let two = builder.const_scalar(2.0, dt)?;
    let zero = builder.const_scalar(0.0, dt)?;
    let sq = builder.mul(abs_x, abs_x);
    let exp_sq = builder.exp(sq);
    let erf_abs = builder.erf(abs_x);
    let one_m_erf = builder.sub(one, erf_abs);
    let small = builder.mul(exp_sq, one_m_erf);
    let lt1 = builder.less(abs_x, one);
    let pos = builder.where_op(lt1, small, scaled);
    let two_exp = builder.mul(exp_sq, two);
    let neg = builder.sub(two_exp, pos);
    let x_lt_0 = builder.less(x, zero);
    Ok(builder.where_op(x_lt_0, neg, pos))
}

fn emit_ndtri(builder: &mut IrBuilder<'_>, x: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let exp_m2 = (-2.0f64).exp();
    let thresh = builder.const_scalar(1.0 - exp_m2, dt)?;
    let exp_m2_v = builder.const_scalar(exp_m2, dt)?;
    let one = builder.const_scalar(1.0, dt)?;
    let zero = builder.const_scalar(0.0, dt)?;
    let half = builder.const_scalar(0.5, dt)?;
    let reflected = builder.greater(x, thresh);
    let one_m_x = builder.sub(one, x);
    let y = builder.where_op(reflected, one_m_x, x);

    let centered = builder.sub(y, half);
    let sq = builder.mul(centered, centered);
    let p0 = poly(builder, sq, NDTRI_P0)?;
    let q0 = poly(builder, sq, NDTRI_Q0)?;
    let ratio0 = builder.div(p0, q0);
    let sq_ratio = builder.mul(sq, ratio0);
    let c_sq_r = builder.mul(centered, sq_ratio);
    let sum_c = builder.add(centered, c_sq_r);
    let sqrt_2pi = builder.const_scalar((2.0 * PI).sqrt(), dt)?;
    let central = builder.mul(sum_c, sqrt_2pi);

    // Only substitute a safe placeholder on invalid/endpoint inputs (`y <= 0` or `y > exp(-2)`);
    // never clamp valid tiny positive values like `1e-40`!
    let y_gt_0 = builder.greater(y, zero);
    let y_le_em2 = builder.less_or_equal(y, exp_m2_v);
    let valid_tail = builder.and(y_gt_0, y_le_em2);
    let tail_y = builder.where_op(valid_tail, y, exp_m2_v);
    let neg2 = builder.const_scalar(-2.0, dt)?;
    let log_y = builder.log(tail_y);
    let v_2 = builder.mul(log_y, neg2);
    let root = builder.sqrt(v_2);
    let inv = builder.reciprocal(root);
    let p1_num = poly(builder, inv, NDTRI_P1)?;
    let p1_den = poly(builder, inv, NDTRI_Q1)?;
    let p1 = builder.div(p1_num, p1_den);
    let p2_num = poly(builder, inv, NDTRI_P2)?;
    let p2_den = poly(builder, inv, NDTRI_Q2)?;
    let p2 = builder.div(p2_num, p2_den);
    let eight = builder.const_scalar(8.0, dt)?;
    let lt8 = builder.less(root, eight);
    let p_sel = builder.where_op(lt8, p1, p2);
    let log_r = builder.log(root);
    let log_over_r = builder.div(log_r, root);
    let r_minus = builder.sub(root, log_over_r);
    let inv_p = builder.mul(inv, p_sel);
    let tail = builder.sub(r_minus, inv_p);

    let neg_tail = builder.neg(tail);
    let tail_signed = builder.where_op(reflected, tail, neg_tail);
    let gt_em2 = builder.greater(y, exp_m2_v);
    let mut res = builder.where_op(gt_em2, central, tail_signed);

    let neg_inf = builder.const_scalar(f64::NEG_INFINITY, dt)?;
    let pos_inf = builder.const_scalar(f64::INFINITY, dt)?;
    let nan_v = builder.const_scalar(f64::NAN, dt)?;
    let eq0 = builder.equal(x, zero);
    let eq1 = builder.equal(x, one);
    res = builder.where_op(eq0, neg_inf, res);
    res = builder.where_op(eq1, pos_inf, res);
    let v_3 = builder.less(x, zero);
    let v_4 = builder.greater(x, one);
    let oob = builder.or(v_3, v_4);
    Ok(builder.where_op(oob, nan_v, res))
}

fn emit_bessel_i(
    builder: &mut IrBuilder<'_>,
    x: ValueId,
    order: usize,
    scaled: bool,
) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let abs_x = builder.abs(x);
    let eight = builder.const_scalar(8.0, dt)?;
    let two = builder.const_scalar(2.0, dt)?;
    let thirty_two = builder.const_scalar(32.0, dt)?;
    let zero = builder.const_scalar(0.0, dt)?;
    let small_x = builder.min2(abs_x, eight);
    let large_x = builder.max2(abs_x, eight);

    let (a_tab, b_tab) = if order == 0 {
        (I0_A_F32, I0_B_F32)
    } else {
        (I1_A_F32, I1_B_F32)
    };
    let v_5 = builder.div(small_x, two);
    let sm_arg = builder.sub(v_5, two);
    let mut small = chebyshev(builder, sm_arg, a_tab)?;
    if order == 1 {
        small = builder.mul(small, small_x);
    }
    let v_6 = builder.div(thirty_two, large_x);
    let lg_arg = builder.sub(v_6, two);
    let v_7 = builder.sqrt(large_x);
    let lg_cheb = chebyshev(builder, lg_arg, b_tab)?;
    let large = builder.div(lg_cheb, v_7);
    let le8 = builder.less_or_equal(abs_x, eight);
    let mut res = builder.where_op(le8, small, large);
    if !scaled {
        let exp_abs = builder.exp(abs_x);
        res = builder.mul(exp_abs, res);
    }
    if order == 1 {
        let x_lt_0 = builder.less(x, zero);
        let neg_res = builder.neg(res);
        res = builder.where_op(x_lt_0, neg_res, res);
    }
    Ok(res)
}

fn emit_bessel_j(builder: &mut IrBuilder<'_>, x: ValueId, order: usize) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let abs_x = builder.abs(x);
    let five = builder.const_scalar(5.0, dt)?;
    let zero = builder.const_scalar(0.0, dt)?;
    let small_x = builder.min2(abs_x, five);
    let large_x = builder.max2(abs_x, five);
    let sq = builder.mul(small_x, small_x);

    let (r0, r1, rp, rq, pp, pq, qp, qq, phase_off) = if order == 0 {
        (
            5.78318596294678452118,
            30.4712623436620863991,
            J0_RP,
            J0_RQ,
            J0_PP,
            J0_PQ,
            J0_QP,
            J0_QQ,
            0.25 * PI,
        )
    } else {
        (
            14.6819706421238932572,
            49.2184563216946036703,
            J1_RP,
            J1_RQ,
            J1_PP,
            J1_PQ,
            J1_QP,
            J1_QQ,
            0.75 * PI,
        )
    };
    let r0_v = builder.const_scalar(r0, dt)?;
    let r1_v = builder.const_scalar(r1, dt)?;
    let v_8 = builder.sub(sq, r0_v);
    let v_9 = builder.sub(sq, r1_v);
    let roots = builder.mul(v_8, v_9);
    let rp_val = poly(builder, sq, rp)?;
    let rq_val = poly(builder, sq, rq)?;
    let frac = builder.div(rp_val, rq_val);
    let mut small = builder.mul(roots, frac);
    if order == 1 {
        small = builder.mul(small, small_x);
    } else {
        let eps = builder.const_scalar(1e-5, dt)?;
        let one = builder.const_scalar(1.0, dt)?;
        let four = builder.const_scalar(4.0, dt)?;
        let v_10 = builder.div(sq, four);
        let near0 = builder.sub(one, v_10);
        let lt_eps = builder.less(small_x, eps);
        small = builder.where_op(lt_eps, near0, small);
    }

    let inv = builder.div(five, large_x);
    let inv2 = builder.mul(inv, inv);
    let pp_val = poly(builder, inv2, pp)?;
    let pq_val = poly(builder, inv2, pq)?;
    let p = builder.div(pp_val, pq_val);
    let qp_val = poly(builder, inv2, qp)?;
    let qq_val = poly(builder, inv2, qq)?;
    let q = builder.div(qp_val, qq_val);
    let phase_c = builder.const_scalar(phase_off, dt)?;
    let phase = builder.sub(large_x, phase_c);
    let cos_p = builder.emit1("Cos", vec![Some(phase)], dt, Vec::new());
    let sin_p = builder.emit1("Sin", vec![Some(phase)], dt, Vec::new());
    let p_cos = builder.mul(p, cos_p);
    let v_11 = builder.mul(inv, q);
    let iq_sin = builder.mul(v_11, sin_p);
    let comb = builder.sub(p_cos, iq_sin);
    let coeff = builder.const_scalar(FRAC_2_PI.sqrt(), dt)?;
    let v_12 = builder.mul(comb, coeff);
    let v_13 = builder.sqrt(large_x);
    let large = builder.div(v_12, v_13);

    let le5 = builder.less_or_equal(abs_x, five);
    let mut res = builder.where_op(le5, small, large);
    if order == 1 {
        let x_lt_0 = builder.less(x, zero);
        let neg_res = builder.neg(res);
        res = builder.where_op(x_lt_0, neg_res, res);
    }
    Ok(res)
}

/// Bessel Y0 / Y1 (Abramowitz & Stegun 9.4.2–9.4.6 / Cephes).
fn emit_bessel_y(builder: &mut IrBuilder<'_>, x: ValueId, order: usize) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let zero = builder.const_scalar(0.0, dt)?;
    let eight = builder.const_scalar(8.0, dt)?;
    let nan_v = builder.const_scalar(f64::NAN, dt)?;
    let neg_inf = builder.const_scalar(f64::NEG_INFINITY, dt)?;
    let v_14 = builder.const_scalar(1e-30, dt)?;
    let safe_x = builder.max2(x, v_14);
    let small_x = builder.min2(safe_x, eight);
    let large_x = builder.max2(safe_x, eight);

    let (small, large) = if order == 0 {
        let sq = builder.mul(small_x, small_x);
        let num = poly(
            builder,
            sq,
            &[
                -2957821389.0,
                7062834065.0,
                -512359803.6,
                10879881.29,
                -86327.92757,
                228.4622733,
            ]
            .iter()
            .rev()
            .copied()
            .collect::<Vec<_>>(),
        )?;
        let den = poly(
            builder,
            sq,
            &[
                40076544269.0,
                745249964.8,
                7189466.438,
                47447.26470,
                226.1030244,
                1.0,
            ]
            .iter()
            .rev()
            .copied()
            .collect::<Vec<_>>(),
        )?;
        let j0_s = emit_bessel_j(builder, small_x, 0)?;
        let v_15 = builder.const_scalar(FRAC_2_PI, dt)?;
        let v_16 = builder.log(small_x);
        let v_17 = builder.mul(j0_s, v_16);
        let log_term = builder.mul(v_15, v_17);
        let v_18 = builder.div(num, den);
        let sm = builder.add(v_18, log_term);

        let inv = builder.div(eight, large_x);
        let inv2 = builder.mul(inv, inv);
        let v_19 = builder.const_scalar(0.7853981633974483, dt)?;
        let phase = builder.sub(large_x, v_19);
        let p0 = poly(
            builder,
            inv2,
            &[
                2.093887211e-7,
                -2.073370639e-6,
                2.734510407e-5,
                -0.001098628627,
                1.0,
            ],
        )?;
        let q0 = poly(
            builder,
            inv2,
            &[
                -9.34945152e-8,
                7.621095161e-7,
                -6.911147651e-6,
                0.0001430488765,
                -0.01562499995,
            ],
        )?;
        let sin_p = builder.emit1("Sin", vec![Some(phase)], dt, Vec::new());
        let cos_p = builder.emit1("Cos", vec![Some(phase)], dt, Vec::new());
        let v_20 = builder.const_scalar(FRAC_2_PI, dt)?;
        let v_21 = builder.div(v_20, large_x);
        let amp = builder.sqrt(v_21);
        let v_22 = builder.mul(sin_p, p0);
        let v_23 = builder.mul(cos_p, q0);
        let v_24 = builder.mul(inv, v_23);
        let v_25 = builder.add(v_22, v_24);
        let lg = builder.mul(amp, v_25);
        (sm, lg)
    } else {
        let sq = builder.mul(small_x, small_x);
        let num = poly(
            builder,
            sq,
            &[
                -4.900604943e12,
                1.275274390e12,
                -5.153438139e10,
                7.349264551e8,
                -4.237922726e6,
                8511.937935,
            ]
            .iter()
            .rev()
            .copied()
            .collect::<Vec<_>>(),
        )?;
        let den = poly(
            builder,
            sq,
            &[
                2.499580570e13,
                4.244419664e11,
                3.733650367e9,
                2.245904002e7,
                1.020426050e5,
                354.9632885,
                1.0,
            ]
            .iter()
            .rev()
            .copied()
            .collect::<Vec<_>>(),
        )?;
        let j1_s = emit_bessel_j(builder, small_x, 1)?;
        let v_26 = builder.const_scalar(FRAC_2_PI, dt)?;
        let v_27 = builder.log(small_x);
        let v_28 = builder.mul(j1_s, v_27);
        let v_29 = builder.reciprocal(small_x);
        let v_30 = builder.sub(v_28, v_29);
        let log_term = builder.mul(v_26, v_30);
        let v_31 = builder.div(num, den);
        let v_32 = builder.mul(small_x, v_31);
        let sm = builder.add(v_32, log_term);

        let inv = builder.div(eight, large_x);
        let inv2 = builder.mul(inv, inv);
        let v_33 = builder.const_scalar(2.356194490192345, dt)?;
        let phase = builder.sub(large_x, v_33);
        let p1 = poly(
            builder,
            inv2,
            &[
                -2.40337019e-7,
                2.457520174e-6,
                -3.516396496e-5,
                0.00183105,
                1.0,
            ],
        )?;
        let q1 = poly(
            builder,
            inv2,
            &[
                1.05787412e-7,
                -8.8228987e-7,
                8.449199096e-6,
                -0.0002002690873,
                0.04687499995,
            ],
        )?;
        let sin_p = builder.emit1("Sin", vec![Some(phase)], dt, Vec::new());
        let cos_p = builder.emit1("Cos", vec![Some(phase)], dt, Vec::new());
        let v_34 = builder.const_scalar(FRAC_2_PI, dt)?;
        let v_35 = builder.div(v_34, large_x);
        let amp = builder.sqrt(v_35);
        let v_36 = builder.mul(sin_p, p1);
        let v_37 = builder.mul(cos_p, q1);
        let v_38 = builder.mul(inv, v_37);
        let v_39 = builder.add(v_36, v_38);
        let lg = builder.mul(amp, v_39);
        (sm, lg)
    };

    let le8 = builder.less_or_equal(x, eight);
    let mut res = builder.where_op(le8, small, large);
    let eq0 = builder.equal(x, zero);
    let lt0 = builder.less(x, zero);
    res = builder.where_op(eq0, neg_inf, res);
    Ok(builder.where_op(lt0, nan_v, res))
}

/// Modified Bessel K0 / K1 and scaled `exp(x) * K{0,1}(x)` (Abramowitz & Stegun 9.8.5–9.8.8).
fn emit_bessel_k(
    builder: &mut IrBuilder<'_>,
    x: ValueId,
    order: usize,
    scaled: bool,
) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let zero = builder.const_scalar(0.0, dt)?;
    let one = builder.const_scalar(1.0, dt)?;
    let two = builder.const_scalar(2.0, dt)?;
    let ln2 = builder.const_scalar(LN_2, dt)?;
    let nan_v = builder.const_scalar(f64::NAN, dt)?;
    let pos_inf = builder.const_scalar(f64::INFINITY, dt)?;
    // Preserve valid tiny positive inputs (like 1e-40) without clamping; only substitute a safe
    // placeholder when `x <= 0` (which is overwritten by +inf / NaN below).
    let x_pos = builder.greater(x, zero);
    let safe_x = builder.where_op(x_pos, x, one);
    let small_x = builder.min2(safe_x, two);
    let large_x = builder.max2(safe_x, two);

    let (small, large_scaled) = if order == 0 {
        let t = builder.div(small_x, two);
        let t2 = builder.mul(t, t);
        let p = poly(
            builder,
            t2,
            &[
                0.00000740,
                0.00010750,
                0.00262698,
                0.03488590,
                0.23069756,
                0.42278420,
                -0.57721566,
            ],
        )?;
        let i0_s = emit_bessel_i(builder, small_x, 0, false)?;
        // Compute log(x / 2) as log(x) - log(2) so tiny positive x never underflows before log.
        let log_sx = builder.log(small_x);
        let log_t = builder.sub(log_sx, ln2);
        let v_41 = builder.mul(log_t, i0_s);
        let k0_s = builder.sub(p, v_41);
        let sm = if scaled {
            let v_42 = builder.exp(small_x);
            builder.mul(v_42, k0_s)
        } else {
            k0_s
        };

        let u = builder.div(two, large_x);
        let q = poly(
            builder,
            u,
            &[
                0.00053208,
                -0.00251540,
                0.00587872,
                -0.01062446,
                0.02189568,
                -0.07832358,
                1.25331414,
            ],
        )?;
        let v_43 = builder.sqrt(large_x);
        let lg = builder.div(q, v_43);
        (sm, lg)
    } else {
        let t = builder.div(small_x, two);
        let t2 = builder.mul(t, t);
        let p = poly(
            builder,
            t2,
            &[
                -0.00004686,
                -0.00110404,
                -0.01919402,
                -0.18156897,
                -0.67278579,
                0.15443144,
                1.0,
            ],
        )?;
        let i1_s = emit_bessel_i(builder, small_x, 1, false)?;
        let log_sx = builder.log(small_x);
        let log_t = builder.sub(log_sx, ln2);
        let v_44 = builder.mul(log_t, i1_s);
        let v_45 = builder.div(p, small_x);
        let k1_s = builder.add(v_44, v_45);
        let sm = if scaled {
            let v_46 = builder.exp(small_x);
            builder.mul(v_46, k1_s)
        } else {
            k1_s
        };

        let u = builder.div(two, large_x);
        let q = poly(
            builder,
            u,
            &[
                -0.00068245,
                0.00325614,
                -0.00780353,
                0.01504268,
                -0.03655620,
                0.23498619,
                1.25331414,
            ],
        )?;
        let v_47 = builder.sqrt(large_x);
        let lg = builder.div(q, v_47);
        (sm, lg)
    };

    let large = if scaled {
        large_scaled
    } else {
        let neg_lx = builder.neg(large_x);
        let v_48 = builder.exp(neg_lx);
        builder.mul(v_48, large_scaled)
    };

    let le2 = builder.less_or_equal(x, two);
    let mut res = builder.where_op(le2, small, large);
    let eq0 = builder.equal(x, zero);
    let lt0 = builder.less(x, zero);
    let is_nan = builder.emit1("IsNaN", vec![Some(x)], DataType::Bool, Vec::new());
    res = builder.where_op(eq0, pos_inf, res);
    res = builder.where_op(lt0, nan_v, res);
    Ok(builder.where_op(is_nan, nan_v, res))
}

fn emit_lgamma(builder: &mut IrBuilder<'_>, x: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let zero = builder.const_scalar(0.0, dt)?;
    let half = builder.const_scalar(0.5, dt)?;
    let one = builder.const_scalar(1.0, dt)?;
    let reflected = builder.less(x, zero);
    let v_49 = builder.greater(x, zero);
    let v_50 = builder.less(x, half);
    let small_pos = builder.and(v_49, v_50);
    let one_m_x = builder.sub(one, x);
    let x_p_1 = builder.add(x, one);
    let mut y = builder.where_op(reflected, one_m_x, x);
    y = builder.where_op(small_pos, x_p_1, y);

    let inv = builder.reciprocal(y);
    let num = poly(builder, inv, LANCZOS_NUM_REV)?;
    let den = poly(builder, inv, LANCZOS_DENOM_REV)?;
    let lanczos = builder.div(num, den);
    let g_shift = builder.const_scalar(5.524680040776729583740234375, dt)?;
    let y_plus_g = builder.add(y, g_shift);
    let log_yg = builder.log(y_plus_g);
    let log_yg_m1 = builder.sub(log_yg, one);
    let y_m_half = builder.sub(y, half);
    let v_51 = builder.mul(y_m_half, log_yg_m1);
    let v_52 = builder.log(lanczos);
    let base = builder.add(v_51, v_52);

    let fl = builder.floor(x);
    let frac = builder.sub(x, fl);
    let pi_v = builder.const_scalar(PI, dt)?;
    let log_pi = builder.const_scalar(PI.ln(), dt)?;
    let v_53 = builder.mul(frac, pi_v);
    let sin_f = builder.emit1("Sin", vec![Some(v_53)], dt, Vec::new());
    let abs_sin = builder.abs(sin_f);
    let log_sin = builder.log(abs_sin);
    let v_54 = builder.sub(log_pi, log_sin);
    let refl_val = builder.sub(v_54, base);

    let mut res = builder.where_op(reflected, refl_val, base);
    let safe_x = builder.where_op(small_pos, x, one);
    let v_55 = builder.log(safe_x);
    let sm_val = builder.sub(res, v_55);
    res = builder.where_op(small_pos, sm_val, res);

    let v_56 = builder.less_or_equal(x, zero);
    let v_57 = builder.equal(x, fl);
    let poles = builder.and(v_56, v_57);
    let is_inf = builder.emit1("IsInf", vec![Some(x)], DataType::Bool, Vec::new());
    let pos_inf = builder.const_scalar(f64::INFINITY, dt)?;
    let v_58 = builder.or(poles, is_inf);
    Ok(builder.where_op(v_58, pos_inf, res))
}

fn emit_digamma(builder: &mut IrBuilder<'_>, x: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let zero = builder.const_scalar(0.0, dt)?;
    let half = builder.const_scalar(0.5, dt)?;
    let one = builder.const_scalar(1.0, dt)?;
    let ten = builder.const_scalar(10.0, dt)?;
    let reflected = builder.less(x, zero);
    let v_59 = builder.sub(one, x);
    let y = builder.where_op(reflected, v_59, x);
    let shift = builder.less(y, ten);
    let safe_y = builder.where_op(shift, y, ten);

    let mut corr = builder.const_scalar(0.0, dt)?;
    for k in 0..10 {
        let kv = builder.const_scalar(k as f64, dt)?;
        let denom = builder.add(safe_y, kv);
        let term = builder.reciprocal(denom);
        corr = builder.sub(corr, term);
    }
    let v_60 = builder.add(y, ten);
    let large = builder.where_op(shift, v_60, y);
    let inv = builder.reciprocal(large);
    let inv2 = builder.mul(inv, inv);
    let asymp_poly = poly(
        builder,
        inv2,
        &[
            1.0 / 12.0,
            -691.0 / 32760.0,
            1.0 / 132.0,
            -1.0 / 240.0,
            1.0 / 252.0,
            -1.0 / 120.0,
            1.0 / 12.0,
        ],
    )?;
    let asymp = builder.mul(inv2, asymp_poly);
    let v_61 = builder.log(large);
    let v_62 = builder.mul(inv, half);
    let v_63 = builder.sub(v_61, v_62);
    let mut res = builder.sub(v_63, asymp);
    let corr_sel = builder.where_op(shift, corr, zero);
    res = builder.add(res, corr_sel);

    let fl = builder.floor(x);
    let ce = builder.ceil(x);
    let frac = builder.sub(x, ce);
    let pi_v = builder.const_scalar(PI, dt)?;
    let v_64 = builder.mul(frac, pi_v);
    let tan_f = builder.emit1("Tan", vec![Some(v_64)], dt, Vec::new());
    let v_65 = builder.div(pi_v, tan_f);
    let refl_res = builder.sub(res, v_65);
    res = builder.where_op(reflected, refl_res, res);
    let v_66 = builder.equal(x, fl);
    let neg_int = builder.and(reflected, v_66);
    let nan_v = builder.const_scalar(f64::NAN, dt)?;
    res = builder.where_op(neg_int, nan_v, res);
    let neg_one = builder.const_scalar(-1.0, dt)?;
    let eq0 = builder.equal(x, zero);
    let v_67 = builder.div(neg_one, x);
    Ok(builder.where_op(eq0, v_67, res))
}

/// Hurwitz zeta `zeta(s, q)` computed in Float64: dynamically shifts any negative non-integer
/// `q` via `Loop` until `q + k > 0` (0 iterations when `q > 0`), then applies a 12-term direct
/// sum + Euler-Maclaurin tail.
fn emit_zeta(ctx: &mut LoweringCtx<'_, '_>, s_in: ValueId, q_in: ValueId) -> Result<ValueId> {
    let dt = DataType::Float64;
    let s_raw = ctx.builder.cast(s_in, dt);
    let q_raw = ctx.builder.cast(q_in, dt);
    let zero = ctx.builder.const_f64(0.0);
    let half = ctx.builder.const_f64(0.5);
    let one = ctx.builder.const_f64(1.0);
    let nan_v = ctx.builder.const_f64(f64::NAN);
    let inf_v = ctx.builder.const_f64(f64::INFINITY);

    // Broadcast `s` and `q` to their common shape so loop carries have a single static rank/shape.
    let q_sh = ctx.builder.shape(q_raw, None, None);
    let q_zeros = ctx.builder.constant_of_shape(q_sh, 0.0, dt)?;
    let s = ctx.builder.add(s_raw, q_zeros);
    let common_sh = ctx.builder.shape(s, None, None);
    let q = ctx.builder.expand(q_raw, common_sh);

    let q_fl = ctx.builder.floor(q);
    let s_fl = ctx.builder.floor(s);
    let v_68 = ctx.builder.greater(q, zero);
    let v_69 = ctx.builder.equal(q, q_fl);
    let v_70 = ctx.builder.not(v_69);
    let v_71 = ctx.builder.equal(s, s_fl);
    let v_72 = ctx.builder.and(v_70, v_71);
    let valid_q = ctx.builder.or(v_68, v_72);
    let v_73 = ctx.builder.greater(s, one);
    let valid = ctx.builder.and(v_73, valid_q);
    let init_q = ctx.builder.where_op(valid, q, one);
    let neg_s = ctx.builder.neg(s);

    // Dynamically shift negative non-integer `q` by +1 until `cur_q > 0`, accumulating `cur_q^(-s)`.
    // For positive `q`, `init_cond` is false and the loop runs 0 iterations.
    let q_le_0 = ctx.builder.less_or_equal(init_q, zero);
    let init_active = ctx.builder.and(valid, q_le_0);
    let init_sum = ctx.builder.constant_of_shape(common_sh, 0.0, dt)?;
    let (safe_q, neg_shift_sum) =
        run_zeta_shift_loop(ctx, s, neg_s, init_q, init_sum, init_active)?;

    // Sum first M=12 terms `sum_{k=0}^{11} (safe_q + k)^(-s)` then Euler-Maclaurin tail from `a = safe_q + 12`.
    let mut total = neg_shift_sum;
    for k in 0..12 {
        let kv = ctx.builder.const_f64(k as f64);
        let base = ctx.builder.add(safe_q, kv);
        let term = ctx.builder.pow(base, neg_s);
        total = ctx.builder.add(total, term);
    }
    let v_74 = ctx.builder.const_f64(12.0);
    let a = ctx.builder.add(safe_q, v_74);
    let mut last = ctx.builder.pow(a, neg_s);
    let s_m_1 = ctx.builder.sub(s, one);
    let v_75 = ctx.builder.div(a, s_m_1);
    let v_76 = ctx.builder.add(v_75, half);
    let tail_lead = ctx.builder.mul(last, v_76);
    let mut res = ctx.builder.add(total, tail_lead);

    let mut rising = one;
    let coeffs: &[f64] = &[
        12.0,
        -720.0,
        30240.0,
        -1209600.0,
        47900160.0,
        -1.8924375803183791606e9,
        7.47242496e10,
    ];
    for (i, &c) in coeffs.iter().enumerate() {
        let v_77 = ctx.builder.const_f64((2 * i) as f64);
        let s_2i = ctx.builder.add(s, v_77);
        rising = ctx.builder.mul(rising, s_2i);
        last = ctx.builder.div(last, a);
        let cv = ctx.builder.const_f64(c);
        let v_78 = ctx.builder.mul(rising, last);
        let term = ctx.builder.div(v_78, cv);
        res = ctx.builder.add(res, term);
        let v_79 = ctx.builder.const_f64((2 * i + 1) as f64);
        let s_2i1 = ctx.builder.add(s, v_79);
        rising = ctx.builder.mul(rising, s_2i1);
        last = ctx.builder.div(last, a);
    }

    res = ctx.builder.where_op(valid, res, nan_v);
    let v_80 = ctx.builder.less_or_equal(q, zero);
    let v_81 = ctx.builder.equal(q, q_fl);
    let nonpos_int_q = ctx.builder.and(v_80, v_81);
    res = ctx.builder.where_op(nonpos_int_q, inf_v, res);
    let v_82 = ctx.builder.less(s, one);
    res = ctx.builder.where_op(v_82, nan_v, res);
    let v_83 = ctx.builder.equal(s, one);
    Ok(ctx.builder.where_op(v_83, inf_v, res))
}

fn run_zeta_shift_loop(
    ctx: &mut LoweringCtx<'_, '_>,
    s: ValueId,
    neg_s: ValueId,
    init_q: ValueId,
    init_sum: ValueId,
    init_active: ValueId,
) -> Result<(ValueId, ValueId)> {
    let mut body = Graph::new();
    body.name = ctx.builder.fresh_name("zeta_shift_body");
    body.ir_version = Some(DEFAULT_IMPORT_IR_VERSION);
    body.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);

    let visible = ctx.builder.visible_value_names();
    let start_id = ctx.builder.next_id();
    let end_id;
    {
        let mut sub = IrBuilder::new_child(&mut body, start_id, visible);
        let iter_n = sub.fresh_name("iter");
        let iter = sub
            .graph
            .create_named_value(iter_n, DataType::Int64, Vec::new());
        sub.graph.add_input(iter);
        let cond_n = sub.fresh_name("cond");
        let cond_in = sub
            .graph
            .create_named_value(cond_n, DataType::Bool, Vec::new());
        sub.graph.add_input(cond_in);
        let cur_q = add_loop_formal(ctx.builder, &mut sub, "cur_q", init_q);
        let acc = add_loop_formal(ctx.builder, &mut sub, "acc", init_sum);

        let cap_s = create_loop_capture(ctx.builder, &mut sub, s);
        let cap_neg_s = create_loop_capture(ctx.builder, &mut sub, neg_s);

        let zero = sub.const_f64(0.0);
        let one = sub.const_f64(1.0);
        let neg_one = sub.const_f64(-1.0);
        let two = sub.const_f64(2.0);
        let active = sub.less_or_equal(cur_q, zero);
        let abs_q = sub.abs(cur_q);
        let safe_abs_q = sub.where_op(active, abs_q, one);
        let mag = sub.pow(safe_abs_q, cap_neg_s);
        // For integer `s`, (-|q|)^(-s) = (-1)^s * |q|^(-s).
        let half_s = sub.div(cap_s, two);
        let half_s_fl = sub.floor(half_s);
        let is_even = sub.equal(half_s, half_s_fl);
        let neg_mag = sub.mul(neg_one, mag);
        let signed_term = sub.where_op(is_even, mag, neg_mag);
        let addend = sub.where_op(active, signed_term, zero);
        let next_acc = sub.add(acc, addend);
        let q_plus_1 = sub.add(cur_q, one);
        let next_q = sub.where_op(active, q_plus_1, cur_q);
        let still_neg = sub.less_or_equal(next_q, zero);
        let cond_out = any_true(&mut sub, still_neg);

        sub.graph.add_output(cond_out);
        sub.graph.add_output(next_q);
        sub.graph.add_output(next_acc);
        end_id = sub.next_id();
    }
    ctx.builder.advance_next_id(end_id);

    // Compute exact required iteration count dynamically: `max_elem(ceil(max(0, 1 - active_q)))`
    // so any finite negative `q` shifts strictly positive before the Euler-Maclaurin tail with no
    // fixed iteration cap.
    let zero_f = ctx.builder.const_f64(0.0);
    let one_f = ctx.builder.const_f64(1.0);
    let active_q = ctx.builder.where_op(init_active, init_q, one_f);
    let one_minus_q = ctx.builder.sub(one_f, active_q);
    let nonneg = ctx.builder.max2(zero_f, one_minus_q);
    let needed_f = ctx
        .builder
        .emit1("Ceil", vec![Some(nonneg)], DataType::Float64, Vec::new());
    let max_needed_f = ctx
        .builder
        .reduce("ReduceMax", needed_f, None, false, false);
    let max_trips = ctx.builder.cast(max_needed_f, DataType::Int64);
    let init_cond = any_true(ctx.builder, init_active);
    let outs = ctx.builder.emit_with_subgraphs(
        "Loop",
        vec![
            Some(max_trips),
            Some(init_cond),
            Some(init_q),
            Some(init_sum),
        ],
        &[DataType::Float64, DataType::Float64],
        Vec::new(),
        vec![("body", body)],
    );
    Ok((outs[0], outs[1]))
}

/// Regularized incomplete gamma `gammainc(a, x)` / `gammaincc(a, x)` via ONNX `Loop` series +
/// Lentz continued fraction (matching `_special_math.py`).
fn emit_igamma(
    ctx: &mut LoweringCtx<'_, '_>,
    a_in: ValueId,
    x_in: ValueId,
    complement: bool,
) -> Result<ValueId> {
    let dt = DataType::Float64;
    let a = ctx.builder.cast(a_in, dt);
    let x = ctx.builder.cast(x_in, dt);
    // Broadcast a and x to common shape without multiplying inf by 0.
    let x_sh = ctx.builder.shape(x, None, None);
    let b_zeros = ctx.builder.constant_of_shape(x_sh, 0.0, dt)?;
    let a = ctx.builder.add(a, b_zeros);
    let common_sh = ctx.builder.shape(a, None, None);
    let x = ctx.builder.expand(x, common_sh);

    let zero = ctx.builder.const_f64(0.0);
    let one = ctx.builder.const_f64(1.0);
    let nan_v = ctx.builder.const_f64(f64::NAN);
    let a_inf = ctx
        .builder
        .emit1("IsInf", vec![Some(a)], DataType::Bool, Vec::new());
    let x_inf = ctx
        .builder
        .emit1("IsInf", vec![Some(x)], DataType::Bool, Vec::new());
    let v_84 = ctx.builder.greater(a, zero);
    let v_85 = ctx.builder.greater(x, zero);
    let v_86 = ctx.builder.or(a_inf, x_inf);
    let v_87 = ctx.builder.not(v_86);
    let v_84_85 = ctx.builder.and(v_84, v_85);
    let valid = ctx.builder.and(v_84_85, v_87);
    let safe_a = ctx.builder.where_op(valid, a, one);
    let safe_x = ctx.builder.where_op(valid, x, one);
    let v_88 = ctx.builder.add(safe_a, one);
    let lower = ctx.builder.less(safe_x, v_88);

    // Temme uniform asymptotic expansion for large `a >= 500` near `x ≈ a` (`0.25*a < x < 2.0*a`),
    // where power-series/CF require O(sqrt(a)) iterations.
    let c500 = ctx.builder.const_f64(500.0);
    let qtr = ctx.builder.const_f64(0.25);
    let two = ctx.builder.const_f64(2.0);
    let a_ge_500 = ctx.builder.greater_or_equal(safe_a, c500);
    let lam_raw = ctx.builder.div(safe_x, safe_a);
    let lam_gt_qtr = ctx.builder.greater(lam_raw, qtr);
    let lam_lt_2 = ctx.builder.less(lam_raw, two);
    let lam_in_band = ctx.builder.and(lam_gt_qtr, lam_lt_2);
    let temme_cond = ctx.builder.and(a_ge_500, lam_in_band);
    let use_temme = ctx.builder.and(valid, temme_cond);
    let not_temme = ctx.builder.not(use_temme);

    // Series loop for x < a + 1 (excluding Temme band): sum_{k=0..} x^k / prod_{j=1..k}(a + j)
    let valid_loop = ctx.builder.and(valid, not_temme);
    let series_active = ctx.builder.and(valid_loop, lower);
    let one_tensor = ctx.builder.constant_of_shape(common_sh, 1.0, dt)?;
    let (_, summed, _) = run_igamma_series_loop(ctx, safe_a, safe_x, one_tensor, series_active)?;

    let v_89 = ctx.builder.log(safe_x);
    let v_90 = ctx.builder.mul(safe_a, v_89);
    let v_91 = ctx.builder.sub(v_90, safe_x);
    let lg_safe_a = emit_lgamma(ctx.builder, safe_a)?;
    let log_factor = ctx.builder.sub(v_91, lg_safe_a);
    let v_92 = ctx.builder.log(safe_a);
    let v_93 = ctx.builder.sub(log_factor, v_92);
    let v_94 = ctx.builder.exp(v_93);
    let p_val = ctx.builder.mul(summed, v_94);

    // Continued fraction loop for x >= a + 1 (excluding Temme band, Lentz's method)
    let v_95 = ctx.builder.not(lower);
    let frac_active = ctx.builder.and(valid_loop, v_95);
    let v_96 = ctx.builder.add(safe_x, one);
    let b0_inner = ctx.builder.sub(v_96, safe_a);
    let b0 = ctx.builder.where_op(frac_active, b0_inner, one);
    let c0 = ctx.builder.constant_of_shape(common_sh, 1e300, dt)?;
    let d0 = ctx.builder.reciprocal(b0);
    let h = run_igamma_cf_loop(ctx, safe_a, b0, c0, d0, frac_active)?;
    let v_97 = ctx.builder.exp(log_factor);
    let q_val = ctx.builder.mul(v_97, h);

    let loop_res = if complement {
        let one_minus_p = ctx.builder.sub(one, p_val);
        ctx.builder.where_op(lower, one_minus_p, q_val)
    } else {
        let one_minus_q = ctx.builder.sub(one, q_val);
        ctx.builder.where_op(lower, p_val, one_minus_q)
    };

    // Temme asymptotic value:
    //   Q(a, x) = 0.5 * erfc(eta * sqrt(a / 2)) + exp(-0.5 * a * eta^2) / sqrt(2*pi*a) * (c0 + c1/a)
    //   P(a, x) = 0.5 * erfc(-eta * sqrt(a / 2)) - exp(-0.5 * a * eta^2) / sqrt(2*pi*a) * (c0 + c1/a)
    let temme_val = emit_igamma_temme(ctx.builder, safe_a, lam_raw, use_temme, complement)?;
    let mut res = ctx.builder.where_op(use_temme, temme_val, loop_res);

    let low = ctx.builder.const_f64(if complement { 0.0 } else { 1.0 });
    let high = ctx.builder.const_f64(if complement { 1.0 } else { 0.0 });
    let a_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(a)], DataType::Bool, Vec::new());
    let x_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(x)], DataType::Bool, Vec::new());
    let v_98 = ctx.builder.or(a_nan, x_nan);
    res = ctx.builder.where_op(v_98, nan_v, res);
    res = ctx.builder.where_op(x_inf, low, res);
    let a_inf_val = ctx.builder.where_op(x_inf, nan_v, high);
    res = ctx.builder.where_op(a_inf, a_inf_val, res);
    let v_99 = ctx.builder.equal(x, zero);
    res = ctx.builder.where_op(v_99, high, res);
    let v_100 = ctx.builder.greater(x, zero);
    let a0_val = ctx.builder.where_op(v_100, low, nan_v);
    let v_101 = ctx.builder.equal(a, zero);
    res = ctx.builder.where_op(v_101, a0_val, res);
    let a_lt0 = ctx.builder.less(a, zero);
    let x_lt0 = ctx.builder.less(x, zero);
    let neg = ctx.builder.or(a_lt0, x_lt0);
    Ok(ctx.builder.where_op(neg, nan_v, res))
}

fn emit_igamma_temme(
    builder: &mut IrBuilder<'_>,
    safe_a: ValueId,
    lam_raw: ValueId,
    use_temme: ValueId,
    complement: bool,
) -> Result<ValueId> {
    let dt = DataType::Float64;
    let zero = builder.const_f64(0.0);
    let half = builder.const_f64(0.5);
    let neg_half = builder.const_f64(-0.5);
    let one = builder.const_f64(1.0);
    let two = builder.const_f64(2.0);
    let twelve = builder.const_f64(12.0);
    let two_pi = builder.const_f64(2.0 * PI);
    let small_mu_thresh = builder.const_f64(1e-4);
    let c1_thresh = builder.const_f64(1e-2);

    let lam = builder.where_op(use_temme, lam_raw, one);
    let mu = builder.sub(lam, one);
    let abs_mu = builder.abs(mu);
    let mu_small = builder.less(abs_mu, small_mu_thresh);
    let mu_safe = builder.where_op(mu_small, one, mu);

    // Exact phi = mu - log1p(mu), eta = sign(mu) * sqrt(2 * phi)
    let log1p_mu = builder.emit1("Log1p", vec![Some(mu)], dt, Vec::new());
    let phi_raw = builder.sub(mu, log1p_mu);
    let phi_pos = builder.max2(phi_raw, zero);
    let two_phi = builder.mul(two, phi_pos);
    let eta_mag = builder.sqrt(two_phi);
    let mu_neg = builder.less(mu, zero);
    let neg_eta_mag = builder.neg(eta_mag);
    let eta_exact = builder.where_op(mu_neg, neg_eta_mag, eta_mag);

    // Cancellation-free Taylor for |mu| < 1e-4
    let eta_poly = poly(
        builder,
        mu,
        &[4331.0 / 38880.0, -73.0 / 540.0, 7.0 / 36.0, -1.0 / 3.0, 1.0],
    )?;
    let eta_taylor = builder.mul(mu, eta_poly);
    let eta = builder.where_op(mu_small, eta_taylor, eta_exact);

    // c0(eta) = 1/mu - 1/eta (Taylor when |mu| < 1e-4)
    let eta_safe = builder.where_op(mu_small, one, eta);
    let inv_mu = builder.reciprocal(mu_safe);
    let inv_eta = builder.reciprocal(eta_safe);
    let c0_exact = builder.sub(inv_mu, inv_eta);
    let c0_taylor = poly(
        builder,
        eta,
        &[
            -589.0 / 30240.0,
            353.0 / 12960.0,
            -23.0 / 540.0,
            1.0 / 12.0,
            -1.0 / 3.0,
        ],
    )?;
    let c0 = builder.where_op(mu_small, c0_taylor, c0_exact);

    // c1(eta) = 1/mu^3 + 1/mu^2 + 1/(12*mu) - 1/eta^3 (Taylor when |mu| < 1e-2)
    let c1_small = builder.less(abs_mu, c1_thresh);
    let mu_c1_safe = builder.where_op(c1_small, one, mu);
    let eta_c1_safe = builder.where_op(c1_small, one, eta);
    let im1 = builder.reciprocal(mu_c1_safe);
    let im2 = builder.mul(im1, im1);
    let im3 = builder.mul(im2, im1);
    let ie1 = builder.reciprocal(eta_c1_safe);
    let ie2 = builder.mul(ie1, ie1);
    let ie3 = builder.mul(ie2, ie1);
    let im_12 = builder.div(im1, twelve);
    let s1 = builder.add(im3, im2);
    let s2 = builder.add(s1, im_12);
    let c1_exact = builder.sub(s2, ie3);
    let c1_taylor = poly(builder, eta, &[1.0 / 288.0, 1.0 / 540.0])?;
    let c1 = builder.where_op(c1_small, c1_taylor, c1_exact);

    let c1_over_a = builder.div(c1, safe_a);
    let series = builder.add(c0, c1_over_a);

    let eta2 = builder.mul(eta, eta);
    let a_eta2 = builder.mul(safe_a, eta2);
    let exp_arg = builder.mul(neg_half, a_eta2);
    let exp_term = builder.exp(exp_arg);
    let two_pi_a = builder.mul(two_pi, safe_a);
    let denom = builder.sqrt(two_pi_a);
    let pre = builder.div(exp_term, denom);
    let corr = builder.mul(pre, series);

    let half_a = builder.mul(half, safe_a);
    let sqrt_half_a = builder.sqrt(half_a);
    let erfc_arg = builder.mul(eta, sqrt_half_a);
    if complement {
        let erfc_v = emit_erfc(builder, erfc_arg)?;
        let lead = builder.mul(half, erfc_v);
        Ok(builder.add(lead, corr))
    } else {
        let neg_arg = builder.neg(erfc_arg);
        let erfc_v = emit_erfc(builder, neg_arg)?;
        let lead = builder.mul(half, erfc_v);
        Ok(builder.sub(lead, corr))
    }
}

fn any_true(builder: &mut IrBuilder<'_>, mask: ValueId) -> ValueId {
    let as_i = builder.cast(mask, DataType::Int64);
    let sum = builder.reduce("ReduceSum", as_i, None, false, false);
    let zero = builder.const_i64(0);
    builder.greater(sum, zero)
}

fn create_loop_capture(
    parent: &mut IrBuilder<'_>,
    sub: &mut IrBuilder<'_>,
    outer: ValueId,
) -> ValueId {
    let name = parent
        .graph
        .value(outer)
        .name
        .clone()
        .unwrap_or_else(|| parent.fresh_name("cap"));
    let dt = parent.dtype(outer);
    if let Some(sh) = parent.known_shape(outer).map(|s| s.to_vec()) {
        sub.graph.create_named_value(name, dt, sh)
    } else {
        let id = sub.graph.create_named_value(name, dt, Vec::new());
        sub.graph.mark_value_shape_unknown(id);
        id
    }
}

fn add_loop_formal(
    parent: &IrBuilder<'_>,
    sub: &mut IrBuilder<'_>,
    prefix: &str,
    like: ValueId,
) -> ValueId {
    let name = sub.fresh_name(prefix);
    let dt = parent.dtype(like);
    let id = if let Some(sh) = parent.known_shape(like).map(|s| s.to_vec()) {
        sub.graph.create_named_value(name, dt, sh)
    } else {
        let v = sub.graph.create_named_value(name, dt, Vec::new());
        sub.graph.mark_value_shape_unknown(v);
        v
    };
    sub.graph.add_input(id);
    id
}

fn run_igamma_series_loop(
    ctx: &mut LoweringCtx<'_, '_>,
    safe_a: ValueId,
    safe_x: ValueId,
    init_one: ValueId,
    init_active: ValueId,
) -> Result<(ValueId, ValueId, ValueId)> {
    let mut body = Graph::new();
    body.name = ctx.builder.fresh_name("igamma_series_body");
    body.ir_version = Some(DEFAULT_IMPORT_IR_VERSION);
    body.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);

    let visible = ctx.builder.visible_value_names();
    let start_id = ctx.builder.next_id();
    let end_id;
    {
        let mut sub = IrBuilder::new_child(&mut body, start_id, visible);
        let iter_n = sub.fresh_name("iter");
        let iter = sub
            .graph
            .create_named_value(iter_n, DataType::Int64, Vec::new());
        sub.graph.add_input(iter);
        let cond_n = sub.fresh_name("cond");
        let cond_in = sub
            .graph
            .create_named_value(cond_n, DataType::Bool, Vec::new());
        sub.graph.add_input(cond_in);
        let term = add_loop_formal(ctx.builder, &mut sub, "term", init_one);
        let total = add_loop_formal(ctx.builder, &mut sub, "total", init_one);
        let running = add_loop_formal(ctx.builder, &mut sub, "running", init_active);

        let cap_a = create_loop_capture(ctx.builder, &mut sub, safe_a);
        let cap_x = create_loop_capture(ctx.builder, &mut sub, safe_x);

        let i_f = sub.cast(iter, DataType::Float64);
        let one = sub.const_f64(1.0);
        let eps = sub.const_f64(f64::EPSILON * 0.5);
        let v_102 = sub.add(i_f, one);
        let denom = sub.add(cap_a, v_102);
        let v_103 = sub.div(cap_x, denom);
        let next_term = sub.mul(term, v_103);
        let next_total = sub.add(total, next_term);
        let v_104 = sub.abs(next_total);
        let tol = sub.mul(v_104, eps);
        let v_105 = sub.abs(next_term);
        let v_106 = sub.greater(v_105, tol);
        let more = sub.and(running, v_106);
        let out_term = sub.where_op(running, next_term, term);
        let out_total = sub.where_op(running, next_total, total);
        let cond_out = any_true(&mut sub, more);

        sub.graph.add_output(cond_out);
        sub.graph.add_output(out_term);
        sub.graph.add_output(out_total);
        sub.graph.add_output(more);
        end_id = sub.next_id();
    }
    ctx.builder.advance_next_id(end_id);

    let max_trips = ctx.builder.const_i64(2000);
    let init_cond = any_true(ctx.builder, init_active);
    let outs = ctx.builder.emit_with_subgraphs(
        "Loop",
        vec![
            Some(max_trips),
            Some(init_cond),
            Some(init_one),
            Some(init_one),
            Some(init_active),
        ],
        &[DataType::Float64, DataType::Float64, DataType::Bool],
        Vec::new(),
        vec![("body", body)],
    );
    Ok((outs[0], outs[1], outs[2]))
}

fn run_igamma_cf_loop(
    ctx: &mut LoweringCtx<'_, '_>,
    safe_a: ValueId,
    b0: ValueId,
    c0: ValueId,
    d0: ValueId,
    init_active: ValueId,
) -> Result<ValueId> {
    let mut body = Graph::new();
    body.name = ctx.builder.fresh_name("igamma_cf_body");
    body.ir_version = Some(DEFAULT_IMPORT_IR_VERSION);
    body.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);

    let visible = ctx.builder.visible_value_names();
    let start_id = ctx.builder.next_id();
    let end_id;
    {
        let mut sub = IrBuilder::new_child(&mut body, start_id, visible);
        let iter_n = sub.fresh_name("iter");
        let iter = sub
            .graph
            .create_named_value(iter_n, DataType::Int64, Vec::new());
        sub.graph.add_input(iter);
        let cond_n = sub.fresh_name("cond");
        let cond_in = sub
            .graph
            .create_named_value(cond_n, DataType::Bool, Vec::new());
        sub.graph.add_input(cond_in);
        let b = add_loop_formal(ctx.builder, &mut sub, "b", b0);
        let c = add_loop_formal(ctx.builder, &mut sub, "c", c0);
        let d = add_loop_formal(ctx.builder, &mut sub, "d", d0);
        let h = add_loop_formal(ctx.builder, &mut sub, "h", d0);
        let running = add_loop_formal(ctx.builder, &mut sub, "running", init_active);

        let cap_a = create_loop_capture(ctx.builder, &mut sub, safe_a);

        let one = sub.const_f64(1.0);
        let two = sub.const_f64(2.0);
        let tiny = sub.const_f64(1e-300);
        let eps = sub.const_f64(f64::EPSILON * 0.5);
        let v_107 = sub.cast(iter, DataType::Float64);
        let n = sub.add(v_107, one);
        let v_108 = sub.sub(n, cap_a);
        let v_109 = sub.mul(n, v_108);
        let coeff = sub.neg(v_109);
        let b_next = sub.add(b, two);
        let v_110 = sub.mul(coeff, d);
        let d_raw = sub.add(v_110, b_next);
        let v_111 = sub.abs(d_raw);
        let v_112 = sub.less(v_111, tiny);
        let d_safe = sub.where_op(v_112, tiny, d_raw);
        let d_next = sub.reciprocal(d_safe);
        let v_113 = sub.div(coeff, c);
        let c_raw = sub.add(b_next, v_113);
        let v_114 = sub.abs(c_raw);
        let v_115 = sub.less(v_114, tiny);
        let c_next = sub.where_op(v_115, tiny, c_raw);
        let change = sub.mul(c_next, d_next);
        let h_next = sub.mul(h, change);
        let v_116 = sub.sub(change, one);
        let v_117 = sub.abs(v_116);
        let v_118 = sub.greater(v_117, eps);
        let more = sub.and(running, v_118);

        let out_b = sub.where_op(running, b_next, b);
        let out_c = sub.where_op(running, c_next, c);
        let out_d = sub.where_op(running, d_next, d);
        let out_h = sub.where_op(running, h_next, h);
        let cond_out = any_true(&mut sub, more);

        sub.graph.add_output(cond_out);
        sub.graph.add_output(out_b);
        sub.graph.add_output(out_c);
        sub.graph.add_output(out_d);
        sub.graph.add_output(out_h);
        sub.graph.add_output(more);
        end_id = sub.next_id();
    }
    ctx.builder.advance_next_id(end_id);

    let max_trips = ctx.builder.const_i64(2000);
    let init_cond = any_true(ctx.builder, init_active);
    let outs = ctx.builder.emit_with_subgraphs(
        "Loop",
        vec![
            Some(max_trips),
            Some(init_cond),
            Some(b0),
            Some(c0),
            Some(d0),
            Some(d0),
            Some(init_active),
        ],
        &[
            DataType::Float64,
            DataType::Float64,
            DataType::Float64,
            DataType::Float64,
            DataType::Bool,
        ],
        Vec::new(),
        vec![("body", body)],
    );
    Ok(outs[3])
}

fn lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    match target {
        // ── Native opset 29 single-op specials ──────────────────────────────
        "aten.special_erf.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = ctx.builder.erf(x);
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_expm1.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let v_119 = ctx.builder.dtype(x);
            let y = ctx.builder.emit1("Expm1", vec![Some(x)], v_119, Vec::new());
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_log1p.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let v_120 = ctx.builder.dtype(x);
            let y = ctx.builder.emit1("Log1p", vec![Some(x)], v_120, Vec::new());
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_expit.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = ctx.builder.sigmoid(x);
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_exp2.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let dt = ctx.builder.dtype(x);
            let ln2 = ctx.builder.const_scalar(LN_2, dt)?;
            let scaled = ctx.builder.mul(x, ln2);
            let y = ctx.builder.exp(scaled);
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }

        // ── Error & normal distribution functions ───────────────────────────
        "aten.erfc.default" | "aten.special_erfc.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_erfc(ctx.builder, x)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_erfcx.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_erfcx(ctx.builder, x)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.erfinv.default" | "aten.special_erfinv.default" | "prims.erf_inv.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let dt = ctx.builder.dtype(x);
            let one = ctx.builder.const_scalar(1.0, dt)?;
            let half = ctx.builder.const_scalar(0.5, dt)?;
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let inv_sqrt2 = ctx.builder.const_scalar(1.0 / SQRT_2, dt)?;
            let v_121 = ctx.builder.abs(x);
            let v_122 = ctx.builder.sub(one, v_121);
            let prob = ctx.builder.mul(v_122, half);
            let nd = emit_ndtri(ctx.builder, prob)?;
            let sgn = ctx.builder.emit1("Sign", vec![Some(x)], dt, Vec::new());
            let neg_sgn = ctx.builder.neg(sgn);
            let v_123 = ctx.builder.mul(neg_sgn, nd);
            let prod = ctx.builder.mul(v_123, inv_sqrt2);
            let v_124 = ctx.builder.equal(x, zero);
            let y = ctx.builder.where_op(v_124, x, prod);
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_ndtr.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let dt = ctx.builder.dtype(x);
            let inv_sqrt2 = ctx.builder.const_scalar(-1.0 / SQRT_2, dt)?;
            let half = ctx.builder.const_scalar(0.5, dt)?;
            let arg = ctx.builder.mul(x, inv_sqrt2);
            let erfc_arg = emit_erfc(ctx.builder, arg)?;
            let y = ctx.builder.mul(erfc_arg, half);
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_ndtri.default" | "prims.ndtri.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_ndtri(ctx.builder, x)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_log_ndtr.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let dt = ctx.builder.dtype(x);
            let neg_inv_sqrt2 = ctx.builder.const_scalar(-1.0 / SQRT_2, dt)?;
            let half = ctx.builder.const_scalar(0.5, dt)?;
            let neg_half = ctx.builder.const_scalar(-0.5, dt)?;
            let neg_one = ctx.builder.const_scalar(-1.0, dt)?;
            let arg = ctx.builder.mul(x, neg_inv_sqrt2);
            let erfc_arg = emit_erfc(ctx.builder, arg)?;
            let v_125 = ctx.builder.mul(erfc_arg, half);
            let direct = ctx.builder.log(v_125);
            let erfcx_v = emit_erfcx(ctx.builder, arg)?;
            let x2 = ctx.builder.mul(x, x);
            let v_126 = ctx.builder.mul(erfcx_v, half);
            let neg_half_x2 = ctx.builder.mul(neg_half, x2);
            let log_v126 = ctx.builder.log(v_126);
            let stable_neg = ctx.builder.add(neg_half_x2, log_v126);
            let v_127 = ctx.builder.less_or_equal(x, neg_one);
            let y = ctx.builder.where_op(v_127, stable_neg, direct);
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }

        // ── Bessel functions ────────────────────────────────────────────────
        "aten.i0.default"
        | "aten.special_i0.default"
        | "aten.special_modified_bessel_i0.default"
        | "prims.bessel_i0.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_i(ctx.builder, x, 0, false)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_i0e.default" | "aten.special_scaled_modified_bessel_i0.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_i(ctx.builder, x, 0, true)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_i1.default"
        | "aten.special_modified_bessel_i1.default"
        | "prims.bessel_i1.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_i(ctx.builder, x, 1, false)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_i1e.default" | "aten.special_scaled_modified_bessel_i1.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_i(ctx.builder, x, 1, true)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_bessel_j0.default" | "prims.bessel_j0.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_j(ctx.builder, x, 0)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_bessel_j1.default" | "prims.bessel_j1.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_j(ctx.builder, x, 1)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_bessel_y0.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_y(ctx.builder, x, 0)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_bessel_y1.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_y(ctx.builder, x, 1)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_modified_bessel_k0.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_k(ctx.builder, x, 0, false)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_modified_bessel_k1.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_k(ctx.builder, x, 1, false)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_scaled_modified_bessel_k0.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_k(ctx.builder, x, 0, true)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_scaled_modified_bessel_k1.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_bessel_k(ctx.builder, x, 1, true)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_spherical_bessel_j0.default" | "prims.spherical_bessel_j0.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let dt = ctx.builder.dtype(x);
            let sq = ctx.builder.mul(x, x);
            let small_p = poly(
                ctx.builder,
                sq,
                &[
                    1.0 / 6227020800.0,
                    -1.0 / 39916800.0,
                    1.0 / 362880.0,
                    -1.0 / 5040.0,
                    1.0 / 120.0,
                    -1.0 / 6.0,
                ],
            )?;
            let one = ctx.builder.const_scalar(1.0, dt)?;
            let half = ctx.builder.const_scalar(0.5, dt)?;
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let v_128 = ctx.builder.mul(sq, small_p);
            let small = ctx.builder.add(v_128, one);
            let sin_x = ctx.builder.emit1("Sin", vec![Some(x)], dt, Vec::new());
            let large = ctx.builder.div(sin_x, x);
            let v_129 = ctx.builder.abs(x);
            let lt_half = ctx.builder.less(v_129, half);
            let res = ctx.builder.where_op(lt_half, small, large);
            let is_inf = ctx
                .builder
                .emit1("IsInf", vec![Some(x)], DataType::Bool, Vec::new());
            let y = ctx.builder.where_op(is_inf, zero, res);
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }

        // ── Gamma / Digamma / Polygamma / Multigammaln / Zeta / IGamma ─────
        "aten.lgamma.default" | "aten.special_gammaln.default" | "prims.lgamma.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_lgamma(ctx.builder, x)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.digamma.default" | "aten.special_digamma.default" | "prims.digamma.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let y = emit_digamma(ctx.builder, x)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.polygamma.default" | "aten.special_polygamma.default" => {
            let n = ctx.int_arg("n", 0, None)?;
            if n < 0 {
                return Err(ctx.err(format!("polygamma requires n >= 0, got {n}")));
            }
            let (x, out_dt) = float_input(ctx, "self", 1)?;
            let y = if n == 0 {
                emit_digamma(ctx.builder, x)?
            } else {
                // psi^(n)(x) = (-1)^(n+1) * n! * zeta(n + 1, x)
                let mut fact = 1.0f64;
                for k in 2..=(n as u64) {
                    fact *= k as f64;
                }
                let sign = if n % 2 == 0 { -1.0 } else { 1.0 };
                let s = ctx.builder.const_f64((n + 1) as f64);
                let z = emit_zeta(ctx, s, x)?;
                let scale = ctx.builder.const_f64(sign * fact);
                ctx.builder.mul(scale, z)
            };
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.special_multigammaln.default" | "aten.mvlgamma.default" => {
            let (a, out_dt) = float_input(ctx, "self", 0)?;
            let p = ctx.int_arg("p", 1, None)?;
            if p < 1 {
                return Err(ctx.err(format!("multigammaln requires p >= 1, got {p}")));
            }
            let dt = ctx.builder.dtype(a);
            let mut acc = ctx
                .builder
                .const_scalar((p * (p - 1)) as f64 * 0.25 * PI.ln(), dt)?;
            for j in 0..p {
                let offset = ctx.builder.const_scalar((j as f64) * 0.5, dt)?;
                let shifted = ctx.builder.sub(a, offset);
                let lg = emit_lgamma(ctx.builder, shifted)?;
                acc = ctx.builder.add(acc, lg);
            }
            Ok(vec![ctx.builder.cast(acc, out_dt)])
        }
        "aten.special_zeta.default" | "prims.zeta.default" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (av, bv, out_dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;
            let y = emit_zeta(ctx, av, bv)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.igamma.default" | "aten.special_gammainc.default" | "prims.igamma.default" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (av, bv, out_dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;
            let y = emit_igamma(ctx, av, bv, false)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.igammac.default" | "aten.special_gammaincc.default" | "prims.igammac.default" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (av, bv, out_dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;
            let y = emit_igamma(ctx, av, bv, true)?;
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }

        // ── Misc specials ───────────────────────────────────────────────────
        "aten.sinc.default" | "aten.special_sinc.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let dt = ctx.builder.dtype(x);
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let one = ctx.builder.const_scalar(1.0, dt)?;
            let pi_v = ctx.builder.const_scalar(PI, dt)?;
            let pi_x = ctx.builder.mul(x, pi_v);
            let sin_px = ctx.builder.emit1("Sin", vec![Some(pi_x)], dt, Vec::new());
            let ratio = ctx.builder.div(sin_px, pi_x);
            let v_130 = ctx.builder.equal(x, zero);
            let y = ctx.builder.where_op(v_130, one, ratio);
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.xlogy.Tensor"
        | "aten.xlogy.Scalar_Self"
        | "aten.xlogy.Scalar_Other"
        | "aten.special_xlogy.default" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let b_nan = ctx
                .builder
                .emit1("IsNaN", vec![Some(bv)], DataType::Bool, Vec::new());
            let a_zero = ctx.builder.equal(av, zero);
            let v_131 = ctx.builder.log(bv);
            let prod = ctx.builder.mul(av, v_131);
            let with_zero = ctx.builder.where_op(a_zero, zero, prod);
            Ok(vec![ctx.builder.where_op(b_nan, bv, with_zero)])
        }
        "aten.special_xlog1py.default"
        | "aten.special_xlog1py.other_scalar"
        | "aten.special_xlog1py.self_scalar" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let b_nan = ctx
                .builder
                .emit1("IsNaN", vec![Some(bv)], DataType::Bool, Vec::new());
            let a_zero = ctx.builder.equal(av, zero);
            let log1p_b = ctx.builder.emit1("Log1p", vec![Some(bv)], dt, Vec::new());
            let prod = ctx.builder.mul(av, log1p_b);
            let with_zero = ctx.builder.where_op(a_zero, zero, prod);
            Ok(vec![ctx.builder.where_op(b_nan, bv, with_zero)])
        }
        "aten.special_entr.default" => {
            let (x, out_dt) = float_input(ctx, "self", 0)?;
            let dt = ctx.builder.dtype(x);
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let neg_inf = ctx.builder.const_scalar(f64::NEG_INFINITY, dt)?;
            let v_132 = ctx.builder.log(x);
            let v_133 = ctx.builder.mul(x, v_132);
            let prod = ctx.builder.neg(v_133);
            let eq0 = ctx.builder.equal(x, zero);
            let lt0 = ctx.builder.less(x, zero);
            let nonneg = ctx.builder.where_op(eq0, zero, prod);
            let y = ctx.builder.where_op(lt0, neg_inf, nonneg);
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        "aten.logit.default" | "aten.special_logit.default" => {
            let (mut x, out_dt) = float_input(ctx, "self", 0)?;
            let eps = ctx.opt_float_arg("eps", 1)?;
            let dt = ctx.builder.dtype(x);
            let one = ctx.builder.const_scalar(1.0, dt)?;
            if let Some(e) = eps {
                let lo = ctx.builder.const_scalar(e, dt)?;
                let hi = ctx.builder.const_scalar(1.0 - e, dt)?;
                x = ctx.builder.clip(x, Some(lo), Some(hi));
            }
            let one_m_x = ctx.builder.sub(one, x);
            let ratio = ctx.builder.div(x, one_m_x);
            let y = ctx.builder.log(ratio);
            Ok(vec![ctx.builder.cast(y, out_dt)])
        }
        _ => unreachable!(),
    }
}
