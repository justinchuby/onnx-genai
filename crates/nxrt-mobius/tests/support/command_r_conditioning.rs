// Authored-source conditioning only. No session, inference, oracle or tolerance change.
pub struct ConditioningCertificate {
    report: serde_json::Value,
}
impl ConditioningCertificate {
    pub fn json(&self) -> serde_json::Value {
        self.report.clone()
    }
}
pub fn condition_two_feature_qk_biases(
    source: &mut Fixture,
) -> Result<ConditioningCertificate, String> {
    let h = source.hidden;
    let q = source.query_heads.unwrap_or(h / 2);
    if h == 0
        || q == 0
        || q.checked_mul(2) != Some(h)
        || source.kv_heads == 0
        || !q.is_multiple_of(source.kv_heads)
        || !source.layer_norm
        || source.non_affine_norm
        || source.skip_normalization_control
        || source.identity_pre_norm
        || source.full_qk_norm
        || source.per_head_qk_norm
        || source.qkv_clip.is_some()
        || source.residual_layout != ResidualLayout::ParallelSharedNorm
        || !matches!(source.qk_layer_norm, Some(QkLayerNorm::PerHead))
        || source.head_dims.is_empty()
        || source.head_dims.iter().any(|&d| d != 2)
    {
        return Err(format!(
            "condition original Q/K bias pairs: hidden={h}, Q={q}, KV={}, head widths {:?}; require actual two-feature heads, centered original affine shared normalization and canonical per-head Q/K scales",
            source.kv_heads, source.head_dims
        ));
    }
    // These are outward Float64 bounds over exact source Float32 values, not
    // a new numerical execution path. Next's independent reader rechecks them.
    let up_add = |a: f64, b: f64| (a + b).next_up();
    let up_mul = |a: f64, b: f64| (a * b).next_up();
    let down_sub = |a: f64, b: f64| (a - b).next_down();
    let u = 2.0f64.powi(-24);
    let eta = f64::from(f32::MIN_POSITIVE);
    let n = h
        .checked_mul(2)
        .and_then(|v| v.checked_add(4))
        .ok_or_else(|| format!("condition Q/K row bound: hidden {h} overflows operation count"))?;
    if n > (1 << 20) {
        return Err(format!(
            "condition Q/K row bound: actual hidden {h} gives {n} operations; supply a finite outward-bound authoring calculation for this geometry"
        ));
    }
    let gamma = |count: usize| {
        let nu = count as f64 * u;
        (nu / (1. - nu).next_down()).next_up()
    };
    let gamma_n = gamma(n);
    let gamma_norm = gamma(h + 4);
    let sqrt_h = (h as f64).sqrt().next_up();
    let ratio = ((1. + u).next_up() / (1. - u).next_down()).next_up();
    let mut ratio8 = 1.;
    for _ in 0..8 {
        ratio8 = up_mul(ratio8, ratio);
    }
    let denominator = (1. - gamma_norm).next_down().sqrt().next_down();
    let norm_rounding = (ratio8 / denominator).next_up();
    let epsilon = f64::from(0.00001f32);
    if !norm_rounding.is_finite()
        || gamma_norm >= 1.
        || norm_rounding >= 2.
        || epsilon < up_mul(2. * (h + 4) as f64, eta)
    {
        return Err(format!(
            "condition Q/K norm envelope: hidden={h}, epsilon={epsilon}, gamma={gamma_norm}, rounding={norm_rounding}; require finite normal epsilon, underflow dominance and rounding envelope below 2"
        ));
    }
    fn original<'a>(source: &'a Fixture, name: &str, shape: &[u64]) -> Result<&'a [f32], String> {
        let values = source.weights.get(name).ok_or_else(|| {
            format!("condition Q/K bias: missing original scalar parameter {name:?}; author the complete source role")
        })?;
        let matches = source
            .wire
            .iter()
            .filter(|t| t.0 == name)
            .collect::<Vec<_>>();
        let expected = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        if matches.len() != 1
            || matches[0].1 != 0
            || matches[0].2 != shape
            || matches[0].3 != expected
            || !values.iter().all(|v| v.is_finite())
            || values.len() != shape.iter().product::<u64>() as usize
        {
            return Err(format!(
                "condition Q/K parameter {name:?}: expected unique original F32 shape {shape:?}, {} scalar values and byte-exact wire; found {} wire roles and {} values",
                shape.iter().product::<u64>(),
                matches.len(),
                values.len()
            ));
        }
        Ok(values)
    }
    let mut pending = Vec::new();
    let mut certificates = Vec::new();
    for layer in 0..source.head_dims.len() {
        let norm = format!("blk.{layer}.attn_norm.weight");
        let norm_bias = format!("blk.{layer}.attn_norm.bias");
        if source.weights.contains_key(&norm_bias) || source.wire.iter().any(|t| t.0 == norm_bias) {
            return Err(format!(
                "condition Q/K norm {norm:?}: original beta {norm_bias:?} invalidates the scale-only envelope; use the actual affine bound before conditioning"
            ));
        }
        let g = original(source, &norm, &[h as u64])?
            .iter()
            .map(|v| f64::from(v.abs()))
            .fold(0., f64::max);
        let z = up_mul(up_mul(2., sqrt_h), g);
        let required_z = up_add(
            up_mul(up_mul(norm_rounding, sqrt_h), g),
            up_mul(sqrt_h, eta),
        );
        if !g.is_finite()
            || g <= 0.
            || !z.is_finite()
            || z >= f64::from(f32::MAX)
            || !required_z.is_finite()
            || required_z > z
        {
            return Err(format!(
                "condition norm {norm:?}: gamma_max={g}, Z={z}, rounded required bound={required_z}; require finite positive original gamma, Z below Float32::MAX and a finite outward normalization envelope; reduce invalid authored gamma or correct the source bounds"
            ));
        }
        for (role, heads) in [("q", q), ("k", source.kv_heads)] {
            let weight_name = format!("blk.{layer}.attn_{role}.weight");
            let bias_name = format!("blk.{layer}.attn_{role}.bias");
            let rows = heads.checked_mul(2).ok_or_else(|| {
                format!("condition original {weight_name:?}: head count {heads} overflows two-row geometry")
            })?;
            let head_gamma_name = format!("blk.{layer}.attn_{role}_norm.weight");
            original(source, &head_gamma_name, &[heads as u64, 2])?;
            let weights = original(source, &weight_name, &[rows as u64, h as u64])?;
            let old_bias = original(source, &bias_name, &[rows as u64])?;
            let row_bounds = weights
                .chunks_exact(h)
                .map(|row| {
                    let l1 = row
                        .iter()
                        .fold(0., |sum, v| up_add(sum, f64::from(v.abs())));
                    up_mul(z, l1)
                })
                .collect::<Vec<_>>();
            let max_row = row_bounds.iter().copied().fold(0., f64::max);
            let target = up_add(up_mul(2., max_row), 2.);
            let mut base = 2.;
            while base < target && base.is_finite() {
                base *= 2.;
            }
            if !target.is_finite() || !base.is_finite() {
                return Err(format!(
                    "condition original {bias_name:?}: nonfinite base target {target} from actual row bound {max_row}; retain the source and fix the analytic authoring bound"
                ));
            }
            let mut values = Vec::with_capacity(rows);
            let mut spread = base;
            for head in 0..heads {
                let m = [row_bounds[2 * head], row_bounds[2 * head + 1]];
                let b = spread as f32;
                if !b.is_normal() || f64::from(b) != spread || !spread.is_finite() {
                    return Err(format!(
                        "condition {bias_name:?} head {head}: spread {spread} is not an exact normal finite Float32 power of two"
                    ));
                }
                let e =
                    m.map(|v| up_add(up_mul(gamma_n, up_add(v, spread)), up_mul(n as f64, eta)));
                let error_sum = up_add(e[0], e[1]);
                let gap = down_sub(
                    down_sub(down_sub(down_sub(2. * spread, m[0]), m[1]), e[0]),
                    e[1],
                );
                let upper = [
                    up_add(up_add(spread, m[0]), e[0]),
                    up_add(up_add(spread, m[1]), e[1]),
                ];
                let mean_upper = up_add(
                    up_mul(up_mul(up_add(upper[0], upper[1]), (1. + u).next_up()), 0.5),
                    eta,
                );
                let c = upper.map(|v| up_add(up_mul(u, up_add(v, mean_upper)), eta));
                let centered_gap = down_sub(down_sub(gap, c[0]), c[1]);
                let variance_floor = down_sub(
                    ((1. - gamma(4)).next_down() * (centered_gap * centered_gap).next_down() / 4.)
                        .next_down(),
                    4. * eta,
                );
                let center_upper = up_add(upper[0].max(upper[1]), mean_upper);
                let square_sum_upper = up_mul(2., up_mul(center_upper, center_upper));
                let all_finite = [
                    spread,
                    e[0],
                    e[1],
                    upper[0],
                    upper[1],
                    mean_upper,
                    c[0],
                    c[1],
                    gap,
                    centered_gap,
                    variance_floor,
                    square_sum_upper,
                ]
                .iter()
                .all(|v| v.is_finite());
                if !all_finite
                    || error_sum > spread / 4.
                    || gap < 0.75 * spread
                    || centered_gap <= 0.
                    || variance_floor < 0.25
                    || up_add(square_sum_upper, epsilon) >= f64::from(f32::MAX)
                    || up_mul(2., mean_upper) >= f64::from(f32::MAX)
                {
                    return Err(format!(
                        "condition {bias_name:?} head {head}: M={m:?}, E={e:?}, U={upper:?}, gap={gap}, centered gap={centered_gap}, variance floor={variance_floor}, square/reduction upper={square_sum_upper}; require both-row rounding slack, finite nonoverflow arithmetic and variance >= 0.25"
                    ));
                }
                values.extend([b, -b]);
                certificates.push(serde_json::json!({
                    "layer":layer,"role":role,"head":head,"hidden":h,"heads":heads,
                    "hidden_gamma_abs_max":g,"normalization_Z":z,"normalization_rounding":norm_rounding,
                    "row_bounds":m,"base_power_two":base,"head_spread":spread,
                    "original_bias":[old_bias[2*head],old_bias[2*head+1]],"new_bias":[b,-b],
                    "new_bias_bits":[b.to_bits(),(-b).to_bits()],"both_row_error":e,
                    "both_row_output_upper":upper,"mean_upper":mean_upper,"centering_error":c,
                    "affine_gap_lower":gap,"centered_gap_lower":centered_gap,
                    "computed_variance_lower":variance_floor,"square_sum_upper":square_sum_upper
                }));
                spread *= 2.;
            }
            let wire_index = source.wire.iter().position(|t| t.0 == bias_name).ok_or_else(|| {
                format!("condition {bias_name:?}: original validated wire disappeared before authoring plan")
            })?;
            let payload = values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>();
            pending.push((bias_name, values, payload, wire_index));
        }
    }
    let report = serde_json::json!({
        "status":"authored original Q/K bias separation certificate; no Native execution",
        "authoring_rule":"source-derived separate-row L1 bounds, exact power-two opposing biases with head-specific spreads",
        "u":u,"eta":eta,"operation_bound":n,"normalization_rounding":norm_rounding,
        "certified_computed_variance_floor":0.25,"pairs":certificates,
        "scope":"Only existing original Q/K bias payloads changed. Independent exported-payload certificate and unchanged NumPy all-suite/control selfchecks are required before Native. Old source/failures/tolerance/oracle/runtime remain unchanged."
    });
    // All checks/allocations precede mutation; existing role/index/geometry is retained.
    for (name, values, payload, index) in pending {
        source.weights.insert(name, values);
        source.wire[index].3 = payload;
    }
    Ok(ConditioningCertificate { report })
}
