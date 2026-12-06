// Original per-key Next fixture constructor, included with shared fixture in one module.
impl Fixture {
    /// Author a distinct original Next source layout; product code never repacks weights.
    pub fn qwen3next(legacy: bool, fused_experts: bool, kernel: usize) -> Self {
        let mut f = Self::with_kernel(true, false, fused_experts, kernel);
        f.grouped = true;
        f.merged = legacy;
        for (i, &delta) in SCHEDULE.iter().enumerate() {
            if !delta {
                continue;
            }
            let stem = format!("blk.{i}");
            let tiled = |head: usize| (head % (HV / HK)) * HK + head / (HV / HK);
            // Source converter leaves Next value channels grouped by key head.
            for (role, block, prefix) in [
                ("attn_qkv.weight", D * H, 2 * HK * D * H),
                ("attn_gate.weight", D * H, 0),
                ("ssm_beta.weight", H, 0),
                ("ssm_alpha.weight", H, 0),
                ("ssm_conv1d.weight", D * kernel, 2 * HK * D * kernel),
                ("ssm_a", 1, 0),
                ("ssm_dt.bias", 1, 0),
            ] {
                let name = format!("{stem}.{role}");
                let old = f.weights[&name].clone();
                let mut values = old[..prefix].to_vec();
                for head in 0..HV {
                    let start = prefix + tiled(head) * block;
                    values.extend_from_slice(&old[start..start + block]);
                }
                f.weights.insert(name.clone(), values.clone());
                f.wire.iter_mut().find(|w| w.0 == name).unwrap().3 =
                    values.iter().flat_map(|x| x.to_le_bytes()).collect();
            }
            let name = format!("{stem}.ssm_out.weight");
            let old = f.weights[&name].clone();
            let mut values = vec![];
            for row in 0..H {
                for head in 0..HV {
                    let start = row * HV * D + tiled(head) * D;
                    values.extend_from_slice(&old[start..start + D]);
                }
            }
            f.weights.insert(name.clone(), values.clone());
            f.wire.iter_mut().find(|w| w.0 == name).unwrap().3 =
                values.iter().flat_map(|x| x.to_le_bytes()).collect();
            // Each original BA key group stores beta-repeat then alpha-repeat.
            let beta = format!("{stem}.ssm_beta.weight");
            let alpha = format!("{stem}.ssm_alpha.weight");
            let mut ba = vec![];
            for group in 0..HK {
                for name in [&beta, &alpha] {
                    ba.extend_from_slice(
                        &f.weights[name][group * (HV / HK) * H..(group + 1) * (HV / HK) * H],
                    );
                }
            }
            for name in [&beta, &alpha] {
                f.weights.remove(name);
                f.wire.retain(|w| &w.0 != name);
            }
            f.put(format!("{stem}.ssm_ba.weight"), &[2 * HV, H], ba);
            if legacy {
                let qkv = format!("{stem}.attn_qkv.weight");
                let gate = format!("{stem}.attn_gate.weight");
                let mut packed = vec![];
                for group in 0..HK {
                    for start in [group * D * H, (HK * D + group * D) * H] {
                        packed.extend_from_slice(&f.weights[&qkv][start..start + D * H]);
                    }
                    let start = (2 * HK * D + group * (HV / HK) * D) * H;
                    packed.extend_from_slice(&f.weights[&qkv][start..start + (HV / HK) * D * H]);
                    let start = group * (HV / HK) * D * H;
                    packed.extend_from_slice(&f.weights[&gate][start..start + (HV / HK) * D * H]);
                }
                for name in [&qkv, &gate] {
                    f.weights.remove(name);
                    f.wire.retain(|w| &w.0 != name);
                }
                f.put(format!("{stem}.ssm_in.weight"), &[C + HV * D, H], packed);
            }
        }
        f
    }
}
