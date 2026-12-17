//! Validated call-name contract of the portable onnax attention pullback.
use crate::Node;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttentionVjp {
    pub recompute: bool,
    pub rank: usize,
    pub query_heads: usize,
    pub key_heads: usize,
    pub head_width: usize,
    pub scale_bits: u32,
    pub causal: bool,
    pub outputs: Vec<usize>,
    pub mask: u32,
}

impl AttentionVjp {
    pub fn from_node(node: &Node) -> Option<Self> {
        if node.domain != "pkg.onnax" || !node.overload.is_empty() || !node.attributes.is_empty() {
            return None;
        }
        let config = Self::parse(&node.op_type)?;
        if node.inputs.len() != config.inputs()
            || node.inputs.iter().any(Option::is_none)
            || node.outputs.len() != config.outputs.len()
            || node.outputs.iter().any(Option::is_none)
        {
            return None;
        }
        Some(config)
    }

    pub fn inputs(&self) -> usize {
        if self.recompute { 5 } else { 6 }
    }

    pub fn parse(name: &str) -> Option<Self> {
        let (recompute, fields) = if let Some(rest) = name.strip_prefix("AttentionVJPRecompute_") {
            (true, rest)
        } else {
            (false, name.strip_prefix("AttentionVJP_")?)
        };
        let mut fields = fields.split('_');
        let number = |s: &str, prefix: char| s.strip_prefix(prefix)?.parse::<usize>().ok();
        let rank = number(fields.next()?, 'r')?;
        let query_heads = number(fields.next()?, 'q')?;
        let key_heads = number(fields.next()?, 'k')?;
        let head_width = number(fields.next()?, 'd')?;
        let scale_bits = u32::from_str_radix(fields.next()?.strip_prefix('s')?, 16).ok()?;
        let scale = f32::from_bits(scale_bits);
        let causal = match fields.next()? {
            "c0" => false,
            "c1" => true,
            _ => return None,
        };
        let outputs = fields
            .next()?
            .strip_prefix('o')?
            .bytes()
            .map(|b| b.checked_sub(b'0').filter(|&n| n <= 2).map(usize::from))
            .collect::<Option<Vec<_>>>()?;
        let mask = number(fields.next()?, 'm')?;
        let digest = fields.next()?;
        let min_width = if recompute { 32 } else { 8 };
        if !matches!(rank, 3 | 4)
            || key_heads == 0
            || query_heads == 0
            || query_heads % key_heads != 0
            || !(min_width..=256).contains(&head_width)
            || head_width % 8 != 0
            || query_heads
                .checked_mul(head_width)
                .is_none_or(|n| i32::try_from(n).is_err())
            || !scale.is_finite()
            || scale <= 0.0
            || outputs.is_empty()
            || outputs.windows(2).any(|pair| pair[0] >= pair[1])
            || mask > 2
            || digest.len() != 16
            || !digest.bytes().all(|v| v.is_ascii_hexdigit())
            || fields.next().is_some()
        {
            return None;
        }
        Some(Self {
            recompute,
            rank,
            query_heads,
            key_heads,
            head_width,
            scale_bits,
            causal,
            outputs,
            mask: mask as u32,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::AttentionVjp;

    #[test]
    fn validated_attention_family_selects_independent_output_slots() {
        let name = "AttentionVJP_r3_q16_k8_d128_s3db504f3_c1_o02_m1_0123456789abcdef";
        let config = AttentionVjp::parse(name).unwrap();
        assert_eq!(config.outputs, [0, 2]);
        assert_eq!(config.inputs(), 6);
        assert!(AttentionVjp::parse(&name.replace("o02", "o20")).is_none());
        assert!(AttentionVjp::parse(&name.replace("q16", "q12")).is_none());
        assert!(AttentionVjp::parse(&name.replace("m1", "m3")).is_none());
        assert!(AttentionVjp::parse(&name.replace("s3db504f3", "s7fc00000")).is_none());
        let recompute = name.replace("AttentionVJP_", "AttentionVJPRecompute_");
        assert_eq!(AttentionVjp::parse(&recompute).unwrap().inputs(), 5);
        assert!(AttentionVjp::parse(&recompute.replace("d128", "d8")).is_none());
    }
}
