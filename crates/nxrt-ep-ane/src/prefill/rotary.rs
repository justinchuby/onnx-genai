//! Fold full-width, per-token RoPE into head publication. Cache rows are
//! ordinary graph inputs and can change on every call.
use super::*;
use nxrt_ir::{Dim, NodeId, ValueId};

pub(super) const ATTR: &str = "output_rotary";

#[derive(Clone, Copy)]
pub(super) enum Mode {
    Split = 1,
    Interleaved = 2,
}

pub(super) fn pattern(
    g: &Graph,
    projection: NodeId,
    rotary: NodeId,
    dim: i64,
) -> Option<([ValueId; 2], Mode)> {
    let n = g.node(rotary);
    let [Some(x), Some(cos), Some(sin)] = n.inputs() else {
        return None;
    };
    let [b, s, _] = g.value(*x).shape() else {
        return None;
    };
    if dim % 8 != 0
        || n.attr("rotary_embedding_dim")?.as_int()? != dim
        || n.attributes.keys().any(|k| {
            !matches!(
                k.as_str(),
                "num_heads" | "rotary_embedding_dim" | "interleaved"
            )
        })
    {
        return None;
    }
    let mode = match n.attr("interleaved")?.as_int()? {
        0 => Mode::Split,
        1 => Mode::Interleaved,
        _ => return None,
    };
    let pair = [*cos, *sin];
    // A cache derived from any sibling result would create a cycle.
    if pair.iter().any(|&v| {
        g.value(v).dtype() != DataType::Float32
            || g.value(v).shape() != [*b, *s, Dim::Static(dim as usize / 2)]
    }) || g.nodes_between(&[], &pair).contains(&projection)
    {
        return None;
    }
    Some((pair, mode))
}

#[derive(Clone, Copy)]
pub(super) struct Cache<'a> {
    pub cos: &'a [f32],
    pub sin: &'a [f32],
}

pub(super) fn cache_inputs(n: &Node) -> usize {
    if n.op_type == norm::MULTI && n.attr(ATTR).is_some() {
        2
    } else {
        0
    }
}

impl Mode {
    /// # Safety
    /// `dst` must provide input.len() writable, disjoint F32 slots. The
    /// destination may be unaligned and has not necessarily been initialized.
    #[inline]
    pub unsafe fn write(
        self,
        input: &[f32],
        bias: Option<&[f32]>,
        cache: Cache<'_>,
        row: usize,
        dst: *mut f32,
    ) {
        use std::arch::aarch64::*;
        let half = input.len() / 2;
        assert!(input.len().is_multiple_of(8) && bias.is_none_or(|v| v.len() == input.len()));
        let begin = row * half;
        let cos = &cache.cos[begin..begin + half];
        let sin = &cache.sin[begin..begin + half];
        // SAFETY: NEON is baseline on Apple Silicon. Each iteration reads
        // four pairs and four coefficients within the slices above. The
        // caller supplies a disjoint output span covering the same pairs.
        unsafe {
            let load = |j| {
                let x = vld1q_f32(input.as_ptr().add(j));
                match bias {
                    Some(v) => vaddq_f32(x, vld1q_f32(v.as_ptr().add(j))),
                    None => x,
                }
            };
            for i in (0..half).step_by(4) {
                let (x, y) = match self {
                    Self::Split => (load(i), load(i + half)),
                    Self::Interleaved => {
                        let (a, b) = (load(2 * i), load(2 * i + 4));
                        (vuzp1q_f32(a, b), vuzp2q_f32(a, b))
                    }
                };
                let c = vld1q_f32(cos.as_ptr().add(i));
                let s = vld1q_f32(sin.as_ptr().add(i));
                // Match standalone RoPE rounding, including the prior bias.
                let real = vsubq_f32(vmulq_f32(c, x), vmulq_f32(s, y));
                let imag = vaddq_f32(vmulq_f32(s, x), vmulq_f32(c, y));
                let store = |j, v: float32x4_t| dst.add(j).cast::<float32x4_t>().write_unaligned(v);
                match self {
                    Self::Split => {
                        store(i, real);
                        store(i + half, imag);
                    }
                    Self::Interleaved => {
                        store(2 * i, vzip1q_f32(real, imag));
                        store(2 * i + 4, vzip2q_f32(real, imag));
                    }
                }
            }
        }
    }
}
