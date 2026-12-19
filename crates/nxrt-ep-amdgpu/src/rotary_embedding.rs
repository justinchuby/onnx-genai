use std::{ffi::c_void, sync::Arc};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, DeviceId, Dim, Node, Shape, TensorLayout};

use crate::hip::{HipKernel, overlaps, ptr_arg};

const THREADS: u32 = 128;
const FLOAT: DataType = DataType::Float32;

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "RotaryEmbedding"
}

fn unavailable(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU RotaryEmbedding: {reason}"))
}

pub(crate) struct Spec {
    heads: usize,
    width: usize,
    interleaved: bool,
}

impl Spec {
    pub(crate) fn parse(node: &Node, opset: u64) -> Result<Self> {
        if !matches(node)
            || opset != crate::ONNX_OPSET
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || !matches!(
                node.inputs(),
                [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), None]
            )
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(unavailable(
                "use the standard opset-29 operator with X and preindexed cosine/sine; the position_ids variant is not supported",
            ));
        }
        let mut spec = Self {
            heads: 0,
            width: 0,
            interleaved: false,
        };
        for (name, value) in &node.attributes {
            match (name.as_str(), value) {
                ("num_heads", Attribute::Int(n)) if *n > 0 => {
                    spec.heads = usize::try_from(*n)
                        .map_err(|_| unavailable(format!("num_heads={n} does not fit usize")))?;
                }
                ("rotary_embedding_dim", Attribute::Int(n)) if *n >= 0 => {
                    spec.width = usize::try_from(*n).map_err(|_| {
                        unavailable(format!("rotary_embedding_dim={n} does not fit usize"))
                    })?;
                }
                ("interleaved", Attribute::Int(n @ (0 | 1))) => spec.interleaved = *n == 1,
                _ => {
                    return Err(unavailable(format!(
                        "unsupported {name}={value:?}; use positive num_heads, nonnegative rotary_embedding_dim and boolean interleaved"
                    )));
                }
            }
        }
        if spec.heads == 0 {
            return Err(unavailable("declare num_heads for rank-3 X"));
        }
        Ok(spec)
    }

    fn widths(&self, hidden: usize) -> Result<(usize, usize)> {
        if hidden == 0 || !hidden.is_multiple_of(self.heads) {
            return Err(unavailable(format!(
                "hidden width {hidden} must be a positive multiple of num_heads={}",
                self.heads
            )));
        }
        let head = hidden / self.heads;
        let rotary = if self.width == 0 { head } else { self.width };
        if rotary > head || !rotary.is_multiple_of(2) {
            return Err(unavailable(format!(
                "rotary width {rotary} must be even and at most the head width {head}"
            )));
        }
        Ok((head, rotary))
    }

    pub(crate) fn check_inputs(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        let arity = shapes.len();
        let [x, cos, sin, ..] = shapes else {
            return Err(unavailable("bind three input shapes"));
        };
        if arity > 4 || dtypes.len() != arity || layouts.len() != arity {
            return Err(unavailable(
                "bind shape, dtype and layout metadata for X, cosine and sine",
            ));
        };
        // `parse` has already proved that any fourth slot is absent.
        let [b, s, Dim::Static(hidden)] = x.as_slice() else {
            return Err(unavailable("bind rank-3 X with known hidden width"));
        };
        let (_, rotary) = self.widths(*hidden)?;
        let expected = [*b, *s, Dim::Static(rotary / 2)];
        if dtypes[..3] != [FLOAT; 3] || cos.as_slice() != expected || sin.as_slice() != expected {
            return Err(unavailable(format!(
                "bind FP32 X and matching cosine/sine {expected:?}; got {dtypes:?} with cosine {cos:?} and sine {sin:?}"
            )));
        }
        if layouts[..3].iter().zip(shapes).any(|(layout, shape)| {
            layout.strides.is_some()
                && !nxrt_ir::as_static_shape(shape).is_some_and(|s| layout.is_contiguous(&s))
        }) {
            return Err(unavailable("materialize noncontiguous X, cosine or sine"));
        }
        Ok(())
    }
}

pub(crate) struct RotaryEmbedding {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
}

impl Kernel for RotaryEmbedding {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let [y] = outputs else {
            return Err(unavailable("bind one result Y"));
        };
        let (x, cos, sin) = match inputs {
            [x, cos, sin] => (x, cos, sin),
            [x, cos, sin, positions] if positions.is_absent() => (x, cos, sin),
            _ => {
                return Err(unavailable(
                    "bind X and preindexed cosine/sine without position_ids",
                ));
            }
        };
        let &[b, s, hidden] = x.shape else {
            return Err(unavailable(format!("bind rank-3 X, got {:?}", x.shape)));
        };
        let (head, rotary) = self.spec.widths(hidden)?;
        let expected = [b, s, rotary / 2];
        if cos.shape != expected || sin.shape != expected || y.shape != x.shape {
            return Err(unavailable(format!(
                "bind cosine/sine {expected:?} and Y {:?}; got {:?}, {:?}, {:?}",
                x.shape, cos.shape, sin.shape, y.shape
            )));
        }

        for input in [x, cos, sin] {
            input.validate()?;
            if input.dtype != FLOAT || input.device != self.device || !input.is_contiguous() {
                return Err(unavailable(format!(
                    "bind dense FP32 operands on {:?}",
                    self.device
                )));
            }
        }
        let count = y.validate()?;
        if y.dtype != FLOAT || y.device != self.device || !y.is_contiguous() {
            return Err(unavailable(format!(
                "bind dense FP32 Y on {:?}",
                self.device
            )));
        }
        let blocks = u32::try_from(count.div_ceil(THREADS as usize))
            .ok()
            .filter(|&n| n.checked_mul(THREADS).is_some())
            .ok_or_else(|| {
                unavailable("output exceeds HIP grid limits; split batch or sequence")
            })?;
        if count == 0 {
            return Ok(());
        }
        let mut source = x.data_ptr::<c_void>();
        let mut cosine = cos.data_ptr::<c_void>();
        let mut sine = sin.data_ptr::<c_void>();
        let mut output = y.data_ptr_mut::<c_void>();
        if [source.addr(), cosine.addr(), sine.addr(), output.addr()]
            .into_iter()
            .any(|addr| !addr.is_multiple_of(align_of::<f32>()))
            || [
                (source, x.byte_size()),
                (cosine, cos.byte_size()),
                (sine, sin.byte_size()),
            ]
            .into_iter()
            .any(|(ptr, size)| overlaps(ptr.addr(), size, output.addr(), y.byte_size()))
        {
            return Err(unavailable(
                "bind aligned device tensors and disjoint writable Y",
            ));
        }
        let mut count = count as u64;
        let mut hidden = hidden as u64;
        let mut head = head as u64;
        let mut rotary = rotary as u64;
        let mut interleaved = u32::from(self.spec.interleaved);
        let mut args = [
            ptr_arg(&mut source),
            ptr_arg(&mut cosine),
            ptr_arg(&mut sine),
            ptr_arg(&mut output),
            ptr_arg(&mut count),
            ptr_arg(&mut hidden),
            ptr_arg(&mut head),
            ptr_arg(&mut rotary),
            ptr_arg(&mut interleaved),
        ];
        // SAFETY: ABI, device, shapes, extents and disjoint output storage are
        // checked above, and launch completes before the borrows end.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, SymbolId, ValueId};

    #[test]
    fn validates_head_width_and_preindexed_symbolic_phase_shape() {
        let mut node = Node::new(
            NodeId(0),
            "RotaryEmbedding",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3)],
        );
        node.attributes
            .insert("num_heads".into(), Attribute::Int(3));
        node.attributes
            .insert("rotary_embedding_dim".into(), Attribute::Int(4));
        let spec = Spec::parse(&node, 29).unwrap();
        let b = Dim::Symbolic(SymbolId(0));
        let s = Dim::Symbolic(SymbolId(1));
        let phase = vec![b, s, 2.into()];
        let check = |hidden, sin: Shape| {
            spec.check_inputs(
                &[vec![b, s, Dim::Static(hidden)], phase.clone(), sin],
                &[FLOAT; 3],
                &std::array::from_fn::<_, 3, _>(|_| TensorLayout::contiguous()),
            )
        };
        assert!(check(18, phase.clone()).is_ok());
        assert!(
            check(17, phase.clone())
                .unwrap_err()
                .to_string()
                .contains("num_heads")
        );
        assert!(
            check(9, phase.clone())
                .unwrap_err()
                .to_string()
                .contains("head width")
        );
        assert!(
            check(18, vec![b, Dim::Symbolic(SymbolId(2)), 2.into()])
                .unwrap_err()
                .to_string()
                .contains("matching cosine/sine")
        );
        let mut slots = vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2)), None];
        node.set_inputs(slots.clone());
        assert!(Spec::parse(&node, 29).is_ok());
        slots[3] = Some(ValueId(4));
        node.set_inputs(slots);
        assert!(
            Spec::parse(&node, 29)
                .err()
                .unwrap()
                .to_string()
                .contains("position_ids")
        );
    }
}
