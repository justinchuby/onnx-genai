use std::{ffi::c_void, sync::Arc};

use nxrt_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    attention_window::{AttentionWindow, validate_attention_head_attributes},
};
use nxrt_ir::{DataType, DeviceId, Dim, Node, Shape, TensorLayout};

use crate::hip::HipKernel;

const THREADS: u32 = 128;
const INPUT_SLOTS: [usize; 5] = [0, 1, 2, 4, 5];

fn unavailable(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU opset-29 Attention: {detail}"))
}

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "Attention"
}

pub(crate) struct Spec {
    q_heads: usize,
    kv_heads: usize,
    scale: Option<f32>,
}

impl Spec {
    pub(crate) fn parse(node: &Node, opset: u64) -> Result<Self> {
        if !matches(node)
            || opset != crate::ONNX_OPSET
            || !node.overload.is_empty()
            || !matches!(
                node.inputs(),
                [Some(_), Some(_), Some(_), None, Some(_), Some(_)]
            )
            || !matches!(node.outputs(), [Some(_), Some(_), Some(_)])
        {
            return Err(unavailable(
                "requires standard opset 29 with Q/K/V, an omitted mask, explicit past K/V, and Y/present K/present V; use another provider for other port layouts",
            ));
        }
        validate_attention_head_attributes(
            opset,
            Some(3),
            node.attr("q_num_heads").is_some(),
            node.attr("kv_num_heads").is_some(),
        )?;
        if AttentionWindow::from_node(node, opset)?.is_active()
            || node.attr("is_causal").and_then(nxrt_ir::Attribute::as_int) != Some(1)
            || node.attributes.keys().any(|key| {
                !matches!(
                    key.as_str(),
                    "is_causal"
                        | "scale"
                        | "q_num_heads"
                        | "kv_num_heads"
                        | "left_window_size"
                        | "right_window_size"
                )
            })
        {
            return Err(unavailable(
                "supports causal unmasked attention without window, softcap, or extra score outputs; use another provider for those modes",
            ));
        }
        let heads = |name| {
            node.attr(name)
                .and_then(nxrt_ir::Attribute::as_int)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n != 0)
                .ok_or_else(|| {
                    unavailable(format!(
                        "declare a positive integer {name} for rank-3 inputs"
                    ))
                })
        };
        let q_heads = heads("q_num_heads")?;
        let kv_heads = heads("kv_num_heads")?;
        if !q_heads.is_multiple_of(kv_heads) {
            return Err(unavailable(format!(
                "query heads {q_heads} must be a multiple of KV heads {kv_heads}"
            )));
        }
        let scale = node
            .attr("scale")
            .map(|attr| {
                attr.as_float()
                    .filter(|n| n.is_finite() && *n > 0.0)
                    .ok_or_else(|| unavailable("scale must be a finite positive float"))
            })
            .transpose()?;
        Ok(Self {
            q_heads,
            kv_heads,
            scale,
        })
    }

    pub(crate) fn supports_inputs(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        if shapes.len() != 6
            || dtypes.len() != 6
            || layouts.len() != 6
            || INPUT_SLOTS
                .iter()
                .zip([3, 3, 3, 4, 4])
                .any(|(&slot, rank)| {
                    dtypes[slot] != DataType::Float32
                        || shapes[slot].len() != rank
                        || !(layouts[slot].strides.is_none()
                            || nxrt_ir::as_static_shape(&shapes[slot])
                                .is_some_and(|s| layouts[slot].is_contiguous(&s)))
                })
        {
            return Err(unavailable(
                "bind dense FP32 rank-3 Q/K/V and rank-4 past K/V",
            ));
        }
        for (&slot, heads) in [0, 1, 2]
            .iter()
            .zip([self.q_heads, self.kv_heads, self.kv_heads])
        {
            if !matches!(shapes[slot][2], Dim::Static(width) if width > 0 && width.is_multiple_of(heads))
            {
                return Err(unavailable(format!(
                    "input {slot} needs a positive concrete hidden width divisible by {heads} heads"
                )));
            }
        }
        if let Some(concrete) = INPUT_SLOTS
            .iter()
            .map(|&slot| nxrt_ir::as_static_shape(&shapes[slot]))
            .collect::<Option<Vec<_>>>()
        {
            self.geometry([
                &concrete[0],
                &concrete[1],
                &concrete[2],
                &concrete[3],
                &concrete[4],
            ])?;
        }
        Ok(())
    }

    fn geometry(&self, shapes: [&[usize]; 5]) -> Result<Geometry> {
        let [
            [b, s, q],
            [kb, ks, k],
            [vb, vs, v],
            [pb, pkh, p, kd],
            [pv_b, pvh, vp, vd],
        ] = shapes
        else {
            return Err(unavailable("bind [B,S,H] Q/K/V and [B,Hkv,P,D] past K/V"));
        };
        if *b == 0
            || *s == 0
            || b != kb
            || b != vb
            || b != pb
            || b != pv_b
            || s != ks
            || s != vs
            || p != vp
            || *pkh != self.kv_heads
            || *pvh != self.kv_heads
            || *kd == 0
            || *vd == 0
            || kd.checked_mul(self.q_heads) != Some(*q)
            || kd.checked_mul(self.kv_heads) != Some(*k)
            || vd.checked_mul(self.kv_heads) != Some(*v)
        {
            return Err(unavailable(format!(
                "inconsistent input shapes {shapes:?}; keep batch, current length and past length shared and match declared heads and head widths"
            )));
        }
        let overflow = || {
            unavailable(format!(
                "geometry {shapes:?} overflows HIP launch or tensor capacity; reduce sequence or batch"
            ))
        };
        let total = p.checked_add(*s).ok_or_else(overflow)?;
        let extent = |dims: &[usize]| {
            nxrt_ir::checked_expected_bytes(DataType::Float32, dims)
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .map(|bytes| bytes / size_of::<f32>())
                .ok_or_else(overflow)
        };
        let present_key = [*b, self.kv_heads, total, *kd];
        let present_value = [*b, self.kv_heads, total, *vd];
        let hidden = vd.checked_mul(self.q_heads).ok_or_else(overflow)?;
        let y = [*b, *s, hidden];
        let _ = extent(&y)?;
        for shape in shapes {
            extent(shape)?;
        }
        let key_elements = extent(&present_key)?;
        let value_elements = extent(&present_value)?;
        let copy_blocks = key_elements
            .checked_add(value_elements)
            .ok_or_else(overflow)?
            .div_ceil(THREADS as usize);
        let blocks = b
            .checked_mul(*s)
            .and_then(|n| n.checked_mul(self.q_heads))
            .and_then(|n| n.checked_mul(vd.div_ceil(THREADS as usize)))
            .and_then(|n| n.checked_add(copy_blocks))
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| n.checked_mul(THREADS).is_some())
            .ok_or_else(overflow)?;
        Ok(Geometry {
            seq: *s,
            past: *p,
            key_width: *kd,
            value_width: *vd,
            y,
            present_key,
            present_value,
            key_elements,
            value_elements,
            copy_blocks: copy_blocks as u32,
            blocks,
        })
    }
}

struct Geometry {
    seq: usize,
    past: usize,
    key_width: usize,
    value_width: usize,
    y: [usize; 3],
    present_key: [usize; 4],
    present_value: [usize; 4],
    key_elements: usize,
    value_elements: usize,
    copy_blocks: u32,
    blocks: u32,
}

pub(crate) struct Attention {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
}

fn overlaps(x: usize, n: usize, y: usize, m: usize) -> bool {
    n != 0 && m != 0 && if x <= y { y - x < n } else { x - y < m }
}

impl Kernel for Attention {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([q, k, v, mask, pk, pv], [y, k_out, v_out]) = (inputs, outputs) else {
            return Err(unavailable("bind six positional inputs and three outputs"));
        };
        if !mask.is_absent() {
            return Err(unavailable("mask must be omitted"));
        }
        let source = [q, k, v, pk, pv];
        let geometry = self.spec.geometry(source.map(|view| view.shape))?;
        let mut destinations = [y, k_out, v_out];
        for (out, expected) in destinations.iter().zip([
            geometry.y.as_slice(),
            geometry.present_key.as_slice(),
            geometry.present_value.as_slice(),
        ]) {
            out.validate()?;
            if out.dtype != DataType::Float32
                || out.device != self.device
                || out.is_absent()
                || !out.is_contiguous()
                || out.shape != expected
            {
                return Err(unavailable(format!(
                    "bind dense FP32 output {expected:?} on {:?}; present logical length must equal past plus current length",
                    self.device
                )));
            }
        }
        for view in source {
            view.validate()?;
            if view.dtype != DataType::Float32
                || view.device != self.device
                || !view.is_contiguous()
                || (view.is_absent() && view.numel() != 0)
            {
                return Err(unavailable(format!(
                    "bind dense FP32 inputs on {:?}",
                    self.device
                )));
            }
        }
        let mut src = source.map(|v| v.data_ptr::<c_void>());
        let mut dst = destinations.each_mut().map(|v| v.data_ptr_mut::<c_void>());
        let out_sizes = destinations.map(|v| v.byte_size());
        for (index, out) in dst.iter().enumerate() {
            if source
                .iter()
                .zip(src)
                .any(|(v, ptr)| overlaps(ptr.addr(), v.byte_size(), out.addr(), out_sizes[index]))
                || dst[..index]
                    .iter()
                    .zip(out_sizes)
                    .any(|(ptr, bytes)| overlaps(ptr.addr(), bytes, out.addr(), out_sizes[index]))
            {
                return Err(unavailable(
                    "bind disjoint outputs; this kernel does not update KV in place",
                ));
            }
        }
        let mut sizes = [
            geometry.seq as u64,
            geometry.past as u64,
            self.spec.q_heads as u64,
            self.spec.kv_heads as u64,
            geometry.key_width as u64,
            geometry.value_width as u64,
            geometry.key_elements as u64,
            geometry.value_elements as u64,
        ];
        let mut copy_blocks = geometry.copy_blocks;
        let mut root_scale = self
            .spec
            .scale
            .unwrap_or_else(|| (geometry.key_width as f32).sqrt().recip())
            .sqrt();
        let [q, k, v, pk, pv] = src.each_mut().map(ptr_arg);
        let [y, present_key, present_value] = dst.each_mut().map(ptr_arg);
        let [
            seq,
            past,
            q_heads,
            kv_heads,
            key_width,
            value_width,
            key_elements,
            value_elements,
        ] = sizes.each_mut().map(ptr_arg);
        let mut args = [
            q,
            k,
            v,
            pk,
            pv,
            y,
            present_key,
            present_value,
            seq,
            past,
            q_heads,
            kv_heads,
            key_width,
            value_width,
            key_elements,
            value_elements,
            ptr_arg(&mut copy_blocks),
            ptr_arg(&mut root_scale),
        ];
        // SAFETY: Geometry proves each addressable extent, validates disjoint
        // destinations, and all views stay borrowed until HIP finishes.
        unsafe {
            self.kernel.launch_with_shared(
                geometry.blocks,
                THREADS,
                THREADS * size_of::<f32>() as u32,
                &mut args,
            )
        }
    }
}

fn ptr_arg<T>(arg: &mut T) -> *mut c_void {
    std::ptr::from_mut(arg).cast()
}
