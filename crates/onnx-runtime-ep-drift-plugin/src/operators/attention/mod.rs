use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{Backend, DeviceGraph, bhwc, checked_dims, diagnostic};

pub(super) mod lowering;

pub(super) struct Attention<'a> {
    inputs: &'a [Vec<usize>],
    outputs: Vec<Vec<usize>>,
    geometry: [i32; 16],
    mask: Option<[i32; 4]>,
    has_past: bool,
    external_cache: bool,
}

pub(super) struct AttentionSpec {
    q_heads: Option<usize>,
    kv_heads: Option<usize>,
    causal: bool,
    scale: Option<f32>,
    softcap: f32,
    mask_present: bool,
    has_past: bool,
    external_cache: bool,
    present: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlatCache {
    Float32,
    PackedF16,
    PackedF8E4M3,
}

impl AttentionSpec {
    pub(super) fn parse(node: &Node, opset: u64) -> Option<Self> {
        if node.op_type != "Attention"
            || !node.is_default_domain()
            || opset < 23
            || !matches!(
                node.outputs.as_slice(),
                [Some(_)] | [Some(_), Some(_), Some(_)]
            )
        {
            return None;
        }
        let [Some(_), Some(_), Some(_), ..] = node.inputs.as_slice() else {
            return None;
        };
        if node.inputs.len() > 7 {
            return None;
        }
        let mask_present = node.inputs.get(3).is_some_and(Option::is_some);
        let has_past = node.inputs.get(4).is_some_and(Option::is_some);
        let external_cache = node.inputs.get(6).is_some_and(Option::is_some);
        if has_past != node.inputs.get(5).is_some_and(Option::is_some)
            || (external_cache && (opset < 24 || has_past || node.outputs.len() != 1))
        {
            return None;
        }

        let mut q_heads = None;
        let mut kv_heads = None;
        let mut causal = false;
        let mut scale = None;
        let mut softcap = 0.0f32;
        for (name, value) in &node.attributes {
            match name.as_str() {
                "q_num_heads" => q_heads = Some(usize::try_from(value.as_int()?).ok()?),
                "kv_num_heads" => kv_heads = Some(usize::try_from(value.as_int()?).ok()?),
                "is_causal" if matches!(value.as_int(), Some(0 | 1)) => {
                    causal = value.as_int()? == 1
                }
                "scale" => scale = Some(value.as_float()?),
                "softcap" => softcap = value.as_float()?,
                "softmax_precision" if matches!(value.as_int(), Some(0 | 1)) => {}
                "qk_matmul_output_mode" if value.as_int() == Some(0) => {}
                _ => return None,
            }
        }
        if scale.is_some_and(|value| !value.is_finite() || value < 0.0)
            || !softcap.is_finite()
            || softcap < 0.0
        {
            return None;
        }
        Some(Self {
            q_heads,
            kv_heads,
            causal,
            scale,
            softcap,
            mask_present,
            has_past,
            external_cache,
            present: node.outputs.len() == 3,
        })
    }

    pub(super) fn supports(&self, shapes: &[Shape], types: &[DataType]) -> bool {
        let [q, k, v, ..] = shapes else {
            return false;
        };
        if !matches!(
            types,
            [DataType::Float32, DataType::Float32, DataType::Float32, ..]
        ) || (self.mask_present
            && (!matches!(types.get(3), Some(DataType::Bool | DataType::Float32))
                || shapes.get(3).is_none_or(|shape| shape.len() > 4)))
            || (self.has_past
                && (types.get(4..6) != Some(&[DataType::Float32, DataType::Float32])
                    || shapes
                        .get(4..6)
                        .is_none_or(|caches| caches.iter().any(|shape| shape.len() != 4))))
            || (self.external_cache
                && (types.get(6) != Some(&DataType::Int64)
                    || shapes.get(6).is_none_or(|shape| shape.len() != 1)))
        {
            return false;
        }
        match q.len() {
            3 => {
                k.len() == 3
                    && v.len() == 3
                    && self.q_heads.is_some_and(|heads| heads != 0)
                    && self.kv_heads.is_some_and(|heads| heads != 0)
            }
            4 => k.len() == 4 && v.len() == 4 && self.q_heads.is_none() && self.kv_heads.is_none(),
            _ => false,
        }
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(DynamicAttention {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_graph(
        &self,
        builder: &mut crate::drift::builder::Builder,
        inputs: &[Option<crate::drift::builder::Value>],
        shapes: &[Vec<usize>],
        bool_mask: bool,
        [flat_key, flat_value]: [Option<FlatCache>; 2],
        mask_limit: Option<crate::drift::builder::Value>,
        bounded_decode_keys: i32,
        metal_subgroup: bool,
    ) -> Result<Vec<crate::drift::builder::Value>> {
        let fail = || {
            EpError::KernelFailed("ML Drift whole-graph Attention needs concrete Q/K/V, an optional FP32 bias and paired cache inputs".into())
        };
        let geometry = self.geometry(shapes).ok_or_else(fail)?;
        if self.external_cache {
            return Err(fail());
        }
        let [
            batch,
            qh,
            kh,
            queries,
            keys,
            past,
            depth,
            vd,
            flags,
            scale,
            softcap,
            scalar,
            _,
            window,
            ..,
        ] = geometry.geometry;
        let port = |slot: usize| inputs.get(slot).and_then(Option::as_ref).ok_or_else(fail);
        let bind =
            |builder: &mut crate::drift::builder::Builder, slot, heads, sequence, channels| {
                if flags & 4 != 0 && sequence > 1 && heads > 1 {
                    let value = builder.reshape(port(slot)?, [batch, sequence, heads, channels])?;
                    let value = builder.transpose(&value, [0, 2, 1, 3])?;
                    builder.reshape(&value, [1, batch * heads, sequence, channels])
                } else {
                    builder.reshape(port(slot)?, [1, batch * heads, sequence, channels])
                }
            };
        let query = bind(builder, 0, qh, queries, depth)?;
        let mut key = if flat_key.is_some() {
            port(1)?.clone()
        } else {
            bind(builder, 1, kh, keys, depth)?
        };
        let mut value = if flat_value.is_some() {
            port(2)?.clone()
        } else {
            bind(builder, 2, kh, keys, vd)?
        };
        if past > 0 {
            let past_k = builder.reshape(port(4)?, [1, batch * kh, past, depth])?;
            let past_v = builder.reshape(port(5)?, [1, batch * kh, past, vd])?;
            key = builder.concat(&[past_k, key], 2)?;
            value = builder.concat(&[past_v, value], 2)?;
        }
        let mask = geometry
            .mask
            .map(|[batches, heads, q, k]| {
                Ok::<_, EpError>(lowering::Bias {
                    tensor: builder.reshape(port(3)?, [1, batches * heads, q, k])?,
                    batches,
                    heads,
                    scalar: scalar != 0,
                    boolean: bool_mask,
                })
            })
            .transpose()?;
        let bound = bool_mask && queries == 1 && (128..=1_048_576).contains(&keys);
        let mask_limit = mask_limit.filter(|_| {
            bound
                && past == 0
                && batch == 1
                && matches!(geometry.mask, Some([1, 1, 1, width]) if width == keys)
        });
        let value_layout = flat_value.map(|storage| ([1, batch * kh, keys, vd], storage));
        let key_layout = flat_key.map(|storage| ([1, batch * kh, keys, depth], storage));
        let workspace = (((vd / 4 + 31) / 32) * 32) as u32;
        // Limit unbounded scans to 1 KiB. A shared bound can admit a larger
        // scratch row without scanning its invisible tail.
        let max_keys = if mask_limit.is_some() {
            bounded_decode_keys.max(1_048_576)
        } else {
            1_048_576
        };
        let fuse_scores = metal_subgroup
            && batch == 1
            && queries == 1
            && past == 0
            && !self.causal
            && bool_mask
            && window <= 0
            && f32::from_bits(softcap as u32) == 0.0
            && scalar == 0
            && depth % 4 == 0
            && (4..=max_keys).contains(&keys)
            && keys % 4 == 0
            && (4..=512).contains(&vd)
            && vd % 4 == 0
            && matches!(geometry.mask, Some([1, 1, 1, width]) if width == keys)
            && builder.supports_x_workgroup(workspace)?;
        let total_keys = keys + past;
        let flash_prefill = metal_subgroup
            && batch == 1
            && queries >= 4
            && window <= 0
            && f32::from_bits(softcap as u32) == 0.0
            && scalar == 0
            && depth % 4 == 0
            && (4..=512).contains(&depth)
            && total_keys > 0
            && (mask.is_none() || total_keys % 4 == 0)
            && (4..=512).contains(&vd)
            && vd % 4 == 0
            && ((bool_mask
                && !self.causal
                && matches!(
                    geometry.mask,
                    Some([1, mh, mq, mk])
                        if (mh == 1 || mh == qh)
                            && (mq == 1 || mq == queries)
                            && mk == total_keys
                ))
                || mask.is_none())
            && builder.supports_x_workgroup(128)?;
        let mut output = if fuse_scores {
            if keys > 256 {
                lowering::score_softmax_value_decode_split_k(
                    builder,
                    query,
                    key.clone(),
                    mask.expect("fused decode needs a bool mask").tensor,
                    f32::from_bits(scale as u32),
                    mask_limit,
                    key_layout,
                    value.clone(),
                    value_layout,
                )?
            } else {
                lowering::score_softmax_value_decode(
                    builder,
                    query,
                    key.clone(),
                    mask.expect("fused decode needs a bool mask").tensor,
                    f32::from_bits(scale as u32),
                    mask_limit,
                    key_layout,
                    value.clone(),
                    value_layout,
                )?
            }
        } else if flash_prefill {
            let mask_info = mask.as_ref().map(|m| {
                (
                    m.tensor.clone(),
                    m.heads,
                    geometry.mask.expect("mask geometry")[2],
                )
            });
            lowering::score_softmax_value_prefill(
                builder,
                query,
                key.clone(),
                value.clone(),
                mask_info,
                self.causal,
                past,
                f32::from_bits(scale as u32),
                key_layout,
                value_layout,
            )?
        } else {
            let logits = lowering::scores_with_flat_key(
                builder,
                query,
                key.clone(),
                lowering::ScoreOptions {
                    query_heads: qh,
                    lengths: None,
                    mask,
                    causal: self.causal,
                    causal_offset: past,
                    scale: f32::from_bits(scale as u32),
                    softcap: f32::from_bits(softcap as u32),
                    split_scale: true,
                    window,
                    padding: None,
                    finite_causal_fill: false,
                    bfloat: false,
                    exporter_bias: false,
                    empty_external_bias: false,
                },
                key_layout,
                mask_limit.clone(),
            )?;
            let probability =
                lowering::softmax_with_bound(builder, logits, None, false, bound, mask_limit)?;
            lowering::values_with_bound(
                builder,
                probability,
                value.clone(),
                false,
                None,
                bound,
                value_layout,
            )?
        };
        if flags & 4 != 0 && queries > 1 && qh > 1 {
            output = builder.reshape(&output, [batch, qh, queries, vd])?;
            output = builder.transpose(&output, [0, 2, 1, 3])?;
        }
        let output = builder.reshape(&output, bhwc(&geometry.outputs[0]).ok_or_else(fail)?)?;
        if self.present {
            Ok(vec![
                output,
                builder.reshape(&key, bhwc(&geometry.outputs[1]).ok_or_else(fail)?)?,
                builder.reshape(&value, bhwc(&geometry.outputs[2]).ok_or_else(fail)?)?,
            ])
        } else {
            Ok(vec![output])
        }
    }

    /// Check whether this Attention node supports direct sparse-indexed
    /// execution from `[1, expected_rows, W]` indices over `expected_keys`.
    pub(crate) fn supports_sparse_indexed(
        &self,
        shapes: &[Vec<usize>],
        expected_rows: usize,
        expected_keys: usize,
    ) -> bool {
        if self.external_cache || self.causal || self.present {
            return false;
        }
        let Some(geometry) = self.geometry_with_options(shapes, false) else {
            return false;
        };
        let [
            batch,
            _qh,
            _kh,
            queries,
            keys,
            past,
            depth,
            vd,
            _,
            _,
            softcap,
            scalar,
            _,
            window,
            ..,
        ] = geometry.geometry;
        batch == 1
            && past == 0
            && queries == expected_rows as i32
            && keys == expected_keys as i32
            && window <= 0
            && f32::from_bits(softcap as u32) == 0.0
            && scalar == 0
            && depth % 4 == 0
            && vd % 4 == 0
            && (4..=512).contains(&depth)
            && (4..=512).contains(&vd)
    }

    /// Execute whole-graph Attention directly from compact deduplicated ascending
    /// key indices `(unique_keys, counts)` produced by `visibility::emit_compact_indices`,
    /// completely bypassing the O(S * ctx) boolean visibility mask.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_graph_sparse_indexed(
        &self,
        builder: &mut crate::drift::builder::Builder,
        inputs: &[Option<crate::drift::builder::Value>],
        shapes: &[Vec<usize>],
        [flat_key, flat_value]: [Option<FlatCache>; 2],
        unique_keys: crate::drift::builder::Value,
        counts: crate::drift::builder::Value,
    ) -> Result<Vec<crate::drift::builder::Value>> {
        let fail = || {
            EpError::KernelFailed(
                "ML Drift sparse-indexed Attention requires concrete batch=1 Q/K/V without external/past cache"
                    .into(),
            )
        };
        let geometry = self.geometry_with_options(shapes, false).ok_or_else(fail)?;
        if self.external_cache || self.causal || self.present {
            return Err(fail());
        }
        let [
            batch,
            qh,
            kh,
            queries,
            keys,
            past,
            depth,
            vd,
            flags,
            scale,
            softcap,
            scalar,
            _,
            window,
            ..,
        ] = geometry.geometry;
        if batch != 1
            || past != 0
            || window > 0
            || f32::from_bits(softcap as u32) != 0.0
            || scalar != 0
            || depth % 4 != 0
            || vd % 4 != 0
            || !(4..=512).contains(&depth)
            || !(4..=512).contains(&vd)
        {
            return Err(fail());
        }
        let port = |slot: usize| inputs.get(slot).and_then(Option::as_ref).ok_or_else(fail);
        let bind =
            |builder: &mut crate::drift::builder::Builder, slot, heads, sequence, channels| {
                if flags & 4 != 0 && sequence > 1 && heads > 1 {
                    let value = builder.reshape(port(slot)?, [batch, sequence, heads, channels])?;
                    let value = builder.transpose(&value, [0, 2, 1, 3])?;
                    builder.reshape(&value, [1, batch * heads, sequence, channels])
                } else {
                    builder.reshape(port(slot)?, [1, batch * heads, sequence, channels])
                }
            };
        let query = bind(builder, 0, qh, queries, depth)?;
        let key = if flat_key.is_some() {
            port(1)?.clone()
        } else {
            bind(builder, 1, kh, keys, depth)?
        };
        let value = if flat_value.is_some() {
            port(2)?.clone()
        } else {
            bind(builder, 2, kh, keys, vd)?
        };
        let key_layout = flat_key.map(|storage| ([1, kh, keys, depth], storage));
        let value_layout = flat_value.map(|storage| ([1, kh, keys, vd], storage));
        let scale_f32 = f32::from_bits(scale as u32);
        let mut output = if queries == 1 {
            lowering::score_softmax_value_decode_sparse_indexed(
                builder,
                query,
                key,
                unique_keys,
                counts,
                scale_f32,
                key_layout,
                value,
                value_layout,
            )?
        } else {
            lowering::score_softmax_value_prefill_sparse_indexed(
                builder,
                query,
                key,
                value,
                unique_keys,
                counts,
                scale_f32,
                key_layout,
                value_layout,
            )?
        };
        if flags & 4 != 0 && queries > 1 && qh > 1 {
            output = builder.reshape(&output, [batch, qh, queries, vd])?;
            output = builder.transpose(&output, [0, 2, 1, 3])?;
        }
        let output = builder.reshape(&output, bhwc(&geometry.outputs[0]).ok_or_else(fail)?)?;
        Ok(vec![output])
    }

    fn geometry<'a>(&self, inputs: &'a [Vec<usize>]) -> Option<Attention<'a>> {
        self.geometry_with_options(inputs, true)
    }

    fn geometry_with_options<'a>(
        &self,
        inputs: &'a [Vec<usize>],
        require_materialized_scores: bool,
    ) -> Option<Attention<'a>> {
        let Self {
            q_heads,
            kv_heads,
            causal,
            scale,
            softcap,
            mask_present,
            has_past,
            external_cache,
            present,
        } = *self;
        let [query, key, value, ..] = inputs else {
            return None;
        };
        let sequence_first = query.len() == 3;
        let resolve = |shape: &[usize], configured: Option<usize>| -> Option<[usize; 4]> {
            checked_dims(shape)?;
            match shape {
                [batch, heads, seq, depth] if !sequence_first && configured.is_none() => {
                    Some([*batch, *heads, *seq, *depth])
                }
                [batch, seq, hidden] if sequence_first => {
                    let heads =
                        configured.filter(|&count| count > 0 && hidden.is_multiple_of(count))?;
                    Some([*batch, heads, *seq, hidden / heads])
                }
                _ => None,
            }
        };
        let [batch, qh, qseq, depth] = resolve(query, q_heads)?;
        let [kb, kvh, kseq, kd] = resolve(key, kv_heads)?;
        let [vb, vh, vseq, vd] = resolve(value, kv_heads)?;
        if kb != batch || vb != batch || vh != kvh || vseq != kseq || kd != depth || qh % kvh != 0 {
            return None;
        }

        let past = if has_past {
            let [pb, ph, seq, pd] = inputs.get(4)?.as_slice() else {
                return None;
            };
            if *pb != batch
                || *ph != kvh
                || *pd != depth
                || inputs.get(5)?.as_slice() != [batch, kvh, *seq, vd]
            {
                return None;
            }
            *seq
        } else {
            0
        };
        if external_cache && inputs.get(6)?.as_slice() != [batch] {
            return None;
        }
        let total = kseq.checked_add(past)?;
        checked_dims(&[batch, kvh, total, depth])?;
        checked_dims(&[batch, kvh, total, vd])?;
        let score_shape = [batch, qh, qseq, total];
        if require_materialized_scores {
            checked_dims(&score_shape)?;
        } else {
            // Sparse-indexed Attention never materializes the O(qh * qseq * total)
            // score cube or O(qseq * total) mask; only validate individual axes.
            for &dim in &score_shape {
                if dim == 0 || dim > i32::MAX as usize {
                    return None;
                }
            }
        }
        let mask = if mask_present {
            let dims = if require_materialized_scores {
                bhwc(inputs.get(3)?)?
            } else {
                let raw = inputs.get(3)?;
                if raw.is_empty() || raw.len() > 4 {
                    return None;
                }
                let mut padded = [1i32; 4];
                let offset = 4 - raw.len();
                for (i, &dim) in raw.iter().enumerate() {
                    if dim == 0 || dim > i32::MAX as usize {
                        return None;
                    }
                    padded[offset + i] = dim as i32;
                }
                padded
            };
            if !dims
                .iter()
                .zip(score_shape)
                .enumerate()
                .all(|(axis, (&actual, extent))| {
                    actual == 1
                        || actual as usize == extent
                        || (axis == 3 && (actual as usize) < extent)
                })
            {
                return None;
            }
            Some(dims)
        } else {
            None
        };

        let mut outputs = vec![if sequence_first {
            vec![batch, qseq, qh.checked_mul(vd)?]
        } else {
            vec![batch, qh, qseq, vd]
        }];
        checked_dims(&outputs[0])?;
        if present {
            outputs.push(vec![batch, kvh, total, depth]);
            outputs.push(vec![batch, kvh, total, vd]);
        }
        let scale = scale.unwrap_or(0.0);
        if !scale.is_finite() || scale < 0.0 || !softcap.is_finite() || softcap < 0.0 {
            return None;
        }
        let scale = if scale == 0.0 {
            1.0 / (depth as f32).sqrt()
        } else {
            scale
        };
        let flags = i32::from(causal)
            | (i32::from(present) << 1)
            | (i32::from(sequence_first) << 2)
            | (i32::from(external_cache) << 3);
        Some(Attention {
            inputs,
            outputs,
            mask,
            has_past,
            external_cache,
            geometry: [
                batch as i32,
                qh as i32,
                kvh as i32,
                qseq as i32,
                kseq as i32,
                past as i32,
                depth as i32,
                vd as i32,
                flags,
                scale.to_bits() as i32,
                softcap.to_bits() as i32,
                i32::from(mask_present && inputs[3].is_empty()),
                0,
                -1,
                0,
                0,
            ],
        })
    }
}
impl Attention<'_> {
    fn compile(self, backend: Arc<Backend>) -> Result<AttentionKernel> {
        let handle = lowering::compile(&backend.builder_api, self.geometry, self.mask)?;
        Ok(AttentionKernel {
            graph: DeviceGraph { handle, backend },
            inputs: self.inputs.to_vec(),
            outputs: self.outputs,
            mask: self.mask.is_some(),
            has_past: self.has_past,
            past: self.geometry[5] as usize,
            external_cache: self.external_cache,
            cache_length: self.geometry[4],
        })
    }
}

struct DynamicAttention {
    spec: AttentionSpec,
    backend: Arc<Backend>,
    graph: Mutex<Option<AttentionKernel>>,
}

impl Kernel for DynamicAttention {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let mut graph = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift Attention specialization lock is poisoned".into())
        })?;
        if let Some(kernel) = graph.as_ref().filter(|kernel| {
            kernel
                .inputs
                .iter()
                .map(Vec::as_slice)
                .eq(inputs.iter().map(|input| input.shape))
        }) {
            return kernel.execute(inputs, outputs);
        }
        let shapes = inputs
            .iter()
            .map(|input| input.shape.to_vec())
            .collect::<Vec<_>>();
        let geometry = self.spec.geometry(&shapes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift Attention cannot bind {shapes:?}; check batch, head, sequence and mask dimensions"
            ))
        })?;
        let new_past = geometry.geometry[5] as usize;
        if let Some(prev) = graph.as_ref()
            && self.spec.has_past
            && prev.past != new_past
            && !crate::allow_dynamic_kv()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Attention refused to recompile a growing dynamic KV cache (past sequence changed from {} to {}). \
                 Export fixed-capacity in-place KV (ScatterElements along axis 2 with a LessOrEqual position mask) so the graph compiles once and updates KV in place; \
                 set NXRT_DRIFT_ALLOW_DYNAMIC_KV=1 only to debug legacy dynamic KV models.",
                prev.past, new_past
            )));
        }
        graph
            .insert(geometry.compile(Arc::clone(&self.backend))?)
            .execute(inputs, outputs)
    }
}

struct AttentionKernel {
    graph: DeviceGraph,
    inputs: Vec<Vec<usize>>,
    outputs: Vec<Vec<usize>>,
    mask: bool,
    has_past: bool,
    past: usize,
    external_cache: bool,
    cache_length: i32,
}

impl Kernel for AttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift Attention requires dense host FP32 activations, caches and outputs, and an optional boolean or FP32 mask".into()
        )
        };
        let input = |index: usize| {
            let view = inputs.get(index)?;
            (view.shape == self.inputs.get(index)?.as_slice()
                && view.is_contiguous()
                && view.device.is_host_accessible()
                && !view.is_absent())
            .then_some(view)
        };
        let mut sources = Vec::with_capacity(6);
        let bind_float = |index| {
            let view = input(index)
                .filter(|view| view.dtype == DataType::Float32)
                .ok_or_else(invalid)?;
            let pointer = view.data_ptr::<f32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            Ok(pointer.cast::<c_void>())
        };
        for index in 0..3 {
            sources.push(bind_float(index)?);
        }
        let mask_bias;
        if self.mask {
            let mask = input(3).ok_or_else(invalid)?;
            match mask.dtype {
                DataType::Float32 => sources.push(bind_float(3)?),
                DataType::Bool => {
                    let pointer = mask.data_ptr::<u8>();
                    if pointer.is_null() {
                        return Err(invalid());
                    }
                    // SAFETY: each element of the validated dense boolean view is one byte.
                    let values =
                        unsafe { std::slice::from_raw_parts(pointer, mask.shape.iter().product()) };
                    mask_bias = values
                        .iter()
                        .map(|&value| if value == 0 { f32::NEG_INFINITY } else { 0.0 })
                        .collect::<Vec<_>>();
                    sources.push(mask_bias.as_ptr().cast());
                }
                _ => return Err(invalid()),
            }
        }
        if self.has_past {
            for index in 4..6 {
                if self.past > 0 {
                    sources.push(bind_float(index)?);
                } else {
                    input(index)
                        .filter(|view| view.dtype == DataType::Float32)
                        .ok_or_else(invalid)?;
                }
            }
        }
        let lengths;
        if self.external_cache {
            let view = input(6)
                .filter(|view| view.dtype == DataType::Int64)
                .ok_or_else(invalid)?;
            let pointer = view.data_ptr::<i64>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            // SAFETY: the validated dense INT64 vector has one entry per batch.
            let raw = unsafe { std::slice::from_raw_parts(pointer, view.shape[0]) };
            lengths = raw.iter().enumerate().map(|(index, &length)| {
                if (0..=i64::from(self.cache_length)).contains(&length) {
                    Ok(length as i32)
                } else {
                    Err(EpError::KernelFailed(format!(
                        "ML Drift Attention nonpad_kv_seqlen[{index}]={length} must be in 0..={}",
                        self.cache_length,
                    )))
                }
            }).collect::<Result<Vec<_>>>()?;
            sources.push(lengths.as_ptr().cast());
        }
        if outputs.len() != self.outputs.len() {
            return Err(invalid());
        }
        let mut destinations = Vec::with_capacity(outputs.len());
        for (output, expected) in outputs.iter_mut().zip(&self.outputs) {
            let pointer = output.data_ptr_mut::<f32>();
            if output.shape != expected
                || output.dtype != DataType::Float32
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
                || output.is_absent()
                || pointer.is_null()
                || !pointer.is_aligned()
            {
                return Err(invalid());
            }
            destinations.push(pointer.cast());
        }
        let mut error = [0; 1024];
        // SAFETY: dense input and output buffers match the compiled ports and remain live.
        let status = unsafe { self.graph.handle.run(&sources, &destinations, &mut error) };
        if status != 0 {
            return Err(diagnostic("execute Attention", &error));
        }
        Ok(())
    }
}

/// One F32 score per key plus a shared i32 for the final value pass.
/// Older backends did not report the limit and keep the existing bound.
pub(crate) fn bounded_decode_keys(workgroup_bytes: u32) -> usize {
    const KEY_BYTES: u32 = size_of::<f32>() as u32;
    const USED_BLOCK_BYTES: u32 = size_of::<i32>() as u32;
    if workgroup_bytes == 0 {
        return 1024;
    }
    (workgroup_bytes.saturating_sub(USED_BLOCK_BYTES) / KEY_BYTES).min(4096) as usize
}

#[test]
fn bounded_decode_respects_reported_workgroup_storage() {
    assert_eq!(bounded_decode_keys(0), 1024);
    assert_eq!(bounded_decode_keys(8 * 1024), 2047);
    assert_eq!(bounded_decode_keys(16 * 1024 + 4), 4096);
    assert_eq!(bounded_decode_keys(32 * 1024), 4096);
}

/// Return the upper bound of visible score blocks for one boolean mask row.
pub(crate) fn mask_bound(
    builder: &mut crate::drift::builder::Builder,
    mask: &crate::drift::builder::Value,
    parallel: bool,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let serial = r#"
MAIN_FUNCTION($0) {
  int end = args.mask.Slices();
  while (end > 0) {
    int4 block = args.mask.Read(0, 0, end - 1);
    if (block.x != 0 || block.y != 0 || block.z != 0 || block.w != 0) break;
    --end;
  }
  args.limit.Write(ucl::Init<int4>(end), 0, 0, 0);
}
"#;
    let parallel_shader = r#"
MAIN_FUNCTION($0) {
  int lane = ucl::GetLocalId<0>();
  int last = 0;
  for (int slice = args.mask.Slices() - 1 - lane; slice >= 0; slice -= 32) {
    int4 block = args.mask.Read(0, 0, slice);
    if (block.x != 0 || block.y != 0 || block.z != 0 || block.w != 0) {
      last = slice + 1;
      break;
    }
  }
  int end = simd_max(last);
  if (lane == 0) args.limit.Write(ucl::Init<int4>(end), 0, 0, 0);
}
"#;
    let (shader, group) = if parallel {
        (parallel_shader, [32, 1, 1])
    } else {
        (serial, [1; 3])
    };
    let mut values = unsafe {
        // SAFETY: the group scans only the declared slices. Lane zero writes
        // the only output. The caller checks Metal subgroup support.
        builder.shader(
            shader,
            &[(c"mask", mask)],
            &[(c"limit", Tensor::new([1; 4], Scalar::I32)?)],
            Some(group),
            Some(group),
        )
    }?;
    Ok(values.remove(0))
}
