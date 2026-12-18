//! Layer, instance, group and RMS normalization on the GPU.

use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, Graph, Node, Shape, checked_numel, gemm::bias_broadcasts};

use super::{
    Backend, DeviceGraph, diagnostic,
    lowering_binary::ElementwiseOperation as Binary,
    region::builder::{Api, Builder, ReductionPrimitive, UnaryPrimitive, Value, WordFormat},
    word_buffer::{WordInput, with_word_output},
};

#[derive(PartialEq, Eq)]
struct Descriptor {
    input: [i32; 4],
    scale: [i32; 4],
    bias: [i32; 4],
    rows: i32,
    columns: i32,
    storage: i32,
    flags: i32,
    epsilon_bits: u32,
    stash: i32,
    scale_storage: i32,
    stat_storage: i32,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift LayerNormalization: {reason}"))
}

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "LayerNormalization"
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

enum Kind {
    Layer,
    Rms {
        simplified: bool,
        stash: i32,
    },
    Instance,
    Group {
        groups: usize,
        per_channel: bool,
        stash: Option<i32>,
    },
}

struct RmsAttributes {
    simplified: bool,
    stash: i32,
    axis: i64,
    epsilon: f32,
}

pub(super) struct Spec {
    kind: Kind,
    axis: usize,
    epsilon: f32,
    bias: bool,
    outputs: Vec<bool>,
}

impl Spec {
    pub(crate) fn epsilon_value(&self) -> f32 {
        self.epsilon
    }

    fn new(node: &Node, opset: u64, rank: usize) -> Result<Self> {
        if opset < 17
            || !matches!(node.inputs(), [Some(_), Some(_)] | [Some(_), Some(_), _])
            || !matches!(node.outputs(), [Some(_)] | [Some(_), _] | [Some(_), _, _])
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "axis" | "epsilon" | "stash_type"))
        {
            return Err(failure(
                "use opset 17 or later with X, Scale, optional B, Y and optional statistics",
            ));
        }
        if let Some(stash) = node.attr("stash_type")
            && stash.as_int() != Some(1)
        {
            return Err(failure("stash_type must be FLOAT (1) on Drift"));
        }
        if !(1..=4).contains(&rank) {
            return Err(failure("bind X with rank 1 through 4"));
        }
        let axis = match node.attr("axis") {
            None => -1,
            Some(axis) => axis.as_int().ok_or_else(|| failure("axis must be INT"))?,
        };
        let axis = nxrt_ir::squeeze::normalize_axes(&[axis], rank)
            .map_err(|_| failure(format_args!("axis {axis} is invalid for rank {rank}")))?[0];
        let epsilon = Self::epsilon(node)
            .ok_or_else(|| failure("epsilon must be a finite nonnegative FLOAT"))?;
        Ok(Self {
            kind: Kind::Layer,
            axis,
            epsilon,
            bias: node.inputs().get(2).is_some_and(Option::is_some),
            outputs: node.outputs().iter().map(Option::is_some).collect(),
        })
    }

    fn epsilon(node: &Node) -> Option<f32> {
        match node.attr("epsilon") {
            None => Some(1e-5),
            Some(value) => value.as_float().filter(|v| v.is_finite() && *v >= 0.0),
        }
    }

    fn rms_attributes(node: &Node, opset: u64) -> Option<RmsAttributes> {
        let simplified = match node.op_type.as_str() {
            "RMSNormalization" if node.is_default_domain() && opset >= 23 => false,
            "SimplifiedLayerNormalization"
                if opset >= 1 && (node.is_default_domain() || node.domain() == "com.microsoft") =>
            {
                true
            }
            _ => return None,
        };
        if node
            .attributes
            .keys()
            .any(|key| !matches!(key.as_str(), "axis" | "epsilon" | "stash_type"))
        {
            return None;
        }
        let stash = match node.attr("stash_type").map(Attribute::as_int) {
            None | Some(Some(1)) => 0,
            Some(Some(10)) if !simplified => 1,
            Some(Some(16)) if !simplified => 2,
            _ => return None,
        };
        let ([Some(_), Some(_)], [Some(_), stats @ ..]) = (node.inputs(), node.outputs()) else {
            return None;
        };
        if stats.len() > usize::from(simplified) {
            return None;
        }
        let axis = match node.attr("axis") {
            Some(axis) => axis.as_int()?,
            None => -1,
        };
        Some(RmsAttributes {
            simplified,
            stash,
            axis,
            epsilon: Self::epsilon(node)?,
        })
    }

    pub(super) fn rms(node: &Node, opset: u64, rank: usize) -> Option<Self> {
        let RmsAttributes {
            simplified,
            stash,
            axis,
            epsilon,
        } = Self::rms_attributes(node, opset)?;
        if rank == 0 || (simplified && rank > 4) {
            return None;
        }
        let axis = nxrt_ir::try_resolve_axis(axis, rank)?;
        Some(Self {
            kind: Kind::Rms { simplified, stash },
            axis,
            epsilon,
            bias: false,
            outputs: node.outputs().iter().map(Option::is_some).collect(),
        })
    }

    pub(crate) fn emit_graph_rms(
        &self,
        builder: &mut crate::drift::builder::Builder,
        x: &crate::drift::builder::Value,
        scale: &crate::drift::builder::Value,
        wire_axes: &[usize],
        subgroup: bool,
    ) -> Result<crate::drift::builder::Value> {
        self.emit_graph_gated_rms(builder, x, scale, None, wire_axes, subgroup)
    }

    pub(crate) fn emit_graph_gated_rms(
        &self,
        builder: &mut crate::drift::builder::Builder,
        x: &crate::drift::builder::Value,
        scale: &crate::drift::builder::Value,
        gate: Option<(&crate::drift::builder::Value, Option<&str>)>,
        wire_axes: &[usize],
        subgroup: bool,
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Binary, Scalar, Tensor};
        if !matches!(
            self.kind,
            Kind::Rms {
                simplified: false,
                stash: 0
            }
        ) {
            return Err(self.failure("whole-graph RMS requires the FP32 stash type"));
        }
        let axes = wire_axes.iter().enumerate().fold(0, |mask, (slot, &axis)| {
            mask | (u32::from(axis >= self.axis) << (4 - wire_axes.len() + slot))
        });
        let [batch, height, width, channels] = x.shape();
        // Keep very wide rows on the native tiled reduction. Within this
        // range one subgroup can normalize a row without global scratch.
        const MAX_SUBGROUP_CHANNELS: i32 = 2048;
        if subgroup
            && channels <= MAX_SUBGROUP_CHANNELS
            && axes == 8
            && channels % 4 == 0
            && scale.shape() == [1, 1, 1, channels]
            && builder.supports_x_workgroup(32)?
            && let Some(planes) = batch.checked_mul(height)
        {
            let epilogue = if let Some((_, read)) = gate {
                let read = read.unwrap_or("float4 gate = args.gate.Read(x, y, slice, batch);");
                // These were separate FP32 outputs before fusion. Retain each
                // original rounding point under Metal's fast-math compilation.
                format!(
                    r#"
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      float4 normalized = (value / ucl::Init<float4>(rms)) * scale;
      {read}
      float4 sigmoid = 1.0f / (1.0f + exp(-gate));
      result = normalized * sigmoid;
    }}
"#
                )
            } else {
                "float4 result = (value / ucl::Init<float4>(rms)) * scale;".to_owned()
            };
            // Avoid materializing a pending flat->grouped reshape on `x`
            // (e.g. QSA K `[1,1,1,512]` -> `[1,1,2,256]`): read flat storage
            // directly when `batch == 1 && height == 1`.
            let stored_x = x.storage_view()?;
            let flat_x = batch == 1
                && height == 1
                && width > 1
                && width
                    .checked_mul(channels)
                    .is_some_and(|total| stored_x.shape() == [1, 1, 1, total]);
            let x_port = if flat_x { &stored_x } else { x };
            let read_x = if flat_x {
                format!("args.input.Read(0, 0, x * {} + slice)", channels / 4)
            } else {
                "args.input.Read(x, y, slice, batch)".to_owned()
            };
            let source = format!(
                r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int x = ucl::GetGlobalId<1>();
  int plane = ucl::GetGlobalId<2>();
  int y = plane % {height};
  int batch = plane / {height};
  float4 sum = ucl::Init<float4>(0.0f);
  for (int slice = lane; slice < {channels} / 4; slice += 32) {{
    float4 value = {read_x};
    sum += value * value;
  }}
  float total = ucl::SubGroupReduceAdd(sum.x + sum.y + sum.z + sum.w);
  float rms = sqrt(total / float({channels}) + ucl::Reinterpret<uint, float>({epsilon}u));
  for (int slice = lane; slice < {channels} / 4; slice += 32) {{
    float4 value = {read_x};
    float4 scale = args.scale.Read(0, 0, slice);
    {epilogue}
    args.output.Write(result, x, y, slice, batch);
  }}
}}
"#,
                epsilon = self.epsilon.to_bits()
            );
            let mut inputs = vec![(c"input", x_port), (c"scale", scale)];
            if let Some((gate, read)) = gate {
                if read.is_none() && gate.shape() != x.shape() {
                    return Err(
                        self.failure("gated RMS expects the same gate and activation extents")
                    );
                }
                inputs.push((c"gate", gate));
            }
            // SAFETY: each subgroup owns exactly one row, with disjoint
            // channel slices and matched scale and activation extents.
            return Ok(unsafe {
                builder.shader(
                    &source,
                    &inputs,
                    &[(c"output", Tensor::new(x.shape(), Scalar::F32)?)],
                    Some([32, width as u32, planes as u32]),
                    Some([32, 1, 1]),
                )
            }?[0]
                .clone());
        }
        if gate.is_some() {
            return Err(self.failure("gated RMS requires subgroup normalization"));
        }
        let deviation = self.rms_deviation(builder, x, axes)?;
        let normalized = builder.binary(Binary::Div, x, &deviation)?;
        builder.binary(Binary::Mul, &normalized, scale)
    }

    fn rms_deviation(
        &self,
        builder: &mut crate::drift::builder::Builder,
        x: &crate::drift::builder::Value,
        axes: u32,
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Binary, Reduction, Scalar, Tensor, Unary};
        let square = builder.binary(Binary::Mul, x, x)?;
        let mean = if axes == 0 {
            square
        } else {
            builder.reduce(Reduction::Mean, &square, axes)?
        };
        let epsilon = builder.constant(
            Tensor::new([1; 4], Scalar::F32)?,
            &self.epsilon.to_le_bytes(),
        )?;
        let stable = builder.binary(Binary::Add, &mean, &epsilon)?;
        builder.unary(Unary::Sqrt, &stable)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_flat_grouped_rms(
        &self,
        builder: &mut crate::drift::builder::Builder,
        x: &crate::drift::builder::Value,
        scale: &crate::drift::builder::Value,
        tokens: i32,
        streams: i32,
        width: i32,
        subgroup: bool,
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Scalar, Tensor};
        let slices = width / 4;
        if subgroup && width % 4 == 0 && builder.supports_x_workgroup(128)? {
            // Consume underlying storage directly when `x` or `scale` carries a
            // pending `[1, tokens, streams, width] <-> [1, 1, tokens, streams * width]`
            // reshape, avoiding 80 GPU reshape dispatches across 40 layers.
            let stored_x = x.storage_view()?;
            let grouped_x = stored_x.shape() == [1, tokens, streams, width];
            let x_port = if grouped_x { &stored_x } else { x };
            let read_x = |idx: &str| {
                if grouped_x {
                    format!("args.input.Read(stream, row, {idx})")
                } else {
                    format!("args.input.Read(row, 0, base + {idx})")
                }
            };
            let stored_scale = scale.storage_view()?;
            let flat_scale = streams
                .checked_mul(width)
                .is_some_and(|total| stored_scale.shape() == [1, 1, 1, total]);
            let scale_port = if flat_scale { &stored_scale } else { scale };
            let read_scale = |idx: &str| {
                if flat_scale {
                    format!("args.scale.Read(0, 0, base + {idx})")
                } else {
                    format!("args.scale.Read(stream, 0, {idx})")
                }
            };
            // 128 threads (4 simdgroups) per (token, stream): for width <= 2048
            // (<=512 float4 slices), keep all <=4 input vectors in registers so
            // input is loaded once from global memory instead of twice.
            let reg_cached = slices <= 512;
            let rx0 = read_x("local");
            let rx1 = read_x("local + 128");
            let rx2 = read_x("local + 256");
            let rx3 = read_x("local + 384");
            let rs0 = read_scale("local");
            let rs1 = read_scale("local + 128");
            let rs2 = read_scale("local + 256");
            let rs3 = read_scale("local + 384");
            let rx_s = read_x("s");
            let rs_s = read_scale("s");
            let body = if reg_cached {
                format!(
                    r#"
  float4 v0 = float4(0.0f), v1 = float4(0.0f), v2 = float4(0.0f), v3 = float4(0.0f);
  float4 sum = float4(0.0f);
  if (local < {slices}) {{ v0 = {rx0}; sum += v0 * v0; }}
  if (local + 128 < {slices}) {{ v1 = {rx1}; sum += v1 * v1; }}
  if (local + 256 < {slices}) {{ v2 = {rx2}; sum += v2 * v2; }}
  if (local + 384 < {slices}) {{ v3 = {rx3}; sum += v3 * v3; }}
  float sg_sum = ucl::SubGroupReduceAdd(sum.x + sum.y + sum.z + sum.w);
  if (lane == 0) partials[sg] = sg_sum;
  ucl::SyncThreads<WorkGroup, Local>();
  float total = partials[0] + partials[1] + partials[2] + partials[3];
  float rms = sqrt(total / float({width}) + ucl::Reinterpret<uint, float>({epsilon}u));
  float4 inv = ucl::Init<float4>(rms);
  if (local < {slices}) {{
    float4 sc = {rs0};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v0 / inv) * sc;
    }}
    args.output.Write(result, row, 0, base + local);
  }}
  if (local + 128 < {slices}) {{
    float4 sc = {rs1};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v1 / inv) * sc;
    }}
    args.output.Write(result, row, 0, base + local + 128);
  }}
  if (local + 256 < {slices}) {{
    float4 sc = {rs2};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v2 / inv) * sc;
    }}
    args.output.Write(result, row, 0, base + local + 256);
  }}
  if (local + 384 < {slices}) {{
    float4 sc = {rs3};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v3 / inv) * sc;
    }}
    args.output.Write(result, row, 0, base + local + 384);
  }}
"#,
                    epsilon = self.epsilon.to_bits()
                )
            } else {
                format!(
                    r#"
  float4 sum = float4(0.0f);
  for (int s = local; s < {slices}; s += 128) {{
    float4 value = {rx_s};
    sum += value * value;
  }}
  float sg_sum = ucl::SubGroupReduceAdd(sum.x + sum.y + sum.z + sum.w);
  if (lane == 0) partials[sg] = sg_sum;
  ucl::SyncThreads<WorkGroup, Local>();
  float total = partials[0] + partials[1] + partials[2] + partials[3];
  float rms = sqrt(total / float({width}) + ucl::Reinterpret<uint, float>({epsilon}u));
  float4 inv = ucl::Init<float4>(rms);
  for (int s = local; s < {slices}; s += 128) {{
    float4 value = {rx_s};
    float4 sc = {rs_s};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (value / inv) * sc;
    }}
    args.output.Write(result, row, 0, base + s);
  }}
"#,
                    epsilon = self.epsilon.to_bits()
                )
            };
            let source = format!(
                r#"
MAIN_FUNCTION($0) {{
  threadgroup float partials[4];
  int local = ucl::GetLocalId<0>();
  int lane = local % 32;
  int sg = local / 32;
  int row = ucl::GetGroupId<1>();
  int stream = ucl::GetGroupId<2>();
  int base = stream * {slices};
  {body}
}}
"#
            );
            // SAFETY: each 128-thread workgroup owns one disjoint (token, stream)
            // of `slices` float4 vectors, reading either flat or grouped storage.
            return Ok(unsafe {
                builder.shader(
                    &source,
                    &[(c"input", x_port), (c"scale", scale_port)],
                    &[(c"output", Tensor::new(x.shape(), Scalar::F32)?)],
                    Some([128, tokens as u32, streams as u32]),
                    Some([128, 1, 1]),
                )
            }?[0]
                .clone());
        }
        let grouped = builder.reshape(x, [1, 1, streams, width])?;
        let deviation = self.rms_deviation(builder, &grouped, 1 << 3)?;
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<0>();
  if (slice >= {streams} * {slices}) return;
  int stream = slice / {slices};
  float4 value = args.input.Read(0, 0, slice);
  float rms = args.deviation.Read(stream, 0, 0).x;
  float4 scale = args.scale.Read(stream, 0, slice % {slices});
  float4 result;
  {{
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float4 normalized = value / ucl::Init<float4>(rms);
    result = normalized * scale;
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
        );
        // The matched graph has disjoint, float4-aligned groups and the
        // original reduction supplies each group's deviation.
        Ok(unsafe {
            builder.shader(
                &source,
                &[(c"input", x), (c"deviation", &deviation), (c"scale", scale)],
                &[(c"output", Tensor::new(x.shape(), Scalar::F32)?)],
                Some([(streams * slices) as u32, 1, 1]),
                Some([32, 1, 1]),
            )
        }?[0]
            .clone())
    }

    fn rms_layout_supported<D>(
        &self,
        input: &[D],
        scale: &[D],
        extent: impl Fn(&D) -> Option<usize>,
    ) -> bool {
        input.len() <= 4
            || (self.axis + 1 == input.len()
                && scale.iter().rev().skip(1).all(|dim| extent(dim) == Some(1)))
    }

    pub(super) fn claim_rms(node: &Node, graph: &Graph, opset: u64) -> Option<Self> {
        let ([Some(x), Some(scale)], [Some(y), stats @ ..]) = (node.inputs(), node.outputs())
        else {
            return None;
        };
        let [x, scale, y] = [x, scale, y].map(|&id| graph.value(id));
        let spec = Self::rms(node, opset, x.shape().len())?;
        let Kind::Rms { simplified, stash } = spec.kind else {
            return None;
        };
        let x_storage = storage(x.dtype())?;
        let scale_storage = storage(scale.dtype())?;
        if x_storage == 0 && scale_storage == 0 && stash == 0 {
            // Use the existing FP32 normalization and fusion lane.
            return None;
        }
        if !spec.rms_layout_supported(x.shape(), scale.shape(), |dim| dim.as_static()) {
            return None;
        }
        let expected_y = if simplified { x.dtype() } else { scale.dtype() };
        if y.dtype() != expected_y
            || !bias_broadcasts(scale.shape(), x.shape(), |dim| dim.as_static())
            || stats
                .iter()
                .flatten()
                .any(|&id| graph.value(id).dtype() != x.dtype())
        {
            return None;
        }
        Some(spec)
    }

    pub(super) fn claim_channel(node: &Node, graph: &Graph, opset: u64) -> Option<Self> {
        if !node.is_default_domain() {
            return None;
        }
        let (kind, affine_extent) = match node.op_type.as_str() {
            "InstanceNormalization" if opset >= 6 => {
                if node.attributes.keys().any(|key| key != "epsilon") {
                    return None;
                }
                (Kind::Instance, None)
            }
            "GroupNormalization" if opset >= 18 => {
                let per_channel = opset >= 21;
                if node.attributes.keys().any(|key| {
                    !matches!(key.as_str(), "epsilon" | "num_groups")
                        && !(per_channel && key == "stash_type")
                }) {
                    return None;
                }
                let groups = usize::try_from(node.attr("num_groups")?.as_int()?).ok()?;
                if groups == 0 || groups > i32::MAX as usize {
                    return None;
                }
                let stash = if per_channel {
                    Some(match node.attr("stash_type").map(Attribute::as_int) {
                        None | Some(Some(1)) => 0,
                        Some(Some(10)) => 1,
                        Some(Some(16)) => 2,
                        _ => return None,
                    })
                } else {
                    None
                };
                (
                    Kind::Group {
                        groups,
                        per_channel,
                        stash,
                    },
                    (!per_channel).then_some(groups),
                )
            }
            _ => return None,
        };
        let ([Some(x), Some(scale), Some(bias)], [Some(y)]) = (node.inputs(), node.outputs())
        else {
            return None;
        };
        let [x, scale, bias, y] = [x, scale, bias, y].map(|&id| graph.value(id));
        if !matches!(storage(x.dtype()), Some(1 | 2))
            || [scale, bias, y]
                .iter()
                .any(|value| value.dtype() != x.dtype())
        {
            return None;
        }
        let [_, channels, spatial @ ..] = x.shape() else {
            return None;
        };
        let channels = channels.as_static();
        match kind {
            Kind::Instance
                if spatial.is_empty() || (x.dtype() == DataType::BFloat16 && opset < 22) =>
            {
                return None;
            }
            Kind::Group { groups, .. } if channels.is_some_and(|c| !c.is_multiple_of(groups)) => {
                return None;
            }
            _ => {}
        }
        let expected = affine_extent.or(channels);
        let affine_matches = |shape: &[nxrt_ir::Dim]| {
            matches!(shape, [n]
                if !matches!((n.as_static(), expected), (Some(a), Some(b)) if a != b))
        };
        if !affine_matches(scale.shape()) || !affine_matches(bias.shape()) {
            return None;
        }
        Some(Self {
            kind,
            axis: 2,
            epsilon: Self::epsilon(node)?,
            bias: true,
            outputs: vec![true],
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(Normalization {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }

    fn op(&self) -> &'static str {
        match self.kind {
            Kind::Layer => "LayerNormalization",
            Kind::Rms {
                simplified: false, ..
            } => "RMSNormalization",
            Kind::Rms {
                simplified: true, ..
            } => "SimplifiedLayerNormalization",
            Kind::Instance => "InstanceNormalization",
            Kind::Group { .. } => "GroupNormalization",
        }
    }

    fn failure(&self, reason: impl std::fmt::Display) -> EpError {
        EpError::KernelFailed(format!("ML Drift {}: {reason}", self.op()))
    }

    fn flags(&self) -> i32 {
        if matches!(self.kind, Kind::Rms { .. }) {
            return i32::from(self.outputs.get(1) == Some(&true)) << 2;
        }
        i32::from(self.bias)
            | i32::from(self.outputs.get(1) == Some(&true)) << 1
            | i32::from(self.outputs.get(2) == Some(&true)) << 2
    }
}

fn rms_fp32(node: &Node, opset: u64, x: &Shape, scale: &Shape) -> Option<Spec> {
    let spec = Spec::rms(node, opset, x.len())?;
    (matches!(
        spec.kind,
        Kind::Rms {
            simplified: false,
            stash: 0
        }
    ) && bias_broadcasts(scale, x, |dim| dim.as_static()))
    .then_some(spec)
}

fn graph_rms_fp32_shapes<'a>(
    node: &Node,
    graph: &'a Graph,
    accepts_dtype: impl Fn(DataType) -> bool,
) -> Option<[Option<&'a Shape>; 2]> {
    let ([Some(x), Some(scale)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    let [x, scale, y] = [x, scale, y].map(|&id| graph.value(id));
    if [x, scale, y]
        .iter()
        .any(|value| !accepts_dtype(value.dtype()))
    {
        return None;
    }
    Some([x.tensor_shape(), scale.tensor_shape()])
}

pub(super) fn admits_graph_rms_fp32(node: &Node, graph: &Graph, opset: u64) -> bool {
    match graph_rms_fp32_shapes(node, graph, |dtype| {
        matches!(dtype, DataType::Float32 | DataType::Undefined)
    }) {
        Some([Some(x), Some(scale)]) => rms_fp32(node, opset, x, scale).is_some(),
        Some(_) => {
            // Intermediate ranks may require specializing a shape-derived
            // view. Parse all rank-independent properties before deferring.
            matches!(
                Spec::rms_attributes(node, opset),
                Some(RmsAttributes {
                    simplified: false,
                    stash: 0,
                    ..
                })
            )
        }
        None => false,
    }
}

pub(super) fn graph_rms_fp32(node: &Node, graph: &Graph, opset: u64) -> Option<Spec> {
    let [Some(x), Some(scale)] =
        graph_rms_fp32_shapes(node, graph, |dtype| dtype == DataType::Float32)?
    else {
        return None;
    };
    rms_fp32(node, opset, x, scale)
}

pub(super) fn supports_rms_fp32(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> bool {
    let [x, scale] = shapes else {
        return false;
    };
    dtypes == [DataType::Float32; 2]
        && rms_fp32(node, opset, x, scale)
            .is_some_and(|spec| spec.rms_layout_supported(x, scale, |dim| dim.as_static()))
}

pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let [x, scale, tail @ ..] = shapes else {
        return Err(failure("bind shapes for X and Scale"));
    };
    let spec = Spec::new(node, opset, x.len())?;
    let dtype = dtypes
        .first()
        .copied()
        .filter(|dtype| storage(*dtype).is_some())
        .ok_or_else(|| failure("bind FP32, FP16 or BF16 X"))?;
    if dtypes.get(1) != Some(&dtype) || (spec.bias && dtypes.get(2) != Some(&dtype)) {
        return Err(failure("Scale and B must have the same dtype as X"));
    }
    if !bias_broadcasts(scale, x, |dim| dim.as_static())
        || (spec.bias
            && tail
                .first()
                .is_none_or(|bias| !bias_broadcasts(bias, x, |dim| dim.as_static())))
    {
        return Err(failure("Scale and B must broadcast to X"));
    }
    Ok(())
}

pub(super) fn prepare(
    node: &Node,
    opset: u64,
    rank: usize,
    backend: Arc<Backend>,
) -> Result<Box<dyn Kernel>> {
    Ok(Spec::new(node, opset, rank)?.prepare(backend))
}

struct Normalization {
    spec: Spec,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Descriptor, DeviceGraph)>>,
}

impl Kernel for Normalization {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [x, scale, tail @ ..] = inputs else {
            return Err(self.spec.failure("bind X and Scale"));
        };
        let bias = tail.first().filter(|input| !input.is_absent());
        if bias.is_some() != self.spec.bias || tail.len() > 1 {
            return Err(self
                .spec
                .failure("runtime B slot differs from the compiled signature"));
        }
        let rms = matches!(self.spec.kind, Kind::Rms { .. });
        let simplified = matches!(
            self.spec.kind,
            Kind::Rms {
                simplified: true,
                ..
            }
        );
        let y_dtype = if simplified { x.dtype } else { scale.dtype };
        let stats_dtype = if simplified {
            x.dtype
        } else {
            DataType::Float32
        };
        let scale_storage = storage(scale.dtype).ok_or_else(|| {
            self.spec
                .failure("Scale requires FP32, FP16 or BF16 storage")
        })?;
        let storage = storage(x.dtype)
            .filter(|&storage| rms || matches!(self.spec.kind, Kind::Layer) || storage != 0)
            .ok_or_else(|| {
                self.spec
                    .failure("X dtype differs from the supported floating-point signature")
            })?;
        if outputs.len() != self.spec.outputs.len() {
            return Err(self
                .spec
                .failure("bind the requested Y and statistic slots"));
        }
        let data_inputs = [Some(x), Some(scale), bias];
        for input in data_inputs.into_iter().flatten() {
            if (!rms && input.dtype != x.dtype)
                || input.is_absent()
                || !input.is_contiguous()
                || !input.device.is_host_accessible()
            {
                return Err(self
                    .spec
                    .failure("bind matching dense host-accessible X, Scale and B"));
            }
            input.validate()?;
        }
        let mut stats_shape = x.shape.to_vec();
        stats_shape
            .get_mut(self.spec.axis..)
            .ok_or_else(|| self.spec.failure("runtime rank cannot resolve axis"))?
            .fill(1);
        for (slot, (output, &requested)) in outputs.iter_mut().zip(&self.spec.outputs).enumerate() {
            if !requested {
                if !output.is_absent() {
                    return Err(self
                        .spec
                        .failure("unexpected live output in an omitted statistic slot"));
                }
                continue;
            }
            let (dtype, shape) = if slot == 0 {
                (y_dtype, x.shape)
            } else {
                (stats_dtype, stats_shape.as_slice())
            };
            if output.is_absent()
                || output.dtype != dtype
                || output.shape != shape
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
            {
                return Err(self.spec.failure(format_args!(
                    "output {slot} must be dense {dtype:?} with shape {shape:?}"
                )));
            }
            output.validate()?;
        }
        let concrete = |shape: &[usize]| {
            if shape.len() > 4 {
                return Err(self
                    .spec
                    .failure("tensor rank exceeds the GPU layout range"));
            }
            let mut padded = [1; 4];
            for (target, &extent) in padded[4 - shape.len()..].iter_mut().zip(shape) {
                *target = i32::try_from(extent).map_err(|_| {
                    self.spec
                        .failure("tensor extent exceeds signed GPU indexing limits")
                })?;
            }
            Ok(padded)
        };
        if matches!(self.spec.kind, Kind::Instance | Kind::Group { .. }) {
            let [_, channels, spatial @ ..] = x.shape else {
                return Err(self.spec.failure("bind X with batch and channel axes"));
            };
            let affine_extent = match self.spec.kind {
                Kind::Group {
                    groups,
                    per_channel,
                    ..
                } => {
                    if !channels.is_multiple_of(groups) {
                        return Err(self.spec.failure(format_args!(
                            "num_groups {groups} must divide channel count {channels}"
                        )));
                    }
                    if per_channel { *channels } else { groups }
                }
                Kind::Instance if spatial.is_empty() => {
                    return Err(self.spec.failure("bind X with at least one spatial axis"));
                }
                _ => *channels,
            };
            if scale.shape != [affine_extent]
                || bias.is_none_or(|bias| bias.shape != [affine_extent])
            {
                return Err(self.spec.failure(format_args!(
                    "Scale and B must have shape [{affine_extent}]"
                )));
            }
            if x.shape.contains(&0) {
                return Ok(());
            }
        } else if !bias_broadcasts(scale.shape, x.shape, |d| Some(*d))
            || bias.is_some_and(|bias| !bias_broadcasts(bias.shape, x.shape, |d| Some(*d)))
        {
            return Err(self.spec.failure("Scale and B must broadcast to X"));
        }
        let (outer, inner) = x.shape.split_at(self.spec.axis);
        let count = |shape: &[usize]| {
            checked_numel(shape)
                .and_then(|count| i32::try_from(count).ok())
                .filter(|&count| count <= i32::MAX - 3)
                .ok_or_else(|| {
                    self.spec
                        .failure("tensor exceeds signed GPU indexing limits")
                })
        };
        let (rows, columns) = if let Kind::Group { groups, .. } = self.spec.kind {
            let rows = count(&[outer[0], groups][..])?;
            let columns = count(inner)?
                .checked_mul(count(&[outer[1] / groups][..])?)
                .ok_or_else(|| {
                    self.spec
                        .failure("group width exceeds signed GPU indexing limits")
                })?;
            (rows, columns)
        } else {
            (count(outer)?, count(inner)?)
        };
        if rows == 0 || columns == 0 {
            // Empty suffix reductions produce NaN per surviving row.
            for (output, &requested) in outputs.iter_mut().zip(&self.spec.outputs).skip(1) {
                if requested && rows != 0 {
                    if simplified && stats_dtype != DataType::Float32 {
                        let nan = if stats_dtype == DataType::Float16 {
                            0x7e00_u16
                        } else {
                            0x7fc0
                        };
                        // SAFETY: the validated dense output contains rows live 16-bit words.
                        let bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                output.data_ptr_mut::<u8>(),
                                output.byte_size(),
                            )
                        };
                        for word in bytes.chunks_exact_mut(2) {
                            word.copy_from_slice(&nan.to_le_bytes());
                        }
                    } else {
                        let pointer = output.data_ptr_mut::<f32>();
                        if !pointer.is_aligned() {
                            return Err(self
                                .spec
                                .failure("statistic output is not aligned for FLOAT storage"));
                        }
                        // SAFETY: the validated dense statistic output holds one FLOAT per row.
                        unsafe {
                            std::slice::from_raw_parts_mut(pointer, rows as usize).fill(f32::NAN)
                        };
                    }
                }
            }
            return Ok(());
        }
        let (input, scale_dims, bias_dims) = match self.spec.kind {
            Kind::Rms { .. } if x.shape.len() > 4 => {
                if !self
                    .spec
                    .rms_layout_supported(x.shape, scale.shape, |extent| Some(*extent))
                {
                    return Err(self.spec.failure(
                        "high-rank RMS requires final-axis reduction and row-shared Scale",
                    ));
                }
                (
                    [1, 1, rows, columns],
                    [1, 1, 1, count(scale.shape)?],
                    [1; 4],
                )
            }
            Kind::Layer | Kind::Rms { .. } => (
                concrete(x.shape)?,
                concrete(scale.shape)?,
                bias.map_or(Ok([1; 4]), |bias| concrete(bias.shape))?,
            ),
            Kind::Group {
                groups,
                per_channel: false,
                ..
            } => {
                let groups = groups as i32;
                let affine = [1, 1, groups, 1];
                ([1, rows / groups, groups, columns], affine, affine)
            }
            Kind::Instance | Kind::Group { .. } => {
                let batch = count(&x.shape[..1])?;
                let channels = count(&x.shape[1..2])?;
                let affine = [1, 1, channels, 1];
                ([1, batch, channels, count(inner)?], affine, affine)
            }
        };
        let descriptor = Descriptor {
            input,
            scale: scale_dims,
            bias: bias_dims,
            rows,
            columns,
            storage,
            flags: self.spec.flags(),
            epsilon_bits: self.spec.epsilon.to_bits(),
            scale_storage,
            stat_storage: if simplified { storage } else { 0 },
            stash: match self.spec.kind {
                Kind::Group { stash, .. } => stash.unwrap_or(storage),
                Kind::Rms { stash, .. } => stash,
                _ => 0,
            },
        };
        let mut sources = Vec::with_capacity(3);
        for input in data_inputs.into_iter().flatten() {
            count(input.shape)?;
            // SAFETY: dense validated host storage covers the checked extent.
            let bytes =
                unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
            sources.push(WordInput::new(bytes));
        }
        let source: Vec<_> = sources.iter().map(|input| input.as_ptr().cast()).collect();
        let mut stats = Vec::with_capacity(2);
        let mut packed_stat = None;
        for (output, &requested) in outputs.iter_mut().zip(&self.spec.outputs).skip(1) {
            if requested {
                if stats_dtype != DataType::Float32 {
                    packed_stat = Some((output.data_ptr_mut::<u8>(), output.byte_size()));
                    continue;
                }
                let pointer = output.data_ptr_mut::<f32>();
                if !pointer.is_aligned() {
                    return Err(self
                        .spec
                        .failure("statistic output is not aligned for FLOAT storage"));
                }
                stats.push(pointer.cast::<c_void>());
            }
        }
        let mut error = [0; 1024];
        let mut cache = self.compiled.lock().map_err(|_| {
            self.spec
                .failure("compiled graph cache is poisoned; recreate the Session")
        })?;
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == descriptor => graph,
            _ => {
                let handle = compile(&self.backend.builder_api, &self.spec.kind, &descriptor)?;
                &cache
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let y = &mut outputs[0];
        // SAFETY: all ports are disjoint validated views held for the synchronous call.
        unsafe {
            with_word_output(y.data_ptr_mut::<u8>(), y.byte_size(), |destination| {
                let launch = |packed_stat: Option<*mut u32>| {
                    let outputs: Vec<_> = std::iter::once(destination.cast())
                        .chain(stats)
                        .chain(packed_stat.map(|pointer| pointer.cast()))
                        .collect();
                    let status = graph.handle.run(&source, &outputs, &mut error);
                    if status != 0 {
                        return Err(diagnostic(self.spec.op(), &error));
                    }
                    Ok(())
                };
                if let Some((pointer, len)) = packed_stat {
                    with_word_output(pointer, len, |output| launch(Some(output)))
                } else {
                    launch(None)
                }
            })
        }
    }
}

fn format(storage: i32) -> Option<WordFormat> {
    match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    }
}

fn round(builder: &mut Builder<'_>, value: Value, storage: i32) -> Result<Value> {
    let Some(format) = format(storage) else {
        return Ok(value);
    };
    let shape = value.shape();
    let count = shape.iter().product();
    let value = builder.reshape(value, [1, 1, 1, count])?;
    let packed = builder.cast_float16_words(value, count, format, false)?;
    let value = builder.cast_float16_words(packed, count, format, true)?;
    builder.reshape(value, shape)
}

fn broadcast(builder: &mut Builder<'_>, op: Binary, left: Value, right: Value) -> Result<Value> {
    let right = builder.tile(right, left.shape())?;
    builder.elementwise(op, left, right, left.shape())
}

fn compile(api: &Api, kind: &Kind, g: &Descriptor) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    let group = matches!(kind, Kind::Group { .. });
    let instance = matches!(kind, Kind::Instance);
    let layer = matches!(kind, Kind::Layer);
    let rms = matches!(kind, Kind::Rms { .. });
    let simplified = matches!(
        kind,
        Kind::Rms {
            simplified: true,
            ..
        }
    );
    let count = g.rows * g.columns;
    let x = builder.flat_float_input(count, format(g.storage))?;
    let x = builder.reshape(x, [1, 1, g.rows, g.columns])?;
    let compute = if (group || rms) && g.stash != g.storage {
        round(&mut builder, x, g.stash)?
    } else {
        x
    };
    let scale = builder.flat_float_input(g.scale.iter().product(), format(g.scale_storage))?;
    let scale = builder.reshape(scale, g.scale)?;
    let reduce_mean = |builder: &mut Builder<'_>, value| {
        let reduced = builder.reduce(value, ReductionPrimitive::Mean, 8)?;
        round(builder, reduced, g.stash)
    };
    let mean = if rms {
        None
    } else {
        Some(reduce_mean(&mut builder, compute)?)
    };
    let mut centered = if let Some(mean) = mean {
        let value = broadcast(&mut builder, Binary::Sub, compute, mean)?;
        round(&mut builder, value, g.stash)?
    } else {
        compute
    };
    if instance {
        let residual = reduce_mean(&mut builder, centered)?;
        centered = broadcast(&mut builder, Binary::Sub, centered, residual)?;
    }
    let square_input = if group { compute } else { centered };
    let squares = builder.elementwise(
        Binary::Mul,
        square_input,
        square_input,
        square_input.shape(),
    )?;
    let squares = round(&mut builder, squares, g.stash)?;
    let mut variance = reduce_mean(&mut builder, squares)?;
    if group {
        // GroupNormalization defines variance as E[X²] - E[X]².
        let mean = mean.ok_or_else(|| failure("missing group mean"))?;
        let mean_square = builder.elementwise(Binary::Mul, mean, mean, mean.shape())?;
        let mean_square = round(&mut builder, mean_square, g.stash)?;
        let value = builder.elementwise(Binary::Sub, variance, mean_square, variance.shape())?;
        variance = round(&mut builder, value, g.stash)?;
    }
    let epsilon = builder.float_constant([1; 4], &[f32::from_bits(g.epsilon_bits)])?;
    let epsilon = round(&mut builder, epsilon, g.stash)?;
    let stable = broadcast(&mut builder, Binary::Add, variance, epsilon)?;
    let stable = round(&mut builder, stable, g.stash)?;
    let stddev = builder.unary(stable, UnaryPrimitive::Sqrt)?;
    let stddev = round(&mut builder, stddev, g.stash)?;
    let inverse = if layer || g.flags & 4 != 0 {
        let numerator = builder.float_constant([1; 4], &[1.0])?;
        let numerator = builder.tile(numerator, stddev.shape())?;
        Some(builder.elementwise(Binary::Div, numerator, stddev, stddev.shape())?)
    } else {
        None
    };
    let normalized = if layer {
        broadcast(
            &mut builder,
            Binary::Mul,
            centered,
            inverse.ok_or_else(|| failure("missing inverse standard deviation"))?,
        )?
    } else {
        let divided = broadcast(&mut builder, Binary::Div, centered, stddev)?;
        round(&mut builder, divided, g.stash)?
    };
    let round_affine = |builder: &mut Builder<'_>, value| {
        if instance || simplified {
            Ok(value)
        } else {
            round(builder, value, g.scale_storage)
        }
    };
    let normalized = builder.reshape(normalized, g.input)?;
    let normalized = round_affine(&mut builder, normalized)?;
    let mut y = broadcast(&mut builder, Binary::Mul, normalized, scale)?;
    if g.flags & 1 != 0 {
        let bias = builder.flat_float_input(g.bias.iter().product(), format(g.storage))?;
        let bias = builder.reshape(bias, g.bias)?;
        let scaled = round_affine(&mut builder, y)?;
        y = broadcast(&mut builder, Binary::Add, scaled, bias)?;
    }
    let flat = |builder: &mut Builder<'_>, value, len, storage| {
        let value = builder.reshape(value, [1, 1, 1, len])?;
        if let Some(format) = format(storage) {
            builder.cast_float16_words(value, len, format, false)
        } else {
            Ok(value)
        }
    };
    let y = flat(
        &mut builder,
        y,
        count,
        if simplified {
            g.storage
        } else {
            g.scale_storage
        },
    )?;
    let mut outputs = vec![y];
    for (flag, value) in [(2, mean), (4, inverse)] {
        if g.flags & flag != 0 {
            let value =
                value.ok_or_else(|| failure("missing requested normalization statistic"))?;
            outputs.push(flat(&mut builder, value, g.rows, g.stat_storage)?);
        }
    }
    builder.finish(&outputs)
}
