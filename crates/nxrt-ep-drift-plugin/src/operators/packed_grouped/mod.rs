//! Metal routed projections read GGUF blocks directly and stage only selected experts.

mod shader;

use std::{
    borrow::Cow,
    ffi::c_void,
    mem::MaybeUninit,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use nxrt_ep_api::{
    EpError, Kernel, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    packed_routed::{packed_group_metadata_layout, packed_group_slot_metadata_layout},
};
use nxrt_ir::{
    DataType, Dim, Graph, Node, RUNTIME_DOMAIN, Shape, ValueId,
    dequantize_packed::{Format, Metadata},
    packed_routed::Op,
    quantized_grouped::{PACKED_EXPERT_MLP_OP, PACKED_OP, PACKED_SWIGLU_OP},
};

use super::{
    Backend, DeviceGraph, diagnostic, grouped_matmul, packed_codecs,
    region::builder,
    word_buffer::{WordInput, with_word_output},
};

const MAX_BATCH_BYTES: usize = 64 << 20;
const MAX_BATCH_ROUTES: usize = 8;
const MAX_GRAPH_EXTENT: i32 = i32::MAX - 3;
const FILL_UNSUPPORTED: i32 = 2;
const OP: Op = Op::GroupedMatMul { transposed: true };

static EXECUTIONS: AtomicUsize = AtomicUsize::new(0);

/// Number of completed packed expert projections.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_packed_grouped_runs() -> usize {
    EXECUTIONS.load(Ordering::Relaxed)
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift PackedGroupedMatMul: {detail}"))
}

pub(super) fn matches(node: &Node) -> bool {
    node.domain() == RUNTIME_DOMAIN
        && matches!(
            node.op_type.as_str(),
            PACKED_OP | PACKED_SWIGLU_OP | PACKED_EXPERT_MLP_OP
        )
        && node.version == Some(1)
}

fn metadata(node: &Node) -> Result<Metadata> {
    let arithmetic =
        nxrt_ir::packed_arithmetic::ActivationArithmetic::from_node(node).map_err(invalid)?;
    if arithmetic != nxrt_ir::packed_arithmetic::ActivationArithmetic::Float32 {
        return Err(invalid(format!(
            "activation_arithmetic='{}' is not implemented; select 'float32' with block_layout_version=1 or a provider implementing it",
            arithmetic.name()
        )));
    }
    let metadata = Metadata::from_node(node).map_err(invalid)?;
    let (block, bytes) = metadata.format().block();
    let &[groups, n, k] = metadata.shape() else {
        return Err(invalid("packed weight shape must be [groups,N,K]"));
    };
    if !cfg!(target_endian = "little")
        || !packed_codecs::supports_format(metadata.format())
        || metadata.dtype() != DataType::Float32
        || groups == 0
        || groups > i32::MAX as usize
        || n == 0
        || k == 0
        || k > MAX_BATCH_BYTES / 4
        || !k.is_multiple_of(block)
        || n.checked_mul(k / block)
            .and_then(|count| count.checked_mul(bytes))
            .is_none_or(|size| size > MAX_BATCH_BYTES)
    {
        return Err(invalid(
            "require a supported little-endian GGUF codec, FP32 output, positive block-aligned rows and at most 64 MiB per expert",
        ));
    }
    Ok(metadata)
}

fn expert_stride(bytes: usize) -> usize {
    bytes.next_multiple_of(4)
}

fn expert_bytes(metadata: &Metadata) -> usize {
    metadata.packed_bytes() / metadata.shape()[0]
}

struct ProjectionMetadata {
    gate: Metadata,
    up: Option<Metadata>,
    down: Option<Metadata>,
    mixture: Option<usize>,
}

impl ProjectionMetadata {
    fn input_count(&self) -> usize {
        3 + usize::from(self.up.is_some())
            + usize::from(self.down.is_some())
            + usize::from(self.mixture.is_some())
    }
}

fn projection_metadata(node: &Node) -> Result<ProjectionMetadata> {
    if nxrt_ir::packed_arithmetic::ActivationArithmetic::from_node(node).map_err(invalid)?
        != nxrt_ir::packed_arithmetic::ActivationArithmetic::Float32
    {
        return Err(invalid(
            "Drift packed expert projections require float32 activation arithmetic",
        ));
    }
    let gate = metadata(node)?;
    let bank = |format: &str, shape: Option<&str>| {
        let mut bank_node = node.clone();
        let format = node
            .attr(format)
            .ok_or_else(|| invalid(format_args!("missing {format}")))?;
        bank_node.attributes.insert("format".into(), format.clone());
        if let Some(shape) = shape {
            let shape = node
                .attr(shape)
                .ok_or_else(|| invalid(format_args!("missing {shape}")))?;
            bank_node.attributes.insert("shape".into(), shape.clone());
        }
        metadata(&bank_node)
    };
    let up = (node.op_type != PACKED_OP)
        .then(|| bank("up_format", None))
        .transpose()?;
    let down = (node.op_type == PACKED_EXPERT_MLP_OP)
        .then(|| bank("down_format", Some("down_shape")))
        .transpose()?;
    if let Some(down) = &down
        && (down.shape()[0] != gate.shape()[0] || down.shape()[2] != gate.shape()[1])
    {
        return Err(invalid(
            "down expert count and input width must match gate/output geometry",
        ));
    }
    let weight_bytes = expert_stride(expert_bytes(&gate))
        + up.as_ref()
            .map_or(0, |bank| expert_stride(expert_bytes(bank)))
        + down
            .as_ref()
            .map_or(0, |bank| expert_stride(expert_bytes(bank)));
    if weight_bytes > MAX_BATCH_BYTES {
        return Err(invalid(
            "combined expert weights exceed the 64 MiB staging limit",
        ));
    }
    let mixture = node
        .attr("mixture_selections")
        .map(|attribute| {
            attribute
                .as_int()
                .and_then(|count| usize::try_from(count).ok())
                .filter(|&count| {
                    down.is_some()
                        && count > 0
                        && count <= MAX_BATCH_ROUTES
                        && count <= MAX_BATCH_BYTES / weight_bytes.max(gate.shape()[2] * 4)
                })
                .ok_or_else(|| {
                    invalid("expert mixture selections must fit one GPU batch per token")
                })
        })
        .transpose()?;
    Ok(ProjectionMetadata {
        gate,
        up,
        down,
        mixture,
    })
}

pub(super) fn accepts(node: &Node) -> bool {
    matches(node) && projection_metadata(node).is_ok()
}

pub(super) fn accepts_dtypes(node: &Node, dtypes: &[DataType]) -> bool {
    let Ok(metadata) = projection_metadata(node) else {
        return false;
    };
    let input_count = metadata.input_count();
    let bank_count = input_count - usize::from(metadata.mixture.is_some());
    matches(node)
        && node.inputs().len() == input_count
        && node.inputs().iter().all(Option::is_some)
        && matches!(node.outputs(), [Some(_)])
        && dtypes.len() == input_count
        && matches!(
            dtypes.get(..bank_count),
            Some([
                DataType::Float32,
                DataType::Uint8,
                DataType::Int32 | DataType::Int64,
                remaining @ ..
            ]) if remaining.iter().all(|dtype| *dtype == DataType::Uint8)
        )
        && (metadata.mixture.is_none() || dtypes.get(bank_count) == Some(&DataType::Float32))
}

pub(crate) fn accepts_graph(node: &Node) -> bool {
    matches(node)
        && graph_route_contract(node).is_ok()
        && projection_metadata(node).is_ok_and(|projection| {
            std::iter::once(&projection.gate)
                .chain(projection.up.as_ref())
                .chain(projection.down.as_ref())
                .all(|bank| graph_bank_shape(bank.packed_bytes()).is_ok())
        })
}

fn graph_route_contract(node: &Node) -> Result<()> {
    if nxrt_ir::quantized_grouped::skips_negative_one(node) {
        return Err(invalid(
            "whole-graph expert routes must be nonnegative; use standalone expert staging for the -1 skip contract",
        ));
    }
    Ok(())
}

pub(crate) fn admits_graph(graph: &Graph, node: &Node) -> bool {
    if !accepts_graph(node) {
        return false;
    }
    let [Some(activation), _, Some(indices), ..] = node.inputs() else {
        return false;
    };
    let shape = |id| graph.value(id).tensor_shape().map(Vec::as_slice);
    // The emitter's layout requires activation rows to match route rows.
    matches!(
        (shape(*activation), shape(*indices)),
        (Some([_, _]), Some([_, _]))
    ) && graph_route_words(minimum_compiled_routes(graph, *indices)).is_ok()
}

fn minimum_compiled_routes(graph: &Graph, mut routes: ValueId) -> usize {
    let shape = |id| graph.value(id).tensor_shape().map(Vec::as_slice);
    let minimum = |&dim| match dim {
        Dim::Static(count) => count,
        Dim::Symbolic(symbol) => {
            let has_dim = |id| shape(id).is_some_and(|shape| shape.contains(&dim));
            if !graph.inputs().iter().copied().any(has_dim) {
                return 0;
            }
            if let Some(min) = graph.symbol_constraints.get(&symbol).and_then(|c| c.min)
                && min > 0
            {
                return min;
            }
            // An input symbol shared by every output can be zero only on
            // runs where SymbolicGraph skips compilation altogether.
            usize::from(
                !graph.outputs().is_empty()
                    && graph.outputs().iter().copied().all(|id| {
                        has_dim(id) || shape(id).is_some_and(|s| s.contains(&Dim::Static(0)))
                    }),
            )
        }
    };
    loop {
        if let Some(dims) = shape(routes) {
            if dims.contains(&Dim::Static(0)) {
                return 0;
            }
            let count = dims.iter().map(minimum).fold(1, usize::saturating_mul);
            if count > 0 {
                return count;
            }
        }
        // A Reshape preserves the number of routes even when the new row
        // axis has a fresh symbol that is not bound by a graph input.
        let Some(reshape) = graph.value(routes).producer().map(|id| graph.node(id)) else {
            return 0;
        };
        let [Some(data), Some(_)] = reshape.inputs() else {
            return 0;
        };
        if !reshape.is_default_domain()
            || reshape.op_type != "Reshape"
            || !reshape.overload.is_empty()
            || reshape.has_runtime_artifact()
            || reshape.outputs() != [Some(routes)]
        {
            return 0;
        }
        routes = *data;
    }
}

fn graph_extent(count: usize) -> Result<i32> {
    i32::try_from(count)
        .ok()
        .filter(|&n| n > 0 && n <= MAX_GRAPH_EXTENT)
        .ok_or_else(|| {
            invalid(format!(
                "packed projection extent {count} must be in 1..={MAX_GRAPH_EXTENT}; use standalone expert staging for empty geometry"
            ))
        })
}

fn graph_route_words(routes: usize) -> Result<i32> {
    graph_extent(routes.saturating_mul(2))
}

fn graph_bank_shape(bytes: usize) -> Result<[i32; 4]> {
    if bytes == 0 || bytes > MAX_GRAPH_EXTENT as usize || !bytes.is_multiple_of(4) {
        return Err(invalid(format!(
            "whole-graph packed bank has {bytes} bytes; use a positive multiple of four not exceeding {MAX_GRAPH_EXTENT} bytes, or use standalone expert staging"
        )));
    }
    Ok([1, 1, 1, (bytes / 4) as i32])
}

pub(crate) const MIXTURE_SHADER: &str = r#"
MAIN_FUNCTION($0) {
  int token = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (token >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  int count = args.coefficients.Channels();
  for (int selection = 0; selection < count; ++selection) {
    float coefficient = args.coefficients.Read(token, 0, selection / 4)[selection % 4];
    result += args.experts.Read(token * count + selection, 0, slice) * coefficient;
  }
  args.output.Write(result, token, 0, slice);
}
"#;

/// Append a compressed-bank projection with device-produced routing to an existing graph.
#[allow(clippy::too_many_arguments)]
pub(crate) struct FusedSharedDown<'a> {
    pub x: &'a crate::drift::builder::Value,
    pub weights: &'a crate::drift::builder::Value,
    pub gate_scalar: &'a crate::drift::builder::Value,
    pub k: usize,
}

/// Fused single-token Softmax + TopK + normalization router evaluated in a
/// subgroup prelude inside `fast_q4k_swiglu`, eliminating the standalone router
/// dispatch.
pub(crate) struct FusedRouter<'a> {
    pub scores: &'a crate::drift::builder::Value,
    pub channels: usize,
    pub k: usize,
    pub floor: f32,
}

pub(crate) fn can_fuse_router(
    node: &Node,
    tokens: usize,
    channels: usize,
    k: usize,
    subgroup: bool,
) -> bool {
    if !subgroup
        || tokens != 1
        || !(128..=1024).contains(&channels)
        || !channels.is_multiple_of(128)
        || !(4..=16).contains(&k)
        || !k.is_multiple_of(4)
    {
        return false;
    }
    let Ok(ProjectionMetadata {
        gate,
        up: Some(up),
        down: Some(_),
        mixture: Some(selections),
    }) = projection_metadata(node)
    else {
        return false;
    };
    let &[groups, _n, depth] = gate.shape() else {
        return false;
    };
    let bytes = expert_bytes(&gate);
    selections == k
        && channels <= groups
        && gate.format() == Format::Q4K
        && up.format() == Format::Q4K
        && bytes.is_multiple_of(4)
        && expert_bytes(&up) == bytes
        && depth.is_multiple_of(Format::Q4K.block().0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph(
    graph: &mut crate::drift::builder::Builder,
    node: &Node,
    inputs: &[crate::drift::builder::Value],
    facts: &[TensorMetadata<'_>],
    output_shape: &[usize],
    output: crate::drift::builder::Tensor,
    subgroup: bool,
    topk_index_limit: Option<usize>,
    shared_down: Option<FusedSharedDown<'_>>,
    fused_router: Option<FusedRouter<'_>>,
) -> Result<(
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    graph_route_contract(node)?;
    let [activation, bank, indices, extra @ ..] = inputs else {
        return Err(invalid(
            "packed projection requires activation, bank and routes",
        ));
    };
    let ProjectionMetadata {
        gate: metadata,
        up,
        down,
        mixture,
    } = projection_metadata(node)?;
    let [activation_shape, bank_shape, index_shape, extra_facts @ ..] = facts else {
        return Err(invalid("packed projection is missing tensor metadata"));
    };
    let layout = packed_group_metadata_layout(
        &metadata,
        &[*activation_shape, *bank_shape, *index_shape],
        &[if down.is_some() {
            OutputMetadata::Unresolved {
                dtype: DataType::Float32,
            }
        } else {
            OutputMetadata::tensor(DataType::Float32, output_shape)
        }],
    )?;
    let index_words = match facts[2].dtype {
        DataType::Int32 => 1,
        DataType::Int64 => 2,
        _ => return Err(invalid("packed routes must be INT32 or INT64")),
    };
    let extent = graph_extent;
    let (up, extra, extra_facts) = match (up, extra, extra_facts) {
        (None, [], []) => (None, &[][..], &[][..]),
        (Some(up), [value, rest @ ..], [facts, rest_facts @ ..]) => {
            up.validate_input(facts.dtype, facts.shape)
                .map_err(invalid)?;
            let value = graph.reshape(value, graph_bank_shape(up.packed_bytes())?)?;
            (Some((up, value)), rest, rest_facts)
        }
        _ => return Err(invalid("packed SwiGLU requires a separate up bank")),
    };
    let (down, extra, extra_facts) = match (down, extra, extra_facts) {
        (None, [], []) => (None, &[][..], &[][..]),
        (Some(down), [value, rest @ ..], [facts, rest_facts @ ..]) => {
            down.validate_input(facts.dtype, facts.shape)
                .map_err(invalid)?;
            let value = graph.reshape(value, graph_bank_shape(down.packed_bytes())?)?;
            (Some((down, value)), rest, rest_facts)
        }
        _ => return Err(invalid("packed expert MLP requires a separate down bank")),
    };
    let tokens = facts[0].shape[0];
    let mut coefficients = match (mixture, extra, extra_facts) {
        (None, [], []) => None,
        (Some(count), [value], [facts])
            if count == layout.selections
                && facts.dtype == DataType::Float32
                && facts.shape == [tokens, count] =>
        {
            if fused_router.is_some() {
                None
            } else {
                Some(graph.reshape(value, [1, 1, extent(tokens)?, extent(count)?])?)
            }
        }
        _ => {
            return Err(invalid(
                "packed expert mixture requires routing-shaped coefficients",
            ));
        }
    };
    if let Some((down, _)) = &down {
        let output_width = down.shape()[1];
        let has_mixture = coefficients.is_some() || (fused_router.is_some() && mixture.is_some());
        let shape_matches = if has_mixture {
            output_shape == [tokens, output_width]
        } else {
            output_shape == [layout.routes, 1, output_width]
        };
        if !shape_matches {
            return Err(invalid(
                "packed expert down/mixture output geometry disagrees with its routes",
            ));
        }
    }
    let words = graph_route_words(layout.routes)?;
    let rows = words / 2;
    let columns = extent(layout.n)?;
    let activation = graph.reshape(
        activation,
        [1, 1, extent(facts[0].shape[0])?, extent(layout.k)?],
    )?;
    let bank = graph.reshape(bank, graph_bank_shape(metadata.packed_bytes())?)?;
    let (mut routes, failed) = if fused_router.is_some() {
        (None, None)
    } else {
        let indices = graph.reshape(indices, [1, 1, 1, rows * index_words])?;
        let local_topk =
            index_words == 2 && topk_index_limit.is_some_and(|limit| limit <= layout.groups);
        if local_topk {
            // Local TopK already bounds every expert index and emits the same
            // paired words; its high word is zero. The projection derives token
            // rows from the selection count instead of materializing them.
            (Some(indices), None)
        } else {
            let route_tensor = Tensor::new([1, 1, 1, words], Scalar::I32)?;
            // Decode routes fit in a few vectors. Emit the complete table and one
            // status from a single invocation, avoiding a second reduction dispatch.
            let compact = tokens == 1 && layout.routes <= 32;
            let status_shape = if compact {
                [1; 4]
            } else {
                route_tensor.shape()
            };
            let status_tensor = Tensor::new(status_shape, Scalar::F32)?;
            let [x, y, z] = if compact {
                [1; 3]
            } else {
                builder::word_grid(words as usize)
            };
            let slices = if compact {
                "bool any_failed = false;
      for (int slice = 0; slice < args.routes.Slices(); ++slice) {"
                    .to_owned()
            } else {
                format!(
                    "int slice = (ucl::GetGlobalId<2>() * {y} + gy) * {x} + gx;
      if (slice >= args.routes.Slices()) return;"
                )
            };
            let status_update = if compact {
                "any_failed = any_failed || bad;"
            } else {
                "failed[slot] = bad ? 1.0f : 0.0f;"
            };
            let status_write = if compact {
                "}
      args.failed.Write(ucl::Init<float4>(any_failed ? 1.0f : 0.0f), 0, 0, 0);"
            } else {
                "args.failed.Write(failed, 0, 0, slice);"
            };
            let groups = layout.groups;
            let selections = layout.selections;
            let route_shader = format!(
                r#"
    MAIN_FUNCTION($0) {{
      int gx = ucl::GetGlobalId<0>();
      int gy = ucl::GetGlobalId<1>();
      if (gx >= {x} || gy >= {y}) return;
      {slices}
      int4 routes = ucl::Init<int4>(0);
      float4 failed = ucl::Init<float4>(0.0f);
      for (int slot = 0; slot < 4; slot += 2) {{
        int row = slice * 2 + slot / 2;
        if (row >= {rows}) break;
        int word = row * {index_words};
        int4 packed_word = args.indices.Read(0, 0, word / 4);
        int expert = packed_word[word % 4];
        bool bad = expert < 0 || expert >= {groups};
        if ({index_words} == 2) bad = bad || packed_word[(word + 1) % 4] != 0;
        routes[slot] = bad ? 0 : expert;
        routes[slot + 1] = row / {selections};
        {status_update}
      }}
      args.routes.Write(routes, 0, 0, slice);
      {status_write}
    }}
    "#
            );
            // SAFETY: slices and input reads are bounded by the declared table sizes.
            // Parallel invocations write disjoint slices; the compact path has one
            // invocation. Every emitted expert ID is clamped to a valid bank.
            let routes = unsafe {
                graph.shader(
                    &route_shader,
                    &[(c"indices", &indices)],
                    &[(c"routes", route_tensor), (c"failed", status_tensor)],
                    Some([x as u32, y as u32, z as u32]),
                    compact.then_some([1; 3]),
                )
            }?;
            let failed = if compact {
                routes[1].clone()
            } else {
                graph.reduce(Reduction::Max, &routes[1], 1 << 3)?
            };
            (Some(routes[0].clone()), Some(failed))
        }
    };
    let local_topk = fused_router.is_none()
        && index_words == 2
        && topk_index_limit.is_some_and(|limit| limit <= layout.groups);
    let route_row = if fused_router.is_some() || (local_topk && tokens > 1) {
        shader::RouteRow::Selected(layout.selections)
    } else {
        shader::RouteRow::Encoded
    };
    let bytes = expert_bytes(&metadata);
    let fast_q4k = subgroup
        && metadata.format() == Format::Q4K
        && bytes.is_multiple_of(4)
        && up
            .as_ref()
            .is_some_and(|(up, _)| up.format() == Format::Q4K && expert_bytes(up) == bytes)
        && layout.k.is_multiple_of(Format::Q4K.block().0);
    // Multi-token prefill: bin routes by expert and run 32x32x32
    // simdgroup_float8x8 Q4_K GEMMs for gate+up SwiGLU and down projection so
    // each active expert's Q4_K weights are read once per 32 routed tokens
    // instead of once per token.
    if fast_q4k
        && tokens >= 16
        && fused_router.is_none()
        && shared_down.is_none()
        && layout.groups <= 512
        && layout.n >= 32
        && layout.selections <= 8
        && let (Some((down_meta, down_weights)), Some(coefficients), Some((_, up_weights))) =
            (&down, &coefficients, &up)
        && down_meta.format() == Format::Q4K
        && expert_bytes(down_meta).is_multiple_of(4)
        && layout.n.is_multiple_of(Format::Q4K.block().0)
        && down_meta.shape()[1] >= 32
        && graph.supports_x_workgroup(256)?
    {
        let width = extent(down_meta.shape()[1])?;
        let down_bytes = expert_bytes(down_meta);
        let routes_val = routes.as_ref().expect("routes prepared");
        let tensor_ops = graph.supports_tensor_ops()?;
        let tile_m = 32usize;
        let max_tiles = layout.groups + (rows as usize) / tile_m;
        let bin_source =
            shader::q4k_bin_routes(rows as usize, layout.groups, max_tiles, tile_m, route_row);
        let binned = unsafe {
            graph.shader(
                &bin_source,
                &[(c"routes", routes_val)],
                &[
                    (c"sorted", Tensor::new([1, 1, rows, 4], Scalar::I32)?),
                    (
                        c"tiles",
                        Tensor::new([1, 1, extent(max_tiles)?, 4], Scalar::I32)?,
                    ),
                ],
                Some([256, 1, 1]),
                Some([256, 1, 1]),
            )
        }?;
        let sorted = &binned[0];
        let tiles = &binned[1];

        let (swiglu_source, swiglu_col_tiles) = if tensor_ops {
            (
                shader::q4k_swiglu_grouped_m4_32x64(bytes, layout.n, layout.k),
                (layout.n as u32).div_ceil(64),
            )
        } else {
            (
                shader::q4k_swiglu_grouped_32x32(bytes, layout.n, layout.k),
                (layout.n as u32).div_ceil(32),
            )
        };
        let hidden = unsafe {
            graph.shader(
                &swiglu_source,
                &[
                    (c"x", &activation),
                    (c"weights", &bank),
                    (c"up_weights", up_weights),
                    (c"sorted", sorted),
                    (c"tiles", tiles),
                ],
                &[(c"output", Tensor::new([1, 1, rows, columns], Scalar::F32)?)],
                Some([128, max_tiles as u32, swiglu_col_tiles]),
                Some([128, 1, 1]),
            )
        }?;

        let down_source = if tensor_ops {
            shader::q4k_down_grouped_m4_32x64(down_bytes, width as usize, layout.n)
        } else {
            shader::q4k_down_grouped_32x64(down_bytes, width as usize, layout.n)
        };
        let down_rows = unsafe {
            graph.shader(
                &down_source,
                &[
                    (c"x", &hidden[0]),
                    (c"weights", down_weights),
                    (c"sorted", sorted),
                    (c"tiles", tiles),
                ],
                &[(c"output", Tensor::new([1, 1, rows, width], Scalar::F32)?)],
                Some([128, max_tiles as u32, (width as u32).div_ceil(64)]),
                Some([128, 1, 1]),
            )
        }?;

        let reduce_source = shader::weighted_mixture_reduce(layout.selections);
        let mixed = unsafe {
            graph.shader(
                &reduce_source,
                &[(c"x", &down_rows[0]), (c"coefficients", coefficients)],
                &[(
                    c"output",
                    Tensor::new([1, 1, extent(tokens)?, width], Scalar::F32)?,
                )],
                Some([tokens as u32, 1, (width as u32).div_ceil(4)]),
                None,
            )
        }?;
        return Ok((graph.reshape(&mixed[0], output.shape())?, failed));
    }
    if let Some(fr) = &fused_router
        && (!fast_q4k
            || tokens != 1
            || fr.k != layout.selections
            || fr.channels > layout.groups
            || !(128..=1024).contains(&fr.channels)
            || !fr.channels.is_multiple_of(128)
            || !(4..=16).contains(&fr.k)
            || !fr.k.is_multiple_of(4)
            || fr.scores.shape() != [1, 1, 1, fr.channels as i32]
            || down.is_none()
            || mixture != Some(fr.k))
    {
        return Err(invalid(
            "fused router requires single-token subgroup fast Q4_K SwiGLU + down mixture with matching score geometry",
        ));
    }
    let slices = (columns as u32).div_ceil(4);
    let sg_per_wg = if fast_q4k && slices >= 4 && graph.supports_x_workgroup(128)? {
        4usize
    } else {
        1usize
    };
    let source = if fast_q4k {
        shader::fast_q4k_swiglu(
            bytes,
            layout.n,
            layout.k,
            route_row,
            sg_per_wg,
            fused_router
                .as_ref()
                .map(|fr| (fr.channels, fr.k, fr.floor)),
        )
    } else if let Some((up, _)) = &up {
        shader::separate_swiglu(
            (metadata.format(), bytes),
            (up.format(), expert_bytes(up)),
            layout.n,
            layout.k,
            route_row,
            subgroup,
        )
    } else {
        shader::projection(
            metadata.format(),
            None,
            layout.n,
            layout.k,
            bytes,
            bytes,
            None,
            route_row,
            subgroup,
            false,
        )
    };
    let mut ports = vec![(c"x", &activation), (c"weights", &bank)];
    if let Some(fr) = &fused_router {
        ports.push((c"router_scores", fr.scores));
    } else {
        ports.push((c"routes", routes.as_ref().expect("routes prepared")));
    }
    ports.extend(up.as_ref().map(|(_, value)| (c"up_weights", value)));
    let projected = Tensor::new([1, 1, rows, columns], Scalar::F32)?;
    let mut shader_outputs = vec![(c"output", projected)];
    if let Some(fr) = &fused_router {
        shader_outputs.push((
            c"router_weights",
            Tensor::new([1, 1, 1, fr.k as i32], Scalar::F32)?,
        ));
        shader_outputs.push((
            c"router_indices",
            Tensor::new([1, 1, 1, fr.k as i32 * 2], Scalar::I32)?,
        ));
    }
    let (grid, group) = if fast_q4k {
        let groups_z = slices.div_ceil(sg_per_wg as u32);
        (
            [32 * sg_per_wg as u32, rows as u32, groups_z],
            Some([32 * sg_per_wg as u32, 1, 1]),
        )
    } else if subgroup {
        ([32, rows as u32, slices], Some([32, 1, 1]))
    } else {
        ([rows as u32, 1, slices], None)
    };
    // SAFETY: the validated packed layout and the checked route pairs bound
    // every activation and expert word read. The grid covers the output slices.
    let mut values = unsafe { graph.shader(&source, &ports, &shader_outputs, Some(grid), group)? };
    if fused_router.is_some() {
        let router_indices = values.pop().expect("fused router indices");
        let router_weights = values.pop().expect("fused router weights");
        routes = Some(router_indices);
        coefficients = Some(router_weights);
    }
    let routes = routes.expect("routes available");
    let mut value = values.into_iter().next().expect("one expert output");
    if let Some((down, weights)) = down {
        let width = extent(down.shape()[1])?;
        let bytes = expert_bytes(&down);
        // Distribute the selected experts over subgroups and write the
        // weighted mixture directly, one workgroup per token and slice.
        if subgroup
            && layout.selections <= 8
            && let Some(coefficients) = &coefficients
        {
            let fast_down = down.format() == Format::Q4K
                && bytes.is_multiple_of(4)
                && layout.n.is_multiple_of(Format::Q4K.block().0);
            let groups = if fast_down {
                layout.selections.div_ceil(4).max(1)
            } else {
                layout.selections.min(4)
            };
            let workgroup = groups as u32 * 32;
            let shared_blocks = shared_down.as_ref().map(|s| s.k / 32);
            let total_threads = if shared_blocks.is_some() {
                workgroup + 32
            } else {
                workgroup
            };
            let parallel = (groups > 1 || shared_blocks.is_some())
                && graph.supports_x_workgroup(total_threads)?;
            if shared_down.is_some() && !(fast_down && parallel) {
                return Err(invalid(
                    "fused shared_down requires fast Q4_K down mixture with subgroup workgroup support",
                ));
            }
            let (source, threads) =
                if fast_down && (groups == 1 && shared_blocks.is_none() || parallel) {
                    (
                        shader::fast_q4k_down_mixture(
                            width as usize,
                            layout.n,
                            bytes,
                            layout.selections,
                            shared_blocks,
                        ),
                        total_threads,
                    )
                } else if parallel {
                    (
                        shader::parallel_down_mixture(
                            down.format(),
                            width as usize,
                            layout.n,
                            bytes,
                            layout.selections,
                            groups,
                        ),
                        workgroup,
                    )
                } else {
                    (
                        shader::down_mixture(down.format(), width as usize, layout.n, bytes),
                        32,
                    )
                };
            let shared_x_wire = shared_down
                .as_ref()
                .map(|s| graph.reshape(s.x, [1, 1, extent(tokens)?, extent(s.k)?]))
                .transpose()?;
            let shared_gate_wire = shared_down
                .as_ref()
                .map(|s| graph.reshape(s.gate_scalar, [1, 1, extent(tokens)?, 1]))
                .transpose()?;
            let mut down_ports = vec![
                (c"x", &value),
                (c"weights", &weights),
                (c"routes", &routes),
                (c"coefficients", coefficients),
            ];
            if let (Some(sh), Some(sx), Some(sg)) =
                (&shared_down, &shared_x_wire, &shared_gate_wire)
            {
                down_ports.push((c"shared_x", sx));
                down_ports.push((c"shared_weights", sh.weights));
                down_ports.push((c"shared_gate", sg));
            }
            // SAFETY: the checked route table bounds every expert and activation
            // row. Each subgroup initializes its assigned shared entries before
            // the workgroup barrier. Only one lane publishes each output vector.
            let fused = unsafe {
                graph.shader(
                    &source,
                    &down_ports,
                    &[(
                        c"output",
                        Tensor::new([1, 1, extent(tokens)?, width], Scalar::F32)?,
                    )],
                    Some([threads, tokens as u32, (width as u32).div_ceil(4)]),
                    Some([threads, 1, 1]),
                )
            }?;
            return Ok((graph.reshape(&fused[0], output.shape())?, failed));
        }
        if shared_down.is_some() {
            return Err(invalid(
                "fused shared_down requires subgroup Q4_K mixture path",
            ));
        }
        let source = shader::projection(
            down.format(),
            None,
            width as usize,
            layout.n,
            bytes,
            bytes,
            Some(0),
            shader::RouteRow::Output,
            subgroup,
            false,
        );
        let slices = (width as u32).div_ceil(4);
        let grid = if subgroup {
            [32, rows as u32, slices]
        } else {
            [rows as u32, 1, slices]
        };
        // SAFETY: the same checked route table bounds the down bank, and its
        // activation is the matching row of the emitted gate/up projection.
        value = unsafe {
            graph.shader(
                &source,
                &[(c"x", &value), (c"weights", &weights), (c"routes", &routes)],
                &[(c"output", Tensor::new([1, 1, rows, width], Scalar::F32)?)],
                Some(grid),
                group,
            )?
        }
        .into_iter()
        .next()
        .expect("one expert output");
        if let Some(coefficients) = coefficients {
            // SAFETY: the output row and coefficient selection bounds were
            // validated against the complete down-projection geometry.
            value = unsafe {
                graph.shader(
                    MIXTURE_SHADER,
                    &[(c"experts", &value), (c"coefficients", &coefficients)],
                    &[(
                        c"output",
                        Tensor::new([1, 1, extent(tokens)?, width], Scalar::F32)?,
                    )],
                    Some([tokens as u32, 1, slices]),
                    None,
                )?
            }
            .into_iter()
            .next()
            .expect("one expert mixture output");
        }
    }
    let value = graph.reshape(&value, output.shape())?;
    Ok((value, failed))
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let metadata = projection_metadata(node)?;
    let input_count = metadata.input_count();
    let bank_count = input_count - usize::from(metadata.mixture.is_some());
    if node.inputs().len() != input_count
        || node.inputs().iter().any(Option::is_none)
        || !matches!(node.outputs(), [Some(_)])
        || shapes.len() != input_count
        || !matches!(shapes.get(..bank_count), Some([x, weights, indices, remaining @ ..])
            if matches!(x.len(), 2 | 3)
            && weights.len() == 1 && indices.len() == 2
            && remaining.iter().all(|shape| shape.len() == 1))
        || dtypes.len() != input_count
        || !matches!(dtypes.get(..bank_count), Some([DataType::Float32, DataType::Uint8, DataType::Int32 | DataType::Int64, remaining @ ..])
            if remaining.iter().all(|dtype| *dtype == DataType::Uint8))
    {
        return Err(invalid(
            "bind FLOAT [M,K] or [M,A,K], packed UINT8 weights, and integer [M,S] routes",
        ));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let ProjectionMetadata {
        gate,
        up,
        down,
        mixture,
    } = projection_metadata(node)?;
    let &[_, n, k] = gate.shape() else {
        unreachable!("metadata validates rank");
    };
    let gate_bytes = expert_bytes(&gate);
    let up_bytes = up.as_ref().map_or(0, expert_bytes);
    let down_bytes = down.as_ref().map_or(0, expert_bytes);
    let gate_stride = expert_stride(gate_bytes);
    let down_offset = gate_stride + expert_stride(up_bytes);
    let expert_bytes = down_offset + expert_stride(down_bytes);
    // Use 256-value units so mixed codecs share the same reduction boundaries.
    let blocks = k.div_ceil(256);
    let subgroup = backend.builder_api.supports_subgroup();
    let segments = if !subgroup && up.is_some() && blocks >= 8 {
        blocks.div_ceil(2).min(16)
    } else {
        1
    };
    let skip_minus_one = nxrt_ir::quantized_grouped::skips_negative_one(node);
    let shader = shader::projection(
        gate.format(),
        up.as_ref().map(|metadata| (metadata.format(), segments)),
        n,
        k,
        gate_stride,
        expert_bytes,
        None,
        shader::RouteRow::Encoded,
        subgroup,
        skip_minus_one,
    );
    let down_shader = down.as_ref().map(|down| {
        shader::projection(
            down.format(),
            None,
            down.shape()[1],
            n,
            0,
            expert_bytes,
            Some(down_offset),
            shader::RouteRow::Output,
            subgroup,
            skip_minus_one,
        )
    });
    Ok(Box::new(PackedGrouped {
        backend,
        immutable_weights: false,
        skip_minus_one,
        subgroup,
        shader,
        reduction: (segments > 1).then(|| ((2 * segments) as i32, shader::reduce_swiglu())),
        down_shader,
        metadata: gate,
        mixture,
        up,
        down,
        gate_bytes,
        up_bytes,
        expert_bytes,
        compiled: Mutex::new(None),
    }))
}

struct PackedGrouped {
    backend: Arc<Backend>,
    subgroup: bool,
    immutable_weights: bool,
    skip_minus_one: bool,
    mixture: Option<usize>,
    metadata: Metadata,
    up: Option<Metadata>,
    down: Option<Metadata>,
    gate_bytes: usize,
    up_bytes: usize,
    expert_bytes: usize,
    shader: String,
    reduction: Option<(i32, String)>,
    down_shader: Option<String>,
    compiled: Mutex<Option<ExpertGraph>>,
}

struct ExpertGraph {
    key: [usize; 3],
    graph: DeviceGraph,
    resident: ResidentExperts,
}

#[derive(Default)]
struct ResidentExperts {
    address: usize,
    slots: Vec<i32>,
}

impl ResidentExperts {
    fn retain_slots(&self, selected: &mut [i32], routes: &mut [i32]) {
        for (slot, &expert) in self.slots.iter().enumerate() {
            let Some(current) = selected.iter().position(|&id| id == expert) else {
                continue;
            };
            if current == slot {
                continue;
            }
            selected.swap(slot, current);
            for route in routes.chunks_exact_mut(2) {
                if route[0] == slot as i32 {
                    route[0] = current as i32;
                } else if route[0] == current as i32 {
                    route[0] = slot as i32;
                }
            }
        }
    }
}

struct FillExperts<'a, 'b> {
    selected: &'a SelectedExperts<'a>,
    resident: Option<&'b mut ResidentExperts>,
}

struct SelectedExperts<'a> {
    gate: &'a [u8],
    up: Option<&'a [u8]>,
    down: Option<&'a [u8]>,
    up_bytes: usize,
    down_bytes: usize,
    experts: &'a [i32],
    expert_bytes: usize,
    gate_bytes: usize,
}

impl SelectedExperts<'_> {
    fn copy_to(&self, destination: &mut [MaybeUninit<u8>], previous: &[i32]) -> bool {
        if destination.len() != self.experts.len() * self.expert_bytes {
            return false;
        }
        for (slot, (chunk, &expert)) in destination
            .chunks_exact_mut(self.expert_bytes)
            .zip(self.experts)
            .enumerate()
        {
            if previous.get(slot) == Some(&expert) {
                continue;
            }
            let (gate, remaining) = chunk.split_at_mut(expert_stride(self.gate_bytes));
            let (up, down) = remaining.split_at_mut(expert_stride(self.up_bytes));
            if !copy_expert(self.gate, expert as usize, self.gate_bytes, gate)
                || self
                    .up
                    .is_some_and(|bank| !copy_expert(bank, expert as usize, self.up_bytes, up))
                || self
                    .down
                    .is_some_and(|bank| !copy_expert(bank, expert as usize, self.down_bytes, down))
            {
                return false;
            }
        }
        true
    }
}

fn copy_expert(
    bank: &[u8],
    expert: usize,
    bytes: usize,
    destination: &mut [MaybeUninit<u8>],
) -> bool {
    let start = expert * bytes;
    let Some(source) = bank.get(start..start + bytes) else {
        return false;
    };
    // SAFETY: these disjoint slices cover one complete expert.
    unsafe {
        std::ptr::copy_nonoverlapping(source.as_ptr(), destination.as_mut_ptr().cast(), bytes)
    };
    destination[bytes..].fill(MaybeUninit::new(0));
    true
}

fn borrow_bank<'a>(tensor: &TensorView<'a>) -> Result<&'a [u8]> {
    if !tensor.is_contiguous() || !tensor.device.is_host_accessible() {
        return Err(invalid("packed weights must be dense and Host-accessible"));
    }
    tensor.validate()?;
    let bytes = tensor.byte_size();
    if bytes > isize::MAX as usize {
        return Err(invalid(
            "packed weight source exceeds the maximum Host span",
        ));
    }
    // SAFETY: packed_group_layout validates the dense input descriptor before
    // this call. Only the selected experts enter the GPU's signed index space.
    Ok(unsafe { std::slice::from_raw_parts(tensor.data_ptr::<u8>(), bytes) })
}

unsafe extern "C" fn fill_selected_experts(
    context: *mut c_void,
    destination: *mut c_void,
    bytes: usize,
) -> i32 {
    // SAFETY: Run invokes the callback synchronously with an exclusive span
    // from the live graph and the caller's SelectedExperts context.
    let fill = unsafe { &mut *context.cast::<FillExperts<'_, '_>>() };
    let address = destination as usize;
    let destination = unsafe { std::slice::from_raw_parts_mut(destination.cast(), bytes) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(resident) = &mut fill.resident else {
            return fill.selected.copy_to(destination, &[]);
        };
        if resident.address != address {
            resident.slots.clear();
        }
        if !fill.selected.copy_to(destination, &resident.slots) {
            return false;
        }
        resident.address = address;
        resident.slots.clear();
        resident.slots.extend_from_slice(fill.selected.experts);
        true
    })) {
        Ok(true) => 0,
        _ => 1,
    }
}

struct ActivationWindow<'a> {
    bytes: Cow<'a, [u8]>,
    rows: usize,
    origin: usize,
    selections: usize,
    slots: usize,
}

impl<'a> ActivationWindow<'a> {
    fn new(
        activation: &'a [u8],
        row_bytes: usize,
        selections: usize,
        slots: usize,
        first: usize,
        count: usize,
    ) -> Self {
        let row = |route| Self::input_row(route, selections, slots);
        let (mut origin, mut last) = (row(first), row(first + count - 1));
        if slots > 1 {
            // Modulo reuse can wrap inside the first or last token.
            for route in first..first + count {
                origin = origin.min(row(route));
                last = last.max(row(route));
            }
        }
        let rows = last - origin + 1;
        if rows <= count {
            return Self {
                bytes: Cow::Borrowed(&activation[origin * row_bytes..(last + 1) * row_bytes]),
                rows,
                origin,
                selections,
                slots,
            };
        }
        // Sparse windows can occur when a batch splits a token at the wrap.
        // Keep the staged activation within the existing per-route byte bound.
        let mut dense = Vec::with_capacity(count * row_bytes);
        for route in first..first + count {
            let row = row(route);
            dense.extend_from_slice(&activation[row * row_bytes..(row + 1) * row_bytes]);
        }
        Self {
            bytes: Cow::Owned(dense),
            rows: count,
            origin,
            selections,
            slots,
        }
    }

    fn input_row(route: usize, selections: usize, slots: usize) -> usize {
        route / selections * slots + (route % selections) % slots
    }

    fn local_row(&self, route: usize, offset: usize) -> usize {
        match self.bytes {
            Cow::Borrowed(_) => Self::input_row(route, self.selections, self.slots) - self.origin,
            Cow::Owned(_) => offset,
        }
    }
}

impl Kernel for PackedGrouped {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.immutable_weights = constants.get(1) == Some(&true)
            && (self.up.is_none() || constants.get(3) == Some(&true))
            && (self.down.is_none() || constants.get(4) == Some(&true));
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [x, gate, indices, rest @ ..] = inputs else {
            return Err(invalid("expected activation, gate weights and routing"));
        };
        let Some(output) = outputs.first() else {
            return Err(invalid("expected a packed expert output"));
        };
        fn facts<'a>(v: &TensorView<'a>) -> TensorMetadata<'a> {
            TensorMetadata::new(v.dtype, v.shape, !v.is_absent())
        }
        let projection_output = if self.down.is_some() {
            OutputMetadata::Unresolved {
                dtype: DataType::Float32,
            }
        } else {
            OutputMetadata::tensor(output.dtype, output.shape)
        };
        let layout = packed_group_slot_metadata_layout(
            &self.metadata,
            &[facts(x), facts(gate), facts(indices)],
            std::slice::from_ref(&projection_output),
        )?;
        let (mix, rest) = if let Some(selections) = self.mixture {
            let (weights, rest) = rest
                .split_last()
                .ok_or_else(|| invalid("missing expert mixture coefficients"))?;
            if weights.dtype != DataType::Float32
                || weights.shape != indices.shape
                || layout.selections != selections
            {
                return Err(invalid(
                    "expected FLOAT expert mixture coefficients with the routing shape",
                ));
            }
            (
                Some(grouped_matmul::input_bytes(
                    OP,
                    weights,
                    "mixture coefficients",
                )?),
                rest,
            )
        } else {
            (None, rest)
        };
        let (up, down) = match (&self.up, &self.down, rest) {
            (None, None, []) => (None, None),
            (Some(metadata), down, [up, remaining @ ..]) => {
                packed_group_slot_metadata_layout(
                    metadata,
                    &[facts(x), facts(up), facts(indices)],
                    std::slice::from_ref(&projection_output),
                )?;
                let down = match (down, remaining) {
                    (None, []) => None,
                    (Some(metadata), [bank]) => {
                        metadata
                            .validate_input(bank.dtype, bank.shape)
                            .map_err(invalid)?;
                        let width = metadata.shape()[1];
                        let shape_matches = if self.mixture.is_some() {
                            output.shape == [indices.shape[0], width]
                        } else {
                            output.shape == [layout.routes, 1, width]
                        };
                        if output.dtype != DataType::Float32 || !shape_matches {
                            return Err(invalid(
                                "invalid FLOAT output shape for packed expert down projection",
                            ));
                        }
                        Some(borrow_bank(bank)?)
                    }
                    _ => {
                        return Err(invalid(
                            "down weight input differs from compiled projection",
                        ));
                    }
                };
                (Some(borrow_bank(up)?), down)
            }
            _ => return Err(invalid("up weight input differs from compiled projection")),
        };
        output.validate()?;
        let output_width = self
            .down
            .as_ref()
            .map_or(layout.n, |metadata| metadata.shape()[1]);
        let routes = grouped_matmul::routes(OP, indices, layout, self.skip_minus_one)?;
        if layout.lanes == 0 {
            return Ok(());
        }
        let activation = grouped_matmul::input_bytes(OP, x, "activation")?;
        let activation_slots = match x.shape {
            [_, slots, _] => *slots,
            _ => 1,
        };
        let weights = borrow_bank(gate)?;
        let output = &mut outputs[0];
        if !output.is_contiguous() || !output.device.is_host_accessible() {
            return Err(invalid("output must be dense and Host-accessible"));
        }
        let staging_per_route = self.expert_bytes.max(layout.k * 4);
        let batch_routes = (MAX_BATCH_BYTES / staging_per_route).min(MAX_BATCH_ROUTES);
        // The mixture shader consumes all selections for each output row.
        // Admission guarantees that at least one complete token fits.
        let batch_routes = self
            .mixture
            .map_or(batch_routes, |count| batch_routes / count * count);
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| invalid("shader cache poisoned; recreate the session"))?;
        for (batch, chunk) in routes.chunks(batch_routes).enumerate() {
            let first = batch * batch_routes;
            let mut selected = Vec::with_capacity(chunk.len());
            // Each route supplies a staged expert slot and a row in the
            // borrowed activation window. Multiple routes can share either.
            let mut route_slots = Vec::with_capacity(2 * chunk.len());
            let first_token = first / layout.selections;
            let end_token = (first + chunk.len() - 1) / layout.selections + 1;
            let row_bytes = layout.k * 4;
            let window = ActivationWindow::new(
                activation,
                row_bytes,
                layout.selections,
                activation_slots,
                first,
                chunk.len(),
            );
            for (offset, &expert) in chunk.iter().enumerate() {
                if expert == -1 {
                    route_slots.extend([-1, 0]);
                    continue;
                }
                let slot = selected
                    .iter()
                    .position(|&id| id == expert)
                    .unwrap_or_else(|| {
                        selected.push(expert);
                        selected.len() - 1
                    });
                route_slots.extend([slot as i32, window.local_row(first + offset, offset) as i32]);
            }
            if selected.is_empty() && self.mixture.is_none() {
                // All routes in this non-mixture batch were skipped. The
                // validated dense output covers this byte interval.
                unsafe {
                    output
                        .data_ptr_mut::<u8>()
                        .add(first * output_width * 4)
                        .write_bytes(0, chunk.len() * output_width * 4);
                }
                continue;
            }
            if selected.is_empty() {
                // The mixture still evaluates its coefficients against zero
                // expert outputs. The shader will not read this dummy bank.
                selected.push(0);
            }
            let selected_bytes = selected.len() * self.expert_bytes;
            let token_count = end_token - first_token;
            let key = [chunk.len(), selected_bytes, window.rows];
            if compiled.as_ref().is_none_or(|tile| tile.key != key) {
                let rows = chunk.len() as i32;
                let handle = builder::packed_projection(
                    &self.backend.builder_api,
                    self.subgroup,
                    [1, 1, window.rows as i32, layout.k as i32],
                    [1, 1, 1, 2 * rows],
                    [1, 1, 1, (selected_bytes / 4) as i32],
                    [1, 1, rows, layout.n as i32],
                    (
                        &self.shader,
                        self.reduction
                            .as_ref()
                            .map(|(height, source)| (*height, source.as_str())),
                    ),
                    self.down_shader
                        .as_deref()
                        .map(|source| ([1, 1, rows, output_width as i32], source)),
                    self.mixture
                        .map(|count| [1, 1, token_count as i32, count as i32]),
                    [
                        packed_codecs::iq::needs_grid(self.metadata.format())
                            || self
                                .up
                                .as_ref()
                                .is_some_and(|bank| packed_codecs::iq::needs_grid(bank.format())),
                        self.down
                            .as_ref()
                            .is_some_and(|bank| packed_codecs::iq::needs_grid(bank.format())),
                    ],
                )?;
                *compiled = Some(ExpertGraph {
                    key,
                    graph: DeviceGraph {
                        handle,
                        backend: Arc::clone(&self.backend),
                    },
                    resident: ResidentExperts::default(),
                });
            }
            let tile = compiled.as_mut().expect("expert graph was compiled");
            let graph = &tile.graph;
            if self.immutable_weights {
                tile.resident.retain_slots(&mut selected, &mut route_slots);
            }
            let activation_words = WordInput::new(&window.bytes);
            let experts = SelectedExperts {
                gate: weights,
                up,
                down,
                up_bytes: self.up_bytes,
                down_bytes: self.down.as_ref().map_or(0, expert_bytes),
                gate_bytes: self.gate_bytes,
                experts: &selected,
                expert_bytes: self.expert_bytes,
            };
            let coefficient_words =
                mix.map(|values| WordInput::new(&values[4 * first..4 * (first + chunk.len())]));
            let mut pointers = [
                activation_words.as_ptr().cast(),
                route_slots.as_ptr().cast(),
                std::ptr::null(),
                coefficient_words
                    .as_ref()
                    .map_or(std::ptr::null(), |input| input.as_ptr().cast()),
            ];
            let input_count = 3 + usize::from(coefficient_words.is_some());
            let mut error = [0; 1024];
            // SAFETY: the buffers match the compiled tensors and the output subspan
            // covers exactly this batch's rows. The graph run completes synchronously.
            unsafe {
                let (start, count) = if self.mixture.is_some() {
                    (first_token, token_count)
                } else {
                    (first, chunk.len())
                };
                let destination = output.data_ptr_mut::<u8>().add(start * output_width * 4);
                with_word_output(destination, count * output_width * 4, |destination| {
                    let outputs = [destination.cast()];
                    if graph.backend.supports_filled_run() {
                        let mut fill = FillExperts {
                            selected: &experts,
                            resident: self.immutable_weights.then_some(&mut tile.resident),
                        };
                        let status = graph.handle.run_filled(
                            &pointers[..input_count],
                            &outputs,
                            2,
                            Some(fill_selected_experts),
                            std::ptr::from_mut(&mut fill).cast(),
                            &mut error,
                        );
                        if status != 0 {
                            tile.resident.slots.clear();
                        }
                        match status {
                            0 => return Ok(()),
                            FILL_UNSUPPORTED => {}
                            _ => {
                                return Err(diagnostic(
                                    "fill packed routed projection input",
                                    &error,
                                ));
                            }
                        }
                    }
                    let mut staging = Vec::<u32>::new();
                    staging
                        .try_reserve_exact(selected_bytes / 4)
                        .map_err(|error| {
                            invalid(format_args!("allocate selected expert staging: {error}"))
                        })?;
                    // The reserved word storage covers the packed input. Run
                    // reads it only after copy_to initializes every byte.
                    let buffer =
                        std::slice::from_raw_parts_mut(staging.as_mut_ptr().cast(), selected_bytes);
                    if !experts.copy_to(buffer, &[]) {
                        return Err(invalid(
                            "selected expert staging does not match the compiled buffer",
                        ));
                    }
                    pointers[2] = staging.as_ptr().cast();
                    let status = graph
                        .handle
                        .run(&pointers[..input_count], &outputs, &mut error);
                    if status == 0 {
                        Ok(())
                    } else {
                        Err(diagnostic("execute packed routed projection", &error))
                    }
                })?;
            }
        }
        EXECUTIONS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::ResidentExperts;

    #[test]
    fn whole_graph_requires_bindable_auxiliary_banks() {
        use super::{PACKED_EXPERT_MLP_OP, PACKED_SWIGLU_OP, accepts, accepts_graph};
        use nxrt_ir::{
            Attribute, Node, NodeId, RUNTIME_DOMAIN, ValueId, dequantize_packed::Format,
        };

        for (op, columns, unaligned_bank, input_count) in [
            (PACKED_SWIGLU_OP, 1, "up_format", 4),
            (PACKED_EXPERT_MLP_OP, 32, "down_format", 5),
        ] {
            let mut node = Node::new(
                NodeId(0),
                op,
                (0..input_count).map(|id| Some(ValueId(id))).collect(),
                vec![ValueId(input_count)],
            );
            node.set_domain(RUNTIME_DOMAIN);
            node.version = Some(1);
            let aligned = Attribute::String(Format::Q4_1.name().into());
            node.attributes.extend([
                ("format".into(), aligned.clone()),
                ("up_format".into(), aligned.clone()),
                ("shape".into(), Attribute::Ints(vec![3, columns, 32])),
            ]);
            if op == PACKED_EXPERT_MLP_OP {
                node.attributes.insert("down_format".into(), aligned);
                node.attributes
                    .insert("down_shape".into(), Attribute::Ints(vec![3, 1, 32]));
            }
            assert!(accepts_graph(&node), "{op} with all banks bindable");

            node.attributes.insert(
                unaligned_bank.into(),
                Attribute::String(Format::Q4_0.name().into()),
            );
            assert!(
                !accepts_graph(&node),
                "{op} with unbindable {unaligned_bank}"
            );
            assert!(
                accepts(&node),
                "{op} standalone still stages {unaligned_bank}"
            );
        }
    }

    #[test]
    fn retained_expert_slots_preserve_route_order_and_token_indices() {
        let resident = ResidentExperts {
            address: 1,
            slots: vec![0, 1, 2, 3],
        };
        let mut selected = [3, 4, 0, 5];
        let mut routes = [0, 0, 1, 0, 2, 1, 0, 1, 3, 1];
        resident.retain_slots(&mut selected, &mut routes);
        assert_eq!(selected, [0, 4, 5, 3]);
        assert_eq!(routes, [3, 0, 1, 0, 0, 1, 3, 1, 2, 1]);
    }
}
