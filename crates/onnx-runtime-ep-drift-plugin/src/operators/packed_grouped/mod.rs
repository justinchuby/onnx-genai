//! Metal routed projections read GGUF blocks directly and stage only selected experts.

mod shader;

use std::{
    ffi::c_void,
    mem::MaybeUninit,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use onnx_runtime_ep_api::{
    EpError, Kernel, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    packed_routed::packed_group_metadata_layout,
};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape,
    dequantize_packed::{Format, Metadata},
    packed_routed::Op,
    quantized_grouped::{PACKED_EXPERT_MLP_OP, PACKED_OP, PACKED_SWIGLU_OP},
};

use super::{
    Backend, DeviceGraph, diagnostic, grouped_matmul,
    region::builder,
    word_buffer::{WordInput, with_word_output},
};

const MAX_BATCH_BYTES: usize = 64 << 20;
const MAX_BATCH_ROUTES: usize = 8;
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
    node.domain == RUNTIME_DOMAIN
        && matches!(
            node.op_type.as_str(),
            PACKED_OP | PACKED_SWIGLU_OP | PACKED_EXPERT_MLP_OP
        )
        && node.version == Some(1)
}

fn metadata(node: &Node) -> Result<Metadata> {
    let metadata = Metadata::from_node(node).map_err(invalid)?;
    let (block, bytes) = metadata.format().block();
    let &[groups, n, k] = metadata.shape() else {
        return Err(invalid("packed weight shape must be [groups,N,K]"));
    };
    if !cfg!(target_endian = "little")
        || !matches!(metadata.format(), Format::Q2K | Format::Q4K)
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
            "require little-endian Q2_K or Q4_K, FP32 output, positive block-aligned rows and at most 64 MiB per expert",
        ));
    }
    Ok(metadata)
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
    let weight_bytes = expert_bytes(&gate)
        + up.as_ref().map_or(0, expert_bytes)
        + down.as_ref().map_or(0, expert_bytes);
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

pub(crate) fn accepts_graph(node: &Node) -> bool {
    accepts(node)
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
pub(crate) fn emit_graph(
    graph: &mut crate::drift::builder::Builder,
    node: &Node,
    inputs: &[crate::drift::builder::Value],
    facts: &[TensorMetadata<'_>],
    output_shape: &[usize],
    output: crate::drift::builder::Tensor,
    subgroup: bool,
    topk_index_limit: Option<usize>,
) -> Result<(
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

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
    let extent = |count: usize| {
        i32::try_from(count)
            .ok()
            .filter(|&n| n > 0 && n <= i32::MAX - 3)
            .ok_or_else(|| {
                invalid(format!(
                    "packed projection extent {count} exceeds Metal indexing limits"
                ))
            })
    };
    let packed_shape = |bytes| {
        if bytes > (i32::MAX - 3) as usize || bytes % 4 != 0 {
            return Err(invalid(format!(
                "packed bank of {bytes} bytes is not word-aligned or exceeds signed byte indexing"
            )));
        }
        Ok([1, 1, 1, extent(bytes / 4)?])
    };
    let (up, extra, extra_facts) = match (up, extra, extra_facts) {
        (None, [], []) => (None, &[][..], &[][..]),
        (Some(up), [value, rest @ ..], [facts, rest_facts @ ..]) => {
            up.validate_input(facts.dtype, facts.shape)
                .map_err(invalid)?;
            let value = graph.reshape(value, packed_shape(up.packed_bytes())?)?;
            (Some((up, value)), rest, rest_facts)
        }
        _ => return Err(invalid("packed SwiGLU requires a separate up bank")),
    };
    let (down, extra, extra_facts) = match (down, extra, extra_facts) {
        (None, [], []) => (None, &[][..], &[][..]),
        (Some(down), [value, rest @ ..], [facts, rest_facts @ ..]) => {
            down.validate_input(facts.dtype, facts.shape)
                .map_err(invalid)?;
            let value = graph.reshape(value, packed_shape(down.packed_bytes())?)?;
            (Some((down, value)), rest, rest_facts)
        }
        _ => return Err(invalid("packed expert MLP requires a separate down bank")),
    };
    let tokens = facts[0].shape[0];
    let coefficients = match (mixture, extra, extra_facts) {
        (None, [], []) => None,
        (Some(count), [value], [facts])
            if count == layout.selections
                && facts.dtype == DataType::Float32
                && facts.shape == [tokens, count] =>
        {
            Some(graph.reshape(value, [1, 1, extent(tokens)?, extent(count)?])?)
        }
        _ => {
            return Err(invalid(
                "packed expert mixture requires routing-shaped coefficients",
            ));
        }
    };
    if let Some((down, _)) = &down {
        let output_width = down.shape()[1];
        let shape_matches = if coefficients.is_some() {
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
    let words = extent(layout.routes.checked_mul(2).unwrap_or(usize::MAX))?;
    let rows = extent(layout.routes)?;
    let columns = extent(layout.n)?;
    let activation = graph.reshape(
        activation,
        [1, 1, extent(facts[0].shape[0])?, extent(layout.k)?],
    )?;
    let bank = graph.reshape(bank, packed_shape(metadata.packed_bytes())?)?;
    let indices = graph.reshape(indices, [1, 1, 1, rows * index_words])?;
    let local_topk =
        index_words == 2 && topk_index_limit.is_some_and(|limit| limit <= layout.groups);
    let (routes, failed) = if local_topk {
        // Local TopK already bounds every expert index and emits the same
        // paired words; its high word is zero. The projection derives token
        // rows from the selection count instead of materializing them.
        (indices, None)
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
        int4 packed = args.indices.Read(0, 0, word / 4);
        int expert = packed[word % 4];
        bool bad = expert < 0 || expert >= {groups};
        if ({index_words} == 2) bad = bad || packed[(word + 1) % 4] != 0;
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
        (routes[0].clone(), Some(failed))
    };
    let route_row = if local_topk && tokens > 1 {
        shader::RouteRow::Selected(layout.selections)
    } else {
        shader::RouteRow::Encoded
    };
    let bytes = expert_bytes(&metadata);
    const SPLIT_GROUPS: usize = 2;
    const SPLIT_THREADS: u32 = 64;
    // Split long single-token Q4_K dot products across two SIMD groups.
    // Keep the gate and up partial sums inside the workgroup until SwiGLU.
    let split = tokens == 1
        && subgroup
        && layout.k / Format::Q4K.block().0 >= 8
        && metadata.format() == Format::Q4K
        && up
            .as_ref()
            .is_some_and(|(up, _)| up.format() == Format::Q4K)
        && graph.supports_x_workgroup(SPLIT_THREADS)?;
    let indexed_gemv = tokens == 1
        && subgroup
        && metadata.format() == Format::Q4K
        && up
            .as_ref()
            .is_some_and(|(up, _)| up.format() == Format::Q4K && expert_bytes(up) == bytes)
        && graph.supports_x_workgroup(SPLIT_THREADS)?;
    // Follow the indexed matrix path for multi-row routing. Pad only the
    // permutation; projections scatter back into the original route order.
    const EXPERT_ROUTE_TILE: u32 = 512;
    let order = if tokens >= 32
        && subgroup
        && layout.n.is_multiple_of(8)
        && layout.groups <= 1024
        && metadata.format() == Format::Q4K
        && up
            .as_ref()
            .is_some_and(|(up, _)| up.format() == Format::Q4K && expert_bytes(up) == bytes)
        && graph.supports_simdgroup_matrix()?
        && graph.supports_x_workgroup(EXPERT_ROUTE_TILE)?
    {
        let padded = layout.routes.next_multiple_of(EXPERT_ROUTE_TILE as usize);
        let padded = extent(padded)?;
        // Each lane owns one key, with invalid tail rows sorted to the end.
        // The grid writes exactly the padded permutation tensor.
        let permuted = unsafe {
            graph.shader(
                &shader::expert_tile_order(layout.routes, EXPERT_ROUTE_TILE),
                &[(c"routes", &routes)],
                &[(c"output", Tensor::new([1, 1, 1, padded], Scalar::I32)?)],
                Some([EXPERT_ROUTE_TILE, padded as u32 / EXPERT_ROUTE_TILE, 1]),
                Some([EXPERT_ROUTE_TILE, 1, 1]),
            )
        }?;
        Some(
            permuted
                .into_iter()
                .next()
                .expect("route permutation output"),
        )
    } else {
        None
    };
    let source = if order.is_some() {
        shader::indexed_matrix_swiglu(layout.n, layout.k, bytes, rows, route_row)
    } else if indexed_gemv {
        shader::llama_q4k_swiglu(bytes, layout.n, layout.k)
    } else if split {
        shader::split_swiglu(metadata.format(), bytes, layout.n, layout.k, SPLIT_GROUPS)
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
        )
    };
    let mut ports = vec![
        (c"x", &activation),
        (c"weights", &bank),
        (c"routes", &routes),
    ];
    ports.extend(up.as_ref().map(|(_, value)| (c"up_weights", value)));
    ports.extend(order.as_ref().map(|value| (c"order", value)));
    let projected = Tensor::new([1, 1, rows, columns], Scalar::F32)?;
    let slices = (columns as u32).div_ceil(4);
    let (grid, group) = if order.is_some() {
        ([32, (rows as u32).div_ceil(2), slices], Some([32, 1, 1]))
    } else if split || indexed_gemv {
        (
            [SPLIT_THREADS, rows as u32, slices],
            Some([SPLIT_THREADS, 1, 1]),
        )
    } else if subgroup {
        ([32, rows as u32, slices], Some([32, 1, 1]))
    } else {
        ([rows as u32, 1, slices], None)
    };
    // SAFETY: the validated packed layout and the checked route pairs bound
    // every activation and expert word read. The grid covers the output slices.
    let values = unsafe {
        graph.shader(
            &source,
            &ports,
            &[(c"output", projected)],
            Some(grid),
            group,
        )
    }?;
    let mut value = values.into_iter().next().expect("one expert output");
    if let Some((down, weights)) = down {
        let width = extent(down.shape()[1])?;
        let bytes = expert_bytes(&down);
        // Distribute the selected experts over up to four subgroups and
        // write the weighted mixture directly, one workgroup per token and slice.
        if subgroup
            && layout.selections <= 8
            && let Some(coefficients) = &coefficients
        {
            let groups = layout.selections.min(4);
            let workgroup = groups as u32 * 32;
            let parallel = groups > 1 && graph.supports_x_workgroup(workgroup)?;
            let (source, threads) = if parallel {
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
            // SAFETY: the checked route table bounds every expert and activation
            // row. Each subgroup initializes its assigned shared entries before
            // the workgroup barrier. Only one lane publishes each output vector.
            let fused = unsafe {
                graph.shader(
                    &source,
                    &[
                        (c"x", &value),
                        (c"weights", &weights),
                        (c"routes", &routes),
                        (c"coefficients", coefficients),
                    ],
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
    if node.inputs.len() != input_count
        || node.inputs.iter().any(Option::is_none)
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || shapes.len() != input_count
        || !matches!(shapes.get(..bank_count), Some([x, weights, indices, remaining @ ..])
            if x.len() == 2 && weights.len() == 1 && indices.len() == 2
            && remaining.iter().all(|shape| shape.len() == 1))
        || dtypes.len() != input_count
        || !matches!(dtypes.get(..bank_count), Some([DataType::Float32, DataType::Uint8, DataType::Int32 | DataType::Int64, remaining @ ..])
            if remaining.iter().all(|dtype| *dtype == DataType::Uint8))
    {
        return Err(invalid(
            "bind FLOAT [M,K], packed UINT8 gate weights, integer [M,S] routes and packed up weights when fused",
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
    let expert_bytes = gate_bytes + up_bytes + down.as_ref().map_or(0, expert_bytes);
    // Split long reductions into groups of roughly two quantization blocks.
    // Short dots stay in one dispatch, and the cap bounds the partial tensor.
    let blocks = k / gate.format().block().0;
    let subgroup = backend.builder_api.supports_subgroup();
    let segments = if !subgroup && up.is_some() && blocks >= 8 {
        blocks.div_ceil(2).min(16)
    } else {
        1
    };
    let shader = shader::projection(
        gate.format(),
        up.as_ref().map(|metadata| (metadata.format(), segments)),
        n,
        k,
        gate_bytes,
        expert_bytes,
        None,
        shader::RouteRow::Encoded,
        subgroup,
    );
    let down_shader = down.as_ref().map(|down| {
        shader::projection(
            down.format(),
            None,
            down.shape()[1],
            n,
            0,
            expert_bytes,
            Some(gate_bytes + up_bytes),
            shader::RouteRow::Output,
            subgroup,
        )
    });
    Ok(Box::new(PackedGrouped {
        backend,
        immutable_weights: false,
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
            let (gate, remaining) = chunk.split_at_mut(self.gate_bytes);
            let (up, down) = remaining.split_at_mut(self.up_bytes);
            if !copy_expert(self.gate, expert as usize, gate)
                || self
                    .up
                    .is_some_and(|bank| !copy_expert(bank, expert as usize, up))
                || self
                    .down
                    .is_some_and(|bank| !copy_expert(bank, expert as usize, down))
            {
                return false;
            }
        }
        true
    }
}

fn copy_expert(bank: &[u8], expert: usize, destination: &mut [MaybeUninit<u8>]) -> bool {
    let start = expert * destination.len();
    let Some(source) = bank.get(start..start + destination.len()) else {
        return false;
    };
    // SAFETY: these disjoint slices cover one complete expert.
    unsafe {
        std::ptr::copy_nonoverlapping(
            source.as_ptr(),
            destination.as_mut_ptr().cast(),
            destination.len(),
        )
    };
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
        let layout = packed_group_metadata_layout(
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
                packed_group_metadata_layout(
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
        let routes = grouped_matmul::routes(OP, indices, layout)?;
        if layout.lanes == 0 {
            return Ok(());
        }
        let activation = grouped_matmul::input_bytes(OP, x, "activation")?;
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
            let activation_rows = &activation[first_token * row_bytes..end_token * row_bytes];
            for (offset, &expert) in chunk.iter().enumerate() {
                let slot = selected
                    .iter()
                    .position(|&id| id == expert)
                    .unwrap_or_else(|| {
                        selected.push(expert);
                        selected.len() - 1
                    });
                let token = (first + offset) / layout.selections;
                route_slots.extend([slot as i32, (token - first_token) as i32]);
            }
            let selected_bytes = selected.len() * self.expert_bytes;
            let token_count = end_token - first_token;
            let key = [chunk.len(), selected_bytes, token_count];
            if compiled.as_ref().is_none_or(|tile| tile.key != key) {
                let rows = chunk.len() as i32;
                let handle = builder::packed_projection(
                    &self.backend.builder_api,
                    self.subgroup,
                    [1, 1, token_count as i32, layout.k as i32],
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
            let activation_words = WordInput::new(activation_rows);
            let experts = SelectedExperts {
                gate: weights,
                up,
                down,
                up_bytes: self.up_bytes,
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
