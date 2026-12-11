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

use onnx_runtime_ep_api::{
    EpError, Kernel, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    packed_routed::packed_group_slot_metadata_layout,
};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape,
    dequantize_packed::Metadata,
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
    if onnx_runtime_ir::packed_arithmetic::ActivationArithmetic::from_node(node).map_err(invalid)?
        != onnx_runtime_ir::packed_arithmetic::ActivationArithmetic::Float32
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

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let metadata = projection_metadata(node)?;
    let input_count = metadata.input_count();
    let bank_count = input_count - usize::from(metadata.mixture.is_some());
    if node.inputs.len() != input_count
        || node.inputs.iter().any(Option::is_none)
        || !matches!(node.outputs.as_slice(), [Some(_)])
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
    let skip_minus_one = onnx_runtime_ir::quantized_grouped::skips_negative_one(node);
    let shader = shader::projection(
        gate.format(),
        up.as_ref().map(|metadata| (metadata.format(), segments)),
        n,
        k,
        gate_stride,
        expert_bytes,
        None,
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
