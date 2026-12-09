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
    EpError, Kernel, Result, TensorMut, TensorView, packed_routed::packed_group_layout,
};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape,
    dequantize_packed::{Format, Metadata},
    packed_routed::Op,
    quantized_grouped::PACKED_OP,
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
    node.domain == RUNTIME_DOMAIN && node.op_type == PACKED_OP && node.version == Some(1)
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

pub(super) fn accepts(node: &Node) -> bool {
    matches(node) && metadata(node).is_ok()
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    metadata(node)?;
    if !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || !matches!(shapes, [x, weights, indices] if x.len() == 2 && weights.len() == 1 && indices.len() == 2)
        || !matches!(
            dtypes,
            [
                DataType::Float32,
                DataType::Uint8,
                DataType::Int32 | DataType::Int64
            ]
        )
    {
        return Err(invalid(
            "bind FLOAT [M,K], packed UINT8 weights, INT32 or INT64 [M,S] routes and one FLOAT output",
        ));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let metadata = metadata(node)?;
    let (block, bytes) = metadata.format().block();
    let &[_, n, k] = metadata.shape() else {
        unreachable!("metadata validates rank");
    };
    let expert_bytes = n * (k / block) * bytes;
    Ok(Box::new(PackedGrouped {
        backend,
        shader: shader::projection(metadata.format(), n, k, expert_bytes),
        metadata,
        expert_bytes,
        compiled: Mutex::new(None),
    }))
}

struct PackedGrouped {
    backend: Arc<Backend>,
    metadata: Metadata,
    expert_bytes: usize,
    shader: String,
    compiled: Mutex<Option<([usize; 3], DeviceGraph)>>,
}

struct SelectedExperts<'a> {
    bank: &'a [u8],
    experts: &'a [i32],
    expert_bytes: usize,
}

impl SelectedExperts<'_> {
    fn copy_to(&self, destination: &mut [MaybeUninit<u8>]) -> bool {
        if destination.len() != self.experts.len() * self.expert_bytes {
            return false;
        }
        for (chunk, &expert) in destination
            .chunks_exact_mut(self.expert_bytes)
            .zip(self.experts)
        {
            let start = expert as usize * self.expert_bytes;
            let Some(source) = self.bank.get(start..start + self.expert_bytes) else {
                return false;
            };
            // SAFETY: both slices cover one complete expert and are disjoint.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.as_ptr(),
                    chunk.as_mut_ptr().cast(),
                    chunk.len(),
                )
            };
        }
        true
    }
}

unsafe extern "C" fn fill_selected_experts(
    context: *mut c_void,
    destination: *mut c_void,
    bytes: usize,
) -> i32 {
    // SAFETY: Run invokes the callback synchronously with an exclusive span
    // from the live graph and the caller's SelectedExperts context.
    let experts = unsafe { &*context.cast::<SelectedExperts<'_>>() };
    let destination = unsafe { std::slice::from_raw_parts_mut(destination.cast(), bytes) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        experts.copy_to(destination)
    })) {
        Ok(true) => 0,
        _ => 1,
    }
}

impl Kernel for PackedGrouped {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let layout = packed_group_layout(&self.metadata, inputs, outputs)?;
        let routes = grouped_matmul::routes(OP, &inputs[2], layout)?;
        if layout.lanes == 0 {
            return Ok(());
        }
        let activation = grouped_matmul::input_bytes(OP, &inputs[0], "activation")?;
        let weights = &inputs[1];
        if !weights.is_contiguous() || !weights.device.is_host_accessible() {
            return Err(invalid("packed weights must be dense and Host-accessible"));
        }
        if weights.byte_size() > isize::MAX as usize {
            return Err(invalid(
                "packed weight source exceeds the maximum Host span",
            ));
        }
        // SAFETY: packed_group_layout validated the dense, addressable Host span.
        let weights =
            unsafe { std::slice::from_raw_parts(weights.data_ptr::<u8>(), weights.byte_size()) };
        let output = &mut outputs[0];
        if !output.is_contiguous() || !output.device.is_host_accessible() {
            return Err(invalid("output must be dense and Host-accessible"));
        }
        let staging_per_route = self.expert_bytes.max(layout.k * 4);
        let batch_routes = (MAX_BATCH_BYTES / staging_per_route).min(MAX_BATCH_ROUTES);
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
            let graph = match compiled.as_ref() {
                Some((cached, graph)) if *cached == key => graph,
                _ => {
                    let rows = chunk.len() as i32;
                    let handle = builder::packed_projection(
                        &self.backend.builder_api,
                        [1, 1, token_count as i32, layout.k as i32],
                        [1, 1, 1, 2 * rows],
                        [1, 1, 1, (selected_bytes / 4) as i32],
                        [1, 1, rows, layout.n as i32],
                        &self.shader,
                    )?;
                    &compiled
                        .insert((
                            key,
                            DeviceGraph {
                                handle,
                                backend: Arc::clone(&self.backend),
                            },
                        ))
                        .1
                }
            };
            let activation_words = WordInput::new(activation_rows);
            let mut experts = SelectedExperts {
                bank: weights,
                experts: &selected,
                expert_bytes: self.expert_bytes,
            };
            let mut pointers = [
                activation_words.as_ptr().cast(),
                route_slots.as_ptr().cast(),
                std::ptr::null(),
            ];
            let mut error = [0; 1024];
            // SAFETY: the buffers match the compiled tensors and the output subspan
            // covers exactly this batch's rows. The graph run completes synchronously.
            unsafe {
                let destination = output.data_ptr_mut::<u8>().add(first * layout.n * 4);
                with_word_output(destination, chunk.len() * layout.n * 4, |destination| {
                    let outputs = [destination.cast()];
                    if let Some(run_filled) = graph.backend.run_filled {
                        let status = run_filled(
                            graph.handle.as_ptr(),
                            pointers.as_ptr(),
                            outputs.as_ptr(),
                            2,
                            fill_selected_experts,
                            std::ptr::from_mut(&mut experts).cast(),
                            error.as_mut_ptr(),
                            error.len(),
                        );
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
                    if !experts.copy_to(buffer) {
                        return Err(invalid(
                            "selected expert staging does not match the compiled buffer",
                        ));
                    }
                    pointers[2] = staging.as_ptr().cast();
                    let status = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        pointers.as_ptr(),
                        outputs.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    );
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
