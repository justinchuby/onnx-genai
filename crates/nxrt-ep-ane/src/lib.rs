//! Synchronous, host-bound Apple Neural Engine graph plugin.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use nxrt_ep_api::{
    DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, Kernel, KernelMatch, Result,
    TensorMut, TensorView, tensor::host,
};
use nxrt_ir::{DataType, DeviceId, DeviceType, Graph, Node, Shape, TensorLayout};
mod lower;
mod specialize;

nxrt_ep_plugin::export_ep_factories!(|| Box::new(AneExecutionProvider));

/// The host owns the boundary tensors. Each compiled partition exclusively
/// owns its ANE program, request bindings and staging surfaces.
pub struct AneExecutionProvider;

fn error(message: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ANE: {message}"))
}

fn probe() -> Result<()> {
    let device = ane::DeviceInfo::current().map_err(|e| {
        error(format!(
            "cannot query AppleNeuralEngine.framework ({e}); check macOS private API access"
        ))
    })?;
    if !device.has_ane || device.engine_count == 0 {
        return Err(error("no Neural Engine detected; select a host EP"));
    }
    Ok(())
}

const HOST_ONLY: &str = "ANE graph kernels require caller-provided host tensors; use the host allocator for partition I/O";

impl ExecutionProvider for AneExecutionProvider {
    fn name(&self) -> &str {
        "ane"
    }
    // The plugin ABI describes addressability of boundary memory.
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn initialize(&mut self, _: &EpConfig) -> Result<()> {
        probe()
    }
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        _: &Node,
        _: u64,
        _: &[Shape],
        _: &[DataType],
        _: &[TensorLayout],
    ) -> KernelMatch {
        KernelMatch::unsupported("ANE requires a closed static FP16 partition")
    }
    fn get_kernel(&self, node: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn Kernel>> {
        Err(error(format!(
            "{} requires graph compilation; submit a static FP16 partition",
            node.op_type
        )))
    }
    fn admits_whole_partition(&self, g: &Graph) -> bool {
        lower::plan(g, false).is_ok() && probe().is_ok()
    }
    fn compile_claimed_partition(&self, g: &Graph) -> Result<Option<Box<dyn Kernel>>> {
        probe()?;
        let plan = lower::plan(g, true)?;
        compile(g, plan, DataType::Float16).map(Some)
    }
    fn allocate(&self, _: usize, _: usize) -> Result<DeviceBuffer> {
        Err(error(HOST_ONLY))
    }
    fn deallocate(&self, _: DeviceBuffer) -> Result<()> {
        Err(error(HOST_ONLY))
    }
    fn copy(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<()> {
        Err(error(HOST_ONLY))
    }
    fn copy_async(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<Fence> {
        Err(error(HOST_ONLY))
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

impl AneExecutionProvider {
    /// Explicit FP16 compute with FP32 model ports. Specializes a symbolic
    /// leading batch to one and validates that contract on every invocation.
    pub fn compile_fp32_with_fp16_compute(&self, g: &Graph) -> Result<Box<dyn Kernel>> {
        probe()?;
        compile(g, specialize::plan(g)?, DataType::Float32)
    }
}

fn compile(g: &Graph, plan: lower::Plan, dtype: DataType) -> Result<Box<dyn Kernel>> {
    let surface_dtype = if dtype == DataType::Float32 {
        ane::DataType::Float32
    } else {
        ane::DataType::Float16
    };
    let descriptor = ane::CompilationDescriptor {
        output_types: Some(vec![surface_dtype; plan.outputs.len()]),
        ..Default::default()
    };
    let program = plan.graph.compile(&plan.outputs, &[], Some(&descriptor)).map_err(|e| {
            error(format!(
                "compiling {} nodes for {} outputs failed: {e}; verify ANE access and supported shapes",
                g.num_nodes(), plan.outputs.len()
            ))
        })?;
    let mut feeds = Vec::new();
    for &tensor in program.feed_tensors() {
        let &index = plan
            .inputs
            .get(&tensor)
            .ok_or_else(|| error("unbound ANE input; check partition input order"))?;
        let buf = program
            .input(tensor)
            .and_then(|s| Ok(s.allocate()?))
            .map_err(|e| error(format!("input {index} IOSurface {:?}: {e}", tensor.shape())))?;
        feeds.push(Feed {
            index,
            shape: if dtype == DataType::Float32 {
                specialize::dims(g, g.inputs()[index])?
            } else {
                tensor.shape().to_vec()
            },
            buffer: buf,
            resident: None,
        });
    }
    let outputs = plan
        .outputs
        .iter()
        .map(|&t| {
            program
                .output(t)
                .and_then(|s| Ok(s.allocate()?))
                .map_err(|e| error(format!("output IOSurface {:?}: {e}", t.shape())))
        })
        .collect::<Result<_>>()?;
    Ok(Box::new(Partition {
        dtype,
        program,
        feeds,
        outputs,
        arity: g.inputs().len(),
    }))
}

struct Feed {
    shape: Vec<usize>,
    index: usize,
    buffer: ane::TensorData,
    // Only trusted session constants can persist across executions.
    resident: Option<std::cell::Cell<bool>>,
}

struct Partition {
    dtype: DataType,
    program: ane::Executable,
    feeds: Vec<Feed>,
    outputs: Vec<ane::TensorData>,
    arity: usize,
}
impl Kernel for Partition {
    fn set_constant_inputs(&mut self, flags: &[bool]) {
        for feed in &mut self.feeds {
            feed.resident = flags
                .get(feed.index)
                .copied()
                .unwrap_or(false)
                .then(std::cell::Cell::default);
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.arity || outputs.len() != self.outputs.len() {
            return Err(error(format!(
                "expected {} inputs and {} outputs, got {} and {}",
                self.arity,
                self.outputs.len(),
                inputs.len(),
                outputs.len()
            )));
        }
        for (out, buffer) in outputs.iter().zip(&self.outputs) {
            if out.is_absent() || out.dtype != self.dtype || out.shape != buffer.shape() {
                return Err(error(format!(
                    "expected {:?} output {:?}, got {:?} {:?}",
                    self.dtype,
                    buffer.shape(),
                    out.dtype,
                    out.shape
                )));
            }
            host::validate_host_output("ANE", out)?;
        }
        for feed in &self.feeds {
            let i = feed.index;
            let buf = &feed.buffer;
            let v = &inputs[i];
            if v.is_absent() || v.dtype != self.dtype || v.shape != feed.shape {
                return Err(error(format!(
                    "expected {:?} input {i} {:?}, got {:?} {:?}",
                    self.dtype, feed.shape, v.dtype, v.shape
                )));
            }
            if feed.resident.as_ref().is_some_and(std::cell::Cell::get) {
                continue;
            }
            let dense;
            let bytes = if v.device.is_host_accessible() && v.is_contiguous() {
                v.validate()?;
                // SAFETY: the caller owns this readable host view through execute.
                // Validation and the admitted shape bound its dense byte span.
                unsafe { std::slice::from_raw_parts(v.data_ptr::<u8>(), v.byte_size()) }
            } else {
                dense = host::to_dense_bytes(v)?;
                &dense
            };
            buf.write_bytes(bytes)
                .map_err(|e| error(format!("writing input {i} to IOSurface: {e}")))?;
            if let Some(loaded) = &feed.resident {
                loaded.set(true);
            }
        }
        let feeds: Vec<_> = self.feeds.iter().map(|feed| &feed.buffer).collect();
        let bindings: Vec<_> = self.outputs.iter().collect();
        self.program
            .run(&feeds, Some(&bindings), None)
            .map_err(|e| error(format!("executing partition: {e}")))?;
        for (out, buffer) in outputs.iter_mut().zip(&self.outputs) {
            if self.dtype == DataType::Float32 && buffer.spec().is_contiguous() {
                let data = buffer.as_f32_slice().map_err(error)?;
                host::write_dense_bytes(out, bytemuck::cast_slice(&data[..]))?;
                continue;
            }
            let bytes = buffer
                .read_bytes()
                .map_err(|e| error(format!("reading output IOSurface: {e}")))?;
            host::write_dense_bytes(out, &bytes)?;
        }
        Ok(())
    }
}
pub mod prefill;
