//! Synchronous, host-bound Apple Neural Engine graph plugin.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use nxrt_ep_api::{
    DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, Kernel, KernelMatch, Result,
    TensorMut, TensorView, tensor::host,
};
use nxrt_ir::{DataType, DeviceId, DeviceType, Graph, Node, Shape, TensorLayout};
mod lower;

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
        let descriptor = ane::CompilationDescriptor {
            output_types: Some(vec![ane::DataType::Float16]),
            ..Default::default()
        };
        let program = plan.graph.compile(&[plan.output], &[], Some(&descriptor)).map_err(|e| {
            error(format!(
                "compiling {} nodes for output {:?} failed: {e}; verify ANE access and supported shapes",
                g.num_nodes(), plan.output.shape()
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
                buffer: buf,
                resident: None,
            });
        }
        let output = program
            .output(plan.output)
            .and_then(|s| Ok(s.allocate()?))
            .map_err(|e| error(format!("output IOSurface {:?}: {e}", plan.output.shape())))?;
        Ok(Some(Box::new(Partition {
            program,
            feeds,
            output,
            arity: g.inputs().len(),
        })))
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

struct Feed {
    index: usize,
    buffer: ane::TensorData,
    // Only trusted session constants can persist across executions.
    resident: Option<std::cell::Cell<bool>>,
}

struct Partition {
    program: ane::Executable,
    feeds: Vec<Feed>,
    output: ane::TensorData,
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
        if inputs.len() != self.arity || outputs.len() != 1 {
            return Err(error(format!(
                "expected {} inputs and one output, got {} and {}",
                self.arity,
                inputs.len(),
                outputs.len()
            )));
        }
        let out = &mut outputs[0];
        if out.is_absent() || out.dtype != DataType::Float16 || out.shape != self.output.shape() {
            return Err(error(format!(
                "expected FP16 output {:?}, got {:?} {:?}",
                self.output.shape(),
                out.dtype,
                out.shape
            )));
        }
        host::validate_host_output("ANE", out)?;
        for feed in &self.feeds {
            let i = feed.index;
            let buf = &feed.buffer;
            let v = &inputs[i];
            if v.is_absent() || v.dtype != DataType::Float16 || v.shape != buf.shape() {
                return Err(error(format!(
                    "expected FP16 input {i} {:?}, got {:?} {:?}",
                    buf.shape(),
                    v.dtype,
                    v.shape
                )));
            }
            if feed.resident.as_ref().is_some_and(std::cell::Cell::get) {
                continue;
            }
            buf.write_bytes(&host::to_dense_bytes(v)?)
                .map_err(|e| error(format!("writing input {i} to IOSurface: {e}")))?;
            if let Some(loaded) = &feed.resident {
                loaded.set(true);
            }
        }
        let feeds: Vec<_> = self.feeds.iter().map(|feed| &feed.buffer).collect();
        self.program
            .run(&feeds, Some(&[&self.output]), None)
            .map_err(|e| error(format!("executing partition for {:?}: {e}", out.shape)))?;
        let bytes = self
            .output
            .read_bytes()
            .map_err(|e| error(format!("reading output IOSurface: {e}")))?;
        host::write_dense_bytes(out, &bytes)
    }
}
pub mod prefill;
