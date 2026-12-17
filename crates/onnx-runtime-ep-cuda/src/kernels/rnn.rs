use std::{ffi::c_void, sync::Arc};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use onnx_runtime_ep_api::rnn::{self, CellKind, Config, Geometry};
use onnx_runtime_ep_api::{
    CaptureSupport, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut,
    TensorView, WorkspaceLifetime, WorkspacePreparation, WorkspaceRequirement,
};
use onnx_runtime_ir::{DataType, Node};

use crate::error::driver_err;
use crate::runtime::{CudaRuntime, cuptr};

const SOURCE: &str = include_str!("rnn.cu");

pub struct Factory {
    pub runtime: Arc<CudaRuntime>,
}

struct Rnn {
    runtime: Arc<CudaRuntime>,
    config: Config,
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Rnn {
            runtime: self.runtime.clone(),
            config: Config::parse(node)?,
        }))
    }
}

fn workspace_slots(config: &Config) -> usize {
    match config.cell {
        CellKind::Rnn => 2,
        CellKind::Gru => {
            if config.linear_before_reset {
                2
            } else {
                4
            }
        }
        CellKind::Lstm => 3,
    }
}

fn workspace_bytes(config: &Config, g: &Geometry, dtype: DataType) -> Result<usize> {
    if g.time == 0 {
        return Ok(0);
    }
    let accum = if dtype == DataType::Float64 { 8 } else { 4 };
    [
        g.batch,
        g.directions,
        g.hidden,
        workspace_slots(config),
        accum,
    ]
    .into_iter()
    .try_fold(1usize, usize::checked_mul)
    .ok_or_else(|| rnn::cell_error(config.cell, "CUDA recurrent state scratch size overflows"))
}

impl Kernel for Rnn {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata],
        _: &[OutputMetadata],
    ) -> Result<WorkspacePreparation> {
        let (Some(x), Some(r)) = (
            inputs.first().filter(|x| x.present),
            inputs.get(2).filter(|r| r.present),
        ) else {
            return Ok(WorkspacePreparation::Deferred);
        };
        let g = self.config.geometry(x.shape, r.shape)?;
        Ok(WorkspacePreparation::Ready(WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(workspace_bytes(
                &self.config,
                &g,
                x.dtype,
            )? as u64),
            alignment: 8,
            lifetime: WorkspaceLifetime::StepScoped,
        }))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        let g = self.config.validate(inputs, outputs)?;
        if inputs.iter().any(|t| !t.is_absent() && !t.is_contiguous())
            || outputs.iter().any(|t| !t.is_absent() && !t.is_contiguous())
        {
            return Err(rnn::cell_error(
                self.config.cell,
                "CUDA requires contiguous input and output tensors",
            ));
        }
        let iptr = |i| {
            inputs
                .get(i)
                .filter(|t: &&TensorView| !t.is_absent() && !t.shape.contains(&0))
                .map_or(0, |t| cuptr(t.data_ptr::<u8>() as *const c_void))
        };
        let lengths = iptr(4);
        if lengths != 0 {
            // Only validation metadata crosses the device boundary. The kernel
            // reads the original device lengths and does all recurrence on GPU.
            let size = g.batch * size_of::<i32>();
            let mut raw = Vec::new();
            raw.try_reserve_exact(size).map_err(|e| {
                rnn::cell_error(
                    self.config.cell,
                    format!("cannot stage CUDA sequence_lens: {e}"),
                )
            })?;
            raw.resize(size, 0);
            // SAFETY: the validated length tensor contains exactly batch i32s.
            unsafe {
                self.runtime.dtoh(&mut raw, lengths)?;
            }
            for (batch, bytes) in raw.chunks_exact(4).enumerate() {
                rnn::sequence_length(
                    g.time,
                    batch,
                    i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                )?;
            }
        }
        let mut optr = |i| {
            outputs
                .get_mut(i)
                .filter(|t: &&mut TensorMut| !t.is_absent() && !t.shape.contains(&0))
                .map_or(0, |t| cuptr(t.data_ptr_mut::<u8>() as *const c_void))
        };
        let (y, yh, yc) = (optr(0), optr(1), optr(2));
        if y == 0 && yh == 0 && yc == 0 {
            return Ok(());
        }
        let scratch_bytes = workspace_bytes(&self.config, &g, inputs[0].dtype)?;
        let scratch = if scratch_bytes == 0 {
            0
        } else {
            let w = workspace
                .filter(|w| w.bytes() >= scratch_bytes)
                .ok_or_else(|| {
                    rnn::cell_error(
                        self.config.cell,
                        format!(
                            "CUDA recurrence needs {scratch_bytes} bytes of executor workspace"
                        ),
                    )
                })?;
            cuptr(w.ptr().0 as *const c_void)
        };
        let entry = match (self.config.cell, inputs[0].dtype) {
            (CellKind::Rnn, DataType::Float16) => "rnn_f16",
            (CellKind::Rnn, DataType::BFloat16) => "rnn_bf16",
            (CellKind::Rnn, DataType::Float32) => "rnn_f32",
            (CellKind::Rnn, DataType::Float64) => "rnn_f64",
            (CellKind::Gru, DataType::Float16) => "gru_f16",
            (CellKind::Gru, DataType::BFloat16) => "gru_bf16",
            (CellKind::Gru, DataType::Float32) => "gru_f32",
            (CellKind::Gru, DataType::Float64) => "gru_f64",
            (CellKind::Lstm, DataType::Float16) => "lstm_f16",
            (CellKind::Lstm, DataType::BFloat16) => "lstm_bf16",
            (CellKind::Lstm, DataType::Float32) => "lstm_f32",
            (CellKind::Lstm, DataType::Float64) => "lstm_f64",
            (_, dtype) => {
                return Err(rnn::cell_error(
                    self.config.cell,
                    format!("unsupported CUDA dtype {dtype:?}"),
                ));
            }
        };
        let function = self.runtime.nvrtc_function("rnn_v2", SOURCE, entry)?;
        let (x, w, r, b, initial_h, initial_c, peephole) = (
            iptr(0),
            iptr(1),
            iptr(2),
            iptr(3),
            iptr(5),
            iptr(6),
            iptr(7),
        );
        let (batch, time, input, hidden) = (
            g.batch as u64,
            g.time as u64,
            g.input as u64,
            g.hidden as u64,
        );
        let (dirs, batch_first, reverse_first) = (
            g.directions as i32,
            i32::from(g.batch_first),
            i32::from(self.config.reverse_first),
        );
        let clip = self.config.clip.unwrap_or(-1.0);
        let cfg = LaunchConfig {
            grid_dim: ((g.batch * g.directions).min(65535) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        match self.config.cell {
            CellKind::Rnn => {
                let a = self.config.activation(0, 0);
                let b_act = self.config.activation(1, 0);
                let (act0, act1) = (a.kind as i32, b_act.kind as i32);
                let mut launch = self.runtime.stream().launch_builder(&function);
                launch
                    .arg(&x)
                    .arg(&w)
                    .arg(&r)
                    .arg(&b)
                    .arg(&lengths)
                    .arg(&initial_h)
                    .arg(&y)
                    .arg(&yh)
                    .arg(&scratch)
                    .arg(&batch)
                    .arg(&time)
                    .arg(&input)
                    .arg(&hidden)
                    .arg(&dirs)
                    .arg(&batch_first)
                    .arg(&reverse_first)
                    .arg(&clip)
                    .arg(&act0)
                    .arg(&a.alpha)
                    .arg(&a.beta)
                    .arg(&act1)
                    .arg(&b_act.alpha)
                    .arg(&b_act.beta);
                // SAFETY: geometry validates tensor extents and optional pointers, and
                // step-scoped workspace holds all accumulator vectors for each lane.
                unsafe { launch.launch(cfg) }
                    .map_err(|e| driver_err("launching native CUDA RNN", e))?;
            }
            CellKind::Gru => {
                let linear_before_reset = i32::from(self.config.linear_before_reset);
                let f0 = self.config.activation(0, 0);
                let g0 = self.config.activation(0, 1);
                let f1 = self.config.activation(1, 0);
                let g1 = self.config.activation(1, 1);
                let (fk0, gk0, fk1, gk1) = (
                    f0.kind as i32,
                    g0.kind as i32,
                    f1.kind as i32,
                    g1.kind as i32,
                );
                let mut launch = self.runtime.stream().launch_builder(&function);
                launch
                    .arg(&x)
                    .arg(&w)
                    .arg(&r)
                    .arg(&b)
                    .arg(&lengths)
                    .arg(&initial_h)
                    .arg(&y)
                    .arg(&yh)
                    .arg(&scratch)
                    .arg(&batch)
                    .arg(&time)
                    .arg(&input)
                    .arg(&hidden)
                    .arg(&dirs)
                    .arg(&batch_first)
                    .arg(&reverse_first)
                    .arg(&linear_before_reset)
                    .arg(&clip)
                    .arg(&fk0)
                    .arg(&f0.alpha)
                    .arg(&f0.beta)
                    .arg(&gk0)
                    .arg(&g0.alpha)
                    .arg(&g0.beta)
                    .arg(&fk1)
                    .arg(&f1.alpha)
                    .arg(&f1.beta)
                    .arg(&gk1)
                    .arg(&g1.alpha)
                    .arg(&g1.beta);
                // SAFETY: geometry validates tensor extents and optional pointers, and
                // step-scoped workspace holds all accumulator vectors for each lane.
                unsafe { launch.launch(cfg) }
                    .map_err(|e| driver_err("launching native CUDA GRU", e))?;
            }
            CellKind::Lstm => {
                let input_forget = i32::from(self.config.input_forget);
                let f0 = self.config.activation(0, 0);
                let g0 = self.config.activation(0, 1);
                let h0 = self.config.activation(0, 2);
                let f1 = self.config.activation(1, 0);
                let g1 = self.config.activation(1, 1);
                let h1 = self.config.activation(1, 2);
                let (fk0, gk0, hk0, fk1, gk1, hk1) = (
                    f0.kind as i32,
                    g0.kind as i32,
                    h0.kind as i32,
                    f1.kind as i32,
                    g1.kind as i32,
                    h1.kind as i32,
                );
                let mut launch = self.runtime.stream().launch_builder(&function);
                launch
                    .arg(&x)
                    .arg(&w)
                    .arg(&r)
                    .arg(&b)
                    .arg(&lengths)
                    .arg(&initial_h)
                    .arg(&initial_c)
                    .arg(&peephole)
                    .arg(&y)
                    .arg(&yh)
                    .arg(&yc)
                    .arg(&scratch)
                    .arg(&batch)
                    .arg(&time)
                    .arg(&input)
                    .arg(&hidden)
                    .arg(&dirs)
                    .arg(&batch_first)
                    .arg(&reverse_first)
                    .arg(&input_forget)
                    .arg(&clip)
                    .arg(&fk0)
                    .arg(&f0.alpha)
                    .arg(&f0.beta)
                    .arg(&gk0)
                    .arg(&g0.alpha)
                    .arg(&g0.beta)
                    .arg(&hk0)
                    .arg(&h0.alpha)
                    .arg(&h0.beta)
                    .arg(&fk1)
                    .arg(&f1.alpha)
                    .arg(&f1.beta)
                    .arg(&gk1)
                    .arg(&g1.alpha)
                    .arg(&g1.beta)
                    .arg(&hk1)
                    .arg(&h1.alpha)
                    .arg(&h1.beta);
                // SAFETY: geometry validates tensor extents and optional pointers, and
                // step-scoped workspace holds all accumulator vectors for each lane.
                unsafe { launch.launch(cfg) }
                    .map_err(|e| driver_err("launching native CUDA LSTM", e))?;
            }
        }
        Ok(())
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported(
            "Recurrent ops validate runtime sequence_lens with a device-to-host synchronization",
        )
    }
}
