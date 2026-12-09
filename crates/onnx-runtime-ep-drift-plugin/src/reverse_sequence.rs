use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    reverse_sequence::{Axes, DTYPES},
};
use onnx_runtime_ir::{DataType, Node, checked_numel};

use super::{Backend, DeviceGraph, diagnostic, region::builder};

pub(super) struct ReverseSequence {
    axes: Axes,
    opset: u64,
    shape: Vec<usize>,
    block_elements: usize,
    blocks: usize,
}

impl ReverseSequence {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "ReverseSequence"
            || opset < 10
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "batch_axis" | "time_axis"))
        {
            return None;
        }
        let axes = Axes::from_node(node).ok()?;
        let [shape, lengths] = shapes else {
            return None;
        };
        let (batch, time) = (
            *shape.get(axes.batch_axis())?,
            *shape.get(axes.time_axis())?,
        );
        if lengths.as_slice() != [batch] || batch > i32::MAX as usize || time > i32::MAX as usize {
            return None;
        }
        Some(Self {
            axes,
            opset,
            shape: shape.clone(),
            block_elements: checked_numel(&shape[2..])?,
            blocks: batch.checked_mul(time)?,
        })
    }

    fn words(&self, dtype: DataType) -> Option<i32> {
        if self.blocks == 0 {
            return Some(0);
        }
        let words = self
            .block_elements
            .checked_mul(dtype.byte_size())?
            .div_ceil(4);
        let total = words.checked_mul(self.blocks)?;
        (total <= (i32::MAX - 3) as usize).then_some(words as i32)
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(dtypes, [data, DataType::Int64] if DTYPES.contains(data) && self.words(*data).is_some())
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(ReverseKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct ReverseKernel {
    spec: ReverseSequence,
    backend: Arc<Backend>,
    graph: Mutex<Option<(i32, DeviceGraph)>>,
}

impl Kernel for ReverseKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input, lengths], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift ReverseSequence needs data, lengths, and one output".into(),
            ));
        };
        let plan = self
            .spec
            .axes
            .plan(self.spec.opset, input, lengths, output)?;
        input.validate()?;
        lengths.validate()?;
        output.validate()?;
        let dense = |view: &TensorView| {
            view.is_contiguous() && view.device.device_type.is_host_accessible()
        };
        if input.shape != self.spec.shape
            || !dense(input)
            || !dense(lengths)
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed("ML Drift ReverseSequence requires dense host-accessible tensors matching the compiled shape".into()));
        }
        let lengths_bytes = if plan.batch == 0 {
            &[]
        } else {
            // SAFETY: the validated, contiguous length tensor contains exactly batch INT64 values.
            unsafe { std::slice::from_raw_parts(lengths.data_ptr::<u8>(), plan.lengths_bytes) }
        };
        let read_lengths = || {
            lengths_bytes
                .chunks_exact(8)
                .map(|bytes| i64::from_ne_bytes(bytes.try_into().expect("eight-byte chunk")))
        };
        plan.validate_lengths(read_lengths())?;
        if plan.bytes == 0 {
            return Ok(());
        }
        let words = self.spec.words(input.dtype).ok_or_else(|| {
            EpError::KernelFailed(
                "ML Drift ReverseSequence exceeds the backend tensor size limit".into(),
            )
        })?;
        let lengths: Vec<i32> = read_lengths().map(|length| length as i32).collect();
        let mut graph = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift ReverseSequence cache lock is poisoned".into())
        })?;
        let mut error = [0; 1024];
        let device = match graph.as_ref() {
            Some((cached, device)) if *cached == words => device,
            _ => {
                let batch = plan.batch as i32;
                let time = plan.time as i32;
                let shape = [1, 1, batch * time, words];
                let shader = reverse_shader(batch, time, plan.batch_first);
                let handle = builder::word_shader(
                    &self.backend.builder_api,
                    [(c"input", shape), (c"lengths", [1, 1, batch, 1])],
                    shape,
                    &shader,
                )?;
                &graph
                    .insert((
                        words,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let stride = words as usize * size_of::<u32>();
        let padded_words = words as usize * self.spec.blocks;
        let source = input.data_ptr::<u8>();
        let destination = output.data_ptr_mut::<u8>();
        let mut input_stage = Vec::<u32>::new();
        let mut output_stage = Vec::<u32>::new();
        let align = stride == plan.block_bytes;
        let input_ptr = if align && source.cast::<u32>().is_aligned() {
            source.cast::<c_void>()
        } else {
            input_stage.resize(padded_words, 0);
            for block in 0..self.spec.blocks {
                // SAFETY: source blocks span the input and destination blocks have stride >= block_bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        source.add(block * plan.block_bytes),
                        input_stage.as_mut_ptr().cast::<u8>().add(block * stride),
                        plan.block_bytes,
                    )
                };
            }
            input_stage.as_ptr().cast()
        };
        let output_ptr = if align && destination.cast::<u32>().is_aligned() {
            destination.cast::<c_void>()
        } else {
            output_stage.resize(padded_words, 0);
            output_stage.as_mut_ptr().cast()
        };
        // SAFETY: each pointer covers its compiled tensor and the bindings live through the synchronous call.
        let status = unsafe {
            (device.backend.run)(
                device.handle.as_ptr(),
                [input_ptr, lengths.as_ptr().cast()].as_ptr(),
                [output_ptr].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute ReverseSequence", &error));
        }
        if !output_stage.is_empty() {
            for block in 0..self.spec.blocks {
                // SAFETY: copy the logical bytes of this output block, excluding trailing staging padding.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        output_stage.as_ptr().cast::<u8>().add(block * stride),
                        destination.add(block * plan.block_bytes),
                        plan.block_bytes,
                    )
                };
            }
        }
        Ok(())
    }
}

fn reverse_shader(batch: i32, time: i32, batch_first: bool) -> String {
    let (b, t, src) = if batch_first {
        (
            format!("block / {time}"),
            format!("block % {time}"),
            format!("b * {time} + src_time"),
        )
    } else {
        (
            format!("block % {batch}"),
            format!("block / {batch}"),
            format!("src_time * {batch} + b"),
        )
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int block = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (block >= args.output.Width() || slice >= args.output.Slices()) return;
  int b = {b};
  int t = {t};
  int length = args.lengths.Read(b, 0, 0).x;
  int src_time = t < length ? length - 1 - t : t;
  int src = {src};
  args.output.Write(args.input.Read(src, 0, slice), block, 0, slice);
}}
"#
    )
}
