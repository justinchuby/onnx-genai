//! Runtime Slice bounds specialize a cached ML Drift graph.

use super::{Backend, DeviceGraph, bhwc, diagnostic, region::builder};
use onnx_runtime_ep_api::slice::{SliceAxisPlan, slice_axes_steps, slice_plan};
use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};
use std::sync::{Arc, Mutex};

pub(super) fn is_slice(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "Slice"
        && opset >= 10
        && matches!(node.inputs(), [Some(_), Some(_), Some(_), ..])
        && node.inputs().len() <= 5
        && node.outputs().len() == 1
        && node.attributes.is_empty()
}

fn parameter_count(node: &Node, rank: usize, shapes: &[Shape]) -> Option<usize> {
    let [data, starts, ends, optional @ ..] = shapes else {
        return None;
    };
    let [count] = starts.as_slice() else {
        return None;
    };
    let count = count.as_static()?;
    if shapes.len() != node.inputs().len()
        || data.len() != rank
        || !(1..=4).contains(&rank)
        || count > rank
        || starts != ends
        || node.inputs()[3..]
            .iter()
            .zip(optional)
            .any(|(slot, shape)| slot.is_some() && shape != starts)
    {
        return None;
    }
    Some(count)
}

pub(super) fn supports(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let Some(data) = shapes.first() else {
        return false;
    };
    parameter_count(node, data.len(), shapes).is_some()
        && super::checked_dims(
            &data
                .iter()
                .filter_map(|dim| dim.as_static())
                .filter(|&extent| extent != 0)
                .collect::<Vec<_>>(),
        )
        .is_some()
        && dtypes.len() == node.inputs().len()
        && (dtypes[0] == DataType::Float32
            || (cfg!(target_endian = "little") && dtypes[0] == DataType::Int64))
        && node.inputs()[1..]
            .iter()
            .zip(&dtypes[1..])
            .all(|(slot, &kind)| slot.is_none() || kind == DataType::Int64)
}

fn bounds<'a>(input: &TensorView<'a>, len: usize, label: &str) -> Result<&'a [i64]> {
    let data = input.data_ptr::<i64>();
    if input.dtype != DataType::Int64
        || input.shape != [len]
        || !input.device.device_type.is_host_accessible()
        || !input.is_contiguous()
        || input.is_absent()
        || (len != 0 && (data.is_null() || !data.is_aligned()))
    {
        return Err(EpError::KernelFailed(format!(
            "ML Drift Slice {label} requires a dense host INT64 vector of length {len}"
        )));
    }
    input.validate()?;
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: The validated contiguous INT64 view provides exactly len elements.
    Ok(unsafe { std::slice::from_raw_parts(data, len) })
}

pub(super) struct SliceKernel {
    backend: Arc<Backend>,
    count: usize,
    compiled: Mutex<Option<CompiledSlice>>,
}

struct CompiledSlice {
    plan: Vec<SliceAxisPlan>,
    input: Vec<usize>,
    dtype: DataType,
    graph: DeviceGraph,
}

impl SliceKernel {
    pub(super) fn new(node: &Node, shapes: &[Vec<usize>], backend: Arc<Backend>) -> Result<Self> {
        let symbolic = shapes
            .iter()
            .map(|shape| onnx_runtime_ir::static_shape(shape.iter().copied()))
            .collect::<Vec<_>>();
        let count = parameter_count(node, shapes.first().map_or(0, Vec::len), &symbolic)
            .ok_or_else(|| {
                EpError::KernelFailed(format!("ML Drift Slice cannot use input shapes {shapes:?}"))
            })?;
        Ok(Self {
            backend,
            count,
            compiled: Mutex::new(None),
        })
    }
}

impl SliceKernel {
    fn plan(&self, inputs: &[TensorView<'_>]) -> Result<Vec<SliceAxisPlan>> {
        let [source, starts, ends, optional @ ..] = inputs else {
            return Err(EpError::KernelFailed(
                "ML Drift Slice requires data, starts, and ends".into(),
            ));
        };
        let starts = bounds(starts, self.count, "starts")?;
        let ends = bounds(ends, self.count, "ends")?;
        let read_optional = |position: usize, label: &str| {
            optional
                .get(position)
                .filter(|view| !view.is_absent())
                .map(|view| bounds(view, self.count, label))
                .transpose()
        };
        let (axes, steps) = slice_axes_steps(
            self.count,
            read_optional(0, "axes")?,
            read_optional(1, "steps")?,
        );
        let input_shape = source.shape;
        if !(1..=4).contains(&input_shape.len()) {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Slice requires rank 1–4 data, got {input_shape:?}"
            )));
        }
        slice_plan(input_shape, starts, ends, &axes, &steps)
    }
}

fn contiguous_start(input: &[usize], output: &[usize], plan: &[SliceAxisPlan]) -> Option<usize> {
    if input.len() != plan.len() || output.len() != plan.len() || output.contains(&0) {
        return None;
    }
    let mut offset = 0usize;
    let mut source_stride = 1usize;
    let mut output_stride = 1usize;
    for ((&extent, &count), axis) in input.iter().zip(output).zip(plan).rev() {
        if count != axis.count || (count > 1 && (axis.step != 1 || source_stride != output_stride))
        {
            return None;
        }
        let start = usize::try_from(axis.start).ok()?;
        offset = offset.checked_add(start.checked_mul(source_stride)?)?;
        source_stride = source_stride.checked_mul(extent)?;
        output_stride = output_stride.checked_mul(count)?;
    }
    Some(offset)
}

impl Kernel for SliceKernel {
    fn forwarded_input(
        &self,
        inputs: &[TensorView<'_>],
        output_shape: &[usize],
    ) -> Option<(usize, usize)> {
        let source = inputs.first()?;
        if source.is_absent()
            || !source.is_contiguous()
            || !source.device.is_host_accessible()
            || !matches!(source.dtype, DataType::Float32 | DataType::Int64)
        {
            return None;
        }
        source.validate().ok()?;
        let plan = self.plan(inputs).ok()?;
        let offset = contiguous_start(source.shape, output_shape, &plan)?
            .checked_mul(source.dtype.byte_size())?;
        Some((0, offset))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let plan = self.plan(inputs)?;
        let source = &inputs[0];
        let input_shape = source.shape;
        let output_shape: Vec<_> = plan.iter().map(|axis| axis.count).collect();

        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift Slice requires one output".into(),
            ));
        };
        if !matches!(source.dtype, DataType::Float32 | DataType::Int64)
            || source.is_absent()
            || !source.is_contiguous()
            || !source.device.device_type.is_host_accessible()
            || output.dtype != source.dtype
            || output.shape != output_shape
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Slice expected dense {:?} input {input_shape:?} and output {output_shape:?}",
                source.dtype
            )));
        }
        if output_shape.contains(&0) {
            return Ok(());
        }
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift Slice graph lock was poisoned".into()))?;
        if cache.as_ref().is_none_or(|cached| {
            cached.plan != plan || cached.input != input_shape || cached.dtype != source.dtype
        }) {
            *cache = Some(CompiledSlice {
                graph: DeviceGraph {
                    handle: if source.dtype == DataType::Int64 {
                        compile_int64(&self.backend, input_shape, &output_shape, &plan)?
                    } else {
                        compile_float(&self.backend, input_shape, &plan)?
                    },
                    backend: Arc::clone(&self.backend),
                },
                plan,
                input: input_shape.to_vec(),
                dtype: source.dtype,
            });
        }
        let compiled = cache
            .as_ref()
            .expect("Slice graph compiled for the validated operands");
        source.validate()?;
        output.validate()?;
        let src = source.data_ptr::<u32>();
        let dst = output.data_ptr_mut::<u32>();
        if src.is_null() || !src.is_aligned() || dst.is_null() || !dst.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift Slice needs aligned input and output words".into(),
            ));
        }
        let mut error = [0; 1024];
        // SAFETY: validated spans match the compiled graph and outlive the run.
        let status = unsafe {
            compiled
                .graph
                .handle
                .run(&[src.cast()], &[dst.cast()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute Slice", &error));
        }
        Ok(())
    }
}

fn compile_float(
    backend: &Backend,
    input_shape: &[usize],
    plan: &[SliceAxisPlan],
) -> Result<crate::drift::HostExecutable> {
    let mut starts = [0; 4];
    let mut steps = [1; 4];
    let mut counts = [1; 4];
    let padding = 4 - plan.len();
    for (axis, facts) in plan.iter().enumerate() {
        starts[axis + padding] = facts.start as i32;
        counts[axis + padding] = facts.count as i32;
        // A singleton never uses its step. For two or more elements,
        // every step fits inside the admitted source dimension.
        steps[axis + padding] = if facts.count == 1 {
            1
        } else {
            facts.step as i32
        };
    }
    let input_dims = bhwc(input_shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "ML Drift Slice input shape {input_shape:?} exceeds the device geometry"
        ))
    })?;
    builder::slice(&backend.builder_api, input_dims, starts, steps, counts)
}

fn compile_int64(
    backend: &Backend,
    input: &[usize],
    output: &[usize],
    plan: &[SliceAxisPlan],
) -> Result<crate::drift::HostExecutable> {
    use std::fmt::Write;

    let invalid = || {
        EpError::KernelFailed(format!(
            "ML Drift INT64 Slice cannot bind {input:?} → {output:?}: word geometry exceeds the device range"
        ))
    };
    let words = |shape| {
        onnx_runtime_ir::checked_numel(shape)
            .and_then(|n| n.checked_mul(2))
            .filter(|&n| n <= (i32::MAX - 3) as usize && n != 0)
            .ok_or_else(invalid)
    };
    let input_words = words(input)?;
    let output_words = words(output)?;
    let grid = builder::word_grid(output_words);
    let [gx, gy, _] = grid;
    let mut shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int slice = (ucl::GetGlobalId<2>() * {gy} + ucl::GetGlobalId<1>()) * {gx} + ucl::GetGlobalId<0>();
  if (slice >= args.output.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; lane += 2) {{
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) break;
    int coord = word / 2;
    int source = 0;
"#
    );
    let strides = onnx_runtime_ir::compute_contiguous_strides(input).map_err(|_| invalid())?;
    for (facts, stride) in plan.iter().zip(strides).rev() {
        let start = facts.start;
        let count = facts.count;
        let step = if count == 1 { 1 } else { facts.step };
        writeln!(
            shader,
            "    source += ({start} + (coord % {count}) * ({step})) * {stride}; coord /= {count};"
        )
        .unwrap();
    }
    shader.push_str(
        r#"
    int src = source * 2;
    int4 packed_word = args.source.Read(0, 0, src / 4);
    result[lane] = packed_word[src % 4];
    result[lane + 1] = packed_word[src % 4 + 1];
  }
  args.output.Write(result, 0, 0, slice);
}
"#,
    );
    builder::word_shader_grid(
        &backend.builder_api,
        [(c"source", [1, 1, 1, input_words as i32])],
        [1, 1, 1, output_words as i32],
        Some(grid),
        &shader,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_dense_slice_ranges_can_forward_storage() {
        let single_row = slice_plan(&[3, 4], &[2, 1], &[3, 4], &[0, 1], &[1, 1]).unwrap();
        assert_eq!(contiguous_start(&[3, 4], &[1, 3], &single_row), Some(9));
        let full_rows = slice_plan(&[3, 4], &[1], &[3], &[0], &[1]).unwrap();
        assert_eq!(contiguous_start(&[3, 4], &[2, 4], &full_rows), Some(4));
        let partial_rows = slice_plan(&[3, 4], &[1], &[3], &[1], &[1]).unwrap();
        assert_eq!(contiguous_start(&[3, 4], &[3, 2], &partial_rows), None);
        let reverse = slice_plan(&[4], &[3], &[0], &[0], &[-1]).unwrap();
        assert_eq!(contiguous_start(&[4], &[3], &reverse), None);
    }
}
