use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, checked_numel, compute_contiguous_strides,
    scatter::{ScatterReduction, validate_nd_index_type},
};

use super::{
    Backend, DeviceGraph, diagnostic, normalize_indices, region::builder::word_shader,
    words_per_element,
};

enum Indexing {
    Cache {
        batch: usize,
        prefix: usize,
        capacity: usize,
        sequence: usize,
        inner: usize,
        circular: bool,
    },
    Elements {
        axis: usize,
        update_steps: Vec<i64>,
    },
    Tuples {
        depth: usize,
        count: usize,
        slice_len: usize,
        opset: u64,
    },
}

pub(super) struct Scatter {
    name: &'static str,
    shapes: Vec<Vec<usize>>,
    counts: [i32; 2],
    data_steps: Vec<i64>,
    indexing: Indexing,
    reduction: ScatterReduction,
}

impl Scatter {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type == "TensorScatter" {
            return Self::parse_cache(node, opset, shapes);
        }
        let (name, minimum_opset, allowed_attributes): (_, _, &[_]) = match node.op_type.as_str() {
            "Scatter" => ("Scatter", 9, &["axis"]),
            "ScatterElements" => ("ScatterElements", 11, &["axis", "reduction"]),
            "ScatterND" => ("ScatterND", 11, &["reduction"]),
            _ => return None,
        };
        if !node.is_default_domain()
            || opset < minimum_opset
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|attr| !allowed_attributes.contains(&attr.as_str()))
        {
            return None;
        }
        let [data, indices, updates] = shapes else {
            return None;
        };
        let reduction = ScatterReduction::parse(node, opset).ok()?;
        if reduction == ScatterReduction::Mean {
            return None;
        }
        let indexing = if name != "ScatterND" {
            let raw_axis = match node.attr("axis") {
                Some(axis) => axis.as_int()?,
                None => 0,
            };
            let axis = onnx_runtime_ir::squeeze::normalize_axes(&[raw_axis], data.len()).ok()?[0];
            if indices != updates
                || indices.len() != data.len()
                || indices
                    .iter()
                    .zip(data)
                    .enumerate()
                    .any(|(d, (rows, bound))| d != axis && rows > bound)
                || data[axis] > i32::MAX as usize
            {
                return None;
            }
            Indexing::Elements {
                axis,
                update_steps: compute_contiguous_strides(updates).ok()?,
            }
        } else {
            let (&depth, prefix) = indices.split_last()?;
            if data.is_empty()
                || depth > data.len()
                || data[..depth]
                    .iter()
                    .any(|&extent| extent > i64::MAX as usize)
                || !updates
                    .iter()
                    .copied()
                    .eq(prefix.iter().chain(&data[depth..]).copied())
            {
                return None;
            }
            Indexing::Tuples {
                depth,
                count: checked_numel(prefix)?,
                slice_len: checked_numel(&data[depth..])?,
                opset,
            }
        };
        Self::with_indexing(name, shapes, data, updates, indexing, reduction)
    }

    fn parse_cache(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || opset < 24
            || !matches!(
                node.inputs.as_slice(),
                [Some(_), Some(_)] | [Some(_), Some(_), Some(_)]
            )
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|attr| !matches!(attr.as_str(), "axis" | "mode"))
        {
            return None;
        }
        let [data, update, write_indices @ ..] = shapes else {
            return None;
        };
        let raw_axis = match node.attr("axis") {
            Some(axis) => axis.as_int()?,
            None => -2,
        };
        let circular = match node.attr("mode") {
            None => false,
            Some(mode) => match mode.as_str()? {
                "linear" => false,
                "circular" => true,
                _ => return None,
            },
        };
        let axis = onnx_runtime_ir::squeeze::normalize_axes(&[raw_axis], data.len()).ok()?[0];
        if axis == 0
            || data.len() != update.len()
            || data[axis] == 0
            || update[axis] > data[axis]
            || data
                .iter()
                .zip(update)
                .enumerate()
                .any(|(dim, (a, b))| dim != axis && a != b)
            || !matches!(write_indices, [] | [_])
            || write_indices
                .first()
                .is_some_and(|indices| indices.as_slice() != [data[0]])
        {
            return None;
        }
        let indexing = Indexing::Cache {
            batch: data[0],
            prefix: checked_numel(&data[1..axis])?,
            capacity: data[axis],
            sequence: update[axis],
            inner: checked_numel(&data[axis + 1..])?,
            circular,
        };
        Self::with_indexing(
            "TensorScatter",
            shapes,
            data,
            update,
            indexing,
            ScatterReduction::None,
        )
    }

    fn with_indexing(
        name: &'static str,
        shapes: &[Vec<usize>],
        data: &[usize],
        updates: &[usize],
        indexing: Indexing,
        reduction: ScatterReduction,
    ) -> Option<Self> {
        let count = |shape: &[usize]| {
            i32::try_from(checked_numel(shape)?)
                .ok()
                .filter(|&n| n <= i32::MAX - 3)
        };
        Some(Self {
            name,
            shapes: shapes.to_vec(),
            counts: [count(data)?, count(updates)?],
            data_steps: compute_contiguous_strides(data).ok()?,
            indexing,
            reduction,
        })
    }

    fn word_counts(&self, dtype: DataType) -> Option<[i32; 2]> {
        let width = if self.reduction == ScatterReduction::None {
            words_per_element(dtype)?
        } else if dtype == DataType::Float32 {
            1
        } else {
            return None;
        };
        let [data, updates] = self.counts;
        let counts = [data.checked_mul(width)?, updates.checked_mul(width)?];
        counts
            .iter()
            .all(|&count| count <= i32::MAX - 3)
            .then_some(counts)
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        if matches!(self.indexing, Indexing::Cache { .. }) {
            return matches!(dtypes, [data, update] | [data, update, DataType::Int64]
                if data == update && self.word_counts(*data).is_some());
        }
        if let Indexing::Tuples { opset, .. } = self.indexing
            && dtypes
                .get(1)
                .is_none_or(|&dtype| validate_nd_index_type("ScatterND", opset, dtype).is_err())
        {
            return false;
        }
        matches!(dtypes, [data, DataType::Int32 | DataType::Int64, updates]
            if data == updates && self.word_counts(*data).is_some())
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(ScatterKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct ScatterKernel {
    spec: Scatter,
    backend: Arc<Backend>,
    graph: Mutex<Option<(i32, DeviceGraph)>>,
}

impl Kernel for ScatterKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let failure =
            |reason: &str| EpError::KernelFailed(format!("ML Drift {}: {reason}", self.spec.name));
        let [output] = outputs else {
            return Err(failure("expected one output"));
        };
        let (data, updates, indices) = match (&self.spec.indexing, inputs) {
            (Indexing::Cache { .. }, [data, updates]) => (data, updates, None),
            (Indexing::Cache { .. }, [data, updates, indices]) => (data, updates, Some(indices)),
            (_, [data, indices, updates]) => (data, updates, Some(indices)),
            _ => {
                return Err(failure(
                    "input count does not match the compiled index operation",
                ));
            }
        };
        let mut dtypes = [DataType::Undefined; 3];
        for (slot, input) in dtypes.iter_mut().zip(inputs) {
            *slot = input.dtype;
        }
        if inputs.len() != self.spec.shapes.len()
            || !self.spec.supports(&dtypes[..inputs.len()])
            || inputs.iter().zip(&self.spec.shapes).any(|(input, shape)| {
                input.shape != shape
                    || input.is_absent()
                    || !input.is_contiguous()
                    || !input.device.device_type.is_host_accessible()
            })
            || output.shape != data.shape
            || output.dtype != data.dtype
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.is_absent()
        {
            return Err(failure(
                "expected dense host tensors matching compiled shapes and supported dtypes",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        let [count, update_count] = self
            .spec
            .word_counts(data.dtype)
            .ok_or_else(|| failure("tensor exceeds the backend word capacity"))?;
        let width = words_per_element(data.dtype)
            .ok_or_else(|| failure("unsupported data width"))? as usize;
        let mut heads = vec![-1i32; count as usize];
        let mut next = vec![-1i32; update_count.max(1) as usize];
        let mut link_update = |target, update| {
            for word in 0..width {
                let destination = target * width + word;
                let source = update * width + word;
                next[source] = std::mem::replace(&mut heads[destination], source as i32);
            }
        };
        // Push updates in reverse so each reduction walks them in source order.
        match &self.spec.indexing {
            Indexing::Cache {
                batch,
                prefix,
                capacity,
                sequence,
                inner,
                circular,
            } if update_count != 0 => {
                for row in 0..*batch {
                    let start = indices.map_or(0, |view| {
                        // SAFETY: the validated INT64 vector has one entry per batch row.
                        unsafe { view.data_ptr::<i64>().add(row).read_unaligned() }
                    });
                    let start = u64::try_from(start).map_err(|_| {
                        failure(&format!("write_indices[{row}]={start} must be nonnegative"))
                    })?;
                    let start = if *circular {
                        (start % *capacity as u64) as usize
                    } else if start > (*capacity - *sequence) as u64 {
                        return Err(failure(&format!(
                            "write_indices[{row}]={start} with update length {sequence} exceeds linear cache capacity {capacity}; use a smaller index or circular mode"
                        )));
                    } else {
                        start as usize
                    };
                    for group in row * prefix..(row + 1) * prefix {
                        for step in 0..*sequence {
                            let position = (start + step) % capacity;
                            let source = (group * sequence + step) * inner;
                            let destination = (group * capacity + position) * inner;
                            for offset in 0..*inner {
                                link_update(destination + offset, source + offset);
                            }
                        }
                    }
                }
            }
            Indexing::Cache { .. } => {}
            Indexing::Elements { axis, update_steps } if update_count != 0 => {
                let selected = normalize_indices(
                    indices.ok_or_else(|| failure("missing element indices"))?,
                    data.shape[*axis] as i32,
                )
                .map_err(|err| failure(&err.to_string()))?;
                for (linear, &index) in selected.iter().enumerate().rev() {
                    let mut remaining = linear as i64;
                    let mut target = 0;
                    for (dim, (&src_step, &dst_step)) in
                        update_steps.iter().zip(&self.spec.data_steps).enumerate()
                    {
                        let coord = remaining / src_step;
                        remaining %= src_step;
                        target += (if dim == *axis {
                            i64::from(index)
                        } else {
                            coord
                        }) * dst_step;
                    }
                    link_update(target as usize, linear);
                }
            }
            Indexing::Elements { .. } => {}
            Indexing::Tuples {
                depth,
                count,
                slice_len,
                ..
            } => {
                let indices = indices.ok_or_else(|| failure("missing tuple indices"))?;
                let read = |index| {
                    // SAFETY: indices is a validated dense tensor and each index lies within its tuple.
                    unsafe {
                        if indices.dtype == DataType::Int64 {
                            indices.data_ptr::<i64>().add(index).read_unaligned()
                        } else {
                            i64::from(indices.data_ptr::<i32>().add(index).read_unaligned())
                        }
                    }
                };
                for tuple in (0..*count).rev() {
                    let mut target = 0;
                    for axis in 0..*depth {
                        let raw = read(tuple * depth + axis);
                        let bound = data.shape[axis] as i64;
                        let coord = if raw < 0 { raw + bound } else { raw };
                        if coord < 0 || coord >= bound {
                            return Err(failure(&format!(
                                "index {raw} in tuple {tuple} at axis {axis} is outside [{}, {bound})",
                                -bound
                            )));
                        }
                        target += coord * self.spec.data_steps[axis];
                    }
                    for offset in 0..*slice_len {
                        let linear = tuple * slice_len + offset;
                        link_update(target as usize + offset, linear);
                    }
                }
            }
        }
        if count == 0 {
            return Ok(());
        }
        let mut graph = self
            .graph
            .lock()
            .map_err(|_| failure("graph cache lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match graph.as_ref() {
            Some((cached_count, graph)) if *cached_count == count => graph,
            _ => {
                let shape = [1, 1, 1, count];
                let updates = [1, 1, 1, update_count.max(1)];
                let source = scatter_source(self.spec.reduction)?;
                let handle = word_shader(
                    &self.backend.builder_api,
                    [
                        (c"data", shape),
                        (c"values", updates),
                        (c"heads", shape),
                        (c"next", updates),
                    ],
                    shape,
                    &source,
                )?;
                &graph
                    .insert((
                        count,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let dummy = 0u32;
        let update = if update_count == 0 {
            &dummy
        } else {
            updates.data_ptr::<u32>()
        };
        // SAFETY: all source arrays and the output match the graph's validated shape.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [
                    data.data_ptr::<u32>().cast(),
                    update.cast(),
                    heads.as_ptr().cast(),
                    next.as_ptr().cast(),
                ]
                .as_ptr(),
                [output.data_ptr_mut::<u32>().cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic(&format!("execute {}", self.spec.name), &error));
        }
        Ok(())
    }
}

fn scatter_source(reduction: ScatterReduction) -> Result<String> {
    let mut source = START.to_owned();
    match reduction {
        ScatterReduction::None => source.push_str("        bits = update;\n"),
        ScatterReduction::Add | ScatterReduction::Mul => {
            let arithmetic = if reduction == ScatterReduction::Add {
                '+'
            } else {
                '*'
            };
            source.push_str(&format!(
                "        float value = ucl::Reinterpret<int, float>(bits) {arithmetic} ucl::Reinterpret<int, float>(update);\n        bits = ucl::Reinterpret<float, int>(value);\n"
            ));
        }
        ScatterReduction::Max | ScatterReduction::Min => {
            source.push_str(COMPARE);
            let comparison = if reduction == ScatterReduction::Max {
                '>'
            } else {
                '<'
            };
            source.push_str(&format!(
                "          if (right {comparison} left) {{ bits = update; }}\n        }}\n"
            ));
        }
        ScatterReduction::Mean => {
            return Err(EpError::KernelFailed(
                "ML Drift scatter does not support mean reduction".into(),
            ));
        }
    }
    source.push_str(END);
    Ok(source)
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 result = args.data.Read(0, 0, slice);
  int4 starts = args.heads.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    if (slice * 4 + lane < args.output.Channels()) {
      int index = starts[lane];
      int bits = result[lane];
      while (index >= 0) {
        int4 packed_lanes = args.values.Read(0, 0, index / 4);
        int update = packed_lanes[index % 4];
"#;

const COMPARE: &str = r#"
        uint a = ucl::Reinterpret<int, uint>(bits);
        uint b = ucl::Reinterpret<int, uint>(update);
        if ((a & 0x7fffffffu) > 0x7f800000u || (b & 0x7fffffffu) > 0x7f800000u) {
          bits = 2143289344;
        } else {
          float left = ucl::Reinterpret<int, float>(bits);
          float right = ucl::Reinterpret<int, float>(update);
"#;

const END: &str = r#"
        int4 links = args.next.Read(0, 0, index / 4);
        index = links[index % 4];
      }
      result[lane] = bits;
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
