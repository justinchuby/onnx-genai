use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, checked_numel};

use super::{Backend, DeviceGraph, diagnostic, region::builder};

/// Compile the bit-preserving row copy shared by Compress, Gather and GatherND.
pub(super) fn compile_indexed_copy(
    api: &builder::Api,
    [outer, rows, inner, selected]: [i32; 4],
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    const SOURCE: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int outer = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || outer >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  int selected = args.indices.Read(row, 0, 0).x;
  int4 words = args.input.Read(selected, outer, slice);
  args.output.Write(words, row, outer, slice);
}
"#;
    builder::word_shader(
        api,
        [
            (c"input", [1, outer, rows, inner]),
            (c"indices", [1, 1, selected, 1]),
        ],
        [1, outer, selected, inner],
        SOURCE,
    )
}

pub(super) struct Compress {
    input: Vec<usize>,
    condition: usize,
    shape: Vec<usize>,
    axis: usize,
    outer: usize,
    rows: usize,
    inner: usize,
}

impl Compress {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "Compress"
            || opset < 9
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node.attributes.keys().any(|key| key != "axis")
        {
            return None;
        }
        let [input, condition_shape] = shapes else {
            return None;
        };
        let [condition] = condition_shape.as_slice() else {
            return None;
        };
        let (shape, axis) = match node.attr("axis") {
            Some(axis) => (
                input.clone(),
                onnx_runtime_ir::squeeze::normalize_axes(&[axis.as_int()?], input.len()).ok()?[0],
            ),
            None => (vec![checked_numel(input)?], 0),
        };
        let outer = checked_numel(&shape[..axis])?;
        let rows = shape[axis];
        let inner = checked_numel(&shape[axis + 1..])?;
        (outer.max(rows).max(inner) <= (i32::MAX - 3) as usize).then_some(Self {
            input: input.clone(),
            condition: *condition,
            shape,
            axis,
            outer,
            rows,
            inner,
        })
    }

    fn word_width(&self, dtype: DataType) -> Option<usize> {
        if dtype == DataType::Undefined || dtype == DataType::String {
            return None;
        }
        let word_width = match dtype.bit_size() {
            32 => 1,
            64 => 2,
            128 => 4,
            _ => return None,
        };
        let inner = self.inner.checked_mul(word_width)?;
        let words = inner.checked_mul(self.outer)?.checked_mul(self.rows)?;
        (inner.max(words) <= (i32::MAX - 3) as usize).then_some(inner)
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(dtypes, [dtype, DataType::Bool] if self.word_width(*dtype).is_some())
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(CompressKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct CompressKernel {
    spec: Compress,
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 4], DeviceGraph)>>,
}

impl Kernel for CompressKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let error = |reason: &str| EpError::KernelFailed(format!("ML Drift Compress: {reason}"));
        let ([data, condition], [output]) = (inputs, outputs) else {
            return Err(error("expected data, condition, and one output"));
        };
        let Some(inner_words) = self.spec.word_width(data.dtype) else {
            return Err(error(
                "data must use a supported whole-word dtype and representable shape",
            ));
        };
        if data.shape != self.spec.input
            || condition.shape != [self.spec.condition]
            || condition.dtype != DataType::Bool
            || output.dtype != data.dtype
            || [data, condition].iter().any(|input| {
                !input.is_contiguous() || !input.device.device_type.is_host_accessible()
            })
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.is_absent()
        {
            return Err(error(
                "expected dense host data, a Bool vector and output matching the compiled inputs",
            ));
        }
        data.validate()?;
        condition.validate()?;
        output.validate()?;
        let overlap = self.spec.condition.min(self.spec.rows);
        let selected = if overlap == 0 {
            Vec::new()
        } else {
            // SAFETY: the validated one-dimensional BOOL input spans overlap bytes.
            let bytes = unsafe { std::slice::from_raw_parts(condition.data_ptr::<u8>(), overlap) };
            bytes
                .iter()
                .enumerate()
                .filter_map(|(i, &flag)| (flag != 0).then_some(i as i32))
                .collect::<Vec<_>>()
        };
        let mut shape = self.spec.shape.clone();
        shape[self.spec.axis] = selected.len();
        if output.shape != shape {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Compress expected output shape {shape:?}, got {:?}",
                output.shape
            )));
        }
        if shape.contains(&0) {
            return Ok(());
        }
        let geometry = [
            self.spec.outer as i32,
            self.spec.rows as i32,
            inner_words as i32,
            selected.len() as i32,
        ];
        let source = data.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<u32>();
        if !source.is_aligned() || !destination.is_aligned() {
            return Err(error("data and output must be word-aligned"));
        }
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| error("graph cache lock is poisoned"))?;
        let mut message = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                let handle = compile_indexed_copy(&self.backend.builder_api, geometry)?;
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: the live, dense buffers match their compiled word counts.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [source.cast(), selected.as_ptr().cast()].as_ptr(),
                [destination.cast()].as_ptr(),
                message.as_mut_ptr(),
                message.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Compress", &message));
        }
        Ok(())
    }
}
