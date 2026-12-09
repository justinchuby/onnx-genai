use super::*;

pub(super) struct ArgReduction {
    input: [i32; 4],
    parameters: [i32; 4],
    output_shape: Vec<usize>,
}

impl ArgReduction {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let minimum = match node.op_type.as_str() {
            "ArgMax" => false,
            "ArgMin" => true,
            _ => return None,
        };
        let [shape] = shapes else { return None };
        if !node.is_default_domain()
            || opset == 0
            || node.inputs.len() != 1
            || node.inputs[0].is_none()
            || node.outputs.len() != 1
            || node.outputs[0].is_none()
        {
            return None;
        }
        let mut axis = 0;
        let mut keepdims = true;
        let mut last = false;
        for (name, value) in &node.attributes {
            let value = value.as_int()?;
            match (name.as_str(), value) {
                ("axis", axis_value) => axis = axis_value,
                ("keepdims", 0 | 1) => keepdims = value != 0,
                ("select_last_index", 0 | 1) if opset >= 12 => last = value != 0,
                _ => return None,
            }
        }
        let axis = onnx_runtime_ir::squeeze::normalize_axes(&[axis], shape.len()).ok()?[0];
        let input = bhwc(shape)?;
        let mut output_shape = shape.clone();
        if keepdims {
            output_shape[axis] = 1;
        } else {
            output_shape.remove(axis);
        }
        Some(Self {
            input,
            parameters: [
                (4 - shape.len() + axis) as i32,
                minimum.into(),
                last.into(),
                0,
            ],
            output_shape,
        })
    }

    pub(super) fn compile(
        self,
        backend: Arc<Backend>,
        input_shape: Vec<usize>,
    ) -> Result<Box<dyn Kernel>> {
        let mut builder = region::builder::Builder::new(&backend.builder_api)?;
        let input = builder.float_input(self.input)?;
        let [axis, minimum, last, _] = self.parameters;
        let indices = select_axis_index(
            &mut builder,
            input,
            self.input,
            axis as usize,
            minimum != 0,
            last != 0,
        )?;
        let handle = builder.finish(&[indices])?;
        Ok(Box::new(ArgKernel {
            graph: DeviceGraph { handle, backend },
            input_shape,
            output_shape: self.output_shape,
        }))
    }
}

struct ArgKernel {
    graph: DeviceGraph,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
}

impl Kernel for ArgKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift ArgMax and ArgMin require one input and one output".into(),
            ));
        };
        let source = input.data_ptr::<f32>();
        let destination = output.data_ptr_mut::<i64>();
        if input.dtype != DataType::Float32
            || input.shape != self.input_shape
            || !input.is_contiguous()
            || !input.device.device_type.is_host_accessible()
            || output.dtype != DataType::Int64
            || output.shape != self.output_shape
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || input.is_absent()
            || output.is_absent()
            || source.is_null()
            || !source.is_aligned()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift ArgMax or ArgMin requires dense host FP32 input {:?} and INT64 output {:?}",
                self.input_shape, self.output_shape,
            )));
        }

        let mut indices = vec![0i32; self.output_shape.iter().product()];
        let mut error = [0; 1024];
        // SAFETY: the buffers match the compiled FP32 and INT32 wire shapes,
        // and the backend does not retain either pointer.
        let status = unsafe {
            (self.graph.backend.run)(
                self.graph.handle.as_ptr(),
                [source.cast()].as_ptr(),
                [indices.as_mut_ptr().cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute ArgMax or ArgMin", &error));
        }
        // SAFETY: the checked output has one writable INT64 per index.
        let output = unsafe { std::slice::from_raw_parts_mut(destination, indices.len()) };
        for (slot, index) in output.iter_mut().zip(indices) {
            *slot = i64::from(index);
        }
        Ok(())
    }
}

const SELECT_AXIS_INDEX: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
  args.output::type indices;
  for (int lane = 0; lane < 4; ++lane) {
    int c = s * 4 + lane;
    indices[lane] = 0;
    if (c < args.output.Channels()) {
      float4 first = args.src.Read(x, y, s, b);
      float best = first[lane];
      for (int i = 1; i < args.length; ++i) {
        int src_b = args.axis == 0 ? i : b;
        int src_y = args.axis == 1 ? i : y;
        int src_x = args.axis == 2 ? i : x;
        int src_c = args.axis == 3 ? i : c;
        float4 packed_lanes = args.src.Read(src_x, src_y, src_c / 4, src_b);
        float candidate = packed_lanes[src_c % 4];
        bool better = args.minimum != 0 ? candidate < best : candidate > best;
        if (better || (args.last != 0 && candidate == best)) {
          best = candidate;
          indices[lane] = i;
        }
      }
    }
  }
  args.output.Write(indices, x, y, s, b);
}
"#;

pub(super) fn select_axis_index(
    builder: &mut region::builder::Builder<'_>,
    input: region::builder::Value,
    mut output: [i32; 4],
    axis: usize,
    minimum: bool,
    last: bool,
) -> Result<region::builder::Value> {
    let length = output[axis];
    output[axis] = 1;
    let source = SELECT_AXIS_INDEX
        .replace("args.length", &length.to_string())
        .replace("args.axis", &axis.to_string())
        .replace("args.minimum", &i32::from(minimum).to_string())
        .replace("args.last", &i32::from(last).to_string());
    builder.named_word_shader([(c"src", input)], output, None, &source)
}
