use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum SelectOp {
    Equal = 0,
    Where = 1,
    Less = 2,
    LessOrEqual = 3,
    Greater = 4,
    GreaterOrEqual = 5,
    And = 6,
    Or = 7,
    Xor = 8,
    Not = 9,
    IsNaN = 10,
    IsInf = 11,
    IsPositiveInf = 12,
    IsNegativeInf = 13,
    IsNeitherInf = 14,
}

impl SelectOp {
    pub(super) fn for_node(node: &Node, opset: u64) -> Option<Self> {
        if !node.is_default_domain()
            || node.outputs.len() != 1
            || node.inputs.iter().any(Option::is_none)
            || (node.op_type != "IsInf" && !node.attributes.is_empty())
        {
            return None;
        }
        match (node.op_type.as_str(), node.inputs.len()) {
            ("Equal", 2) if opset >= 11 => Some(Self::Equal),
            ("Where", 3) if opset >= 9 => Some(Self::Where),
            ("Less", 2) if opset >= 7 => Some(Self::Less),
            ("LessOrEqual", 2) if opset >= 12 => Some(Self::LessOrEqual),
            ("Greater", 2) if opset >= 7 => Some(Self::Greater),
            ("GreaterOrEqual", 2) if opset >= 12 => Some(Self::GreaterOrEqual),
            ("And", 2) if opset >= 7 => Some(Self::And),
            ("Or", 2) if opset >= 7 => Some(Self::Or),
            ("Xor", 2) if opset >= 7 => Some(Self::Xor),
            ("Not", 1) if opset >= 1 => Some(Self::Not),
            ("IsNaN", 1) if opset >= 9 => Some(Self::IsNaN),
            ("IsInf", 1) if opset >= 10 => {
                if node
                    .attributes
                    .keys()
                    .any(|key| !matches!(key.as_str(), "detect_positive" | "detect_negative"))
                {
                    return None;
                }
                let flag = |name| match node.attr(name) {
                    None => Some(true),
                    Some(value) => match value.as_int()? {
                        0 => Some(false),
                        1 => Some(true),
                        _ => None,
                    },
                };
                Some(match (flag("detect_positive")?, flag("detect_negative")?) {
                    (true, true) => Self::IsInf,
                    (true, false) => Self::IsPositiveInf,
                    (false, true) => Self::IsNegativeInf,
                    (false, false) => Self::IsNeitherInf,
                })
            }
            _ => None,
        }
    }

    pub(super) fn inputs(self) -> &'static [DataType] {
        match self {
            Self::And | Self::Or | Self::Xor => &[DataType::Bool; 2],
            Self::Not => &[DataType::Bool],
            Self::IsNaN
            | Self::IsInf
            | Self::IsPositiveInf
            | Self::IsNegativeInf
            | Self::IsNeitherInf => &[DataType::Float32],
            Self::Equal | Self::Less | Self::LessOrEqual | Self::Greater | Self::GreaterOrEqual => {
                &[DataType::Float32; 2]
            }
            Self::Where => &[DataType::Bool, DataType::Float32, DataType::Float32],
        }
    }

    pub(super) fn accepts(self, inputs: &[DataType]) -> bool {
        if inputs == self.inputs() {
            return true;
        }
        match self {
            Self::Where => inputs == [DataType::Bool, DataType::Int32, DataType::Int32],
            Self::Equal | Self::Less | Self::LessOrEqual | Self::Greater | Self::GreaterOrEqual => {
                inputs == [DataType::Int32; 2]
            }
            _ => false,
        }
    }

    pub(super) fn output(self) -> DataType {
        match self {
            Self::Where => DataType::Float32,
            _ => DataType::Bool,
        }
    }
}

type SelectShape = (Vec<usize>, Vec<[i32; 4]>, [i32; 4]);

pub(super) fn select_shape(shapes: &[Vec<usize>]) -> Option<SelectShape> {
    let inputs = shapes
        .iter()
        .map(|shape| bhwc(shape))
        .collect::<Option<Vec<_>>>()?;
    let output = shapes.iter().try_fold(Vec::new(), |output, input| {
        onnx_runtime_ir::broadcast_shapes(&output, input).ok()
    })?;
    let dims = bhwc(&output)?;
    Some((output, inputs, dims))
}

pub(super) struct SelectKernel {
    pub(super) graph: std::sync::Mutex<Option<(bool, DeviceGraph)>>,
    pub(super) backend: Arc<Backend>,
    pub(super) select: SelectOp,
    pub(super) input_dims: Vec<[i32; 4]>,
    pub(super) output_dims: [i32; 4],
    pub(super) input_shapes: Vec<Vec<usize>>,
    pub(super) output_shape: Vec<usize>,
}

impl Kernel for SelectKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift comparison or selection needs one output".into(),
            ));
        };
        let dtypes: Vec<_> = inputs.iter().map(|input| input.dtype).collect();
        let integer = dtypes.contains(&DataType::Int32);
        let output_dtype = if integer && self.select == SelectOp::Where {
            DataType::Int32
        } else {
            self.select.output()
        };
        if !self.select.accepts(&dtypes)
            || inputs.len() != self.input_shapes.len()
            || inputs.iter().zip(&self.input_shapes).any(|(input, shape)| {
                input.shape != shape
                    || !input.is_contiguous()
                    || input.is_absent()
                    || !input.device.device_type.is_host_accessible()
            })
            || output.dtype != output_dtype
            || output.shape != self.output_shape
            || !output.is_contiguous()
            || output.is_absent()
            || !output.device.device_type.is_host_accessible()
        {
            return Err(EpError::KernelFailed(
                "ML Drift comparison or selection needs dense host tensors matching the compiled signature"
                    .into(),
            ));
        }
        let mut predicates = Vec::new();
        let mut source = Vec::with_capacity(inputs.len());
        for input in inputs {
            if input.dtype == DataType::Bool {
                let data = input.data_ptr::<u8>();
                if data.is_null() {
                    return Err(EpError::KernelFailed(
                        "ML Drift predicate input is null".into(),
                    ));
                }
                // SAFETY: this dense BOOL input contains one byte per element.
                let bytes =
                    unsafe { std::slice::from_raw_parts(data, input.shape.iter().product()) };
                let lanes: Vec<i32> = bytes.iter().map(|&value| i32::from(value != 0)).collect();
                source.push(lanes.as_ptr().cast::<c_void>());
                predicates.push(lanes);
            } else {
                let ptr = input.data_ptr::<f32>();
                if ptr.is_null() || !ptr.is_aligned() {
                    return Err(EpError::KernelFailed(
                        "ML Drift comparison or selection input is null or unaligned".into(),
                    ));
                }
                source.push(ptr.cast::<c_void>());
            }
        }
        let mut bool_lanes = Vec::new();
        let destination = if output_dtype == DataType::Bool {
            bool_lanes.resize(self.output_shape.iter().product(), 0i32);
            bool_lanes.as_mut_ptr().cast::<c_void>()
        } else {
            let ptr = output.data_ptr_mut::<f32>();
            if ptr.is_null() || !ptr.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift Where output is null or unaligned".into(),
                ));
            }
            ptr.cast::<c_void>()
        };
        let mut cache = self.graph.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift selection graph cache failed; recreate the session".into(),
            )
        })?;
        if cache.as_ref().is_none_or(|(kind, _)| *kind != integer) {
            let handle = select_shader::compile(
                &self.backend.builder_api,
                select_shader::Operation::Predicate(self.select, integer),
                &self.input_dims,
                self.output_dims,
            )?;
            *cache = Some((
                integer,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cache.as_ref().expect("selection graph was compiled");
        let mut error = [0; 1024];
        // SAFETY: all storage covers the compiled shapes and remains alive for this call.
        let status = unsafe { graph.handle.run(&source, &[destination], &mut error) };
        if status != 0 {
            return Err(diagnostic("execute comparison or selection", &error));
        }
        if output_dtype == DataType::Bool {
            let ptr = output.data_ptr_mut::<u8>();
            if ptr.is_null() {
                return Err(EpError::KernelFailed(
                    "ML Drift predicate output is null".into(),
                ));
            }
            // SAFETY: the dense BOOL output has one byte for every wire-format lane.
            let output_bytes = unsafe { std::slice::from_raw_parts_mut(ptr, bool_lanes.len()) };
            for (byte, lane) in output_bytes.iter_mut().zip(bool_lanes) {
                *byte = lane as u8;
            }
        }
        Ok(())
    }
}
