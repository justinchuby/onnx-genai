use super::*;
use nxrt_ep_ops::host_predicates::{BoolBinOp, CmpOp, HostPredicate};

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
            || node.outputs().len() != 1
            || node.inputs().iter().any(Option::is_none)
            || (node.op_type != "IsInf" && !node.attributes.is_empty())
        {
            return None;
        }
        match (node.op_type.as_str(), node.inputs().len()) {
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

    pub(super) fn supports_types(self, types: &[DataType]) -> bool {
        types == self.inputs()
            || (cfg!(target_endian = "little")
                && match self {
                    Self::Where => matches!(
                        types,
                        [DataType::Bool, DataType::Int64, DataType::Int64]
                            | [DataType::Bool, DataType::Int32, DataType::Int32]
                    ),
                    Self::Equal
                    | Self::Less
                    | Self::LessOrEqual
                    | Self::Greater
                    | Self::GreaterOrEqual => matches!(
                        types,
                        [DataType::Int64, DataType::Int64] | [DataType::Int32, DataType::Int32]
                    ),
                    _ => false,
                })
    }

    pub(super) fn supports(self, shapes: &[Shape], types: &[DataType]) -> bool {
        self.supports_types(types)
            && shapes.len() == types.len()
            && shapes.iter().all(|shape| shape.len() <= 4)
            && shapes.iter().enumerate().all(|(index, left)| {
                shapes[index + 1..].iter().all(|right| {
                    left.iter().rev().zip(right.iter().rev()).all(|(a, b)| {
                        a.as_static()
                            .zip(b.as_static())
                            .is_none_or(|(a, b)| a == b || a == 1 || b == 1)
                    })
                })
            })
    }

    pub(super) fn output(self) -> DataType {
        match self {
            Self::Where => DataType::Float32,
            _ => DataType::Bool,
        }
    }

    fn host_operation(self) -> HostPredicate {
        match self {
            Self::Equal => HostPredicate::Compare(CmpOp::Eq),
            Self::Where => HostPredicate::Where,
            Self::Less => HostPredicate::Compare(CmpOp::Lt),
            Self::LessOrEqual => HostPredicate::Compare(CmpOp::Le),
            Self::Greater => HostPredicate::Compare(CmpOp::Gt),
            Self::GreaterOrEqual => HostPredicate::Compare(CmpOp::Ge),
            Self::And => HostPredicate::Bool(BoolBinOp::And),
            Self::Or => HostPredicate::Bool(BoolBinOp::Or),
            Self::Xor => HostPredicate::Bool(BoolBinOp::Xor),
            Self::Not => HostPredicate::Not,
            Self::IsNaN => HostPredicate::IsNan,
            Self::IsInf => HostPredicate::IsInf {
                positive: true,
                negative: true,
            },
            Self::IsPositiveInf => HostPredicate::IsInf {
                positive: true,
                negative: false,
            },
            Self::IsNegativeInf => HostPredicate::IsInf {
                positive: false,
                negative: true,
            },
            Self::IsNeitherInf => HostPredicate::IsInf {
                positive: false,
                negative: false,
            },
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
        nxrt_ir::broadcast_shapes(&output, input).ok()
    })?;
    let dims = bhwc(&output)?;
    Some((output, inputs, dims))
}

pub(super) struct SelectKernel {
    pub(super) graph: DeviceGraph,
    input_dtypes: Vec<DataType>,
    output_dtype: DataType,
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
        if inputs.len() != self.input_shapes.len()
            || inputs
                .iter()
                .zip(&self.input_shapes)
                .zip(&self.input_dtypes)
                .any(|((input, shape), dtype)| {
                    input.shape != shape
                        || input.dtype != *dtype
                        || !input.is_contiguous()
                        || input.is_absent()
                        || !input.device.device_type.is_host_accessible()
                })
            || output.dtype != self.output_dtype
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
        for (input, dtype) in inputs.iter().zip(&self.input_dtypes) {
            if *dtype == DataType::Bool {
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
                let ptr = input.data_ptr::<u32>();
                if ptr.is_null() || !ptr.is_aligned() {
                    return Err(EpError::KernelFailed(
                        "ML Drift comparison or selection input is null or unaligned".into(),
                    ));
                }
                source.push(ptr.cast::<c_void>());
            }
        }
        let mut bool_lanes = Vec::new();
        let destination = if self.output_dtype == DataType::Bool {
            bool_lanes.resize(self.output_shape.iter().product(), 0i32);
            bool_lanes.as_mut_ptr().cast::<c_void>()
        } else {
            let ptr = output.data_ptr_mut::<u32>();
            if ptr.is_null() || !ptr.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift Where output is null or unaligned".into(),
                ));
            }
            ptr.cast::<c_void>()
        };
        let mut error = [0; 1024];
        // SAFETY: all storage covers the compiled shapes and remains alive for this call.
        let status = unsafe { self.graph.handle.run(&source, &[destination], &mut error) };
        if status != 0 {
            return Err(diagnostic("execute comparison or selection", &error));
        }
        if self.output_dtype == DataType::Bool {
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

pub(super) fn prepare(select: SelectOp, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(DynamicSelect {
        select,
        backend,
        compiled: Mutex::new(None),
    })
}

struct DynamicSelect {
    select: SelectOp,
    backend: Arc<Backend>,
    compiled: Mutex<Option<SelectKernel>>,
}

impl Kernel for DynamicSelect {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift comparison or Where needs one output".into(),
            ));
        };
        let types: Vec<_> = inputs.iter().map(|input| input.dtype).collect();
        if !self.select.supports_types(&types) {
            return Err(EpError::KernelFailed(format!(
                "ML Drift comparison or Where received unsupported input dtypes {types:?}; bind operands supported by this provider"
            )));
        }
        // Metadata results already reside on Host. Avoid a shader for a
        // small nonempty result while keeping zero-size and GPU routes intact.
        const MAX_HOST_SCALAR_ELEMENTS: usize = 64;
        if output
            .checked_numel()
            .is_some_and(|elements| (1..=MAX_HOST_SCALAR_ELEMENTS).contains(&elements))
        {
            return self.select.host_operation().execute(inputs, output);
        }
        let dtype = if self.select == SelectOp::Where {
            types.get(1).copied().unwrap_or(DataType::Undefined)
        } else {
            self.select.output()
        };
        let shape = inputs
            .iter()
            .try_fold(Vec::new(), |shape, input| {
                nxrt_ir::broadcast_shapes(&shape, input.shape)
            })
            .map_err(|error| {
                EpError::KernelFailed(format!("ML Drift comparison or Where: {error}"))
            })?;
        if output.dtype != dtype
            || output.shape != shape
            || output.is_absent()
            || inputs.iter().any(TensorView::is_absent)
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift comparison or Where requires supported inputs and output {dtype:?} {shape:?}"
            )));
        }
        if shape.contains(&0) {
            return Ok(());
        }
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift comparison or Where specialization lock is poisoned".into(),
            )
        })?;
        if let Some(kernel) = compiled.as_ref().filter(|kernel| {
            kernel.input_dtypes == types
                && kernel
                    .input_shapes
                    .iter()
                    .map(Vec::as_slice)
                    .eq(inputs.iter().map(|input| input.shape))
        }) {
            return kernel.execute(inputs, outputs);
        }
        let input_shapes = inputs
            .iter()
            .map(|input| input.shape.to_vec())
            .collect::<Vec<_>>();
        let (_, dims, output_dims) = select_shape(&input_shapes).ok_or_else(|| {
            EpError::KernelFailed(format!("ML Drift cannot broadcast {input_shapes:?}"))
        })?;
        let function = if types.contains(&DataType::Int64) {
            select_shader::Operation::Int64Predicate(self.select)
        } else {
            select_shader::Operation::Predicate(self.select, types.contains(&DataType::Int32))
        };
        let handle =
            select_shader::compile(&self.backend.builder_api, function, &dims, output_dims)?;
        compiled
            .insert(SelectKernel {
                graph: DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
                input_dtypes: types,
                output_dtype: dtype,
                input_shapes,
                output_shape: shape,
            })
            .execute(inputs, outputs)
    }
}
