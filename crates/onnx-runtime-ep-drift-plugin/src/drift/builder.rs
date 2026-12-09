use std::{ffi::CStr, rc::Rc};

use super::{Device, Owned, Result, call, entry, ffi, invalid};

impl Device {
    pub(crate) fn builder(&self) -> Result<Builder> {
        let create = entry(self.table().create_builder, "create_builder")?;
        let release = entry(self.table().release_builder, "release_builder")?;
        let handle = Owned::new("create graph builder", release, |out, error| {
            // SAFETY: the device is live and the result pointer is writable.
            unsafe { create(self.0.handle.ptr(), out, error) }
        })?;
        Ok(Builder {
            handle,
            device: self.clone(),
            identity: Rc::new(()),
            inputs: Vec::new(),
            poisoned: false,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Scalar {
    F32,
    I32,
    F16,
}

#[derive(Clone, Copy)]
pub(crate) struct Tensor {
    raw: ffi::NxrtDriftTensorDesc,
    pub(super) bytes: usize,
    scalar: Scalar,
}

impl Tensor {
    pub(crate) fn new(shape: [i32; 4], scalar: Scalar) -> Result<Self> {
        let (raw_scalar, element_bytes) = match scalar {
            Scalar::F32 => (ffi::NXRT_DRIFT_FFI_F32, 4usize),
            Scalar::I32 => (ffi::NXRT_DRIFT_FFI_I32, 4),
            Scalar::F16 => (ffi::NXRT_DRIFT_FFI_F16, 2),
        };
        let bytes = shape
            .iter()
            .try_fold(element_bytes, |bytes, &extent| {
                let extent = usize::try_from(extent).ok().filter(|&extent| extent > 0)?;
                bytes.checked_mul(extent)
            })
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| {
                invalid(format!(
                    "BHWC tensor {shape:?} has an invalid dense byte extent"
                ))
            })?;
        Ok(Self {
            raw: ffi::NxrtDriftTensorDesc {
                bhwc: shape,
                scalar: raw_scalar,
            },
            bytes,
            scalar,
        })
    }

    pub(super) fn element_bytes(self) -> usize {
        match self.scalar {
            Scalar::F32 | Scalar::I32 => 4,
            Scalar::F16 => 2,
        }
    }
}

#[repr(u32)]
pub(crate) enum Unary {
    Cos = ffi::NXRT_DRIFT_FFI_COS,
    Sin = ffi::NXRT_DRIFT_FFI_SIN,
    Neg = ffi::NXRT_DRIFT_FFI_NEG,
    Sigmoid = ffi::NXRT_DRIFT_FFI_SIGMOID,
    Sqrt = ffi::NXRT_DRIFT_FFI_SQRT,
    Abs = ffi::NXRT_DRIFT_FFI_ABS,
    Exp = ffi::NXRT_DRIFT_FFI_EXP,
    Log = ffi::NXRT_DRIFT_FFI_LOG,
    Tanh = ffi::NXRT_DRIFT_FFI_TANH,
    Ceil = ffi::NXRT_DRIFT_FFI_CEIL,
    Floor = ffi::NXRT_DRIFT_FFI_FLOOR,
    HardSwish = ffi::NXRT_DRIFT_FFI_HARD_SWISH,
    Sign = ffi::NXRT_DRIFT_FFI_SIGN,
    Mish = ffi::NXRT_DRIFT_FFI_MISH,
    Gelu = ffi::NXRT_DRIFT_FFI_GELU,
    GeluTanh = ffi::NXRT_DRIFT_FFI_GELU_TANH,
    Square = ffi::NXRT_DRIFT_FFI_SQUARE,
}

#[repr(u32)]
pub(crate) enum Binary {
    Add = ffi::NXRT_DRIFT_FFI_ADD,
    Sub = ffi::NXRT_DRIFT_FFI_SUB,
    Mul = ffi::NXRT_DRIFT_FFI_MUL,
    Div = ffi::NXRT_DRIFT_FFI_DIV,
    Min = ffi::NXRT_DRIFT_FFI_MIN,
    Max = ffi::NXRT_DRIFT_FFI_MAX,
    Pow = ffi::NXRT_DRIFT_FFI_POW,
}

#[repr(u32)]
pub(crate) enum Reduction {
    Sum = ffi::NXRT_DRIFT_FFI_REDUCE_SUM_V1,
    Product = ffi::NXRT_DRIFT_FFI_REDUCE_PRODUCT_V1,
    Max = ffi::NXRT_DRIFT_FFI_REDUCE_MAX_V1,
    Min = ffi::NXRT_DRIFT_FFI_REDUCE_MIN_V1,
    Mean = ffi::NXRT_DRIFT_FFI_REDUCE_MEAN_V1,
}

#[derive(Clone)]
pub(crate) struct Value {
    builder: Rc<()>,
    id: ffi::NxrtDriftValue,
    tensor: Tensor,
}

pub(crate) struct Builder {
    handle: Owned<ffi::NxrtDriftBuilder>,
    device: Device,
    identity: Rc<()>,
    inputs: Vec<Tensor>,
    poisoned: bool,
}

impl Builder {
    fn check_open(&self) -> Result<()> {
        if self.poisoned {
            Err(invalid(
                "builder was invalidated by a failed mutation; create a new builder",
            ))
        } else {
            Ok(())
        }
    }

    pub(super) fn check_value(&self, value: &Value) -> Result<()> {
        if !Rc::ptr_eq(&self.identity, &value.builder) {
            return Err(invalid("graph value belongs to another builder"));
        }
        Ok(())
    }

    fn mutate(
        &mut self,
        label: &str,
        invoke: impl FnOnce(*mut ffi::NxrtDriftBuilder, ffi::NxrtDriftError) -> ffi::NxrtDriftStatus,
    ) -> Result<()> {
        self.check_open()?;
        let result = call(label, |error| invoke(self.handle.ptr(), error));
        self.poisoned = result.is_err();
        result
    }

    fn value(&self, id: u32, tensor: Tensor) -> Value {
        Value {
            builder: self.identity.clone(),
            id,
            tensor,
        }
    }

    pub(crate) fn input(&mut self, tensor: Tensor) -> Result<Value> {
        let input = entry(self.device.table().input, "input")?;
        let mut id = 0;
        self.mutate("declare graph input", |handle, error| {
            // SAFETY: the builder is live and the input descriptor and result remain valid.
            unsafe { input(handle, &tensor.raw, &mut id, error) }
        })?;
        self.inputs.push(tensor);
        Ok(self.value(id, tensor))
    }

    pub(crate) fn constant(&mut self, tensor: Tensor, data: &[u8]) -> Result<Value> {
        if tensor.bytes != data.len() {
            return Err(invalid(format!(
                "constant has {} bytes, expected {}",
                data.len(),
                tensor.bytes
            )));
        }
        let constant = entry(self.device.table().constant, "constant")?;
        let mut id = 0;
        self.mutate("declare graph constant", |handle, error| {
            // SAFETY: the builder copies the exact byte span before returning.
            unsafe {
                constant(
                    handle,
                    &tensor.raw,
                    data.as_ptr().cast(),
                    data.len(),
                    &mut id,
                    error,
                )
            }
        })?;
        Ok(self.value(id, tensor))
    }

    pub(crate) fn reshape(&mut self, input: &Value, shape: [i32; 4]) -> Result<Value> {
        self.check_value(input)?;
        let tensor = Tensor::new(shape, input.tensor.scalar)?;
        if tensor.bytes != input.tensor.bytes {
            return Err(invalid("reshape must preserve the tensor element count"));
        }
        let reshape = entry(self.device.table().reshape, "reshape")?;
        let mut id = 0;
        self.mutate("reshape graph value", |handle, error| {
            // SAFETY: the input belongs to this builder and the shape and result are live.
            unsafe { reshape(handle, input.id, shape.as_ptr(), &mut id, error) }
        })?;
        Ok(self.value(id, tensor))
    }

    pub(crate) fn transpose(&mut self, input: &Value, axes: [u32; 4]) -> Result<Value> {
        self.check_value(input)?;
        let mut sorted = axes;
        sorted.sort_unstable();
        if sorted != [0, 1, 2, 3] {
            return Err(invalid(format!(
                "transpose axes {axes:?} must permute all four BHWC axes"
            )));
        }
        let shape = axes.map(|axis| input.tensor.raw.bhwc[axis as usize]);
        let tensor = Tensor::new(shape, input.tensor.scalar)?;
        let transpose = entry(self.device.table().transpose, "transpose")?;
        let mut id = 0;
        self.mutate("transpose graph value", |handle, error| {
            // SAFETY: the input belongs to this builder and the permutation and result are live.
            unsafe { transpose(handle, input.id, axes.as_ptr(), &mut id, error) }
        })?;
        Ok(self.value(id, tensor))
    }

    fn emit(
        &mut self,
        label: &str,
        tensor: Tensor,
        invoke: impl FnOnce(*mut ffi::NxrtDriftBuilder, *mut u32, ffi::NxrtDriftError) -> i32,
    ) -> Result<Value> {
        let mut id = 0;
        self.mutate(label, |builder, error| invoke(builder, &mut id, error))?;
        Ok(self.value(id, tensor))
    }

    pub(crate) fn tile(&mut self, input: &Value, shape: [i32; 4]) -> Result<Value> {
        self.check_value(input)?;
        let tensor = Tensor::new(shape, input.tensor.scalar)?;
        if shape
            .iter()
            .zip(input.tensor.raw.bhwc)
            .any(|(output, input)| output % input != 0)
        {
            return Err(invalid(
                "tile requires each output extent to be a multiple of the input",
            ));
        }
        let op = entry(self.device.table().tile, "tile")?;
        self.emit("tile graph value", tensor, |builder, id, error| {
            // SAFETY: validated inputs and the target descriptor remain live for the call.
            unsafe { op(builder, input.id, shape.as_ptr(), id, error) }
        })
    }

    pub(crate) fn concat(&mut self, inputs: &[Value], axis: usize) -> Result<Value> {
        let first = inputs
            .first()
            .filter(|_| axis < 4)
            .ok_or_else(|| invalid("concat requires at least one input and an axis in 0..4"))?;
        let mut shape = first.tensor.raw.bhwc;
        shape[axis] = 0;
        let mut ids = Vec::with_capacity(inputs.len());
        for input in inputs {
            self.check_value(input)?;
            let other = input.tensor.raw.bhwc;
            if input.tensor.raw.scalar != first.tensor.raw.scalar
                || (0..4).any(|dim| dim != axis && other[dim] != shape[dim])
            {
                return Err(invalid(
                    "concat requires matching storage and matching non-axis extents",
                ));
            }
            shape[axis] = shape[axis]
                .checked_add(other[axis])
                .ok_or_else(|| invalid("concat axis extent exceeds i32"))?;
            ids.push(input.id);
        }
        let tensor = Tensor::new(shape, first.tensor.scalar)?;
        let op = entry(self.device.table().concat, "concat")?;
        self.emit("concatenate graph values", tensor, |builder, id, error| {
            // SAFETY: the value IDs belong to this builder and the descriptor array is borrowed.
            unsafe { op(builder, ids.as_ptr(), ids.len(), axis as u32, id, error) }
        })
    }

    pub(crate) fn unary(&mut self, op: Unary, input: &Value) -> Result<Value> {
        self.check_value(input)?;
        let native = entry(self.device.table().unary, "unary")?;
        self.emit(
            "apply unary primitive",
            input.tensor,
            |builder, id, error| {
                // SAFETY: the input and primitive have been validated and the result is writable.
                unsafe { native(builder, op as u32, input.id, id, error) }
            },
        )
    }

    pub(crate) fn binary(&mut self, op: Binary, left: &Value, right: &Value) -> Result<Value> {
        self.check_value(left)?;
        self.check_value(right)?;
        if left.tensor.raw.scalar != right.tensor.raw.scalar
            || left
                .tensor
                .raw
                .bhwc
                .iter()
                .zip(right.tensor.raw.bhwc)
                .any(|(&left, right)| right != 1 && right != left)
        {
            return Err(invalid(
                "binary expects equal storage and a right operand that broadcasts to the left",
            ));
        }
        let native = entry(self.device.table().binary, "binary")?;
        self.emit(
            "apply binary primitive",
            left.tensor,
            |builder, id, error| {
                // SAFETY: both values belong to this builder and have a valid broadcast.
                unsafe { native(builder, op as u32, left.id, right.id, id, error) }
            },
        )
    }

    pub(crate) fn reduce(&mut self, op: Reduction, input: &Value, axes: u32) -> Result<Value> {
        self.check_value(input)?;
        if !(1..=0b1111).contains(&axes) {
            return Err(invalid(format!(
                "reduce requires a nonempty BHWC axis mask, got {axes:#x}"
            )));
        }
        let mut shape = input.tensor.raw.bhwc;
        for (axis, dim) in shape.iter_mut().enumerate() {
            if (1 << axis) & axes != 0 {
                *dim = 1;
            }
        }
        let tensor = Tensor::new(shape, input.tensor.scalar)?;
        let native = entry(self.device.table().reduce, "reduce")?;
        self.emit("apply reduction primitive", tensor, |builder, id, error| {
            // SAFETY: the input is live, the mask selects valid axes and the result is writable.
            unsafe { native(builder, op as u32, input.id, axes, id, error) }
        })
    }

    pub(crate) fn softmax(&mut self, input: &Value) -> Result<Value> {
        self.check_value(input)?;
        let native = entry(self.device.table().softmax, "softmax")?;
        self.emit(
            "apply channel softmax",
            input.tensor,
            |builder, id, error| {
                // SAFETY: the input belongs to this builder and the result is writable.
                unsafe { native(builder, input.id, id, error) }
            },
        )
    }

    pub(crate) fn slice(
        &mut self,
        input: &Value,
        start: [i32; 4],
        end: [i32; 4],
        step: [i32; 4],
    ) -> Result<Value> {
        self.check_value(input)?;
        let mut shape = input.tensor.raw.bhwc;
        for (axis, dim) in shape.iter_mut().enumerate() {
            let (start, end, step) = (start[axis], end[axis], step[axis]);
            let valid = (0..*dim).contains(&start)
                && ((step > 0 && end > start && end <= *dim)
                    || (step < 0 && end < start && end >= -1));
            if !valid {
                return Err(invalid(format!(
                    "slice axis {axis} has invalid normalized range {start}..{end} by {step} for extent {dim}"
                )));
            }
            *dim = ((i64::from(end) - i64::from(start)).abs() - 1).div_euclid(i64::from(step).abs())
                as i32
                + 1;
        }
        let mut ranges = [start, end, step, shape];
        let swap = crate::region::layout::needs_spatial_slice(step[3], shape[3]);
        let permutation = crate::region::layout::SWAP_WIDTH_CHANNELS;
        let spatial_input;
        let input = if swap {
            spatial_input = self.transpose(input, permutation)?;
            for range in &mut ranges {
                range.swap(2, 3);
            }
            &spatial_input
        } else {
            input
        };
        let [start, end, step, shape] = ranges;
        let tensor = Tensor::new(shape, input.tensor.scalar)?;
        let native = entry(self.device.table().slice, "slice")?;
        let sliced = self.emit("slice graph value", tensor, |builder, id, error| {
            // SAFETY: all ranges are normalized and the descriptor arrays remain live.
            unsafe {
                native(
                    builder,
                    input.id,
                    start.as_ptr(),
                    end.as_ptr(),
                    step.as_ptr(),
                    id,
                    error,
                )
            }
        })?;
        if swap {
            self.transpose(&sliced, permutation)
        } else {
            Ok(sliced)
        }
    }

    pub(crate) fn pad(
        &mut self,
        input: &Value,
        before: [i32; 4],
        after: [i32; 4],
        fill_bits: u32,
    ) -> Result<Value> {
        self.check_value(input)?;
        let mut shape = input.tensor.raw.bhwc;
        for (axis, extent) in shape.iter_mut().enumerate() {
            if before[axis] < 0 || after[axis] < 0 {
                return Err(invalid(format!(
                    "padding axis {axis} requires nonnegative extents"
                )));
            }
            *extent = extent
                .checked_add(before[axis])
                .and_then(|extent| extent.checked_add(after[axis]))
                .ok_or_else(|| invalid(format!("padded extent on axis {axis} exceeds i32")))?;
        }
        let tensor = Tensor::new(shape, input.tensor.scalar)?;
        if fill_bits != 0 && shape != input.tensor.raw.bhwc {
            if !matches!(input.tensor.scalar, Scalar::F32) {
                return Err(invalid("constant pad shader requires FP32 storage"));
            }
            let source = crate::region::layout_shader::constant_pad(before, fill_bits);
            // SAFETY: the shader bounds-checks the derived source coordinates
            // and writes only the declared output extent.
            let values = unsafe {
                self.shader(
                    &source,
                    &[(c"src", input)],
                    &[(c"output", tensor)],
                    None,
                    None,
                )?
            };
            return values
                .into_iter()
                .next()
                .ok_or_else(|| invalid("pad shader returned no output"));
        }
        let native = entry(self.device.table().pad, "pad")?;
        self.emit("pad graph value", tensor, |builder, id, error| {
            // SAFETY: padding and resulting extents are checked; arrays remain live.
            unsafe {
                native(
                    builder,
                    input.id,
                    before.as_ptr(),
                    after.as_ptr(),
                    0,
                    id,
                    error,
                )
            }
        })
    }

    pub(crate) fn matmul(&mut self, left: &Value, right: &Value) -> Result<Value> {
        self.check_value(left)?;
        self.check_value(right)?;
        let [left_b, batch, rows, inner] = left.tensor.raw.bhwc;
        let [right_b, right_batch, right_inner, cols] = right.tensor.raw.bhwc;
        if left_b != 1
            || right_b != 1
            || inner != right_inner
            || (right_batch != 1 && right_batch != batch)
            || left.tensor.raw.scalar != right.tensor.raw.scalar
        {
            return Err(invalid(
                "matmul expects matching storage and [1,batch,rows,K] × [1,batch-or-one,K,cols]",
            ));
        }
        let tensor = Tensor::new([1, batch, rows, cols], left.tensor.scalar)?;
        let native = entry(self.device.table().matmul, "matmul")?;
        self.emit(
            "apply batched matrix product",
            tensor,
            |builder, id, error| {
                // SAFETY: both values belong to the builder and satisfy the matrix geometry.
                unsafe { native(builder, left.id, right.id, id, error) }
            },
        )
    }

    /// # Safety
    /// The shader must only access its declared ports, respect their extents,
    /// and write only to output ports for the supplied thread geometry.
    pub(crate) unsafe fn shader(
        &mut self,
        source: &str,
        inputs: &[(&CStr, &Value)],
        outputs: &[(&CStr, Tensor)],
        grid: Option<[u32; 3]>,
        group: Option<[u32; 3]>,
    ) -> Result<Vec<Value>> {
        if source.is_empty()
            || outputs.is_empty()
            || grid.is_some_and(|grid| grid.contains(&0))
            || group.is_some_and(|group| group.contains(&0))
        {
            return Err(invalid(
                "shader requires source, an output and positive explicit dispatch dimensions",
            ));
        }
        let mut names = std::collections::HashSet::new();
        for name in inputs
            .iter()
            .map(|&(name, _)| name)
            .chain(outputs.iter().map(|&(name, _)| name))
        {
            if name.is_empty() || !names.insert(name) {
                return Err(invalid(format!(
                    "shader port name {name:?} is empty or duplicated"
                )));
            }
        }
        let inputs = inputs
            .iter()
            .map(|&(name, value)| {
                self.check_value(value)?;
                Ok(ffi::NxrtDriftShaderInputV1 {
                    name: name.as_ptr(),
                    value: value.id,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let descriptors: Vec<_> = outputs
            .iter()
            .map(|&(name, tensor)| ffi::NxrtDriftShaderOutputV1 {
                name: name.as_ptr(),
                tensor: tensor.raw,
            })
            .collect();
        let shader = ffi::NxrtDriftShaderV1 {
            source: source.as_ptr().cast(),
            source_bytes: source.len(),
            inputs: inputs.as_ptr(),
            input_count: inputs.len(),
            outputs: descriptors.as_ptr(),
            output_count: descriptors.len(),
            grid: grid.unwrap_or_default(),
            group: group.unwrap_or_default(),
        };
        let function = entry(self.device.table().shader, "shader")?;
        let mut ids = vec![0; outputs.len()];
        self.mutate("add graph shader", |handle, error| {
            // SAFETY: shader arrays and names stay live during the call, and ids has one slot per output.
            unsafe { function(handle, &shader, ids.as_mut_ptr(), error) }
        })?;
        Ok(ids
            .into_iter()
            .zip(outputs)
            .map(|(id, &(_, tensor))| self.value(id, tensor))
            .collect())
    }

    pub(crate) fn compile(self, outputs: &[Value]) -> Result<Executable> {
        self.check_open()?;
        if outputs.is_empty() {
            return Err(invalid("compilation needs at least one graph output"));
        }
        for value in outputs {
            self.check_value(value)?;
        }
        let ids: Vec<_> = outputs.iter().map(|value| value.id).collect();
        let compile = entry(self.device.table().compile, "compile")?;
        let release = entry(self.device.table().release_executable, "release_executable")?;
        let handle = Owned::new("compile GPU graph", release, |out, error| {
            // SAFETY: the builder and output IDs remain live through synchronous compilation.
            unsafe { compile(self.handle.ptr(), ids.as_ptr(), ids.len(), out, error) }
        })?;
        Ok(Executable {
            handle,
            device: self.device.clone(),
            inputs: self.inputs,
            outputs: outputs.iter().map(|value| value.tensor).collect(),
        })
    }
}

pub(crate) struct Executable {
    pub(super) handle: Owned<ffi::NxrtDriftExecutable>,
    pub(super) device: Device,
    pub(super) inputs: Vec<Tensor>,
    pub(super) outputs: Vec<Tensor>,
}
