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
            reshapes: std::collections::HashMap::new(),
            half_rowmajor: std::collections::HashMap::new(),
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

    pub(crate) fn shape(self) -> [i32; 4] {
        self.raw.bhwc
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
    source_shape: [i32; 4],
    tensor: Tensor,
}

impl Value {
    pub(crate) fn shape(&self) -> [i32; 4] {
        self.tensor.shape()
    }

    /// Expose the actual stored axes of a pending logical reshape.
    pub(crate) fn storage_view(&self) -> Result<Self> {
        Ok(Self {
            tensor: Tensor::new(self.source_shape, self.tensor.scalar)?,
            ..self.clone()
        })
    }
}

pub(crate) struct Builder {
    handle: Owned<ffi::NxrtDriftBuilder>,
    device: Device,
    identity: Rc<()>,
    inputs: Vec<Tensor>,
    reshapes: std::collections::HashMap<(ffi::NxrtDriftValue, [i32; 4]), ffi::NxrtDriftValue>,
    half_rowmajor: std::collections::HashMap<
        (ffi::NxrtDriftValue, [i32; 4], onnx_runtime_ir::DataType),
        Value,
    >,
    poisoned: bool,
}

impl Builder {
    pub(crate) fn supports_x_workgroup(&self, threads: u32) -> Result<bool> {
        let info = self.device.info()?;
        Ok(threads <= info.max_threads_per_group && threads <= info.max_group_size[0])
    }

    pub(crate) fn supports_tensor_ops(&self) -> Result<bool> {
        self.device.supports_tensor_ops()
    }

    /// Convert a `[1, 1, rows, depth]` FP32 BHWC4 activation into a cached flat
    /// row-major `[rows, depth]` BF16/FP16 device buffer for direct Metal 4
    /// `mpp::tensor_ops::matmul2d` consumption (shared across Q/K/V and Gate/Up).
    pub(crate) fn pack_half_rowmajor(
        &mut self,
        activation: &Value,
        dtype: onnx_runtime_ir::DataType,
        rows: usize,
        depth: usize,
    ) -> Result<Option<Value>> {
        use onnx_runtime_ir::DataType;
        self.check_value(activation)?;
        if !matches!(dtype, DataType::BFloat16 | DataType::Float16)
            || rows == 0
            || rows > 65535
            || !depth.is_multiple_of(8)
        {
            return Ok(None);
        }
        let Some(words) = rows
            .checked_mul(depth)
            .and_then(|n| i32::try_from(n / 2).ok())
        else {
            return Ok(None);
        };
        let key = (activation.id, activation.shape(), dtype);
        if let Some(cached) = self.half_rowmajor.get(&key) {
            return Ok(Some(cached.clone()));
        }
        let slices = depth / 4;
        let elem4 = if dtype == DataType::BFloat16 {
            "bfloat4"
        } else {
            "half4"
        };
        let wg_threads = if slices >= 256 && self.supports_x_workgroup(256)? {
            256usize
        } else if self.supports_x_workgroup(128)? {
            128usize
        } else {
            return Ok(None);
        };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  int r = ucl::GetGroupId<1>();
  int s = ucl::GetGroupId<2>() * {wg_threads} + ucl::GetLocalId<0>();
  if (r >= {rows} || s >= {slices}) return;
  device {elem4}* out = reinterpret_cast<device {elem4}*>(args.output.GetHandle());
  out[ulong(r) * {slices} + s] = {elem4}(args.x.Read(r, 0, s));
}}
"#
        );
        // SAFETY: `words = rows * depth / 2` is divisible by 4 (`depth % 8 == 0`),
        // so `[1, 1, 1, words]` is a contiguous flat buffer of `rows * slices`
        // `bfloat4`/`half4` elements matching `ulong(r) * slices + s`.
        let packed = unsafe {
            self.shader(
                &source,
                &[(c"x", activation)],
                &[(c"output", Tensor::new([1, 1, 1, words], Scalar::F32)?)],
                Some([
                    wg_threads as u32,
                    rows as u32,
                    slices.div_ceil(wg_threads) as u32,
                ]),
                Some([wg_threads as u32, 1, 1]),
            )
        }?[0]
            .clone();
        self.half_rowmajor.insert(key, packed.clone());
        Ok(Some(packed))
    }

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
            source_shape: tensor.shape(),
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
        if input.shape() == shape {
            return Ok(input.clone());
        }
        let tensor = Tensor::new(shape, input.tensor.scalar)?;
        if tensor.bytes != input.tensor.bytes {
            return Err(invalid("reshape must preserve the tensor element count"));
        }
        // Reshape preserves logical element order. Keep the original value
        // until an operation consumes this exact layout.
        Ok(Value {
            tensor,
            ..input.clone()
        })
    }

    fn materialize(&mut self, value: &Value) -> Result<ffi::NxrtDriftValue> {
        self.check_value(value)?;
        let shape = value.shape();
        if shape == value.source_shape {
            return Ok(value.id);
        }
        let key = (value.id, shape);
        if let Some(&id) = self.reshapes.get(&key) {
            return Ok(id);
        }
        let reshape = entry(self.device.table().reshape, "reshape")?;
        let mut id = 0;
        self.mutate("reshape graph value", |handle, error| {
            // SAFETY: the value belongs to this builder and the descriptor is live.
            unsafe { reshape(handle, value.id, shape.as_ptr(), &mut id, error) }
        })?;
        self.reshapes.insert(key, id);
        Ok(id)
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
        let previous = input.shape();
        let shape = axes.map(|axis| previous[axis as usize]);
        let non_unit = |axis: &u32| previous[*axis as usize] > 1;
        if axes
            .iter()
            .filter(|axis| non_unit(axis))
            .eq(sorted.iter().filter(|axis| non_unit(axis)))
        {
            // Moving only unit axes preserves element order. A logical view
            // can flow into the next reshape without emitting a transpose.
            return self.reshape(input, shape);
        }
        let tensor = Tensor::new(shape, input.tensor.scalar)?;
        if axes == [0, 1, 3, 2]
            && matches!(input.tensor.scalar, Scalar::F32)
            && let [1, rows, width, channels] = previous
            && width
                .checked_mul(channels)
                .is_some_and(|flat| input.source_shape == [1, 1, rows, flat])
            && input.source_shape != previous
        {
            let source = input.storage_view()?;
            let shader = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  float4 result = args.output::zero_value;
  for (int lane = 0; lane < 4; ++lane) {
    int channel = slice * 4 + lane;
    if (channel < args.output.Channels()) {
      int index = channel * args.output.Width() + x;
      result[lane] = args.input.Read(y, 0, index / 4)[index % 4];
    }
  }
  args.output.Write(result, x, y, slice);
}
"#;
            // SAFETY: the matched storage view contains every logical row
            // contiguously, and each invocation owns one output slice.
            let mut values = unsafe {
                self.shader(
                    shader,
                    &[(c"input", &source)],
                    &[(c"output", tensor)],
                    None,
                    None,
                )
            }?;
            return Ok(values.remove(0));
        }
        let input_id = self.materialize(input)?;
        let transpose = entry(self.device.table().transpose, "transpose")?;
        let mut id = 0;
        self.mutate("transpose graph value", |handle, error| {
            // SAFETY: the input belongs to this builder and the permutation and result are live.
            unsafe { transpose(handle, input_id, axes.as_ptr(), &mut id, error) }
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
        let input_id = self.materialize(input)?;
        let op = entry(self.device.table().tile, "tile")?;
        self.emit("tile graph value", tensor, |builder, id, error| {
            // SAFETY: validated inputs and the target descriptor remain live for the call.
            unsafe { op(builder, input_id, shape.as_ptr(), id, error) }
        })
    }

    pub(crate) fn concat(&mut self, inputs: &[Value], axis: usize) -> Result<Value> {
        let first = inputs
            .first()
            .filter(|_| axis < 4)
            .ok_or_else(|| invalid("concat requires at least one input and an axis in 0..4"))?;
        if inputs.len() == 1 {
            self.check_value(first)?;
            return Ok(first.clone());
        }
        let mut shape = first.tensor.raw.bhwc;
        shape[axis] = 0;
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
        }
        let tensor = Tensor::new(shape, first.tensor.scalar)?;
        let ids = inputs
            .iter()
            .map(|input| self.materialize(input))
            .collect::<Result<Vec<_>>>()?;
        let op = entry(self.device.table().concat, "concat")?;
        self.emit("concatenate graph values", tensor, |builder, id, error| {
            // SAFETY: the value IDs belong to this builder and the descriptor array is borrowed.
            unsafe { op(builder, ids.as_ptr(), ids.len(), axis as u32, id, error) }
        })
    }

    pub(crate) fn unary(&mut self, op: Unary, input: &Value) -> Result<Value> {
        self.check_value(input)?;
        let input_id = self.materialize(input)?;
        let native = entry(self.device.table().unary, "unary")?;
        self.emit(
            "apply unary primitive",
            input.tensor,
            |builder, id, error| {
                // SAFETY: the input and primitive have been validated and the result is writable.
                unsafe { native(builder, op as u32, input_id, id, error) }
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
        if matches!(op, Binary::Mul)
            && matches!(left.tensor.scalar, Scalar::F32)
            && left.shape() == right.shape()
            && let [1, 1, width, channels] = left.shape()
            && (2..=8).contains(&width)
            && channels % 4 == 0
            && let Some(flat_channels) = width.checked_mul(channels)
            && (left.source_shape == [1, 1, 1, flat_channels]
                || right.source_shape == [1, 1, 1, flat_channels])
            && [left, right]
                .iter()
                .all(|v| v.source_shape == [1, 1, 1, flat_channels] || v.source_shape == v.shape())
            && self.device.info()?.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32) != 0
        {
            let port = |v: &Value| -> Result<Value> {
                Ok(Value {
                    tensor: Tensor::new(v.source_shape, Scalar::F32)?,
                    ..v.clone()
                })
            };
            let left_port = port(left)?;
            let right_port = port(right)?;
            let coordinate = |v: &Value| {
                if v.source_shape == v.shape() {
                    "x, 0, slice"
                } else {
                    "index"
                }
            };
            let lhs = coordinate(left);
            let rhs = coordinate(right);
            let shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int index = ucl::GetGlobalId<0>();
  int slices = args.output.Slices();
  if (index >= {width} * slices) return;
  int x = index / slices;
  int slice = index % slices;
  float4 result = args.lhs.Read({lhs}) * args.rhs.Read({rhs});
  args.output.Write(result, x, 0, slice);
}}
"#
            );
            // Flat and shaped buffers can have different physical strides.
            // SAFETY: each coordinate resolves to the same in-bounds logical vector.
            let mut results = unsafe {
                self.shader(
                    &shader,
                    &[(c"lhs", &left_port), (c"rhs", &right_port)],
                    &[(c"output", left.tensor)],
                    Some([(flat_channels / 4) as u32, 1, 1]),
                    Some([32, 1, 1]),
                )
            }?;
            return Ok(results.remove(0));
        }
        let left_id = self.materialize(left)?;
        let right_id = self.materialize(right)?;
        let native = entry(self.device.table().binary, "binary")?;
        self.emit(
            "apply binary primitive",
            left.tensor,
            |builder, id, error| {
                // SAFETY: both values belong to this builder and have a valid broadcast.
                unsafe { native(builder, op as u32, left_id, right_id, id, error) }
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
        if matches!(op, Reduction::Mean)
            && axes == 1 << 2
            && matches!(input.tensor.scalar, Scalar::F32)
            && let [1, 1, width, channels] = input.shape()
            && (2..=8).contains(&width)
            && channels % 4 == 0
            && let Some(flat_channels) = width.checked_mul(channels)
            && input.source_shape == [1, 1, 1, flat_channels]
            && self.device.info()?.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32) != 0
        {
            let source = Tensor::new(input.source_shape, Scalar::F32)?;
            let flat = Value {
                tensor: source,
                ..input.clone()
            };
            // Emit explicit vector reads in width order. The Metal UCL
            // path can miscompile the corresponding dynamic read loop.
            let reads = (0..width)
                .map(|row| format!("result += args.input.Read({} + slice);", row * channels / 4))
                .collect::<Vec<_>>()
                .join("\n  ");
            let shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<0>();
  int slices = args.output.Slices();
  if (slice >= slices) return;
  float4 result = ucl::Init<float4>(0.0f);
  {reads}
  result *= 1.0f / {width}.0f;
  args.output.Write(result, 0, 0, slice);
}}
"#
            );
            // SAFETY: each output slice reads one in-bounds vector per source row.
            let mut outputs = unsafe {
                self.shader(
                    &shader,
                    &[(c"input", &flat)],
                    &[(c"output", tensor)],
                    Some([(channels / 4) as u32, 1, 1]),
                    Some([32, 1, 1]),
                )
            }?;
            return Ok(outputs.remove(0));
        }
        let input_id = self.materialize(input)?;
        let native = entry(self.device.table().reduce, "reduce")?;
        self.emit("apply reduction primitive", tensor, |builder, id, error| {
            // SAFETY: the input is live, the mask selects valid axes and the result is writable.
            unsafe { native(builder, op as u32, input_id, axes, id, error) }
        })
    }

    pub(crate) fn softmax(&mut self, input: &Value) -> Result<Value> {
        self.check_value(input)?;
        let input_id = self.materialize(input)?;
        let native = entry(self.device.table().softmax, "softmax")?;
        self.emit(
            "apply channel softmax",
            input.tensor,
            |builder, id, error| {
                // SAFETY: the input belongs to this builder and the result is writable.
                unsafe { native(builder, input_id, id, error) }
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
        if start == [0; 4] && end == input.shape() && step == [1; 4] {
            return Ok(input.clone());
        }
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
        let input_id = self.materialize(input)?;
        let native = entry(self.device.table().slice, "slice")?;
        let sliced = self.emit("slice graph value", tensor, |builder, id, error| {
            // SAFETY: all ranges are normalized and the descriptor arrays remain live.
            unsafe {
                native(
                    builder,
                    input_id,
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
        let input_id = self.materialize(input)?;
        let native = entry(self.device.table().pad, "pad")?;
        self.emit("pad graph value", tensor, |builder, id, error| {
            // SAFETY: padding and resulting extents are checked; arrays remain live.
            unsafe {
                native(
                    builder,
                    input_id,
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
        let left_id = self.materialize(left)?;
        let right_id = self.materialize(right)?;
        let native = entry(self.device.table().matmul, "matmul")?;
        self.emit(
            "apply batched matrix product",
            tensor,
            |builder, id, error| {
                // SAFETY: both values belong to the builder and satisfy the matrix geometry.
                unsafe { native(builder, left_id, right_id, id, error) }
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
                Ok(ffi::NxrtDriftShaderInputV1 {
                    name: name.as_ptr(),
                    value: self.materialize(value)?,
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

    pub(crate) fn compile(mut self, outputs: &[Value]) -> Result<Executable> {
        self.check_open()?;
        if outputs.is_empty() {
            return Err(invalid("compilation needs at least one graph output"));
        }
        let ids = outputs
            .iter()
            .map(|value| self.materialize(value))
            .collect::<Result<Vec<_>>>()?;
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

    pub(crate) fn compile_host(mut self, outputs: &[Value]) -> Result<super::HostExecutable> {
        self.check_open()?;
        if outputs.is_empty() {
            return Err(invalid("compilation needs at least one graph output"));
        }
        let ids = outputs
            .iter()
            .map(|value| self.materialize(value))
            .collect::<Result<Vec<_>>>()?;
        let Some(builder) = std::ptr::NonNull::new(self.handle.ptr()) else {
            return Err(invalid("graph builder handle is null"));
        };
        // SAFETY: `self.handle` was created from `self.device`'s owning API,
        // every output ID was materialized in this builder, and `self` remains
        // live until compilation returns.
        unsafe {
            super::HostExecutable::compile(self.device.api(), builder, self.inputs.len(), &ids)
        }
    }
}

pub(crate) struct Executable {
    pub(super) handle: Owned<ffi::NxrtDriftExecutable>,
    pub(super) device: Device,
    pub(super) inputs: Vec<Tensor>,
    pub(super) outputs: Vec<Tensor>,
}
