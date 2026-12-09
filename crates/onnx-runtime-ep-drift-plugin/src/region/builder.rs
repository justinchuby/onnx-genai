//! Synchronous Drift builder primitives and their Rust-owned graph assembly.

use std::ffi::{c_char, c_void};
use std::ptr::NonNull;

use onnx_runtime_ep_api::{EpError, Result};

use super::super::diagnostic;
use super::super::lowering_binary::{Operation, expand_left};
use super::plan::{ValuePlan, elements};
use super::{
    CONCAT, EXPAND, I64_CAST_REGION_INPUT, MATMUL, MEAN, RESHAPE, RMS, RegionInput, RegionNode,
    SOFTMAX, TRANSPOSE,
};
use super::{matmul_shader, projection};

type Shape = [i32; 4];
type Handle = *mut c_void;
type GeometryOp = unsafe extern "C" fn(Handle, u32, *const i32, *mut c_char, usize) -> u32;
type Unary = unsafe extern "C" fn(Handle, u32, *mut c_char, usize) -> u32;

macro_rules! builder_functions {
    ($($name:ident: $ty:ty),+ $(,)?) => {
        #[repr(C)]
        pub(crate) struct RawApi {
            $($name: Option<$ty>,)+
        }

        pub(crate) struct Api {
            $($name: $ty,)+
        }

        impl Api {
            pub(crate) fn resolve(raw: &RawApi) -> std::result::Result<Self, &'static str> {
                Ok(Self { $($name: raw.$name.ok_or(stringify!($name))?,)+ })
            }
        }
    };
}

builder_functions! {
    create: unsafe extern "C" fn(*mut c_char, usize) -> Handle,
    release: unsafe extern "C" fn(Handle),
    input: unsafe extern "C" fn(Handle, *const i32, *mut c_char, usize) -> u32,
    constant: unsafe extern "C" fn(Handle, *const i32, *const f32, *mut c_char, usize) -> u32,
    tile: GeometryOp,
    reshape: GeometryOp,
    transpose: GeometryOp,
    elementwise: unsafe extern "C" fn(Handle, u32, u32, u32, *mut c_char, usize) -> u32,
    add_gpu_operation: unsafe extern "C" fn(Handle, u32, u32, *const c_char, usize, *mut c_char, usize) -> u32,
    finalize: unsafe extern "C" fn(Handle, *const Value, usize, *mut c_char, usize) -> Handle,
    concat: unsafe extern "C" fn(Handle, u32, u32, u32, *mut c_char, usize) -> u32,
    softmax: Unary,
    reduce_mean: unsafe extern "C" fn(Handle, u32, u32, *mut c_char, usize) -> u32,
    rms_normalization: unsafe extern "C" fn(Handle, u32, f32, *mut c_char, usize) -> u32,
    input_i32: unsafe extern "C" fn(Handle, *const i32, *mut c_char, usize) -> u32,
    cast_i64_words_to_f32: Unary,
    batched_matmul: unsafe extern "C" fn(Handle, u32, u32, *mut c_char, usize) -> u32,
    fully_connected: unsafe extern "C" fn(Handle, u32, u32, *mut c_void, projection::FillWeights, *mut c_char, usize) -> u32,
    add_shaped_gpu_operation: unsafe extern "C" fn(Handle, u32, u32, *const i32, *const c_char, usize, *mut c_char, usize) -> u32,
}

pub(crate) type GetApi = unsafe extern "C" fn() -> *const RawApi;

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct Value {
    id: u32,
    shape: Shape,
}

struct Builder<'a> {
    api: &'a Api,
    handle: NonNull<c_void>,
}

impl Drop for Builder<'_> {
    fn drop(&mut self) {
        // SAFETY: this object uniquely owns the builder, even after finalize.
        unsafe { (self.api.release)(self.handle.as_ptr()) };
    }
}

impl<'a> Builder<'a> {
    fn new(api: &'a Api) -> Result<Self> {
        let mut error = [0; 1024];
        // SAFETY: the loaded API receives a writable diagnostic buffer.
        let handle = unsafe { (api.create)(error.as_mut_ptr(), error.len()) };
        Ok(Self {
            api,
            handle: NonNull::new(handle).ok_or_else(|| diagnostic("create builder", &error))?,
        })
    }

    fn value(
        &mut self,
        action: &str,
        shape: Shape,
        emit: impl FnOnce(Handle, *mut c_char, usize) -> u32,
    ) -> Result<Value> {
        let mut error = [0; 1024];
        let id = emit(self.handle.as_ptr(), error.as_mut_ptr(), error.len());
        if id == u32::MAX {
            return Err(diagnostic(action, &error));
        }
        Ok(Value { id, shape })
    }

    /// The constant must cover the full FP32 extent in `shape`.
    unsafe fn input(&mut self, shape: Shape, constant: Option<NonNull<f32>>) -> Result<Value> {
        let api = self.api;
        self.value("bind region input", shape, |builder, error, capacity| {
            // SAFETY: descriptors and any constant span remain live for the call.
            unsafe {
                match constant {
                    Some(ptr) => {
                        (api.constant)(builder, shape.as_ptr(), ptr.as_ptr(), error, capacity)
                    }
                    None => (api.input)(builder, shape.as_ptr(), error, capacity),
                }
            }
        })
    }

    fn geometry(
        &mut self,
        action: &str,
        input: Value,
        data: Shape,
        output: Shape,
        emit: GeometryOp,
    ) -> Result<Value> {
        self.value(action, output, |builder, error, capacity| {
            // SAFETY: input belongs to this builder and the descriptor lives through the call.
            unsafe { emit(builder, input.id, data.as_ptr(), error, capacity) }
        })
    }

    fn tile(&mut self, input: Value, output: Shape) -> Result<Value> {
        if input.shape == output {
            Ok(input)
        } else {
            self.geometry("tile", input, output, output, self.api.tile)
        }
    }

    fn reshape(&mut self, input: Value, output: Shape) -> Result<Value> {
        if input.shape == output {
            return Ok(input);
        }
        if elements(input.shape) != elements(output) {
            return Err(invalid(format!(
                "reshape from {:?} to {output:?} changes the number of elements; use an equal-size shape",
                input.shape
            )));
        }
        self.geometry("reshape", input, output, output, self.api.reshape)
    }

    fn i64_import(&mut self, output: Shape) -> Result<Value> {
        let count = elements(output)
            .filter(|&count| count <= (i32::MAX - 3) / 4)
            .ok_or_else(|| {
                invalid("INT64 input exceeds word cast capacity; use a smaller tensor")
            })?;
        let wire = [1, 1, count, 2];
        let api = self.api;
        let input = self.value("bind INT64 word input", wire, |handle, error, capacity| {
            // SAFETY: wire is the validated shape of the borrowed INT64 words.
            unsafe { (api.input_i32)(handle, wire.as_ptr(), error, capacity) }
        })?;
        let result = self.value(
            "cast INT64 words to FP32",
            [1, 1, count, 1],
            |handle, error, capacity| {
                // SAFETY: input is the word tensor just created in this builder.
                unsafe { (api.cast_i64_words_to_f32)(handle, input.id, error, capacity) }
            },
        )?;
        self.reshape(result, output)
    }

    fn matmul(
        &mut self,
        left: Value,
        right: MatrixRight<'_>,
        geometry: [i32; 8],
        output: Shape,
    ) -> Result<Value> {
        let right_shape = match right {
            MatrixRight::Value(value) => value.shape,
            MatrixRight::Packed { shape, .. } => shape,
        };
        let geometry = projection::Geometry::new(geometry, left.shape, right_shape, output)?;
        let api = self.api;
        let result = match right {
            MatrixRight::Packed { data, .. } => {
                let [_, batch, rows, inner] = geometry.left;
                let columns = geometry.output[3];
                let weights = projection::Weights {
                    source: data,
                    input_channels: inner as usize,
                    output_channels: columns as usize,
                };
                let flat = self.reshape(left, [1, 1, batch * rows, inner])?;
                self.value(
                    "fully connected",
                    [1, 1, batch * rows, columns],
                    |handle, error, capacity| {
                        // SAFETY: the primitive initializes its newly owned weights
                        // by invoking fill_ohwi synchronously with the live context.
                        unsafe {
                            (api.fully_connected)(
                                handle,
                                flat.id,
                                columns as u32,
                                std::ptr::from_ref(&weights).cast_mut().cast(),
                                projection::fill_ohwi,
                                error,
                                capacity,
                            )
                        }
                    },
                )?
            }
            MatrixRight::Value(right) => {
                let left = self.reshape(left, geometry.left)?;
                let right = self.reshape(right, geometry.right)?;
                if geometry.uses_direct_shader() {
                    let source = matmul_shader::source(geometry.left, geometry.right);
                    self.value(
                        "add small MatMul shader",
                        geometry.output,
                        |handle, error, capacity| {
                            // SAFETY: both operands are local. The primitive copies
                            // the shape and shader source before returning.
                            unsafe {
                                (api.add_shaped_gpu_operation)(
                                    handle,
                                    left.id,
                                    right.id,
                                    geometry.output.as_ptr(),
                                    source.as_ptr().cast(),
                                    source.len(),
                                    error,
                                    capacity,
                                )
                            }
                        },
                    )?
                } else {
                    self.value(
                        "batched MatMul",
                        geometry.output,
                        |handle, error, capacity| {
                            // SAFETY: the canonical operands belong to this builder.
                            unsafe {
                                (api.batched_matmul)(handle, left.id, right.id, error, capacity)
                            }
                        },
                    )?
                }
            }
        };
        self.reshape(result, output)
    }

    fn finish(self, outputs: &[Value]) -> Result<NonNull<c_void>> {
        let mut error = [0; 1024];
        // SAFETY: output IDs, expected shapes and the diagnostic buffer remain live through
        // synchronous compilation. The returned graph owns its native backend.
        let graph = unsafe {
            (self.api.finalize)(
                self.handle.as_ptr(),
                outputs.as_ptr(),
                outputs.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        NonNull::new(graph).ok_or_else(|| diagnostic("finalize Rust region", &error))
    }
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift Rust builder: {detail}"))
}

#[derive(Clone, Copy)]
enum MatrixRight<'a> {
    Value(Value),
    Packed { shape: Shape, data: &'a [f32] },
}

enum Command {
    Binary(Operation),
    MatMul,
    PackedProjection,
    Reshape,
    Expand,
    Transpose,
    Concat,
    Softmax,
    Mean,
    Rms,
}

impl Command {
    fn from_opcode(opcode: u32) -> Option<Self> {
        Some(match opcode {
            MATMUL => Self::MatMul,
            RESHAPE => Self::Reshape,
            EXPAND => Self::Expand,
            TRANSPOSE => Self::Transpose,
            CONCAT => Self::Concat,
            SOFTMAX => Self::Softmax,
            MEAN => Self::Mean,
            RMS => Self::Rms,
            op => Self::Binary(Operation::from_opcode(op).ok()?),
        })
    }

    fn emit(
        self,
        builder: &mut Builder<'_>,
        instruction: &RegionNode,
        values: &[Option<Value>],
        packed: Option<MatrixRight<'_>>,
    ) -> Result<Value> {
        let get = |id: u32| {
            values.get(id as usize).copied().flatten().ok_or_else(|| {
                invalid(format!(
                    "missing live SSA value {id}; rebuild the region plan"
                ))
            })
        };
        let left = get(instruction.node.left)?;
        let output = instruction.output;
        let api = builder.api;
        match self {
            Self::Binary(op) => {
                let right = get(instruction.node.right)?;
                let needs_tile = expand_left(left.shape, right.shape, output).map_err(invalid)?;
                let left = if needs_tile {
                    builder.tile(left, output)?
                } else {
                    left
                };
                builder.value("emit binary", output, |handle, error, capacity| {
                    // SAFETY: both operands belong to this builder. Native code
                    // copies optional shader source before returning.
                    unsafe {
                        match op {
                            Operation::Elementwise(op) => (api.elementwise)(
                                handle, op as u32, left.id, right.id, error, capacity,
                            ),
                            Operation::Shader(shader) => {
                                let source = shader.source(right.shape, output);
                                (api.add_gpu_operation)(
                                    handle,
                                    left.id,
                                    right.id,
                                    source.as_ptr().cast(),
                                    source.len(),
                                    error,
                                    capacity,
                                )
                            }
                        }
                    }
                })
            }
            Self::MatMul => builder.matmul(
                left,
                MatrixRight::Value(get(instruction.node.right)?),
                instruction.geometry,
                output,
            ),
            Self::PackedProjection => builder.matmul(
                left,
                packed.ok_or_else(|| {
                    invalid(
                        "packed projection is missing immutable weights; rebuild the region plan",
                    )
                })?,
                instruction.geometry,
                output,
            ),
            Self::Reshape => builder.reshape(left, output),
            Self::Expand => {
                if left
                    .shape
                    .into_iter()
                    .zip(output)
                    .any(|(a, b)| a != 1 && a != b)
                {
                    return Err(invalid(format!(
                        "cannot expand {:?} to {output:?}; each input dimension must match or be one",
                        left.shape
                    )));
                }
                builder.tile(left, output)
            }
            Self::Transpose => {
                let permutation = std::array::from_fn(|axis| instruction.geometry[axis]);
                let mut sorted = permutation;
                sorted.sort_unstable();
                if sorted != [0, 1, 2, 3]
                    || output != permutation.map(|axis| left.shape[axis as usize])
                {
                    return Err(invalid(format!(
                        "transpose permutation {permutation:?} and output {output:?} disagree with input {:?}; use one of each BHWC axis",
                        left.shape
                    )));
                }
                builder.geometry("transpose", left, permutation, output, api.transpose)
            }
            Self::Concat => {
                let right = get(instruction.node.right)?;
                let axis = instruction.geometry[0];
                if !(0..4).contains(&axis)
                    || (0..4).any(|dim| {
                        let a = left.shape[dim];
                        let b = right.shape[dim];
                        if dim == axis as usize {
                            a.checked_add(b) != Some(output[dim])
                        } else {
                            a != b || a != output[dim]
                        }
                    })
                {
                    return Err(invalid(format!(
                        "concat axis {axis} and output {output:?} disagree with inputs {:?} and {:?}; concatenate matching non-axis dimensions",
                        left.shape, right.shape
                    )));
                }
                builder.value("concat", output, |handle, error, capacity| {
                    // SAFETY: both operands belong to this builder and the axis is valid.
                    unsafe { (api.concat)(handle, left.id, right.id, axis as u32, error, capacity) }
                })
            }
            Self::Softmax | Self::Rms => {
                if left.shape != output {
                    return Err(invalid(format!(
                        "normalization output {output:?} must match input {:?}",
                        left.shape
                    )));
                }
                builder.value("normalize", output, |handle, error, capacity| {
                    // SAFETY: the operand belongs to this builder. RMS epsilon
                    // was checked and encoded by the Rust rewrite.
                    unsafe {
                        match self {
                            Self::Softmax => (api.softmax)(handle, left.id, error, capacity),
                            _ => (api.rms_normalization)(
                                handle,
                                left.id,
                                f32::from_ne_bytes(instruction.geometry[0].to_ne_bytes()),
                                error,
                                capacity,
                            ),
                        }
                    }
                })
            }
            Self::Mean => {
                let reduced = [left.shape[0], left.shape[1], left.shape[2], 1];
                let value =
                    builder.value("reduce channel mean", reduced, |handle, error, capacity| {
                        // SAFETY: the operand belongs to this builder and channels are axis 3.
                        unsafe { (api.reduce_mean)(handle, left.id, 3, error, capacity) }
                    })?;
                builder.reshape(value, output)
            }
        }
    }
}

pub(super) struct Commands(Vec<Option<Command>>);

impl Commands {
    /// Select the primitive path before allocating a native builder. Unsupported
    /// live opcodes still use the typed-region compiler during the migration.
    pub(super) fn resolve(
        inputs: &[RegionInput],
        instructions: &[RegionNode],
        values: &[ValuePlan],
    ) -> Option<Self> {
        let commands = instructions
            .iter()
            .zip(&values[inputs.len()..])
            .map(|(instruction, &value)| match value {
                ValuePlan::Unused => Some(None),
                ValuePlan::Live => Command::from_opcode(instruction.node.op).map(Some),
                ValuePlan::PackedProjection if instruction.node.op == MATMUL => {
                    Some(Some(Command::PackedProjection))
                }
                ValuePlan::PackedProjection => None,
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self(commands))
    }

    /// Non-null constants must refer to the complete aligned FP32 input for
    /// this call. Their contents are copied by the builder.
    pub(super) unsafe fn compile(
        self,
        api: &Api,
        inputs: &[RegionInput],
        constants: &[Option<NonNull<f32>>],
        instructions: &[RegionNode],
        plan: &[ValuePlan],
        results: &[u32],
    ) -> Result<NonNull<c_void>> {
        let mut builder = Builder::new(api)?;
        let mut values = Vec::with_capacity(plan.len());
        for (index, (input, &constant)) in inputs.iter().zip(constants).enumerate() {
            let value = if constant.is_none() || plan[index] != ValuePlan::Unused {
                // SAFETY: the validated descriptors and borrowed constant are live.
                Some(if input.storage == I64_CAST_REGION_INPUT {
                    builder.i64_import(input.shape)?
                } else {
                    unsafe { builder.input(input.shape, constant)? }
                })
            } else {
                None
            };
            values.push(value);
        }
        for (index, (command, instruction)) in self.0.into_iter().zip(instructions).enumerate() {
            let value = command
                .map(|command| {
                    let packed = if matches!(command, Command::PackedProjection) {
                        let id = instruction.node.right as usize;
                        let slot = inputs.get(id).zip(constants.get(id).copied().flatten());
                        let (input, pointer) = slot.ok_or_else(|| {
                            invalid("packed projection is missing its constant input; rebuild the region plan")
                        })?;
                        let count = elements(input.shape)
                            .ok_or_else(|| invalid("packed projection weight shape exceeds capacity"))?;
                        // SAFETY: the compilation caller lends this complete and
                        // validated FP32 input extent for the synchronous upload.
                        let data = unsafe { std::slice::from_raw_parts(pointer.as_ptr(), count as usize) };
                        Some(MatrixRight::Packed { shape: input.shape, data })
                    } else {
                        None
                    };
                    command.emit(&mut builder, instruction, &values, packed)
                })
                .transpose()
                .map_err(|error| {
                    invalid(format!(
                        "instruction {index} (opcode {}): {error}",
                        instruction.node.op
                    ))
                })?;
            values.push(value);
        }
        let outputs = results
            .iter()
            .map(|&id| {
                values[id as usize]
                    .ok_or_else(|| invalid(format!("output refers to unbuilt SSA value {id}")))
            })
            .collect::<Result<Vec<_>>>()?;
        builder.finish(&outputs)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::DriftNode;

    #[derive(Debug, PartialEq)]
    enum Event {
        Input(Shape),
        Constant(Shape),
        Reshape(u32, Shape),
        Transpose(u32, Shape),
        Tile(u32, Shape),
        Elementwise(u32, u32, u32),
        InputWords(Shape),
        CastWords(u32),
        FullyConnected(u32, u32, Vec<f32>),
        BatchedMatMul(u32, u32),
        ShapedShader(u32, u32, Shape),
        Outputs(Vec<Value>),
    }

    thread_local! { static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) }; }

    unsafe extern "C" fn create(_: *mut c_char, _: usize) -> Handle {
        Box::into_raw(Box::new(Vec::<Event>::new())).cast()
    }

    unsafe extern "C" fn release(handle: Handle) {
        // SAFETY: the mock builder owns this allocation until its one release.
        let events = unsafe { Box::from_raw(handle.cast::<Vec<Event>>()) };
        EVENTS.with(|sink| *sink.borrow_mut() = *events);
    }

    unsafe fn record(handle: Handle, event: Event) -> u32 {
        // SAFETY: test callbacks receive the unique, live mock builder.
        let events = unsafe { &mut *handle.cast::<Vec<Event>>() };
        let id = events.len() as u32;
        events.push(event);
        id
    }

    unsafe extern "C" fn input(h: Handle, shape: *const i32, _: *mut c_char, _: usize) -> u32 {
        // SAFETY: the geometry pointer covers four dimensions.
        unsafe { record(h, Event::Input(*shape.cast::<Shape>())) }
    }

    unsafe extern "C" fn constant(
        h: Handle,
        shape: *const i32,
        _: *const f32,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        // SAFETY: the geometry pointer covers four dimensions.
        unsafe { record(h, Event::Constant(*shape.cast::<Shape>())) }
    }

    macro_rules! geometry_mock {
        ($name:ident, $variant:ident) => {
            unsafe extern "C" fn $name(
                h: Handle,
                id: u32,
                data: *const i32,
                _: *mut c_char,
                _: usize,
            ) -> u32 {
                // SAFETY: the Rust builder borrows a four-element descriptor.
                unsafe { record(h, Event::$variant(id, *data.cast::<Shape>())) }
            }
        };
    }
    geometry_mock!(reshape, Reshape);
    geometry_mock!(transpose, Transpose);
    geometry_mock!(tile, Tile);

    unsafe extern "C" fn elementwise(
        h: Handle,
        primitive: u32,
        left: u32,
        right: u32,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        // SAFETY: the mock builder handle is still live.
        unsafe { record(h, Event::Elementwise(primitive, left, right)) }
    }

    unsafe extern "C" fn finalize(
        h: Handle,
        outputs: *const Value,
        count: usize,
        _: *mut c_char,
        _: usize,
    ) -> Handle {
        // SAFETY: the Rust builder borrows exactly count output descriptors.
        unsafe {
            record(
                h,
                Event::Outputs(std::slice::from_raw_parts(outputs, count).to_vec()),
            )
        };
        NonNull::<u8>::dangling().as_ptr().cast()
    }

    unsafe extern "C" fn shader(
        _: Handle,
        _: u32,
        _: u32,
        _: *const c_char,
        _: usize,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        u32::MAX
    }
    unsafe extern "C" fn unary(_: Handle, _: u32, _: *mut c_char, _: usize) -> u32 {
        u32::MAX
    }
    unsafe extern "C" fn reduce(_: Handle, _: u32, _: u32, _: *mut c_char, _: usize) -> u32 {
        u32::MAX
    }
    unsafe extern "C" fn rms(_: Handle, _: u32, _: f32, _: *mut c_char, _: usize) -> u32 {
        u32::MAX
    }

    unsafe extern "C" fn input_i32(h: Handle, shape: *const i32, _: *mut c_char, _: usize) -> u32 {
        // SAFETY: the mock builder and four-dimensional input shape are live.
        unsafe { record(h, Event::InputWords(*shape.cast::<Shape>())) }
    }

    unsafe extern "C" fn cast_words(h: Handle, value: u32, _: *mut c_char, _: usize) -> u32 {
        // SAFETY: the mock builder handle is live.
        unsafe { record(h, Event::CastWords(value)) }
    }

    unsafe extern "C" fn fully_connected(
        h: Handle,
        value: u32,
        columns: u32,
        context: *mut c_void,
        fill: projection::FillWeights,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        let mut weights = vec![0.0; 2 * columns as usize];
        // SAFETY: this fixture's dense input width is two, and the temporary
        // writable span is disjoint from the caller's borrowed weights.
        if unsafe { fill(context, weights.as_mut_ptr(), weights.len()) } != 0 {
            return u32::MAX;
        }
        // SAFETY: the mock builder handle is live.
        unsafe { record(h, Event::FullyConnected(value, columns, weights)) }
    }

    unsafe extern "C" fn batched_matmul(
        h: Handle,
        left: u32,
        right: u32,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        // SAFETY: the mock builder handle is live.
        unsafe { record(h, Event::BatchedMatMul(left, right)) }
    }

    unsafe extern "C" fn shaped_shader(
        h: Handle,
        left: u32,
        right: u32,
        output: *const i32,
        _: *const c_char,
        _: usize,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        // SAFETY: the mock builder and four-dimensional output shape are live.
        unsafe { record(h, Event::ShapedShader(left, right, *output.cast::<Shape>())) }
    }

    fn mock_api() -> Api {
        Api {
            create,
            release,
            input,
            constant,
            tile,
            reshape,
            transpose,
            elementwise,
            add_gpu_operation: shader,
            finalize,
            concat: elementwise,
            softmax: unary,
            reduce_mean: reduce,
            rms_normalization: rms,
            input_i32,
            cast_i64_words_to_f32: cast_words,
            batched_matmul,
            fully_connected,
            add_shaped_gpu_operation: shaped_shader,
        }
    }

    fn instruction(
        op: u32,
        left: u32,
        right: u32,
        output: Shape,
        geometry: [i32; 8],
    ) -> RegionNode {
        RegionNode {
            node: DriftNode { op, left, right },
            output,
            geometry,
        }
    }

    #[test]
    fn emits_region_primitives_in_rust_and_preserves_export_order() {
        let inputs = [RegionInput::float([1, 1, 1, 6]), RegionInput::float([1; 4])];
        let program = [
            instruction(RESHAPE, 0, 0, [1, 1, 2, 3], [0; 8]),
            instruction(TRANSPOSE, 2, 0, [1, 3, 1, 2], [0, 3, 1, 2, 0, 0, 0, 0]),
            instruction(EXPAND, 3, 0, [2, 3, 1, 2], [0; 8]),
            instruction(crate::SUB_CODE, 4, 1, [2, 3, 1, 2], [0; 8]),
        ];
        let values = [ValuePlan::Live; 6];
        let scalar = 2.0;
        let api = mock_api();
        let commands = Commands::resolve(&inputs, &program, &values).unwrap();
        // SAFETY: the only constant is a live one-element FP32 buffer.
        unsafe {
            commands.compile(
                &api,
                &inputs,
                &[None, Some(NonNull::from(&scalar))],
                &program,
                &values,
                &[5, 3, 5],
            )
        }
        .unwrap();
        EVENTS.with(|events| {
            assert_eq!(
                *events.borrow(),
                [
                    Event::Input([1, 1, 1, 6]),
                    Event::Constant([1; 4]),
                    Event::Reshape(0, [1, 1, 2, 3]),
                    Event::Transpose(2, [0, 3, 1, 2]),
                    Event::Tile(3, [2, 3, 1, 2]),
                    Event::Elementwise(3, 4, 1),
                    Event::Outputs(vec![
                        Value {
                            id: 5,
                            shape: [2, 3, 1, 2]
                        },
                        Value {
                            id: 3,
                            shape: [1, 3, 1, 2]
                        },
                        Value {
                            id: 5,
                            shape: [2, 3, 1, 2]
                        },
                    ]),
                ]
            )
        });
    }

    #[test]
    fn imports_int64_and_fills_projection_weights_without_uploading_the_source_as_a_tensor() {
        let inputs = [
            RegionInput {
                shape: [1, 1, 1, 2],
                storage: I64_CAST_REGION_INPUT,
            },
            RegionInput::float([1, 1, 2, 3]),
        ];
        let program = [instruction(
            MATMUL,
            0,
            1,
            [1, 1, 1, 3],
            [1, 1, 1, 2, 3, 0, 0, 0],
        )];
        let plan = [
            ValuePlan::Live,
            ValuePlan::Unused,
            ValuePlan::PackedProjection,
        ];
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let api = mock_api();
        let commands = Commands::resolve(&inputs, &program, &plan).unwrap();
        // SAFETY: the FP32 initializer covers the six elements of the second input.
        unsafe {
            commands.compile(
                &api,
                &inputs,
                &[None, NonNull::new(data.as_ptr().cast_mut())],
                &program,
                &plan,
                &[2],
            )
        }
        .unwrap();
        EVENTS.with(|events| {
            assert_eq!(
                *events.borrow(),
                [
                    Event::InputWords([1, 1, 2, 2]),
                    Event::CastWords(0),
                    Event::Reshape(1, [1, 1, 1, 2]),
                    Event::FullyConnected(2, 3, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]),
                    Event::Outputs(vec![Value {
                        id: 3,
                        shape: [1, 1, 1, 3]
                    }]),
                ]
            )
        });
    }

    #[test]
    fn chooses_small_shader_or_batched_matmul_at_the_existing_boundary() {
        for rows in [4, 5] {
            let left = [1, 2, rows, 3];
            let right = [1, 1, 3, 7];
            let output = [1, 2, rows, 7];
            let inputs = [RegionInput::float(left), RegionInput::float(right)];
            let program = [instruction(
                MATMUL,
                0,
                1,
                output,
                [2, 1, rows, 3, 7, 0, 0, 0],
            )];
            let plan = [ValuePlan::Live; 3];
            let api = mock_api();
            let commands = Commands::resolve(&inputs, &program, &plan).unwrap();
            // SAFETY: no constant pointers are supplied.
            unsafe { commands.compile(&api, &inputs, &[None, None], &program, &plan, &[2]) }
                .unwrap();
            let matrix_call = if rows == 4 {
                Event::ShapedShader(0, 1, output)
            } else {
                Event::BatchedMatMul(0, 1)
            };
            EVENTS.with(|events| {
                assert_eq!(
                    *events.borrow(),
                    [
                        Event::Input(left),
                        Event::Input(right),
                        matrix_call,
                        Event::Outputs(vec![Value {
                            id: 2,
                            shape: output
                        }]),
                    ]
                )
            });
        }
    }

    #[test]
    fn rejects_an_invalid_permutation_and_releases_the_partial_builder() {
        let inputs = [RegionInput::float([1, 1, 2, 3])];
        let program = [instruction(TRANSPOSE, 0, 0, [1, 1, 2, 3], [0; 8])];
        let values = [ValuePlan::Live; 2];
        let api = mock_api();
        let commands = Commands::resolve(&inputs, &program, &values).unwrap();
        // SAFETY: no constant pointers are supplied.
        let error = unsafe { commands.compile(&api, &inputs, &[None], &program, &values, &[1]) }
            .unwrap_err();
        assert!(error.to_string().contains("transpose permutation"));
        EVENTS.with(|events| assert_eq!(*events.borrow(), [Event::Input([1, 1, 2, 3])]));
    }
}
