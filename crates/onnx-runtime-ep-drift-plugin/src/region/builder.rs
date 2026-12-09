//! Synchronous Drift builder primitives and their Rust-owned graph assembly.

use std::ffi::{CStr, c_char, c_void};
use std::ptr::NonNull;

use onnx_runtime_ep_api::{EpError, Result};

use super::super::diagnostic;
use super::super::lowering_binary::{ElementwiseOperation, Operation, expand_left};
use super::super::shrink::Threshold;
use super::plan::{ValuePlan, elements};
use super::{
    COMPARE_SELECT_CODE, CONCAT, EXPAND, I64_CAST_REGION_INPUT, MATMUL, MEAN, RESHAPE, RMS,
    RegionInput, RegionNode, SHRINK, SLICE, SMALL_ATTENTION, SOFTMAX, TRANSPOSE,
};
use super::{layout, layout_shader, matmul_shader, projection};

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
            pub(crate) add_subgroup_shader: Option<AddSubgroupShader>,
            pub(crate) add_multi_output_shader: Option<AddMultiOutputShader>,
            pub(crate) cast_float16_words: Option<CastFloat16Words>,
        }

        impl Api {
            pub(crate) fn resolve(raw: &RawApi) -> std::result::Result<Self, &'static str> {
                Ok(Self {
                    $($name: raw.$name.ok_or(stringify!($name))?,)+
                    add_subgroup_shader: None,
                    add_multi_output_shader: None,
                    cast_float16_words: None,
                })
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
    concat: unsafe extern "C" fn(Handle, *const u32, usize, u32, *mut c_char, usize) -> u32,
    softmax: Unary,
    reduce: unsafe extern "C" fn(Handle, u32, u32, u32, *mut c_char, usize) -> u32,
    rms_normalization: unsafe extern "C" fn(Handle, u32, f32, *mut c_char, usize) -> u32,
    input_i32: unsafe extern "C" fn(Handle, *const i32, *mut c_char, usize) -> u32,
    cast_i64_words_to_f32: Unary,
    batched_matmul: unsafe extern "C" fn(Handle, u32, u32, *mut c_char, usize) -> u32,
    fully_connected: unsafe extern "C" fn(Handle, u32, u32, *mut c_void, projection::FillWeights, *mut c_char, usize) -> u32,
    add_shaped_gpu_operation: unsafe extern "C" fn(Handle, u32, u32, *const i32, *const c_char, usize, *mut c_char, usize) -> u32,
    add_shader: unsafe extern "C" fn(Handle, *const ShaderInput, usize, *const i32, u32, *const i32, *const c_char, usize, *mut c_char, usize) -> u32,
    unary: unsafe extern "C" fn(Handle, u32, u32, *mut c_char, usize) -> u32,
    strided_slice: unsafe extern "C" fn(Handle, u32, *const i32, *const i32, *const i32, *const i32, *mut c_char, usize) -> u32,
    padding: unsafe extern "C" fn(Handle, u32, *const i32, *const i32, u32, f32, *mut c_char, usize) -> u32,
}

type AddSubgroupShader = unsafe extern "C" fn(
    Handle,
    *const ShaderInput,
    usize,
    *const i32,
    *const i32,
    *const c_char,
    usize,
    *mut c_char,
    usize,
) -> u32;
pub(crate) type GetSubgroupShader = unsafe extern "C" fn() -> Option<AddSubgroupShader>;

type AddMultiOutputShader = unsafe extern "C" fn(
    Handle,
    *const ShaderInput,
    usize,
    *const ShaderOutput,
    usize,
    *const i32,
    *const c_char,
    usize,
    *mut c_char,
    usize,
) -> u32;
pub(crate) type CastFloat16Words =
    unsafe extern "C" fn(Handle, u32, i32, u32, u32, *mut c_char, usize) -> u32;
pub(crate) type GetMultiOutputShader = unsafe extern "C" fn() -> Option<AddMultiOutputShader>;

#[repr(C)]
pub(crate) struct ShaderOutput {
    name: *const c_char,
    shape: Shape,
}

pub(crate) type GetApi = unsafe extern "C" fn() -> *const RawApi;

#[repr(C)]
pub(crate) struct ShaderInput {
    id: u32,
    name: *const c_char,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub(crate) struct Value {
    id: u32,
    shape: Shape,
}

impl Value {
    pub(crate) fn shape(self) -> Shape {
        self.shape
    }
}

#[repr(u32)]
pub(crate) enum ReductionPrimitive {
    Sum = 0,
    Product = 1,
    Maximum = 2,
    Minimum = 3,
    Mean = 4,
}

pub(crate) struct Builder<'a> {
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
    pub(crate) fn new(api: &'a Api) -> Result<Self> {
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

    pub(crate) fn float_input(&mut self, shape: Shape) -> Result<Value> {
        // SAFETY: no constant storage is bound for a runtime FP32 input.
        unsafe { self.input(shape, None) }
    }

    fn concat(&mut self, inputs: &[Value], output: Shape, axis: usize) -> Result<Value> {
        let ids: Vec<u32> = inputs.iter().map(|value| value.id).collect();
        let api = self.api;
        self.value("concat", output, |handle, error, capacity| {
            // SAFETY: these IDs belong to this builder and their slice is live for the call.
            unsafe {
                (api.concat)(
                    handle,
                    ids.as_ptr(),
                    ids.len(),
                    axis as u32,
                    error,
                    capacity,
                )
            }
        })
    }

    fn softmax(&mut self, input: Value) -> Result<Value> {
        let api = self.api;
        self.value("softmax", input.shape, |handle, error, capacity| {
            // SAFETY: the operand belongs to this builder.
            unsafe { (api.softmax)(handle, input.id, error, capacity) }
        })
    }

    fn channel_mean(&mut self, input: Value) -> Result<Value> {
        self.reduce(input, ReductionPrimitive::Mean, 1 << 3)
    }

    pub(crate) fn reduce(
        &mut self,
        input: Value,
        operation: ReductionPrimitive,
        axes_mask: u32,
    ) -> Result<Value> {
        if !(1..=0b1111).contains(&axes_mask) {
            return Err(invalid(format!(
                "reduction mask {axes_mask:#x} must select at least one of the four BHWC axes"
            )));
        }
        let mut shape = input.shape;
        for (axis, extent) in shape.iter_mut().enumerate() {
            if axes_mask & (1 << axis) != 0 {
                *extent = 1;
            }
        }
        let api = self.api;
        self.value("reduce", shape, |handle, error, capacity| {
            // SAFETY: the input belongs to this builder and the mask selects valid BHWC axes.
            unsafe {
                (api.reduce)(
                    handle,
                    input.id,
                    operation as u32,
                    axes_mask,
                    error,
                    capacity,
                )
            }
        })
    }

    pub(crate) fn unary(&mut self, input: Value, operation: UnaryPrimitive) -> Result<Value> {
        let api = self.api;
        self.value("unary", input.shape, |handle, error, capacity| {
            // SAFETY: the operand belongs to this builder and the operation is ABI-typed.
            unsafe { (api.unary)(handle, operation as u32, input.id, error, capacity) }
        })
    }

    pub(crate) fn add(&mut self, left: Value, right: Value) -> Result<Value> {
        if left.shape != right.shape {
            return Err(invalid(format!(
                "cannot add {:?} and {:?}; reshape both operands to the same BHWC shape",
                left.shape, right.shape
            )));
        }
        let api = self.api;
        self.value("add", left.shape, |handle, error, capacity| {
            // SAFETY: both operands belong to this builder and have matching BHWC shapes.
            unsafe {
                (api.elementwise)(
                    handle,
                    ElementwiseOperation::Add as u32,
                    left.id,
                    right.id,
                    error,
                    capacity,
                )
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

    pub(crate) fn word_input(&mut self, shape: Shape) -> Result<Value> {
        let api = self.api;
        self.value("bind INT32 words", shape, |handle, error, capacity| {
            // SAFETY: the word shape is borrowed for this call.
            unsafe { (api.input_i32)(handle, shape.as_ptr(), error, capacity) }
        })
    }

    fn i64_import(&mut self, output: Shape) -> Result<Value> {
        let count = elements(output)
            .filter(|&count| count <= (i32::MAX - 3) / 4)
            .ok_or_else(|| {
                invalid("INT64 input exceeds word cast capacity; use a smaller tensor")
            })?;
        let wire = [1, 1, count, 2];
        let input = self.word_input(wire)?;
        let api = self.api;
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
                    self.dynamic_matmul(left, right, geometry.output)?
                }
            }
        };
        self.reshape(result, output)
    }

    fn dynamic_matmul(&mut self, left: Value, right: Value, output: Shape) -> Result<Value> {
        let api = self.api;
        if left.shape[2] == 1 && api.add_subgroup_shader.is_some() {
            let grid = [32, output[1], (output[3] - 1) / 4 + 1];
            return self.subgroup_shader(
                [(c"left", left), (c"right", right)],
                output,
                grid,
                matmul_shader::DECODE,
            );
        }
        self.value("batched MatMul", output, |handle, error, capacity| {
            // SAFETY: both canonical operands belong to the live builder.
            unsafe { (api.batched_matmul)(handle, left.id, right.id, error, capacity) }
        })
    }

    fn subgroup_shader<const N: usize>(
        &mut self,
        inputs: [(&CStr, Value); N],
        output: Shape,
        grid: [i32; 3],
        source: &str,
    ) -> Result<Value> {
        let add_shader = self
            .api
            .add_subgroup_shader
            .ok_or_else(|| invalid("subgroup shader is unavailable"))?;
        let inputs = inputs.map(|(name, value)| ShaderInput {
            id: value.id,
            name: name.as_ptr(),
        });
        self.value("add subgroup shader", output, |handle, error, capacity| {
            // SAFETY: tensors belong to the builder, and grid/source are live through the call.
            unsafe {
                add_shader(
                    handle,
                    inputs.as_ptr(),
                    inputs.len(),
                    output.as_ptr(),
                    grid.as_ptr(),
                    source.as_ptr().cast(),
                    source.len(),
                    error,
                    capacity,
                )
            }
        })
    }

    fn multi_output_shader(
        &mut self,
        inputs: &[(&CStr, Value)],
        outputs: &[(&CStr, Shape)],
        grid: [i32; 3],
        source: &str,
    ) -> Result<Vec<Value>> {
        let call = self
            .api
            .add_multi_output_shader
            .ok_or_else(|| invalid("multi-output shader builder is unavailable"))?;
        let inputs: Vec<_> = inputs
            .iter()
            .map(|(name, value)| ShaderInput {
                id: value.id,
                name: name.as_ptr(),
            })
            .collect();
        let descriptors: Vec<_> = outputs
            .iter()
            .map(|(name, shape)| ShaderOutput {
                name: name.as_ptr(),
                shape: *shape,
            })
            .collect();
        let mut error = [0; 1024];
        // SAFETY: the live builder owns the source tensors, and the descriptors
        // and shader bytes remain valid for the synchronous primitive call.
        let first = unsafe {
            call(
                self.handle.as_ptr(),
                inputs.as_ptr(),
                inputs.len(),
                descriptors.as_ptr(),
                descriptors.len(),
                grid.as_ptr(),
                source.as_ptr().cast(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if first == u32::MAX {
            return Err(diagnostic("add multi-output shader", &error));
        }
        outputs
            .iter()
            .enumerate()
            .map(|(i, (_, shape))| {
                let id = first
                    .checked_add(
                        u32::try_from(i)
                            .map_err(|_| invalid("shader output index exceeds ABI capacity"))?,
                    )
                    .filter(|id| *id != u32::MAX)
                    .ok_or_else(|| invalid("shader output identity exceeds ABI capacity"))?;
                Ok(Value { id, shape: *shape })
            })
            .collect()
    }

    pub(crate) fn named_shader<const N: usize>(
        &mut self,
        inputs: [(&CStr, Value); N],
        output: Shape,
        source: &str,
    ) -> Result<Value> {
        self.typed_shader(inputs, output, ShaderStorage::Float32, None, source)
    }

    pub(crate) fn named_word_shader<const N: usize>(
        &mut self,
        inputs: [(&CStr, Value); N],
        output: Shape,
        grid: Option<[i32; 3]>,
        source: &str,
    ) -> Result<Value> {
        self.typed_shader(inputs, output, ShaderStorage::Int32, grid, source)
    }

    fn typed_shader<const N: usize>(
        &mut self,
        inputs: [(&CStr, Value); N],
        output: Shape,
        storage: ShaderStorage,
        grid: Option<[i32; 3]>,
        source: &str,
    ) -> Result<Value> {
        let inputs = inputs.map(|(name, value)| ShaderInput {
            id: value.id,
            name: name.as_ptr(),
        });
        let call = self.api.add_shader;
        self.value("add named shader", output, |handle, error, capacity| {
            // SAFETY: all tensors belong to this builder. The descriptors,
            // names, shape, and source are borrowed for this synchronous call.
            unsafe {
                call(
                    handle,
                    inputs.as_ptr(),
                    inputs.len(),
                    output.as_ptr(),
                    storage as u32,
                    grid.as_ref().map_or(std::ptr::null(), |grid| grid.as_ptr()),
                    source.as_ptr().cast(),
                    source.len(),
                    error,
                    capacity,
                )
            }
        })
    }

    fn slice(&mut self, input: Value, instruction: &RegionNode) -> Result<Value> {
        self.slice_value(input, instruction.output, instruction.geometry)
    }

    fn slice_value(&mut self, input: Value, output: Shape, geometry: [i32; 8]) -> Result<Value> {
        let slice = layout::Slice::new(input.shape, output, geometry)?;
        let swap = |builder: &mut Self, value: Value| {
            let permutation = layout::SWAP_WIDTH_CHANNELS;
            builder.geometry(
                "transpose width and channels for slice",
                value,
                permutation,
                permutation.map(|axis| value.shape[axis as usize]),
                builder.api.transpose,
            )
        };
        let input = if slice.swap {
            swap(self, input)?
        } else {
            input
        };
        let call = self.api.strided_slice;
        let output = self.value("slice", slice.output, |handle, error, capacity| {
            // SAFETY: the input belongs to this builder and the layout planner
            // supplied validated, borrowed four-axis descriptors.
            unsafe {
                call(
                    handle,
                    input.id,
                    slice.starts.as_ptr(),
                    slice.ends.as_ptr(),
                    slice.steps.as_ptr(),
                    slice.output.as_ptr(),
                    error,
                    capacity,
                )
            }
        })?;
        if slice.swap {
            swap(self, output)
        } else {
            Ok(output)
        }
    }

    fn pad(
        &mut self,
        input: Value,
        mode: layout::PadMode,
        instruction: &RegionNode,
        scalar: Option<f32>,
    ) -> Result<Value> {
        use layout::PadMode::{Constant, Edge, Reflect, Wrap};
        let output = instruction.output;
        let pad = layout::Pad::new(mode, input.shape, output, instruction.geometry)?;
        match mode {
            Edge | Wrap => self.named_shader(
                [(c"src", input)],
                output,
                &layout_shader::indexed_pad(pad.before, matches!(mode, Wrap)),
            ),
            Constant | Reflect => {
                let value = if matches!(mode, Constant) {
                    scalar.ok_or_else(|| invalid("constant Pad needs an immutable FP32 scalar"))?
                } else {
                    0.0
                };
                let call = self.api.padding;
                self.value("pad", output, |handle, error, capacity| {
                    // SAFETY: input, descriptors and error buffer remain live during the call.
                    unsafe {
                        call(
                            handle,
                            input.id,
                            pad.before.as_ptr(),
                            pad.after.as_ptr(),
                            u32::from(matches!(mode, Reflect)),
                            value,
                            error,
                            capacity,
                        )
                    }
                })
            }
        }
    }

    pub(crate) fn finish(self, outputs: &[Value]) -> Result<NonNull<c_void>> {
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

#[repr(u32)]
enum ShaderStorage {
    Float32 = 0,
    Int32 = 1,
}

pub(crate) fn cast_i64_to_f32(api: &Api, count: i32) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    let cast = builder.i64_import([1, 1, count, 1])?;
    builder.finish(&[cast])
}

pub(crate) fn copy_words(api: &Api, words: i32) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    let source = builder.word_input([1, 1, 1, words])?;
    builder.finish(&[source])
}

pub(crate) fn word_shader<const N: usize>(
    api: &Api,
    inputs: [(&CStr, Shape); N],
    output: Shape,
    source: &str,
) -> Result<NonNull<c_void>> {
    word_shader_grid(api, inputs, output, None, source)
}

/// Keep the first two dispatch axes bounded for large flat word buffers.
pub(crate) fn word_grid(output_words: usize) -> [i32; 3] {
    let slices = output_words.div_ceil(4);
    let x = slices.clamp(1, 1024);
    let rows = slices.div_ceil(x);
    let y = rows.clamp(1, 1024);
    [x as i32, y as i32, rows.div_ceil(y) as i32]
}

pub(crate) fn word_shader_grid<const N: usize>(
    api: &Api,
    inputs: [(&CStr, Shape); N],
    output: Shape,
    grid: Option<[i32; 3]>,
    source: &str,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    let mut values = Vec::with_capacity(N);
    for (name, shape) in inputs {
        values.push((name, builder.word_input(shape)?));
    }
    let values: [(&CStr, Value); N] = values
        .try_into()
        .map_err(|_| invalid("word shader input count changed"))?;
    let output = builder.named_word_shader(values, output, grid, source)?;
    builder.finish(&[output])
}

pub(crate) fn matrix_product(api: &Api, dims: [i32; 5]) -> Result<NonNull<c_void>> {
    let [batch, right_batch, rows, inner, columns] = dims;
    let mut builder = Builder::new(api)?;
    // SAFETY: these are runtime inputs without borrowed constant storage.
    let (left, right) = unsafe {
        (
            builder.input([1, batch, rows, inner], None)?,
            builder.input([1, right_batch, inner, columns], None)?,
        )
    };
    let output = [1, batch, rows, columns];
    let result = builder.dynamic_matmul(left, right, output)?;
    builder.finish(&[result])
}

pub(crate) fn concat(
    api: &Api,
    inputs: &[Shape],
    output: Shape,
    axis: usize,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    let inputs = inputs
        .iter()
        // SAFETY: runtime inputs have no bound constant storage.
        .map(|&shape| unsafe { builder.input(shape, None) })
        .collect::<Result<Vec<_>>>()?;
    let result = builder.concat(&inputs, output, axis)?;
    builder.finish(&[result])
}

pub(crate) enum LayoutPrimitive {
    Transpose(Shape),
    Softmax,
    ChannelMean,
    Shrink(Threshold),
    Tile(Shape),
}

pub(crate) fn layout(
    api: &Api,
    shape: Shape,
    primitive: LayoutPrimitive,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    // SAFETY: this declares an unbound FP32 runtime input port.
    let input = unsafe { builder.input(shape, None)? };
    let result = match primitive {
        LayoutPrimitive::Transpose(perm) => {
            let output = perm.map(|axis| shape[axis as usize]);
            builder.geometry("transpose", input, perm, output, api.transpose)?
        }
        LayoutPrimitive::Softmax => builder.softmax(input)?,
        LayoutPrimitive::ChannelMean => builder.channel_mean(input)?,
        LayoutPrimitive::Shrink(threshold) => threshold.emit(&mut builder, input, shape)?,
        LayoutPrimitive::Tile(output) => builder.tile(input, output)?,
    };
    builder.finish(&[result])
}

pub(crate) fn expand(api: &Api, input: Shape, output: Shape) -> Result<NonNull<c_void>> {
    if input
        .into_iter()
        .zip(output)
        .any(|(from, to)| from != 1 && from != to)
    {
        return Err(invalid(format!(
            "cannot expand {input:?} to {output:?}; each source extent must match or be one"
        )));
    }
    layout(api, input, LayoutPrimitive::Tile(output))
}

pub(crate) fn slice(
    api: &Api,
    input: Shape,
    starts: Shape,
    steps: Shape,
    output: Shape,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    // SAFETY: this declares an unbound FP32 runtime input port.
    let input = unsafe { builder.input(input, None)? };
    let geometry = std::array::from_fn(|axis| {
        if axis < 4 {
            starts[axis]
        } else {
            steps[axis - 4]
        }
    });
    let result = builder.slice_value(input, output, geometry)?;
    builder.finish(&[result])
}

pub(crate) fn transposed_rhs_decode(
    api: &Api,
    batch: i32,
    rhs_batch: i32,
    inner: i32,
    columns: i32,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    // SAFETY: both inputs are runtime ports without borrowed constants.
    let (left, right) = unsafe {
        (
            builder.input([1, batch, 1, inner], None)?,
            builder.input([1, rhs_batch, columns, inner], None)?,
        )
    };
    let result = builder.subgroup_shader(
        [(c"left", left), (c"right", right)],
        [1, batch, 1, columns],
        [32, batch, (columns - 1) / 4 + 1],
        matmul_shader::TRANSPOSED_RHS_DECODE,
    )?;
    builder.finish(&[result])
}

pub(crate) fn transposed_half_matrix(
    api: &Api,
    activation: Shape,
    weights: Shape,
    output: Shape,
    shader: &str,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    // SAFETY: the runtime inputs are descriptors without borrowed constants.
    let x = unsafe { builder.input(activation, None)? };
    let weights = builder.word_input(weights)?;
    let rhs = builder.named_shader(
        [(c"weights", weights)],
        [1, 1, activation[3], output[3]],
        shader,
    )?;
    let result = builder.value(
        "batched MatMul with widened weights",
        output,
        |handle, error, capacity| {
            // SAFETY: both inputs belong to the live builder.
            unsafe { (api.batched_matmul)(handle, x.id, rhs.id, error, capacity) }
        },
    )?;
    builder.finish(&[result])
}

/// Compile a shader whose 32-wide subgroup produces four output channels.
pub(crate) fn subgroup_matrix(
    api: &Api,
    activation: Shape,
    weights: Shape,
    output: Shape,
    source: &str,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    // SAFETY: the activation is a runtime input and has no borrowed constant.
    let activation = unsafe { builder.input(activation, None)? };
    let weights = builder.word_input(weights)?;
    let grid = [32, output[2], (output[3] - 1) / 4 + 1];
    let result = builder.subgroup_shader(
        [(c"x", activation), (c"weights", weights)],
        output,
        grid,
        source,
    )?;
    builder.finish(&[result])
}

pub(crate) fn packed_matrix(
    api: &Api,
    activation: Shape,
    weights: Shape,
    output: Shape,
    partials: i32,
    shader: &str,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    // SAFETY: this binds a runtime input without reading data.
    let activation = unsafe { builder.input(activation, None)? };
    let weights = builder.word_input(weights)?;
    let result = append_projection(&mut builder, activation, weights, output, partials, shader)?;
    builder.finish(&[result])
}

fn append_projection(
    builder: &mut Builder<'_>,
    activation: Value,
    weights: Value,
    output: Shape,
    partials: i32,
    shader: &str,
) -> Result<Value> {
    if partials == 0 {
        let grid = [32, output[2], (output[3] - 1) / 4 + 1];
        return builder.subgroup_shader(
            [(c"x", activation), (c"weights", weights)],
            output,
            grid,
            shader,
        );
    }
    let mut partial_shape = output;
    partial_shape[1] = partials;
    let partial = builder.named_shader(
        [(c"x", activation), (c"weights", weights)],
        partial_shape,
        shader,
    )?;
    let result = if partials == 1 {
        partial
    } else {
        builder.named_shader(
            [(c"partial", partial)],
            output,
            r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 sum = ucl::Init<float4>(0.0f);
  for (int part = 0; part < args.partial.Height(); ++part) {
    sum += args.partial.Read(row, part, slice);
  }
  args.output.Write(sum, row, 0, slice);
}
"#,
        )?
    };
    Ok(result)
}

pub(crate) struct PackedProjectionStage<'a> {
    pub bank_output: Shape,
    pub gate_output: Shape,
    pub down_output: Shape,
    pub gate_shader: &'a str,
    pub down: (i32, &'a str),
    pub outputs: ProjectionOutputs<'a>,
}

pub(crate) enum ProjectionOutputs<'a> {
    Separate,
    SeparateWithTail { shape: Shape, shader: &'a str },
    SeparateWithSubgroupTail { shape: Shape, shader: &'a str },
    DownOnly,
    Joined { shape: Shape, shader: &'a str },
}

#[derive(Clone, Copy)]
pub(crate) enum WordFormat {
    Float16 = 1,
    BFloat16 = 2,
}

pub(crate) struct ShaderPort<'a> {
    pub name: &'a CStr,
    pub shape: Shape,
    pub packed: Option<WordFormat>,
    pub transform: Option<&'a str>,
}

impl Builder<'_> {
    fn flat_float_input(&mut self, count: i32, packed: Option<WordFormat>) -> Result<Value> {
        if let Some(format) = packed {
            let words = self.word_input([1, 1, 1, (count + 1) / 2])?;
            self.cast_float16_words(words, count, format, true)
        } else {
            // SAFETY: the flat FP32 port has no bound storage at compile time.
            unsafe { self.input([1, 1, 1, count], None) }
        }
    }

    fn finish_flat_float(
        mut self,
        result: Value,
        count: i32,
        packed: Option<WordFormat>,
    ) -> Result<NonNull<c_void>> {
        let result = if let Some(format) = packed {
            self.cast_float16_words(result, count, format, false)?
        } else {
            result
        };
        self.finish(&[result])
    }

    fn cast_float16_words(
        &mut self,
        input: Value,
        elements: i32,
        format: WordFormat,
        unpack: bool,
    ) -> Result<Value> {
        let call = self
            .api
            .cast_float16_words
            .ok_or_else(|| invalid("packed float16 word cast is unavailable"))?;
        let width = if unpack { elements } else { (elements + 1) / 2 };
        self.value(
            "cast packed float16 words",
            [1, 1, 1, width],
            |handle, error, capacity| {
                // SAFETY: the source is a live value owned by the builder; the
                // primitive validates its dtype and extent before conversion.
                unsafe {
                    call(
                        handle,
                        input.id,
                        elements,
                        format as u32,
                        u32::from(unpack),
                        error,
                        capacity,
                    )
                }
            },
        )
    }
}

pub(crate) fn flat_float_shader(
    api: &Api,
    count: i32,
    packed: Option<WordFormat>,
    shader: &str,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    let input = builder.flat_float_input(count, packed)?;
    let output = builder.named_shader([(c"src", input)], input.shape, shader)?;
    builder.finish_flat_float(output, count, packed)
}

pub(crate) fn pairwise_distance(
    api: &Api,
    left_rows: i32,
    right_rows: i32,
    features: i32,
    shader: &str,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    let left = builder.flat_float_input(left_rows * features, None)?;
    let right = builder.flat_float_input(right_rows * features, None)?;
    let output = builder.named_shader(
        [(c"a", left), (c"b", right)],
        [1, 1, 1, left_rows * right_rows],
        shader,
    )?;
    builder.finish(&[output])
}

pub(crate) fn log_prefix(
    api: &Api,
    elements: i32,
    length: i32,
    packed: Option<WordFormat>,
    scan_shader: impl Fn(i32, bool) -> String,
    finish_shader: &str,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    let shape = [1, 1, 1, elements];
    let mut maximum = builder.flat_float_input(elements, packed)?;
    let mut tail = None;
    let mut distance = 1_i64;
    while distance < i64::from(length) {
        let mut inputs = vec![(c"src", maximum)];
        if let Some(tail) = tail {
            inputs.push((c"src_tail", tail));
        }
        let outputs = builder.multi_output_shader(
            &inputs,
            &[(c"dst", shape), (c"dst_tail", shape)],
            [(elements + 3) / 4, 1, 1],
            &scan_shader(distance as i32, tail.is_some()),
        )?;
        let [next_maximum, next_tail] = outputs.as_slice() else {
            return Err(invalid("log prefix scan must emit its maximum and tail"));
        };
        maximum = *next_maximum;
        tail = Some(*next_tail);
        distance *= 2;
    }
    let tail = tail.ok_or_else(|| invalid("log prefix scan requires an axis longer than one"))?;
    let result = builder.named_shader(
        [(c"maximum", maximum), (c"tail", tail)],
        shape,
        finish_shader,
    )?;
    builder.finish_flat_float(result, elements, packed)
}

pub(crate) struct ShaderReadout<'a> {
    pub scale: Shape,
    pub gate: Shape,
    pub source: &'a str,
}

pub(crate) struct ShaderProjection<'a> {
    pub activation: Shape,
    pub weights: Shape,
    pub output: Shape,
    pub partials: i32,
    pub source: &'a str,
}

pub(crate) struct StreamPrelude<'a> {
    pub activation: Shape,
    pub projection: (i32, &'a str),
    pub stage: PackedProjectionStage<'a>,
}

pub(crate) struct AttentionPrelude<'a> {
    pub shared_weights: Option<Shape>,
    pub qkv: ShaderProjection<'a>,
    pub rates: ShaderProjection<'a>,
    pub gate: (Shape, &'a str),
    pub decay: (Shape, &'a str),
    pub beta: (Shape, &'a str),
    pub history: (Shape, &'a str),
}

pub(crate) struct ShaderFanout<'a> {
    pub inputs: &'a [(&'a CStr, Shape)],
    pub outputs: usize,
    pub grid: [i32; 3],
    pub source: &'a str,
}

pub(crate) fn fixed_shader_graph(
    api: &Api,
    ports: &[ShaderPort<'_>],
    outputs: &[ShaderPort<'_>],
    grid: [i32; 3],
    source: &str,
    readout: Option<ShaderReadout<'_>>,
    projection: Option<ShaderProjection<'_>>,
    fanout: Option<ShaderFanout<'_>>,
    prelude: Option<AttentionPrelude<'_>>,
    stream: Option<StreamPrelude<'_>>,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    let count = |shape| {
        elements(shape)
            .filter(|&count| count < i32::MAX)
            .ok_or_else(|| invalid("packed shader tensor exceeds the word cast extent"))
    };
    let mut inputs = Vec::with_capacity(ports.len());
    let mut derived = None;
    let mut shared_weights = None;
    let mut stream_injection = None;
    let projected = if let Some(prelude) = &prelude {
        // SAFETY: activation is an unbound FP32 runtime operand.
        let shape = stream
            .as_ref()
            .map_or(prelude.qkv.activation, |stage| stage.activation);
        let activation = unsafe { builder.input(shape, None)? };
        let (qkv_weights, gate_weights) = if let Some(shape) = prelude.shared_weights {
            let weights = builder.word_input(shape)?;
            shared_weights = Some(weights);
            (weights, weights)
        } else {
            (
                builder.word_input(prelude.qkv.weights)?,
                builder.word_input(prelude.rates.weights)?,
            )
        };
        let activation = if let Some(stream) = stream {
            let emitted = append_packed_projection_chain(
                &mut builder,
                activation,
                qkv_weights,
                stream.projection,
                stream.stage,
            )?;
            let [injection, mixed] = emitted.as_slice() else {
                return Err(invalid(
                    "stream projection must emit injection and mixed activation",
                ));
            };
            if mixed.shape != prelude.qkv.activation {
                return Err(invalid(
                    "stream mixture shape differs from attention activation",
                ));
            }
            stream_injection = Some(*injection);
            *mixed
        } else {
            activation
        };
        let qkv = append_projection(
            &mut builder,
            activation,
            qkv_weights,
            prelude.qkv.output,
            prelude.qkv.partials,
            prelude.qkv.source,
        )?;
        let rates = append_projection(
            &mut builder,
            activation,
            gate_weights,
            prelude.rates.output,
            prelude.rates.partials,
            prelude.rates.source,
        )?;
        Some((qkv, rates))
    } else {
        None
    };
    let fanout_values = if let Some(fanout) = fanout {
        let inputs = fanout
            .inputs
            .iter()
            .enumerate()
            .map(|(index, &(name, shape))| {
                if index == 0
                    && let Some((qkv, _)) = projected
                {
                    return Ok((name, qkv));
                }
                // SAFETY: these are external FP32 operands with no attached constants.
                unsafe { builder.input(shape, None) }.map(|value| (name, value))
            })
            .collect::<Result<Vec<_>>>()?;
        if let (Some(prelude), Some((qkv, rates))) = (&prelude, projected) {
            let past = inputs
                .get(2)
                .ok_or_else(|| invalid("projected convolution requires input history"))?
                .1;
            let gate =
                builder.named_shader([(c"projected", qkv)], prelude.gate.0, prelude.gate.1)?;
            let decay =
                builder.named_shader([(c"projected", rates)], prelude.decay.0, prelude.decay.1)?;
            let beta =
                builder.named_shader([(c"projected", rates)], prelude.beta.0, prelude.beta.1)?;
            let history = builder.named_shader(
                [(c"projected", qkv), (c"past", past)],
                prelude.history.0,
                prelude.history.1,
            )?;
            derived = Some((gate, decay, beta, history));
        }
        let outputs: Vec<_> = ports[..fanout.outputs]
            .iter()
            .map(|p| (p.name, p.shape))
            .collect();
        builder.multi_output_shader(&inputs, &outputs, fanout.grid, fanout.source)?
    } else {
        Vec::new()
    };
    for (index, port) in ports.iter().enumerate() {
        let derived_rate = derived.and_then(|(_, decay, beta, _)| match port.name.to_bytes() {
            b"decay" => Some(decay),
            b"beta" => Some(beta),
            _ => None,
        });
        let input = if let Some(value) = derived_rate {
            value
        } else if let Some(value) = fanout_values.get(index) {
            *value
        } else if let Some(format) = port.packed {
            let count = count(port.shape)?;
            let words = builder.word_input([1, 1, 1, (count + 1) / 2])?;
            let floats = builder.cast_float16_words(words, count, format, true)?;
            builder.reshape(floats, port.shape)?
        } else {
            // SAFETY: external FP32 ports have no borrowed constant backing.
            unsafe { builder.input(port.shape, None)? }
        };
        let input = if let Some(source) = port.transform {
            builder.named_shader([(c"input", input)], port.shape, source)?
        } else {
            input
        };
        inputs.push((port.name, input));
    }
    let descriptors: Vec<_> = outputs.iter().map(|port| (port.name, port.shape)).collect();
    let mut results = builder.multi_output_shader(&inputs, &descriptors, grid, source)?;
    if let Some(readout) = readout {
        let result = results
            .first_mut()
            .ok_or_else(|| invalid("shader readout requires a primary output"))?;
        // SAFETY: additional FP32 operands have no attached constants.
        let scale = unsafe { builder.input(readout.scale, None)? };
        let gate = if let Some((gate, _, _, _)) = derived {
            gate
        } else {
            unsafe { builder.input(readout.gate, None)? }
        };
        *result = builder.named_shader(
            [(c"readout", *result), (c"scale", scale), (c"gate", gate)],
            result.shape,
            readout.source,
        )?;
    }
    if let Some(projection) = projection {
        let output = results
            .first_mut()
            .ok_or_else(|| invalid("projection requires a primary output"))?;
        let activation = builder.reshape(*output, projection.activation)?;
        let weights = if let Some(weights) = shared_weights {
            weights
        } else {
            builder.word_input(projection.weights)?
        };
        *output = append_projection(
            &mut builder,
            activation,
            weights,
            projection.output,
            projection.partials,
            projection.source,
        )?;
    }
    for (port, result) in outputs.iter().zip(&mut results) {
        let pack = |builder: &mut Builder<'_>, value: Value, format| {
            let count = count(port.shape)?;
            let flat = builder.reshape(value, [1, 1, 1, count])?;
            builder.cast_float16_words(flat, count, format, false)
        };
        if let Some(source) = port.transform {
            if let Some(format) = port.packed {
                let rounded = pack(&mut builder, *result, format)?;
                let floats =
                    builder.cast_float16_words(rounded, count(port.shape)?, format, true)?;
                *result = builder.reshape(floats, port.shape)?;
            }
            *result = builder.named_shader([(c"input", *result)], port.shape, source)?;
        }
        if let Some(format) = port.packed {
            *result = pack(&mut builder, *result, format)?;
        }
    }
    if let Some((_, _, _, history)) = derived {
        results.push(history);
    }
    if let Some(injection) = stream_injection {
        results.push(injection);
    }
    builder.finish(&results)
}

pub(crate) fn packed_projection_chain(
    api: &Api,
    activation: Shape,
    weights: Shape,
    projection: (i32, &str),
    stage: PackedProjectionStage<'_>,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    // SAFETY: the activation is an unbound runtime input.
    let activation = unsafe { builder.input(activation, None)? };
    let weights = builder.word_input(weights)?;
    let outputs =
        append_packed_projection_chain(&mut builder, activation, weights, projection, stage)?;
    builder.finish(&outputs)
}

fn append_packed_projection_chain(
    builder: &mut Builder<'_>,
    activation: Value,
    weights: Value,
    projection: (i32, &str),
    stage: PackedProjectionStage<'_>,
) -> Result<Vec<Value>> {
    let projected = append_projection(
        builder,
        activation,
        weights,
        stage.bank_output,
        projection.0,
        projection.1,
    )?;
    let gate = builder.named_shader(
        [(c"projected", projected)],
        stage.gate_output,
        stage.gate_shader,
    )?;
    if let ProjectionOutputs::SeparateWithSubgroupTail { shape, shader } = stage.outputs {
        let result = builder.subgroup_shader(
            [
                (c"x", gate),
                (c"weights", weights),
                (c"residual", activation),
            ],
            shape,
            [32, shape[2], (shape[3] - 1) / 4 + 1],
            shader,
        )?;
        return Ok(vec![projected, result]);
    }
    let down = append_projection(
        builder,
        gate,
        weights,
        stage.down_output,
        stage.down.0,
        stage.down.1,
    )?;
    Ok(match stage.outputs {
        ProjectionOutputs::Separate => vec![projected, down],
        ProjectionOutputs::SeparateWithTail { shape, shader } => {
            let result =
                builder.named_shader([(c"down", down), (c"x", activation)], shape, shader)?;
            vec![projected, result]
        }
        ProjectionOutputs::DownOnly => vec![down],
        ProjectionOutputs::SeparateWithSubgroupTail { .. } => unreachable!(),
        ProjectionOutputs::Joined { shape, shader } => {
            let joined = builder.named_shader(
                [(c"projected", projected), (c"down", down)],
                shape,
                shader,
            )?;
            vec![joined]
        }
    })
}

/// Compile a shader with FP32 activation rows and two word-buffer inputs.
pub(crate) fn packed_projection(
    api: &Api,
    subgroup: bool,
    activation: Shape,
    indices: Shape,
    weights: Shape,
    output: Shape,
    (shader, reduce): (&str, Option<(i32, &str)>),
    down: Option<(Shape, &str)>,
    mixture: Option<Shape>,
) -> Result<NonNull<c_void>> {
    let mut builder = Builder::new(api)?;
    // SAFETY: this binds a runtime input and does not read any data.
    let activation = unsafe { builder.input(activation, None)? };
    let indices = builder.word_input(indices)?;
    let weights = builder.word_input(weights)?;
    // SAFETY: mixture coefficients are an unbound runtime input.
    let coefficients = mixture
        .map(|shape| unsafe { builder.input(shape, None) })
        .transpose()?;
    let mut projection_shape = output;
    if let Some((height, _)) = reduce {
        projection_shape[1] = height;
    }
    let emit = |builder: &mut Builder<'_>, activation, shape: Shape, source| {
        let inputs = [
            (c"x", activation),
            (c"routes", indices),
            (c"weights", weights),
        ];
        if subgroup {
            builder.subgroup_shader(
                inputs,
                shape,
                [32, shape[2], (shape[3] - 1) / 4 + 1],
                source,
            )
        } else {
            builder.named_shader(inputs, shape, source)
        }
    };
    let result = emit(&mut builder, activation, projection_shape, shader)?;
    let result = if let Some((_, source)) = reduce {
        builder.named_shader([(c"partial", result)], output, source)?
    } else {
        result
    };
    let output = if let Some((shape, source)) = down {
        emit(&mut builder, result, shape, source)?
    } else {
        result
    };
    let output = if let Some(coefficients) = coefficients {
        let shape = [1, 1, coefficients.shape[2], output.shape[3]];
        builder.named_shader(
            [(c"experts", output), (c"coefficients", coefficients)],
            shape,
            r#"
MAIN_FUNCTION($0) {
  int token = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (token >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  int count = args.coefficients.Channels();
  for (int selection = 0; selection < count; ++selection) {
    float coefficient = args.coefficients.Read(token, 0, selection / 4)[selection % 4];
    result += args.experts.Read(token * count + selection, 0, slice) * coefficient;
  }
  args.output.Write(result, token, 0, slice);
}
"#,
        )?
    } else {
        output
    };
    builder.finish(&[output])
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift Rust builder: {detail}"))
}

#[derive(Clone, Copy)]
enum MatrixRight<'a> {
    Value(Value),
    Packed { shape: Shape, data: &'a [f32] },
}

#[repr(u32)]
pub(crate) enum UnaryPrimitive {
    Neg = 2,
    Sigmoid = 3,
    Sqrt = 4,
    Abs = 5,
    Exp = 6,
    Log = 7,
    Tanh = 8,
    Ceil = 9,
    Floor = 10,
    HardSwish = 11,
    Sign = 12,
    Mish = 13,
    Gelu = 14,
    GeluTanh = 15,
    Square = 16,
}

enum Command {
    Binary(Operation),
    Unary(UnaryPrimitive),
    Shrink,
    SmallAttention,
    CompareSelect,
    Slice,
    Pad(layout::PadMode),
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
            SMALL_ATTENTION => Self::SmallAttention,
            COMPARE_SELECT_CODE => Self::CompareSelect,
            SLICE => Self::Slice,
            52 => Self::Pad(layout::PadMode::Constant),
            53 => Self::Pad(layout::PadMode::Reflect),
            54 => Self::Pad(layout::PadMode::Edge),
            55 => Self::Pad(layout::PadMode::Wrap),
            6 => Self::Unary(UnaryPrimitive::Neg),
            7 => Self::Unary(UnaryPrimitive::Sigmoid),
            8 => Self::Unary(UnaryPrimitive::Sqrt),
            20 => Self::Unary(UnaryPrimitive::Abs),
            21 => Self::Unary(UnaryPrimitive::Exp),
            23 => Self::Unary(UnaryPrimitive::Tanh),
            24 => Self::Unary(UnaryPrimitive::Ceil),
            25 => Self::Unary(UnaryPrimitive::Floor),
            27 => Self::Unary(UnaryPrimitive::HardSwish),
            28 => Self::Unary(UnaryPrimitive::Sign),
            30 => Self::Unary(UnaryPrimitive::Mish),
            38 => Self::Unary(UnaryPrimitive::Gelu),
            39 => Self::Unary(UnaryPrimitive::GeluTanh),
            MATMUL => Self::MatMul,
            RESHAPE => Self::Reshape,
            EXPAND => Self::Expand,
            TRANSPOSE => Self::Transpose,
            CONCAT => Self::Concat,
            SOFTMAX => Self::Softmax,
            SHRINK => Self::Shrink,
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
        scalar: Option<f32>,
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
            Self::SmallAttention => {
                // The Rust rewrite already admitted geometry and key capacity.
                builder.named_shader(
                    [
                        (c"query", left),
                        (c"key", get(instruction.geometry[0] as u32)?),
                        (c"value", get(instruction.node.right)?),
                        (c"mask", get(instruction.geometry[1] as u32)?),
                    ],
                    output,
                    layout_shader::small_attention(),
                )
            }
            Self::CompareSelect => {
                let mut operands = [
                    (c"a", left),
                    (c"b", get(instruction.node.right)?),
                    (c"yes", get(instruction.geometry[0] as u32)?),
                    (c"no", get(instruction.geometry[1] as u32)?),
                ];
                for (name, value) in &mut operands {
                    if value
                        .shape
                        .into_iter()
                        .zip(output)
                        .any(|(a, b)| a != 1 && a != b)
                    {
                        return Err(invalid(format!(
                            "CompareSelect operand {name:?} with shape {:?} cannot broadcast to {output:?}",
                            value.shape
                        )));
                    }
                    *value = builder.tile(*value, output)?;
                }
                builder.named_shader(operands, output, layout_shader::compare_select())
            }
            Self::Slice => builder.slice(left, instruction),
            Self::Pad(mode) => builder.pad(left, mode, instruction, scalar),
            Self::Unary(op) => {
                if left.shape != output {
                    return Err(invalid(format!(
                        "unary input {:?} and output {output:?} must match",
                        left.shape
                    )));
                }
                builder.unary(left, op)
            }
            Self::Shrink => {
                if left.shape != output {
                    return Err(invalid(format!(
                        "Shrink input {:?} and output {output:?} must match",
                        left.shape
                    )));
                }
                let [bias, lambd, ..] = instruction.geometry;
                Threshold::from_geometry([bias, lambd, 0, 0]).emit(builder, left, output)
            }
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
                builder.concat(&[left, right], output, axis as usize)
            }
            Self::Softmax | Self::Rms => {
                if left.shape != output {
                    return Err(invalid(format!(
                        "normalization output {output:?} must match input {:?}",
                        left.shape
                    )));
                }
                if matches!(self, Self::Softmax) {
                    return builder.softmax(left);
                }
                builder.value("RMS normalization", output, |handle, error, capacity| {
                    // SAFETY: the operand belongs to this builder. RMS epsilon
                    // was checked and encoded by the Rust rewrite.
                    unsafe {
                        (api.rms_normalization)(
                            handle,
                            left.id,
                            f32::from_ne_bytes(instruction.geometry[0].to_ne_bytes()),
                            error,
                            capacity,
                        )
                    }
                })
            }
            Self::Mean => {
                let value = builder.channel_mean(left)?;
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
                    let scalar = if matches!(command, Command::Pad(layout::PadMode::Constant)) {
                        let id = instruction.node.right as usize;
                        let slot = inputs.get(id).zip(constants.get(id).copied().flatten());
                        slot.filter(|(input, _)| input.shape == [1; 4]).map(|(_, ptr)| {
                            // SAFETY: compilation lends the validated FP32 scalar extent.
                            unsafe { ptr.as_ptr().read() }
                        })
                    } else {
                        None
                    };
                    command.emit(&mut builder, instruction, &values, packed, scalar)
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
        Concat(u32, Vec<u32>),
        InputWords(Shape),
        CastWords(u32),
        FullyConnected(u32, u32, Vec<f32>),
        BatchedMatMul(u32, u32),
        ShapedShader(u32, u32, Shape),
        NamedShader(Vec<(u32, Vec<u8>)>, Shape),
        Unary(u32, u32),
        Slice(u32, Shape, Shape, Shape, Shape),
        Padding(u32, Shape, Shape, u32, f32),
        Outputs(Vec<Value>),
    }

    thread_local! { static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) }; }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a built Drift Metal backend and a Metal device"]
    fn projection_chains_share_builder_values_and_finalize_once() {
        use crate::{BACKEND_PATH, Backend, DeviceGraph};
        use std::{path::PathBuf, sync::Arc};

        let library =
            PathBuf::from(std::env::var_os(BACKEND_PATH).expect("select the Metal backend"));
        let backend = Arc::new(Backend::load(&library).unwrap());
        let shape = [1, 1, 1, 4];
        let mut builder = Builder::new(&backend.builder_api).unwrap();
        // SAFETY: the activation is an unbound runtime port.
        let activation = unsafe { builder.input(shape, None) }.unwrap();
        let weights = builder.word_input(shape).unwrap();
        let add = r#"
MAIN_FUNCTION($0) {
  if (ucl::GetGlobalId<2>() != 0) return;
  float amount = ucl::Convert<float>(args.weights.Read(0, 0, 0).x);
  args.output.Write(args.x.Read(0, 0, 0) + ucl::Init<float4>(amount), 0, 0, 0);
}
"#;
        let stage = || PackedProjectionStage {
            bank_output: shape,
            gate_output: shape,
            down_output: shape,
            gate_shader: r#"
MAIN_FUNCTION($0) {
  if (ucl::GetGlobalId<2>() != 0) return;
  args.output.Write(args.projected.Read(0, 0, 0) * 2.0f, 0, 0, 0);
}
"#,
            down: (1, add),
            outputs: ProjectionOutputs::Separate,
        };
        let first =
            append_packed_projection_chain(&mut builder, activation, weights, (1, add), stage())
                .unwrap();
        let second =
            append_packed_projection_chain(&mut builder, first[1], weights, (1, add), stage())
                .unwrap();
        let graph = DeviceGraph {
            handle: builder.finish(&[first[0], second[1]]).unwrap(),
            backend,
        };

        let activation = [1.0_f32, -2.0, 3.0, 0.5];
        let weights = [1_i32, 0, 0, 0];
        let mut projected = [0.0_f32; 4];
        let mut result = [0.0_f32; 4];
        let inputs = [activation.as_ptr().cast(), weights.as_ptr().cast()];
        let outputs = [projected.as_mut_ptr().cast(), result.as_mut_ptr().cast()];
        let mut error = [0; 1024];
        // SAFETY: both input and output arrays match the graph's flat ports
        // and remain live until the synchronous run returns.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                inputs.as_ptr(),
                outputs.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_eq!(
            status,
            0,
            "{}",
            diagnostic("run composed projection chains", &error)
        );
        assert_eq!(projected, [2., -1., 4., 1.5]);
        assert_eq!(result, [13., 1., 21., 11.]);
    }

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

    unsafe extern "C" fn concat_mock(
        h: Handle,
        ids: *const u32,
        count: usize,
        axis: u32,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        // SAFETY: the builder borrows the IDs for this call.
        let ids = unsafe { std::slice::from_raw_parts(ids, count) };
        unsafe { record(h, Event::Concat(axis, ids.to_vec())) }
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
    unsafe extern "C" fn reduce(
        _: Handle,
        _: u32,
        _: u32,
        _: u32,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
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

    unsafe extern "C" fn named_shader(
        h: Handle,
        inputs: *const ShaderInput,
        count: usize,
        output: *const i32,
        _: u32,
        _: *const i32,
        _: *const c_char,
        _: usize,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        // SAFETY: the mock receives the caller's live descriptor array and C strings.
        let named = unsafe { std::slice::from_raw_parts(inputs, count) }
            .iter()
            .map(|input| {
                (
                    input.id,
                    unsafe { CStr::from_ptr(input.name) }.to_bytes().to_vec(),
                )
            })
            .collect();
        // SAFETY: output points to four initialized dimensions.
        unsafe { record(h, Event::NamedShader(named, *output.cast::<Shape>())) }
    }

    unsafe extern "C" fn unary_primitive(
        h: Handle,
        op: u32,
        input: u32,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        // SAFETY: the mock builder handle is still live.
        unsafe { record(h, Event::Unary(op, input)) }
    }

    unsafe extern "C" fn strided_slice(
        h: Handle,
        input: u32,
        starts: *const i32,
        ends: *const i32,
        steps: *const i32,
        output: *const i32,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        // SAFETY: each live descriptor covers four initialized dimensions.
        unsafe {
            record(
                h,
                Event::Slice(
                    input,
                    *starts.cast(),
                    *ends.cast(),
                    *steps.cast(),
                    *output.cast(),
                ),
            )
        }
    }

    unsafe extern "C" fn padding(
        h: Handle,
        input: u32,
        before: *const i32,
        after: *const i32,
        reflect: u32,
        value: f32,
        _: *mut c_char,
        _: usize,
    ) -> u32 {
        // SAFETY: each live descriptor covers four initialized dimensions.
        unsafe {
            record(
                h,
                Event::Padding(input, *before.cast(), *after.cast(), reflect, value),
            )
        }
    }

    fn mock_api() -> Api {
        Api {
            add_subgroup_shader: None,
            add_multi_output_shader: None,
            cast_float16_words: None,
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
            concat: concat_mock,
            softmax: unary,
            reduce,
            rms_normalization: rms,
            input_i32,
            cast_i64_words_to_f32: cast_words,
            batched_matmul,
            fully_connected,
            add_shaped_gpu_operation: shaped_shader,
            add_shader: named_shader,
            unary: unary_primitive,
            strided_slice,
            padding,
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
    fn emits_small_attention_with_named_inputs_in_shader_order() {
        let shapes = [[1, 2, 3, 4], [1, 1, 4, 5], [1, 2, 5, 6], [1, 1, 3, 5]];
        let inputs = shapes.map(RegionInput::float);
        let output = [1, 2, 3, 6];
        let program = [instruction(
            SMALL_ATTENTION,
            0,
            2,
            output,
            [1, 3, 0, 0, 0, 0, 0, 0],
        )];
        let plan = [ValuePlan::Live; 5];
        let api = mock_api();
        let commands = Commands::resolve(&inputs, &program, &plan).unwrap();
        // SAFETY: no constant pointers are supplied.
        unsafe { commands.compile(&api, &inputs, &[None; 4], &program, &plan, &[4]) }.unwrap();
        let mut expected = shapes.into_iter().map(Event::Input).collect::<Vec<_>>();
        expected.push(Event::NamedShader(
            [b"query".as_slice(), b"key", b"value", b"mask"]
                .into_iter()
                .enumerate()
                .map(|(id, name)| (id as u32, name.to_vec()))
                .collect(),
            output,
        ));
        expected.push(Event::Outputs(vec![Value {
            id: 4,
            shape: output,
        }]));
        EVENTS.with(|events| assert_eq!(*events.borrow(), expected));
    }

    #[test]
    fn rust_composes_constant_pad_reverse_slice_and_unary() {
        let inputs = [RegionInput::float([1, 1, 2, 3]), RegionInput::float([1; 4])];
        let constant = 3.25;
        let output = [1, 1, 2, 3];
        let program = [
            instruction(52, 0, 1, [1, 1, 2, 5], [0, 0, 0, 1, 0, 0, 0, 1]),
            instruction(SLICE, 2, 0, output, [0, 0, 0, 4, 1, 1, 1, -2]),
            instruction(6, 3, 0, output, [0; 8]),
        ];
        let plan = [ValuePlan::Live; 5];
        let api = mock_api();
        let commands = Commands::resolve(&inputs, &program, &plan).unwrap();
        // SAFETY: the second input is a live FP32 scalar for the entire call.
        unsafe {
            commands.compile(
                &api,
                &inputs,
                &[None, Some(NonNull::from(&constant))],
                &program,
                &plan,
                &[4],
            )
        }
        .unwrap();
        EVENTS.with(|events| {
            assert_eq!(
                *events.borrow(),
                [
                    Event::Input([1, 1, 2, 3]),
                    Event::Constant([1; 4]),
                    Event::Padding(0, [0, 0, 0, 1], [0, 0, 0, 1], 0, constant),
                    Event::Transpose(2, [0, 1, 3, 2]),
                    Event::Slice(3, [0, 0, 4, 0], [1, 1, 4, 2], [1, 1, -2, 1], [1, 1, 3, 2]),
                    Event::Transpose(4, [0, 1, 3, 2]),
                    Event::Unary(2, 5),
                    Event::Outputs(vec![Value {
                        id: 6,
                        shape: output
                    }]),
                ]
            )
        });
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
