//! Synchronous Drift builder primitives and their Rust-owned graph assembly.

use std::ffi::{CStr, c_void};
use std::ptr::NonNull;

use mldrift_sys::v4 as ffi;
use onnx_runtime_ep_api::{EpError, Result};

use super::super::lowering_binary::{ElementwiseOperation, Operation, expand_left};
use super::super::shrink::Threshold;
use super::super::{diagnostic, drift};
use super::plan::{ValuePlan, elements};
use super::{
    COMPARE_SELECT_CODE, CONCAT, EXPAND, I64_CAST_REGION_INPUT, MATMUL, MEAN, RESHAPE, RMS,
    RegionInput, RegionNode, SHRINK, SLICE, SMALL_ATTENTION, SOFTMAX, TRANSPOSE,
};
use super::{layout, layout_shader, matmul_shader, projection};

type Shape = [i32; 4];
type Handle = *mut ffi::NxrtDriftBuilder;

pub(crate) struct Api {
    primitive: drift::Api,
    subgroup: bool,
    needs_gles_log: bool,
}

impl Api {
    pub(crate) fn new(primitive: drift::Api, backend_name: &str) -> Result<Self> {
        let device = drift::Device::open_device(primitive.clone(), 0)?;
        let subgroup =
            device.info()?.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32) != 0;
        Ok(Self {
            primitive,
            subgroup,
            needs_gles_log: backend_name == "opengl_es",
        })
    }

    pub(crate) fn supports_subgroup(&self) -> bool {
        self.subgroup && self.table().shader.is_some()
    }

    pub(crate) fn supports_multi_output(&self) -> bool {
        self.table().shader.is_some()
    }

    fn table(&self) -> &ffi::NxrtDriftApiV4 {
        self.primitive.table()
    }
}

fn entry<F: Copy>(function: Option<F>, name: &str) -> Result<F> {
    function.ok_or_else(|| {
        invalid(format!(
            "backend omits {name}; rebuild the Drift v4 backend"
        ))
    })
}

fn invoke<R>(
    action: &str,
    out: &mut R,
    emit: impl FnOnce(*mut R, ffi::NxrtDriftError) -> ffi::NxrtDriftStatus,
) -> Result<()> {
    let mut detail = [0; 1024];
    let status = emit(
        out,
        ffi::NxrtDriftError {
            data: detail.as_mut_ptr(),
            capacity: detail.len(),
        },
    );
    if status == ffi::NXRT_DRIFT_FFI_OK as ffi::NxrtDriftStatus {
        Ok(())
    } else {
        Err(diagnostic(&format!("{action} (status {status})"), &detail))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub(crate) struct Value {
    id: u32,
    shape: Shape,
    scalar: ffi::NxrtDriftScalar,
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
    handle: NonNull<ffi::NxrtDriftBuilder>,
    release: unsafe extern "C" fn(Handle),
    _device: drift::Device,
    input_count: usize,
}

impl Drop for Builder<'_> {
    fn drop(&mut self) {
        // SAFETY: this object uniquely owns the builder, even after compilation.
        unsafe { (self.release)(self.handle.as_ptr()) };
    }
}

impl<'a> Builder<'a> {
    pub(crate) fn new(api: &'a Api) -> Result<Self> {
        let device = drift::Device::open_device(api.primitive.clone(), 0)?;
        let create = entry(api.table().create_builder, "create_builder")?;
        let release = entry(api.table().release_builder, "release_builder")?;
        let mut raw = std::ptr::null_mut();
        invoke("create builder", &mut raw, |out, error| {
            // SAFETY: the device and writable handle slot remain live.
            unsafe { create(device.raw_device(), out, error) }
        })?;
        let handle =
            NonNull::new(raw).ok_or_else(|| invalid("create builder returned no handle"))?;
        Ok(Self {
            api,
            handle,
            release,
            _device: device,
            input_count: 0,
        })
    }

    fn value(
        &mut self,
        action: &str,
        shape: Shape,
        emit: impl FnOnce(Handle, *mut u32, ffi::NxrtDriftError) -> ffi::NxrtDriftStatus,
    ) -> Result<Value> {
        self.typed_value(action, shape, ffi::NXRT_DRIFT_FFI_F32, emit)
    }

    fn typed_value(
        &mut self,
        action: &str,
        shape: Shape,
        scalar: ffi::NxrtDriftScalar,
        emit: impl FnOnce(Handle, *mut u32, ffi::NxrtDriftError) -> ffi::NxrtDriftStatus,
    ) -> Result<Value> {
        let mut id = u32::MAX;
        invoke(action, &mut id, |out, error| {
            emit(self.handle.as_ptr(), out, error)
        })?;
        if id == u32::MAX {
            return Err(invalid(format!("{action} returned no value")));
        }
        Ok(Value { id, shape, scalar })
    }

    /// The constant must cover the full FP32 extent in `shape`.
    unsafe fn input(&mut self, shape: Shape, constant: Option<NonNull<f32>>) -> Result<Value> {
        let descriptor = ffi::NxrtDriftTensorDesc {
            bhwc: shape,
            scalar: ffi::NXRT_DRIFT_FFI_F32,
        };
        if let Some(pointer) = constant {
            // SAFETY: the caller proves the full FP32 span is live.
            unsafe { self.constant(descriptor, pointer.cast()) }
        } else {
            self.runtime_input(descriptor)
        }
    }

    pub(crate) fn float_constant(&mut self, shape: Shape, data: &[f32]) -> Result<Value> {
        if elements(shape).map(|count| count as usize) != Some(data.len()) {
            return Err(invalid(format!(
                "FP32 constant shape {shape:?} does not match {} values",
                data.len()
            )));
        }
        let data = NonNull::from(data).cast::<f32>();
        // SAFETY: the checked slice covers the entire shape and the call copies it.
        unsafe { self.input(shape, Some(data)) }
    }

    pub(crate) fn word_constant(&mut self, shape: Shape, data: &[i32]) -> Result<Value> {
        if elements(shape).map(|count| count as usize) != Some(data.len()) {
            return Err(invalid(format!(
                "INT32 constant shape {shape:?} does not match {} words",
                data.len()
            )));
        }
        let descriptor = ffi::NxrtDriftTensorDesc {
            bhwc: shape,
            scalar: ffi::NXRT_DRIFT_FFI_I32,
        };
        // SAFETY: the checked slice covers the entire shape and the call copies it.
        unsafe { self.constant(descriptor, NonNull::from(data).cast()) }
    }

    /// Data must span the complete dense FP32 or INT32 descriptor.
    unsafe fn constant(
        &mut self,
        descriptor: ffi::NxrtDriftTensorDesc,
        data: NonNull<c_void>,
    ) -> Result<Value> {
        let bytes = elements(descriptor.bhwc)
            .and_then(|count| (count as usize).checked_mul(size_of::<u32>()))
            .ok_or_else(|| invalid("32-bit constant exceeds the supported extent"))?;
        let constant = entry(self.api.table().constant, "constant")?;
        self.typed_value(
            "bind region constant",
            descriptor.bhwc,
            descriptor.scalar,
            |builder, out, error| {
                // SAFETY: caller provides the checked byte extent and the FFI copies it.
                unsafe { constant(builder, &descriptor, data.as_ptr(), bytes, out, error) }
            },
        )
    }

    fn runtime_input(&mut self, descriptor: ffi::NxrtDriftTensorDesc) -> Result<Value> {
        let input = entry(self.api.table().input, "input")?;
        let value = self.typed_value(
            "bind region input",
            descriptor.bhwc,
            descriptor.scalar,
            |builder, out, error| {
                // SAFETY: the descriptor and result remain live through the call.
                unsafe { input(builder, &descriptor, out, error) }
            },
        )?;
        self.input_count += 1;
        Ok(value)
    }

    pub(crate) fn float_input(&mut self, shape: Shape) -> Result<Value> {
        self.runtime_input(ffi::NxrtDriftTensorDesc {
            bhwc: shape,
            scalar: ffi::NXRT_DRIFT_FFI_F32,
        })
    }

    pub(crate) fn concat(&mut self, inputs: &[Value], output: Shape, axis: usize) -> Result<Value> {
        let ids: Vec<u32> = inputs.iter().map(|value| value.id).collect();
        let concat = entry(self.api.table().concat, "concat")?;
        let scalar = inputs
            .first()
            .ok_or_else(|| invalid("concat needs an input"))?
            .scalar;
        self.typed_value("concat", output, scalar, |handle, out, error| {
            // SAFETY: the IDs belong to this builder and the slice remains live.
            unsafe { concat(handle, ids.as_ptr(), ids.len(), axis as u32, out, error) }
        })
    }

    pub(crate) fn softmax(&mut self, input: Value) -> Result<Value> {
        let softmax = entry(self.api.table().softmax, "softmax")?;
        self.value("softmax", input.shape, |handle, out, error| {
            // SAFETY: the operand belongs to this builder.
            unsafe { softmax(handle, input.id, out, error) }
        })
    }

    fn channel_mean(&mut self, input: Value) -> Result<Value> {
        self.reduce(input, ReductionPrimitive::Mean, 1 << 3)
    }

    pub(crate) fn rms_normalization(&mut self, input: Value, epsilon: f32) -> Result<Value> {
        let rms = entry(self.api.table().rms_normalization, "rms_normalization")?;
        self.value("RMS normalization", input.shape, |builder, out, error| {
            // SAFETY: input belongs to this live builder.
            unsafe { rms(builder, input.id, epsilon, out, error) }
        })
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
        let reduce = entry(self.api.table().reduce, "reduce")?;
        self.value("reduce", shape, |handle, out, error| {
            // SAFETY: the input belongs to this builder and the mask selects valid BHWC axes.
            unsafe { reduce(handle, operation as u32, input.id, axes_mask, out, error) }
        })
    }

    pub(crate) fn unary(&mut self, input: Value, operation: UnaryPrimitive) -> Result<Value> {
        if self.api.needs_gles_log && matches!(operation, UnaryPrimitive::Log) {
            return self.named_shader(
                [(c"src", input)],
                input.shape,
                crate::unary_shader::GLES_LOG,
            );
        }
        let unary = entry(self.api.table().unary, "unary")?;
        self.value("unary", input.shape, |handle, out, error| {
            // SAFETY: the operand belongs to this builder and the operation is ABI-typed.
            unsafe { unary(handle, operation as u32, input.id, out, error) }
        })
    }

    pub(crate) fn add(&mut self, left: Value, right: Value) -> Result<Value> {
        if left.shape != right.shape {
            return Err(invalid(format!(
                "cannot add {:?} and {:?}; reshape both operands to the same BHWC shape",
                left.shape, right.shape
            )));
        }
        self.elementwise(ElementwiseOperation::Add, left, right, left.shape)
    }

    pub(crate) fn elementwise(
        &mut self,
        operation: ElementwiseOperation,
        left: Value,
        right: Value,
        output: Shape,
    ) -> Result<Value> {
        let code = match operation {
            ElementwiseOperation::Add => ffi::NXRT_DRIFT_FFI_ADD,
            ElementwiseOperation::Mul => ffi::NXRT_DRIFT_FFI_MUL,
            ElementwiseOperation::Div => ffi::NXRT_DRIFT_FFI_DIV,
            ElementwiseOperation::Sub => ffi::NXRT_DRIFT_FFI_SUB,
        };
        let binary = entry(self.api.table().binary, "binary")?;
        self.value("emit binary", output, |handle, out, error| {
            // SAFETY: both operands belong to this builder.
            unsafe { binary(handle, code, left.id, right.id, out, error) }
        })
    }

    pub(crate) fn broadcast_binary(
        &mut self,
        op: Operation,
        left: Value,
        right: Value,
        output: Shape,
    ) -> Result<Value> {
        let left = if expand_left(left.shape, right.shape, output).map_err(invalid)? {
            self.tile(left, output)?
        } else {
            left
        };
        match op {
            Operation::Elementwise(op) => self.elementwise(op, left, right, output),
            Operation::Shader(shader) => self.named_shader(
                [(c"left", left), (c"right", right)],
                output,
                &shader.source(right.shape, output),
            ),
        }
    }

    pub(crate) fn transpose(
        &mut self,
        input: Value,
        permutation: Shape,
        output: Shape,
    ) -> Result<Value> {
        let transpose = entry(self.api.table().transpose, "transpose")?;
        let axes = permutation.map(|axis| axis as u32);
        self.typed_value("transpose", output, input.scalar, |handle, out, error| {
            // SAFETY: input belongs to this builder and axes remains live.
            unsafe { transpose(handle, input.id, axes.as_ptr(), out, error) }
        })
    }

    pub(crate) fn tile(&mut self, input: Value, output: Shape) -> Result<Value> {
        if input.shape == output {
            return Ok(input);
        }
        let tile = entry(self.api.table().tile, "tile")?;
        self.typed_value("tile", output, input.scalar, |handle, out, error| {
            // SAFETY: input belongs to this builder and the output shape remains live.
            unsafe { tile(handle, input.id, output.as_ptr(), out, error) }
        })
    }

    pub(crate) fn reshape(&mut self, input: Value, output: Shape) -> Result<Value> {
        if input.shape == output {
            return Ok(input);
        }
        if elements(input.shape) != elements(output) {
            return Err(invalid(format!(
                "reshape from {:?} to {output:?} changes the number of elements; use an equal-size shape",
                input.shape
            )));
        }
        let reshape = entry(self.api.table().reshape, "reshape")?;
        self.typed_value("reshape", output, input.scalar, |handle, out, error| {
            // SAFETY: input belongs to this builder and the output shape remains live.
            unsafe { reshape(handle, input.id, output.as_ptr(), out, error) }
        })
    }

    pub(crate) fn word_input(&mut self, shape: Shape) -> Result<Value> {
        self.runtime_input(ffi::NxrtDriftTensorDesc {
            bhwc: shape,
            scalar: ffi::NXRT_DRIFT_FFI_I32,
        })
    }

    pub(crate) fn i64_import(&mut self, output: Shape) -> Result<Value> {
        let count = elements(output)
            .filter(|&count| count <= (i32::MAX - 3) / 4)
            .ok_or_else(|| {
                invalid("INT64 input exceeds word cast capacity; use a smaller tensor")
            })?;
        let input = self.word_input([1, 1, count, 2])?;
        let result = self.named_shader(
            [(c"source", input)],
            [1, 1, count, 1],
            super::word_cast_shader::I64_TO_F32,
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
                let fully_connected = entry(self.api.table().fully_connected, "fully_connected")?;
                self.value(
                    "fully connected",
                    [1, 1, batch * rows, columns],
                    |handle, out, error| {
                        // SAFETY: the primitive invokes fill_ohwi synchronously with the live context.
                        unsafe {
                            fully_connected(
                                handle,
                                flat.id,
                                columns as u32,
                                std::ptr::from_ref(&weights).cast_mut().cast(),
                                Some(projection::fill_ohwi),
                                out,
                                error,
                            )
                        }
                    },
                )?
            }
            MatrixRight::Value(right) => {
                let left = self.reshape(left, geometry.left)?;
                let right = self.reshape(right, geometry.right)?;
                if geometry.uses_direct_shader() {
                    self.named_shader(
                        [(c"left", left), (c"right", right)],
                        geometry.output,
                        &matmul_shader::source(geometry.left, geometry.right),
                    )?
                } else {
                    self.dynamic_matmul(left, right, geometry.output)?
                }
            }
        };
        self.reshape(result, output)
    }

    pub(crate) fn fully_connected_ohwi(
        &mut self,
        input: Value,
        columns: i32,
        weights: &[f32],
    ) -> Result<Value> {
        let [b, h, w, channels] = input.shape;
        if (channels as usize).checked_mul(columns as usize) != Some(weights.len()) {
            return Err(invalid(
                "fully connected weights must cover input channels by output channels",
            ));
        }
        let compile = entry(self.api.table().fully_connected, "fully_connected")?;
        self.value(
            "fully connected",
            [b, h, w, columns],
            |handle, out, error| {
                // SAFETY: The native builder invokes the copy synchronously with the live slice reference.
                unsafe {
                    compile(
                        handle,
                        input.id,
                        columns as u32,
                        std::ptr::from_ref(&weights).cast_mut().cast(),
                        Some(copy_ohwi),
                        out,
                        error,
                    )
                }
            },
        )
    }

    pub(crate) fn batched_matmul(
        &mut self,
        left: Value,
        right: Value,
        output: Shape,
    ) -> Result<Value> {
        let matmul = entry(self.api.table().matmul, "matmul")?;
        self.value("batched MatMul", output, |handle, out, error| {
            // SAFETY: both canonical operands belong to the live builder.
            unsafe { matmul(handle, left.id, right.id, out, error) }
        })
    }

    fn dynamic_matmul(&mut self, left: Value, right: Value, output: Shape) -> Result<Value> {
        if left.shape[2] == 1 && self.api.supports_subgroup() {
            let grid = [32, output[1], (output[3] - 1) / 4 + 1];
            return self.subgroup_shader(
                [(c"left", left), (c"right", right)],
                output,
                grid,
                matmul_shader::DECODE,
            );
        }
        self.batched_matmul(left, right, output)
    }

    fn subgroup_shader<const N: usize>(
        &mut self,
        inputs: [(&CStr, Value); N],
        output: Shape,
        grid: [i32; 3],
        source: &str,
    ) -> Result<Value> {
        if !self.api.supports_subgroup() {
            return Err(invalid(
                "32-wide subgroup shader is unavailable on this device",
            ));
        }
        self.single_shader(
            &inputs,
            output,
            ShaderStorage::Float32,
            Some(grid),
            [32, 1, 1],
            source,
        )
    }

    fn multi_output_shader(
        &mut self,
        inputs: &[(&CStr, Value)],
        outputs: &[(&CStr, Shape)],
        grid: [i32; 3],
        source: &str,
    ) -> Result<Vec<Value>> {
        let descriptors: Vec<_> = outputs
            .iter()
            .map(|(name, shape)| ffi::NxrtDriftShaderOutputV1 {
                name: name.as_ptr(),
                tensor: ffi::NxrtDriftTensorDesc {
                    bhwc: *shape,
                    scalar: ffi::NXRT_DRIFT_FFI_F32,
                },
            })
            .collect();
        self.shader(inputs, &descriptors, Some(grid), [0; 3], source)
    }

    pub(crate) fn named_shader<'name>(
        &mut self,
        inputs: impl AsRef<[(&'name CStr, Value)]>,
        output: Shape,
        source: &str,
    ) -> Result<Value> {
        self.named_shader_grid(inputs, output, None, source)
    }

    pub(crate) fn named_shader_grid<'name>(
        &mut self,
        inputs: impl AsRef<[(&'name CStr, Value)]>,
        output: Shape,
        grid: Option<[i32; 3]>,
        source: &str,
    ) -> Result<Value> {
        self.single_shader(
            inputs.as_ref(),
            output,
            ShaderStorage::Float32,
            grid,
            [0; 3],
            source,
        )
    }

    pub(crate) fn named_word_shader<'name>(
        &mut self,
        inputs: impl AsRef<[(&'name CStr, Value)]>,
        output: Shape,
        grid: Option<[i32; 3]>,
        source: &str,
    ) -> Result<Value> {
        self.single_shader(
            inputs.as_ref(),
            output,
            ShaderStorage::Int32,
            grid,
            [0; 3],
            source,
        )
    }

    fn single_shader(
        &mut self,
        inputs: &[(&CStr, Value)],
        output: Shape,
        storage: ShaderStorage,
        grid: Option<[i32; 3]>,
        group: [u32; 3],
        source: &str,
    ) -> Result<Value> {
        let descriptors = [ffi::NxrtDriftShaderOutputV1 {
            name: c"output".as_ptr(),
            tensor: ffi::NxrtDriftTensorDesc {
                bhwc: output,
                scalar: storage as u32,
            },
        }];
        let values = self.shader(inputs, &descriptors, grid, group, source)?;
        let [value] = values.as_slice() else {
            return Err(invalid(
                "single-output shader did not emit exactly one value",
            ));
        };
        Ok(*value)
    }

    pub(crate) fn shader(
        &mut self,
        inputs: &[(&CStr, Value)],
        outputs: &[ffi::NxrtDriftShaderOutputV1],
        grid: Option<[i32; 3]>,
        group: [u32; 3],
        source: &str,
    ) -> Result<Vec<Value>> {
        let inputs: Vec<_> = inputs
            .iter()
            .map(|(name, value)| ffi::NxrtDriftShaderInputV1 {
                name: name.as_ptr(),
                value: value.id,
            })
            .collect();
        let shader = ffi::NxrtDriftShaderV1 {
            source: source.as_ptr().cast(),
            source_bytes: source.len(),
            inputs: inputs.as_ptr(),
            input_count: inputs.len(),
            outputs: outputs.as_ptr(),
            output_count: outputs.len(),
            grid: grid.map_or([0; 3], |axes| axes.map(|axis| axis as u32)),
            group,
        };
        let emit = entry(self.api.table().shader, "shader")?;
        let mut values = vec![u32::MAX; outputs.len()];
        let mut ids = values.as_mut_ptr();
        invoke("add named shader", &mut ids, |out, error| {
            // SAFETY: the live builder owns all input IDs. Descriptors, strings
            // and writable output slots span the declared counts for this call.
            unsafe { emit(self.handle.as_ptr(), &shader, *out, error) }
        })?;
        values
            .into_iter()
            .zip(outputs)
            .map(|(id, output)| {
                if id == u32::MAX {
                    return Err(invalid("shader did not initialize every output value"));
                }
                Ok(Value {
                    id,
                    shape: output.tensor.bhwc,
                    scalar: output.tensor.scalar,
                })
            })
            .collect()
    }

    fn slice(&mut self, input: Value, instruction: &RegionNode) -> Result<Value> {
        self.slice_value(input, instruction.output, instruction.geometry)
    }

    pub(crate) fn slice_value(
        &mut self,
        input: Value,
        output: Shape,
        geometry: [i32; 8],
    ) -> Result<Value> {
        let slice = layout::Slice::new(input.shape, output, geometry)?;
        let swap = |builder: &mut Self, value: Value| {
            let permutation = layout::SWAP_WIDTH_CHANNELS;
            builder.transpose(
                value,
                permutation,
                permutation.map(|axis| value.shape[axis as usize]),
            )
        };
        let input = if slice.swap {
            swap(self, input)?
        } else {
            input
        };
        let ends: Shape = std::array::from_fn(|axis| {
            let step = slice.steps[axis];
            if step < 0 {
                // The planner validates the last selected index. v4 expects
                // the normalized exclusive end, including -1 at index zero.
                slice.starts[axis] + step * (slice.output[axis] - 1) - 1
            } else {
                slice.ends[axis]
            }
        });
        let call = entry(self.api.table().slice, "slice")?;
        let output =
            self.typed_value("slice", slice.output, input.scalar, |handle, out, error| {
                // SAFETY: the input belongs to this builder and the layout planner
                // supplied validated, borrowed four-axis descriptors.
                unsafe {
                    call(
                        handle,
                        input.id,
                        slice.starts.as_ptr(),
                        ends.as_ptr(),
                        slice.steps.as_ptr(),
                        out,
                        error,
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
                if value.to_bits() != 0 {
                    return self.named_shader(
                        [(c"src", input)],
                        output,
                        &constant_pad_shader(pad.before, value.to_bits()),
                    );
                }
                let call = entry(self.api.table().pad, "pad")?;
                self.value("pad", output, |handle, out, error| {
                    // SAFETY: input, descriptors and error buffer remain live during the call.
                    unsafe {
                        call(
                            handle,
                            input.id,
                            pad.before.as_ptr(),
                            pad.after.as_ptr(),
                            u32::from(matches!(mode, Reflect)),
                            value.to_bits(),
                            out,
                            error,
                        )
                    }
                })
            }
        }
    }

    pub(crate) fn finish(self, outputs: &[Value]) -> Result<crate::drift::HostExecutable> {
        let describe = entry(self.api.table().value_desc, "value_desc")?;
        for (index, value) in outputs.iter().enumerate() {
            let mut descriptor = ffi::NxrtDriftTensorDesc {
                bhwc: [0; 4],
                scalar: u32::MAX,
            };
            invoke("describe region output", &mut descriptor, |out, error| {
                // SAFETY: the builder owns the value and the writable descriptor is live.
                unsafe { describe(self.handle.as_ptr(), value.id, out, error) }
            })?;
            if descriptor.bhwc != value.shape || descriptor.scalar != value.scalar {
                return Err(invalid(format!(
                    "output {index} has shape {:?} and scalar {}, expected {:?} and scalar {}",
                    descriptor.bhwc, descriptor.scalar, value.shape, value.scalar,
                )));
            }
        }
        let ids: Vec<_> = outputs.iter().map(|value| value.id).collect();
        // SAFETY: the API created this live builder and all IDs above were
        // checked against its descriptors.
        unsafe {
            drift::HostExecutable::compile(&self.api.primitive, self.handle, self.input_count, &ids)
        }
    }
}

/// Keep nonzero constant fills bit-exact across backends that format Pad scalars.
fn constant_pad_shader(before: Shape, bits: u32) -> String {
    let [pad_b, pad_h, pad_w, pad_c] = before;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
  int src_b = b - {pad_b};
  int src_y = y - {pad_h};
  int src_x = x - {pad_w};
  float4 result = ucl::Init<float4>(ucl::Reinterpret<uint, float>(0x{bits:08x}u));
  if (src_b >= 0 && src_b < args.src.Batch() &&
      src_y >= 0 && src_y < args.src.Height() &&
      src_x >= 0 && src_x < args.src.Width()) {{
    for (int lane = 0; lane < 4; ++lane) {{
      int channel = s * 4 + lane;
      int src_c = channel - {pad_c};
      if (channel < args.output.Channels() && src_c >= 0 && src_c < args.src.Channels()) {{
        float4 source = args.src.Read(src_x, src_y, src_c / 4, src_b);
        result[lane] = source[src_c % 4];
      }}
    }}
  }}
  args.output.Write(result, x, y, s, b);
}}
"#
    )
}

#[repr(u32)]
enum ShaderStorage {
    Float32 = 0,
    Int32 = 1,
}

pub(crate) fn broadcast(
    api: &Api,
    code: u32,
    left: Shape,
    right: Shape,
    output: Shape,
) -> Result<crate::drift::HostExecutable> {
    let op = Operation::from_opcode(code).map_err(invalid)?;
    let mut builder = Builder::new(api)?;
    let left = builder.float_input(left)?;
    let right = builder.float_input(right)?;
    let result = builder.broadcast_binary(op, left, right, output)?;
    builder.finish(&[result])
}

pub(crate) fn copy_words(api: &Api, words: i32) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    let source = builder.word_input([1, 1, 1, words])?;
    builder.finish(&[source])
}

pub(crate) fn word_shader<const N: usize>(
    api: &Api,
    inputs: [(&CStr, Shape); N],
    output: Shape,
    source: &str,
) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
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

pub(crate) fn matrix_product(api: &Api, dims: [i32; 5]) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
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
    Axis(crate::LayoutOp, Shape),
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
) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    // SAFETY: this declares an unbound FP32 runtime input port.
    let input = unsafe { builder.input(shape, None)? };
    let result = match primitive {
        LayoutPrimitive::Transpose(perm) => {
            let output = perm.map(|axis| shape[axis as usize]);
            builder.transpose(input, perm, output)?
        }
        LayoutPrimitive::Softmax => builder.softmax(input)?,
        LayoutPrimitive::ChannelMean => builder.channel_mean(input)?,
        LayoutPrimitive::Shrink(threshold) => threshold.emit(&mut builder, input, shape)?,
        LayoutPrimitive::Axis(op, geometry) => {
            super::axis_layout::emit(&mut builder, input, op, geometry)?
        }
        LayoutPrimitive::Tile(output) => builder.tile(input, output)?,
    };
    builder.finish(&[result])
}

pub(crate) fn expand(
    api: &Api,
    input: Shape,
    output: Shape,
) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    // SAFETY: the runtime inputs are descriptors without borrowed constants.
    let x = unsafe { builder.input(activation, None)? };
    let weights = builder.word_input(weights)?;
    let rhs = builder.named_shader(
        [(c"weights", weights)],
        [1, 1, activation[3], output[3]],
        shader,
    )?;
    let result = builder.batched_matmul(x, rhs, output)?;
    builder.finish(&[result])
}

/// Compile a shader whose 32-wide subgroup produces four output channels.
pub(crate) fn subgroup_matrix(
    api: &Api,
    activation: Shape,
    weights: Shape,
    output: Shape,
    source: &str,
) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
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

#[derive(Clone, Copy, PartialEq, Eq)]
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
    pub(crate) fn flat_float_input(
        &mut self,
        count: i32,
        packed: Option<WordFormat>,
    ) -> Result<Value> {
        if let Some(format) = packed {
            let words = self.word_input([1, 1, 1, (count + 1) / 2])?;
            self.cast_float16_words(words, count, format, true)
        } else {
            // SAFETY: the flat FP32 port has no bound storage at compile time.
            unsafe { self.input([1, 1, 1, count], None) }
        }
    }

    pub(crate) fn finish_flat_float(
        mut self,
        result: Value,
        count: i32,
        packed: Option<WordFormat>,
    ) -> Result<crate::drift::HostExecutable> {
        let result = if let Some(format) = packed {
            self.cast_float16_words(result, count, format, false)?
        } else {
            result
        };
        self.finish(&[result])
    }

    pub(crate) fn cast_float16_words(
        &mut self,
        input: Value,
        elements: i32,
        format: WordFormat,
        unpack: bool,
    ) -> Result<Value> {
        let words = elements
            .checked_sub(1)
            .filter(|&last| last >= 0)
            .map(|last| last / 2 + 1)
            .ok_or_else(|| invalid("packed FP16/BF16 cast requires a positive element count"))?;
        let (source_width, source_storage, width, output_storage) = if unpack {
            (
                words,
                ffi::NXRT_DRIFT_FFI_I32,
                elements,
                ShaderStorage::Float32,
            )
        } else {
            (
                elements,
                ffi::NXRT_DRIFT_FFI_F32,
                words,
                ShaderStorage::Int32,
            )
        };
        if input.shape != [1, 1, 1, source_width] || input.scalar != source_storage {
            return Err(invalid(format!(
                "packed FP16/BF16 cast expected a flat input of width {source_width} and storage {source_storage}, got {:?} and storage {}",
                input.shape, input.scalar
            )));
        }
        let (grid, source) = super::word_cast_shader::packed(width, format, unpack);
        self.single_shader(
            &[(c"src", input)],
            [1, 1, 1, width],
            output_storage,
            Some(grid),
            [0; 3],
            &source,
        )
    }
}

pub(crate) fn flat_float_shader(
    api: &Api,
    count: i32,
    packed: Option<WordFormat>,
    shader: &str,
) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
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
) -> Result<crate::drift::HostExecutable> {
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
    Axis(crate::LayoutOp),
    UnaryShader(u32),
    Convolution { transposed: bool },
    Pool(u32),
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
            super::LOG_SOFTMAX => Self::Axis(crate::LayoutOp::LogSoftmax),
            super::HARDMAX => Self::Axis(crate::LayoutOp::Hardmax),
            super::LP_NORMALIZATION => Self::Axis(crate::LayoutOp::LpNormalization),
            super::LRN_HEIGHT => Self::Axis(crate::LayoutOp::LrnHeight),
            super::LRN_WIDTH => Self::Axis(crate::LayoutOp::LrnWidth),
            super::LRN_CHANNELS => Self::Axis(crate::LayoutOp::LrnChannels),
            super::MEAN_VARIANCE_NORMALIZATION => {
                Self::Axis(crate::LayoutOp::MeanVarianceNormalization)
            }
            SMALL_ATTENTION => Self::SmallAttention,
            COMPARE_SELECT_CODE => Self::CompareSelect,
            SLICE => Self::Slice,
            52 => Self::Pad(layout::PadMode::Constant),
            53 => Self::Pad(layout::PadMode::Reflect),
            54 => Self::Pad(layout::PadMode::Edge),
            55 => Self::Pad(layout::PadMode::Wrap),
            4 | 5 | 22 | 26 | 31..=37 | 50 | 51 | 64..=68 => Self::UnaryShader(opcode),
            42 | 56 => Self::Convolution {
                transposed: opcode == 56,
            },
            43..=45 | 70 => Self::Pool(opcode),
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
        match self {
            Self::Axis(op) => {
                let [a, b, c, d, ..] = instruction.geometry;
                super::axis_layout::emit(builder, left, op, [a, b, c, d])
            }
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
            Self::UnaryShader(opcode) => crate::unary_shader::emit(builder, left, opcode),
            Self::Convolution { transposed } => super::spatial::convolution(
                builder,
                left,
                get(instruction.node.right)?,
                output,
                instruction.geometry,
                transposed,
            ),
            Self::Pool(opcode) => {
                super::spatial::pool(builder, left, output, instruction.geometry, opcode)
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
                builder.broadcast_binary(op, left, right, output)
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
                builder.transpose(left, permutation, output)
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
                builder.rms_normalization(left, f32::from_bits(instruction.geometry[0] as u32))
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
    /// Resolve live instructions before allocating a native builder.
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
    ) -> Result<crate::drift::HostExecutable> {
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

unsafe extern "C" fn copy_ohwi(context: *mut c_void, destination: *mut f32, len: usize) -> i32 {
    // SAFETY: fully_connected_ohwi lends the slice reference through synchronous compilation.
    let weights = unsafe { &*context.cast::<&[f32]>() };
    if destination.is_null() || weights.len() != len {
        return 1;
    }
    // SAFETY: the primitive supplies a writable nonaliasing destination of len elements.
    unsafe { std::ptr::copy_nonoverlapping(weights.as_ptr(), destination, len) };
    0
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
        FullyConnected(u32, u32, Vec<f32>),
        BatchedMatMul(u32, u32),
        NamedShader(Vec<(u32, Vec<u8>)>, Shape),
        Unary(u32, u32),
        Slice(u32, Shape, Shape, Shape, Shape),
        Padding(u32, Shape, Shape, u32, f32),
        Outputs(Vec<(u32, Shape)>),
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
        let status = unsafe { graph.handle.run(&inputs, &outputs, &mut error) };
        assert_eq!(
            status,
            0,
            "{}",
            diagnostic("run composed projection chains", &error)
        );
        assert_eq!(projected, [2., -1., 4., 1.5]);
        assert_eq!(result, [13., 1., 21., 11.]);
    }

    #[derive(Default)]
    struct MockBuilder {
        events: Vec<Event>,
        values: Vec<ffi::NxrtDriftTensorDesc>,
    }

    unsafe extern "C" fn open_device(
        _: u32,
        out: *mut *mut ffi::NxrtDriftDevice,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: the mock device is opaque and never dereferenced by the fixture.
        unsafe { *out = NonNull::<ffi::NxrtDriftDevice>::dangling().as_ptr() };
        0
    }

    unsafe extern "C" fn release_device(_: *mut ffi::NxrtDriftDevice) {}

    unsafe extern "C" fn create(
        _: *mut ffi::NxrtDriftDevice,
        out: *mut Handle,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: the output slot belongs to the live fixture call.
        unsafe { *out = Box::into_raw(Box::<MockBuilder>::default()).cast() };
        0
    }

    unsafe extern "C" fn release(handle: Handle) {
        // SAFETY: the mock builder owns this allocation until its one release.
        let builder = unsafe { Box::from_raw(handle.cast::<MockBuilder>()) };
        EVENTS.with(|sink| *sink.borrow_mut() = builder.events);
    }

    unsafe fn get(handle: Handle, value: u32) -> ffi::NxrtDriftTensorDesc {
        // SAFETY: callbacks receive the live mock and only previously emitted IDs.
        unsafe { (&*handle.cast::<MockBuilder>()).values[value as usize] }
    }

    unsafe fn record(
        handle: Handle,
        out: *mut u32,
        tensor: ffi::NxrtDriftTensorDesc,
        event: Event,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: test callbacks receive the unique live mock and writable result.
        let builder = unsafe { &mut *handle.cast::<MockBuilder>() };
        unsafe { *out = builder.values.len() as u32 };
        builder.values.push(tensor);
        builder.events.push(event);
        0
    }

    unsafe extern "C" fn input(
        h: Handle,
        tensor: *const ffi::NxrtDriftTensorDesc,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: the descriptor is initialized and live through the call.
        let tensor = unsafe { *tensor };
        let event = if tensor.scalar == ffi::NXRT_DRIFT_FFI_I32 {
            Event::InputWords(tensor.bhwc)
        } else {
            Event::Input(tensor.bhwc)
        };
        unsafe { record(h, out, tensor, event) }
    }

    unsafe extern "C" fn constant(
        h: Handle,
        tensor: *const ffi::NxrtDriftTensorDesc,
        _: *const c_void,
        _: usize,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: the live descriptor and the result slot belong to the caller.
        unsafe { record(h, out, *tensor, Event::Constant((*tensor).bhwc)) }
    }

    macro_rules! geometry_mock {
        ($name:ident, $variant:ident) => {
            unsafe extern "C" fn $name(
                h: Handle,
                id: u32,
                data: *const i32,
                out: *mut u32,
                _: ffi::NxrtDriftError,
            ) -> ffi::NxrtDriftStatus {
                // SAFETY: the source ID and four-axis descriptor are live.
                let mut tensor = unsafe { get(h, id) };
                tensor.bhwc = unsafe { *data.cast::<Shape>() };
                unsafe { record(h, out, tensor, Event::$variant(id, tensor.bhwc)) }
            }
        };
    }
    geometry_mock!(reshape, Reshape);
    geometry_mock!(tile, Tile);

    unsafe extern "C" fn transpose(
        h: Handle,
        id: u32,
        axes: *const u32,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: input ID and axes belong to the live mock invocation.
        let mut tensor = unsafe { get(h, id) };
        let permutation = unsafe { *axes.cast::<[u32; 4]>() }.map(|axis| axis as i32);
        tensor.bhwc = permutation.map(|axis| tensor.bhwc[axis as usize]);
        unsafe { record(h, out, tensor, Event::Transpose(id, permutation)) }
    }

    unsafe extern "C" fn elementwise(
        h: Handle,
        primitive: u32,
        left: u32,
        right: u32,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: the mock inputs belong to this builder.
        unsafe {
            record(
                h,
                out,
                get(h, left),
                Event::Elementwise(primitive, left, right),
            )
        }
    }

    unsafe extern "C" fn describe(
        h: Handle,
        id: u32,
        out: *mut ffi::NxrtDriftTensorDesc,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: the live mock owns the value, and out is writable.
        unsafe { *out = get(h, id) };
        0
    }

    unsafe extern "C" fn compile(
        h: Handle,
        ids: *const u32,
        count: usize,
        out: *mut *mut ffi::NxrtDriftExecutable,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: the mock builder borrows exactly count live value IDs.
        let outputs = unsafe { std::slice::from_raw_parts(ids, count) }
            .iter()
            .map(|&id| (id, unsafe { get(h, id) }.bhwc))
            .collect();
        unsafe {
            (&mut *h.cast::<MockBuilder>())
                .events
                .push(Event::Outputs(outputs))
        };
        unsafe { *out = NonNull::<ffi::NxrtDriftExecutable>::dangling().as_ptr() };
        0
    }

    unsafe extern "C" fn fully_connected(
        h: Handle,
        id: u32,
        columns: u32,
        context: *mut c_void,
        fill: ffi::NxrtDriftFillWeightsV1,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        let mut tensor = unsafe { get(h, id) };
        let mut weights = vec![0.0; tensor.bhwc[3] as usize * columns as usize];
        let fill = fill.expect("the builder supplies a weight callback");
        // SAFETY: the callback borrows a temporary buffer with the exact weight extent.
        if unsafe { fill(context, weights.as_mut_ptr(), weights.len()) } != 0 {
            return ffi::NXRT_DRIFT_FFI_DEVICE_ERROR as ffi::NxrtDriftStatus;
        }
        tensor.bhwc[3] = columns as i32;
        unsafe { record(h, out, tensor, Event::FullyConnected(id, columns, weights)) }
    }

    unsafe extern "C" fn batched_matmul(
        h: Handle,
        left: u32,
        right: u32,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        let mut tensor = unsafe { get(h, left) };
        tensor.bhwc[3] = unsafe { get(h, right) }.bhwc[3];
        unsafe { record(h, out, tensor, Event::BatchedMatMul(left, right)) }
    }

    unsafe extern "C" fn named_shader(
        h: Handle,
        shader: *const ffi::NxrtDriftShaderV1,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: the mock receives initialized descriptors, outputs, and C string names.
        let shader = unsafe { &*shader };
        let named: Vec<_> =
            unsafe { std::slice::from_raw_parts(shader.inputs, shader.input_count) }
                .iter()
                .map(|input| {
                    (
                        input.value,
                        unsafe { CStr::from_ptr(input.name) }.to_bytes().to_vec(),
                    )
                })
                .collect();
        for (i, output) in
            unsafe { std::slice::from_raw_parts(shader.outputs, shader.output_count) }
                .iter()
                .enumerate()
        {
            unsafe {
                record(
                    h,
                    out.add(i),
                    output.tensor,
                    Event::NamedShader(named.clone(), output.tensor.bhwc),
                )
            };
        }
        0
    }

    unsafe extern "C" fn unary_primitive(
        h: Handle,
        op: u32,
        input: u32,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        unsafe { record(h, out, get(h, input), Event::Unary(op, input)) }
    }

    unsafe extern "C" fn strided_slice(
        h: Handle,
        input: u32,
        starts: *const i32,
        ends: *const i32,
        steps: *const i32,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: each live descriptor has four initialized axis coordinates.
        let (starts, ends, steps) = unsafe {
            (
                *starts.cast::<Shape>(),
                *ends.cast::<Shape>(),
                *steps.cast::<Shape>(),
            )
        };
        let mut tensor = unsafe { get(h, input) };
        tensor.bhwc = std::array::from_fn(|axis| {
            ((ends[axis] - starts[axis]).abs() - 1) / steps[axis].abs() + 1
        });
        unsafe {
            record(
                h,
                out,
                tensor,
                Event::Slice(input, starts, ends, steps, tensor.bhwc),
            )
        }
    }

    unsafe extern "C" fn padding(
        h: Handle,
        input: u32,
        before: *const i32,
        after: *const i32,
        reflect: u32,
        value: u32,
        out: *mut u32,
        _: ffi::NxrtDriftError,
    ) -> ffi::NxrtDriftStatus {
        // SAFETY: each live pad descriptor covers four initialized dimensions.
        let (before, after) = unsafe { (*before.cast::<Shape>(), *after.cast::<Shape>()) };
        let mut tensor = unsafe { get(h, input) };
        for axis in 0..4 {
            tensor.bhwc[axis] += before[axis] + after[axis];
        }
        unsafe {
            record(
                h,
                out,
                tensor,
                Event::Padding(input, before, after, reflect, f32::from_bits(value)),
            )
        }
    }

    thread_local! {
        static RELEASED_EXECUTABLES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    unsafe extern "C" fn release_executable(_: *mut ffi::NxrtDriftExecutable) {
        RELEASED_EXECUTABLES.with(|count| count.set(count.get() + 1));
    }

    #[test]
    fn host_executable_releases_once_after_its_builder_and_api_drop() {
        RELEASED_EXECUTABLES.with(|count| count.set(0));
        let graph = {
            let api = mock_api();
            copy_words(&api, 4).unwrap()
        };
        RELEASED_EXECUTABLES.with(|count| assert_eq!(count.get(), 0));
        drop(graph);
        RELEASED_EXECUTABLES.with(|count| assert_eq!(count.get(), 1));
    }

    #[test]
    fn host_dispatch_rejects_missing_ports_before_calling_native() {
        let api = mock_api();
        let graph = copy_words(&api, 4).unwrap();
        let mut detail = [0; 128];
        // SAFETY: there are no buffers and mismatched counts prevent dispatch.
        let status = unsafe { graph.run(&[], &[], &mut detail) };
        assert_eq!(status, ffi::NXRT_DRIFT_FFI_INVALID_ARGUMENT as i32);
        assert!(crate::native_detail(&detail).contains("expects 1 inputs and 1 outputs"));
    }

    fn mock_api() -> Api {
        // SAFETY: the generated table contains only optional function pointers.
        let mut table: ffi::NxrtDriftApiV4 = unsafe { std::mem::zeroed() };
        table.open_device = Some(open_device);
        table.release_device = Some(release_device);
        table.create_builder = Some(create);
        table.release_builder = Some(release);
        table.input = Some(input);
        table.constant = Some(constant);
        table.reshape = Some(reshape);
        table.transpose = Some(transpose);
        table.tile = Some(tile);
        table.binary = Some(elementwise);
        table.fully_connected = Some(fully_connected);
        table.matmul = Some(batched_matmul);
        table.shader = Some(named_shader);
        table.unary = Some(unary_primitive);
        table.slice = Some(strided_slice);
        table.pad = Some(padding);
        table.value_desc = Some(describe);
        table.compile = Some(compile);
        table.release_executable = Some(release_executable);
        Api {
            primitive: drift::Api::from_test_table(table),
            needs_gles_log: false,
            subgroup: false,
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
                    Event::Elementwise(ffi::NXRT_DRIFT_FFI_SUB, 4, 1),
                    Event::Outputs(vec![
                        (5, [2, 3, 1, 2]),
                        (3, [1, 3, 1, 2]),
                        (5, [2, 3, 1, 2]),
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
                    Event::NamedShader(vec![(0, b"source".to_vec())], [1, 1, 2, 1]),
                    Event::Reshape(1, [1, 1, 1, 2]),
                    Event::FullyConnected(2, 3, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]),
                    Event::Outputs(vec![(3, [1, 1, 1, 3])]),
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
                Event::NamedShader(vec![(0, b"left".to_vec()), (1, b"right".to_vec())], output)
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
                        Event::Outputs(vec![(2, output)]),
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
        expected.push(Event::Outputs(vec![(4, output)]));
        EVENTS.with(|events| assert_eq!(*events.borrow(), expected));
    }

    #[test]
    fn rust_composes_constant_pad_reverse_slice_and_unary() {
        let inputs = [RegionInput::float([1, 1, 2, 3]), RegionInput::float([1; 4])];
        let constant = 0.0;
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
                    Event::Slice(3, [0, 0, 4, 0], [1, 1, -1, 2], [1, 1, -2, 1], [1, 1, 3, 2]),
                    Event::Transpose(4, [0, 1, 3, 2]),
                    Event::Unary(2, 5),
                    Event::Outputs(vec![(6, output)]),
                ]
            )
        });
    }

    #[test]
    fn nonzero_constant_pad_uses_a_typed_shader() {
        let api = mock_api();
        let mut builder = Builder::new(&api).unwrap();
        let input = builder.float_input([1, 1, 1, 3]).unwrap();
        let output_shape = [1, 1, 1, 5];
        let instruction = instruction(52, 0, 1, output_shape, [0, 0, 0, 1, 0, 0, 0, 1]);
        let output = builder
            .pad(input, layout::PadMode::Constant, &instruction, Some(-0.0))
            .unwrap();
        builder.finish(&[output]).unwrap();
        EVENTS.with(|events| {
            assert_eq!(
                *events.borrow(),
                [
                    Event::Input([1, 1, 1, 3]),
                    Event::NamedShader(vec![(0, b"src".to_vec())], output_shape),
                    Event::Outputs(vec![(1, output_shape)]),
                ]
            );
        });
    }

    #[test]
    fn compile_rejects_a_mismatched_native_port_descriptor() {
        let api = mock_api();
        let mut builder = Builder::new(&api).unwrap();
        let input = builder.word_input([1, 1, 1, 4]).unwrap();
        let incorrect = Value {
            scalar: ffi::NXRT_DRIFT_FFI_F32,
            ..input
        };
        let error = builder.finish(&[incorrect]).unwrap_err();
        assert!(error.to_string().contains("output 0 has shape"));
        EVENTS.with(|events| assert_eq!(*events.borrow(), [Event::InputWords([1, 1, 1, 4])]));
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
