//! Lower fused FP32 binary operations through borrowed ML Drift builder bindings.

use std::ffi::c_char;
use std::ptr::{self, NonNull};

use super::{ADD_CODE, SUB_CODE, binary_shader::BinaryShader};

#[repr(C)]
pub(super) struct Builder {
    _private: [u8; 0],
}

#[repr(C)]
pub(super) struct Value {
    _private: [u8; 0],
}

type Tile = unsafe extern "C" fn(
    *mut Builder,
    *const Value,
    *const i32,
    *mut c_char,
    usize,
) -> *const Value;

type Elementwise = unsafe extern "C" fn(
    *mut Builder,
    u32,
    *const Value,
    *const Value,
    *mut c_char,
    usize,
) -> *const Value;

type AddGpuOperation = unsafe extern "C" fn(
    *mut Builder,
    *const Value,
    *const Value,
    *const c_char,
    usize,
    *mut c_char,
    usize,
) -> *const Value;

#[repr(C)]
pub(super) struct BuilderApi {
    tile: Option<Tile>,
    elementwise: Option<Elementwise>,
    add_gpu_operation: Option<AddGpuOperation>,
}

#[repr(u32)]
pub(super) enum ElementwiseOperation {
    Add = 0,
    Mul = 1,
    Div = 2,
    Sub = 3,
}

pub(super) enum Operation {
    Elementwise(ElementwiseOperation),
    Shader(BinaryShader),
}

impl Operation {
    pub(super) fn from_opcode(opcode: u32) -> Result<Self, String> {
        use BinaryShader as S;
        use ElementwiseOperation as E;
        Ok(match opcode {
            ADD_CODE => Self::Elementwise(E::Add),
            1 => Self::Elementwise(E::Mul),
            2 => Self::Elementwise(E::Div),
            3 => Self::Shader(S::Pow),
            SUB_CODE => Self::Elementwise(E::Sub),
            40 => Self::Shader(S::Maximum),
            41 => Self::Shader(S::Minimum),
            46 => Self::Shader(S::LeakyRelu),
            47 => Self::Shader(S::Elu),
            48 => Self::Shader(S::Celu),
            49 => Self::Shader(S::ThresholdRelu),
            _ => {
                return Err(format!(
                    "unsupported FP32 binary opcode {opcode}; compile a supported operation or rebuild matching Drift libraries"
                ));
            }
        })
    }
}

// Resolve the available primitive before changing the builder.
enum EmitBinary {
    Elementwise(Elementwise, ElementwiseOperation),
    Shader(AddGpuOperation, String),
}

impl EmitBinary {
    fn bind(api: &BuilderApi, opcode: u32, right: Shape, output: Shape) -> Result<Self, String> {
        match Operation::from_opcode(opcode)? {
            Operation::Elementwise(op) => api.elementwise.map(|call| Self::Elementwise(call, op))
                .ok_or_else(|| "missing native Elementwise primitive; rebuild the matching Drift plugin and backend".to_owned()),
            Operation::Shader(shader) => api.add_gpu_operation.map(|call| Self::Shader(call, shader.source(right, output)))
                .ok_or_else(|| "missing native AddGpuOperation primitive; rebuild the matching Drift plugin and backend".to_owned()),
        }
    }

    /// The builder and both operands must be live handles from the active callback.
    unsafe fn emit(
        self,
        builder: *mut Builder,
        left: *const Value,
        right: *const Value,
    ) -> Result<NonNull<Value>, String> {
        let mut error = [0; 1024];
        // SAFETY: the caller supplies live handles and both primitives consume
        // their borrowed arguments synchronously. The shader source is copied.
        let value = unsafe {
            match self {
                Self::Elementwise(call, op) => call(
                    builder,
                    op as u32,
                    left,
                    right,
                    error.as_mut_ptr(),
                    error.len(),
                ),
                Self::Shader(call, source) => call(
                    builder,
                    left,
                    right,
                    source.as_ptr().cast(),
                    source.len(),
                    error.as_mut_ptr(),
                    error.len(),
                ),
            }
        };
        NonNull::new(value.cast_mut()).ok_or_else(|| {
            format!(
                "could not emit the Drift binary operation: {}; verify the backend",
                super::native_detail(&error)
            )
        })
    }
}

pub(super) type LowerRegionBinary = unsafe extern "C" fn(
    *const BuilderApi,
    *mut Builder,
    u32,
    *const Value,
    *const Value,
    *const i32,
    *const i32,
    *const i32,
    *mut *const Value,
    *mut c_char,
    usize,
) -> i32;

type Shape = [i32; 4];

pub(super) fn broadcast_output(left: Shape, right: Shape) -> Result<Shape, usize> {
    let mut output = [1; 4];
    for (axis, result) in output.iter_mut().enumerate() {
        let (a, b) = (left[axis], right[axis]);
        if a <= 0 || b <= 0 || (a != b && a != 1 && b != 1) {
            return Err(axis);
        }
        *result = a.max(b);
    }
    Ok(output)
}

pub(super) fn expand_left(left: Shape, right: Shape, output: Shape) -> Result<bool, String> {
    let actual = broadcast_output(left, right).map_err(|axis| {
        format!(
            "operands {left:?} and {right:?} cannot broadcast to {output:?} at axis {axis}; use positive, compatible dimensions"
        )
    })?;
    if actual != output {
        return Err(format!(
            "operands {left:?} and {right:?} cannot broadcast to {output:?}; use their exact broadcast shape {actual:?}"
        ));
    }
    Ok(left != output)
}

pub(super) unsafe extern "C" fn lower_region_binary(
    api: *const BuilderApi,
    builder: *mut Builder,
    opcode: u32,
    left: *const Value,
    right: *const Value,
    left_shape: *const i32,
    right_shape: *const i32,
    output_shape: *const i32,
    result: *mut *const Value,
    error: *mut c_char,
    error_size: usize,
) -> i32 {
    if !result.is_null() {
        // SAFETY: the native compiler supplies a writable result slot.
        unsafe { result.write(ptr::null()) };
    }
    let outcome = std::panic::catch_unwind(|| {
        if api.is_null()
            || builder.is_null()
            || left.is_null()
            || right.is_null()
            || left_shape.is_null()
            || right_shape.is_null()
            || output_shape.is_null()
            || result.is_null()
        {
            return Err("binary lowering requires live builder, value, shape and result handles; rebuild the matching Drift plugin and backend".to_owned());
        }
        // SAFETY: the private ABI lends the callback table and three initialized
        // four-element shapes for this synchronous call.
        let (api, left_dims, right_dims, output_dims) = unsafe {
            (
                &*api,
                *left_shape.cast::<Shape>(),
                *right_shape.cast::<Shape>(),
                *output_shape.cast::<Shape>(),
            )
        };
        let needs_tile = expand_left(left_dims, right_dims, output_dims)?;
        let operation = EmitBinary::bind(api, opcode, right_dims, output_dims)?;
        let expanded = if needs_tile {
            let mut native_error = [0; 1024];
            let tile = api.tile.ok_or(
                "missing native tile callback; rebuild the matching Drift plugin and backend",
            )?;
            // SAFETY: the builder, operand and error buffer remain live for this call.
            let value = unsafe {
                tile(
                    builder,
                    left,
                    output_dims.as_ptr(),
                    native_error.as_mut_ptr(),
                    native_error.len(),
                )
            };
            if value.is_null() {
                return Err(format!(
                    "could not expand the left operand: {}; verify the shape and backend",
                    super::native_detail(&native_error)
                ));
            }
            value
        } else {
            left
        };
        // SAFETY: both handles belong to the active builder and stay live
        // until the synchronous primitive returns.
        unsafe { operation.emit(builder, expanded, right) }
    });
    let message = match outcome {
        Ok(Ok(value)) => {
            // SAFETY: success requires a writable slot. Native code owns the returned value.
            unsafe { result.write(value.as_ptr()) };
            return 0;
        }
        Ok(Err(message)) => message,
        Err(_) => "Rust lowering panicked; report the model and backend version".to_owned(),
    };
    if !error.is_null() && error_size != 0 {
        let length = message.len().min(error_size - 1);
        // SAFETY: the native caller supplies an error buffer of error_size bytes.
        unsafe {
            ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), length);
            error.add(length).write(0);
        }
    }
    -1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockBuilder {
        opcode: u32,
        shader: Vec<u8>,
        tiles: usize,
        binary_calls: usize,
        tile_shape: [i32; 4],
        binary_left: *const Value,
        tiled: u8,
        output: u8,
        fail_tile: bool,
        fail_binary: bool,
    }

    unsafe extern "C" fn tile(
        context: *mut Builder,
        _input: *const Value,
        shape: *const i32,
        error: *mut c_char,
        error_size: usize,
    ) -> *const Value {
        // SAFETY: each test passes a live MockBuilder as its opaque context.
        let builder = unsafe { &mut *context.cast::<MockBuilder>() };
        builder.tiles += 1;
        // SAFETY: the callback passes a four-element output shape.
        builder.tile_shape = unsafe { *shape.cast::<[i32; 4]>() };
        if builder.fail_tile {
            let message = b"mock tile failed";
            let length = message.len().min(error_size.saturating_sub(1));
            if !error.is_null() && error_size > 0 {
                // SAFETY: the callback supplied this writable diagnostic buffer.
                unsafe {
                    ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), length);
                    error.add(length).write(0);
                }
            }
            ptr::null()
        } else {
            ptr::addr_of!(builder.tiled).cast()
        }
    }

    unsafe extern "C" fn binary(
        context: *mut Builder,
        opcode: u32,
        left: *const Value,
        _right: *const Value,
        error: *mut c_char,
        error_size: usize,
    ) -> *const Value {
        // SAFETY: each test passes a live MockBuilder as its opaque context.
        let builder = unsafe { &mut *context.cast::<MockBuilder>() };
        builder.binary_calls += 1;
        builder.opcode = opcode;
        builder.binary_left = left;
        if builder.fail_binary {
            let message = b"mock binary failed";
            let length = message.len().min(error_size.saturating_sub(1));
            if !error.is_null() && error_size > 0 {
                // SAFETY: the callback supplied this writable diagnostic buffer.
                unsafe {
                    ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), length);
                    error.add(length).write(0);
                }
            }
            ptr::null()
        } else {
            ptr::addr_of!(builder.output).cast()
        }
    }

    unsafe extern "C" fn add_gpu_operation(
        context: *mut Builder,
        _left: *const Value,
        _right: *const Value,
        source: *const c_char,
        len: usize,
        _error: *mut c_char,
        _error_size: usize,
    ) -> *const Value {
        // SAFETY: the mock context and the shader bytes are borrowed for this call.
        let builder = unsafe { &mut *context.cast::<MockBuilder>() };
        builder.shader = unsafe { std::slice::from_raw_parts(source.cast::<u8>(), len) }.to_vec();
        ptr::addr_of!(builder.output).cast()
    }

    fn run(
        builder: &mut MockBuilder,
        left: [i32; 4],
        right: [i32; 4],
        output: [i32; 4],
    ) -> (i32, *const Value, String) {
        let api = BuilderApi {
            tile: Some(tile),
            elementwise: Some(binary),
            add_gpu_operation: None,
        };
        run_with_api(&api, builder, SUB_CODE, left, right, output)
    }

    fn run_with_api(
        api: &BuilderApi,
        builder: &mut MockBuilder,
        opcode: u32,
        left: [i32; 4],
        right: [i32; 4],
        output: [i32; 4],
    ) -> (i32, *const Value, String) {
        let left_value = 0u8;
        let right_value = 0u8;
        let mut result = ptr::null();
        let mut error = [0 as c_char; 256];
        // SAFETY: all borrowed handles, shapes and outputs stay live during the callback.
        let status = unsafe {
            lower_region_binary(
                api,
                ptr::from_mut(builder).cast(),
                opcode,
                ptr::from_ref(&left_value).cast(),
                ptr::from_ref(&right_value).cast(),
                left.as_ptr(),
                right.as_ptr(),
                output.as_ptr(),
                &mut result,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        (
            status,
            result,
            super::super::native_detail(&error).into_owned(),
        )
    }

    #[test]
    fn lowers_broadcast_binary_using_the_borrowed_builder() {
        let mut builder = MockBuilder::default();
        let (status, result, _) = run(&mut builder, [1, 1, 2, 1], [1, 1, 1, 3], [1, 1, 2, 3]);
        assert_eq!(status, 0);
        assert_eq!(builder.tiles, 1);
        assert_eq!(builder.tile_shape, [1, 1, 2, 3]);
        assert_eq!(builder.binary_calls, 1);
        assert_eq!(builder.opcode, 3);
        assert_eq!(builder.binary_left, ptr::addr_of!(builder.tiled).cast());
        assert_eq!(result, ptr::addr_of!(builder.output).cast());

        let mut builder = MockBuilder::default();
        let (status, _, _) = run(&mut builder, [1, 1, 2, 3], [1, 1, 1, 3], [1, 1, 2, 3]);
        assert_eq!(status, 0);
        assert_eq!(builder.tiles, 0);
        assert_eq!(builder.binary_calls, 1);
    }

    #[test]
    fn rejects_invalid_shapes_and_propagates_builder_errors() {
        let mut builder = MockBuilder::default();
        let (status, result, error) = run(&mut builder, [1, 1, 2, 2], [1, 1, 1, 3], [1, 1, 2, 3]);
        assert_eq!(status, -1);
        assert!(result.is_null());
        assert!(error.contains("cannot broadcast"), "{error}");
        assert_eq!((builder.tiles, builder.binary_calls), (0, 0));

        builder.fail_tile = true;
        let (status, result, error) = run(&mut builder, [1, 1, 2, 1], [1, 1, 1, 3], [1, 1, 2, 3]);
        assert_eq!(status, -1);
        assert!(result.is_null());
        assert!(error.contains("mock tile failed"), "{error}");
        assert_eq!((builder.tiles, builder.binary_calls), (1, 0));

        let mut builder = MockBuilder {
            fail_binary: true,
            ..Default::default()
        };
        let (status, result, error) = run(&mut builder, [1, 1, 2, 3], [1, 1, 1, 3], [1, 1, 2, 3]);
        assert_eq!(status, -1);
        assert!(result.is_null());
        assert!(error.contains("mock binary failed"), "{error}");
        assert_eq!((builder.tiles, builder.binary_calls), (0, 1));
    }

    #[test]
    fn rejects_oversized_output_and_missing_callback_without_invoking_native_code() {
        let mut builder = MockBuilder::default();
        let scalar = [1, 1, 1, 1];
        let (status, result, error) = run(&mut builder, scalar, scalar, [1, 1, 1, 8]);
        assert_eq!(status, -1);
        assert!(result.is_null());
        assert!(error.contains("cannot broadcast"), "{error}");

        let api = BuilderApi {
            tile: Some(tile),
            elementwise: None,
            add_gpu_operation: None,
        };
        let (status, result, error) =
            run_with_api(&api, &mut builder, SUB_CODE, scalar, scalar, scalar);
        assert_eq!(status, -1);
        assert!(result.is_null());
        assert!(error.contains("Elementwise primitive"), "{error}");
        assert_eq!((builder.tiles, builder.binary_calls), (0, 0));
    }

    #[test]
    fn submits_custom_shader_source_without_an_onnx_opcode() {
        let mut builder = MockBuilder::default();
        let api = BuilderApi {
            tile: Some(tile),
            elementwise: None,
            add_gpu_operation: Some(add_gpu_operation),
        };
        let shape = [1, 1, 1, 4];
        let (status, result, _) = run_with_api(&api, &mut builder, 3, shape, shape, shape);
        assert_eq!(status, 0);
        assert_eq!(result, ptr::addr_of!(builder.output).cast());
        assert_eq!(builder.binary_calls, 0);
        assert_eq!(
            builder.shader,
            BinaryShader::Pow.source(shape, shape).as_bytes()
        );

        let (status, result, error) = run_with_api(&api, &mut builder, 999, shape, shape, shape);
        assert_eq!(status, -1);
        assert!(result.is_null());
        assert!(error.contains("unsupported FP32 binary opcode 999"));
    }

    #[test]
    fn native_diagnostic_is_bounded_by_its_buffer() {
        assert_eq!(super::super::native_detail(&[b'X' as c_char; 4]), "XXXX");
        assert!(super::super::native_detail(&[]).contains("no diagnostic"));
    }
}
