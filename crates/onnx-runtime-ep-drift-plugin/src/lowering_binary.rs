//! Lower fused FP32 binary operations through borrowed ML Drift builder bindings.

use std::ffi::c_char;
use std::ptr::{self, NonNull};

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

type Binary = unsafe extern "C" fn(
    *mut Builder,
    u32,
    *const Value,
    *const Value,
    *mut c_char,
    usize,
) -> *const Value;

#[repr(C)]
pub(super) struct BuilderApi {
    tile: Option<Tile>,
    binary: Option<Binary>,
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

fn expand_left(left: Shape, right: Shape, output: Shape) -> Result<bool, String> {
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
        let binary = api.binary.ok_or(
            "missing native binary callback; rebuild the matching Drift plugin and backend",
        )?;
        let mut native_error = [0; 1024];
        let expanded = if expand_left(left_dims, right_dims, output_dims)? {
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
        native_error.fill(0);
        // SAFETY: the original and tiled handles remain live for the callback.
        let value = unsafe {
            binary(
                builder,
                opcode,
                expanded,
                right,
                native_error.as_mut_ptr(),
                native_error.len(),
            )
        };
        NonNull::new(value.cast_mut()).ok_or_else(|| {
            format!(
                "could not emit the Drift binary operation: {}; verify the backend",
                super::native_detail(&native_error)
            )
        })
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

    fn run(
        builder: &mut MockBuilder,
        left: [i32; 4],
        right: [i32; 4],
        output: [i32; 4],
    ) -> (i32, *const Value, String) {
        let api = BuilderApi {
            tile: Some(tile),
            binary: Some(binary),
        };
        run_with_api(&api, builder, left, right, output)
    }

    fn run_with_api(
        api: &BuilderApi,
        builder: &mut MockBuilder,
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
                17,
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
        assert_eq!(builder.opcode, 17);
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
            binary: None,
        };
        let (status, result, error) = run_with_api(&api, &mut builder, scalar, scalar, scalar);
        assert_eq!(status, -1);
        assert!(result.is_null());
        assert!(error.contains("binary callback"), "{error}");
        assert_eq!((builder.tiles, builder.binary_calls), (0, 0));
    }

    #[test]
    fn native_diagnostic_is_bounded_by_its_buffer() {
        assert_eq!(super::super::native_detail(&[b'X' as c_char; 4]), "XXXX");
        assert!(super::super::native_detail(&[]).contains("no diagnostic"));
    }
}
