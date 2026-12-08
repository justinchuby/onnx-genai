//! Lower a region Add through the private ML Drift builder interface.

use std::ffi::{CStr, c_char};
use std::ptr;

#[repr(C)]
pub(super) struct Builder {
    _private: [u8; 0],
}

#[repr(C)]
pub(super) struct Value {
    _private: [u8; 0],
}

#[repr(C)]
pub(super) struct BuilderApi {
    tile: unsafe extern "C" fn(
        *mut Builder,
        *const Value,
        *const i32,
        *mut c_char,
        usize,
    ) -> *const Value,
    add: unsafe extern "C" fn(
        *mut Builder,
        *const Value,
        *const Value,
        *mut c_char,
        usize,
    ) -> *const Value,
}

pub(super) type LowerRegionAdd = unsafe extern "C" fn(
    *const BuilderApi,
    *mut Builder,
    *const Value,
    *const Value,
    *const i32,
    *const i32,
    *const i32,
    *mut *const Value,
    *mut c_char,
    usize,
) -> i32;

fn expand_left(left: [i32; 4], right: [i32; 4], output: [i32; 4]) -> Result<bool, String> {
    for axis in 0..4 {
        let (a, b, result) = (left[axis], right[axis], output[axis]);
        if a <= 0 || b <= 0 || result <= 0 || (a != 1 && a != result) || (b != 1 && b != result) {
            return Err(format!(
                "Add operands {left:?} and {right:?} cannot broadcast to {output:?} at axis \
                 {axis}; use positive, compatible dimensions"
            ));
        }
    }
    Ok(left != output)
}

fn native_detail(error: &[c_char]) -> String {
    // The local diagnostic buffer is initialized to zero and the native API
    // always terminates a message written into it.
    unsafe { CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub(super) unsafe extern "C" fn lower_region_add(
    api: *const BuilderApi,
    builder: *mut Builder,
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
            return Err(
                "region Add needs live builder, value, shape and result handles; rebuild the \
                 matching Drift plugin and backend"
                    .to_owned(),
            );
        }
        // SAFETY: the private ABI lends these handles and four-element shapes
        // for the duration of this synchronous callback.
        let (api, left_dims, right_dims, output_dims) = unsafe {
            (
                &*api,
                *left_shape.cast::<[i32; 4]>(),
                *right_shape.cast::<[i32; 4]>(),
                *output_shape.cast::<[i32; 4]>(),
            )
        };
        let tile = expand_left(left_dims, right_dims, output_dims)?;
        let mut native_error = [0 as c_char; 1024];
        let expanded = if tile {
            // SAFETY: all handles are borrowed from the active native builder.
            let value = unsafe {
                (api.tile)(
                    builder,
                    left,
                    output_dims.as_ptr(),
                    native_error.as_mut_ptr(),
                    native_error.len(),
                )
            };
            if value.is_null() {
                return Err(format!(
                    "Add could not expand its left operand: {}; verify the shape and backend",
                    native_detail(&native_error)
                ));
            }
            value
        } else {
            left
        };
        // SAFETY: both borrowed values remain live until the callback returns.
        let value = unsafe {
            (api.add)(
                builder,
                expanded,
                right,
                native_error.as_mut_ptr(),
                native_error.len(),
            )
        };
        if value.is_null() {
            return Err(format!(
                "Add could not create the ML Drift operation: {}; verify the backend",
                native_detail(&native_error)
            ));
        }
        // SAFETY: the compiler owns the result slot and consumes this
        // builder-owned value before invalidating the callback handles.
        unsafe { result.write(value) };
        Ok(())
    });
    let message = match outcome {
        Ok(Ok(())) => return 0,
        Ok(Err(message)) => message,
        Err(_) => {
            "region Add lowering panicked; report this model and rebuild the matching plugin and \
             backend"
                .to_owned()
        }
    };
    if !error.is_null() && error_size != 0 {
        let length = message.len().min(error_size - 1);
        // SAFETY: the native caller provides a writable error buffer of error_size bytes.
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
        tiles: usize,
        adds: usize,
        tile_shape: [i32; 4],
        added_left: *const Value,
        tiled: u8,
        output: u8,
        fail_tile: bool,
        fail_add: bool,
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

    unsafe extern "C" fn add(
        context: *mut Builder,
        left: *const Value,
        _right: *const Value,
        error: *mut c_char,
        error_size: usize,
    ) -> *const Value {
        // SAFETY: each test passes a live MockBuilder as its opaque context.
        let builder = unsafe { &mut *context.cast::<MockBuilder>() };
        builder.adds += 1;
        builder.added_left = left;
        if builder.fail_add {
            let message = b"mock add failed";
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
        let api = BuilderApi { tile, add };
        let left_value = 0u8;
        let right_value = 0u8;
        let mut result = ptr::null();
        let mut error = [0 as c_char; 256];
        // SAFETY: all borrowed handles, shapes and outputs stay live during the callback.
        let status = unsafe {
            lower_region_add(
                &api,
                ptr::from_mut(builder).cast(),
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
        (status, result, native_detail(&error))
    }

    #[test]
    fn lowers_broadcast_add_using_the_borrowed_builder() {
        let mut builder = MockBuilder::default();
        let (status, result, _) = run(&mut builder, [1, 1, 2, 1], [1, 1, 1, 3], [1, 1, 2, 3]);
        assert_eq!(status, 0);
        assert_eq!(builder.tiles, 1);
        assert_eq!(builder.tile_shape, [1, 1, 2, 3]);
        assert_eq!(builder.adds, 1);
        assert_eq!(builder.added_left, ptr::addr_of!(builder.tiled).cast());
        assert_eq!(result, ptr::addr_of!(builder.output).cast());

        let mut builder = MockBuilder::default();
        let (status, _, _) = run(&mut builder, [1, 1, 2, 3], [1, 1, 1, 3], [1, 1, 2, 3]);
        assert_eq!(status, 0);
        assert_eq!(builder.tiles, 0);
        assert_eq!(builder.adds, 1);
    }

    #[test]
    fn rejects_invalid_shapes_and_propagates_builder_errors() {
        let mut builder = MockBuilder::default();
        let (status, result, error) = run(&mut builder, [1, 1, 2, 2], [1, 1, 1, 3], [1, 1, 2, 3]);
        assert_eq!(status, -1);
        assert!(result.is_null());
        assert!(error.contains("cannot broadcast"), "{error}");
        assert_eq!((builder.tiles, builder.adds), (0, 0));

        builder.fail_tile = true;
        let (status, result, error) = run(&mut builder, [1, 1, 2, 1], [1, 1, 1, 3], [1, 1, 2, 3]);
        assert_eq!(status, -1);
        assert!(result.is_null());
        assert!(error.contains("mock tile failed"), "{error}");
        assert_eq!((builder.tiles, builder.adds), (1, 0));

        let mut builder = MockBuilder {
            fail_add: true,
            ..Default::default()
        };
        let (status, result, error) = run(&mut builder, [1, 1, 2, 3], [1, 1, 1, 3], [1, 1, 2, 3]);
        assert_eq!(status, -1);
        assert!(result.is_null());
        assert!(error.contains("mock add failed"), "{error}");
        assert_eq!((builder.tiles, builder.adds), (0, 1));
    }
}
