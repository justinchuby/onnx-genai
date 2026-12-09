use super::*;
use crate::ops::test_helpers::*;

fn bind_i64(ctx: &mut TranslationContext, name: &str, shape: &[i32], values: &[i64]) {
    let value = ctx.keep(Array::from_data(
        values.as_ptr().cast(),
        shape,
        mlx::mlx_dtype__MLX_INT64,
    ));
    ctx.bind(&output(name), value);
}

// Independent row-major oracle: accumulate unsigned bit patterns in u128,
// then retain the low 64 bits. No digit decomposition or MLX operations.
fn oracle(
    data: &[i64],
    shape: &[i32],
    indices: &[i64],
    update_shape: &[i32],
    updates: &[i64],
    axis: usize,
) -> Vec<i64> {
    let mut result: Vec<u128> = data.iter().map(|&v| v as u64 as u128).collect();
    for (flat, (&index, &update)) in indices.iter().zip(updates).enumerate() {
        let mut rest = flat;
        let mut destination = 0;
        let mut stride = 1;
        for dim in (0..shape.len()).rev() {
            let coordinate = rest % update_shape[dim] as usize;
            rest /= update_shape[dim] as usize;
            let coordinate = if dim == axis {
                (if index < 0 {
                    index + i64::from(shape[dim])
                } else {
                    index
                }) as usize
            } else {
                coordinate
            };
            destination += coordinate * stride;
            stride *= shape[dim] as usize;
        }
        result[destination] += update as u64 as u128;
    }
    result.into_iter().map(|v| v as u64 as i64).collect()
}

fn assert_i64(ctx: &mut TranslationContext, shape: &[i32], expected: &[i64]) {
    let value = ctx.resolve(&reference("y")).unwrap();
    assert_eq!(ctx.shape_of(value), shape);
    assert_eq!(ctx.dtype_of(value), mlx::mlx_dtype__MLX_INT64);
    let value = ctx.contiguous_eval(value).unwrap();
    let actual =
        unsafe { std::slice::from_raw_parts(ctx.host_ptr(value).cast::<i64>(), expected.len()) };
    assert_eq!(actual, expected);
}

#[test]
fn scatter_add_i64_exact_partial_negative_and_limit() {
    let stream = Stream::new_default_gpu();
    let mut plan = Plan::new(vec![]);
    let mut ctx = TranslationContext::new(
        &mut plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        stream.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );
    let mut scatter = node("ScatterElements", &["x", "indices", "updates"], 16);
    scatter.strings.insert("reduction".into(), "add".into());
    scatter.ints.insert("axis".into(), -1);
    let data = [i64::MIN, i64::MAX, -1, 17, 1 << 54, 42];
    let updates = [i64::MAX, i64::MIN, -7, 1 << 55];
    let indices = [0, -3, 2, -1];
    for int32 in [false, true] {
        bind_i64(&mut ctx, "x", &[2, 3], &data);
        bind_i64(&mut ctx, "updates", &[1, 4], &updates);
        bind_indices(&mut ctx, &[1, 4], &indices, int32);
        crate::registry::translate(&mut ctx, &scatter).unwrap();
        assert_i64(
            &mut ctx,
            &[2, 3],
            &oracle(&data, &[2, 3], &indices, &[1, 4], &updates, 1),
        );
    }
    scatter.ints.insert("axis".into(), 0);
    let updates = [i64::MIN, -1, i64::MAX, 123, -77, 1 << 60];
    let indices = [1, -1, 0, 0, -2, 1];
    bind_i64(&mut ctx, "x", &[2, 3], &data);
    bind_i64(&mut ctx, "updates", &[3, 2], &updates);
    bind_indices(&mut ctx, &[3, 2], &indices, false);
    crate::registry::translate(&mut ctx, &scatter).unwrap();
    assert_i64(
        &mut ctx,
        &[2, 3],
        &oracle(&data, &[2, 3], &indices, &[3, 2], &updates, 0),
    );
    // Every digit plus incoming carry reaches the UInt32 upper bound.
    let updates = vec![-1; 65535];
    bind_i64(&mut ctx, "x", &[1], &[-1]);
    bind_i64(&mut ctx, "updates", &[65535], &updates);
    bind_indices(&mut ctx, &[65535], &vec![0; 65535], false);
    crate::registry::translate(&mut ctx, &scatter).unwrap();
    assert_i64(
        &mut ctx,
        &[1],
        &oracle(&[-1], &[1], &vec![0; 65535], &[65535], &updates, 0),
    );
}

#[test]
fn scatter_add_full_width_validation_retry_empty_and_guard() {
    let stream = Stream::new_default_gpu();
    let mut plan = Plan::new(vec![]);
    let mut ctx = TranslationContext::new(
        &mut plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        stream.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );
    let mut scatter = node("ScatterElements", &["x", "indices", "updates"], 24);
    scatter.strings.insert("reduction".into(), "add".into());
    bind_i64(&mut ctx, "x", &[2], &[i64::MAX, -10]);
    bind_i64(&mut ctx, "updates", &[1], &[1]);
    for bad in [2, -3, 1i64 << 32, i64::MIN, i64::MAX] {
        bind_indices(&mut ctx, &[1], &[bad], false);
        assert!(
            crate::registry::translate(&mut ctx, &scatter)
                .unwrap_err()
                .contains("index outside")
        );
        bind_indices(&mut ctx, &[1], &[0], false);
        crate::registry::translate(&mut ctx, &scatter).unwrap();
        assert_i64(&mut ctx, &[2], &[i64::MIN, -10]);
    }
    bind_i64(&mut ctx, "updates", &[0], &[]);
    bind_indices(&mut ctx, &[0], &[], false);
    crate::registry::translate(&mut ctx, &scatter).unwrap();
    assert_i64(&mut ctx, &[2], &[i64::MAX, -10]);
    bind_i64(&mut ctx, "updates", &[65536], &vec![0; 65536]);
    bind_indices(&mut ctx, &[65536], &vec![i64::MAX; 65536], false);
    let error = crate::registry::translate(&mut ctx, &scatter).unwrap_err();
    assert!(
        error.contains("65536") && error.contains("65535"),
        "{error}"
    );
    assert!(matches!(
        scatter_nd_compile_policy("add"),
        CompileShapeSafety::EagerOnly { .. }
    ));
    scatter.since_version = 15;
    assert!(
        crate::registry::translate(&mut ctx, &scatter)
            .unwrap_err()
            .contains("opset")
    );
}

#[test]
fn scatter_add_float_types_include_initial_and_preserve_partial_tail() {
    let stream = Stream::new_default_gpu();
    let mut plan = Plan::new(vec![]);
    let mut ctx = TranslationContext::new(
        &mut plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        stream.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );
    let mut scatter = node("ScatterElements", &["x", "indices", "updates"], 16);
    scatter.strings.insert("reduction".into(), "add".into());
    scatter.ints.insert("axis".into(), -1);
    for dtype in [
        mlx::mlx_dtype__MLX_FLOAT32,
        mlx::mlx_dtype__MLX_FLOAT16,
        mlx::mlx_dtype__MLX_BFLOAT16,
    ] {
        for (name, shape, data) in [
            ("x", &[2, 3][..], &[1., 2., 3., 4., 5., 6.][..]),
            ("updates", &[1, 4][..], &[2., 3., 4., 5.][..]),
        ] {
            bind_float(&mut ctx, name, shape, data);
            let value = ctx.resolve(&reference(name)).unwrap();
            let value = ctx.astype(value, dtype).unwrap();
            ctx.bind(&output(name), value);
        }
        bind_indices(&mut ctx, &[1, 4], &[0, -3, 2, -1], false);
        crate::registry::translate(&mut ctx, &scatter).unwrap();
        let result = ctx.resolve(&reference("y")).unwrap();
        assert_eq!(ctx.dtype_of(result), dtype);
        let result = ctx.astype(result, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
        ctx.bind(&output("float_result"), result);
        assert_output(
            &mut ctx,
            "float_result",
            &[2, 3],
            &[6., 2., 12., 4., 5., 6.],
        );
    }
}
