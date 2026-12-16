use onnx_runtime_ep_api::{ExecutionProvider, TensorMut};
use onnx_runtime_ir::{
    Attribute, DataType, Node, NodeId, ValueId, linalg_ops::TORCH_ATEN_DOMAIN, static_shape,
};

use crate::{CpuExecutionProvider, kernels::testutil::Owned};

fn make_node(
    op: &str,
    num_inputs: usize,
    outputs: Vec<Option<ValueId>>,
    attrs: Vec<(&str, Attribute)>,
) -> Node {
    let inputs = (0..num_inputs).map(|i| Some(ValueId(i as u32))).collect();
    let mut node = Node::new_with_output_slots(NodeId(0), op, inputs, outputs);
    node.set_domain(TORCH_ATEN_DOMAIN);
    for (k, v) in attrs {
        node.attributes.insert(k.into(), v);
    }
    node
}

fn out_slots(n: usize) -> Vec<Option<ValueId>> {
    (0..n).map(|i| Some(ValueId(100 + i as u32))).collect()
}

/// Poison floating-point output buffers with NaN per test-discipline §2 so any
/// unwritten output element fails deterministically.
fn poisoned_output(dtype: DataType, shape: &[usize]) -> Owned {
    let count: usize = shape.iter().product();
    match dtype {
        DataType::Float64 => Owned::f64(shape, &vec![f64::NAN; count]),
        DataType::Float32 => Owned::f32(shape, &vec![f32::NAN; count]),
        DataType::Float16 => Owned::f16(shape, &vec![f32::NAN; count]),
        DataType::BFloat16 => Owned::bf16(shape, &vec![f32::NAN; count]),
        DataType::Int32 => Owned::i32(shape, &vec![-999_999; count]),
        _ => Owned::zeros(dtype, shape),
    }
}

fn to_f64_vec(t: &Owned) -> Vec<f64> {
    match t.dtype {
        DataType::Float64 => t.to_f64(),
        DataType::Float32 => t.to_f32().into_iter().map(f64::from).collect(),
        DataType::Float16 => t.to_f16_as_f32().into_iter().map(f64::from).collect(),
        DataType::BFloat16 => t.to_bf16_as_f32().into_iter().map(f64::from).collect(),
        other => panic!("unexpected float dtype {other:?}"),
    }
}

fn to_i32_vec(t: &Owned) -> Vec<i32> {
    assert_eq!(t.dtype, DataType::Int32);
    t.bytes
        .chunks_exact(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn owned_float(dtype: DataType, shape: &[usize], vals: &[f64]) -> Owned {
    match dtype {
        DataType::Float64 => Owned::f64(shape, vals),
        DataType::Float32 => {
            let v: Vec<f32> = vals.iter().map(|&x| x as f32).collect();
            Owned::f32(shape, &v)
        }
        DataType::Float16 => {
            let v: Vec<f32> = vals.iter().map(|&x| x as f32).collect();
            Owned::f16(shape, &v)
        }
        DataType::BFloat16 => {
            let v: Vec<f32> = vals.iter().map(|&x| x as f32).collect();
            Owned::bf16(shape, &v)
        }
        other => panic!("unexpected float dtype {other:?}"),
    }
}

fn run_op(
    ep: &CpuExecutionProvider,
    node: &Node,
    inputs: &[&Owned],
    outputs: &mut [Owned],
) -> onnx_runtime_ep_api::Result<()> {
    let in_shapes: Vec<_> = inputs
        .iter()
        .map(|t| static_shape(t.shape.iter().copied()))
        .collect();
    let in_dtypes: Vec<_> = inputs.iter().map(|t| t.dtype).collect();
    let claim = ep.supports_op(node, 1, &in_shapes, &in_dtypes, &[]);
    assert!(
        claim.is_supported(),
        "supports_op rejected {}: {:?}",
        node.op_type,
        claim.reason()
    );
    let concrete: Vec<Vec<usize>> = inputs.iter().map(|t| t.shape.clone()).collect();
    let kernel = ep.get_kernel(node, &concrete, 1)?;
    let in_views: Vec<_> = inputs.iter().map(|t| t.view()).collect();
    let mut out_views: Vec<TensorMut> = outputs.iter_mut().map(|t| t.view_mut()).collect();
    kernel.execute(&in_views, &mut out_views)
}

/// Deterministic well-conditioned pseudo-random generator (LCG) in [-1, 1].
fn gen_vals(seed: u64, len: usize) -> Vec<f64> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
            2.0 * u - 1.0
        })
        .collect()
}

/// Generate a well-conditioned symmetric positive-definite matrix `A = M^T M + shift * I`.
fn gen_spd(seed: u64, n: usize) -> Vec<f64> {
    let m = gen_vals(seed, n * n);
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += m[k * n + i] * m[k * n + j];
            }
            a[i * n + j] = sum / (n as f64).max(1.0);
        }
        a[i * n + i] += 2.0;
    }
    a
}

/// Generate a well-conditioned non-singular matrix `M + shift * I`.
fn gen_well_conditioned(seed: u64, n: usize) -> Vec<f64> {
    let mut a = gen_vals(seed, n * n);
    let scale = 1.0 / ((n as f64).sqrt().max(1.0));
    for v in &mut a {
        *v *= scale;
    }
    for i in 0..n {
        a[i * n + i] += 2.5;
    }
    a
}

fn matmul_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += av * b[p * n + j];
            }
        }
    }
    c
}

fn transpose_f64(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut t = vec![0.0; n * m];
    for r in 0..m {
        for c in 0..n {
            t[c * m + r] = a[r * n + c];
        }
    }
    t
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite value: {x}, {y}");
            (x - y).abs()
        })
        .fold(0.0, f64::max)
}

fn max_eye_err(a: &[f64], n: usize) -> f64 {
    let mut err = 0.0_f64;
    for r in 0..n {
        for c in 0..n {
            let want = if r == c { 1.0 } else { 0.0 };
            let got = a[r * n + c];
            assert!(got.is_finite(), "non-finite at ({r},{c}): {got}");
            err = err.max((got - want).abs());
        }
    }
    err
}

fn with_parallel_pool<F: FnOnce() + Send>(f: F) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(f);
}

#[test]
fn inverse_all_dtypes_batched_large_and_edge_cases() {
    let ep = CpuExecutionProvider::new().unwrap();
    let node = make_node("linalg_inv", 1, out_slots(1), vec![]);

    // All 4 float dtypes with batched parallel execution.
    with_parallel_pool(|| {
        for (dtype, tol) in [
            (DataType::Float64, 1e-12),
            (DataType::Float32, 1e-4),
            (DataType::Float16, 2e-2),
            (DataType::BFloat16, 6e-2),
        ] {
            let batch = 4;
            let n = 12;
            let mut raw = Vec::with_capacity(batch * n * n);
            for b in 0..batch {
                raw.extend(gen_well_conditioned(10 + b as u64, n));
            }
            let x = owned_float(dtype, &[batch, n, n], &raw);
            let x_quant = to_f64_vec(&x);
            let mut y = poisoned_output(dtype, &[batch, n, n]);
            run_op(&ep, &node, &[&x], std::slice::from_mut(&mut y)).unwrap();
            let inv = to_f64_vec(&y);
            for b in 0..batch {
                let a_b = &x_quant[b * n * n..(b + 1) * n * n];
                let inv_b = &inv[b * n * n..(b + 1) * n * n];
                let prod = matmul_f64(a_b, inv_b, n, n, n);
                let err = max_eye_err(&prod, n);
                assert!(
                    err <= tol,
                    "Inverse {dtype:?} batch {b} residual {err} > {tol}"
                );
            }
        }
    });

    // Large blocked path (> BLOCK_SIZE=64) in both f32 and f64, including 256x256.
    for (dtype, n, tol) in [
        (DataType::Float32, 128, 2e-4),
        (DataType::Float64, 128, 1e-11),
        (DataType::Float32, 256, 5e-4),
        (DataType::Float64, 256, 1e-10),
    ] {
        let a_vals = gen_well_conditioned(99, n);
        let x = owned_float(dtype, &[n, n], &a_vals);
        let mut y = poisoned_output(dtype, &[n, n]);
        run_op(&ep, &node, &[&x], std::slice::from_mut(&mut y)).unwrap();
        let inv = to_f64_vec(&y);
        let prod = matmul_f64(&to_f64_vec(&x), &inv, n, n, n);
        let err = max_eye_err(&prod, n);
        assert!(
            err <= tol,
            "Inverse {dtype:?} {n}x{n} residual {err} > {tol}"
        );
    }

    // 1x1 and empty shapes.
    let x1 = Owned::f32(&[1, 1], &[4.0]);
    let mut y1 = poisoned_output(DataType::Float32, &[1, 1]);
    run_op(&ep, &node, &[&x1], std::slice::from_mut(&mut y1)).unwrap();
    assert!((y1.to_f32()[0] - 0.25).abs() < 1e-6);

    for shape in [&[0, 3, 3][..], &[2, 0, 0][..]] {
        let xe = Owned::f32(shape, &[]);
        let mut ye = Owned::zeros(DataType::Float32, shape);
        run_op(&ep, &node, &[&xe], std::slice::from_mut(&mut ye)).unwrap();
        assert!(ye.bytes.is_empty());
    }

    // Singular and non-finite error messages.
    let x_sing = Owned::f32(&[2, 2, 2], &[1., 0., 0., 1., 1., 2., 2., 4.]);
    let mut y_sing = poisoned_output(DataType::Float32, &[2, 2, 2]);
    let err = run_op(&ep, &node, &[&x_sing], std::slice::from_mut(&mut y_sing)).unwrap_err();
    assert!(
        err.to_string().contains("matrix 1 is singular at pivot 1"),
        "{err}"
    );
}

#[test]
fn cholesky_lower_upper_info_dtypes_and_large() {
    let ep = CpuExecutionProvider::new().unwrap();

    with_parallel_pool(|| {
        for upper in [0i64, 1] {
            let node = make_node(
                "linalg_cholesky_ex",
                1,
                out_slots(2),
                vec![("upper", Attribute::Int(upper))],
            );
            for (dtype, tol) in [
                (DataType::Float64, 1e-12),
                (DataType::Float32, 1e-4),
                (DataType::Float16, 2e-2),
                (DataType::BFloat16, 6e-2),
            ] {
                let batch = 4;
                let n = 10;
                let mut raw = Vec::new();
                for b in 0..batch {
                    raw.extend(gen_spd(20 + b as u64, n));
                }
                let a = owned_float(dtype, &[batch, n, n], &raw);
                let a_q = to_f64_vec(&a);
                let l = poisoned_output(dtype, &[batch, n, n]);
                let info = poisoned_output(DataType::Int32, &[batch]);
                let mut outs = [l, info];
                run_op(&ep, &node, &[&a], &mut outs).unwrap();
                let l_vals = to_f64_vec(&outs[0]);
                assert_eq!(to_i32_vec(&outs[1]), vec![0; batch]);

                for b in 0..batch {
                    let a_b = &a_q[b * n * n..(b + 1) * n * n];
                    let f_b = &l_vals[b * n * n..(b + 1) * n * n];
                    // Verify opposite triangle is strictly zero.
                    for r in 0..n {
                        for c in 0..n {
                            if (upper == 0 && r < c) || (upper == 1 && r > c) {
                                assert_eq!(f_b[r * n + c], 0.0);
                            }
                        }
                    }
                    let ft = transpose_f64(f_b, n, n);
                    let recon = if upper == 0 {
                        matmul_f64(f_b, &ft, n, n, n)
                    } else {
                        matmul_f64(&ft, f_b, n, n, n)
                    };
                    let err = max_abs_diff(&recon, a_b);
                    assert!(
                        err <= tol,
                        "Cholesky upper={upper} {dtype:?} batch {b} residual {err} > {tol}"
                    );
                }
            }
        }
    });

    // Large blocked 128x128 in both upper=0 and upper=1.
    for upper in [0i64, 1] {
        let node = make_node(
            "linalg_cholesky_ex",
            1,
            out_slots(1),
            vec![("upper", Attribute::Int(upper))],
        );
        let n = 128;
        let spd = gen_spd(77, n);
        let a = Owned::f64(&[n, n], &spd);
        let mut out = poisoned_output(DataType::Float64, &[n, n]);
        run_op(&ep, &node, &[&a], std::slice::from_mut(&mut out)).unwrap();
        let f = out.to_f64();
        let ft = transpose_f64(&f, n, n);
        let recon = if upper == 0 {
            matmul_f64(&f, &ft, n, n, n)
        } else {
            matmul_f64(&ft, &f, n, n, n)
        };
        let err = max_abs_diff(&recon, &spd);
        assert!(err < 1e-11, "Cholesky 128x128 upper={upper} residual {err}");
    }

    // Non-SPD: 2-output mode returns info=k without failing; 1-output mode errors with batch & minor.
    let non_spd = Owned::f64(
        &[2, 2, 2],
        &[
            4.0, 2.0, 2.0, 3.0, // SPD
            1.0, 2.0, 2.0, 1.0, // non-SPD: minor 2 fails (1 - 4 = -3)
        ],
    );
    let node_ex = make_node("linalg_cholesky_ex", 1, out_slots(2), vec![]);
    let mut outs = [
        poisoned_output(DataType::Float64, &[2, 2, 2]),
        poisoned_output(DataType::Int32, &[2]),
    ];
    run_op(&ep, &node_ex, &[&non_spd], &mut outs).unwrap();
    assert_eq!(to_i32_vec(&outs[1]), [0, 2]);

    let node_strict = make_node("linalg_cholesky_ex", 1, out_slots(1), vec![]);
    let mut l_only = poisoned_output(DataType::Float64, &[2, 2, 2]);
    let err = run_op(
        &ep,
        &node_strict,
        &[&non_spd],
        std::slice::from_mut(&mut l_only),
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("matrix 1") && msg.contains("minor 2"), "{msg}");

    // 1x1 and empty.
    let a1 = Owned::f32(&[1, 1], &[9.0]);
    let mut l1 = poisoned_output(DataType::Float32, &[1, 1]);
    run_op(&ep, &node_strict, &[&a1], std::slice::from_mut(&mut l1)).unwrap();
    assert!((l1.to_f32()[0] - 3.0).abs() < 1e-6);

    let a0 = Owned::f32(&[2, 0, 0], &[]);
    let mut outs0 = [
        Owned::zeros(DataType::Float32, &[2, 0, 0]),
        poisoned_output(DataType::Int32, &[2]),
    ];
    run_op(&ep, &node_ex, &[&a0], &mut outs0).unwrap();
    assert_eq!(to_i32_vec(&outs0[1]), [0, 0]);
}

#[test]
fn triangular_solve_all_8_modes_broadcast_and_large() {
    let ep = CpuExecutionProvider::new().unwrap();

    // Test all 8 combinations of (upper, left, unitriangular) + garbage in ignored entries.
    with_parallel_pool(|| {
        for upper in [0i64, 1] {
            for left in [0i64, 1] {
                for unitriangular in [0i64, 1] {
                    let node = make_node(
                        "linalg_solve_triangular",
                        2,
                        out_slots(1),
                        vec![
                            ("upper", Attribute::Int(upper)),
                            ("left", Attribute::Int(left)),
                            ("unitriangular", Attribute::Int(unitriangular)),
                        ],
                    );
                    let n = 10;
                    let k = 6;
                    let batch = 3;
                    let mut a_raw = gen_well_conditioned(100, n);
                    // Put extreme garbage in the ignored triangle (and diagonal if unitriangular=1).
                    let mut a_eff = vec![0.0; n * n];
                    for r in 0..n {
                        for c in 0..n {
                            let in_tri = if upper == 1 { r <= c } else { r >= c };
                            if !in_tri {
                                a_raw[r * n + c] = 1e9;
                                a_eff[r * n + c] = 0.0;
                            } else if r == c && unitriangular == 1 {
                                a_raw[r * n + c] = -999.0;
                                a_eff[r * n + c] = 1.0;
                            } else {
                                a_eff[r * n + c] = a_raw[r * n + c];
                            }
                        }
                    }
                    let b_shape = if left == 1 {
                        [batch, n, k]
                    } else {
                        [batch, k, n]
                    };
                    let b_raw = gen_vals(200, batch * n * k);
                    // Broadcast A[1, n, n] against B[batch, ...].
                    let a = Owned::f64(&[1, n, n], &a_raw);
                    let b = Owned::f64(&b_shape, &b_raw);
                    let mut x = poisoned_output(DataType::Float64, &b_shape);
                    run_op(&ep, &node, &[&a, &b], std::slice::from_mut(&mut x)).unwrap();
                    let x_vals = x.to_f64();
                    for bi in 0..batch {
                        let xb = &x_vals[bi * n * k..(bi + 1) * n * k];
                        let bb = &b_raw[bi * n * k..(bi + 1) * n * k];
                        let recon = if left == 1 {
                            matmul_f64(&a_eff, xb, n, n, k)
                        } else {
                            matmul_f64(xb, &a_eff, k, n, n)
                        };
                        let err = max_abs_diff(&recon, bb);
                        assert!(
                            err < 1e-11,
                            "TriangularSolve u={upper} l={left} unit={unitriangular} batch {bi} err={err}"
                        );
                    }
                }
            }
        }
    });

    // Large blocked 128x128 in f32 and f64.
    for (dtype, tol) in [(DataType::Float32, 5e-4), (DataType::Float64, 1e-11)] {
        let n = 128;
        let k = 80;
        let mut a_raw = gen_well_conditioned(303, n);
        for r in 0..n {
            for c in r + 1..n {
                a_raw[r * n + c] = 0.0;
            }
        }
        let b_raw = gen_vals(404, n * k);
        let a = owned_float(dtype, &[n, n], &a_raw);
        let b = owned_float(dtype, &[n, k], &b_raw);
        let node = make_node("linalg_solve_triangular", 2, out_slots(1), vec![]);
        let mut x = poisoned_output(dtype, &[n, k]);
        run_op(&ep, &node, &[&a, &b], std::slice::from_mut(&mut x)).unwrap();
        let recon = matmul_f64(&to_f64_vec(&a), &to_f64_vec(&x), n, n, k);
        let err = max_abs_diff(&recon, &to_f64_vec(&b));
        assert!(err <= tol, "TriangularSolve 128x80 {dtype:?} err={err}");
    }
}

#[test]
fn lu_factor_and_lu_solve_rectangular_modes_and_large() {
    let ep = CpuExecutionProvider::new().unwrap();

    // Rectangular LuFactor (tall M > N and wide M < N) + square, both pivot=1 and pivot=0.
    for (m, n, pivot) in [(8, 5, 1i64), (5, 8, 1), (10, 10, 1), (8, 8, 0)] {
        let k = m.min(n);
        let node = make_node(
            "linalg_lu_factor_ex",
            1,
            out_slots(3),
            vec![("pivot", Attribute::Int(pivot))],
        );
        let mut a_vals = gen_vals(500 + m as u64, m * n);
        for i in 0..k {
            a_vals[i * n + i] += 3.0;
        }
        let a = Owned::f64(&[m, n], &a_vals);
        let mut outs = [
            poisoned_output(DataType::Float64, &[m, n]),
            poisoned_output(DataType::Int32, &[k]),
            poisoned_output(DataType::Int32, &[]),
        ];
        run_op(&ep, &node, &[&a], &mut outs).unwrap();
        let lu = outs[0].to_f64();
        let piv = to_i32_vec(&outs[1]);
        assert_eq!(to_i32_vec(&outs[2]), [0]);

        // Reconstruct P @ A and L @ U.
        let mut pa = a_vals.clone();
        for (idx, &p) in piv.iter().enumerate() {
            let pr = (p - 1) as usize;
            if pr != idx {
                for c in 0..n {
                    pa.swap(idx * n + c, pr * n + c);
                }
            }
        }
        let mut l = vec![0.0; m * k];
        let mut u = vec![0.0; k * n];
        for r in 0..m {
            for c in 0..k {
                l[r * k + c] = if r > c {
                    lu[r * n + c]
                } else if r == c {
                    1.0
                } else {
                    0.0
                };
            }
        }
        for r in 0..k {
            for c in r..n {
                u[r * n + c] = lu[r * n + c];
            }
        }
        let prod = matmul_f64(&l, &u, m, k, n);
        let err = max_abs_diff(&prod, &pa);
        assert!(err < 1e-12, "LuFactor {m}x{n} pivot={pivot} err={err}");
    }

    // Singular matrix reports 1-based first zero diagonal in info.
    let sing = Owned::f64(&[3, 3], &[1., 2., 3., 2., 4., 6., 0., 1., 1.]);
    let lu_node = make_node("linalg_lu_factor_ex", 1, out_slots(3), vec![]);
    let mut outs = [
        poisoned_output(DataType::Float64, &[3, 3]),
        poisoned_output(DataType::Int32, &[3]),
        poisoned_output(DataType::Int32, &[]),
    ];
    run_op(&ep, &lu_node, &[&sing], &mut outs).unwrap();
    assert!(to_i32_vec(&outs[2])[0] > 0);

    // Chained LuFactor -> LuSolve across all 4 (left, adjoint) modes and batched large 128x128.
    with_parallel_pool(|| {
        let n = 16;
        let k = 7;
        let batch = 3;
        let mut a_all = Vec::new();
        for b in 0..batch {
            a_all.extend(gen_well_conditioned(600 + b as u64, n));
        }
        let a_t = Owned::f64(&[batch, n, n], &a_all);
        let mut lu_outs = [
            poisoned_output(DataType::Float64, &[batch, n, n]),
            poisoned_output(DataType::Int32, &[batch, n]),
            poisoned_output(DataType::Int32, &[batch]),
        ];
        run_op(&ep, &lu_node, &[&a_t], &mut lu_outs).unwrap();

        for left in [0i64, 1] {
            for adjoint in [0i64, 1] {
                let solve_node = make_node(
                    "linalg_lu_solve",
                    3,
                    out_slots(1),
                    vec![
                        ("left", Attribute::Int(left)),
                        ("adjoint", Attribute::Int(adjoint)),
                    ],
                );
                let b_shape = if left == 1 {
                    [batch, n, k]
                } else {
                    [batch, k, n]
                };
                let b_vals = gen_vals(700, batch * n * k);
                let b_t = Owned::f64(&b_shape, &b_vals);
                let mut x_t = poisoned_output(DataType::Float64, &b_shape);
                run_op(
                    &ep,
                    &solve_node,
                    &[&lu_outs[0], &lu_outs[1], &b_t],
                    std::slice::from_mut(&mut x_t),
                )
                .unwrap();
                let x_all = x_t.to_f64();
                for bi in 0..batch {
                    let ab = &a_all[bi * n * n..(bi + 1) * n * n];
                    let op_a = if adjoint == 1 {
                        transpose_f64(ab, n, n)
                    } else {
                        ab.to_vec()
                    };
                    let xb = &x_all[bi * n * k..(bi + 1) * n * k];
                    let bb = &b_vals[bi * n * k..(bi + 1) * n * k];
                    let recon = if left == 1 {
                        matmul_f64(&op_a, xb, n, n, k)
                    } else {
                        matmul_f64(xb, &op_a, k, n, n)
                    };
                    let err = max_abs_diff(&recon, bb);
                    assert!(
                        err < 1e-11,
                        "LuSolve left={left} adj={adjoint} batch={bi} err={err}"
                    );
                }
            }
        }
    });

    // Large 128x128 LuFactor + LuSolve in f32.
    let n = 128;
    let k = 48;
    let a_vals = gen_well_conditioned(808, n);
    let b_vals = gen_vals(809, n * k);
    let a = Owned::f32(
        &[n, n],
        &a_vals.iter().map(|&v| v as f32).collect::<Vec<_>>(),
    );
    let b = Owned::f32(
        &[n, k],
        &b_vals.iter().map(|&v| v as f32).collect::<Vec<_>>(),
    );
    let mut lu_outs = [
        poisoned_output(DataType::Float32, &[n, n]),
        poisoned_output(DataType::Int32, &[n]),
        poisoned_output(DataType::Int32, &[]),
    ];
    run_op(&ep, &lu_node, &[&a], &mut lu_outs).unwrap();
    let solve_node = make_node("linalg_lu_solve", 3, out_slots(1), vec![]);
    let mut x = poisoned_output(DataType::Float32, &[n, k]);
    run_op(
        &ep,
        &solve_node,
        &[&lu_outs[0], &lu_outs[1], &b],
        std::slice::from_mut(&mut x),
    )
    .unwrap();
    let recon = matmul_f64(&to_f64_vec(&a), &to_f64_vec(&x), n, n, k);
    let err = max_abs_diff(&recon, &to_f64_vec(&b));
    assert!(err < 5e-4, "LuSolve 128x48 f32 err={err}");

    // Out-of-range pivot produces an actionable error.
    let bad_piv = Owned::i32(&[2], &[1, 9]);
    let lu2 = Owned::f32(&[2, 2], &[1., 0., 0., 1.]);
    let b2 = Owned::f32(&[2, 1], &[1., 2.]);
    let mut x2 = poisoned_output(DataType::Float32, &[2, 1]);
    let err = run_op(
        &ep,
        &solve_node,
        &[&lu2, &bad_piv, &b2],
        std::slice::from_mut(&mut x2),
    )
    .unwrap_err();
    assert!(err.to_string().contains("pivots[1]=9"), "{err}");
}

#[test]
fn qr_modes_rectangular_dtypes_and_large() {
    let ep = CpuExecutionProvider::new().unwrap();

    with_parallel_pool(|| {
        for (m, n) in [(12, 7), (7, 12), (10, 10)] {
            let k = m.min(n);
            for mode in ["reduced", "complete", "r"] {
                let node = make_node(
                    "linalg_qr",
                    1,
                    out_slots(2),
                    vec![("mode", Attribute::String(mode.into()))],
                );
                let batch = 3;
                let a_raw = gen_vals(900 + m as u64 + n as u64, batch * m * n);
                let a = Owned::f64(&[batch, m, n], &a_raw);
                let (q_shape, r_shape) = match mode {
                    "reduced" => ([batch, m, k], [batch, k, n]),
                    "complete" => ([batch, m, m], [batch, m, n]),
                    "r" => ([batch, 0, 0], [batch, k, n]),
                    _ => unreachable!(),
                };
                let mut outs = [
                    poisoned_output(DataType::Float64, &q_shape),
                    poisoned_output(DataType::Float64, &r_shape),
                ];
                run_op(&ep, &node, &[&a], &mut outs).unwrap();
                let r_all = outs[1].to_f64();
                let r_rows = r_shape[1];
                let q_cols = q_shape[2];

                if mode != "r" {
                    let q_all = outs[0].to_f64();
                    for b in 0..batch {
                        let ab = &a_raw[b * m * n..(b + 1) * m * n];
                        let qb = &q_all[b * m * q_cols..(b + 1) * m * q_cols];
                        let rb = &r_all[b * r_rows * n..(b + 1) * r_rows * n];
                        // R must be upper trapezoidal.
                        for r in 0..r_rows {
                            for c in 0..r.min(n) {
                                assert_eq!(rb[r * n + c], 0.0);
                            }
                        }
                        let qt = transpose_f64(qb, m, q_cols);
                        let qtq = matmul_f64(&qt, qb, q_cols, m, q_cols);
                        assert!(
                            max_eye_err(&qtq, q_cols) < 1e-12,
                            "Qr {mode} {m}x{n} Q^T Q not identity"
                        );
                        let qr_prod = matmul_f64(qb, rb, m, q_cols, n);
                        assert!(
                            max_abs_diff(&qr_prod, ab) < 1e-12,
                            "Qr {mode} {m}x{n} Q R != A"
                        );
                    }
                } else {
                    assert!(outs[0].bytes.is_empty());
                }
            }
        }
    });

    // Large blocked 128x96 QR in f32 and f16/bf16 smoke.
    let node = make_node("linalg_qr", 1, out_slots(2), vec![]);
    let (m, n) = (128, 96);
    let a_vals = gen_vals(950, m * n);
    let a = owned_float(DataType::Float32, &[m, n], &a_vals);
    let mut outs = [
        poisoned_output(DataType::Float32, &[m, n]),
        poisoned_output(DataType::Float32, &[n, n]),
    ];
    run_op(&ep, &node, &[&a], &mut outs).unwrap();
    let q = to_f64_vec(&outs[0]);
    let r = to_f64_vec(&outs[1]);
    let qr_prod = matmul_f64(&q, &r, m, n, n);
    assert!(max_abs_diff(&qr_prod, &to_f64_vec(&a)) < 1e-4);
    let qtq = matmul_f64(&transpose_f64(&q, m, n), &q, n, m, n);
    assert!(max_eye_err(&qtq, n) < 1e-4);

    for (dtype, tol) in [(DataType::Float16, 2e-2), (DataType::BFloat16, 6e-2)] {
        let a_h = owned_float(dtype, &[5, 4], &gen_vals(951, 20));
        let mut outs_h = [
            poisoned_output(dtype, &[5, 4]),
            poisoned_output(dtype, &[4, 4]),
        ];
        run_op(&ep, &node, &[&a_h], &mut outs_h).unwrap();
        let prod = matmul_f64(&to_f64_vec(&outs_h[0]), &to_f64_vec(&outs_h[1]), 5, 4, 4);
        assert!(max_abs_diff(&prod, &to_f64_vec(&a_h)) <= tol);
    }
}

#[test]
fn svd_rectangular_modes_edge_cases_and_large() {
    let ep = CpuExecutionProvider::new().unwrap();

    // Square, tall (M > N), wide (M < N), full_matrices=0/1, batched Rayon.
    with_parallel_pool(|| {
        for (m, n) in [(9, 5), (5, 9), (8, 8), (1, 5), (5, 1), (1, 1)] {
            let k = m.min(n);
            for full in [0i64, 1] {
                let node = make_node(
                    "linalg_svd",
                    1,
                    out_slots(3),
                    vec![("full_matrices", Attribute::Int(full))],
                );
                let batch = 3;
                let a_raw = gen_vals(1000 + (m * 17 + n) as u64, batch * m * n);
                let a = Owned::f64(&[batch, m, n], &a_raw);
                let u_cols = if full == 1 { m } else { k };
                let vh_rows = if full == 1 { n } else { k };
                let mut outs = [
                    poisoned_output(DataType::Float64, &[batch, m, u_cols]),
                    poisoned_output(DataType::Float64, &[batch, k]),
                    poisoned_output(DataType::Float64, &[batch, vh_rows, n]),
                ];
                run_op(&ep, &node, &[&a], &mut outs).unwrap();
                let u_all = outs[0].to_f64();
                let s_all = outs[1].to_f64();
                let vh_all = outs[2].to_f64();
                for b in 0..batch {
                    let ab = &a_raw[b * m * n..(b + 1) * m * n];
                    let ub = &u_all[b * m * u_cols..(b + 1) * m * u_cols];
                    let sb = &s_all[b * k..(b + 1) * k];
                    let vhb = &vh_all[b * vh_rows * n..(b + 1) * vh_rows * n];

                    // Singular values non-negative and descending.
                    for i in 0..k {
                        assert!(sb[i] >= 0.0, "negative singular value {}", sb[i]);
                        if i + 1 < k {
                            assert!(
                                sb[i] >= sb[i + 1] - 1e-12,
                                "unsorted singular values: {sb:?}"
                            );
                        }
                    }
                    // U^T U = I and Vh Vh^T = I.
                    let utu = matmul_f64(&transpose_f64(ub, m, u_cols), ub, u_cols, m, u_cols);
                    assert!(
                        max_eye_err(&utu, u_cols) < 1e-11,
                        "U^T U err {m}x{n} full={full}"
                    );
                    let vhv = matmul_f64(vhb, &transpose_f64(vhb, vh_rows, n), vh_rows, n, vh_rows);
                    assert!(
                        max_eye_err(&vhv, vh_rows) < 1e-11,
                        "Vh Vh^T err {m}x{n} full={full}"
                    );

                    // Reconstruct U[:, 0..k] diag(S) Vh[0..k, :] == A.
                    let mut us = vec![0.0; m * k];
                    for r in 0..m {
                        for c in 0..k {
                            us[r * k + c] = ub[r * u_cols + c] * sb[c];
                        }
                    }
                    let recon = matmul_f64(&us, &vhb[..k * n], m, k, n);
                    let err = max_abs_diff(&recon, ab);
                    assert!(
                        err < 1e-11,
                        "SVD {m}x{n} full={full} batch={b} recon err={err}"
                    );
                }
            }
        }
    });

    // compute_uv = 0 (1-output and 3-output forms) matches singular values from compute_uv = 1.
    let a_vals = gen_vals(1111, 7 * 5);
    let a = Owned::f64(&[7, 5], &a_vals);
    let node_uv = make_node("linalg_svd", 1, out_slots(3), vec![]);
    let mut outs_uv = [
        poisoned_output(DataType::Float64, &[7, 7]),
        poisoned_output(DataType::Float64, &[5]),
        poisoned_output(DataType::Float64, &[5, 5]),
    ];
    run_op(&ep, &node_uv, &[&a], &mut outs_uv).unwrap();
    let s_ref = outs_uv[1].to_f64();

    let node_vals1 = make_node(
        "linalg_svd",
        1,
        out_slots(1),
        vec![("compute_uv", Attribute::Int(0))],
    );
    let mut s_only = poisoned_output(DataType::Float64, &[5]);
    run_op(&ep, &node_vals1, &[&a], std::slice::from_mut(&mut s_only)).unwrap();
    assert!(max_abs_diff(&s_only.to_f64(), &s_ref) < 1e-12);

    // Rank-deficient, all-zero, and extreme-scale matrices.
    let zero = Owned::f64(&[4, 3], &[0.0; 12]);
    let mut outs_z = [
        poisoned_output(DataType::Float64, &[4, 4]),
        poisoned_output(DataType::Float64, &[3]),
        poisoned_output(DataType::Float64, &[3, 3]),
    ];
    run_op(&ep, &node_uv, &[&zero], &mut outs_z).unwrap();
    assert_eq!(outs_z[1].to_f64(), [0.0, 0.0, 0.0]);
    assert!(max_eye_err(&outs_z[0].to_f64(), 4) < 1e-12);

    let rank1: Vec<f64> = (0..5)
        .flat_map(|r| (0..4).map(move |c| ((r + 1) as f64) * ((c + 1) as f64) * 1e20))
        .collect();
    let a_r1 = Owned::f64(&[5, 4], &rank1);
    let mut outs_r1 = [
        poisoned_output(DataType::Float64, &[5, 4]),
        poisoned_output(DataType::Float64, &[4]),
        poisoned_output(DataType::Float64, &[4, 4]),
    ];
    let node_thin = make_node(
        "linalg_svd",
        1,
        out_slots(3),
        vec![("full_matrices", Attribute::Int(0))],
    );
    run_op(&ep, &node_thin, &[&a_r1], &mut outs_r1).unwrap();
    let s_r1 = outs_r1[1].to_f64();
    let expected_s0 =
        ((1.0 + 4.0 + 9.0 + 16.0 + 25.0_f64) * (1.0 + 4.0 + 9.0 + 16.0_f64)).sqrt() * 1e20;
    assert!((s_r1[0] - expected_s0).abs() / expected_s0 < 1e-12);
    assert!(s_r1[1] / expected_s0 < 1e-12);

    // Large blocked LABRD (128x128) and Chan's R-SVD (200x64) in f32.
    for (m, n) in [(128, 128), (200, 64)] {
        let raw = gen_vals(1200 + m as u64, m * n);
        let a_big = owned_float(DataType::Float32, &[m, n], &raw);
        let mut outs_big = [
            poisoned_output(DataType::Float32, &[m, n]),
            poisoned_output(DataType::Float32, &[n]),
            poisoned_output(DataType::Float32, &[n, n]),
        ];
        run_op(&ep, &node_thin, &[&a_big], &mut outs_big).unwrap();
        let u = to_f64_vec(&outs_big[0]);
        let s = to_f64_vec(&outs_big[1]);
        let vh = to_f64_vec(&outs_big[2]);
        let mut us = vec![0.0; m * n];
        for r in 0..m {
            for c in 0..n {
                us[r * n + c] = u[r * n + c] * s[c];
            }
        }
        let recon = matmul_f64(&us, &vh, m, n, n);
        let err = max_abs_diff(&recon, &to_f64_vec(&a_big));
        assert!(err < 5e-4, "SVD {m}x{n} f32 recon err={err}");
    }
}

#[test]
fn eigh_uplo_dtypes_repeated_and_large() {
    let ep = CpuExecutionProvider::new().unwrap();

    with_parallel_pool(|| {
        for uplo in ["L", "U"] {
            let node = make_node(
                "linalg_eigh",
                1,
                out_slots(2),
                vec![("uplo", Attribute::String(uplo.into()))],
            );
            for (dtype, tol) in [
                (DataType::Float64, 1e-11),
                (DataType::Float32, 1e-4),
                (DataType::Float16, 3e-2),
                (DataType::BFloat16, 8e-2),
            ] {
                let batch = 3;
                let n = 10;
                let mut raw_input = Vec::new();
                let mut sym_ref = Vec::new();
                for b in 0..batch {
                    let sym = gen_spd(1300 + b as u64, n);
                    let mut poisoned_tri = sym.clone();
                    // Put garbage in the unread triangle to verify uplo is honored.
                    for r in 0..n {
                        for c in 0..n {
                            if (uplo == "L" && r < c) || (uplo == "U" && r > c) {
                                poisoned_tri[r * n + c] = 99.0;
                            }
                        }
                    }
                    raw_input.extend(poisoned_tri);
                    sym_ref.extend(sym);
                }
                let a = owned_float(dtype, &[batch, n, n], &raw_input);
                // Re-symmetrize quantized input for exact reference comparison.
                let a_q = to_f64_vec(&a);
                let mut outs = [
                    poisoned_output(dtype, &[batch, n]),
                    poisoned_output(dtype, &[batch, n, n]),
                ];
                run_op(&ep, &node, &[&a], &mut outs).unwrap();
                let w_all = to_f64_vec(&outs[0]);
                let v_all = to_f64_vec(&outs[1]);
                for b in 0..batch {
                    let wb = &w_all[b * n..(b + 1) * n];
                    let vb = &v_all[b * n * n..(b + 1) * n * n];
                    let mut ab_sym = vec![0.0; n * n];
                    let aq = &a_q[b * n * n..(b + 1) * n * n];
                    for r in 0..n {
                        ab_sym[r * n + r] = aq[r * n + r];
                        for c in 0..r {
                            let val = if uplo == "L" {
                                aq[r * n + c]
                            } else {
                                aq[c * n + r]
                            };
                            ab_sym[r * n + c] = val;
                            ab_sym[c * n + r] = val;
                        }
                    }
                    for i in 0..n - 1 {
                        assert!(
                            wb[i] <= wb[i + 1] + tol,
                            "eigenvalues not ascending: {wb:?}"
                        );
                    }
                    let vtv = matmul_f64(&transpose_f64(vb, n, n), vb, n, n, n);
                    assert!(
                        max_eye_err(&vtv, n) <= tol,
                        "Eigh {uplo} {dtype:?} V^T V err"
                    );
                    let mut vw = vec![0.0; n * n];
                    for r in 0..n {
                        for c in 0..n {
                            vw[r * n + c] = vb[r * n + c] * wb[c];
                        }
                    }
                    let recon = matmul_f64(&vw, &transpose_f64(vb, n, n), n, n, n);
                    let err = max_abs_diff(&recon, &ab_sym);
                    assert!(
                        err <= tol,
                        "Eigh {uplo} {dtype:?} batch={b} recon err={err} > {tol}"
                    );
                }
            }
        }
    });

    // Large blocked LATRD 128x128 Eigh in f64 + 1-output eigenvalues-only mode.
    let n = 128;
    let sym = gen_spd(1400, n);
    let a = Owned::f64(&[n, n], &sym);
    let node2 = make_node("linalg_eigh", 1, out_slots(2), vec![]);
    let mut outs2 = [
        poisoned_output(DataType::Float64, &[n]),
        poisoned_output(DataType::Float64, &[n, n]),
    ];
    run_op(&ep, &node2, &[&a], &mut outs2).unwrap();
    let w = outs2[0].to_f64();
    let v = outs2[1].to_f64();
    let mut vw = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            vw[r * n + c] = v[r * n + c] * w[c];
        }
    }
    let recon = matmul_f64(&vw, &transpose_f64(&v, n, n), n, n, n);
    assert!(
        max_abs_diff(&recon, &sym) < 1e-10,
        "Eigh 128x128 f64 recon err"
    );

    let node1 = make_node("linalg_eigh", 1, out_slots(1), vec![]);
    let mut w_only = poisoned_output(DataType::Float64, &[n]);
    run_op(&ep, &node1, &[&a], std::slice::from_mut(&mut w_only)).unwrap();
    assert!(max_abs_diff(&w_only.to_f64(), &w) < 1e-11);

    // Repeated eigenvalues (scaled identity), 1x1, and empty.
    let mut eye5 = vec![0.0; 25];
    for i in 0..5 {
        eye5[i * 5 + i] = 3.5;
    }
    let a_eye = Owned::f64(&[5, 5], &eye5);
    let mut outs_eye = [
        poisoned_output(DataType::Float64, &[5]),
        poisoned_output(DataType::Float64, &[5, 5]),
    ];
    run_op(&ep, &node2, &[&a_eye], &mut outs_eye).unwrap();
    assert!(max_abs_diff(&outs_eye[0].to_f64(), &[3.5; 5]) < 1e-12);
    let v_eye = outs_eye[1].to_f64();
    assert!(
        max_eye_err(
            &matmul_f64(&transpose_f64(&v_eye, 5, 5), &v_eye, 5, 5, 5),
            5
        ) < 1e-12
    );

    let a1 = Owned::f32(&[1, 1], &[-2.5]);
    let mut outs1 = [
        poisoned_output(DataType::Float32, &[1]),
        poisoned_output(DataType::Float32, &[1, 1]),
    ];
    run_op(&ep, &node2, &[&a1], &mut outs1).unwrap();
    assert_eq!(outs1[0].to_f32(), [-2.5]);
    assert_eq!(outs1[1].to_f32(), [1.0]);

    let a0 = Owned::f32(&[2, 0, 0], &[]);
    let mut outs0 = [
        Owned::zeros(DataType::Float32, &[2, 0]),
        Owned::zeros(DataType::Float32, &[2, 0, 0]),
    ];
    run_op(&ep, &node2, &[&a0], &mut outs0).unwrap();
    assert!(outs0[0].bytes.is_empty() && outs0[1].bytes.is_empty());
}

#[test]
fn svd_half_dtypes_compute_uv0_3out_empty_and_supports_op_rejections() {
    let ep = CpuExecutionProvider::new().unwrap();

    // f16 and bf16 SVD reconstruction.
    let node_thin = make_node(
        "linalg_svd",
        1,
        out_slots(3),
        vec![("full_matrices", Attribute::Int(0))],
    );
    for (dtype, tol) in [(DataType::Float16, 2e-2), (DataType::BFloat16, 6e-2)] {
        let raw = gen_vals(1500, 5 * 4);
        let a = owned_float(dtype, &[5, 4], &raw);
        let mut outs = [
            poisoned_output(dtype, &[5, 4]),
            poisoned_output(dtype, &[4]),
            poisoned_output(dtype, &[4, 4]),
        ];
        run_op(&ep, &node_thin, &[&a], &mut outs).unwrap();
        let u = to_f64_vec(&outs[0]);
        let s = to_f64_vec(&outs[1]);
        let vh = to_f64_vec(&outs[2]);
        let mut us = vec![0.0; 20];
        for r in 0..5 {
            for c in 0..4 {
                us[r * 4 + c] = u[r * 4 + c] * s[c];
            }
        }
        let recon = matmul_f64(&us, &vh, 5, 4, 4);
        assert!(max_abs_diff(&recon, &to_f64_vec(&a)) <= tol);
    }

    // compute_uv=0 with 3 outputs (empty U, Vh).
    let node_uv0_3 = make_node(
        "linalg_svd",
        1,
        out_slots(3),
        vec![("compute_uv", Attribute::Int(0))],
    );
    let a = Owned::f32(
        &[2, 4, 3],
        &gen_vals(1501, 24)
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<_>>(),
    );
    let mut outs3 = [
        Owned::zeros(DataType::Float32, &[2, 0, 0]),
        poisoned_output(DataType::Float32, &[2, 3]),
        Owned::zeros(DataType::Float32, &[2, 0, 0]),
    ];
    run_op(&ep, &node_uv0_3, &[&a], &mut outs3).unwrap();
    assert!(outs3[0].bytes.is_empty() && outs3[2].bytes.is_empty());
    assert!(outs3[1].to_f32().iter().all(|v| v.is_finite() && *v >= 0.0));

    // Empty matrices for Svd: [2, 0, 3], [2, 3, 0], [0, 3, 3].
    let node_full = make_node("linalg_svd", 1, out_slots(3), vec![]);
    for (a_s, u_s, s_s, vh_s) in [
        (&[2, 0, 3][..], &[2, 0, 0][..], &[2, 0][..], &[2, 3, 3][..]),
        (&[2, 3, 0][..], &[2, 3, 3][..], &[2, 0][..], &[2, 0, 0][..]),
        (&[0, 3, 3][..], &[0, 3, 3][..], &[0, 3][..], &[0, 3, 3][..]),
    ] {
        let ae = Owned::f32(a_s, &[]);
        let mut outse = [
            poisoned_output(DataType::Float32, u_s),
            Owned::zeros(DataType::Float32, s_s),
            poisoned_output(DataType::Float32, vh_s),
        ];
        run_op(&ep, &node_full, &[&ae], &mut outse).unwrap();
        if u_s == [2, 3, 3] {
            let u_vals = to_f64_vec(&outse[0]);
            assert!(max_eye_err(&u_vals[..9], 3) < 1e-6);
            assert!(max_eye_err(&u_vals[9..], 3) < 1e-6);
        }
        if vh_s == [2, 3, 3] {
            let vh_vals = to_f64_vec(&outse[2]);
            assert!(max_eye_err(&vh_vals[..9], 3) < 1e-6);
            assert!(max_eye_err(&vh_vals[9..], 3) < 1e-6);
        }
    }

    // supports_op negative/rejection checks.
    let chol = make_node("linalg_cholesky_ex", 1, out_slots(1), vec![]);
    assert!(
        !ep.supports_op(&chol, 1, &[static_shape([3, 4])], &[DataType::Float32], &[])
            .is_supported()
    );
    assert!(
        !ep.supports_op(&chol, 1, &[static_shape([3, 3])], &[DataType::Int32], &[])
            .is_supported()
    );

    let lusolve = make_node("linalg_lu_solve", 3, out_slots(1), vec![]);
    assert!(
        !ep.supports_op(
            &lusolve,
            1,
            &[
                static_shape([3, 3]),
                static_shape([3]),
                static_shape([3, 2])
            ],
            &[DataType::Float32, DataType::Int64, DataType::Float32],
            &[]
        )
        .is_supported()
    );
    assert!(
        !ep.supports_op(
            &lusolve,
            1,
            &[
                static_shape([3, 3]),
                static_shape([4]),
                static_shape([3, 2])
            ],
            &[DataType::Float32, DataType::Int32, DataType::Float32],
            &[]
        )
        .is_supported()
    );
}

#[test]
fn extreme_scale_subnormal_local_deflation_and_one_sided_svd_regressions() {
    let ep = CpuExecutionProvider::new().unwrap();

    // 1. Subnormal pivot Inverse: A = [[s, s], [s, -s]] with s = 4e-309 has finite inverse ~±1.25e308.
    let s = 4e-309_f64;
    let inv_node = make_node("linalg_inv", 1, out_slots(1), vec![]);
    let a_sub = Owned::f64(&[2, 2], &[s, s, s, -s]);
    let mut inv_sub = poisoned_output(DataType::Float64, &[2, 2]);
    run_op(
        &ep,
        &inv_node,
        &[&a_sub],
        std::slice::from_mut(&mut inv_sub),
    )
    .unwrap();
    let got = inv_sub.to_f64();
    let want = 0.5 / s;
    assert!(
        got.iter().all(|v| v.is_finite()),
        "subnormal inverse had non-finite: {got:?}"
    );
    for (&g, &w) in got.iter().zip(&[want, want, want, -want]) {
        assert!((g - w).abs() / w.abs() < 1e-12, "got {g}, want {w}");
    }

    // 2. Near-MAX QR reflector: [1.3e308, 2e307]^T must produce finite Q and R without overflow.
    let qr_node = make_node("linalg_qr", 1, out_slots(2), vec![]);
    let a_max = Owned::f64(&[2, 1], &[1.3e308, 2.0e307]);
    let mut qr_outs = [
        poisoned_output(DataType::Float64, &[2, 1]),
        poisoned_output(DataType::Float64, &[1, 1]),
    ];
    run_op(&ep, &qr_node, &[&a_max], &mut qr_outs).unwrap();
    let q_max = qr_outs[0].to_f64();
    let r_max = qr_outs[1].to_f64();
    assert!(q_max.iter().all(|v| v.is_finite()) && r_max.iter().all(|v| v.is_finite()));
    let recon = [q_max[0] * r_max[0], q_max[1] * r_max[0]];
    assert!((recon[0] - 1.3e308).abs() / 1.3e308 < 1e-12);
    assert!((recon[1] - 2.0e307).abs() / 2.0e307 < 1e-12);

    // 3. Subnormal Eigh and single-column SVD must not overflow 1/scale and U must be unit length.
    let eigh_node = make_node("linalg_eigh", 1, out_slots(2), vec![]);
    let a_sub_eigh = Owned::f64(&[2, 2], &[s, 0.0, 0.0, s]);
    let mut eigh_outs = [
        poisoned_output(DataType::Float64, &[2]),
        poisoned_output(DataType::Float64, &[2, 2]),
    ];
    run_op(&ep, &eigh_node, &[&a_sub_eigh], &mut eigh_outs).unwrap();
    let w_sub = eigh_outs[0].to_f64();
    assert!(
        w_sub
            .iter()
            .all(|v| v.is_finite() && (*v - s).abs() <= 1e-320),
        "{w_sub:?}"
    );

    let svd_thin = make_node(
        "linalg_svd",
        1,
        out_slots(3),
        vec![("full_matrices", Attribute::Int(0))],
    );
    let a_sub_col = Owned::f64(&[2, 1], &[s, s]);
    let mut svd_col_outs = [
        poisoned_output(DataType::Float64, &[2, 1]),
        poisoned_output(DataType::Float64, &[1]),
        poisoned_output(DataType::Float64, &[1, 1]),
    ];
    run_op(&ep, &svd_thin, &[&a_sub_col], &mut svd_col_outs).unwrap();
    let s_col = svd_col_outs[1].to_f64()[0];
    let u_col = svd_col_outs[0].to_f64();
    let want_s = s * std::f64::consts::SQRT_2;
    assert!(
        s_col.is_finite() && (s_col - want_s).abs() / want_s < 1e-12,
        "s_col={s_col}"
    );
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    assert!(
        (u_col[0] - inv_sqrt2).abs() < 1e-14 && (u_col[1] - inv_sqrt2).abs() < 1e-14,
        "subnormal 1-col SVD U must be unit vector, got {u_col:?}"
    );

    // 4. SVD local relative deflation: [[1, 0, 0], [0, d, d], [0, 0, d]] with d = 1e-18.
    let d = 1e-18_f64;
    let a_decoupled = Owned::f64(&[3, 3], &[1.0, 0.0, 0.0, 0.0, d, d, 0.0, 0.0, d]);
    let mut svd_dec_outs = [
        poisoned_output(DataType::Float64, &[3, 3]),
        poisoned_output(DataType::Float64, &[3]),
        poisoned_output(DataType::Float64, &[3, 3]),
    ];
    run_op(&ep, &svd_thin, &[&a_decoupled], &mut svd_dec_outs).unwrap();
    let s_dec = svd_dec_outs[1].to_f64();
    let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
    let want1 = phi * d;
    let want2 = (phi - 1.0) * d;
    assert!((s_dec[0] - 1.0).abs() < 1e-14, "{s_dec:?}");
    assert!(
        (s_dec[1] - want1).abs() / want1 < 1e-12,
        "got {}, want {want1}",
        s_dec[1]
    );
    assert!(
        (s_dec[2] - want2).abs() / want2 < 1e-12,
        "got {}, want {want2}",
        s_dec[2]
    );

    // 5. One-sided wide SVD: [2, 2048] with full_matrices=1 and Vh absent must not allocate Vh.
    let svd_u_only = make_node(
        "linalg_svd",
        1,
        vec![Some(ValueId(100)), Some(ValueId(101)), None],
        vec![("full_matrices", Attribute::Int(1))],
    );
    let a_wide = Owned::f64(&[2, 2048], &gen_vals(1600, 4096));
    let kernel = ep.get_kernel(&svd_u_only, &[vec![2, 2048]], 1).unwrap();
    let mut u_out = poisoned_output(DataType::Float64, &[2, 2]);
    let mut s_out = poisoned_output(DataType::Float64, &[2]);
    let mut vh_absent = Owned::zeros(DataType::Float64, &[0, 0]);
    let mut outs = [
        u_out.view_mut(),
        s_out.view_mut(),
        vh_absent.view_mut().mark_absent(),
    ];
    kernel.execute(&[a_wide.view()], &mut outs).unwrap();
    let u_vals = u_out.to_f64();
    assert!(
        max_eye_err(
            &matmul_f64(&transpose_f64(&u_vals, 2, 2), &u_vals, 2, 2, 2),
            2
        ) < 1e-12
    );
    assert!(s_out.to_f64().iter().all(|v| v.is_finite() && *v > 0.0));
}

#[test]
fn numerical_accuracy_and_checked_contract_regressions() {
    let ep = CpuExecutionProvider::new().unwrap();

    // 1. Exact LU division: duplicate-row [[49, 1], [49, 1]] is strictly singular
    //    (49 * (1/49) would round to 0.9999999999999999 and fabricate pivot 1.11e-16).
    let dup49 = Owned::f64(&[2, 2], &[49.0, 1.0, 49.0, 1.0]);
    let inv_node = make_node("linalg_inv", 1, out_slots(1), vec![]);
    let mut inv_out = poisoned_output(DataType::Float64, &[2, 2]);
    let err = run_op(
        &ep,
        &inv_node,
        &[&dup49],
        std::slice::from_mut(&mut inv_out),
    )
    .unwrap_err();
    assert!(err.to_string().contains("singular at pivot 1"), "{err}");

    let lu_ex = make_node("linalg_lu_factor_ex", 1, out_slots(3), vec![]);
    let mut lu3 = [
        poisoned_output(DataType::Float64, &[2, 2]),
        poisoned_output(DataType::Int32, &[2]),
        poisoned_output(DataType::Int32, &[]),
    ];
    run_op(&ep, &lu_ex, &[&dup49], &mut lu3).unwrap();
    assert_eq!(to_i32_vec(&lu3[2]), [2]);

    // 2. Checked 2-output linalg_lu_factor_ex errors on nonzero info (including pivot=0).
    let lu_checked = make_node(
        "linalg_lu_factor_ex",
        1,
        out_slots(2),
        vec![("pivot", Attribute::Int(0))],
    );
    let zero_top = Owned::f64(&[2, 2], &[0.0, 1.0, 2.0, 3.0]);
    let mut lu2 = [
        poisoned_output(DataType::Float64, &[2, 2]),
        poisoned_output(DataType::Int32, &[2]),
    ];
    let err = run_op(&ep, &lu_checked, &[&zero_top], &mut lu2).unwrap_err();
    assert!(err.to_string().contains("U[1, 1] == 0"), "{err}");

    let lu_checked_piv = make_node("linalg_lu_factor_ex", 1, out_slots(2), vec![]);
    let mut lu2b = [
        poisoned_output(DataType::Float64, &[2, 2]),
        poisoned_output(DataType::Int32, &[2]),
    ];
    let err = run_op(&ep, &lu_checked_piv, &[&dup49], &mut lu2b).unwrap_err();
    assert!(err.to_string().contains("U[2, 2] == 0"), "{err}");

    // 3. SVD relative accuracy on tiny nonzero diagonal [[1, 1], [0, 1e-20]]:
    //    true singular values are sqrt(2) and 1e-20 / sqrt(2) ≈ 7.071067811865475e-21.
    let svd_thin = make_node(
        "linalg_svd",
        1,
        out_slots(3),
        vec![("full_matrices", Attribute::Int(0))],
    );
    let a_tiny = Owned::f64(&[2, 2], &[1.0, 1.0, 0.0, 1e-20]);
    let mut svd_tiny_outs = [
        poisoned_output(DataType::Float64, &[2, 2]),
        poisoned_output(DataType::Float64, &[2]),
        poisoned_output(DataType::Float64, &[2, 2]),
    ];
    run_op(&ep, &svd_thin, &[&a_tiny], &mut svd_tiny_outs).unwrap();
    let s_tiny = svd_tiny_outs[1].to_f64();
    let want_s0 = std::f64::consts::SQRT_2;
    let want_s1 = 1e-20 * std::f64::consts::FRAC_1_SQRT_2;
    assert!((s_tiny[0] - want_s0).abs() / want_s0 < 1e-14, "{s_tiny:?}");
    assert!((s_tiny[1] - want_s1).abs() / want_s1 < 1e-12, "{s_tiny:?}");

    // 4. SVD active-block scaling on diag(1, [[1e-200, 1e-200], [0, 1e-200]]) (no shift underflow).
    let d200 = 1e-200_f64;
    let a_200 = Owned::f64(&[3, 3], &[1.0, 0.0, 0.0, 0.0, d200, d200, 0.0, 0.0, d200]);
    let mut svd_200_outs = [
        poisoned_output(DataType::Float64, &[3, 3]),
        poisoned_output(DataType::Float64, &[3]),
        poisoned_output(DataType::Float64, &[3, 3]),
    ];
    run_op(&ep, &svd_thin, &[&a_200], &mut svd_200_outs).unwrap();
    let s_200 = svd_200_outs[1].to_f64();
    let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
    assert!((s_200[0] - 1.0).abs() < 1e-14, "{s_200:?}");
    assert!(
        (s_200[1] - phi * d200).abs() / (phi * d200) < 1e-12,
        "{s_200:?}"
    );
    assert!(
        (s_200[2] - (phi - 1.0) * d200).abs() / ((phi - 1.0) * d200) < 1e-12,
        "{s_200:?}"
    );

    // 5. SVD rejects NaN inputs rather than taking the zero-matrix shortcut.
    let a_nan = Owned::f64(&[2, 2], &[f64::NAN, 0.0, 0.0, 0.0]);
    let mut svd_nan_outs = [
        poisoned_output(DataType::Float64, &[2, 2]),
        poisoned_output(DataType::Float64, &[2]),
        poisoned_output(DataType::Float64, &[2, 2]),
    ];
    let err = run_op(&ep, &svd_thin, &[&a_nan], &mut svd_nan_outs).unwrap_err();
    assert!(err.to_string().contains("non-finite"), "{err}");

    // 6. Eigh independent block scaling/deflation: diag(1, [[0, 1e-40], [1e-40, 0]]).
    let d40 = 1e-40_f64;
    let a_eigh_blk = Owned::f64(&[3, 3], &[1.0, 0.0, 0.0, 0.0, 0.0, d40, 0.0, d40, 0.0]);
    let eigh_node = make_node("linalg_eigh", 1, out_slots(2), vec![]);
    let mut eigh_blk_outs = [
        poisoned_output(DataType::Float64, &[3]),
        poisoned_output(DataType::Float64, &[3, 3]),
    ];
    run_op(&ep, &eigh_node, &[&a_eigh_blk], &mut eigh_blk_outs).unwrap();
    let w_blk = eigh_blk_outs[0].to_f64();
    assert!((w_blk[0] + d40).abs() / d40 < 1e-12, "{w_blk:?}");
    assert!((w_blk[1] - d40).abs() / d40 < 1e-12, "{w_blk:?}");
    assert!((w_blk[2] - 1.0).abs() < 1e-14, "{w_blk:?}");

    // 7. Empty values-only SVD on [2, 4_294_967_296, 0] must not overflow m * m.
    let svd_vals = make_node(
        "linalg_svd",
        1,
        out_slots(1),
        vec![("compute_uv", Attribute::Int(0))],
    );
    let huge_empty = Owned::f32(&[2, 4_294_967_296, 0], &[]);
    let mut s_empty = Owned::zeros(DataType::Float32, &[2, 0]);
    run_op(
        &ep,
        &svd_vals,
        &[&huge_empty],
        std::slice::from_mut(&mut s_empty),
    )
    .unwrap();
    assert!(s_empty.bytes.is_empty());

    // 8. Empty Qr mode="r" on [2, 4_294_967_296, 0] must not overflow m * m.
    let qr_r = make_node(
        "linalg_qr",
        1,
        out_slots(2),
        vec![("mode", Attribute::String("r".into()))],
    );
    let mut qr_empty_outs = [
        Owned::zeros(DataType::Float32, &[2, 0, 0]),
        Owned::zeros(DataType::Float32, &[2, 0, 0]),
    ];
    run_op(&ep, &qr_r, &[&huge_empty], &mut qr_empty_outs).unwrap();
    assert!(qr_empty_outs[0].bytes.is_empty() && qr_empty_outs[1].bytes.is_empty());

    // 9. f32 SVD wide dynamic range [[1e20, 1e20], [0, 1e-20]]: must NOT zero the
    //    scaled diagonal and must return smallest singular value ~7.071e-21.
    let a_f32_wide = Owned::f32(&[2, 2], &[1e20, 1e20, 0.0, 1e-20]);
    let mut svd_f32_outs = [
        poisoned_output(DataType::Float32, &[2, 2]),
        poisoned_output(DataType::Float32, &[2]),
        poisoned_output(DataType::Float32, &[2, 2]),
    ];
    run_op(&ep, &svd_thin, &[&a_f32_wide], &mut svd_f32_outs).unwrap();
    let s_f32 = svd_f32_outs[1].to_f32();
    let want_f32_s0 = std::f32::consts::SQRT_2 * 1e20;
    let want_f32_s1 = std::f32::consts::FRAC_1_SQRT_2 * 1e-20;
    assert!(
        (s_f32[0] - want_f32_s0).abs() / want_f32_s0 < 1e-5,
        "got {s_f32:?}, want s0={want_f32_s0}"
    );
    assert!(
        (s_f32[1] - want_f32_s1).abs() / want_f32_s1 < 1e-5,
        "got {s_f32:?}, want s1={want_f32_s1}"
    );

    // 10. f32 Eigh independent block splitting BEFORE scaling:
    //     diag(1e30, [[0, 1e-20], [1e-20, 0]]) must return [-1e-20, 1e-20, 1e30].
    let a_eigh_f32 = Owned::f32(&[3, 3], &[1e30, 0.0, 0.0, 0.0, 0.0, 1e-20, 0.0, 1e-20, 0.0]);
    let mut eigh_f32_outs = [
        poisoned_output(DataType::Float32, &[3]),
        poisoned_output(DataType::Float32, &[3, 3]),
    ];
    run_op(&ep, &eigh_node, &[&a_eigh_f32], &mut eigh_f32_outs).unwrap();
    let w_f32 = eigh_f32_outs[0].to_f32();
    assert!((w_f32[0] + 1e-20).abs() / 1e-20 < 1e-5, "{w_f32:?}");
    assert!((w_f32[1] - 1e-20).abs() / 1e-20 < 1e-5, "{w_f32:?}");
    assert!((w_f32[2] - 1e30).abs() / 1e30 < 1e-5, "{w_f32:?}");

    // 11. QR overflow-safe scaling: f64 [[8e307, 8e307], [8e307, 7e307]] must not overflow tau*dot.
    let qr_node = make_node("linalg_qr", 1, out_slots(2), vec![]);
    let a_qr_huge = Owned::f64(&[2, 2], &[8e307, 8e307, 8e307, 7e307]);
    let mut qr_huge_outs = [
        poisoned_output(DataType::Float64, &[2, 2]),
        poisoned_output(DataType::Float64, &[2, 2]),
    ];
    run_op(&ep, &qr_node, &[&a_qr_huge], &mut qr_huge_outs).unwrap();
    let q_h = qr_huge_outs[0].to_f64();
    let r_h = qr_huge_outs[1].to_f64();
    assert!(q_h.iter().all(|v| v.is_finite()), "Q overflowed: {q_h:?}");
    assert!(r_h.iter().all(|v| v.is_finite()), "R overflowed: {r_h:?}");
    let qtq = matmul_f64(&transpose_f64(&q_h, 2, 2), &q_h, 2, 2, 2);
    assert!(max_eye_err(&qtq, 2) < 1e-12);
    // Check Q @ (R / 1e307) == A / 1e307 without overflowing the reconstruction matmul.
    let r_s: Vec<f64> = r_h.iter().map(|&v| v / 1e307).collect();
    let a_s: Vec<f64> = [8.0, 8.0, 8.0, 7.0].to_vec();
    assert!(max_abs_diff(&matmul_f64(&q_h, &r_s, 2, 2, 2), &a_s) < 1e-12);

    // 12. Zero-aware batch product: [4294967296, 4294967296, 0, 1, 1] must not overflow
    //     when executed with dynamic-shape runtime views.
    let zero_batch_shape = [4_294_967_296usize, 4_294_967_296, 0, 1, 1];
    let zb_in = Owned::f32(&zero_batch_shape, &[]);
    let mut zb_out = Owned::f32(&zero_batch_shape, &[]);
    let inv_kernel = ep
        .get_kernel(&inv_node, &[zero_batch_shape.to_vec()], 1)
        .unwrap();
    inv_kernel
        .execute(&[zb_in.view()], &mut [zb_out.view_mut()])
        .unwrap();
    assert!(zb_out.bytes.is_empty());

    let chol_node = make_node("linalg_cholesky_ex", 1, out_slots(1), vec![]);
    let mut zb_chol = Owned::f32(&zero_batch_shape, &[]);
    let chol_kernel = ep
        .get_kernel(&chol_node, &[zero_batch_shape.to_vec()], 1)
        .unwrap();
    chol_kernel
        .execute(&[zb_in.view()], &mut [zb_chol.view_mut()])
        .unwrap();
    assert!(zb_chol.bytes.is_empty());

    // 13. Direct identity write for empty complete QR ([2, 3, 0] -> Q[2, 3, 3] = I, R[2, 3, 0]).
    let qr_comp = make_node(
        "linalg_qr",
        1,
        out_slots(2),
        vec![("mode", Attribute::String("complete".into()))],
    );
    let empty_3x0 = Owned::f16(&[2, 3, 0], &[]);
    let mut qr_comp_outs = [
        poisoned_output(DataType::Float16, &[2, 3, 3]),
        Owned::zeros(DataType::Float16, &[2, 3, 0]),
    ];
    run_op(&ep, &qr_comp, &[&empty_3x0], &mut qr_comp_outs).unwrap();
    let q_id = to_f64_vec(&qr_comp_outs[0]);
    assert!(max_eye_err(&q_id[..9], 3) < 1e-6);
    assert!(max_eye_err(&q_id[9..], 3) < 1e-6);

    // 14. Exact opset-1 bound in CPU EP: pkg.torch.aten::linalg_inv@2 is rejected.
    let claim_v2 = ep.supports_op(
        &inv_node,
        2,
        &[static_shape([2, 2])],
        &[DataType::Float32],
        &[],
    );
    assert!(
        !claim_v2.is_supported(),
        "pkg.torch.aten::linalg_inv@2 must be rejected by CPU EP"
    );
}
