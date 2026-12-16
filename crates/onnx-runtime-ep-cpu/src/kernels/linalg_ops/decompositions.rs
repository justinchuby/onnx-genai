//! Blocked BLAS-3 LAPACK-style linear-algebra decompositions and solves:
//! - Blocked right-looking LU (`GETRF`), LU solve (`GETRS`), and Matrix Inverse
//! - Blocked right-looking Cholesky (`POTRF`)
//! - Blocked Householder QR with compact WY representation (`GEQRF` + `ORGQR`)
//! - Blocked Householder tridiagonalization + implicit QL (`SYTRD` + `TQL2`) for `Eigh`
//! - Blocked Householder bidiagonalization + Golub-Kahan implicit QR (`GEBRD` + `BDSQR`) for `Svd`

use super::blas::{GemmScratch, LinalgFloat, gemm_strided, syrk_sub_tri, trsm_blocked};

/// Failure modes for iterative / numeric decompositions (`Eigh`, `Svd`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum DecompError {
    NonFinite {
        row: usize,
        col: usize,
    },
    DidNotConverge {
        block_start: usize,
        block_end: usize,
        max_iters: usize,
    },
}

/// Blocked right-looking LU factorization with optional partial pivoting (`GETRF`).
///
/// Overwrites `a` (`m × n`, row-major) in place with `L` (unit lower trapezoidal)
/// and `U` (upper trapezoidal) such that `P @ A = L @ U`.
/// Writes 1-based LAPACK pivot indices (`1..=m`) into `pivots[..m.min(n)]`.
///
/// Returns `info`: `0` when all pivots are non-zero, or the 1-based index of the
/// first zero diagonal `U[k-1, k-1] == 0`. When `fail_on_zero` is `true`, returns
/// immediately upon hitting the first zero pivot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lu_factor_blocked<T: LinalgFloat>(
    a: &mut [T],
    pivots: &mut [i32],
    m: usize,
    n: usize,
    do_pivot: bool,
    fail_on_zero: bool,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) -> i32 {
    let k_min = m.min(n);
    if k_min == 0 {
        return 0;
    }
    let nb = T::BLOCK_SIZE;
    let mut info: i32 = 0;
    let mut l11_buf: Vec<T> = Vec::new();
    let mut l21_buf: Vec<T> = Vec::new();

    let mut j = 0;
    while j < k_min {
        let jb = nb.min(k_min - j);

        // 1. Unblocked panel LU on A[j..m, j..j+jb].
        for p in 0..jb {
            let col = j + p;
            let mut piv = col;
            if do_pivot {
                let mut best = a[col * n + col].abs();
                for r in col + 1..m {
                    let cand = a[r * n + col].abs();
                    if cand > best {
                        best = cand;
                        piv = r;
                    }
                }
            }
            pivots[col] = (piv + 1) as i32;
            if piv != col {
                // Swap only within the panel columns [j..j+jb]; swaps on [0..j]
                // and [j+jb..n] are applied as a cache-friendly batch below.
                let (top, bot) = a.split_at_mut(piv * n);
                top[col * n + j..col * n + j + jb].swap_with_slice(&mut bot[j..j + jb]);
            }

            let diag = a[col * n + col];
            if diag == T::ZERO {
                if info == 0 {
                    info = (col + 1) as i32;
                }
                if fail_on_zero {
                    return info;
                }
                continue;
            }

            for r in col + 1..m {
                a[r * n + col] /= diag;
            }

            // Trailing update inside the panel: A[col+1..m, col+1..j+jb].
            let rem_panel = j + jb - (col + 1);
            if rem_panel > 0 {
                let (top, bot) = a.split_at_mut((col + 1) * n);
                let piv_row = &top[col * n + col + 1..col * n + j + jb];
                for r_off in 0..(m - col - 1) {
                    let row_slice = &mut bot[r_off * n..(r_off + 1) * n];
                    let factor = row_slice[col];
                    if factor != T::ZERO {
                        let dst = &mut row_slice[col + 1..j + jb];
                        for (d, &u) in dst.iter_mut().zip(piv_row) {
                            *d -= factor * u;
                        }
                    }
                }
            }
        }

        // 2. Apply panel row swaps to left columns [0..j] and right columns [j+jb..n].
        if do_pivot {
            let right_start = j + jb;
            for col in j..j + jb {
                let piv = (pivots[col] - 1) as usize;
                if piv != col {
                    let (top, bot) = a.split_at_mut(piv * n);
                    if j > 0 {
                        top[col * n..col * n + j].swap_with_slice(&mut bot[..j]);
                    }
                    if right_start < n {
                        top[col * n + right_start..(col + 1) * n]
                            .swap_with_slice(&mut bot[right_start..n]);
                    }
                }
            }
        }

        // 3. Solve upper panel U12: L11 @ U12 = A12, then update A22 -= L21 @ U12.
        let right_cols = n - (j + jb);
        if right_cols > 0 {
            l11_buf.resize(jb * jb, T::ZERO);
            for r in 0..jb {
                l11_buf[r * jb..(r + 1) * jb]
                    .copy_from_slice(&a[(j + r) * n + j..(j + r) * n + j + jb]);
            }
            trsm_blocked(
                true,
                false,
                false,
                true,
                jb,
                right_cols,
                &l11_buf,
                jb,
                &mut a[j * n + j + jb..],
                n,
                allow_parallel,
                scratch,
            );

            let bot_rows = m - (j + jb);
            if bot_rows > 0 {
                l21_buf.resize(bot_rows * jb, T::ZERO);
                for r in 0..bot_rows {
                    let src_row = (j + jb + r) * n + j;
                    l21_buf[r * jb..(r + 1) * jb].copy_from_slice(&a[src_row..src_row + jb]);
                }
                let (top, bot) = a.split_at_mut((j + jb) * n);
                gemm_strided(
                    false,
                    false,
                    bot_rows,
                    right_cols,
                    jb,
                    T::NEG_ONE,
                    &l21_buf,
                    jb,
                    &top[j * n + j + jb..],
                    n,
                    T::ONE,
                    &mut bot[j + jb..],
                    n,
                    allow_parallel,
                    scratch,
                );
            }
        }

        j += jb;
    }

    info
}

/// Invert an `n × n` matrix via blocked right-looking LU + blocked BLAS-3 TRSM.
///
/// On singular input, returns `Err(pivot_index)` with the 0-based pivot index.
pub(crate) fn invert_matrix_blocked<T: LinalgFloat>(
    lu: &mut [T],
    result: &mut [T],
    n: usize,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) -> Result<(), usize> {
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        if lu[0] == T::ZERO {
            return Err(0);
        }
        result[0] = T::ONE / lu[0];
        return Ok(());
    }

    let mut pivots = vec![0i32; n];
    let info = lu_factor_blocked(lu, &mut pivots, n, n, true, true, allow_parallel, scratch);
    if info != 0 {
        return Err((info - 1) as usize);
    }

    // Build permuted identity P @ I in O(n^2) time.
    result.fill(T::ZERO);
    let mut perm: Vec<usize> = (0..n).collect();
    for (k, &p) in pivots.iter().enumerate() {
        perm.swap(k, (p - 1) as usize);
    }
    for (row, &col) in perm.iter().enumerate() {
        result[row * n + col] = T::ONE;
    }

    // Solve L @ Y = P @ I, then U @ X = Y using blocked BLAS-3 TRSM.
    trsm_blocked(
        true,
        false,
        false,
        true,
        n,
        n,
        lu,
        n,
        result,
        n,
        allow_parallel,
        scratch,
    );
    trsm_blocked(
        true,
        true,
        false,
        false,
        n,
        n,
        lu,
        n,
        result,
        n,
        allow_parallel,
        scratch,
    );
    Ok(())
}

/// Solve an LU-factored system in place on `x` (`GETRS`).
///
/// Validates 1-based pivot indices in `1..=n`; returns `Err((idx, bad_val))` on
/// an out-of-range pivot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lu_solve_single<T: LinalgFloat>(
    lu: &[T],
    pivots: &[i32],
    x: &mut [T],
    n: usize,
    rhs: usize,
    left: bool,
    adjoint: bool,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) -> Result<(), (usize, i32)> {
    for (idx, &p) in pivots.iter().enumerate() {
        if p < 1 || (p as usize) > n {
            return Err((idx, p));
        }
    }
    if n == 0 || rhs == 0 {
        return Ok(());
    }

    if left {
        if !adjoint {
            // A X = B  =>  L U X = P B
            for (k, &p) in pivots.iter().enumerate() {
                let piv = (p - 1) as usize;
                if piv != k {
                    let (a_idx, b_idx) = if k < piv { (k, piv) } else { (piv, k) };
                    let (top, bot) = x.split_at_mut(b_idx * rhs);
                    top[a_idx * rhs..(a_idx + 1) * rhs].swap_with_slice(&mut bot[..rhs]);
                }
            }
            trsm_blocked(
                true,
                false,
                false,
                true,
                n,
                rhs,
                lu,
                n,
                x,
                rhs,
                allow_parallel,
                scratch,
            );
            trsm_blocked(
                true,
                true,
                false,
                false,
                n,
                rhs,
                lu,
                n,
                x,
                rhs,
                allow_parallel,
                scratch,
            );
        } else {
            // A^T X = B  =>  U^T L^T P X = B
            trsm_blocked(
                true,
                true,
                true,
                false,
                n,
                rhs,
                lu,
                n,
                x,
                rhs,
                allow_parallel,
                scratch,
            );
            trsm_blocked(
                true,
                false,
                true,
                true,
                n,
                rhs,
                lu,
                n,
                x,
                rhs,
                allow_parallel,
                scratch,
            );
            for (k, &p) in pivots.iter().enumerate().rev() {
                let piv = (p - 1) as usize;
                if piv != k {
                    let (a_idx, b_idx) = if k < piv { (k, piv) } else { (piv, k) };
                    let (top, bot) = x.split_at_mut(b_idx * rhs);
                    top[a_idx * rhs..(a_idx + 1) * rhs].swap_with_slice(&mut bot[..rhs]);
                }
            }
        }
    } else if !adjoint {
        // X A = B  =>  X P^T L U = B
        trsm_blocked(
            false,
            true,
            false,
            false,
            n,
            rhs,
            lu,
            n,
            x,
            n,
            allow_parallel,
            scratch,
        );
        trsm_blocked(
            false,
            false,
            false,
            true,
            n,
            rhs,
            lu,
            n,
            x,
            n,
            allow_parallel,
            scratch,
        );
        for row in x.chunks_exact_mut(n) {
            for (k, &p) in pivots.iter().enumerate().rev() {
                let piv = (p - 1) as usize;
                if piv != k {
                    row.swap(k, piv);
                }
            }
        }
    } else {
        // X A^T = B  =>  X U^T L^T P = B
        for row in x.chunks_exact_mut(n) {
            for (k, &p) in pivots.iter().enumerate() {
                let piv = (p - 1) as usize;
                if piv != k {
                    row.swap(k, piv);
                }
            }
        }
        trsm_blocked(
            false,
            false,
            true,
            true,
            n,
            rhs,
            lu,
            n,
            x,
            n,
            allow_parallel,
            scratch,
        );
        trsm_blocked(
            false,
            true,
            true,
            false,
            n,
            rhs,
            lu,
            n,
            x,
            n,
            allow_parallel,
            scratch,
        );
    }
    Ok(())
}

/// Blocked right-looking Cholesky factorization (`POTRF`).
///
/// Overwrites `a` (`n × n`) with `L` (`upper == false`, `L L^T = A`) or `U`
/// (`upper == true`, `U^T U = A`), zeroing the unused triangle.
/// Returns `0` on success or the 1-based failing leading minor index `1..=n`.
pub(crate) fn cholesky_blocked<T: LinalgFloat>(
    a: &mut [T],
    n: usize,
    upper: bool,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) -> i32 {
    if n == 0 {
        return 0;
    }
    let nb = T::BLOCK_SIZE;
    let mut diag_buf: Vec<T> = Vec::new();
    let mut panel_buf: Vec<T> = Vec::new();

    if !upper {
        let mut j = 0;
        while j < n {
            let jb = nb.min(n - j);

            // 1. Unblocked lower Cholesky on A[j..j+jb, j..j+jb].
            for p in 0..jb {
                let row = j + p;
                let mut sum = a[row * n + row];
                for c in 0..p {
                    let v = a[row * n + j + c];
                    sum -= v * v;
                }
                if !(sum > T::ZERO && sum.is_finite()) {
                    return (row + 1) as i32;
                }
                let diag = sum.sqrt();
                a[row * n + row] = diag;

                for i in p + 1..jb {
                    let ri = j + i;
                    let mut dot = a[ri * n + row];
                    for c in 0..p {
                        dot -= a[ri * n + j + c] * a[row * n + j + c];
                    }
                    a[ri * n + row] = dot / diag;
                }
            }

            let rem = n - (j + jb);
            if rem > 0 {
                // 2. Solve L21 @ L11^T = A21.
                diag_buf.resize(jb * jb, T::ZERO);
                for r in 0..jb {
                    diag_buf[r * jb..(r + 1) * jb]
                        .copy_from_slice(&a[(j + r) * n + j..(j + r) * n + j + jb]);
                }
                let (_, bot) = a.split_at_mut((j + jb) * n);
                trsm_blocked(
                    false,
                    false,
                    true,
                    false,
                    jb,
                    rem,
                    &diag_buf,
                    jb,
                    &mut bot[j..],
                    n,
                    allow_parallel,
                    scratch,
                );

                // 3. Trailing symmetric rank-k update: A22_lower -= L21 @ L21^T.
                panel_buf.resize(rem * jb, T::ZERO);
                for r in 0..rem {
                    panel_buf[r * jb..(r + 1) * jb]
                        .copy_from_slice(&bot[r * n + j..r * n + j + jb]);
                }
                syrk_sub_tri(
                    true,
                    rem,
                    jb,
                    &panel_buf,
                    jb,
                    &mut bot[j + jb..],
                    n,
                    allow_parallel,
                    scratch,
                );
            }

            j += jb;
        }

        // Zero strict upper triangle.
        for r in 0..n {
            a[r * n + r + 1..(r + 1) * n].fill(T::ZERO);
        }
    } else {
        let mut j = 0;
        while j < n {
            let jb = nb.min(n - j);

            // 1. Unblocked upper Cholesky on A[j..j+jb, j..j+jb].
            for p in 0..jb {
                let col = j + p;
                let mut sum = a[col * n + col];
                for r in 0..p {
                    let v = a[(j + r) * n + col];
                    sum -= v * v;
                }
                if !(sum > T::ZERO && sum.is_finite()) {
                    return (col + 1) as i32;
                }
                let diag = sum.sqrt();
                a[col * n + col] = diag;

                for c in p + 1..jb {
                    let ci = j + c;
                    let mut dot = a[col * n + ci];
                    for r in 0..p {
                        dot -= a[(j + r) * n + col] * a[(j + r) * n + ci];
                    }
                    a[col * n + ci] = dot / diag;
                }
            }

            let rem = n - (j + jb);
            if rem > 0 {
                // 2. Solve U11^T @ U12 = A12.
                diag_buf.resize(jb * jb, T::ZERO);
                for r in 0..jb {
                    diag_buf[r * jb..(r + 1) * jb]
                        .copy_from_slice(&a[(j + r) * n + j..(j + r) * n + j + jb]);
                }
                let (top, bot) = a.split_at_mut((j + jb) * n);
                trsm_blocked(
                    true,
                    true,
                    true,
                    false,
                    jb,
                    rem,
                    &diag_buf,
                    jb,
                    &mut top[j * n + j + jb..],
                    n,
                    allow_parallel,
                    scratch,
                );

                // 3. Trailing symmetric rank-k update: A22_upper -= U12^T @ U12.
                panel_buf.resize(jb * rem, T::ZERO);
                for r in 0..jb {
                    panel_buf[r * rem..(r + 1) * rem]
                        .copy_from_slice(&top[(j + r) * n + j + jb..(j + r) * n + n]);
                }
                syrk_sub_tri(
                    false,
                    rem,
                    jb,
                    &panel_buf,
                    rem,
                    &mut bot[j + jb..],
                    n,
                    allow_parallel,
                    scratch,
                );
            }

            j += jb;
        }

        // Zero strict lower triangle.
        for r in 1..n {
            a[r * n..r * n + r].fill(T::ZERO);
        }
    }

    0
}

#[inline]
fn div_by_scale<T: LinalgFloat>(vals: &mut [T], scale: T) {
    let inv = T::ONE / scale;
    if inv.is_finite() {
        for v in vals.iter_mut() {
            *v *= inv;
        }
    } else {
        for v in vals.iter_mut() {
            *v /= scale;
        }
    }
}

/// Compute an overflow/underflow-safe Householder reflector `(beta, tau)` for
/// vector `[x0; tail]`, overwriting `tail` in place with `v[1..]` (with `v[0] = 1`).
fn householder_vec<T: LinalgFloat>(x0: T, tail: &mut [T]) -> (T, T) {
    if tail.is_empty() {
        return (x0, T::ZERO);
    }
    let mut scale = x0.abs();
    for &v in tail.iter() {
        let av = v.abs();
        if av > scale {
            scale = av;
        }
    }
    if scale == T::ZERO {
        return (T::ZERO, T::ZERO);
    }
    let inv_scale = T::ONE / scale;
    let inv_ok = inv_scale.is_finite();
    let mut sigma = T::ZERO;
    for &v in tail.iter() {
        let sv = if inv_ok { v * inv_scale } else { v / scale };
        sigma += sv * sv;
    }
    if sigma == T::ZERO {
        return (x0, T::ZERO);
    }
    // Compute tau and the normalized reflector tail in scaled O(1) units so
    // `beta - x0` and `x0 - beta` cannot overflow near floating-point MAX or
    // underflow on subnormals; rescale only the returned `beta`.
    let x0_s = if inv_ok { x0 * inv_scale } else { x0 / scale };
    let norm_s = x0_s.hypot(sigma.sqrt());
    let beta_s = -norm_s.copysign(x0_s);
    let tau = (beta_s - x0_s) / beta_s;
    let inv_v0_s = T::ONE / (x0_s - beta_s);
    if inv_ok {
        let factor = inv_scale * inv_v0_s;
        if factor.is_finite() {
            for v in tail.iter_mut() {
                *v *= factor;
            }
        } else {
            for v in tail.iter_mut() {
                *v = (*v * inv_scale) * inv_v0_s;
            }
        }
    } else {
        for v in tail.iter_mut() {
            *v = (*v / scale) * inv_v0_s;
        }
    }
    (beta_s * scale, tau)
}

/// Build the `jb × jb` upper-triangular compact WY factor `T` for panel
/// Householder vectors stored column-wise in `v` (`rows × jb`, unit lower trapezoidal)
/// with scalars `taus[..jb]`: `H_0 H_1 ... H_{jb-1} = I - V T V^T`.
fn build_wy_t<T: LinalgFloat>(v: &[T], rows: usize, jb: usize, taus: &[T], t_mat: &mut [T]) {
    t_mat[..jb * jb].fill(T::ZERO);
    let mut z = vec![T::ZERO; jb];
    for p in 0..jb {
        let tau = taus[p];
        if tau == T::ZERO {
            continue;
        }
        // z[0..p] = -tau * V[p..rows, 0..p]^T @ V[p..rows, p].
        for c in 0..p {
            let mut dot = v[p * jb + c]; // V[p, p] == 1.0
            for r in p + 1..rows {
                dot = v[r * jb + c].mul_add(v[r * jb + p], dot);
            }
            z[c] = -tau * dot;
        }
        // T[0..p, p] = T[0..p, 0..p] @ z[0..p] (upper triangular).
        for r in 0..p {
            let mut sum = T::ZERO;
            for c in r..p {
                sum = t_mat[r * jb + c].mul_add(z[c], sum);
            }
            t_mat[r * jb + p] = sum;
        }
        t_mat[p * jb + p] = tau;
    }
}

/// Apply compact WY block reflector from the left to `c` (`rows × cols`, stride `ldc`):
/// - `transpose_t == false`: `C <- (I - V T V^T) C`
/// - `transpose_t == true`:  `C <- (I - V T^T V^T) C`
#[allow(clippy::too_many_arguments)]
fn apply_wy_left<T: LinalgFloat>(
    v: &[T],
    t_mat: &[T],
    rows: usize,
    jb: usize,
    cols: usize,
    transpose_t: bool,
    c: &mut [T],
    ldc: usize,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
    w1: &mut Vec<T>,
    w2: &mut Vec<T>,
) {
    if rows == 0 || cols == 0 || jb == 0 {
        return;
    }
    w1.resize(jb * cols, T::ZERO);
    w2.resize(jb * cols, T::ZERO);
    // W1 = V^T @ C  (jb × cols)
    gemm_strided(
        true,
        false,
        jb,
        cols,
        rows,
        T::ONE,
        v,
        jb,
        c,
        ldc,
        T::ZERO,
        w1,
        cols,
        allow_parallel,
        scratch,
    );
    // W2 = op(T) @ W1  (jb × cols)
    gemm_strided(
        transpose_t,
        false,
        jb,
        cols,
        jb,
        T::ONE,
        t_mat,
        jb,
        w1,
        cols,
        T::ZERO,
        w2,
        cols,
        allow_parallel,
        scratch,
    );
    // C -= V @ W2  (rows × cols)
    gemm_strided(
        false,
        false,
        rows,
        cols,
        jb,
        T::NEG_ONE,
        v,
        jb,
        w2,
        cols,
        T::ONE,
        c,
        ldc,
        allow_parallel,
        scratch,
    );
}

/// Blocked Householder QR (`GEQRF` + `ORGQR`) using compact WY BLAS-3 updates.
///
/// - `a` is `m × n` (overwritten in place with `R` and Householder vectors).
/// - If `r_out` is `Some`, writes `r_rows × n` upper-trapezoidal `R`.
/// - If `q_out` is `Some` and `q_cols > 0`, writes `m × q_cols` orthonormal `Q`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qr_blocked<T: LinalgFloat>(
    a: &mut [T],
    q_out: Option<&mut [T]>,
    r_out: Option<&mut [T]>,
    m: usize,
    n: usize,
    q_cols: usize,
    r_rows: usize,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) {
    let k = m.min(n);
    let nb = T::BLOCK_SIZE.min(48);

    // Scale extreme-magnitude inputs (near MAX or subnormal) to O(1) before
    // Householder updates so `tau * dot` and WY GEMM intermediates cannot
    // overflow or underflow; rescale only R afterward (`Q` is scale-invariant).
    let mut max_abs = T::ZERO;
    for &v in a.iter() {
        if v.is_finite() {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
    }
    let qr_scale =
        if max_abs > T::ZERO && (max_abs > T::SAFE_SCALE_MAX || max_abs < T::SAFE_SCALE_MIN) {
            div_by_scale(a, max_abs);
            max_abs
        } else {
            T::ONE
        };

    let mut taus = vec![T::ZERO; k];
    let mut col_tail = vec![T::ZERO; m];
    let mut v_buf = Vec::new();
    let mut t_buf = Vec::new();
    let mut w1 = Vec::new();
    let mut w2 = Vec::new();

    // 1. Blocked Householder QR factorization (GEQRF).
    let mut j = 0;
    while j < k {
        let jb = nb.min(k - j);
        let panel_rows = m - j;

        // Unblocked panel QR on A[j..m, j..j+jb].
        for p in 0..jb {
            let col = j + p;
            let tail_len = m - col - 1;
            let x0 = a[col * n + col];
            for r in 0..tail_len {
                col_tail[r] = a[(col + 1 + r) * n + col];
            }
            let (beta, tau) = householder_vec(x0, &mut col_tail[..tail_len]);
            a[col * n + col] = beta;
            taus[col] = tau;
            for r in 0..tail_len {
                a[(col + 1 + r) * n + col] = col_tail[r];
            }

            if tau != T::ZERO {
                // Apply H_col to remaining panel columns [col+1..j+jb].
                for c in col + 1..j + jb {
                    let mut dot = a[col * n + c];
                    for r in 0..tail_len {
                        dot = col_tail[r].mul_add(a[(col + 1 + r) * n + c], dot);
                    }
                    let w = tau * dot;
                    a[col * n + c] -= w;
                    for r in 0..tail_len {
                        a[(col + 1 + r) * n + c] -= w * col_tail[r];
                    }
                }
            }
        }

        // Update trailing columns A[j..m, j+jb..n] with Q_panel^T = I - V T^T V^T.
        let rem_cols = n - (j + jb);
        if rem_cols > 0 {
            v_buf.resize(panel_rows * jb, T::ZERO);
            v_buf.fill(T::ZERO);
            for p in 0..jb {
                v_buf[p * jb + p] = T::ONE;
                for r in p + 1..panel_rows {
                    v_buf[r * jb + p] = a[(j + r) * n + (j + p)];
                }
            }
            t_buf.resize(jb * jb, T::ZERO);
            build_wy_t(&v_buf, panel_rows, jb, &taus[j..j + jb], &mut t_buf);
            apply_wy_left(
                &v_buf,
                &t_buf,
                panel_rows,
                jb,
                rem_cols,
                true,
                &mut a[j * n + j + jb..],
                n,
                allow_parallel,
                scratch,
                &mut w1,
                &mut w2,
            );
        }

        j += jb;
    }

    // 2. Extract R (`r_rows × n`) and undo any outer scaling.
    if let Some(r_out) = r_out {
        r_out.fill(T::ZERO);
        for r in 0..r_rows.min(m) {
            let start = r.min(n);
            if qr_scale == T::ONE {
                r_out[r * n + start..r * n + n].copy_from_slice(&a[r * n + start..r * n + n]);
            } else {
                for c in start..n {
                    r_out[r * n + c] = a[r * n + c] * qr_scale;
                }
            }
        }
    }

    // 3. Accumulate Q (`m × q_cols`) in reverse block order (ORGQR).
    if let Some(q_out) = q_out {
        if q_cols == 0 || m == 0 {
            return;
        }
        q_out.fill(T::ZERO);
        for i in 0..m.min(q_cols) {
            q_out[i * q_cols + i] = T::ONE;
        }
        if k == 0 {
            return;
        }
        let num_blocks = k.div_ceil(nb);
        for blk in (0..num_blocks).rev() {
            let j = blk * nb;
            let jb = nb.min(k - j);
            let panel_rows = m - j;
            let active_cols = q_cols.saturating_sub(j);
            if active_cols == 0 {
                continue;
            }
            v_buf.resize(panel_rows * jb, T::ZERO);
            v_buf.fill(T::ZERO);
            for p in 0..jb {
                v_buf[p * jb + p] = T::ONE;
                for r in p + 1..panel_rows {
                    v_buf[r * jb + p] = a[(j + r) * n + (j + p)];
                }
            }
            t_buf.resize(jb * jb, T::ZERO);
            build_wy_t(&v_buf, panel_rows, jb, &taus[j..j + jb], &mut t_buf);
            apply_wy_left(
                &v_buf,
                &t_buf,
                panel_rows,
                jb,
                active_cols,
                false,
                &mut q_out[j * q_cols + j..],
                q_cols,
                allow_parallel,
                scratch,
                &mut w1,
                &mut w2,
            );
        }
    }
}

/// Apply Givens rotation to two contiguous rows `(r0, r1)` of a row-major matrix
/// with row width `width`:
/// - `row[r0]' = c * row[r0] + s * row[r1]`
/// - `row[r1]' = -s * row[r0] + c * row[r1]`
#[inline]
fn apply_givens_rows<T: LinalgFloat>(
    mat: &mut [T],
    width: usize,
    r0: usize,
    r1: usize,
    c: T,
    s: T,
) {
    debug_assert_ne!(r0, r1);
    let (lo, hi, c_eff, s_eff) = if r0 < r1 {
        (r0, r1, c, s)
    } else {
        (r1, r0, c, -s)
    };
    let (top, bot) = mat.split_at_mut(hi * width);
    let row_lo = &mut top[lo * width..(lo + 1) * width];
    let row_hi = &mut bot[..width];
    for (x, y) in row_lo.iter_mut().zip(row_hi.iter_mut()) {
        let vx = *x;
        let vy = *y;
        *x = c_eff.mul_add(vx, s_eff * vy);
        *y = (-s_eff).mul_add(vx, c_eff * vy);
    }
}

/// Compute stable Givens rotation `(c, s, r)` such that:
/// `c * f + s * g = r` and `-s * f + c * g = 0`.
#[inline]
fn givens<T: LinalgFloat>(f: T, g: T) -> (T, T, T) {
    if g == T::ZERO {
        (T::ONE, T::ZERO, f)
    } else if f == T::ZERO {
        (T::ZERO, T::ONE.copysign(g), g.abs())
    } else {
        let r = f.hypot(g);
        let r_signed = r.copysign(f);
        (f / r_signed, g / r_signed, r_signed)
    }
}

/// Symmetric eigenvalue decomposition (`Eigh`): `A = V diag(w) V^T`, eigenvalues
/// sorted ascending, orthonormal eigenvector columns.
///
/// Reads only the selected triangle (`upper == false` -> lower, `upper == true` -> upper).
pub(crate) fn eigh_single<T: LinalgFloat>(
    a: &[T],
    w_out: &mut [T],
    v_out: Option<&mut [T]>,
    n: usize,
    upper: bool,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) -> Result<(), DecompError> {
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        if !a[0].is_finite() {
            return Err(DecompError::NonFinite { row: 0, col: 0 });
        }
        w_out[0] = a[0];
        if let Some(v) = v_out {
            v[0] = T::ONE;
        }
        return Ok(());
    }

    // Symmetrize into a full working copy Z[n, n], rejecting non-finite entries.
    let mut z = vec![T::ZERO; n * n];
    if !upper {
        for i in 0..n {
            let diag = a[i * n + i];
            if !diag.is_finite() {
                return Err(DecompError::NonFinite { row: i, col: i });
            }
            z[i * n + i] = diag;
            for j in 0..i {
                let v = a[i * n + j];
                if !v.is_finite() {
                    return Err(DecompError::NonFinite { row: i, col: j });
                }
                z[i * n + j] = v;
                z[j * n + i] = v;
            }
        }
    } else {
        for i in 0..n {
            let diag = a[i * n + i];
            if !diag.is_finite() {
                return Err(DecompError::NonFinite { row: i, col: i });
            }
            z[i * n + i] = diag;
            for j in i + 1..n {
                let v = a[i * n + j];
                if !v.is_finite() {
                    return Err(DecompError::NonFinite { row: i, col: j });
                }
                z[i * n + j] = v;
                z[j * n + i] = v;
            }
        }
    }

    // Split exact independent blocks *before* scaling so a huge block (e.g. 1e30)
    // cannot underflow a small decoupled block (e.g. 1e-20) to zero during global
    // normalization.
    let mut visited = vec![false; n];
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut queue: Vec<usize> = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut comp = vec![start];
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let row = &z[u * n..(u + 1) * n];
            for (v, &val) in row.iter().enumerate() {
                if !visited[v] && v != u && val != T::ZERO {
                    visited[v] = true;
                    queue.push(v);
                    comp.push(v);
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }

    if components.len() == 1 {
        return eigh_connected(&mut z, w_out, v_out, n, allow_parallel, scratch);
    }

    // Multiple exact decoupled blocks: solve each independently with its own scale,
    // then sort the combined eigenpairs in ascending eigenvalue order.
    let mut all_w = vec![T::ZERO; n];
    let mut all_v_cols = v_out.as_ref().map(|_| vec![T::ZERO; n * n]);
    let mut col_cursor = 0usize;

    for comp in components {
        let mc = comp.len();
        if mc == 1 {
            let idx = comp[0];
            all_w[col_cursor] = z[idx * n + idx];
            if let Some(cols) = all_v_cols.as_deref_mut() {
                cols[col_cursor * n + idx] = T::ONE;
            }
            col_cursor += 1;
        } else {
            let mut sub = vec![T::ZERO; mc * mc];
            for (ri, &r_orig) in comp.iter().enumerate() {
                for (ci, &c_orig) in comp.iter().enumerate() {
                    sub[ri * mc + ci] = z[r_orig * n + c_orig];
                }
            }
            let mut sub_w = vec![T::ZERO; mc];
            let mut sub_v = v_out.as_ref().map(|_| vec![T::ZERO; mc * mc]);
            eigh_connected(
                &mut sub,
                &mut sub_w,
                sub_v.as_deref_mut(),
                mc,
                allow_parallel,
                scratch,
            )?;
            for k in 0..mc {
                all_w[col_cursor + k] = sub_w[k];
                if let (Some(cols), Some(sv)) = (all_v_cols.as_deref_mut(), sub_v.as_deref()) {
                    for (ri, &r_orig) in comp.iter().enumerate() {
                        cols[(col_cursor + k) * n + r_orig] = sv[ri * mc + k];
                    }
                }
            }
            col_cursor += mc;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_i, &b_i| all_w[a_i].total_cmp_val(&all_w[b_i]));
    for (out_idx, &src_idx) in order.iter().enumerate() {
        w_out[out_idx] = all_w[src_idx];
    }
    if let (Some(v_dst), Some(cols)) = (v_out, all_v_cols) {
        for (col_idx, &src_idx) in order.iter().enumerate() {
            let src_col = &cols[src_idx * n..(src_idx + 1) * n];
            for (row_idx, &val) in src_col.iter().enumerate() {
                v_dst[row_idx * n + col_idx] = val;
            }
        }
    }
    Ok(())
}

/// Core `Eigh` solver on a single connected symmetric component `z[n, n]`.
fn eigh_connected<T: LinalgFloat>(
    z: &mut [T],
    w_out: &mut [T],
    v_out: Option<&mut [T]>,
    n: usize,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) -> Result<(), DecompError> {
    // Scale matrix to prevent overflow/underflow during Householder reduction.
    let mut scale = T::ZERO;
    for &val in z.iter() {
        let av = val.abs();
        if av > scale {
            scale = av;
        }
    }
    if scale == T::ZERO {
        w_out.fill(T::ZERO);
        if let Some(v) = v_out {
            v.fill(T::ZERO);
            for i in 0..n {
                v[i * n + i] = T::ONE;
            }
        }
        return Ok(());
    }
    div_by_scale(z, scale);

    let mut d = vec![T::ZERO; n];
    let mut e = vec![T::ZERO; n]; // e[0..n-1] are off-diagonals; e[n-1] = 0.
    let mut taus = vec![T::ZERO; n.saturating_sub(1)];

    // 1. Householder tridiagonalization (blocked LATRD + BLAS-3 SYR2K for n >= 64).
    let nb = 32usize;
    let mut j = 0;
    let mut v_panel = Vec::new();
    let mut w_panel = Vec::new();
    let mut col_tail = vec![T::ZERO; n];
    let mut y_vec = vec![T::ZERO; n];

    while j + nb + 1 < n {
        let jb = nb;
        let rem_all = n - j;
        v_panel.resize(rem_all * jb, T::ZERO);
        v_panel.fill(T::ZERO);
        w_panel.resize(rem_all * jb, T::ZERO);
        w_panel.fill(T::ZERO);

        for p in 0..jb {
            let i = j + p;
            // Apply pending rank-2 updates to column i (rows i..n).
            for r in p..rem_all {
                let mut acc = z[(j + r) * n + i];
                for l in 0..p {
                    acc -= v_panel[r * jb + l] * w_panel[p * jb + l]
                        + w_panel[r * jb + l] * v_panel[p * jb + l];
                }
                z[(j + r) * n + i] = acc;
            }
            d[i] = z[i * n + i];

            let tail_len = n - i - 2;
            let x0 = z[(i + 1) * n + i];
            for r in 0..tail_len {
                col_tail[r] = z[(i + 2 + r) * n + i];
            }
            let (beta, tau) = householder_vec(x0, &mut col_tail[..tail_len]);
            e[i] = beta;
            taus[i] = tau;

            // Store reflector vector in V_panel and in lower triangle of Z.
            v_panel[(p + 1) * jb + p] = T::ONE;
            z[(i + 1) * n + i] = T::ONE;
            for r in 0..tail_len {
                let vr = col_tail[r];
                v_panel[(p + 2 + r) * jb + p] = vr;
                z[(i + 2 + r) * n + i] = vr;
            }

            if tau != T::ZERO {
                let m_sub = n - (i + 1);
                // y = A[i+1..n, i+1..n] @ v  (Z is symmetric in the trailing block).
                for r in 0..m_sub {
                    let row = &z[(i + 1 + r) * n + (i + 1)..(i + 1 + r) * n + n];
                    let mut sum = row[0]; // v[0] = 1
                    for c in 1..m_sub {
                        sum = row[c].mul_add(col_tail[c - 1], sum);
                    }
                    y_vec[r] = sum;
                }
                // Subtract pending rank-2 contributions from previous p vectors.
                if p > 0 {
                    for l in 0..p {
                        let mut dot_w = w_panel[(p + 1) * jb + l];
                        let mut dot_v = v_panel[(p + 1) * jb + l];
                        for r in 1..m_sub {
                            let vr = col_tail[r - 1];
                            dot_w = w_panel[(p + 1 + r) * jb + l].mul_add(vr, dot_w);
                            dot_v = v_panel[(p + 1 + r) * jb + l].mul_add(vr, dot_v);
                        }
                        for r in 0..m_sub {
                            y_vec[r] -= v_panel[(p + 1 + r) * jb + l] * dot_w
                                + w_panel[(p + 1 + r) * jb + l] * dot_v;
                        }
                    }
                }
                // w = tau * y - 0.5 * tau^2 * (y^T v) * v
                let mut dot_yv = y_vec[0];
                for r in 1..m_sub {
                    dot_yv = y_vec[r].mul_add(col_tail[r - 1], dot_yv);
                }
                let alpha = -T::from_f64(0.5) * tau * tau * dot_yv;
                w_panel[(p + 1) * jb + p] = tau * y_vec[0] + alpha;
                for r in 1..m_sub {
                    w_panel[(p + 1 + r) * jb + p] = tau.mul_add(y_vec[r], alpha * col_tail[r - 1]);
                }
            }
        }

        // Update trailing symmetric block Z[j+jb..n, j+jb..n] -= V2 W2^T + W2 V2^T via BLAS-3 GEMM.
        let trail = n - (j + jb);
        gemm_strided(
            false,
            true,
            trail,
            trail,
            jb,
            T::NEG_ONE,
            &v_panel[jb * jb..],
            jb,
            &w_panel[jb * jb..],
            jb,
            T::ONE,
            &mut z[(j + jb) * n + (j + jb)..],
            n,
            allow_parallel,
            scratch,
        );
        gemm_strided(
            false,
            true,
            trail,
            trail,
            jb,
            T::NEG_ONE,
            &w_panel[jb * jb..],
            jb,
            &v_panel[jb * jb..],
            jb,
            T::ONE,
            &mut z[(j + jb) * n + (j + jb)..],
            n,
            allow_parallel,
            scratch,
        );

        j += jb;
    }

    // Finish remaining rows [j..n] with unblocked symmetric Householder tridiagonalization.
    for i in j..n - 1 {
        d[i] = z[i * n + i];
        let tail_len = n - i - 2;
        if tail_len == 0 {
            e[i] = z[(i + 1) * n + i];
            taus[i] = T::ZERO;
            continue;
        }
        let x0 = z[(i + 1) * n + i];
        for r in 0..tail_len {
            col_tail[r] = z[(i + 2 + r) * n + i];
        }
        let (beta, tau) = householder_vec(x0, &mut col_tail[..tail_len]);
        e[i] = beta;
        taus[i] = tau;
        z[(i + 1) * n + i] = T::ONE;
        for r in 0..tail_len {
            z[(i + 2 + r) * n + i] = col_tail[r];
        }
        if tau != T::ZERO {
            let m_sub = n - (i + 1);
            for r in 0..m_sub {
                let row = &z[(i + 1 + r) * n + (i + 1)..(i + 1 + r) * n + n];
                let mut sum = row[0];
                for c in 1..m_sub {
                    sum = row[c].mul_add(col_tail[c - 1], sum);
                }
                y_vec[r] = tau * sum;
            }
            let mut dot = y_vec[0];
            for r in 1..m_sub {
                dot = y_vec[r].mul_add(col_tail[r - 1], dot);
            }
            let alpha = -T::from_f64(0.5) * tau * dot;
            y_vec[0] += alpha;
            for r in 1..m_sub {
                y_vec[r] += alpha * col_tail[r - 1];
            }
            for r in 0..m_sub {
                let vr = if r == 0 { T::ONE } else { col_tail[r - 1] };
                let wr = y_vec[r];
                let row = &mut z[(i + 1 + r) * n + (i + 1)..(i + 1 + r) * n + n];
                row[0] -= vr * y_vec[0] + wr;
                for c in 1..m_sub {
                    let vc = col_tail[c - 1];
                    row[c] -= vr * y_vec[c] + wr * vc;
                }
            }
        }
    }
    d[n - 1] = z[(n - 1) * n + (n - 1)];
    e[n - 1] = T::ZERO;

    // 2. If eigenvectors requested, accumulate Q via blocked WY ORGQR, then store as Qt
    //    so TQL2 Givens rotations operate on contiguous rows.
    let mut qt: Option<Vec<T>> = if v_out.is_some() {
        let mut q = vec![T::ZERO; n * n];
        for i in 0..n {
            q[i * n + i] = T::ONE;
        }
        let num_reflectors = n.saturating_sub(2);
        if num_reflectors > 0 {
            let q_nb = T::BLOCK_SIZE.min(48);
            let mut v_buf = Vec::new();
            let mut t_buf = Vec::new();
            let mut w1 = Vec::new();
            let mut w2 = Vec::new();
            let num_blocks = num_reflectors.div_ceil(q_nb);
            for blk in (0..num_blocks).rev() {
                let start = blk * q_nb;
                let jb = q_nb.min(num_reflectors - start);
                // Reflectors start..start+jb act on rows/cols (start+1)..n.
                let row0 = start + 1;
                let panel_rows = n - row0;
                v_buf.resize(panel_rows * jb, T::ZERO);
                v_buf.fill(T::ZERO);
                for p in 0..jb {
                    v_buf[p * jb + p] = T::ONE;
                    for r in p + 1..panel_rows {
                        v_buf[r * jb + p] = z[(row0 + r) * n + (start + p)];
                    }
                }
                t_buf.resize(jb * jb, T::ZERO);
                build_wy_t(&v_buf, panel_rows, jb, &taus[start..start + jb], &mut t_buf);
                apply_wy_left(
                    &v_buf,
                    &t_buf,
                    panel_rows,
                    jb,
                    panel_rows,
                    false,
                    &mut q[row0 * n + row0..],
                    n,
                    allow_parallel,
                    scratch,
                    &mut w1,
                    &mut w2,
                );
            }
        }
        // Transpose Q -> Qt so eigenvector i is contiguous row i.
        let mut qt_mat = vec![T::ZERO; n * n];
        for r in 0..n {
            for c in 0..n {
                qt_mat[c * n + r] = q[r * n + c];
            }
        }
        Some(qt_mat)
    } else {
        None
    };

    // 3. Implicit symmetric tridiagonal QL with Wilkinson shift, scaling and
    //    deflating each independent unreduced block separately so a large
    //    eigenvalue in one block never erases small off-diagonals in another.
    let mut b_start = 0usize;
    while b_start < n {
        let mut b_end = b_start;
        while b_end < n - 1 {
            let tol = T::EPSILON * (d[b_end].abs() + d[b_end + 1].abs());
            if e[b_end].abs() <= tol {
                e[b_end] = T::ZERO;
                break;
            }
            b_end += 1;
        }
        if b_end == b_start {
            b_start += 1;
            continue;
        }

        // Scale this independent block [b_start..=b_end] to O(1).
        let mut block_scale = T::ZERO;
        for i in b_start..=b_end {
            block_scale = block_scale.max(d[i].abs());
            if i < b_end {
                block_scale = block_scale.max(e[i].abs());
            }
        }
        if block_scale == T::ZERO {
            b_start = b_end + 1;
            continue;
        }
        div_by_scale(&mut d[b_start..=b_end], block_scale);
        div_by_scale(&mut e[b_start..b_end], block_scale);

        for l in b_start..=b_end {
            let mut converged = false;
            for _iter in 0..60 {
                let mut m = l;
                while m < b_end {
                    let tol = T::EPSILON * (d[m].abs() + d[m + 1].abs());
                    if e[m].abs() <= tol
                        || (d[m] == T::ZERO && d[m + 1] == T::ZERO && e[m].abs() <= T::MIN_POSITIVE)
                    {
                        e[m] = T::ZERO;
                        break;
                    }
                    m += 1;
                }
                if m == l {
                    converged = true;
                    break;
                }

                // Wilkinson shift from leading 2×2 of [l..=m].
                let g0 = (d[l + 1] - d[l]) / (T::from_f64(2.0) * e[l]);
                let r0 = g0.hypot(T::ONE);
                let mut g = d[m] - d[l] + e[l] / (g0 + r0.copysign(g0));
                let mut s = T::ONE;
                let mut c = T::ONE;
                let mut p = T::ZERO;
                let mut broke_zero = false;

                for i in (l..m).rev() {
                    let f = s * e[i];
                    let b = c * e[i];
                    let r = f.hypot(g);
                    e[i + 1] = r;
                    if r == T::ZERO {
                        d[i + 1] -= p;
                        e[m] = T::ZERO;
                        broke_zero = true;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    let r2 = (d[i] - g) * s + T::from_f64(2.0) * c * b;
                    p = s * r2;
                    d[i + 1] = g + p;
                    g = c * r2 - b;
                    if let Some(qt_mat) = qt.as_deref_mut() {
                        // Q_new = Q @ [[c, s], [-s, c]]  =>  q_i' = c q_i - s q_{i+1}, q_{i+1}' = s q_i + c q_{i+1}.
                        apply_givens_rows(qt_mat, n, i, i + 1, c, -s);
                    }
                }
                if !broke_zero {
                    d[l] -= p;
                    e[l] = g;
                    e[m] = T::ZERO;
                }
            }
            if !converged {
                return Err(DecompError::DidNotConverge {
                    block_start: b_start,
                    block_end: b_end,
                    max_iters: 60,
                });
            }
        }

        for val in &mut d[b_start..=b_end] {
            *val *= block_scale;
        }
        b_start = b_end + 1;
    }

    // 4. Sort eigenvalues ascending, rescale, and transpose Qt back to column eigenvectors V.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_i, &b_i| d[a_i].total_cmp_val(&d[b_i]));
    for (out_idx, &src_idx) in order.iter().enumerate() {
        w_out[out_idx] = d[src_idx] * scale;
    }
    if let (Some(v_out), Some(qt_mat)) = (v_out, qt) {
        for (col_idx, &src_idx) in order.iter().enumerate() {
            let src_row = &qt_mat[src_idx * n..(src_idx + 1) * n];
            for (row_idx, &val) in src_row.iter().enumerate() {
                v_out[row_idx * n + col_idx] = val;
            }
        }
    }
    Ok(())
}

/// Smallest singular value of 2×2 upper bidiagonal `[[f, g], [0, h]]`
/// (LAPACK `DLAS2`, overflow- and underflow-free).
#[inline]
fn las2_min<T: LinalgFloat>(f: T, g: T, h: T) -> T {
    let fa = f.abs();
    let ga = g.abs();
    let ha = h.abs();
    let (fhmn, fhmx) = if fa < ha { (fa, ha) } else { (ha, fa) };
    if fhmn == T::ZERO {
        return T::ZERO;
    }
    if ga < fhmx {
        let as_ = T::ONE + fhmn / fhmx;
        let at = (fhmx - fhmn) / fhmx;
        let au = (ga / fhmx) * (ga / fhmx);
        let c = T::from_f64(2.0) / ((as_ * as_ + au).sqrt() + (at * at + au).sqrt());
        fhmn * c
    } else {
        let au = fhmx / ga;
        if au == T::ZERO {
            (fhmn * fhmx) / ga
        } else {
            let as_ = T::ONE + fhmn / fhmx;
            let at = (fhmx - fhmn) / fhmx;
            let c = T::ONE
                / ((T::ONE + (as_ * au) * (as_ * au)).sqrt()
                    + (T::ONE + (at * au) * (at * au)).sqrt());
            (fhmn * c) * au * T::from_f64(2.0)
        }
    }
}

/// Singular Value Decomposition (`Svd`): `A = U diag(S) Vh`, singular values
/// non-negative and sorted descending.
#[allow(clippy::too_many_arguments)]
pub(crate) fn svd_single<T: LinalgFloat>(
    a: &[T],
    m: usize,
    n: usize,
    full_matrices: bool,
    u_out: Option<&mut [T]>,
    s_out: Option<&mut [T]>,
    vh_out: Option<&mut [T]>,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) -> Result<(), DecompError> {
    let k = m.min(n);

    if k == 0 {
        if let Some(u) = u_out
            && full_matrices
            && m > 0
        {
            u.fill(T::ZERO);
            for i in 0..m {
                u[i * m + i] = T::ONE;
            }
        }
        if let Some(vh) = vh_out
            && full_matrices
            && n > 0
        {
            vh.fill(T::ZERO);
            for i in 0..n {
                vh[i * n + i] = T::ONE;
            }
        }
        return Ok(());
    }

    // Reject non-finite entries before any zero-matrix or transpose shortcut.
    if let Some(idx) = a.iter().position(|v| !v.is_finite()) {
        return Err(DecompError::NonFinite {
            row: idx / n,
            col: idx % n,
        });
    }

    // Wide matrix (m < n): transpose A^T (n × m), solve tall SVD, and transpose outputs back.
    if m < n {
        let mut at = vec![T::ZERO; n * m];
        for r in 0..m {
            for c in 0..n {
                at[c * m + r] = a[r * n + c];
            }
        }
        let ut_cols = if full_matrices { n } else { k };
        let vht_rows = if full_matrices { m } else { k };
        // Only materialize each factor if its corresponding caller output is bound:
        // A^T = U_t S Vh_t => U = (Vh_t)^T, Vh = (U_t)^T.
        let mut ut_buf = vh_out.as_ref().map(|_| vec![T::ZERO; n * ut_cols]);
        let mut vht_buf = u_out.as_ref().map(|_| vec![T::ZERO; vht_rows * m]);
        svd_tall(
            &at,
            n,
            m,
            full_matrices,
            ut_buf.as_deref_mut(),
            s_out,
            vht_buf.as_deref_mut(),
            allow_parallel,
            scratch,
        )?;
        // A^T = U_t S Vh_t  =>  A = (Vh_t)^T S (U_t)^T.
        if let (Some(u), Some(vht)) = (u_out, vht_buf) {
            for r in 0..vht_rows {
                for c in 0..m {
                    u[c * vht_rows + r] = vht[r * m + c];
                }
            }
        }
        if let (Some(vh), Some(ut)) = (vh_out, ut_buf) {
            for r in 0..n {
                for c in 0..ut_cols {
                    vh[c * n + r] = ut[r * ut_cols + c];
                }
            }
        }
        return Ok(());
    }

    svd_tall(
        a,
        m,
        n,
        full_matrices,
        u_out,
        s_out,
        vh_out,
        allow_parallel,
        scratch,
    )
}

/// Core SVD for tall-or-square matrices (`m >= n >= 1`).
#[allow(clippy::too_many_arguments)]
fn svd_tall<T: LinalgFloat>(
    a: &[T],
    m: usize,
    n: usize,
    full_matrices: bool,
    mut u_out: Option<&mut [T]>,
    mut s_out: Option<&mut [T]>,
    mut vh_out: Option<&mut [T]>,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) -> Result<(), DecompError> {
    debug_assert!(m >= n && n >= 1);
    let u_cols = if full_matrices { m } else { n };

    // Fast path for n == 1: compute norm and U in O(1) scaled units so subnormal
    // vectors produce exact unit left singular vectors without overflow.
    if n == 1 {
        let mut scale = T::ZERO;
        for &v in a {
            let av = v.abs();
            if av > scale {
                scale = av;
            }
        }
        if scale == T::ZERO {
            if let Some(s) = s_out.as_deref_mut() {
                s[0] = T::ZERO;
            }
            if let Some(vh) = vh_out.as_deref_mut() {
                vh[0] = T::ONE;
            }
            if let Some(u) = u_out.as_deref_mut() {
                u.fill(T::ZERO);
                for i in 0..m.min(u_cols) {
                    u[i * u_cols + i] = T::ONE;
                }
            }
            return Ok(());
        }

        let mut u_scaled = a.to_vec();
        div_by_scale(&mut u_scaled, scale);
        let mut sum = T::ZERO;
        for &sv in &u_scaled {
            sum += sv * sv;
        }
        let norm_s = sum.sqrt();
        let norm = scale * norm_s;
        if let Some(s) = s_out.as_deref_mut() {
            s[0] = norm;
        }
        if let Some(vh) = vh_out.as_deref_mut() {
            vh[0] = T::ONE;
        }
        if let Some(u) = u_out.as_deref_mut() {
            if !full_matrices {
                for (dst, &src) in u.iter_mut().zip(u_scaled.iter()) {
                    *dst = src / norm_s;
                }
            } else {
                // Full m × m orthonormal U whose first column is u_scaled / norm_s.
                let mut r_dummy = vec![T::ZERO; m];
                qr_blocked(
                    &mut u_scaled,
                    Some(u),
                    Some(&mut r_dummy),
                    m,
                    1,
                    m,
                    m,
                    allow_parallel,
                    scratch,
                );
                // Ensure U[:, 0] aligns with positive sign of R[0, 0] (since S[0] >= 0).
                if r_dummy[0] < T::ZERO {
                    for r in 0..m {
                        u[r * m] = -u[r * m];
                    }
                }
            }
        }
        return Ok(());
    }

    // Chan's R-SVD pre-reduction for very tall matrices (m > 2*n and n >= 16).
    if m > 2 * n && n >= 16 {
        let mut a_work = a.to_vec();
        let mut r_mat = vec![T::ZERO; n * n];
        if let Some(u) = u_out {
            let mut q_mat = vec![T::ZERO; m * u_cols];
            qr_blocked(
                &mut a_work,
                Some(&mut q_mat),
                Some(&mut r_mat),
                m,
                n,
                u_cols,
                n,
                allow_parallel,
                scratch,
            );
            let mut u_r = vec![T::ZERO; n * n];
            svd_tall_direct(
                &r_mat,
                n,
                n,
                false,
                Some(&mut u_r),
                s_out,
                vh_out,
                allow_parallel,
                scratch,
            )?;
            // U[:, 0..n] = Q[:, 0..n] @ U_r; if full_matrices, U[:, n..m] = Q[:, n..m].
            if full_matrices {
                for r in 0..m {
                    u[r * m + n..(r + 1) * m].copy_from_slice(&q_mat[r * m + n..(r + 1) * m]);
                }
            }
            gemm_strided(
                false,
                false,
                m,
                n,
                n,
                T::ONE,
                &q_mat,
                u_cols,
                &u_r,
                n,
                T::ZERO,
                u,
                u_cols,
                allow_parallel,
                scratch,
            );
        } else {
            qr_blocked(
                &mut a_work,
                None,
                Some(&mut r_mat),
                m,
                n,
                0,
                n,
                allow_parallel,
                scratch,
            );
            svd_tall_direct(
                &r_mat,
                n,
                n,
                false,
                None,
                s_out,
                vh_out,
                allow_parallel,
                scratch,
            )?;
        }
        return Ok(());
    }

    svd_tall_direct(
        a,
        m,
        n,
        full_matrices,
        u_out,
        s_out,
        vh_out,
        allow_parallel,
        scratch,
    )
}

/// Direct Householder bidiagonalization (blocked LABRD for n >= 64) +
/// Demmel-Kahan / Golub-Kahan implicit QR SVD.
#[allow(clippy::too_many_arguments)]
fn svd_tall_direct<T: LinalgFloat>(
    a_in: &[T],
    m: usize,
    n: usize,
    full_matrices: bool,
    u_out: Option<&mut [T]>,
    s_out: Option<&mut [T]>,
    vh_out: Option<&mut [T]>,
    allow_parallel: bool,
    scratch: &mut GemmScratch<T>,
) -> Result<(), DecompError> {
    let compute_uv = u_out.is_some() || vh_out.is_some();
    let u_cols = if full_matrices { m } else { n };

    // Scale by max absolute entry so intermediate squares never overflow/underflow.
    let mut scale = T::ZERO;
    for &v in a_in {
        let av = v.abs();
        if av > scale {
            scale = av;
        }
    }
    if scale == T::ZERO {
        if let Some(s) = s_out {
            s.fill(T::ZERO);
        }
        if let Some(u) = u_out {
            u.fill(T::ZERO);
            for i in 0..m.min(u_cols) {
                u[i * u_cols + i] = T::ONE;
            }
        }
        if let Some(vh) = vh_out {
            vh.fill(T::ZERO);
            for i in 0..n {
                vh[i * n + i] = T::ONE;
            }
        }
        return Ok(());
    }

    // Scale only when `max_abs` is outside the safe normal range (and scale to
    // `SAFE_SCALE_MAX` rather than 1.0 for huge inputs) so wide dynamic-range
    // matrices like f32 [[1e20, 1e20], [0, 1e-20]] keep both entries normal.
    let mut a: Vec<T> = a_in.to_vec();
    let scale_factor = if scale > T::SAFE_SCALE_MAX {
        let factor = scale / T::SAFE_SCALE_MAX;
        div_by_scale(&mut a, factor);
        factor
    } else if scale < T::SAFE_SCALE_MIN {
        div_by_scale(&mut a, scale);
        scale
    } else {
        T::ONE
    };
    let mut d = vec![T::ZERO; n];
    let mut e = vec![T::ZERO; n]; // e[0..n-1] superdiagonal; e[n-1] = 0
    let mut tau_q = vec![T::ZERO; n];
    let mut tau_p = vec![T::ZERO; n.saturating_sub(1)];

    // 1. Bidiagonalization (blocked LABRD + BLAS-3 GEMM for n >= 64, unblocked for remainder).
    let nb = 32usize;
    let mut j = 0;
    let mut u_panel = Vec::new();
    let mut v_panel = Vec::new();
    let mut x_panel = Vec::new();
    let mut y_panel = Vec::new();
    let mut tmp_vec = vec![T::ZERO; m.max(n)];

    while j + nb < n {
        let jb = nb;
        let rem_m = m - j;
        let rem_n = n - j;
        u_panel.resize(rem_m * jb, T::ZERO);
        u_panel.fill(T::ZERO);
        v_panel.resize(rem_n * jb, T::ZERO);
        v_panel.fill(T::ZERO);
        x_panel.resize(rem_m * jb, T::ZERO);
        x_panel.fill(T::ZERO);
        y_panel.resize(rem_n * jb, T::ZERO);
        y_panel.fill(T::ZERO);

        for p in 0..jb {
            let i = j + p;
            // Apply previous p updates to column i (rows i..m).
            for r in p..rem_m {
                let mut acc = a[(j + r) * n + i];
                for l in 0..p {
                    acc -= u_panel[r * jb + l] * y_panel[p * jb + l]
                        + x_panel[r * jb + l] * v_panel[p * jb + l];
                }
                a[(j + r) * n + i] = acc;
            }

            // Left Householder reflector on A[i..m, i].
            let col_tail_len = m - i - 1;
            let x0 = a[i * n + i];
            for r in 0..col_tail_len {
                tmp_vec[r] = a[(i + 1 + r) * n + i];
            }
            let (beta_d, tq) = householder_vec(x0, &mut tmp_vec[..col_tail_len]);
            d[i] = beta_d;
            tau_q[i] = tq;
            u_panel[p * jb + p] = T::ONE;
            for r in 0..col_tail_len {
                let vr = tmp_vec[r];
                u_panel[(p + 1 + r) * jb + p] = vr;
                a[(i + 1 + r) * n + i] = vr;
            }

            // Compute Y[p+1..rem_n, p] = tau_q * A_updated[i..m, i+1..n]^T @ u_p.
            if tq != T::ZERO {
                let cols_after = rem_n - (p + 1);
                // First accumulate A_raw[i..m, i+1..n]^T @ u_p.
                for c in 0..cols_after {
                    y_panel[(p + 1 + c) * jb + p] = a[i * n + (i + 1 + c)];
                }
                for r in 0..col_tail_len {
                    let ur = tmp_vec[r];
                    if ur != T::ZERO {
                        let a_row = &a[(i + 1 + r) * n + (i + 1)..(i + 1 + r) * n + n];
                        for c in 0..cols_after {
                            y_panel[(p + 1 + c) * jb + p] =
                                ur.mul_add(a_row[c], y_panel[(p + 1 + c) * jb + p]);
                        }
                    }
                }
                // Subtract pending updates from previous l in 0..p:
                // (U[:, l] Y[:, l]^T + X[:, l] V[:, l]^T)^T @ u_p
                //   = Y[:, l] (U[:, l]^T u_p) + V[:, l] (X[:, l]^T u_p).
                for l in 0..p {
                    let mut dot_u = u_panel[p * jb + l];
                    let mut dot_x = x_panel[p * jb + l];
                    for r in 0..col_tail_len {
                        let ur = tmp_vec[r];
                        dot_u = u_panel[(p + 1 + r) * jb + l].mul_add(ur, dot_u);
                        dot_x = x_panel[(p + 1 + r) * jb + l].mul_add(ur, dot_x);
                    }
                    for c in 0..cols_after {
                        let idx = (p + 1 + c) * jb;
                        let yl = y_panel[idx + l];
                        y_panel[idx + p] -= yl * dot_u + v_panel[idx + l] * dot_x;
                    }
                }
                for c in 0..cols_after {
                    y_panel[(p + 1 + c) * jb + p] *= tq;
                }
            }

            // Apply updates 0..=p for (U, Y) and 0..p for (X, V) to row i (cols i+1..n).
            for c in p + 1..rem_n {
                let mut acc = a[i * n + (j + c)];
                for l in 0..=p {
                    acc -= u_panel[p * jb + l] * y_panel[c * jb + l];
                }
                for l in 0..p {
                    acc -= x_panel[p * jb + l] * v_panel[c * jb + l];
                }
                a[i * n + (j + c)] = acc;
            }

            // Right Householder reflector on A[i, i+1..n].
            let row_tail_len = n - i - 2;
            let r0 = a[i * n + i + 1];
            for c in 0..row_tail_len {
                tmp_vec[c] = a[i * n + i + 2 + c];
            }
            let (beta_e, tp) = householder_vec(r0, &mut tmp_vec[..row_tail_len]);
            e[i] = beta_e;
            tau_p[i] = tp;
            v_panel[(p + 1) * jb + p] = T::ONE;
            for c in 0..row_tail_len {
                let vr = tmp_vec[c];
                v_panel[(p + 2 + c) * jb + p] = vr;
                a[i * n + i + 2 + c] = vr;
            }

            // Compute X[p+1..rem_m, p] = tau_p * A_updated[i+1..m, i+1..n] @ v_p.
            if tp != T::ZERO {
                let rows_after = rem_m - (p + 1);
                for r in 0..rows_after {
                    let a_row = &a[(i + 1 + r) * n + (i + 1)..(i + 1 + r) * n + n];
                    let mut sum = a_row[0];
                    for c in 0..row_tail_len {
                        sum = a_row[1 + c].mul_add(tmp_vec[c], sum);
                    }
                    x_panel[(p + 1 + r) * jb + p] = sum;
                }
                // Subtract pending updates: l in 0..=p for U Y^T, l in 0..p for X V^T.
                for l in 0..=p {
                    let mut dot_y = y_panel[(p + 1) * jb + l];
                    for c in 0..row_tail_len {
                        dot_y = y_panel[(p + 2 + c) * jb + l].mul_add(tmp_vec[c], dot_y);
                    }
                    for r in 0..rows_after {
                        let idx = (p + 1 + r) * jb;
                        x_panel[idx + p] -= u_panel[idx + l] * dot_y;
                    }
                }
                for l in 0..p {
                    let mut dot_v = v_panel[(p + 1) * jb + l];
                    for c in 0..row_tail_len {
                        dot_v = v_panel[(p + 2 + c) * jb + l].mul_add(tmp_vec[c], dot_v);
                    }
                    for r in 0..rows_after {
                        let idx = (p + 1 + r) * jb;
                        let xl = x_panel[idx + l];
                        x_panel[idx + p] -= xl * dot_v;
                    }
                }
                for r in 0..rows_after {
                    x_panel[(p + 1 + r) * jb + p] *= tp;
                }
            }
        }

        // Trailing BLAS-3 GEMM updates: A22 -= U2 Y2^T + X2 V2^T.
        let trail_m = m - (j + jb);
        let trail_n = n - (j + jb);
        if trail_m > 0 && trail_n > 0 {
            gemm_strided(
                false,
                true,
                trail_m,
                trail_n,
                jb,
                T::NEG_ONE,
                &u_panel[jb * jb..],
                jb,
                &y_panel[jb * jb..],
                jb,
                T::ONE,
                &mut a[(j + jb) * n + (j + jb)..],
                n,
                allow_parallel,
                scratch,
            );
            gemm_strided(
                false,
                true,
                trail_m,
                trail_n,
                jb,
                T::NEG_ONE,
                &x_panel[jb * jb..],
                jb,
                &v_panel[jb * jb..],
                jb,
                T::ONE,
                &mut a[(j + jb) * n + (j + jb)..],
                n,
                allow_parallel,
                scratch,
            );
        }

        j += jb;
    }

    // Finish remaining columns [j..n] with unblocked Householder bidiagonalization.
    for i in j..n {
        let col_tail_len = m - i - 1;
        let x0 = a[i * n + i];
        for r in 0..col_tail_len {
            tmp_vec[r] = a[(i + 1 + r) * n + i];
        }
        let (beta_d, tq) = householder_vec(x0, &mut tmp_vec[..col_tail_len]);
        d[i] = beta_d;
        tau_q[i] = tq;
        for r in 0..col_tail_len {
            a[(i + 1 + r) * n + i] = tmp_vec[r];
        }
        if tq != T::ZERO && i + 1 < n {
            for c in i + 1..n {
                let mut dot = a[i * n + c];
                for r in 0..col_tail_len {
                    dot = tmp_vec[r].mul_add(a[(i + 1 + r) * n + c], dot);
                }
                let w = tq * dot;
                a[i * n + c] -= w;
                for r in 0..col_tail_len {
                    a[(i + 1 + r) * n + c] -= w * tmp_vec[r];
                }
            }
        }

        if i + 1 < n {
            let row_tail_len = n - i - 2;
            let r0 = a[i * n + i + 1];
            for c in 0..row_tail_len {
                tmp_vec[c] = a[i * n + i + 2 + c];
            }
            let (beta_e, tp) = householder_vec(r0, &mut tmp_vec[..row_tail_len]);
            e[i] = beta_e;
            tau_p[i] = tp;
            for c in 0..row_tail_len {
                a[i * n + i + 2 + c] = tmp_vec[c];
            }
            if tp != T::ZERO && i + 1 < m {
                for r in i + 1..m {
                    let row = &mut a[r * n + i + 1..r * n + n];
                    let mut dot = row[0];
                    for c in 0..row_tail_len {
                        dot = row[1 + c].mul_add(tmp_vec[c], dot);
                    }
                    let w = tp * dot;
                    row[0] -= w;
                    for c in 0..row_tail_len {
                        row[1 + c] -= w * tmp_vec[c];
                    }
                }
            }
        }
    }
    e[n - 1] = T::ZERO;

    // 2. Accumulate initial orthogonal factors Ut (`u_cols × m`) and Vh (`n × n`)
    //    using blocked compact WY ORGQR.
    let mut ut: Option<Vec<T>> = if compute_uv && u_out.is_some() {
        let mut u = vec![T::ZERO; m * u_cols];
        for i in 0..m.min(u_cols) {
            u[i * u_cols + i] = T::ONE;
        }
        let q_nb = T::BLOCK_SIZE.min(48);
        let mut v_buf = Vec::new();
        let mut t_buf = Vec::new();
        let mut w1 = Vec::new();
        let mut w2 = Vec::new();
        let num_blocks = n.div_ceil(q_nb);
        for blk in (0..num_blocks).rev() {
            let start = blk * q_nb;
            let jb = q_nb.min(n - start);
            let panel_rows = m - start;
            let active_cols = u_cols - start;
            v_buf.resize(panel_rows * jb, T::ZERO);
            v_buf.fill(T::ZERO);
            for p in 0..jb {
                v_buf[p * jb + p] = T::ONE;
                for r in p + 1..panel_rows {
                    v_buf[r * jb + p] = a[(start + r) * n + (start + p)];
                }
            }
            t_buf.resize(jb * jb, T::ZERO);
            build_wy_t(
                &v_buf,
                panel_rows,
                jb,
                &tau_q[start..start + jb],
                &mut t_buf,
            );
            apply_wy_left(
                &v_buf,
                &t_buf,
                panel_rows,
                jb,
                active_cols,
                false,
                &mut u[start * u_cols + start..],
                u_cols,
                allow_parallel,
                scratch,
                &mut w1,
                &mut w2,
            );
        }
        let mut ut_mat = vec![T::ZERO; u_cols * m];
        for r in 0..m {
            for c in 0..u_cols {
                ut_mat[c * m + r] = u[r * u_cols + c];
            }
        }
        Some(ut_mat)
    } else {
        None
    };

    let mut vh: Option<Vec<T>> = if compute_uv && vh_out.is_some() {
        // Compute V = P_0 ... P_{n-3} I via ORGQR, then Vh = V^T.
        let mut v_mat = vec![T::ZERO; n * n];
        for i in 0..n {
            v_mat[i * n + i] = T::ONE;
        }
        let num_right = n.saturating_sub(2);
        if num_right > 0 {
            let q_nb = T::BLOCK_SIZE.min(48);
            let mut v_buf = Vec::new();
            let mut t_buf = Vec::new();
            let mut w1 = Vec::new();
            let mut w2 = Vec::new();
            let num_blocks = num_right.div_ceil(q_nb);
            for blk in (0..num_blocks).rev() {
                let start = blk * q_nb;
                let jb = q_nb.min(num_right - start);
                let row0 = start + 1;
                let panel_rows = n - row0;
                v_buf.resize(panel_rows * jb, T::ZERO);
                v_buf.fill(T::ZERO);
                for p in 0..jb {
                    v_buf[p * jb + p] = T::ONE;
                    for r in p + 1..panel_rows {
                        // Right reflector (start+p) is stored along row (start+p), columns (row0+r).
                        v_buf[r * jb + p] = a[(start + p) * n + (row0 + r)];
                    }
                }
                t_buf.resize(jb * jb, T::ZERO);
                build_wy_t(
                    &v_buf,
                    panel_rows,
                    jb,
                    &tau_p[start..start + jb],
                    &mut t_buf,
                );
                apply_wy_left(
                    &v_buf,
                    &t_buf,
                    panel_rows,
                    jb,
                    panel_rows,
                    false,
                    &mut v_mat[row0 * n + row0..],
                    n,
                    allow_parallel,
                    scratch,
                    &mut w1,
                    &mut w2,
                );
            }
        }
        let mut vh_mat = vec![T::ZERO; n * n];
        for r in 0..n {
            for c in 0..n {
                vh_mat[c * n + r] = v_mat[r * n + c];
            }
        }
        Some(vh_mat)
    } else {
        None
    };

    // 3. Relative-accuracy Demmel-Kahan / Golub-Kahan implicit QR iteration on
    //    the upper bidiagonal (d, e), scaling shifts per active block so neither
    //    tiny independent blocks nor small nonzero diagonals lose accuracy.
    let eps = T::EPSILON;
    let max_total_iters = 60 * n;
    let mut total_iters = 0usize;
    let mut k = n - 1;

    loop {
        while k > 0 && e[k - 1] == T::ZERO {
            k -= 1;
        }
        if k == 0 {
            break;
        }

        // Find start `l` of the active block [l..=k] bounded by exact zeros.
        let mut l = k;
        while l > 0 && e[l - 1] != T::ZERO {
            l -= 1;
        }

        // Demmel-Kahan forward & backward relative splitting criterion (Lemma 1):
        // sets e[i] = 0 only when doing so perturbs every singular value by O(eps)
        // *relatively*, preserving tiny singular values like 1e-20 alongside 1.0.
        let mut split = false;
        {
            let mut mu = d[l].abs();
            for i in l..k {
                if e[i].abs() <= eps * mu {
                    e[i] = T::ZERO;
                    split = true;
                    mu = d[i + 1].abs();
                } else {
                    mu = d[i + 1].abs() * (mu / (mu + e[i].abs()));
                }
            }
            let mut lam = d[k].abs();
            for i in (l..k).rev() {
                if e[i].abs() <= eps * lam {
                    e[i] = T::ZERO;
                    split = true;
                    lam = d[i].abs();
                } else {
                    lam = d[i].abs() * (lam / (lam + e[i].abs()));
                }
            }
        }
        if split {
            continue;
        }

        if total_iters >= max_total_iters {
            return Err(DecompError::DidNotConverge {
                block_start: l,
                block_end: k,
                max_iters: max_total_iters,
            });
        }

        // Check only for an exact zero diagonal inside [l..=k]; never zero a
        // small nonzero diagonal (including subnormals), which Demmel-Kahan
        // zero-shift QR resolves to full relative accuracy.
        let mut zero_diag: Option<usize> = None;
        for (i, &d_i) in d.iter().enumerate().take(k + 1).skip(l) {
            if d_i == T::ZERO {
                zero_diag = Some(i);
                break;
            }
        }

        if let Some(zi) = zero_diag {
            if zi < k {
                // Chase e[zi] to the right across row zi using left Givens rotations.
                let mut f = e[zi];
                e[zi] = T::ZERO;
                for jj in zi + 1..=k {
                    let (c, s, r) = givens(d[jj], f);
                    d[jj] = r;
                    if jj < k {
                        f = -s * e[jj];
                        e[jj] = c * e[jj];
                    }
                    if let Some(ut_mat) = ut.as_deref_mut() {
                        apply_givens_rows(ut_mat, m, jj, zi, c, s);
                    }
                }
            } else {
                // zi == k: chase e[k-1] up column k using right Givens rotations.
                let mut f = e[k - 1];
                e[k - 1] = T::ZERO;
                for jj in (l..k).rev() {
                    let (c, s, r) = givens(d[jj], f);
                    d[jj] = r;
                    if jj > l {
                        f = -s * e[jj - 1];
                        e[jj - 1] = c * e[jj - 1];
                    }
                    if let Some(vh_mat) = vh.as_deref_mut() {
                        apply_givens_rows(vh_mat, n, jj, k, c, s);
                    }
                }
            }
            total_iters += 1;
            continue;
        }

        // Scale the active block [l..=k] for shift computation so blocks at
        // 1e-200 never underflow shift squares.
        let mut block_scale = T::ZERO;
        for i in l..=k {
            block_scale = block_scale.max(d[i].abs());
            if i < k {
                block_scale = block_scale.max(e[i].abs());
            }
        }
        let dkm1_s = d[k - 1] / block_scale;
        let ekm1_s = e[k - 1] / block_scale;
        let dk_s = d[k] / block_scale;
        let sll = las2_min(dkm1_s, ekm1_s, dk_s);
        let dl_s = d[l] / block_scale;
        let el_s = e[l] / block_scale;

        // Use Demmel-Kahan zero-shift QR when the trailing singular value or
        // leading diagonal is tiny relative to the block scale (or periodically
        // to break stagnation), preserving full relative accuracy.
        let use_zero_shift = sll == T::ZERO
            || sll <= T::from_f64(1e-3)
            || dl_s.abs() < T::from_f64(1e-3)
            || total_iters % 15 == 14;

        if use_zero_shift {
            let mut old_cs = T::ONE;
            let mut old_sn = T::ZERO;
            let mut cs = T::ONE;
            for jj in l..k {
                let (c1, s1, r1) = givens(d[jj] * cs, e[jj]);
                cs = c1;
                if jj > l {
                    e[jj - 1] = old_sn * r1;
                }
                if let Some(vh_mat) = vh.as_deref_mut() {
                    apply_givens_rows(vh_mat, n, jj, jj + 1, c1, s1);
                }
                let (c2, s2, r2) = givens(old_cs * r1, d[jj + 1] * s1);
                old_cs = c2;
                old_sn = s2;
                d[jj] = r2;
                if let Some(ut_mat) = ut.as_deref_mut() {
                    apply_givens_rows(ut_mat, m, jj, jj + 1, c2, s2);
                }
            }
            let h = d[k] * cs;
            e[k - 1] = h * old_sn;
            d[k] = h * old_cs;
        } else {
            // Shifted Golub-Kahan bulge chase using O(1)-scaled initial rotation.
            let mut f = dl_s * dl_s - sll * sll;
            let mut g = dl_s * el_s;
            for jj in l..k {
                let (cr, sr, rr) = givens(f, g);
                if jj > l {
                    e[jj - 1] = rr;
                }
                f = cr * d[jj] + sr * e[jj];
                e[jj] = -sr * d[jj] + cr * e[jj];
                g = sr * d[jj + 1];
                d[jj + 1] = cr * d[jj + 1];
                if let Some(vh_mat) = vh.as_deref_mut() {
                    apply_givens_rows(vh_mat, n, jj, jj + 1, cr, sr);
                }

                let (cl, sl, rl) = givens(f, g);
                d[jj] = rl;
                f = cl * e[jj] + sl * d[jj + 1];
                d[jj + 1] = -sl * e[jj] + cl * d[jj + 1];
                if jj + 1 < k {
                    g = sl * e[jj + 1];
                    e[jj + 1] = cl * e[jj + 1];
                }
                if let Some(ut_mat) = ut.as_deref_mut() {
                    apply_givens_rows(ut_mat, m, jj, jj + 1, cl, sl);
                }
            }
            e[k - 1] = f;
        }
        total_iters += 1;
    }

    // 4. Make singular values non-negative, rescale, and sort descending.
    for i in 0..n {
        if d[i] < T::ZERO {
            d[i] = -d[i];
            if let Some(ut_mat) = ut.as_deref_mut() {
                for v in &mut ut_mat[i * m..(i + 1) * m] {
                    *v = -*v;
                }
            } else if let Some(vh_mat) = vh.as_deref_mut() {
                for v in &mut vh_mat[i * n..(i + 1) * n] {
                    *v = -*v;
                }
            }
        }
        d[i] *= scale_factor;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_i, &b_i| d[b_i].total_cmp_val(&d[a_i]));

    if let Some(s) = s_out {
        for (out_idx, &src_idx) in order.iter().enumerate() {
            s[out_idx] = d[src_idx];
        }
    }
    if let (Some(u), Some(ut_mat)) = (u_out, ut) {
        for (col_idx, &src_idx) in order.iter().enumerate() {
            let src_row = &ut_mat[src_idx * m..(src_idx + 1) * m];
            for (row_idx, &val) in src_row.iter().enumerate() {
                u[row_idx * u_cols + col_idx] = val;
            }
        }
        // Copy orthogonal complement columns [n..u_cols] untouched for full_matrices=1.
        for col_idx in n..u_cols {
            let src_row = &ut_mat[col_idx * m..(col_idx + 1) * m];
            for (row_idx, &val) in src_row.iter().enumerate() {
                u[row_idx * u_cols + col_idx] = val;
            }
        }
    }
    if let (Some(vh_dst), Some(vh_mat)) = (vh_out, vh) {
        for (row_idx, &src_idx) in order.iter().enumerate() {
            vh_dst[row_idx * n..(row_idx + 1) * n]
                .copy_from_slice(&vh_mat[src_idx * n..(src_idx + 1) * n]);
        }
    }
    Ok(())
}
