use onnx_runtime_ep_api::rnn::{self, Activation, ActivationKind, CellKind, Config, Geometry};
use onnx_runtime_ep_api::{Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::matmul;
use crate::dtype::{to_dense, to_dense_f32_widen, write_dense, write_dense_f32_narrow};

/// Minimum multiply-accumulate count before dispatching `f32` projections to
/// the parallel `matmul::gemm_bt` path instead of `matmul::gemm_bt_serial`.
const PARALLEL_GEMM_MAC_THRESHOLD: usize = 65_536;

pub struct Factory;

struct RecurrentKernel {
    config: Config,
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(RecurrentKernel {
            config: Config::parse(node)?,
        }))
    }
}

impl Kernel for RecurrentKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let g = self.config.validate(inputs, outputs)?;
        let cell = self.config.cell;
        let op = cell.name();
        let lengths = inputs
            .get(4)
            .filter(|t| !t.is_absent())
            .map(to_dense::<i32>)
            .transpose()?
            .map(|lengths| {
                lengths
                    .into_iter()
                    .enumerate()
                    .map(|(batch, length)| {
                        usize::try_from(length)
                            .ok()
                            .filter(|&n| n <= g.time)
                            .ok_or_else(|| {
                                rnn::cell_error(
                                    cell,
                                    format!(
                                        "sequence_lens[{batch}] is {length}; expected a value in 0..={}",
                                        g.time
                                    ),
                                )
                            })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        if g.hidden == 0 || g.batch == 0 || outputs.iter().all(TensorMut::is_absent) {
            return Ok(());
        }
        let requested = |slot| {
            outputs
                .get(slot)
                .is_some_and(|t: &TensorMut| !t.is_absent())
        };
        let (want_y, want_yh, want_yc) = (
            requested(0),
            requested(1),
            cell == CellKind::Lstm && requested(2),
        );
        if inputs[0].dtype == DataType::Float64 {
            let read = |slot| to_dense::<f64>(&inputs[slot]);
            let read_optional = |slot| optional(inputs, slot).map(to_dense::<f64>).transpose();
            let (y, yh, yc) = run_f64(
                &self.config,
                &g,
                &read(0)?,
                &read(1)?,
                &read(2)?,
                read_optional(3)?.as_deref(),
                lengths.as_deref(),
                read_optional(5)?.as_deref(),
                read_optional(6)?.as_deref(),
                read_optional(7)?.as_deref(),
                want_y,
                want_yh,
                want_yc,
            )?;
            if let Some(y) = y {
                write_dense(&mut outputs[0], &y)?;
            }
            if let Some(yh) = yh {
                write_dense(&mut outputs[1], &yh)?;
            }
            if let Some(yc) = yc {
                write_dense(&mut outputs[2], &yc)?;
            }
        } else {
            let read = |slot| to_dense_f32_widen(op, &inputs[slot]);
            let read_optional = |slot| {
                optional(inputs, slot)
                    .map(|t| to_dense_f32_widen(op, t))
                    .transpose()
            };
            let (y, yh, yc) = run_f32(
                &self.config,
                &g,
                &read(0)?,
                &read(1)?,
                &read(2)?,
                read_optional(3)?.as_deref(),
                lengths.as_deref(),
                read_optional(5)?.as_deref(),
                read_optional(6)?.as_deref(),
                read_optional(7)?.as_deref(),
                want_y,
                want_yh,
                want_yc,
            )?;
            if let Some(y) = y {
                write_dense_f32_narrow(op, &mut outputs[0], &y)?;
            }
            if let Some(yh) = yh {
                write_dense_f32_narrow(op, &mut outputs[1], &yh)?;
            }
            if let Some(yc) = yc {
                write_dense_f32_narrow(op, &mut outputs[2], &yc)?;
            }
        }
        Ok(())
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

fn optional<'a, 'b>(inputs: &'a [TensorView<'b>], slot: usize) -> Option<&'a TensorView<'b>> {
    inputs.get(slot).filter(|t| !t.is_absent())
}

fn zeros<T: Copy + Default>(cell: CellKind, shape: &[usize]) -> Result<Vec<T>> {
    if shape.contains(&0) {
        return Ok(Vec::new());
    }
    let len = shape
        .iter()
        .try_fold(1usize, |p, &d| p.checked_mul(d))
        .ok_or_else(|| {
            rnn::cell_error(
                cell,
                format!("CPU scratch size overflows for shape {shape:?}"),
            )
        })?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).map_err(|e| {
        rnn::cell_error(
            cell,
            format!("cannot allocate CPU scratch for shape {shape:?}: {e}"),
        )
    })?;
    buffer.resize(len, T::default());
    Ok(buffer)
}

#[inline]
fn project_f32(a: &[f32], bt: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        c[..m * n].fill(0.0);
        return Ok(());
    }
    let macs = m.saturating_mul(k).saturating_mul(n);
    if macs >= PARALLEL_GEMM_MAC_THRESHOLD && rayon::current_num_threads() > 1 {
        matmul::gemm_bt(a, bt, &mut c[..m * n], m, k, n)
    } else {
        matmul::gemm_bt_serial(a, bt, &mut c[..m * n], m, k, n)
    }
}

#[inline]
fn project_f64(a: &[f64], bt: &[f64], c: &mut [f64], m: usize, k: usize, n: usize) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        c[..m * n].fill(0.0);
        return Ok(());
    }
    for row in 0..m {
        let a_row = &a[row * k..(row + 1) * k];
        let c_row = &mut c[row * n..(row + 1) * n];
        for (col, out) in c_row.iter_mut().enumerate() {
            let b_row = &bt[col * k..(col + 1) * k];
            *out = a_row
                .iter()
                .zip(b_row)
                .fold(0.0_f64, |acc, (&x, &w)| acc + x * w);
        }
    }
    Ok(())
}

#[inline]
fn state_offset(g: &Geometry, batch: usize, dir: usize) -> usize {
    (if g.batch_first {
        batch * g.directions + dir
    } else {
        dir * g.batch + batch
    }) * g.hidden
}

#[inline]
fn seq_offset(g: &Geometry, batch: usize, time: usize, dir: usize) -> usize {
    (if g.batch_first {
        (batch * g.time + time) * g.directions + dir
    } else {
        (time * g.directions + dir) * g.batch + batch
    }) * g.hidden
}

#[inline]
fn x_proj_row_index(g: &Geometry, active_time: usize, batch: usize, time: usize) -> usize {
    if g.batch_first {
        batch * active_time + time
    } else {
        time * g.batch + batch
    }
}

macro_rules! recurrence {
    ($run:ident, $act:ident, $project:ident, $float:ty) => {
        #[inline]
        fn $act(x: $float, activation: Activation) -> $float {
            let (a, b) = (activation.alpha as $float, activation.beta as $float);
            use ActivationKind::*;
            match activation.kind {
                Tanh => x.tanh(),
                Relu => {
                    if x < 0.0 {
                        0.0
                    } else {
                        x
                    }
                }
                Sigmoid => 1.0 / (1.0 + (-x).exp()),
                Affine => a * x + b,
                LeakyRelu => {
                    if x >= 0.0 {
                        x
                    } else {
                        a * x
                    }
                }
                ThresholdedRelu => {
                    if x >= a {
                        x
                    } else {
                        0.0
                    }
                }
                ScaledTanh => a * (b * x).tanh(),
                HardSigmoid => (a * x + b).clamp(0.0, 1.0),
                Elu => {
                    if x >= 0.0 {
                        x
                    } else {
                        a * x.exp_m1()
                    }
                }
                Softsign => {
                    if x.is_infinite() {
                        x.signum()
                    } else {
                        x / (1.0 + x.abs())
                    }
                }
                Softplus => {
                    if x > 0.0 {
                        x + (-x).exp().ln_1p()
                    } else {
                        x.exp().ln_1p()
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        fn $run(
            c: &Config,
            g: &Geometry,
            x: &[$float],
            w: &[$float],
            r: &[$float],
            bias: Option<&[$float]>,
            lengths: Option<&[usize]>,
            initial_h: Option<&[$float]>,
            initial_c: Option<&[$float]>,
            peepholes: Option<&[$float]>,
            want_y: bool,
            want_yh: bool,
            want_yc: bool,
        ) -> Result<(
            Option<Vec<$float>>,
            Option<Vec<$float>>,
            Option<Vec<$float>>,
        )> {
            let cell = c.cell;
            let mut y = want_y
                .then(|| zeros::<$float>(cell, &g.sequence_shape()))
                .transpose()?;
            let mut yh = want_yh
                .then(|| zeros::<$float>(cell, &g.state_shape()))
                .transpose()?;
            let mut yc = want_yc
                .then(|| zeros::<$float>(cell, &g.state_shape()))
                .transpose()?;
            if g.time == 0 || g.batch == 0 {
                return Ok((y, yh, yc));
            }
            let max_len = lengths.map_or(g.time, |ls| ls.iter().copied().max().unwrap_or(0));
            if max_len == 0 {
                return Ok((y, yh, yc));
            }

            let h = g.hidden;
            let gates = cell.gates();
            let gate_size = gates
                .checked_mul(h)
                .ok_or_else(|| rnn::cell_error(cell, "gate_size overflows usize"))?;
            let active_rows = max_len
                .checked_mul(g.batch)
                .ok_or_else(|| rnn::cell_error(cell, "active time * batch overflows usize"))?;
            let clip = c.clip.map(|v| v as $float);
            let clamp_clip = |v: $float| match clip {
                Some(limit) => v.clamp(-limit, limit),
                None => v,
            };

            // Pre-allocate all working scratch buffers once across directions
            // and active timesteps (`0..max_len`) so unused padding steps never
            // inflate memory or projection work and inner loops never allocate.
            let mut x_proj = zeros::<$float>(cell, &[active_rows, gate_size])?;
            let mut prev_h = zeros::<$float>(cell, &[g.batch, h])?;
            let mut hr = zeros::<$float>(cell, &[g.batch, gate_size])?;
            let mut prev_c = if cell == CellKind::Lstm {
                zeros::<$float>(cell, &[g.batch, h])?
            } else {
                Vec::new()
            };
            let (mut z_buf, mut r_h_buf, mut hr_cand) =
                if cell == CellKind::Gru && !c.linear_before_reset {
                    (
                        zeros::<$float>(cell, &[g.batch, h])?,
                        zeros::<$float>(cell, &[g.batch, h])?,
                        zeros::<$float>(cell, &[g.batch, h])?,
                    )
                } else {
                    (Vec::new(), Vec::new(), Vec::new())
                };

            for dir in 0..g.directions {
                let reverse = c.reverse_first || dir == 1;
                let w_dir = &w[dir * gate_size * g.input..(dir + 1) * gate_size * g.input];
                let r_dir = &r[dir * gate_size * h..(dir + 1) * gate_size * h];
                let b_dir = bias.map(|b| &b[dir * 2 * gate_size..(dir + 1) * 2 * gate_size]);
                let p_dir = peepholes.map(|p| &p[dir * 3 * h..(dir + 1) * 3 * h]);

                // Project only active timesteps (`0..max_len`) for this direction.
                if g.input == 0 {
                    x_proj.fill(0.0);
                } else if !g.batch_first || max_len == g.time {
                    $project(
                        &x[..active_rows * g.input],
                        w_dir,
                        &mut x_proj,
                        active_rows,
                        g.input,
                        gate_size,
                    )?;
                } else {
                    let batch_src_stride = g.time * g.input;
                    for batch in 0..g.batch {
                        let len = lengths.map_or(g.time, |ls| ls[batch]);
                        if len == 0 {
                            continue;
                        }
                        let src_start = batch * batch_src_stride;
                        let dst_start = batch * max_len * gate_size;
                        $project(
                            &x[src_start..src_start + len * g.input],
                            w_dir,
                            &mut x_proj[dst_start..dst_start + len * gate_size],
                            len,
                            g.input,
                            gate_size,
                        )?;
                    }
                }

                // Initialize per-batch hidden (and cell) state for this direction.
                if let Some(init_h) = initial_h {
                    for batch in 0..g.batch {
                        let src = state_offset(g, batch, dir);
                        prev_h[batch * h..(batch + 1) * h].copy_from_slice(&init_h[src..src + h]);
                    }
                } else {
                    prev_h.fill(0.0);
                }
                if cell == CellKind::Lstm {
                    if let Some(init_c) = initial_c {
                        for batch in 0..g.batch {
                            let src = state_offset(g, batch, dir);
                            prev_c[batch * h..(batch + 1) * h]
                                .copy_from_slice(&init_c[src..src + h]);
                        }
                    } else {
                        prev_c.fill(0.0);
                    }
                }

                match cell {
                    CellKind::Rnn => {
                        let act_f = c.activation(dir, 0);
                        for step in 0..max_len {
                            $project(&prev_h, r_dir, &mut hr, g.batch, h, h)?;
                            for batch in 0..g.batch {
                                let len = lengths.map_or(g.time, |ls| ls[batch]);
                                if step >= len {
                                    continue;
                                }
                                let time = if reverse { len - 1 - step } else { step };
                                let xp_off = x_proj_row_index(g, max_len, batch, time) * h;
                                let h_off = batch * h;
                                for j in 0..h {
                                    let b = b_dir.map_or(0.0, |b| b[j] + b[h + j]);
                                    let val = clamp_clip(x_proj[xp_off + j] + hr[h_off + j] + b);
                                    prev_h[h_off + j] = $act(val, act_f);
                                }
                                if let Some(y_buf) = &mut y {
                                    let dst = seq_offset(g, batch, time, dir);
                                    y_buf[dst..dst + h].copy_from_slice(&prev_h[h_off..h_off + h]);
                                }
                            }
                        }
                    }
                    CellKind::Gru => {
                        let act_f = c.activation(dir, 0);
                        let act_g = c.activation(dir, 1);
                        let two_h = 2 * h;
                        let r_zr = &r_dir[..two_h * h];
                        let r_h = &r_dir[two_h * h..];
                        for step in 0..max_len {
                            if c.linear_before_reset {
                                $project(&prev_h, r_dir, &mut hr, g.batch, h, gate_size)?;
                                for batch in 0..g.batch {
                                    let len = lengths.map_or(g.time, |ls| ls[batch]);
                                    if step >= len {
                                        continue;
                                    }
                                    let time = if reverse { len - 1 - step } else { step };
                                    let xp_off =
                                        x_proj_row_index(g, max_len, batch, time) * gate_size;
                                    let hr_off = batch * gate_size;
                                    let h_off = batch * h;
                                    for j in 0..h {
                                        let (wbz, wbr, wbh, rbz, rbr, rbh) = match b_dir {
                                            Some(b) => (
                                                b[j],
                                                b[h + j],
                                                b[two_h + j],
                                                b[3 * h + j],
                                                b[4 * h + j],
                                                b[5 * h + j],
                                            ),
                                            None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                                        };
                                        let z = $act(
                                            clamp_clip(
                                                x_proj[xp_off + j] + hr[hr_off + j] + wbz + rbz,
                                            ),
                                            act_f,
                                        );
                                        let r_gate = $act(
                                            clamp_clip(
                                                x_proj[xp_off + h + j]
                                                    + hr[hr_off + h + j]
                                                    + wbr
                                                    + rbr,
                                            ),
                                            act_f,
                                        );
                                        let h_cand = $act(
                                            clamp_clip(
                                                x_proj[xp_off + two_h + j]
                                                    + r_gate * (hr[hr_off + two_h + j] + rbh)
                                                    + wbh,
                                            ),
                                            act_g,
                                        );
                                        let h_prev = prev_h[h_off + j];
                                        prev_h[h_off + j] = (1.0 - z) * h_cand + z * h_prev;
                                    }
                                    if let Some(y_buf) = &mut y {
                                        let dst = seq_offset(g, batch, time, dir);
                                        y_buf[dst..dst + h]
                                            .copy_from_slice(&prev_h[h_off..h_off + h]);
                                    }
                                }
                            } else {
                                $project(&prev_h, r_zr, &mut hr, g.batch, h, two_h)?;
                                for batch in 0..g.batch {
                                    let len = lengths.map_or(g.time, |ls| ls[batch]);
                                    if step >= len {
                                        continue;
                                    }
                                    let time = if reverse { len - 1 - step } else { step };
                                    let xp_off =
                                        x_proj_row_index(g, max_len, batch, time) * gate_size;
                                    let hr_off = batch * two_h;
                                    let h_off = batch * h;
                                    for j in 0..h {
                                        let (wbz, wbr, rbz, rbr) = match b_dir {
                                            Some(b) => (b[j], b[h + j], b[3 * h + j], b[4 * h + j]),
                                            None => (0.0, 0.0, 0.0, 0.0),
                                        };
                                        let z = $act(
                                            clamp_clip(
                                                x_proj[xp_off + j] + hr[hr_off + j] + wbz + rbz,
                                            ),
                                            act_f,
                                        );
                                        let r_gate = $act(
                                            clamp_clip(
                                                x_proj[xp_off + h + j]
                                                    + hr[hr_off + h + j]
                                                    + wbr
                                                    + rbr,
                                            ),
                                            act_f,
                                        );
                                        z_buf[h_off + j] = z;
                                        r_h_buf[h_off + j] = r_gate * prev_h[h_off + j];
                                    }
                                }
                                $project(&r_h_buf, r_h, &mut hr_cand, g.batch, h, h)?;
                                for batch in 0..g.batch {
                                    let len = lengths.map_or(g.time, |ls| ls[batch]);
                                    if step >= len {
                                        continue;
                                    }
                                    let time = if reverse { len - 1 - step } else { step };
                                    let xp_off =
                                        x_proj_row_index(g, max_len, batch, time) * gate_size;
                                    let h_off = batch * h;
                                    for j in 0..h {
                                        let (wbh, rbh) = match b_dir {
                                            Some(b) => (b[two_h + j], b[5 * h + j]),
                                            None => (0.0, 0.0),
                                        };
                                        let h_cand = $act(
                                            clamp_clip(
                                                x_proj[xp_off + two_h + j]
                                                    + hr_cand[h_off + j]
                                                    + wbh
                                                    + rbh,
                                            ),
                                            act_g,
                                        );
                                        let z = z_buf[h_off + j];
                                        let h_prev = prev_h[h_off + j];
                                        prev_h[h_off + j] = (1.0 - z) * h_cand + z * h_prev;
                                    }
                                    if let Some(y_buf) = &mut y {
                                        let dst = seq_offset(g, batch, time, dir);
                                        y_buf[dst..dst + h]
                                            .copy_from_slice(&prev_h[h_off..h_off + h]);
                                    }
                                }
                            }
                        }
                    }
                    CellKind::Lstm => {
                        let act_f = c.activation(dir, 0);
                        let act_g = c.activation(dir, 1);
                        let act_h = c.activation(dir, 2);
                        let two_h = 2 * h;
                        let three_h = 3 * h;
                        for step in 0..max_len {
                            $project(&prev_h, r_dir, &mut hr, g.batch, h, gate_size)?;
                            for batch in 0..g.batch {
                                let len = lengths.map_or(g.time, |ls| ls[batch]);
                                if step >= len {
                                    continue;
                                }
                                let time = if reverse { len - 1 - step } else { step };
                                let xp_off = x_proj_row_index(g, max_len, batch, time) * gate_size;
                                let hr_off = batch * gate_size;
                                let h_off = batch * h;
                                for j in 0..h {
                                    let (bi, bo, bf, bc) = match b_dir {
                                        Some(b) => (
                                            b[j] + b[4 * h + j],
                                            b[h + j] + b[5 * h + j],
                                            b[two_h + j] + b[6 * h + j],
                                            b[three_h + j] + b[7 * h + j],
                                        ),
                                        None => (0.0, 0.0, 0.0, 0.0),
                                    };
                                    let c_prev = prev_c[h_off + j];
                                    let mut it_arg = x_proj[xp_off + j] + hr[hr_off + j] + bi;
                                    let mut ft_arg =
                                        x_proj[xp_off + two_h + j] + hr[hr_off + two_h + j] + bf;
                                    let mut ot_arg =
                                        x_proj[xp_off + h + j] + hr[hr_off + h + j] + bo;
                                    if let Some(p) = p_dir {
                                        it_arg += p[j] * c_prev;
                                        if !c.input_forget {
                                            ft_arg += p[two_h + j] * c_prev;
                                        }
                                    }
                                    let it = $act(clamp_clip(it_arg), act_f);
                                    let ft = if c.input_forget {
                                        1.0 - it
                                    } else {
                                        $act(clamp_clip(ft_arg), act_f)
                                    };
                                    let ct_cand = $act(
                                        clamp_clip(
                                            x_proj[xp_off + three_h + j]
                                                + hr[hr_off + three_h + j]
                                                + bc,
                                        ),
                                        act_g,
                                    );
                                    let c_new = ft * c_prev + it * ct_cand;
                                    if let Some(p) = p_dir {
                                        ot_arg += p[h + j] * c_new;
                                    }
                                    let ot = $act(clamp_clip(ot_arg), act_f);
                                    let h_new = ot * $act(clamp_clip(c_new), act_h);
                                    prev_c[h_off + j] = c_new;
                                    prev_h[h_off + j] = h_new;
                                }
                                if let Some(y_buf) = &mut y {
                                    let dst = seq_offset(g, batch, time, dir);
                                    y_buf[dst..dst + h].copy_from_slice(&prev_h[h_off..h_off + h]);
                                }
                            }
                        }
                    }
                }

                if let Some(yh_buf) = &mut yh {
                    for batch in 0..g.batch {
                        if lengths.map_or(g.time, |ls| ls[batch]) > 0 {
                            let dst = state_offset(g, batch, dir);
                            yh_buf[dst..dst + h]
                                .copy_from_slice(&prev_h[batch * h..(batch + 1) * h]);
                        }
                    }
                }
                if let Some(yc_buf) = &mut yc {
                    for batch in 0..g.batch {
                        if lengths.map_or(g.time, |ls| ls[batch]) > 0 {
                            let dst = state_offset(g, batch, dir);
                            yc_buf[dst..dst + h]
                                .copy_from_slice(&prev_c[batch * h..(batch + 1) * h]);
                        }
                    }
                }
            }
            Ok((y, yh, yc))
        }
    };
}

recurrence!(run_f32, activation_f32, project_f32, f32);
recurrence!(run_f64, activation_f64, project_f64, f64);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuExecutionProvider, kernels::testutil::Owned};
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_ir::{Attribute, NodeId, ValueId, static_shape};

    fn node() -> Node {
        Node::new_with_output_slots(
            NodeId(0),
            "RNN",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![None, Some(ValueId(3))],
        )
    }

    #[test]
    fn rnn_pinned_defaults_with_only_final_state() {
        // Pinned ONNX test_simple_rnn_defaults; four identical hidden rows.
        let x = Owned::f32(&[1, 3, 2], &[1., 2., 3., 4., 5., 6.]);
        let w = Owned::f32(&[1, 4, 2], &[0.1; 8]);
        let r = Owned::f32(&[1, 4, 4], &[0.1; 16]);
        let mut unused = Owned::zeros_f32(&[1, 1, 3, 4]);
        let mut yh = Owned::zeros_f32(&[1, 3, 4]);
        let k = CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(&node(), &[], 19)
            .unwrap();
        k.execute(
            &[x.view(), w.view(), r.view()],
            &mut [unused.view_mut().mark_absent(), yh.view_mut()],
        )
        .unwrap();
        for (&actual, expected) in to_dense::<f32>(&yh.view()).unwrap().iter().zip(
            [0.291_312_63, 0.604_367_8, 0.800_499]
                .into_iter()
                .flat_map(|x| [x; 4]),
        ) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn rnn_consumes_coefficients_only_for_activations_that_use_them() {
        let mut node = node();
        node.attributes.extend([
            (
                "direction".into(),
                Attribute::String(b"bidirectional".to_vec()),
            ),
            (
                "activations".into(),
                Attribute::Strings(vec![b"Relu".to_vec(), b"Affine".to_vec()]),
            ),
            ("activation_alpha".into(), Attribute::Floats(vec![0.5])),
            ("activation_beta".into(), Attribute::Floats(vec![0.25])),
        ]);
        let x = Owned::f32(&[1, 1, 1], &[1.]);
        let w = Owned::f32(&[2, 1, 1], &[1., 1.]);
        let r = Owned::zeros_f32(&[2, 1, 1]);
        let mut unused = Owned::zeros_f32(&[1, 2, 1, 1]);
        let mut yh = Owned::zeros_f32(&[2, 1, 1]);
        let k = CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(&node, &[], 22)
            .unwrap();
        k.execute(
            &[x.view(), w.view(), r.view()],
            &mut [unused.view_mut().mark_absent(), yh.view_mut()],
        )
        .unwrap();
        assert_eq!(to_dense::<f32>(&yh.view()).unwrap(), [1., 0.75]);
    }

    #[test]
    fn rnn_bf16_recurrence_accepts_rnn14() {
        let ep = CpuExecutionProvider::new().unwrap();
        let mut node = node();
        node.attributes.insert(
            "activations".into(),
            Attribute::Strings(vec![b"Relu".to_vec()]),
        );
        let shapes = [
            static_shape([2, 1, 1]),
            static_shape([1, 1, 1]),
            static_shape([1, 1, 1]),
        ];
        let types = [DataType::BFloat16; 3];
        assert!(
            !ep.supports_op(&node, 13, &shapes, &types, &[])
                .is_supported()
        );
        assert!(
            ep.supports_op(&node, 19, &shapes, &types, &[])
                .is_supported()
        );
        let x = Owned::bf16(&[2, 1, 1], &[1., 2.]);
        let w = Owned::bf16(&[1, 1, 1], &[1.]);
        let r = Owned::bf16(&[1, 1, 1], &[0.5]);
        let mut yh = Owned::zeros(DataType::BFloat16, &[1, 1, 1]);
        let mut unused = Owned::zeros(DataType::BFloat16, &[2, 1, 1, 1]);
        ep.get_kernel(&node, &[], 19)
            .unwrap()
            .execute(
                &[x.view(), w.view(), r.view()],
                &mut [unused.view_mut().mark_absent(), yh.view_mut()],
            )
            .unwrap();
        assert_eq!(yh.bytes, Owned::bf16(&[1, 1, 1], &[2.5]).bytes);
    }

    #[test]
    fn rnn_rejects_int32_data_inputs() {
        let ep = CpuExecutionProvider::new().unwrap();
        let shapes = [
            static_shape([1, 1, 1]),
            static_shape([1, 1, 1]),
            static_shape([1, 1, 1]),
        ];
        let claim = ep.supports_op(&node(), 19, &shapes, &[DataType::Int32; 3], &[]);
        assert!(claim.reason().unwrap().contains("X must be Float16"));
    }

    #[test]
    fn rnn_bf16_zero_time_clears_final_state() {
        let ep = CpuExecutionProvider::new().unwrap();
        let mut node = node();
        node.attributes
            .insert("hidden_size".into(), Attribute::Int(1));
        let shapes = [
            static_shape([0, 2, 1]),
            static_shape([1, 1, 1]),
            static_shape([1, 1, 1]),
        ];
        let types = [DataType::BFloat16; 3];
        assert!(
            ep.supports_op(&node, 22, &shapes, &types, &[])
                .is_supported()
        );
        let x = Owned::bf16(&[0, 2, 1], &[]);
        let w = Owned::bf16(&[1, 1, 1], &[1.]);
        let mut yh = Owned::bf16(&[1, 2, 1], &[10., 20.]);
        let mut unused = Owned::zeros(DataType::BFloat16, &[0, 1, 2, 1]);
        let k = ep.get_kernel(&node, &[], 22).unwrap();
        k.execute(
            &[x.view(), w.view(), w.view()],
            &mut [unused.view_mut().mark_absent(), yh.view_mut()],
        )
        .unwrap();
        assert_eq!(yh.bytes, [0; 4]);
    }

    fn recurrent_node(op: &str, outputs: usize, hidden_size: i64) -> Node {
        let mut node = Node::new_with_output_slots(
            NodeId(0),
            op,
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            (0..outputs).map(|i| Some(ValueId(10 + i as u32))).collect(),
        );
        node.attributes
            .insert("hidden_size".into(), Attribute::Int(hidden_size));
        node
    }

    fn linspace(start: f32, end: f32, count: usize) -> Vec<f32> {
        if count <= 1 {
            return vec![start; count];
        }
        (0..count)
            .map(|i| start + (end - start) * (i as f32) / ((count - 1) as f32))
            .collect()
    }

    fn assert_close_slice(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "index {i}: actual {a}, expected {e}, diff {}",
                (a - e).abs()
            );
        }
    }

    #[test]
    fn gru_forward_lbr_zero_and_one_with_sequence_lens_and_layout() {
        let ep = CpuExecutionProvider::new().unwrap();
        let x_data = [
            1.0_f32, 2.0, 3.0, -1.0, // t=0: b0, b1
            0.5, -0.5, 2.0, 1.5, // t=1: b0, b1
            -1.0, 0.25, 0.0, 0.5, // t=2: b0, b1
        ];
        let w_data = linspace(-0.3, 0.4, 9 * 2);
        let r_data = linspace(-0.2, 0.3, 9 * 3);
        let b_data = linspace(-0.1, 0.2, 18);
        let h0_data = [0.1_f32, -0.2, 0.3, -0.4, 0.5, -0.1];
        let seq_lens = Owned::i32(&[2], &[3, 2]);
        let x = Owned::f32(&[3, 2, 2], &x_data);
        let w = Owned::f32(&[1, 9, 2], &w_data);
        let r = Owned::f32(&[1, 9, 3], &r_data);
        let b = Owned::f32(&[1, 18], &b_data);
        let h0 = Owned::f32(&[1, 2, 3], &h0_data);

        let expected_lbr0 = [
            0.267_404_8_f32,
            0.287_835_9,
            0.364_065_2,
            0.638_957_4,
            0.789_546_6,
            0.719_598_2,
        ];
        let expected_lbr1 = [
            0.189_096_8_f32,
            0.210_790_6,
            0.290_666_4,
            0.587_057_4,
            0.761_952_7,
            0.704_209_8,
        ];

        for (lbr, expected_yh) in [(0i64, expected_lbr0), (1i64, expected_lbr1)] {
            let mut node = recurrent_node("GRU", 2, 3);
            node.attributes
                .insert("linear_before_reset".into(), Attribute::Int(lbr));
            let k = ep.get_kernel(&node, &[], 22).unwrap();
            let mut y = Owned::f32(&[3, 1, 2, 3], &[f32::NAN; 18]);
            let mut yh = Owned::f32(&[1, 2, 3], &[f32::NAN; 6]);
            k.execute(
                &[
                    x.view(),
                    w.view(),
                    r.view(),
                    b.view(),
                    seq_lens.view(),
                    h0.view(),
                ],
                &mut [y.view_mut(), yh.view_mut()],
            )
            .unwrap();
            assert_close_slice(&yh.to_f32(), &expected_yh, 1e-5);
            // Padded position t=2, batch=1 must be zeroed.
            let y_vals = y.to_f32();
            assert_eq!(&y_vals[15..18], &[0.0, 0.0, 0.0]);
            // Final valid step matches Y_h: t=2 for batch 0, t=1 for batch 1.
            assert_close_slice(&y_vals[12..15], &expected_yh[0..3], 1e-6);
            assert_close_slice(&y_vals[9..12], &expected_yh[3..6], 1e-6);

            // Layout=1 (batch-first) must produce the transposed identical result.
            let x_bf_data = [
                1.0_f32, 2.0, 0.5, -0.5, -1.0, 0.25, // b0: t0, t1, t2
                3.0, -1.0, 2.0, 1.5, 0.0, 0.5, // b1: t0, t1, t2
            ];
            let x_bf = Owned::f32(&[2, 3, 2], &x_bf_data);
            let h0_bf = Owned::f32(&[2, 1, 3], &h0_data);
            let mut node_bf = node.clone();
            node_bf
                .attributes
                .insert("layout".into(), Attribute::Int(1));
            let k_bf = ep.get_kernel(&node_bf, &[], 22).unwrap();
            let mut y_bf = Owned::f32(&[2, 3, 1, 3], &[f32::NAN; 18]);
            let mut yh_bf = Owned::f32(&[2, 1, 3], &[f32::NAN; 6]);
            k_bf.execute(
                &[
                    x_bf.view(),
                    w.view(),
                    r.view(),
                    b.view(),
                    seq_lens.view(),
                    h0_bf.view(),
                ],
                &mut [y_bf.view_mut(), yh_bf.view_mut()],
            )
            .unwrap();
            assert_close_slice(&yh_bf.to_f32(), &expected_yh, 1e-5);
            assert_eq!(&y_bf.to_f32()[15..18], &[0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn gru_bidirectional_and_reverse_match_reference() {
        let ep = CpuExecutionProvider::new().unwrap();
        let x = Owned::f32(
            &[3, 2, 2],
            &[
                1.0, 2.0, 3.0, -1.0, 0.5, -0.5, 2.0, 1.5, -1.0, 0.25, 0.0, 0.5,
            ],
        );
        let w0 = linspace(-0.3, 0.4, 18);
        let w1: Vec<f32> = w0.iter().map(|v| -0.5 * v).collect();
        let r0 = linspace(-0.2, 0.3, 27);
        let r1: Vec<f32> = r0.iter().map(|v| 0.5 * v).collect();
        let b0 = linspace(-0.1, 0.2, 18);
        let b1: Vec<f32> = b0.iter().map(|v| -v).collect();
        let w = Owned::f32(&[2, 9, 2], &[w0.clone(), w1.clone()].concat());
        let r = Owned::f32(&[2, 9, 3], &[r0.clone(), r1.clone()].concat());
        let b = Owned::f32(&[2, 18], &[b0.clone(), b1.clone()].concat());
        let seq_lens = Owned::i32(&[2], &[3, 2]);

        let mut node = recurrent_node("GRU", 2, 3);
        node.attributes.extend([
            (
                "direction".into(),
                Attribute::String(b"bidirectional".to_vec()),
            ),
            ("linear_before_reset".into(), Attribute::Int(1)),
        ]);
        let mut y = Owned::f32(&[3, 2, 2, 3], &[f32::NAN; 36]);
        let mut yh = Owned::f32(&[2, 2, 3], &[f32::NAN; 12]);
        ep.get_kernel(&node, &[], 14)
            .unwrap()
            .execute(
                &[x.view(), w.view(), r.view(), b.view(), seq_lens.view()],
                &mut [y.view_mut(), yh.view_mut()],
            )
            .unwrap();
        let expected_yh = [
            0.175_371_8_f32,
            0.216_308_4,
            0.246_282_8,
            0.616_857_7,
            0.702_885_2,
            0.720_746_5,
            -0.180_761_8,
            -0.249_798_2,
            -0.319_800_9,
            -0.207_881_9,
            -0.293_282,
            -0.377_212_6,
        ];
        assert_close_slice(&yh.to_f32(), &expected_yh, 1e-5);

        // Standalone reverse direction matches dir=1 of bidirectional.
        let mut rev_node = recurrent_node("GRU", 2, 3);
        rev_node.attributes.extend([
            ("direction".into(), Attribute::String(b"reverse".to_vec())),
            ("linear_before_reset".into(), Attribute::Int(1)),
        ]);
        let w_rev = Owned::f32(&[1, 9, 2], &w1);
        let r_rev = Owned::f32(&[1, 9, 3], &r1);
        let b_rev = Owned::f32(&[1, 18], &b1);
        let mut y_rev = Owned::f32(&[3, 1, 2, 3], &[f32::NAN; 18]);
        let mut yh_rev = Owned::f32(&[1, 2, 3], &[f32::NAN; 6]);
        ep.get_kernel(&rev_node, &[], 22)
            .unwrap()
            .execute(
                &[
                    x.view(),
                    w_rev.view(),
                    r_rev.view(),
                    b_rev.view(),
                    seq_lens.view(),
                ],
                &mut [y_rev.view_mut(), yh_rev.view_mut()],
            )
            .unwrap();
        assert_close_slice(&yh_rev.to_f32(), &expected_yh[6..12], 1e-5);
    }

    #[test]
    fn lstm_peepholes_input_forget_and_layout_match_reference() {
        let ep = CpuExecutionProvider::new().unwrap();
        let x = Owned::f32(
            &[3, 2, 2],
            &[
                1.0, 2.0, 3.0, -1.0, 0.5, -0.5, 2.0, 1.5, -1.0, 0.25, 0.0, 0.5,
            ],
        );
        let w = Owned::f32(&[1, 12, 2], &linspace(-0.25, 0.35, 24));
        let r = Owned::f32(&[1, 12, 3], &linspace(-0.2, 0.25, 36));
        let b = Owned::f32(&[1, 24], &linspace(-0.1, 0.15, 24));
        let seq_lens = Owned::i32(&[2], &[3, 2]);
        let h0 = Owned::f32(&[1, 2, 3], &[0.1, -0.2, 0.3, -0.4, 0.5, -0.1]);
        let c0 = Owned::f32(&[1, 2, 3], &[-0.2, 0.4, -0.1, 0.3, -0.3, 0.2]);
        let p = Owned::f32(&[1, 9], &[0.1, -0.2, 0.3, 0.2, 0.1, -0.1, -0.3, 0.2, 0.1]);

        let node = recurrent_node("LSTM", 3, 3);
        let k = ep.get_kernel(&node, &[], 22).unwrap();
        let mut y = Owned::f32(&[3, 1, 2, 3], &[f32::NAN; 18]);
        let mut yh = Owned::f32(&[1, 2, 3], &[f32::NAN; 6]);
        let mut yc = Owned::f32(&[1, 2, 3], &[f32::NAN; 6]);
        k.execute(
            &[
                x.view(),
                w.view(),
                r.view(),
                b.view(),
                seq_lens.view(),
                h0.view(),
                c0.view(),
                p.view(),
            ],
            &mut [y.view_mut(), yh.view_mut(), yc.view_mut()],
        )
        .unwrap();
        let expected_yh = [
            0.041_629_5_f32,
            0.108_93,
            0.075_361_5,
            0.167_633_5,
            0.143_995_1,
            0.288_980_6,
        ];
        let expected_yc = [
            0.080_924_8_f32,
            0.214_255_9,
            0.149_937_7,
            0.400_539_2,
            0.307_631_5,
            0.636_335,
        ];
        assert_close_slice(&yh.to_f32(), &expected_yh, 1e-5);
        assert_close_slice(&yc.to_f32(), &expected_yc, 1e-5);
        assert_eq!(&y.to_f32()[15..18], &[0.0, 0.0, 0.0]);

        // input_forget=1 without peepholes or sequence_lens.
        let mut if_node = recurrent_node("LSTM", 3, 3);
        if_node
            .attributes
            .insert("input_forget".into(), Attribute::Int(1));
        let mut yh_if = Owned::f32(&[1, 2, 3], &[f32::NAN; 6]);
        let mut yc_if = Owned::f32(&[1, 2, 3], &[f32::NAN; 6]);
        let mut absent_y = Owned::zeros_f32(&[3, 1, 2, 3]);
        ep.get_kernel(&if_node, &[], 14)
            .unwrap()
            .execute(
                &[
                    x.view(),
                    w.view(),
                    r.view(),
                    b.view(),
                    TensorView::absent(DataType::Int32),
                    h0.view(),
                    c0.view(),
                ],
                &mut [
                    absent_y.view_mut().mark_absent(),
                    yh_if.view_mut(),
                    yc_if.view_mut(),
                ],
            )
            .unwrap();
        assert_close_slice(
            &yh_if.to_f32(),
            &[
                0.038_539_3,
                0.101_019_4,
                0.070_684_2,
                0.188_476_6,
                0.162_758_1,
                0.245_855_8,
            ],
            1e-5,
        );
        assert_close_slice(
            &yc_if.to_f32(),
            &[
                0.075_470_7,
                0.200_377,
                0.139_458_3,
                0.414_845_8,
                0.339_403_9,
                0.518_953_8,
            ],
            1e-5,
        );

        // layout=1 bidirectional LSTM with f64 and bf16 support.
        let mut bi_node = recurrent_node("LSTM", 3, 2);
        bi_node.attributes.extend([
            (
                "direction".into(),
                Attribute::String(b"bidirectional".to_vec()),
            ),
            ("layout".into(), Attribute::Int(1)),
        ]);
        let shapes = [
            static_shape([2, 3, 2]),
            static_shape([2, 8, 2]),
            static_shape([2, 8, 2]),
        ];
        for dtype in [
            DataType::Float32,
            DataType::Float64,
            DataType::Float16,
            DataType::BFloat16,
        ] {
            assert!(
                ep.supports_op(&bi_node, 22, &shapes, &[dtype; 3], &[])
                    .is_supported(),
                "LSTM should support {dtype:?}"
            );
        }
        let x_bf16 = Owned::bf16(&[2, 3, 2], &[0.5; 12]);
        let w_bf16 = Owned::bf16(&[2, 8, 2], &[0.25; 32]);
        let r_bf16 = Owned::bf16(&[2, 8, 2], &[0.125; 32]);
        let mut y_bf16 = Owned::zeros(DataType::BFloat16, &[2, 3, 2, 2]);
        let mut yh_bf16 = Owned::zeros(DataType::BFloat16, &[2, 2, 2]);
        let mut yc_bf16 = Owned::zeros(DataType::BFloat16, &[2, 2, 2]);
        ep.get_kernel(&bi_node, &[], 22)
            .unwrap()
            .execute(
                &[x_bf16.view(), w_bf16.view(), r_bf16.view()],
                &mut [y_bf16.view_mut(), yh_bf16.view_mut(), yc_bf16.view_mut()],
            )
            .unwrap();
        assert!(
            yh_bf16
                .to_bf16_as_f32()
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        );
        assert!(
            yc_bf16
                .to_bf16_as_f32()
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        );
    }

    #[test]
    fn gru_and_lstm_parallel_gemm_branch_matches_f64_reference() {
        // Exceed PARALLEL_GEMM_MAC_THRESHOLD (65_536) inside a pinned 2-thread
        // Rayon pool with NaN-poisoned outputs so the parallel gemm_bt path is
        // exercised deterministically even when RAYON_NUM_THREADS=1.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            let ep = CpuExecutionProvider::new().unwrap();
            let (t, b, inp, h) = (4usize, 4usize, 64usize, 32usize);
            // X projection MACs: (4*4) * 64 * (4*32) = 131_072 >= 65_536.
            let x_f32: Vec<f32> = (0..t * b * inp)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
                .collect();
            for (op, gates, outputs) in [("GRU", 3usize, 2usize), ("LSTM", 4usize, 3usize)] {
                let w_f32: Vec<f32> = (0..gates * h * inp)
                    .map(|i| ((i % 11) as f32 - 5.0) * 0.03)
                    .collect();
                let r_f32: Vec<f32> = (0..gates * h * h)
                    .map(|i| ((i % 7) as f32 - 3.0) * 0.03)
                    .collect();
                let node = recurrent_node(op, outputs, h as i64);
                let k = ep.get_kernel(&node, &[], 22).unwrap();

                let x = Owned::f32(&[t, b, inp], &x_f32);
                let w = Owned::f32(&[1, gates * h, inp], &w_f32);
                let r = Owned::f32(&[1, gates * h, h], &r_f32);
                let mut y = Owned::f32(&[t, 1, b, h], &vec![f32::NAN; t * b * h]);
                let mut yh = Owned::f32(&[1, b, h], &vec![f32::NAN; b * h]);
                let mut yc = Owned::f32(&[1, b, h], &vec![f32::NAN; b * h]);
                if outputs == 3 {
                    k.execute(
                        &[x.view(), w.view(), r.view()],
                        &mut [y.view_mut(), yh.view_mut(), yc.view_mut()],
                    )
                    .unwrap();
                } else {
                    k.execute(
                        &[x.view(), w.view(), r.view()],
                        &mut [y.view_mut(), yh.view_mut()],
                    )
                    .unwrap();
                }

                // Compare against f64 serial path on the same inputs.
                let make_f64 = |shape: &[usize], vals: &[f32]| Owned {
                    bytes: vals
                        .iter()
                        .flat_map(|&v| f64::from(v).to_le_bytes())
                        .collect(),
                    shape: shape.to_vec(),
                    strides: onnx_runtime_ir::compute_contiguous_strides(shape).unwrap(),
                    dtype: DataType::Float64,
                };
                let x64 = make_f64(&[t, b, inp], &x_f32);
                let w64 = make_f64(&[1, gates * h, inp], &w_f32);
                let r64 = make_f64(&[1, gates * h, h], &r_f32);
                let mut y64 = Owned::zeros(DataType::Float64, &[t, 1, b, h]);
                let mut yh64 = Owned::zeros(DataType::Float64, &[1, b, h]);
                let mut yc64 = Owned::zeros(DataType::Float64, &[1, b, h]);
                if outputs == 3 {
                    k.execute(
                        &[x64.view(), w64.view(), r64.view()],
                        &mut [y64.view_mut(), yh64.view_mut(), yc64.view_mut()],
                    )
                    .unwrap();
                } else {
                    k.execute(
                        &[x64.view(), w64.view(), r64.view()],
                        &mut [y64.view_mut(), yh64.view_mut()],
                    )
                    .unwrap();
                }
                let yh_expected: Vec<f32> = to_dense::<f64>(&yh64.view())
                    .unwrap()
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
                assert_close_slice(&yh.to_f32(), &yh_expected, 1e-4);
                let y_expected: Vec<f32> = to_dense::<f64>(&y64.view())
                    .unwrap()
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
                assert_close_slice(&y.to_f32(), &y_expected, 1e-4);
            }
        });
    }

    #[test]
    fn gru_and_lstm_accept_omitted_hidden_size_and_enforce_gate_dims() {
        let ep = CpuExecutionProvider::new().unwrap();
        let x = Owned::f32(&[2, 1, 2], &[1.0, 0.5, -0.5, 0.25]);
        for (op, gates, outputs) in [("GRU", 3usize, 2usize), ("LSTM", 4usize, 3usize)] {
            // Node with NO hidden_size attribute; H=3 inferred from R.shape[2].
            let node = Node::new_with_output_slots(
                NodeId(0),
                op,
                vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
                (0..outputs).map(|i| Some(ValueId(10 + i as u32))).collect(),
            );
            let shapes = [
                static_shape([2, 1, 2]),
                static_shape([1, gates * 3, 2]),
                static_shape([1, gates * 3, 3]),
            ];
            assert!(
                ep.supports_op(&node, 22, &shapes, &[DataType::Float32; 3], &[])
                    .is_supported(),
                "{op} should accept omitted hidden_size at opset 22"
            );
            let k = ep.get_kernel(&node, &[], 22).unwrap();
            let w = Owned::f32(&[1, gates * 3, 2], &vec![0.1; gates * 6]);
            let r = Owned::f32(&[1, gates * 3, 3], &vec![0.05; gates * 9]);
            let mut y = Owned::f32(&[2, 1, 1, 3], &[f32::NAN; 6]);
            let mut yh = Owned::f32(&[1, 1, 3], &[f32::NAN; 3]);
            let mut yc = Owned::f32(&[1, 1, 3], &[f32::NAN; 3]);
            if outputs == 3 {
                k.execute(
                    &[x.view(), w.view(), r.view()],
                    &mut [y.view_mut(), yh.view_mut(), yc.view_mut()],
                )
                .unwrap();
                assert!(yc.to_f32().iter().all(|v| v.is_finite()));
            } else {
                k.execute(
                    &[x.view(), w.view(), r.view()],
                    &mut [y.view_mut(), yh.view_mut()],
                )
                .unwrap();
            }
            assert!(yh.to_f32().iter().all(|v| v.is_finite()));

            // Mismatched gate dimension in R (not gates * H) must still fail.
            let bad_r = Owned::f32(&[1, gates * 3 - 1, 3], &vec![0.05; (gates * 3 - 1) * 3]);
            let err = k
                .execute(
                    &[x.view(), w.view(), bad_r.view()],
                    &mut [y.view_mut(), yh.view_mut()],
                )
                .unwrap_err();
            assert!(err.to_string().contains("R shape must be"), "{err}");
        }
    }

    #[test]
    fn lstm_clip_applies_to_cell_entering_hidden_activation_not_stored_cell() {
        let ep = CpuExecutionProvider::new().unwrap();
        // With W=0, R=0, B=[bi=-10, bo=10, bf=10, bc=0, 0..0], initial_c=[5.0], clip=1.0:
        //   it = sigmoid(clip(-10) = -1.0) = sigmoid(-1.0)
        //   ft = sigmoid(clip(10)  =  1.0) = sigmoid(1.0)
        //   ct_cand = tanh(0) = 0
        //   c_new = ft * 5.0 = 5.0 * sigmoid(1.0) ~= 3.655293 (> clip=1.0)
        //   ot = sigmoid(clip(10) = 1.0) = sigmoid(1.0)
        //   h_new = ot * tanh(clip(c_new) = 1.0) = sigmoid(1.0) * tanh(1.0)
        //   Y_c must preserve unclipped c_new (~3.655293), whereas Y_h uses clipped c_new (1.0).
        let mut node = recurrent_node("LSTM", 3, 1);
        node.attributes.insert("clip".into(), Attribute::Float(1.0));
        let k = ep.get_kernel(&node, &[], 22).unwrap();
        let x = Owned::f32(&[1, 1, 1], &[0.0]);
        let w = Owned::zeros_f32(&[1, 4, 1]);
        let r = Owned::zeros_f32(&[1, 4, 1]);
        let b = Owned::f32(&[1, 8], &[-10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let h0 = Owned::zeros_f32(&[1, 1, 1]);
        let c0 = Owned::f32(&[1, 1, 1], &[5.0]);
        let mut y = Owned::f32(&[1, 1, 1, 1], &[f32::NAN]);
        let mut yh = Owned::f32(&[1, 1, 1], &[f32::NAN]);
        let mut yc = Owned::f32(&[1, 1, 1], &[f32::NAN]);
        k.execute(
            &[
                x.view(),
                w.view(),
                r.view(),
                b.view(),
                TensorView::absent(DataType::Int32),
                h0.view(),
                c0.view(),
            ],
            &mut [y.view_mut(), yh.view_mut(), yc.view_mut()],
        )
        .unwrap();
        let sig1 = 1.0_f32 / (1.0 + (-1.0_f32).exp());
        let expected_c = sig1 * 5.0;
        let expected_h = sig1 * 1.0_f32.tanh();
        assert_close_slice(&yc.to_f32(), &[expected_c], 1e-6);
        assert_close_slice(&yh.to_f32(), &[expected_h], 1e-6);
        assert_close_slice(&y.to_f32(), &[expected_h], 1e-6);
        assert!(
            (yh.to_f32()[0] - sig1 * expected_c.tanh()).abs() > 0.1,
            "test must distinguish clipped vs unclipped cell input to h()"
        );
    }

    #[test]
    fn lstm_omitted_peepholes_preserve_infinite_cell_state_without_nan() {
        let ep = CpuExecutionProvider::new().unwrap();
        let node = recurrent_node("LSTM", 1, 1);
        let k = ep.get_kernel(&node, &[], 22).unwrap();
        let x = Owned::f32(&[1, 1, 1], &[0.0]);
        let w = Owned::zeros_f32(&[1, 4, 1]);
        let r = Owned::zeros_f32(&[1, 4, 1]);
        let h0 = Owned::zeros_f32(&[1, 1, 1]);
        let c0 = Owned::f32(&[1, 1, 1], &[f32::INFINITY]);
        let mut y = Owned::f32(&[1, 1, 1, 1], &[f32::NAN]);
        let mut yh = Owned::f32(&[1, 1, 1], &[f32::NAN]);
        let mut yc = Owned::f32(&[1, 1, 1], &[f32::NAN]);
        k.execute(
            &[
                x.view(),
                w.view(),
                r.view(),
                TensorView::absent(DataType::Float32),
                TensorView::absent(DataType::Int32),
                h0.view(),
                c0.view(),
            ],
            &mut [y.view_mut(), yh.view_mut(), yc.view_mut()],
        )
        .unwrap();
        // With zero weights/biases and absent peepholes:
        // it = ft = ot = sigmoid(0) = 0.5, ct_cand = tanh(0) = 0.0,
        // c_new = 0.5 * +Inf + 0.0 = +Inf, h_new = 0.5 * tanh(+Inf) = 0.5.
        assert_close_slice(&yh.to_f32(), &[0.5], 1e-6);
        assert_close_slice(&y.to_f32(), &[0.5], 1e-6);
        assert_eq!(yc.to_f32()[0], f32::INFINITY);
    }

    #[test]
    fn rnn_projects_only_active_sequence_lens_for_both_layouts() {
        let ep = CpuExecutionProvider::new().unwrap();
        for layout in [0_i64, 1_i64] {
            let mut node = recurrent_node("RNN", 2, 2);
            node.attributes
                .insert("layout".into(), Attribute::Int(layout));
            let k = ep.get_kernel(&node, &[], 22).unwrap();
            // 2048 timesteps padded with NaN past sequence_lens=[1, 2]; if padding
            // were projected and consumed, results would be NaN or huge-scratch.
            let time = 2048;
            let batch = 2;
            let mut x_vals = vec![f32::NAN; time * batch * 2];
            if layout == 0 {
                // [T, B, I]: (t=0,b=0), (t=0,b=1), (t=1,b=1)
                x_vals[0..2].copy_from_slice(&[1.0, 2.0]);
                x_vals[2..4].copy_from_slice(&[0.5, -0.5]);
                // (t=1, b=0) is padding (NaN) -> must not corrupt b=0
                x_vals[4..6].copy_from_slice(&[0.0, 0.0]);
                x_vals[6..8].copy_from_slice(&[-1.0, 0.25]);
            } else {
                // [B, T, I]
                x_vals[0..2].copy_from_slice(&[1.0, 2.0]);
                let b1 = time * 2;
                x_vals[b1..b1 + 2].copy_from_slice(&[0.5, -0.5]);
                x_vals[b1 + 2..b1 + 4].copy_from_slice(&[-1.0, 0.25]);
            }
            let x_shape = if layout == 0 {
                [time, batch, 2]
            } else {
                [batch, time, 2]
            };
            let yh_shape = if layout == 0 {
                [1, batch, 2]
            } else {
                [batch, 1, 2]
            };
            let x = Owned::f32(&x_shape, &x_vals);
            let w = Owned::f32(&[1, 2, 2], &[0.5, -0.25, 0.25, 0.5]);
            let r = Owned::f32(&[1, 2, 2], &[0.1, 0.0, 0.0, 0.1]);
            let seq_lens = Owned::i32(&[batch], &[1, 2]);
            let mut unused_y = Owned::zeros_f32(&[1]);
            let mut yh = Owned::f32(&yh_shape, &[f32::NAN; 4]);
            k.execute(
                &[
                    x.view(),
                    w.view(),
                    r.view(),
                    TensorView::absent(DataType::Float32),
                    seq_lens.view(),
                ],
                &mut [unused_y.view_mut().mark_absent(), yh.view_mut()],
            )
            .unwrap();
            let got = yh.to_f32();
            assert!(
                got.iter().all(|v| v.is_finite()),
                "layout={layout}: got {got:?}"
            );
            // b=0 step 0: tanh([0.5*1 - 0.25*2, 0.25*1 + 0.5*2]) = tanh([0.0, 1.25])
            assert_close_slice(&got[0..2], &[0.0, 1.25_f32.tanh()], 1e-6);
        }
    }
}
