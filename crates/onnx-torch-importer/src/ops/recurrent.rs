//! Lowering for PyTorch recurrent operators (`aten.lstm.input`, `aten.gru.input`,
//! `aten.rnn_tanh.input`, `aten.rnn_relu.input`) onto native ONNX `LSTM`, `GRU`, and `RNN`.

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx};

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        "aten.lstm.input" | "aten.gru.input" | "aten.rnn_tanh.input" | "aten.rnn_relu.input"
    )
}

pub fn try_lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Option<DispatchOutcome> {
    if !supports(target) {
        return None;
    }
    Some(lower(ctx, target).into())
}

fn lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    match target {
        "aten.rnn_tanh.input" => lower_rnn(ctx, "Tanh"),
        "aten.rnn_relu.input" => lower_rnn(ctx, "Relu"),
        "aten.gru.input" => lower_gru(ctx),
        "aten.lstm.input" => lower_lstm(ctx),
        _ => unreachable!(),
    }
}

fn extract_hidden_size(ctx: &LoweringCtx<'_, '_>, hx: ValueId, op_name: &str) -> Result<i64> {
    let shape = ctx.builder.known_shape(hx).ok_or_else(|| {
        ctx.err(format!(
            "{op_name} requires known shape on initial hidden state 'hx' to determine hidden_size"
        ))
    })?;
    let last = shape.last().and_then(|d| d.as_static()).ok_or_else(|| {
        ctx.err(format!(
            "{op_name} requires a static hidden_size in hx.shape[-1]; export with static hidden_size"
        ))
    })?;
    Ok(last as i64)
}

fn layer_output_to_seq_batch(
    ctx: &mut LoweringCtx<'_, '_>,
    y: ValueId,
    bidirectional: bool,
    hidden_size: i64,
) -> ValueId {
    if !bidirectional {
        let ax1 = ctx.builder.const_i64_vec(&[1]);
        ctx.builder.squeeze(y, Some(ax1))
    } else {
        // [seq, 2, batch, hidden] -> [seq, batch, 2, hidden] -> [seq, batch, 2*hidden]
        let t = ctx.builder.transpose(y, vec![0, 2, 1, 3]);
        let sh = ctx.builder.const_i64_vec(&[0, 0, 2 * hidden_size]);
        ctx.builder.reshape(t, sh, false)
    }
}

fn apply_inter_layer_dropout(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    dropout: f64,
    train: bool,
) -> ValueId {
    if !train || dropout <= 0.0 {
        return x;
    }
    let dt = ctx.builder.dtype(x);
    let ratio = ctx.builder.const_f32(dropout as f32);
    let train_v = ctx.builder.const_bool(true);
    ctx.builder.emit(
        "Dropout",
        vec![Some(x), Some(ratio), Some(train_v)],
        &[dt, DataType::Bool],
        Vec::new(),
    )[0]
}

fn slice_axis0(ctx: &mut LoweringCtx<'_, '_>, x: ValueId, start: i64, end: i64) -> ValueId {
    let s = ctx.builder.const_i64_vec(&[start]);
    let e = ctx.builder.const_i64_vec(&[end]);
    let ax = ctx.builder.const_i64_vec(&[0]);
    ctx.builder.slice(x, s, e, Some(ax), None)
}

/// Reorder PyTorch GRU gates `[r, z, n]` -> ONNX GRU gates `[z, r, n]` along axis 0.
fn reorder_gru_gates(ctx: &mut LoweringCtx<'_, '_>, w: ValueId, h: i64) -> ValueId {
    let r = slice_axis0(ctx, w, 0, h);
    let z = slice_axis0(ctx, w, h, 2 * h);
    let n = slice_axis0(ctx, w, 2 * h, 3 * h);
    ctx.builder.concat(&[z, r, n], 0)
}

/// Reorder PyTorch LSTM gates `[i, f, g, o]` -> ONNX LSTM gates `[i, o, f, g]` along axis 0.
fn reorder_lstm_gates(ctx: &mut LoweringCtx<'_, '_>, w: ValueId, h: i64) -> ValueId {
    let i = slice_axis0(ctx, w, 0, h);
    let f = slice_axis0(ctx, w, h, 2 * h);
    let g = slice_axis0(ctx, w, 2 * h, 3 * h);
    let o = slice_axis0(ctx, w, 3 * h, 4 * h);
    ctx.builder.concat(&[i, o, f, g], 0)
}

fn lower_rnn(ctx: &mut LoweringCtx<'_, '_>, activation: &str) -> Result<Vec<ValueId>> {
    let mut input = ctx.tensor_arg("input", 0)?;
    let mut hx = ctx.tensor_arg("hx", 1)?;
    let params = ctx.tensor_list_arg("params", 2)?;
    let has_biases = ctx.bool_arg("has_biases", 3, Some(true))?;
    let num_layers = ctx.int_arg("num_layers", 4, Some(1))? as usize;
    let dropout = ctx.float_arg("dropout", 5, Some(0.0))?;
    let train = ctx.bool_arg("train", 6, Some(false))?;
    let bidirectional = ctx.bool_arg("bidirectional", 7, Some(false))?;
    let batch_first = ctx.bool_arg("batch_first", 8, Some(false))?;

    if num_layers == 0 {
        return Err(ctx.err("RNN requires num_layers >= 1"));
    }
    let unbatched = ctx.builder.rank(input) == Some(2);
    if unbatched {
        input = ctx.builder.unsqueeze(input, &[1]);
        hx = ctx.builder.unsqueeze(hx, &[1]);
    } else if batch_first {
        input = ctx.builder.transpose(input, vec![1, 0, 2]);
    }

    let hidden_size = extract_hidden_size(ctx, hx, "RNN")?;
    let num_directions: usize = if bidirectional { 2 } else { 1 };
    let params_per_dir: usize = if has_biases { 4 } else { 2 };
    let required_params = num_layers * num_directions * params_per_dir;
    if params.len() < required_params {
        return Err(ctx.err(format!(
            "RNN expected at least {required_params} weight/bias parameter tensors, got {}",
            params.len()
        )));
    }

    let dt = ctx.builder.dtype(input);
    let direction_str = if bidirectional {
        "bidirectional"
    } else {
        "forward"
    };
    let activations: Vec<Vec<u8>> = (0..num_directions)
        .map(|_| activation.as_bytes().to_vec())
        .collect();

    let mut current = input;
    let mut final_h_list = Vec::with_capacity(num_layers);

    for layer in 0..num_layers {
        let mut w_list = Vec::with_capacity(num_directions);
        let mut r_list = Vec::with_capacity(num_directions);
        let mut b_list = Vec::with_capacity(num_directions);

        for dir in 0..num_directions {
            let base = (layer * num_directions + dir) * params_per_dir;
            w_list.push(ctx.builder.unsqueeze(params[base], &[0]));
            r_list.push(ctx.builder.unsqueeze(params[base + 1], &[0]));
            if has_biases {
                let b_cat = ctx.builder.concat(&[params[base + 2], params[base + 3]], 0);
                b_list.push(ctx.builder.unsqueeze(b_cat, &[0]));
            }
        }
        let w = if num_directions == 1 {
            w_list[0]
        } else {
            ctx.builder.concat(&w_list, 0)
        };
        let r = if num_directions == 1 {
            r_list[0]
        } else {
            ctx.builder.concat(&r_list, 0)
        };
        let b = if !has_biases {
            None
        } else if num_directions == 1 {
            Some(b_list[0])
        } else {
            Some(ctx.builder.concat(&b_list, 0))
        };

        let layer_h = if num_layers == 1 {
            hx
        } else {
            slice_axis0(
                ctx,
                hx,
                (layer * num_directions) as i64,
                ((layer + 1) * num_directions) as i64,
            )
        };

        let outs = ctx.builder.emit(
            "RNN",
            vec![Some(current), Some(w), Some(r), b, None, Some(layer_h)],
            &[dt, dt],
            vec![
                ("hidden_size", Attribute::Int(hidden_size)),
                (
                    "direction",
                    Attribute::String(direction_str.as_bytes().to_vec()),
                ),
                ("activations", Attribute::Strings(activations.clone())),
            ],
        );
        current = layer_output_to_seq_batch(ctx, outs[0], bidirectional, hidden_size);
        if layer + 1 < num_layers {
            current = apply_inter_layer_dropout(ctx, current, dropout, train);
        }
        final_h_list.push(outs[1]);
    }

    let mut final_h = if final_h_list.len() == 1 {
        final_h_list[0]
    } else {
        ctx.builder.concat(&final_h_list, 0)
    };

    if unbatched {
        let ax1 = ctx.builder.const_i64_vec(&[1]);
        current = ctx.builder.squeeze(current, Some(ax1));
        final_h = ctx.builder.squeeze(final_h, Some(ax1));
    } else if batch_first {
        current = ctx.builder.transpose(current, vec![1, 0, 2]);
    }
    Ok(vec![current, final_h])
}

fn lower_gru(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let mut input = ctx.tensor_arg("input", 0)?;
    let mut hx = ctx.tensor_arg("hx", 1)?;
    let params = ctx.tensor_list_arg("params", 2)?;
    let has_biases = ctx.bool_arg("has_biases", 3, Some(true))?;
    let num_layers = ctx.int_arg("num_layers", 4, Some(1))? as usize;
    let dropout = ctx.float_arg("dropout", 5, Some(0.0))?;
    let train = ctx.bool_arg("train", 6, Some(false))?;
    let bidirectional = ctx.bool_arg("bidirectional", 7, Some(false))?;
    let batch_first = ctx.bool_arg("batch_first", 8, Some(false))?;

    if num_layers == 0 {
        return Err(ctx.err("GRU requires num_layers >= 1"));
    }
    let unbatched = ctx.builder.rank(input) == Some(2);
    if unbatched {
        input = ctx.builder.unsqueeze(input, &[1]);
        hx = ctx.builder.unsqueeze(hx, &[1]);
    } else if batch_first {
        input = ctx.builder.transpose(input, vec![1, 0, 2]);
    }

    let hidden_size = extract_hidden_size(ctx, hx, "GRU")?;
    let num_directions: usize = if bidirectional { 2 } else { 1 };
    let params_per_dir: usize = if has_biases { 4 } else { 2 };
    let required_params = num_layers * num_directions * params_per_dir;
    if params.len() < required_params {
        return Err(ctx.err(format!(
            "GRU expected at least {required_params} weight/bias parameter tensors, got {}",
            params.len()
        )));
    }

    let dt = ctx.builder.dtype(input);
    let direction_str = if bidirectional {
        "bidirectional"
    } else {
        "forward"
    };

    let mut current = input;
    let mut final_h_list = Vec::with_capacity(num_layers);

    for layer in 0..num_layers {
        let mut w_list = Vec::with_capacity(num_directions);
        let mut r_list = Vec::with_capacity(num_directions);
        let mut b_list = Vec::with_capacity(num_directions);

        for dir in 0..num_directions {
            let base = (layer * num_directions + dir) * params_per_dir;
            let w_re = reorder_gru_gates(ctx, params[base], hidden_size);
            let r_re = reorder_gru_gates(ctx, params[base + 1], hidden_size);
            w_list.push(ctx.builder.unsqueeze(w_re, &[0]));
            r_list.push(ctx.builder.unsqueeze(r_re, &[0]));
            if has_biases {
                let b_ih = reorder_gru_gates(ctx, params[base + 2], hidden_size);
                let b_hh = reorder_gru_gates(ctx, params[base + 3], hidden_size);
                let b_cat = ctx.builder.concat(&[b_ih, b_hh], 0);
                b_list.push(ctx.builder.unsqueeze(b_cat, &[0]));
            }
        }
        let w = if num_directions == 1 {
            w_list[0]
        } else {
            ctx.builder.concat(&w_list, 0)
        };
        let r = if num_directions == 1 {
            r_list[0]
        } else {
            ctx.builder.concat(&r_list, 0)
        };
        let b = if !has_biases {
            None
        } else if num_directions == 1 {
            Some(b_list[0])
        } else {
            Some(ctx.builder.concat(&b_list, 0))
        };

        let layer_h = if num_layers == 1 {
            hx
        } else {
            slice_axis0(
                ctx,
                hx,
                (layer * num_directions) as i64,
                ((layer + 1) * num_directions) as i64,
            )
        };

        // linear_before_reset=1 matches PyTorch's GRU equation.
        let outs = ctx.builder.emit(
            "GRU",
            vec![Some(current), Some(w), Some(r), b, None, Some(layer_h)],
            &[dt, dt],
            vec![
                ("hidden_size", Attribute::Int(hidden_size)),
                (
                    "direction",
                    Attribute::String(direction_str.as_bytes().to_vec()),
                ),
                ("linear_before_reset", Attribute::Int(1)),
            ],
        );
        current = layer_output_to_seq_batch(ctx, outs[0], bidirectional, hidden_size);
        if layer + 1 < num_layers {
            current = apply_inter_layer_dropout(ctx, current, dropout, train);
        }
        final_h_list.push(outs[1]);
    }

    let mut final_h = if final_h_list.len() == 1 {
        final_h_list[0]
    } else {
        ctx.builder.concat(&final_h_list, 0)
    };

    if unbatched {
        let ax1 = ctx.builder.const_i64_vec(&[1]);
        current = ctx.builder.squeeze(current, Some(ax1));
        final_h = ctx.builder.squeeze(final_h, Some(ax1));
    } else if batch_first {
        current = ctx.builder.transpose(current, vec![1, 0, 2]);
    }
    Ok(vec![current, final_h])
}

fn lower_lstm(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let mut input = ctx.tensor_arg("input", 0)?;
    let hx = ctx.tensor_list_arg("hx", 1)?;
    if hx.len() < 2 {
        return Err(ctx.err(format!(
            "LSTM requires hx = [h_0, c_0] (2 tensors), got {}",
            hx.len()
        )));
    }
    let mut init_h = hx[0];
    let mut init_c = hx[1];
    let params = ctx.tensor_list_arg("params", 2)?;
    let has_biases = ctx.bool_arg("has_biases", 3, Some(true))?;
    let num_layers = ctx.int_arg("num_layers", 4, Some(1))? as usize;
    let dropout = ctx.float_arg("dropout", 5, Some(0.0))?;
    let train = ctx.bool_arg("train", 6, Some(false))?;
    let bidirectional = ctx.bool_arg("bidirectional", 7, Some(false))?;
    let batch_first = ctx.bool_arg("batch_first", 8, Some(false))?;

    if num_layers == 0 {
        return Err(ctx.err("LSTM requires num_layers >= 1"));
    }
    let unbatched = ctx.builder.rank(input) == Some(2);
    if unbatched {
        input = ctx.builder.unsqueeze(input, &[1]);
        init_h = ctx.builder.unsqueeze(init_h, &[1]);
        init_c = ctx.builder.unsqueeze(init_c, &[1]);
    } else if batch_first {
        input = ctx.builder.transpose(input, vec![1, 0, 2]);
    }

    let hidden_size = extract_hidden_size(ctx, init_h, "LSTM")?;
    if let Some(c_sh) = ctx.builder.known_shape(init_c)
        && let Some(c_hidden) = c_sh.last().and_then(|d| d.as_static())
        && c_hidden as i64 != hidden_size
    {
        return Err(ctx.err(format!(
            "LSTM projections (h hidden_size={hidden_size} != c hidden_size={c_hidden}) \
             are not supported by ONNX LSTM; export with proj_size=0"
        )));
    }

    let num_directions: usize = if bidirectional { 2 } else { 1 };
    let params_per_dir: usize = if has_biases { 4 } else { 2 };
    let required_params = num_layers * num_directions * params_per_dir;
    if params.len() < required_params {
        return Err(ctx.err(format!(
            "LSTM expected at least {required_params} weight/bias parameter tensors, got {}",
            params.len()
        )));
    }

    let dt = ctx.builder.dtype(input);
    let direction_str = if bidirectional {
        "bidirectional"
    } else {
        "forward"
    };

    let mut current = input;
    let mut final_h_list = Vec::with_capacity(num_layers);
    let mut final_c_list = Vec::with_capacity(num_layers);

    for layer in 0..num_layers {
        let mut w_list = Vec::with_capacity(num_directions);
        let mut r_list = Vec::with_capacity(num_directions);
        let mut b_list = Vec::with_capacity(num_directions);

        for dir in 0..num_directions {
            let base = (layer * num_directions + dir) * params_per_dir;
            let w_re = reorder_lstm_gates(ctx, params[base], hidden_size);
            let r_re = reorder_lstm_gates(ctx, params[base + 1], hidden_size);
            w_list.push(ctx.builder.unsqueeze(w_re, &[0]));
            r_list.push(ctx.builder.unsqueeze(r_re, &[0]));
            if has_biases {
                let b_ih = reorder_lstm_gates(ctx, params[base + 2], hidden_size);
                let b_hh = reorder_lstm_gates(ctx, params[base + 3], hidden_size);
                let b_cat = ctx.builder.concat(&[b_ih, b_hh], 0);
                b_list.push(ctx.builder.unsqueeze(b_cat, &[0]));
            }
        }
        let w = if num_directions == 1 {
            w_list[0]
        } else {
            ctx.builder.concat(&w_list, 0)
        };
        let r = if num_directions == 1 {
            r_list[0]
        } else {
            ctx.builder.concat(&r_list, 0)
        };
        let b = if !has_biases {
            None
        } else if num_directions == 1 {
            Some(b_list[0])
        } else {
            Some(ctx.builder.concat(&b_list, 0))
        };

        let (layer_h, layer_c) = if num_layers == 1 {
            (init_h, init_c)
        } else {
            let s = (layer * num_directions) as i64;
            let e = ((layer + 1) * num_directions) as i64;
            (
                slice_axis0(ctx, init_h, s, e),
                slice_axis0(ctx, init_c, s, e),
            )
        };

        let outs = ctx.builder.emit(
            "LSTM",
            vec![
                Some(current),
                Some(w),
                Some(r),
                b,
                None,
                Some(layer_h),
                Some(layer_c),
            ],
            &[dt, dt, dt],
            vec![
                ("hidden_size", Attribute::Int(hidden_size)),
                (
                    "direction",
                    Attribute::String(direction_str.as_bytes().to_vec()),
                ),
            ],
        );
        current = layer_output_to_seq_batch(ctx, outs[0], bidirectional, hidden_size);
        if layer + 1 < num_layers {
            current = apply_inter_layer_dropout(ctx, current, dropout, train);
        }
        final_h_list.push(outs[1]);
        final_c_list.push(outs[2]);
    }

    let mut final_h = if final_h_list.len() == 1 {
        final_h_list[0]
    } else {
        ctx.builder.concat(&final_h_list, 0)
    };
    let mut final_c = if final_c_list.len() == 1 {
        final_c_list[0]
    } else {
        ctx.builder.concat(&final_c_list, 0)
    };

    if unbatched {
        let ax1 = ctx.builder.const_i64_vec(&[1]);
        current = ctx.builder.squeeze(current, Some(ax1));
        final_h = ctx.builder.squeeze(final_h, Some(ax1));
        final_c = ctx.builder.squeeze(final_c, Some(ax1));
    } else if batch_first {
        current = ctx.builder.transpose(current, vec![1, 0, 2]);
    }
    Ok(vec![current, final_h, final_c])
}
