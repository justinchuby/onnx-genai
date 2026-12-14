//! Rust lowering for the recurrent linear-attention shader.

use onnx_runtime_ep_api::Result;

use super::{
    GateInputs, InputProjections, Projection, QkvConvolution, Readout, SharedProjectionWeights,
    StreamProjection, error,
};
use crate::region::builder::{self, Api, ShaderPort, WordFormat};

#[allow(clippy::too_many_arguments)]
pub(super) fn compile(
    api: &Api,
    geometry: [i32; 15],
    scale: f32,
    readout: Option<Readout>,
    projection: Option<Projection>,
    input_l2: [Option<f32>; 2],
    gates: GateInputs,
    convolution_qkv: Option<[usize; 3]>,
    qkv_convolution: Option<QkvConvolution>,
    input_projections: Option<InputProjections>,
    shared_weights: Option<SharedProjectionWeights>,
    stream: Option<StreamProjection>,
) -> Result<crate::drift::HostExecutable> {
    let [
        batch_count,
        sequence,
        query_heads,
        key_heads,
        state_heads,
        _,
        value_width,
        ..,
    ] = geometry;
    let RecurrentProgram {
        mut inputs,
        outputs,
        grid,
        source,
        ..
    } = recurrent_program(geometry, scale, gates)?;
    let product = checked_product;
    let tokens = product(batch_count, sequence)?;
    let preprocess = input_l2.map(|epsilon| epsilon.map(l2_shader));
    for (port, shader) in inputs.iter_mut().zip(&preprocess) {
        port.transform = shader.as_deref();
    }
    let readout_source = readout.map(readout_shader);
    let readout = readout_source
        .as_deref()
        .map(|source| builder::ShaderReadout {
            scale: [1, 1, 1, value_width],
            gate: outputs[0].shape,
            source,
        });
    let subgroup = api.supports_subgroup();
    let projection_source = projection.map(|p| {
        let offset = shared_weights.map_or(0, |weights| weights.output_offset);
        let dot = crate::packed_matmul::q8_bank(p.block_bytes, p.row_bytes, offset, "column");
        crate::packed_matmul::projection_shader(p.columns, p.blocks, 1, subgroup, &dot)
    });
    let projection = projection
        .zip(projection_source.as_deref())
        .map(|(p, source)| builder::ShaderProjection {
            activation: [1, 1, tokens, p.depth as i32],
            weights: [1, 1, 1, p.bytes.div_ceil(4) as i32],
            output: [1, 1, tokens, p.columns as i32],
            partials: i32::from(!subgroup),
            source,
        });
    let fanout_source = convolution_qkv.map(|widths| {
        convolution_fanout(
            widths,
            sequence,
            qkv_convolution,
            input_projections.is_some(),
        )
    });
    let mut fanout_inputs = Vec::new();
    let fanout = if let Some(widths) = convolution_qkv {
        let channels = widths.into_iter().sum::<usize>();
        let channels =
            i32::try_from(channels).map_err(|_| error("packed QKV channels exceed INT32"))?;
        let count = product(channels, tokens)?;
        let slices = inputs[..3]
            .iter()
            .map(|port| (port.shape[3] - 1) / 4 + 1)
            .max()
            .unwrap_or(1);
        fanout_inputs.push((c"convolution", [1, 1, 1, count]));
        if let Some(conv) = qkv_convolution {
            fanout_inputs.push((c"weights", [1, 1, 1, product(channels, conv.taps)?]));
            fanout_inputs.push((
                c"history",
                [
                    1,
                    1,
                    1,
                    product(product(batch_count, channels)?, conv.history)?,
                ],
            ));
        }
        Some(builder::ShaderFanout {
            inputs: &fanout_inputs,
            outputs: 3,
            grid: [query_heads.max(key_heads).max(state_heads), tokens, slices],
            source: fanout_source
                .as_deref()
                .expect("fanout source was generated"),
        })
    } else {
        None
    };
    let prelude_shaders;
    let prelude = if let Some(p) = input_projections {
        let conv =
            qkv_convolution.ok_or_else(|| error("input projections require QKV convolution"))?;
        let widths =
            convolution_qkv.ok_or_else(|| error("input projections require QKV widths"))?;
        let channels: usize = widths.into_iter().sum();
        let gate_width = usize::try_from(product(query_heads.max(state_heads), value_width)?)
            .map_err(|_| error("readout gate width exceeds GPU geometry"))?;
        if channels.checked_add(gate_width) != Some(p.qkv.columns) {
            return Err(error(
                "input QKV projection width must include the readout gate",
            ));
        }
        let offset = shared_weights.map_or(0, |weights| weights.rates_offset);
        let dot = crate::packed_matmul::half_bank(p.gate_dtype, p.qkv.depth, offset, "column");
        prelude_shaders = [
            crate::packed_matmul::shader(
                p.qkv.columns,
                p.qkv.blocks,
                p.qkv.block_bytes,
                p.qkv.row_bytes,
                1,
                subgroup,
            ),
            crate::packed_matmul::projection_shader(
                p.gate_columns,
                p.qkv.blocks,
                1,
                subgroup,
                &dot,
            ),
            projection_view_shader(channels),
            projection_view_shader(p.gate_columns / 2),
            projection_view_shader(0),
            projected_history_shader(sequence, channels, conv.history),
        ];
        let activation = [1, 1, tokens, p.qkv.depth as i32];
        let stage = |columns: usize, bytes: usize, source| builder::ShaderProjection {
            activation,
            weights: [1, 1, 1, bytes.div_ceil(4) as i32],
            output: [1, 1, tokens, columns as i32],
            partials: i32::from(!subgroup),
            source,
        };
        Some(builder::AttentionPrelude {
            shared_weights: shared_weights
                .map(|weights| [1, 1, 1, weights.bytes.div_ceil(4) as i32]),
            qkv: stage(p.qkv.columns, p.qkv.bytes, &prelude_shaders[0]),
            rates: stage(
                p.gate_columns,
                p.gate_columns * p.qkv.depth * 2,
                &prelude_shaders[1],
            ),
            gate: (outputs[0].shape, &prelude_shaders[2]),
            decay: ([1, tokens, state_heads, 1], &prelude_shaders[3]),
            beta: ([1, tokens, state_heads, 1], &prelude_shaders[4]),
            history: (
                [
                    1,
                    1,
                    1,
                    product(product(batch_count, channels as i32)?, conv.history)?,
                ],
                &prelude_shaders[5],
            ),
        })
    } else {
        None
    };
    let emit = |stream: Option<builder::StreamPrelude<'_>>| {
        builder::fixed_shader_graph(
            api, &inputs, &outputs, grid, &source, readout, projection, fanout, prelude, stream,
        )
    };
    if let Some(stream) = stream {
        let offset = shared_weights
            .ok_or_else(|| error("stream projection requires a shared weight bank"))?
            .stream_offset;
        stream.sources(tokens, offset, subgroup, |stream| emit(Some(stream)))
    } else {
        emit(None)
    }
}

const TILED_VALUE_SLICES: i32 = 8;
const TILED_KEY_PARTS: i32 = 16;
pub(super) const TILED_STATE_WORKGROUP: u32 = (TILED_VALUE_SLICES * TILED_KEY_PARTS) as u32;

pub(super) struct RecurrentProgram {
    pub(super) inputs: Vec<ShaderPort<'static>>,
    pub(super) outputs: Vec<ShaderPort<'static>>,
    pub(super) grid: [i32; 3],
    pub(super) workgroup: Option<[u32; 3]>,
    pub(super) source: String,
}

fn checked_product(a: i32, b: i32) -> Result<i32> {
    a.checked_mul(b)
        .ok_or_else(|| error("shader grid exceeds INT32 geometry"))
}

pub(super) struct FusedGatedRmsShader {
    pub gate_shape: [i32; 4],
    pub gate_read: String,
    pub epsilon: f32,
}

pub(super) struct FusedConvShader {
    pub x_shape: [i32; 4],
    pub w_shape: [i32; 4],
    pub past_shape: [i32; 4],
    pub channel_weights: bool,
    pub q_eps_bits: u32,
    pub k_eps_bits: u32,
}

pub(super) fn recurrent_program(
    geometry: [i32; 15],
    scale: f32,
    gates: GateInputs,
) -> Result<RecurrentProgram> {
    recurrent_program_with_gate_storage(
        geometry, scale, gates, [None; 2], false, false, None, None, false,
    )
}

#[derive(Clone, Copy)]
pub(super) struct GateStorage {
    pub shape: [i32; 4],
    pub transpose: Option<[i32; 2]>,
    pub tokens_in_width: bool,
    pub channel_offset: i32,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn recurrent_program_with_gate_storage(
    geometry: [i32; 15],
    scale: f32,
    gates: GateInputs,
    [decay_storage, beta_storage]: [Option<GateStorage>; 2],
    flat_value: bool,
    tiled_state: bool,
    fused_gated_rms: Option<FusedGatedRmsShader>,
    fused_conv: Option<FusedConvShader>,
    valid_tokens: bool,
) -> Result<RecurrentProgram> {
    let [
        batch_count,
        sequence,
        query_heads,
        key_heads,
        state_heads,
        key_width,
        value_width,
        decay,
        beta,
        past,
        present,
        trajectory,
        window,
        activation_storage,
        state_storage,
    ] = geometry;
    let format = |storage| match storage {
        0 => Ok(None),
        1 => Ok(Some(WordFormat::Float16)),
        2 => Ok(Some(WordFormat::BFloat16)),
        _ => Err(error("unsupported FP32, FP16 or BF16 shader port storage")),
    };
    let activation = format(activation_storage)?;
    let state_format = format(state_storage)?;
    let past = past != 0;
    let present = present != 0;
    let trajectory = trajectory != 0;
    let product = checked_product;
    let rows = product(batch_count, state_heads)?;
    let tokens = product(batch_count, sequence)?;
    let window_rows = product(rows, window.max(1))?;
    let past_row_offset = if window > 0 { window_rows - rows } else { 0 };
    let slices = 1 + (value_width - 1) / 4;
    let k_repeat = state_heads / key_heads;
    let query_group = (query_heads / state_heads).max(1);
    let query_repeat = (state_heads / query_heads).max(1);

    let port = |name, shape, packed| ShaderPort {
        name,
        shape,
        packed,
        transform: None,
    };
    let mut inputs = vec![
        port(c"q", [1, tokens, query_heads, key_width], activation),
        port(c"k", [1, tokens, key_heads, key_width], activation),
        port(
            c"v",
            if flat_value {
                [1, 1, 1, product(state_heads, value_width)?]
            } else {
                [1, tokens, state_heads, value_width]
            },
            activation,
        ),
    ];
    // An aligned flat FP32 state uses the same byte order on the host and
    // in a Drift buffer, avoiding host/device repacking on both decode and
    // simd_sum prefill.
    let prefill_simd_sum = tiled_state
        && sequence > 1
        && window == 0
        && !flat_value
        && activation.is_none()
        && state_format.is_none()
        && decay == 1
        && beta != 0
        && query_group == 1
        && key_width == 128
        && value_width % 4 == 0
        && fused_gated_rms.is_none()
        && fused_conv.is_none();
    let flat_state = (sequence == 1 || prefill_simd_sum)
        && window == 0
        && state_format.is_none()
        && value_width % 4 == 0;
    let state = if flat_state {
        [
            1,
            1,
            1,
            product(product(window_rows, key_width)?, value_width)?,
        ]
    } else {
        [1, window_rows, key_width, value_width]
    };
    if past {
        inputs.push(port(c"past", state, state_format));
    }
    if decay != 0 {
        inputs.push(port(
            c"decay",
            decay_storage.map(|storage| storage.shape).unwrap_or([
                1,
                tokens,
                state_heads,
                if decay == 2 { key_width } else { 1 },
            ]),
            activation,
        ));
    }
    if beta != 0 {
        inputs.push(port(
            c"beta",
            beta_storage.map(|storage| storage.shape).unwrap_or([
                1,
                tokens,
                if beta == 2 { state_heads } else { 1 },
                1,
            ]),
            activation,
        ));
    }
    if gates.decay_softplus {
        let param_shape = if tiled_state && flat_state {
            [1, 1, 1, state_heads]
        } else {
            [1, 1, state_heads, 1]
        };
        inputs.push(port(c"dt_bias", param_shape, None));
        inputs.push(port(c"decay_multiplier", param_shape, None));
    }
    let mut outputs = vec![port(
        c"dst",
        [1, tokens, query_heads.max(state_heads), value_width],
        activation,
    )];
    if present {
        outputs.push(port(c"present", state, state_format));
    }
    if trajectory {
        let history_shape = if prefill_simd_sum {
            [
                1,
                1,
                1,
                product(
                    product(product(tokens, state_heads)?, key_width)?,
                    value_width,
                )?,
            ]
        } else {
            [1, product(tokens, state_heads)?, key_width, value_width]
        };
        outputs.push(port(c"history", history_shape, state_format));
    }

    let mut source = format!(
        r#"
MAIN_FUNCTION($0) {{
  const int batch_count = {batch_count};
  const int sequence = {sequence};
  const int state_heads = {state_heads};
  const int key_width = {key_width};
  const int query_group = {query_group};
  const int query_repeat = {query_repeat};
  const int k_repeat = {k_repeat};
  const int window = {window};
  const int past_row_offset = {past_row_offset};
  const float scale = {scale:e}f;
"#
    );
    source.push_str(
        r#"
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<1>();
  if (row >= batch_count * state_heads || slice >= args.dst.Slices()) return;
  int batch_index = row / state_heads;
  int head = row % state_heads;
  int key_head = head / k_repeat;
"#,
    );
    source.push_str(&format!("  float4 state[{key_width}];"));
    source.push_str(
        r#"
  for (int key_dim = 0; key_dim < key_width; ++key_dim) {
"#,
    );
    source.push_str(if past && flat_state {
        "    state[key_dim] = args.past.Read(0, 0, (row * key_width + key_dim) * args.dst.Slices() + slice);\n"
    } else if past {
        "    state[key_dim] = args.past.Read(key_dim, past_row_offset + row, slice);\n"
    } else {
        "    state[key_dim] = ucl::Init<float4>(0.0f);\n"
    });
    source.push_str("  }\n");
    if window > 0 && present {
        source.push_str(r#"
  for (int slot = 0; slot < window - sequence; ++slot) {
    for (int key_dim = 0; key_dim < key_width; ++key_dim) {
      args.present.Write(ucl::Init<float4>(0.0f), key_dim, slot * batch_count * state_heads + row, slice);
    }
  }
"#);
    }
    let valid_tokens_active = valid_tokens && sequence > 1;
    if valid_tokens_active {
        source.push_str(
            "  int valid_len = clamp(args.valid_tokens.Read(0, 0, 0).x, 0, sequence);\n  for (int time = 0; time < valid_len; ++time) {\n    int token_row = batch_index * sequence + time;\n",
        );
    } else {
        source.push_str("  const int valid_len = sequence;\n  for (int time = 0; time < sequence; ++time) {\n    int token_row = batch_index * sequence + time;\n");
    }
    let [value_head, decay_head, beta_head] = gates.groups.map(|group| {
        if group == 1 {
            "head".into()
        } else {
            format!("((head % {group}) * ({state_heads} / {group}) + head / {group})")
        }
    });
    let read_gate = |name: &str, head: &str, storage: Option<GateStorage>| {
        let Some(storage) = storage else {
            return format!("args.{name}.Read({head}, token_row, 0).x");
        };
        let index = storage.transpose.map_or_else(
            || head.to_owned(),
            |[groups, channels]| {
                format!("((({head}) % {groups}) * {channels} + ({head}) / {groups})")
            },
        );
        let shifted = if storage.channel_offset == 0 {
            index
        } else {
            format!("(({index}) + {})", storage.channel_offset)
        };
        if storage.tokens_in_width {
            format!("args.{name}.Read(token_row, 0, ({shifted}) / 4)[({shifted}) % 4]")
        } else {
            let [_, _, _, channels] = storage.shape;
            format!(
                "args.{name}.Read(({shifted}) / {channels}, token_row, (({shifted}) % {channels}) / 4)[(({shifted}) % {channels}) % 4]"
            )
        }
    };
    if gates.decay_softplus {
        source.push_str(&format!(
            r#"
    int decay_index = {decay_head};
    float alpha = args.decay.Read(decay_index, token_row, 0).x + args.dt_bias.Read(decay_index, 0, 0).x;
    float tail = exp(-abs(alpha));
    float correction = tail < 0.0001f ? tail * (1.0f - 0.5f * tail) : log(1.0f + tail);
    float log_decay = (max(alpha, 0.0f) + correction) * args.decay_multiplier.Read(decay_index, 0, 0).x;
    float factor = exp(log_decay);
"#,
        ));
    } else if decay == 1 {
        let read = read_gate("decay", &decay_head, decay_storage);
        source.push_str(&format!("    float factor = exp({read});\n"));
    }
    let value_read = if flat_value {
        format!("args.v.Read(0, 0, ({value_head}) * args.dst.Slices() + slice)")
    } else {
        format!("args.v.Read({value_head}, token_row, slice)")
    };
    if tiled_state
        && flat_state
        && sequence == 1
        && past
        && present
        && !trajectory
        && activation.is_none()
        && key_width >= 4 * TILED_KEY_PARTS
        && slices >= TILED_VALUE_SLICES
        && decay == 1
        && beta != 0
        && query_group == 1
    {
        let parts = TILED_KEY_PARTS;
        let value_slices = TILED_VALUE_SLICES;
        let group = TILED_STATE_WORKGROUP as i32;
        let beta_head = if beta == 2 { beta_head.as_str() } else { "0" };
        let beta_read = read_gate("beta", beta_head, beta_storage);
        let decay_read = read_gate("decay", &decay_head, decay_storage);
        let factor_stmt = if gates.decay_softplus {
            let decay_param_idx = decay_storage.and_then(|s| s.transpose).map_or_else(
                || decay_head.clone(),
                |[groups, channels]| {
                    format!(
                        "((({decay_head}) % {groups}) * {channels} + ({decay_head}) / {groups})"
                    )
                },
            );
            format!(
                r#"
  int decay_pidx = {decay_param_idx};
  float alpha_raw = ({decay_read}) + args.dt_bias.Read(0, 0, decay_pidx / 4)[decay_pidx % 4];
  float sp_tail = exp(-abs(alpha_raw));
  float sp_corr = sp_tail < 0.0001f ? sp_tail * (1.0f - 0.5f * sp_tail) : log(1.0f + sp_tail);
  float log_decay = (max(alpha_raw, 0.0f) + sp_corr) * args.decay_multiplier.Read(0, 0, decay_pidx / 4)[decay_pidx % 4];
  float factor = exp(log_decay);"#
            )
        } else {
            format!("  float factor = exp({decay_read});")
        };
        let beta_stmt = if gates.beta_sigmoid {
            format!(
                r#"
    float raw_beta = {beta_read};
    float beta_exp = exp(-abs(raw_beta));
    float beta_rate = raw_beta >= 0.0f ? 1.0f / (1.0f + beta_exp) : beta_exp / (1.0f + beta_exp);"#
            )
        } else {
            format!("    float beta_rate = {beta_read};")
        };
        // Keep each value tile's prior state in registers and reduce the
        // key axis within one SIMD group (zero workgroup barriers unless
        // fusing GatedRms across all value tiles of one head in one workgroup).
        if let Some(gr) = fused_gated_rms {
            let parts = TILED_KEY_PARTS;
            let value_slices = 32 / parts;
            let tiles = (slices + value_slices - 1) / value_slices;
            if key_width % parts != 0 || key_width / parts > 16 || tiles > 16 {
                return Err(error(
                    "fused GatedRms requires key_width % 16 == 0, key_width <= 256, and slices <= 32",
                ));
            }
            let key_tiles = key_width / parts;
            let wg_threads = (tiles * 32) as u32;
            let eps_bits = gr.epsilon.to_bits();
            let gate_read = gr.gate_read;
            let reduce = |value: &str| {
                (0..parts.ilog2())
                    .map(|bit| {
                        let shift = value_slices << bit;
                        format!("{value} += ucl::SubGroupShuffleDown({value}, {shift}u);\n")
                    })
                    .collect::<String>()
            };
            let retrieved_reduce = reduce("retrieved");
            let readout_reduce = reduce("readout");
            inputs.push(port(c"rms_scale", [1, 1, 1, value_width], None));
            inputs.push(port(c"rms_gate", gr.gate_shape, None));
            let (conv_decls, conv_prelude, k_read, q_read, v_read) = if let Some(fc) = fused_conv {
                let q_channels = query_heads * key_width;
                let k_channels = key_heads * key_width;
                let v_channels = state_heads * value_width;
                let total_channels = q_channels + k_channels + v_channels;
                if batch_count != 1
                    || sequence != 1
                    || key_width != 128
                    || value_width != 128
                    || tiles < 3
                    || fc.past_shape != [1, 1, 1, total_channels * 3]
                    || fc.x_shape[0] != 1
                    || fc.x_shape[1] != 1
                    || fc.x_shape[2] != 1
                    || fc.x_shape[3] < total_channels
                {
                    return Err(error(
                        "fused CausalConv+L2 requires single-step tiled GatedRms with head_dim=128",
                    ));
                }
                inputs[0] = port(c"conv_x", fc.x_shape, None);
                inputs[1] = port(c"conv_w", fc.w_shape, None);
                inputs[2] = port(c"conv_past", fc.past_shape, None);
                outputs.push(port(c"conv_present", [1, 1, 1, total_channels * 3], None));
                let q_slices_total = q_channels / 4;
                let qk_slices_total = (q_channels + k_channels) / 4;
                let q_eps = fc.q_eps_bits;
                let k_eps = fc.k_eps_bits;
                let read_w = |off: i32| {
                    if fc.channel_weights {
                        format!("args.conv_w.Read(cbase + {off}, 0, 0)")
                    } else {
                        format!("args.conv_w.Read(0, 0, cbase + {off})")
                    }
                };
                let w0 = read_w(0);
                let w1 = read_w(1);
                let w2 = read_w(2);
                let w3 = read_w(3);
                let prelude = format!(
                    r#"
  if (sg < 3) {{
    int v_conv_head = {value_head};
    int group_idx = (sg == 0) ? (query_head * 32 + lane)
                  : (sg == 1) ? ({q_slices_total} + key_head * 32 + lane)
                              : ({qk_slices_total} + v_conv_head * 32 + lane);
    float4 cur = args.conv_x.Read(0, 0, group_idx);
    int hist_base = group_idx * 3;
    float4 h0 = args.conv_past.Read(0, 0, hist_base);
    float4 h1 = args.conv_past.Read(0, 0, hist_base + 1);
    float4 h2 = args.conv_past.Read(0, 0, hist_base + 2);
    bool write_hist = (sg == 2)
        || ((sg == 0) && (head % {query_repeat} == 0))
        || ((sg == 1) && (head % {k_repeat} == 0));
    if (write_hist) {{
      args.conv_present.Write(float4(h0.y, h0.z, cur.x, h1.x), 0, 0, hist_base);
      args.conv_present.Write(float4(h1.y, cur.y, h1.w, h2.x), 0, 0, hist_base + 1);
      args.conv_present.Write(float4(cur.z, h2.z, h2.w, cur.w), 0, 0, hist_base + 2);
    }}
    int cbase = group_idx * 4;
    float4 cw0 = {w0};
    float4 cw1 = {w1};
    float4 cw2 = {w2};
    float4 cw3 = {w3};
    float4 cv = float4(
      ((cw0.x * h0.x + cw0.y * h0.y) + cw0.z * h0.z) + cw0.w * cur.x,
      ((cw1.x * h0.w + cw1.y * h1.x) + cw1.z * h1.y) + cw1.w * cur.y,
      ((cw2.x * h1.z + cw2.y * h1.w) + cw2.z * h2.x) + cw2.w * cur.z,
      ((cw3.x * h2.y + cw3.y * h2.z) + cw3.z * h2.w) + cw3.w * cur.w
    );
    cv = cv / (1.0f + exp(-cv));
    if (sg == 0) {{
      float sq = simd_sum(dot(cv, cv));
      q_sh[lane] = cv / sqrt(sq + ucl::Reinterpret<uint, float>({q_eps}u));
    }} else if (sg == 1) {{
      float sq = simd_sum(dot(cv, cv));
      k_sh[lane] = cv / sqrt(sq + ucl::Reinterpret<uint, float>({k_eps}u));
    }} else {{
      v_sh[lane] = cv;
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();"#
                );
                (
                    "  threadgroup float4 q_sh[32];\n  threadgroup float4 k_sh[32];\n  threadgroup float4 v_sh[32];\n",
                    prelude,
                    "k_sh[dim / 4][dim % 4]".to_owned(),
                    "q_sh[dim / 4][dim % 4]".to_owned(),
                    "v_sh[slice]".to_owned(),
                )
            } else {
                (
                    "",
                    String::new(),
                    "args.k.Read(key_head, token_row, dim / 4)[dim % 4]".to_owned(),
                    "args.q.Read(query_head, token_row, dim / 4)[dim % 4]".to_owned(),
                    value_read.clone(),
                )
            };
            let source = format!(
                r#"
MAIN_FUNCTION($0) {{
  threadgroup float rms_partials[{tiles}];
{conv_decls}  int local_id = ucl::GetLocalId<0>();
  int sg = local_id / 32;
  int lane = local_id % 32;
  int part = lane / {value_slices};
  int value_lane = lane % {value_slices};
  int slice = sg * {value_slices} + value_lane;
  int row = ucl::GetGlobalId<1>();
  int token_row = row / {state_heads};
  int head = row % {state_heads};
  int key_head = head / {k_repeat};
  int query_head = head / {query_repeat};
{conv_prelude}
  float4 state[{key_tiles}];
  {factor_stmt}
  float4 retrieved = float4(0.0f);
  #pragma unroll
  for (int tile = 0; tile < {key_tiles}; ++tile) {{
    int dim = part + tile * {parts};
    float4 prior = float4(0.0f);
    if (slice < {slices}) {{
      int offset = (row * {key_width} + dim) * {slices} + slice;
      prior = args.past.Read(0, 0, offset) * factor;
    }}
    state[tile] = prior;
    float key = {k_read};
    retrieved = fma(prior, float4(key), retrieved);
  }}
  {retrieved_reduce}
  retrieved = simd_shuffle(retrieved, ushort(value_lane));
  float4 readout = float4(0.0f);
  if (slice < {slices}) {{
    {beta_stmt}
    float4 update = ({v_read} - retrieved) * beta_rate;
    #pragma unroll
    for (int tile = 0; tile < {key_tiles}; ++tile) {{
      int dim = part + tile * {parts};
      int offset = (row * {key_width} + dim) * {slices} + slice;
      float key = {k_read};
      float query = {q_read};
      float4 next = fma(update, float4(key), state[tile]);
      readout = fma(next, float4(query), readout);
      args.present.Write(next, 0, 0, offset);
    }}
  }}
  {readout_reduce}
  float4 result = (part == 0 && slice < {slices}) ? readout * {scale:e}f : float4(0.0f);
  float sg_sq = ucl::SubGroupReduceAdd(dot(result, result));
  if (lane == 0) rms_partials[sg] = sg_sq;
  ucl::SyncThreads<WorkGroup, Local>();
  if (part == 0 && slice < {slices}) {{
    float total = 0.0f;
    for (int s = 0; s < {tiles}; ++s) total += rms_partials[s];
    float rms = sqrt(total / float({value_width}) + ucl::Reinterpret<uint, float>({eps_bits}u));
    float4 rms_s = args.rms_scale.Read(0, 0, slice);
    float4 gated_out;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      float4 normalized = (result / ucl::Init<float4>(rms)) * rms_s;
      {gate_read}
      float4 sigmoid = 1.0f / (1.0f + exp(-gate));
      gated_out = normalized * sigmoid;
    }}
    args.dst.Write(gated_out, head, token_row, slice);
  }}
}}
"#
            );
            return Ok(RecurrentProgram {
                inputs,
                outputs,
                grid: [wg_threads as i32, rows, 1],
                workgroup: Some([wg_threads, 1, 1]),
                source,
            });
        }
        if key_width % TILED_KEY_PARTS == 0 && key_width / TILED_KEY_PARTS <= 16 {
            let parts = TILED_KEY_PARTS;
            let value_slices = 32 / parts;
            let key_tiles = key_width / parts;
            let tiles = (slices + value_slices - 1) / value_slices;
            let reduce = |value: &str| {
                (0..parts.ilog2())
                    .map(|bit| {
                        let shift = value_slices << bit;
                        format!("{value} += ucl::SubGroupShuffleDown({value}, {shift}u);\n")
                    })
                    .collect::<String>()
            };
            let retrieved_reduce = reduce("retrieved");
            let readout_reduce = reduce("readout");
            let workgroups = (tiles + 3) / 4;
            let source = format!(
                r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>() % 32;
  int part = lane / {value_slices};
  int value_lane = lane % {value_slices};
  int slice = (ucl::GetGlobalId<0>() / 32) * {value_slices} + value_lane;
  int row = ucl::GetGlobalId<1>();
  int token_row = row / {state_heads};
  int head = row % {state_heads};
  int key_head = head / {k_repeat};
  int query_head = head / {query_repeat};
  float4 state[{key_tiles}];
  {factor_stmt}
  float4 retrieved = float4(0.0f);
  #pragma unroll
  for (int tile = 0; tile < {key_tiles}; ++tile) {{
    int dim = part + tile * {parts};
    float4 prior = float4(0.0f);
    if (slice < {slices}) {{
      int offset = (row * {key_width} + dim) * {slices} + slice;
      prior = args.past.Read(0, 0, offset) * factor;
    }}
    state[tile] = prior;
    float key = args.k.Read(key_head, token_row, dim / 4)[dim % 4];
    retrieved = fma(prior, float4(key), retrieved);
  }}
  {retrieved_reduce}
  retrieved = simd_shuffle(retrieved, ushort(value_lane));
  float4 readout = float4(0.0f);
  if (slice < {slices}) {{
    {beta_stmt}
    float4 update = ({value_read} - retrieved) * beta_rate;
    #pragma unroll
    for (int tile = 0; tile < {key_tiles}; ++tile) {{
      int dim = part + tile * {parts};
      int offset = (row * {key_width} + dim) * {slices} + slice;
      float key = args.k.Read(key_head, token_row, dim / 4)[dim % 4];
      float query = args.q.Read(query_head, token_row, dim / 4)[dim % 4];
      float4 next = fma(update, float4(key), state[tile]);
      readout = fma(next, float4(query), readout);
      args.present.Write(next, 0, 0, offset);
    }}
  }}
  {readout_reduce}
  if (part == 0 && slice < {slices}) {{
    float4 result = readout * {scale:e}f;
    args.dst.Write(result, head, token_row, slice);
  }}
}}
"#
            );
            return Ok(RecurrentProgram {
                inputs,
                outputs,
                grid: [product(workgroups, group)?, rows, 1],
                workgroup: Some([TILED_STATE_WORKGROUP, 1, 1]),
                source,
            });
        }
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  __local float4 partial[{group}];
  __local float4 delta[{value_slices}];
  int local = ucl::GetLocalId<0>();
  int v_lane = local % {value_slices};
  int part = local / {value_slices};
  int slice = ucl::GetGroupId<0>() * {value_slices} + v_lane;
  int row = ucl::GetGlobalId<1>();
  int token_row = row / {state_heads};
  int head = row % {state_heads};
  int key_head = head / {k_repeat};
  int query_head = head / {query_repeat};
  {factor_stmt}
  float4 retrieved = ucl::Init<float4>(0.0f);
  if (slice < {slices}) {{
    for (int key_dim = part; key_dim < {key_width}; key_dim += {parts}) {{
      int offset = (row * {key_width} + key_dim) * {slices} + slice;
      float4 prior = args.past.Read(0, 0, offset) * factor;
      float key = args.k.Read(key_head, token_row, key_dim / 4)[key_dim % 4];
      retrieved += prior * key;
    }}
  }}
  partial[local] = retrieved;
  ucl::SyncThreads<WorkGroup, Local>();
  if (part == 0 && slice < {slices}) {{
    for (int i = 1; i < {parts}; ++i) retrieved += partial[i * {value_slices} + v_lane];
    {beta_stmt}
    delta[v_lane] = ({value_read} - retrieved) * beta_rate;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  float4 readout = ucl::Init<float4>(0.0f);
  if (slice < {slices}) {{
    float4 update = delta[v_lane];
    for (int key_dim = part; key_dim < {key_width}; key_dim += {parts}) {{
      int offset = (row * {key_width} + key_dim) * {slices} + slice;
      float4 state = args.past.Read(0, 0, offset) * factor;
      float key = args.k.Read(key_head, token_row, key_dim / 4)[key_dim % 4];
      float query = args.q.Read(query_head, token_row, key_dim / 4)[key_dim % 4];
      state += update * key;
      readout += state * query;
      args.present.Write(state, 0, 0, offset);
    }}
  }}
  partial[local] = readout;
  ucl::SyncThreads<WorkGroup, Local>();
  if (part == 0 && slice < {slices}) {{
    for (int i = 1; i < {parts}; ++i) readout += partial[i * {value_slices} + v_lane];
    float4 result = readout * {scale:e}f;
    args.dst.Write(result, head, token_row, slice);
  }}
}}
"#
        );
        let tiles = 1 + (slices - 1) / value_slices;
        return Ok(RecurrentProgram {
            inputs,
            outputs,
            grid: [product(tiles, group)?, rows, 1],
            workgroup: Some([TILED_STATE_WORKGROUP, 1, 1]),
            source,
        });
    } else if prefill_simd_sum {
        // High-occupancy simd_sum prefill kernel for key_width == 128:
        // each simdgroup (32 lanes) covers all 128 key dimensions via coalesced
        // float4 loads (k4, q4) and owns 1 value slice (4 channels) in 16
        // state registers with zero threadgroup barriers. Uses flat_state so
        // past/present recurrent states stay zero-copy on Metal.
        let sgs_per_wg = 2i32;
        let group = sgs_per_wg * 32;
        let workgroups = (slices + sgs_per_wg - 1) / sgs_per_wg;
        let beta_head_str = if beta == 2 { beta_head.as_str() } else { "0" };
        let beta_read = read_gate("beta", beta_head_str, beta_storage);
        let decay_read = read_gate("decay", &decay_head, decay_storage);
        let (decay_prelude, factor_stmt) = if gates.decay_softplus {
            let decay_param_idx = decay_storage.and_then(|s| s.transpose).map_or_else(
                || decay_head.clone(),
                |[groups, channels]| {
                    format!(
                        "((({decay_head}) % {groups}) * {channels} + ({decay_head}) / {groups})"
                    )
                },
            );
            (
                format!(
                    r#"
  int decay_pidx = {decay_param_idx};
  float dt_bias_val = args.dt_bias.Read(0, 0, decay_pidx / 4)[decay_pidx % 4];
  float decay_mult_val = args.decay_multiplier.Read(0, 0, decay_pidx / 4)[decay_pidx % 4];"#
                ),
                format!(
                    r#"
    float alpha = ({decay_read}) + dt_bias_val;
    float tail = exp(-abs(alpha));
    float correction = tail < 0.0001f ? tail * (1.0f - 0.5f * tail) : log(1.0f + tail);
    float factor = exp((max(alpha, 0.0f) + correction) * decay_mult_val);"#
                ),
            )
        } else {
            (
                String::new(),
                format!("    float factor = exp({decay_read});"),
            )
        };
        let beta_stmt = if gates.beta_sigmoid {
            format!(
                r#"
    float raw_beta = {beta_read};
    float beta_exp = exp(-abs(raw_beta));
    float beta_rate = raw_beta >= 0.0f ? 1.0f / (1.0f + beta_exp) : beta_exp / (1.0f + beta_exp);"#
            )
        } else {
            format!("    float beta_rate = {beta_read};")
        };
        let load_past = if past {
            format!(
                r#"
  int st_base = (row * 128 + lane * 4) * {slices} + slice;
  float4 p0 = args.past.Read(0, 0, st_base);
  float4 p1 = args.past.Read(0, 0, st_base + {slices});
  float4 p2 = args.past.Read(0, 0, st_base + 2 * {slices});
  float4 p3 = args.past.Read(0, 0, st_base + 3 * {slices});
  float4 st0 = float4(p0.x, p1.x, p2.x, p3.x);
  float4 st1 = float4(p0.y, p1.y, p2.y, p3.y);
  float4 st2 = float4(p0.z, p1.z, p2.z, p3.z);
  float4 st3 = float4(p0.w, p1.w, p2.w, p3.w);"#
            )
        } else {
            r#"
  float4 st0 = float4(0.0f);
  float4 st1 = float4(0.0f);
  float4 st2 = float4(0.0f);
  float4 st3 = float4(0.0f);"#
                .to_owned()
        };
        let store_present = if present {
            format!(
                r#"
  int st_out_base = (row * 128 + lane * 4) * {slices} + slice;
  float4 w0 = float4(st0.x, st1.x, st2.x, st3.x);
  float4 w1 = float4(st0.y, st1.y, st2.y, st3.y);
  float4 w2 = float4(st0.z, st1.z, st2.z, st3.z);
  float4 w3 = float4(st0.w, st1.w, st2.w, st3.w);
  args.present.Write(w0, 0, 0, st_out_base);
  args.present.Write(w1, 0, 0, st_out_base + {slices});
  args.present.Write(w2, 0, 0, st_out_base + 2 * {slices});
  args.present.Write(w3, 0, 0, st_out_base + 3 * {slices});"#
            )
        } else {
            String::new()
        };
        let valid_tokens_active = valid_tokens && sequence > 1;
        if valid_tokens_active {
            inputs.push(port(c"valid_tokens", [1, 1, 1, 2], None));
        }
        let valid_len_decl = if valid_tokens_active {
            format!("  int valid_len = clamp(args.valid_tokens.Read(0, 0, 0).x, 0, {sequence});")
        } else {
            format!("  int valid_len = {sequence};")
        };
        let write_history = if trajectory {
            format!(
                r#"
    {{
      int hbase = ((token_row * {state_heads} + head) * 128 + lane * 4) * {slices} + slice;
      args.history.Write(float4(st0.x, st1.x, st2.x, st3.x), 0, 0, hbase);
      args.history.Write(float4(st0.y, st1.y, st2.y, st3.y), 0, 0, hbase + {slices});
      args.history.Write(float4(st0.z, st1.z, st2.z, st3.z), 0, 0, hbase + 2 * {slices});
      args.history.Write(float4(st0.w, st1.w, st2.w, st3.w), 0, 0, hbase + 3 * {slices});
    }}"#
            )
        } else {
            String::new()
        };
        let zero_pad_tail = if valid_tokens_active {
            // Standard ONNX zeroed decay/beta freezes state for `time >= valid_len`
            // while still computing readouts against that frozen state.
            format!(
                r#"
  for (int time = valid_len; time < {sequence}; ++time) {{
    int token_row = batch_index * {sequence} + time;
    float4 q4 = args.q.Read(query_head, token_row, lane);
    float4 y = float4(
      simd_sum(dot(st0, q4)),
      simd_sum(dot(st1, q4)),
      simd_sum(dot(st2, q4)),
      simd_sum(dot(st3, q4))
    );
    if (lane == 0) {{
      args.dst.Write(y * {scale:e}f, head, token_row, slice);
    }}{write_history}
  }}"#
            )
        } else {
            String::new()
        };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  int local_id = ucl::GetLocalId<0>();
  int sg = local_id >> 5;
  int lane = local_id & 31;
  int slice = ucl::GetGroupId<0>() * {sgs_per_wg} + sg;
  if (slice >= {slices}) return;
  int row = ucl::GetGlobalId<1>();
  int batch_index = row / {state_heads};
  int head = row % {state_heads};
  int key_head = head / {k_repeat};
  int query_head = head / {query_repeat};
{valid_len_decl}
{decay_prelude}
{load_past}
  for (int time = 0; time < valid_len; ++time) {{
    int token_row = batch_index * {sequence} + time;
    {factor_stmt}
    {beta_stmt}
    float4 k4 = args.k.Read(key_head, token_row, lane);
    float4 q4 = args.q.Read(query_head, token_row, lane);
    st0 *= factor;
    st1 *= factor;
    st2 *= factor;
    st3 *= factor;
    float4 sk = float4(
      simd_sum(dot(st0, k4)),
      simd_sum(dot(st1, k4)),
      simd_sum(dot(st2, k4)),
      simd_sum(dot(st3, k4))
    );
    float4 upd = ({value_read} - sk) * beta_rate;
    st0 = fma(k4, float4(upd.x), st0);
    st1 = fma(k4, float4(upd.y), st1);
    st2 = fma(k4, float4(upd.z), st2);
    st3 = fma(k4, float4(upd.w), st3);
    float4 y = float4(
      simd_sum(dot(st0, q4)),
      simd_sum(dot(st1, q4)),
      simd_sum(dot(st2, q4)),
      simd_sum(dot(st3, q4))
    );
    if (lane == 0) {{
      float4 res = y * {scale:e}f;
      args.dst.Write(res, head, token_row, slice);
    }}{write_history}
  }}{zero_pad_tail}
{store_present}
}}
"#
        );
        return Ok(RecurrentProgram {
            inputs,
            outputs,
            grid: [product(workgroups, group)?, rows, 1],
            workgroup: Some([group as u32, 1, 1]),
            source,
        });
    } else if tiled_state
        && sequence > 1
        && window == 0
        && !trajectory
        && !flat_value
        && activation.is_none()
        && state_format.is_none()
        && decay == 1
        && beta != 0
        && query_group == 1
        && key_width % TILED_KEY_PARTS == 0
        && key_width / TILED_KEY_PARTS <= 16
        && slices >= TILED_VALUE_SLICES
        && fused_gated_rms.is_none()
        && fused_conv.is_none()
    {
        // Multi-token prefill tiled-state kernel: split key_width across 16
        // lanes per value slice so each lane keeps `key_width / 16` (8) float4
        // state entries in registers across the entire sequence with zero
        // thread-local stack spill and 16x higher parallelism than the scalar
        // `float4 state[key_width]` path.
        let parts = TILED_KEY_PARTS;
        let value_slices = 32 / parts;
        let key_tiles = key_width / parts;
        let tiles = (slices + value_slices - 1) / value_slices;
        let group = TILED_STATE_WORKGROUP as i32;
        let workgroups = (tiles + 3) / 4;
        let reduce = |value: &str| {
            (0..parts.ilog2())
                .map(|bit| {
                    let shift = value_slices << bit;
                    format!("{value} += ucl::SubGroupShuffleDown({value}, {shift}u);\n")
                })
                .collect::<String>()
        };
        let retrieved_reduce = reduce("retrieved");
        let readout_reduce = reduce("readout");
        let beta_head_str = if beta == 2 { beta_head.as_str() } else { "0" };
        let beta_read = read_gate("beta", beta_head_str, beta_storage);
        let decay_read = read_gate("decay", &decay_head, decay_storage);
        let factor_stmt = if gates.decay_softplus {
            format!(
                r#"
    int decay_index = {decay_head};
    float alpha = args.decay.Read(decay_index, token_row, 0).x + args.dt_bias.Read(decay_index, 0, 0).x;
    float tail = exp(-abs(alpha));
    float correction = tail < 0.0001f ? tail * (1.0f - 0.5f * tail) : log(1.0f + tail);
    float log_decay = (max(alpha, 0.0f) + correction) * args.decay_multiplier.Read(decay_index, 0, 0).x;
    float factor = exp(log_decay);"#
            )
        } else {
            format!("    float factor = exp({decay_read});")
        };
        let beta_stmt = if gates.beta_sigmoid {
            format!(
                r#"
    float raw_beta = {beta_read};
    float beta_exp = exp(-abs(raw_beta));
    float beta_rate = raw_beta >= 0.0f ? 1.0f / (1.0f + beta_exp) : beta_exp / (1.0f + beta_exp);"#
            )
        } else {
            format!("    float beta_rate = {beta_read};")
        };
        let load_past = if past {
            "state[tile] = (slice < slices) ? args.past.Read(dim, row, slice) : float4(0.0f);"
        } else {
            "state[tile] = float4(0.0f);"
        };
        let store_present = if present {
            format!(
                r#"
  if (slice < {slices}) {{
    #pragma unroll
    for (int tile = 0; tile < {key_tiles}; ++tile) {{
      int dim = part + tile * {parts};
      float4 st_out = state[tile];
      args.present.Write(st_out, dim, row, slice);
    }}
  }}"#
            )
        } else {
            String::new()
        };
        let valid_tokens_active = valid_tokens && sequence > 1;
        if valid_tokens_active {
            inputs.push(port(c"valid_tokens", [1, 1, 1, 2], None));
        }
        let valid_len_decl = if valid_tokens_active {
            format!("  int valid_len = clamp(args.valid_tokens.Read(0, 0, 0).x, 0, {sequence});")
        } else {
            format!("  int valid_len = {sequence};")
        };
        let zero_pad_tail = if valid_tokens_active {
            format!(
                r#"
  for (int time = valid_len; time < {sequence}; ++time) {{
    int token_row = batch_index * {sequence} + time;
    float4 readout = float4(0.0f);
    if (slice < {slices}) {{
      #pragma unroll
      for (int tile = 0; tile < {key_tiles}; ++tile) {{
        int dim = part + tile * {parts};
        float query = args.q.Read(query_head, token_row, dim / 4)[dim % 4];
        readout = fma(state[tile], float4(query), readout);
      }}
    }}
    {readout_reduce}
    if (part == 0 && slice < {slices}) {{
      args.dst.Write(readout * {scale:e}f, head, token_row, slice);
    }}
  }}"#
            )
        } else {
            String::new()
        };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  const int slices = {slices};
  int lane = ucl::GetLocalId<0>() % 32;
  int part = lane / {value_slices};
  int value_lane = lane % {value_slices};
  int slice = (ucl::GetGlobalId<0>() / 32) * {value_slices} + value_lane;
  int row = ucl::GetGlobalId<1>();
  int batch_index = row / {state_heads};
  int head = row % {state_heads};
  int key_head = head / {k_repeat};
  int query_head = head / {query_repeat};
{valid_len_decl}
  float4 state[{key_tiles}];
  #pragma unroll
  for (int tile = 0; tile < {key_tiles}; ++tile) {{
    int dim = part + tile * {parts};
    {load_past}
  }}
  for (int time = 0; time < valid_len; ++time) {{
    int token_row = batch_index * {sequence} + time;
    {factor_stmt}
    float k_val[{key_tiles}];
    float4 retrieved = float4(0.0f);
    #pragma unroll
    for (int tile = 0; tile < {key_tiles}; ++tile) {{
      int dim = part + tile * {parts};
      float4 prior = state[tile] * factor;
      state[tile] = prior;
      float key = args.k.Read(key_head, token_row, dim / 4)[dim % 4];
      k_val[tile] = key;
      retrieved = fma(prior, float4(key), retrieved);
    }}
    {retrieved_reduce}
    retrieved = simd_shuffle(retrieved, ushort(value_lane));
    float4 readout = float4(0.0f);
    if (slice < {slices}) {{
      {beta_stmt}
      float4 update = ({value_read} - retrieved) * beta_rate;
      #pragma unroll
      for (int tile = 0; tile < {key_tiles}; ++tile) {{
        int dim = part + tile * {parts};
        float query = args.q.Read(query_head, token_row, dim / 4)[dim % 4];
        float4 next = fma(update, float4(k_val[tile]), state[tile]);
        state[tile] = next;
        readout = fma(next, float4(query), readout);
      }}
    }}
    {readout_reduce}
    if (part == 0 && slice < {slices}) {{
      float4 result = readout * {scale:e}f;
      args.dst.Write(result, head, token_row, slice);
    }}
  }}{zero_pad_tail}
  {store_present}
}}
"#
        );
        return Ok(RecurrentProgram {
            inputs,
            outputs,
            grid: [product(workgroups, group)?, rows, 1],
            workgroup: Some([TILED_STATE_WORKGROUP, 1, 1]),
            source,
        });
    }
    if fused_gated_rms.is_some() || fused_conv.is_some() {
        return Err(error(
            "fused GatedRms/CausalConv requires the tiled single-step LinearAttention path",
        ));
    }
    if valid_tokens_active {
        inputs.push(port(c"valid_tokens", [1, 1, 1, 2], None));
    }
    source.push_str(&format!("    float4 delta = {value_read};\n"));
    let decay_state = match decay {
        1 => "      state[key_dim] = state[key_dim] * factor;\n".into(),
        2 => format!(
            "      float g = args.decay.Read({decay_head}, token_row, key_dim / 4)[key_dim % 4];\n      state[key_dim] = state[key_dim] * exp(g);\n"
        ),
        _ => String::new(),
    };
    let reuse_qk = flat_state && key_width % 4 == 0 && query_group == 1;
    let key_loop = if reuse_qk {
        "    for (int key_slice = 0; key_slice < key_width / 4; ++key_slice) {\n      float4 k4 = args.k.Read(key_head, token_row, key_slice);\n"
    } else {
        "    for (int key_dim = 0; key_dim < key_width; ++key_dim) {\n"
    };
    let inner_loop = "      for (int lane = 0; lane < 4; ++lane) {\n        int key_dim = key_slice * 4 + lane;\n";
    let key_component = if reuse_qk {
        "k4[lane]"
    } else {
        "args.k.Read(key_head, token_row, key_dim / 4)[key_dim % 4]"
    };
    if beta != 0 {
        source.push_str("    float4 retrieved = ucl::Init<float4>(0.0f);\n");
        source.push_str(key_loop);
        if reuse_qk {
            source.push_str(inner_loop);
        }
        source.push_str(&format!(
            "{decay_state}      retrieved += state[key_dim] * {key_component};\n"
        ));
        if reuse_qk {
            source.push_str("      }\n");
        }
        source.push_str("    }\n");
        let beta_head = if beta == 2 { beta_head.as_str() } else { "0" };
        let read = read_gate("beta", beta_head, beta_storage);
        source.push_str(&format!("    float rate = {read};\n"));
        if gates.beta_sigmoid {
            source.push_str(
                "    float beta_exp = exp(-abs(rate));\n    rate = rate >= 0.0f ? 1.0f / (1.0f + beta_exp) : beta_exp / (1.0f + beta_exp);\n",
            );
        }
        source.push_str("    delta = (delta - retrieved) * rate;\n");
    }
    let write_each_step = window == 0 && present && query_group == 1 && !valid_tokens_active;
    if query_group == 1 {
        source.push_str(
            "    int query_head = head / query_repeat;\n    float4 readout = ucl::Init<float4>(0.0f);\n",
        );
    }
    source.push_str(key_loop);
    if reuse_qk {
        source.push_str("      float4 q4 = args.q.Read(query_head, token_row, key_slice);\n");
        source.push_str(inner_loop);
    }
    if beta == 0 {
        source.push_str(&decay_state);
    }
    source.push_str(&format!(
        "      state[key_dim] += delta * {key_component};\n"
    ));
    if query_group == 1 {
        let query_component = if reuse_qk {
            "q4[lane]"
        } else {
            "args.q.Read(query_head, token_row, key_dim / 4)[key_dim % 4]"
        };
        source.push_str(&format!(
            "      readout += state[key_dim] * {query_component};\n"
        ));
    }
    if write_each_step {
        source.push_str(if flat_state {
            "      args.present.Write(state[key_dim], 0, 0, (row * key_width + key_dim) * args.dst.Slices() + slice);\n"
        } else {
            "      if (time == valid_len - 1) args.present.Write(state[key_dim], key_dim, row, slice);\n"
        });
    }
    if reuse_qk {
        source.push_str("      }\n");
    }
    source.push_str("    }\n");
    if query_group == 1 {
        source.push_str(
            "    float4 scaled = readout * scale;\n    args.dst.Write(scaled, head, token_row, slice);\n",
        );
    } else {
        source.push_str(
            r#"
    for (int group = 0; group < query_group; ++group) {
      int output_head = head * query_group + group;
      int query_head = output_head / query_repeat;
      float4 readout = ucl::Init<float4>(0.0f);
      for (int key_dim = 0; key_dim < key_width; ++key_dim) {
        float query = args.q.Read(query_head, token_row, key_dim / 4)[key_dim % 4];
        readout += state[key_dim] * query;
      }
      float4 scaled = readout * scale;
      args.dst.Write(scaled, output_head, token_row, slice);
    }
"#,
        );
    }
    if trajectory {
        source.push_str(
            r#"
    for (int key_dim = 0; key_dim < key_width; ++key_dim) {
      args.history.Write(state[key_dim], key_dim, token_row * state_heads + head, slice);
    }
"#,
        );
    }
    if window > 0 && present {
        source.push_str(
            r#"
    int slot = time + window - sequence;
    if (slot >= 0) {
      for (int key_dim = 0; key_dim < key_width; ++key_dim) {
        args.present.Write(state[key_dim], key_dim, slot * batch_count * state_heads + row, slice);
      }
    }
"#,
        );
    }
    source.push_str("  }\n");
    if valid_tokens_active {
        let tail_history = if trajectory {
            r#"    for (int key_dim = 0; key_dim < key_width; ++key_dim) {
      args.history.Write(state[key_dim], key_dim, token_row * state_heads + head, slice);
    }
"#
        } else {
            ""
        };
        if query_group == 1 {
            source.push_str(&format!(
                r#"  for (int time = valid_len; time < sequence; ++time) {{
    int token_row = batch_index * sequence + time;
    int query_head = head / query_repeat;
    float4 readout = ucl::Init<float4>(0.0f);
    for (int key_dim = 0; key_dim < key_width; ++key_dim) {{
      float query = args.q.Read(query_head, token_row, key_dim / 4)[key_dim % 4];
      readout += state[key_dim] * query;
    }}
    args.dst.Write(readout * scale, head, token_row, slice);
{tail_history}  }}
"#
            ));
        } else {
            source.push_str(&format!(
                r#"  for (int time = valid_len; time < sequence; ++time) {{
    int token_row = batch_index * sequence + time;
    for (int group = 0; group < query_group; ++group) {{
      int output_head = head * query_group + group;
      int query_head = output_head / query_repeat;
      float4 readout = ucl::Init<float4>(0.0f);
      for (int key_dim = 0; key_dim < key_width; ++key_dim) {{
        float query = args.q.Read(query_head, token_row, key_dim / 4)[key_dim % 4];
        readout += state[key_dim] * query;
      }}
      args.dst.Write(readout * scale, output_head, token_row, slice);
    }}
{tail_history}  }}
"#
            ));
        }
    }
    if present && window == 0 && !write_each_step {
        let write = if flat_state {
            "args.present.Write(state[key_dim], 0, 0, (row * key_width + key_dim) * args.dst.Slices() + slice);"
        } else {
            "args.present.Write(state[key_dim], key_dim, row, slice);"
        };
        source.push_str(&format!(
            r#"
  for (int key_dim = 0; key_dim < key_width; ++key_dim) {{
    {write}
  }}
"#,
        ));
    }
    source.push_str("}\n");
    Ok(RecurrentProgram {
        inputs,
        outputs,
        grid: [rows, slices, 1],
        workgroup: None,
        source,
    })
}

fn projection_view_shader(offset: usize) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int head = ucl::GetGlobalId<0>();
  int token = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (head >= args.output.Width() || token >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  float4 values = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int channel = slice * 4 + lane;
    if (channel < args.output.Channels()) {{
      int index = {offset} + head * args.output.Channels() + channel;
      values[lane] = args.projected.Read(token, 0, index / 4)[index % 4];
    }}
  }}
  args.output.Write(values, head, token, slice);
}}
"#
    )
}

fn projected_history_shader(sequence: i32, channels: usize, history: i32) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  float4 values = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int row = index / {history};
    int position = {sequence} + index % {history};
    if (position >= {history}) {{
      int batch = row / {channels};
      int feature = row % {channels};
      int token = batch * {sequence} + (position - {history});
      values[lane] = args.projected.Read(token, 0, feature / 4)[feature % 4];
    }} else {{
      int past_index = row * {history} + position;
      values[lane] = args.past.Read(0, 0, past_index / 4)[past_index % 4];
    }}
  }}
  args.output.Write(values, 0, 0, slice);
}}
"#
    )
}

fn convolution_fanout(
    widths: [usize; 3],
    sequence: i32,
    convolution: Option<QkvConvolution>,
    projected: bool,
) -> String {
    let total: usize = widths.iter().sum();
    let mut source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int head = ucl::GetGlobalId<0>();
  int token = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  int row = token / {sequence};
  int time = token % {sequence};
"#,
    );
    let load = if let Some(conv) = convolution {
        let QkvConvolution {
            taps,
            dilation,
            history,
            silu,
            token_major,
        } = conv;
        let activate = if silu {
            "sum / (1.0f + exp(-sum))"
        } else {
            "sum"
        };
        let read_current = if projected {
            format!(
                "int time = row * {sequence} + (position - {history}); value = args.convolution.Read(time, 0, feature / 4)[feature % 4];"
            )
        } else {
            let input_index = if token_major {
                format!("(row * {sequence} + (position - {history})) * {total} + feature")
            } else {
                format!("(row * {total} + feature) * {sequence} + (position - {history})")
            };
            format!(
                "int x_index = {input_index}; value = args.convolution.Read(0, 0, x_index / 4)[x_index % 4];"
            )
        };
        format!(
            r#"
        float sum = 0.0f;
        for (int tap = 0; tap < {taps}; ++tap) {{
          int position = time + tap * {dilation};
          float value;
          if (position >= {history}) {{
            {read_current}
          }} else {{
            int h_index = (row * {total} + feature) * {history} + position;
            value = args.history.Read(0, 0, h_index / 4)[h_index % 4];
          }}
          int w_index = feature * {taps} + tap;
          sum += value * args.weights.Read(0, 0, w_index / 4)[w_index % 4];
        }}
        values[lane] = {activate};
"#
        )
    } else {
        format!(
            r#"
        int index = (row * {total} + feature) * {sequence} + time;
        values[lane] = args.convolution.Read(0, 0, index / 4)[index % 4];
"#
        )
    };
    let mut offset = 0;
    for (name, width) in ["q", "k", "v"].into_iter().zip(widths) {
        source.push_str(&format!(
            r#"
  if (head < args.{name}.Width() && token < args.{name}.Height() && slice < args.{name}.Slices()) {{
    float4 values = ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {{
      int channel = slice * 4 + lane;
      if (channel < args.{name}.Channels()) {{
        int feature = {offset} + head * args.{name}.Channels() + channel;
{load}
      }}
    }}
    args.{name}.Write(values, head, token, slice);
  }}
"#,
        ));
        offset += width;
    }
    source.push_str("}\n");
    source
}

fn l2_shader(epsilon: f32) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int head = ucl::GetGlobalId<0>();
  int token = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (head >= args.output.Width() || token >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  float sum = 0.0f;
  for (int packed_word = 0; packed_word < args.output.Slices(); ++packed_word) {{
    float4 x = args.input.Read(head, token, packed_word);
    for (int lane = 0; lane < 4; ++lane) {{
      if (packed_word * 4 + lane < args.output.Channels()) sum += x[lane] * x[lane];
    }}
  }}
  float norm = sqrt(sum + {epsilon:e}f);
  float4 normalized = args.input.Read(head, token, slice) / norm;
  args.output.Write(normalized, head, token, slice);
}}
"#
    )
}

fn readout_shader(
    Readout {
        epsilon,
        sigmoid,
        head_group,
        gate_input_group,
    }: Readout,
) -> String {
    let output_head = if head_group == 1 {
        "head".into()
    } else {
        format!(
            "(head % {head_group}) * (args.output.Width() / {head_group}) + head / {head_group}"
        )
    };
    let gate_head = match gate_input_group {
        None | Some(1) => "head".into(),
        Some(group) => format!("(head % {group}) * (args.gate.Width() / {group}) + head / {group}"),
    };
    let apply = if sigmoid { "sigmoid" } else { "sigmoid * gate" };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int head = ucl::GetGlobalId<0>();
  int token = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (head >= args.output.Width() || token >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  float squares = 0.0f;
  for (int channel = 0; channel < args.output.Channels(); ++channel) {{
    float value = args.readout.Read(head, token, channel / 4)[channel % 4];
    squares += value * value;
  }}
  float rms = sqrt(squares / ucl::Convert<float>(args.output.Channels()) + {epsilon:e}f);
  float4 y = args.readout.Read(head, token, slice) / rms;
  float4 scale = args.scale.Read(0, 0, slice);
  float4 g = args.gate.Read({gate_head}, token, slice);
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    float gate = g[lane];
    float e = exp(-abs(gate));
    float sigmoid = gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    float activated = {apply};
    if (!{sigmoid} && ucl::Reinterpret<float, uint>(gate) == 0xff800000u) activated = 0.0f;
    result[lane] = y[lane] * scale[lane] * activated;
  }}
  args.output.Write(result, {output_head}, token, slice);
}}
"#
    )
}
