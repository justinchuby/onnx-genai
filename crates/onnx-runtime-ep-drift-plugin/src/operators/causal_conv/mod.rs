use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape, causal_conv_with_state::Dilation};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

const OP: &str = "CausalConvWithState";

mod shader;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.op_type == OP
        && ((node.is_default_domain() && opset >= 27)
            || (node.domain == "com.microsoft" && opset >= 1))
}

// The fused plugin ABI treats opset 29 dilation as a standalone graph rule.
// Claim it explicitly when the graph carries both concrete output descriptors.
pub(super) fn claims_dilated(node: &Node, graph: &onnx_runtime_ir::Graph) -> bool {
    let opset = graph.effective_opset(node).unwrap_or(0);
    if !node.is_default_domain() || opset < 29 || !matches(node, opset) {
        return false;
    }
    let Ok(spec) = Spec::parse(node, opset) else {
        return false;
    };
    let shapes: Vec<_> = node
        .inputs
        .iter()
        .map(|slot| {
            slot.and_then(|id| graph.value(id).tensor_shape().cloned())
                .unwrap_or_default()
        })
        .collect();
    let dtypes: Vec<_> = node
        .inputs
        .iter()
        .map(|slot| {
            slot.and_then(|id| graph.value(id).tensor_dtype())
                .unwrap_or(DataType::Undefined)
        })
        .collect();
    if spec.validate(&shapes, &dtypes).is_err() {
        return false;
    }
    let static_shape = |slot: usize| {
        shapes
            .get(slot)
            .and_then(|shape| onnx_runtime_ir::as_static_shape(shape))
    };
    let (Some(x), Some(w)) = (static_shape(0), static_shape(1)) else {
        return false;
    };
    let Ok([batch, channels, _, _, history, _]) = spec.geometry(
        &x,
        &w,
        static_shape(2).as_deref(),
        static_shape(3).as_deref(),
    ) else {
        return false;
    };
    node.outputs
        .iter()
        .zip([x, vec![batch, channels, history]])
        .all(|(slot, expected)| {
            slot.is_some_and(|id| {
                let value = graph.value(id);
                value.tensor_dtype() == dtypes.first().copied()
                    && value
                        .tensor_shape()
                        .and_then(|shape| onnx_runtime_ir::as_static_shape(shape))
                        == Some(expected)
            })
        })
}

fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {OP}: {detail}"))
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 => Some(1),
        DataType::BFloat16 => Some(2),
        _ => None,
    }
}

#[derive(Clone, Copy)]
pub(super) struct Spec {
    dilation: Dilation,
    standard: bool,
    pub(crate) silu: bool,
    bias: bool,
    past: bool,
    pub(crate) present: bool,
}

// A 32-lane SIMD group reduces one vector-aligned head without shared memory.
pub(crate) const NORMALIZATION_HEAD_WIDTH: i32 = 4 * 32;
pub(crate) const NORMALIZATION_WORKGROUP: u32 = 128;

impl Spec {
    pub(super) fn parse(node: &Node, opset: u64) -> Result<Self> {
        let standard = node.is_default_domain();
        let present = node.outputs.get(1).is_some_and(Option::is_some);
        if !matches(node, opset)
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_), optional @ ..] if optional.len() <= 2)
            || !matches!(node.outputs.as_slice(), [Some(_), optional @ ..] if optional.len() <= 1)
            || (standard && !present)
        {
            return Err(error(
                "bind x and depthwise weight, optional bias and past_state, and y plus present_state for standard ONNX",
            ));
        }
        for (key, value) in &node.attributes {
            match key.as_str() {
                "activation" if matches!(value.as_str(), Some("none" | "silu" | "swish")) => {}
                "ndim" if value.as_int() == Some(1) => {}
                "dilation" => {}
                _ => {
                    return Err(error(format_args!(
                        "invalid or unsupported attribute {key}={value:?}; use ndim=1 and activation none, silu, or swish"
                    )));
                }
            }
        }
        Ok(Self {
            dilation: Dilation::parse(node, opset).map_err(error)?,
            standard,
            silu: matches!(
                node.attr("activation").and_then(|a| a.as_str()),
                Some("silu" | "swish")
            ),
            bias: node.inputs.get(2).is_some_and(Option::is_some),
            past: node.inputs.get(3).is_some_and(Option::is_some),
            present,
        })
    }

    pub(super) fn validate(&self, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
        let dtype = dtypes.first().copied().unwrap_or(DataType::Undefined);
        if storage(dtype).is_none() {
            return Err(error(format_args!(
                "bind matching FP32, FP16 or BF16 tensors, got x type {dtype:?}"
            )));
        }
        for (slot, rank, present) in [
            (0, 3, true),
            (1, 3, true),
            (2, 1, self.bias),
            (3, 3, self.past),
        ] {
            if present
                && (dtypes.get(slot) != Some(&dtype)
                    || shapes.get(slot).is_none_or(|shape| shape.len() != rank))
            {
                return Err(error(format_args!(
                    "input slot {slot} must have rank {rank} and match x type {dtype:?}"
                )));
            }
        }
        let known = |slot: usize| {
            shapes
                .get(slot)
                .and_then(|shape| onnx_runtime_ir::as_static_shape(shape))
        };
        if let (Some(x), Some(w)) = (known(0), known(1)) {
            self.geometry(&x, &w, known(2).as_deref(), known(3).as_deref())?;
        }
        Ok(())
    }

    pub(crate) fn geometry(
        &self,
        x: &[usize],
        w: &[usize],
        bias: Option<&[usize]>,
        past: Option<&[usize]>,
    ) -> Result<[usize; 6]> {
        let &[batch, channels, length] = x else {
            return Err(error(format_args!("x must have shape [B,C,L], got {x:?}")));
        };
        let &[out, 1, kernel] = w else {
            return Err(error(format_args!(
                "weight must have shape [C,1,K], got {w:?}"
            )));
        };
        let history = self.dilation.history_usize(kernel).map_err(error)?;
        if out != channels
            || (self.bias && bias.is_some_and(|shape| shape != [channels]))
            || (self.past && past.is_some_and(|shape| shape != [batch, channels, history]))
        {
            return Err(error(format_args!(
                "bind weight [C,1,K], bias [{channels}] and past_state [{batch},{channels},{history}]; got {w:?}, {bias:?}, {past:?}"
            )));
        }
        let limit = (i32::MAX - 3) as usize;
        let dilation = if kernel == 1 {
            1
        } else {
            self.dilation.value() as usize
        };
        if [batch, channels, length, kernel, history, dilation]
            .iter()
            .any(|&n| n > limit)
            || length.checked_add(history).is_none_or(|n| n > limit)
            || [
                [batch, channels, length],
                [batch, channels, history],
                [1, channels, kernel],
            ]
            .iter()
            .any(|dims| onnx_runtime_ir::checked_numel(dims).is_none_or(|n| n > limit))
        {
            return Err(error(
                "input, output, or history geometry exceeds signed GPU index capacity; reduce chunk or dilation size",
            ));
        }
        Ok([batch, channels, length, kernel, history, dilation])
    }

    /// Append convolution and its raw-sample state update to an enclosing graph.
    pub(crate) fn supports_single_token_prefix(&self, taps: usize) -> bool {
        !self.present
            || self
                .dilation
                .history_usize(taps)
                .is_ok_and(|history| history > 1)
    }

    pub(crate) fn emit_graph(
        &self,
        builder: &mut crate::drift::builder::Builder,
        inputs: &[Option<crate::drift::builder::Value>],
        shapes: &[Vec<usize>],
        parts: Option<[[i32; 2]; 3]>,
        x_is_prefix: bool,
        part_norms: Option<[u32; 2]>,
    ) -> Result<Vec<crate::drift::builder::Value>> {
        use crate::drift::builder::{Scalar, Tensor};

        let [Some(x), Some(weight), ..] = inputs else {
            return Err(error("whole-graph convolution requires x and weight"));
        };
        let bias = inputs.get(2).and_then(Option::as_ref);
        let past = inputs.get(3).and_then(Option::as_ref);
        let [batch, channels, length, taps, history, dilation] = self
            .geometry(
                &shapes[0],
                &shapes[1],
                bias.map(|_| shapes[2].as_slice()),
                past.map(|_| shapes[3].as_slice()),
            )?
            .map(|n| n as i32);
        if batch == 0 || channels == 0 || length == 0 || (self.present && history == 0) {
            return Err(error(
                "whole-graph convolution requires positive tensor extents",
            ));
        }
        if let Some(parts) = parts
            && (batch != 1
                || length != 1
                || parts
                    .iter()
                    .map(|[columns, width]| columns * width)
                    .sum::<i32>()
                    != channels
                || parts
                    .iter()
                    .any(|&[columns, width]| columns <= 0 || width <= 0 || width % 4 != 0))
        {
            return Err(error(
                "convolution output parts must cover one aligned channel row",
            ));
        }
        if part_norms.is_some()
            && !parts.is_some_and(|[[_, q], [_, k], _]| {
                q == NORMALIZATION_HEAD_WIDTH && k == NORMALIZATION_HEAD_WIDTH
            })
        {
            return Err(error(
                "convolution L2 normalization requires one SIMD group per head",
            ));
        }
        let flat = |count| [1, 1, 1, count];
        let count = batch * channels * length;
        let flat_x = if x_is_prefix {
            let [1, 1, 1, extent] = x.shape() else {
                return Err(error("convolution prefix requires a flat input row"));
            };
            if batch != 1
                || length != 1
                || extent < count
                || !self.supports_single_token_prefix(taps as usize)
            {
                return Err(error("convolution prefix does not fit the input geometry"));
            }
            x.clone()
        } else {
            builder.reshape(x, flat(count))?
        };
        let stored_weight = weight.storage_view()?;
        // Keep the original channel and tap axes whenever the shader can read
        // them directly. Flattening this layout materializes a new tensor.
        let channel_weights = stored_weight.shape() == [1, 1, channels, taps];
        let weight = if channel_weights {
            stored_weight
        } else {
            builder.reshape(weight, flat(channels * taps))?
        };
        let bias = bias
            .map(|value| builder.reshape(value, flat(channels)))
            .transpose()?;
        let flat_past = past
            .filter(|_| history != 0)
            .map(|value| builder.reshape(value, flat(batch * channels * history)))
            .transpose()?;
        let mut ports = vec![(c"x", &flat_x), (c"w", &weight)];
        ports.extend(bias.as_ref().map(|value| (c"bias", value)));
        ports.extend(flat_past.as_ref().map(|value| (c"past", value)));
        // A short decode step can write history directly from the same flat
        // inputs, skipping the separate slice and concatenation.
        let fused_history = self.present && length == 1 && length < history;
        let state_words = batch * channels * history;
        let work = if fused_history { state_words } else { count };
        let grid = if part_norms.is_some() {
            let group = NORMALIZATION_WORKGROUP as i32;
            [(1 + (work - 1) / (4 * group)) * group, 1, 1]
        } else {
            crate::region::builder::word_grid(work as usize)
        };
        let source = shader::convolution(
            [channels, length, taps, history, dilation],
            bias.is_some(),
            flat_past.is_some(),
            self.silu,
            fused_history,
            channel_weights,
            parts,
            part_norms,
            grid,
        );
        let mut targets = Vec::new();
        if let Some(parts) = parts {
            for (name, [columns, width]) in [c"part0", c"part1", c"part2"].into_iter().zip(parts) {
                targets.push((name, Tensor::new([1, 1, columns, width], Scalar::F32)?));
            }
        } else {
            targets.push((c"dst", Tensor::new(flat(count), Scalar::F32)?));
        }
        if fused_history {
            targets.push((c"present", Tensor::new(flat(state_words), Scalar::F32)?));
        }
        // SAFETY: the geometry bounds each input read and each output slice.
        let output = unsafe {
            builder.shader(
                &source,
                &ports,
                &targets,
                Some(grid.map(|n| n as u32)),
                part_norms.map(|_| [NORMALIZATION_WORKGROUP, 1, 1]),
            )
        }?;
        let dims = |time| [1, batch, channels, time];
        let mut output = output.into_iter();
        let mut results = if parts.is_some() {
            output.by_ref().take(3).collect()
        } else {
            vec![builder.reshape(&output.next().expect("convolution result"), dims(length))?]
        };
        if fused_history {
            results.push(
                builder.reshape(&output.next().expect("convolution history"), dims(history))?,
            );
        } else if self.present {
            let tail = |builder: &mut crate::drift::builder::Builder, value, total, keep| {
                let rows = builder.reshape(value, dims(total))?;
                builder.slice(&rows, [0, 0, 0, total - keep], dims(total), [1; 4])
            };
            let current = tail(builder, x, length, length.min(history))?;
            let state = if length >= history {
                current
            } else if let Some(past) = past {
                let prior = tail(builder, past, history, history - length)?;
                builder.concat(&[prior, current], 3)?
            } else {
                builder.pad(&current, [0, 0, 0, history - length], [0; 4], 0)?
            };
            results.push(state);
        }
        Ok(results)
    }

    /// Token-major multi-token convolution (`x: [1, 1, S, C]`, `C % 4 == 0`,
    /// `taps == 4`, `dilation == 1`, `S >= 2`), fusing input/output `[0,2,1]`
    /// transposes and present-state capture into a single coalesced `float4`
    /// shader.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_graph_token_major(
        &self,
        builder: &mut crate::drift::builder::Builder,
        x: &crate::drift::builder::Value,
        weight: &crate::drift::builder::Value,
        bias: Option<&crate::drift::builder::Value>,
        past: Option<&crate::drift::builder::Value>,
        valid_tokens: Option<&crate::drift::builder::Value>,
        shapes: &[Vec<usize>],
    ) -> Result<Vec<crate::drift::builder::Value>> {
        use crate::drift::builder::{Scalar, Tensor};

        let [batch, channels, length, taps, history, dilation] = self
            .geometry(
                &shapes[0],
                &shapes[1],
                bias.map(|_| shapes[2].as_slice()),
                past.map(|_| shapes[3].as_slice()),
            )?
            .map(|n| n as i32);
        if batch != 1
            || length < 2
            || channels % 4 != 0
            || taps != 4
            || history != 3
            || dilation != 1
        {
            return Err(error(
                "token-major convolution requires batch=1, length>=2, C%4==0, taps=4, dilation=1",
            ));
        }
        let slices = channels / 4;
        let flat = |count| [1, 1, 1, count];
        let x_tm = builder.reshape(x, [1, 1, length, channels])?;
        let stored_weight = weight.storage_view()?;
        let channel_weights = stored_weight.shape() == [1, 1, channels, taps];
        let weight = if channel_weights {
            stored_weight
        } else {
            builder.reshape(weight, flat(channels * taps))?
        };
        let bias = bias
            .map(|value| builder.reshape(value, flat(channels)))
            .transpose()?;
        let flat_past = past
            .map(|value| builder.reshape(value, flat(channels * history)))
            .transpose()?;
        let valid_tokens_port = valid_tokens
            .map(|value| builder.reshape(value, [1, 1, 1, 2]))
            .transpose()?;
        let mut ports = vec![(c"x", &x_tm), (c"w", &weight)];
        ports.extend(bias.as_ref().map(|value| (c"bias", value)));
        ports.extend(flat_past.as_ref().map(|value| (c"past", value)));
        ports.extend(
            valid_tokens_port
                .as_ref()
                .map(|value| (c"valid_tokens", value)),
        );
        let read_w = |off: i32| {
            if channel_weights {
                format!("args.w.Read(cbase + {off}, 0, 0)")
            } else {
                format!("args.w.Read(0, 0, cbase + {off})")
            }
        };
        let (rw0, rw1, rw2, rw3) = (read_w(0), read_w(1), read_w(2), read_w(3));
        let bias_expr = if bias.is_some() {
            "args.bias.Read(0, 0, s)"
        } else {
            "float4(0.0f)"
        };
        let load_past = if flat_past.is_some() {
            r#"
    float4 h0 = args.past.Read(0, 0, s * 3);
    float4 h1 = args.past.Read(0, 0, s * 3 + 1);
    float4 h2 = args.past.Read(0, 0, s * 3 + 2);
    float4 p0 = float4(h0.x, h0.w, h1.z, h2.y);
    float4 p1 = float4(h0.y, h1.x, h1.w, h2.z);
    float4 p2 = float4(h0.z, h1.y, h2.x, h2.w);"#
        } else {
            r#"
    float4 p0 = float4(0.0f);
    float4 p1 = float4(0.0f);
    float4 p2 = float4(0.0f);"#
        };
        let silu_stmt = if self.silu {
            "acc = acc / (1.0f + exp(-acc));"
        } else {
            ""
        };
        let save_present = if self.present {
            let len_tail = if valid_tokens_port.is_some() {
                format!(
                    r#"
    int vlen = clamp(args.valid_tokens.Read(0, 0, 0).x, 0, {length});{load_past}
    float4 n0 = (vlen >= 3) ? args.x.Read(vlen - 3, 0, s) : (vlen == 2 ? p2 : (vlen == 1 ? p1 : p0));
    float4 n1 = (vlen >= 2) ? args.x.Read(vlen - 2, 0, s) : (vlen == 1 ? p2 : p1);
    float4 n2 = (vlen >= 1) ? args.x.Read(vlen - 1, 0, s) : p2;"#
                )
            } else if length >= 3 {
                format!(
                    r#"
    float4 n0 = args.x.Read({l3}, 0, s);
    float4 n1 = args.x.Read({l2}, 0, s);
    float4 n2 = args.x.Read({l1}, 0, s);"#,
                    l3 = length - 3,
                    l2 = length - 2,
                    l1 = length - 1,
                )
            } else {
                // length == 2: one sample from past (p2) + two from x.
                format!(
                    r#"{load_past}
    float4 n0 = p2;
    float4 n1 = args.x.Read(0, 0, s);
    float4 n2 = args.x.Read(1, 0, s);"#
                )
            };
            format!(
                r#"
  if (t == 0) {{{len_tail}
    float4 o0 = float4(n0.x, n1.x, n2.x, n0.y);
    float4 o1 = float4(n1.y, n2.y, n0.z, n1.z);
    float4 o2 = float4(n2.z, n0.w, n1.w, n2.w);
    args.present.Write(o0, 0, 0, s * 3);
    args.present.Write(o1, 0, 0, s * 3 + 1);
    args.present.Write(o2, 0, 0, s * 3 + 2);
  }}"#
            )
        } else {
            String::new()
        };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  int t = ucl::GetGlobalId<0>();
  int s = ucl::GetGlobalId<2>();
  if (t >= {length} || s >= {slices}) return;
  int cbase = s * 4;
  float4 cw0 = {rw0};
  float4 cw1 = {rw1};
  float4 cw2 = {rw2};
  float4 cw3 = {rw3};
  float4 w0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
  float4 w1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
  float4 w2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
  float4 w3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);
  float4 x0, x1, x2, x3;
  if (t >= 3) {{
    x0 = args.x.Read(t - 3, 0, s);
    x1 = args.x.Read(t - 2, 0, s);
    x2 = args.x.Read(t - 1, 0, s);
    x3 = args.x.Read(t, 0, s);
  }} else {{{load_past}
    if (t == 0) {{
      x0 = p0; x1 = p1; x2 = p2; x3 = args.x.Read(0, 0, s);
    }} else if (t == 1) {{
      x0 = p1; x1 = p2; x2 = args.x.Read(0, 0, s); x3 = args.x.Read(1, 0, s);
    }} else {{
      x0 = p2; x1 = args.x.Read(0, 0, s); x2 = args.x.Read(1, 0, s); x3 = args.x.Read(2, 0, s);
    }}
  }}
  float4 acc = {bias_expr};
  acc += x0 * w0;
  acc += x1 * w1;
  acc += x2 * w2;
  acc += x3 * w3;
  {silu_stmt}
  args.dst.Write(acc, t, 0, s);{save_present}
}}
"#
        );
        let mut targets = vec![(c"dst", Tensor::new([1, 1, length, channels], Scalar::F32)?)];
        if self.present {
            targets.push((
                c"present",
                Tensor::new(flat(channels * history), Scalar::F32)?,
            ));
        }
        // SAFETY: each (t, s) thread covers one unique float4 output slice of
        // [1, 1, length, channels], and t == 0 writes unique history slices.
        let mut out = unsafe {
            builder.shader(
                &source,
                &ports,
                &targets,
                Some([length as u32, 1, slices as u32]),
                None,
            )
        }?
        .into_iter();
        let mut results = vec![out.next().expect("token-major conv output")];
        if self.present {
            results.push(builder.reshape(
                &out.next().expect("token-major conv present"),
                [1, 1, channels, history],
            )?);
        }
        Ok(results)
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(CausalConv {
            backend,
            spec: self,
            cache: Mutex::new(None),
        })
    }
}

struct CausalConv {
    backend: Arc<Backend>,
    spec: Spec,
    cache: Mutex<Option<([i32; 10], DeviceGraph)>>,
}

impl Kernel for CausalConv {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let bad_io = || {
            error(
                "bind contiguous host x, weight, optional bias/past_state and matching y/present_state",
            )
        };
        let [x, w, ..] = inputs else {
            return Err(bad_io());
        };
        let slot = |i: usize| inputs.get(i).filter(|view| !view.is_absent());
        let (bias, past) = (slot(2), slot(3));
        let [y, rest @ ..] = outputs else {
            return Err(bad_io());
        };
        let present = rest.first_mut().filter(|view| !view.is_absent());
        if self.spec.bias != bias.is_some()
            || self.spec.past != past.is_some()
            || self.spec.present != present.is_some()
            || y.is_absent()
        {
            return Err(bad_io());
        }
        let dtype = x.dtype;
        let storage = storage(dtype).ok_or_else(bad_io)?;
        let dims = self.spec.geometry(
            x.shape,
            w.shape,
            bias.map(|v| v.shape),
            past.map(|v| v.shape),
        )?;
        let [batch, channels, length, _, history, _] = dims;
        let mut objects = vec![x, w];
        objects.extend(bias);
        objects.extend(past);
        for tensor in &objects {
            if tensor.dtype != dtype
                || tensor.is_absent()
                || !tensor.is_contiguous()
                || !tensor.device.is_host_accessible()
            {
                return Err(bad_io());
            }
            tensor.validate()?;
        }
        let validate_out = |tensor: &TensorMut, expected: &[usize]| -> Result<()> {
            if tensor.dtype != dtype
                || tensor.shape != expected
                || !tensor.is_contiguous()
                || !tensor.device.is_host_accessible()
            {
                return Err(error(format_args!(
                    "output must have type {dtype:?} and shape {expected:?}"
                )));
            }
            tensor.validate()?;
            Ok(())
        };
        validate_out(y, x.shape)?;
        if let Some(present) = present.as_ref() {
            validate_out(present, &[batch, channels, history])?;
        }
        if batch == 0 || channels == 0 {
            return Ok(());
        }
        if length == 0 {
            if let Some(present) = present.filter(|p| p.byte_size() != 0) {
                let bytes = present.byte_size();
                let target = present.data_ptr_mut::<u8>();
                // SAFETY: all validated buffers span the same dense history shape.
                unsafe {
                    if let Some(past) = past {
                        std::ptr::copy(past.data_ptr::<u8>(), target, bytes);
                    } else {
                        std::ptr::write_bytes(target, 0, bytes);
                    }
                }
            }
            return Ok(());
        }
        let has_past = self.spec.past && history != 0;
        let descriptor = [
            dims[0] as i32,
            dims[1] as i32,
            dims[2] as i32,
            dims[3] as i32,
            dims[4] as i32,
            dims[5] as i32,
            i32::from(self.spec.bias),
            i32::from(has_past),
            storage,
            if self.spec.silu {
                if self.spec.standard && storage != 0 {
                    2
                } else {
                    1
                }
            } else {
                0
            },
        ];
        let sources = objects
            .iter()
            .filter(|tensor| tensor.byte_size() != 0)
            .map(|tensor| {
                // SAFETY: the validated host view covers all dense bytes.
                WordInput::new(unsafe {
                    std::slice::from_raw_parts(tensor.data_ptr::<u8>(), tensor.byte_size())
                })
            })
            .collect::<Vec<_>>();
        let source_ptrs = sources
            .iter()
            .map(|word| word.as_ptr().cast())
            .collect::<Vec<_>>();
        let mut compiled = self
            .cache
            .lock()
            .map_err(|_| error("compiled graph lock was poisoned; recreate the session"))?;
        let mut message = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((key, graph)) if *key == descriptor => graph,
            _ => {
                let handle = shader::compile(&self.backend.builder_api, descriptor)?;
                &compiled
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let mut run = |destinations: &[*mut c_void]| -> Result<()> {
            // SAFETY: all live source and destination buffers match native port sizes.
            let status = unsafe { graph.handle.run(&source_ptrs, destinations, &mut message) };
            if status == 0 {
                Ok(())
            } else {
                Err(diagnostic(OP, &message))
            }
        };
        let y_bytes = y.byte_size();
        if let Some(present) = present.filter(|_| history != 0) {
            copy_history(x, past, present, [batch, channels, length, history], false);
        }
        // SAFETY: y is writable for its validated byte size; the GPU call
        // completes before the aligned destination is released.
        unsafe {
            with_word_output(y.data_ptr_mut::<u8>(), y_bytes, |destination| {
                run(&[destination.cast()])
            })
        }
    }
}

pub(super) fn copy_history(
    x: &TensorView,
    past: Option<&TensorView>,
    present: &mut TensorMut,
    [batch, channels, length, history]: [usize; 4],
    token_major: bool,
) {
    let dtype = x.dtype;
    let element = if dtype == DataType::Float32 { 4 } else { 2 };
    let history_bytes = history * element;
    let current_bytes = length * element;
    let from_current = current_bytes.min(history_bytes);
    let from_past = history_bytes - from_current;
    let destination = present.data_ptr_mut::<u8>();
    let prior = past.map(|view| view.data_ptr::<u8>());
    let current = x.data_ptr::<u8>();
    // State is the trailing raw samples of past_state concatenated with x.
    // SAFETY: validated dense bindings cover each row, and the outputs
    // are distinct from the read-only operands.
    unsafe {
        for row in 0..batch * channels {
            let dst = destination.add(row * history_bytes);
            if let Some(prior) = prior {
                std::ptr::copy(
                    prior.add((row + 1) * history_bytes - from_past),
                    dst,
                    from_past,
                );
            } else {
                std::ptr::write_bytes(dst, 0, from_past);
            }
            if token_major {
                let start = length - from_current / element;
                for time in start..length {
                    let index = (row / channels * length + time) * channels + row % channels;
                    std::ptr::copy(
                        current.add(index * element),
                        dst.add(from_past + (time - start) * element),
                        element,
                    );
                }
            } else {
                std::ptr::copy(
                    current.add((row + 1) * current_bytes - from_current),
                    dst.add(from_past),
                    from_current,
                );
            }
        }
    }
}
