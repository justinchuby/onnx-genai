use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    rnn::{self, Activation, ActivationKind, CellKind, Config, Geometry},
};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, as_static_shape, diagnostic,
    lowering_binary::ElementwiseOperation,
    region::builder::{Api, Builder, Value},
};

struct Descriptor {
    cell: CellKind,
    time: i32,
    batch: i32,
    input: i32,
    hidden: i32,
    directions: i32,
    batch_first: i32,
    reverse_first: i32,
    linear_before_reset: i32,
    input_forget: i32,
    clip: f32,
    inputs: u32,
    outputs: u32,
    activations: [[Activation; 3]; 2],
}

fn failure(cell: CellKind, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {}: {reason}", cell.name()))
}

fn plan(config: &Config, g: &Geometry, inputs: u32, outputs: u32) -> Result<Descriptor> {
    let gate_cols = g.hidden.checked_mul(config.cell.gates());
    let limit = (i32::MAX - 3) as usize;
    let checked = |shape: &[usize]| {
        shape.iter().try_fold(1usize, |product, &dim| {
            product.checked_mul(dim).filter(|&value| value <= limit)
        })
    };
    let dimensions_fit = [g.time, g.batch, g.input, g.hidden]
        .into_iter()
        .all(|dim| dim <= limit);
    let inputs_fit = config
        .input_shapes(g)?
        .iter()
        .enumerate()
        .filter(|&(slot, _)| inputs & (1 << slot) != 0)
        .all(|(_, shape)| checked(shape).is_some());
    if !dimensions_fit
        || !inputs_fit
        || (outputs & 1 != 0 && checked(&g.sequence_shape()).is_none())
        || checked(&g.state_shape()).is_none()
        || gate_cols.is_none_or(|cols| checked(&[g.time, g.batch, cols]).is_none())
    {
        return Err(failure(
            config.cell,
            "dimensions exceed GPU addressing limits; reduce sequence, batch, or hidden size",
        ));
    }
    Ok(Descriptor {
        cell: config.cell,
        time: g.time as i32,
        batch: g.batch as i32,
        input: g.input as i32,
        hidden: g.hidden as i32,
        directions: g.directions as i32,
        batch_first: i32::from(g.batch_first),
        reverse_first: i32::from(config.reverse_first),
        linear_before_reset: i32::from(config.linear_before_reset),
        input_forget: i32::from(config.input_forget),
        clip: config.clip.unwrap_or(-1.0),
        inputs,
        outputs,
        activations: std::array::from_fn(|direction| {
            std::array::from_fn(|slot| config.activation(direction, slot))
        }),
    })
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType], opset: u64) -> Result<()> {
    let config = Config::parse(node)?;
    // Revision 14 added the layout attribute without changing the recurrence.
    if opset < 7 || dtypes.first() != Some(&DataType::Float32) {
        return Err(failure(
            config.cell,
            "requires opset 7 or later and FP32 operands",
        ));
    }
    if opset < 14 && (node.attr("layout").is_some() || node.attr("hidden_size").is_none()) {
        return Err(failure(
            config.cell,
            "opsets 7–13 require hidden_size and use implicit time-first layout; remove the layout attribute or use opset 14 or later",
        ));
    }
    config.validate_types(dtypes.iter().copied())?;
    if shapes.len() != node.inputs.len() || dtypes.len() != node.inputs.len() {
        return Err(failure(
            config.cell,
            "input metadata must describe every ONNX input slot",
        ));
    }
    if node.outputs.len() > config.cell.outputs() || !node.outputs.iter().any(Option::is_some) {
        return Err(failure(
            config.cell,
            "requires a valid requested sequence or state output",
        ));
    }
    if let Some(concrete) = shapes
        .iter()
        .map(|shape| as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        let geometry = config.geometry(&concrete[0], &concrete[2])?;
        let expected = config.input_shapes(&geometry)?;
        for (slot, (input, actual)) in node.inputs.iter().zip(&concrete).enumerate() {
            if input.is_some() && *actual != expected[slot] {
                return Err(failure(
                    config.cell,
                    format_args!(
                        "input {slot} has shape {actual:?}; expected {:?}",
                        expected[slot]
                    ),
                ));
            }
        }
        let inputs = mask(node.inputs.iter().map(Option::is_some));
        let outputs = mask(node.outputs.iter().map(Option::is_some));
        plan(&config, &geometry, inputs, outputs)?;
    }
    Ok(())
}

fn mask(presence: impl IntoIterator<Item = bool>) -> u32 {
    presence
        .into_iter()
        .enumerate()
        .fold(0, |mask, (slot, present)| {
            mask | (u32::from(present) << slot)
        })
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(RecurrentKernel {
        config: Config::parse(node)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

struct RecurrentKernel {
    config: Config,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Descriptor, DeviceGraph)>>,
}

impl Kernel for RecurrentKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let geometry = self.config.validate(inputs, outputs)?;
        let cell = self.config.cell;
        if inputs[0].dtype != DataType::Float32 {
            return Err(failure(cell, "requires FP32 floating-point operands"));
        }
        for (slot, input) in inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| !input.is_absent())
        {
            if !input.device.is_host_accessible() || !input.is_contiguous() {
                return Err(failure(
                    cell,
                    format_args!("input {slot} must be contiguous host-accessible storage"),
                ));
            }
            input.validate()?;
            if !input.shape.contains(&0) && !input.data_ptr::<u32>().is_aligned() {
                return Err(failure(
                    cell,
                    format_args!("input {slot} is not naturally aligned"),
                ));
            }
        }
        if let Some(lengths) = inputs.get(4).filter(|lengths| !lengths.is_absent()) {
            for batch in 0..geometry.batch {
                // SAFETY: validation established a naturally aligned dense [batch] INT32 array.
                let length = unsafe { *lengths.data_ptr::<i32>().add(batch) };
                rnn::sequence_length(geometry.time, batch, length).map_err(|_| {
                    failure(
                        cell,
                        format_args!(
                            "sequence_lens[{batch}] is {length}; expected 0..={}",
                            geometry.time
                        ),
                    )
                })?;
            }
        }

        let mut destinations = Vec::new();
        let mut output_slots = 0u32;
        for (slot, output) in outputs
            .iter_mut()
            .enumerate()
            .filter(|(_, output)| !output.is_absent())
        {
            if !output.device.is_host_accessible() || !output.is_contiguous() {
                return Err(failure(
                    cell,
                    format_args!("output {slot} must be contiguous host-accessible storage"),
                ));
            }
            output.validate()?;
            if !output.shape.contains(&0) {
                let pointer = output.data_ptr_mut::<f32>();
                if !pointer.is_aligned() {
                    return Err(failure(
                        cell,
                        format_args!("output {slot} is not naturally aligned"),
                    ));
                }
                output_slots |= 1 << slot;
                destinations.push(pointer.cast());
            }
        }
        if output_slots == 0 {
            return Ok(());
        }

        let mut input_slots = 0u32;
        let mut sources = Vec::new();
        if geometry.time != 0 {
            for (slot, input) in inputs
                .iter()
                .enumerate()
                .filter(|(_, input)| !input.is_absent() && !input.shape.contains(&0))
            {
                input_slots |= 1 << slot;
                sources.push(input.data_ptr::<u32>().cast());
            }
        }
        let dummy = 0i32;
        if sources.is_empty() {
            sources.push((&raw const dummy).cast());
        }

        let descriptor = plan(&self.config, &geometry, input_slots, output_slots)?;
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure(cell, "compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((previous, graph))
                if previous.time == descriptor.time
                    && previous.batch == descriptor.batch
                    && previous.input == descriptor.input
                    && previous.hidden == descriptor.hidden
                    && previous.inputs == descriptor.inputs
                    && previous.outputs == descriptor.outputs =>
            {
                graph
            }
            _ => {
                let handle = compile(&self.backend.builder_api, &descriptor)?;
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
        // SAFETY: validated dense I/O stays live and matches the compiled ports.
        let result = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                destinations.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if result != 0 {
            return Err(diagnostic("execute recurrent graph", &error));
        }
        Ok(())
    }
}

fn compile(api: &Api, p: &Descriptor) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let mut builder = Builder::new(api)?;
    let (t, b, i, h, dirs) = (p.time, p.batch, p.input, p.hidden, p.directions);
    let gh = p.cell.gates() as i32 * h;
    if t == 0 {
        let dummy = builder.word_input([1; 4])?;
        let shader = [
            START,
            "args.output.Write(args.dummy.Read(0, 0, 0), row, 0, slice);\n}\n",
        ]
        .concat();
        let states = (1..=2)
            .filter(|slot| p.outputs & (1 << slot) != 0)
            .map(|_| {
                builder.named_word_shader([(c"dummy", dummy)], [1, 1, dirs * b, h], None, &shader)
            })
            .collect::<Result<Vec<_>>>()?;
        return builder.finish(&states);
    }

    let batch_first = p.batch_first != 0;
    let swap = [0, 2, 1, 3];
    let state_shape = if batch_first {
        [1, b, dirs, h]
    } else {
        [1, dirs, b, h]
    };
    let present = |slot: u32| p.inputs & (1u32 << slot) != 0;
    let x_and_w = if i == 0 {
        None
    } else {
        let x_shape = if batch_first {
            [1, b, t, i]
        } else {
            [1, t, b, i]
        };
        Some((
            builder.float_input(x_shape)?,
            builder.float_input([1, dirs, gh, i])?,
        ))
    };
    let r = builder.float_input([1, dirs, gh, h])?;
    let bias = present(3)
        .then(|| builder.float_input([1, dirs, 1, 2 * gh]))
        .transpose()?;
    let lengths = present(4)
        .then(|| builder.word_input([1, 1, 1, b]))
        .transpose()?;
    let initial_h = present(5)
        .then(|| builder.float_input(state_shape))
        .transpose()?;
    let initial_c = present(6)
        .then(|| builder.float_input(state_shape))
        .transpose()?;
    let peepholes = present(7)
        .then(|| builder.float_input([1, dirs, 1, 3 * h]))
        .transpose()?;

    let canonical = |builder: &mut Builder<'_>, value| {
        if batch_first {
            builder.transpose(value, swap, [1, dirs, b, h])
        } else {
            Ok(value)
        }
    };
    let initial_h = initial_h.map(|v| canonical(&mut builder, v)).transpose()?;
    let initial_c = initial_c.map(|v| canonical(&mut builder, v)).transpose()?;
    let x_and_w = if let Some((x, w)) = x_and_w {
        let x = if batch_first {
            builder.transpose(x, swap, [1, t, b, i])?
        } else {
            x
        };
        Some((builder.reshape(x, [1, 1, t * b, i])?, w))
    } else {
        None
    };

    let mut sequence = Vec::new();
    let mut last_h = Vec::new();
    let mut last_c = Vec::new();
    let zero_state = zeros(&mut builder, [1, 1, b, h])?;
    for direction in 0..dirs {
        let select = |builder: &mut Builder<'_>, source: Value| {
            if dirs == 1 {
                Ok(source)
            } else {
                let [a, _, w, c] = source.shape();
                slice(builder, source, [a, 1, w, c], [0, direction, 0, 0])
            }
        };
        let r = select(&mut builder, r)?;
        let mut x_projection = if let Some((x, w)) = x_and_w {
            let w = select(&mut builder, w)?;
            project(&mut builder, x, w)?
        } else {
            zeros(&mut builder, [1, 1, t * b, gh])?
        };
        let mut r_bias = None;
        let mut rnn_bias = None;
        if let Some(bias) = bias {
            let bias = select(&mut builder, bias)?;
            let wb = slice(&mut builder, bias, [1, 1, 1, gh], [0; 4])?;
            let rb = slice(&mut builder, bias, [1, 1, 1, gh], [0, 0, 0, gh])?;
            if p.cell == CellKind::Rnn {
                rnn_bias = Some(add(&mut builder, wb, rb)?);
            } else {
                x_projection = add(&mut builder, x_projection, wb)?;
                r_bias = Some(rb);
            }
        }
        let p_weights = peepholes.map(|v| select(&mut builder, v)).transpose()?;
        let mut previous_h = initial_h
            .map(|v| select(&mut builder, v))
            .transpose()?
            .unwrap_or(zero_state);
        let mut previous_c = if p.cell == CellKind::Lstm {
            Some(
                initial_c
                    .map(|v| select(&mut builder, v))
                    .transpose()?
                    .unwrap_or(zero_state),
            )
        } else {
            None
        };
        let (candidate, candidate_bias) = if p.cell == CellKind::Gru && p.linear_before_reset == 0 {
            let weights = slice(&mut builder, r, [1, 1, h, h], [0, 0, 2 * h, 0])?;
            let bias = r_bias
                .map(|v| slice(&mut builder, v, [1, 1, 1, h], [0, 0, 0, 2 * h]))
                .transpose()?;
            (Some(weights), bias)
        } else {
            (None, None)
        };
        let mut steps = if p.outputs & 1 != 0 {
            vec![zero_state; t as usize]
        } else {
            Vec::new()
        };
        for step in 0..t {
            let time = if p.reverse_first != 0 || direction == 1 {
                t - 1 - step
            } else {
                step
            };
            let xp = slice(
                &mut builder,
                x_projection,
                [1, 1, b, gh],
                [0, 0, time * b, 0],
            )?;
            let mut hp = project(&mut builder, previous_h, r)?;
            if let Some(rb) = r_bias {
                hp = add(&mut builder, hp, rb)?;
            }
            let (next_h, next_c) = if let Some(candidate) = candidate {
                let (reset, update) = cell(
                    &mut builder,
                    p,
                    direction,
                    xp,
                    hp,
                    previous_h,
                    None,
                    None,
                    CellStage::Reset,
                )?;
                let mut hp = project(&mut builder, reset, candidate)?;
                if let Some(bias) = candidate_bias {
                    hp = add(&mut builder, hp, bias)?;
                }
                let update = extra(update, p.cell)?;
                cell(
                    &mut builder,
                    p,
                    direction,
                    xp,
                    hp,
                    previous_h,
                    None,
                    None,
                    CellStage::Finish(update),
                )?
            } else {
                cell(
                    &mut builder,
                    p,
                    direction,
                    xp,
                    hp,
                    previous_h,
                    previous_c,
                    p_weights,
                    CellStage::Cell(rnn_bias),
                )?
            };
            if !steps.is_empty() {
                steps[time as usize] = mask_state(&mut builder, next_h, None, lengths, time)?;
            }
            previous_h = mask_state(&mut builder, next_h, Some(previous_h), lengths, time)?;
            if let Some(prev) = previous_c {
                previous_c = Some(mask_state(
                    &mut builder,
                    extra(next_c, p.cell)?,
                    Some(prev),
                    lengths,
                    time,
                )?);
            }
        }
        if !steps.is_empty() {
            let joined = join(&mut builder, steps, 1)?;
            sequence.push(builder.reshape(joined, [1, t, 1, b * h])?);
        }
        if p.outputs & 2 != 0 {
            last_h.push(mask_state(&mut builder, previous_h, None, lengths, 0)?);
        }
        if p.outputs & 4 != 0 {
            last_c.push(mask_state(
                &mut builder,
                extra(previous_c, p.cell)?,
                None,
                lengths,
                0,
            )?);
        }
    }
    let mut outputs = Vec::new();
    if !sequence.is_empty() {
        let joined = join(&mut builder, sequence, 2)?;
        outputs.push(if batch_first {
            let y = builder.reshape(joined, [t, dirs, b, h])?;
            builder.transpose(y, [2, 0, 1, 3], [b, t, dirs, h])?
        } else {
            joined
        });
    }
    for states in [last_h, last_c] {
        if !states.is_empty() {
            let joined = join(&mut builder, states, 1)?;
            outputs.push(if batch_first {
                builder.transpose(joined, swap, state_shape)?
            } else {
                joined
            });
        }
    }
    builder.finish(&outputs)
}

fn zeros(builder: &mut Builder<'_>, shape: [i32; 4]) -> Result<Value> {
    let zero = builder.float_constant([1; 4], &[0.0])?;
    builder.tile(zero, shape)
}

fn extra(value: Option<Value>, kind: CellKind) -> Result<Value> {
    value.ok_or_else(|| {
        failure(
            kind,
            "recurrent shader did not publish its additional state",
        )
    })
}

fn add(builder: &mut Builder<'_>, left: Value, right: Value) -> Result<Value> {
    let right = builder.tile(right, left.shape())?;
    builder.elementwise(ElementwiseOperation::Add, left, right, left.shape())
}

fn slice(
    builder: &mut Builder<'_>,
    value: Value,
    shape: [i32; 4],
    start: [i32; 4],
) -> Result<Value> {
    let [a, b, c, d] = start;
    builder.slice_value(value, shape, [a, b, c, d, 1, 1, 1, 1])
}

fn project(builder: &mut Builder<'_>, value: Value, weights: Value) -> Result<Value> {
    let [_, _, rows, input] = value.shape();
    let [_, _, columns, _] = weights.shape();
    let weights = builder.transpose(weights, [0, 1, 3, 2], [1, 1, input, columns])?;
    builder.batched_matmul(value, weights, [1, 1, rows, columns])
}

fn join(builder: &mut Builder<'_>, mut values: Vec<Value>, axis: usize) -> Result<Value> {
    while values.len() > 1 {
        values = values
            .chunks(2)
            .map(|pair| {
                let mut shape = pair[0].shape();
                if let Some(right) = pair.get(1) {
                    shape[axis] += right.shape()[axis];
                    builder.concat(pair, shape, axis)
                } else {
                    Ok(pair[0])
                }
            })
            .collect::<Result<_>>()?;
    }
    Ok(values[0])
}

fn mask_state(
    builder: &mut Builder<'_>,
    active: Value,
    inactive: Option<Value>,
    lengths: Option<Value>,
    time: i32,
) -> Result<Value> {
    let Some(lengths) = lengths else {
        return Ok(active);
    };
    let mut inputs = vec![(c"active_state", active), (c"lengths", lengths)];
    let fallback = if let Some(inactive) = inactive {
        inputs.push((c"inactive_state", inactive));
        "else { choice = args.inactive_state.Read(row, 0, slice); }"
    } else {
        ""
    };
    let shader = format!(
        r#"{START}
  int actual_length = args.lengths.Read(0, 0, row / 4)[row % 4];
  float4 choice = ucl::Init<float4>(0.0f);
  if ({time} < actual_length) {{ choice = args.active_state.Read(row, 0, slice); }}
  {fallback}
  args.output.Write(choice, row, 0, slice);
}}
"#
    );
    builder.named_shader(inputs, active.shape(), &shader)
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
"#;

#[derive(Clone, Copy)]
enum CellStage {
    Cell(Option<Value>),
    Reset,
    Finish(Value),
}

fn cell(
    builder: &mut Builder<'_>,
    p: &Descriptor,
    direction: i32,
    x: Value,
    h: Value,
    prev: Value,
    previous_c: Option<Value>,
    peepholes: Option<Value>,
    stage: CellStage,
) -> Result<(Value, Option<Value>)> {
    use mldrift_sys::v3 as ffi;
    use std::fmt::Write;
    let shape = prev.shape();
    let descriptor = |name: &'static std::ffi::CStr| ffi::NxrtDriftShaderOutputV1 {
        name: name.as_ptr(),
        tensor: ffi::NxrtDriftTensorDesc {
            bhwc: shape,
            scalar: ffi::NXRT_DRIFT_FFI_F32,
        },
    };
    let mut input = vec![(c"x_proj", x), (c"h_proj", h)];
    let mut outputs = vec![descriptor(c"output")];
    if p.cell == CellKind::Gru {
        input.push((c"previous_h", prev));
    }
    if let Some(c) = previous_c {
        input.push((c"previous_c", c));
    }
    if let Some(weights) = peepholes {
        input.push((c"peephole_weights", weights));
    }
    if let CellStage::Finish(update) = stage {
        input.push((c"update_gate", update));
    }
    let bias = if let CellStage::Cell(bias) = stage {
        bias
    } else {
        None
    };
    if let Some(bias) = bias {
        input.push((c"rnn_bias", bias));
    }
    let extra_output = p.cell == CellKind::Lstm || matches!(stage, CellStage::Reset);
    let mut code = String::from(START);
    if extra_output {
        outputs.push(descriptor(c"extra"));
        code.push_str("float4 extra_values = ucl::Init<float4>(0.0f);\n");
    }
    code.push_str("float4 state = ucl::Init<float4>(0.0f);\nfor (int lane = 0; lane < 4; ++lane) {\nint channel = 4 * slice + lane;\nif (channel >= args.output.Channels()) continue;\n");
    let index = |gate| {
        if gate == 0 {
            "channel".into()
        } else {
            format!("channel + {}", gate * p.hidden)
        }
    };
    let read = |name, at, row| format!("args.{name}.Read({row}, 0, ({at}) / 4)[({at}) % 4]");
    let gate = |at| read("x_proj", index(at), "row") + " + " + &read("h_proj", index(at), "row");
    let peephole = |at| read("peephole_weights", index(at), "0");
    let activate = |code: &mut String, name: &str, slot: usize, clip: bool| {
        activation(
            code,
            name,
            p.activations[direction as usize][slot],
            clip.then_some(p.clip)
                .filter(|&clip| clip >= 0.0 && clip.is_finite()),
        );
    };
    match p.cell {
        CellKind::Rnn => {
            writeln!(code, "float hidden_value = {};", gate(0)).unwrap();
            if bias.is_some() {
                code.push_str("hidden_value += args.rnn_bias.Read(0, 0, slice)[lane];\n");
            }
            activate(&mut code, "hidden_value", 0, true);
            code.push_str("state[lane] = hidden_value;\n");
        }
        CellKind::Gru => {
            if matches!(stage, CellStage::Finish(_)) {
                code.push_str("float update_value = args.update_gate.Read(row, 0, slice)[lane];\n");
            } else {
                writeln!(
                    code,
                    "float update_value = {}; float reset_value = {};",
                    gate(0),
                    gate(1)
                )
                .unwrap();
                activate(&mut code, "update_value", 0, true);
                activate(&mut code, "reset_value", 0, true);
            }
            code.push_str("float previous_value = args.previous_h.Read(row, 0, slice)[lane];\n");
            if matches!(stage, CellStage::Reset) {
                code.push_str("state[lane] = reset_value * previous_value; extra_values[lane] = update_value;\n");
            } else {
                let x_candidate = read("x_proj", index(2), "row");
                let h_candidate = if matches!(stage, CellStage::Finish(_)) {
                    read("h_proj", index(0), "row")
                } else {
                    format!("reset_value * {}", read("h_proj", index(2), "row"))
                };
                writeln!(code, "float candidate = {x_candidate} + {h_candidate};").unwrap();
                activate(&mut code, "candidate", 1, true);
                code.push_str("state[lane] = (1.0f - update_value) * candidate + update_value * previous_value;\n");
            }
        }
        CellKind::Lstm => {
            code.push_str("float previous_value = args.previous_c.Read(row, 0, slice)[lane];\n");
            writeln!(code, "float input_value = {};", gate(0)).unwrap();
            if peepholes.is_some() {
                writeln!(code, "input_value += previous_value * {};", peephole(0)).unwrap();
            }
            activate(&mut code, "input_value", 0, true);
            if p.input_forget != 0 {
                code.push_str("float forget_value = 1.0f - input_value;\n");
            } else {
                writeln!(code, "float forget_value = {};", gate(2)).unwrap();
                if peepholes.is_some() {
                    writeln!(code, "forget_value += previous_value * {};", peephole(2)).unwrap();
                }
                activate(&mut code, "forget_value", 0, true);
            }
            writeln!(code, "float candidate = {};", gate(3)).unwrap();
            activate(&mut code, "candidate", 1, true);
            code.push_str(
                "float cell_value = forget_value * previous_value + input_value * candidate;\n",
            );
            writeln!(code, "float output_value = {};", gate(1)).unwrap();
            if peepholes.is_some() {
                writeln!(code, "output_value += cell_value * {};", peephole(1)).unwrap();
            }
            activate(&mut code, "output_value", 0, true);
            code.push_str("extra_values[lane] = cell_value;\n");
            activate(&mut code, "cell_value", 2, false);
            code.push_str("state[lane] = output_value * cell_value;\n");
        }
    }
    code.push_str("}\nargs.output.Write(state, row, 0, slice);\n");
    if extra_output {
        code.push_str("args.extra.Write(extra_values, row, 0, slice);\n");
    }
    code.push_str("}\n");
    let outputs = builder.shader(&input, &outputs, None, [0; 3], &code)?;
    let [first, rest @ ..] = outputs.as_slice() else {
        return Err(failure(
            p.cell,
            "recurrent shader did not publish hidden state",
        ));
    };
    Ok((*first, rest.first().copied()))
}

fn activation(code: &mut String, value: &str, a: Activation, clip: Option<f32>) {
    use std::fmt::Write;
    let literal = |v: f32| format!("ucl::Reinterpret<uint, float>(0x{:08x}u)", v.to_bits());
    if let Some(clip) = clip {
        let clip = literal(clip);
        writeln!(code, "if ({value} < -{clip}) {{ {value} = -{clip}; }} else if ({value} > {clip}) {{ {value} = {clip}; }}").unwrap();
    }
    let alpha = literal(a.alpha);
    let beta = literal(a.beta);
    let shader = match a.kind {
        ActivationKind::Tanh => format!("{value} = tanh({value});"),
        ActivationKind::Relu => format!("if ({value} < 0.0f) {{ {value} = 0.0f; }}"),
        ActivationKind::Sigmoid => format!("{value} = 1.0f / (1.0f + exp(-{value}));"),
        ActivationKind::Affine => format!("{value} = {alpha} * {value} + {beta};"),
        ActivationKind::LeakyRelu => format!("if (!({value} >= 0.0f)) {{ {value} *= {alpha}; }}"),
        ActivationKind::ThresholdedRelu => {
            format!("if (!({value} >= {alpha})) {{ {value} = 0.0f; }}")
        }
        ActivationKind::ScaledTanh => format!("{value} = {alpha} * tanh({beta} * {value});"),
        ActivationKind::HardSigmoid => {
            format!("{value} = clamp({alpha} * {value} + {beta}, 0.0f, 1.0f);")
        }
        ActivationKind::Elu => {
            format!("if (!({value} >= 0.0f)) {{ {value} = {alpha} * (exp({value}) - 1.0f); }}")
        }
        ActivationKind::Softsign => format!(
            "if (ucl::Reinterpret<float, uint>(fabs({value})) == 0x7f800000u) {{ {value} = sign({value}); }} else {{ {value} /= 1.0f + fabs({value}); }}"
        ),
        ActivationKind::Softplus => format!(
            "float exp_{value} = exp(-fabs({value}));\nfloat correction_{value} = log(1.0f + exp_{value});\nif (exp_{value} < 0.0001f) {{ correction_{value} = exp_{value} * (1.0f - 0.5f * exp_{value}); }}\n{value} = max({value}, 0.0f) + correction_{value};"
        ),
    };
    writeln!(code, "{shader}").unwrap();
}
