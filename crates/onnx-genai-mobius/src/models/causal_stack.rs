//! Shared bounded causal hybrid stack for streaming audio components.
use super::{
    dense::KvValues,
    lfm3::{Attention, Layer, Mixer, ShortConv},
    state_ports::{PortMode, group, port},
};
use crate::{
    Result,
    builder::{GraphBuilder, Module, OpBuilder, Value},
};
use onnx_genai_metadata::DecoderStateGroup;
use onnx_runtime_ir::DataType;

enum State<'a> {
    Attention(&'a Attention, KvValues),
    Conv(&'a ShortConv, Value),
}

type StackOutputs = (Value, Vec<(String, Value)>, Vec<DecoderStateGroup>);

pub(crate) struct BoundLayers<'a> {
    layers: &'a [Layer],
    states: Vec<State<'a>>,
    hidden: usize,
    pub(crate) groups: Vec<DecoderStateGroup>,
}

impl<'a> BoundLayers<'a> {
    pub(crate) fn bind(
        graph: &mut GraphBuilder,
        layers: &'a [Layer],
        hidden: usize,
        offset: usize,
        prefix: &str,
    ) -> Result<Self> {
        let mut states = Vec::new();
        let mut groups = Vec::new();
        for (i, layer) in layers.iter().enumerate() {
            let ordinal = offset + i;
            let (state, ports) = match &layer.mixer {
                Mixer::Attention(attention) => {
                    let window = attention
                        .window
                        .as_ref()
                        .expect("resolved bounded causal window");
                    let shape = [1, attention.kv_heads as i64, 0, attention.head_width as i64];
                    let mut make = |role| {
                        port(
                            graph,
                            ordinal,
                            role,
                            &shape,
                            attention.cache_dtype,
                            PortMode::Bounded {
                                axis: 2,
                                name: "audio_past_tokens",
                                max: window.width(),
                            },
                        )
                    };
                    let (key, k) = make("key")?;
                    let (value, v) = make("value")?;
                    (
                        State::Attention(attention, KvValues { key, value }),
                        vec![k, v],
                    )
                }
                Mixer::ShortConv(conv) => {
                    let (past, p) = port(
                        graph,
                        ordinal,
                        "shortconv",
                        &[1, hidden as i64, conv.conv.history_width() as i64],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    (State::Conv(conv, past), vec![p])
                }
            };
            groups.push(group(format!("{prefix}.{i}"), ports, false));
            states.push(state);
        }
        Ok(Self {
            layers,
            states,
            hidden,
            groups,
        })
    }

    pub(crate) fn forward(
        self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        positions: &Value,
    ) -> Result<StackOutputs> {
        let mut outputs = Vec::new();
        for ((layer, state), g) in self.layers.iter().zip(self.states).zip(&self.groups) {
            let normalized = layer.pre_mixer.forward(op, x.clone())?;
            let (mut y, present) = match state {
                State::Attention(attention, past) => {
                    let (y, kv) = attention.forward(op, normalized, positions, past)?;
                    (y, vec![kv.key, kv.value])
                }
                State::Conv(conv, past) => {
                    let (y, past) = conv.forward(op, normalized, past, self.hidden)?;
                    (y, vec![past])
                }
            };
            outputs.extend(
                g.ports
                    .iter()
                    .zip(present)
                    .map(|(p, v)| (p.output.clone(), v)),
            );
            if let Some((norm, _)) = &layer.sandwich {
                y = norm.forward(op, y)?;
            }
            x = op.add(&x, &y)?;
            let normalized = layer.pre_ffn.forward(op, x.clone())?;
            let mut y = layer.ffn.forward(op, normalized)?;
            if let Some((_, norm)) = &layer.sandwich {
                y = norm.forward(op, y)?;
            }
            x = op.add(&x, &y)?;
        }
        Ok((x, outputs, self.groups))
    }
}
