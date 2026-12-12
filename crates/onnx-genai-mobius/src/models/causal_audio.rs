//! Streaming convolutional downsampler, hybrid causal encoder and connector.
//! Graph state is explicit; PCM analysis and utterance boundaries belong to the task.
use super::{
    causal_stack::BoundLayers,
    lfm3::Layer,
    state_ports::{PortMode, group, port},
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::GraphArtifact,
    nn::{self, LayerNorm, Linear, Mlp, RmsNorm},
};
use onnx_genai_metadata::DecoderStateGroup;
use onnx_runtime_ir::{Attribute, DataType};

pub(crate) struct SpatialConv {
    pub(crate) weight: Parameter,
    pub(crate) bias: Parameter,
    pub(crate) channels: usize,
    pub(crate) input_channels: usize,
    pub(crate) frequency: usize,
    pub(crate) kernel: [usize; 2],
    pub(crate) stride: usize,
    pub(crate) groups: usize,
}

impl SpatialConv {
    fn conv(&self, op: &mut OpBuilder<'_>, x: Value, stride: usize) -> Result<Value> {
        let weight = nn::read_parameter(op, &self.weight, DataType::Float32)?;
        let bias = nn::read_parameter(op, &self.bias, DataType::Float32)?;
        let bias = op.reshape_to(&bias, &[self.channels as i64])?;
        op.onnx(
            "Conv",
            &[(&x).into(), (&weight).into(), (&bias).into()],
            &[
                ("group", Attribute::Int(self.groups as i64)),
                ("strides", Attribute::Ints(vec![stride as i64; 2])),
                (
                    "pads",
                    Attribute::Ints(if stride == 1 {
                        vec![0; 4]
                    } else {
                        vec![
                            (self.kernel[0] / 2) as i64,
                            0,
                            (self.kernel[0] / 2) as i64,
                            (stride - 1) as i64,
                        ]
                    }),
                ),
            ],
        )
    }
}

pub(crate) struct Downsample {
    pub(crate) spatial: SpatialConv,
    pub(crate) pointwise: Option<SpatialConv>,
}

pub(crate) struct CausalAudio {
    pub(crate) mel_bins: usize,
    pub(crate) hidden: usize,
    pub(crate) projected: usize,
    pub(crate) downsample: Vec<Downsample>,
    pub(crate) downsample_output: Linear,
    pub(crate) layers: Vec<Layer>,
    pub(crate) final_norm: RmsNorm,
    pub(crate) connector_norm: LayerNorm,
    pub(crate) connector: Mlp,
    pub(crate) sources: Vec<crate::component::TensorBinding>,
}

/// Complete executable component and its session-state ports, not a decoder ABI.
pub struct BuiltCausalAudio {
    pub artifact: GraphArtifact,
    pub state_groups: Vec<DecoderStateGroup>,
    pub mel_bins: usize,
    pub projected_width: usize,
    /// Non-final calls contain a multiple of this many mel frames. The task
    /// holds incomplete groups until more audio or the explicit final flush.
    pub frame_alignment: usize,
}

impl CausalAudio {
    pub(crate) fn build(&self, limits: Limits) -> Result<BuiltCausalAudio> {
        let mut graph = GraphBuilder::new(limits);
        let frames = graph.symbol("mel_frames")?;
        let tokens = graph.symbol("audio_tokens")?;
        let mel = graph.input(
            "mel",
            DataType::Float32,
            vec![1.into(), 1.into(), self.mel_bins.into(), frames],
        )?;
        let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), tokens])?;
        let mut downsample_states = Vec::new();
        let mut groups = Vec::new();
        for (i, stage) in self.downsample.iter().enumerate() {
            let spatial = &stage.spatial;
            let shape = [
                1,
                spatial.input_channels as i64,
                spatial.frequency as i64,
                (spatial.kernel[1] - spatial.stride) as i64,
            ];
            let (value, p) = port(
                &mut graph,
                i,
                "downsample",
                &shape,
                DataType::Float32,
                PortMode::Fixed(0),
            )?;
            groups.push(group(format!("audio.downsample.{i}"), vec![p], false));
            downsample_states.push(value);
        }
        let layers = BoundLayers::bind(
            &mut graph,
            &self.layers,
            self.hidden,
            self.downsample.len(),
            "audio.encoder",
        )?;
        let mut op = graph.ops();
        let mut x = mel;
        let mut outputs = Vec::new();
        for ((stage, past), g) in self.downsample.iter().zip(downsample_states).zip(&groups) {
            let spatial = &stage.spatial;
            x = op.onnx(
                "Concat",
                &[(&past).into(), (&x).into()],
                &[("axis", Attribute::Int(3))],
            )?;
            let history = spatial.kernel[1] - spatial.stride;
            let next = op.onnx(
                "Slice",
                &[
                    (&x).into(),
                    Input::Ints(&[-(history as i64)]),
                    Input::Ints(&[i64::MAX]),
                    Input::Ints(&[3]),
                ],
                &[],
            )?;
            outputs.push((g.ports[0].output.clone(), next));
            x = spatial.conv(&mut op, x, spatial.stride)?;
            if let Some(pointwise) = &stage.pointwise {
                x = pointwise.conv(&mut op, x, 1)?;
            }
            x = op.unary("Swish", &x)?;
        }
        let shape = op.shape(&x)?;
        let length = op.onnx(
            "Gather",
            &[(&shape).into(), Input::Ints(&[3])],
            &[("axis", Attribute::Int(0))],
        )?;
        let prefix = op.onnx(
            "Concat",
            &[Input::Ints(&[1, -1]), (&length).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        x = op.reshape(&x, &prefix)?;
        x = op.transpose(&x, &[0, 2, 1])?;
        x = self.downsample_output.forward(&mut op, x)?;
        let (encoded, present, layer_groups) = layers.forward(&mut op, x, &positions)?;
        x = encoded;
        outputs.extend(present);
        groups.extend(layer_groups);
        x = self.final_norm.forward(&mut op, x)?;
        x = self.connector_norm.forward(&mut op, x)?;
        x = self.connector.forward(&mut op, x)?;
        graph.output("inputs_embeds", &x)?;
        for (name, value) in outputs {
            graph.output(&name, &value)?;
        }
        let names: std::collections::BTreeSet<_> = groups.iter().map(|g| g.name.clone()).collect();
        for g in &mut groups {
            g.capabilities.cascade = names.iter().filter(|n| **n != g.name).cloned().collect();
        }
        Ok(BuiltCausalAudio {
            artifact: GraphArtifact {
                graph: graph.finish()?,
                source_bindings: self.sources.clone(),
            },
            state_groups: groups,
            mel_bins: self.mel_bins,
            projected_width: self.projected,
            frame_alignment: self.downsample.iter().map(|s| s.spatial.stride).product(),
        })
    }
}
