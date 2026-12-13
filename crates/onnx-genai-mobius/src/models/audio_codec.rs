//! Streaming finite-scalar codebook decoder and causal polar-spectrum generator.
use super::{causal_stack::BoundLayers, lfm3::Layer};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, Parameter},
    component::{GraphArtifact, TensorBinding},
    nn::{self, Linear, RmsNorm},
};
use onnx_genai_metadata::DecoderStateGroup;
use onnx_runtime_ir::DataType;

pub(crate) struct AudioCodec {
    pub codebooks: usize,
    pub vocabulary: usize,
    pub levels: usize,
    pub hidden: usize,
    pub frame_stack: usize,
    pub codebook: Parameter,
    pub quant_projection: Linear,
    pub input_projection: Linear,
    pub layers: Vec<Layer>,
    pub final_norm: RmsNorm,
    pub output: Linear,
    pub sources: Vec<TensorBinding>,
}

pub struct BuiltAudioCodec {
    pub artifact: GraphArtifact,
    pub state_groups: Vec<DecoderStateGroup>,
    pub codebooks: usize,
    /// EOS is not a codec input. The orchestrator removes it before invocation.
    pub vocabulary: usize,
    pub positions_per_frame: usize,
    pub spectrum_bins: usize,
}

impl AudioCodec {
    pub(crate) fn build(&self, limits: Limits) -> Result<BuiltAudioCodec> {
        let mut graph = GraphBuilder::new(limits);
        let frames = graph.symbol("audio_frames")?;
        let positions = graph.symbol("codec_positions")?;
        let codes = graph.input(
            "codes",
            DataType::Int64,
            vec![1.into(), frames, self.codebooks.into()],
        )?;
        let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), positions])?;
        let layers = BoundLayers::bind(&mut graph, &self.layers, self.hidden, 0, "audio.codec")?;
        let mut op = graph.ops();
        let x = nn::read_parameter_rows(&mut op, &self.codebook, &codes, DataType::Float32)?;
        let x = op.reshape_to(&x, &[1, -1, (self.codebooks * self.levels) as i64])?;
        let x = self.quant_projection.forward(&mut op, x)?;
        let x = self.input_projection.forward(&mut op, x)?;
        let x = op.onnx("Unsqueeze", &[(&x).into(), Input::Ints(&[2])], &[])?;
        let x = op.onnx(
            "Tile",
            &[
                (&x).into(),
                Input::Ints(&[1, 1, self.frame_stack as i64, 1]),
            ],
            &[],
        )?;
        let x = op.reshape_to(&x, &[1, -1, self.hidden as i64])?;
        let (x, states, mut groups) = layers.forward(&mut op, x, &positions)?;
        let x = self.final_norm.forward(&mut op, x)?;
        let polar = self.output.forward(&mut op, x)?;
        graph.output("polar", &polar)?;
        for (name, state) in states {
            graph.output(&name, &state)?;
        }
        let names: std::collections::BTreeSet<_> = groups.iter().map(|g| g.name.clone()).collect();
        for g in &mut groups {
            g.capabilities.cascade = names.iter().filter(|n| **n != g.name).cloned().collect();
        }
        Ok(BuiltAudioCodec {
            artifact: GraphArtifact {
                graph: graph.finish()?,
                source_bindings: self.sources.clone(),
            },
            state_groups: groups,
            codebooks: self.codebooks,
            vocabulary: self.vocabulary,
            positions_per_frame: self.frame_stack,
            spectrum_bins: self.output.output_width() / 2,
        })
    }
}
