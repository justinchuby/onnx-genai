// Test-only prototype of a hosted embedding producer. It assumes the worker
// has already admitted the tape, rotary seed, feature rows and continuation
// range. The graph itself is not a request-validation or ownership boundary.
pub(super) fn mrope_embedding_fixture(
    table: nxrt_mobius::component::TensorBinding,
) -> nxrt_mobius::Result<nxrt_mobius::component::GraphArtifact> {
    use nxrt_ir::{Attribute, DataType};
    use nxrt_mobius::{
        builder::{GraphBuilder, Input, Limits, Module, Parameter},
        component::GraphArtifact,
        models::embedding::{FeatureSpan, FeatureSplice, SpliceInputs, TokenEmbedding},
    };

    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 4096,
    });
    let text_rows = graph.symbol("text_tokens")?;
    let feature_rows = graph.symbol("features")?;
    let prefill_rows = graph.symbol("prefill_rows")?;
    let ids = graph.input("token_ids", DataType::Int64, vec![1.into(), text_rows])?;
    let features = graph.input(
        "features",
        DataType::Float32,
        vec![feature_rows, table.logical_shape[1].into()],
    )?;
    let insert_at = graph.input("insert_at", DataType::Int64, vec![1.into()])?;
    let iteration = graph.input("iteration", DataType::Int64, vec![1.into()])?;
    let offset = graph.input("position_offset", DataType::Int64, vec![1.into()])?;
    let planned = graph.input(
        "prefill_position_ids",
        DataType::Int64,
        vec![3.into(), 1.into(), prefill_rows],
    )?;
    let mut op = graph.ops();
    let embeddings = TokenEmbedding::new(Parameter::new(table.clone()))?.forward(&mut op, ids)?;
    let embeddings = FeatureSplice::dynamic().forward(
        &mut op,
        SpliceInputs {
            embeddings,
            span: FeatureSpan {
                features,
                insert_at,
                iteration: iteration.clone(),
            },
        },
    )?;
    let first = op.onnx("Equal", &[Input::Value(&iteration), Input::I64(0)], &[])?;
    let planned_end = op.onnx(
        "Where",
        &[Input::Value(&first), Input::Ints(&[i64::MAX]), Input::Ints(&[0])],
        &[],
    )?;
    let prefill = op.onnx(
        "Slice",
        &[Input::Value(&planned), Input::Ints(&[0]), Input::Value(&planned_end), Input::Ints(&[2])],
        &[],
    )?;
    let shape = op.shape(&embeddings)?;
    let length = op.onnx(
        "Gather",
        &[Input::Value(&shape), Input::Ints(&[1])],
        &[("axis", Attribute::Int(0))],
    )?;
    let text_rows = op.onnx(
        "Where",
        &[Input::Value(&first), Input::Ints(&[0]), Input::Value(&length)],
        &[],
    )?;
    let next = op.add(&offset, &text_rows)?;
    let offset_scalar = op.reshape_to(&offset, &[])?;
    let next_scalar = op.reshape_to(&next, &[])?;
    let text = op.onnx(
        "Range",
        &[Input::Value(&offset_scalar), Input::Value(&next_scalar), Input::I64(1)],
        &[],
    )?;
    let text = op.onnx("Unsqueeze", &[Input::Value(&text), Input::Ints(&[0, 1])], &[])?;
    let text = op.onnx("Tile", &[Input::Value(&text), Input::Ints(&[3, 1, 1])], &[])?;
    let positions = op.onnx(
        "Concat",
        &[Input::Value(&prefill), Input::Value(&text)],
        &[("axis", Attribute::Int(2))],
    )?;
    graph.output("inputs_embeds", &embeddings)?;
    graph.output("position_ids", &positions)?;
    graph.output("next_position", &next)?;
    Ok(GraphArtifact {
        graph: graph.finish()?,
        source_bindings: vec![table],
    })
}
