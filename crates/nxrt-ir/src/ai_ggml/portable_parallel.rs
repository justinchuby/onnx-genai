//! Standard tensor operations for the multi-output projection wire signature.

use super::{emit_float_node, glu_scalar, int64_vector};
use crate::{
    Attribute, DataType, Graph, Node, ValueId,
    dequantize_packed::Format,
    packed_matmul::{ProjectionStage, parallel_metadata},
};

pub fn expand(graph: &mut Graph, node: &Node) -> Option<()> {
    let metadata = parallel_metadata(node).ok()?;
    let mut inputs = node.inputs.iter().flatten().copied();
    let mut outputs = node.outputs.iter().flatten().copied();
    let x = inputs.next()?;
    let mut projected = Vec::with_capacity(metadata.banks.len());
    for (index, (&(width, dtype), bank)) in metadata.banks.iter().zip(inputs.by_ref()).enumerate() {
        let output = if metadata
            .stage
            .as_ref()
            .is_none_or(|stage| stage.retains_bank(index))
        {
            Some(outputs.next()?)
        } else {
            None
        };
        projected.push(project(
            graph,
            x,
            bank,
            width,
            metadata.depth,
            dtype,
            output,
        ));
    }
    let Some(stage) = metadata.stage else {
        return Some(());
    };
    let bank = inputs.next()?;
    let output = outputs.next()?;
    let dtype = stage.down_dtype();
    let width = stage.down_width();
    match stage {
        ProjectionStage::SwiGlu(stage) => {
            let gate = projected[stage.gate];
            let up = projected[stage.up];
            let input = emit_float_node(graph, "SwiGLU", 29, vec![Some(gate), Some(up)]);
            project(
                graph,
                input,
                bank,
                width,
                metadata.banks[stage.gate].0,
                dtype,
                Some(output),
            );
        }
        ProjectionStage::SliceSwish(stage) => {
            let start = int64_vector(graph, &[stage.start as i64]);
            let end = int64_vector(graph, &[(stage.start + stage.width) as i64]);
            let axis = int64_vector(graph, &[1]);
            let slice = emit_float_node(
                graph,
                "Slice",
                29,
                vec![Some(projected[0]), Some(start), Some(end), Some(axis)],
            );
            let divisor = glu_scalar(graph, stage.divisor);
            let slice = emit_float_node(graph, "Div", 29, vec![Some(slice), Some(divisor)]);
            let slice = emit_float_node(graph, "Swish", 29, vec![Some(slice)]);
            if stage.mean_groups == 1 {
                project(graph, slice, bank, width, stage.width, dtype, Some(output));
            } else {
                let down = project(graph, slice, bank, width, stage.width, dtype, None);
                let gate = emit_float_node(graph, "Sigmoid", 29, vec![Some(down)]);
                let product = emit_float_node(graph, "Mul", 29, vec![Some(gate), Some(x)]);
                let shape = int64_vector(
                    graph,
                    &[
                        0,
                        stage.mean_groups as i64,
                        (width / stage.mean_groups) as i64,
                    ],
                );
                let groups =
                    emit_float_node(graph, "Reshape", 29, vec![Some(product), Some(shape)]);
                let mut mean = Node::new(
                    node.id,
                    "ReduceMean",
                    vec![Some(groups), Some(axis)],
                    vec![output],
                );
                mean.version = Some(29);
                mean.attributes.insert("keepdims".into(), Attribute::Int(0));
                graph.insert_node(mean);
            }
        }
    }
    Some(())
}

fn project(
    graph: &mut Graph,
    x: ValueId,
    bank: ValueId,
    width: usize,
    depth: usize,
    dtype: DataType,
    output: Option<ValueId>,
) -> ValueId {
    let mut weights = bank;
    if dtype == DataType::Uint8 {
        weights = super::emit_node(
            graph,
            "DequantizePacked",
            29,
            vec![Some(bank)],
            DataType::Float32,
            [
                ("format", Attribute::String(Format::Q8_0.name().into())),
                ("shape", Attribute::Ints(vec![width as i64, depth as i64])),
            ],
        );
    } else if dtype != DataType::Float32 {
        weights = super::emit_node(
            graph,
            "Cast",
            29,
            vec![Some(bank)],
            DataType::Float32,
            [("to", Attribute::Int(i64::from(DataType::Float32.to_onnx())))],
        );
    }
    let weights = super::emit_node(
        graph,
        "Transpose",
        29,
        vec![Some(weights)],
        DataType::Float32,
        [("perm", Attribute::Ints(vec![1, 0]))],
    );
    let inputs = vec![Some(x), Some(weights)];
    if let Some(output) = output {
        let mut projection = Node::new(crate::NodeId(0), "MatMul", inputs, vec![output]);
        projection.version = Some(29);
        graph.insert_node(projection);
        output
    } else {
        emit_float_node(graph, "MatMul", 29, inputs)
    }
}
