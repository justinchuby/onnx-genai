use std::collections::HashMap;

use onnx_runtime_ir::{DataType, Graph, NodeId, ValueId};

use super::Result;
use super::builder::{Builder, Scalar, Tensor, Value};
use super::graph::tensor;

#[derive(Default)]
pub(super) struct TailLayouts {
    pub inputs: HashMap<ValueId, Tensor>,
    pub outputs: HashMap<ValueId, Tensor>,
    pub concats: HashMap<NodeId, ValueId>,
}

impl TailLayouts {
    pub fn recognize(graph: &Graph) -> Result<Self> {
        let mut layouts = Self::default();
        for &past in graph.inputs() {
            let value = graph.value(past);
            let Some(name) = value
                .name
                .as_deref()
                .and_then(|s| s.strip_prefix("past_state."))
            else {
                continue;
            };
            if !name.ends_with(".tail")
                || value.dtype() != DataType::Float32
                || graph.outputs().contains(&past)
            {
                continue;
            }
            let present_name = format!("present_state.{name}");
            let Some(present) = graph.outputs().iter().copied().find(|&id| {
                let current = graph.value(id);
                current.name.as_deref() == Some(present_name.as_str())
                    && current.dtype() == value.dtype()
                    && current.shape() == value.shape()
            }) else {
                continue;
            };
            let uses = graph.uses(past);
            let [(concat, 0)] = uses.as_slice() else {
                continue;
            };
            let node = graph.node(*concat);
            let ([Some(first), Some(suffix)], [Some(joined)]) =
                (node.inputs.as_slice(), node.outputs.as_slice())
            else {
                continue;
            };
            if *first != past
                || !node.is_default_domain()
                || node.op_type != "Concat"
                || !node.overload.is_empty()
                || node.has_runtime_artifact()
                || graph.effective_opset(node).is_none_or(|opset| opset < 4)
                || node.attributes.len() != 1
                || node.attr("axis").and_then(|v| v.as_int()) != Some(1)
                || [suffix, joined]
                    .into_iter()
                    .any(|&id| graph.value(id).dtype() != DataType::Float32)
            {
                continue;
            }
            let [1, 1, rows, channels] = tensor(graph, past)?.shape() else {
                continue;
            };
            let [1, 1, suffix_rows, suffix_channels] = tensor(graph, *suffix)?.shape() else {
                continue;
            };
            let [1, 1, joined_rows, joined_channels] = tensor(graph, *joined)?.shape() else {
                continue;
            };
            let Some(words) = rows.checked_mul(channels) else {
                continue;
            };
            if channels % 4 != 0
                || channels != suffix_channels
                || channels != joined_channels
                || rows.checked_add(suffix_rows) != Some(joined_rows)
                || words < 1024
            {
                continue;
            }
            // A flat port retains the dense byte order used by session state.
            let wire = Tensor::new([1, 1, 1, words], Scalar::F32)?;
            layouts.inputs.insert(past, wire);
            layouts.outputs.insert(present, wire);
            layouts.concats.insert(*concat, past);
        }
        Ok(layouts)
    }
}

pub(super) fn concat(
    builder: &mut Builder,
    tail: &Value,
    suffix: &Value,
    tail_shape: Tensor,
    output: Tensor,
) -> Result<Value> {
    let [_, _, rows, channels] = tail_shape.shape();
    let [_, _, width, _] = output.shape();
    let slices = channels / 4;
    let code = format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= {width} || slice >= {slices}) return;
  float4 data;
  if (row < {rows}) {{
    data = args.tail.Read(0, 0, row * {slices} + slice);
  }} else {{
    data = args.suffix.Read(row - {rows}, 0, slice);
  }}
  args.output.Write(data, row, 0, slice);
}}
"#
    );
    // The recognizer proves matching channels and that both row ranges are in bounds.
    let result = unsafe {
        builder.shader(
            &code,
            &[(c"tail", tail), (c"suffix", suffix)],
            &[(c"output", output)],
            Some([width as u32, 1, slices as u32]),
            None,
        )?
    };
    Ok(result[0].clone())
}
