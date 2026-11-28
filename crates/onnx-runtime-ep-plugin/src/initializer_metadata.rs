//! Immutable callback metadata promoted into owned IR facts. No ORT pointer
//! escapes the reader, and original boundaries and lexical identities survive.
use onnx_runtime_ir::Graph;
use std::{borrow::Cow, collections::HashMap, sync::Arc};

/// Give copied immutable metadata an internal initializer identity. Keep ORT's
/// original boundary IDs/order and lexical names, including unused inputs.
pub(crate) fn seed_metadata<'a>(
    original: &'a Graph,
    metadata: &HashMap<String, Arc<onnx_runtime_ir::TensorData>>,
) -> Cow<'a, Graph> {
    let mut graph = Cow::Borrowed(original);
    for (value, info) in original.values.iter() {
        if info.producer.is_some() {
            continue;
        }
        let Some(tensor) = info.name.as_ref().and_then(|name| metadata.get(name)) else {
            continue;
        };
        if info.dtype != tensor.dtype
            || onnx_runtime_ir::as_static_shape(&info.shape).as_deref()
                != Some(tensor.dims.as_slice())
        {
            continue;
        }
        let uses = original.uses(value);
        if uses.is_empty() {
            continue;
        }
        let graph = graph.to_mut();
        let initializer = graph.create_value(
            tensor.dtype,
            onnx_runtime_ir::static_shape(tensor.dims.iter().copied()),
        );
        graph.set_initializer(
            initializer,
            onnx_runtime_ir::WeightRef::Inline(Arc::clone(tensor)),
        );
        for (node, slot) in uses {
            graph.replace_input(node, slot as usize, Some(initializer));
        }
    }
    graph
}
