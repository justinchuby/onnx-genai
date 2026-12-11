//! Standard ONNX fallbacks for GGML wire operators.

use crate::{Attribute, DataType, Dim, Graph, Node, TensorData, WeightRef};

/// Populate a standalone graph body around a remapped GGML call.
pub fn lower_portable_body(body: &mut Graph, lowered: Node) -> Option<()> {
    let owner = body.insert_node(lowered);
    let lowered = body.node(owner).clone();
    let mut last = super::lower(body, &lowered).ok()?;
    if last.domain == crate::RUNTIME_DOMAIN && last.op_type == crate::dequantize_packed_gather::OP {
        let [Some(packed), Some(indices)] = last.inputs.as_slice() else {
            return None;
        };
        let metadata = crate::dequantize_packed::Metadata::from_node(&last).ok()?;
        let decoded = body.create_value(
            metadata.dtype(),
            metadata.shape().iter().copied().map(Dim::Static).collect(),
        );
        let mut decode = Node::new(
            last.id,
            "DequantizePacked",
            vec![Some(*packed)],
            vec![decoded],
        );
        let batch = last
            .attributes
            .remove("batch_dims")
            .and_then(|attr| attr.as_int())
            .unwrap_or(0);
        decode.attributes = std::mem::take(&mut last.attributes);
        decode.version = Some(29);
        body.insert_node(decode);
        last.domain.clear();
        last.op_type = "Gather".into();
        last.version = Some(29);
        let mut indices = *indices;
        if batch > 0 {
            let mut index_shape = body.value(indices).tensor_shape()?.clone();
            if body.value(indices).dtype != DataType::Int64 {
                let cast_indices = body.create_value(DataType::Int64, index_shape.clone());
                let mut cast = Node::new(last.id, "Cast", vec![Some(indices)], vec![cast_indices]);
                cast.version = Some(29);
                cast.attributes.insert(
                    "to".into(),
                    Attribute::Int(i64::from(DataType::Int64.to_onnx())),
                );
                body.insert_node(cast);
                indices = cast_indices;
            }
            let axes = body.create_value(DataType::Int64, vec![Dim::Static(1)]);
            body.initializers.insert(
                axes,
                WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    (-1_i64).to_le_bytes().to_vec(),
                ))),
            );
            index_shape.push(Dim::Static(1));
            let tuples = body.create_value(DataType::Int64, index_shape);
            let mut unsqueeze = Node::new(
                last.id,
                "Unsqueeze",
                vec![Some(indices), Some(axes)],
                vec![tuples],
            );
            unsqueeze.version = Some(29);
            body.insert_node(unsqueeze);
            indices = tuples;
            last.op_type = "GatherND".into();
            last.attributes
                .insert("batch_dims".into(), Attribute::Int(batch));
        }
        last.inputs = vec![Some(decoded), Some(indices)];
    }
    if last.domain == crate::RUNTIME_DOMAIN && last.op_type == crate::packed_matmul::PARALLEL_OP {
        body.remove_node(owner);
        super::portable_parallel::expand(body, &last)?;
    } else {
        body.replace_node(owner, last);
    }
    let projections: Vec<_> = body.nodes.keys().collect();
    for id in projections {
        let node = body.node(id);
        if node.domain != crate::RUNTIME_DOMAIN {
            continue;
        }
        let node = node.clone();
        let expanded = if node
            .attr(crate::packed_arithmetic::ATTRIBUTE)
            .and_then(Attribute::as_str)
            == Some("q8_0")
        {
            super::portable_q8::expand(body, &node)?
        } else if crate::quantized_grouped::skips_negative_one(&node) {
            super::portable_routed::expand(body, &node)?
        } else if super::unary::Kind::parse(&node.op_type).is_some() {
            super::portable_unary::expand(body, &node)?
        } else if super::normalization::Kind::parse(&node.op_type).is_some() {
            super::portable_norm::expand(body, &node)?
        } else if super::reduction::Reduction::parse(&node.op_type).is_some()
            || matches!(
                node.op_type.as_str(),
                super::REPEAT_BACK | super::GET_ROWS_BACK
            )
        {
            super::portable_reduce::expand(body, &node)?
        } else if matches!(
            node.op_type.as_str(),
            super::selection::TOP_K | super::selection::ARG_SORT
        ) {
            super::portable_selection::expand(body, &node)?
        } else if node.op_type == super::geometry::UPSCALE {
            super::portable_upscale::expand(body, &node)?
        } else if node.op_type == super::IM2COL_BACK {
            super::im2col::expand_portable_back(body, &node)?
        } else if node.op_type == super::POOL_2D_BACK {
            super::portable_pool::expand(body, &node)?
        } else if matches!(
            node.op_type.as_str(),
            super::PACKED_ADD | super::movement::PACKED_CPY
        ) {
            super::portable_requantize::expand(body, &node)?
        } else {
            continue;
        };
        body.replace_node(id, expanded);
    }
    Some(())
}
