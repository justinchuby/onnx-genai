//! Canonical ONNX schema messages shared by the IR and loader.
//!
//! The loader reexports these exact generated types and descriptors, so
//! consumers share one protobuf schema without depending on the loader.

#![allow(clippy::all, missing_docs, non_snake_case)]

include!(concat!(env!("OUT_DIR"), "/onnx.rs"));

/// Materialize proto3-omitted zero/empty defaults on a typed literal scalar
/// `AttributeProto` so legacy proto3 declarations compare equal to canonical
/// templates whose scalar fields carry explicit wire presence (`Some(0)`,
/// `Some(0.0)`, `Some(b"")`).
pub(crate) fn normalize_legacy_scalar_defaults(attr: &mut AttributeProto) {
    use attribute_proto::AttributeType;
    if !attr.ref_attr_name.is_empty() {
        return;
    }
    match AttributeType::try_from(attr.r#type).ok() {
        Some(AttributeType::Int) if attr.i.is_none() => attr.i = Some(0),
        Some(AttributeType::Float) if attr.f.is_none() => attr.f = Some(0.0),
        Some(AttributeType::String) if attr.s.is_none() => attr.s = Some(Vec::new()),
        _ => {}
    }
}

pub(crate) fn normalize_legacy_graph_attributes(graph: &mut GraphProto) {
    for node in &mut graph.node {
        for attr in &mut node.attribute {
            normalize_legacy_attribute_tree(attr);
        }
    }
}

pub(crate) fn normalize_legacy_attribute_tree(attr: &mut AttributeProto) {
    normalize_legacy_scalar_defaults(attr);
    if let Some(g) = attr.g.as_mut() {
        normalize_legacy_graph_attributes(g);
    }
    for g in &mut attr.graphs {
        normalize_legacy_graph_attributes(g);
    }
}

pub(crate) fn normalize_legacy_function_attributes(function: &mut FunctionProto) {
    for attr in &mut function.attribute_proto {
        normalize_legacy_attribute_tree(attr);
    }
    for node in &mut function.node {
        for attr in &mut node.attribute {
            normalize_legacy_attribute_tree(attr);
        }
    }
}
