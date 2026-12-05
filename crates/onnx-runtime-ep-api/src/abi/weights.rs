use super::host::{HostInitializer, HostTensorTypeAndShapeInfo};
use onnx_runtime_ir::graph_rewrite::InitializerResolver;
use onnx_runtime_ir::{DataType, WeightRef};
use std::sync::Arc;

/// Project original immutable storage only. ABI projection never opens a file,
/// maps another copy, or independently funds a payload.
pub(super) fn host_ort_value_for_weight(
    weight: &WeightRef,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<Option<Arc<HostInitializer>>, String> {
    if let WeightRef::Unresolved { .. } = weight {
        return Ok(None);
    }
    let (dtype, dims) = (weight.dtype(), weight.dims());
    let tensor = HostTensorTypeAndShapeInfo::concrete(dtype, dims)?;
    if let WeightRef::Inline(value) = weight
        && dtype == DataType::String
    {
        if value.checked_numel() != Some(value.strings.len()) {
            return Err("string initializer element count differs from its shape; repair the initializer payload".into());
        }
        return Ok(Some(HostInitializer::strings(
            tensor,
            value.strings.to_vec(),
        )));
    }
    let bytes = match weight {
        WeightRef::Inline(value) => Some(value.data.clone()),
        WeightRef::External { .. } => resolver.and_then(|resolver| resolver.retained_bytes(weight)),
        WeightRef::Unresolved { .. } => unreachable!(),
    }.ok_or_else(|| format!("initializer {weight:?} has no retained original backing; supply the model's loader InitializerResolver with retained_bytes before plugin capability discovery or compilation"))?;
    let required = onnx_runtime_ir::checked_expected_bytes(dtype, dims)
        .ok_or_else(|| format!("initializer {dtype:?} shape {dims:?} storage span overflows; repair its shape before plugin compilation"))?;
    if bytes.len() < required {
        return Err(format!(
            "initializer {dtype:?} shape {dims:?} requires {required} storage bytes but its retained original backing has {}; repair the initializer or its external range before plugin compilation",
            bytes.len()
        ));
    }
    Ok(Some(HostInitializer::numeric(tensor, bytes)))
}
