//! Dense GPU projections over the original packed weight rows.

use std::sync::Arc;

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView, packed_routed::GroupLayout,
};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape, dequantize_packed::Metadata, packed_matmul,
};

use super::{
    Backend, grouped_matmul::MAX_ELEMENTS, grouped_matmul::PackedProjection, packed_codecs,
};

pub(super) fn matches(node: &Node) -> bool {
    node.domain == RUNTIME_DOMAIN && node.op_type == packed_matmul::OP && node.version == Some(1)
}

fn supported(metadata: &Metadata) -> bool {
    packed_codecs::supports_format(metadata.format())
        && metadata.dtype() == DataType::Float32
        && metadata.elements() <= MAX_ELEMENTS
        && metadata.packed_bytes() <= MAX_ELEMENTS
        && matches!(metadata.shape(), [n, k] if *n > 0 && *k > 0 && k.is_multiple_of(metadata.format().block().0))
}

pub(super) fn accepts_rewrite(node: &Node) -> bool {
    matches(node) && Metadata::from_node(node).is_ok_and(|metadata| supported(&metadata))
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let metadata = Metadata::from_node(node).map_err(EpError::KernelFailed)?;
    if !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || !supported(&metadata)
        || shapes.len() != 2
        || shapes[0].is_empty()
        || shapes[1].len() != 1
        || dtypes != [DataType::Float32, DataType::Uint8]
    {
        return Err(EpError::KernelFailed(
            "ML Drift PackedMatMul requires FLOAT [...,K] and supported packed UINT8 [N,K] weight rows".into(),
        ));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let metadata = Metadata::from_node(node).map_err(EpError::KernelFailed)?;
    if !supported(&metadata) {
        return Err(EpError::KernelFailed(
            "ML Drift PackedMatMul cannot execute this packed format or geometry; use a supported quantized projection".into(),
        ));
    }
    Ok(Box::new(PackedMatMul {
        projection: PackedProjection::new(metadata.format(), backend),
        metadata,
    }))
}

struct PackedMatMul {
    metadata: Metadata,
    projection: PackedProjection,
}

impl Kernel for PackedMatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [activation, packed] = inputs else {
            return Err(EpError::KernelFailed(
                "ML Drift PackedMatMul requires activation and packed weights".into(),
            ));
        };
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift PackedMatMul requires exactly one output".into(),
            ));
        };
        activation.validate()?;
        packed.validate()?;
        output.validate()?;
        let [n, k] = *self.metadata.shape() else {
            unreachable!("packed projection metadata was validated at preparation")
        };
        let Some((&depth, leading)) = activation.shape.split_last() else {
            return Err(EpError::KernelFailed(
                "ML Drift PackedMatMul activation needs a final K dimension".into(),
            ));
        };
        if activation.dtype != DataType::Float32
            || packed.dtype != DataType::Uint8
            || output.dtype != DataType::Float32
            || depth != k
            || packed.shape != [self.metadata.packed_bytes()]
            || output.shape.len() != activation.shape.len()
            || output.shape[..leading.len()] != *leading
            || output.shape.last() != Some(&n)
        {
            return Err(EpError::KernelFailed(
                "ML Drift PackedMatMul expects FLOAT [...,K], UINT8 packed [N,K], and FLOAT [...,N]; bind tensors matching the packed metadata".into(),
            ));
        }
        let rows = leading.iter().try_fold(1_usize, |a, b| a.checked_mul(*b));
        let lanes = rows.and_then(|rows| rows.checked_mul(n));
        let (Some(rows), Some(lanes)) = (rows, lanes) else {
            return Err(EpError::KernelFailed(
                "ML Drift PackedMatMul output shape exceeds addressable size; reduce the input batch".into(),
            ));
        };
        if rows > MAX_ELEMENTS || lanes > MAX_ELEMENTS {
            return Err(EpError::KernelFailed(
                "ML Drift PackedMatMul exceeds signed GPU indexing limits; reduce the input batch"
                    .into(),
            ));
        }
        if lanes == 0 {
            return Ok(());
        }
        let mut routes = Vec::new();
        routes.try_reserve_exact(rows).map_err(|error| {
            EpError::KernelFailed(format!(
                "ML Drift PackedMatMul cannot allocate {rows} routing entries: {error}; reduce the input batch"
            ))
        })?;
        routes.resize(rows, 0);
        self.projection.run(
            activation,
            packed,
            output,
            GroupLayout {
                k,
                n,
                groups: 1,
                selections: 1,
                routes: rows,
                lanes,
                transposed: true,
                bias: false,
            },
            &routes,
        )
    }
}
