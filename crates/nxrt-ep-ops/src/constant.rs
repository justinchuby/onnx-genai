//! Portable Host materialization for numeric ONNX Constant values.

use nxrt_ep_api::kernel::check_arity;
use nxrt_ep_api::tensor::host_payload::HostInlineTensor;
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, Node, TensorData};

pub struct ConstantFactory;

impl KernelFactory for ConstantFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let value = numeric_value(node).ok_or_else(|| {
            "Constant: no supported value attribute; supply a dense numeric value".to_owned()
        });
        let kernel = value.and_then(|value| {
            // The IR can store packed types that the numeric Constant schema
            // does not admit, such as FLOAT6.
            if (value.dtype.byte_size() == 0 || value.dtype.is_sub_byte())
                && !matches!(
                    value.dtype,
                    DataType::Int4
                        | DataType::Uint4
                        | DataType::Float4E2M1
                        | DataType::Int2
                        | DataType::Uint2
                )
            {
                return Err(format!(
                    "Constant: unsupported tensor dtype {:?}; supply a supported numeric dtype",
                    value.dtype
                ));
            }
            Ok(HostInlineTensor::new("Constant", value))
        });
        Ok(Box::new(Constant(kernel)))
    }
}

struct Constant(std::result::Result<HostInlineTensor, String>);

/// Decode dense numeric Constant syntax. Tensor attributes retain their
/// shared payload rather than copying the stored bytes.
pub fn numeric_value(node: &Node) -> Option<TensorData> {
    if let Some(Attribute::Tensor(value)) = node.attr("value") {
        return Some(value.clone());
    }
    if let Some(value) = node.attr("value_float").and_then(Attribute::as_float) {
        return Some(TensorData::from_raw(
            DataType::Float32,
            vec![],
            value.to_le_bytes().to_vec(),
        ));
    }
    if let Some(Attribute::Floats(values)) = node.attr("value_floats") {
        return Some(TensorData::from_raw(
            DataType::Float32,
            vec![values.len()],
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ));
    }
    if let Some(value) = node.attr("value_int").and_then(Attribute::as_int) {
        return Some(TensorData::from_raw(
            DataType::Int64,
            vec![],
            value.to_le_bytes().to_vec(),
        ));
    }
    node.attr("value_ints")
        .and_then(Attribute::as_ints)
        .map(|values| {
            TensorData::from_raw(
                DataType::Int64,
                vec![values.len()],
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            )
        })
}

impl Kernel for Constant {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        match &self.0 {
            Ok(writer) => writer.execute(inputs, outputs),
            Err(error) => {
                check_arity("Constant", inputs, outputs, 0, 0, 1)?;
                Err(EpError::KernelFailed(error.clone()))
            }
        }
    }
}
