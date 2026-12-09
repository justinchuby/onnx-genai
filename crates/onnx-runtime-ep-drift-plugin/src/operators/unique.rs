//! Shared ONNX grouping with a bit-preserving GPU gather for Y.

use std::sync::Arc;

use onnx_runtime_ep_api::{
    EpError, HostOutputBytes, Kernel, KernelSizedOutput, Result, TensorMut, TensorView,
    resources::KernelExecutionContext,
};
use onnx_runtime_ep_cpu::kernels::unique::{UniqueFactory, UniqueGather, UniqueKernel};
use onnx_runtime_ir::{DataType, Node, checked_numel};

use super::{Backend, word_gather::WordGather};

pub(super) fn supports(node: &Node, opset: u64, dtypes: &[DataType]) -> bool {
    node.is_default_domain()
        && node.op_type == "Unique"
        && opset >= 11
        && matches!(node.inputs.as_slice(), [Some(_)])
        && (1..=4).contains(&node.outputs.len())
        && node.outputs[0].is_some()
        && matches!(dtypes, [dtype] if UniqueFactory::supports(*dtype, opset))
        && UniqueFactory.parse(node, opset).is_ok()
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(Unique {
        plan: UniqueFactory.parse(node, opset)?,
        gather: WordGather::new(backend),
    }))
}

struct Unique {
    plan: UniqueKernel,
    gather: WordGather,
}

impl Unique {
    fn gather_values(&self, plan: UniqueGather<'_>) -> Result<HostOutputBytes> {
        let fail = |reason: &str| EpError::KernelFailed(format!("ML Drift Unique: {reason}"));
        let output_len = checked_numel(plan.output_shape)
            .and_then(|count| count.checked_mul(plan.element_size))
            .filter(|&bytes| bytes.div_ceil(4) <= (i32::MAX - 3) as usize)
            .ok_or_else(|| fail("Y exceeds GPU storage limits"))?;
        if output_len == 0 {
            return Ok(Vec::new().into());
        }
        let shape = if let Some(axis) = plan.axis {
            let outer = checked_numel(&plan.input_shape[..axis])
                .ok_or_else(|| fail("axis prefix exceeds addressable storage"))?;
            let inner = checked_numel(&plan.input_shape[axis + 1..])
                .ok_or_else(|| fail("axis suffix exceeds addressable storage"))?;
            [outer, plan.input_shape[axis], inner]
        } else {
            [1, plan.input.len() / plan.element_size, 1]
        };
        let lookup: Vec<_> = plan
            .indices
            .iter()
            .map(|&index| {
                i32::try_from(index).map_err(|_| fail("representative index exceeds GPU limits"))
            })
            .collect::<Result<_>>()?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(output_len)
            .map_err(|_| fail("cannot allocate Y payload"))?;
        output.resize(output_len, 0);
        self.gather
            .run(plan.input, &mut output, shape, &lookup, plan.element_size)?;
        Ok(output.into())
    }
}

impl Kernel for Unique {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> Result<()> {
        Err(EpError::KernelFailed(
            "ML Drift Unique requires kernel-sized outputs".into(),
        ))
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested_outputs: &[bool],
        _: KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        for input in inputs {
            input.validate()?;
        }
        self.plan
            .compute_with_gather(inputs, requested_outputs, |plan| self.gather_values(plan))
    }
}
