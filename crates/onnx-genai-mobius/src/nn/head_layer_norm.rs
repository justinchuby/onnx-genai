//! Per-head feature LayerNorm with original [heads,width] affine scales.
use super::*;
/// Normalize only the final feature axis, then apply the independently authored
/// scale for every head. Inputs are [...,heads,width]; no source repacking.
#[derive(Clone)]
pub struct HeadLayerNorm {
    scale: Parameter,
    epsilon: f32,
}
impl HeadLayerNorm {
    pub fn new(scale: Parameter, epsilon: f32) -> Result<Self> {
        scale.validate_geometry()?;
        let shape = &scale.binding().logical_shape;
        if shape.len() != 2
            || shape.contains(&0)
            || shape.iter().any(|&d| i64::try_from(d).is_err())
            || !epsilon.is_finite()
            || epsilon <= 0.
        {
            return Err(invalid(format!(
                "per-head LayerNorm scale {:?} has shape {shape:?}/epsilon {epsilon}; supply original positive INT64-sized [heads,width] scales and finite positive epsilon",
                scale.binding().name
            )));
        }
        Ok(Self { scale, epsilon })
    }
}
impl Module for HeadLayerNorm {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        let info = op
            .type_info(&input)?
            .ok_or_else(|| invalid("per-head LayerNorm requires declared input shape"))?;
        if info.dtype != DataType::Float32 {
            return Err(invalid(format!(
                "per-head LayerNorm input dtype {:?} differs from its Float32 computation contract for scale {:?}; explicitly cast the actual activation before calling this module",
                info.dtype,
                self.scale.binding().name
            )));
        }
        let shape = &self.scale.binding().logical_shape;
        if info.shape.len() < 2
            || info.shape[info.shape.len() - 2].as_const() != Some(shape[0] as i64)
            || info.shape.last().and_then(|d| d.as_const()) != Some(shape[1] as i64)
        {
            return Err(invalid(format!(
                "per-head LayerNorm input {:?} does not end in original scale {:?} [heads,width]={shape:?}; preserve actual head geometry before normalization",
                info.shape,
                self.scale.binding().name
            )));
        }
        let normalized = super::unit_layer_normalize(op, input, self.epsilon, DataType::Float32)?;
        let scale = read_parameter(op, &self.scale, DataType::Float32)?;
        op.mul(&normalized, &scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        builder::{GraphBuilder, Limits},
        component::TensorBinding,
    };
    fn module(width: usize) -> Result<HeadLayerNorm> {
        HeadLayerNorm::new(
            Parameter::new(TensorBinding {
                name: "original/head-scale".into(),
                storage_dtype: DataType::Float32,
                storage_shape: vec![2, width],
                logical_shape: vec![2, width],
                packed_format: None,
            }),
            0.00001,
        )
    }
    fn builder() -> GraphBuilder {
        GraphBuilder::new(Limits {
            max_nodes: 32,
            max_inline_bytes: 64,
        })
    }
    #[test]
    fn head_layer_norm_refuses_dtype_before_emitting_then_healthy_retry() -> Result<()> {
        let norm = module(8)?;
        for dtype in [DataType::Float16, DataType::Int32] {
            let mut graph = builder();
            let x = graph.input("x", dtype, vec![1.into(), 1.into(), 2.into(), 8.into()])?;
            // Establish the sole Identity output alias before refusal; the
            // module must add neither a node nor an initializer afterwards.
            graph.output("unchanged", &x)?;
            let error = norm.forward(&mut graph.ops(), x.clone()).unwrap_err();
            assert!(error.to_string().contains("Float32 computation contract"));
            let graph = graph.finish()?;
            assert_eq!(
                graph.num_nodes(),
                1,
                "only the pre-existing public output alias may exist"
            );
            assert!(graph.initializers().is_empty());
        }
        let mut graph = builder();
        let x = graph.input(
            "x",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into(), 8.into()],
        )?;
        let y = norm.forward(&mut graph.ops(), x)?;
        graph.output("y", &y)?;
        let graph = graph.finish()?;
        assert!(graph.num_nodes() > 0);
        assert!(
            graph
                .initializers()
                .keys()
                .any(|id| graph.value(*id).name.as_deref() == Some("original/head-scale"))
        );
        Ok(())
    }
    #[test]
    fn head_layer_norm_large_declared_width_emits_only_bounded_scalar_shape_literals() -> Result<()>
    {
        let width = 1_000_000_000usize;
        let norm = module(width)?;
        let mut graph = builder();
        let x = graph.input(
            "x",
            DataType::Float32,
            vec![1.into(), 1.into(), 2.into(), width.into()],
        )?;
        let y = norm.forward(&mut graph.ops(), x)?;
        graph.output("y", &y)?;
        let graph = graph.finish()?;
        let inline = graph
            .initializers()
            .values()
            .filter_map(|w| {
                if let onnx_runtime_ir::WeightRef::Inline(t) = w {
                    Some(t.data.len())
                } else {
                    None
                }
            })
            .sum::<usize>();
        assert!(
            inline == 4,
            "unit scale must remain one shared scalar, never allocate declared-width host bytes"
        );
        Ok(())
    }
    #[test]
    fn non_affine_layer_norm_refuses_before_scalar_commit_then_retries_with_shared_unit()
    -> Result<()> {
        for epsilon in [0., -1., f32::NAN, f32::INFINITY] {
            let error = LayerNorm::without_affine(epsilon, DataType::Float32)
                .err()
                .unwrap();
            assert!(error.to_string().contains("epsilon"), "{error}");
        }
        let norm = LayerNorm::without_affine(0.00001, DataType::Float32)?;
        let mut graph = builder();
        for (name, shape) in [
            ("zero_feature", vec![2.into(), 0.into()]),
            ("scalar", vec![]),
        ] {
            let input = graph.input(name, DataType::Float32, shape)?;
            let error = norm.forward(&mut graph.ops(), input).unwrap_err();
            assert!(error.to_string().contains("LayerNorm"), "{error}");
        }
        let wrong = graph.input("wrong", DataType::Float16, vec![1.into(), 4.into()])?;
        let error = norm.forward(&mut graph.ops(), wrong).unwrap_err();
        assert!(
            error.to_string().contains("Float16") && error.to_string().contains("Float32"),
            "{error}"
        );
        let input = graph.input("healthy", DataType::Float32, vec![1.into(), 4.into()])?;
        let a = norm.forward(&mut graph.ops(), input.clone())?;
        let b = norm.forward(&mut graph.ops(), input)?;
        graph.output("a", &a)?;
        graph.output("b", &b)?;
        let graph = graph.finish()?;
        assert_eq!(
            graph.num_nodes(),
            2,
            "only the two healthy standard normalization operations"
        );
        assert_eq!(
            graph.initializers().len(),
            1,
            "one scalar shared across actual norm calls; no failed-call constant"
        );
        assert!(
            matches!(graph.initializers().values().next().unwrap(),onnx_runtime_ir::WeightRef::Inline(t) if t.data.len()==4)
        );
        Ok(())
    }
}
