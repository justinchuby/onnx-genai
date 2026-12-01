use super::{BankFormat, banks};
use super::{RoutedMoe, Semantics, error_for};
use crate::kernels::typed_workspace::ValueIndexWorkspace;
use onnx_runtime_ep_api::{OutputMetadata, Result, TensorMetadata};
use onnx_runtime_ir::DataType;

pub(super) struct Geometry {
    pub(super) op: &'static str,
    pub(super) tokens: usize,
    pub(super) experts: usize,
    pub(super) hidden: usize,
    pub(super) intermediate: usize,
    pub(super) inter2: usize,
    output: usize,
}
impl Geometry {
    pub(super) fn new<S: Semantics>(
        config: &RoutedMoe<S>,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<Self> {
        let [x, router, w1, s1, z1, w2, s2, z2] = inputs else {
            return Err(error_for(
                S::OP,
                format!(
                    "expected 8 activation/router/bank slots, received {}; bind both packed banks and optional zero slots",
                    inputs.len()
                ),
            ));
        };
        if !x.present
            || !router.present
            || x.dtype != DataType::Float32
            || router.dtype != DataType::Float32
            || !S::ACTIVATION_RANKS.contains(&x.shape.len())
        {
            return Err(error_for(
                S::OP,
                format!(
                    "X {:?} {:?} and router {:?} {:?} must be present FLOAT with activation rank in {:?} and router rank 2; bind matching floating inputs",
                    x.dtype,
                    x.shape,
                    router.dtype,
                    router.shape,
                    S::ACTIVATION_RANKS
                ),
            ));
        }
        let &[tokens, experts] = router.shape else {
            return Err(error_for(
                S::OP,
                format!("router shape {:?} must be [tokens, experts]", router.shape),
            ));
        };
        // The gate/up projection declares two rows per logical intermediate
        // element. Packed down-row bytes include padding and cannot prove depth.
        let first_shape = match &config.first {
            BankFormat::Affine { .. } => w1.shape,
            BankFormat::Packed(metadata) => metadata.shape(),
        };
        let &[_, inter2, _] = first_shape else {
            return Err(error_for(
                S::OP,
                format!(
                    "first expert bank logical shape {first_shape:?} must be [experts, gate_up_rows, hidden]; bind a rank-three projection"
                ),
            ));
        };
        if !inter2.is_multiple_of(2) {
            return Err(error_for(
                S::OP,
                format!(
                    "first expert bank has {inter2} gate/up rows; use an even row count for paired projections"
                ),
            ));
        }
        let intermediate = inter2 / 2;
        let hidden = x.shape[x.shape.len() - 1];
        let leading = x.shape[..x.shape.len() - 1]
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b));
        if hidden == 0
            || intermediate == 0
            || leading != Some(tokens)
            || config.k == 0
            || config.k > experts
        {
            return Err(error_for(
                S::OP,
                format!(
                    "X shape {:?}, router {:?}, intermediate {intermediate}, k={} have invalid token/projection geometry; use positive projection dimensions, matching tokens and 1<=k<=experts",
                    x.shape, router.shape, config.k
                ),
            ));
        }
        let output = tokens.checked_mul(hidden).ok_or_else(|| {
            error_for(
                S::OP,
                "output element count overflows; reduce tokens or hidden width",
            )
        })?;
        for (name, count) in [
            ("X/Y", Some(output)),
            ("router", tokens.checked_mul(experts)),
        ] {
            let count = count.ok_or_else(|| {
                error_for(
                    S::OP,
                    format!("{name} element count overflows; reduce dimensions"),
                )
            })?;
            std::alloc::Layout::array::<f32>(count).map_err(|_| {
                error_for(
                    S::OP,
                    format!("{name} exceeds addressable FLOAT capacity; reduce dimensions"),
                )
            })?;
        }
        let [out] = outputs else {
            return Err(error_for(
                S::OP,
                format!(
                    "expected one FLOAT Y output, received {} slots",
                    outputs.len()
                ),
            ));
        };
        match out {
            OutputMetadata::Tensor { dtype, shape }
                if *dtype == DataType::Float32 && shape.as_ref() == x.shape => {}
            OutputMetadata::Unresolved { dtype } if *dtype == DataType::Float32 => {}
            _ => {
                return Err(error_for(
                    S::OP,
                    format!(
                        "Y {out:?} must match FLOAT X shape {:?}; bind a matching output",
                        x.shape
                    ),
                ));
            }
        }
        banks::validate_metadata(
            S::OP,
            &config.first,
            &[*w1, *s1, *z1],
            [experts, inter2, hidden],
        )
        .map_err(|e| error_for(S::OP, format!("first expert bank (inputs 2..4): {e}")))?;
        banks::validate_metadata(
            S::OP,
            &config.down,
            &[*w2, *s2, *z2],
            [experts, hidden, intermediate],
        )
        .map_err(|e| error_for(S::OP, format!("down expert bank (inputs 5..7): {e}")))?;
        Ok(Self {
            op: S::OP,
            tokens,
            experts,
            hidden,
            intermediate,
            inter2,
            output,
        })
    }
    pub(super) fn plan(
        &self,
        k: usize,
        x_row: usize,
        router_row: usize,
    ) -> Result<ValueIndexWorkspace<f32, 6>> {
        ValueIndexWorkspace::new(
            self.op,
            [
                ("Y staging", self.output),
                ("activation row", x_row),
                ("router row", router_row),
                ("selected logits", k),
                ("probabilities", k),
                ("activated projection", self.intermediate),
            ],
            ("routing indices", self.experts),
        )
    }
}
