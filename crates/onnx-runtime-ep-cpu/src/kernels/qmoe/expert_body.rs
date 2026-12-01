//! One real CPU expert body, separated from routing and weighted scatter.
//! The enclosing operation owns weights/grants and workspace. This borrow can
//! neither reroute nor admit resources, and its result keeps the workspace loan
//! live until the caller has consumed all rows.
use super::*;

pub(super) struct ExpertBody<'a> {
    pub(super) input: &'a [f32],
    pub(super) fc1: &'a QuantizedExperts<'a>,
    pub(super) fc2: &'a QuantizedExperts<'a>,
    pub(super) fc3: Option<&'a QuantizedExperts<'a>>,
    pub(super) fc1_bias: Option<&'a [f32]>,
    pub(super) fc2_bias: Option<&'a [f32]>,
    pub(super) fc3_bias: Option<&'a [f32]>,
    pub(super) fc1_size: usize,
    pub(super) hidden: usize,
    pub(super) inter: usize,
    pub(super) attributes: &'a MoeAttributes,
}

/// Completed unweighted first/activation/down result, bound to one snapshot
/// group. Private fields prevent substituting another group's row/slot mapping.
pub(super) struct ExpertOutput<'workspace, 'routes> {
    group: ExpertGroup<'routes>,
    values: &'workspace [f32],
    hidden: usize,
}
#[derive(Debug, thiserror::Error)]
#[error("expert {expert}: {source}")]
struct BodyFailure {
    expert: usize,
    #[source]
    source: EpError,
}

impl ExpertBody<'_> {
    pub(super) fn run<'workspace, 'routes>(
        &self,
        group: ExpertGroup<'routes>,
        weights: ExpertExecutionView<'_>,
        workspace: &'workspace mut QMoEWorkspace<'_>,
    ) -> Result<ExpertOutput<'workspace, 'routes>> {
        let Self {
            input,
            fc1,
            fc2,
            fc3,
            fc1_bias,
            fc2_bias,
            fc3_bias,
            fc1_size,
            hidden,
            inter,
            attributes,
        } = *self;
        let expert = group.expert();
        if expert >= fc1.metadata.experts {
            return Err(error(format!(
                "expert body group selects expert {expert}, outside bank range 0..{}; bind the expert group to the matching bank catalog",
                fc1.metadata.experts
            )));
        }
        if weights.expert() != expert {
            return Err(error(format!(
                "expert body group {expert} received weights for expert {}; load or refill weights using this group's expert identity before compute",
                weights.expert()
            )));
        }
        let expected = group.len().checked_mul(hidden).ok_or_else(|| {
            error("expert body result extent overflow; reduce routed rows or hidden width")
        })?;
        let fc1_bias_range = checked_range(expert, fc1_size, "fc1 bias expert row")?;
        let fc2_bias_range = checked_range(expert, hidden, "fc2 bias expert row")?;
        let fc3_bias_range = checked_range(expert, inter, "fc3 bias expert row")?;
        let fc1_bias = bias_slice(fc1_bias, fc1_bias_range, "fc1", expert)?;
        let fc2_bias = bias_slice(fc2_bias, fc2_bias_range, "fc2", expert)?;
        let fc3_bias = bias_slice(fc3_bias, fc3_bias_range, "fc3", expert)?;
        let expert_out = match weights {
            ExpertExecutionView::Dense {
                fc1: first,
                fc2: second,
                fc3: third,
                ..
            } => workspace.experts.run_dense_expert(
                input,
                group.iter().map(|task| task.row),
                DenseExpertWeights {
                    fc1: first,
                    fc1_bias,
                    fc2: second,
                    fc2_bias,
                    fc3: third,
                    fc3_bias,
                },
                fc1_size,
                hidden,
                inter,
                attributes,
            ),
            ExpertExecutionView::RowStreamed { reason, .. } => {
                onnx_runtime_ep_api::record_kernel_variant!(
                    "qmoe.streamed_rows",
                    "Host transient expert grant declined: {reason}"
                );
                let fc1 = QuantizedExpertProjection {
                    source: fc1,
                    expert,
                };
                let fc2 = QuantizedExpertProjection {
                    source: fc2,
                    expert,
                };
                let fc3 = fc3.map(|source| QuantizedExpertProjection { source, expert });
                let decoder = &mut workspace.decoder;
                let plan = workspace.plan;
                workspace.experts.run_expert_projections(
                    input,
                    group.iter().map(|task| task.row),
                    &fc1,
                    fc1_bias,
                    &fc2,
                    fc2_bias,
                    fc3.as_ref(),
                    fc3_bias,
                    attributes,
                    |projection, input, rows, bias, output| {
                        projection.apply_prepared(input, rows, bias, output, plan, decoder)
                    },
                )
            }
        }
        .map_err(|source| EpError::Backend {
            operation: "QMoE expert first/activation/down",
            source: Box::new(BodyFailure { expert, source }),
        })?;
        if expert_out.len() != expected {
            return Err(error(format!(
                "expert {expert} body returned {} values, expected {expected} for {} rows and hidden width {hidden}; correct the expert program geometry",
                expert_out.len(),
                group.len()
            )));
        }
        Ok(ExpertOutput {
            group,
            values: expert_out,
            hidden,
        })
    }
}
impl ExpertOutput<'_, '_> {
    pub(super) fn values(&self) -> &[f32] {
        self.values
    }
    pub(super) fn write_weighted(self, contributions: &mut [f32]) -> Result<()> {
        let required = self
            .group
            .contribution_slots()
            .checked_mul(self.hidden)
            .ok_or_else(|| {
                error("expert contribution extent overflow; reduce route count or hidden width")
            })?;
        if contributions.len() < required {
            return Err(error(format!(
                "expert {} contribution destination has {} values, needs at least {required} for {} original route slots and hidden width {}; bind the complete operation contribution arena before publishing expert results",
                self.group.expert(),
                contributions.len(),
                self.group.contribution_slots(),
                self.hidden
            )));
        }
        let values = self.values();
        for (grouped_row, task) in self.group.iter().enumerate() {
            let start = task.slot * self.hidden;
            let contribution = &mut contributions[start..start + self.hidden];
            for (feature, value) in contribution.iter_mut().enumerate() {
                // Preserve the original multiply operand order, with no FMA,
                // zero-weight skip or final-Y scatter in this body boundary.
                *value = task.weight * values[grouped_row * self.hidden + feature];
            }
        }
        Ok(())
    }
}

fn bias_slice<'a>(
    bias: Option<&'a [f32]>,
    range: std::ops::Range<usize>,
    projection: &str,
    expert: usize,
) -> Result<Option<&'a [f32]>> {
    bias.map(|values| values.get(range.clone()).ok_or_else(|| error(format!(
        "expert {expert} {projection} bias range {range:?} exceeds {} values; bind bias storage for the complete expert bank", values.len()
    )))).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::routed_experts::RouteDecision;
    use std::{mem::MaybeUninit, num::NonZeroUsize};

    #[test]
    fn result_publication_preserves_original_slots_weight_bits_and_padding() {
        let decisions = [
            RouteDecision {
                expert: 1,
                weight: 0.0,
            },
            RouteDecision {
                expert: 0,
                weight: 7.0,
            },
            RouteDecision {
                expert: 1,
                weight: -0.0,
            },
            RouteDecision {
                expert: 0,
                weight: -3.0,
            },
        ];
        let mut order = [MaybeUninit::uninit(); 4];
        let mut counts = [0; 2];
        let mut starts = [0; 3];
        let mut active = [0; 2];
        let routes = ExpertRoutes::group(
            &decisions,
            &mut order,
            &mut counts,
            &mut starts,
            &mut active,
            NonZeroUsize::new(2).unwrap(),
        )
        .unwrap();
        let group = routes.groups().find(|group| group.expert() == 1).unwrap();
        let values = [f32::from_bits(0x7fc00032), 2.0, -4.0, 0.0];
        let result = || ExpertOutput {
            group,
            values: &values,
            hidden: 2,
        };
        let mut short = [91.0f32; 7];
        let error = result().write_weighted(&mut short).unwrap_err().to_string();
        assert!(
            error.contains("expert 1 contribution destination has 7 values, needs at least 8"),
            "{error}"
        );
        assert_eq!(short, [91.0; 7]);
        let mut out = [91.0f32; 10];
        result().write_weighted(&mut out).unwrap();
        assert!(
            out[0].is_nan(),
            "zero routing weight must not suppress a NaN expert output"
        );
        assert_eq!(out[1].to_bits(), 0.0f32.to_bits());
        assert_eq!(out[4].to_bits(), 0.0f32.to_bits());
        assert_eq!(out[5].to_bits(), (-0.0f32).to_bits());
        for index in [2, 3, 6, 7, 8, 9] {
            assert_eq!(out[index], 91.0);
        }
        assert_eq!(
            values[0].to_bits(),
            0x7fc00032,
            "publication cannot mutate body output"
        );
    }

    #[test]
    fn zero_width_results_retain_route_rows_without_zero_sized_chunks() {
        let decisions = [RouteDecision {
            expert: 0,
            weight: f32::NAN,
        }; 3];
        let mut order = [MaybeUninit::uninit(); 3];
        let mut counts = [0; 1];
        let mut starts = [0; 2];
        let mut active = [0; 1];
        let routes = ExpertRoutes::group(
            &decisions,
            &mut order,
            &mut counts,
            &mut starts,
            &mut active,
            NonZeroUsize::new(1).unwrap(),
        )
        .unwrap();
        let group = routes.groups().next().unwrap();
        assert_eq!(group.len(), 3);
        assert!(!group.is_empty());
        let result = ExpertOutput {
            group,
            values: &[],
            hidden: 0,
        };
        result.write_weighted(&mut []).unwrap();
    }
}
