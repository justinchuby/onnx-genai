//! Full-axis rounded probabilities, contiguous gate/up, explicit SiLU and
//! unmasked slot-ordered combine. Resource ownership is shared with routed MoE.
use super::*;
use crate::kernels::host_rows::TileRows;
use crate::kernels::typed_workspace::ValueIndexWorkspace;
use onnx_runtime_ir::routed_moe::softmax_first::OP;

pub(crate) struct Factory;
impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        RoutedMoe::<SoftmaxFirst>::parse(node).map(|k| Box::new(k) as Box<dyn Kernel>)
    }
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        _: &[Shape],
        _: &[DataType],
    ) -> Option<String> {
        RoutedMoe::<SoftmaxFirst>::parse(node)
            .err()
            .map(|e| e.to_string())
    }
}
impl RoutedMoe<SoftmaxFirst> {
    fn parse(node: &Node) -> Result<Self> {
        let attributes = onnx_runtime_ir::routed_moe::softmax_first::Attributes::from_node(node)
            .map_err(Self::error)?;
        Ok(Self {
            k: attributes.k.get(),
            first: attributes.first,
            down: attributes.down,
            semantics: SoftmaxFirst,
        })
    }
}

impl Semantics for SoftmaxFirst {
    const OP: &'static str = OP;
    const ACTIVATION_RANKS: &'static [usize] = &[2];
    fn plan(
        config: &RoutedMoe<Self>,
        g: &Geometry,
        x_row: usize,
        router_row: usize,
    ) -> Result<ValueIndexWorkspace<f32, 6>> {
        phase_plan(
            onnx_runtime_ir::routed_moe::softmax_first::DispatchGeometry {
                tokens: g.tokens,
                k: config.k,
                experts: g.experts,
                hidden: g.hidden,
                intermediate: g.intermediate,
            },
            x_row,
            router_row,
            [&config.first, &config.down],
        )
    }
    fn execute(
        config: &RoutedMoe<Self>,
        g: &Geometry,
        actual: Actual<'_>,
        workspace: Option<WorkspaceView>,
        output: &mut TensorMut,
    ) -> Result<()> {
        config.run_serial(g, actual, workspace, output)
    }
    fn compute<A: Dot, B: Dot>(
        config: &RoutedMoe<Self>,
        g: &Geometry,
        rows: (&Rows<'_>, &Rows<'_>),
        banks: (&A, &B),
        buffers: [&mut [f32]; 6],
        indices: &mut [usize],
    ) -> Result<()> {
        let [
            y,
            x_scratch,
            router_scratch,
            up_and_weights,
            exponential,
            activated,
        ] = buffers;
        let routes = g.tokens * config.k;
        let (up, weights) = up_and_weights.split_at_mut(activated.len());
        let (candidates, rest) = indices.split_at_mut(g.experts);
        let (selected, grouped) = rest.split_at_mut(routes);
        for (id, index) in candidates.iter_mut().enumerate() {
            *index = id;
        }
        let (x, router) = rows;
        let (first, down) = banks;
        let mut decode = [0f32; 256];
        for row in 0..g.tokens {
            let probabilities = router.get(row, router_scratch)?;
            let order = |&a: &usize, &b: &usize| {
                crate::kernels::selection::topk_order(
                    probabilities[a],
                    probabilities[b],
                    a,
                    b,
                    true,
                )
            };
            if config.k < g.experts {
                candidates.select_nth_unstable_by(config.k - 1, order);
            }
            candidates[..config.k].sort_unstable_by(order);

            for (slot, &expert) in candidates[..config.k].iter().enumerate() {
                let occurrence = row * config.k + slot;
                selected[occurrence] = expert;
                weights[occurrence] = probabilities[expert];
            }
        }
        let reuse_first = A::REUSES_DECODED_BLOCKS && g.tokens > 1 && x.scratch_len() == 0;
        let reuse_down = B::REUSES_DECODED_BLOCKS && g.tokens > 1;
        let grouped = if reuse_first || reuse_down {
            grouped
        } else {
            &mut []
        };
        let groups = ExpertGroups::new(selected, grouped, candidates);
        if reuse_first {
            let repeated = TileRows::Repeated {
                rows: x,
                repeat: config.k,
                width: g.hidden,
            };
            for (expert, occurrences) in groups.iter() {
                let sums = &mut exponential[..occurrences.len()];
                for col in 0..g.intermediate {
                    first.dot_many(
                        expert * g.inter2 + col,
                        &repeated,
                        occurrences,
                        sums,
                        &mut decode,
                    )?;
                    for (&occurrence, &sum) in occurrences.iter().zip(sums.iter()) {
                        activated[occurrence * g.intermediate + col] = -sum;
                    }
                    first.dot_many(
                        expert * g.inter2 + g.intermediate + col,
                        &repeated,
                        occurrences,
                        sums,
                        &mut decode,
                    )?;
                    for (&occurrence, &sum) in occurrences.iter().zip(sums.iter()) {
                        up[occurrence * g.intermediate + col] = sum;
                    }
                }
            }
        } else {
            for row in 0..g.tokens {
                let token = x.get(row, x_scratch)?;
                for slot in 0..config.k {
                    let occurrence = row * config.k + slot;
                    let expert = selected[occurrence];
                    for col in 0..g.intermediate {
                        let offset = occurrence * g.intermediate + col;
                        let gate = first.dot(expert * g.inter2 + col, token, &mut decode);
                        // Negation is exact, including signed zero; retain this as
                        // the numerator's reversible representation across Exp.
                        activated[offset] = -gate;
                        up[offset] =
                            first.dot(expert * g.inter2 + g.intermediate + col, token, &mut decode);
                    }
                }
            }
        }
        // Use exactly the full source tensor's Exp length and SIMD tail. A
        // per-expert scalar Exp would change arithmetic on AVX2 hosts.
        crate::kernels::simd_activations::exp_f32_slice(activated, exponential);
        for ((act, &exp), &up) in activated.iter_mut().zip(exponential.iter()).zip(up.iter()) {
            *act = (-*act / (1.0 + exp)) * up;
        }
        if reuse_down {
            let rows = TileRows::Dense {
                values: activated,
                width: g.intermediate,
            };
            // Up is dead after activation. Reuse its first R values for one
            // output column, then reduce in the original selected-slot order.
            let weighted = &mut up[..routes];
            for col in 0..g.hidden {
                for (expert, occurrences) in groups.iter() {
                    let sums = &mut exponential[..occurrences.len()];
                    down.dot_many(
                        expert * g.hidden + col,
                        &rows,
                        occurrences,
                        sums,
                        &mut decode,
                    )?;
                    for (&occurrence, &sum) in occurrences.iter().zip(sums.iter()) {
                        weighted[occurrence] = sum * weights[occurrence];
                    }
                }
                for (row, slots) in weighted.chunks_exact(config.k).enumerate() {
                    y[row * g.hidden + col] = slots.iter().fold(0.0, |sum, &value| sum + value);
                }
            }
        } else {
            for (row, output) in y.chunks_exact_mut(g.hidden).enumerate() {
                for slot in 0..config.k {
                    let occurrence = row * config.k + slot;
                    let expert = selected[occurrence];
                    let start = occurrence * g.intermediate;
                    let act = &activated[start..start + g.intermediate];
                    for (col, sum) in output.iter_mut().enumerate() {
                        // No threshold/mask: zero probability must still multiply
                        // NaN. ReduceSum starts at +0 and visits selected slots.
                        *sum += down.dot(expert * g.hidden + col, act, &mut decode)
                            * weights[occurrence];
                    }
                }
            }
        }
        debug_assert_eq!(selected.len(), routes);
        Ok(())
    }
}

/// Sorted occurrence IDs retain selected-slot identity while sharing decoded
/// weight blocks. Candidate storage becomes group ends after TopK completes.
struct ExpertGroups<'a> {
    selected: &'a [usize],
    order: &'a [usize],
    ends: &'a [usize],
}
impl<'a> ExpertGroups<'a> {
    fn new(selected: &'a [usize], order: &'a mut [usize], ends: &'a mut [usize]) -> Self {
        if order.is_empty() {
            return Self {
                selected,
                order,
                ends: &[],
            };
        }
        for (occurrence, value) in order.iter_mut().enumerate() {
            *value = occurrence;
        }
        order.sort_unstable_by_key(|&occurrence| (selected[occurrence], occurrence));
        let mut groups = 0;
        for position in 1..=order.len() {
            if position == order.len() || selected[order[position]] != selected[order[position - 1]]
            {
                ends[groups] = position;
                groups += 1;
            }
        }
        Self {
            selected,
            order,
            ends: &ends[..groups],
        }
    }
    fn iter(&self) -> impl Iterator<Item = (usize, &[usize])> {
        let mut start = 0;
        self.ends.iter().map(move |&end| {
            let occurrences = &self.order[start..end];
            start = end;
            (self.selected[occurrences[0]], occurrences)
        })
    }
}

pub(crate) fn admits(
    g: onnx_runtime_ir::routed_moe::softmax_first::DispatchGeometry<onnx_runtime_ir::Dim>,
    banks: [&BankFormat; 2],
) -> bool {
    // Compile-time admission of dynamic tokens proves only row/bank geometry.
    // Workspace preparation binds the full concrete phase before payload reads.
    phase_plan(
        g.with_tokens(g.tokens.as_static().unwrap_or(1)),
        g.hidden,
        g.experts,
        banks,
    )
    .is_ok()
}
fn phase_plan(
    g: onnx_runtime_ir::routed_moe::softmax_first::DispatchGeometry,
    x_row: usize,
    router_row: usize,
    banks: [&BankFormat; 2],
) -> Result<ValueIndexWorkspace<f32, 6>> {
    let fail = || {
        error_for(
            OP,
            "complete routed activation phase overflows addressable workspace; reduce token count, k or projection width",
        )
    };
    let routes = g.checked_routes().ok_or_else(fail)?;
    let activated = routes.checked_mul(g.intermediate).ok_or_else(fail)?;
    let up_and_weights = activated.checked_add(routes).ok_or_else(fail)?;
    let grouped = g.tokens > 1
        && banks
            .iter()
            .any(|bank| matches!(bank, BankFormat::Packed(_)));
    let indices = g
        .experts
        .checked_add(routes)
        .and_then(|v| v.checked_add(if grouped { routes } else { 0 }))
        .ok_or_else(fail)?;
    ValueIndexWorkspace::new(
        OP,
        [
            ("Y staging", g.tokens * g.hidden),
            ("activation row", x_row),
            ("probability row", router_row),
            ("up projection and selected weights", up_and_weights),
            ("gate exponential phase", activated),
            ("negated gate and activated projection phase", activated),
        ],
        (
            "TopK candidates, selected expert IDs and grouped occurrences",
            indices,
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};
    use onnx_runtime_ep_api::DevicePtrMut;
    use onnx_runtime_ir::{DeviceId, routed_moe::softmax_first::DispatchGeometry};

    fn admits_geometry(g: DispatchGeometry) -> bool {
        let bank = BankFormat::Affine { block: 1, zero: 7 };
        admits(
            g.with_tokens(onnx_runtime_ir::Dim::Static(g.tokens)),
            [&bank, &bank],
        )
    }
    fn kernel() -> RoutedMoe<SoftmaxFirst> {
        RoutedMoe {
            k: 2,
            semantics: SoftmaxFirst,
            first: BankFormat::Affine { block: 2, zero: 7 },
            down: BankFormat::Affine { block: 2, zero: 7 },
        }
    }
    fn requirement(
        kernel: &RoutedMoe<SoftmaxFirst>,
        inputs: &[TensorView],
        output: &TensorMut,
    ) -> WorkspaceRequirement {
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect::<Vec<_>>();
        let facts = [OutputMetadata::from_view(output)];
        kernel
            .workspace_requirement_for_execution(
                inputs,
                std::slice::from_ref(output),
                &metadata,
                &facts,
                None,
            )
            .unwrap()
            .require_ready()
            .unwrap()
    }
    #[test]
    fn cpu_dispatch_has_no_warp_limit_and_rejects_unaddressable_phases() {
        assert!(admits_geometry(DispatchGeometry {
            tokens: 2,
            k: 65,
            experts: 70,
            hidden: 4,
            intermediate: 4
        }));
        assert!(admits_geometry(DispatchGeometry {
            tokens: 0,
            k: 2,
            experts: 3,
            hidden: 4,
            intermediate: 4
        }));
        assert!(!admits_geometry(DispatchGeometry {
            tokens: usize::MAX,
            k: 2,
            experts: 3,
            hidden: 4,
            intermediate: 4
        }));
    }
    #[test]
    fn symbolic_admission_does_not_certify_a_concrete_batch_workspace() {
        let config = kernel();
        let bank = &config.first;
        assert!(admits(
            DispatchGeometry {
                tokens: onnx_runtime_ir::Dim::Symbolic(onnx_runtime_ir::SymbolId(0)),
                k: 2,
                experts: 3,
                hidden: 4,
                intermediate: 2
            },
            [bank, &config.down]
        ));
        let f = super::super::workspace_tests::fixture();
        let mut metadata = f
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, &v.shape, true))
            .collect::<Vec<_>>();
        let t = isize::MAX as usize / 32;
        let x_shape = [t, 4];
        let router_shape = [t, 3];
        metadata[0].shape = &x_shape;
        metadata[1].shape = &router_shape;
        let message = config
            .workspace_requirement(
                &metadata,
                &[OutputMetadata::tensor(DataType::Float32, &x_shape)],
            )
            .unwrap_err()
            .to_string();
        assert!(message.contains(OP), "{message}");
        assert!(
            message.contains("workspace")
                || message.contains("capacity")
                || message.contains("overflow"),
            "{message}"
        );
    }

    #[test]
    fn complete_workspace_refusal_precedes_payload_and_preserves_backing() {
        let f = super::super::workspace_tests::fixture();
        let kernel = kernel();
        let mut inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
        let mut output = Owned::f32(&[2, 4], &[123.; 8]);
        let request = requirement(&kernel, &inputs, &output.view_mut());
        // Valid descriptors but unreadable scale storage. Metadata refinement
        // and one-byte-short binding must not form or dereference payload slices.
        inputs[3].data = DevicePtr(4usize as *const std::ffi::c_void);
        let refined = requirement(&kernel, &inputs, &output.view_mut());
        assert_eq!(refined, request);
        let count = request.capacity.minimum() as usize;
        let mut backing = vec![0x6a6a6a6a6a6a6a6au64; count.div_ceil(8)];
        let before = backing.clone();
        let workspace = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), count - 1);
        let message = kernel
            .execute_in_context(
                &inputs,
                &mut [output.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
            )
            .unwrap_err()
            .to_string();
        assert!(message.contains(OP), "{message}");
        assert_eq!(backing, before);
        assert_eq!(output.to_f32(), [123.; 8]);
    }
    #[test]
    fn exact_workspace_and_every_output_source_alias_preserve_result() {
        let f = super::super::workspace_tests::fixture();
        let kernel = kernel();
        let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
        let mut expected = Owned::zeros_f32(&[2, 4]);
        kernel
            .execute_prepared(&inputs, &mut [expected.view_mut()])
            .unwrap();
        let expected = expected
            .to_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        for source in 0..8 {
            let mut f = super::super::workspace_tests::fixture();
            let bytes = f[source].bytes.len().max(32);
            f[source].bytes.resize(bytes, 0);
            let pointer = f[source].bytes.as_mut_ptr();
            let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
            let mut output = TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(pointer.cast()),
                DataType::Float32,
                &[2, 4],
                &[4, 1],
                DeviceId::cpu(),
            );
            let request = requirement(&kernel, &inputs, &output);
            let mut storage = vec![0u64; (request.capacity.minimum() as usize).div_ceil(8)];
            kernel
                .execute_in_context(
                    &inputs,
                    std::slice::from_mut(&mut output),
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(WorkspaceView::new(
                            DevicePtrMut(storage.as_mut_ptr().cast()),
                            request.capacity.minimum() as usize,
                        )),
                        None,
                    ),
                )
                .unwrap();
            let got = f[source].bytes[..32]
                .chunks_exact(4)
                .map(|v| u32::from_ne_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(got, expected, "aliased source {source}");
        }
    }
    #[test]
    fn unmasked_combine_keeps_selected_slot_order() {
        let kernel = RoutedMoe {
            k: 3,
            semantics: SoftmaxFirst,
            first: BankFormat::Affine { block: 1, zero: 7 },
            down: BankFormat::Affine { block: 1, zero: 7 },
        };
        let x = Owned::f32(&[1, 2], &[1., 0.]);
        let router = Owned::f32(&[1, 3], &[1. / 3.; 3]);
        let w1 = Owned::u8(&[3, 2, 1], &[0x78; 6]);
        let s1 = Owned::f32(&[3, 2, 2], &[1.; 12]);
        let w2 = Owned::u8(&[3, 2, 1], &[8, 8, 8, 8, 6, 6]);
        let s2 = Owned::f32(&[3, 2, 1], &[1e24, 1e24, 1., 1., 1e24, 1e24]);
        let inputs = [
            x.view(),
            router.view(),
            w1.view(),
            s1.view(),
            TensorView::absent(DataType::Uint8),
            w2.view(),
            s2.view(),
            TensorView::absent(DataType::Uint8),
        ];
        let mut output = Owned::zeros_f32(&[1, 2]);
        kernel
            .execute_prepared(&inputs, &mut [output.view_mut()])
            .unwrap();
        assert_eq!(
            output
                .to_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            [0, 0]
        );
        let small = (1f32 / (1. + (-1f32).exp())) / 3.;
        assert!(
            small > 0.,
            "pairing opposite large slots before the small slot would produce this nonzero value"
        );
    }
    #[test]
    fn grouped_packed_down_preserves_cancellation_sensitive_slot_order() {
        use onnx_runtime_ir::{Attribute, NodeId, dequantize_packed::Metadata};
        let mut node = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
        node.attributes
            .insert("format".into(), Attribute::String("gguf:q8_0".into()));
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![3, 2, 32]));
        let kernel = RoutedMoe {
            k: 3,
            semantics: SoftmaxFirst,
            first: BankFormat::Affine { block: 1, zero: 7 },
            down: BankFormat::Packed(Metadata::from_node(&node).unwrap()),
        };
        let x = Owned::f32(&[2, 2], &[1., 0., 1., 0.]);
        let router = Owned::f32(&[2, 3], &[1. / 3., 1. / 6., 0.5, 1. / 3., 1. / 6., 0.5]);
        let w1 = Owned::u8(&[3, 64, 1], &[0x78; 192]);
        let s1 = Owned::f32(&[3, 64, 2], &[65536.; 384]);
        let mut bytes = Vec::new();
        for (scale, quant) in [(49152., 255), (2f32.powi(-15), 1), (32768., 1)] {
            for _ in 0..2 {
                bytes.extend_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
                bytes.extend_from_slice(&[quant; 32]);
            }
        }
        let w2 = Owned::u8(&[bytes.len()], &bytes);
        let inputs = [
            x.view(),
            router.view(),
            w1.view(),
            s1.view(),
            TensorView::absent(DataType::Uint8),
            w2.view(),
            TensorView::absent(DataType::Float32),
            TensorView::absent(DataType::Uint8),
        ];
        let mut output = Owned::zeros_f32(&[2, 2]);
        kernel
            .execute_prepared(&inputs, &mut [output.view_mut()])
            .unwrap();
        let small = 2f32.powi(22) * (1f32 / 6.);
        assert!(small > 0.);
        assert_eq!(
            output
                .to_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            vec![small.to_bits(); 4]
        );
        let large = 2f32.powi(51);
        assert_eq!(
            (-large + small) + large,
            0.,
            "expert order loses the small slot"
        );
    }

    #[test]
    fn snapshots_and_strided_banks_keep_exact_phase_values() {
        use crate::kernels::testutil::Repacked;
        let f = super::super::workspace_tests::fixture();
        let kernel = kernel();
        let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
        let mut expected = Owned::zeros_f32(&[2, 4]);
        kernel
            .execute_prepared(&inputs, &mut [expected.view_mut()])
            .unwrap();
        let expected = expected
            .to_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        for mode in 1..=5 {
            let storage = f
                .iter()
                .map(|value| Repacked::new(value, mode))
                .collect::<Vec<_>>();
            let inputs = storage.iter().map(Repacked::view).collect::<Vec<_>>();
            let mut output = Owned::zeros_f32(&[2, 4]);
            kernel
                .execute_prepared(&inputs, &mut [output.view_mut()])
                .unwrap();
            assert_eq!(
                output
                    .to_f32()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected,
                "mode {mode}"
            );
        }
    }
    #[test]
    fn cpu_executes_more_than_one_warp_of_selected_routes() {
        let kernel = RoutedMoe {
            k: 65,
            semantics: SoftmaxFirst,
            first: BankFormat::Affine { block: 1, zero: 7 },
            down: BankFormat::Affine { block: 1, zero: 7 },
        };
        let x = Owned::f32(&[1, 2], &[1., 0.]);
        let router = Owned::f32(&[1, 70], &[1. / 70.; 70]);
        let w1 = Owned::u8(&[70, 2, 1], &[0x78; 140]);
        let s1 = Owned::f32(&[70, 2, 2], &[1.; 280]);
        let w2 = Owned::u8(&[70, 2, 1], &[8; 140]);
        let s2 = Owned::f32(&[70, 2, 1], &[1.; 140]);
        let inputs = [
            x.view(),
            router.view(),
            w1.view(),
            s1.view(),
            TensorView::absent(DataType::Uint8),
            w2.view(),
            s2.view(),
            TensorView::absent(DataType::Uint8),
        ];
        let mut output = Owned::zeros_f32(&[1, 2]);
        kernel
            .execute_prepared(&inputs, &mut [output.view_mut()])
            .unwrap();
        let mut exponential = [0.; 65];
        crate::kernels::simd_activations::exp_f32_slice(&[-1.; 65], &mut exponential);
        let expected = exponential
            .iter()
            .fold(0f32, |sum, e| sum + (1. / (1. + e)) * (1. / 70.));
        assert_eq!(
            output
                .to_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            [expected.to_bits(); 2]
        );
    }
    #[test]
    fn explicit_silu_retains_infinite_nan_and_zero_behavior() {
        let kernel = RoutedMoe {
            k: 1,
            semantics: SoftmaxFirst,
            first: BankFormat::Affine { block: 1, zero: 7 },
            down: BankFormat::Affine { block: 1, zero: 7 },
        };
        for (case, code, scale, x) in [
            (0, 0x88, f32::MAX, [1., 1.]),
            (1, 0x66, f32::MAX, [1., 1.]),
            (2, 0x77, 1., [-0., 0.]),
            (3, 0x88, 1., [f32::NAN, 1.]),
        ] {
            let x = Owned::f32(&[1, 2], &x);
            let router = Owned::f32(&[1, 1], &[1.]);
            let w1 = Owned::u8(&[1, 2, 1], &[code, 0x88]);
            let s1 = Owned::f32(&[1, 2, 2], &[scale, scale, 0.5, 0.5]);
            let w2 = Owned::u8(&[1, 2, 1], &[0xf8; 2]);
            let s2 = Owned::f32(&[1, 2, 1], &[1.; 2]);
            let inputs = [
                x.view(),
                router.view(),
                w1.view(),
                s1.view(),
                TensorView::absent(DataType::Uint8),
                w2.view(),
                s2.view(),
                TensorView::absent(DataType::Uint8),
            ];
            let mut output = Owned::zeros_f32(&[1, 2]);
            kernel
                .execute_prepared(&inputs, &mut [output.view_mut()])
                .unwrap();
            for value in output.to_f32() {
                match case {
                    0 => assert_eq!(value, f32::INFINITY),
                    2 => assert_eq!(value.to_bits(), 0),
                    _ => assert!(value.is_nan()),
                }
            }
        }
    }
    #[test]
    fn packed_and_mixed_complete_phase_stages_aliases_and_refuses_before_reads() {
        use onnx_runtime_ir::dequantize_packed::Format;
        for packed in [[true, false], [false, true], [true, true]] {
            let make = || {
                let (selected, f) = super::super::packed_tests::fixture_with(
                    packed,
                    [Format::Q4_0, Format::Q8_0],
                    2,
                );
                (
                    RoutedMoe {
                        k: selected.k,
                        first: selected.first,
                        down: selected.down,
                        semantics: SoftmaxFirst,
                    },
                    f,
                )
            };
            let (kernel, f) = make();
            let inputs = super::super::packed_tests::views(&f, packed);
            let shape = f[0].shape.clone();
            let bytes = shape.iter().product::<usize>() * 4;
            let mut expected = Owned::zeros_f32(&shape);
            kernel
                .execute_prepared(&inputs, &mut [expected.view_mut()])
                .unwrap();
            let expected = expected
                .to_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>();
            for mode in 1..=5 {
                let x = crate::kernels::testutil::Repacked::new(&f[0], mode);
                let router = crate::kernels::testutil::Repacked::new(&f[1], mode);
                let mut inputs = super::super::packed_tests::views(&f, packed);
                inputs[0] = x.view();
                inputs[1] = router.view();
                let mut output = Owned::zeros_f32(&shape);
                kernel
                    .execute_prepared(&inputs, &mut [output.view_mut()])
                    .unwrap();
                assert_eq!(
                    output
                        .to_f32()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected,
                    "packed={packed:?} row layout={mode}"
                );
            }
            for source in 0..8 {
                let (kernel, mut f) = make();
                if (packed[0] && matches!(source, 3 | 4)) || (packed[1] && matches!(source, 6 | 7))
                {
                    continue;
                }
                let size = f[source].bytes.len().max(bytes);
                f[source].bytes.resize(size, 0);
                let pointer = f[source].bytes.as_mut_ptr();
                let inputs = super::super::packed_tests::views(&f, packed);
                let mut output = TensorMut::new(
                    DevicePtrMut(pointer.cast()),
                    DataType::Float32,
                    &shape,
                    &f[0].strides,
                    DeviceId::cpu(),
                );
                let request = requirement(&kernel, &inputs, &output);
                let mut storage = vec![0u64; (request.capacity.minimum() as usize).div_ceil(8)];
                kernel
                    .execute_in_context(
                        &inputs,
                        std::slice::from_mut(&mut output),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(WorkspaceView::new(
                                DevicePtrMut(storage.as_mut_ptr().cast()),
                                request.capacity.minimum() as usize,
                            )),
                            None,
                        ),
                    )
                    .unwrap();
                assert_eq!(
                    f[source].bytes[..bytes]
                        .chunks_exact(4)
                        .map(|v| u32::from_ne_bytes(v.try_into().unwrap()))
                        .collect::<Vec<_>>(),
                    expected,
                    "packed={packed:?} source={source}"
                );
            }
            let (kernel, f) = make();
            let mut inputs = super::super::packed_tests::views(&f, packed);
            let mut output = Owned::f32(&shape, &vec![123.; bytes / 4]);
            let index = if packed[0] { 2 } else { 5 };
            inputs[index].data = DevicePtr(4usize as *const std::ffi::c_void);
            let request = requirement(&kernel, &inputs, &output.view_mut());
            let mut storage =
                vec![0x6a6a6a6a6a6a6a6au64; (request.capacity.minimum() as usize).div_ceil(8)];
            let original = storage.clone();
            assert!(
                kernel
                    .execute_in_context(
                        &inputs,
                        &mut [output.view_mut()],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(WorkspaceView::new(
                                DevicePtrMut(storage.as_mut_ptr().cast()),
                                request.capacity.minimum() as usize - 1
                            )),
                            None
                        )
                    )
                    .is_err()
            );
            assert_eq!(storage, original);
            assert!(output.to_f32().iter().all(|&v| v == 123.));
        }
    }
}
