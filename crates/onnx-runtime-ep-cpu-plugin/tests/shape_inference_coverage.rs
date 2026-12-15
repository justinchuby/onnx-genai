//! Inventory test: every CPU kernel eligible for the shipped ORT plugin must
//! have a shape rule, or be on an explicit allowlist of shape-inference gaps.
//! Standalone-only kernels use the shared factory exclusions instead.
//!
//! `GetCapability` runs a fail-closed filter that drops any claim containing a
//! node whose [`ShapeInference::for_node`] returns `Declined`, and that match
//! ends in `_ => Declined`. So an op we register a kernel for, but which is
//! absent from the table, is silently handed to ORT's CPU EP no matter what
//! `supports_op` answers — the mechanism that made the `com.microsoft`
//! activations unreachable until #1082 and the trigonometric family
//! unreachable until #1097.
//!
//! The per-op assignment fixtures in `plugin_ort_e2e.rs` cannot catch this
//! class of bug: they only prove the ops they name are assigned, and a
//! newly-registered op has no fixture by construction. This test closes that
//! hole by enumerating the registry itself.
//!
//! The invariant is not yet universally true — see
//! `docs/performance/CPU_ACTIVATION_GAPS.md`. Until it is, the value here is
//! drift detection: the allowlist is asserted *exactly*, so registering a new
//! op without a shape rule fails, and adding a shape rule without removing the
//! op from the allowlist also fails. Neither direction can pass silently.

use onnx_runtime_ep_plugin::compute::ShapeInference;
use onnx_runtime_ir::{Attribute, Node, NodeId, ValueId};

fn ggml_node(op: &str, inputs: usize, attrs: &[(&str, Attribute)]) -> Node {
    let mut node = Node::new(
        NodeId(0),
        op,
        (0..inputs).map(|i| Some(ValueId(i as u32))).collect(),
        vec![ValueId(100)],
    );
    node.set_domain(onnx_runtime_ir::RUNTIME_DOMAIN);
    node.version = Some(1);
    node.attributes = attrs
        .iter()
        .map(|(name, value)| ((*name).into(), value.clone()))
        .collect();
    node
}

fn ggml_shapes(
    node: &Node,
    inputs: &[(onnx_runtime_ir::DataType, &[usize])],
) -> Result<Vec<Vec<usize>>, String> {
    use onnx_runtime_ep_api::{DevicePtr, TensorView};
    use onnx_runtime_ep_plugin::compute::infer_shapes_for_test;

    // Capability time may know only ranks. Compute must use the actual shapes
    // without reading tensor values.
    let shapes: Vec<_> = inputs
        .iter()
        .map(|(_, shape)| vec![None; shape.len()])
        .collect();
    let rule = ShapeInference::for_node(node, &shapes, 1);
    assert!(
        matches!(&rule, ShapeInference::NativeRegistry { shape_operands, .. }
            if shape_operands.is_empty()),
        "{} must use metadata-only native inference: {rule:?}",
        node.op_type
    );
    let strides: Vec<Vec<i64>> = inputs
        .iter()
        .map(|(_, shape)| vec![1; shape.len()])
        .collect();
    let data: Vec<Vec<u8>> = inputs
        .iter()
        .map(|(dtype, shape)| vec![0; dtype.byte_size() * shape.iter().product::<usize>()])
        .collect();
    let views: Vec<_> = inputs
        .iter()
        .zip(&strides)
        .zip(&data)
        .map(|(((dtype, shape), strides), data)| {
            TensorView::new(
                DevicePtr(data.as_ptr().cast_mut().cast()),
                *dtype,
                shape,
                strides,
                onnx_runtime_ir::DeviceId::cpu(),
            )
        })
        .collect();
    infer_shapes_for_test(&rule, &views)
}

#[test]
fn lowered_ggml_shape_preserving_families_use_runtime_metadata() {
    use onnx_runtime_ir::DataType::Float32;

    for op in [
        "Expm1",
        "GeluErf",
        "GeluQuick",
        "Sgn",
        "Step",
        "Trunc",
        "Xielu",
        "GroupNorm",
        "L2Norm",
        "Norm",
        "RmsNorm",
        "RmsNormBack",
        "RmsNormMul",
    ] {
        let arity = if matches!(op, "RmsNormBack" | "RmsNormMul") {
            2
        } else {
            1
        };
        let mut attrs = Vec::new();
        if matches!(
            op,
            "GroupNorm" | "L2Norm" | "Norm" | "RmsNorm" | "RmsNormBack" | "RmsNormMul"
        ) {
            attrs.push(("epsilon", Attribute::Float(1e-5)));
        }
        if op == "GroupNorm" {
            attrs.push(("groups", Attribute::Int(2)));
        }
        if op == "Xielu" {
            attrs = vec![
                ("alpha_n", Attribute::Float(1.0)),
                ("alpha_p", Attribute::Float(1.0)),
                ("beta", Attribute::Float(0.5)),
                ("epsilon", Attribute::Float(1e-6)),
            ];
        }
        let node = ggml_node(op, arity, &attrs);
        for shape in [&[2, 4][..], &[3, 2, 8][..]] {
            assert_eq!(
                ggml_shapes(&node, &vec![(Float32, shape); arity]).unwrap(),
                vec![shape.to_vec()],
                "{op}"
            );
        }
    }
}

#[test]
fn lowered_ggml_geometry_uses_signatures_not_onnx_namesakes() {
    use onnx_runtime_ir::DataType::{Float32, Int32, Uint8};

    let cases = [
        (
            "ArgSort",
            vec![(Float32, vec![2, 8])],
            vec![("order", Attribute::Int(1))],
            vec![2, 8],
        ),
        (
            "TopK",
            vec![(Float32, vec![2, 8])],
            vec![("k", Attribute::Int(3))],
            vec![2, 3],
        ),
        ("CountEqual", vec![(Int32, vec![2, 8]); 2], vec![], vec![1]),
        (
            "SumRows",
            vec![(Float32, vec![2, 3, 8])],
            vec![],
            vec![2, 3, 1],
        ),
        ("Sum", vec![(Float32, vec![2, 8])], vec![], vec![1]),
        ("Mean", vec![(Float32, vec![2, 8])], vec![], vec![2, 1]),
        ("ArgMax", vec![(Float32, vec![2, 8])], vec![], vec![2]),
        ("CumSum", vec![(Float32, vec![2, 8])], vec![], vec![2, 8]),
        (
            "GetRowsBack",
            vec![(Float32, vec![2, 8]), (Int32, vec![2])],
            vec![("rows", Attribute::Int(5))],
            vec![5, 8],
        ),
        (
            "RepeatBack",
            vec![(Float32, vec![4, 6, 8])],
            vec![("shape", Attribute::Ints(vec![3, 4]))],
            vec![3, 4],
        ),
        (
            "Im2ColBack",
            vec![(Float32, vec![1, 3, 3, 18])],
            vec![
                ("shape", Attribute::Ints(vec![1, 2, 5, 5])),
                ("kernel_shape", Attribute::Ints(vec![3, 3])),
            ],
            vec![1, 2, 5, 5],
        ),
        (
            "Pool2dBack",
            vec![(Float32, vec![1, 2, 2, 3]), (Float32, vec![1, 2, 4, 6])],
            vec![],
            vec![1, 2, 4, 6],
        ),
        (
            "Upscale",
            vec![(Float32, vec![1, 2, 3, 4])],
            vec![
                ("sizes", Attribute::Ints(vec![1, 2, 6, 8])),
                ("mode", Attribute::String(b"nearest".to_vec())),
            ],
            vec![1, 2, 6, 8],
        ),
        (
            "GgmlPackedAdd",
            vec![(Uint8, vec![36]), (Float32, vec![2, 32])],
            vec![
                ("shape", Attribute::Ints(vec![2, 32])),
                ("format", Attribute::String(b"gguf:q4_0".to_vec())),
            ],
            vec![36],
        ),
        (
            "GgmlPackedCpy",
            vec![(Float32, vec![2, 32])],
            vec![
                ("shape", Attribute::Ints(vec![2, 32])),
                ("format", Attribute::String(b"gguf:q4_0".to_vec())),
            ],
            vec![36],
        ),
    ];
    for (op, inputs, attrs, expected) in cases {
        let node = ggml_node(op, inputs.len(), &attrs);
        let inputs: Vec<_> = inputs
            .iter()
            .map(|(dtype, shape)| (*dtype, shape.as_slice()))
            .collect();
        assert_eq!(ggml_shapes(&node, &inputs).unwrap(), vec![expected], "{op}");
    }

    let empty_topk = ggml_node("TopK", 1, &[("k", Attribute::Int(0))]);
    assert_eq!(
        ggml_shapes(&empty_topk, &[(Float32, &[2, 8])]).unwrap(),
        vec![vec![2, 0]]
    );
    let invalid_topk = ggml_node("TopK", 1, &[("k", Attribute::Int(9))]);
    let error = ggml_shapes(&invalid_topk, &[(Float32, &[2, 8])]).unwrap_err();
    assert!(error.contains("exceeds row width"), "{error}");

    let mut onnx_topk = ggml_node("TopK", 2, &[]);
    onnx_topk.set_domain("");
    onnx_topk.version = Some(11);
    onnx_topk.push_output(Some(ValueId(101)));
    assert!(matches!(
        ShapeInference::for_node(&onnx_topk, &[vec![None, None], vec![Some(1)]], 2),
        ShapeInference::TopK { legacy_k: None, .. }
    ));
}

#[test]
fn linear_attention_plugin_shape_admission_uses_resolved_schema_revision() {
    let input_shapes = vec![vec![Some(1), Some(2), Some(4)]; 3];
    for domain in ["", "ai.onnx"] {
        let mut node = Node::new(
            NodeId(0),
            "LinearAttention",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3), ValueId(4)],
        );
        node.set_domain(domain);
        node.attributes
            .insert("q_num_heads".into(), Attribute::Int(1));
        node.attributes
            .insert("kv_num_heads".into(), Attribute::Int(1));
        node.attributes
            .insert("update_rule".into(), Attribute::String(b"linear".to_vec()));

        for revision in [26, 27, 28, 29, 30] {
            // ORT's node reader stores the resolved schema revision here,
            // not the graph's opset import.
            node.version = Some(revision);
            let strategy = ShapeInference::for_node(&node, &input_shapes, 2);
            if matches!(revision, 27..=29) {
                assert!(
                    matches!(strategy, ShapeInference::NativeRegistry { shape_operands, .. }
                        if shape_operands.is_empty()),
                    "{domain:?} LinearAttention-{revision} must retain native shape admission",
                );
            } else {
                assert!(
                    matches!(strategy, ShapeInference::Declined { .. }),
                    "{domain:?} LinearAttention-{revision} must not enter plugin shape dispatch",
                );
            }
        }
    }
}

#[test]
fn newly_registered_native_rules_route_at_their_exact_schema_revisions() {
    let strategy = |op: &str, version: i64, input_count: usize| {
        let mut node = Node::new(
            NodeId(0),
            op,
            (0..input_count)
                .map(|index| Some(ValueId(index as u32)))
                .collect(),
            vec![ValueId(100)],
        );
        node.version = Some(version);
        ShapeInference::for_node(&node, &vec![vec![Some(2), Some(2)]; input_count], 1)
    };

    for (op, version) in [
        ("Det", 11),
        ("NegativeLogLikelihoodLoss", 12),
        ("NegativeLogLikelihoodLoss", 13),
        ("NegativeLogLikelihoodLoss", 22),
        ("RNN", 1),
        ("RNN", 14),
        ("ReverseSequence", 10),
    ] {
        assert!(
            matches!(
                strategy(op, version, 1),
                ShapeInference::NativeRegistry { shape_operands, .. }
                    if shape_operands.is_empty()
            ),
            "{op}-{version} must route through its native shape rule"
        );
    }
    for version in [9, 11, 22] {
        assert!(
            matches!(
                strategy("MaxUnpool", version, 3),
                ShapeInference::NativeRegistry { shape_operands, .. }
                    if shape_operands == [2]
            ),
            "MaxUnpool-{version} must read only the optional output_shape operand"
        );
    }
    assert!(matches!(
        strategy("MaxUnpool", 10, 3),
        ShapeInference::Declined { .. }
    ));
}

/// Ops that resolve to `Declined` under the probe below, and therefore reach
/// ORT's CPU EP rather than ours when they appear in a graph.
///
/// Three groups, and only the third is work we intend to do.
const DECLINED: &[(&str, &str)] = &[
    // ── 1. Data-dependent. The output shape is a function of an input's
    //       *values*, not its shape.
    //
    //       Being data-dependent is **not** by itself a reason to decline.
    //       `for_node` runs at capability time and sees only shapes, so it
    //       cannot compute the extent — but it does not have to. It only has to
    //       return a rule. `infer_shapes` then runs at **Compute** time with
    //       `TensorView`s, values included, and resolves the real extent there.
    //       `Compress` and `DFT` are claimed that way.
    //
    //       What keeps the rest here is cost, not possibility: their extent can
    //       require the whole algorithm. `Unique` and `NonMaxSuppression` have
    //       moved to KernelSizedOutput so selection runs once at Compute time.
    ("", "NonZero"),   // output length = count of non-zeros
    ("", "Pad"),       // pads come from input[1]'s values (opset 11+)
    ("", "Unsqueeze"), // axes come from input[1] (opset 13+)
    // Several of these carry a *constant initializer* in practice, so a
    // future pass that resolves initializer values at capability time could
    // claim them. Until such a pass exists, declining is the honest answer.

    // ── 2. Internal ops emitted by our own fusion passes. They are created
    //       after capability, so they are never candidates at capability time.
    ("com.microsoft", "FusedAttention"),
    ("com.microsoft", "FusedGemm"),
    ("com.microsoft", "FusedMatMulBias"),
    ("pkg.nxrt._private", "CompressedSparseAttention"),
    ("pkg.nxrt._private", "IndexShare"),
    ("pkg.nxrt._private", "PackedVarlenAttention"),
    ("pkg.nxrt._private", "SparseKvGather"),
    ("pkg.nxrt._private", "VarlenAttention"),
    // ── 3. Inferrable but unwritten. These appear in real input graphs, we
    //       have a kernel, and we hand them to ORT anyway. This is the work.
    //
    //       Shape-preserving — output shape == input[0].shape. One line each.
    //       Pooling and CNN geometry: inferrable from `kernel_shape`,
    //       `strides`, `pads`, `dilations` and `ceil_mode`, exactly as
    //       `build_conv` already does for `Conv`.
    ("", "AveragePool"),
    ("", "LpPool"),
    ("", "MaxPool"),
    ("", "SpaceToDepth"),
    //       Inferrable from attributes or a fixed rule.
    ("", "Constant"), // shape of the `value` attribute's tensor
];

/// Ops registered only so a test can exercise the registry machinery. They are
/// not real ONNX ops and must never be expected in the shape table.
const TEST_ONLY: &[&str] = &["TotallyFakeOp"];

/// Does this op decline shape inference for *every* plausible node?
///
/// A single probe is not enough. `Conv` reads `input_shapes[1][0]` for its
/// output channel count and needs rank >= 3, so a one-input rank-2 probe
/// reports it as declining when it is in fact covered. Sweep a matrix of
/// arities and ranks instead, and count an op as declining only when no shape
/// in the matrix produces a rule.
///
/// Opsets matter too: several arms switch behaviour at an opset boundary
/// (`Unsqueeze`'s axes moved from attribute to input at 13, `ReductionFromInput`
/// at 18). Sweeping them keeps the allowlist from encoding one arbitrary point.
///
/// Attributes are swept, including the empty bundle. Most rules fall back to
/// the ONNX default when an attribute is absent (`int_attr("axis")
/// .unwrap_or(..)`), and the empty bundle keeps that honest. But a few rules
/// genuinely cannot: `com.microsoft::MatMulNBits` derives its output width from
/// `N`, and a node without `N` is malformed rather than defaulted, so `for_node`
/// declines it. Probing that op with no attributes reports a gap that does not
/// exist on any real graph. Supplying a plausible bundle is the more faithful
/// model of production, and an op still counts as declining unless *some* point
/// in the matrix yields a rule.
fn declines_at(op_type: &str, domain: &str, opsets: &[i64]) -> bool {
    if domain.is_empty() && op_type == "DequantizePacked" {
        let mut node = Node::new(NodeId(0), op_type, vec![Some(ValueId(0))], vec![ValueId(1)]);
        node.version = Some(29);
        node.attributes
            .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![32]));
        return !matches!(
            ShapeInference::for_node(&node, &[vec![None]], 1),
            ShapeInference::StaticOutputs(shapes) if shapes == vec![vec![32]]
        );
    }

    if (domain, op_type) == ("pkg.nxrt._private", "DsaIndexSelect") {
        let inputs = (0..4).map(|i| Some(ValueId(i))).collect();
        let mut node = Node::new(NodeId(0), op_type, inputs, vec![ValueId(100)]);
        node.set_domain(domain.to_string());
        node.version = Some(1);
        node.attributes.insert("top_k".into(), Attribute::Int(4));
        node.attributes
            .insert("scale".into(), Attribute::Float(0.125));
        let input_shapes = vec![
            vec![Some(2), Some(3), Some(4), Some(8)],
            vec![Some(2), Some(16), Some(8)],
            vec![Some(2), Some(3), Some(4)],
            vec![Some(2), Some(1), Some(3), Some(16)],
        ];
        return matches!(
            ShapeInference::for_node(&node, &input_shapes, 1),
            ShapeInference::Declined { .. }
        );
    }

    const SHAPES: &[&[usize]] = &[&[8], &[4, 8], &[2, 3, 8], &[1, 3, 8, 8]];
    /// The integer attributes `for_node` reads, with values consistent with
    /// `SHAPES` (width 8, so `N`/`K` of 8 and a valid `axis`/`num_groups`).
    const ATTR_BUNDLES: &[&[(&str, i64)]] = &[
        &[],
        &[
            ("N", 8),
            ("K", 8),
            ("axis", 0),
            ("num_groups", 1),
            ("block_size", 32),
            ("bits", 4),
        ],
    ];

    for &opset in opsets {
        for arity in 1..=4usize {
            for shape in SHAPES {
                for attrs in ATTR_BUNDLES {
                    let inputs: Vec<Option<ValueId>> =
                        (0..arity).map(|i| Some(ValueId(i as u32))).collect();
                    let mut node = Node::new(NodeId(0), op_type, inputs, vec![ValueId(100)]);
                    node.set_domain(domain.to_string());
                    node.version = Some(opset);
                    for (name, value) in *attrs {
                        node.attributes
                            .insert((*name).to_string(), Attribute::Int(*value));
                    }
                    let input_shapes: Vec<Vec<Option<usize>>> = (0..arity)
                        .map(|_| shape.iter().map(|&d| Some(d)).collect())
                        .collect();
                    if !matches!(
                        ShapeInference::for_node(&node, &input_shapes, 1),
                        ShapeInference::Declined { .. }
                    ) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn declines(op_type: &str, domain: &str) -> bool {
    const OPSETS: &[i64] = &[1, 13, 18, 22, 23, 27, 28, 29];
    declines_at(op_type, domain, OPSETS)
}

/// Enumerate from `OpRegistry::keys()`, not from
/// `build_cpu_registry_with_descriptors()`.
///
/// The descriptor list is *not* the registry: `register_cnn_ops` writes
/// straight to the inner `OpRegistry`, so `Resize`, `GridSample`,
/// `ConvTranspose`, `MaxPool`, the pooling family and `GroupNormalization`
/// never appear in the descriptors. `supports_op` keys off the registry, so
/// those ops are claimed and then dropped by the shape filter — invisible to
/// an inventory built on descriptors. `keys()` is the same set `supports_op`
/// consults, which is what makes it the right source of truth here.
fn registered_ops() -> Vec<(String, String)> {
    let ep = onnx_runtime_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
    let registry = ep.registry();
    let mut ops: Vec<(String, String)> = registry
        .keys()
        .filter(|k| !TEST_ONLY.contains(&k.op_type.as_str()))
        .map(|k| (k.domain.clone(), k.op_type.clone()))
        .collect();
    ops.sort();
    ops.dedup();
    ops
}

fn registered_op_versions() -> std::collections::BTreeMap<(String, String), Vec<i64>> {
    let ep = onnx_runtime_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
    let mut versions = std::collections::BTreeMap::<_, Vec<_>>::new();
    for key in ep.registry().keys() {
        if TEST_ONLY.contains(&key.op_type.as_str()) {
            continue;
        }
        let version = i64::try_from(key.since_version).expect("ONNX opsets fit in i64");
        versions
            .entry((key.domain.clone(), key.op_type.clone()))
            .or_default()
            .push(version);
    }
    versions
}

#[test]
fn compact_gqa_stays_native_only_without_an_ort_shape_rule() {
    use onnx_runtime_ep_plugin::ep::{SHIPPED_ORT_EXCLUSIONS, first_excluded_revision};

    let domain = "nxrt.internal";
    let op = "CompactGroupQueryAttention";
    assert!(registered_ops().contains(&(domain.into(), op.into())));
    assert!(declines_at(op, domain, &[1]));
    assert_eq!(
        first_excluded_revision(SHIPPED_ORT_EXCLUSIONS, domain, op),
        Some(0),
        "CompactGQA needs the Native retained-state binder; exclude every ORT revision"
    );
}

#[test]
fn every_registered_op_has_a_shape_rule_or_is_a_known_gap() {
    use onnx_runtime_ep_plugin::ep::{SHIPPED_ORT_EXCLUSIONS, first_excluded_revision};

    let (_, descriptors) = onnx_runtime_ep_cpu::build_cpu_registry_with_descriptors().unwrap();
    let raw_abi_ops: std::collections::BTreeSet<_> = descriptors
        .iter()
        .filter(|descriptor| descriptor.supports_raw_tensor_abi)
        .map(|descriptor| (descriptor.domain.clone(), descriptor.op_type.clone()))
        .collect();
    // Managed host kernels and operators excluded at every revision never
    // reach the raw plugin's shape filter.
    let actual: Vec<(String, String)> = registered_op_versions()
        .into_iter()
        .filter(|(key, _)| raw_abi_ops.contains(key))
        .filter(|((domain, op), _)| {
            first_excluded_revision(SHIPPED_ORT_EXCLUSIONS, domain, op) != Some(0)
        })
        .filter(|((domain, op), versions)| declines_at(op, domain, versions))
        .map(|(key, _)| key)
        .collect();

    let mut expected: Vec<(String, String)> = DECLINED
        .iter()
        .map(|(d, o)| ((*d).to_string(), (*o).to_string()))
        .collect();
    expected.sort();

    let newly_declined: Vec<_> = actual.iter().filter(|e| !expected.contains(e)).collect();
    let newly_covered: Vec<_> = expected.iter().filter(|e| !actual.contains(e)).collect();

    assert!(
        newly_declined.is_empty(),
        "these registered ops have no shape rule, so `GetCapability` will \
         silently hand them to ORT's CPU EP: {newly_declined:?}. Write the \
         rule in `ShapeInference::for_node`, or — if the output shape is \
         genuinely data-dependent — add it to `DECLINED` with which group it \
         belongs to."
    );
    assert!(
        newly_covered.is_empty(),
        "these ops now have a shape rule but are still listed as declined: \
         {newly_covered:?}. Remove them from `DECLINED` so the list keeps \
         describing reality."
    );
}

#[test]
fn kernel_sized_output_strategy_census_is_exact_and_registered() {
    const EXPECTED: &[(&str, &str)] = &[("", "NonMaxSuppression"), ("", "Unique")];
    let actual = onnx_runtime_ep_plugin::compute::kernel_sized_output_strategy_census();
    assert!(
        !actual.is_empty(),
        "kernel-sized output census must not be empty"
    );
    assert_eq!(
        actual, EXPECTED,
        "kernel-sized output strategies changed; update the execution-contract tests explicitly"
    );

    let registered = registered_ops();
    for &(domain, op_type) in actual {
        assert!(
            registered.contains(&(domain.to_string(), op_type.to_string())),
            "{domain}::{op_type} has a kernel-sized strategy but no registered CPU kernel"
        );
        let mut node = Node::new(NodeId(0), op_type, vec![Some(ValueId(0))], vec![ValueId(1)]);
        node.set_domain(domain.to_string());
        assert!(
            matches!(
                ShapeInference::for_node(&node, &[vec![Some(4)]], 1),
                ShapeInference::KernelSizedOutputs
            ),
            "{domain}::{op_type} is listed but does not select KernelSizedOutputs"
        );
    }
}

/// Every activation and normalisation op this EP owns must be assigned to it.
///
/// These are the families #1082, #1093 and #1097 made reachable. A regression
/// here means real transformer nodes silently execute on ORT again.
///
/// The list is asserted in both directions. An op that stops being registered
/// fails just as loudly as one that stops having a shape rule: renaming or
/// dropping a kernel does not get to quietly hand the op back to ORT, and a
/// filter of the form `registered.contains(op) && declines(op)` would let
/// exactly that through.
#[test]
fn no_activation_or_norm_op_is_left_to_ort() {
    const REQUIRED: &[(&str, &str)] = &[
        ("", "Relu"),
        ("", "Sigmoid"),
        ("", "Tanh"),
        ("", "Erf"),
        ("", "Exp"),
        ("", "Log"),
        ("", "Sqrt"),
        ("", "Gelu"),
        ("", "HardSigmoid"),
        ("", "LeakyRelu"),
        ("", "Elu"),
        ("", "Selu"),
        ("", "Softplus"),
        ("", "Softsign"),
        ("", "PRelu"),
        ("", "ThresholdedRelu"),
        ("", "Celu"),
        ("", "Mish"),
        ("", "Softmax"),
        ("", "LogSoftmax"),
        ("", "Swish"),
        ("", "Sin"),
        ("", "Cos"),
        ("", "Tan"),
        ("", "Asin"),
        ("", "Acos"),
        ("", "Atan"),
        ("", "Sinh"),
        ("", "Cosh"),
        ("", "Asinh"),
        ("", "Acosh"),
        ("", "Atanh"),
        ("", "LayerNormalization"),
        ("", "RMSNormalization"),
        ("com.microsoft", "FastGelu"),
        ("com.microsoft", "QuickGelu"),
        ("com.microsoft", "BiasGelu"),
        ("com.microsoft", "Silu"),
        ("com.microsoft", "SkipLayerNormalization"),
        ("com.microsoft", "SkipSimplifiedLayerNormalization"),
        ("com.microsoft", "SimplifiedLayerNormalization"),
    ];

    let registered = registered_ops();
    let unregistered: Vec<_> = REQUIRED
        .iter()
        .filter(|(domain, op)| !registered.contains(&((*domain).to_string(), (*op).to_string())))
        .collect();
    assert!(
        unregistered.is_empty(),
        "these ops are no longer registered by the CPU EP, so ORT will execute \
         them: {unregistered:?}. Restore the registration, or — if the kernel \
         was deliberately dropped — remove the op from REQUIRED and say why."
    );

    let declining: Vec<_> = REQUIRED
        .iter()
        .filter(|(domain, op)| declines(op, domain))
        .collect();
    assert!(
        declining.is_empty(),
        "these activation/norm ops are registered but decline shape \
         inference, so they run on ORT's CPU EP: {declining:?}"
    );
}

/// The shape table is not the only fail-closed filter in `GetCapability`.
///
/// `node_passes_dtype_filter` looks the node's op up in the plugin's
/// `KernelRegistryEntry` list and returns `false` when there is no entry, so an
/// op missing from that list is claimed by `supports_op` and then dropped —
/// handed to ORT's CPU EP just as surely as a missing shape rule.
///
/// That list is derived from `build_cpu_registry_with_descriptors`, which used
/// to record keys as they were registered. `register_cnn_ops` takes `&mut
/// OpRegistry` and wrote past the recorder, so 18 ops were in the registry but
/// not the descriptors — including `PRelu`, `BatchNormalization`,
/// `InstanceNormalization` and `GroupNormalization`, all of which this EP is
/// supposed to own. Descriptors are now derived from the registry itself, except
/// for deliberately standalone-only kernels.
#[test]
fn every_registered_op_has_a_kernel_registry_entry() {
    use onnx_runtime_ep_cpu::build_cpu_registry_with_descriptors;
    use onnx_runtime_ir::is_default_domain;

    let (registry, descriptors) = build_cpu_registry_with_descriptors().unwrap();
    let is_standalone_roi = |domain: &str, op: &str| {
        is_default_domain(domain) && matches!(op, "RoiAlign" | "MaxRoiPool")
    };
    assert!(
        descriptors
            .iter()
            .all(|d| !is_standalone_roi(&d.domain, &d.op_type)),
        "standalone-only ONNX ROI kernels must not be advertised by the ORT CPU plugin"
    );
    let described: std::collections::BTreeSet<(String, String)> = descriptors
        .iter()
        .map(|d| (d.domain.clone(), d.op_type.clone()))
        .collect();

    let missing: Vec<String> = registry
        .keys()
        .filter(|k| !is_standalone_roi(&k.domain, &k.op_type))
        .filter(|k| !described.contains(&(k.domain.clone(), k.op_type.clone())))
        .map(|k| format!("{}::{}", k.domain, k.op_type))
        .collect();

    assert!(
        missing.is_empty(),
        "{} registered ops have no kernel-registry entry, so the dtype filter \
         fails closed on them and GetCapability hands them to ORT's CPU EP: \
         {missing:?}",
        missing.len()
    );
}

/// The activation and normalisation ops this EP owns must clear *both*
/// fail-closed filters, not just the shape one.
///
/// `no_activation_or_norm_op_is_left_to_ort` checked the shape table only, and
/// passed while `PRelu` was being declined by the dtype filter in production.
#[test]
fn activation_and_norm_ops_clear_every_capability_filter() {
    use onnx_runtime_ep_cpu::build_cpu_registry_with_descriptors;

    /// Ops whose whole purpose is an activation or a normalisation. If one of
    /// these reaches ORT's CPU EP, the EP is not doing its job.
    ///
    /// `Celu` and `Mish` used to be listed here as deliberate absences,
    /// with a note to add them the moment a kernel landed. It has landed, so
    /// they are held to the same standard as the rest: both the shape filter
    /// and the dtype filter, which is the pair `PRelu` slipped between.
    const OWNED: &[(&str, &str)] = &[
        ("", "Celu"),
        ("", "Mish"),
        ("", "Tanh"),
        ("", "Sigmoid"),
        ("", "Erf"),
        ("", "Sqrt"),
        ("", "Exp"),
        ("", "Gelu"),
        ("", "Relu"),
        ("", "LeakyRelu"),
        ("", "PRelu"),
        ("", "Elu"),
        ("", "Selu"),
        ("", "Softplus"),
        ("", "Softsign"),
        ("", "HardSigmoid"),
        ("", "ThresholdedRelu"),
        ("", "Swish"),
        ("", "Softmax"),
        ("", "LogSoftmax"),
        ("", "LayerNormalization"),
        ("", "RMSNormalization"),
        ("", "BatchNormalization"),
        ("", "InstanceNormalization"),
        ("", "GroupNormalization"),
        ("", "LpNormalization"),
        ("com.microsoft", "FastGelu"),
        ("com.microsoft", "QuickGelu"),
        ("com.microsoft", "BiasGelu"),
        ("com.microsoft", "Gelu"),
        ("com.microsoft", "Silu"),
        ("com.microsoft", "SkipLayerNormalization"),
        ("com.microsoft", "SkipSimplifiedLayerNormalization"),
        ("com.microsoft", "SimplifiedLayerNormalization"),
    ];

    let (registry, descriptors) = build_cpu_registry_with_descriptors().unwrap();
    let described: std::collections::BTreeSet<(String, String)> = descriptors
        .iter()
        .map(|d| (d.domain.clone(), d.op_type.clone()))
        .collect();
    let registered: std::collections::BTreeSet<(String, String)> = registry
        .keys()
        .map(|k| (k.domain.clone(), k.op_type.clone()))
        .collect();

    let mut problems = Vec::new();
    for (domain, op) in OWNED {
        let key = (domain.to_string(), op.to_string());
        // Assert registration too: a deleted kernel would otherwise make this
        // test pass by having nothing left to check.
        if !registered.contains(&key) {
            problems.push(format!("{domain}::{op}: not registered by the CPU EP"));
            continue;
        }
        if !described.contains(&key) {
            problems.push(format!(
                "{domain}::{op}: no kernel-registry entry (dtype filter declines it)"
            ));
        }
        if declines(op, domain) {
            problems.push(format!(
                "{domain}::{op}: no shape rule (shape filter declines it)"
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "these activation/normalisation ops would be handed to ORT's CPU EP:\n  {}",
        problems.join("\n  ")
    );
}
