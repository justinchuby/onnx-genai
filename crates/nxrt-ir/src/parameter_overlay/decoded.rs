//! Standard DQP29 coefficients, preserving original packed storage and CPU streaming.
use super::*;
use crate::{WeightRef, packed_matmul::PackedMatMul};

#[derive(Clone)]
pub(super) struct PackedSourceContract {
    pub(super) format: crate::dequantize_packed::Format,
    pub(super) k: usize,
    pub(super) n: usize,
    source: WeightRef,
}
impl std::fmt::Debug for PackedSourceContract {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackedSourceContract")
            .field("format", &self.format)
            .field("k", &self.k)
            .field("n", &self.n)
            .field("storage_dtype", &self.source.dtype())
            .field("storage_shape", &self.source.dims())
            .finish_non_exhaustive()
    }
}
pub(super) struct DecodedParameter {
    pub(super) contract: PackedSourceContract,
    pub(super) uses: Vec<LinearParameterUse>,
    pub(super) edges: HashMap<(ValueId, NodeId, u32), ValueId>,
}
pub(super) fn analyze(
    graph: &Graph,
    selected: &[(String, ValueId)],
) -> Result<HashMap<ValueId, DecodedParameter>, ParameterOverlayError> {
    let selected = selected
        .iter()
        .map(|(name, id)| (*id, name.as_str()))
        .collect::<HashMap<_, _>>();
    // Name-based capture handling also refuses ambiguous same-name escapes.
    let captured_names = graph
        .subgraphs()
        .values()
        .flat_map(Graph::required_outer_names)
        .chain(
            graph
                .model_functions
                .values()
                .flat_map(|f| f.body.required_outer_names()),
        )
        .collect::<HashSet<_>>();
    let captured = graph
        .values()
        .iter()
        .filter_map(|(id, v)| {
            v.name
                .as_ref()
                .filter(|n| captured_names.contains(*n))
                .map(|_| id)
        })
        .collect();
    let mut result: HashMap<ValueId, DecodedParameter> = HashMap::new();
    for (_, node) in graph.nodes().iter() {
        let block_layout = |format: &str| {
            crate::dequantize_packed::Format::parse(format).and_then(|format| {
                matches!(
                    format,
                    crate::dequantize_packed::Format::Q8_0 | crate::dequantize_packed::Format::Q4K
                )
                .then(|| format.block())
            })
        };
        let Ok(pattern) = PackedMatMul::recognize(graph, node, &captured, block_layout)
            .or_else(|_| PackedMatMul::recognize_verified_gguf(graph, node, block_layout))
        else {
            continue;
        };
        let Some(name) = selected.get(&pattern.weight) else {
            continue;
        };
        let format = crate::dequantize_packed::Format::parse(&pattern.format).ok_or_else(|| {
            refusal(
                name,
                "DQP29 coefficient proof",
                "recognized encoding has no canonical packed format",
            )
        })?;
        let mut edges = HashMap::new();
        for id in &pattern.removed {
            let producer = graph.node(*id);
            if graph
                .model_functions
                .contains_key(&crate::ModelFunctionKey::from_node(producer))
            {
                return Err(refusal(
                    name,
                    "DQP29 coefficient proof",
                    "model-local function overrides a decoded primitive; legalize and prove actual semantics first",
                ));
            }
            let ([Some(input)], [Some(output)]) =
                (producer.inputs.as_slice(), producer.outputs.as_slice())
            else {
                return Err(refusal(
                    name,
                    "DQP29 coefficient proof",
                    "decoded view does not have one input and output",
                ));
            };
            edges.insert((*input, *id, 0), *output);
        }
        if graph
            .model_functions
            .contains_key(&crate::ModelFunctionKey::from_node(node))
            && crate::packed_matmul::verified_packed_mul_mat(graph, node).is_none()
        {
            return Err(refusal(
                name,
                "DQP29 coefficient proof",
                "model-local function overrides MatMul; legalize actual coefficient application first",
            ));
        }
        let usage = LinearParameterUse {
            node: node.id,
            activation: pattern.activation,
            output: pattern.output,
            operand: MatrixOperand::Right,
            stored_transposed: true,
            gemm: None,
        };
        if let Some(previous) = result.get_mut(&pattern.weight) {
            if previous.contract.format != format
                || previous.contract.k != pattern.k
                || previous.contract.n != pattern.n
            {
                return Err(refusal(
                    name,
                    "DQP29 coefficient proof",
                    "one original packed source has incompatible logical shape/format across coefficient uses; use distinct source identities",
                ));
            }
            previous.uses.push(usage);
            previous.edges.extend(edges);
        } else {
            result.insert(
                pattern.weight,
                DecodedParameter {
                    contract: PackedSourceContract {
                        format,
                        k: pattern.k,
                        n: pattern.n,
                        source: graph.initializers()[&pattern.weight].clone(),
                    },
                    uses: vec![usage],
                    edges,
                },
            );
        }
    }
    Ok(result)
}

/// One cold requirement per actual base projection. This is never a hot binding
/// lookup: the owning session validates it once against its compiled graph.
#[derive(Clone, Debug)]
pub(super) struct StreamingBase {
    pub(super) contract: PackedSourceContract,
    pub(super) output_name: String,
}
impl StreamingBase {
    pub(super) fn inspect<'a>(
        &'a self,
        graph: &'a Graph,
        parameter: &str,
    ) -> Result<(&'a WeightRef, &'a WeightRef), ParameterOverlayError> {
        let fail = |reason: String| refusal(parameter, "compiled packed base", reason);
        let outputs = graph
            .values()
            .iter()
            .filter(|(_, v)| v.name.as_deref() == Some(self.output_name.as_str()))
            .map(|(id, _)| id)
            .collect::<Vec<_>>();
        let [output] = outputs.as_slice() else {
            return Err(fail(format!(
                "expected one compiled base output {:?}; preserve cold overlay identity or select a streaming-capable provider",
                self.output_name
            )));
        };
        let node = graph
            .value(*output)
            .producer
            .map(|id| graph.node(id))
            .ok_or_else(|| fail("compiled base output has no producer".into()))?;
        if node.domain != crate::RUNTIME_DOMAIN
            || node.op_type != "BlockQuantizedMatMul"
            || !node.overload.is_empty()
            || node
                .attr("_nxrt_stream_decoded_rows")
                .and_then(Attribute::as_int)
                != Some(1)
            || node.attr("K").and_then(Attribute::as_int) != Some(self.contract.k as i64)
            || node.attr("N").and_then(Attribute::as_int) != Some(self.contract.n as i64)
            || !matches!(node.attr("format"),Some(Attribute::String(v)) if v.as_slice()==self.contract.format.name().as_bytes())
        {
            return Err(fail(format!(
                "base {:?} did not compile to an exact streamed BlockQuantizedMatMul for format {:?} [N={},K={}]; select a supported CPU layout with a private decoded chain, never materialize/reinterpret this adapter base",
                self.output_name, self.contract.format, self.contract.n, self.contract.k
            )));
        }
        if graph
            .model_functions
            .contains_key(&crate::ModelFunctionKey::from_node(node))
        {
            return Err(fail("compiled packed primitive is shadowed by a model-local function; preserve an actual provider primitive before publishing this adapter capability".into()));
        }
        let arithmetic = crate::packed_arithmetic::ActivationArithmetic::from_node(node)
            .map_err(|reason| fail(format!("compiled base arithmetic ABI is invalid: {reason}")))?;
        if arithmetic != crate::packed_arithmetic::ActivationArithmetic::Float32 {
            return Err(fail(format!(
                "original DQP29/MatMul computes F32 activations but compiled base requests {arithmetic:?}; preserve Float32 arithmetic instead of quantizing adapter-base activations"
            )));
        }
        let ([Some(activation), Some(weight)], [Some(result)]) =
            (node.inputs.as_slice(), node.outputs.as_slice())
        else {
            return Err(fail("compiled DQP29 base must have exactly activation/packed-weight inputs and one output; a bias or composite arithmetic needs its own proof".into()));
        };
        if result != output
            || !graph.value_type_is_known(*activation)
            || !graph.value_type_is_known(*output)
            || graph.value(*activation).dtype() != DataType::Float32
            || graph.value(*output).dtype() != DataType::Float32
            || graph.value(*activation).shape().last() != Some(&crate::Dim::Static(self.contract.k))
            || graph.value(*output).shape().last() != Some(&crate::Dim::Static(self.contract.n))
        {
            return Err(fail("compiled DQP29 base changed the original known Float32 activation/result coefficient geometry; preserve original F32 arithmetic and exact K/N".into()));
        }
        if !graph.is_constant_initializer(*weight) || graph.value(*weight).producer.is_some() {
            return Err(fail("compiled packed source is not an immutable initializer (input override or producer escape); preserve constant original weight ownership before enabling adapters".into()));
        }
        let actual = graph.initializers().get(weight).ok_or_else(|| {
            fail("compiled packed weight is not an immutable source initializer".into())
        })?;
        let (width, bytes) = self.contract.format.block();
        let shape = [self.contract.n, self.contract.k / width, bytes];
        if actual.dtype() != DataType::Uint8 || actual.dims() != shape {
            return Err(fail(format!(
                "compiled packed weight has {:?}/{:?}, expected UINT8 {shape:?}; preserve exact source byte extent",
                actual.dtype(),
                actual.dims()
            )));
        }
        let expected_bytes = shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| fail("compiled packed byte extent overflows usize".into()))?;
        let actual_bytes = match actual {
            WeightRef::Inline(t) => Some(t.data.len()),
            WeightRef::External { length, .. } => Some(*length),
            WeightRef::Unresolved { .. } => None,
        };
        if actual_bytes != Some(expected_bytes) {
            return Err(fail(format!(
                "compiled packed byte extent {actual_bytes:?} differs from exact original encoded extent {expected_bytes}; retain a resolved complete source range"
            )));
        }
        Ok((&self.contract.source, actual))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TensorData, static_shape};
    fn fixture(q4: bool) -> (Graph, ValueId, ValueId, NodeId) {
        let mut graph = Graph::new();
        graph.ir_version = Some(10);
        graph.set_opset_import(String::new(), 29);
        let (k, n, bytes, format) = if q4 {
            (256, 8, 8 * 144, "gguf:q4_k")
        } else {
            (32, 8, 8 * 34, "gguf:q8_0")
        };
        let activation =
            graph.create_named_value("activation", DataType::Float32, static_shape([3, k]));
        graph.add_input(activation);
        let weight =
            graph.create_named_value("original.weight", DataType::Uint8, static_shape([bytes]));
        graph.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Uint8, vec![bytes], vec![0; bytes]).into(),
            ),
        );
        let decoded = graph.create_named_value("decoded", DataType::Float32, static_shape([n, k]));
        let mut dq = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(weight)],
            vec![decoded],
        );
        dq.attributes.insert(
            "format".into(),
            Attribute::String(format.as_bytes().to_vec()),
        );
        dq.attributes
            .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
        dq.attributes
            .insert("output_dtype".into(), Attribute::Int(1));
        graph.insert_node(dq);
        let rhs = graph.create_named_value("transposed", DataType::Float32, static_shape([k, n]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(decoded)],
            vec![rhs],
        ));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([3, n]));
        let mm = graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(activation), Some(rhs)],
            vec![output],
        ));
        graph.add_output(output);
        (graph, weight, rhs, mm)
    }
    #[test]
    fn private_dqp29_q8_and_q4k_complete_coefficients_are_proven_without_payload_decode() {
        for q4 in [false, true] {
            let (graph, _, _, _) = fixture(q4);
            let proof = inspect_complete_linear_parameter(&graph, "original.weight").unwrap();
            assert_eq!(proof.rows(), 8);
            assert_eq!(proof.columns(), if q4 { 256 } else { 32 });
            assert_eq!(proof.coefficient_axes().unwrap(), MatrixAxes::OutIn);
            let (lowered, ports) = plan_parameter_overlays(graph, &["original.weight".into()])
                .unwrap()
                .lower()
                .unwrap()
                .into_parts();
            assert!(
                ports[0]
                    .compiled_packed_sources(&lowered)
                    .unwrap_err()
                    .to_string()
                    .contains("streamed BlockQuantizedMatMul"),
                "source topology alone must never mint actual compiled capability"
            );
        }
    }
    #[test]
    fn shared_decoded_dqp_chain_is_refused_even_if_both_consumers_are_matmul() {
        let (mut graph, _, rhs, mm) = fixture(false);
        let activation = graph.node(mm).inputs[0];
        let output = graph.create_named_value("second", DataType::Float32, static_shape([3, 8]));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![activation, Some(rhs)],
            vec![output],
        ));
        graph.add_output(output);
        assert!(inspect_complete_linear_parameter(&graph, "original.weight").is_err());
    }
    #[test]
    fn complete_dqp_scope_refuses_extra_raw_gather_consumer() {
        let (mut graph, weight, _, _) = fixture(false);
        let ids = graph.create_named_value("ids", DataType::Int64, static_shape([1]));
        graph.add_input(ids);
        let out = graph.create_named_value("raw_byte", DataType::Uint8, static_shape([1]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Gather",
            vec![Some(weight), Some(ids)],
            vec![out],
        ));
        graph.add_output(out);
        let error = inspect_complete_linear_parameter(&graph, "original.weight").unwrap_err();
        assert!(error.to_string().contains("Gather"), "{error}");
    }
    #[test]
    fn compiled_stream_contract_checks_exact_format_geometry_and_original_byte_references() {
        let (graph, source, _, _) = fixture(false);
        let original = graph.initializers()[&source].clone();
        let (mut graph, ports) = plan_parameter_overlays(graph, &["original.weight".into()])
            .unwrap()
            .lower()
            .unwrap()
            .into_parts();
        let output = graph
            .values()
            .iter()
            .find(|(_, v)| {
                v.name.as_deref().is_some_and(|name| {
                    name.starts_with("__nxrt.parameter.") && name.ends_with(".base")
                })
            })
            .unwrap()
            .0;
        let mm = graph.value(output).producer.unwrap();
        let activation = graph.node(mm).inputs[0];
        let packed = graph.create_value(DataType::Uint8, static_shape([8, 1, 34]));
        let mut weight = original;
        if let WeightRef::Inline(ref mut t) = weight {
            std::sync::Arc::make_mut(t).dims = vec![8, 1, 34];
        }
        graph.set_initializer(packed, weight);
        let mut node = Node::new(
            mm,
            "BlockQuantizedMatMul",
            vec![activation, Some(packed)],
            vec![output],
        );
        node.domain = crate::RUNTIME_DOMAIN.into();
        node.attributes.insert("K".into(), Attribute::Int(32));
        node.attributes.insert("N".into(), Attribute::Int(8));
        node.attributes
            .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
        node.attributes
            .insert("_nxrt_stream_decoded_rows".into(), Attribute::Int(1));
        graph.replace_node(mm, node);
        let pairs = ports[0].compiled_packed_sources(&graph).unwrap();
        let (WeightRef::Inline(a), WeightRef::Inline(b)) = pairs[0] else {
            panic!("test source is inline")
        };
        assert!(a.data.shares_owner_with(&b.data));
        graph.add_input(packed);
        assert!(
            ports[0]
                .compiled_packed_sources(&graph)
                .unwrap_err()
                .to_string()
                .contains("immutable initializer"),
            "same mapped/inline owner cannot authorize an overridable graph input"
        );
        graph.retain_inputs(|id| id != packed);

        graph.node_mut(mm).attributes_mut().insert(
            crate::packed_arithmetic::ATTRIBUTE.into(),
            Attribute::String(b"q8_0".to_vec()),
        );
        graph
            .node_mut(mm)
            .attributes_mut()
            .insert("block_layout_version".into(), Attribute::Int(2));
        assert!(
            ports[0]
                .compiled_packed_sources(&graph)
                .unwrap_err()
                .to_string()
                .contains("Float32 arithmetic"),
            "same packed source with quantized activation arithmetic is not the original DQP29 F32 computation"
        );
        graph.node_mut(mm).attributes_mut().insert(
            crate::packed_arithmetic::ATTRIBUTE.into(),
            Attribute::String(b"float32".to_vec()),
        );
        assert!(
            ports[0].compiled_packed_sources(&graph).is_err(),
            "Float32 with version2 is not a valid arithmetic ABI"
        );
        graph
            .node_mut(mm)
            .attributes_mut()
            .remove(crate::packed_arithmetic::ATTRIBUTE);
        graph
            .node_mut(mm)
            .attributes_mut()
            .remove("block_layout_version");
        graph
            .node_mut(mm)
            .attributes_mut()
            .insert("K".into(), Attribute::Int(64));
        assert!(ports[0].compiled_packed_sources(&graph).is_err());
        graph
            .node_mut(mm)
            .attributes_mut()
            .insert("K".into(), Attribute::Int(32));
        graph
            .node_mut(mm)
            .attributes_mut()
            .insert("_nxrt_stream_decoded_rows".into(), Attribute::Int(0));
        assert!(ports[0].compiled_packed_sources(&graph).is_err());
    }
    #[test]
    fn dqp_scope_refuses_wrong_revision_narrow_decode_other_encoding_and_output_escape() {
        for case in 0..4 {
            let (mut graph, _, rhs, _) = fixture(false);
            let dq = graph
                .nodes()
                .iter()
                .find(|(_, n)| n.op_type == "DequantizePacked")
                .unwrap()
                .0;
            match case {
                0 => graph.node_mut(dq).set_version(Some(28)),
                1 => {
                    graph.node_mut(dq).attributes_mut().insert(
                        "output_dtype".into(),
                        Attribute::Int(DataType::Float16.to_onnx().into()),
                    );
                }
                2 => {
                    graph
                        .node_mut(dq)
                        .attributes_mut()
                        .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
                }
                _ => graph.add_output(rhs),
            }
            assert!(
                inspect_complete_linear_parameter(&graph, "original.weight").is_err(),
                "case {case} must not expose an incomplete/nonstreaming adapter target"
            );
        }
    }
    #[test]
    fn dense_and_decoded_selected_operands_cannot_double_lower_one_application() {
        let (mut graph, _, _, mm) = fixture(false);
        let activation = graph.node(mm).inputs[0].unwrap();
        graph.retain_inputs(|id| id != activation);
        graph.set_initializer(
            activation,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![3, 32], vec![0; 3 * 32 * 4]).into(),
            ),
        );
        let error =
            plan_parameter_overlays(graph, &["activation".into(), "original.weight".into()])
                .err()
                .expect("crossed application must refuse");
        assert!(error.to_string().contains("same operation"), "{error}");
    }

    fn canonical_packed_mul_mat_body(
        format: crate::dequantize_packed::Format,
        n: usize,
        k: usize,
    ) -> Graph {
        let mut body = Graph::new();
        body.set_opset_import(String::new(), 29);
        let x_in = body.create_named_value("X", DataType::Float32, vec![]);
        let w_in = body.create_named_value("W", DataType::Uint8, vec![]);
        body.add_input(x_in);
        body.add_input(w_in);
        let decoded = body.create_named_value("decoded", DataType::Float32, static_shape([n, k]));
        let transposed =
            body.create_named_value("transposed", DataType::Float32, static_shape([k, n]));
        let y_out = body.create_named_value("Y", DataType::Float32, vec![]);
        body.add_output(y_out);

        let mut dq = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(w_in)],
            vec![decoded],
        );
        dq.attributes.insert(
            "format".into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
        dq.attributes
            .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
        body.insert_node(dq);

        let mut tr = Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(decoded)],
            vec![transposed],
        );
        tr.attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        body.insert_node(tr);

        body.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x_in), Some(transposed)],
            vec![y_out],
        ));
        body
    }

    #[test]
    fn verified_pkg_gguf_mul_mat_is_admitted_and_tampered_function_is_refused() {
        for format in [
            crate::dequantize_packed::Format::Q8_0,
            crate::dequantize_packed::Format::Q4K,
        ] {
            let (width, block_bytes) = format.block();
            let (n, k) = (2usize, width);
            let packed_bytes = n * (k / width) * block_bytes;
            let mut graph = Graph::new();
            graph.ir_version = Some(10);
            graph.set_opset_import(String::new(), 29);
            graph.set_opset_import(
                crate::gguf_functions::DOMAIN,
                crate::gguf_functions::VERSION as u64,
            );
            let activation =
                graph.create_named_value("activation", DataType::Float32, static_shape([1, k]));
            graph.add_input(activation);
            let weight = graph.create_named_value(
                "original.weight",
                DataType::Uint8,
                static_shape([packed_bytes]),
            );
            graph.set_initializer(
                weight,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Uint8,
                        vec![packed_bytes],
                        vec![0; packed_bytes],
                    )
                    .into(),
                ),
            );
            let output =
                graph.create_named_value("projection", DataType::Float32, static_shape([1, n]));
            graph.add_output(output);

            let func = crate::gguf_functions::packed_mul_mat_typed(
                format,
                n as i64,
                k as i64,
                DataType::Float32,
                DataType::Float32,
            )
            .unwrap();
            let key = crate::ModelFunctionKey::from_function(&func);
            let mut call = Node::new(
                NodeId(0),
                func.name.as_str(),
                vec![Some(activation), Some(weight)],
                vec![output],
            );
            call.set_domain(func.domain.clone());
            call.overload = func.overload.clone();
            call.version = Some(crate::gguf_functions::VERSION);
            graph.insert_node(call);
            graph.model_functions.insert(
                key.clone(),
                crate::ModelFunction {
                    declaration: func,
                    body: canonical_packed_mul_mat_body(format, n, k),
                },
            );
            crate::gguf_functions::stamp_verified_in_graph(&mut graph);

            let param = inspect_complete_linear_parameter(&graph, "original.weight").unwrap();
            assert_eq!(param.rows(), n);
            assert_eq!(param.columns(), k);
            assert!(param.streaming.is_some());
            assert_eq!(param.uses.len(), 1);

            // Tampering with the declaration must fail closed even with a stale tag.
            let mut tampered_decl = graph.clone();
            tampered_decl
                .model_functions
                .get_mut(&key)
                .unwrap()
                .declaration
                .node
                .clear();
            assert!(
                inspect_complete_linear_parameter(&tampered_decl, "original.weight").is_err(),
                "tampered pkg.gguf ModelFunction declaration must be rejected"
            );

            // Tampering with the executable IR body must fail closed.
            let mut tampered_body = graph.clone();
            tampered_body.model_functions.get_mut(&key).unwrap().body = Graph::new();
            assert!(
                inspect_complete_linear_parameter(&tampered_body, "original.weight").is_err(),
                "tampered pkg.gguf ModelFunction body must be rejected"
            );

            // Removing the catalog entry while keeping a stale tag must fail closed.
            let mut missing_catalog = graph.clone();
            missing_catalog.model_functions.clear();
            assert!(
                inspect_complete_linear_parameter(&missing_catalog, "original.weight").is_err(),
                "stale tag without catalog entry must be rejected"
            );

            // Shadowing a primitive op (MatMul) in model_functions must fail closed.
            let mut shadowed = graph.clone();
            let shadow_decl = crate::onnx::FunctionProto {
                domain: String::new(),
                name: "MatMul".into(),
                ..Default::default()
            };
            let shadow_key = crate::ModelFunctionKey::from_function(&shadow_decl);
            shadowed.model_functions.insert(
                shadow_key,
                crate::ModelFunction {
                    declaration: shadow_decl,
                    body: Graph::new(),
                },
            );
            assert!(
                inspect_complete_linear_parameter(&shadowed, "original.weight").is_err(),
                "shadowed primitive in model_functions must be rejected"
            );

            // Contradictory output geometry must fail closed.
            let mut bad_output = graph.clone();
            bad_output
                .value_mut(output)
                .set_shape(static_shape([1, n + 1]));
            assert!(
                inspect_complete_linear_parameter(&bad_output, "original.weight").is_err(),
                "contradictory output shape must be rejected"
            );

            // Extra non-linear consumer on the same packed weight must still fail closed.
            let mut extra_use = graph;
            let leaked = extra_use.create_named_value(
                "leaked",
                DataType::Uint8,
                static_shape([packed_bytes]),
            );
            extra_use.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(weight)],
                vec![leaked],
            ));
            assert!(
                inspect_complete_linear_parameter(&extra_use, "original.weight").is_err(),
                "extra consumer on packed weight must fail complete-source admission"
            );
        }
    }
}
