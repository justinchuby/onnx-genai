//! Coefficient proofs for block-quantized ONNX matrix projections.
//!
//! This describes the operator algebra; provider admission owns supported bit
//! encodings, prepacking, arithmetic accuracy and concrete kernel execution.
//! No packed weights are decoded or replaced while applying a low-rank update.
use super::*;

pub(super) struct PackedParameter {
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) output_dtype: DataType,
    pub(super) uses: Vec<LinearParameterUse>,
    contract: DecodeContract,
}

#[derive(Debug, PartialEq, Eq)]
struct DecodeContract {
    // Initializer identities, after standard Identity aliases. Different
    // calibration sources cannot silently become one coefficient parameter.
    scales: ValueId,
    zero_points: Option<ValueId>,
    group_indices: Option<ValueId>,
    attributes: Vec<(String, i64)>,
}

fn positive_attribute(
    node: &Node,
    key: &str,
    parameter: &str,
) -> Result<usize, ParameterOverlayError> {
    match node.attr(key) {
        Some(Attribute::Int(value)) if *value > 0 => usize::try_from(*value).map_err(|_| {
            refusal(parameter, format!("MatMulNBits node #{}", node.id.0), format!(
                "{key}={value} exceeds the host address space; export representable logical coefficient dimensions"))
        }),
        value => Err(refusal(parameter, format!("MatMulNBits node #{}", node.id.0), format!(
            "{key} must be an explicit positive INT, got {value:?}; resolve the v1 quantization contract before requesting an overlay"))),
    }
}

fn immutable_input(
    graph: &Graph,
    node: &Node,
    index: usize,
    required: bool,
    aliases: &HashMap<ValueId, ValueId>,
    parameter: &str,
) -> Result<Option<ValueId>, ParameterOverlayError> {
    let input = node.inputs.get(index).copied().flatten();
    match input {
        None if !required => Ok(None),
        None => Err(refusal(parameter, format!("MatMulNBits node #{} input {index}", node.id.0),
            "required quantization input is absent; supply the immutable scale/decode operands")),
        Some(value) => aliases.get(&value).copied().map(Some).ok_or_else(|| {
            refusal(parameter, format!("MatMulNBits node #{} input {index}", node.id.0), format!(
                "quantization operand {:?} is not an immutable initializer/Identity view; preserve fixed scale, zero-point and group-index sources so the selected packed source denotes one coefficient matrix", graph.value(value).name))
        }),
    }
}

/// A single topological pass resolves every selected packed source, together
/// with aliases of all immutable decode operands. Cost does not scale as a full
/// graph replay for each adapter target.
pub(super) fn analyze(
    graph: &Graph,
    selected: &[(String, ValueId)],
) -> Result<HashMap<ValueId, PackedParameter>, ParameterOverlayError> {
    let names = selected
        .iter()
        .map(|(name, value)| (*value, name.as_str()))
        .collect::<HashMap<_, _>>();
    let packed = selected
        .iter()
        .filter_map(|(_, value)| {
            let dtype = graph.initializers()[value].dtype();
            matches!(dtype, DataType::Uint8 | DataType::Int32).then_some(*value)
        })
        .collect::<HashSet<_>>();
    let mut result: HashMap<ValueId, PackedParameter> = HashMap::new();
    if packed.is_empty() {
        return Ok(result);
    }
    let mut aliases = graph
        .initializers()
        .keys()
        .filter(|&&value| {
            graph.is_constant_initializer(value) && graph.value(value).producer.is_none()
        })
        .map(|&value| (value, value))
        .collect::<HashMap<_, _>>();
    for id in graph
        .topological_order()
        .map_err(|error| refusal("<graph>", "packed coefficient proof", error.to_string()))?
    {
        let node = graph.node(id);
        if node.is_default_domain()
            && node.op_type == "Identity"
            && let ([Some(input)], [Some(output)]) =
                (node.inputs.as_slice(), node.outputs.as_slice())
            && let Some(&source) = aliases.get(input)
        {
            aliases.insert(*output, source);
            continue;
        }
        if node.domain != "com.microsoft" || node.op_type != "MatMulNBits" {
            continue;
        }
        let Some(source) = node
            .inputs
            .get(1)
            .copied()
            .flatten()
            .and_then(|input| aliases.get(&input).copied())
        else {
            continue;
        };
        if !packed.contains(&source) {
            continue;
        }
        let parameter = names[&source];
        let site = format!("MatMulNBits node #{}", id.0);
        if graph.effective_opset(node) != Some(1) {
            return Err(refusal(
                parameter,
                &site,
                "the decoded coefficient proof requires com.microsoft opset 1; declare that revision or supply the newer operator's application contract",
            ));
        }
        if !(3..=6).contains(&node.inputs.len()) {
            return Err(refusal(
                parameter,
                &site,
                "v1 requires 3..6 positional inputs A/B/scales/[zero_points/g_idx/bias]; repair the projection arity",
            ));
        }
        let Some(activation) = node.inputs.first().copied().flatten() else {
            return Err(refusal(
                parameter,
                &site,
                "activation A is absent; supply the projection activation",
            ));
        };
        if aliases
            .get(&activation)
            .is_some_and(|source| names.contains_key(source))
        {
            return Err(refusal(
                parameter,
                &site,
                "both matrix operands depend on selected parameters, introducing crossed/bilinear delta terms; provide an explicit composite application contract",
            ));
        }
        let [Some(output)] = node.outputs.as_slice() else {
            return Err(refusal(
                parameter,
                &site,
                "the projection must have one tensor output; preserve its v1 positional output contract",
            ));
        };
        let output_dtype = graph.value(*output).dtype();
        if !output_dtype.is_float() || graph.value(activation).dtype() != output_dtype {
            return Err(refusal(
                parameter,
                &site,
                format!(
                    "activation/output computation types {:?}/{output_dtype:?} are not one resolved floating type; resolve the projection's computation type independently of its packed storage",
                    graph.value(activation).dtype()
                ),
            ));
        }
        let columns = positive_attribute(node, "K", parameter)?;
        let rows = positive_attribute(node, "N", parameter)?;
        let block = positive_attribute(node, "block_size", parameter)?;
        let bits = if node.attr("bits").is_none() {
            4
        } else {
            positive_attribute(node, "bits", parameter)?
        };
        if block < 16 || !block.is_power_of_two() || !(2..=8).contains(&bits) {
            return Err(refusal(
                parameter,
                &site,
                format!(
                    "block_size={block} and bits={bits} do not establish the v1 block encoding (power-of-two block >=16, bits 2..8); correct the declared encoding, then let the provider admit its concrete kernel"
                ),
            ));
        }
        let scales = immutable_input(graph, node, 2, true, &aliases, parameter)?
            .expect("required input validated");
        let zero_points = immutable_input(graph, node, 3, false, &aliases, parameter)?;
        let group_indices = immutable_input(graph, node, 4, false, &aliases, parameter)?;
        let mut attributes = vec![
            ("K".into(), columns as i64),
            ("N".into(), rows as i64),
            ("bits".into(), bits as i64),
            ("block_size".into(), block as i64),
        ];
        for (name, value) in &node.attributes {
            // Accuracy controls the original projection's activation arithmetic,
            // not which fixed coefficient matrix its B/scales operands encode.
            if matches!(
                name.as_str(),
                "accuracy_level" | "K" | "N" | "bits" | "block_size"
            ) {
                continue;
            }
            let Attribute::Int(value) = value else {
                return Err(refusal(
                    parameter,
                    &site,
                    format!(
                        "decode attribute {name:?} is not a resolved INT; preserve the explicit v1/encoding attributes before unifying packed parameter uses"
                    ),
                ));
            };
            attributes.push((name.clone(), *value));
        }
        attributes.sort_by(|a, b| a.0.cmp(&b.0));
        let contract = DecodeContract {
            scales,
            zero_points,
            group_indices,
            attributes,
        };
        let usage = LinearParameterUse {
            node: id,
            activation,
            output: *output,
            operand: MatrixOperand::Right,
            stored_transposed: true,
            gemm: None,
        };
        if let Some(previous) = result.get_mut(&source) {
            if (previous.rows, previous.columns, previous.output_dtype)
                != (rows, columns, output_dtype)
                || previous.contract != contract
            {
                return Err(refusal(
                    parameter,
                    &site,
                    "the same packed initializer has incompatible coefficient geometry/type or scale/zero-point/group-index/encoding contracts across uses; preserve one shared decoded source contract or export distinct source identities",
                ));
            }
            previous.uses.push(usage);
        } else {
            result.insert(
                source,
                PackedParameter {
                    rows,
                    columns,
                    output_dtype,
                    uses: vec![usage],
                    contract,
                },
            );
        }
    }
    Ok(result)
}
