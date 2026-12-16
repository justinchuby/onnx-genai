//! Resolved decode-step graph I/O port bindings.
//!
//! Pure code motion from `decode.rs`: I/O resolution for the decode step.

use super::*;
use onnx_genai_model_io::io_roles::{
    is_rank_one_or_two_sequence, is_rank_one_to_three_output, is_rank_three_sequence, resolve_port,
};

/// Resolved graph I/O port bindings for the decode step.
///
/// Built from explicit metadata and otherwise from unambiguous tensor shapes.
#[derive(Debug, Clone, Default)]
pub(crate) struct ResolvedIo {
    pub(crate) token_input: Option<String>,
    pub(crate) inputs_embeds_input: Option<String>,
    pub(crate) attention_mask_input: Option<String>,
    pub(crate) position_ids_input: Option<String>,
    pub(crate) logits_output: Option<String>,
    pub(crate) hidden_output: Option<String>,
    /// `(past_input, present_output)` pairs, positionally paired. Empty for a
    /// non-KV graph.
    pub(crate) kv_pairs: Vec<(String, String)>,
    /// Fixed loop-carried `(input, output)` pairs with replace semantics.
    pub(crate) state_pairs: Vec<(String, String)>,
}

fn resolve_state_pairs(
    session: &dyn GraphIo,
    declared: Option<&[LoopStatePair]>,
    kv_pairs: &[(String, String)],
) -> anyhow::Result<Vec<(String, String)>> {
    let Some(declared) = declared else {
        return Ok(Vec::new());
    };
    let kv_inputs = kv_pairs
        .iter()
        .map(|(input, _)| input.as_str())
        .collect::<HashSet<_>>();
    let kv_outputs = kv_pairs
        .iter()
        .map(|(_, output)| output.as_str())
        .collect::<HashSet<_>>();
    let mut inputs = HashSet::new();
    let mut outputs = HashSet::new();
    let mut resolved = Vec::with_capacity(declared.len());

    for pair in declared {
        if !inputs.insert(pair.input.as_str()) {
            anyhow::bail!("state_pairs declares input '{}' more than once", pair.input);
        }
        if !outputs.insert(pair.output.as_str()) {
            anyhow::bail!(
                "state_pairs declares output '{}' more than once",
                pair.output
            );
        }
        if kv_inputs.contains(pair.input.as_str())
            || kv_outputs.contains(pair.input.as_str())
            || kv_inputs.contains(pair.output.as_str())
            || kv_outputs.contains(pair.output.as_str())
        {
            anyhow::bail!(
                "state pair '{}'=>'{}' overlaps declared KV ports; fixed replace-state and KV cache ports must be separate",
                pair.input,
                pair.output
            );
        }
        let input = session
            .inputs()
            .iter()
            .find(|info| info.name == pair.input)
            .with_context(|| {
                format!(
                    "state_pairs declares input '{}' but the graph does not expose it; graph inputs: {:?}",
                    pair.input,
                    session.input_names()
                )
            })?;
        let output = session
            .outputs()
            .iter()
            .find(|info| info.name == pair.output)
            .with_context(|| {
                format!(
                    "state_pairs declares output '{}' but the graph does not expose it; graph outputs: {:?}",
                    pair.output,
                    session.output_names()
                )
            })?;
        if input.dtype != output.dtype {
            anyhow::bail!(
                "state pair '{}'=>'{}' has incompatible dtypes: input {:?}, output {:?}; replace-state ports must match",
                pair.input,
                pair.output,
                input.dtype,
                output.dtype
            );
        }
        if !shapes_compatible(&input.shape, &output.shape) {
            anyhow::bail!(
                "state pair '{}'=>'{}' has incompatible shapes: input {:?}, output {:?}; replace-state ports must match",
                pair.input,
                pair.output,
                input.shape,
                output.shape
            );
        }
        if input.shape.is_empty() {
            anyhow::bail!(
                "state input '{}' has scalar shape; loop-carried state requires at least a batch axis",
                pair.input,
            );
        }
        if input
            .shape
            .iter()
            .enumerate()
            .any(|(axis, dimension)| *dimension <= 0 && axis != 0)
        {
            anyhow::bail!(
                "state input '{}' has dynamic or invalid non-batch shape {:?}; zero initialization requires every non-batch fixed-state dimension to be concrete and positive (the leading batch axis may be symbolic and resolves to the decode batch)",
                pair.input,
                input.shape
            );
        }
        if !matches!(
            input.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Int64
        ) {
            anyhow::bail!(
                "state input '{}' has unsupported zero-initialization dtype {:?}; supported dtypes: Float32, Float16, BFloat16, Int64",
                pair.input,
                input.dtype
            );
        }
        resolved.push((pair.input.clone(), pair.output.clone()));
    }

    Ok(resolved)
}

/// Resolve encoder-decoder cross-attention KV bindings into
/// `(decoder_input, encoder_output)` pairs.
///
fn resolve_position_program(
    session: &dyn GraphIo,
    io: &onnx_genai_metadata::DecoderAbi,
    positions: Option<&PositionProgram>,
) -> anyhow::Result<Option<String>> {
    let Some(program) = positions else {
        return Ok(io.position_ids_input.clone());
    };
    if program.rank == 0 {
        anyhow::bail!("internal position program coordinate rank must be at least 1");
    }
    if let Some(io_input) = io.position_ids_input.as_deref()
        && io_input != program.input
    {
        anyhow::bail!(
            "internal position program input '{}' does not match decoder io.position_ids_input '{}'; bind the same actual graph port in the position program and decoder IO contract",
            program.input,
            io_input
        );
    }
    if let Some(axes) = &program.axes
        && axes.len() != program.rank
    {
        anyhow::bail!(
            "internal position program declares rank {} but {} axis labels {:?}; provide exactly one label per coordinate axis",
            program.rank,
            axes.len(),
            axes
        );
    }
    if program
        .sections
        .as_ref()
        .is_some_and(|sections| sections.contains(&0))
    {
        anyhow::bail!(
            "internal position program sections must contain only positive section sizes"
        );
    }
    let dtype = program.dtype.as_deref().unwrap_or("int64");
    if !matches!(dtype, "int64" | "int32") {
        anyhow::bail!(
            "internal position program declares dtype '{dtype}'; generated positions require int64 or int32 matching the actual graph input"
        );
    }
    let continuation = program
        .continuation
        .as_deref()
        .unwrap_or("linear_increment");
    if !matches!(continuation, "linear_increment" | "carry_max" | "from_grid") {
        anyhow::bail!(
            "internal position program declares unsupported continuation '{continuation}'; use linear_increment, carry_max or from_grid"
        );
    }
    let input = session
        .inputs()
        .iter()
        .find(|info| info.name == program.input)
        .with_context(|| {
            format!(
                "internal position program declares input '{}' but the decoder graph does not expose it; bind an actual graph input from {:?}",
                program.input,
                session.input_names()
            )
        })?;
    let declared_dtype = if dtype == "int32" {
        DataType::Int32
    } else {
        DataType::Int64
    };
    anyhow::ensure!(
        input.dtype == declared_dtype,
        "position input '{}' graph dtype {:?} disagrees with position program dtype '{}'; declare the actual graph dtype in the position program",
        input.name,
        input.dtype,
        dtype
    );
    validate_position_shape(input, program.rank)?;
    Ok(Some(program.input.clone()))
}

pub(super) fn shapes_compatible(left: &[i64], right: &[i64]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left <= &0 || right <= &0 || left == right)
}

pub(super) fn validate_position_shape(info: &TensorInfo, rank: usize) -> anyhow::Result<()> {
    let expected_tensor_rank = if rank == 1 { 2 } else { 3 };
    if info.shape.len() != expected_tensor_rank {
        anyhow::bail!(
            "position input '{}' has shape {:?}, but resolved coordinate rank {} requires tensor shape {}",
            info.name,
            info.shape,
            rank,
            if rank == 1 {
                "[batch, sequence]".to_string()
            } else {
                format!("[{rank}, batch, sequence]")
            }
        );
    }
    if rank > 1 && info.shape[0] > 0 && info.shape[0] != rank as i64 {
        anyhow::bail!(
            "position input '{}' has leading axis dimension {}, but internal position program coordinate rank is {}",
            info.name,
            info.shape[0],
            rank
        );
    }
    let batch_axis = usize::from(rank > 1);
    if info.shape[batch_axis] > 0 && info.shape[batch_axis] != 1 {
        anyhow::bail!(
            "position input '{}' has batch dimension {}, but the decode engine currently runs batch size 1",
            info.name,
            info.shape[batch_axis]
        );
    }
    Ok(())
}

impl ResolvedIo {
    /// Resolve port bindings from explicit metadata or unambiguous tensor shape.
    pub(crate) fn resolve_with_positions(
        session: &dyn GraphIo,
        io: Option<&onnx_genai_metadata::DecoderAbi>,
        positions: Option<&PositionProgram>,
    ) -> anyhow::Result<Self> {
        match io {
            Some(io) => Self::from_spec(session, io, positions),
            None => {
                if positions.is_some() {
                    anyhow::bail!(
                        "an internal position program requires an explicit decoder IO contract so its actual position input can be validated"
                    );
                }
                Self::from_structure(session)
            }
        }
    }

    fn from_structure(session: &dyn GraphIo) -> anyhow::Result<Self> {
        let input =
            |role: &str, structural: fn(&TensorInfo) -> bool| -> anyhow::Result<Option<String>> {
                resolve_port(session.inputs(), None, role, structural)
                    .map_err(anyhow::Error::msg)
                    .map(|resolved| resolved.map(|resolved| resolved.name))
            };
        let output =
            |role: &str, structural: fn(&TensorInfo) -> bool| -> anyhow::Result<Option<String>> {
                resolve_port(session.outputs(), None, role, structural)
                    .map_err(anyhow::Error::msg)
                    .map(|resolved| resolved.map(|resolved| resolved.name))
            };
        let token_input = input("token_input", is_rank_one_or_two_sequence)?;
        let inputs_embeds_input = input("inputs_embeds_input", is_rank_three_sequence)?;
        if token_input.is_none() && inputs_embeds_input.is_none() {
            anyhow::bail!(
                "cannot resolve token_input or inputs_embeds_input from tensor shape; declare the \
                 port's role in pipeline.workflow.components.<component>.ports.roles"
            );
        }
        let logits_output =
            output("logits_output", is_rank_one_to_three_output)?.with_context(|| {
                "cannot resolve logits_output from tensor shape; declare the port's role in pipeline.workflow.components.<component>.ports.roles"
            })?;
        if session.inputs().iter().any(|info| {
            matches!(
                info.dtype,
                DataType::Float16 | DataType::BFloat16 | DataType::Float32
            ) && info.shape.len() >= 3
                && Some(info.name.as_str()) != inputs_embeds_input.as_deref()
        }) {
            anyhow::bail!(
                "decoder exposes stateful floating-point inputs that cannot be paired unambiguously by shape; declare kv_inputs and kv_outputs (or state_pairs)"
            );
        }
        Ok(Self {
            token_input,
            inputs_embeds_input,
            attention_mask_input: None,
            position_ids_input: None,
            logits_output: Some(logits_output),
            hidden_output: None,
            kv_pairs: Vec::new(),
            state_pairs: Vec::new(),
        })
    }

    fn from_spec(
        session: &dyn GraphIo,
        io: &onnx_genai_metadata::DecoderAbi,
        positions: Option<&PositionProgram>,
    ) -> anyhow::Result<Self> {
        let has_input = |name: &str| session.inputs().iter().any(|info| info.name == name);
        let has_output = |name: &str| session.outputs().iter().any(|info| info.name == name);
        let occupied_inputs = [
            io.attention_mask_input.as_deref(),
            io.position_ids_input.as_deref(),
            io.encoder_hidden_states_input.as_deref(),
            io.audio_features_input.as_deref(),
        ]
        .into_iter()
        .flatten()
        .chain(io.kv_inputs.iter().flatten().map(String::as_str))
        .chain(io.cross_kv_inputs.iter().flatten().map(String::as_str))
        .chain(
            io.state_pairs
                .iter()
                .flatten()
                .map(|pair| pair.input.as_str()),
        )
        .chain(io.optional_inputs.keys().map(String::as_str))
        .collect::<HashSet<_>>();
        let resolve_input =
            |declared: Option<&str>, key: &str, structural: fn(&TensorInfo) -> bool| {
                resolve_port(session.inputs(), declared, key, |tensor| {
                    !occupied_inputs.contains(tensor.name.as_str()) && structural(tensor)
                })
                .map_err(anyhow::Error::msg)
                .map(|port| port.map(|port| port.name))
            };
        let sequence_source = io
            .sequence_source
            .unwrap_or(onnx_genai_metadata::SequenceInputKind::TokenIds);
        let (token_input, inputs_embeds_input) = match sequence_source {
            onnx_genai_metadata::SequenceInputKind::TokenIds => (
                Some(
                    resolve_input(
                        io.token_input.as_deref(),
                        "token_input",
                        is_rank_one_or_two_sequence,
                    )?
                    .context(
                        "cannot resolve decoder token input from tensor shape; declare token_input",
                    )?,
                ),
                io.inputs_embeds_input.clone(),
            ),
            onnx_genai_metadata::SequenceInputKind::InputsEmbeds => (
                io.token_input.clone(),
                Some(
                    resolve_input(
                        io.inputs_embeds_input.as_deref(),
                        "inputs_embeds_input",
                        is_rank_three_sequence,
                    )?
                    .context(
                        "cannot resolve decoder embedding input from tensor shape; declare inputs_embeds_input",
                    )?,
                ),
            ),
        };
        let occupied_outputs = io
            .hidden_output
            .iter()
            .map(String::as_str)
            .chain(io.kv_outputs.iter().flatten().map(String::as_str))
            .chain(
                io.state_pairs
                    .iter()
                    .flatten()
                    .map(|pair| pair.output.as_str()),
            )
            .collect::<HashSet<_>>();
        let logits_output = resolve_port(
            session.outputs(),
            io.logits_output.as_deref(),
            "logits_output",
            |tensor| {
                !occupied_outputs.contains(tensor.name.as_str())
                    && is_rank_one_to_three_output(tensor)
            },
        )
        .map_err(anyhow::Error::msg)?
        .map(|port| port.name)
        .context(
            "cannot resolve logits_output from tensor shape; declare the port's role in pipeline.workflow.components.<component>.ports.roles",
        )?;

        for (label, port) in [
            ("io.token_input", &io.token_input),
            ("io.inputs_embeds_input", &io.inputs_embeds_input),
            ("io.attention_mask_input", &io.attention_mask_input),
            ("io.position_ids_input", &io.position_ids_input),
            (
                "io.encoder_hidden_states_input",
                &io.encoder_hidden_states_input,
            ),
        ] {
            if let Some(name) = port.as_deref().filter(|name| !has_input(name)) {
                anyhow::bail!(
                    "{label} declares input '{name}' but the graph does not expose it; graph inputs: {:?}",
                    session.input_names()
                );
            }
        }
        for (label, port) in [
            ("io.logits_output", &io.logits_output),
            ("io.hidden_output", &io.hidden_output),
        ] {
            if let Some(name) = port.as_deref().filter(|name| !has_output(name)) {
                anyhow::bail!(
                    "{label} declares output '{name}' but the graph does not expose it; graph outputs: {:?}",
                    session.output_names()
                );
            }
        }
        let kv_pairs = match (&io.kv_inputs, &io.kv_outputs) {
            (Some(inputs), Some(outputs)) => {
                if inputs.len() != outputs.len() {
                    anyhow::bail!(
                        "io.kv_inputs ({}) and io.kv_outputs ({}) must have equal length for positional pairing",
                        inputs.len(),
                        outputs.len()
                    );
                }
                for name in inputs {
                    if !has_input(name) {
                        anyhow::bail!(
                            "io.kv_inputs declares input '{name}' but the graph does not expose it; graph inputs: {:?}",
                            session.input_names()
                        );
                    }
                }
                for name in outputs {
                    if !has_output(name) {
                        anyhow::bail!(
                            "io.kv_outputs declares output '{name}' but the graph does not expose it; graph outputs: {:?}",
                            session.output_names()
                        );
                    }
                }
                inputs
                    .iter()
                    .cloned()
                    .zip(outputs.iter().cloned())
                    .collect()
            }
            (None, None) => Vec::new(),
            _ => anyhow::bail!(
                "io.kv_inputs and io.kv_outputs must be declared together (positional KV pairing)"
            ),
        };
        let state_pairs = resolve_state_pairs(session, io.state_pairs.as_deref(), &kv_pairs)?;
        validate_reference_state_initializers(session, io, &state_pairs)?;
        let position_ids_input = resolve_position_program(session, io, positions)?;

        Ok(Self {
            token_input,
            inputs_embeds_input,
            attention_mask_input: io.attention_mask_input.clone(),
            position_ids_input,
            logits_output: Some(logits_output),
            hidden_output: io.hidden_output.clone(),
            kv_pairs,
            state_pairs,
        })
    }

    /// Whether `name` is the token-id input for this graph.
    pub(super) fn is_token_input(&self, name: &str) -> bool {
        self.token_input.as_deref() == Some(name)
    }

    /// Whether `name` is the attention-mask input for this graph.
    pub(super) fn is_attention_mask_input(&self, name: &str) -> bool {
        self.attention_mask_input.as_deref() == Some(name)
    }

    /// Whether `name` is the position-ids input for this graph.
    pub(super) fn is_position_ids_input(&self, name: &str) -> bool {
        self.position_ids_input.as_deref() == Some(name)
    }
}

// The reference fixed-state executor currently allocates a zero tensor on its
// first step. Admit only declarations that allocation actually implements;
// append KV bindings are handled separately and never pass through this check.
fn validate_reference_state_initializers(
    session: &dyn GraphIo,
    io: &onnx_genai_metadata::DecoderAbi,
    pairs: &[(String, String)],
) -> anyhow::Result<()> {
    use onnx_genai_metadata::{LiteralValue, ShapeRecurrence, StateUpdate, TensorDimension};
    for (input, output) in pairs {
        let mut declared = io.state_groups.iter().flat_map(|group| {
            group
                .ports
                .iter()
                .filter(move |port| port.input == *input)
                .map(move |port| (group, port))
        });
        let Some((group, port)) = declared.next() else {
            continue;
        };
        let unsupported = || {
            format!(
                "reference decoder fixed state '{input}' only supports invariant whole replacement with a matching all-zero literal initializer; use the Native backend for nonzero, bounded or other typed state semantics"
            )
        };
        anyhow::ensure!(
            declared.next().is_none(),
            "state '{input}' belongs to multiple canonical state groups"
        );
        anyhow::ensure!(
            port.output == *output,
            "state '{input}' output conflicts with its canonical group"
        );
        anyhow::ensure!(
            group
                .update
                .as_ref()
                .is_none_or(|update| matches!(update, StateUpdate::Replace))
                && group.sequence_axis.is_none()
                && matches!(port.recurrence, ShapeRecurrence::Invariant),
            "{}",
            unsupported()
        );
        let initial = port.initializer.as_ref().with_context(unsupported)?;
        let info = session
            .inputs()
            .iter()
            .find(|info| info.name == *input)
            .with_context(|| format!("fixed state '{input}' has no actual graph input"))?;
        anyhow::ensure!(
            matches!(
                info.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Int64
            ),
            "{}",
            unsupported()
        );
        let shape = super::values::concrete_fixed_state_shape(info)?;
        for contract in [&port.contract, &initial.contract] {
            anyhow::ensure!(
                crate::pipeline::workflow_value_dtype(input, &contract.dtype)? == info.dtype
                    && contract.shape.len() == shape.len(),
                "{}",
                unsupported()
            );
            for (axis, (dimension, expected)) in contract.shape.iter().zip(&shape).enumerate() {
                anyhow::ensure!(
                    match dimension {
                        TensorDimension::Fixed(actual) => actual == expected,
                        _ => axis == 0 && info.shape[axis] <= 0,
                    },
                    "{}",
                    unsupported()
                );
            }
        }
        let count = shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(usize::try_from(dim).ok()?))
            .context("fixed state initializer element count overflow")?;
        let zero = |value| -> anyhow::Result<()> {
            let (bytes, dtype) =
                crate::pipeline::literal_element_bytes(value, &initial.contract.dtype)?;
            anyhow::ensure!(
                dtype == info.dtype && bytes.iter().all(|&byte| byte == 0),
                "{}",
                unsupported()
            );
            Ok(())
        };
        match &initial.value {
            LiteralValue::Scalar(value) => zero(value)?,
            LiteralValue::Elements(values) => {
                anyhow::ensure!(
                    values.len() == count,
                    "fixed state '{input}' initializer does not fill its actual initial shape"
                );
                for value in values {
                    zero(value)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod reference_typed_state_admission_tests {
    use super::*;
    use onnx_genai_metadata::{
        DecoderAbi, DecoderStateGroup, DecoderStateInitializer, DecoderStatePort, LiteralValue,
        ScalarValue, ShapeRecurrence, StateAliasing, StateKind, StateUpdate, TensorContract,
        TensorDimension,
    };
    fn fixture() -> (onnx_genai_model_io::GraphIoMetadata, DecoderAbi) {
        let tensor = |name: &str, dtype, shape| TensorInfo {
            name: name.into(),
            dtype,
            shape,
        };
        let graph = onnx_genai_model_io::GraphIoMetadata::new(
            vec![
                tensor("ids", DataType::Int64, vec![1, -1]),
                tensor("state", DataType::Int64, vec![1, 2]),
            ],
            vec![
                tensor("logits", DataType::Float32, vec![1, -1, 7]),
                tensor("next", DataType::Int64, vec![1, 2]),
            ],
        );
        let contract = TensorContract {
            dtype: "int64".into(),
            shape: vec![TensorDimension::Fixed(1), TensorDimension::Fixed(2)],
            ..Default::default()
        };
        let io = DecoderAbi {
            token_input: Some("ids".into()),
            logits_output: Some("logits".into()),
            state_pairs: Some(vec![LoopStatePair {
                input: "state".into(),
                output: "next".into(),
            }]),
            state_groups: vec![DecoderStateGroup {
                name: "history".into(),
                kind: StateKind::Recurrent,
                properties: None,
                sequence_axis: None,
                layout: "explicit".into(),
                aliasing: StateAliasing::Forbidden,
                update: Some(StateUpdate::Replace),
                reuse: Default::default(),
                capabilities: Default::default(),
                quantization: None,
                ports: vec![DecoderStatePort {
                    contract: contract.clone(),
                    recurrence: ShapeRecurrence::Invariant,
                    maximum_extent: None,
                    initializer: Some(DecoderStateInitializer {
                        origin: onnx_genai_metadata::DecoderStateInitializerOrigin::Literal,
                        contract,
                        value: LiteralValue::Scalar(ScalarValue::Integer(0)),
                    }),
                    role: None,
                    layer: None,
                    batch_axis: Some(0),
                    input: "state".into(),
                    output: "next".into(),
                }],
            }],
            ..Default::default()
        };
        (graph, io)
    }
    fn admit(graph: &dyn GraphIo, io: &DecoderAbi) -> anyhow::Result<ResolvedIo> {
        ResolvedIo::from_spec(graph, io, None)
    }
    #[test]
    fn reference_typed_nonzero_seed_refuses_before_execution_then_zero_retry_succeeds() {
        let (graph, mut io) = fixture();
        admit(&graph, &io).unwrap();
        io.state_groups[0].ports[0]
            .initializer
            .as_mut()
            .unwrap()
            .value = LiteralValue::Scalar(ScalarValue::Integer(2));
        let error = admit(&graph, &io).unwrap_err();
        assert!(error.to_string().contains("Native backend"), "{error:#}");
        io.state_groups[0].ports[0]
            .initializer
            .as_mut()
            .unwrap()
            .value = LiteralValue::Elements(vec![ScalarValue::Integer(0); 2]);
        assert_eq!(
            admit(&graph, &io).unwrap().state_pairs,
            vec![("state".into(), "next".into())]
        );
    }
    #[test]
    fn reference_typed_bounded_shape_dtype_and_missing_seed_refuse_then_healthy_retry() {
        let (graph, io) = fixture();
        let mut invalid = io.clone();
        invalid.state_groups[0].ports[0].recurrence = ShapeRecurrence::Bounded {
            axis: 1,
            max: "limit".into(),
        };
        assert!(admit(&graph, &invalid).is_err());
        let mut invalid = io.clone();
        invalid.state_groups[0].ports[0].initializer = None;
        assert!(admit(&graph, &invalid).is_err());
        let mut invalid = io.clone();
        invalid.state_groups[0].ports[0]
            .initializer
            .as_mut()
            .unwrap()
            .contract
            .dtype = "float32".into();
        assert!(admit(&graph, &invalid).is_err());
        let mut invalid = io.clone();
        invalid.state_groups[0].ports[0]
            .initializer
            .as_mut()
            .unwrap()
            .contract
            .shape[1] = TensorDimension::Fixed(3);
        assert!(admit(&graph, &invalid).is_err());
        assert!(admit(&graph, &io).is_ok());
    }
    #[test]
    fn reference_legacy_zero_and_unrelated_append_kv_groups_remain_admitted() {
        let (graph, mut io) = fixture();
        let mut append = io.state_groups[0].clone();
        append.name = "kv".into();
        append.update = Some(StateUpdate::Append);
        append.sequence_axis = Some(2);
        append.ports[0].input = "past".into();
        append.ports[0].output = "present".into();
        append.ports[0].initializer = None;
        io.state_groups.push(append);
        io.kv_inputs = Some(vec!["past".into()]);
        io.kv_outputs = Some(vec!["present".into()]);
        let mut inputs = graph.inputs().to_vec();
        let mut outputs = graph.outputs().to_vec();
        inputs.push(TensorInfo {
            name: "past".into(),
            dtype: DataType::Float32,
            shape: vec![1, 1, -1, 2],
        });
        outputs.push(TensorInfo {
            name: "present".into(),
            dtype: DataType::Float32,
            shape: vec![1, 1, -1, 2],
        });
        let graph = onnx_genai_model_io::GraphIoMetadata::new(inputs, outputs);
        assert_eq!(
            admit(&graph, &io).unwrap().kv_pairs,
            vec![("past".into(), "present".into())],
            "append KV must not be treated as fixed replacement"
        );
        io.state_groups.clear();
        assert!(
            admit(&graph, &io).is_ok(),
            "legacy directly-declared fixed pairs retain their zero default"
        );
    }
}

#[cfg(test)]
mod position_dtype_tests {
    use super::*;
    #[test]
    fn position_program_dtype_must_agree_with_graph_port() {
        let graph = onnx_genai_model_io::GraphIoMetadata::new(
            vec![TensorInfo {
                name: "coordinates".into(),
                dtype: DataType::Int32,
                shape: vec![1, -1],
            }],
            vec![],
        );
        let io = onnx_genai_metadata::DecoderAbi {
            position_ids_input: Some("coordinates".into()),
            ..Default::default()
        };
        let mut program = PositionProgram {
            input: "coordinates".into(),
            rank: 1,
            tensor_rank: None,
            generation: None,
            axes: None,
            sections: None,
            dtype: Some("int32".into()),
            continuation: None,
            processor_summaries: None,
        };
        assert_eq!(
            resolve_position_program(&graph, &io, Some(&program))
                .unwrap()
                .as_deref(),
            Some("coordinates")
        );
        program.dtype = Some("int64".into());
        let error = resolve_position_program(&graph, &io, Some(&program))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("coordinates") && error.contains("Int32") && error.contains("int64"),
            "{error}"
        );
        program.dtype = Some("float32".into());
        assert!(resolve_position_program(&graph, &io, Some(&program)).is_err());
    }
}
