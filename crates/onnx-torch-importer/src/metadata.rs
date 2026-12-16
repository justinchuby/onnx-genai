//! Stage 6: Synthesize canonical `onnx-genai-metadata` (`InferenceMetadata`) for imported models,
//! especially stateful models with mutated buffers, parameters, or user inputs.

use std::collections::BTreeMap;

use half::{bf16, f16};
use onnx_genai_metadata::{
    BatchLayout, ComponentImplementation, ComponentPorts, InferenceMetadata, LiteralValue,
    OutputStage, ScalarValue, SemanticInputRole, SessionLeaseContract, SessionMutationPolicy,
    ShapeRecurrence, StateAliasing, StateKind, StateManagement, StatePortAccess, StatePortAlias,
    StatePortRole, StateReleaseBoundary, StateUpdate, TensorContract, TensorDimension,
    WorkflowComponent, WorkflowEmitMode, WorkflowInput, WorkflowInputSource, WorkflowManifest,
    WorkflowOutput, WorkflowOutputFamily, WorkflowOutputRole, WorkflowSpec, WorkflowStateCell,
    WorkflowStateClass, WorkflowStateScope, WorkflowStep, parse_metadata_json,
};
use onnx_runtime_ir::{DataType, Dim, Graph, TensorData, WeightRef};
use serde_json::{Value, json};

/// Maximum element count for embedding a nonuniform state initializer inline as
/// `LiteralValue::Elements` inside `InferenceMetadata`. Uniform tensors of any size
/// serialize compactly as a single `LiteralValue::Scalar`.
const MAX_INLINE_NONUNIFORM_STATE_ELEMENTS: usize = 65_536;

use crate::error::{ImportError, Result};
use crate::signature::{PortDescriptor, ProgramSignature, StatePortPair, sanitize_ident};

/// Explicit per-state metadata overrides supplied via [`crate::ImportOptions::state_hints`].
#[derive(Debug, Clone, Default)]
pub struct StateHint {
    /// State service group name (defaults to `"model_state"`).
    pub group: Option<String>,
    /// Semantic kind (defaults to [`StateKind::Recurrent`]).
    pub kind: Option<StateKind>,
    /// Aliasing contract (defaults to [`StateAliasing::Forbidden`]).
    pub aliasing: Option<StateAliasing>,
    /// Layout label (defaults to `"contiguous"`).
    pub layout: Option<String>,
    /// Sequence axis when the state varies along a sequence dimension.
    pub sequence_axis: Option<usize>,
    /// Shape recurrence across steps (defaults to [`ShapeRecurrence::Invariant`]).
    pub recurrence: Option<ShapeRecurrence>,
    /// State update discipline (defaults to [`StateUpdate::Replace`]).
    pub update: Option<StateUpdate>,
    /// Optional split-attention role (`Key` / `Value` / `Combined` / ...).
    pub role: Option<StatePortRole>,
    /// Optional zero-based layer index for multi-layer state groups.
    pub layer: Option<usize>,
    /// Optional explicit batch layout (defaults to `RequestAligned { axis: 0 }` for rank >= 1).
    pub batch_layout: Option<BatchLayout>,
}

/// Synthesize canonical `InferenceMetadata` and its validated JSON string for an imported graph.
pub(crate) fn synthesize_inference_metadata(
    model_name: &str,
    artifact_name: &str,
    graph: &Graph,
    signature: &ProgramSignature,
    state_hints: &BTreeMap<String, StateHint>,
) -> Result<(InferenceMetadata, String)> {
    let component_name = sanitize_ident(model_name);
    let mut ports_in: BTreeMap<String, TensorContract> = BTreeMap::new();
    let mut ports_out: BTreeMap<String, TensorContract> = BTreeMap::new();
    let mut wf_inputs: BTreeMap<String, WorkflowInput> = BTreeMap::new();
    let mut wf_outputs: BTreeMap<String, WorkflowOutput> = BTreeMap::new();
    let mut wf_state: BTreeMap<String, WorkflowStateCell> = BTreeMap::new();
    let mut invoke_inputs: BTreeMap<String, String> = BTreeMap::new();
    let mut invoke_outputs: BTreeMap<String, String> = BTreeMap::new();
    let mut emit_steps: Vec<WorkflowStep> = Vec::new();

    // Register caller-facing user inputs.
    for inp in &signature.user_inputs {
        let contract = port_to_contract(graph, inp, BatchLayout::Shared)?;
        ports_in.insert(inp.name.clone(), contract.clone());
        let ssa_name = format!("in_{}", sanitize_ident(&inp.name));
        wf_inputs.insert(
            ssa_name.clone(),
            WorkflowInput {
                contract,
                role: SemanticInputRole::Opaque,
                source: WorkflowInputSource::Application {
                    name: inp.name.clone(),
                },
                required: true,
                default: None,
                present_as: None,
                externally_suppliable: false,
            },
        );
        invoke_inputs.insert(inp.name.clone(), ssa_name);
    }

    let needs_bounded_replace_v1_26 = signature.state_pairs.iter().any(|pair| {
        let hint = state_hints
            .get(&pair.fqn)
            .or_else(|| state_hints.get(&pair.input_name));
        let rec = hint
            .and_then(|h| h.recurrence.as_ref())
            .unwrap_or(&ShapeRecurrence::Invariant);
        let upd = hint.and_then(|h| h.update.as_ref());
        matches!(rec, ShapeRecurrence::Bounded { .. })
            && matches!(upd, None | Some(StateUpdate::Replace))
    });

    // Register caller-facing user outputs.
    for out in &signature.user_outputs {
        let contract = port_to_contract(graph, out, BatchLayout::Shared)?;
        ports_out.insert(out.name.clone(), contract.clone());
        let ssa_name = format!("out_{}", sanitize_ident(&out.name));
        invoke_outputs.insert(out.name.clone(), ssa_name.clone());
        wf_outputs.insert(
            out.name.clone(),
            WorkflowOutput {
                contract,
                role: WorkflowOutputRole::Tensor,
                family: WorkflowOutputFamily::Materialized,
                family_authored: needs_bounded_replace_v1_26,
                value_range: None,
                stage: OutputStage::PreAdapter,
                media: None,
            },
        );
        emit_steps.push(WorkflowStep::Emit {
            value: ssa_name,
            when: None,
            valid_length: None,
            output: out.name.clone(),
            stream: None,
            mode: WorkflowEmitMode::Replace,
            axis: None,
        });
    }

    // Group stateful I/O pairs into state cells and serving.state_service.groups.
    struct GroupAccum {
        kind: StateKind,
        aliasing: StateAliasing,
        layout: String,
        sequence_axis: Option<usize>,
        update: Option<StateUpdate>,
        ports: BTreeMap<String, StatePortAlias>,
    }

    let mut groups: BTreeMap<String, GroupAccum> = BTreeMap::new();

    for pair in &signature.state_pairs {
        let hint = state_hints
            .get(&pair.fqn)
            .or_else(|| state_hints.get(&pair.input_name));

        let cell_name = format!("state_{}", sanitize_ident(&pair.fqn));
        let init_name = format!("init_{}", sanitize_ident(&pair.fqn));
        let next_name = format!("next_{}", sanitize_ident(&pair.fqn));

        let rank = pair.shape.len();
        let can_bind_service_group = rank >= 1;

        let batch_layout =
            hint.and_then(|h| h.batch_layout.clone())
                .unwrap_or(if can_bind_service_group {
                    BatchLayout::RequestAligned { axis: 0 }
                } else {
                    BatchLayout::Shared
                });

        let contract = shape_dtype_to_contract(graph, pair.dtype, &pair.shape, batch_layout)?;

        let recurrence = hint
            .and_then(|h| h.recurrence.clone())
            .unwrap_or(ShapeRecurrence::Invariant);
        let update = hint.and_then(|h| h.update.clone()).or(match &recurrence {
            ShapeRecurrence::Growing { .. } => Some(StateUpdate::Append),
            _ => Some(StateUpdate::Replace),
        });

        // User-input mutations share the user input port; buffer/parameter mutations have dedicated ports.
        ports_in
            .entry(pair.input_name.clone())
            .or_insert_with(|| contract.clone());
        if let Some(existing) = ports_in.get_mut(&pair.input_name) {
            *existing = contract.clone();
        }
        ports_out.insert(pair.output_name.clone(), contract.clone());

        // Ensure workflow input SSA value exists as the state cell initializer.
        let init_ssa = if !pair.has_initial_tensor {
            // Mutated user input: reuse its application workflow input with aligned batch layout.
            let app_ssa = format!("in_{}", sanitize_ident(&pair.input_name));
            if let Some(wf_in) = wf_inputs.get_mut(&app_ssa) {
                wf_in.contract = contract.clone();
            }
            app_ssa
        } else {
            let init_lit = match graph.initializer(pair.input_value) {
                Some(WeightRef::Inline(td)) => decode_initializer_literal(&pair.fqn, td)?,
                _ => {
                    return Err(ImportError::MetadataSynthesis(format!(
                        "stateful input '{}' (fqn '{}') is missing its inline overridable initializer; \
                         cannot synthesize a lossless workflow state default",
                        pair.input_name, pair.fqn
                    )));
                }
            };
            wf_inputs.insert(
                init_name.clone(),
                WorkflowInput {
                    contract: contract.clone(),
                    role: SemanticInputRole::Opaque,
                    source: WorkflowInputSource::Literal,
                    required: false,
                    default: Some(init_lit),
                    present_as: None,
                    externally_suppliable: false,
                },
            );
            invoke_inputs.insert(pair.input_name.clone(), init_name.clone());
            init_name.clone()
        };
        invoke_outputs.insert(pair.output_name.clone(), next_name);

        let service_group = if can_bind_service_group {
            let group_name = hint
                .and_then(|h| h.group.clone())
                .unwrap_or_else(|| "model_state".to_string());
            let entry = groups
                .entry(group_name.clone())
                .or_insert_with(|| GroupAccum {
                    kind: hint.and_then(|h| h.kind).unwrap_or(StateKind::Recurrent),
                    aliasing: hint
                        .and_then(|h| h.aliasing)
                        .unwrap_or(StateAliasing::Forbidden),
                    layout: hint
                        .and_then(|h| h.layout.clone())
                        .unwrap_or_else(|| "contiguous".to_string()),
                    sequence_axis: hint.and_then(|h| h.sequence_axis),
                    update: update.clone(),
                    ports: BTreeMap::new(),
                });
            entry.ports.insert(
                cell_name.clone(),
                StatePortAlias {
                    input: pair.input_name.clone(),
                    output: Some(pair.output_name.clone()),
                    access: StatePortAccess::ReadWrite,
                    role: hint.and_then(|h| h.role),
                    layer: hint.and_then(|h| h.layer),
                },
            );
            Some(group_name)
        } else {
            None
        };

        // Declare any scalar bounds referenced by Growing / Bounded recurrences.
        if let ShapeRecurrence::Growing { increment, max, .. } = &recurrence {
            ensure_scalar_i64_literal(&mut wf_inputs, increment, 1);
            ensure_scalar_i64_literal(&mut wf_inputs, max, 0);
        } else if let ShapeRecurrence::Bounded { max, .. } = &recurrence {
            ensure_scalar_i64_literal(&mut wf_inputs, max, 0);
        }

        wf_state.insert(
            cell_name,
            WorkflowStateCell {
                contract,
                class: WorkflowStateClass::Semantic,
                scope: WorkflowStateScope::Session,
                initializer: init_ssa,
                recurrence,
                management: StateManagement::Runtime,
                release_boundary: Some(StateReleaseBoundary::Session),
                service_group,
                session: Some(SessionLeaseContract {
                    policy: SessionMutationPolicy::Exclusive,
                    ttl_seconds: None,
                    optimistic_metadata_version: false,
                    continuation: None,
                }),
            },
        );
    }

    // Build serving contract when at least one state_service group exists.
    let serving = if !groups.is_empty() {
        let active_name = "serving_active".to_string();
        let done_name = "serving_done".to_string();
        let accepted_len_name = "serving_accepted_len".to_string();
        ensure_scalar_bool_literal(&mut wf_inputs, &active_name, true);
        ensure_scalar_bool_literal(&mut wf_inputs, &done_name, false);
        ensure_scalar_i64_literal(&mut wf_inputs, &accepted_len_name, 1);

        let mut groups_json = serde_json::Map::new();
        for (gname, g) in groups {
            let mut comp_ports = BTreeMap::new();
            comp_ports.insert(component_name.clone(), g.ports);
            let mut g_obj = serde_json::Map::new();
            g_obj.insert(
                "kind".to_string(),
                serde_json::to_value(g.kind).map_err(ser_err)?,
            );
            if let Some(seq_ax) = g.sequence_axis {
                g_obj.insert("sequence_axis".to_string(), json!(seq_ax));
            }
            g_obj.insert("layout".to_string(), json!(g.layout));
            g_obj.insert(
                "aliasing".to_string(),
                serde_json::to_value(g.aliasing).map_err(ser_err)?,
            );
            if let Some(upd) = g.update {
                g_obj.insert(
                    "update".to_string(),
                    serde_json::to_value(upd).map_err(ser_err)?,
                );
            }
            g_obj.insert(
                "ports".to_string(),
                serde_json::to_value(comp_ports).map_err(ser_err)?,
            );
            groups_json.insert(gname, Value::Object(g_obj));
        }

        Some(json!({
            "active": active_name,
            "done": done_name,
            "accepted_len": accepted_len_name,
            "state_service": {
                "groups": groups_json,
            }
        }))
    } else {
        None
    };

    let mut steps = vec![WorkflowStep::Invoke {
        component: component_name.clone(),
        inputs: invoke_inputs,
        outputs: invoke_outputs,
    }];
    steps.extend(emit_steps);

    let mut components = BTreeMap::new();
    components.insert(
        component_name,
        WorkflowComponent {
            implementation: ComponentImplementation::Onnx {
                artifact: artifact_name.to_string(),
            },
            ports: ComponentPorts {
                inputs: ports_in,
                outputs: ports_out,
                roles: BTreeMap::new(),
            },
            contract: None,
            application_overridable: false,
            effects: Vec::new(),
            row_scope: None,
            cache_affects_state: Default::default(),
            batch_capacity: None,
        },
    );

    let workflow = WorkflowSpec {
        storage_policy: Default::default(),
        manifest: WorkflowManifest {
            adapter_abis: BTreeMap::new(),
        },
        inputs: wf_inputs,
        outputs: wf_outputs,
        publication_mode: Default::default(),
        publication_mode_authored: needs_bounded_replace_v1_26,
        components: components.into(),
        state: wf_state,
        effects: BTreeMap::new(),
        serving: None,
        steps,
    };

    let mut workflow_val = serde_json::to_value(&workflow).map_err(ser_err)?;
    if let Some(serving_val) = serving
        && let Some(obj) = workflow_val.as_object_mut()
    {
        obj.insert("serving".to_string(), serving_val);
    }

    let schema_version = if needs_bounded_replace_v1_26 {
        "v1.26"
    } else {
        onnx_genai_metadata::SCHEMA_VERSION
    };

    let doc = json!({
        "schema_version": schema_version,
        "pipeline": {
            "workflow": workflow_val,
        }
    });

    let metadata_json = serde_json::to_string_pretty(&doc).map_err(ser_err)?;
    let parsed = parse_metadata_json(&doc).map_err(|err| {
        ImportError::MetadataSynthesis(format!(
            "synthesized InferenceMetadata failed onnx-genai-metadata validation: {err}"
        ))
    })?;
    Ok((parsed, metadata_json))
}

fn port_to_contract(
    graph: &Graph,
    port: &PortDescriptor,
    batch_layout: BatchLayout,
) -> Result<TensorContract> {
    shape_dtype_to_contract(graph, port.dtype, &port.shape, batch_layout)
}

fn shape_dtype_to_contract(
    graph: &Graph,
    dtype: DataType,
    shape: &[Dim],
    batch_layout: BatchLayout,
) -> Result<TensorContract> {
    let dtype_str = onnx_dtype_to_metadata_str(dtype)?;
    let dims: Vec<TensorDimension> = shape
        .iter()
        .map(|d| match d {
            Dim::Static(n) => TensorDimension::Fixed(*n as i64),
            Dim::Symbolic(sym_id) => {
                let name = graph
                    .symbol_constraints
                    .get(sym_id)
                    .and_then(|c| c.name.clone())
                    .unwrap_or_else(|| format!("sym_{}", sym_id.0));
                TensorDimension::Symbol(name)
            }
        })
        .collect();
    Ok(TensorContract {
        dtype: dtype_str.to_string(),
        shape: dims,
        optional: false,
        batch_layout,
        padding: Vec::new(),
    })
}

fn onnx_dtype_to_metadata_str(dtype: DataType) -> Result<&'static str> {
    Ok(match dtype {
        DataType::Float32 => "float32",
        DataType::Float16 => "float16",
        DataType::BFloat16 => "bfloat16",
        DataType::Float8E4M3FN => "float8_e4m3fn",
        DataType::Float8E5M2 => "float8_e5m2",
        DataType::Int64 => "int64",
        DataType::Int32 => "int32",
        DataType::Int16 => "int16",
        DataType::Int8 => "int8",
        DataType::Uint64 => "uint64",
        DataType::Uint32 => "uint32",
        DataType::Uint16 => "uint16",
        DataType::Uint8 => "uint8",
        DataType::Bool => "bool",
        // Float64 is widened to float32 in metadata vocabulary if needed? No — fail explicitly
        // only when unsupported, per Rule 4.
        other => {
            return Err(ImportError::MetadataSynthesis(format!(
                "dtype {other:?} is not supported in onnx-genai-metadata TensorContract vocabulary; \
                 cast state/boundary tensors to float32/float16/bfloat16/int*/uint*/bool before exporting"
            )));
        }
    })
}

/// Decode an overridable state initializer [`TensorData`] into a lossless `LiteralValue`.
///
/// Uniform tensors of any size collapse to `LiteralValue::Scalar`. Nonuniform tensors emit
/// `LiteralValue::Elements` up to [`MAX_INLINE_NONUNIFORM_STATE_ELEMENTS`], and fail explicitly
/// when any element cannot be represented losslessly in JSON (`NaN`, `±Inf`, `u64 > i64::MAX`,
/// FP8, or oversized nonuniform buffers).
fn decode_initializer_literal(fqn: &str, td: &TensorData) -> Result<LiteralValue> {
    let numel = td.checked_numel().ok_or_else(|| {
        ImportError::MetadataSynthesis(format!(
            "state initializer '{fqn}' shape {:?} overflows element count",
            td.dims
        ))
    })?;
    if numel == 0 {
        return Ok(LiteralValue::Elements(Vec::new()));
    }
    let bytes = td.data.as_slice();
    let elem_size = td.dtype.byte_size();
    if elem_size == 0 || bytes.len() != numel * elem_size {
        return Err(ImportError::MetadataSynthesis(format!(
            "state initializer '{fqn}' ({:?}, shape {:?}) has byte length {}, expected {}",
            td.dtype,
            td.dims,
            bytes.len(),
            numel.saturating_mul(elem_size)
        )));
    }

    // Check uniformity on raw bytes first so large uniform nonzero buffers (e.g. ones/constant fill)
    // collapse directly to a single ScalarValue without allocating an elements vector.
    let first_chunk = &bytes[..elem_size];
    let is_uniform = bytes.chunks_exact(elem_size).all(|c| c == first_chunk);
    if is_uniform {
        let scalar = decode_single_scalar(fqn, td.dtype, first_chunk)?;
        return Ok(LiteralValue::Scalar(scalar));
    }

    if numel > MAX_INLINE_NONUNIFORM_STATE_ELEMENTS {
        return Err(ImportError::MetadataSynthesis(format!(
            "nonuniform state initializer '{fqn}' has {numel} elements (limit {MAX_INLINE_NONUNIFORM_STATE_ELEMENTS}), \
             which cannot be embedded losslessly as an inline workflow literal; initialize the buffer uniformly \
             or import with `MetadataPolicy::Never`"
        )));
    }

    let mut elements = Vec::with_capacity(numel);
    for chunk in bytes.chunks_exact(elem_size) {
        elements.push(decode_single_scalar(fqn, td.dtype, chunk)?);
    }
    Ok(LiteralValue::Elements(elements))
}

fn decode_single_scalar(fqn: &str, dtype: DataType, bytes: &[u8]) -> Result<ScalarValue> {
    let finite_float = |v: f64| -> Result<ScalarValue> {
        if !v.is_finite() {
            return Err(ImportError::MetadataSynthesis(format!(
                "state initializer '{fqn}' contains non-finite value {v} which JSON InferenceMetadata literals cannot represent; \
                 use finite initial state values or `MetadataPolicy::Never`"
            )));
        }
        Ok(ScalarValue::Float(v))
    };

    match dtype {
        DataType::Float32 => {
            let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            finite_float(f64::from(v))
        }
        DataType::Float16 => {
            let v = f16::from_le_bytes([bytes[0], bytes[1]]).to_f64();
            finite_float(v)
        }
        DataType::BFloat16 => {
            let v = bf16::from_le_bytes([bytes[0], bytes[1]]).to_f64();
            finite_float(v)
        }
        DataType::Int64 => Ok(ScalarValue::Integer(i64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))),
        DataType::Int32 => Ok(ScalarValue::Integer(i64::from(i32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])))),
        DataType::Int16 => Ok(ScalarValue::Integer(i64::from(i16::from_le_bytes([
            bytes[0], bytes[1],
        ])))),
        DataType::Int8 => Ok(ScalarValue::Integer(i64::from(bytes[0] as i8))),
        DataType::Uint64 => {
            let u = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            let i = i64::try_from(u).map_err(|_| {
                ImportError::MetadataSynthesis(format!(
                    "state initializer '{fqn}' contains uint64 value {u} exceeding JSON/i64 range; \
                     use int64 or values <= i64::MAX for metadata-backed state"
                ))
            })?;
            Ok(ScalarValue::Integer(i))
        }
        DataType::Uint32 => Ok(ScalarValue::Integer(i64::from(u32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])))),
        DataType::Uint16 => Ok(ScalarValue::Integer(i64::from(u16::from_le_bytes([
            bytes[0], bytes[1],
        ])))),
        DataType::Uint8 => Ok(ScalarValue::Integer(i64::from(bytes[0]))),
        DataType::Bool => Ok(ScalarValue::Bool(bytes[0] != 0)),
        other => Err(ImportError::MetadataSynthesis(format!(
            "state initializer '{fqn}' has dtype {other:?} whose nonzero elements cannot be decoded losslessly \
             into InferenceMetadata literals; use float32/float16/bfloat16/int*/uint*/bool or `MetadataPolicy::Never`"
        ))),
    }
}

fn ensure_scalar_bool_literal(
    inputs: &mut BTreeMap<String, WorkflowInput>,
    name: &str,
    default_val: bool,
) {
    inputs.entry(name.to_string()).or_insert(WorkflowInput {
        contract: TensorContract {
            dtype: "bool".to_string(),
            shape: Vec::new(),
            optional: false,
            batch_layout: BatchLayout::Shared,
            padding: Vec::new(),
        },
        role: SemanticInputRole::Opaque,
        source: WorkflowInputSource::Literal,
        required: false,
        default: Some(LiteralValue::Scalar(ScalarValue::Bool(default_val))),
        present_as: None,
        externally_suppliable: false,
    });
}

fn ensure_scalar_i64_literal(
    inputs: &mut BTreeMap<String, WorkflowInput>,
    name: &str,
    default_val: i64,
) {
    inputs.entry(name.to_string()).or_insert(WorkflowInput {
        contract: TensorContract {
            dtype: "int64".to_string(),
            shape: Vec::new(),
            optional: false,
            batch_layout: BatchLayout::Shared,
            padding: Vec::new(),
        },
        role: SemanticInputRole::Opaque,
        source: WorkflowInputSource::Literal,
        required: false,
        default: Some(LiteralValue::Scalar(ScalarValue::Integer(default_val))),
        present_as: None,
        externally_suppliable: false,
    });
}

fn ser_err(err: serde_json::Error) -> ImportError {
    ImportError::MetadataSynthesis(format!("failed to serialize InferenceMetadata JSON: {err}"))
}

/// Inspect whether a stateful model has any state port pairs.
pub fn has_stateful_io(pairs: &[StatePortPair]) -> bool {
    !pairs.is_empty()
}
