//! Stage 3: ExportedProgram `GraphSignature` & stateful I/O analysis.
//!
//! Translates PyTorch `InputSpec` / `OutputSpec`, `TensorMeta`, `SymInt` symbols, and
//! `range_constraints` onto an [`onnx_runtime_ir::Graph`].
//!
//! Mutated buffers and mutated parameters are promoted to paired `(state_input, state_output)`
//! graph ports where `state_input` is **both** a graph input (`graph.add_input(val)`) AND an
//! ONNX IR >= 4 overridable initializer (`graph.set_initializer(val, WeightRef::Inline(...))`)
//! with `graph.ir_version = Some(DEFAULT_IMPORT_IR_VERSION)` (IR 14).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Seek};
use std::sync::Arc;

use onnx_runtime_ir::{
    DataType, Dim, Graph, Shape, SymbolConstraints, SymbolId, TensorData, ValueId, WeightRef,
    static_shape,
};
use onnx_runtime_loader::WeightStore;

use crate::{DEFAULT_IMPORT_IR_VERSION, DEFAULT_IMPORT_OPSET_VERSION};

use crate::archive::Pt2Archive;
use crate::builder::IrBuilder;
use crate::error::{ImportError, Result};
use crate::schema::{
    Argument, ConstantValue, ExportedProgram, InputSpec, OutputSpec, PayloadConfig, ScalarType,
    SymInt, SymIntArgument, TensorMeta,
};

/// Origin of a paired stateful I/O port discovered in the `ExportedProgram`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateSourceKind {
    /// A PyTorch module buffer mutated via `OutputSpec::BufferMutation`.
    BufferMutation { persistent: bool },
    /// A PyTorch parameter mutated via `OutputSpec::ParameterMutation`.
    ParameterMutation,
    /// A caller-supplied user input mutated via `OutputSpec::UserInputMutation`.
    UserInputMutation,
}

/// A paired `(state_input, state_output)` graph port representing mutated state across steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatePortPair {
    /// PyTorch FQN (buffer name, parameter name, or user input name).
    pub fqn: String,
    /// How this state mutation was declared in the `ExportedProgram`.
    pub kind: StateSourceKind,
    /// ONNX graph input port name.
    pub input_name: String,
    /// ONNX graph output port name.
    pub output_name: String,
    /// Graph input [`ValueId`] (also an overridable initializer when `has_initial_tensor == true`).
    pub input_value: ValueId,
    /// Graph output [`ValueId`] (filled in after graph lowering finishes).
    pub output_value: ValueId,
    /// Element dtype of the state tensor.
    pub dtype: DataType,
    /// Static/symbolic shape of the state tensor.
    pub shape: Shape,
    /// Whether `input_value` carries a default initial tensor as an ONNX IR >= 4 initializer.
    pub has_initial_tensor: bool,
}

/// Descriptor for a caller-facing (non-state) graph input or output port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortDescriptor {
    /// Public ONNX graph port name.
    pub name: String,
    /// Original FX node / placeholder name in the ExportedProgram.
    pub fx_name: String,
    /// Graph [`ValueId`].
    pub value_id: ValueId,
    /// Element dtype.
    pub dtype: DataType,
    /// Static or symbolic shape.
    pub shape: Shape,
    /// Whether the original PyTorch tensor was complex (unpacked to `[..., 2]`).
    pub is_complex: bool,
}

/// Positional mapping from PyTorch's `forward()` user output tuple onto ONNX graph outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserOutputSlot {
    /// Index into [`ProgramSignature::user_outputs`] (and the leading ONNX graph outputs).
    Port(usize),
    /// A `None` position returned by PyTorch `forward()` (no ONNX tensor output emitted).
    None,
}

/// Summary of the imported program's public I/O and state contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramSignature {
    /// Caller-supplied user inputs (excluding mutated buffers/parameters).
    pub user_inputs: Vec<PortDescriptor>,
    /// Caller-facing user outputs (excluding state mutation outputs).
    pub user_outputs: Vec<PortDescriptor>,
    /// Exact positional mapping for every `OutputSpec::UserOutput` entry (preserving `None` slots).
    pub user_output_mapping: Vec<UserOutputSlot>,
    /// Paired stateful `(input, output)` ports discovered from buffer/parameter/user-input mutations.
    pub state_pairs: Vec<StatePortPair>,
    /// Number of unmutated parameters lowered to constant initializers.
    pub num_parameters: usize,
    /// Number of unmutated buffers lowered to constant initializers.
    pub num_buffers: usize,
    /// Number of tensor constants lowered to constant initializers.
    pub num_tensor_constants: usize,
}

/// Pending state output binding resolved once lowering produces the output FX value.
#[derive(Debug, Clone)]
pub(crate) struct PendingStateOutput {
    pub pair_index: usize,
    pub fx_output_name: String,
    pub output_port_name: String,
}

#[derive(Debug, Clone)]
pub(crate) enum PendingUserOutputSource {
    Ssa(String),
    ConstInt(i64),
    ConstFloat(f64),
    ConstBool(bool),
}

/// Pending user output binding resolved once lowering finishes.
#[derive(Debug, Clone)]
pub(crate) struct PendingUserOutput {
    pub source: PendingUserOutputSource,
    pub fx_name: String,
    pub port_name: String,
    pub is_complex: bool,
}

/// Value-level environment prepared by Stage 3 for Stage 4 node lowering.
pub(crate) struct PreparedSignature {
    /// FX SSA name -> lowered IR [`ValueId`].
    pub env: HashMap<String, ValueId>,
    /// FX SSA names that represent unpacked complex `[..., 2]` tensors.
    pub complex_names: HashSet<String>,
    /// FX names of inlined `ConstantInput` values.
    pub constant_inputs: HashMap<String, ConstantValue>,
    /// FX names of PyTorch side-effect `Token` values (ignored during tensor lowering).
    pub _token_names: HashSet<String>,
    /// Concrete `SymInt` values known statically from `graph.sym_int_values`.
    pub static_symints: HashMap<String, i64>,
    /// Finalized user inputs + partially-filled state pairs (output_value filled in after lowering).
    pub signature: ProgramSignature,
    /// Pending outputs to wire up after lowering all nodes.
    pub pending_user_outputs: Vec<PendingUserOutput>,
    pub pending_state_outputs: Vec<PendingStateOutput>,
    /// Map from mutated buffer/parameter FX input name -> FQN, for diagnosing or tracking.
    pub weights: WeightStore,
}

/// Parse a PyTorch SymPy `srepr` expression into a clean human-readable ONNX symbol name.
///
/// For example, `"Symbol('s0')"` becomes `"s0"`.
pub fn clean_sympy_symbol_name(expr: &str) -> String {
    let trimmed = expr.trim();
    if let Some(inner) = trimmed
        .strip_prefix("Symbol('")
        .and_then(|s| s.strip_suffix("')"))
    {
        return inner.to_string();
    }
    if let Some(inner) = trimmed
        .strip_prefix("Symbol(\"")
        .and_then(|s| s.strip_suffix("\")"))
    {
        return inner.to_string();
    }
    trimmed.to_string()
}

/// Convert a PyTorch [`TensorMeta`] to `(DataType, Shape, is_complex)`, interning symbols on `graph`.
pub fn tensor_meta_to_ir(
    graph: &mut Graph,
    meta: &TensorMeta,
    context: &str,
) -> Result<(DataType, Shape, bool)> {
    let dtype = meta.dtype.to_onnx_storage_dtype(context)?;
    let is_complex = meta.dtype.is_complex();
    let mut shape = Vec::with_capacity(meta.sizes.len() + usize::from(is_complex));
    for (axis, dim) in meta.sizes.iter().enumerate() {
        match dim {
            SymInt::AsInt(n) => {
                let n = usize::try_from(*n).map_err(|_| ImportError::InvalidSignature {
                    detail: format!("{context} has negative static dimension {n} on axis {axis}"),
                })?;
                shape.push(Dim::Static(n));
            }
            SymInt::AsExpr(expr) => {
                let sym_name = clean_sympy_symbol_name(&expr.expr_str);
                let sym_id = graph.intern_symbol(&sym_name);
                shape.push(Dim::Symbolic(sym_id));
            }
        }
    }
    if is_complex {
        shape.push(Dim::Static(2));
    }
    Ok((dtype, shape, is_complex))
}

/// Prepare graph inputs, overridable initializers, constant weights, symbol constraints, and
/// pending outputs from `ep` and `archive`.
pub(crate) fn analyze_and_prepare<R: Read + Seek>(
    graph: &mut Graph,
    ep: &ExportedProgram,
    archive: &mut Pt2Archive<R>,
    weights_cfg: &PayloadConfig,
    constants_cfg: &PayloadConfig,
) -> Result<PreparedSignature> {
    // Stamp ONNX IR version 14 (>= 4 for overridable initializer inputs) and opset 29.
    graph.ir_version = Some(DEFAULT_IMPORT_IR_VERSION);
    graph.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);

    // 0. Reject non-functionalized in-place mutating ATen ops up front so buffer/parameter/input
    //    mutations are never silently dropped or miscompiled as pure out-of-place ops.
    for (idx, node) in ep.graph_module.graph.nodes.iter().enumerate() {
        if is_non_functionalized_inplace_op(&node.target) {
            let label = node
                .name
                .as_deref()
                .map(|n| format!("node '{n}'"))
                .unwrap_or_else(|| format!("node #{idx}"));
            return Err(ImportError::InvalidSignature {
                detail: format!(
                    "ExportedProgram contains non-functionalized in-place mutating op '{}' ({label}) \
                     that was not functionalized into BufferMutation/ParameterMutation/UserInputMutation; \
                     run `ep = ep.run_decompositions({{}})` before calling `torch.export.save(ep, ...)`",
                    node.target
                ),
            });
        }
    }

    // 1. Register range constraints onto Graph::symbol_constraints.
    for (raw_sym, rc) in &ep.range_constraints {
        let sym_name = clean_sympy_symbol_name(raw_sym);
        let sym_id: SymbolId = graph.intern_symbol(&sym_name);
        let min = rc.min_val.and_then(|v| usize::try_from(v).ok());
        // PyTorch uses i64::MAX - 1 (or similar huge sentinel) for unbounded upper range (`int_oo`).
        let max = rc
            .max_val
            .filter(|&v| v < (i64::MAX / 2))
            .and_then(|v| usize::try_from(v).ok());
        graph.symbol_constraints.insert(
            sym_id,
            SymbolConstraints {
                id: Some(sym_id),
                name: Some(sym_name),
                min,
                max,
                divisible_by: None,
            },
        );
    }

    // 2. Pre-scan output_specs to identify mutated buffers, parameters, and user inputs.
    let sig = &ep.graph_module.signature;
    let mut mutated_buffers: BTreeMap<String, String> = BTreeMap::new();
    let mut mutated_params: BTreeMap<String, String> = BTreeMap::new();
    let mut mutated_user_inputs: BTreeMap<String, String> = BTreeMap::new();

    for out_spec in &sig.output_specs {
        match out_spec {
            OutputSpec::BufferMutation(m) => {
                mutated_buffers.insert(m.buffer_name.clone(), m.arg.name.clone());
            }
            OutputSpec::ParameterMutation(m) => {
                mutated_params.insert(m.parameter_name.clone(), m.arg.name.clone());
            }
            OutputSpec::UserInputMutation(m) => {
                mutated_user_inputs.insert(m.user_input_name.clone(), m.arg.name.clone());
            }
            OutputSpec::UserOutput(_)
            | OutputSpec::LossOutput(_)
            | OutputSpec::GradientToParameter(_)
            | OutputSpec::GradientToUserInput(_)
            | OutputSpec::Token(_) => {}
        }
    }

    // Extract root module forward_arg_names for friendly user-input naming.
    let forward_arg_names: Vec<String> = ep
        .graph_module
        .module_call_graph
        .iter()
        .find(|entry| entry.fqn.is_empty())
        .and_then(|entry| entry.signature.as_ref())
        .and_then(|call_sig| call_sig.forward_arg_names.clone())
        .unwrap_or_default();

    let mut env: HashMap<String, ValueId> = HashMap::new();
    let mut complex_names: HashSet<String> = HashSet::new();
    let mut constant_inputs: HashMap<String, ConstantValue> = HashMap::new();
    let mut token_names: HashSet<String> = HashSet::new();
    let mut used_port_names: HashSet<String> = HashSet::new();
    let mut user_inputs: Vec<PortDescriptor> = Vec::new();
    let mut state_pairs: Vec<StatePortPair> = Vec::new();
    let mut pending_state_outputs: Vec<PendingStateOutput> = Vec::new();
    let mut num_parameters = 0usize;
    let mut num_buffers = 0usize;
    let mut num_tensor_constants = 0usize;
    let mut user_input_index = 0usize;
    let mut weights = WeightStore::new();
    let mut mapped_archive = false;

    // 3. Process input_specs.
    let fx_graph = &ep.graph_module.graph;
    for in_spec in &sig.input_specs {
        match in_spec {
            InputSpec::Parameter(spec) => {
                let is_complex = fx_graph
                    .tensor_values
                    .get(&spec.arg.name)
                    .is_some_and(|m| m.dtype.is_complex());
                if let Some(mutated_fx_out) = mutated_params.get(&spec.parameter_name) {
                    let tensor = load_weight_or_constant(
                        archive,
                        weights_cfg,
                        constants_cfg,
                        &spec.parameter_name,
                        "parameter",
                    )?;
                    let in_port = unique_name(
                        &mut used_port_names,
                        &format!("state_in_{}", sanitize_ident(&spec.parameter_name)),
                    );
                    let out_port = unique_name(
                        &mut used_port_names,
                        &format!("state_out_{}", sanitize_ident(&spec.parameter_name)),
                    );
                    let shape = static_shape(tensor.dims.iter().copied());
                    let dtype = tensor.dtype;
                    let val = graph.create_named_value(&in_port, dtype, shape.clone());
                    graph.add_input(val);
                    let wref = WeightRef::Inline(Arc::new(tensor));
                    graph.set_initializer(val, wref.clone());
                    weights.weights.insert(val, wref);
                    env.insert(spec.arg.name.clone(), val);
                    if is_complex {
                        complex_names.insert(spec.arg.name.clone());
                    }
                    let pair_index = state_pairs.len();
                    state_pairs.push(StatePortPair {
                        fqn: spec.parameter_name.clone(),
                        kind: StateSourceKind::ParameterMutation,
                        input_name: in_port,
                        output_name: out_port.clone(),
                        input_value: val,
                        output_value: val, // updated after lowering
                        dtype,
                        shape,
                        has_initial_tensor: true,
                    });
                    pending_state_outputs.push(PendingStateOutput {
                        pair_index,
                        fx_output_name: mutated_fx_out.clone(),
                        output_port_name: out_port,
                    });
                } else {
                    let (wref, dtype, dims) = load_weight_ref_or_inline(
                        archive,
                        &mut weights,
                        &mut mapped_archive,
                        weights_cfg,
                        constants_cfg,
                        true,
                        &spec.parameter_name,
                        "parameter",
                    )?;
                    let init_name = unique_name(&mut used_port_names, &spec.arg.name);
                    let shape = static_shape(dims.iter().copied());
                    let val = graph.create_named_value(&init_name, dtype, shape);
                    graph.set_initializer(val, wref.clone());
                    weights.weights.insert(val, wref);
                    env.insert(spec.arg.name.clone(), val);
                    if is_complex {
                        complex_names.insert(spec.arg.name.clone());
                    }
                    num_parameters += 1;
                }
            }
            InputSpec::Buffer(spec) => {
                let is_complex = fx_graph
                    .tensor_values
                    .get(&spec.arg.name)
                    .is_some_and(|m| m.dtype.is_complex());
                if let Some(mutated_fx_out) = mutated_buffers.get(&spec.buffer_name) {
                    let tensor = load_weight_or_constant(
                        archive,
                        weights_cfg,
                        constants_cfg,
                        &spec.buffer_name,
                        "buffer",
                    )?;
                    let in_port = unique_name(
                        &mut used_port_names,
                        &format!("state_in_{}", sanitize_ident(&spec.buffer_name)),
                    );
                    let out_port = unique_name(
                        &mut used_port_names,
                        &format!("state_out_{}", sanitize_ident(&spec.buffer_name)),
                    );
                    let shape = static_shape(tensor.dims.iter().copied());
                    let dtype = tensor.dtype;
                    let val = graph.create_named_value(&in_port, dtype, shape.clone());
                    // ONNX IR >= 4 overridable initializer input:
                    // Step 0 may omit this input and automatically receive `tensor`;
                    // Steps 1..N override it with the previous step's `state_out_*` output.
                    graph.add_input(val);
                    let wref = WeightRef::Inline(Arc::new(tensor));
                    graph.set_initializer(val, wref.clone());
                    weights.weights.insert(val, wref);
                    env.insert(spec.arg.name.clone(), val);
                    if is_complex {
                        complex_names.insert(spec.arg.name.clone());
                    }
                    let pair_index = state_pairs.len();
                    state_pairs.push(StatePortPair {
                        fqn: spec.buffer_name.clone(),
                        kind: StateSourceKind::BufferMutation {
                            persistent: spec.persistent,
                        },
                        input_name: in_port,
                        output_name: out_port.clone(),
                        input_value: val,
                        output_value: val, // updated after lowering
                        dtype,
                        shape,
                        has_initial_tensor: true,
                    });
                    pending_state_outputs.push(PendingStateOutput {
                        pair_index,
                        fx_output_name: mutated_fx_out.clone(),
                        output_port_name: out_port,
                    });
                } else {
                    let (wref, dtype, dims) = load_weight_ref_or_inline(
                        archive,
                        &mut weights,
                        &mut mapped_archive,
                        weights_cfg,
                        constants_cfg,
                        true,
                        &spec.buffer_name,
                        "buffer",
                    )?;
                    let init_name = unique_name(&mut used_port_names, &spec.arg.name);
                    let shape = static_shape(dims.iter().copied());
                    let val = graph.create_named_value(&init_name, dtype, shape);
                    graph.set_initializer(val, wref.clone());
                    weights.weights.insert(val, wref);
                    env.insert(spec.arg.name.clone(), val);
                    if is_complex {
                        complex_names.insert(spec.arg.name.clone());
                    }
                    num_buffers += 1;
                }
            }
            InputSpec::TensorConstant(spec) => {
                let (wref, dtype, dims) = load_weight_ref_or_inline(
                    archive,
                    &mut weights,
                    &mut mapped_archive,
                    weights_cfg,
                    constants_cfg,
                    false,
                    &spec.tensor_constant_name,
                    "tensor_constant",
                )?;
                let is_complex = fx_graph
                    .tensor_values
                    .get(&spec.arg.name)
                    .is_some_and(|m| m.dtype.is_complex());
                let init_name = unique_name(&mut used_port_names, &spec.arg.name);
                let shape = static_shape(dims.iter().copied());
                let val = graph.create_named_value(&init_name, dtype, shape);
                graph.set_initializer(val, wref.clone());
                weights.weights.insert(val, wref);
                env.insert(spec.arg.name.clone(), val);
                if is_complex {
                    complex_names.insert(spec.arg.name.clone());
                }
                num_tensor_constants += 1;
            }
            InputSpec::UserInput(spec) => {
                let preferred_name = forward_arg_names.get(user_input_index).cloned();
                user_input_index += 1;
                match &spec.arg {
                    Argument::AsTensor(t) => {
                        let meta = fx_graph.tensor_values.get(&t.name).ok_or_else(|| {
                            ImportError::InvalidSignature {
                                detail: format!(
                                    "user input tensor '{}' is missing from graph.tensor_values",
                                    t.name
                                ),
                            }
                        })?;
                        let (dtype, shape, is_complex) =
                            tensor_meta_to_ir(graph, meta, &format!("user input '{}'", t.name))?;
                        let base_name = preferred_name.unwrap_or_else(|| t.name.clone());
                        let port_name = unique_name(&mut used_port_names, &base_name);
                        let val = graph.create_named_value(&port_name, dtype, shape.clone());
                        graph.add_input(val);
                        env.insert(t.name.clone(), val);
                        if is_complex {
                            complex_names.insert(t.name.clone());
                        }
                        user_inputs.push(PortDescriptor {
                            name: port_name.clone(),
                            fx_name: t.name.clone(),
                            value_id: val,
                            dtype,
                            shape: shape.clone(),
                            is_complex,
                        });
                        if let Some(mutated_fx_out) = mutated_user_inputs.get(&t.name) {
                            let out_port = unique_name(
                                &mut used_port_names,
                                &format!("state_out_{}", sanitize_ident(&port_name)),
                            );
                            let pair_index = state_pairs.len();
                            state_pairs.push(StatePortPair {
                                fqn: t.name.clone(),
                                kind: StateSourceKind::UserInputMutation,
                                input_name: port_name,
                                output_name: out_port.clone(),
                                input_value: val,
                                output_value: val,
                                dtype,
                                shape,
                                has_initial_tensor: false,
                            });
                            pending_state_outputs.push(PendingStateOutput {
                                pair_index,
                                fx_output_name: mutated_fx_out.clone(),
                                output_port_name: out_port,
                            });
                        }
                    }
                    Argument::AsSymInt(SymIntArgument::AsName(sym_name)) => {
                        let base_name = preferred_name.unwrap_or_else(|| sym_name.clone());
                        let port_name = unique_name(&mut used_port_names, &base_name);
                        let val = graph.create_named_value(&port_name, DataType::Int64, Vec::new());
                        graph.add_input(val);
                        env.insert(sym_name.clone(), val);
                        user_inputs.push(PortDescriptor {
                            name: port_name,
                            fx_name: sym_name.clone(),
                            value_id: val,
                            dtype: DataType::Int64,
                            shape: Vec::new(),
                            is_complex: false,
                        });
                    }
                    other => {
                        return Err(ImportError::InvalidSignature {
                            detail: format!("unsupported user_input argument variant: {other:?}"),
                        });
                    }
                }
            }
            InputSpec::ConstantInput(spec) => {
                constant_inputs.insert(spec.name.clone(), spec.value.clone());
            }
            InputSpec::CustomObj(spec) => {
                return Err(ImportError::UnsupportedPayload {
                    fqn: spec.custom_obj_name.clone(),
                    path: spec.arg.name.clone(),
                    reason: format!(
                        "custom/opaque object input of class '{}'",
                        spec.arg.class_fqn
                    ),
                    suggestion: "Remove TorchBind ScriptObject / opaque custom object inputs before exporting to `.pt2`.".to_string(),
                });
            }
            InputSpec::Token(spec) => {
                token_names.insert(spec.arg.name.clone());
            }
        }
    }

    // Also record any statically known sym_int_values from the graph metadata.
    let mut static_symints = HashMap::new();
    for (name, sym) in &fx_graph.sym_int_values {
        if let SymInt::AsInt(v) = sym {
            static_symints.insert(name.clone(), *v);
        }
    }

    // 4. Prepare pending user outputs and preserve positional mapping (including `None` slots).
    let mut pending_user_outputs = Vec::new();
    let mut user_output_mapping = Vec::new();
    for (idx, out_spec) in sig.output_specs.iter().enumerate() {
        match out_spec {
            OutputSpec::UserOutput(spec) => match &spec.arg {
                Argument::AsTensor(t)
                | Argument::AsOptionalTensor(crate::schema::OptionalTensorArgument::AsTensor(t)) => {
                    let is_complex = fx_graph
                        .tensor_values
                        .get(&t.name)
                        .is_some_and(|m| m.dtype.is_complex());
                    let port_name =
                        unique_name(&mut used_port_names, &format!("output_{idx}_{}", t.name));
                    let slot = pending_user_outputs.len();
                    pending_user_outputs.push(PendingUserOutput {
                        source: PendingUserOutputSource::Ssa(t.name.clone()),
                        fx_name: t.name.clone(),
                        port_name,
                        is_complex,
                    });
                    user_output_mapping.push(UserOutputSlot::Port(slot));
                }
                Argument::AsSymInt(SymIntArgument::AsName(sym_name))
                | Argument::AsSymFloat(crate::schema::SymFloatArgument::AsName(sym_name))
                | Argument::AsSymBool(crate::schema::SymBoolArgument::AsName(sym_name)) => {
                    let port_name =
                        unique_name(&mut used_port_names, &format!("output_{idx}_{sym_name}"));
                    let slot = pending_user_outputs.len();
                    pending_user_outputs.push(PendingUserOutput {
                        source: PendingUserOutputSource::Ssa(sym_name.clone()),
                        fx_name: sym_name.clone(),
                        port_name,
                        is_complex: false,
                    });
                    user_output_mapping.push(UserOutputSlot::Port(slot));
                }
                Argument::AsInt(v) | Argument::AsSymInt(SymIntArgument::AsInt(v)) => {
                    let port_name =
                        unique_name(&mut used_port_names, &format!("output_{idx}_const_int"));
                    let slot = pending_user_outputs.len();
                    pending_user_outputs.push(PendingUserOutput {
                        source: PendingUserOutputSource::ConstInt(*v),
                        fx_name: format!("const_int_{idx}"),
                        port_name,
                        is_complex: false,
                    });
                    user_output_mapping.push(UserOutputSlot::Port(slot));
                }
                Argument::AsFloat(f)
                | Argument::AsSymFloat(crate::schema::SymFloatArgument::AsFloat(f)) => {
                    let port_name =
                        unique_name(&mut used_port_names, &format!("output_{idx}_const_float"));
                    let slot = pending_user_outputs.len();
                    pending_user_outputs.push(PendingUserOutput {
                        source: PendingUserOutputSource::ConstFloat(f.0),
                        fx_name: format!("const_float_{idx}"),
                        port_name,
                        is_complex: false,
                    });
                    user_output_mapping.push(UserOutputSlot::Port(slot));
                }
                Argument::AsBool(b)
                | Argument::AsSymBool(crate::schema::SymBoolArgument::AsBool(b)) => {
                    let port_name =
                        unique_name(&mut used_port_names, &format!("output_{idx}_const_bool"));
                    let slot = pending_user_outputs.len();
                    pending_user_outputs.push(PendingUserOutput {
                        source: PendingUserOutputSource::ConstBool(*b),
                        fx_name: format!("const_bool_{idx}"),
                        port_name,
                        is_complex: false,
                    });
                    user_output_mapping.push(UserOutputSlot::Port(slot));
                }
                Argument::AsNone(_)
                | Argument::AsOptionalTensor(crate::schema::OptionalTensorArgument::AsNone(_)) => {
                    user_output_mapping.push(UserOutputSlot::None);
                }
                other => {
                    return Err(ImportError::InvalidSignature {
                        detail: format!(
                            "user output #{idx} has unsupported argument variant {other:?}; \
                             only tensors, scalar ints/floats/bools, SymInt/SymFloat/SymBool, and None are supported as graph outputs"
                        ),
                    });
                }
            },
            OutputSpec::LossOutput(spec) => {
                let port_name = unique_name(&mut used_port_names, &spec.arg.name);
                let slot = pending_user_outputs.len();
                pending_user_outputs.push(PendingUserOutput {
                    source: PendingUserOutputSource::Ssa(spec.arg.name.clone()),
                    fx_name: spec.arg.name.clone(),
                    port_name,
                    is_complex: false,
                });
                user_output_mapping.push(UserOutputSlot::Port(slot));
            }
            OutputSpec::BufferMutation(_)
            | OutputSpec::ParameterMutation(_)
            | OutputSpec::UserInputMutation(_)
            | OutputSpec::Token(_)
            | OutputSpec::GradientToParameter(_)
            | OutputSpec::GradientToUserInput(_) => {}
        }
    }

    Ok(PreparedSignature {
        env,
        complex_names,
        constant_inputs,
        _token_names: token_names,
        static_symints,
        signature: ProgramSignature {
            user_inputs,
            user_outputs: Vec::new(),
            user_output_mapping,
            state_pairs,
            num_parameters,
            num_buffers,
            num_tensor_constants,
        },
        pending_user_outputs,
        pending_state_outputs,
        weights,
    })
}

/// Wire graph outputs after all FX nodes have been lowered, preserving exact port names
/// (inserting an `Identity` node whenever an output value is already aliased to a graph input or
/// another output so every ONNX graph output has a distinct, canonical name).
pub(crate) fn finalize_outputs(
    builder: &mut IrBuilder<'_>,
    prepared: &mut PreparedSignature,
    fx_tensor_values: &BTreeMap<String, TensorMeta>,
) -> Result<()> {
    let mut bound_outputs: HashSet<ValueId> = HashSet::new();
    let input_set: HashSet<ValueId> = builder.graph.inputs().iter().copied().collect();

    // Wire user outputs first, then state outputs (deterministic port order).
    let pending_users = std::mem::take(&mut prepared.pending_user_outputs);
    for out in pending_users {
        let mut val = match &out.source {
            PendingUserOutputSource::Ssa(name) => resolve_output_value(builder, prepared, name)?,
            PendingUserOutputSource::ConstInt(v) => builder.const_i64(*v),
            PendingUserOutputSource::ConstFloat(f) => builder.const_f64(*f),
            PendingUserOutputSource::ConstBool(b) => builder.const_bool(*b),
        };
        if input_set.contains(&val) || bound_outputs.contains(&val) {
            val = builder.identity(val);
        }
        builder
            .graph
            .value_mut(val)
            .set_name(Some(out.port_name.clone()));
        if matches!(out.source, PendingUserOutputSource::Ssa(_))
            && let Some(meta) = fx_tensor_values.get(&out.fx_name)
            && let Ok((dt, shape, _)) = tensor_meta_to_ir(
                builder.graph,
                meta,
                &format!("user output '{}'", out.fx_name),
            )
        {
            builder.set_value_meta(val, dt, shape);
        }
        builder.graph.add_output(val);
        bound_outputs.insert(val);
        let dtype = builder.dtype(val);
        let shape = builder.graph.value(val).shape().to_vec();
        prepared.signature.user_outputs.push(PortDescriptor {
            name: out.port_name,
            fx_name: out.fx_name,
            value_id: val,
            dtype,
            shape,
            is_complex: out.is_complex || builder.is_complex(val),
        });
    }

    let pending_states = std::mem::take(&mut prepared.pending_state_outputs);
    for st in pending_states {
        let mut val = resolve_output_value(builder, prepared, &st.fx_output_name)?;
        if input_set.contains(&val) || bound_outputs.contains(&val) {
            val = builder.identity(val);
        }
        builder
            .graph
            .value_mut(val)
            .set_name(Some(st.output_port_name.clone()));
        if let Some(meta) = fx_tensor_values.get(&st.fx_output_name)
            && let Ok((dt, shape, _)) = tensor_meta_to_ir(
                builder.graph,
                meta,
                &format!("state output '{}'", st.fx_output_name),
            )
        {
            builder.set_value_meta(val, dt, shape);
        }
        builder.graph.add_output(val);
        bound_outputs.insert(val);
        prepared.signature.state_pairs[st.pair_index].output_value = val;
    }

    Ok(())
}

fn resolve_output_value(
    builder: &mut IrBuilder<'_>,
    prepared: &PreparedSignature,
    fx_name: &str,
) -> Result<ValueId> {
    if let Some(&v) = prepared.env.get(fx_name) {
        return Ok(v);
    }
    if let Some(&c) = prepared.static_symints.get(fx_name) {
        return Ok(builder.const_i64(c));
    }
    Err(ImportError::InvalidSignature {
        detail: format!("graph output '{fx_name}' was not produced by any lowered node or input"),
    })
}

#[allow(clippy::too_many_arguments)]
fn load_weight_ref_or_inline<R: Read + Seek>(
    archive: &mut Pt2Archive<R>,
    weights: &mut WeightStore,
    mapped_archive: &mut bool,
    weights_cfg: &PayloadConfig,
    constants_cfg: &PayloadConfig,
    prefer_weights: bool,
    fqn: &str,
    kind_label: &str,
) -> Result<(WeightRef, DataType, Vec<usize>)> {
    let (base_dir, meta) = if prefer_weights {
        if let Some(m) = weights_cfg.config.get(fqn) {
            ("data/weights/", m)
        } else if let Some(m) = constants_cfg.config.get(fqn) {
            ("data/constants/", m)
        } else {
            return Err(ImportError::InvalidArchive {
                reason: format!(
                    "{kind_label} '{fqn}' referenced by GraphSignature was not found in weights_config or constants_config"
                ),
                suggestion: "Verify that the `.pt2` archive contains complete weight and constant payload configs matching `models/<name>.json`.".to_string(),
            });
        }
    } else if let Some(m) = constants_cfg.config.get(fqn) {
        ("data/constants/", m)
    } else if let Some(m) = weights_cfg.config.get(fqn) {
        ("data/weights/", m)
    } else {
        return Err(ImportError::InvalidArchive {
            reason: format!(
                "{kind_label} '{fqn}' referenced by GraphSignature was not found in constants_config or weights_config"
            ),
            suggestion: "Verify that the `.pt2` archive contains complete constant payload configs matching `models/<name>.json`.".to_string(),
        });
    };

    if let Some(span) = archive.try_locate_zero_copy_payload(base_dir, fqn, meta)?
        && let (Ok(offset), Ok(tensor_length), Ok(entry_length)) = (
            usize::try_from(span.data_offset),
            usize::try_from(span.tensor_length),
            usize::try_from(span.entry_length),
        )
    {
        if !*mapped_archive {
            weights
                .map_external(&span.path)
                .map_err(|err| ImportError::InvalidArchive {
                    reason: format!(
                        "failed to memory-map `.pt2` archive '{}' for zero-copy weights: {err}",
                        span.path.display()
                    ),
                    suggestion: "Ensure the `.pt2` file remains readable on disk during import."
                        .to_string(),
                })?;
            *mapped_archive = true;
        }
        // Verify ZIP CRC32 directly against the mmap'd entry span without allocating a heap copy.
        let crc_probe = WeightRef::External {
            path: span.path.clone(),
            offset,
            length: entry_length,
            dtype: DataType::Uint8,
            dims: vec![entry_length],
        };
        let mapped_entry =
            weights
                .bytes(&crc_probe)
                .ok_or_else(|| ImportError::InvalidArchive {
                    reason: format!(
                        "mapped `.pt2` archive '{}' does not cover entry '{fqn}' range [{}..+{})",
                        span.path.display(),
                        span.data_offset,
                        span.entry_length
                    ),
                    suggestion: "Verify the `.pt2` file was not truncated while importing."
                        .to_string(),
                })?;
        crate::archive::verify_crc32_slice(fqn, span.crc32, mapped_entry)?;

        let dtype = span.dtype;
        let dims = span.dims.clone();
        let wref = WeightRef::External {
            path: span.path,
            offset,
            length: tensor_length,
            dtype,
            dims: span.dims,
        };
        return Ok((wref, dtype, dims));
    }

    let tensor = archive.load_payload_tensor(base_dir, fqn, meta)?;
    let dtype = tensor.dtype;
    let dims = tensor.dims.clone();
    Ok((WeightRef::Inline(Arc::new(tensor)), dtype, dims))
}

fn load_weight_or_constant<R: Read + Seek>(
    archive: &mut Pt2Archive<R>,
    weights_cfg: &PayloadConfig,
    constants_cfg: &PayloadConfig,
    fqn: &str,
    kind_label: &str,
) -> Result<TensorData> {
    if let Some(meta) = weights_cfg.config.get(fqn) {
        return archive.load_payload_tensor("data/weights/", fqn, meta);
    }
    if let Some(meta) = constants_cfg.config.get(fqn) {
        return archive.load_payload_tensor("data/constants/", fqn, meta);
    }
    Err(ImportError::InvalidArchive {
        reason: format!(
            "{kind_label} '{fqn}' referenced by GraphSignature was not found in weights_config or constants_config"
        ),
        suggestion: "Verify that the `.pt2` archive contains complete weight and constant payload configs matching `models/<name>.json`.".to_string(),
    })
}

/// Sanitize a PyTorch FQN (e.g. `layers.0.self_attn.k_cache`) into a clean ONNX/metadata identifier.
pub fn sanitize_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "tensor".to_string()
    } else {
        out
    }
}

fn unique_name(used: &mut HashSet<String>, base: &str) -> String {
    if used.insert(base.to_string()) {
        return base.to_string();
    }
    let mut suffix = 1usize;
    loop {
        let candidate = format!("{base}_{suffix}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        suffix += 1;
    }
}

/// Whether `target` is a PyTorch ATen in-place mutating overload (`aten.<op>_.*`) whose
/// side-effect was not functionalized into an explicit `BufferMutation`/`UserInputMutation`.
pub fn is_non_functionalized_inplace_op(target: &str) -> bool {
    let canonical = target.strip_prefix("torch.ops.").unwrap_or(target);
    let Some(rest) = canonical.strip_prefix("aten.") else {
        return false;
    };
    let op_name = rest.split('.').next().unwrap_or("");
    // `detach_` only changes autograd metadata and does not mutate tensor values.
    if op_name.is_empty() || op_name == "detach_" || op_name.starts_with("__") {
        return false;
    }
    op_name.ends_with('_')
}

/// Helper for translating `ScalarType` arguments inside ATen operators.
pub fn scalar_type_to_onnx(st: ScalarType, context: &str) -> Result<DataType> {
    st.to_onnx_storage_dtype(context)
}
