//! Stage 4: ATen / Prims / SymOps / HOP / Sequence / Quantized / Vision / Recurrent / Residual /
//! Complex / FFT / Special / Symbolic / Standard Linalg -> ONNX IR (opset 29) lowering.

pub mod complex;
pub mod core;
pub mod embedding;
pub mod factories;
pub mod fft;
pub mod hop;
pub mod linalg;
pub mod linalg_functions;
pub mod linalg_std;
pub mod nn;
pub mod normalization;
pub mod prims;
pub mod quantized;
pub mod recurrent;
pub mod residual;
pub mod sequences;
pub mod special;
pub mod symbolic;
pub mod symops;
pub mod vision;

use std::collections::{BTreeMap, HashMap, HashSet};

use onnx_runtime_ir::{DataType, ValueId};

use crate::builder::{IrBuilder, ShapeElement};
use crate::error::{ImportError, Result, UnsupportedOp};
use crate::promotion::{PromotionKind, PromotionOperand, ScalarCategory, promote_operands};
use crate::schema::{
    Argument, ConstantValue, Graph as FxGraph, Node as FxNode, OptionalTensorArgument, ScalarType,
    SymBoolArgument, SymFloatArgument, SymIntArgument, TensorMeta,
};
use crate::signature::{PreparedSignature, tensor_meta_to_ir};

/// Canonicalize a PyTorch FX target name (for example `"torch.ops.aten.add.Tensor"` -> `"aten.add.Tensor"`).
pub fn canonical_target(raw: &str) -> &str {
    raw.strip_prefix("torch.ops.").unwrap_or(raw)
}

/// Whether `target` is a runtime assertion or effect-only node that is stripped during ONNX lowering.
pub fn is_stripped_node(target: &str) -> bool {
    let t = canonical_target(target);
    matches!(
        t,
        "aten._assert_async.msg"
            | "aten._assert_async.default"
            | "aten._assert_scalar.default"
            | "aten._assert_tensor_metadata.default"
            | "aten.sym_constrain_range.default"
            | "aten.sym_constrain_range_for_size.default"
            | "aten._print.default"
            | "aten.scalar_tensor.out"
            | "_assert_tensor_metadata"
            | "torch._check"
            | "torch._check_is_size"
    ) || t.starts_with("aten._assert_")
        || t.starts_with("aten.sym_constrain_range")
}

/// Scalar or tensor operand extracted from an ATen node argument.
#[derive(Debug, Clone)]
pub enum ScalarOrTensor {
    Tensor(ValueId),
    Bool(bool),
    Int(i64),
    Float(f64),
    Complex(f64, f64),
}

/// Lowering context for one FX node.
pub struct LoweringCtx<'a, 'g> {
    pub builder: &'a mut IrBuilder<'g>,
    pub env: &'a mut HashMap<String, ValueId>,
    pub constant_inputs: &'a HashMap<String, ConstantValue>,
    pub static_symints: &'a HashMap<String, i64>,
    pub fx_tensor_values: &'a BTreeMap<String, TensorMeta>,
    /// Set of FX SSA names that are actually consumed by another non-stripped node or a graph output.
    pub live_fx_values: &'a HashSet<String>,
    pub node: &'a FxNode,
    pub canonical_target: String,
    pub node_label: String,
}

impl<'a, 'g> LoweringCtx<'a, 'g> {
    /// Whether output slot `idx` of `self.node` names a value that is actually consumed downstream
    /// or exported as a graph/state output (not `None` and not an unused tuple member).
    pub fn output_slot_is_live(&self, idx: usize) -> bool {
        let Some(arg) = self.node.outputs.get(idx) else {
            return false;
        };
        match arg {
            Argument::AsTensor(t)
            | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => {
                self.live_fx_values.contains(&t.name)
            }
            Argument::AsSymInt(SymIntArgument::AsName(name))
            | Argument::AsSymFloat(SymFloatArgument::AsName(name))
            | Argument::AsSymBool(SymBoolArgument::AsName(name)) => {
                self.live_fx_values.contains(name)
            }
            Argument::AsTensors(list) => list.iter().any(|t| self.live_fx_values.contains(&t.name)),
            _ => false,
        }
    }

    pub fn err(&self, detail: impl Into<String>) -> ImportError {
        ImportError::Lowering {
            node: self.node_label.clone(),
            target: self.node.target.clone(),
            detail: detail.into(),
        }
    }

    /// Look up an argument by schema name first, falling back to positional index only for
    /// non-keyword positional slots that do not belong to a different named schema argument.
    pub fn find_arg(&self, name: &str, pos: usize) -> Option<&'a Argument> {
        if let Some(named) = self.node.inputs.iter().find(|n| n.name == name) {
            return Some(&named.arg);
        }
        let candidate = self.node.inputs.get(pos)?;
        if candidate.kind == Some(crate::schema::ArgumentKind::Keyword) {
            return None;
        }
        // PyTorch ExportedProgram omits defaulted optional arguments from `node.inputs`, so
        // never let positional fallback grab a later unrelated named argument such as `layout`
        // or `device` when the requested schema argument was simply omitted.
        if !candidate.name.is_empty() && is_distinct_keyword_arg(&candidate.name) {
            return None;
        }
        Some(&candidate.arg)
    }

    /// Look up an argument strictly by name (for optional kwargs where position might differ).
    pub fn find_named(&self, name: &str) -> Option<&'a Argument> {
        self.node
            .inputs
            .iter()
            .find(|n| n.name == name)
            .map(|n| &n.arg)
    }

    pub fn resolve_tensor_name(&self, fx_name: &str) -> Result<ValueId> {
        self.env.get(fx_name).copied().ok_or_else(|| {
            self.err(format!(
                "referenced SSA tensor '{fx_name}' has no lowered value in scope"
            ))
        })
    }

    /// Resolve a required tensor input.
    pub fn tensor_arg(&mut self, name: &str, pos: usize) -> Result<ValueId> {
        let arg = self
            .find_arg(name, pos)
            .ok_or_else(|| self.err(format!("missing required tensor argument '{name}'")))?;
        self.arg_to_tensor(arg, name)
    }

    /// Resolve an optional tensor input (`None` if absent or `AsNone`).
    pub fn opt_tensor_arg(&mut self, name: &str, pos: usize) -> Result<Option<ValueId>> {
        let Some(arg) = self.find_arg(name, pos) else {
            return Ok(None);
        };
        match arg {
            Argument::AsNone(_) | Argument::AsOptionalTensor(OptionalTensorArgument::AsNone(_)) => {
                Ok(None)
            }
            other => self.arg_to_tensor(other, name).map(Some),
        }
    }

    pub fn arg_to_tensor(&mut self, arg: &Argument, name: &str) -> Result<ValueId> {
        match arg {
            Argument::AsTensor(t)
            | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => {
                self.resolve_tensor_name(&t.name)
            }
            Argument::AsSymInt(SymIntArgument::AsName(sym)) => {
                if let Some(&v) = self.env.get(sym) {
                    Ok(v)
                } else if let Some(&c) = self.static_symints.get(sym) {
                    Ok(self.builder.const_i64(c))
                } else {
                    Err(self.err(format!(
                        "argument '{name}' references unknown SymInt '{sym}'"
                    )))
                }
            }
            Argument::AsSymInt(SymIntArgument::AsInt(v)) | Argument::AsInt(v) => {
                Ok(self.builder.const_i64(*v))
            }
            Argument::AsSymFloat(SymFloatArgument::AsName(sym)) => self.resolve_tensor_name(sym),
            Argument::AsSymFloat(SymFloatArgument::AsFloat(f)) | Argument::AsFloat(f) => {
                Ok(self.builder.const_f32(f.0 as f32))
            }
            Argument::AsSymBool(SymBoolArgument::AsName(sym)) => self.resolve_tensor_name(sym),
            Argument::AsSymBool(SymBoolArgument::AsBool(b)) | Argument::AsBool(b) => {
                Ok(self.builder.const_bool(*b))
            }
            other => Err(self.err(format!(
                "expected tensor or scalar for argument '{name}', got {other:?}"
            ))),
        }
    }

    /// Resolve a list of tensors (`AsTensors`).
    pub fn tensor_list_arg(&mut self, name: &str, pos: usize) -> Result<Vec<ValueId>> {
        let arg = self
            .find_arg(name, pos)
            .ok_or_else(|| self.err(format!("missing required tensor list argument '{name}'")))?;
        match arg {
            Argument::AsTensors(list) => list
                .iter()
                .map(|t| self.resolve_tensor_name(&t.name))
                .collect(),
            Argument::AsOptionalTensors(list) => list
                .iter()
                .map(|item| match item {
                    OptionalTensorArgument::AsTensor(t) => self.resolve_tensor_name(&t.name),
                    OptionalTensorArgument::AsNone(_) => Err(self.err(format!(
                        "unexpected None element in required tensor list '{name}'"
                    ))),
                })
                .collect(),
            Argument::AsTensor(t) => Ok(vec![self.resolve_tensor_name(&t.name)?]),
            other => Err(self.err(format!(
                "expected tensor list for argument '{name}', got {other:?}"
            ))),
        }
    }

    /// Resolve a list of optional tensors (`AsOptionalTensors`, e.g., `aten.index.Tensor` / `index_put`).
    pub fn opt_tensor_list_arg(&mut self, name: &str, pos: usize) -> Result<Vec<Option<ValueId>>> {
        let arg = self
            .find_arg(name, pos)
            .ok_or_else(|| self.err(format!("missing optional tensor list argument '{name}'")))?;
        match arg {
            Argument::AsOptionalTensors(list) => list
                .iter()
                .map(|item| match item {
                    OptionalTensorArgument::AsTensor(t) => {
                        self.resolve_tensor_name(&t.name).map(Some)
                    }
                    OptionalTensorArgument::AsNone(_) => Ok(None),
                })
                .collect(),
            Argument::AsTensors(list) => list
                .iter()
                .map(|t| self.resolve_tensor_name(&t.name).map(Some))
                .collect(),
            other => Err(self.err(format!(
                "expected optional tensor list for argument '{name}', got {other:?}"
            ))),
        }
    }

    /// Resolve either a tensor or a scalar literal (`bool`, `int`, `float`).
    pub fn scalar_or_tensor_arg(&self, name: &str, pos: usize) -> Result<ScalarOrTensor> {
        let arg = self
            .find_arg(name, pos)
            .ok_or_else(|| self.err(format!("missing argument '{name}'")))?;
        self.arg_to_scalar_or_tensor(arg, name)
    }

    pub fn arg_to_scalar_or_tensor(&self, arg: &Argument, name: &str) -> Result<ScalarOrTensor> {
        match arg {
            Argument::AsTensor(t)
            | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => {
                if let Some(&v) = self.env.get(&t.name) {
                    Ok(ScalarOrTensor::Tensor(v))
                } else if let Some(cv) = self.constant_inputs.get(&t.name) {
                    match cv {
                        ConstantValue::AsBool(b) => Ok(ScalarOrTensor::Bool(*b)),
                        ConstantValue::AsInt(i) => Ok(ScalarOrTensor::Int(*i)),
                        ConstantValue::AsFloat(f) => Ok(ScalarOrTensor::Float(f.0)),
                        other => Err(self.err(format!(
                            "constant input '{}' has non-numeric value {other:?}",
                            t.name
                        ))),
                    }
                } else {
                    Err(self.err(format!("unknown tensor '{name}' ('{}')", t.name)))
                }
            }
            Argument::AsBool(b) | Argument::AsSymBool(SymBoolArgument::AsBool(b)) => {
                Ok(ScalarOrTensor::Bool(*b))
            }
            Argument::AsInt(i) | Argument::AsSymInt(SymIntArgument::AsInt(i)) => {
                Ok(ScalarOrTensor::Int(*i))
            }
            Argument::AsFloat(f) | Argument::AsSymFloat(SymFloatArgument::AsFloat(f)) => {
                Ok(ScalarOrTensor::Float(f.0))
            }
            Argument::AsComplex(c) => Ok(ScalarOrTensor::Complex(c.real.0, c.imag.0)),
            Argument::AsSymInt(SymIntArgument::AsName(sym)) => {
                if let Some(&v) = self.env.get(sym) {
                    Ok(ScalarOrTensor::Tensor(v))
                } else if let Some(&c) = self.static_symints.get(sym) {
                    Ok(ScalarOrTensor::Int(c))
                } else {
                    Err(self.err(format!("unknown SymInt '{sym}' for '{name}'")))
                }
            }
            Argument::AsSymFloat(SymFloatArgument::AsName(sym))
            | Argument::AsSymBool(SymBoolArgument::AsName(sym)) => {
                Ok(ScalarOrTensor::Tensor(self.resolve_tensor_name(sym)?))
            }
            other => Err(self.err(format!(
                "expected tensor or numeric scalar for '{name}', got {other:?}"
            ))),
        }
    }

    pub fn opt_int_arg(&self, name: &str, pos: usize) -> Result<Option<i64>> {
        let Some(arg) = self.find_arg(name, pos) else {
            return Ok(None);
        };
        match arg {
            Argument::AsNone(_) => Ok(None),
            Argument::AsInt(v) | Argument::AsSymInt(SymIntArgument::AsInt(v)) => Ok(Some(*v)),
            Argument::AsSymInt(SymIntArgument::AsName(sym)) => {
                if let Some(&c) = self.static_symints.get(sym) {
                    Ok(Some(c))
                } else {
                    Ok(None)
                }
            }
            Argument::AsBool(b) => Ok(Some(i64::from(*b))),
            other => Err(self.err(format!(
                "expected integer for argument '{name}', got {other:?}"
            ))),
        }
    }

    pub fn int_arg(&self, name: &str, pos: usize, default: Option<i64>) -> Result<i64> {
        match self.opt_int_arg(name, pos)? {
            Some(v) => Ok(v),
            None => default
                .ok_or_else(|| self.err(format!("missing required integer argument '{name}'"))),
        }
    }

    pub fn opt_ints_arg(&self, name: &str, pos: usize) -> Result<Option<Vec<i64>>> {
        let Some(arg) = self.find_arg(name, pos) else {
            return Ok(None);
        };
        match arg {
            Argument::AsNone(_) => Ok(None),
            Argument::AsInts(v) => Ok(Some(v.clone())),
            Argument::AsInt(v) => Ok(Some(vec![*v])),
            Argument::AsSymInts(list) => {
                let mut out = Vec::with_capacity(list.len());
                for item in list {
                    match item {
                        SymIntArgument::AsInt(v) => out.push(*v),
                        SymIntArgument::AsName(sym) => {
                            if let Some(&c) = self.static_symints.get(sym) {
                                out.push(c);
                            } else {
                                return Err(self.err(format!(
                                    "argument '{name}' contains dynamic SymInt '{sym}' where static ints are required"
                                )));
                            }
                        }
                    }
                }
                Ok(Some(out))
            }
            other => Err(self.err(format!(
                "expected integer list for argument '{name}', got {other:?}"
            ))),
        }
    }

    /// Resolve a `SymInt[]` argument into [`ShapeElement`]s (mixing static ints and dynamic `ValueId`s).
    pub fn symints_arg(&self, name: &str, pos: usize) -> Result<Vec<ShapeElement>> {
        let arg = self
            .find_arg(name, pos)
            .ok_or_else(|| self.err(format!("missing shape argument '{name}'")))?;
        match arg {
            Argument::AsInts(list) => Ok(list.iter().copied().map(ShapeElement::Static).collect()),
            Argument::AsSymInts(list) => list
                .iter()
                .map(|item| match item {
                    SymIntArgument::AsInt(v) => Ok(ShapeElement::Static(*v)),
                    SymIntArgument::AsName(sym) => {
                        if let Some(&v) = self.env.get(sym) {
                            Ok(ShapeElement::Dynamic(v))
                        } else if let Some(&c) = self.static_symints.get(sym) {
                            Ok(ShapeElement::Static(c))
                        } else {
                            Err(self.err(format!(
                                "shape argument '{name}' references unknown SymInt '{sym}'"
                            )))
                        }
                    }
                })
                .collect(),
            Argument::AsInt(v) => Ok(vec![ShapeElement::Static(*v)]),
            Argument::AsSymInt(SymIntArgument::AsInt(v)) => Ok(vec![ShapeElement::Static(*v)]),
            Argument::AsSymInt(SymIntArgument::AsName(sym)) => {
                if let Some(&v) = self.env.get(sym) {
                    Ok(vec![ShapeElement::Dynamic(v)])
                } else if let Some(&c) = self.static_symints.get(sym) {
                    Ok(vec![ShapeElement::Static(c)])
                } else {
                    Err(self.err(format!("unknown SymInt '{sym}' in '{name}'")))
                }
            }
            other => Err(self.err(format!(
                "expected SymInt[] for argument '{name}', got {other:?}"
            ))),
        }
    }

    pub fn opt_float_arg(&self, name: &str, pos: usize) -> Result<Option<f64>> {
        let Some(arg) = self.find_arg(name, pos) else {
            return Ok(None);
        };
        match arg {
            Argument::AsNone(_) => Ok(None),
            Argument::AsFloat(f) | Argument::AsSymFloat(SymFloatArgument::AsFloat(f)) => {
                Ok(Some(f.0))
            }
            Argument::AsInt(i) | Argument::AsSymInt(SymIntArgument::AsInt(i)) => {
                Ok(Some(*i as f64))
            }
            other => Err(self.err(format!(
                "expected float for argument '{name}', got {other:?}"
            ))),
        }
    }

    pub fn float_arg(&self, name: &str, pos: usize, default: Option<f64>) -> Result<f64> {
        match self.opt_float_arg(name, pos)? {
            Some(v) => Ok(v),
            None => {
                default.ok_or_else(|| self.err(format!("missing required float argument '{name}'")))
            }
        }
    }

    pub fn opt_floats_arg(&self, name: &str, pos: usize) -> Result<Option<Vec<f64>>> {
        let Some(arg) = self.find_arg(name, pos) else {
            return Ok(None);
        };
        match arg {
            Argument::AsNone(_) => Ok(None),
            Argument::AsFloats(list) => Ok(Some(list.iter().map(|f| f.0).collect())),
            Argument::AsInts(list) => Ok(Some(list.iter().map(|&i| i as f64).collect())),
            other => Err(self.err(format!(
                "expected float list for argument '{name}', got {other:?}"
            ))),
        }
    }

    pub fn bool_arg(&self, name: &str, pos: usize, default: Option<bool>) -> Result<bool> {
        let Some(arg) = self.find_arg(name, pos) else {
            return default
                .ok_or_else(|| self.err(format!("missing required bool argument '{name}'")));
        };
        match arg {
            Argument::AsNone(_) => {
                default.ok_or_else(|| self.err(format!("missing required bool argument '{name}'")))
            }
            Argument::AsBool(b) | Argument::AsSymBool(SymBoolArgument::AsBool(b)) => Ok(*b),
            Argument::AsInt(i) => Ok(*i != 0),
            other => Err(self.err(format!(
                "expected bool for argument '{name}', got {other:?}"
            ))),
        }
    }

    pub fn opt_str_arg(&self, name: &str, pos: usize) -> Result<Option<&'a str>> {
        let Some(arg) = self.find_arg(name, pos) else {
            return Ok(None);
        };
        match arg {
            Argument::AsNone(_) => Ok(None),
            Argument::AsString(s) => Ok(Some(s.as_str())),
            other => Err(self.err(format!(
                "expected string for argument '{name}', got {other:?}"
            ))),
        }
    }

    pub fn opt_scalar_type_arg(&self, name: &str, pos: usize) -> Result<Option<ScalarType>> {
        let Some(arg) = self.find_arg(name, pos) else {
            return Ok(None);
        };
        match arg {
            Argument::AsNone(_) => Ok(None),
            Argument::AsScalarType(st) => {
                if *st == ScalarType::Unknown {
                    Ok(None)
                } else {
                    Ok(Some(*st))
                }
            }
            Argument::AsInt(raw) => {
                if *raw < 0 {
                    return Ok(None);
                }
                let st = ScalarType::from_i32(*raw as i32).ok_or_else(|| {
                    ImportError::UnsupportedDtype {
                        context: format!("{} argument '{name}'", self.node.target),
                        scalar_type: *raw as i32,
                    }
                })?;
                if st == ScalarType::Unknown {
                    Ok(None)
                } else {
                    Ok(Some(st))
                }
            }
            other => Err(self.err(format!(
                "expected ScalarType for argument '{name}', got {other:?}"
            ))),
        }
    }

    pub fn opt_dtype_arg(&self, name: &str, pos: usize) -> Result<Option<DataType>> {
        let Some(st) = self.opt_scalar_type_arg(name, pos)? else {
            return Ok(None);
        };
        st.to_onnx_storage_dtype(&format!("{} argument '{name}'", self.node.target))
            .map(Some)
    }

    /// Convert a [`ScalarOrTensor`] into a [`PromotionOperand`].
    pub fn to_promotion_operand(&self, item: &ScalarOrTensor) -> PromotionOperand {
        match item {
            ScalarOrTensor::Tensor(v) => PromotionOperand::Tensor {
                dtype: self.builder.dtype(*v),
                is_zero_dim: self.builder.is_zero_dim(*v),
                is_complex: self.builder.is_complex(*v),
            },
            ScalarOrTensor::Bool(_) => PromotionOperand::Scalar(ScalarCategory::Bool),
            ScalarOrTensor::Int(_) => PromotionOperand::Scalar(ScalarCategory::Int),
            ScalarOrTensor::Float(_) => PromotionOperand::Scalar(ScalarCategory::Float),
            ScalarOrTensor::Complex(_, _) => PromotionOperand::Scalar(ScalarCategory::Complex),
        }
    }

    /// Materialize a [`ScalarOrTensor`] into a [`ValueId`] of `target_dtype`.
    pub fn materialize_as(
        &mut self,
        item: &ScalarOrTensor,
        target_dtype: DataType,
    ) -> Result<ValueId> {
        match item {
            ScalarOrTensor::Tensor(v) => Ok(self.builder.cast(*v, target_dtype)),
            ScalarOrTensor::Bool(b) => self.builder.const_int_scalar(i64::from(*b), target_dtype),
            ScalarOrTensor::Int(i) => self.builder.const_int_scalar(*i, target_dtype),
            ScalarOrTensor::Float(f) => self.builder.const_scalar(*f, target_dtype),
            ScalarOrTensor::Complex(r, i) => {
                let re = self.builder.const_scalar(*r, target_dtype)?;
                let im = self.builder.const_scalar(*i, target_dtype)?;
                Ok(crate::ops::complex::pack_parts(self.builder, re, im))
            }
        }
    }

    /// Promote two [`ScalarOrTensor`] operands under `kind`, returning `(lhs, rhs, result_dtype)`.
    pub fn promote_pair_values(
        &mut self,
        lhs: &ScalarOrTensor,
        rhs: &ScalarOrTensor,
        kind: PromotionKind,
    ) -> Result<(ValueId, ValueId, DataType)> {
        let ops = [
            self.to_promotion_operand(lhs),
            self.to_promotion_operand(rhs),
        ];
        let promoted = promote_operands(&ops, kind)?;
        let target = if kind == PromotionKind::AlwaysBool {
            promote_operands(&ops, PromotionKind::CommonDtype)?.result
        } else {
            promoted.result
        };
        let a = self.materialize_as(lhs, target)?;
        let b = self.materialize_as(rhs, target)?;
        Ok((a, b, promoted.result))
    }

    /// Normalize a possibly-negative axis given a known tensor rank.
    pub fn normalize_axis(&self, axis: i64, rank: usize) -> Result<i64> {
        let r = rank as i64;
        let norm = if axis < 0 { axis + r } else { axis };
        if norm < 0 || norm >= r {
            return Err(self.err(format!(
                "axis {axis} is out of bounds for tensor of rank {rank}"
            )));
        }
        Ok(norm)
    }

    /// Summarize node input operand dtypes and ranks for unsupported-op diagnostics.
    pub fn summarize_inputs(&self) -> String {
        let mut parts = Vec::new();
        for named in &self.node.inputs {
            let desc = match &named.arg {
                Argument::AsTensor(t)
                | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => {
                    if let Some(&v) = self.env.get(&t.name) {
                        let dt = self.builder.dtype(v);
                        match self.builder.rank(v) {
                            Some(r) => format!("{}:Tensor<{dt:?}, rank={r}>", named.name),
                            None => format!("{}:Tensor<{dt:?}>", named.name),
                        }
                    } else if let Some(meta) = self.fx_tensor_values.get(&t.name) {
                        format!(
                            "{}:Tensor<{:?}, rank={}>",
                            named.name,
                            meta.dtype,
                            meta.sizes.len()
                        )
                    } else {
                        format!("{}:Tensor", named.name)
                    }
                }
                Argument::AsTensors(ts) => format!("{}:Tensor[{}]", named.name, ts.len()),
                Argument::AsInt(i) => format!("{}:{i}", named.name),
                Argument::AsFloat(f) => format!("{}:{}", named.name, f.0),
                Argument::AsBool(b) => format!("{}:{b}", named.name),
                Argument::AsString(s) => format!("{}:{s:?}", named.name),
                Argument::AsNone(_) => format!("{}:None", named.name),
                Argument::AsScalarType(st) => format!("{}:{st:?}", named.name),
                _ => format!("{}:arg", named.name),
            };
            parts.push(desc);
        }
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(", ")
        }
    }
}

fn collect_arg_uses(arg: &Argument, uses: &mut HashSet<String>) {
    match arg {
        Argument::AsTensor(t) | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => {
            uses.insert(t.name.clone());
        }
        Argument::AsTensors(list) => {
            for t in list {
                uses.insert(t.name.clone());
            }
        }
        Argument::AsOptionalTensors(list) => {
            for item in list {
                if let OptionalTensorArgument::AsTensor(t) = item {
                    uses.insert(t.name.clone());
                }
            }
        }
        Argument::AsNestedTensors(groups) => {
            for list in groups {
                for t in list {
                    uses.insert(t.name.clone());
                }
            }
        }
        Argument::AsSymInt(SymIntArgument::AsName(name))
        | Argument::AsSymFloat(SymFloatArgument::AsName(name))
        | Argument::AsSymBool(SymBoolArgument::AsName(name)) => {
            uses.insert(name.clone());
        }
        Argument::AsSymInts(list) => {
            for item in list {
                if let SymIntArgument::AsName(name) = item {
                    uses.insert(name.clone());
                }
            }
        }
        Argument::AsSymFloats(list) => {
            for item in list {
                if let SymFloatArgument::AsName(name) = item {
                    uses.insert(name.clone());
                }
            }
        }
        Argument::AsSymBools(list) => {
            for item in list {
                if let SymBoolArgument::AsName(name) = item {
                    uses.insert(name.clone());
                }
            }
        }
        Argument::AsStringToArgument(map) => {
            for v in map.values() {
                collect_arg_uses(v, uses);
            }
        }
        Argument::AsGraph(g) => {
            for node in &g.graph.nodes {
                if !is_stripped_node(&node.target) {
                    for inp in &node.inputs {
                        collect_arg_uses(&inp.arg, uses);
                    }
                }
            }
            for out in &g.graph.outputs {
                collect_arg_uses(out, uses);
            }
        }
        _ => {}
    }
}

fn collect_live_fx_values(fx_graph: &FxGraph, prepared: &PreparedSignature) -> HashSet<String> {
    let mut live = HashSet::new();
    for node in &fx_graph.nodes {
        if is_stripped_node(&node.target) {
            continue;
        }
        for inp in &node.inputs {
            collect_arg_uses(&inp.arg, &mut live);
        }
    }
    for out in &fx_graph.outputs {
        collect_arg_uses(out, &mut live);
    }
    for out in &prepared.pending_user_outputs {
        if let crate::signature::PendingUserOutputSource::Ssa(name) = &out.source {
            live.insert(name.clone());
        }
    }
    for st in &prepared.pending_state_outputs {
        live.insert(st.fx_output_name.clone());
    }
    live
}

/// Lower every node in `fx_graph` onto `builder`, collecting ALL unsupported operators across the
/// entire graph into one diagnostic error if any are encountered.
pub(crate) fn lower_fx_graph(
    builder: &mut IrBuilder<'_>,
    prepared: &mut PreparedSignature,
    fx_graph: &FxGraph,
) -> Result<()> {
    // Mark complex inputs on builder.
    for name in &prepared.complex_names {
        if let Some(&val) = prepared.env.get(name) {
            builder.mark_complex(val);
        }
    }

    let live_fx_values = collect_live_fx_values(fx_graph, prepared);
    let mut unsupported: Vec<UnsupportedOp> = Vec::new();
    let mut seen_unsupported_keys: HashSet<(String, String)> = HashSet::new();

    for (idx, fx_node) in fx_graph.nodes.iter().enumerate() {
        if is_stripped_node(&fx_node.target) {
            continue;
        }
        let target = canonical_target(&fx_node.target).to_string();
        let node_label = fx_node
            .name
            .clone()
            .unwrap_or_else(|| format!("node_{idx}_{target}"));

        // If we already found unsupported ops earlier, only collect remaining unsupported targets
        // so we report the complete inventory without failing on missing downstream SSA values.
        if !unsupported.is_empty() {
            if !is_supported_target(&target) {
                let ctx = LoweringCtx {
                    builder,
                    env: &mut prepared.env,
                    constant_inputs: &prepared.constant_inputs,
                    static_symints: &prepared.static_symints,
                    fx_tensor_values: &fx_graph.tensor_values,
                    live_fx_values: &live_fx_values,
                    node: fx_node,
                    canonical_target: target.clone(),
                    node_label: node_label.clone(),
                };
                let summary = ctx.summarize_inputs();
                if seen_unsupported_keys.insert((fx_node.target.clone(), summary.clone())) {
                    unsupported.push(UnsupportedOp {
                        target: fx_node.target.clone(),
                        node_name: fx_node.name.clone(),
                        input_summary: summary,
                    });
                }
            }
            continue;
        }

        let mut ctx = LoweringCtx {
            builder,
            env: &mut prepared.env,
            constant_inputs: &prepared.constant_inputs,
            static_symints: &prepared.static_symints,
            fx_tensor_values: &fx_graph.tensor_values,
            live_fx_values: &live_fx_values,
            node: fx_node,
            canonical_target: target.clone(),
            node_label,
        };

        match dispatch_node(&mut ctx) {
            DispatchOutcome::Lowered(outputs) => {
                bind_node_outputs(
                    ctx.builder,
                    ctx.env,
                    fx_node,
                    &outputs,
                    &fx_graph.tensor_values,
                    &live_fx_values,
                )?;
            }
            DispatchOutcome::Error(err) => return Err(err),
            DispatchOutcome::Unsupported => {
                let summary = ctx.summarize_inputs();
                seen_unsupported_keys.insert((fx_node.target.clone(), summary.clone()));
                unsupported.push(UnsupportedOp {
                    target: fx_node.target.clone(),
                    node_name: fx_node.name.clone(),
                    input_summary: summary,
                });
            }
        }
    }

    if !unsupported.is_empty() {
        return Err(ImportError::UnsupportedOps(unsupported));
    }
    Ok(())
}

pub enum DispatchOutcome {
    Lowered(Vec<ValueId>),
    Unsupported,
    Error(ImportError),
}

impl From<Result<ValueId>> for DispatchOutcome {
    fn from(res: Result<ValueId>) -> Self {
        match res {
            Ok(v) => Self::Lowered(vec![v]),
            Err(e) => Self::Error(e),
        }
    }
}

impl From<Result<Vec<ValueId>>> for DispatchOutcome {
    fn from(res: Result<Vec<ValueId>>) -> Self {
        match res {
            Ok(vs) => Self::Lowered(vs),
            Err(e) => Self::Error(e),
        }
    }
}

fn node_has_complex_input(ctx: &LoweringCtx<'_, '_>) -> bool {
    for named in &ctx.node.inputs {
        match &named.arg {
            Argument::AsTensor(t)
            | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => {
                if ctx
                    .env
                    .get(&t.name)
                    .is_some_and(|&v| ctx.builder.is_complex(v))
                {
                    return true;
                }
            }
            Argument::AsTensors(list) => {
                if list.iter().any(|t| {
                    ctx.env
                        .get(&t.name)
                        .is_some_and(|&v| ctx.builder.is_complex(v))
                }) {
                    return true;
                }
            }
            Argument::AsOptionalTensors(list)
                if list.iter().any(|opt| match opt {
                    OptionalTensorArgument::AsTensor(t) => ctx
                        .env
                        .get(&t.name)
                        .is_some_and(|&v| ctx.builder.is_complex(v)),
                    OptionalTensorArgument::AsNone(_) => false,
                }) =>
            {
                return true;
            }
            Argument::AsComplex(_) => return true,
            _ => {}
        }
    }
    false
}

pub(crate) fn dispatch_node(ctx: &mut LoweringCtx<'_, '_>) -> DispatchOutcome {
    let target = ctx.canonical_target.clone();
    if let Some(out) = symbolic::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = hop::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = fft::try_lower(ctx, &target) {
        return out;
    }
    if node_has_complex_input(ctx) {
        if target == "aten.full.default"
            && let Some(out) = factories::try_lower(ctx, &target)
        {
            return out;
        }
        if let Some(out) = linalg::try_lower(ctx, &target) {
            return out;
        }
        if matches!(
            target.as_str(),
            "aten.linalg_matrix_norm.default" | "aten.linalg_matrix_norm.str_ord"
        ) && let Some(out) = linalg_std::try_lower(ctx, &target)
        {
            return out;
        }
        if let Some(out) = complex::try_lower(ctx, &target, true) {
            return out;
        }
        if !is_supported_target(&target) {
            return DispatchOutcome::Unsupported;
        }
        return DispatchOutcome::Error(ctx.err(format!(
            "complex tensor lowering for '{target}' is not supported; \
             convert complex operands explicitly via `torch.view_as_real` before this op"
        )));
    }
    if complex::is_always_complex_target(&target)
        && let Some(out) = complex::try_lower(ctx, &target, false)
    {
        return out;
    }
    if let Some(out) = special::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = linalg::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = linalg_std::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = symops::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = prims::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = factories::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = embedding::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = sequences::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = quantized::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = vision::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = recurrent::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = normalization::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = nn::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = residual::try_lower(ctx, &target) {
        return out;
    }
    if let Some(out) = core::try_lower(ctx, &target) {
        return out;
    }
    DispatchOutcome::Unsupported
}

fn is_supported_target(target: &str) -> bool {
    symbolic::supports(target)
        || hop::supports(target)
        || fft::supports(target)
        || complex::is_always_complex_target(target)
        || special::supports(target)
        || linalg::supports(target)
        || linalg_std::supports(target)
        || symops::supports(target)
        || prims::supports(target)
        || factories::supports(target)
        || embedding::supports(target)
        || sequences::supports(target)
        || quantized::supports(target)
        || vision::supports(target)
        || recurrent::supports(target)
        || normalization::supports(target)
        || nn::supports(target)
        || residual::supports(target)
        || core::supports(target)
}

pub(crate) fn bind_node_outputs(
    builder: &mut IrBuilder<'_>,
    env: &mut HashMap<String, ValueId>,
    fx_node: &FxNode,
    produced: &[ValueId],
    fx_tensor_values: &BTreeMap<String, TensorMeta>,
    live_fx_values: &HashSet<String>,
) -> Result<()> {
    // Handle single `AsTensors` output (e.g., `split`, `chunk`, `unbind`).
    if fx_node.outputs.len() == 1
        && let Argument::AsTensors(list) = &fx_node.outputs[0]
    {
        if list.len() != produced.len() {
            return Err(ImportError::Lowering {
                node: fx_node.name.clone().unwrap_or_default(),
                target: fx_node.target.clone(),
                detail: format!(
                    "expected {} tensor outputs, lowering produced {}",
                    list.len(),
                    produced.len()
                ),
            });
        }
        for (targ, &val) in list.iter().zip(produced.iter()) {
            stamp_fx_meta(builder, val, &targ.name, fx_tensor_values)?;
            env.insert(targ.name.clone(), val);
        }
        return Ok(());
    }

    for (idx, out_arg) in fx_node.outputs.iter().enumerate() {
        match out_arg {
            Argument::AsNone(_) | Argument::AsOptionalTensor(OptionalTensorArgument::AsNone(_)) => {
                // Unused optional output slot (e.g. native_layer_norm mean/rstd).
            }
            Argument::AsTensor(t)
            | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => {
                let Some(&val) = produced.get(idx) else {
                    if !live_fx_values.contains(&t.name) {
                        // Dead named tuple output (e.g. flash attention unused slots) — safe to skip.
                        continue;
                    }
                    return Err(ImportError::Lowering {
                        node: fx_node.name.clone().unwrap_or_default(),
                        target: fx_node.target.clone(),
                        detail: format!(
                            "live output slot {idx} ('{}') missing; lowering produced only {} value(s)",
                            t.name,
                            produced.len()
                        ),
                    });
                };
                stamp_fx_meta(builder, val, &t.name, fx_tensor_values)?;
                env.insert(t.name.clone(), val);
            }
            Argument::AsSymInt(SymIntArgument::AsName(name))
            | Argument::AsSymFloat(SymFloatArgument::AsName(name))
            | Argument::AsSymBool(SymBoolArgument::AsName(name)) => {
                if let Some(&val) = produced.get(idx) {
                    env.insert(name.clone(), val);
                } else if live_fx_values.contains(name) {
                    return Err(ImportError::Lowering {
                        node: fx_node.name.clone().unwrap_or_default(),
                        target: fx_node.target.clone(),
                        detail: format!(
                            "live symbolic output slot {idx} ('{name}') missing; lowering produced only {} value(s)",
                            produced.len()
                        ),
                    });
                }
            }
            _ => {}
        }
    }

    Ok(())
}

fn is_distinct_keyword_arg(name: &str) -> bool {
    matches!(
        name,
        "dtype"
            | "layout"
            | "device"
            | "pin_memory"
            | "memory_format"
            | "requires_grad"
            | "out"
            | "approximate"
            | "keepdim"
            | "scale"
            | "enable_gqa"
            | "is_causal"
            | "dropout_p"
            | "alpha"
            | "beta"
            | "rounding_mode"
            | "reduction"
            | "ignore_index"
            | "align_corners"
            | "eps"
            | "momentum"
            | "training"
            | "non_blocking"
            | "driver"
            | "hermitian"
            | "atol"
            | "rtol"
            | "rcond"
            | "check_errors"
            | "upper"
            | "left"
            | "unitriangular"
            | "adjoint"
            | "pivot"
            | "compute_uv"
            | "compute_v"
            | "full_matrices"
            | "copy"
    )
}

fn stamp_fx_meta(
    builder: &mut IrBuilder<'_>,
    val: ValueId,
    fx_name: &str,
    fx_tensor_values: &BTreeMap<String, TensorMeta>,
) -> Result<()> {
    if builder.is_sequence(val) {
        return Ok(());
    }
    if let Some(meta) = fx_tensor_values.get(fx_name) {
        let (dt, shape, is_complex) =
            tensor_meta_to_ir(builder.graph, meta, &format!("node output '{fx_name}'"))?;
        builder.set_value_meta(val, dt, shape);
        if is_complex {
            builder.mark_complex(val);
        }
    }
    Ok(())
}
