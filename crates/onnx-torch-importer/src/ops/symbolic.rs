//! Lowering for PyTorch `torch.ops.onnx_symbolic._symbolic` and `_symbolic_multi_out`
//! passthrough nodes directly into ONNX IR nodes with encoded attributes and dtypes.

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use crate::DEFAULT_IMPORT_OPSET_VERSION;
use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx};
use crate::schema::Argument;

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        "onnx_symbolic._symbolic.default"
            | "onnx_symbolic._symbolic"
            | "onnx_symbolic._symbolic_multi_out.default"
            | "onnx_symbolic._symbolic_multi_out"
    )
}

pub fn try_lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Option<DispatchOutcome> {
    if !supports(target) {
        return None;
    }
    Some(lower(ctx, target).into())
}

fn lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let is_multi = target.contains("multi_out");
    let inputs = ctx.opt_tensor_list_arg("inputs", 0)?;
    let op_type = ctx
        .opt_str_arg("op_type", 1)?
        .ok_or_else(|| ctx.err("onnx_symbolic missing required 'op_type' string"))?;

    let out_dtypes: Vec<DataType> = if is_multi {
        let codes = ctx
            .opt_ints_arg("onnx_dtypes", 2)?
            .ok_or_else(|| ctx.err("onnx_symbolic._symbolic_multi_out missing 'onnx_dtypes'"))?;
        codes
            .into_iter()
            .map(|c| {
                DataType::from_onnx(c as i32).ok_or_else(|| {
                    ctx.err(format!(
                        "onnx_symbolic unknown ONNX TensorProto DataType code {c}"
                    ))
                })
            })
            .collect::<Result<_>>()?
    } else {
        let code = ctx.int_arg("onnx_dtype", 2, None)?;
        let dt = DataType::from_onnx(code as i32).ok_or_else(|| {
            ctx.err(format!(
                "onnx_symbolic unknown ONNX TensorProto DataType code {code}"
            ))
        })?;
        vec![dt]
    };

    let attr_keys = str_list_arg(ctx, "attr_keys")?;
    let attr_types = str_list_arg(ctx, "attr_types")?;
    let attr_pos = int_pairs_arg(ctx, "attr_pos")?;
    let attr_ints = int_list_named(ctx, "attr_ints")?;
    let attr_floats = float_list_named(ctx, "attr_floats")?;
    let attr_strs = str_list_arg(ctx, "attr_strs")?;

    let raw_domain = ctx
        .find_named("domain")
        .and_then(|a| match a {
            Argument::AsString(s) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or("");
    let domain = if raw_domain == "ai.onnx" {
        ""
    } else {
        raw_domain
    };
    let version = match ctx.find_named("version") {
        None | Some(Argument::AsNone(_)) => None,
        Some(Argument::AsInt(v)) => {
            let ver = u64::try_from(*v).map_err(|_| {
                ctx.err(format!(
                    "onnx_symbolic version must be a positive integer, got {v}"
                ))
            })?;
            if ver == 0 {
                return Err(ctx.err("onnx_symbolic version must be >= 1, got 0"));
            }
            Some(ver)
        }
        Some(other) => {
            return Err(ctx.err(format!(
                "onnx_symbolic expected integer version, got {other:?}"
            )));
        }
    };

    let mut attrs: Vec<(String, Attribute)> = Vec::with_capacity(attr_keys.len());
    for ((key, ty), (start, end)) in attr_keys.into_iter().zip(attr_types).zip(attr_pos) {
        let s = start as usize;
        let e = end as usize;
        let attr = match ty.as_str() {
            "i" | "b" => {
                let v = *attr_ints.get(s).ok_or_else(|| {
                    ctx.err(format!(
                        "onnx_symbolic attr '{key}' ({ty}) index {s} out of bounds for attr_ints"
                    ))
                })?;
                Attribute::Int(v)
            }
            "f" => {
                let v = *attr_floats.get(s).ok_or_else(|| {
                    ctx.err(format!(
                        "onnx_symbolic attr '{key}' (f) index {s} out of bounds for attr_floats"
                    ))
                })?;
                Attribute::Float(v as f32)
            }
            "s" => {
                let v = attr_strs.get(s).ok_or_else(|| {
                    ctx.err(format!(
                        "onnx_symbolic attr '{key}' (s) index {s} out of bounds for attr_strs"
                    ))
                })?;
                Attribute::String(v.as_bytes().to_vec())
            }
            "is" | "bs" => {
                let slice = attr_ints.get(s..e).ok_or_else(|| {
                    ctx.err(format!(
                        "onnx_symbolic attr '{key}' ({ty}) range {s}..{e} out of bounds"
                    ))
                })?;
                Attribute::Ints(slice.to_vec())
            }
            "fs" => {
                let slice = attr_floats.get(s..e).ok_or_else(|| {
                    ctx.err(format!(
                        "onnx_symbolic attr '{key}' (fs) range {s}..{e} out of bounds"
                    ))
                })?;
                Attribute::Floats(slice.iter().map(|&f| f as f32).collect())
            }
            "ss" => {
                let slice = attr_strs.get(s..e).ok_or_else(|| {
                    ctx.err(format!(
                        "onnx_symbolic attr '{key}' (ss) range {s}..{e} out of bounds"
                    ))
                })?;
                Attribute::Strings(slice.iter().map(|x| x.as_bytes().to_vec()).collect())
            }
            other => {
                return Err(ctx.err(format!(
                    "onnx_symbolic unsupported encoded attribute type '{other}' for '{key}'"
                )));
            }
        };
        attrs.push((key, attr));
    }

    let attr_refs: Vec<(&str, Attribute)> =
        attrs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();

    if domain.is_empty() {
        // Never downgrade the graph's default-domain opset 29 import. Reject symbolic nodes that
        // request an opset newer than 29 or carry legacy attributes/schemas incompatible with 29.
        if let Some(ver) = version {
            if ver > DEFAULT_IMPORT_OPSET_VERSION {
                return Err(ctx.err(format!(
                    "onnx_symbolic node '{op_type}' requests default-domain opset {ver}, \
                     which exceeds the importer's target opset {DEFAULT_IMPORT_OPSET_VERSION}"
                )));
            }
            if let Some(reason) = default_domain_opset29_incompatibility(op_type, ver, &attrs) {
                return Err(ctx.err(format!(
                    "onnx_symbolic node '{op_type}' (opset {ver}) is incompatible with opset \
                     {DEFAULT_IMPORT_OPSET_VERSION}: {reason}; update the symbolic op to opset \
                     {DEFAULT_IMPORT_OPSET_VERSION} schema before exporting"
                )));
            }
        }
        Ok(ctx.builder.emit(op_type, inputs, &out_dtypes, attr_refs))
    } else {
        let existing = ctx.builder.graph.opset_imports().get(domain).copied();
        let ver = match (existing, version) {
            (Some(prev), Some(req)) if prev != req => {
                return Err(ctx.err(format!(
                    "onnx_symbolic node '{op_type}' requests domain '{domain}' version {req}, \
                     conflicting with existing graph import version {prev}"
                )));
            }
            (Some(prev), _) => prev,
            (None, Some(req)) => req,
            (None, None) => 1,
        };
        Ok(ctx
            .builder
            .emit_domain(domain, ver, op_type, inputs, &out_dtypes, attr_refs))
    }
}

/// Detect default-domain (`""` / `"ai.onnx"`) symbolic nodes written for an older opset whose
/// attributes or semantics are incompatible with ONNX opset 29.
fn default_domain_opset29_incompatibility(
    op_type: &str,
    version: u64,
    attrs: &[(String, Attribute)],
) -> Option<&'static str> {
    if version == DEFAULT_IMPORT_OPSET_VERSION {
        return None;
    }
    let has_attr = |name: &str| attrs.iter().any(|(k, _)| k == name);
    match op_type {
        "Upsample" => Some("`Upsample` was removed in opset 10+; use `Resize`"),
        "Scatter" => Some("`Scatter` was deprecated/replaced by `ScatterElements` in opset 11+"),
        "Squeeze" | "Unsqueeze" if has_attr("axes") => {
            Some("`axes` attribute was promoted to an input tensor in opset 13+")
        }
        "Split" if has_attr("split") => {
            Some("`split` attribute was promoted to an input tensor in opset 13+")
        }
        "ReduceSum" if has_attr("axes") => {
            Some("`axes` attribute was promoted to an input tensor in opset 13+")
        }
        "ReduceMean" | "ReduceMax" | "ReduceMin" | "ReduceProd" | "ReduceL1" | "ReduceL2"
        | "ReduceLogSum" | "ReduceLogSumExp" | "ReduceSumSquare"
            if has_attr("axes") =>
        {
            Some("`axes` attribute was promoted to an input tensor in opset 18+")
        }
        "Clip" if has_attr("min") || has_attr("max") => {
            Some("`min`/`max` attributes were promoted to input tensors in opset 11+")
        }
        "Pad" if has_attr("pads") || has_attr("value") => {
            Some("`pads`/`value` attributes were promoted to input tensors in opset 11+")
        }
        "Slice" if has_attr("starts") || has_attr("ends") || has_attr("axes") => {
            Some("`starts`/`ends`/`axes` attributes were promoted to input tensors in opset 10+")
        }
        "TopK" if has_attr("k") => {
            Some("`k` attribute was promoted to an input tensor in opset 10+")
        }
        "Dropout" if has_attr("ratio") => {
            Some("`ratio` attribute was promoted to an input tensor in opset 12+")
        }
        "BatchNormalization" if has_attr("spatial") => {
            Some("`spatial` attribute was removed in opset 9+")
        }
        "Softmax" | "LogSoftmax" | "Hardmax" if version < 13 => {
            Some("opset < 13 2-D coercion semantics differ from opset 13+ axis semantics")
        }
        "DFT" if version < 20 && has_attr("axis") => {
            Some("`axis` attribute was promoted to an input tensor in opset 20+")
        }
        _ => None,
    }
}

fn str_list_arg(ctx: &LoweringCtx<'_, '_>, name: &str) -> Result<Vec<String>> {
    match ctx.find_named(name) {
        None | Some(Argument::AsNone(_)) => Ok(Vec::new()),
        Some(Argument::AsStrings(v)) => Ok(v.clone()),
        Some(other) => Err(ctx.err(format!(
            "onnx_symbolic expected string list for '{name}', got {other:?}"
        ))),
    }
}

fn int_list_named(ctx: &LoweringCtx<'_, '_>, name: &str) -> Result<Vec<i64>> {
    match ctx.find_named(name) {
        None | Some(Argument::AsNone(_)) => Ok(Vec::new()),
        Some(Argument::AsInts(v)) => Ok(v.clone()),
        Some(other) => Err(ctx.err(format!(
            "onnx_symbolic expected int list for '{name}', got {other:?}"
        ))),
    }
}

fn float_list_named(ctx: &LoweringCtx<'_, '_>, name: &str) -> Result<Vec<f64>> {
    match ctx.find_named(name) {
        None | Some(Argument::AsNone(_)) => Ok(Vec::new()),
        Some(Argument::AsFloats(v)) => Ok(v.iter().map(|f| f.0).collect()),
        Some(Argument::AsInts(v)) => Ok(v.iter().map(|&i| i as f64).collect()),
        Some(other) => Err(ctx.err(format!(
            "onnx_symbolic expected float list for '{name}', got {other:?}"
        ))),
    }
}

fn int_pairs_arg(ctx: &LoweringCtx<'_, '_>, name: &str) -> Result<Vec<(i64, i64)>> {
    match ctx.find_named(name) {
        None | Some(Argument::AsNone(_)) => Ok(Vec::new()),
        Some(Argument::AsIntLists(lists)) => lists
            .iter()
            .map(|pair| {
                if pair.len() != 2 {
                    Err(ctx.err(format!(
                        "onnx_symbolic '{name}' entry expected [start, end], got {pair:?}"
                    )))
                } else {
                    Ok((pair[0], pair[1]))
                }
            })
            .collect(),
        Some(Argument::AsInts(flat)) if flat.len().is_multiple_of(2) => {
            Ok(flat.chunks_exact(2).map(|c| (c[0], c[1])).collect())
        }
        Some(other) => Err(ctx.err(format!(
            "onnx_symbolic expected int pair list for '{name}', got {other:?}"
        ))),
    }
}
