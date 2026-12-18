//! Attribute and positional input contracts for packed contrib SSM operators.
use crate::{DataType, Node, causal_conv_with_state::Dilation};

pub const VARLEN_CONV: &str = "VarlenCausalConvWithState";
pub const GATED_DELTA: &str = "GatedDeltaNet";

pub fn matches(node: &Node, opset: u64, operation: &str) -> bool {
    node.domain == "com.microsoft" && opset >= 1 && node.op_type == operation
}

fn int(node: &Node, name: &str, default: i64) -> Result<i64, String> {
    node.attr(name).map_or(Ok(default), |a| {
        a.as_int().ok_or_else(|| format!("{name} must be INT"))
    })
}

fn string<'a>(node: &'a Node, name: &str, default: &'a str) -> Result<&'a str, String> {
    node.attr(name).map_or(Ok(default), |a| {
        a.as_str().ok_or_else(|| format!("{name} must be STRING"))
    })
}

fn flag(node: &Node, name: &str) -> Result<bool, String> {
    match int(node, name, 0)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(format!("{name} must be 0 or 1")),
    }
}

pub fn activation_storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 => Some(1),
        DataType::BFloat16 => Some(2),
        _ => None,
    }
}

fn capacity(node: &Node) -> Result<usize, String> {
    usize::try_from(int(node, "state_update_capacity", 0)?)
        .ok()
        .filter(|&n| n <= 8)
        .ok_or_else(|| "state_update_capacity must be in [0,8]".into())
}

fn only_attributes(node: &Node, names: &[&str]) -> Result<(), String> {
    if let Some(name) = node
        .attributes
        .keys()
        .find(|name| !names.contains(&name.as_str()))
    {
        return Err(format!("unsupported attribute {name}"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct VarlenConv {
    pub dilation: Dilation,
    pub capacity: usize,
    pub bias: bool,
    pub silu: bool,
}

impl VarlenConv {
    pub fn parse(node: &Node) -> Result<Self, String> {
        only_attributes(node, &["dilation", "activation", "state_update_capacity"])?;
        let capacity = capacity(node)?;
        let capture = capacity != 0;
        let inputs = node.inputs.as_slice();
        let outputs = node.outputs.as_slice();
        if !matches!(inputs, [Some(_), Some(_), Some(_), _, Some(_), ..])
            || inputs.len() != 5 + usize::from(capture)
            || outputs.len() != 2 + usize::from(capture)
            || outputs.iter().any(Option::is_none)
            || (capture && inputs[5].is_none())
        {
            return Err("expected x, weight, offsets, optional bias and initial_state; capture also requires counts and a third output".into());
        }
        let silu = match string(node, "activation", "none")? {
            "none" => false,
            "silu" | "swish" => true,
            _ => return Err("activation must be none, silu or swish".into()),
        };
        let dilation = int(node, "dilation", 1)?;
        if dilation > i64::from(i32::MAX) {
            return Err("dilation exceeds GPU INT32 indexing".into());
        }
        Ok(Self {
            dilation: Dilation::from_value(dilation)?,
            capacity,
            bias: inputs[3].is_some(),
            silu,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GatedDelta {
    pub capacity: usize,
    pub state_output: bool,
    pub decay: bool,
    pub beta: bool,
    pub retrieve: bool,
    pub softplus: bool,
    pub sigmoid: bool,
    pub norm: bool,
    pub active: bool,
    pub scale: f32,
}

impl GatedDelta {
    pub fn parse(node: &Node) -> Result<Self, String> {
        only_attributes(
            node,
            &[
                "update_rule",
                "gate_activation",
                "beta_activation",
                "qk_l2_norm",
                "scale",
                "state_update_capacity",
            ],
        )?;
        let capacity = capacity(node)?;
        let input = |slot| node.inputs.get(slot).is_some_and(Option::is_some);
        let output = |slot| node.outputs.get(slot).is_some_and(Option::is_some);
        let capture = capacity > 0;
        if !input(0)
            || input(1)
            || input(2)
            || !input(3)
            || !input(6)
            || !output(0)
            || !((7..=11).contains(&node.inputs.len()) && (1..=3).contains(&node.outputs.len()))
            || capture != input(9)
            || capture != output(2)
            || (!capture && input(10))
        {
            return Err("expected packed QKV, offsets and initial_state; capture requires counts and capsule output".into());
        }
        let (gate_rule, retrieve) = match string(node, "update_rule", "gated_delta")? {
            "linear" => (false, false),
            "gated" => (true, false),
            "delta" => (false, true),
            "gated_delta" => (true, true),
            _ => return Err("update_rule must be linear, gated, delta or gated_delta".into()),
        };
        let softplus = match string(node, "gate_activation", "none")? {
            "none" => false,
            "softplus" | "qwen" => true,
            _ => return Err("gate_activation must be none, softplus or qwen".into()),
        };
        let sigmoid = match string(node, "beta_activation", "none")? {
            "none" => false,
            "sigmoid" => true,
            _ => return Err("beta_activation must be none or sigmoid".into()),
        };
        let decay = gate_rule && input(4);
        if softplus && input(4) && (!input(7) || !input(8)) {
            return Err("softplus gate requires A_log and dt_bias".into());
        }
        let scale = node.attr("scale").map_or(Ok(0.0), |a| {
            a.as_float()
                .filter(|x| x.is_finite())
                .ok_or("scale must be a finite FLOAT")
        })?;
        Ok(Self {
            capacity,
            state_output: output(1),
            decay,
            beta: input(5),
            retrieve,
            softplus,
            sigmoid,
            norm: flag(node, "qk_l2_norm")?,
            active: input(10),
            scale,
        })
    }

    pub fn head_geometry(
        self,
        packed: usize,
        h: usize,
        v: usize,
        k: usize,
    ) -> Option<(usize, usize)> {
        if h == 0 || v == 0 || k == 0 || k > 256 {
            return None;
        }
        let value_width = h.checked_mul(v)?;
        let qk = packed.checked_sub(value_width)?;
        let heads = qk.checked_div(k * 2)?;
        if heads == 0 || !qk.is_multiple_of(k * 2) || !h.is_multiple_of(heads) {
            return None;
        }
        let capsule = h
            .checked_add(qk / 2)?
            .checked_add(value_width)?
            .checked_mul(self.capacity)?;
        Some((heads, capsule))
    }
}
