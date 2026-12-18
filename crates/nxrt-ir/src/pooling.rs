use crate::{DataType, Node, is_default_domain};

/// Validate the ONNX version boundary for window-pooling element types.
pub fn validate_dtype_at_opset(
    node: &Node,
    opset: u64,
    input_dtypes: &[DataType],
) -> Result<(), String> {
    if is_default_domain(&node.domain)
        && matches!(node.op_type.as_str(), "AveragePool" | "MaxPool")
        && input_dtypes.first() == Some(&DataType::BFloat16)
        && opset < 22
    {
        return Err(format!(
            "{} bfloat16 requires ONNX opset 22 or later; got opset {opset}",
            node.op_type
        ));
    }
    Ok(())
}

/// A two-dimensional window with explicit padding and floor-mode output geometry.
#[derive(Clone, Copy, Debug)]
pub struct Window2d {
    pub kernel: [i32; 2],
    pub strides: [i32; 2],
    pub pads: [i32; 4],
    pub include_pad: bool,
    pub max: bool,
    pub lp_power: Option<i32>,
}

impl Window2d {
    pub fn parse(node: &Node) -> Result<Self, &'static str> {
        let max = match node.op_type.as_str() {
            "AveragePool" | "LpPool" => false,
            "MaxPool" => true,
            _ => return Err("expected AveragePool, MaxPool, or LpPool"),
        };
        let mut kernel = None;
        let mut strides = [1, 1];
        let mut pads = [0; 4];
        let mut include_pad = false;
        let mut lp_power = (node.op_type == "LpPool").then_some(2);
        for (name, attr) in &node.attributes {
            match name.as_str() {
                "kernel_shape" => kernel = positive_pool_values(attr, 1),
                "strides" => {
                    strides = positive_pool_values(attr, 1).ok_or("invalid Pool strides")?
                }
                "pads" => pads = positive_pool_values(attr, 0).ok_or("invalid Pool pads")?,
                "auto_pad" if matches!(attr.as_str(), Some("NOTSET" | "VALID")) => {}
                "dilations" if attr.as_ints() == Some(&[1, 1]) => {}
                "ceil_mode" if attr.as_int() == Some(0) => {}
                "storage_order" if max && attr.as_int() == Some(0) => {}
                "p" if lp_power.is_some() => {
                    lp_power = Some(
                        attr.as_int()
                            .and_then(|p| i32::try_from(p).ok())
                            .filter(|&p| p > 0)
                            .ok_or("LpPool requires positive i32 p")?,
                    );
                }
                "count_include_pad" if !max && lp_power.is_none() => {
                    include_pad = match attr.as_int() {
                        Some(0) => false,
                        Some(1) => true,
                        _ => return Err("Pool count_include_pad must be zero or one"),
                    }
                }
                _ => return Err("requires explicit floor-mode padding and unit dilation"),
            }
        }
        if node.attr("auto_pad").and_then(crate::Attribute::as_str) == Some("VALID")
            && pads != [0; 4]
        {
            return Err("VALID pooling requires zero explicit pads");
        }
        Ok(Self {
            kernel: kernel.ok_or("Pool requires a positive two-dimensional kernel_shape")?,
            strides,
            pads,
            include_pad,
            max,
            lp_power,
        })
    }

    pub fn output_shape(self, shape: &[usize]) -> Result<[usize; 4], &'static str> {
        let [n, c, height, width] = *shape else {
            return Err("Pool requires an NCHW rank-four input");
        };
        let mut output = [n, c, 0, 0];
        for (axis, extent) in [height, width].into_iter().enumerate() {
            let padded = extent
                .checked_add(self.pads[axis] as usize)
                .and_then(|value| value.checked_add(self.pads[axis + 2] as usize))
                .ok_or("Pool padded input extent overflows usize")?;
            let Some(numerator) = padded.checked_sub(self.kernel[axis] as usize) else {
                continue;
            };
            output[axis + 2] = numerator / self.strides[axis] as usize + 1;
        }
        Ok(output)
    }
}

fn positive_pool_values<const N: usize>(attr: &crate::Attribute, minimum: i32) -> Option<[i32; N]> {
    let input: &[i64; N] = attr.as_ints()?.try_into().ok()?;
    let mut output = [0; N];
    for (dst, &src) in output.iter_mut().zip(input) {
        *dst = i32::try_from(src).ok()?;
        if *dst < minimum {
            return None;
        }
    }
    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NodeId;

    #[test]
    fn bfloat16_window_pooling_starts_at_opset_22() {
        for op_type in ["AveragePool", "MaxPool"] {
            let node = Node::new(NodeId(0), op_type, vec![], vec![]);
            let reason = validate_dtype_at_opset(&node, 21, &[DataType::BFloat16]).unwrap_err();
            assert!(reason.contains("requires ONNX opset 22"), "{reason}");
            assert!(validate_dtype_at_opset(&node, 22, &[DataType::BFloat16]).is_ok());
            assert!(validate_dtype_at_opset(&node, 21, &[DataType::Float32]).is_ok());
        }
    }

    #[test]
    fn explicit_window_uses_floor_geometry_and_rejects_ceil_mode() {
        let mut node = Node::new(NodeId(0), "AveragePool", vec![], vec![]);
        node.attributes
            .insert("kernel_shape".into(), crate::Attribute::Ints(vec![2, 2]));
        node.attributes
            .insert("strides".into(), crate::Attribute::Ints(vec![2, 2]));
        node.attributes
            .insert("pads".into(), crate::Attribute::Ints(vec![1, 1, 0, 0]));
        let spec = Window2d::parse(&node).unwrap();
        assert_eq!(spec.output_shape(&[1, 2, 3, 3]).unwrap(), [1, 2, 2, 2]);
        assert!(spec.output_shape(&[1, 2, 3]).is_err());
        node.attributes
            .insert("ceil_mode".into(), crate::Attribute::Int(1));
        assert!(Window2d::parse(&node).is_err());
    }
}
