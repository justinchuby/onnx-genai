//! Concrete shape contract for standard ONNX Split.

use crate::Node;

#[derive(Clone, Debug)]
pub enum Parts {
    Equal,
    NumOutputs,
    Attribute(Vec<i64>),
    Input,
}

#[derive(Clone, Debug)]
pub struct Split {
    pub axis: i64,
    pub parts: Parts,
    pub output_count: usize,
}

impl Split {
    pub fn parse(node: &Node, opset: u64) -> Result<Self, &'static str> {
        if node.op_type != "Split"
            || !node.is_default_domain()
            || !matches!(node.inputs.as_slice(), [Some(_)] | [Some(_), _])
            || node.outputs.is_empty()
            || node.outputs.iter().any(Option::is_none)
        {
            return Err(
                "Split requires one data input, an optional sizes input, and present outputs",
            );
        }
        let output_count = node.outputs.len();
        let mut axis = 0;
        let mut sizes = None;
        let mut num_outputs = false;
        for (name, value) in &node.attributes {
            match name.as_str() {
                "axis" => axis = value.as_int().ok_or("Split axis must be an integer")?,
                "split" if opset < 13 => {
                    sizes = Some(
                        value
                            .as_ints()
                            .ok_or("Split attribute must be an integer list")?
                            .to_vec(),
                    );
                }
                "num_outputs" if opset >= 18 => {
                    if value.as_int().and_then(|value| usize::try_from(value).ok())
                        != Some(output_count)
                    {
                        return Err("Split num_outputs must equal the number of outputs");
                    }
                    num_outputs = true;
                }
                _ => return Err("Split attribute is not defined for the operator revision"),
            }
        }
        let from_input = node.inputs.get(1).is_some_and(Option::is_some);
        let parts = match (from_input, sizes, num_outputs) {
            (true, None, false) if opset >= 13 => Parts::Input,
            (false, Some(sizes), false) => Parts::Attribute(sizes),
            (false, None, true) => Parts::NumOutputs,
            (false, None, false) => Parts::Equal,
            _ => {
                return Err(
                    "Split sizes input, attribute and num_outputs modes are mutually exclusive",
                );
            }
        };
        Ok(Self {
            axis,
            parts,
            output_count,
        })
    }

    pub fn plan(
        &self,
        data: &[usize],
        runtime_sizes: Option<&[i64]>,
    ) -> Result<(usize, Vec<usize>), String> {
        let axis = crate::squeeze::normalize_axes(&[self.axis], data.len())
            .map_err(|reason| format!("Split: {reason}"))?[0];
        let extent = data[axis];
        let sizes = match &self.parts {
            Parts::Input | Parts::Attribute(_) => {
                let values = match &self.parts {
                    Parts::Attribute(values) => values.as_slice(),
                    _ => runtime_sizes.ok_or("Split requires an INT64 sizes input")?,
                };
                values
                    .iter()
                    .map(|&size| {
                        usize::try_from(size)
                            .map_err(|_| format!("Split size {size} must be nonnegative"))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            Parts::Equal => {
                let chunk = extent / self.output_count;
                if !extent.is_multiple_of(self.output_count) {
                    return Err(format!(
                        "Split axis extent {extent} is not divisible by {}",
                        self.output_count
                    ));
                }
                vec![chunk; self.output_count]
            }
            Parts::NumOutputs => {
                let chunk = extent.div_ceil(self.output_count);
                let used = chunk
                    .checked_mul(self.output_count - 1)
                    .ok_or("Split chunk extent overflows usize")?;
                let remainder = extent
                    .checked_sub(used)
                    .ok_or("Split num_outputs leaves a negative final chunk")?;
                let mut sizes = vec![chunk; self.output_count];
                sizes[self.output_count - 1] = remainder;
                sizes
            }
        };
        let total = sizes
            .iter()
            .try_fold(0usize, |sum, &size| sum.checked_add(size));
        if sizes.len() != self.output_count || total != Some(extent) {
            return Err(format!(
                "Split sizes {sizes:?} must contain {} entries summing to {extent}",
                self.output_count
            ));
        }
        Ok((axis, sizes))
    }
}
