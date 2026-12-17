//! Native row selection with the ggml indices-only wire contract.

use crate::{Attribute, DataType, Graph, Node, RUNTIME_DOMAIN};

pub const TOP_K: &str = "TopK";
pub const ARG_SORT: &str = "ArgSort";

pub struct Selection {
    pub descending: bool,
    k: Option<usize>,
}

impl Selection {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        match node.op_type.as_str() {
            TOP_K => {
                let k = node
                    .attr("k")
                    .and_then(Attribute::as_int)
                    .and_then(|k| usize::try_from(k).ok())
                    .filter(|_| node.attributes.len() == 1)
                    .ok_or("TopK requires a nonnegative integer k and no other attributes")?;
                Ok(Self {
                    descending: true,
                    k: Some(k),
                })
            }
            ARG_SORT => {
                let order = node
                    .attr("order")
                    .and_then(Attribute::as_int)
                    .filter(|_| node.attributes.len() == 1);
                let descending =
                    match order {
                        Some(0) => false,
                        Some(1) => true,
                        _ => return Err(
                            "ArgSort requires integer order 0 for ascending or 1 for descending"
                                .into(),
                        ),
                    };
                Ok(Self {
                    descending,
                    k: None,
                })
            }
            _ => Err("use the ggml TopK or ArgSort operator".into()),
        }
    }

    pub fn output_shape(&self, dtype: DataType, dims: &[usize]) -> Result<Vec<usize>, String> {
        if dtype != DataType::Float32 {
            return Err("row selection requires FLOAT input".into());
        }
        let mut output = super::arithmetic::validate_shape(dims.to_vec(), "row selection input")?;
        let width = &mut output[dims.len() - 1];
        if let Some(k) = self.k {
            if k > *width {
                return Err(format!(
                    "TopK k {k} exceeds row width {width}; choose k in 0..={width}"
                ));
            }
            *width = k;
        }
        Ok(output)
    }
}

pub(super) fn lower(graph: &Graph, node: &Node) -> Result<Node, String> {
    let ([Some(x)], [Some(y)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err(format!("provide {} one input and one output", node.op_type));
    };
    let spec = Selection::from_node(node)?;
    let shape = super::arithmetic::shape(graph, *x, "row selection input")?;
    let shape = spec.output_shape(graph.value(*x).dtype(), &shape)?;
    super::arithmetic::validate_output(graph, *y, &node.op_type, DataType::Int32, &shape)?;
    let mut lowered = node.clone();
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.version = Some(1);
    Ok(lowered)
}
