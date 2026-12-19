//! In-process specialization for batch-one FP32 graphs with explicit FP16 compute.
//! Logical shapes stay in IR. Long vectors are tiled only at the IOSurface boundary.
use super::{error, lower};
use ane::{DataType::Float32, Graph as Builder, Tensor};
use half::f16;
use nxrt_ir::{DataType, Graph, Node, TensorData, ValueId, WeightRef};
use std::collections::{HashMap, HashSet};

mod regions;
use regions::Region;
#[cfg(test)]
mod tests;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) fn dims(g: &Graph, id: ValueId) -> nxrt_ep_api::Result<Vec<usize>> {
    let shape = g
        .value(id)
        .tensor_shape()
        .ok_or_else(|| error(format!("missing shape for {id:?}; run shape inference")))?;
    let shape = shape.iter().enumerate().map(|(i,d)| {
        d.as_static()
            .or((i==0).then_some(1))
            .filter(|&n|n>0&&n<=i32::MAX as usize)
            .ok_or_else(|| {
                error(format!("expected positive static extent at {id:?} axis {i}; only leading batch may be symbolic"))
            })
    }).collect::<nxrt_ep_api::Result<Vec<_>>>()?;
    if nxrt_ir::checked_numel(&shape).is_none_or(|n| n > isize::MAX as usize / 4) {
        return Err(error(format!(
            "FP32 shape {shape:?} exceeds addressable storage"
        )));
    }
    Ok(shape)
}
fn input(n: &Node, i: usize) -> Result<ValueId> {
    n.inputs()
        .get(i)
        .copied()
        .flatten()
        .ok_or_else(|| format!("{} requires input {i}", n.op_type).into())
}
fn producer<'a>(g: &'a Graph, id: ValueId, op: &str) -> Result<&'a Node> {
    let n = g
        .value(id)
        .producer()
        .map(|i| g.node(i))
        .filter(|n| n.op_type == op && n.domain().is_empty())
        .ok_or_else(|| format!("expected standard {op} producing {id:?}"))?;
    Ok(n)
}
fn constant(g: &Graph, id: ValueId, dtype: DataType) -> Result<&TensorData> {
    if g.is_constant_initializer(id)
        && let Some(WeightRef::Inline(w)) = g.initializer(id)
        && w.dtype == dtype
        && w.dims == dims(g, id)?
        && w.checked_expected_bytes() == Some(w.data.len())
    {
        return Ok(w);
    }
    Err(format!(
        "resolve {id:?} to an immutable inline {dtype:?} initializer with matching dimensions"
    )
    .into())
}
fn ints(g: &Graph, id: ValueId) -> Result<Vec<i64>> {
    let w = constant(g, id, DataType::Int64)?;
    if w.dims.len() > 1 || w.data.len() > 8 * 8 {
        return Err("expected scalar or short INT64 metadata for rank <=4".into());
    }
    Ok(w.data
        .chunks_exact(8)
        .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
        .collect())
}
fn floats(g: &Graph, id: ValueId) -> Result<&[f32]> {
    let w = constant(g, id, DataType::Float32)?;
    bytemuck::try_cast_slice(&w.data).map_err(|_| "expected aligned inline FP32 data".into())
}
fn reshape(b: &Builder, x: &Tensor, dims: &[usize]) -> Result<Tensor> {
    Ok(match *dims {
        [a] => b.reshape(x, [a])?,
        [a, c] => b.reshape(x, [a, c])?,
        [a, c, d] => b.reshape(x, [a, c, d])?,
        [a, c, d, e] => b.reshape(x, [a, c, d, e])?,
        _ => {
            return Err(
                format!("cannot represent {dims:?} as an ANE tensor; use rank 1..4").into(),
            );
        }
    })
}
fn embed(b: &Builder, dims: &[usize], data: impl Iterator<Item = f32>) -> Result<Tensor> {
    let elements = nxrt_ir::checked_numel(dims).ok_or("ANE weight size overflow")?;
    let mut packed = Vec::new();
    packed.try_reserve_exact(elements)?;
    packed.extend(data.map(f16::from_f32));
    let data = packed;
    if data.iter().any(|x| !x.is_finite()) {
        return Err(format!("weight {dims:?} outside finite FP16 range").into());
    }
    Ok(lower::source(
        b,
        if dims.is_empty() { &[1] } else { dims },
        Some(bytemuck::cast_slice(&data)),
    )?)
}
fn scalar(b: &Builder, x: f32) -> Result<Tensor> {
    embed(b, &[1], std::iter::once(x))
}
fn project(
    b: &Builder,
    x: &Tensor,
    w: &[f32],
    width: usize,
    start: usize,
    end: usize,
) -> Result<Tensor> {
    let k = *x
        .shape()
        .last()
        .ok_or("projection requires a channel axis")?;
    if k.checked_mul(width) != Some(w.len()) || end > width || start >= end {
        return Err("projection does not match matrix dimensions".into());
    }
    let weights = embed(
        b,
        &[end - start, k],
        (start..end).flat_map(|j| (0..k).map(move |i| w[i * width + j])),
    )?;
    Ok(b.linear(x, &weights, None)?)
}

fn logistic(b: &Builder, x: &Tensor) -> Result<Tensor> {
    // The direct ANE sigmoid loses accuracy through repeated gated blocks.
    // Use sigmoid(x) = 0.5 + 0.5*tanh(0.5*x) in reduced precision.
    Ok(b.addition(&b.scaled_tanh(x, 0.5, 0.5)?, &scalar(b, 0.5)?)?)
}
struct Compiler<'a> {
    g: &'a Graph,
    b: Builder,
    values: HashMap<ValueId, Tensor>,
}
impl Compiler<'_> {
    fn value(&mut self, id: ValueId) -> Result<Tensor> {
        if let Some(&v) = self.values.get(&id) {
            return Ok(v);
        }
        let v = embed(
            &self.b,
            &dims(self.g, id)?,
            floats(self.g, id)?.iter().copied(),
        )?;
        self.values.insert(id, v);
        Ok(v)
    }
    fn node(&mut self, n: &Node, out: ValueId) -> Result<Tensor> {
        let g = self.g;
        let id = input(n, 0)?;
        let x = self.value(id)?;
        let b = &self.b;
        let target = dims(g, out)?;
        let param = |i| ints(g, input(n, i)?);
        let op = n.op_type.as_str();
        match op {
            "Conv"
                if n.input_values()
                    .skip(1)
                    .any(|v| !g.is_constant_initializer(v)) =>
            {
                Err("Conv requires immutable weights and bias".into())
            }
            "MatMul" if g.is_constant_initializer(input(n, 1)?) => {
                let w = input(n, 1)?;
                let [_, width] = dims(g, w)?[..] else {
                    return Err("expected a matrix initializer".into());
                };
                project(b, &x, floats(g, w)?, width, 0, width)
            }
            "Pad" | "ReduceL2" => {
                Err(format!("unsupported {op} outside a framed transform").into())
            }
            "Reshape" => reshape(b, &x, &target),
            "Unsqueeze" => reshape(
                b,
                &x,
                &nxrt_ir::shape_transform::unsqueeze(x.shape(), &param(1)?, 1)?,
            ),
            "Slice"
                if param(1)? == [-1]
                    && param(2)? == [i64::MIN]
                    && param(3)? == [-1]
                    && param(4)? == [-1] =>
            {
                Ok(b.reverse(&x, &[-1])?)
            }
            "Sigmoid" => logistic(b, &x),
            "Neg" => Ok(b.multiplication(&x, &scalar(b, -1.)?)?),
            "Exp" => Ok(b.exponent(&x)?),
            "ReduceMin" | "ReduceMax" | "ReduceMean" | "ReduceSum" => {
                let mut axes = param(1)?;
                if x.shape() != dims(g, id)?
                    && axes == [1]
                    && matches!(op, "ReduceMin" | "ReduceMax")
                {
                    axes = vec![2, 3];
                }
                let t = match op {
                    "ReduceMin" => b.reduction_minimum(&x, &axes)?,
                    "ReduceMax" => b.reduction_maximum(&x, &axes)?,
                    "ReduceMean" => b.reduction_mean(&x, &axes)?,
                    _ => b.reduction_sum(&x, &axes)?,
                };
                if t.shape() == target {
                    Ok(t)
                } else {
                    reshape(b, &t, &target)
                }
            }
            _ => {
                let args = n
                    .input_values()
                    .map(|v| self.value(v))
                    .collect::<Result<Vec<_>>>()?;
                Ok(lower::op(
                    &self.b,
                    n,
                    g.effective_opset(n).unwrap_or(0),
                    &args,
                    true,
                )?)
            }
        }
    }
}

pub(super) fn plan(g: &Graph) -> nxrt_ep_api::Result<lower::Plan> {
    build(g).map_err(error)
}
fn build(g: &Graph) -> Result<lower::Plan> {
    if g.inputs().is_empty() || g.outputs().is_empty() {
        return Err("provide a graph with runtime inputs and computed outputs".into());
    }
    let order = g.topological_order()?;
    let mut live: HashSet<_> = g.outputs().iter().copied().collect();
    let mut regions = HashMap::new();
    for &id in order.iter().rev() {
        let n = g.node(id);
        let &[Some(out)] = n.outputs() else {
            return Err(format!("expected one result at {id:?}").into());
        };
        if n.input_values().next().is_none()
            || !n.domain().is_empty()
            || g.effective_opset(n) != Some(18)
            || g.value(out).dtype() != DataType::Float32
            || n.inputs().iter().any(Option::is_none)
        {
            return Err(format!(
                "{id:?} requires a standard opset 18 FP32 node with populated operands"
            )
            .into());
        }
        // Validate even reshapes bypassed by a fusion. A runtime shape
        // override must not be silently replaced by the inferred dimensions.
        if n.op_type == "Reshape" {
            let shape = nxrt_ir::shape_transform::reshape(
                &dims(g, input(n, 0)?)?,
                &ints(g, input(n, 1)?)?,
                n.attr("allowzero").and_then(|v| v.as_int()) == Some(1),
            )?;
            if shape != dims(g, out)? {
                return Err(format!("inconsistent Reshape target at {id:?}").into());
            }
        }
        if !live.contains(&out) {
            continue;
        }
        if let Some(r) =
            Region::detect(g, n).map_err(|e| format!("matching {id:?} {}: {e}", n.op_type))?
        {
            live.insert(r.source());
            regions.insert(out, r);
        } else {
            live.extend(n.input_values());
        }
    }
    let mut c = Compiler {
        g,
        b: Builder::new(),
        values: HashMap::new(),
    };
    let mut inputs = HashMap::new();
    for (slot, &id) in g.inputs().iter().enumerate() {
        if g.value(id).dtype() != DataType::Float32 {
            return Err("expected FP32 runtime inputs".into());
        }
        let t = match dims(g, id)?[..] {
            [1, n] if n > 16384 && n % 128 == 0 => {
                c.b.placeholder([1, 1, n / 128, 128], Float32)?
            }
            [a] => c.b.placeholder([a], Float32)?,
            [a, b] => c.b.placeholder([a, b], Float32)?,
            [a, b, d] => c.b.placeholder([a, b, d], Float32)?,
            [a, b, d, e] => c.b.placeholder([a, b, d, e], Float32)?,
            _ => return Err("expected rank 1..4 FP32 input".into()),
        };
        inputs.insert(t, slot);
        c.values.insert(id, t);
    }
    for id in order {
        let n = g.node(id);
        let out = n.outputs()[0].unwrap();
        if !live.contains(&out) {
            continue;
        }
        let t = if let Some(r) = regions.remove(&out) {
            c.region(r, out)
        } else {
            c.node(n, out)
        }
        .map_err(|e| format!("lowering {id:?} {}: {e}", n.op_type))?;
        let shape = dims(g, out)?;
        if t.shape() != shape
            && !(matches!(shape.as_slice(),[1,n] if *n>16384)
                && t.shape() == [1, 1, shape[1] / 128, 128])
        {
            return Err(format!(
                "{id:?} {} inferred {:?}, expected {shape:?}",
                n.op_type,
                t.shape()
            )
            .into());
        }
        c.values.insert(out, t);
    }
    let outputs = g
        .outputs()
        .iter()
        .map(|&id| {
            let &t = c.values.get(&id).ok_or("expected computed output")?;
            if g.value(id).producer().is_none() || t.shape() != dims(g, id)? {
                return Err("cannot expose a tiled output".into());
            }
            Ok(t)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(lower::Plan {
        graph: c.b,
        inputs,
        outputs,
    })
}
