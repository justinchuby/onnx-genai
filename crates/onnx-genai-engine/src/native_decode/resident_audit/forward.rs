use super::{dependencies, schedule};
use crate::native_decode::NativeDecodeSession;
use anyhow::{Context, ensure};
use onnx_runtime_ep_api::{GraphKernelScope, TensorBodyOutputStorage, TensorBodyRequest};
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId};
use onnx_runtime_session::Tensor;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub(super) fn run_first_stage(
    native: &NativeDecodeSession,
    specialized: &Graph,
    bound_original: &Graph,
    fused: &Node,
    position: ValueId,
    regions: &[schedule::Region],
    token: u32,
) -> anyhow::Result<Value> {
    let [first, barrier, ..] = regions else {
        anyhow::bail!("one-token probe requires an ordinary stage before a resident barrier");
    };
    ensure!(
        !first.resident && barrier.resident,
        "ordinary stage 0 must immediately precede the first resident barrier"
    );
    let session = native.inference_session();
    let outer = session.graph();
    let original = onnx_runtime_session::plugin_shape_graph(fused)
        .context("run the first stage of an actual compiled Host partition")?;
    let reference =
        schedule::with_partition_constants(original, outer, session.initializer_store())?;
    let runtime_inputs = first.runtime_inputs(specialized);
    ensure!(
        runtime_inputs == first.runtime_inputs(&reference),
        "one-row specialization changed the ordinary stage's runtime ValueIds; retain the exact source boundary"
    );
    let inputs = first_stage_inputs(native, fused.id, &runtime_inputs, token)?;
    let ordered = runtime_inputs
        .iter()
        .map(|value| &inputs[value])
        .collect::<Vec<_>>();
    let attention = barrier
        .nodes
        .iter()
        .map(|&id| specialized.node(id))
        .find(|node| node.is_default_domain() && node.op_type == "Attention")
        .context("first resident barrier has no proved Attention reader")?;
    let capture = std::env::var_os("NXRT_RESIDENT_STAGE_CAPTURE")
        .map(|directory| {
            onnx_runtime_ep_api::abi::audit_extract_resident_append(
                bound_original,
                attention.id,
                position,
                (native.compiled_graph(), fused),
            )
            .map(|(append, sources)| (directory, append, sources))
        })
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let mut stage_outputs = first.outputs.clone();
    for source in capture.iter().flat_map(|(_, _, sources)| *sources) {
        if !runtime_inputs.contains(&source) && !stage_outputs.contains(&source) {
            ensure!(
                specialized
                    .value(source)
                    .producer
                    .is_some_and(|id| first.nodes.contains(&id)),
                "original append source {source:?} is not owned by stage zero"
            );
            stage_outputs.push(source);
        }
    }
    let run = |graph| {
        session.audit_run_host_tensor_body(
            fused.id,
            TensorBodyRequest {
                graph,
                nodes: &first.nodes,
                inputs: &runtime_inputs,
                outputs: &stage_outputs,
                initializer_resolver: None,
                execution_resources: None,
                output_storage: TensorBodyOutputStorage::CallerProvided,
                scope: GraphKernelScope::Unscoped,
            },
            &ordered,
        )
    };
    let candidate = run(specialized);
    let control = run(&reference);
    let (candidate, control) = match (candidate, control) {
        (Ok(candidate), Ok(control)) => (candidate, control),
        (candidate, control) => {
            let outcome =
                |result: Result<Vec<Tensor>, onnx_runtime_session::SessionError>| match result {
                    Ok(_) => "executed".to_owned(),
                    Err(error) => format!("{error:#}"),
                };
            let geometry: Vec<_> = runtime_inputs
                .iter()
                .zip(ordered)
                .map(|(id, tensor)| (id.0, tensor.dtype, &tensor.shape))
                .collect();
            anyhow::bail!(
                "ordinary stage 0 on pinned Host provider with input ValueIds/dtypes/shapes {geometry:?}: one-row: {}; original symbolic: {}",
                outcome(candidate),
                outcome(control)
            );
        }
    };
    let cut = |slot: usize| {
        let value = attention
            .inputs
            .get(slot)
            .copied()
            .flatten()
            .with_context(|| format!("Attention has no cut input at slot {slot}"))?;
        let index = first
            .outputs
            .iter()
            .position(|&id| id == value)
            .with_context(|| {
                format!("Attention cut {value:?} is not an output of ordinary stage 0")
            })?;
        let shape = candidate[index].shape.as_slice();
        let expected = specialized
            .value(value)
            .tensor_shape()
            .and_then(|shape| onnx_runtime_ir::as_static_shape(shape))
            .with_context(|| format!("Attention cut {value:?} lacks one-row tensor geometry"))?;
        ensure!(
            shape == expected,
            "Attention cut {value:?} returned shape {shape:?}; expected {expected:?}"
        );
        Ok::<_, anyhow::Error>((value, &candidate[index], &control[index]))
    };
    let (query_id, query, query_control) = cut(0)?;
    let (mask_id, mask, mask_control) = cut(3)?;
    let (query_exact, max_abs_error) = compare_query(query, query_control)?;
    let visible = compare_mask(mask, mask_control)?;
    let mut report = json!({
        "stage": 0, "token": token, "position": 0,
        "runtime_inputs": runtime_inputs.iter().map(|id| id.0).collect::<Vec<_>>(),
        "private_outputs": stage_outputs.iter().map(|id| id.0).collect::<Vec<_>>(),
        "reference": "original_unspecialized_stage_same_inputs_and_host_provider",
        "query": {"value": query_id.0, "shape": query.shape, "bit_exact": query_exact, "max_abs_error": max_abs_error},
        "visibility": {"value": mask_id.0, "shape": mask.shape, "bit_exact": true, "visible": visible},
        "resident_stages_run": 0,
    });
    let Some((directory, append, sources)) = capture else {
        return Ok(report);
    };
    ensure!(
        mask.try_as_host_bytes()?
            .get(1..)
            .is_some_and(|suffix| suffix.iter().all(|&lane| lane == 0)),
        "position-zero visibility exposes an uncommitted KV row; do not run the direct prefix"
    );
    let stage_values: BTreeMap<_, _> = inputs
        .iter()
        .map(|(&id, tensor)| (id, tensor))
        .chain(stage_outputs.iter().copied().zip(&candidate))
        .collect();
    let source_report = sources.map(|id| {
        let tensor = stage_values[&id];
        json!({"value": id.0, "dtype": format!("{:?}", tensor.dtype), "shape": tensor.shape})
    });
    let eager_ids = barrier.runtime_inputs(&reference);
    let uncaptured = eager_ids
        .iter()
        .copied()
        .filter(|id| !stage_values.contains_key(id))
        .collect::<Vec<_>>();
    let seeded = first_stage_inputs(native, fused.id, &uncaptured, token)?;
    let eager_inputs = eager_ids
        .iter()
        .map(|id| stage_values.get(id).copied().unwrap_or_else(|| &seeded[id]))
        .collect::<Vec<_>>();
    let eager = session
        .audit_run_host_tensor_body(
            fused.id,
            TensorBodyRequest {
                graph: &reference,
                nodes: &barrier.nodes,
                inputs: &eager_ids,
                outputs: &barrier.outputs,
                initializer_resolver: None,
                execution_resources: None,
                output_storage: TensorBodyOutputStorage::CallerProvided,
                scope: GraphKernelScope::Unscoped,
            },
            &eager_inputs,
        )
        .context("run the original Scatter/Cast/Attention barrier on exact stage-zero inputs")?;
    let output_id = attention
        .output_values()
        .next()
        .context("Attention needs one output")?;
    let output_index = barrier
        .outputs
        .iter()
        .position(|&id| id == output_id)
        .context("Attention output must be in the original barrier boundary")?;
    let output = &eager[output_index];
    ensure!(
        output.shape == query.shape
            && output
                .try_as_slice_f32()
                .context("original eager Attention output must be contiguous FP32")?
                .iter()
                .all(|lane| lane.is_finite()),
        "original eager Attention output {output_id:?} must have finite FP32 query geometry"
    );
    {
        let directory = std::path::Path::new(&directory);
        let opset = reference.effective_opset(attention);
        let scale = attention.attr("scale").and_then(Attribute::as_float);
        let cast_ok = |slot: usize| {
            let Some(value) = attention.inputs[slot] else {
                return false;
            };
            let Some(cast) = reference
                .value(value)
                .producer
                .and_then(|id| reference.try_node(id))
            else {
                return false;
            };
            cast.op_type == "Cast"
                && cast.is_default_domain()
                && cast.attributes.len() == 1
                && cast.attr("to").and_then(Attribute::as_int) == Some(1)
                && reference.value(value).tensor_dtype() == Some(DataType::Float32)
                && matches!(cast.inputs.as_slice(), [Some(present)]
                    if reference.value(*present).tensor_dtype() == Some(DataType::Float16))
        };
        ensure!(
            opset == Some(29)
                && attention.attributes.len() == 1
                && scale == Some(0.0625)
                && cast_ok(1)
                && cast_ok(2)
                && query.shape == [1, 16, 1, 256]
                && mask.shape == [1, 1, 1, 4096]
                && visible == 1,
            "capture requires original Attention {:?} opset 29 with only scale 0.0625, FP16→FP32 K/V, FP32 [1,16,1,256] Q and row-zero-only [1,1,1,4096] Bool visibility; got opset {opset:?}, attrs {:?}, Casts [{}, {}], Q {:?}, mask {:?}, visible {visible}",
            attention.id,
            attention.attributes.keys(),
            cast_ok(1),
            cast_ok(2),
            query.shape,
            mask.shape
        );
        let append = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&append))
            .context("encode the exact extracted append for isolated Device replay")?;
        std::fs::create_dir(directory).with_context(|| {
            format!(
                "create a new private resident capture directory at {}",
                directory.display()
            )
        })?;
        for (name, bytes) in [
            ("append.onnx", append.as_slice()),
            ("query.bin", query.try_as_host_bytes()?),
            ("visibility.bin", mask.try_as_host_bytes()?),
            ("key.bin", stage_values[&sources[0]].try_as_host_bytes()?),
            ("value.bin", stage_values[&sources[1]].try_as_host_bytes()?),
            ("eager.bin", output.try_as_host_bytes()?),
        ] {
            std::fs::write(directory.join(name), bytes).with_context(|| {
                format!("write resident capture {}", directory.join(name).display())
            })?;
        }
    }
    report["writer_sources"] = json!(source_report);
    report["eager_barrier"] = json!({"inputs": eager_ids.iter().map(|id| id.0).collect::<Vec<_>>(), "output": output_id.0, "shape": output.shape, "attention_opset": reference.effective_opset(attention)});
    Ok(report)
}

fn first_stage_inputs(
    native: &NativeDecodeSession,
    excluded_partition: NodeId,
    runtime_inputs: &[ValueId],
    token: u32,
) -> anyhow::Result<BTreeMap<ValueId, Tensor>> {
    let session = native.inference_session();
    let outer = session.graph();
    let captures = outer.captured_inputs_by_node();
    let mut prefix_nodes = BTreeSet::new();
    let mut roots = BTreeSet::new();
    let mut computed = Vec::new();
    for &id in runtime_inputs {
        let value = outer
            .try_value(id)
            .with_context(|| format!("stage input {id:?} has no exact outer SSA value"))?;
        if value.producer.is_some() {
            let (nodes, leaves) = dependencies(outer, &captures, id);
            prefix_nodes.extend(nodes.into_iter().map(NodeId));
            roots.extend(leaves);
            computed.push(id);
        } else {
            roots.insert(id);
        }
    }
    let mut generated: HashMap<_, _> = native
        .prepare_cpu_step_inputs(&[token], 0, 1, &[], false)?
        .into_iter()
        .collect();
    let mut tensors = BTreeMap::new();
    for &root in &roots {
        if outer.is_constant_initializer(root) {
            continue;
        }
        let name = outer.value(root).name.as_deref().with_context(|| {
            format!("stage prefix needs unnamed nonconstant outer root {root:?}")
        })?;
        ensure!(
            outer.inputs.contains(&root),
            "stage prefix root {root:?} ({name}) is not an original decoder input"
        );
        let tensor = if let Some(tensor) = generated.remove(name) {
            tensor
        } else {
            native.state_bindings.get(name).with_context(|| format!(
                "no legal one-token source for decoder input {root:?} ({name}); supply the original routed input rather than synthesizing an activation"
            ))?.seed(session, 1)?
        };
        tensors.insert(root, tensor);
    }
    if !computed.is_empty() {
        let mut prefix = outer.isolate_region(
            &prefix_nodes.into_iter().collect::<Vec<_>>(),
            &roots.iter().copied().collect::<Vec<_>>(),
            &computed,
        )?;
        let rhs: Vec<_> = roots
            .into_iter()
            .filter(|&value| !outer.is_constant_initializer(value))
            .collect();
        prefix.set_inputs(rhs);
        let supplied = prefix
            .inputs
            .iter()
            .map(|value| {
                let name = outer
                    .value(*value)
                    .name
                    .as_deref()
                    .context("outer prefix input has no declared name")?;
                Ok((name, &tensors[value]))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let result = session
            .audit_run_host_prefix(excluded_partition, prefix, &supplied)
            .context("produce actual outer predecessor values for ordinary stage 0")?;
        ensure!(
            result.len() == computed.len(),
            "outer prefix returned the wrong number of stage inputs"
        );
        tensors.extend(computed.into_iter().zip(result));
    }
    ensure!(
        runtime_inputs
            .iter()
            .all(|value| tensors.contains_key(value)),
        "ordinary stage 0 is missing one or more exact ValueId inputs"
    );
    Ok(tensors)
}

fn compare_query(candidate: &Tensor, reference: &Tensor) -> anyhow::Result<(bool, f32)> {
    let a = candidate
        .try_as_slice_f32()
        .context("candidate Q must be contiguous FP32")?;
    let b = reference
        .try_as_slice_f32()
        .context("reference Q must be contiguous FP32")?;
    ensure!(
        candidate.shape == reference.shape && !a.is_empty() && a.len() == b.len(),
        "FP32 Q shape mismatch or empty: {:?} versus {:?}",
        candidate.shape,
        reference.shape
    );
    let mut max_abs = 0f32;
    let mut exact = true;
    for (index, (&a, &b)) in a.iter().zip(b).enumerate() {
        let delta = (a - b).abs();
        ensure!(
            a.is_finite() && b.is_finite() && delta <= 1e-5 + 1e-5 * a.abs().max(b.abs()),
            "FP32 Q mismatch at element {index}: candidate {a}, reference {b}, absolute delta {delta}"
        );
        max_abs = max_abs.max(delta);
        exact &= a.to_bits() == b.to_bits();
    }
    Ok((exact, max_abs))
}

fn compare_mask(candidate: &Tensor, reference: &Tensor) -> anyhow::Result<usize> {
    ensure!(
        candidate.dtype == DataType::Bool
            && reference.dtype == DataType::Bool
            && candidate.shape == reference.shape,
        "visibility cut must be Bool with matching geometry; got {:?} {:?} versus {:?} {:?}",
        candidate.dtype,
        candidate.shape,
        reference.dtype,
        reference.shape
    );
    let a = candidate.try_as_host_bytes()?;
    let b = reference.try_as_host_bytes()?;
    ensure!(
        !a.is_empty() && a == b && a.iter().all(|byte| *byte <= 1),
        "Bool visibility differs from the original stage or is empty/noncanonical"
    );
    Ok(a.iter().filter(|&&byte| byte == 1).count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_cut_comparison_checks_numeric_error_and_exact_canonical_bool() {
        let query = Tensor::from_f32(&[2], &[0.25, 1.0]).unwrap();
        let near = Tensor::from_f32(&[2], &[0.25, 1.000_001]).unwrap();
        let far = Tensor::from_f32(&[2], &[0.25, 1.01]).unwrap();
        assert_eq!(compare_query(&query, &query).unwrap(), (true, 0.0));
        let (exact, delta) = compare_query(&query, &near).unwrap();
        assert!(!exact && delta > 0.0);
        assert!(compare_query(&query, &far).is_err());

        let mask = Tensor::from_raw(DataType::Bool, vec![2], &[1, 0]).unwrap();
        let changed = Tensor::from_raw(DataType::Bool, vec![2], &[0, 1]).unwrap();
        let invalid = Tensor::from_raw(DataType::Bool, vec![2], &[2, 0]).unwrap();
        assert_eq!(compare_mask(&mask, &mask).unwrap(), 1);
        assert!(compare_mask(&mask, &changed).is_err());
        assert!(compare_mask(&invalid, &invalid).is_err());
    }
}
