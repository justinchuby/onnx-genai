use super::*;

/// Sampling parameters as the workflow sampler must see them.
///
/// The workflow sampler is a graph: it has no access to `GenerateOptions::greedy`
/// and can only be steered through its declared `sampling_*` runtime roles. Binding
/// the raw request options would therefore run a *stochastic* sampler for a greedy
/// request, because the runtime's own defaults (`top_k = 0`, `temperature = 1.0`)
/// disable truncation entirely. The result is seeded — hence reproducible — but it
/// silently departs from argmax whenever the top-2 logits are close, which is
/// exactly where a greedy contract must not drift.
///
/// Greedy is projected onto the sampler contract as `temperature = 0` *and*
/// `top_k = 1`, with the nucleus filters opened back up so a caller-supplied
/// `top_p`/`min_p` cannot truncate the single surviving candidate. Either knob
/// alone already forces argmax for a conforming sampler; sending both keeps the
/// contract unambiguous for samplers that implement only one of them.
pub(super) struct EffectiveSampling {
    pub(super) temperature: f32,
    pub(super) top_k: usize,
    pub(super) top_p: f32,
    pub(super) min_p: f32,
}

pub(super) fn effective_sampling(request: &GenerateRequest) -> EffectiveSampling {
    let options = &request.options;
    if options.greedy {
        EffectiveSampling {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
        }
    } else {
        EffectiveSampling {
            temperature: options.temperature,
            top_k: options.top_k,
            top_p: options.top_p,
            min_p: options.min_p,
        }
    }
}

pub(super) fn workflow_request_value(
    field: &RuntimeInputRole,
    request: &GenerateRequest,
    contract: &TensorContract,
) -> anyhow::Result<Option<Value>> {
    let scalar_i64 = |value: i64| {
        let shape = scalar_or_batch_shape(contract)?;
        Value::from_slice_i64(&vec![value; shape_numel(&shape)], &shape).map_err(Into::into)
    };
    let scalar_f32 = |value: f32| {
        let shape = scalar_or_batch_shape(contract)?;
        Value::from_slice_f32(&vec![value; shape_numel(&shape)], &shape).map_err(Into::into)
    };
    match field {
        RuntimeInputRole::PromptTokens => match &request.prompt {
            GeneratePrompt::TokenIds(tokens) => {
                let data = tokens
                    .iter()
                    .map(|token| i64::from(*token))
                    .collect::<Vec<_>>();
                let shape = match contract.rank() {
                    1 => vec![data.len() as i64],
                    2 => vec![1, data.len() as i64],
                    rank => anyhow::bail!(
                        "prompt token workflow input must have rank 1 or 2, got {rank}"
                    ),
                };
                Ok(Some(Value::from_slice_i64(&data, &shape)?))
            }
            GeneratePrompt::TokenRows(rows) => {
                anyhow::ensure!(
                    contract.rank() == 2,
                    "multi-row prompt token workflow input must have rank 2"
                );
                anyhow::ensure!(!rows.is_empty(), "multi-row prompt must not be empty");
                let columns = rows[0].len();
                anyhow::ensure!(
                    rows.iter().all(|row| row.len() == columns),
                    "multi-row prompt token rows must have equal lengths; padded or ragged prompt \
                     execution requires a rectangular token tensor plus an explicit \
                     padding.valid_lengths companion"
                );
                let data = rows
                    .iter()
                    .flatten()
                    .map(|token| i64::from(*token))
                    .collect::<Vec<_>>();
                Ok(Some(Value::from_slice_i64(
                    &data,
                    &[rows.len() as i64, columns as i64],
                )?))
            }
            GeneratePrompt::Text(_) => anyhow::bail!(
                "prompt_tokens request binding requires token ids; use a tokenizer adapter for text"
            ),
        },
        RuntimeInputRole::PromptText => {
            anyhow::bail!("prompt_text request binding requires a versioned tokenizer adapter")
        }
        RuntimeInputRole::NegativePromptText
        | RuntimeInputRole::NegativePromptTokens
        | RuntimeInputRole::GuidanceScale
        | RuntimeInputRole::Width
        | RuntimeInputRole::Height
        | RuntimeInputRole::DenoisingStrength
        | RuntimeInputRole::NumFrames
        | RuntimeInputRole::Fps
        | RuntimeInputRole::EnableAudio
        | RuntimeInputRole::ActionInput
        | RuntimeInputRole::ActionDomainId
        | RuntimeInputRole::ActionChunkSize
        | RuntimeInputRole::ConditionFrameIndices
        | RuntimeInputRole::VideoMedia => Ok(None),
        RuntimeInputRole::MaxIterations | RuntimeInputRole::MaxOutputTokens => {
            scalar_i64(request.options.max_new_tokens as i64).map(Some)
        }
        RuntimeInputRole::EosTokenIds => {
            let ids = if request.options.eos_token_ids.is_empty() {
                request.options.eos_token_id.into_iter().collect::<Vec<_>>()
            } else {
                request.options.eos_token_ids.clone()
            };
            if ids.is_empty() {
                return Ok(None);
            }
            let rows = match &request.prompt {
                GeneratePrompt::TokenRows(rows) => rows.len(),
                GeneratePrompt::Text(_) | GeneratePrompt::TokenIds(_) => 1,
            };
            let ids = ids.into_iter().map(i64::from).collect::<Vec<_>>();
            match contract.rank() {
                1 => Ok(Some(Value::from_slice_i64(
                    &ids,
                    &[i64::try_from(ids.len())?],
                )?)),
                2 => {
                    let data = (0..rows)
                        .flat_map(|_| ids.iter().copied())
                        .collect::<Vec<_>>();
                    Ok(Some(Value::from_slice_i64(
                        &data,
                        &[i64::try_from(rows)?, i64::try_from(ids.len())?],
                    )?))
                }
                rank => {
                    anyhow::bail!("EOS token-id workflow input must have rank 1 or 2, got {rank}")
                }
            }
        }
        RuntimeInputRole::EosTokenLengths => {
            let count = if !request.options.stop_on_eos {
                0
            } else if request.options.eos_token_ids.is_empty() {
                usize::from(request.options.eos_token_id.is_some())
            } else {
                request.options.eos_token_ids.len()
            };
            let rows = match &request.prompt {
                GeneratePrompt::TokenRows(rows) => rows.len(),
                GeneratePrompt::Text(_) | GeneratePrompt::TokenIds(_) => 1,
            };
            anyhow::ensure!(
                contract.rank() == 1,
                "EOS length workflow input must have rank 1, got {}",
                contract.rank()
            );
            Ok(Some(Value::from_slice_i64(
                &vec![i64::try_from(count)?; rows],
                &[i64::try_from(rows)?],
            )?))
        }
        RuntimeInputRole::Seed => {
            scalar_i64(request.options.seed.unwrap_or_default() as i64).map(Some)
        }
        RuntimeInputRole::SamplingTemperature => {
            scalar_f32(effective_sampling(request).temperature).map(Some)
        }
        RuntimeInputRole::SamplingTopK => {
            scalar_i64(effective_sampling(request).top_k as i64).map(Some)
        }
        RuntimeInputRole::SamplingTopP => scalar_f32(effective_sampling(request).top_p).map(Some),
        RuntimeInputRole::SamplingMinP => scalar_f32(effective_sampling(request).min_p).map(Some),
        RuntimeInputRole::Media
        | RuntimeInputRole::Constraint
        | RuntimeInputRole::SessionId
        | RuntimeInputRole::RowSelection
        | RuntimeInputRole::AdapterSegments
        | RuntimeInputRole::AdapterCounts
        | RuntimeInputRole::AdapterScales
        | RuntimeInputRole::AdapterActive => Ok(None),
    }
}

pub(crate) fn literal_element_bytes(
    scalar: &ScalarValue,
    dtype: &str,
) -> anyhow::Result<(Vec<u8>, DataType)> {
    match scalar {
        ScalarValue::Integer(value) => match dtype {
            "int64" => Ok((value.to_le_bytes().to_vec(), DataType::Int64)),
            "int32" => Ok((
                i32::try_from(*value)
                    .context("integer literal exceeds int32")?
                    .to_le_bytes()
                    .to_vec(),
                DataType::Int32,
            )),
            "int16" => Ok((
                i16::try_from(*value)
                    .context("integer literal exceeds int16")?
                    .to_le_bytes()
                    .to_vec(),
                DataType::Int16,
            )),
            "int8" => Ok((
                vec![i8::try_from(*value).context("integer literal exceeds int8")? as u8],
                DataType::Int8,
            )),
            "uint64" => Ok((
                u64::try_from(*value)
                    .context("integer literal is negative")?
                    .to_le_bytes()
                    .to_vec(),
                DataType::Uint64,
            )),
            "uint32" => Ok((
                u32::try_from(*value)
                    .context("integer literal exceeds uint32")?
                    .to_le_bytes()
                    .to_vec(),
                DataType::Uint32,
            )),
            "uint16" => Ok((
                u16::try_from(*value)
                    .context("integer literal exceeds uint16")?
                    .to_le_bytes()
                    .to_vec(),
                DataType::Uint16,
            )),
            "uint8" => Ok((
                vec![u8::try_from(*value).context("integer literal exceeds uint8")?],
                DataType::Uint8,
            )),
            _ => anyhow::bail!(
                "integer workflow literal is incompatible with declared dtype '{dtype}'"
            ),
        },
        ScalarValue::Float(value) => match dtype {
            "float32" | "fp32" => Ok(((*value as f32).to_le_bytes().to_vec(), DataType::Float32)),
            "float16" | "fp16" => Ok((
                half::f16::from_f64(*value).to_bits().to_le_bytes().to_vec(),
                DataType::Float16,
            )),
            "bfloat16" | "bf16" => Ok((
                half::bf16::from_f64(*value)
                    .to_bits()
                    .to_le_bytes()
                    .to_vec(),
                DataType::BFloat16,
            )),
            "float8_e4m3fn" | "fp8_e4m3fn" | "float8_e4m3" | "fp8_e4m3" => {
                let options = nxrt_ep_api::float8_cast::CastAttributes::defaults(19)
                    .resolve(
                        "Cast",
                        nxrt_ir::DataType::Float32,
                        nxrt_ir::DataType::Float8E4M3FN,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let code = nxrt_ep_api::float8_cast::Float8::E4M3FN.encode(*value, options);
                Ok((vec![code], DataType::Float8E4M3FN))
            }
            "float8_e5m2" | "fp8_e5m2" => {
                let options = nxrt_ep_api::float8_cast::CastAttributes::defaults(19)
                    .resolve(
                        "Cast",
                        nxrt_ir::DataType::Float32,
                        nxrt_ir::DataType::Float8E5M2,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let code = nxrt_ep_api::float8_cast::Float8::E5M2.encode(*value, options);
                Ok((vec![code], DataType::Float8E5M2))
            }
            _ => anyhow::bail!(
                "floating-point workflow literal is incompatible with declared dtype '{dtype}'"
            ),
        },
        ScalarValue::Bool(value) if dtype == "bool" => Ok((vec![u8::from(*value)], DataType::Bool)),
        ScalarValue::String(_) => {
            anyhow::bail!("string literal workflow inputs require an adapter binding")
        }
        _ => anyhow::bail!("workflow literal is incompatible with declared dtype '{dtype}'"),
    }
}

/// Minimum byte payload for wrapping an immutable literal as a shared
/// `Arc`-backed alias so `clone_value` re-aliases it in O(1) without copying.
const SHARED_LITERAL_MIN_BYTES: usize = 4096;
/// Upper bound on cached immutable scalar literals per worker.
const MAX_CACHED_SCALAR_LITERALS: usize = 64;

pub(super) type ScalarLiteralCache = super::super::runtime_state::ScalarLiteralCache;

pub(super) fn workflow_cached_literal_value(
    cache: &std::cell::RefCell<ScalarLiteralCache>,
    literal: &LiteralValue,
    contract: &TensorContract,
) -> anyhow::Result<Value> {
    let shape = literal_shape(literal, contract)?;
    // Cache only statically fixed-shape literals (e.g. fixed-capacity KV zero
    // seeds) so caller-bound symbolic request shapes never accumulate across
    // invocations or before request validation.
    let is_fixed_shape = contract
        .shape
        .iter()
        .all(|dim| matches!(dim, nxrt_metadata::TensorDimension::Fixed(_)));
    if is_fixed_shape && let LiteralValue::Scalar(scalar) = literal {
        let (bytes, dtype) = literal_element_bytes(scalar, contract.dtype.as_str())?;
        let numel = shape_numel(&shape);
        let total_bytes = numel
            .checked_mul(bytes.len())
            .context("workflow literal byte length overflows")?;
        if total_bytes >= SHARED_LITERAL_MIN_BYTES {
            let key = (dtype, bytes.clone(), shape.clone());
            if let Some(owner) = cache.borrow().get(&key).cloned() {
                return Value::alias_from_shared_owner(owner, &shape).map_err(Into::into);
            }
            let payload = if bytes.iter().all(|&b| b == 0) {
                vec![0u8; total_bytes]
            } else {
                bytes.repeat(numel)
            };
            let owned = Value::from_raw_bytes(payload, &shape, dtype)?;
            #[allow(clippy::arc_with_non_send_sync)]
            let owner = Arc::new(owned);
            let mut guard = cache.borrow_mut();
            if guard.len() < MAX_CACHED_SCALAR_LITERALS {
                guard.insert(key, Arc::clone(&owner));
            }
            return Value::alias_from_shared_owner(owner, &shape).map_err(Into::into);
        }
    }
    workflow_literal_value_with_shape(literal, contract, &shape)
}

#[cfg(test)]
pub(super) fn workflow_literal_value(
    literal: &LiteralValue,
    contract: &TensorContract,
) -> anyhow::Result<Value> {
    let shape = literal_shape(literal, contract)?;
    workflow_literal_value_with_shape(literal, contract, &shape)
}

/// Materialize a literal across an explicitly resolved shape.
///
/// Split out from [`workflow_literal_value`] so a literal whose contract has
/// symbolic axes can be re-materialized once request inputs have bound those
/// symbols, instead of being frozen at the singleton `literal_shape` guess.
pub(crate) fn workflow_literal_value_with_shape(
    literal: &LiteralValue,
    contract: &TensorContract,
    shape: &[i64],
) -> anyhow::Result<Value> {
    let shape = shape.to_vec();
    let numel = shape_numel(&shape);
    match literal {
        // One scalar broadcasts to the whole tensor.
        LiteralValue::Scalar(scalar) => {
            let (bytes, dtype) = literal_element_bytes(scalar, contract.dtype.as_str())?;
            let total_bytes = numel
                .checked_mul(bytes.len())
                .context("workflow literal byte length overflows")?;
            let payload = if bytes.iter().all(|&b| b == 0) {
                vec![0u8; total_bytes]
            } else {
                bytes.repeat(numel)
            };
            let owned = Value::from_raw_bytes(payload, &shape, dtype)?;
            if total_bytes >= SHARED_LITERAL_MIN_BYTES {
                Value::into_alias_with_shape(owned, &shape).map_err(Into::into)
            } else {
                Ok(owned)
            }
        }
        // Explicit elements are laid out row-major and must fill the contract.
        LiteralValue::Elements(elements) => {
            if elements.len() != numel {
                anyhow::bail!(
                    "workflow literal declares {} elements but its contract holds {numel}",
                    elements.len()
                );
            }
            let mut bytes = Vec::new();
            let dtype = workflow_value_dtype("literal", contract.dtype.as_str())?;
            for element in elements {
                let (encoded, element_dtype) =
                    literal_element_bytes(element, contract.dtype.as_str())?;
                if element_dtype != dtype {
                    anyhow::bail!("workflow literal mixes element types");
                }
                bytes.extend_from_slice(&encoded);
            }
            Value::from_raw_bytes(bytes, &shape, dtype).map_err(Into::into)
        }
    }
}

pub(super) fn scalar_or_batch_shape(contract: &TensorContract) -> anyhow::Result<Vec<i64>> {
    match contract.rank() {
        0 => Ok(Vec::new()),
        1 => Ok(vec![1]),
        rank => anyhow::bail!("request scalar binding requires rank 0 or 1, got {rank}"),
    }
}

pub(super) fn workflow_contract_binding<'a>(
    contract: &'a nxrt_metadata::ComponentContract,
    role: &str,
) -> anyhow::Result<&'a str> {
    contract
        .bindings
        .get(role)
        .map(String::as_str)
        .with_context(|| {
            format!(
                "workflow contract '{}' has no '{role}' binding",
                contract.id
            )
        })
}

pub(super) fn workflow_contract_parameter<'a>(
    contract: &'a nxrt_metadata::ComponentContract,
    name: &str,
) -> anyhow::Result<&'a str> {
    match contract.parameters.get(name) {
        Some(ScalarValue::String(value)) => Ok(value),
        _ => anyhow::bail!(
            "workflow contract '{}' requires string parameter '{name}'",
            contract.id
        ),
    }
}

pub(super) fn workflow_adapter_input<'a>(
    component: &str,
    port: &str,
    inputs: &std::collections::BTreeMap<String, String>,
    values: &'a PipelineTensors,
) -> anyhow::Result<&'a Value> {
    let value_ref = inputs
        .get(port)
        .with_context(|| format!("workflow adapter '{component}' requires input port '{port}'"))?;
    values
        .get(value_ref)
        .with_context(|| format!("workflow adapter input value '{value_ref}' is unavailable"))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn insert_workflow_adapter_output(
    component: &str,
    port: &str,
    value: Value,
    outputs: &std::collections::BTreeMap<String, String>,
    declaration: &nxrt_metadata::WorkflowComponent,
    values: &mut PipelineTensors,
    component_symbols: &mut HashMap<String, i64>,
) -> anyhow::Result<()> {
    let value_ref = outputs.get(port).with_context(|| {
        format!("workflow adapter '{component}' requires output binding for port '{port}'")
    })?;
    let contract = declaration.ports.outputs.get(port).with_context(|| {
        format!("workflow adapter '{component}' has no declared output port '{port}'")
    })?;
    validate_workflow_value(
        value_ref,
        &value,
        contract,
        component_symbols,
        &std::collections::HashSet::new(),
    )?;
    values.insert(value_ref.clone(), value);
    Ok(())
}

pub(super) fn resolve_workflow_shape(
    contract: &TensorContract,
    symbols: &HashMap<String, i64>,
) -> anyhow::Result<Vec<i64>> {
    contract
        .shape
        .iter()
        .map(|dimension| match dimension {
            TensorDimension::Fixed(value) => Ok(*value),
            TensorDimension::Symbol(symbol) => symbols.get(symbol).copied().with_context(|| {
                format!(
                    "workflow adapter output requires unresolved dimension '{symbol}' for allocation"
                )
            }),
            TensorDimension::Any => anyhow::bail!(
                "workflow adapter output shape contains Any, whose extent is unconstrained; \
                 bind a concrete input-derived symbol or fixed extent before allocation"
            ),
        })
        .collect()
}

pub(super) fn resolve_workflow_adapter_shape(
    contract: &TensorContract,
    _symbols: &HashMap<String, i64>,
) -> anyhow::Result<Vec<i64>> {
    contract
        .shape
        .iter()
        .map(|dimension| match dimension {
            TensorDimension::Fixed(value) => Ok(*value),
            // Adapter outputs are produced before their concrete dimensions
            // exist. A symbol here is a typed dynamic axis, not permission to
            // borrow an equal-spelled extent from another component artifact
            // (for example a source image and generated latent that both call
            // their private axes "height").
            TensorDimension::Symbol(_) => Ok(-1),
            TensorDimension::Any => Ok(-1),
        })
        .collect()
}

pub(super) fn workflow_iteration_value(
    index: usize,
    contract: &TensorContract,
    symbols: &HashMap<String, i64>,
) -> anyhow::Result<Value> {
    if contract.dtype != "int64" {
        anyhow::bail!(
            "workflow loop iteration requires dtype int64, got '{}'",
            contract.dtype
        );
    }
    let index = i64::try_from(index).context("workflow loop iteration exceeds int64")?;
    match contract.rank() {
        0 => Value::from_slice_i64(&[index], &[]).map_err(Into::into),
        1 => {
            let shape = resolve_workflow_shape(contract, symbols)?;
            let elements = shape_numel(&shape);
            Value::from_vec_i64(vec![index; elements], &shape).map_err(Into::into)
        }
        rank => anyhow::bail!("workflow loop iteration requires rank 0 or rank 1, got rank {rank}"),
    }
}

pub(super) fn audio_tensor_to_value(
    tensor: nxrt_preprocess::audio::NamedAudioTensor,
) -> anyhow::Result<Value> {
    use nxrt_preprocess::audio::AudioTensorData;

    let shape = &tensor.shape;
    match tensor.data {
        AudioTensorData::Fp32(data) => Value::from_vec_f32(data, shape).map_err(Into::into),
        AudioTensorData::Int64(data) => Value::from_vec_i64(data, shape).map_err(Into::into),
    }
}

pub(super) fn image_tensor_to_value(
    tensor: nxrt_preprocess::image::NamedImageTensor,
) -> anyhow::Result<Value> {
    use nxrt_preprocess::image::ImageTensorData;

    let shape = &tensor.shape;
    match tensor.data {
        ImageTensorData::Fp32(data) => Value::from_vec_f32(data, shape).map_err(Into::into),
        ImageTensorData::Fp16(data) => Value::from_vec_f16_bits(data, shape).map_err(Into::into),
        ImageTensorData::Bf16(data) => Value::from_vec_bf16_bits(data, shape).map_err(Into::into),
        ImageTensorData::Int64(data) => Value::from_vec_i64(data, shape).map_err(Into::into),
        ImageTensorData::Int32(data) => {
            typed_image_bytes(data, shape, DataType::Int32, i32::to_ne_bytes)
        }
        ImageTensorData::Int8(data) => Value::from_raw_bytes(
            data.into_iter().map(|value| value as u8).collect(),
            shape,
            DataType::Int8,
        )
        .map_err(Into::into),
        ImageTensorData::Uint8(data) => {
            Value::from_raw_bytes(data, shape, DataType::Uint8).map_err(Into::into)
        }
        ImageTensorData::Bool(data) => {
            Value::from_raw_bytes(data, shape, DataType::Bool).map_err(Into::into)
        }
    }
}

pub(super) fn typed_image_bytes<T, const N: usize>(
    data: Vec<T>,
    shape: &[i64],
    dtype: DataType,
    to_bytes: impl Fn(T) -> [u8; N],
) -> anyhow::Result<Value> {
    let bytes = data.into_iter().flat_map(to_bytes).collect::<Vec<u8>>();
    Value::from_raw_bytes(bytes, shape, dtype).map_err(Into::into)
}

/// Concrete shape for a literal, given what the literal itself says.
///
/// A symbolic axis has no extent until something binds it. For a *scalar*
/// literal nothing does, so the axis starts as a singleton and later
/// request/component values unify the shared symbol.
///
/// An **element list is different: it carries its own extent.** A package that
/// declares `[eos_token_ids]` and lists two ids has stated the axis is 2, and
/// guessing 1 discards the only information available — which is why a
/// multi-EOS package failed with "declares 2 elements but its contract holds 1"
/// against a shape it had described correctly. When exactly one axis is
/// symbolic, the list divides out the fixed axes to size it. With more than one
/// unbound axis the split is genuinely ambiguous, so the singleton guess stands
/// and the caller gets the element-count error, which names the real problem.
pub(super) fn literal_shape(
    literal: &LiteralValue,
    contract: &TensorContract,
) -> anyhow::Result<Vec<i64>> {
    let shape = &contract.shape;
    let unresolved_axes = shape
        .iter()
        .filter(|dimension| matches!(dimension, TensorDimension::Symbol(_) | TensorDimension::Any))
        .count();
    let fixed_extent: i64 = shape
        .iter()
        .filter_map(|dimension| match dimension {
            TensorDimension::Fixed(value) => Some(*value),
            TensorDimension::Symbol(_) | TensorDimension::Any => None,
        })
        .product();
    let unresolved_extent = match literal {
        LiteralValue::Elements(elements) if unresolved_axes == 1 && fixed_extent > 0 => {
            let elements = elements.len() as i64;
            anyhow::ensure!(
                elements % fixed_extent == 0,
                "workflow literal lists {elements} elements, which does not divide evenly \
                 across the contract's fixed axes ({fixed_extent} elements per symbolic step)"
            );
            elements / fixed_extent
        }
        _ => 1,
    };
    Ok(shape
        .iter()
        .map(|dimension| match dimension {
            TensorDimension::Fixed(value) => *value,
            TensorDimension::Symbol(_) | TensorDimension::Any => unresolved_extent,
        })
        .collect())
}

pub(super) fn shape_numel(shape: &[i64]) -> usize {
    shape.iter().map(|dimension| *dimension as usize).product()
}

/// Resolve each declared output port's contract shape to concrete dimensions
/// using the invocation's already-bound component symbols.
///
/// Returns only ports whose every dimension is known now (a fixed dim, or a
/// symbol the inputs already bound) — a genuinely dynamic output dimension is
/// omitted, so the native CUDA seam can pre-allocate a device output buffer for
/// the resolvable ones (keeping a recurring/state tensor device-resident) and
/// fall back to host materialization for the rest. Backend-agnostic: the ORT
/// path ignores it.
pub(super) fn resolve_component_output_shapes(
    declaration: &nxrt_metadata::WorkflowComponent,
    selected_outputs: &std::collections::BTreeMap<String, String>,
    symbols: &HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
    precomputed_companions: Option<&std::collections::BTreeSet<String>>,
    dynamic_output_axes: Option<&HashMap<String, Vec<usize>>>,
) -> std::collections::BTreeMap<String, Vec<usize>> {
    let mut resolved = std::collections::BTreeMap::new();
    let owned_companions;
    let ownership_companions = match precomputed_companions {
        Some(companions) => companions,
        None => {
            owned_companions = super::batching::component_output_ownership_companions(declaration);
            &owned_companions
        }
    };
    for port in selected_outputs.keys() {
        // Native CUDA treats every resolved output shape as permission to bind
        // a device buffer. Ownership metadata is tiny and must be host-readable
        // for validation, so leave only those outputs unbound.
        if ownership_companions.contains(port) {
            continue;
        }
        let Some(contract) = declaration.ports.outputs.get(port) else {
            continue;
        };
        let port_dynamic_axes = dynamic_output_axes.and_then(|map| map.get(port));
        let shape = &contract.shape;
        let mut dims = Vec::with_capacity(shape.len());
        let mut fully_known = true;
        for (axis, dim) in shape.iter().enumerate() {
            if port_dynamic_axes.is_some_and(|axes| axes.contains(&axis)) {
                fully_known = false;
                break;
            }
            match dim {
                TensorDimension::Fixed(value) if *value >= 0 => dims.push(*value as usize),
                TensorDimension::Symbol(symbol) if !dynamic_symbols.contains(symbol) => {
                    match symbols.get(symbol) {
                        Some(value) if *value >= 0 => dims.push(*value as usize),
                        _ => {
                            fully_known = false;
                            break;
                        }
                    }
                }
                _ => {
                    fully_known = false;
                    break;
                }
            }
        }
        if fully_known {
            resolved.insert(port.clone(), dims);
        }
    }
    resolved
}

pub(crate) fn workflow_dynamic_symbols(
    workflow: &WorkflowSpec,
) -> std::collections::HashSet<String> {
    workflow
        .state
        .values()
        .filter_map(|state| match &state.recurrence {
            nxrt_metadata::ShapeRecurrence::Growing { axis, .. }
            | nxrt_metadata::ShapeRecurrence::Bounded { axis, .. } => state
                .contract
                .shape
                .get(*axis)
                .and_then(|dimension| match dimension {
                    TensorDimension::Symbol(symbol) => Some(symbol.clone()),
                    TensorDimension::Fixed(_) | TensorDimension::Any => None,
                }),
            nxrt_metadata::ShapeRecurrence::Invariant => None,
        })
        .collect::<std::collections::HashSet<_>>()
}

pub(crate) fn validate_workflow_value(
    name: &str,
    value: &Value,
    contract: &TensorContract,
    symbols: &mut HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
) -> anyhow::Result<()> {
    validate_workflow_tensor_layout(
        name,
        value.dtype(),
        value.shape(),
        contract,
        symbols,
        dynamic_symbols,
    )
}

/// Validate one component output whose `recurrence_axes` belong to a declared
/// `Growing` or `Bounded` state cell. Non-recurrence axes still unify strictly
/// against `symbols` (the invocation's input symbols), while `recurrence_axes`
/// unify strictly against `recurrence_symbols` across sibling successor outputs
/// (for example `present_key` and `present_value` must still agree on `kv_seq`).
pub(super) fn validate_workflow_value_with_recurrence_axes(
    name: &str,
    value: &Value,
    contract: &TensorContract,
    symbols: &mut HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
    recurrence_axes: &[usize],
    recurrence_symbols: &mut HashMap<String, i64>,
) -> anyhow::Result<()> {
    let dtype = value.dtype();
    let shape = value.shape();
    let expected_dtype = workflow_value_dtype(name, &contract.dtype)?;
    if dtype != expected_dtype {
        anyhow::bail!(
            "workflow value '{name}' has dtype {:?}, expected {}",
            dtype,
            contract.dtype
        );
    }
    if shape.len() != contract.rank() {
        anyhow::bail!(
            "workflow value '{name}' has rank {}, but required shape {:?} has rank {}",
            shape.len(),
            contract.shape,
            contract.rank()
        );
    }
    for (axis, (declared, actual)) in contract.shape.iter().zip(shape).enumerate() {
        let symbolic_actual = if contract.batch_layout.request_axis() == Some(axis) {
            let factor = i64::try_from(contract.batch_layout.request_expansion_factor())?;
            anyhow::ensure!(
                factor > 0,
                "workflow value '{name}' has a zero request expansion factor"
            );
            if actual % factor != 0 {
                anyhow::bail!(
                    "workflow value '{name}' axis {axis} is {actual}, which is not divisible \
                         by its request expansion factor {factor}"
                );
            }
            actual / factor
        } else {
            *actual
        };
        let is_recurrence_axis = recurrence_axes.contains(&axis);
        match declared {
            TensorDimension::Fixed(expected) if expected != actual => anyhow::bail!(
                "workflow value '{name}' axis {axis} is {actual}, expected {expected}"
            ),
            TensorDimension::Symbol(symbol) if is_recurrence_axis => {
                match recurrence_symbols.get(symbol) {
                    Some(expected) if *expected != symbolic_actual => anyhow::bail!(
                        "workflow value '{name}' axis {axis} binds recurrence symbol '{symbol}' to \
                         {symbolic_actual}, but sibling successor output already bound it to {expected}"
                    ),
                    Some(_) => {}
                    None => {
                        recurrence_symbols.insert(symbol.clone(), symbolic_actual);
                    }
                }
            }
            TensorDimension::Symbol(symbol) if dynamic_symbols.contains(symbol) => {}
            TensorDimension::Symbol(symbol) => match symbols.get(symbol) {
                Some(expected) if *expected != symbolic_actual => anyhow::bail!(
                    "workflow value '{name}' axis {axis} binds symbol '{symbol}' to \
                         {symbolic_actual}, but it was already {expected}"
                ),
                Some(_) => {}
                None => {
                    symbols.insert(symbol.clone(), symbolic_actual);
                }
            },
            TensorDimension::Fixed(_) => {}
            TensorDimension::Any => {}
        }
    }
    Ok(())
}

/// Resolve the actual numeric Value carrier independently of tensor geometry.
/// Shared by runtime validation and opt-in portable participant admission.
pub(crate) fn workflow_value_dtype(name: &str, dtype: &str) -> anyhow::Result<DataType> {
    Ok(match dtype {
        "float32" | "fp32" => DataType::Float32,
        "float16" | "fp16" => DataType::Float16,
        "bfloat16" | "bf16" => DataType::BFloat16,
        // FP8 state and activations are ordinary 1-byte ORT tensors. Whether a
        // kernel can COMPUTE on them is an execution-provider question answered
        // at binding time; refusing to carry the value here would turn a
        // capability gap into a false schema error.
        "float8_e4m3fn" | "fp8_e4m3fn" | "float8_e4m3" | "fp8_e4m3" => DataType::Float8E4M3FN,
        "float8_e5m2" | "fp8_e5m2" => DataType::Float8E5M2,
        "int64" => DataType::Int64,
        "int32" => DataType::Int32,
        "int16" => DataType::Int16,
        "int8" => DataType::Int8,
        "uint64" => DataType::Uint64,
        "uint32" => DataType::Uint32,
        "uint16" => DataType::Uint16,
        "uint8" => DataType::Uint8,
        "bool" => DataType::Bool,
        dtype => anyhow::bail!(
            "workflow value '{name}' uses unsupported dtype '{dtype}'; use an explicitly supported numeric Value ABI dtype or implement its complete carrier"
        ),
    })
}

/// Validate declared tensor geometry before any portable payload is admitted.
pub(crate) fn validate_workflow_tensor_layout(
    name: &str,
    dtype: DataType,
    shape: &[i64],
    contract: &TensorContract,
    symbols: &mut HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
) -> anyhow::Result<()> {
    let expected_dtype = workflow_value_dtype(name, &contract.dtype)?;
    if dtype != expected_dtype {
        anyhow::bail!(
            "workflow value '{name}' has dtype {:?}, expected {}",
            dtype,
            contract.dtype
        );
    }
    if shape.len() != contract.rank() {
        anyhow::bail!(
            "workflow value '{name}' has rank {}, but required shape {:?} has rank {}",
            shape.len(),
            contract.shape,
            contract.rank()
        );
    }
    for (axis, (declared, actual)) in contract.shape.iter().zip(shape).enumerate() {
        let symbolic_actual = if contract.batch_layout.request_axis() == Some(axis) {
            let factor = i64::try_from(contract.batch_layout.request_expansion_factor())?;
            anyhow::ensure!(
                factor > 0,
                "workflow value '{name}' has a zero request expansion factor"
            );
            if actual % factor != 0 {
                anyhow::bail!(
                    "workflow value '{name}' axis {axis} is {actual}, which is not divisible \
                         by its request expansion factor {factor}"
                );
            }
            actual / factor
        } else {
            *actual
        };
        match declared {
            TensorDimension::Fixed(expected) if expected != actual => anyhow::bail!(
                "workflow value '{name}' axis {axis} is {actual}, expected {expected}"
            ),
            TensorDimension::Symbol(symbol) if dynamic_symbols.contains(symbol) => {}
            TensorDimension::Symbol(symbol) => match symbols.get(symbol) {
                Some(expected) if *expected != symbolic_actual => anyhow::bail!(
                    "workflow value '{name}' axis {axis} binds symbol '{symbol}' to \
                         {symbolic_actual}, but it was already {expected}"
                ),
                Some(_) => {}
                None => {
                    symbols.insert(symbol.clone(), symbolic_actual);
                }
            },
            TensorDimension::Fixed(_) => {}
            TensorDimension::Any => {}
        }
    }
    Ok(())
}

pub(super) fn validate_workflow_padding_values(
    workflow: &WorkflowSpec,
    values: &PipelineTensors,
) -> anyhow::Result<()> {
    for (name, input) in &workflow.inputs {
        let Some(value) = values.get(name) else {
            continue;
        };
        for padding in &input.contract.padding {
            let axis = input
                .contract
                .shape
                .iter()
                .position(|dimension| {
                    dimension == &TensorDimension::Symbol(padding.dimension.clone())
                })
                .with_context(|| {
                    format!(
                        "workflow input '{name}' padding dimension '{}' is not present in its shape",
                        padding.dimension
                    )
                })?;
            let extent = value.shape()[axis];
            let lengths = values.get(&padding.valid_lengths).with_context(|| {
                format!(
                    "workflow input '{name}' requires padding.valid_lengths companion '{}'",
                    padding.valid_lengths
                )
            })?;
            for (row, length) in lengths.to_vec_i64()?.into_iter().enumerate() {
                anyhow::ensure!(
                    (0..=extent).contains(&length),
                    "workflow input '{name}' padding.valid_lengths companion '{}' row {row} is \
                     {length}, expected an explicit logical extent in 0..={extent} for padded \
                     dimension '{}'",
                    padding.valid_lengths,
                    padding.dimension
                );
            }
        }
    }
    Ok(())
}

pub(super) struct PreparedComponentInputs<'a> {
    pub(super) resolved: Vec<(&'a str, &'a Value)>,
    pub(super) symbols: HashMap<String, i64>,
    pub(super) request_count: usize,
}

pub(super) fn prepare_component_batch_inputs<'a>(
    component: &str,
    declaration: &nxrt_metadata::WorkflowComponent,
    bindings: &'a BTreeMap<String, String>,
    values: &'a PipelineTensors,
    workflow_request_count: usize,
) -> anyhow::Result<PreparedComponentInputs<'a>> {
    prepare_component_batch_inputs_impl(
        component,
        declaration,
        bindings,
        values,
        workflow_request_count,
        false,
    )
}

pub(super) fn prepare_hosted_component_batch_inputs<'a>(
    component: &str,
    declaration: &nxrt_metadata::WorkflowComponent,
    bindings: &'a BTreeMap<String, String>,
    values: &'a PipelineTensors,
    workflow_request_count: usize,
) -> anyhow::Result<PreparedComponentInputs<'a>> {
    prepare_component_batch_inputs_impl(
        component,
        declaration,
        bindings,
        values,
        workflow_request_count,
        true,
    )
}

pub(super) fn prepare_component_batch_inputs_impl<'a>(
    component: &str,
    declaration: &nxrt_metadata::WorkflowComponent,
    bindings: &'a BTreeMap<String, String>,
    values: &'a PipelineTensors,
    workflow_request_count: usize,
    allow_runtime_owned_inputs: bool,
) -> anyhow::Result<PreparedComponentInputs<'a>> {
    let mut symbols = HashMap::new();
    let dynamic = &*EMPTY_SYMBOL_SET;
    let mut resolved = Vec::with_capacity(bindings.len());
    for (port, value) in bindings {
        let Some(tensor) = values.get(value) else {
            if allow_runtime_owned_inputs {
                continue;
            }
            anyhow::bail!(
                "workflow component '{component}' input '{port}' references unavailable \
                 value '{value}'"
            );
        };
        if let Some(contract) = declaration.ports.inputs.get(port) {
            validate_workflow_value(value, tensor, contract, &mut symbols, dynamic)?;
        }
        resolved.push((port.as_str(), tensor));
    }
    let request_count = super::batching::validate_workflow_component_batch_before_enqueue(
        component,
        declaration,
        &resolved,
        &symbols,
        workflow_request_count,
        allow_runtime_owned_inputs,
    )?;
    Ok(PreparedComponentInputs {
        resolved,
        symbols,
        request_count,
    })
}

pub(super) fn clear_bound_component_outputs(
    outputs: &BTreeMap<String, String>,
    values: &mut PipelineTensors,
) {
    for value in outputs.values() {
        values.remove(value);
    }
}

pub(super) fn take_bound_component_outputs(
    component: &str,
    outputs: &BTreeMap<String, String>,
    values: &mut PipelineTensors,
    allow_runtime_owned_outputs: bool,
) -> anyhow::Result<Vec<(String, Value)>> {
    let mut produced = Vec::with_capacity(outputs.len());
    for (port, value_ref) in outputs {
        let Some(value) = values.remove(value_ref) else {
            if allow_runtime_owned_outputs {
                continue;
            }
            clear_bound_component_outputs(outputs, values);
            anyhow::bail!(
                "workflow component '{component}' did not produce bound output port '{port}' \
                 as value '{value_ref}'"
            );
        };
        produced.push((port.clone(), value));
    }
    Ok(produced)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_and_publish_component_outputs(
    component: &str,
    declaration: &nxrt_metadata::WorkflowComponent,
    input_bindings: &BTreeMap<String, String>,
    output_bindings: &BTreeMap<String, String>,
    produced: Vec<(String, Value)>,
    values: &mut PipelineTensors,
    component_symbols: &mut HashMap<String, i64>,
    component_dynamic_symbols: &std::collections::HashSet<String>,
    dynamic_output_axes: Option<&HashMap<String, Vec<usize>>>,
    expected_requests: usize,
) -> anyhow::Result<()> {
    let mut pending: Vec<(String, &str, Value)> = Vec::with_capacity(produced.len());
    let mut recurrence_output_symbols: HashMap<String, i64> = HashMap::new();
    for (port, tensor) in produced {
        let Some(value_ref) = output_bindings.get(&port) else {
            continue;
        };
        if let Some(contract) = declaration.ports.outputs.get(&port) {
            if let Some(axes) = dynamic_output_axes.and_then(|map| map.get(&port))
                && !axes.is_empty()
            {
                validate_workflow_value_with_recurrence_axes(
                    value_ref,
                    &tensor,
                    contract,
                    component_symbols,
                    component_dynamic_symbols,
                    axes,
                    &mut recurrence_output_symbols,
                )?;
            } else {
                validate_workflow_value(
                    value_ref,
                    &tensor,
                    contract,
                    component_symbols,
                    component_dynamic_symbols,
                )?;
            }
        }
        pending.push((port, value_ref.as_str(), tensor));
    }

    let has_token_packed_outputs = declaration.ports.outputs.values().any(|contract| {
        matches!(
            contract.batch_layout,
            nxrt_metadata::BatchLayout::TokenPacked { .. }
        )
    });
    let inputs = if has_token_packed_outputs {
        input_bindings
            .iter()
            .filter_map(|(port, value_ref)| {
                values.get(value_ref).map(|value| (port.as_str(), value))
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let outputs = pending
        .iter()
        .map(|(port, _, value)| (port.as_str(), value))
        .collect::<Vec<_>>();
    super::batching::validate_component_outputs_before_publish(
        component,
        declaration,
        &inputs,
        &outputs,
        expected_requests,
    )?;

    for (_, value_ref, value) in pending {
        upsert_tensor_value(values, value_ref, value);
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn validate_state_recurrence(
    cell: &str,
    current: &Value,
    next: &Value,
    state: &nxrt_metadata::WorkflowStateCell,
    values: &PipelineTensors,
) -> anyhow::Result<()> {
    validate_state_recurrence_meta(cell, current.dtype(), current.shape(), next, state, values)
}

pub(super) fn validate_state_recurrence_meta(
    cell: &str,
    current_dtype: DataType,
    current_shape: &[i64],
    next: &Value,
    state: &nxrt_metadata::WorkflowStateCell,
    values: &PipelineTensors,
) -> anyhow::Result<()> {
    if current_dtype != next.dtype() || current_shape.len() != next.shape().len() {
        anyhow::bail!("workflow state '{cell}' update must preserve dtype and rank");
    }
    match &state.recurrence {
        nxrt_metadata::ShapeRecurrence::Invariant => {
            if current_shape != next.shape() {
                anyhow::bail!(
                    "workflow state '{cell}' is invariant but changed shape from {:?} to {:?}",
                    current_shape,
                    next.shape()
                );
            }
        }
        nxrt_metadata::ShapeRecurrence::Growing {
            axis,
            increment,
            max,
        } => {
            for (index, (before, after)) in current_shape.iter().zip(next.shape()).enumerate() {
                if index != *axis && before != after {
                    anyhow::bail!(
                        "workflow state '{cell}' changed non-growing axis {index} from {before} \
                         to {after}"
                    );
                }
            }
            let growth = workflow_usize_rows(values, increment)?;
            let limits = workflow_usize_rows(values, max)?;
            let before = *current_shape.get(*axis).with_context(|| {
                format!("workflow state '{cell}' grows outside its tensor rank")
            })?;
            let after = *next.shape().get(*axis).with_context(|| {
                format!("workflow state '{cell}' grows outside its tensor rank")
            })?;
            if growth.len() > 1 || limits.len() > 1 {
                anyhow::ensure!(
                    state.service_group.is_some(),
                    "workflow state '{cell}' uses per-row growth without a KV service group"
                );
                let rows = growth.len().max(limits.len());
                for row in 0..rows {
                    let growth = growth[if growth.len() == 1 { 0 } else { row }];
                    let limit = limits[if limits.len() == 1 { 0 } else { row }];
                    anyhow::ensure!(
                        growth <= limit,
                        "workflow state '{cell}' row {row} growth {growth} exceeds maximum {limit}"
                    );
                }
                let storage_limit = limits.iter().copied().max().unwrap_or_default();
                anyhow::ensure!(
                    usize::try_from(after).is_ok_and(|after| after <= storage_limit),
                    "workflow state '{cell}' dense storage extent {after} exceeds maximum \
                     {storage_limit}"
                );
            } else {
                let growth =
                    i64::try_from(growth[0]).context("workflow state growth exceeds i64")?;
                let limit = i64::try_from(limits[0]).context("workflow state limit exceeds i64")?;
                let expected = before
                    .checked_add(growth)
                    .with_context(|| format!("workflow state '{cell}' shape growth overflowed"))?;
                if after != expected {
                    anyhow::bail!(
                        "workflow state '{cell}' growing axis {axis} changed from {before} to \
                         {after}, expected {expected}"
                    );
                }
                if after > limit {
                    anyhow::bail!(
                        "workflow state '{cell}' growing axis {axis} reached {after}, above maximum \
                         {limit}"
                    );
                }
            }
        }
        nxrt_metadata::ShapeRecurrence::Bounded { axis, max } => {
            for (index, (before, after)) in current_shape.iter().zip(next.shape()).enumerate() {
                if index != *axis && before != after {
                    anyhow::bail!(
                        "workflow state '{cell}' changed non-bounded axis {index} from {before} \
                         to {after}"
                    );
                }
            }
            let limit = i64::try_from(workflow_scalar_usize(values, max)?)
                .context("workflow state bounded-axis limit exceeds i64")?;
            let before = *current_shape.get(*axis).with_context(|| {
                format!("workflow state '{cell}' bounded axis is outside its tensor rank")
            })?;
            let after = *next.shape().get(*axis).with_context(|| {
                format!("workflow state '{cell}' bounded axis is outside its tensor rank")
            })?;
            if before > limit || after > limit {
                anyhow::bail!(
                    "workflow state '{cell}' bounded axis {axis} changed from {before} to {after}, \
                     above maximum {limit}"
                );
            }
        }
    }
    Ok(())
}

pub(super) fn clone_pipeline_tensors(values: &PipelineTensors) -> anyhow::Result<PipelineTensors> {
    values
        .iter()
        .map(|(name, value)| Ok((name.clone(), clone_value(value)?)))
        .collect()
}

pub(crate) fn for_each_workflow_emit<'a>(
    node: &'a WorkflowNode,
    visit: &mut impl FnMut(&'a WorkflowNode),
) {
    match node {
        WorkflowNode::Sequence { nodes } => {
            for node in nodes {
                for_each_workflow_emit(node, visit);
            }
        }
        WorkflowNode::Loop { setup, body, .. } => {
            for_each_workflow_emit(setup, visit);
            for_each_workflow_emit(body, visit);
        }
        WorkflowNode::Branch { cases, default, .. } => {
            for case in cases.values() {
                for_each_workflow_emit(case, visit);
            }
            if let Some(default) = default {
                for_each_workflow_emit(default, visit);
            }
        }
        WorkflowNode::Emit { .. } => visit(node),
        WorkflowNode::Invoke { .. }
        | WorkflowNode::Transfer { .. }
        | WorkflowNode::ExecutionIsland { .. } => {}
    }
}

pub(super) fn workflow_emitted_outputs(node: &WorkflowNode) -> std::collections::HashSet<String> {
    let mut outputs = std::collections::HashSet::new();
    for_each_workflow_emit(node, &mut |emit| {
        if let WorkflowNode::Emit { output, .. } = emit {
            outputs.insert(output.clone());
        }
    });
    outputs
}

/// Outputs the workflow fills one request row at a time.
///
/// This is derived from structure, never from serialized row identities. An
/// emit is ragged when it carries a per-row `valid_length` or a per-row guard:
/// the rows then contribute different amounts and cannot share one dense
/// tensor. Raggedness is a property of the *output*, not of the individual
/// emit, so an output that is ragged anywhere is row-wise everywhere; that is
/// what lets an append loop mix a ragged accept step with a single-token
/// forced step and still produce one row per request.
pub(crate) fn workflow_row_wise_outputs(node: &WorkflowNode) -> std::collections::HashSet<String> {
    let mut outputs = std::collections::HashSet::new();
    for_each_workflow_emit(node, &mut |emit| {
        if let WorkflowNode::Emit {
            output,
            valid_length,
            when,
            ..
        } = emit
            && (valid_length.is_some() || when.is_some())
        {
            outputs.insert(output.clone());
        }
    });
    outputs
}

pub(super) fn collect_workflow_value_uses(node: &WorkflowNode, uses: &mut HashMap<String, usize>) {
    let mut used = |value: &str| *uses.entry(value.to_string()).or_default() += 1;
    match node {
        WorkflowNode::Sequence { nodes } => {
            for node in nodes {
                collect_workflow_value_uses(node, uses);
            }
        }
        WorkflowNode::Invoke { inputs, .. } => {
            for value in inputs.values() {
                used(value);
            }
        }
        WorkflowNode::Loop {
            setup,
            body,
            continue_when,
            max_iterations,
            carried,
            ..
        } => {
            used(continue_when);
            used(max_iterations);
            for carry in carried {
                used(&carry.current);
                used(&carry.body_output);
            }
            collect_workflow_value_uses(setup, uses);
            collect_workflow_value_uses(body, uses);
        }
        WorkflowNode::Branch {
            predicate,
            cases,
            default,
            outputs,
            ..
        } => {
            used(predicate);
            for phi in outputs.values() {
                for value in phi.cases.values() {
                    used(value);
                }
                if let Some(value) = &phi.default {
                    used(value);
                }
            }
            for case in cases.values() {
                collect_workflow_value_uses(case, uses);
            }
            if let Some(default) = default {
                collect_workflow_value_uses(default, uses);
            }
        }
        WorkflowNode::Emit {
            value,
            when,
            valid_length,
            ..
        } => {
            used(value);
            if let Some(value) = when {
                used(value);
            }
            if let Some(value) = valid_length {
                used(value);
            }
        }
        WorkflowNode::Transfer { input, .. } => used(input),
        WorkflowNode::ExecutionIsland { .. } => {}
    }
}

pub(crate) fn compile_movable_emit_values(
    node: &WorkflowNode,
    workflow: &WorkflowSpec,
) -> std::collections::HashSet<String> {
    fn collect_emits(node: &WorkflowNode, emits: &mut std::collections::HashSet<String>) {
        match node {
            WorkflowNode::Sequence { nodes } => {
                for node in nodes {
                    collect_emits(node, emits);
                }
            }
            WorkflowNode::Loop { setup, body, .. } => {
                collect_emits(setup, emits);
                collect_emits(body, emits);
            }
            WorkflowNode::Branch { cases, default, .. } => {
                for case in cases.values() {
                    collect_emits(case, emits);
                }
                if let Some(default) = default {
                    collect_emits(default, emits);
                }
            }
            WorkflowNode::Emit {
                value,
                when: None,
                valid_length: None,
                mode: WorkflowEmitMode::Replace,
                ..
            } => {
                emits.insert(value.clone());
            }
            WorkflowNode::Invoke { .. }
            | WorkflowNode::Emit { .. }
            | WorkflowNode::Transfer { .. }
            | WorkflowNode::ExecutionIsland { .. } => {}
        }
    }

    let mut uses = HashMap::new();
    collect_workflow_value_uses(node, &mut uses);
    let mut emits = std::collections::HashSet::new();
    collect_emits(node, &mut emits);
    emits.retain(|value| uses.get(value) == Some(&1) && !workflow.inputs.contains_key(value));
    emits
}

pub(crate) fn compile_aliasable_output_values(
    node: &WorkflowNode,
) -> std::collections::HashSet<String> {
    fn collect_single_run_outputs(
        node: &WorkflowNode,
        repeated: bool,
        outputs: &mut std::collections::HashSet<String>,
    ) {
        match node {
            WorkflowNode::Sequence { nodes } => {
                for node in nodes {
                    collect_single_run_outputs(node, repeated, outputs);
                }
            }
            WorkflowNode::Invoke {
                outputs: produced, ..
            } if !repeated => outputs.extend(produced.values().cloned()),
            WorkflowNode::Loop { setup, body, .. } => {
                collect_single_run_outputs(setup, repeated, outputs);
                collect_single_run_outputs(body, true, outputs);
            }
            WorkflowNode::Branch { cases, default, .. } => {
                for case in cases.values() {
                    collect_single_run_outputs(case, repeated, outputs);
                }
                if let Some(default) = default {
                    collect_single_run_outputs(default, repeated, outputs);
                }
            }
            WorkflowNode::Invoke { .. }
            | WorkflowNode::Emit { .. }
            | WorkflowNode::Transfer { .. }
            | WorkflowNode::ExecutionIsland { .. } => {}
        }
    }

    let mut outputs = std::collections::HashSet::new();
    collect_single_run_outputs(node, false, &mut outputs);
    outputs
}

// A cold-proven delivery-only output keeps one current chunk in its VM slot.
// The canonical journal owns committed delivery; ordinary outputs still aggregate.
pub(super) fn retain_append_value(
    previous: Option<&Value>,
    emitted: Value,
    axis: Option<usize>,
    delivery_only: bool,
) -> anyhow::Result<Value> {
    if !delivery_only && let Some(previous) = previous {
        append_workflow_value(previous, &emitted, append_axis(axis, &emitted))
    } else {
        Ok(emitted)
    }
}

pub(super) fn append_workflow_value(
    previous: &Value,
    next: &Value,
    axis: usize,
) -> anyhow::Result<Value> {
    if previous.dtype() != next.dtype() || previous.shape().len() != next.shape().len() {
        anyhow::bail!("workflow append emit requires matching dtype and rank");
    }
    let mut shape = previous.shape().to_vec();
    anyhow::ensure!(
        axis < shape.len(),
        "workflow append emit axis {axis} exceeds rank {}",
        shape.len()
    );
    for (index, (left, right)) in previous.shape().iter().zip(next.shape()).enumerate() {
        if index != axis && left != right {
            anyhow::bail!("workflow append emit requires equal non-appended dimensions");
        }
    }
    // Elements per slice of the appended axis, so a non-final axis interleaves
    // correctly instead of concatenating the wrong dimension.
    let inner = shape[axis + 1..]
        .iter()
        .map(|dimension| *dimension as usize)
        .product::<usize>();
    let left_width = shape[axis] as usize * inner;
    let right_width = next.shape()[axis] as usize * inner;
    let outer = shape[..axis]
        .iter()
        .map(|dimension| *dimension as usize)
        .product::<usize>();
    shape[axis] += next.shape()[axis];
    let dtype = previous.dtype();
    let element_size = dtype.byte_size();
    let left = previous.as_raw_bytes()?;
    let right = next.as_raw_bytes()?;
    let mut data = Vec::with_capacity(left.len() + right.len());
    for row in 0..outer {
        data.extend_from_slice(
            &left[row * left_width * element_size..(row + 1) * left_width * element_size],
        );
        data.extend_from_slice(
            &right[row * right_width * element_size..(row + 1) * right_width * element_size],
        );
    }
    Value::from_raw_bytes(data, &shape, dtype).map_err(Into::into)
}

/// Axis an append emit grows along: the declared one, or the final axis.
pub(super) fn append_axis(axis: Option<usize>, value: &Value) -> usize {
    axis.unwrap_or_else(|| value.shape().len().saturating_sub(1))
}

pub(super) fn emit_chunk_contract(
    output: &nxrt_metadata::TensorContract,
    emitted: &Value,
    axis: Option<usize>,
) -> anyhow::Result<nxrt_metadata::TensorContract> {
    emit_chunk_contract_for_shape(output, emitted.shape(), axis)
}

pub(crate) fn emit_chunk_contract_for_shape(
    output: &TensorContract,
    emitted_shape: &[i64],
    axis: Option<usize>,
) -> anyhow::Result<TensorContract> {
    let mut contract = output.clone();
    let shape = &mut contract.shape;
    let index = axis.unwrap_or(shape.len().saturating_sub(1));
    anyhow::ensure!(
        index < shape.len() && index < emitted_shape.len(),
        "workflow prefix/append emit axis {index} exceeds the value rank"
    );
    shape[index] = TensorDimension::Fixed(emitted_shape[index]);
    Ok(contract)
}

pub(super) fn slice_workflow_prefix(
    value: &Value,
    valid_length: usize,
    axis: Option<usize>,
) -> anyhow::Result<Value> {
    let mut shape = value.shape().to_vec();
    let rank = shape.len();
    anyhow::ensure!(
        rank >= 1,
        "workflow emit valid_length requires a value with rank >= 1"
    );
    let index = axis.unwrap_or(rank - 1);
    anyhow::ensure!(
        index < rank,
        "workflow emit valid_length axis {index} exceeds rank {rank}"
    );
    let available =
        usize::try_from(shape[index]).context("workflow emit has a negative growth axis")?;
    if valid_length > available {
        anyhow::bail!(
            "workflow emit valid_length {valid_length} exceeds growth-axis extent {available}"
        );
    }
    let inner = shape[index + 1..]
        .iter()
        .map(|dimension| usize::try_from(*dimension))
        .collect::<Result<Vec<_>, _>>()
        .context("workflow emit has a negative dimension")?
        .into_iter()
        .product::<usize>();
    let outer = shape[..index]
        .iter()
        .map(|dimension| usize::try_from(*dimension))
        .collect::<Result<Vec<_>, _>>()
        .context("workflow emit has a negative dimension")?
        .into_iter()
        .product::<usize>();
    let dtype = value.dtype();
    let element_size = dtype.byte_size();
    let source = value.to_raw_bytes()?;
    let kept = valid_length * inner;
    let stride = available * inner;
    let mut data = Vec::with_capacity(outer * kept * element_size);
    for row in 0..outer {
        let start = row * stride * element_size;
        data.extend_from_slice(&source[start..start + kept * element_size]);
    }
    shape[index] = i64::try_from(valid_length).context("workflow emit valid_length exceeds i64")?;
    Value::from_raw_bytes(data, &shape, dtype).map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn emit_workflow_rows(
    values: &mut PipelineTensors,
    tensor: &Value,
    value_name: &str,
    output: &str,
    output_contract: &nxrt_metadata::TensorContract,
    mode: &WorkflowEmitMode,
    guards: Option<&[bool]>,
    lengths: Option<&[usize]>,
    axis: Option<usize>,
    emit_counts: &mut HashMap<String, usize>,
    telemetry: &mut WorkflowRunTelemetry,
    symbols: &HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
) -> anyhow::Result<()> {
    emit_workflow_rows_with_publications(
        values,
        tensor,
        value_name,
        output,
        output_contract,
        mode,
        guards,
        lengths,
        axis,
        emit_counts,
        None,
        &mut None,
        telemetry,
        symbols,
        dynamic_symbols,
        false,
    )
    .map(|_| ())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_workflow_rows_with_publications(
    values: &mut PipelineTensors,
    tensor: &Value,
    value_name: &str,
    output: &str,
    output_contract: &nxrt_metadata::TensorContract,
    mode: &WorkflowEmitMode,
    guards: Option<&[bool]>,
    lengths: Option<&[usize]>,
    axis: Option<usize>,
    emit_counts: &mut HashMap<String, usize>,
    stream: Option<&str>,
    publication_journal: &mut Option<OutputPublicationJournal>,
    telemetry: &mut WorkflowRunTelemetry,
    symbols: &HashMap<String, i64>,
    dynamic_symbols: &std::collections::HashSet<String>,
    observe_generation_tokens: bool,
) -> anyhow::Result<Vec<Vec<crate::TokenId>>> {
    let rows = tensor
        .shape()
        .first()
        .copied()
        .context("per-row workflow emit requires rank >= 1")?;
    let rows = usize::try_from(rows).context("workflow emit has a negative batch dimension")?;
    for cardinality in [guards.map(<[bool]>::len), lengths.map(<[usize]>::len)]
        .into_iter()
        .flatten()
    {
        anyhow::ensure!(
            cardinality == 1 || cardinality == rows,
            "workflow emit row control has {cardinality} values for batch {rows}"
        );
    }
    let mut row_names = vec![String::new(); rows];
    let mut staged_generation_tokens = Vec::new();
    for row in 0..rows {
        let active = guards.is_none_or(|values| values[if values.len() == 1 { 0 } else { row }]);
        if !active {
            continue;
        }
        let length = lengths.map(|values| values[if values.len() == 1 { 0 } else { row }]);
        let emitted = slice_workflow_row(tensor, row, length, axis)?;
        let validation_contract = if length.is_some() || matches!(mode, WorkflowEmitMode::Append) {
            emit_chunk_contract(output_contract, &emitted, axis)?
        } else {
            output_contract.clone()
        };
        let mut row_symbols = symbols.clone();
        if let Some(TensorDimension::Symbol(batch)) = validation_contract.shape.first() {
            row_symbols.insert(batch.clone(), 1);
        }
        validate_workflow_value(
            value_name,
            &emitted,
            &validation_contract,
            &mut row_symbols,
            dynamic_symbols,
        )?;
        let row_output = format!("{output}.row.{row}");
        if let Some(generation) = telemetry
            .generation_output
            .as_mut()
            .filter(|generation| generation.name == output)
        {
            generation.validate_chunk(Some(row), &emitted, values.get(&row_output), mode, axis)?;
        }
        if observe_generation_tokens {
            staged_generation_tokens.push(
                emitted
                    .to_vec_i64()?
                    .into_iter()
                    .map(|token| {
                        u32::try_from(token).context("the workflow emitted a token outside uint32")
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?,
            );
        }
        if let Some(journal) = publication_journal.as_mut() {
            journal
                .publish(output, stream, mode, Some(clone_value(&emitted)?))
                .with_context(|| {
                    format!(
                        "workflow row {row} emit {mode:?} at output '{output}' cannot publish \
                         its output envelope"
                    )
                })?;
        }
        if telemetry.first_emit_ns.is_none() {
            telemetry.first_emit_ns = telemetry
                .started
                .map(|started| started.elapsed().as_nanos());
        }
        telemetry.emit_events += 1;
        telemetry.emitted_elements += emitted.numel() as u64;
        telemetry.record_output_publication(output);
        row_names[row] = row_output.clone();
        match mode {
            WorkflowEmitMode::Replace => {
                values.insert(row_output, emitted);
            }
            WorkflowEmitMode::Append => {
                let appended = retain_append_value(
                    values.get(&row_output),
                    emitted,
                    axis,
                    publication_journal
                        .as_ref()
                        .is_some_and(|journal| journal.is_partition_output(output)),
                )?;
                values.insert(row_output, appended);
            }
            WorkflowEmitMode::Event => {
                let index = emit_counts.entry(row_output.clone()).or_default();
                values.insert(format!("{row_output}.{index}"), clone_value(&emitted)?);
                *index += 1;
                values.insert(row_output, emitted);
            }
            WorkflowEmitMode::Retract | WorkflowEmitMode::Finalize => {
                unreachable!("control publication does not emit rows")
            }
        }
    }
    // Row names are positional, so an inactive row keeps its slot and the
    // runtime can still map result row i onto its own request table.
    let entry = telemetry
        .row_outputs
        .entry(output.to_string())
        .or_insert_with(|| vec![String::new(); rows]);
    if entry.len() < rows {
        entry.resize(rows, String::new());
    }
    for (row, name) in row_names.into_iter().enumerate() {
        if !name.is_empty() {
            entry[row] = name;
        }
    }
    Ok(staged_generation_tokens)
}

pub(super) fn slice_workflow_row(
    value: &Value,
    row: usize,
    valid_length: Option<usize>,
    axis: Option<usize>,
) -> anyhow::Result<Value> {
    let mut shape = value.shape().to_vec();
    let rows = usize::try_from(
        *shape
            .first()
            .context("per-row workflow emit requires rank >= 1")?,
    )
    .context("workflow emit has a negative batch dimension")?;
    anyhow::ensure!(row < rows, "workflow emit row {row} exceeds batch {rows}");
    let row_elements = value.numel() / rows;
    let element_size = value.dtype().byte_size();
    let source = value.to_raw_bytes()?;
    let start = row * row_elements * element_size;
    let row_value = Value::from_raw_bytes(
        source[start..start + row_elements * element_size].to_vec(),
        &{
            shape[0] = 1;
            shape
        },
        value.dtype(),
    )?;
    match valid_length {
        Some(length) => slice_workflow_prefix(&row_value, length, axis),
        None => Ok(row_value),
    }
}

pub(super) fn merge_inactive_rows(
    current: &Value,
    next: &Value,
    active: &[bool],
    state: &nxrt_metadata::WorkflowStateCell,
) -> anyhow::Result<Value> {
    if active.len() == 1 || active.iter().all(|active| *active) {
        return clone_value(next);
    }
    anyhow::ensure!(current.dtype() == next.dtype());
    anyhow::ensure!(current.shape().len() == next.shape().len());
    let batch_axis = state
        .contract
        .batch_layout
        .request_axis()
        .context("mixed active row carry must be request-aligned")?;
    let rows = usize::try_from(
        *current
            .shape()
            .get(batch_axis)
            .context("mixed active row carry batch axis exceeds tensor rank")?,
    )?;
    let expansion = state.contract.batch_layout.request_expansion_factor();
    anyhow::ensure!(
        expansion > 0,
        "mixed active row carry has a zero request expansion factor"
    );
    anyhow::ensure!(
        active.len().saturating_mul(expansion) == rows,
        "loop active mask has {} requests with expansion {expansion} for state batch {rows}",
        active.len(),
    );
    anyhow::ensure!(
        next.shape().get(batch_axis) == current.shape().get(batch_axis),
        "mixed active row carry changed its request-aligned axis"
    );
    for (axis, (before, after)) in current.shape().iter().zip(next.shape()).enumerate() {
        if before != after {
            anyhow::ensure!(
                matches!(
                    &state.recurrence,
                    nxrt_metadata::ShapeRecurrence::Growing {
                        axis: growing_axis,
                        ..
                    } if *growing_axis == axis && after > before
                ),
                "mixed active rows require equal dense shapes or declared monotonic growth"
            );
        }
    }

    let current_shape = current
        .shape()
        .iter()
        .map(|dimension| usize::try_from(*dimension))
        .collect::<Result<Vec<_>, _>>()?;
    let next_shape = next
        .shape()
        .iter()
        .map(|dimension| usize::try_from(*dimension))
        .collect::<Result<Vec<_>, _>>()?;
    let dense_strides = |shape: &[usize]| -> anyhow::Result<Vec<usize>> {
        let mut strides = vec![1usize; shape.len()];
        for axis in (0..shape.len().saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1]
                .checked_mul(shape[axis + 1])
                .context("workflow carry stride overflowed")?;
        }
        Ok(strides)
    };
    let current_strides = dense_strides(&current_shape)?;
    let next_strides = dense_strides(&next_shape)?;
    let element_size = current.dtype().byte_size();
    let current_bytes = current.to_raw_bytes()?;
    // A dense tensor has one physical extent for the whole batch. Declared
    // growth therefore allocates the new extent for inactive rows too: retain
    // the producer's new suffix, but restore every coordinate that existed in
    // the inactive row's prior semantic state.
    let mut merged = next.to_raw_bytes()?;
    for current_index in 0..current.numel() {
        let row = (current_index / current_strides[batch_axis]) % current_shape[batch_axis];
        if active[row / expansion] {
            continue;
        }
        let mut remainder = current_index;
        let mut next_index = 0usize;
        for axis in 0..current_shape.len() {
            let coordinate = remainder / current_strides[axis];
            remainder %= current_strides[axis];
            next_index = next_index
                .checked_add(
                    coordinate
                        .checked_mul(next_strides[axis])
                        .context("workflow carry index overflowed")?,
                )
                .context("workflow carry index overflowed")?;
        }
        let current_offset = current_index
            .checked_mul(element_size)
            .context("workflow carry byte offset overflowed")?;
        let next_offset = next_index
            .checked_mul(element_size)
            .context("workflow carry byte offset overflowed")?;
        let current_end = current_offset
            .checked_add(element_size)
            .context("workflow carry byte range overflowed")?;
        let next_end = next_offset
            .checked_add(element_size)
            .context("workflow carry byte range overflowed")?;
        merged[next_offset..next_end].copy_from_slice(&current_bytes[current_offset..current_end]);
    }
    Value::from_raw_bytes(merged, next.shape(), next.dtype()).map_err(Into::into)
}

pub(super) fn share_workflow_value(
    values: &mut PipelineTensors,
    name: &str,
) -> anyhow::Result<Value> {
    if let Some(alias) = values.get(name).and_then(Value::try_alias_clone) {
        return alias.with_context(|| format!("workflow value '{name}' cannot retain its alias"));
    }
    let owner = values
        .remove(name)
        .with_context(|| format!("workflow value '{name}' is unavailable"))?;
    let shape = owner.shape().to_vec();
    let retained = Value::into_alias_with_shape(owner, &shape)?;
    let shared = retained
        .try_alias_clone()
        .context("new workflow value alias must retain its shared owner")??;
    values.insert(name.to_string(), retained);
    Ok(shared)
}

pub(super) fn workflow_active_rows_without_inspection(
    values: &PipelineTensors,
    name: &str,
) -> anyhow::Result<Vec<bool>> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow predicate value '{name}' is unavailable"))?;
    anyhow::ensure!(
        value.dtype() == DataType::Bool,
        "workflow predicate '{name}' must have bool dtype"
    );
    anyhow::ensure!(
        value.shape().len() <= 1,
        "workflow predicate '{name}' must be a scalar or rank-one row tensor"
    );
    let rows = value
        .shape()
        .first()
        .copied()
        .map(usize::try_from)
        .transpose()?
        .unwrap_or(1);
    anyhow::ensure!(rows > 0, "workflow predicate '{name}' must not be empty");
    Ok(vec![true; rows])
}

pub(super) fn workflow_bool_rows(
    values: &PipelineTensors,
    name: &str,
) -> anyhow::Result<Vec<bool>> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow predicate value '{name}' is unavailable"))?;
    anyhow::ensure!(
        value.dtype() == DataType::Bool,
        "workflow predicate '{name}' must have bool dtype"
    );
    let data = value.to_raw_bytes()?;
    anyhow::ensure!(
        !data.is_empty() && value.shape().len() <= 1,
        "workflow predicate '{name}' must be a scalar or rank-one row tensor"
    );
    Ok(data.into_iter().map(|value| value != 0).collect())
}

pub(super) fn workflow_usize_rows(
    values: &PipelineTensors,
    name: &str,
) -> anyhow::Result<Vec<usize>> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow integer control '{name}' is unavailable"))?;
    anyhow::ensure!(
        value.shape().len() <= 1,
        "workflow integer control '{name}' must be scalar or rank one"
    );
    let bytes = value.to_raw_bytes()?;
    let width = value.dtype().byte_size();
    anyhow::ensure!(
        width > 0 && !bytes.is_empty() && bytes.len() % width == 0,
        "workflow integer control '{name}' must contain at least one value"
    );
    (0..bytes.len() / width)
        .map(|index| {
            let start = index * width;
            let mut one = PipelineTensors::new();
            one.insert(
                name.to_string(),
                Value::from_raw_bytes(bytes[start..start + width].to_vec(), &[], value.dtype())?,
            );
            workflow_scalar_usize(&one, name)
        })
        .collect()
}

/// Read the runtime-minted row selection, if the workflow declares one.
///
/// The selection is a gather of source positions within the current batch. It
/// is minted by the runtime scheduler each step and is deliberately opaque:
/// nothing in it identifies a request, a slot, or an epoch.
pub(super) fn workflow_row_selection(
    workflow: &nxrt_metadata::WorkflowSpec,
    values: &PipelineTensors,
) -> anyhow::Result<Option<Vec<usize>>> {
    let Some(name) = workflow_row_selection_name(workflow) else {
        return Ok(None);
    };
    let Some(value) = values.get(name) else {
        return Ok(None);
    };
    let rows = value
        .to_vec_i64()
        .with_context(|| format!("row selection input '{name}' must be host int64"))?;
    rows.into_iter()
        .map(|row| {
            usize::try_from(row).with_context(|| {
                format!("row selection input '{name}' contains negative source row {row}")
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()
        .map(Some)
}

pub(super) fn workflow_row_plan(
    workflow: &nxrt_metadata::WorkflowSpec,
    values: &PipelineTensors,
    request_count: usize,
) -> anyhow::Result<Option<super::RowPlan>> {
    workflow_row_selection(workflow, values)?
        .map(|selection| super::RowPlan::select(request_count, selection))
        .transpose()
}

pub(super) fn active_generation_request_count(
    active_rows: &[bool],
    row_plan: Option<&super::RowPlan>,
    request_count: usize,
) -> anyhow::Result<usize> {
    let active_rows = match active_rows {
        [active] => vec![*active; request_count],
        rows if rows.len() == request_count => rows.to_vec(),
        rows => anyhow::bail!(
            "workflow serving active control has {} rows for {request_count} logical requests; \
             provide one broadcast value or one value per request",
            rows.len()
        ),
    };
    Ok(match row_plan {
        Some(plan) => plan
            .selected_rows()
            .into_iter()
            .filter(|row| active_rows[*row])
            .count(),
        None => active_rows.into_iter().filter(|active| *active).count(),
    })
}

pub(super) fn workflow_row_selection_name(workflow: &nxrt_metadata::WorkflowSpec) -> Option<&str> {
    workflow
        .inputs
        .iter()
        .find(|(_, input)| {
            matches!(
                &input.role,
                nxrt_metadata::SemanticInputRole::Runtime { role, .. }
                    if *role == RuntimeInputRole::RowSelection
            )
        })
        .map(|(name, _)| name.as_str())
}

/// Component invocations reachable from a node, in order.
///
/// An execution island keeps its pre-fusion node as a fallback, which is the
/// only place the original per-component port bindings survive; fusion rewrites
/// them into one flat session signature.
pub(super) fn invoke_bindings(node: &WorkflowNode) -> Vec<(&str, &BTreeMap<String, String>)> {
    match node {
        WorkflowNode::Invoke {
            component, inputs, ..
        } => vec![(component.as_str(), inputs)],
        WorkflowNode::Sequence { nodes } => nodes.iter().flat_map(invoke_bindings).collect(),
        _ => Vec::new(),
    }
}

pub(super) fn workflow_scalar_usize(values: &PipelineTensors, name: &str) -> anyhow::Result<usize> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow scalar value '{name}' is unavailable"))?;
    if value.shape().iter().try_fold(1usize, |size, dimension| {
        usize::try_from(*dimension)
            .ok()
            .and_then(|dimension| size.checked_mul(dimension))
    }) != Some(1)
    {
        anyhow::bail!("workflow scalar '{name}' must contain exactly one value");
    }
    let data = value.to_raw_bytes()?;
    let signed = |value: i128| {
        usize::try_from(value)
            .with_context(|| format!("workflow scalar '{name}' must be non-negative"))
    };
    let unsigned = |value: u128| {
        usize::try_from(value).with_context(|| format!("workflow scalar '{name}' exceeds usize"))
    };
    match value.dtype() {
        DataType::Int8 => signed(i8::from_ne_bytes([data[0]]) as i128),
        DataType::Int16 => signed(i16::from_ne_bytes(data[..2].try_into()?) as i128),
        DataType::Int32 => signed(i32::from_ne_bytes(data[..4].try_into()?) as i128),
        DataType::Int64 => signed(i64::from_ne_bytes(data[..8].try_into()?) as i128),
        DataType::Uint8 => unsigned(u8::from_ne_bytes([data[0]]) as u128),
        DataType::Uint16 => unsigned(u16::from_ne_bytes(data[..2].try_into()?) as u128),
        DataType::Uint32 => unsigned(u32::from_ne_bytes(data[..4].try_into()?) as u128),
        DataType::Uint64 => unsigned(u64::from_ne_bytes(data[..8].try_into()?) as u128),
        dtype => {
            anyhow::bail!("workflow scalar '{name}' must have an integer dtype, got {dtype:?}")
        }
    }
}

pub(super) fn workflow_scalar_bool(values: &PipelineTensors, name: &str) -> anyhow::Result<bool> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow predicate value '{name}' is unavailable"))?;
    match value.dtype() {
        DataType::Bool => {
            let data = value.to_raw_bytes()?;
            let [scalar] = data.as_slice() else {
                anyhow::bail!("workflow bool predicate '{name}' must contain exactly one value");
            };
            Ok(*scalar != 0)
        }
        _ => {
            let data = value.to_vec_i64()?;
            let [scalar] = data.as_slice() else {
                anyhow::bail!("workflow integer predicate '{name}' must contain exactly one value");
            };
            Ok(*scalar != 0)
        }
    }
}

pub(super) fn workflow_scalar_key(values: &PipelineTensors, name: &str) -> anyhow::Result<String> {
    let value = values
        .get(name)
        .with_context(|| format!("workflow branch value '{name}' is unavailable"))?;
    if value.dtype() == DataType::Bool {
        return Ok(workflow_scalar_bool(values, name)?.to_string());
    }
    let data = value.to_vec_i64()?;
    let [scalar] = data.as_slice() else {
        anyhow::bail!("workflow branch tensor '{name}' must contain exactly one value");
    };
    Ok(scalar.to_string())
}
