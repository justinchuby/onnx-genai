//! Decode backend selection and native-request routing.

use super::*;

/// Explicit Native-only profiles cannot be silently ignored by ORT.
pub(crate) fn admit_native_only_device_backend(
    config: EngineConfig,
) -> anyhow::Result<EngineConfig> {
    let profile = match config.native_device {
        Some(crate::NativeDecodeDevice::HybridExperts { .. }) => "hybrid expert offloading",
        Some(crate::NativeDecodeDevice::TrustedDevicePlugin(_)) => {
            "trusted Device plugin execution"
        }
        _ => return Ok(config),
    };
    anyhow::ensure!(
        requested_decode_backend(config.decode_backend)? != EngineDecodeBackend::Ort,
        "{profile} requires the Native backend; select decode_backend=Native and remove an ONNX_GENAI_BACKEND=ort override instead of silently running CPU/ORT"
    );
    #[cfg(feature = "native-backend")]
    {
        let mut config = config;
        config.decode_backend = EngineDecodeBackend::Native;
        Ok(config)
    }
    #[cfg(not(feature = "native-backend"))]
    anyhow::bail!(
        "{profile} requires the native-backend build feature; rebuild with Native support before selecting this profile"
    )
}

/// Startup factor files explicitly require the proven Native low-rank capability.
/// Resolve Auto/environment precedence once before workflow preflight; an explicit
/// ORT choice and an unavailable build capability both fail without a fallback.
pub(crate) fn admit_startup_lora_backend(config: EngineConfig) -> anyhow::Result<EngineConfig> {
    if config.startup_lora.is_empty() {
        return Ok(config);
    }
    let requested = requested_decode_backend(config.decode_backend)?;
    anyhow::ensure!(
        requested != EngineDecodeBackend::Ort,
        "--lora/--lora-scaled startup registration requires Native CPU low-rank target execution; select --backend native and --device cpu instead of the unsupported ORT reference path"
    );
    if let Some(device) = &config.native_device {
        anyhow::ensure!(
            *device == crate::NativeDecodeDevice::Cpu,
            "--lora/--lora-scaled startup registration requires Native CPU, received device {device:?}; explicitly select --device cpu instead of an implicit device fallback"
        );
    }
    #[cfg(feature = "native-backend")]
    {
        let mut config = config;
        config.decode_backend = EngineDecodeBackend::Native;
        Ok(config)
    }
    #[cfg(not(feature = "native-backend"))]
    {
        anyhow::bail!(
            "--lora/--lora-scaled requires the native-backend build feature; rebuild nxrt with --features native-backend and select Native CPU before registering adapter files"
        )
    }
}

/// A declared keyed container is a Native execution requirement, not a hint.
pub(crate) fn admit_keyed_weight_backend(
    requested: EngineDecodeBackend,
    declared: bool,
) -> anyhow::Result<EngineDecodeBackend> {
    if !declared {
        return Ok(requested);
    }
    anyhow::ensure!(
        requested != EngineDecodeBackend::Ort,
        "graph_weights requires the Native backend; select --backend native or materialize ordinary ONNX external data for the ORT reference backend"
    );
    #[cfg(feature = "native-backend")]
    {
        Ok(EngineDecodeBackend::Native)
    }
    #[cfg(not(feature = "native-backend"))]
    {
        anyhow::bail!(
            "graph_weights requires the native-backend build feature; rebuild with Native support or export ordinary ONNX external data"
        )
    }
}

pub(crate) fn resolve_decode_backend(
    model_path: &Path,
    requested: EngineDecodeBackend,
    keyed_weights: bool,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<EngineDecodeBackend> {
    let requested =
        admit_keyed_weight_backend(requested_decode_backend(requested)?, keyed_weights)?;
    match requested {
        EngineDecodeBackend::Ort => Ok(EngineDecodeBackend::Ort),
        EngineDecodeBackend::Native => {
            #[cfg(feature = "native-backend")]
            {
                Ok(EngineDecodeBackend::Native)
            }
            #[cfg(not(feature = "native-backend"))]
            {
                let _ = (model_path, limits);
                anyhow::bail!(
                    "native decoder backend was requested, but this binary was not built with \
                     native decoder support. Rebuild the CLI with \
                     `cargo build -p onnx-genai-cli --features native-backend` for the native \
                     CPU/backend path, or `--features native-cuda` when you need the native CUDA \
                     EP. To run this model on ONNX Runtime instead, pass --backend ort, set \
                     decode_backend = EngineDecodeBackend::Ort, or set ONNX_GENAI_BACKEND=ort."
                )
            }
        }
        EngineDecodeBackend::Auto => {
            if model_requires_native_backend(model_path, limits)? {
                #[cfg(feature = "native-backend")]
                {
                    return Ok(EngineDecodeBackend::Native);
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    anyhow::bail!(
                        "model contains native-only operators (pkg.nxrt._private::BlockQuantizedMatMul); \
                         rebuild the CLI with --features native-backend (or --features \
                         native-cuda for the native CUDA EP) and select \
                         decode_backend = EngineDecodeBackend::Native \
                         (or ONNX_GENAI_BACKEND=native)"
                    );
                }
            }
            Ok(EngineDecodeBackend::Ort)
        }
    }
}

pub(crate) fn parse_backend_env(value: &str) -> anyhow::Result<EngineDecodeBackend> {
    value.parse::<EngineDecodeBackend>().map_err(|_| {
        anyhow::anyhow!("invalid ONNX_GENAI_BACKEND={value:?}; expected one of: auto, ort, native")
    })
}

pub(crate) fn requested_decode_backend_with_env(
    requested: EngineDecodeBackend,
    env_lookup: impl FnOnce() -> anyhow::Result<Option<String>>,
) -> anyhow::Result<EngineDecodeBackend> {
    if requested != EngineDecodeBackend::Auto {
        return Ok(requested);
    }
    env_lookup()?.map_or(Ok(EngineDecodeBackend::Auto), |value| {
        parse_backend_env(&value)
    })
}

pub(crate) fn requested_decode_backend(
    requested: EngineDecodeBackend,
) -> anyhow::Result<EngineDecodeBackend> {
    requested_decode_backend_with_env(requested, || match std::env::var("ONNX_GENAI_BACKEND") {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(anyhow::anyhow!(
            "failed to read ONNX_GENAI_BACKEND: {error}"
        )),
    })
}

pub(crate) fn ort_to_native_hint() -> &'static str {
    "ONNX Runtime could not load this model; if it requires native execution, \
     set decode_backend = EngineDecodeBackend::Native (or ONNX_GENAI_BACKEND=native)"
}

pub(crate) fn native_to_ort_hint() -> &'static str {
    "if this model uses operators unsupported by the native backend, \
     set decode_backend = EngineDecodeBackend::Ort (or ONNX_GENAI_BACKEND=ort) \
     to run this model on ONNX Runtime; packages declaring graph_weights first \
     require an export with ordinary ONNX external data and no graph_weights bindings"
}

pub(crate) fn augment_backend_error<T>(
    result: anyhow::Result<T>,
    backend: EngineDecodeBackend,
) -> anyhow::Result<T> {
    let hint = match backend {
        EngineDecodeBackend::Ort => ort_to_native_hint(),
        EngineDecodeBackend::Native => native_to_ort_hint(),
        EngineDecodeBackend::Auto => unreachable!("the selected backend cannot be Auto"),
    };
    result.with_context(|| hint)
}

pub(crate) fn model_requires_native_backend(
    model_path: &Path,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<bool> {
    #[cfg(feature = "native-backend")]
    {
        let bytes =
            onnx_runtime_loader::read_model_binary(model_path, limits).with_context(|| {
                format!(
                    "Failed to inspect model '{}' for native operators",
                    model_path.display()
                )
            })?;
        let model = onnx_runtime_loader::proto::decode_model(bytes.as_slice(), limits)
            .context("Failed to parse ONNX model while selecting decoder backend")?;
        Ok(model_proto_requires_native_backend(&model))
    }
    #[cfg(not(feature = "native-backend"))]
    {
        let _ = (model_path, limits);
        Ok(false)
    }
}

#[cfg(feature = "native-backend")]
pub(crate) fn model_proto_requires_native_backend(
    model: &onnx_runtime_loader::proto::ModelProto,
) -> bool {
    const DOMAIN: &str = "pkg.nxrt._private";
    const OP_TYPE: &str = "BlockQuantizedMatMul";
    const OPSET_VERSION: i64 = 1;

    let supports_native_opset = model
        .opset_import
        .iter()
        .any(|opset| opset.domain == DOMAIN && opset.version == OPSET_VERSION);
    supports_native_opset
        && model.graph.as_ref().is_some_and(|graph| {
            graph
                .node
                .iter()
                .any(|node| node.domain == DOMAIN && node.op_type == OP_TYPE)
        })
}

/// A map checkpoint is meaningful only for the Native decoder participant that
/// owns its physical commit and immutable logical history.
pub(crate) fn admit_stateful_ngram_backend(
    mode: &SpeculativeMode,
    native_decoder: bool,
) -> anyhow::Result<()> {
    let name = match mode {
        SpeculativeMode::NgramMap(config) => config.kind().as_str(),
        SpeculativeMode::NgramMod(_) => "ngram-mod",
        _ => return Ok(()),
    };
    anyhow::ensure!(
        native_decoder,
        "{name} requires an ordinary Native decoder with committed proposer/history ownership; select --backend native and a declared decoder workflow, or --spec-type none for the ORT reference/composite workflow path"
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
pub(crate) fn reject_native_request_speculation(options: &GenerateOptions) -> anyhow::Result<()> {
    // A width override has meaning only with an actual selected proposal
    // policy. Every public proposal family now has a Native graph/host driver.
    if options.num_speculative_tokens.is_some()
        && matches!(
            options.speculative_mode.as_ref(),
            None | Some(SpeculativeMode::None)
        )
    {
        anyhow::bail!(
            "native decoder backend requires an implemented speculative_mode for num_speculative_tokens; select prompt-lookup, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod or admitted Draft/MTP/EAGLE, or remove the width override"
        );
    }
    Ok(())
}

/// Prompt-lookup speculation parameters resolved for a native request.
#[cfg(feature = "native-backend")]
pub(crate) struct NativeSpeculationPlan {
    pub(crate) kind: NativeSpeculationKind,
    pub(crate) width: usize,
}

#[cfg(feature = "native-backend")]
#[derive(Clone, Copy)]
pub(crate) enum NativeSpeculationKind {
    PromptLookup { ngram: usize, max_tokens: usize },
    NgramSimple(crate::config::NgramSimpleConfig),
    NgramMap(crate::NgramMapConfig),
    NgramMod(crate::NgramModConfig),
    Draft,
    Eagle,
    Mtp,
    Qwen4Mtp,
    DFlash2,
    Dmtp,
    GgufEagle3,
}

/// Decide whether a native request should run through the speculative driver.
///
/// Prompt lookup can verify the real greedy target distribution one position at
/// a time, including processor feedback and probability reporting. Other
/// proposers retain their explicit raw-greedy/no-feedback/no-logprobs admission;
/// their guaranteed seeds and batched acceptance depend on that proof.
/// Non-greedy requests remain outside this deterministic verification policy.
#[cfg(feature = "native-backend")]
pub(crate) fn native_speculation_plan(
    options: &GenerateOptions,
    chain: &crate::logits::ProcessorChain,
) -> Option<NativeSpeculationPlan> {
    let (kind, default_width) = match options.speculative_mode.as_ref()? {
        SpeculativeMode::PromptLookup { ngram, max_tokens } => (
            NativeSpeculationKind::PromptLookup {
                ngram: *ngram,
                max_tokens: *max_tokens,
            },
            *max_tokens,
        ),
        SpeculativeMode::NgramSimple(config) => (
            NativeSpeculationKind::NgramSimple(*config),
            config.size_m() + 1,
        ),
        SpeculativeMode::NgramMap(config) => (
            NativeSpeculationKind::NgramMap(*config),
            config.draft_width().get() + 1,
        ),
        SpeculativeMode::NgramMod(config) if config.maximum_draft().get() > 0 => (
            NativeSpeculationKind::NgramMod(*config),
            config.maximum_draft().get() + 1,
        ),
        SpeculativeMode::DraftModel => (
            NativeSpeculationKind::Draft,
            options.num_speculative_tokens.unwrap_or(1),
        ),
        SpeculativeMode::Eagle3(config) => (
            NativeSpeculationKind::Eagle,
            config.num_speculative_tokens.saturating_add(1),
        ),
        SpeculativeMode::Mtp(config) => (
            NativeSpeculationKind::Mtp,
            config.num_speculative_tokens.saturating_add(1),
        ),
        SpeculativeMode::GgufMtp { draft_max } if *draft_max > 0 => {
            (NativeSpeculationKind::Qwen4Mtp, *draft_max)
        }
        SpeculativeMode::DFlash2 { draft_max } if *draft_max > 0 => {
            (NativeSpeculationKind::DFlash2, *draft_max)
        }
        SpeculativeMode::Dmtp { draft_max } if *draft_max >= 2 => {
            (NativeSpeculationKind::Dmtp, *draft_max)
        }
        SpeculativeMode::GgufEagle3 { draft_max } if *draft_max > 0 => {
            (NativeSpeculationKind::GgufEagle3, *draft_max)
        }
        _ => return None,
    };
    let greedy = options.selects_greedily();
    let canonical_prompt_lookup = matches!(kind, NativeSpeculationKind::PromptLookup { .. });
    let supports_stochastic_rejection = matches!(
        kind,
        NativeSpeculationKind::PromptLookup { .. }
            | NativeSpeculationKind::NgramSimple(_)
            | NativeSpeculationKind::Qwen4Mtp
            | NativeSpeculationKind::DFlash2
            | NativeSpeculationKind::Dmtp
            | NativeSpeculationKind::GgufEagle3
    );
    if greedy {
        if !canonical_prompt_lookup
            && (!chain.supports_raw_greedy_speculation() || options.top_logprobs.is_some())
        {
            return None;
        }
    } else if !supports_stochastic_rejection
        || crate::processors::device_sampling_plan(chain, options, false, false, true)
            != crate::processors::DeviceSamplingPlan::Sampled
    {
        return None;
    }
    let width = options
        .num_speculative_tokens
        .map(|value| {
            value.saturating_add(usize::from(matches!(
                kind,
                NativeSpeculationKind::Mtp | NativeSpeculationKind::Eagle
            )))
        })
        .unwrap_or(default_width)
        .max(1);
    Some(NativeSpeculationPlan { kind, width })
}

#[cfg(all(test, feature = "native-backend"))]
mod prediction_limit_tests {
    use super::*;
    #[test]
    fn prediction_time_limit_keeps_observation_only_speculation_but_not_logit_transforms()
    -> anyhow::Result<()> {
        let options = GenerateOptions {
            max_prediction_time: Some(std::time::Duration::from_millis(1)),
            speculative_mode: Some(SpeculativeMode::NgramSimple(crate::NgramSimpleConfig::new(
                1, 2, 1,
            )?)),
            ..Default::default()
        };
        let mut chain = crate::processors::build_processor_chain(
            &options,
            None,
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )?;
        assert!(native_speculation_plan(&options, &chain).is_some());
        chain.add(Box::new(crate::logits::StopSequenceProcessor::new(vec![
            crate::logits::StopSequence::Text("stop".into()),
        ])));
        assert!(native_speculation_plan(&options, &chain).is_some());
        chain.add(Box::new(crate::logits::TopKProcessor { top_k: 1 }));
        assert!(chain.preserves_argmax());
        assert!(
            native_speculation_plan(&options, &chain).is_none(),
            "rank preservation alone must not admit speculative logit transforms"
        );
        Ok(())
    }
    #[test]
    fn native_prompt_lookup_admits_canonical_feedback_and_probability_reporting()
    -> anyhow::Result<()> {
        let options = GenerateOptions {
            greedy: false,
            temperature: 0.0,
            speculative_mode: Some(SpeculativeMode::PromptLookup {
                ngram: 1,
                max_tokens: 4,
            }),
            top_logprobs: Some(3),
            adaptive_p: crate::AdaptivePConfig {
                target: 0.6,
                decay: 0.5,
            },
            sampler_order: Some(
                crate::SamplerSequence::new(vec![
                    crate::SamplerStage::AdaptiveP,
                    crate::SamplerStage::Temperature,
                ])
                .map_err(anyhow::Error::msg)?,
            ),
            ..Default::default()
        };
        let chain = crate::processors::build_processor_chain(
            &options,
            None,
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024),
            None,
            None,
        )?;
        assert!(!chain.supports_raw_greedy_speculation());
        assert!(native_speculation_plan(&options, &chain).is_some());
        let mut other = options.clone();
        other.speculative_mode = Some(SpeculativeMode::NgramSimple(crate::NgramSimpleConfig::new(
            1, 2, 1,
        )?));
        assert!(
            native_speculation_plan(&other, &chain).is_none(),
            "other proposers still require their actual raw-selection proof"
        );
        let mut stochastic = options;
        stochastic.temperature = 1.0;
        assert!(
            native_speculation_plan(&stochastic, &chain).is_none(),
            "greedy verification cannot substitute for a stochastic accept/reject algorithm"
        );
        Ok(())
    }

    #[test]
    fn native_speculation_accepts_only_explicit_static_greedy_processor_proofs()
    -> anyhow::Result<()> {
        use crate::logits::{LogitProcessor, ProcessorContext, TemperatureProcessor};
        let options = GenerateOptions {
            greedy: false,
            temperature: 0.0,
            speculative_mode: Some(SpeculativeMode::NgramSimple(crate::NgramSimpleConfig::new(
                1, 2, 1,
            )?)),
            ..Default::default()
        };
        let scope = crate::ProcessorAllocationScope::standalone(1024 * 1024);
        let chain = crate::processors::build_processor_chain(
            &options,
            None,
            false,
            None,
            scope.clone(),
            None,
            None,
        )?;
        assert!(
            !chain.is_empty(),
            "must test the actual HTTP-style zero-temperature stage, not greedy's omitted stages"
        );
        assert!(native_speculation_plan(&options, &chain).is_some());
        // Exhaust exact first-ID ties, exclusions, infinities, signed zero,
        // NaNs and all-excluded rows against the real processor.
        let processor = TemperatureProcessor {
            temperature: 0.0,
            dynamic: None,
        };
        assert!(processor.stateless_raw_greedy_equivalent());
        let values = [
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            1.0,
            f32::INFINITY,
            f32::NAN,
        ];
        for a in values {
            for b in values {
                for c in values {
                    let raw = [a, b, c];
                    let mut actual = raw;
                    let mut workspace =
                        processor.prepare(raw.len(), &ProcessorContext::default(), &scope)?;
                    processor.process(&mut actual, &ProcessorContext::default(), &mut workspace)?;
                    assert_eq!(
                        crate::sampling::sample_greedy(&raw),
                        crate::sampling::sample_greedy(&actual)
                    );
                }
            }
        }
        assert!(
            TemperatureProcessor {
                temperature: 0.0,
                dynamic: Some(crate::DynamicTemperatureConfig {
                    range: 0.0,
                    exponent: 1.0
                })
            }
            .stateless_raw_greedy_equivalent()
        );
        assert!(
            !TemperatureProcessor {
                temperature: 0.0,
                dynamic: Some(crate::DynamicTemperatureConfig {
                    range: 0.1,
                    exponent: 1.0
                })
            }
            .stateless_raw_greedy_equivalent()
        );
        assert!(
            !TemperatureProcessor {
                temperature: 1.0,
                dynamic: None
            }
            .stateless_raw_greedy_equivalent()
        );
        struct StatefulArgmax(std::sync::Arc<std::sync::atomic::AtomicUsize>);
        impl LogitProcessor for StatefulArgmax {
            fn process(
                &self,
                _: &mut [f32],
                _: &ProcessorContext,
                _: &mut crate::ProcessorWorkspace,
            ) -> anyhow::Result<()> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            }
            fn name(&self) -> &str {
                "custom-stateful-argmax"
            }
            fn preserves_argmax(&self) -> bool {
                true
            }
        }
        struct FeedbackObserver;
        impl LogitProcessor for FeedbackObserver {
            fn process(
                &self,
                _: &mut [f32],
                _: &ProcessorContext,
                _: &mut crate::ProcessorWorkspace,
            ) -> anyhow::Result<()> {
                Ok(())
            }
            fn name(&self) -> &str {
                "custom-feedback-observer"
            }
            fn preserves_argmax(&self) -> bool {
                true
            }
            fn only_observes_committed_output(&self) -> bool {
                true
            }
            fn needs_selection_feedback(&self) -> bool {
                true
            }
        }
        let process_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        for processor in [
            Box::new(StatefulArgmax(process_calls.clone())) as Box<dyn LogitProcessor>,
            Box::new(FeedbackObserver),
        ] {
            let mut chain = crate::logits::ProcessorChain::new(scope.clone());
            chain.add(processor);
            chain.process(&mut [0.0, 1.0], &ProcessorContext::default())?;
            assert!(
                native_speculation_plan(&options, &chain).is_none(),
                "argmax preservation or an observer claim cannot suppress real process/feedback semantics"
            );
        }
        assert_eq!(
            process_calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "the custom processor has actual per-call state that raw selection must not suppress"
        );
        for changed in [
            GenerateOptions {
                dynamic_temperature: Some(crate::DynamicTemperatureConfig {
                    range: 0.1,
                    exponent: 1.0,
                }),
                ..options.clone()
            },
            GenerateOptions {
                repetition_penalty: 1.1,
                ..options.clone()
            },
        ] {
            let chain = crate::processors::build_processor_chain(
                &changed,
                None,
                false,
                None,
                scope.clone(),
                None,
                None,
            )?;
            assert!(native_speculation_plan(&changed, &chain).is_none());
        }
        Ok(())
    }
}

#[cfg(test)]
mod keyed_backend_tests {
    use super::*;

    #[test]
    fn keyed_declarations_require_native_capability_and_preserve_explicit_selection() {
        for requested in [
            EngineDecodeBackend::Auto,
            EngineDecodeBackend::Native,
            EngineDecodeBackend::Ort,
        ] {
            assert_eq!(
                admit_keyed_weight_backend(requested, false).unwrap(),
                requested
            );
        }
        let error = admit_keyed_weight_backend(EngineDecodeBackend::Ort, true).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("graph_weights requires the Native backend")
        );
        for requested in [EngineDecodeBackend::Auto, EngineDecodeBackend::Native] {
            let result = admit_keyed_weight_backend(requested, true);
            #[cfg(feature = "native-backend")]
            assert_eq!(result.unwrap(), EngineDecodeBackend::Native);
            #[cfg(not(feature = "native-backend"))]
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("native-backend build feature")
            );
        }
    }
}

#[cfg(test)]
mod hybrid_expert_backend_tests {
    use super::*;

    fn device() -> crate::NativeDecodeDevice {
        crate::NativeDecodeDevice::HybridExperts {
            library: "missing-hybrid-target.dylib".into(),
            registration_name: None,
            session_options: Default::default(),
            provider_name: "test_target".into(),
            device_label: "test_device".into(),
            offload_graph: false,
            host_arenas: crate::NativePluginHostArenaCapacities {
                weights: onnx_runtime_ep_api::CapacityRange::exact(1 << 20),
                session_workspace: onnx_runtime_ep_api::CapacityRange::exact(1 << 20),
                step_workspace: onnx_runtime_ep_api::CapacityRange::exact(1 << 20),
            },
            cache: onnx_runtime_ep_api::ExpertCachePolicy::new(1 << 20, 0.5, 8).unwrap(),
        }
    }

    #[test]
    fn hybrid_expert_offloading_refuses_explicit_ort_before_model_loading() {
        let config = EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            native_device: Some(device()),
            ..Default::default()
        };
        let error = match admit_native_only_device_backend(config) {
            Ok(_) => panic!("ORT must not ignore an explicit hybrid expert request"),
            Err(error) => error.to_string(),
        };
        assert!(
            error.contains("hybrid expert offloading requires the Native backend"),
            "{error}"
        );
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn hybrid_expert_offloading_preserves_explicit_native_configuration() {
        for graph_offload in [false, true] {
            let mut selected = device();
            if let crate::NativeDecodeDevice::HybridExperts { offload_graph, .. } = &mut selected {
                *offload_graph = graph_offload;
            }
            let config = EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(selected.clone()),
                ..Default::default()
            };
            let actual = admit_native_only_device_backend(config).unwrap();
            assert_eq!(actual.decode_backend, EngineDecodeBackend::Native);
            assert_eq!(actual.native_device, Some(selected));
        }
    }

    #[test]
    fn hybrid_expert_missing_library_has_configuration_context() {
        let error = crate::native_decode_device::validate_hybrid_expert_configuration(&device())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("hybrid expert target plugin library"),
            "{error}"
        );
        assert!(error.contains("missing-hybrid-target.dylib"), "{error}");
    }
}
