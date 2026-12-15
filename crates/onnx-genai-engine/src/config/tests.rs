use super::*;

#[cfg(test)]
mod resource_limit_tests {
    use super::*;

    #[test]
    fn parses_integer_bytes_and_all_supported_units() {
        let cases = [
            ("42", 42),
            ("2KiB", 2 * 1024),
            ("2MiB", 2 * 1024 * 1024),
            ("2GiB", 2 * 1024 * 1024 * 1024),
            ("2KB", 2_000),
            ("2MB", 2_000_000),
            ("2GB", 2_000_000_000),
            ("1.5KiB", 1536),
        ];
        for (input, expected) in cases {
            assert_eq!(
                parse_resource_limit(input).unwrap(),
                ResourceLimit::Bytes(expected),
                "{input}"
            );
        }
    }

    #[test]
    fn parses_fraction_and_case_insensitive_auto() {
        assert_eq!(
            parse_resource_limit("0.5").unwrap(),
            ResourceLimit::Fraction(0.5)
        );
        assert_eq!(
            parse_resource_limit("1.0").unwrap(),
            ResourceLimit::Fraction(1.0)
        );
        assert_eq!(parse_resource_limit("AuTo").unwrap(), ResourceLimit::Auto);
    }

    #[test]
    fn rejects_out_of_range_fractions_unknown_units_and_invalid_numbers() {
        for input in ["1.01", "-0.1", "NaN", "inf"] {
            let error = parse_resource_limit(input).unwrap_err().to_string();
            assert!(error.contains("invalid resource limit"), "{error}");
            assert!(error.contains("use a byte count"), "{error}");
        }
        for input in ["8TiB", "8G", "8Gi", "8XB"] {
            let error = parse_resource_limit(input).unwrap_err().to_string();
            assert!(error.contains("not supported"), "{input}: {error}");
            assert!(error.contains("8GiB"), "{input}: {error}");
        }
        for input in ["GiB", "oneGiB", "-1GiB", "1e100GiB"] {
            let error = parse_resource_limit(input).unwrap_err().to_string();
            assert!(error.contains("invalid resource limit"), "{input}: {error}");
        }
    }

    #[test]
    fn rejects_integral_unit_overflow_at_exact_boundary() {
        let error = parse_resource_limit("17179869184GiB")
            .unwrap_err()
            .to_string();
        assert!(error.contains("overflows u64"), "{error}");
        assert!(error.contains("use a smaller byte quantity"), "{error}");
    }

    #[test]
    fn engine_config_defaults_to_scheduler_resource_defaults() {
        let config = EngineConfig::default();
        assert_eq!(config.decode_backend, EngineDecodeBackend::Native);
        assert_eq!(config.limits, ResourceLimits::default());
        assert!(!config.allow_runtime_override);
    }

    #[test]
    fn yaml_limits_parse_fraction_bytes_auto_null_and_override() {
        let config = EngineConfig::from_yaml(
            r#"
    serving:
      memory:
        limits:
          vram_limit: "0.5"
          host_ram_limit: "8GiB"
          disk_spill_limit: "auto"
          os_memory_reserve: "4GiB"
          allow_runtime_override: true
    "#,
        )
        .unwrap();
        assert_eq!(config.limits.vram_limit, ResourceLimit::Fraction(0.5));
        assert_eq!(
            config.limits.host_ram_limit,
            ResourceLimit::Bytes(8_u64 << 30)
        );
        assert_eq!(config.limits.disk_spill_limit, Some(ResourceLimit::Auto));
        assert_eq!(config.limits.os_memory_reserve, Some(4_u64 << 30));
        assert!(config.allow_runtime_override);

        let err = EngineConfig::from_yaml(
            "serving:\n  memory:\n    limits:\n      os_memory_reserve: 0.2\n",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("os_memory_reserve"), "{err}");

        let disabled = EngineConfig::from_yaml(
            "serving:\n  memory:\n    limits:\n      disk_spill_limit: null\n",
        )
        .unwrap();
        assert_eq!(disabled.limits.disk_spill_limit, None);
    }

    #[test]
    fn yaml_device_policy_is_loud_and_reaches_config() {
        let config = EngineConfig::from_yaml(
            "serving:\n  memory:\n    weights:\n      device_policy: gpu_layers:2\n",
        )
        .unwrap();
        assert_eq!(config.device_policy, DevicePolicy::GpuLayers(2));

        let error = EngineConfig::from_yaml(
            "serving:\n  memory:\n    weights:\n      device_policy: gpu_layerz:2\n",
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("failed to parse serving.memory.weights.device_policy"),
            "{error}"
        );
    }

    #[test]
    fn yaml_accepts_numeric_fraction_and_reports_field_context() {
        for (value, expected) in [("1.0", 1.0), ("0.5", 0.5)] {
            let config = EngineConfig::from_yaml(&format!(
                "serving:\n  memory:\n    limits:\n      vram_limit: {value}\n"
            ))
            .unwrap();
            assert_eq!(config.limits.vram_limit, ResourceLimit::Fraction(expected));
        }

        let error =
            EngineConfig::from_yaml("serving:\n  memory:\n    limits:\n      vram_limit: 1.5\n")
                .unwrap_err()
                .to_string();
        assert!(error.contains("vram_limit"), "{error}");
        assert!(error.contains("outside [0, 1]"), "{error}");
    }
}

impl From<Vec<TokenId>> for GeneratePrompt {
    fn from(value: Vec<TokenId>) -> Self {
        Self::TokenIds(value)
    }
}

#[cfg(test)]
mod sampling_defaults_tests {
    use super::*;
    use onnx_genai_metadata::GenerationDefaults;

    fn declared(do_sample: Option<bool>, temperature: Option<f32>) -> GenerationDefaults {
        GenerationDefaults {
            do_sample,
            temperature,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            num_beams: None,
            num_return_sequences: None,
            min_length: None,
            max_length: None,
            length_penalty: None,
            no_repeat_ngram_size: None,
            diversity_penalty: None,
            early_stopping: None,
        }
    }

    // Row 1: model declares sampling, caller is silent -> the model's regime is used.
    #[test]
    fn model_sampling_used_when_no_flags() {
        let mut options = GenerateOptions::default();
        let model = GenerationDefaults {
            top_p: Some(0.95),
            top_k: Some(40),
            ..declared(Some(true), Some(0.6))
        };
        options.resolve_sampling_defaults(Some(&model), &SamplingOverrides::default());
        assert!(!options.greedy, "model do_sample=true must disable greedy");
        assert_eq!(options.temperature, 0.6);
        assert_eq!(options.top_p, 0.95);
        assert_eq!(options.top_k, 40);
    }

    // Row 2: explicit --greedy wins even when the model asks to sample.
    #[test]
    fn explicit_greedy_overrides_model_sampling() {
        let mut options = GenerateOptions::default();
        let model = declared(Some(true), Some(0.6));
        let overrides = SamplingOverrides {
            greedy: Some(true),
            ..SamplingOverrides::default()
        };
        options.resolve_sampling_defaults(Some(&model), &overrides);
        assert!(
            options.greedy,
            "explicit greedy must beat model do_sample=true"
        );
    }

    // Row 3: model declares nothing -> greedy fallback is preserved.
    #[test]
    fn greedy_fallback_when_model_declares_nothing() {
        let mut options = GenerateOptions::default();
        assert!(options.greedy);
        options.resolve_sampling_defaults(None, &SamplingOverrides::default());
        assert!(options.greedy, "no declaration and no flags stays greedy");
        // A declaration that omits do_sample is equally silent on the greedy question.
        let mut options = GenerateOptions::default();
        options
            .resolve_sampling_defaults(Some(&declared(None, None)), &SamplingOverrides::default());
        assert!(options.greedy);
    }

    // An explicit `--greedy` override is applied and the caller's explicit
    // temperature travels with it. This pins override precedence and value
    // pass-through; it does *not* exercise temperature-0 handling, because the
    // greedy result here is driven by `greedy: Some(true)`, not by the zero.
    // (The `temperature == 0 -> greedy` mapping is pinned separately below.)
    #[test]
    fn explicit_greedy_override_is_applied_and_keeps_its_temperature() {
        let mut options = GenerateOptions::default();
        let model = declared(Some(true), Some(0.6));
        let overrides = SamplingOverrides {
            greedy: Some(true),
            temperature: Some(0.0),
            ..SamplingOverrides::default()
        };
        options.resolve_sampling_defaults(Some(&model), &overrides);
        assert!(
            options.greedy,
            "explicit greedy=Some(true) must win over model do_sample=true"
        );
        assert_eq!(
            options.temperature, 0.0,
            "the caller's explicit temperature must be carried through"
        );
    }

    // The resolver itself maps a resolved `temperature == 0.0` to greedy, even
    // when the caller left `greedy` unspecified and the model asks to sample.
    // This is the property the old test name falsely claimed: here the greedy
    // result is driven purely by the zero temperature, not by an explicit
    // greedy flag. Answers "what does `temperature: Some(0.0)` without `greedy`
    // do?" — deterministic argmax, never stochastic sampling at zero.
    #[test]
    fn resolved_temperature_zero_forces_greedy_without_explicit_greedy() {
        let mut options = GenerateOptions::default();
        let model = declared(Some(true), Some(0.6));
        let overrides = SamplingOverrides {
            greedy: None,
            temperature: Some(0.0),
            ..SamplingOverrides::default()
        };
        options.resolve_sampling_defaults(Some(&model), &overrides);
        assert!(
            options.greedy,
            "temperature 0 must collapse to greedy even against model do_sample=true"
        );
        assert_eq!(options.temperature, 0.0);

        // A model that itself declares temperature 0 alongside do_sample=true is
        // likewise resolved to greedy, with no caller override at all.
        let mut options = GenerateOptions::default();
        let model = declared(Some(true), Some(0.0));
        options.resolve_sampling_defaults(Some(&model), &SamplingOverrides::default());
        assert!(
            options.greedy,
            "a model-declared temperature of 0 also collapses to greedy"
        );
    }

    // Explicit sampling flags win over a model that declares greedy, and the
    // caller's value is kept while unspecified controls fall back to the model.
    #[test]
    fn explicit_sampling_overrides_model_greedy_and_keeps_caller_values() {
        let mut options = GenerateOptions::default();
        let model = GenerationDefaults {
            top_p: Some(0.9),
            ..declared(Some(false), Some(0.3))
        };
        let overrides = SamplingOverrides {
            greedy: Some(false),
            temperature: Some(0.8),
            ..SamplingOverrides::default()
        };
        options.resolve_sampling_defaults(Some(&model), &overrides);
        assert!(
            !options.greedy,
            "explicit sampling must beat model do_sample=false"
        );
        assert_eq!(options.temperature, 0.8, "caller temperature wins");
        assert_eq!(
            options.top_p, 0.9,
            "unspecified top_p falls back to the model"
        );
    }

    // do_sample=false is honored as an explicit greedy declaration by the model.
    #[test]
    fn model_do_sample_false_selects_greedy() {
        let mut options = GenerateOptions {
            greedy: false,
            ..Default::default()
        };
        options.resolve_sampling_defaults(
            Some(&declared(Some(false), None)),
            &SamplingOverrides::default(),
        );
        assert!(options.greedy, "model do_sample=false must select greedy");
    }
}

#[cfg(test)]
mod generation_contract_tests {
    use super::*;
    use onnx_genai_metadata::{GenerationOverride, GenerationOverrideConstraint};

    fn contract() -> GenerationContract {
        GenerationContract {
            defaults: Some(GenerationDefaults {
                do_sample: Some(true),
                temperature: Some(0.6),
                ..GenerationDefaults::default()
            }),
            overrides: [(
                "temperature".to_owned(),
                GenerationOverride {
                    input: "request.temperature".to_owned(),
                    constraint: Some(GenerationOverrideConstraint {
                        minimum: Some(0.0),
                        maximum: Some(2.0),
                    }),
                },
            )]
            .into_iter()
            .collect(),
        }
    }

    #[test]
    fn a_declared_override_within_its_declared_bounds_is_applied() {
        let mut options = GenerateOptions::default();
        options
            .resolve_generation_contract(
                Some(&contract()),
                &SamplingOverrides {
                    temperature: Some(1.25),
                    ..SamplingOverrides::default()
                },
            )
            .expect("declared override");
        assert_eq!(options.temperature, 1.25);
        assert!(!options.greedy);
    }

    #[test]
    fn an_undeclared_override_fails_loudly_instead_of_being_dropped() {
        let mut options = GenerateOptions::default();
        let error = options
            .resolve_generation_contract(
                Some(&contract()),
                &SamplingOverrides {
                    top_k: Some(40),
                    ..SamplingOverrides::default()
                },
            )
            .expect_err("top_k is not wired to a request input");
        let message = error.to_string();
        assert!(message.contains("top_k"), "{message}");
        assert!(message.contains("only temperature"), "{message}");
    }

    #[test]
    fn an_override_outside_its_declared_range_fails_loudly() {
        let mut options = GenerateOptions::default();
        let error = options
            .resolve_generation_contract(
                Some(&contract()),
                &SamplingOverrides {
                    temperature: Some(9.0),
                    ..SamplingOverrides::default()
                },
            )
            .expect_err("9.0 exceeds the declared maximum");
        let message = error.to_string();
        assert!(message.contains("request.temperature"), "{message}");
        assert!(message.contains("0..=2"), "{message}");
    }

    #[test]
    fn package_defaults_are_authoritative_when_the_caller_is_silent() {
        let mut options = GenerateOptions::default();
        options
            .resolve_generation_contract(Some(&contract()), &SamplingOverrides::default())
            .expect("no override requested");
        assert_eq!(options.temperature, 0.6);
        assert!(
            !options.greedy,
            "declared do_sample: true must win over the runtime fallback"
        );
    }

    #[test]
    fn a_package_without_a_contract_keeps_the_runtime_fallbacks() {
        let mut options = GenerateOptions::default();
        options
            .resolve_generation_contract(
                None,
                &SamplingOverrides {
                    temperature: Some(0.9),
                    ..SamplingOverrides::default()
                },
            )
            .expect("no contract to violate");
        assert_eq!(options.temperature, 0.9);
    }
}

#[cfg(test)]
mod processor_error_classification_tests {
    #[test]
    fn allocation_failure_retains_its_type_instead_of_becoming_invalid_configuration() {
        let error = Vec::<u8>::new().try_reserve(usize::MAX).unwrap_err();
        let classified = super::ProcessorConfigurationError::classify(
            anyhow::Error::new(error).context("allocate valid compiled processor storage"),
        );
        assert!(
            classified
                .downcast_ref::<std::collections::TryReserveError>()
                .is_some()
        );
        assert!(
            classified
                .downcast_ref::<super::ProcessorConfigurationError>()
                .is_none()
        );
        let configuration = super::ProcessorConfigurationError::classify(anyhow::anyhow!(
            "unsupported declared pattern"
        ));
        assert!(configuration.is::<super::ProcessorConfigurationError>());
    }
}

#[cfg(test)]
mod processor_admission_tests {
    use super::*;
    #[test]
    fn constraints_require_actual_driver_scope_while_standalone_validation_still_checks_semantics()
    -> anyhow::Result<()> {
        let tokenizer = onnx_genai_model_io::Tokenizer::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        ))?;
        let mut options = GenerateOptions::default();
        assert_eq!(
            options.processor_admission_requirement(&tokenizer)?,
            ProcessorAdmissionRequirement::RequestLocal
        );
        options.constraint = Some(GenerateConstraint::Regex {
            pattern: "[".into(),
            prefix: String::new(),
        });
        assert_eq!(
            options.processor_admission_requirement(&tokenizer)?,
            ProcessorAdmissionRequirement::DriverOwnedProcessors
        );
        assert!(
            options.validate_processors(&tokenizer).is_err(),
            "standalone callers retain actual grammar validation; only serving defers to its owned pre-SSE driver handshake"
        );
        Ok(())
    }
}

#[cfg(test)]
mod probability_output_ownership_tests {
    use super::*;
    #[test]
    fn probability_numeric_aliases_retain_values_after_original_drop() -> anyhow::Result<()> {
        let scope = crate::ProcessorAllocationScope::standalone(4096);
        let original = TokenLogprob::new(&scope, 7, -0.5, &[(9, -1.5)])?;
        let alias = original.clone();
        drop(original);
        assert_eq!(alias.token_id(), 7);
        assert_eq!(alias.logprob(), -0.5);
        assert_eq!(alias.top().get(0), Some((9, -1.5)));
        Ok(())
    }
    #[test]
    fn probability_major_array_refusal_allows_healthy_retry_and_preserves_old_values()
    -> anyhow::Result<()> {
        let scope = crate::ProcessorAllocationScope::standalone(64);
        let old = TokenLogprob::new(&scope, 7, -0.5, &[])?;
        let pressure = scope.reserve_external(52, crate::ProcessorAllocationRole::Probabilities)?;
        assert!(TokenLogprob::new(&scope, 9, -1.0, &[]).is_err());
        assert_eq!(old.token_id(), 7);
        assert_eq!(old.logprob(), -0.5);
        drop(pressure);
        let retry = TokenLogprob::new(&scope, 9, -1.0, &[])?;
        assert_eq!(retry.token_id(), 9);
        assert_eq!(old.token_id(), 7);
        Ok(())
    }
}

#[cfg(test)]
mod context_limit_tests {
    use super::GenerateOptions;
    #[test]
    fn effective_context_uses_model_then_request_fallback_then_runtime_capacity() {
        let options = GenerateOptions {
            max_context: Some(8),
            ..Default::default()
        };
        assert_eq!(options.effective_context_limit(Some(32), None), Some(32));
        assert_eq!(
            options.effective_context_limit(Some(32), Some(16)),
            Some(16)
        );
        assert_eq!(options.effective_context_limit(None, Some(16)), Some(8));
        assert_eq!(options.effective_context_limit(None, None), Some(8));
        let options = GenerateOptions::default();
        assert_eq!(options.effective_context_limit(None, Some(16)), Some(16));
        assert_eq!(options.effective_context_limit(None, None), None);
    }

    #[test]
    fn backend_config_and_max_new_tokens_validation() {
        let mut config = super::EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_decode_batch: Some(4),
            ..Default::default()
        };
        #[cfg(feature = "native-backend")]
        {
            config.native_shared_kv_axes = Some(vec![(
                "past_key".to_owned(),
                2,
                crate::NativeDecodeExtent::Query,
            )]);
        }
        config = config.with_backend_config(super::BackendConfig::Ort);
        assert_eq!(config.decode_backend, super::EngineDecodeBackend::Ort);
        assert_eq!(config.native_device, None);
        assert_eq!(config.native_decode_batch, None);
        #[cfg(feature = "native-backend")]
        assert!(config.native_shared_kv_axes.is_none());

        let err = GenerateOptions::default()
            .try_with_max_new_tokens(0)
            .expect_err("zero max_new_tokens must be rejected");
        assert!(err.to_string().contains("greater than zero"), "{err}");

        let ok = GenerateOptions::default()
            .with_max_new_tokens(std::num::NonZeroUsize::new(32).unwrap());
        assert_eq!(ok.max_new_tokens, 32);
    }
}
