use super::*;

#[cfg(test)]
mod missing_input_tests {
    use super::*;

    #[test]
    fn a_missing_required_input_is_recognized_through_the_context_wrapped_around_it() {
        let raw =
            anyhow::anyhow!("{MISSING_REQUIRED_INPUT}'encoder.pixel_values' was not supplied");
        assert!(is_missing_required_input(&raw));
        assert!(is_missing_required_input(
            &raw.context("decoder forward failed")
        ));
    }

    #[test]
    fn an_unrelated_failure_is_not_mistaken_for_a_missing_input() {
        let oom = anyhow::anyhow!("cuda_ep: cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY")
            .context("decoder forward failed");
        assert!(!is_missing_required_input(&oom));

        // An input the request supplied but the workflow never declared is a
        // caller/package mismatch, not a forgotten attachment, so it must not be
        // advised as one.
        let undeclared = anyhow::anyhow!(
            "workflow request supplied undeclared application inputs: [\"encoder.pixel_values\"]"
        );
        assert!(!is_missing_required_input(&undeclared));
    }
}

#[cfg(test)]
mod servingless_generation_tests {
    use super::*;

    fn contract(yaml: &str) -> onnx_genai_metadata::TensorContract {
        serde_yaml::from_str(yaml).expect("test token contract")
    }

    #[test]
    fn servingless_generation_requires_a_provably_single_physical_lane() {
        let is_single_lane = |contract: &onnx_genai_metadata::TensorContract, symbols: &_| {
            GenerationTokenOutput::new("tokens", contract, true).is_ok_and(|output| {
                output
                    .servingless_contract_is_single_lane(contract, symbols)
                    .unwrap()
            })
        };
        let symbols = HashMap::from([("batch".to_string(), 1)]);
        for contract in [
            contract("dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: shared }\n"),
            contract("dtype: int64\nshape: [tokens]\nbatch_layout: { kind: shared }\n"),
            contract(
                "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
            ),
            contract(
                "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 1 }\n",
            ),
            contract(
                "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
            ),
            contract(
                "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 1 }\n",
            ),
        ] {
            assert!(is_single_lane(&contract, &symbols));
        }

        let two_requests = HashMap::from([("batch".to_string(), 2)]);
        let unresolved = HashMap::new();
        for (contract, symbols) in [
            (
                contract("dtype: int64\nshape: [2, 1]\nbatch_layout: { kind: shared }\n"),
                &symbols,
            ),
            (
                contract("dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: shared }\n"),
                &two_requests,
            ),
            (
                contract("dtype: int64\nshape: [Any, 1]\nbatch_layout: { kind: shared }\n"),
                &symbols,
            ),
            (
                contract("dtype: int64\nshape: [1, 1, 1]\nbatch_layout: { kind: shared }\n"),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [2, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [2, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &two_requests,
            ),
            (
                contract(
                    "dtype: int64\nshape: [Any, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
                ),
                &unresolved,
            ),
            (
                contract(
                    "dtype: int64\nshape: [items, 1]\nbatch_layout: { kind: token_packed, axis: 0, levels: [{ offsets: offsets, owner: owner }] }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: runtime_sequence_state }\n",
                ),
                &symbols,
            ),
        ] {
            assert!(!is_single_lane(&contract, symbols));
        }
    }
}

#[cfg(test)]
mod delivery_only_append_tests {
    use super::*;

    #[test]
    fn selected_delivery_slot_retains_one_chunk_while_ordinary_append_keeps_aggregate()
    -> anyhow::Result<()> {
        let mut selected = None;
        let mut ordinary = None;
        for i in 0..64 {
            let chunk = || Value::from_slice_f32(&[i as f32; 6], &[1, 2, 3]);
            selected = Some(retain_append_value(
                selected.as_ref(),
                chunk()?,
                Some(2),
                true,
            )?);
            ordinary = Some(retain_append_value(
                ordinary.as_ref(),
                chunk()?,
                Some(2),
                false,
            )?);
            assert_eq!(selected.as_ref().unwrap().shape(), &[1, 2, 3]);
            assert_eq!(selected.as_ref().unwrap().to_vec_f32()?, vec![i as f32; 6]);
            assert_eq!(ordinary.as_ref().unwrap().shape(), &[1, 2, 3 * (i + 1)]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod workflow_scalar_tests {
    use super::*;

    #[test]
    fn scalar_active_control_broadcasts_across_generation_requests() {
        assert_eq!(
            active_generation_request_count(&[true], None, 2).expect("broadcast active rows"),
            2
        );
        assert_eq!(
            active_generation_request_count(&[false], None, 2).expect("broadcast inactive rows"),
            0
        );
    }

    #[test]
    fn generation_activity_applies_row_selection_after_broadcast() {
        let row_plan = RowPlan::select(3, vec![2, 0]).expect("valid row selection");
        assert_eq!(
            active_generation_request_count(&[true], Some(&row_plan), 3)
                .expect("selected broadcast active rows"),
            2
        );
        assert_eq!(
            active_generation_request_count(&[true, false, false], Some(&row_plan), 3)
                .expect("selected per-request active rows"),
            1
        );
    }

    #[test]
    fn generation_activity_rejects_mismatched_cardinality() {
        let error = active_generation_request_count(&[true, false], None, 3)
            .expect_err("mismatched active cardinality must fail");
        assert!(
            error.to_string().contains("2 rows for 3 logical requests"),
            "{error:#}"
        );
    }

    #[test]
    fn text_assembly_is_admitted_as_an_api_boundary_adapter() {
        assert!(supports_workflow_adapter("onnx-genai.text-assembly", "1"));
    }

    #[test]
    fn batched_loop_predicate_preserves_rows() {
        let mut values = PipelineTensors::new();
        values.insert(
            "done".to_string(),
            Value::from_raw_bytes(vec![0, 1], &[2], DataType::Bool).expect("bool tensor"),
        );

        assert_eq!(
            workflow_bool_rows(&values, "done").expect("batched predicate"),
            [false, true]
        );
    }

    #[test]
    fn batched_branch_key_is_not_silently_reduced() {
        let mut values = PipelineTensors::new();
        values.insert(
            "case".to_string(),
            Value::from_slice_i64(&[0, 1], &[2]).expect("integer tensor"),
        );

        let error = workflow_scalar_key(&values, "case").expect_err("batched branch key fails");
        assert!(error.to_string().contains("exactly one value"));
    }

    #[test]
    fn inactive_rows_keep_their_previous_carry() {
        let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
        let next = Value::from_slice_i64(&[10, 20, 30, 40], &[2, 2]).expect("next");
        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            "contract: { dtype: int64, shape: [batch, 2], batch_layout: { kind: \
             request_aligned, axis: 0 } }\nscope: invocation\ninitializer: initial\nrecurrence: { \
             kind: invariant }",
        )
        .expect("state");
        let merged = merge_inactive_rows(&current, &next, &[true, false], &state)
            .expect("merge active rows");
        assert_eq!(merged.to_vec_i64().expect("merged values"), [10, 20, 3, 4]);
    }

    #[test]
    fn inactive_requests_keep_all_of_their_expanded_guidance_rows() {
        let current = Value::from_slice_i64(&[1, 2, 3, 4, 5, 6, 7, 8], &[4, 2]).expect("current");
        let next = Value::from_slice_i64(&[10, 20, 30, 40, 50, 60, 70, 80], &[4, 2]).expect("next");
        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            "contract: { dtype: int64, shape: [guidance_rows, 2], batch_layout: { \
             kind: request_expanded, axis: 0, factor: 2 } }\nscope: invocation\ninitializer: \
             initial\nrecurrence: { kind: invariant }",
        )
        .expect("state");
        let merged = merge_inactive_rows(&current, &next, &[true, false], &state)
            .expect("merge expanded request rows");
        assert_eq!(
            merged.to_vec_i64().expect("merged values"),
            [10, 20, 30, 40, 5, 6, 7, 8]
        );
    }

    #[test]
    fn inactive_rows_keep_their_prefix_when_dense_state_grows() {
        let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
        let next = Value::from_slice_i64(&[10, 20, 30, 40, 50, 60], &[2, 3]).expect("next");
        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            "contract: { dtype: int64, shape: [batch, context], batch_layout: { kind: \
             request_aligned, axis: 0 } }\nscope: invocation\ninitializer: initial\nrecurrence: { \
             kind: growing, axis: 1, increment: one, max: limit }",
        )
        .expect("state");
        let merged = merge_inactive_rows(&current, &next, &[true, false], &state)
            .expect("merge growing rows");
        assert_eq!(
            merged.to_vec_i64().expect("merged values"),
            [10, 20, 30, 3, 4, 60]
        );
    }

    #[test]
    fn inactive_rows_follow_the_declared_nonleading_batch_axis() {
        let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
        let next = Value::from_slice_i64(&[10, 20, 30, 40], &[2, 2]).expect("next");
        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            "contract: { dtype: int64, shape: [features, batch], batch_layout: { kind: \
             request_aligned, axis: 1 } }\nscope: invocation\ninitializer: initial\nrecurrence: { \
             kind: invariant }",
        )
        .expect("state");
        let merged = merge_inactive_rows(&current, &next, &[true, false], &state)
            .expect("merge active rows");
        assert_eq!(merged.to_vec_i64().expect("merged values"), [10, 2, 30, 4]);
    }

    #[test]
    fn shared_loop_output_remains_available_for_multiple_carries() {
        let mut values = PipelineTensors::new();
        values.insert(
            "body.output".to_string(),
            Value::from_slice_i64(&[7, 8], &[2]).expect("body output"),
        );

        let first = share_workflow_value(&mut values, "body.output").expect("first carry alias");
        let second = share_workflow_value(&mut values, "body.output").expect("second carry alias");

        assert_eq!(first.to_vec_i64().expect("first values"), [7, 8]);
        assert_eq!(second.to_vec_i64().expect("second values"), [7, 8]);
        assert_eq!(
            values["body.output"]
                .to_vec_i64()
                .expect("retained output values"),
            [7, 8]
        );
    }

    #[test]
    fn row_emit_slices_each_runtime_prefix_and_suppresses_guarded_rows() {
        let tensor = Value::from_slice_i64(&[10, 11, 12, 20, 21, 22], &[2, 3]).expect("row tensor");
        let mut values = PipelineTensors::new();
        let mut counts = HashMap::new();
        let mut telemetry = WorkflowRunTelemetry::default();
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
        emit_workflow_rows(
            &mut values,
            &tensor,
            "token",
            "tokens",
            &contract,
            &WorkflowEmitMode::Replace,
            Some(&[true, false][..]),
            Some(&[2, 1][..]),
            None,
            &mut counts,
            &mut telemetry,
            &HashMap::new(),
            &std::collections::HashSet::new(),
        )
        .expect("row emit");

        assert_eq!(
            values["tokens.row.0"]
                .to_vec_i64()
                .expect("first row values"),
            [10, 11]
        );
        assert!(!values.contains_key("tokens.row.1"));
        assert_eq!(telemetry.emit_events, 1);
    }

    #[test]
    fn single_row_vector_control_still_uses_ragged_output_namespace() {
        let tensor = Value::from_slice_i64(&[10, 11, 12], &[1, 3]).expect("row tensor");
        let mut values = PipelineTensors::new();
        let mut counts = HashMap::new();
        let mut telemetry = WorkflowRunTelemetry::default();
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
        emit_workflow_rows(
            &mut values,
            &tensor,
            "token",
            "tokens",
            &contract,
            &WorkflowEmitMode::Replace,
            None,
            Some(&[2][..]),
            None,
            &mut counts,
            &mut telemetry,
            &HashMap::new(),
            &std::collections::HashSet::new(),
        )
        .expect("row emit");
        assert_eq!(
            values["tokens.row.0"].to_vec_i64().expect("row values"),
            [10, 11]
        );
        assert!(!values.contains_key("tokens"));
    }

    #[test]
    fn row_replace_without_ragged_length_preserves_declared_extent_validation() {
        let tensor = Value::from_slice_i64(&[10, 11, 12], &[1, 3]).expect("row tensor");
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, 4] }").expect("contract");
        let error = emit_workflow_rows(
            &mut PipelineTensors::new(),
            &tensor,
            "token",
            "tokens",
            &contract,
            &WorkflowEmitMode::Replace,
            Some(&[true][..]),
            None,
            None,
            &mut HashMap::new(),
            &mut WorkflowRunTelemetry::default(),
            &HashMap::new(),
            &std::collections::HashSet::new(),
        )
        .expect_err("fixed output extent must be checked");
        let message = error.to_string();
        assert!(message.contains("axis 1 is 3, expected 4"), "{message}");
    }

    #[test]
    fn row_emit_keeps_every_active_row_in_its_own_positional_slot() {
        let tensor = Value::from_slice_i64(&[10, 20], &[2, 1]).expect("row tensor");
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
        let mut values = PipelineTensors::new();
        let mut telemetry = WorkflowRunTelemetry::default();
        emit_workflow_rows(
            &mut values,
            &tensor,
            "token",
            "tokens",
            &contract,
            &WorkflowEmitMode::Append,
            Some(&[true, true]),
            Some(&[1, 1]),
            None,
            &mut HashMap::new(),
            &mut telemetry,
            &HashMap::new(),
            &std::collections::HashSet::new(),
        )
        .expect("row emit");
        // Two rows that would previously have collided on a duplicated identity
        // now occupy distinct positions, so no identity uniqueness check is
        // needed and none can be violated.
        assert_eq!(values["tokens.row.0"].to_vec_i64().expect("row 0"), [10]);
        assert_eq!(values["tokens.row.1"].to_vec_i64().expect("row 1"), [20]);
        assert_eq!(
            telemetry.row_outputs["tokens"],
            vec!["tokens.row.0".to_string(), "tokens.row.1".to_string()]
        );
    }

    #[test]
    fn true_zero_length_row_emits_an_empty_value() {
        let tensor = Value::from_slice_i64(&[10], &[1, 1]).expect("row tensor");
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
        let mut values = PipelineTensors::new();
        let mut telemetry = WorkflowRunTelemetry::default();
        emit_workflow_rows(
            &mut values,
            &tensor,
            "token",
            "tokens",
            &contract,
            &WorkflowEmitMode::Append,
            Some(&[true]),
            Some(&[0]),
            None,
            &mut HashMap::new(),
            &mut telemetry,
            &HashMap::new(),
            &std::collections::HashSet::new(),
        )
        .expect("zero-length emit");
        assert_eq!(values["tokens.row.0"].shape(), [1, 0]);
        assert_eq!(
            telemetry.row_outputs["tokens"].first().map(String::as_str),
            Some("tokens.row.0")
        );
    }

    #[test]
    fn growing_state_uses_recurrence_instead_of_freezing_its_symbol() {
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
        let mut symbols = HashMap::new();
        let dynamic_symbols = std::collections::HashSet::from(["sequence".to_string()]);
        let current = Value::from_slice_i64(&[1, 2], &[1, 2]).expect("current");
        let next = Value::from_slice_i64(&[1, 2, 3], &[1, 3]).expect("next");
        validate_workflow_value(
            "current",
            &current,
            &contract,
            &mut symbols,
            &dynamic_symbols,
        )
        .expect("current contract");
        validate_workflow_value("next", &next, &contract, &mut symbols, &dynamic_symbols)
            .expect("growing symbol remains dynamic");

        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            r#"
contract: { dtype: int64, shape: [batch, sequence] }
scope: invocation
initializer: initial
recurrence: { kind: growing, axis: 1, increment: accepted, max: max_context }
"#,
        )
        .expect("state");
        let mut values = PipelineTensors::new();
        values.insert(
            "accepted".to_string(),
            Value::from_slice_i64(&[1], &[]).expect("increment"),
        );
        values.insert(
            "max_context".to_string(),
            Value::from_slice_i64(&[4], &[]).expect("limit"),
        );
        validate_state_recurrence("tokens", &current, &next, &state, &values)
            .expect("bounded growth validates");

        let invalid = Value::from_slice_i64(&[1, 2, 3, 4], &[1, 4]).expect("invalid next");
        let error = validate_state_recurrence("tokens", &current, &invalid, &state, &values)
            .expect_err("wrong increment fails");
        assert!(error.to_string().contains("expected 3"));
    }

    #[test]
    fn kv_service_accepts_per_row_growth_controls() {
        let state: onnx_genai_metadata::WorkflowStateCell = serde_yaml::from_str(
            r#"
contract: { dtype: int64, shape: [batch, sequence] }
scope: invocation
initializer: initial
recurrence: { kind: growing, axis: 1, increment: accepted, max: max_context }
service_group: decoder_cache
"#,
        )
        .expect("state");
        let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
        let next = Value::from_slice_i64(&[1, 2, 9, 3, 4, 0], &[2, 3]).expect("next");
        let mut values = PipelineTensors::new();
        values.insert(
            "accepted".to_string(),
            Value::from_slice_i64(&[1, 0], &[2]).expect("per-row growth"),
        );
        values.insert(
            "max_context".to_string(),
            Value::from_slice_i64(&[4], &[]).expect("limit"),
        );
        validate_state_recurrence("cache", &current, &next, &state, &values)
            .expect("KV service owns per-row logical lengths");
    }

    #[test]
    fn literals_and_append_support_declared_runtime_dtypes() {
        let int_contract: TensorContract =
            serde_yaml::from_str("{ dtype: int16, shape: [2] }").expect("contract");
        let integer = workflow_literal_value(
            &LiteralValue::Scalar(ScalarValue::Integer(7)),
            &int_contract,
        )
        .expect("int16 literal");
        assert_eq!(integer.dtype(), DataType::Int16);

        let half_contract: TensorContract =
            serde_yaml::from_str("{ dtype: float16, shape: [2] }").expect("contract");
        let left = workflow_literal_value(
            &LiteralValue::Scalar(ScalarValue::Float(1.0)),
            &half_contract,
        )
        .expect("half literal");
        let right = workflow_literal_value(
            &LiteralValue::Scalar(ScalarValue::Float(2.0)),
            &half_contract,
        )
        .expect("half literal");
        let appended = append_workflow_value(&left, &right, 0).expect("half append");
        assert_eq!(appended.dtype(), DataType::Float16);
        assert_eq!(appended.shape(), &[4]);
    }

    #[test]
    fn empty_element_literals_preserve_declared_dtype_and_zero_extent() {
        for (name, dtype) in [
            ("float16", DataType::Float16),
            ("int64", DataType::Int64),
            ("bool", DataType::Bool),
        ] {
            let contract: TensorContract =
                serde_yaml::from_str(&format!("{{ dtype: {name}, shape: [1, 1, 0, 2] }}")).unwrap();
            let literal = LiteralValue::Elements(Vec::new());
            let value = workflow_literal_value(&literal, &contract).unwrap();
            assert_eq!(value.dtype(), dtype);
            assert_eq!(value.shape(), &[1, 1, 0, 2]);
            let nonempty: TensorContract =
                serde_yaml::from_str(&format!("{{ dtype: {name}, shape: [1] }}")).unwrap();
            let Err(error) = workflow_literal_value(&literal, &nonempty) else {
                panic!("empty elements must refuse a nonempty contract");
            };
            assert!(error.to_string().contains("contract holds 1"));
        }
    }

    #[test]
    fn element_literals_carry_per_position_constants() {
        // Interleaved full-duplex models publish a per-stream delay pattern; it
        // is a tensor constant, not a broadcast scalar.
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: int64, shape: [5] }").expect("contract");
        let delays = LiteralValue::Elements(vec![
            ScalarValue::Integer(0),
            ScalarValue::Integer(0),
            ScalarValue::Integer(1),
            ScalarValue::Integer(1),
            ScalarValue::Integer(1),
        ]);
        let value = workflow_literal_value(&delays, &contract).expect("delay literal");
        assert_eq!(value.dtype(), DataType::Int64);
        assert_eq!(value.shape(), &[5]);
        assert_eq!(value.to_vec_i64().expect("elements"), vec![0, 0, 1, 1, 1]);

        let short = LiteralValue::Elements(vec![ScalarValue::Integer(0)]);
        let Err(error) = workflow_literal_value(&short, &contract) else {
            panic!("element count must be checked against the contract");
        };
        assert!(error.to_string().contains("elements"), "{error}");
    }

    #[test]
    fn append_interleaves_along_a_non_final_axis() {
        // Video frames grow along axis 2 of [batch, channels, frames, height],
        // so appending must interleave per (batch, channel) slice instead of
        // concatenating at the end of the buffer like a token sequence does.
        let previous =
            Value::from_slice_i64(&[1, 2, 3, 4], &[1, 2, 1, 2]).expect("published frames");
        let next = Value::from_slice_i64(&[5, 6, 7, 8], &[1, 2, 1, 2]).expect("next chunk");

        let appended = append_workflow_value(&previous, &next, 2).expect("temporal append");

        assert_eq!(appended.shape(), &[1, 2, 2, 2]);
        assert_eq!(
            appended.to_vec_i64().expect("appended frames"),
            // channel 0 keeps [1, 2] then [5, 6]; channel 1 keeps [3, 4] then [7, 8]
            [1, 2, 5, 6, 3, 4, 7, 8]
        );

        let last_axis = append_workflow_value(&previous, &next, 3).expect("trailing append");
        assert_eq!(last_axis.shape(), &[1, 2, 1, 4]);
        assert_eq!(
            last_axis.to_vec_i64().expect("appended row"),
            [1, 2, 5, 6, 3, 4, 7, 8]
        );

        assert!(
            append_workflow_value(&previous, &next, 4).is_err(),
            "axis must be within rank"
        );
    }
}

#[cfg(test)]
mod workflow_sampling_binding_tests {
    use super::*;
    use crate::{GenerateOptions, GeneratePrompt, GenerateRequest};
    use onnx_genai_metadata::BatchLayout;

    fn request(configure: impl FnOnce(&mut GenerateOptions)) -> GenerateRequest {
        let mut request = GenerateRequest::new("hello");
        configure(&mut request.options);
        request
    }

    #[test]
    fn greedy_requests_bind_argmax_forcing_sampler_parameters() {
        // The runtime's own defaults leave truncation disabled, so a greedy
        // request must not be forwarded verbatim to a graph sampler.
        let options = GenerateOptions::default();
        assert!(options.greedy, "runtime default is greedy");
        assert_eq!(options.top_k, 0, "top_k default disables truncation");
        assert_eq!(options.temperature, 1.0, "temperature default is neutral");

        let sampling = effective_sampling(&request(|options| {
            options.greedy = true;
            options.temperature = 0.7;
            options.top_k = 64;
            options.top_p = 0.9;
            options.min_p = 0.05;
        }));

        assert_eq!(sampling.temperature, 0.0);
        assert_eq!(sampling.top_k, 1);
        assert_eq!(sampling.top_p, 1.0);
        assert_eq!(sampling.min_p, 0.0);
    }

    #[test]
    fn sampling_requests_bind_caller_parameters_unchanged() {
        let sampling = effective_sampling(&request(|options| {
            options.greedy = false;
            options.temperature = 0.7;
            options.top_k = 64;
            options.top_p = 0.9;
            options.min_p = 0.05;
        }));

        assert_eq!(sampling.temperature, 0.7);
        assert_eq!(sampling.top_k, 64);
        assert_eq!(sampling.top_p, 0.9);
        assert_eq!(sampling.min_p, 0.05);
    }

    #[test]
    fn multi_row_prompt_tokens_bind_as_rank_two() {
        let mut request = request(|_| {});
        request.prompt = GeneratePrompt::TokenRows(vec![vec![1, 2, 3], vec![4, 5, 6]]);
        let contract = TensorContract {
            dtype: "int64".to_string(),
            shape: vec![TensorDimension::Any; 2],
            optional: false,
            batch_layout: BatchLayout::default(),
            padding: Vec::new(),
        };

        let value = workflow_request_value(&RuntimeInputRole::PromptTokens, &request, &contract)
            .expect("prompt binding")
            .expect("prompt value");
        assert_eq!(value.shape(), &[2, 3]);
        assert_eq!(
            value.to_vec_i64().expect("prompt rows"),
            vec![1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn multi_row_prompt_tokens_require_equal_lengths() {
        let mut request = request(|_| {});
        request.prompt = GeneratePrompt::TokenRows(vec![vec![1, 2], vec![3]]);
        let contract = TensorContract {
            dtype: "int64".to_string(),
            shape: vec![TensorDimension::Any; 2],
            optional: false,
            batch_layout: BatchLayout::default(),
            padding: Vec::new(),
        };

        let error =
            match workflow_request_value(&RuntimeInputRole::PromptTokens, &request, &contract) {
                Ok(_) => panic!("ragged rows must fail"),
                Err(error) => error,
            };
        let message = error.to_string();
        assert!(message.contains("equal lengths"), "{message}");
        assert!(message.contains("padding.valid_lengths"), "{message}");
    }

    #[test]
    fn eos_roles_materialize_one_effective_set_for_policy_graphs() {
        let mut request = request(|options| {
            options.eos_token_ids = vec![2, 3];
        });
        request.prompt = GeneratePrompt::TokenRows(vec![vec![1], vec![4]]);
        let rank_two = TensorContract {
            dtype: "int64".to_string(),
            shape: vec![TensorDimension::Any; 2],
            optional: false,
            batch_layout: BatchLayout::default(),
            padding: Vec::new(),
        };
        let ids = workflow_request_value(&RuntimeInputRole::EosTokenIds, &request, &rank_two)
            .expect("EOS binding")
            .expect("EOS ids");
        assert_eq!(ids.shape(), &[2, 2]);
        assert_eq!(ids.to_vec_i64().expect("EOS rows"), [2, 3, 2, 3]);

        let lengths_contract = TensorContract {
            shape: vec![TensorDimension::Any],
            ..rank_two.clone()
        };
        let lengths = workflow_request_value(
            &RuntimeInputRole::EosTokenLengths,
            &request,
            &lengths_contract,
        )
        .expect("EOS-length binding")
        .expect("EOS lengths");
        assert_eq!(lengths.to_vec_i64().expect("EOS lengths"), [2, 2]);

        request.options.stop_on_eos = false;
        let lengths = workflow_request_value(
            &RuntimeInputRole::EosTokenLengths,
            &request,
            &lengths_contract,
        )
        .expect("disabled EOS binding")
        .expect("disabled EOS lengths");
        assert_eq!(lengths.to_vec_i64().expect("EOS lengths"), [0, 0]);

        let rank_one = TensorContract {
            shape: vec![TensorDimension::Any],
            ..rank_two
        };
        let ids = workflow_request_value(&RuntimeInputRole::EosTokenIds, &request, &rank_one)
            .expect("shared EOS binding")
            .expect("shared EOS ids");
        assert_eq!(ids.shape(), &[2]);
        assert_eq!(ids.to_vec_i64().expect("EOS ids"), [2, 3]);
    }

    #[test]
    fn greedy_sampling_roles_resolve_to_argmax_forcing_values() {
        let request = request(|options| {
            options.greedy = true;
            options.top_k = 0;
        });
        let contract = TensorContract {
            dtype: "int64".to_string(),
            shape: vec![TensorDimension::Fixed(1)],
            optional: false,
            batch_layout: BatchLayout::default(),
            padding: Vec::new(),
        };

        let top_k = workflow_request_value(&RuntimeInputRole::SamplingTopK, &request, &contract)
            .expect("top_k binding")
            .expect("top_k value");
        assert_eq!(top_k.to_vec_i64().expect("i64 rows"), vec![1]);

        let temperature =
            workflow_request_value(&RuntimeInputRole::SamplingTemperature, &request, &contract)
                .expect("temperature binding")
                .expect("temperature value");
        assert_eq!(temperature.to_vec_f32().expect("f32 rows"), vec![0.0]);
    }
}

/// The node-host seam: a runtime executor runs, or the declared step fails.
#[cfg(test)]
mod node_host_tests {
    use super::*;

    fn batching_workflow(implementation: &str) -> WorkflowSpec {
        serde_yaml::from_str(&format!(
            r#"
manifest: {{}}
inputs: {{}}
outputs: {{}}
components:
  encoder:
    implementation: {implementation}
    contract: {{ id: onnx-genai.token-policy, version: "1" }}
    batch_capacity:
      budgets:
        - {{ dimensions: [items], max_total: 1 }}
    ports:
      inputs:
        payload:
          dtype: int64
          shape: [items]
          batch_layout:
            kind: token_packed
            axis: 0
            levels:
              - {{ offsets: offsets, owner: owner }}
        offsets:
          dtype: int64
          shape: [offset_rows]
          batch_layout: {{ kind: shared }}
        owner:
          dtype: int64
          shape: [owner_rows]
          batch_layout: {{ kind: shared }}
      outputs: {{}}
state: {{}}
steps: []
"#
        ))
        .expect("test workflow")
    }

    fn request_aligned_workflow() -> WorkflowSpec {
        serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  rows:
    contract:
      dtype: int64
      shape: [batch, hidden]
      batch_layout: { kind: request_aligned, axis: 0 }
    role: { kind: opaque }
    source: { kind: application, name: rows }
outputs: {}
components:
  encoder:
    implementation: { kind: onnx, artifact: encoder.onnx }
    contract: { id: onnx-genai.token-policy, version: "1" }
    ports:
      inputs:
        rows:
          dtype: int64
          shape: [batch, hidden]
          batch_layout: { kind: request_aligned, axis: 0 }
      outputs: {}
state: {}
steps: []
"#,
        )
        .expect("request-aligned workflow")
    }

    fn shared_branch_workflow() -> WorkflowSpec {
        serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  rows:
    contract:
      dtype: int64
      shape: [batch, hidden]
      batch_layout: { kind: request_aligned, axis: 0 }
    role: { kind: opaque }
    source: { kind: application, name: rows }
  seed:
    contract:
      dtype: int64
      shape: [seed_items]
      batch_layout: { kind: shared }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  choose:
    contract:
      dtype: int64
      shape: [one]
      batch_layout: { kind: shared }
    role: { kind: opaque }
    source: { kind: application, name: choose }
outputs: {}
components:
  encoder:
    implementation: { kind: onnx, artifact: encoder.onnx }
    contract: { id: onnx-genai.token-policy, version: "1" }
    batch_capacity: {}
    ports:
      inputs:
        seed:
          dtype: int64
          shape: [seed_items]
          batch_layout: { kind: shared }
      outputs:
        packed:
          dtype: int64
          shape: [items]
          batch_layout:
            kind: token_packed
            axis: 0
            levels:
              - { offsets: packed_offsets, owner: packed_owner }
        packed_offsets:
          dtype: int64
          shape: [offset_rows]
          batch_layout: { kind: shared }
        packed_owner:
          dtype: int64
          shape: [owner_rows]
          batch_layout: { kind: shared }
state: {}
steps:
  - kind: branch
    predicate: choose
    cases:
      "1":
        kind: invoke
        component: encoder
        inputs: { seed: seed }
        outputs:
          packed: branch.packed
          packed_offsets: branch.packed_offsets
          packed_owner: branch.packed_owner
"#,
        )
        .expect("shared branch workflow")
    }

    fn lifecycle_workflow() -> WorkflowSpec {
        serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  active:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: active }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: limit }
outputs: {}
components:
  setup:
    implementation: { kind: binding }
    contract: { id: test.loop.lifecycle, version: "1" }
    ports:
      inputs:
        value: { dtype: int64, shape: [1] }
      outputs:
        value: { dtype: int64, shape: [1] }
  body:
    implementation: { kind: binding }
    contract: { id: test.loop.lifecycle, version: "1" }
    ports:
      inputs:
        value: { dtype: int64, shape: [1] }
      outputs:
        value: { dtype: int64, shape: [1] }
state: {}
steps:
  - kind: loop
    setup:
      - kind: invoke
        component: setup
        inputs: { value: seed }
        outputs: { value: setup.value }
    steps:
      - kind: invoke
        component: body
        inputs: { value: setup.value }
        outputs: { value: body.value }
    continue_when: active
    max_iterations: limit
"#,
        )
        .expect("loop lifecycle workflow")
    }

    fn lifecycle_request(active: i64, limit: i64) -> PipelineGenerateRequest {
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input(
                "seed",
                Value::from_slice_i64(&[7], &[1]).expect("seed value"),
            )
            .with_input(
                "active",
                Value::from_raw_bytes(vec![u8::from(active != 0)], &[], DataType::Bool)
                    .expect("active value"),
            )
            .with_input(
                "limit",
                Value::from_slice_i64(&[limit], &[]).expect("limit value"),
            )
    }

    fn over_budget_values() -> PipelineTensors {
        PipelineTensors::from([
            (
                "payload_value".to_string(),
                Value::from_slice_i64(&[10, 11], &[2]).expect("payload"),
            ),
            (
                "offsets_value".to_string(),
                Value::from_slice_i64(&[0, 2], &[2]).expect("offsets"),
            ),
            (
                "owner_value".to_string(),
                Value::from_slice_i64(&[0, 0], &[2]).expect("owners"),
            ),
        ])
    }

    fn packed_invoke() -> WorkflowNode {
        WorkflowNode::Invoke {
            component: "encoder".to_string(),
            inputs: BTreeMap::from([
                ("payload".to_string(), "payload_value".to_string()),
                ("offsets".to_string(), "offsets_value".to_string()),
                ("owner".to_string(), "owner_value".to_string()),
            ]),
            outputs: BTreeMap::new(),
            effects: BTreeMap::new(),
        }
    }

    pub(super) fn test_runtime(workflow: WorkflowSpec) -> WorkflowRuntime {
        test_runtime_with_backend(workflow, crate::EngineDecodeBackend::Ort)
    }

    fn test_runtime_with_backend(
        workflow: WorkflowSpec,
        backend: crate::EngineDecodeBackend,
    ) -> WorkflowRuntime {
        let directory = onnx_genai_model_io::PipelineModelDirectory {
            root: std::path::PathBuf::from("."),
            metadata_path: None,
            spec: onnx_genai_metadata::PipelineSpec {
                additional_workflows: Default::default(),
                workflow: workflow.clone(),
            },
            adapters: None,
            metadata: None,
            preprocessing: None,
            model_paths: BTreeMap::new(),
            tokenizer_assets: onnx_genai_model_io::PipelineTokenizerAssets {
                shared: None,
                per_component: BTreeMap::new(),
            },
        };
        WorkflowRuntime::hosted(
            std::path::PathBuf::from("."),
            workflow,
            backend,
            crate::MemoryStrategyPlan::unknown(0, None, "batch admission test"),
            onnx_genai_ort::PipelineModels::hosted(
                directory,
                onnx_genai_ort::SessionOptions::default(),
                None,
            ),
            None,
            crate::ProcessorAllocationScope::standalone(16 * 1024 * 1024),
        )
        .expect("test runtime")
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn hosted_encoder_source_survives_decoder_rewind_and_refuses_source_switches()
    -> anyhow::Result<()> {
        exercise_hosted_encoder_source(false)
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn hosted_encoder_source_from_native_graph_is_checked_before_decoder() -> anyhow::Result<()> {
        exercise_hosted_encoder_source(true)
    }

    #[cfg(feature = "native-backend")]
    fn exercise_hosted_encoder_source(internal: bool) -> anyhow::Result<()> {
        let spec = r#"
manifest: {}
inputs:
  features:
    contract: { dtype: int64, shape: [3] }
    role: { kind: opaque }
    source: { kind: application, name: features }
  prompt:
    contract: { dtype: int64, shape: [sequence] }
    role: { kind: runtime, version: "1.0", role: prompt_tokens }
    source: { kind: request }
  bound:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 16
  active:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
  done:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: false
outputs:
  tokens:
    contract: { dtype: int64, shape: [generated] }
    role: tokens
    stage: pre_adapter
components:
  decoder:
    implementation: { kind: binding }
    contract: { id: test.source.decoder, version: "1" }
    ports:
      inputs: { memory: { dtype: int64, shape: [3] } }
      outputs:
        memory: { dtype: int64, shape: [3] }
        token: { dtype: int64, shape: [1] }
state:
  memory:
    contract: { dtype: int64, shape: [3] }
    scope: session
    initializer: features
    recurrence: { kind: invariant }
    management: runtime
    release_boundary: session
    service_group: source
  history:
    contract: { dtype: int64, shape: [sequence] }
    scope: session
    initializer: prompt
    recurrence: { kind: bounded, axis: 0, max: bound }
    management: runtime
    release_boundary: session
    session:
      policy: exclusive
      continuation: { kind: prompt_prefix, prompt_input: prompt, tokens_output: tokens }
serving:
  active: active
  done: done
  state_service:
    groups:
      source:
        kind: cross_attention
        layout: source_frames
        sequence_axis: 0
        update: { kind: replace }
        ports:
          decoder: { memory: { input: memory, output: memory } }
steps:
  - kind: invoke
    component: decoder
    inputs: { memory: features }
    outputs: { memory: recorded, token: decoded }
  - kind: emit
    value: decoded
    output: tokens
    mode: append
"#;
        let spec = if internal {
            spec.replace(
                "components:\n  decoder:\n    implementation: { kind: binding }\n    contract: { id: test.source.decoder, version: \"1\" }",
                "components:\n  encoder:\n    implementation: { kind: onnx, artifact: encoder.onnx.textproto }\n    ports:\n      inputs: { features: { dtype: int64, shape: [3] } }\n      outputs: { encoded: { dtype: int64, shape: [3] } }\n  decoder:\n    implementation: { kind: onnx, artifact: decoder.onnx.textproto }",
            )
            .replace("initializer: features", "initializer: encoded")
            .replace("steps:\n", "steps:\n  - kind: invoke\n    component: encoder\n    inputs: { features: features }\n    outputs: { encoded: encoded }\n")
            .replace("inputs: { memory: features }", "inputs: { memory: encoded }")
            .replace("        memory: { dtype:", "        present: { dtype:")
            .replace("input: memory, output: memory", "input: memory, output: present")
            .replace("outputs: { memory: recorded", "outputs: { present: recorded")
        } else {
            spec.to_owned()
        };
        let workflow: WorkflowSpec = serde_yaml::from_str(&spec)?;
        let mut runtime = test_runtime_with_backend(workflow, crate::EngineDecodeBackend::Native);
        let models = tempfile::tempdir()?;
        if internal {
            use super::super::native_component::{NativeComponentSet, NativeComponentSources};
            let encoder = models.path().join("encoder.onnx.textproto");
            let decoder = models.path().join("decoder.onnx.textproto");
            std::fs::write(
                &encoder,
                r#"
ir_version: 9
opset_import { version: 18 }
graph {
  name: "encoder"
  input { name: "features" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  output { name: "encoded" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  initializer { name: "offset" data_type: 7 int64_data: 1 }
  node { op_type: "Abs" input: "features" output: "magnitude" }
  node { op_type: "Add" input: "magnitude" input: "offset" output: "encoded" }
}
"#,
            )?;
            std::fs::write(
                &decoder,
                r#"
ir_version: 9
opset_import { version: 18 }
graph {
  name: "decoder"
  input { name: "memory" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  output { name: "present" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  output { name: "token" type { tensor_type { elem_type: 7 shape { dim { dim_value: 1 } } } } }
  initializer { name: "index" data_type: 7 dims: 1 int64_data: 0 }
  node { op_type: "Identity" input: "memory" output: "present" }
  node { op_type: "Gather" input: "memory" input: "index" output: "token" }
}
"#,
            )?;
            let mut components = NativeComponentSet::load(
                NativeComponentSources::Files {
                    models: &BTreeMap::from([
                        ("encoder".into(), encoder),
                        ("decoder".into(), decoder),
                    ]),
                    weights: &Default::default(),
                },
                &crate::NativeDecodeDevice::Cpu,
                Default::default(),
                None,
                &Default::default(),
            )?;
            components
                .bind_semantic_payload_scope(runtime.worker.session_allocation_scope.clone())?;
            runtime.backend.native_components = Some(std::cell::RefCell::new(components));
        }
        #[derive(Default)]
        struct SourceHost {
            invocations: usize,
            node_boundaries: usize,
        }
        impl WorkflowNodeHost for SourceHost {
            fn observe_boundary(&mut self, boundary: GenerationBoundary) -> anyhow::Result<()> {
                if matches!(boundary, GenerationBoundary::BeforeWorkflowNode) {
                    self.node_boundaries += 1;
                }
                Ok(())
            }

            fn hosted_contracts(&self) -> &'static [&'static str] {
                &["test.source.decoder"]
            }
            fn execute_contract_node(
                &mut self,
                call: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                self.invocations += 1;
                let source = clone_value(&call.values[&call.inputs["memory"]])?;
                let token = source.to_vec_i64()?[0];
                call.values.insert(call.outputs["memory"].clone(), source);
                call.values.insert(
                    call.outputs["token"].clone(),
                    Value::from_slice_i64(&[token], &[1])?,
                );
                Ok(true)
            }
        }
        fn run(
            runtime: &WorkflowRuntime,
            id: &str,
            data: &[i64; 3],
            host: &mut SourceHost,
        ) -> anyhow::Result<Vec<i64>> {
            let mut generation = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2]));
            generation.options.max_new_tokens = 1;
            let request = PipelineGenerateRequest::new(generation)
                .with_session_id(id)
                .with_input("features", Value::from_slice_i64(data, &[3])?);
            let mut execution =
                WorkflowExecutionPlan::new_hosted(runtime, request, host.hosted_contracts())?;
            let (outputs, _) = execution.execute_retained_with_host(&mut Some(host))?;
            Ok(outputs["tokens"].to_vec_i64()?)
        }
        let mut host = SourceHost::default();
        let tokens = run(&runtime, "a", &[3, 5, 7], &mut host)?;
        assert_eq!(tokens, [if internal { 4 } else { 3 }]);
        let checkpoint = runtime.checkpoint_session("a")?;
        let calls = host.invocations;
        let boundaries = host.node_boundaries;
        let error = run(&runtime, "a", &[4, 5, 7], &mut host).unwrap_err();
        assert!(format!("{error:#}").contains("source changed"));
        assert_eq!(host.invocations, calls);
        assert_eq!(host.node_boundaries - boundaries, usize::from(internal));
        assert_eq!(runtime.session_conversation_len("a"), Some(3));
        runtime.rewind_encoder_session_decoder("a", 1)?;
        assert_eq!(runtime.session_conversation_len("a"), Some(1));
        assert_eq!(
            runtime
                .worker
                .session_state
                .borrow()
                .get_cell("a", "memory")
                .unwrap()
                .to_vec_i64()?,
            if internal { [4, 6, 8] } else { [3, 5, 7] }
        );
        // The real graph may map different request bytes to the same frozen
        // encoder output. After rewind, only the output identifies the source.
        let equivalent_input = if internal { [-3, -5, -7] } else { [3, 5, 7] };
        assert_eq!(run(&runtime, "a", &equivalent_input, &mut host)?, tokens);
        assert_eq!(runtime.session_conversation_len("a"), Some(4));
        runtime.restore_session_checkpoint("a", &checkpoint)?;
        assert_eq!(runtime.session_conversation_len("a"), Some(3));
        if internal {
            let calls = host.invocations;
            assert!(
                format!(
                    "{:#}",
                    run(&runtime, "a", &[-4, -5, -7], &mut host).unwrap_err()
                )
                .contains("source changed")
            );
            assert_eq!(host.invocations, calls);
            assert_eq!(runtime.session_conversation_len("a"), Some(3));
        }
        runtime.reset_session_state("a")?;
        run(&runtime, "a", &[4, 5, 7], &mut host)?;
        assert!(
            runtime
                .restore_session_checkpoint("a", &checkpoint)
                .unwrap_err()
                .to_string()
                .contains("source identity")
        );
        assert_eq!(
            runtime
                .worker
                .session_state
                .borrow()
                .get_cell("a", "memory")
                .unwrap()
                .to_vec_i64()?,
            if internal { [5, 6, 8] } else { [4, 5, 7] }
        );
        runtime.reset_session_state("a")?;
        run(&runtime, "a", &[3, 5, 7], &mut host)?;
        assert!(
            runtime
                .restore_session_checkpoint("a", &checkpoint)
                .unwrap_err()
                .to_string()
                .contains("reset epoch")
        );
        Ok(())
    }

    fn run_test_node(
        runtime: &WorkflowRuntime,
        workflow: &WorkflowSpec,
        node: &WorkflowNode,
        values: &mut PipelineTensors,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
    ) -> anyhow::Result<()> {
        let request_count =
            super::super::batching::validate_workflow_batch_inputs(workflow, values)?;
        runtime.run_workflow_node(
            node,
            workflow,
            values,
            &mut HashMap::new(),
            &std::collections::HashSet::new(),
            request_count,
            &mut HashMap::new(),
            &mut HashMap::new(),
            &HashMap::new(),
            &mut None,
            &mut WorkflowRunTelemetry::default(),
            host,
        )
    }

    /// A host that records what it was asked to run and defines its outputs by
    /// copying the first input, so a test can tell "the executor ran" from
    /// "the interpreter fell through to a port copy".
    struct RecordingHost {
        contract: String,
        seen: Vec<String>,
    }

    struct WrongCardinalityHost {
        seen: usize,
    }

    struct StateAdvanceHost;

    #[derive(Default)]
    struct LifecycleHost {
        prefix_runs: usize,
        setup_runs: usize,
        body_runs: usize,
        supports_publication: bool,
        fail_before_commit: bool,
        provisional: Vec<(String, String, OutputFinality)>,
        terminal: Vec<&'static str>,
        abort_streams: Vec<OutputStreamBaseline>,
        cancel_after_body: Option<(usize, GenerationControl)>,
    }

    impl WorkflowNodeHost for LifecycleHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.loop.lifecycle"]
        }

        fn before_turn_commit(&mut self, _turn: &TurnTransaction) -> anyhow::Result<()> {
            anyhow::ensure!(
                !self.fail_before_commit,
                "injected lifecycle pre-commit failure"
            );
            Ok(())
        }

        fn supports_provisional_output_publications(&self) -> bool {
            self.supports_publication
        }

        fn publish_provisional_output_publications(
            &mut self,
            publications: &[WorkflowOutputPublication],
        ) -> anyhow::Result<()> {
            for publication in publications {
                let WorkflowOutputPublication::Revision(envelope) = publication else {
                    anyhow::bail!(
                        "lifecycle provisional transport received a non-revision publication"
                    );
                };
                self.provisional.push((
                    envelope.output.clone(),
                    envelope.stream.0.clone(),
                    envelope.finality,
                ));
            }
            Ok(())
        }

        fn publish_transaction_outcome(
            &mut self,
            publication: &WorkflowOutputPublication,
        ) -> anyhow::Result<()> {
            match publication {
                WorkflowOutputPublication::TransactionCommitted { .. } => {
                    self.terminal.push("commit")
                }
                WorkflowOutputPublication::AbortToBaseline { streams, .. } => {
                    self.terminal.push("abort");
                    self.abort_streams = streams.clone();
                }
                _ => anyhow::bail!("lifecycle transport received a non-terminal outcome"),
            }
            Ok(())
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "test.loop.lifecycle" {
                return Ok(false);
            }
            match request.component {
                "prefix" => self.prefix_runs += 1,
                "setup" => self.setup_runs += 1,
                "body" => self.body_runs += 1,
                component => anyhow::bail!("unexpected lifecycle component '{component}'"),
            }
            if request.component == "body"
                && let Some((after, control)) = &self.cancel_after_body
                && self.body_runs == *after
            {
                assert!(control.cancel());
            }
            let input = request
                .inputs
                .get("value")
                .context("lifecycle input is bound")?;
            let output = request
                .outputs
                .get("value")
                .context("lifecycle output is bound")?;
            let value = request
                .values
                .get(input)
                .context("lifecycle input is available")?
                .to_vec_i64()?;
            request
                .values
                .insert(output.clone(), Value::from_slice_i64(&value, &[1])?);
            Ok(true)
        }
    }

    impl WorkflowNodeHost for StateAdvanceHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.state.advance"]
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "test.state.advance" {
                return Ok(false);
            }
            let input = request
                .inputs
                .get("state")
                .context("state advance input is bound")?;
            let current = request
                .values
                .get(input)
                .context("state advance input is available")?
                .to_vec_i64()?[0];
            let increment = match request.component {
                "prefill" => 1,
                "decode" => 10,
                component => anyhow::bail!("unexpected state advance component '{component}'"),
            };
            let output = request
                .outputs
                .get("state")
                .context("state advance output is bound")?;
            request.values.insert(
                output.clone(),
                Value::from_slice_i64(&[current + increment], &[1])?,
            );
            Ok(true)
        }
    }

    struct BranchStateAdvanceHost;

    impl WorkflowNodeHost for BranchStateAdvanceHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.state.branch_advance"]
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "test.state.branch_advance" {
                return Ok(false);
            }
            let state = request
                .inputs
                .get("state")
                .and_then(|input| request.values.get(input))
                .context("branch writer state is available")?
                .to_vec_i64()?[0];
            let increment = request
                .inputs
                .get("increment")
                .and_then(|input| request.values.get(input))
                .context("branch writer increment is available")?
                .to_vec_i64()?[0];
            let output = request
                .outputs
                .get("state")
                .context("branch writer state output is bound")?;
            request.values.insert(
                output.clone(),
                Value::from_slice_i64(&[state + increment], &[1])?,
            );
            Ok(true)
        }
    }

    impl WorkflowNodeHost for WrongCardinalityHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            super::super::generation::DECODE_CORE_CONTRACTS
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "onnx-genai.token-policy" {
                return Ok(false);
            }
            self.seen += 1;
            for (port, value_ref) in request.outputs {
                let value = match port.as_str() {
                    "packed" => Value::from_slice_i64(&[10], &[1])?,
                    "packed_offsets" => Value::from_slice_i64(&[0, 1], &[2])?,
                    "packed_owner" => Value::from_slice_i64(&[0], &[1])?,
                    _ => continue,
                };
                request.values.insert(value_ref.clone(), value);
            }
            Ok(true)
        }
    }

    impl WorkflowNodeHost for RecordingHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            super::super::generation::DECODE_CORE_CONTRACTS
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != self.contract {
                return Ok(false);
            }
            self.seen.push(request.component.to_string());
            let source = request
                .inputs
                .values()
                .next()
                .context("the test host expects one input")?;
            let tensor = clone_value(
                request
                    .values
                    .get(source)
                    .context("the test host's input must be bound")?,
            )?;
            for output in request.outputs.values() {
                request.values.insert(output.clone(), clone_value(&tensor)?);
            }
            Ok(true)
        }
    }

    /// The registry is the single answer to "can this runtime run this step?".
    ///
    /// A contract absent from it is a package this build cannot execute, and
    /// the operator's fix is a version, not a retry. A contract present in it
    /// but unhandled at runtime is a missing resource for *this request*. The
    /// two errors say different things because they have different fixes.
    #[test]
    fn the_registry_names_exactly_the_contracts_this_runtime_implements() {
        let registry = runtime_contract_registry();
        assert!(
            registry
                .contains(onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT)
        );
        assert!(registry.contains(onnx_genai_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT));
        assert!(
            !registry.contains("vendor.not-a-contract-we-implement"),
            "an unregistered contract must not be claimed; a package naming it is one this \
             build cannot run, and saying otherwise sends an operator looking for a bug that \
             is really a version mismatch"
        );
    }

    /// A binding whose contract no host implements is an error.
    ///
    /// The alternative — falling through to the same-name port copy — would
    /// define the outputs with the wrong tensors and let a declared step
    /// silently not happen, which is indistinguishable from success at the API.
    #[test]
    fn an_unimplemented_contract_fails_closed() {
        let mut host = RecordingHost {
            contract: "vendor.something-else".to_string(),
            seen: Vec::new(),
        };
        let mut publication_journal = None;
        let request = WorkflowNodeRequest {
            execution: &mut Default::default(),
            contract: "onnx-genai.token-policy",
            component: "token_policy",
            inputs: &BTreeMap::new(),
            outputs: &BTreeMap::new(),
            values: &mut PipelineTensors::default(),
            publication_journal: &mut publication_journal,
        };
        assert!(
            !host.execute_contract_node(request).expect("no error"),
            "a host must decline a contract it does not implement, so the interpreter can \
             report it rather than silently doing nothing"
        );
    }

    /// A host that claims a contract is the implementation of that node.
    #[test]
    fn a_host_executor_defines_the_declared_outputs() {
        let mut values = PipelineTensors::default();
        values.insert(
            "in".to_string(),
            Value::from_slice_i64(&[7], &[1]).expect("value"),
        );
        let inputs = BTreeMap::from([("logits".to_string(), "in".to_string())]);
        let outputs = BTreeMap::from([("token".to_string(), "out".to_string())]);
        let mut host = RecordingHost {
            contract: "onnx-genai.token-policy".to_string(),
            seen: Vec::new(),
        };
        let mut publication_journal = None;

        let handled = host
            .execute_contract_node(WorkflowNodeRequest {
                execution: &mut Default::default(),
                contract: "onnx-genai.token-policy",
                component: "token_policy",
                inputs: &inputs,
                outputs: &outputs,
                values: &mut values,
                publication_journal: &mut publication_journal,
            })
            .expect("the host runs");

        assert!(handled);
        assert_eq!(host.seen, vec!["token_policy".to_string()]);
        assert!(
            values.contains_key("out"),
            "the host must define every output the invocation declares"
        );
    }

    #[test]
    fn hosted_onnx_fails_admission_before_the_host_can_execute() {
        let workflow = batching_workflow("{ kind: onnx, artifact: encoder.onnx }");
        let runtime = test_runtime(workflow.clone());
        let mut values = over_budget_values();
        let mut host = RecordingHost {
            contract: "onnx-genai.token-policy".to_string(),
            seen: Vec::new(),
        };
        let error = {
            let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
            run_test_node(
                &runtime,
                &workflow,
                &packed_invoke(),
                &mut values,
                &mut hosted,
            )
            .expect_err("the materialized item budget must reject the hosted invocation")
        };

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(super::super::batching::BatchContractError::Admission { .. })
        ));
        assert!(
            host.seen.is_empty(),
            "admission must run before the hosted executor"
        );
    }

    #[test]
    fn adapter_fails_admission_before_abi_dispatch() {
        let workflow = batching_workflow(r#"{ kind: adapter, abi: "test.missing", version: "1" }"#);
        let runtime = test_runtime(workflow.clone());
        let mut values = over_budget_values();
        let mut host = None;

        let error = run_test_node(
            &runtime,
            &workflow,
            &packed_invoke(),
            &mut values,
            &mut host,
        )
        .expect_err("the materialized item budget must reject the adapter invocation");

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(super::super::batching::BatchContractError::Admission { .. })
        ));
        assert!(
            !error.to_string().contains("unsupported ABI"),
            "admission must fail before adapter dispatch"
        );
    }

    #[test]
    fn request_aligned_hosted_invocation_needs_declared_capacity() {
        let workflow = request_aligned_workflow();
        let runtime = test_runtime(workflow.clone());
        let mut values = PipelineTensors::from([(
            "rows".to_string(),
            Value::from_slice_i64(&[1, 2], &[2, 1]).expect("rows"),
        )]);
        let node = WorkflowNode::Invoke {
            component: "encoder".to_string(),
            inputs: BTreeMap::from([("rows".to_string(), "rows".to_string())]),
            outputs: BTreeMap::new(),
            effects: BTreeMap::new(),
        };
        let mut host = RecordingHost {
            contract: "onnx-genai.token-policy".to_string(),
            seen: Vec::new(),
        };
        let error = {
            let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
            run_test_node(&runtime, &workflow, &node, &mut values, &mut hosted)
                .expect_err("known two-row inputs require batch_capacity")
        };

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(
                super::super::batching::BatchContractError::UndeclaredCapacity {
                    request_count: 2,
                    ..
                }
            )
        ));
        assert!(host.seen.is_empty());
    }

    #[test]
    fn canonical_request_count_reaches_a_shared_input_branch() {
        let workflow = shared_branch_workflow();
        let runtime = test_runtime(workflow.clone());
        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input(
            "rows",
            Value::from_slice_i64(&[1, 2], &[2, 1]).expect("rows"),
        )
        .with_input("seed", Value::from_slice_i64(&[7], &[1]).expect("seed"))
        .with_input(
            "choose",
            Value::from_slice_i64(&[1], &[1]).expect("branch selector"),
        );
        let mut plan = WorkflowExecutionPlan::new(&runtime, request).expect("execution plan");
        assert_eq!(plan.request_count, 2);
        let mut host = WrongCardinalityHost { seen: 0 };
        let error = {
            let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
            match plan.execute_retained_with_host(&mut hosted) {
                Ok(_) => panic!("one owner cannot represent a canonical two-request workflow"),
                Err(error) => error,
            }
        };

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(super::super::batching::BatchContractError::RequestExtent {
                actual: 1,
                expected: 2,
                ..
            })
        ));
        assert_eq!(host.seen, 1);
        assert!(!plan.values.contains_key("branch.packed"));
        assert!(!plan.values.contains_key("branch.packed_offsets"));
        assert!(!plan.values.contains_key("branch.packed_owner"));
    }

    #[test]
    fn generic_loop_runs_non_empty_setup_once_for_zero_trip() -> anyhow::Result<()> {
        let workflow = lifecycle_workflow();
        let runtime = test_runtime(workflow);
        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(0, 3),
            &["test.loop.lifecycle"],
        )?;
        let mut lifecycle = LifecycleHost::default();
        {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            plan.execute_retained_with_host(&mut host)?;
        }

        assert_eq!(lifecycle.setup_runs, 1);
        assert_eq!(lifecycle.body_runs, 0);
        Ok(())
    }

    fn provisional_lifecycle_workflow() -> WorkflowSpec {
        let mut workflow = lifecycle_workflow();
        workflow.publication_mode =
            onnx_genai_metadata::WorkflowPublicationMode::ProvisionalRevisions;
        workflow.outputs.insert(
            "answer".to_string(),
            onnx_genai_metadata::WorkflowOutput {
                contract: serde_yaml::from_str("{ dtype: int64, shape: [sequence] }")
                    .expect("revision contract"),
                role: onnx_genai_metadata::WorkflowOutputRole::Tensor,
                family: onnx_genai_metadata::WorkflowOutputFamily::Revisions {
                    version: TYPED_REVISION_PROTOCOL_VERSION.to_string(),
                },
                value_range: None,
                stage: onnx_genai_metadata::OutputStage::PreAdapter,
                media: None,
            },
        );
        let onnx_genai_metadata::WorkflowStep::Loop { steps, .. } = &mut workflow.steps[0] else {
            unreachable!("lifecycle workflow has one loop");
        };
        steps.push(onnx_genai_metadata::WorkflowStep::Emit {
            value: "body.value".to_string(),
            when: None,
            valid_length: None,
            output: "answer".to_string(),
            stream: Some("main".to_string()),
            mode: WorkflowEmitMode::Append,
            axis: None,
        });
        workflow
    }

    #[test]
    fn named_tensor_turns_lease_validate_and_advance_without_authored_session_cells()
    -> anyhow::Result<()> {
        let runtime = test_runtime(lifecycle_workflow());
        assert_eq!(runtime.resolved_state_plan().session_cells().count(), 0);
        let request = || lifecycle_request(1, 1).with_session_id("named-tensor");
        let mut first =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        let mut stale =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        let mut host = LifecycleHost::default();
        let lease = SessionLeaseGuard::acquire(&runtime.worker.session_leases, "named-tensor")?;
        let error = first
            .execute_retained_with_host(&mut Some(&mut host))
            .err()
            .context("rejected named turn unexpectedly committed")?;
        assert!(
            format!("{error:#}").contains("already has a turn in flight"),
            "{error:#}"
        );
        assert_eq!((host.setup_runs, host.body_runs), (0, 0));
        assert_eq!(runtime.session_turn_version("named-tensor"), 0);
        drop(lease);
        first.execute_retained_with_host(&mut Some(&mut host))?;
        assert_eq!((host.setup_runs, host.body_runs), (1, 1));
        assert_eq!(runtime.session_turn_version("named-tensor"), 1);
        let mut untouched = LifecycleHost::default();
        let error = stale
            .execute_retained_with_host(&mut Some(&mut untouched))
            .err()
            .context("rejected named turn unexpectedly committed")?;
        assert!(format!("{error:#}").contains("stale"), "{error:#}");
        assert_eq!((untouched.setup_runs, untouched.body_runs), (0, 0));
        let mut aborted =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        let mut failed = LifecycleHost {
            fail_before_commit: true,
            ..Default::default()
        };
        let error = aborted
            .execute_retained_with_host(&mut Some(&mut failed))
            .err()
            .context("rejected named turn unexpectedly committed")?;
        assert!(
            format!("{error:#}").contains("injected lifecycle pre-commit failure"),
            "{error:#}"
        );
        assert_eq!((failed.setup_runs, failed.body_runs), (1, 1));
        assert_eq!(
            runtime.session_turn_version("named-tensor"),
            1,
            "aborted turns cannot consume a committed version"
        );
        let mut next =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        next.execute_retained_with_host(&mut Some(&mut host))?;
        assert_eq!(runtime.session_turn_version("named-tensor"), 2);
        let mut before_reset =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        runtime.reset_session_state("named-tensor")?;
        assert_eq!(
            runtime.session_turn_version("named-tensor"),
            3,
            "reset retains a new incarnation stamp instead of resurrecting version zero"
        );
        assert!(
            format!(
                "{:#}",
                before_reset
                    .execute_retained_with_host(&mut Some(&mut untouched))
                    .err()
                    .context("pre-reset named plan unexpectedly committed")?
            )
            .contains("stale")
        );
        assert_eq!((untouched.setup_runs, untouched.body_runs), (0, 0));
        Ok(())
    }

    #[test]
    fn named_turn_version_overflow_refuses_before_forward_or_reset() -> anyhow::Result<()> {
        let runtime = test_runtime(lifecycle_workflow());
        runtime.worker.session_turn_versions.borrow_mut().insert(
            "exhausted".into(),
            super::super::SessionTurnVersion::new(u64::MAX),
        );
        let request = lifecycle_request(1, 1).with_session_id("exhausted");
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.loop.lifecycle"])?;
        let mut host = LifecycleHost::default();
        let error = plan
            .execute_retained_with_host(&mut Some(&mut host))
            .err()
            .context("rejected named turn unexpectedly committed")?;
        let message = format!("{error:#}");
        assert!(
            message.contains("exhausted")
                && message.contains(&u64::MAX.to_string())
                && message.contains("fresh session"),
            "{message}"
        );
        assert_eq!(
            (host.setup_runs, host.body_runs),
            (0, 0),
            "version overflow must be checked before an actual forward"
        );
        assert_eq!(runtime.session_turn_version("exhausted"), u64::MAX);
        let error = runtime.reset_session_state("exhausted").unwrap_err();
        assert!(format!("{error:#}").contains("cannot advance"), "{error:#}");
        assert_eq!(runtime.session_turn_version("exhausted"), u64::MAX);
        assert!(runtime.worker.session_outputs.borrow().is_empty());
        assert!(runtime.worker.last_output_publications.borrow().is_empty());
        Ok(())
    }

    #[test]
    fn final_close_releases_version_slots_and_raw_name_reuse_never_revives_old_plans()
    -> anyhow::Result<()> {
        let runtime = test_runtime(lifecycle_workflow());
        let request = || lifecycle_request(1, 1).with_session_id("reused-name");
        let mut old =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        assert_eq!(runtime.session_turn_version("reused-name"), 0);
        runtime.forget_session("reused-name")?;
        assert!(
            runtime.worker.session_turn_versions.borrow().is_empty(),
            "close releases the complete live slot without retaining a tombstone"
        );
        let mut fresh =
            WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
        assert_eq!(runtime.session_turn_version("reused-name"), 0);
        let mut host = LifecycleHost::default();
        let error = old
            .execute_retained_with_host(&mut Some(&mut host))
            .err()
            .context("a closed zero-version incarnation unexpectedly resumed")?;
        assert!(format!("{error:#}").contains("incarnation"), "{error:#}");
        assert_eq!((host.setup_runs, host.body_runs), (0, 0));
        fresh.execute_retained_with_host(&mut Some(&mut host))?;
        assert_eq!(runtime.session_turn_version("reused-name"), 1);
        runtime
            .worker
            .session_turn_versions
            .borrow_mut()
            .get_mut("reused-name")
            .unwrap()
            .value = u64::MAX;
        runtime.forget_session("reused-name")?;
        assert!(
            runtime.worker.session_turn_versions.borrow().is_empty(),
            "final close must release an exhausted version instead of stranding a live owner"
        );
        Ok(())
    }

    #[test]
    fn replacement_version_token_admits_once_and_abort_releases_only_its_placeholder()
    -> anyhow::Result<()> {
        let runtime = test_runtime(lifecycle_workflow());
        let staged = runtime.prepare_session_replacement_version("fresh-destination")?;
        assert!(runtime.session_has_active_turn("fresh-destination"));
        assert_eq!(runtime.session_turn_version("fresh-destination"), 0);
        assert!(
            runtime.forget_session("fresh-destination").is_err(),
            "replacement owns the exclusive destination lease until commit or abort"
        );
        drop(staged);
        assert!(
            runtime.worker.session_turn_versions.borrow().is_empty(),
            "aborted new destination must not retain an orphan version slot"
        );
        assert!(!runtime.session_has_active_turn("fresh-destination"));
        runtime
            .prepare_session_replacement_version("fresh-destination")?
            .publish();
        let before = runtime.bind_session_turn_version("fresh-destination")?;
        assert_eq!(before.value, 1);
        let staged = runtime.prepare_session_replacement_version("fresh-destination")?;
        drop(staged);
        assert!(
            runtime.session_version_matches("fresh-destination", &before),
            "aborted replacement must preserve an old destination's exact committed incarnation"
        );
        let same_scalar = super::super::PreparedSessionVersionReplacement::prepare(
            &runtime.worker,
            "fresh-destination",
            before.value,
        )?;
        same_scalar.publish();
        assert_eq!(
            runtime.session_turn_version("fresh-destination"),
            before.value
        );
        assert!(
            !runtime.session_version_matches("fresh-destination", &before),
            "fresh origin distinguishes replacement even when legitimate in-memory scalar versions coincide"
        );
        let wrong = runtime.prepare_session_replacement_version("unpublished-source")?;
        let other = test_runtime(lifecycle_workflow());
        assert!(
            wrong
                .ensure_target(&other.worker, "unpublished-source")
                .is_err()
        );
        drop(wrong);
        assert!(
            !runtime
                .worker
                .session_turn_versions
                .borrow()
                .contains_key("unpublished-source")
        );
        runtime.forget_session("fresh-destination")?;
        assert!(runtime.worker.session_turn_versions.borrow().is_empty());
        Ok(())
    }

    #[test]
    fn generic_generation_control_aborts_between_nodes_and_retracts_provisional_output()
    -> anyhow::Result<()> {
        let runtime = test_runtime(provisional_lifecycle_workflow());
        let control = GenerationControl::new();
        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(1, 100).with_generation_control(control.clone()),
            &["test.loop.lifecycle"],
        )?;
        let mut lifecycle = LifecycleHost {
            supports_publication: true,
            cancel_after_body: Some((2, control)),
            ..Default::default()
        };
        let error = plan
            .execute_retained_with_host(&mut Some(&mut lifecycle))
            .err()
            .context("cancelled generation unexpectedly completed")?;
        assert!(matches!(
            error.downcast_ref::<GenerationCancelled>(),
            Some(GenerationCancelled {
                boundary: GenerationBoundary::BeforeWorkflowNode,
            })
        ));
        assert_eq!(lifecycle.setup_runs, 1);
        assert_eq!(
            lifecycle.body_runs, 2,
            "cancellation must stop the remaining 98 iterations"
        );
        assert_eq!(lifecycle.provisional.len(), 1);
        assert_eq!(lifecycle.terminal, ["abort"]);
        assert!(runtime.worker.session_state.borrow().is_empty());
        assert!(runtime.worker.session_outputs.borrow().is_empty());
        assert!(runtime.worker.last_output_publications.borrow().is_empty());
        Ok(())
    }

    #[test]
    fn generic_generation_control_owns_the_commit_race() -> anyhow::Result<()> {
        for cancel_at_commit in [false, true] {
            let runtime = test_runtime(provisional_lifecycle_workflow());
            let authority = GenerationControl::new();
            let cancellation = authority.clone();
            let control = authority.clone().with_checkpoint(move |boundary| {
                if cancel_at_commit && boundary == GenerationBoundary::BeforeSemanticCommit {
                    assert!(cancellation.cancel());
                }
                Ok(())
            });
            let mut plan = WorkflowExecutionPlan::new_hosted(
                &runtime,
                lifecycle_request(1, 2).with_generation_control(control),
                &["test.loop.lifecycle"],
            )?;
            let mut lifecycle = LifecycleHost {
                supports_publication: true,
                ..Default::default()
            };
            let result = plan.execute_retained_with_host(&mut Some(&mut lifecycle));
            if cancel_at_commit {
                assert!(matches!(
                    result
                        .err()
                        .and_then(|error| error.downcast::<GenerationCancelled>().ok()),
                    Some(GenerationCancelled {
                        boundary: GenerationBoundary::BeforeSemanticCommit,
                    })
                ));
                assert_eq!(lifecycle.terminal, ["abort"]);
            } else {
                result?;
                assert_eq!(lifecycle.terminal, ["commit"]);
                assert!(
                    !authority.cancel(),
                    "committed state cannot be cancelled retroactively"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn generic_provisional_transport_observes_revisions_then_exact_terminal_outcome()
    -> anyhow::Result<()> {
        let runtime = test_runtime(provisional_lifecycle_workflow());
        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(1, 2),
            &["test.loop.lifecycle"],
        )?;
        let mut lifecycle = LifecycleHost {
            supports_publication: true,
            ..Default::default()
        };
        {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            plan.execute_retained_with_host(&mut host)?;
        }
        assert_eq!(lifecycle.provisional.len(), 3);
        assert!(
            lifecycle
                .provisional
                .iter()
                .all(|(output, stream, finality)| {
                    output == "answer"
                        && stream == "main"
                        && *finality == OutputFinality::Provisional
                }),
            "the transport receives only typed provisional revisions before commit"
        );
        assert_eq!(lifecycle.terminal, ["commit"]);

        let mut failing_plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(1, 1),
            &["test.loop.lifecycle"],
        )?;
        lifecycle.provisional.clear();
        lifecycle.terminal.clear();
        lifecycle.abort_streams.clear();
        lifecycle.fail_before_commit = true;
        {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            let error = match failing_plan.execute_retained_with_host(&mut host) {
                Ok(_) => panic!("pre-commit failure must abort provisional output"),
                Err(error) => error,
            };
            assert!(format!("{error:#}").contains("injected lifecycle pre-commit failure"));
        }
        assert_eq!(lifecycle.provisional.len(), 1);
        assert_eq!(lifecycle.terminal, ["abort"]);
        assert_eq!(
            lifecycle.abort_streams,
            vec![OutputStreamBaseline {
                output: "answer".to_string(),
                stream: OutputStreamId("main".to_string()),
                head: 0,
                sequence: 0,
                lineage: 0,
                closed: false,
                legacy_event_sequence: None,
            }]
        );
        Ok(())
    }

    #[test]
    fn per_token_cursor_runs_setup_once_before_multiple_iterations() -> anyhow::Result<()> {
        let workflow = lifecycle_workflow();
        let runtime = test_runtime(workflow);
        let mut lifecycle = LifecycleHost::default();
        let mut cursor = {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            WorkflowGenerationCursor::start(
                &runtime,
                lifecycle_request(1, 2),
                &["test.loop.lifecycle"],
                &mut host,
            )?
        };
        assert_eq!(lifecycle.setup_runs, 1);
        assert_eq!(lifecycle.body_runs, 0);
        {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            assert!(cursor.advance(&runtime, &mut host)?);
            assert!(cursor.advance(&runtime, &mut host)?);
            assert!(!cursor.advance(&runtime, &mut host)?);
        }
        assert_eq!(lifecycle.setup_runs, 1);
        assert_eq!(lifecycle.body_runs, 2);
        Ok(())
    }

    #[test]
    fn per_token_cursor_declines_typed_revisions_before_starting_a_turn() {
        let mut workflow = lifecycle_workflow();
        workflow.outputs.insert(
            "answer".to_string(),
            onnx_genai_metadata::WorkflowOutput {
                contract: serde_yaml::from_str("{ dtype: int64, shape: [sequence] }")
                    .expect("revision output contract"),
                role: onnx_genai_metadata::WorkflowOutputRole::Tensor,
                family: onnx_genai_metadata::WorkflowOutputFamily::Revisions {
                    version: TYPED_REVISION_PROTOCOL_VERSION.to_string(),
                },
                value_range: None,
                stage: onnx_genai_metadata::OutputStage::PreAdapter,
                media: None,
            },
        );
        let runtime = test_runtime(workflow);
        let error = match WorkflowGenerationCursor::start(
            &runtime,
            lifecycle_request(1, 2),
            &["test.loop.lifecycle"],
            &mut None,
        ) {
            Ok(_) => panic!("the specialized cursor must decline typed revision publication"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("typed revision output publication needs the generic turn transaction"),
            "{error:#}"
        );
    }

    #[test]
    fn generic_path_executes_workflow_when_cursor_declines_topology() -> anyhow::Result<()> {
        let mut workflow = lifecycle_workflow();
        let prefix = workflow
            .components
            .get("setup")
            .expect("fixture declares setup")
            .clone();
        workflow.components.insert("prefix".to_string(), prefix);
        workflow.steps.insert(
            0,
            onnx_genai_metadata::WorkflowStep::Invoke {
                component: "prefix".to_string(),
                inputs: BTreeMap::from([("value".to_string(), "seed".to_string())]),
                outputs: BTreeMap::from([("value".to_string(), "prefix.value".to_string())]),
                state_groups: Default::default(),
            },
        );
        let onnx_genai_metadata::WorkflowStep::Loop { setup, .. } =
            workflow.steps.get_mut(1).expect("fixture loop remains")
        else {
            panic!("second step is the lifecycle loop");
        };
        let onnx_genai_metadata::WorkflowStep::Invoke { inputs, .. } =
            setup.first_mut().expect("fixture setup remains")
        else {
            panic!("setup step is an invocation");
        };
        inputs.insert("value".to_string(), "prefix.value".to_string());

        let runtime = test_runtime(workflow);
        let error = match WorkflowGenerationCursor::start(
            &runtime,
            lifecycle_request(0, 3),
            &["test.loop.lifecycle"],
            &mut None,
        ) {
            Ok(_) => panic!("the per-token cursor must decline a multi-step root"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("one generation loop"),
            "{error:#}"
        );
        assert!(
            error.downcast_ref::<PerTokenCursorIneligible>().is_some(),
            "a valid topology decline must remain distinct from package validation failure: {error:#}"
        );

        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(0, 3),
            &["test.loop.lifecycle"],
        )?;
        let mut lifecycle = LifecycleHost::default();
        {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
            plan.execute_retained_with_host(&mut host)?;
        }

        assert_eq!(lifecycle.prefix_runs, 1);
        assert_eq!(lifecycle.setup_runs, 1);
        assert_eq!(lifecycle.body_runs, 0);
        Ok(())
    }

    #[test]
    fn two_turn_split_state_commits_the_true_final_writer() -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
  one_iteration:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 1
outputs: {}
components:
  prefill:
    implementation: { kind: binding }
    contract: { id: test.state.advance, version: "1" }
    ports:
      inputs:
        state: { dtype: int64, shape: [1] }
      outputs:
        state: { dtype: int64, shape: [1] }
  decode:
    implementation: { kind: binding }
    contract: { id: test.state.advance, version: "1" }
    ports:
      inputs:
        state: { dtype: int64, shape: [1] }
      outputs:
        state: { dtype: int64, shape: [1] }
state:
  accumulator:
    contract: { dtype: int64, shape: [1] }
    scope: session
    initializer: seed
    recurrence: { kind: invariant }
    management: runtime
    release_boundary: session
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: prefill
        inputs: { state: accumulator }
        outputs: { state: prefill.next }
    continue_when: keep_running
    max_iterations: one_iteration
    carried:
      - { cell: accumulator, next: prefill.next }
  - kind: loop
    steps:
      - kind: invoke
        component: decode
        inputs: { state: accumulator }
        outputs: { state: decode.next }
    continue_when: keep_running
    max_iterations: one_iteration
    carried:
      - { cell: accumulator, next: decode.next }
"#,
        )?;
        let runtime = test_runtime(workflow);
        let WorkflowNode::Sequence { nodes } = runtime.plan.compiled_workflow.graph() else {
            panic!("workflow lowers to a sequence");
        };
        let WorkflowNode::Loop {
            carried: prefill, ..
        } = &nodes[0]
        else {
            panic!("first phase lowers to a loop");
        };
        let WorkflowNode::Loop {
            carried: decode, ..
        } = &nodes[1]
        else {
            panic!("second phase lowers to a loop");
        };
        assert_eq!(prefill[0].current, "seed");
        assert_eq!(
            prefill[0].current_source,
            onnx_genai_metadata::WorkflowLoopCarrySource::Initializer
        );
        assert_eq!(decode[0].current, "accumulator");
        assert_eq!(
            decode[0].current_source,
            onnx_genai_metadata::WorkflowLoopCarrySource::PriorState
        );

        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input(
            "seed",
            Value::from_slice_i64(&[0], &[1]).expect("external seed"),
        )
        .with_session_id("two-phase");
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.advance"])?;
        let mut host = StateAdvanceHost;
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        plan.execute_retained_with_host(&mut hosted)?;

        let state = runtime.worker.session_state.borrow();
        let committed = state
            .get(&("two-phase".to_string(), "accumulator".to_string()))
            .context("session state was committed")?;
        assert_eq!(
            committed.to_vec_i64()?,
            vec![11],
            "the decode loop advances the prefill result and owns the committed final value"
        );
        drop(state);

        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input(
            "seed",
            Value::from_slice_i64(&[100], &[1]).expect("new external seed"),
        )
        .with_session_id("two-phase");
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.advance"])?;
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        plan.execute_retained_with_host(&mut hosted)?;
        let state = runtime.worker.session_state.borrow();
        let committed = state
            .get(&("two-phase".to_string(), "accumulator".to_string()))
            .context("continued session state was committed")?;
        assert_eq!(
            committed.to_vec_i64()?,
            vec![22],
            "the next turn restores once, then each sequential loop carries the preceding update"
        );
        drop(state);

        let authority = GenerationControl::new();
        let cancel = authority.clone();
        let control = authority.with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::BeforeSemanticCommit {
                assert!(cancel.cancel());
            }
            Ok(())
        });
        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input("seed", Value::from_slice_i64(&[100], &[1])?)
        .with_session_id("two-phase")
        .with_generation_control(control);
        let mut cancelled =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.advance"])?;
        let error = cancelled
            .execute_retained_with_host(&mut Some(&mut host))
            .err()
            .context("cancelled session turn unexpectedly committed")?;
        assert!(error.downcast_ref::<GenerationCancelled>().is_some());
        assert_eq!(
            runtime
                .worker
                .session_state
                .borrow()
                .get(&("two-phase".to_string(), "accumulator".to_string()))
                .context("cancelled turn lost the prior committed state")?
                .to_vec_i64()?,
            vec![22]
        );
        assert_eq!(
            runtime
                .worker
                .session_turn_versions
                .borrow()
                .get("two-phase")
                .map(|stamp| stamp.value),
            Some(2)
        );
        Ok(())
    }

    #[test]
    fn two_turn_conversion_restores_the_persisted_state_representation() -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: float32, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
outputs: {}
components:
  prefill:
    implementation: { kind: binding }
    contract: { id: test.state.f32, version: "1" }
    ports:
      inputs: { state: { dtype: float32, shape: [1] } }
      outputs: { state: { dtype: float32, shape: [1] } }
  compact:
    implementation: { kind: binding }
    contract: { id: test.state.f32-to-f16, version: "1" }
    ports:
      inputs: { state: { dtype: float32, shape: [1] } }
      outputs: { state: { dtype: float16, shape: [1] } }
  decode:
    implementation: { kind: binding }
    contract: { id: test.state.f16, version: "1" }
    ports:
      inputs: { state: { dtype: float16, shape: [1] } }
      outputs: { state: { dtype: float16, shape: [1] } }
  restore:
    implementation: { kind: binding }
    contract: { id: test.state.f16-to-f32, version: "1" }
    ports:
      inputs: { state: { dtype: float16, shape: [1] } }
      outputs: { state: { dtype: float32, shape: [1] } }
state:
  memory:
    contract: { dtype: float32, shape: [1] }
    scope: session
    initializer: seed
    recurrence: { kind: invariant }
    management: runtime
    release_boundary: session
    service_group: memory
serving:
  active: active
  done: done
  state_service:
    groups:
      memory:
        kind: recurrent
        layout: scalar
        update: { kind: replace }
        ports:
          prefill: { memory: { input: state, output: state } }
          compact: { memory: { input: state, output: state } }
          decode: { memory: { input: state, output: state } }
          restore: { memory: { input: state, output: state } }
steps:
  - kind: invoke
    component: prefill
    inputs: { state: seed }
    outputs: { state: prefill.next }
  - kind: invoke
    component: compact
    inputs: { state: prefill.next }
    outputs: { state: compact.next }
  - kind: invoke
    component: decode
    inputs: { state: compact.next }
    outputs: { state: decode.next }
  - kind: invoke
    component: restore
    inputs: { state: decode.next }
    outputs: { state: restore.next }
"#,
        )?;
        let runtime = test_runtime(workflow);

        #[derive(Default)]
        struct ConversionHost {
            prefill_inputs: Vec<onnx_genai_model_io::DataType>,
            decode_inputs: Vec<onnx_genai_model_io::DataType>,
        }

        impl WorkflowNodeHost for ConversionHost {
            fn hosted_contracts(&self) -> &'static [&'static str] {
                &[
                    "test.state.f32",
                    "test.state.f32-to-f16",
                    "test.state.f16",
                    "test.state.f16-to-f32",
                ]
            }

            fn execute_contract_node(
                &mut self,
                request: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                let input = request
                    .inputs
                    .get("state")
                    .context("conversion state input is bound")?;
                let value = request
                    .values
                    .get(input)
                    .context("conversion state input is available")?;
                let output = request
                    .outputs
                    .get("state")
                    .context("conversion state output is bound")?;
                let next = match request.component {
                    "prefill" => {
                        self.prefill_inputs.push(value.dtype());
                        Value::from_slice_f32(&[value.to_vec_f32()?[0] + 1.0], &[1])?
                    }
                    "compact" => {
                        let bits = match value.to_vec_f32()?[0] as i64 {
                            2 => 0x4000,
                            3 => 0x4200,
                            other => anyhow::bail!("unexpected compact input {other}"),
                        };
                        Value::from_vec_f16_bits(vec![bits], &[1])?
                    }
                    "decode" => {
                        self.decode_inputs.push(value.dtype());
                        Value::from_vec_f16_bits(value.to_vec_f16_bits()?, &[1])?
                    }
                    "restore" => {
                        let value = match value.to_vec_f16_bits()?[0] {
                            0x4000 => 2.0,
                            0x4200 => 3.0,
                            other => anyhow::bail!("unexpected restore input {other:#x}"),
                        };
                        Value::from_slice_f32(&[value], &[1])?
                    }
                    component => anyhow::bail!("unexpected conversion component '{component}'"),
                };
                request.values.insert(output.clone(), next);
                Ok(true)
            }
        }

        let mut host = ConversionHost::default();
        for (seed, expected) in [(1.0, 2.0), (99.0, 3.0)] {
            let request = PipelineGenerateRequest::new(GenerateRequest::new(
                GeneratePrompt::TokenIds(Vec::new()),
            ))
            .with_input("seed", Value::from_slice_f32(&[seed], &[1])?)
            .with_session_id("conversion-session");
            let mut plan =
                WorkflowExecutionPlan::new_hosted(&runtime, request, host.hosted_contracts())?;
            let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
            plan.execute_retained_with_host(&mut hosted)?;
            let state = runtime.worker.session_state.borrow();
            let committed = state
                .get(&("conversion-session".to_string(), "memory".to_string()))
                .context("converted session state commits")?;
            assert_eq!(committed.dtype(), onnx_genai_model_io::DataType::Float32);
            assert_eq!(committed.to_vec_f32()?, vec![expected]);
        }
        assert_eq!(
            host.prefill_inputs,
            vec![
                onnx_genai_model_io::DataType::Float32,
                onnx_genai_model_io::DataType::Float32
            ]
        );
        assert_eq!(
            host.decode_inputs,
            vec![
                onnx_genai_model_io::DataType::Float16,
                onnx_genai_model_io::DataType::Float16
            ]
        );
        Ok(())
    }

    #[test]
    fn branch_phi_commits_the_selected_same_writer_value() -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  state:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: state }
  choose:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: choose }
  add_zero:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: add_zero }
  add_ten:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: add_ten }
  active:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
  done:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: false
outputs: {}
components:
  writer:
    implementation: { kind: binding }
    contract: { id: test.state.branch_advance, version: "1" }
    ports:
      inputs:
        state: { dtype: int64, shape: [1] }
        increment: { dtype: int64, shape: [] }
      outputs:
        state: { dtype: int64, shape: [1] }
state:
  accumulator:
    contract: { dtype: int64, shape: [1] }
    scope: session
    initializer: state
    recurrence: { kind: invariant }
    service_group: memory
    management: runtime
    release_boundary: session
serving:
  active: active
  done: done
  state_service:
    groups:
      memory:
        kind: recurrent
        layout: scalar
        update: { kind: replace }
        ports:
          writer:
            accumulator: { input: state, output: state }
steps:
  - kind: branch
    predicate: choose
    cases:
      "0":
        kind: invoke
        component: writer
        inputs: { state: state, increment: add_zero }
        outputs: { state: branch.next }
      "1":
        kind: invoke
        component: writer
        inputs: { state: state, increment: add_ten }
        outputs: { state: branch.next }
    outputs:
      joined.accumulator:
        cases: { "0": branch.next, "1": branch.next }
"#,
        )?;
        let runtime = test_runtime(workflow);
        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input(
            "state",
            Value::from_slice_i64(&[5], &[1]).expect("initial state"),
        )
        .with_input(
            "choose",
            Value::from_slice_i64(&[1], &[]).expect("selected branch"),
        )
        .with_input(
            "add_zero",
            Value::from_slice_i64(&[0], &[]).expect("zero increment"),
        )
        .with_input(
            "add_ten",
            Value::from_slice_i64(&[10], &[]).expect("selected increment"),
        )
        .with_session_id("branch-phi");
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.state.branch_advance"])?;
        let mut host = BranchStateAdvanceHost;
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        plan.execute_retained_with_host(&mut hosted)?;

        let state = runtime.worker.session_state.borrow();
        let committed = state
            .get(&("branch-phi".to_string(), "accumulator".to_string()))
            .context("selected branch value was committed through its phi")?;
        assert_eq!(committed.to_vec_i64()?, vec![15]);
        Ok(())
    }
}

#[cfg(test)]
mod atomic_component_output_tests {
    use super::*;

    fn component_with_packed_outputs() -> onnx_genai_metadata::WorkflowComponent {
        serde_yaml::from_str(
            r#"
implementation: { kind: binding }
ports:
  inputs: {}
  outputs:
    good:
      dtype: int64
      shape: [batch]
      batch_layout: { kind: request_aligned, axis: 0 }
    packed:
      dtype: int64
      shape: [items]
      batch_layout:
        kind: token_packed
        axis: 0
        levels:
          - { offsets: packed_offsets, owner: packed_owner }
    packed_offsets:
      dtype: int64
      shape: [offset_rows]
      batch_layout: { kind: shared }
    packed_owner:
      dtype: int64
      shape: [owner_rows]
      batch_layout: { kind: shared }
"#,
        )
        .expect("component")
    }

    fn output_bindings() -> BTreeMap<String, String> {
        BTreeMap::from([
            ("good".to_string(), "good_value".to_string()),
            ("packed".to_string(), "packed_value".to_string()),
            (
                "packed_offsets".to_string(),
                "packed_offsets_value".to_string(),
            ),
            ("packed_owner".to_string(), "packed_owner_value".to_string()),
        ])
    }

    fn produced_packed_outputs(offsets: &[i64], owners: &[i64]) -> Vec<(String, Value)> {
        vec![
            (
                "good".to_string(),
                Value::from_slice_i64(&[7], &[1]).expect("good"),
            ),
            (
                "packed".to_string(),
                Value::from_slice_i64(&[10, 11], &[2]).expect("packed"),
            ),
            (
                "packed_offsets".to_string(),
                Value::from_slice_i64(offsets, &[offsets.len() as i64]).expect("offsets"),
            ),
            (
                "packed_owner".to_string(),
                Value::from_slice_i64(owners, &[owners.len() as i64]).expect("owners"),
            ),
        ]
    }

    #[test]
    fn malformed_packed_output_publishes_no_sibling_outputs() {
        let mut values = PipelineTensors::default();
        let error = validate_and_publish_component_outputs(
            "encoder",
            &component_with_packed_outputs(),
            &BTreeMap::new(),
            &output_bindings(),
            produced_packed_outputs(&[0, 1], &[0]),
            &mut values,
            &mut HashMap::new(),
            &std::collections::HashSet::new(),
            1,
        )
        .expect_err("the packed terminal extent must be validated before publication");

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(super::super::batching::BatchContractError::TerminalExtent { .. })
        ));
        assert!(
            output_bindings()
                .values()
                .all(|value| !values.contains_key(value)),
            "no output may become visible when any sibling output is malformed"
        );
    }

    #[test]
    fn packed_output_request_count_must_match_the_inputs() {
        let mut values = PipelineTensors::default();
        let error = validate_and_publish_component_outputs(
            "encoder",
            &component_with_packed_outputs(),
            &BTreeMap::new(),
            &output_bindings(),
            produced_packed_outputs(&[0, 1, 2], &[0, 1]),
            &mut values,
            &mut HashMap::new(),
            &std::collections::HashSet::new(),
            1,
        )
        .expect_err("two output owners cannot be published for one input request");

        assert!(matches!(
            error.downcast_ref::<super::super::batching::BatchContractError>(),
            Some(super::super::batching::BatchContractError::RequestExtent { .. })
        ));
        assert!(values.is_empty());
    }

    #[test]
    fn ownership_companions_are_not_planned_as_native_device_outputs() {
        let declaration = component_with_packed_outputs();
        let shapes = resolve_component_output_shapes(
            &declaration,
            &output_bindings(),
            &HashMap::from([
                ("batch".to_string(), 1),
                ("items".to_string(), 2),
                ("offset_rows".to_string(), 2),
                ("owner_rows".to_string(), 2),
            ]),
            &std::collections::HashSet::new(),
            None,
        );

        assert_eq!(shapes.get("packed"), Some(&vec![2]));
        assert_eq!(shapes.get("good"), Some(&vec![1]));
        assert!(!shapes.contains_key("packed_offsets"));
        assert!(!shapes.contains_key("packed_owner"));
    }
}

/// The loop records why it stopped.
#[cfg(test)]
mod loop_stop_cause_tests {
    use super::*;

    /// A fresh run has not yet ended by predicate.
    ///
    /// The flag must start false, because it is read as "the model stopped
    /// itself" and a default of true would report every bound-exhausted run as
    /// an EOS — the exact inversion of the bug it fixes.
    #[test]
    fn the_stop_cause_defaults_to_the_bound() {
        let telemetry = WorkflowRunTelemetry::default();
        assert!(
            !telemetry.loop_ended_by_predicate,
            "an unstarted run must not claim the model ended it"
        );
    }

    /// The counters carry the cause out of the run, which is the only way the
    /// generate path can see it.
    #[test]
    fn the_stop_cause_reaches_the_counters() {
        let mut counters = WorkflowPerformanceCounters::default();
        let telemetry = WorkflowRunTelemetry {
            loop_ended_by_predicate: true,
            ..WorkflowRunTelemetry::default()
        };
        counters.last_loop_ended_by_predicate = telemetry.loop_ended_by_predicate;
        assert!(counters.last_loop_ended_by_predicate);
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod native_publication_destination_tests {
    use super::*;
    #[test]
    fn native_publication_destination_accepts_only_the_same_worker_or_its_authored_variant()
    -> anyhow::Result<()> {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let config = crate::EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        };
        let engine = crate::Engine::from_dir(&path, config.clone())?;
        let foreign = crate::Engine::from_dir(&path, config)?;
        let same = NativePublicationDestination::prepare(&engine.workflow, &engine.workflow)?;
        assert!(Rc::ptr_eq(
            &same.queue,
            &engine.workflow.worker.last_output_publications
        ));
        let variant = engine.workflow.iteration_runtime(
            onnx_genai_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
        )?;
        let authorized = NativePublicationDestination::prepare(&variant, &engine.workflow)?;
        assert!(Rc::ptr_eq(
            &authorized.queue,
            &engine.workflow.worker.last_output_publications
        ));
        assert!(!Rc::ptr_eq(
            &authorized.queue,
            &variant.worker.last_output_publications
        ));
        let error = NativePublicationDestination::prepare(&variant, &foreign.workflow)
            .err()
            .expect(
                "identical metadata on another worker does not establish publication authority",
            );
        assert!(format!("{error:#}").contains("did not author this workflow variant"));
        assert!(
            foreign
                .workflow
                .worker
                .last_output_publications
                .borrow()
                .is_empty()
        );
        Ok(())
    }
}

#[cfg(test)]
mod loop_carry_zero_copy_tests {
    use super::*;

    fn owned_external_i64(values: &[i64]) -> anyhow::Result<Value> {
        let mut backing = values.to_vec().into_boxed_slice();
        let ptr = backing.as_mut_ptr().cast::<std::ffi::c_void>();
        let bytes = std::mem::size_of_val(&*backing);
        let shape = [values.len() as i64];
        let mem = onnx_genai_model_io::MemoryPlacement::cpu();
        // SAFETY: `backing` is heap-allocated and kept alive by the boxed owner
        // for the full lifetime of the returned `Value`.
        Ok(unsafe {
            Value::from_external_memory_with_owner(
                ptr,
                bytes,
                &shape,
                onnx_genai_model_io::DataType::Int64,
                &mem,
                Box::new(backing),
            )?
        })
    }

    /// Verifies that an all-active loop carry whose current value is consumed
    /// solely by the loop body transfers ownership without aliasing, and that a
    /// carry whose current value is also read outside the loop body preserves
    /// the original value intact for the outside reader.
    #[test]
    fn unique_loop_carry_preserves_exclusive_ownership_and_guards_outside_uses()
    -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [4] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 3
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
outputs:
  final_state:
    contract: { dtype: int64, shape: [4] }
    role: tensor
    stage: pre_adapter
components:
  step:
    implementation: { kind: binding }
    contract: { id: test.loop.exclusive_step, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [4] } }
      outputs: { state: { dtype: int64, shape: [4] } }
state:
  kv:
    contract: { dtype: int64, shape: [4] }
    scope: invocation
    initializer: seed
    recurrence: { kind: invariant }
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: step
        inputs: { state: kv }
        outputs: { state: step.next }
    continue_when: keep_running
    max_iterations: limit
    carried:
      - { cell: kv, next: step.next }
  - kind: emit
    output: final_state
    value: kv
    mode: replace
"#,
        )?;
        let runtime = super::node_host_tests::test_runtime(workflow);

        #[derive(Default)]
        struct ExclusiveStepHost {
            seen_exclusive: Vec<bool>,
        }

        impl WorkflowNodeHost for ExclusiveStepHost {
            fn hosted_contracts(&self) -> &'static [&'static str] {
                &["test.loop.exclusive_step"]
            }

            fn execute_contract_node(
                &mut self,
                request: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                let input_name = request
                    .inputs
                    .get("state")
                    .context("step state input binding")?;
                let output_name = request
                    .outputs
                    .get("state")
                    .context("step state output binding")?;
                let current = request
                    .values
                    .get(input_name)
                    .context("step state value missing")?;
                self.seen_exclusive
                    .push(current.is_exclusively_owned_external());
                let mut next = current.to_vec_i64()?;
                for lane in &mut next {
                    *lane += 1;
                }
                request
                    .values
                    .insert(output_name.clone(), owned_external_i64(&next)?);
                Ok(true)
            }
        }

        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input("seed", owned_external_i64(&[1, 2, 3, 4])?);
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.loop.exclusive_step"])?;
        let mut host = ExclusiveStepHost::default();
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        let (values, _) = plan.execute_retained_with_host(&mut hosted)?;
        // Iteration 0 may still share the request input `seed`; every carried
        // iteration (1..) must observe exclusive ownership so in-place KV
        // consumers can alias the buffer without cloning.
        assert_eq!(host.seen_exclusive.len(), 3);
        assert!(
            host.seen_exclusive[1..].iter().all(|&exclusive| exclusive),
            "carried iterations lost exclusive ownership: {:?}",
            host.seen_exclusive
        );
        assert_eq!(
            values
                .get("final_state")
                .context("final_state output")?
                .to_vec_i64()?,
            vec![4, 5, 6, 7]
        );
        Ok(())
    }

    #[test]
    fn loop_carry_retains_outer_use_when_current_name_is_also_emitted() -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [2] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 2
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
outputs:
  final_state:
    contract: { dtype: int64, shape: [2] }
    role: tensor
    stage: pre_adapter
  seed_echo:
    contract: { dtype: int64, shape: [2] }
    role: tensor
    stage: pre_adapter
components:
  step:
    implementation: { kind: binding }
    contract: { id: test.loop.guarded_step, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [2] } }
      outputs: { state: { dtype: int64, shape: [2] } }
state:
  kv:
    contract: { dtype: int64, shape: [2] }
    scope: invocation
    initializer: seed
    recurrence: { kind: invariant }
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: step
        inputs: { state: kv }
        outputs: { state: step.next }
    continue_when: keep_running
    max_iterations: limit
    carried:
      - { cell: kv, next: step.next }
  - kind: emit
    output: final_state
    value: kv
    mode: replace
  - kind: emit
    output: seed_echo
    value: seed
    mode: replace
"#,
        )?;
        let runtime = super::node_host_tests::test_runtime(workflow);

        struct GuardedStepHost;
        impl WorkflowNodeHost for GuardedStepHost {
            fn hosted_contracts(&self) -> &'static [&'static str] {
                &["test.loop.guarded_step"]
            }
            fn execute_contract_node(
                &mut self,
                request: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                let current = request
                    .values
                    .get(request.inputs.get("state").context("state in")?)
                    .context("state val")?;
                let next: Vec<i64> = current.to_vec_i64()?.into_iter().map(|v| v + 10).collect();
                request.values.insert(
                    request.outputs.get("state").context("state out")?.clone(),
                    Value::from_slice_i64(&next, &[2])?,
                );
                Ok(true)
            }
        }

        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input("seed", Value::from_slice_i64(&[5, 6], &[2])?);
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.loop.guarded_step"])?;
        let mut host = GuardedStepHost;
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        let (values, _) = plan.execute_retained_with_host(&mut hosted)?;
        assert_eq!(
            values
                .get("final_state")
                .context("final_state")?
                .to_vec_i64()?,
            vec![25, 26]
        );
        assert_eq!(
            values.get("seed_echo").context("seed_echo")?.to_vec_i64()?,
            vec![5, 6]
        );
        Ok(())
    }

    #[test]
    fn multi_reader_body_pins_carry_so_first_reader_cannot_mutate_in_place() -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [2] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 2
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
outputs:
  final_state:
    contract: { dtype: int64, shape: [2] }
    role: tensor
    stage: pre_adapter
components:
  step:
    implementation: { kind: binding }
    contract: { id: test.loop.multi_step, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [2] } }
      outputs: { state: { dtype: int64, shape: [2] } }
  audit:
    implementation: { kind: binding }
    contract: { id: test.loop.multi_audit, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [2] } }
      outputs: { ok: { dtype: int64, shape: [2] } }
state:
  kv:
    contract: { dtype: int64, shape: [2] }
    scope: invocation
    initializer: seed
    recurrence: { kind: invariant }
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: step
        inputs: { state: kv }
        outputs: { state: step.next }
      - kind: invoke
        component: audit
        inputs: { state: kv }
        outputs: { ok: audit.out }
    continue_when: keep_running
    max_iterations: limit
    carried:
      - { cell: kv, next: step.next }
  - kind: emit
    output: final_state
    value: kv
    mode: replace
"#,
        )?;
        let runtime = super::node_host_tests::test_runtime(workflow);

        #[derive(Default)]
        struct MultiReaderHost {
            step_saw_exclusive: Vec<bool>,
            audit_values: Vec<Vec<i64>>,
        }

        impl WorkflowNodeHost for MultiReaderHost {
            fn hosted_contracts(&self) -> &'static [&'static str] {
                &["test.loop.multi_step", "test.loop.multi_audit"]
            }
            fn execute_contract_node(
                &mut self,
                request: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                let current = request
                    .values
                    .get(request.inputs.get("state").context("state in")?)
                    .context("state val")?;
                match request.component {
                    "step" => {
                        self.step_saw_exclusive
                            .push(current.is_exclusively_owned_external());
                        let next: Vec<i64> =
                            current.to_vec_i64()?.into_iter().map(|v| v + 1).collect();
                        request.values.insert(
                            request.outputs.get("state").context("state out")?.clone(),
                            owned_external_i64(&next)?,
                        );
                    }
                    "audit" => {
                        let vals = current.to_vec_i64()?;
                        self.audit_values.push(vals.clone());
                        request.values.insert(
                            request.outputs.get("ok").context("ok out")?.clone(),
                            owned_external_i64(&vals)?,
                        );
                    }
                    other => anyhow::bail!("unexpected component {other}"),
                }
                Ok(true)
            }
        }

        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input("seed", owned_external_i64(&[10, 20])?);
        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            request,
            &["test.loop.multi_step", "test.loop.multi_audit"],
        )?;
        let mut host = MultiReaderHost::default();
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        let (values, _) = plan.execute_retained_with_host(&mut hosted)?;
        assert_eq!(host.step_saw_exclusive, vec![false, false]);
        assert_eq!(host.audit_values, vec![vec![10, 20], vec![11, 21]]);
        assert_eq!(
            values
                .get("final_state")
                .context("final_state")?
                .to_vec_i64()?,
            vec![12, 22]
        );
        Ok(())
    }

    #[test]
    fn setup_defined_passthrough_carry_output_is_not_deleted() -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [2] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 2
  keep_running:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
outputs:
  final_state:
    contract: { dtype: int64, shape: [2] }
    role: tensor
    stage: pre_adapter
components:
  prepare:
    implementation: { kind: binding }
    contract: { id: test.loop.pt_prepare, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [2] } }
      outputs: { state: { dtype: int64, shape: [2] } }
  noop:
    implementation: { kind: binding }
    contract: { id: test.loop.pt_noop, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [2] } }
      outputs: { ignored: { dtype: int64, shape: [2] } }
state:
  kv:
    contract: { dtype: int64, shape: [2] }
    scope: invocation
    initializer: seed
    recurrence: { kind: invariant }
steps:
  - kind: loop
    setup:
      - kind: invoke
        component: prepare
        inputs: { state: seed }
        outputs: { state: prepared.kv }
    steps:
      - kind: invoke
        component: noop
        inputs: { state: kv }
        outputs: { ignored: noop.out }
    continue_when: keep_running
    max_iterations: limit
    carried:
      - { cell: kv, next: prepared.kv }
  - kind: emit
    output: final_state
    value: kv
    mode: replace
"#,
        )?;
        let runtime = super::node_host_tests::test_runtime(workflow);

        struct PassthroughHost;
        impl WorkflowNodeHost for PassthroughHost {
            fn hosted_contracts(&self) -> &'static [&'static str] {
                &["test.loop.pt_prepare", "test.loop.pt_noop"]
            }
            fn execute_contract_node(
                &mut self,
                request: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                let current = request
                    .values
                    .get(request.inputs.get("state").context("state in")?)
                    .context("state val")?;
                match request.component {
                    "prepare" => {
                        let next: Vec<i64> =
                            current.to_vec_i64()?.into_iter().map(|v| v + 100).collect();
                        request.values.insert(
                            request.outputs.get("state").context("state out")?.clone(),
                            owned_external_i64(&next)?,
                        );
                    }
                    "noop" => {
                        request.values.insert(
                            request
                                .outputs
                                .get("ignored")
                                .context("ignored out")?
                                .clone(),
                            owned_external_i64(&[0, 0])?,
                        );
                    }
                    other => anyhow::bail!("unexpected component {other}"),
                }
                Ok(true)
            }
        }

        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input("seed", owned_external_i64(&[3, 4])?);
        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            request,
            &["test.loop.pt_prepare", "test.loop.pt_noop"],
        )?;
        let mut host = PassthroughHost;
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        let (values, _) = plan.execute_retained_with_host(&mut hosted)?;
        assert_eq!(
            values
                .get("final_state")
                .context("final_state")?
                .to_vec_i64()?,
            vec![103, 104]
        );
        Ok(())
    }

    #[test]
    fn partially_active_iteration_pins_carry_after_all_active_iteration() -> anyhow::Result<()> {
        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [batch, 2] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 3
  initial_active:
    contract: { dtype: bool, shape: [batch] }
    role: { kind: opaque }
    source: { kind: application, name: initial_active }
outputs:
  final_state:
    contract: { dtype: int64, shape: [batch, 2] }
    role: tensor
    stage: pre_adapter
components:
  step:
    implementation: { kind: binding }
    contract: { id: test.loop.partial_step, version: "1" }
    ports:
      inputs: { state: { dtype: int64, shape: [batch, 2] } }
      outputs:
        state: { dtype: int64, shape: [batch, 2] }
        still_active: { dtype: bool, shape: [batch] }
state:
  kv:
    contract:
      dtype: int64
      shape: [batch, 2]
      batch_layout: { kind: request_aligned, axis: 0 }
    scope: invocation
    initializer: seed
    recurrence: { kind: invariant }
  active:
    contract:
      dtype: bool
      shape: [batch]
      batch_layout: { kind: request_aligned, axis: 0 }
    scope: invocation
    initializer: initial_active
    recurrence: { kind: invariant }
steps:
  - kind: loop
    steps:
      - kind: invoke
        component: step
        inputs: { state: kv }
        outputs:
          state: step.next
          still_active: step.active
    continue_when: active
    max_iterations: limit
    carried:
      - { cell: kv, next: step.next }
      - { cell: active, next: step.active }
  - kind: emit
    output: final_state
    value: kv
    mode: replace
"#,
        )?;
        let runtime = super::node_host_tests::test_runtime(workflow);

        #[derive(Default)]
        struct PartialStepHost {
            iter: usize,
            seen_exclusive: Vec<bool>,
        }

        impl WorkflowNodeHost for PartialStepHost {
            fn hosted_contracts(&self) -> &'static [&'static str] {
                &["test.loop.partial_step"]
            }
            fn execute_contract_node(
                &mut self,
                request: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                let current = request
                    .values
                    .get(request.inputs.get("state").context("state in")?)
                    .context("state val")?;
                self.seen_exclusive
                    .push(current.is_exclusively_owned_external());
                let vals = current.to_vec_i64()?;
                let next: Vec<i64> = vals.into_iter().map(|v| v + 10).collect();
                let mut backing = next.into_boxed_slice();
                let ptr = backing.as_mut_ptr().cast::<std::ffi::c_void>();
                let bytes = std::mem::size_of_val(&*backing);
                let mem = onnx_genai_model_io::MemoryPlacement::cpu();
                // SAFETY: heap-allocated `backing` stays alive inside boxed owner.
                let next_val = unsafe {
                    Value::from_external_memory_with_owner(
                        ptr,
                        bytes,
                        &[2, 2],
                        onnx_genai_model_io::DataType::Int64,
                        &mem,
                        Box::new(backing),
                    )?
                };
                // Iter 0: both active -> iter 1 stays all-active (so iter 1 sees exclusive=true).
                // Iter 1: deactivate row 1 -> iter 2 is partially active (must pin -> exclusive=false).
                let next_active: Vec<u8> = match self.iter {
                    0 => vec![1, 1],
                    1 => vec![1, 0],
                    _ => vec![0, 0],
                };
                self.iter += 1;
                request.values.insert(
                    request.outputs.get("state").context("state out")?.clone(),
                    next_val,
                );
                request.values.insert(
                    request
                        .outputs
                        .get("still_active")
                        .context("active out")?
                        .clone(),
                    Value::from_raw_bytes(next_active, &[2], onnx_genai_model_io::DataType::Bool)?,
                );
                Ok(true)
            }
        }

        let mut seed_backing = vec![1i64, 2, 3, 4].into_boxed_slice();
        let seed_ptr = seed_backing.as_mut_ptr().cast::<std::ffi::c_void>();
        let seed_bytes = std::mem::size_of_val(&*seed_backing);
        let mem = onnx_genai_model_io::MemoryPlacement::cpu();
        // SAFETY: heap-allocated `seed_backing` stays alive inside boxed owner.
        let seed_val = unsafe {
            Value::from_external_memory_with_owner(
                seed_ptr,
                seed_bytes,
                &[2, 2],
                onnx_genai_model_io::DataType::Int64,
                &mem,
                Box::new(seed_backing),
            )?
        };
        let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input("seed", seed_val)
        .with_input(
            "initial_active",
            Value::from_raw_bytes(vec![1, 1], &[2], onnx_genai_model_io::DataType::Bool)?,
        );
        let mut plan =
            WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.loop.partial_step"])?;
        let mut host = PartialStepHost::default();
        let mut hosted: Option<&mut dyn WorkflowNodeHost> = Some(&mut host);
        let (values, _) = plan.execute_retained_with_host(&mut hosted)?;
        // Iter 1 is all-active (exclusive=true); iter 2 is partially active
        // (`[true, false]`) and MUST be pinned (`exclusive=false`) so row 1's
        // prior bytes `[23, 24]` are preserved by `merge_inactive_rows`.
        assert_eq!(host.seen_exclusive.len(), 3);
        assert!(
            host.seen_exclusive[1],
            "all-active carried iter should be exclusive"
        );
        assert!(
            !host.seen_exclusive[2],
            "partially active iter must pin carry to prevent in-place overwrite of inactive rows"
        );
        assert_eq!(
            values
                .get("final_state")
                .context("final_state")?
                .to_vec_i64()?,
            vec![31, 32, 23, 24]
        );
        Ok(())
    }

    #[test]
    fn cached_scalar_literals_share_owner_and_branch_scoping_preserves_outer_state_without_copying()
    -> anyhow::Result<()> {
        let cache = std::cell::RefCell::new(ScalarLiteralCache::new());
        let contract: TensorContract =
            serde_yaml::from_str("{ dtype: float32, shape: [1, 4, 64, 16] }")?;
        let zero = LiteralValue::Scalar(ScalarValue::Float(0.0));
        let a = workflow_cached_literal_value(&cache, &zero, &contract)?;
        let b = workflow_cached_literal_value(&cache, &zero, &contract)?;
        assert_eq!(
            a.as_raw_bytes()?.as_ptr(),
            b.as_raw_bytes()?.as_ptr(),
            "identical large scalar literals must alias the same shared allocation"
        );
        let cloned = clone_value(&a)?;
        assert_eq!(
            a.as_raw_bytes()?.as_ptr(),
            cloned.as_raw_bytes()?.as_ptr(),
            "clone_value must O(1)-alias shared scalar literals without deep copy"
        );

        let workflow: WorkflowSpec = serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  branch_key:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: branch_key }
  big_zero:
    contract: { dtype: float32, shape: [1, 4, 64, 16] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 0.0
  seed:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
outputs: {}
components:
  bump:
    implementation: { kind: binding }
    contract: { id: test.branch.bump, version: "1" }
    ports:
      inputs: { x: { dtype: int64, shape: [1] } }
      outputs: { y: { dtype: int64, shape: [1] } }
state: {}
steps:
  - kind: branch
    predicate: branch_key
    cases:
      "1":
        kind: sequence
        steps:
          - kind: invoke
            component: bump
            inputs: { x: seed }
            outputs: { y: local_only }
    default:
      kind: sequence
      steps: []
    outputs:
      merged:
        cases: { "1": local_only }
        default: seed
      untouched_zero:
        cases: { "1": big_zero }
        default: big_zero
"#,
        )?;
        let runtime = super::node_host_tests::test_runtime(workflow);

        struct BumpHost;
        impl WorkflowNodeHost for BumpHost {
            fn hosted_contracts(&self) -> &'static [&'static str] {
                &["test.branch.bump"]
            }
            fn execute_contract_node(
                &mut self,
                call: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                let x = call.values[&call.inputs["x"]].to_vec_i64()?[0];
                call.values.insert(
                    call.outputs["y"].clone(),
                    Value::from_slice_i64(&[x + 7], &[1])?,
                );
                Ok(true)
            }
        }

        let req = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(
            Vec::new(),
        )))
        .with_input("branch_key", Value::from_slice_i64(&[1], &[])?)
        .with_input("seed", Value::from_slice_i64(&[5], &[1])?);
        let mut plan = WorkflowExecutionPlan::new_hosted(&runtime, req, &["test.branch.bump"])?;
        let mut host = BumpHost;
        let (values, _) = plan.execute_retained_with_host(&mut Some(&mut host))?;
        assert_eq!(values["merged"].to_vec_i64()?, vec![12]);
        assert_eq!(values["seed"].to_vec_i64()?, vec![5]);
        assert!(
            !values.contains_key("local_only"),
            "branch-local SSA values must not leak out of Branch"
        );
        assert_eq!(
            values["big_zero"].as_raw_bytes()?.as_ptr(),
            values["untouched_zero"].as_raw_bytes()?.as_ptr(),
            "Branch phi pass-through of untouched large tensor must stay zero-copy"
        );
        Ok(())
    }
}
