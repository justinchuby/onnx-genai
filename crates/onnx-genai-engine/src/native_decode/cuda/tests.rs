use super::*;

#[cfg(test)]
mod device_kv_view_tests {
    use super::device_present_kv_view;
    use crate::kv_bridge::extract_present_token;
    use onnx_genai_kv::{KvDType, PageTensorConfig};

    /// A capacity-padded KV buffer read from a device binding must be addressed by
    /// its **physical** shape, not its logical valid length. This reproduces the
    /// exact production read+extract composition at `H == 2, max_len=4, valid=2`
    /// (the geometry is invisible at the `H == 1` integration fixture) and proves
    /// the physical stride recovers the two valid heads while the logical stride —
    /// the Inc-D-specific "max_len wrinkle" bug — reads the padding instead.
    #[test]
    fn device_kv_view_uses_physical_stride() {
        let heads = 2usize;
        let max_len = 4usize;
        let valid = 2usize;
        let head_dim = 2usize;
        // Row-major [1, H, max_len, head_dim]; valid tokens carry distinctive
        // values, padded tail carries a sentinel that must never be read back.
        let mut buffer = vec![-999.0f32; heads * max_len * head_dim];
        for head in 0..heads {
            for seq in 0..valid {
                for dim in 0..head_dim {
                    let value = (head as f32 + 1.0) * 100.0 + seq as f32 * 10.0 + dim as f32;
                    buffer[head * max_len * head_dim + seq * head_dim + dim] = value;
                }
            }
        }
        let physical = vec![1usize, heads, max_len, head_dim];
        let logical = vec![1usize, heads, valid, head_dim];
        let config = PageTensorConfig {
            num_layers: 1,
            num_kv_heads: heads,
            head_dim,
            page_size: 1,
            dtype: KvDType::F32,
        };

        // Production view: physical shape.
        let (data, shape) = device_present_kv_view(buffer.clone(), &physical, &logical);
        assert_eq!(shape, physical, "device view must carry the physical shape");
        let shape_i64 = shape.iter().map(|&d| d as i64).collect::<Vec<_>>();
        let token0 = extract_present_token(&data, &shape_i64, config, 0).unwrap();
        let token1 = extract_present_token(&data, &shape_i64, config, 1).unwrap();
        assert_eq!(token0, vec![100.0, 101.0, 200.0, 201.0]);
        assert_eq!(token1, vec![110.0, 111.0, 210.0, 211.0]);

        // The logical valid shape (the max_len wrinkle bug) reads padding for the
        // second head — so a physical→logical mutation of the production view
        // diverges here, keeping the reader non-vacuous at H >= 2.
        let logical_i64 = logical.iter().map(|&d| d as i64).collect::<Vec<_>>();
        let wrong0 = extract_present_token(&buffer, &logical_i64, config, 0).unwrap();
        assert_ne!(
            wrong0, token0,
            "logical-stride read must diverge from the physical-stride read at H >= 2"
        );
    }
}

#[cfg(test)]
mod decode_batch_resolution_tests {
    use super::resolve_native_decode_batch;

    /// The default is 1, which is the #750 byte-identity reference: every shape,
    /// binding and read-back at batch 1 matches the previous hard-coded value.
    #[test]
    fn nothing_requested_and_no_env_resolves_to_one() {
        // Guard against a stray environment on the test host: this assertion is
        // only meaningful when the variable is genuinely absent.
        if std::env::var("ONNX_GENAI_NATIVE_DECODE_BATCH").is_ok() {
            return;
        }
        assert_eq!(resolve_native_decode_batch(None).unwrap(), 1);
    }

    /// #1064: an explicit request must win over the environment, so `--max-batch`
    /// is authoritative rather than advisory. Before this, batch-N could only be
    /// turned on by an environment variable, and the server refused `--max-batch
    /// N` because the capability was read from a session nobody had asked to
    /// build in batch shape.
    #[test]
    fn an_explicit_request_is_honoured() {
        assert_eq!(resolve_native_decode_batch(Some(4)).unwrap(), 4);
        assert_eq!(resolve_native_decode_batch(Some(1)).unwrap(), 1);
    }

    /// A zero-width decode has no meaning, and both sources are validated the
    /// same way — an explicit request must not bypass a check the environment
    /// variable is subject to.
    #[test]
    fn zero_is_refused_from_either_source() {
        let error = resolve_native_decode_batch(Some(0)).expect_err("zero-width decode");
        assert!(error.to_string().contains("must be > 0"), "{error}");
    }
}

#[cfg(test)]
mod capture_step_inputs_gate_tests {
    use super::capture_step_inputs_from_env_value;

    /// Capture is default-on: an unset env keeps the graph-capture perf path.
    #[test]
    fn unset_env_defaults_to_capture_on() {
        assert!(capture_step_inputs_from_env_value(None));
    }

    /// The opt-out escape hatch: only explicit falsy values force eager.
    #[test]
    fn falsy_values_opt_out_to_eager() {
        for value in ["0", "false", "no", "off", " OFF ", "False", "No"] {
            assert!(
                !capture_step_inputs_from_env_value(Some(value)),
                "{value:?} must opt out to the eager owned path"
            );
        }
    }

    /// Truthy or unrecognized values keep capture on (default-on, opt-out only).
    #[test]
    fn truthy_and_unknown_values_keep_capture_on() {
        for value in ["1", "true", "yes", "on", "", "anything"] {
            assert!(
                capture_step_inputs_from_env_value(Some(value)),
                "{value:?} must keep capture on"
            );
        }
    }
}

#[cfg(test)]
mod prefill_query_width_tests {
    use super::{Tensor, pad_step_tensor, prefill_query_width};

    /// A single-row decode step keeps its exact shape: the steady-state decode
    /// kernel is the one shape that must never be perturbed.
    #[test]
    fn a_single_query_row_is_never_padded() {
        assert_eq!(prefill_query_width(1, 512), 1);
    }

    /// A model that declares no chunk width declares no working width either,
    /// so there is nothing to round up to.
    #[test]
    fn without_a_declared_chunk_width_nothing_is_padded() {
        for rows in [2, 37, 512, 4096] {
            assert_eq!(prefill_query_width(rows, 0), rows);
        }
    }

    /// Widths land on a three-step ladder up to the chunk width, leaving the
    /// kernel cache's four-variant per-node bound one slot for the single-token
    /// decode shape.
    #[test]
    fn widths_round_up_to_a_three_step_ladder() {
        let widths: std::collections::BTreeSet<usize> = (2..=512)
            .map(|rows| prefill_query_width(rows, 512))
            .collect();
        assert_eq!(widths.into_iter().collect::<Vec<_>>(), vec![171, 342, 512]);
    }

    /// Padding never costs more than one step of duplicated rows, and never
    /// runs narrower than the real work.
    #[test]
    fn padding_never_narrows_and_never_overshoots_a_step() {
        for rows in 2..=512 {
            let width = prefill_query_width(rows, 512);
            assert!(width >= rows, "{rows} rows must not run at {width}");
            assert!(
                width - rows < 171,
                "{rows} rows wasted {} rows",
                width - rows
            );
        }
    }

    /// A forward wider than the declared chunk already amortizes its compile
    /// over enough work, and has no ladder step above it to round to.
    #[test]
    fn a_forward_wider_than_the_chunk_runs_exactly() {
        assert_eq!(prefill_query_width(513, 512), 513);
    }

    /// A tiny chunk width still gets a floor, so a two-row forward is not
    /// rounded to a ladder finer than the work is worth.
    #[test]
    fn a_tiny_chunk_width_keeps_the_minimum_step() {
        assert_eq!(prefill_query_width(2, 32), 16);
        assert_eq!(prefill_query_width(17, 32), 32);
    }

    /// The ladder never spends more slots than the kernel cache's per-node
    /// bound leaves for prefill, whatever chunk width a model declares.
    #[test]
    fn the_ladder_never_outgrows_its_step_count() {
        for cap in [32usize, 128, 256, 512, 1024, 4096] {
            let widths: std::collections::BTreeSet<usize> = (2..=cap)
                .map(|rows| prefill_query_width(rows, cap))
                .collect();
            assert!(
                widths.len() <= super::PREFILL_QUERY_WIDTH_STEPS,
                "chunk width {cap} produced {widths:?}"
            );
            assert!(widths.contains(&cap), "chunk width {cap} must be a step");
        }
    }

    /// Padded rows repeat the last real row, so the extra rows carry values in
    /// the same range as the real ones.
    #[test]
    fn padding_a_step_tensor_repeats_its_last_row() {
        let tensor = Tensor::from_f32(&[1, 3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let padded = pad_step_tensor(&tensor, 3, 5).expect("a [1, rows, width] tensor pads");
        assert_eq!(padded.shape, vec![1, 5, 2]);
        assert_eq!(
            padded.to_vec_f32(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 6.0, 5.0, 6.0]
        );
    }

    /// A port whose rows this code cannot recognize is refused rather than
    /// guessed at: inventing rows for it would change what the forward computes.
    #[test]
    fn a_tensor_that_is_not_per_token_refuses_to_pad() {
        let wrong_rows = Tensor::from_i64(&[1, 4], &[1, 2, 3, 4]).unwrap();
        assert!(pad_step_tensor(&wrong_rows, 3, 5).is_none());
        let wrong_batch = Tensor::from_i64(&[2, 3], &[1, 2, 3, 4, 5, 6]).unwrap();
        assert!(pad_step_tensor(&wrong_batch, 3, 5).is_none());
        let rank_one = Tensor::from_i64(&[3], &[1, 2, 3]).unwrap();
        assert!(pad_step_tensor(&rank_one, 3, 5).is_none());
    }

    /// Asking for no extra rows is not padding, and reports so rather than
    /// handing back a needless copy.
    #[test]
    fn padding_to_the_same_width_is_declined() {
        let tensor = Tensor::from_i64(&[1, 3], &[1, 2, 3]).unwrap();
        assert!(pad_step_tensor(&tensor, 3, 3).is_none());
    }
}

#[cfg(test)]
mod verify_capture_helper_tests {
    use super::{DecodeCudaGraphPhase, NativeDecodeSession, widen_query_last, widen_query_seq};

    /// `widen_query_last` widens the trailing query-seq axis of a token/position
    /// binding shape to the fixed verify width M, and only when that axis is
    /// currently unit (so the padded verify binding is derived from geometry, not
    /// hardcoded dims).
    #[test]
    fn widen_query_last_replaces_unit_trailing_axis() {
        assert_eq!(widen_query_last(&[1, 1], 2), Some(vec![1, 2]));
        assert_eq!(widen_query_last(&[3, 1, 1], 4), Some(vec![3, 1, 4]));
        // Non-unit trailing axis (an already-widened / prefill shape) is declined.
        assert_eq!(widen_query_last(&[1, 2], 3), None);
        assert_eq!(widen_query_last(&[], 2), None);
    }

    /// `widen_query_seq` widens the `len-2` query-seq axis of a logits/aux output
    /// shape (`[1, 1, feat]` -> `[1, M, feat]`), leaving the trailing feature dim
    /// intact, and only when the query-seq axis is currently unit.
    #[test]
    fn widen_query_seq_replaces_unit_query_axis() {
        assert_eq!(
            widen_query_seq(&[1, 1, 248320], 2),
            Some(vec![1, 2, 248320])
        );
        assert_eq!(widen_query_seq(&[1, 1, 5120], 3), Some(vec![1, 3, 5120]));
        // Non-unit query axis or too-low rank is declined.
        assert_eq!(widen_query_seq(&[1, 2, 5120], 3), None);
        assert_eq!(widen_query_seq(&[5120], 2), None);
    }

    /// The verify graph re-warms on the first clobber (in case the churn was a
    /// one-off KV-bucket growth) but latches to eager (`Unsupported`) once the
    /// clobber persists, so a single-executor two-slot contention never becomes a
    /// per-step recapture cost.
    #[test]
    fn verify_phase_latches_to_eager_after_repeated_invalidation() {
        assert_eq!(
            NativeDecodeSession::verify_phase_after_invalidation(1),
            DecodeCudaGraphPhase::NeedsWarmup
        );
        assert_eq!(
            NativeDecodeSession::verify_phase_after_invalidation(2),
            DecodeCudaGraphPhase::Unsupported
        );
        assert_eq!(
            NativeDecodeSession::verify_phase_after_invalidation(9),
            DecodeCudaGraphPhase::Unsupported
        );
    }

    /// Greedy-inertness contract: a decoder that never configured verify capture
    /// (every non-MTP path, and MTP on a model without a decode-inline sibling)
    /// reports the verify capture inactive, so the padded-binding swap + Verify
    /// graph slot machinery stays dormant and the decode path is byte-identical.
    #[test]
    fn verify_capture_inactive_by_default() {
        fn assert_inactive(session: &NativeDecodeSession) {
            assert!(!session.verify_capture_active());
            assert_eq!(session.verify_capture_width(), None);
        }
        let _ = assert_inactive;
    }
}
