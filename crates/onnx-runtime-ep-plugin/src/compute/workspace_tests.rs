use onnx_runtime_ir::Node;

use super::*;

#[cfg(test)]
mod workspace_math_tests {
    use super::{align_workspace_window, workspace_block_bytes, workspace_trace_line};

    /// The over-allocation must be exactly enough that align-up always fits —
    /// no more (wasted device memory per dispatch) and no less (out-of-bounds).
    #[test]
    fn block_size_covers_the_worst_case_misalignment() {
        for alignment in [1usize, 8, 64, 256, 4096] {
            let total = workspace_block_bytes(1000, alignment).expect("no overflow");
            assert_eq!(total, 1000 + alignment - 1);
            // Worst case: the allocator returns a block one byte past alignment.
            let base = alignment * 4 + 1;
            let aligned = align_workspace_window(base, total, 1000, alignment).expect("must fit");
            assert!(aligned >= base, "aligned pointer moved backwards");
            assert!(
                aligned.is_multiple_of(alignment),
                "aligned pointer {aligned:#x} does not satisfy {alignment}"
            );
            assert!(
                aligned + 1000 <= base + total,
                "aligned window escapes the block"
            );
        }
    }

    /// An already-aligned base must not be moved — otherwise every dispatch
    /// silently wastes up to `alignment - 1` bytes it did not need to.
    #[test]
    fn an_aligned_base_is_returned_unchanged() {
        let aligned = align_workspace_window(4096, 4096 + 255, 4096, 256).expect("must fit");
        assert_eq!(aligned, 4096);
    }

    /// A request whose padded size cannot be represented must be rejected
    /// rather than wrapping to a tiny allocation the kernel then overruns.
    #[test]
    fn an_overflowing_request_is_rejected_not_wrapped() {
        let err = workspace_block_bytes(usize::MAX, 256).expect_err("must reject");
        assert!(err.contains("overflows usize"), "got: {err}");
    }

    /// Aligning a pointer near the top of the address space must fail closed,
    /// not wrap around to a low address.
    #[test]
    fn aligning_near_the_address_space_top_is_rejected() {
        let err = align_workspace_window(usize::MAX - 8, 8, 8, 256).expect_err("must reject");
        assert!(
            err.contains("overflows usize") || err.contains("escapes"),
            "got: {err}"
        );
    }

    /// The containment check is the last line of defence: if the block is too
    /// small for the aligned window, no pointer may be handed out.
    #[test]
    fn a_window_escaping_the_block_is_rejected() {
        // 64 bytes requested from a 64-byte block whose base is misaligned:
        // aligning up leaves fewer than 64 bytes.
        let err = align_workspace_window(0x1001, 64, 64, 256).expect_err("must reject");
        assert!(err.contains("escapes"), "got: {err}");
    }

    /// The trace exists to answer two device-only questions from the pointer
    /// itself, so it must report the block address (comparable across steps)
    /// and the alignment ORT actually delivered — not a restatement of what the
    /// kernel asked for.
    #[test]
    fn a_trace_line_reports_the_block_the_reader_has_to_compare() {
        let line = workspace_trace_line(
            "Attention_0",
            0x7f00_0000_1000,
            0x7f00_0000_1000,
            96,
            351,
            256,
        );
        assert!(
            line.contains("block=0x7f0000001000"),
            "the block address is what identifies reuse across steps: {line}"
        );
        assert!(
            line.contains("ptr=0x7f0000001000"),
            "the served pointer must be shown next to the block: {line}"
        );
        assert!(
            line.contains("skew=0"),
            "an already-aligned block must report zero skew: {line}"
        );
        assert!(
            line.contains("bytes=96")
                && line.contains("align=256")
                && line.contains("requested_block=351"),
            "the request the block answers must travel with it: {line}"
        );
    }

    /// `block_align` is the load-bearing field: it says whether ORT's scratch
    /// already met the kernel's alignment or the executor had to skew the
    /// pointer, which is the difference between "ORT aligns for us" and "our
    /// over-allocation is doing the work".
    #[test]
    fn block_alignment_is_measured_from_the_address_not_assumed() {
        let under = workspace_trace_line("n", 0x1040, 0x1100, 8, 263, 256);
        assert!(
            under.contains("block_align=64"),
            "0x1040 is 64-byte aligned and no more: {under}"
        );
        assert!(
            under.contains("skew=192"),
            "the executor had to move the pointer 192 bytes to reach 256: {under}"
        );

        let over = workspace_trace_line("n", 0x2000, 0x2000, 8, 263, 256);
        assert!(
            over.contains("block_align=4096"),
            "measurement must saturate at the 4096 cap, not report 256: {over}"
        );
    }

    /// A null block never reaches the trace (`alloc_scratch` rejects it), but
    /// the formatter must not loop forever if it ever did.
    #[test]
    fn a_zero_block_reports_zero_alignment_instead_of_looping() {
        let line = workspace_trace_line("n", 0, 0, 8, 8, 8);
        assert!(line.contains("block_align=0"), "got: {line}");
    }
}

#[cfg(test)]
mod workspace_plan_cache_tests {
    //! Falsifiers for [`WorkspacePlanCache`].
    //!
    //! The cache exists to stop `prepare_workspace` re-running an expensive
    //! `Kernel::workspace_requirement` (a cuBLASLt heuristic search on the CUDA
    //! GEMM kernels) on every dispatch of a shape it has already planned. Every
    //! test here therefore asserts on the **observed number of planning calls**
    //! and on **which requirement was returned** — never on a summary of the
    //! cache's own state — so a cache that silently returns the wrong plan
    //! cannot pass by reporting a plausible hit count.

    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use onnx_runtime_ep_api::kernel::{TensorMetadata, WorkspacePreparation, WorkspaceRequirement};
    use onnx_runtime_ep_api::tensor::{DevicePtr, TensorView};
    use onnx_runtime_ir::DataType;

    use super::{OperandKey, WORKSPACE_PLAN_CACHE_CAPACITY, WorkspacePlanCache};

    fn requirement(bytes: u64) -> WorkspacePreparation {
        WorkspacePreparation::Ready(WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(bytes),
            alignment: 256,
            ..WorkspaceRequirement::NONE
        })
    }

    /// Stands in for a kernel whose `workspace_requirement` is expensive: it
    /// counts how many times it actually ran and derives the answer from the
    /// metadata, so a stale hit is visible as a wrong byte count.
    struct CountingPlanner {
        calls: AtomicUsize,
    }

    impl CountingPlanner {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }

        /// Derive a distinct answer for every distinguishable metadata list, so
        /// serving one signature's plan for another is detectable by value.
        fn plan(&self, metadata: &[TensorMetadata<'_>]) -> Result<WorkspacePreparation, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut bytes = 0u64;
            for meta in metadata {
                let numel: usize = meta.shape.iter().product();
                let elem = meta.dtype.byte_size().max(1);
                let present = u64::from(meta.present);
                bytes += (numel * elem) as u64 * present;
            }
            Ok(requirement(bytes.max(1)))
        }
    }

    fn meta<'a>(dtype: DataType, shape: &'a [usize], present: bool) -> TensorMetadata<'a> {
        TensorMetadata::new(dtype, shape, present)
    }

    /// The signature every dispatch is actually using must survive eviction.
    ///
    /// The cache evicts from the back, so without move-to-front the first
    /// signature inserted drifts to the back and is evicted even though it is
    /// the hot one -- silently restoring the expensive planning call the cache
    /// exists to avoid. Asserted on observed planning calls, not on cache
    /// state.

    #[test]
    fn changed_context_cannot_hit_hot_or_locked_workspace_capacity() {
        use onnx_runtime_ep_api::{OutputMetadata, WorkspaceContextKey};
        for locked in [false, true] {
            let cache = if locked {
                WorkspacePlanCache::locked_only()
            } else {
                WorkspacePlanCache::new()
            };
            let inputs = [meta(DataType::Float32, &[2], true)];
            let outputs = [OutputMetadata::tensor(DataType::Float32, &[2])];
            let calls = AtomicUsize::new(0);
            for (context, bytes, count) in [
                (1, 16, 1),
                (1, 16, 1),
                (4, 64, 2),
                (4, 64, 2),
                (1, 16, 2),
                (4, 64, 2),
            ] {
                let req = cache
                    .get_or_plan(WorkspaceContextKey::new(context), &inputs, &outputs, || {
                        calls.fetch_add(1, Ordering::SeqCst);
                        Ok(requirement(bytes))
                    })
                    .unwrap()
                    .require_ready()
                    .unwrap();
                assert_eq!(req.capacity.minimum(), bytes);
                assert_eq!(calls.load(Ordering::SeqCst), count);
            }
        }
    }

    #[test]
    fn changed_output_facts_cannot_hit_locked_or_published_workspace_plan() {
        use super::*;
        for locked in [false, true] {
            let cache = if locked {
                WorkspacePlanCache::locked_only()
            } else {
                WorkspacePlanCache::new()
            };
            let inputs = [TensorMetadata::new(DataType::Float32, &[2], true)];
            let small = [OutputMetadata::tensor(DataType::Float32, &[4])];
            let large = [OutputMetadata::tensor(DataType::Float32, &[9])];
            let calls = AtomicUsize::new(0);
            let query = |outputs: &[OutputMetadata<'_>], bytes| {
                cache
                    .get_or_plan(
                        onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                        &inputs,
                        outputs,
                        || {
                            calls.fetch_add(1, Ordering::Relaxed);
                            Ok(WorkspacePreparation::Ready(WorkspaceRequirement {
                                capacity: onnx_runtime_ep_api::CapacityRange::exact(bytes),
                                ..WorkspaceRequirement::NONE
                            }))
                        },
                    )
                    .unwrap()
                    .require_ready()
                    .unwrap()
                    .capacity
                    .minimum()
            };
            assert_eq!(query(&small, 16), 16);
            assert_eq!(query(&small, 999), 16); // publishes the recurring small plan
            assert_eq!(query(&large, 36), 36);
            assert_eq!(query(&small, 999), 16);
            assert_eq!(query(&[OutputMetadata::Absent], 0), 0);
            assert_eq!(
                query(
                    &[OutputMetadata::Unresolved {
                        dtype: DataType::Float32
                    }],
                    64
                ),
                64
            );
            assert_eq!(
                query(&[OutputMetadata::tensor(DataType::Float32, &[])], 4),
                4
            );
            assert_eq!(
                query(&[OutputMetadata::tensor(DataType::Float16, &[4])], 8),
                8
            );
            assert_eq!(calls.load(Ordering::Relaxed), 6);
        }
    }

    #[test]
    fn a_repeatedly_used_signature_survives_eviction() {
        // Locked path on purpose: the lock-free slot would serve the repeat
        // access below and the assertion would hold with move-to-front gone.
        let cache = WorkspacePlanCache::locked_only();
        let planner = CountingPlanner::new();

        let hot_shape = vec![1usize];
        let hot = [meta(DataType::Float32, &hot_shape, true)];
        cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &hot,
                &[],
                || planner.plan(&hot),
            )
            .unwrap();

        // Fill the rest of the cache. `hot` is now at the back, next to evict.
        let cold: Vec<Vec<usize>> = (2..=WORKSPACE_PLAN_CACHE_CAPACITY)
            .map(|n| vec![n])
            .collect();
        for sh in &cold {
            let m = [meta(DataType::Float32, sh, true)];
            cache
                .get_or_plan(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &m,
                    &[],
                    || planner.plan(&m),
                )
                .unwrap();
        }

        // Using `hot` again is the access that must promote it.
        let before = planner.calls();
        cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &hot,
                &[],
                || planner.plan(&hot),
            )
            .unwrap();
        assert_eq!(
            planner.calls(),
            before,
            "hot signature was already lost before any eviction"
        );

        // One more distinct signature evicts whatever is at the back.
        let evictor_shape = vec![WORKSPACE_PLAN_CACHE_CAPACITY + 1];
        let evictor = [meta(DataType::Float32, &evictor_shape, true)];
        cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &evictor,
                &[],
                || planner.plan(&evictor),
            )
            .unwrap();

        let before = planner.calls();
        let got = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &hot,
                &[],
                || planner.plan(&hot),
            )
            .unwrap();
        assert_eq!(
            planner.calls(),
            before,
            "the signature every dispatch uses was evicted -- move-to-front is not promoting it"
        );
        assert_eq!(
            got.require_ready().unwrap().capacity.minimum(),
            4,
            "wrong plan served for the hot signature"
        );
    }

    /// The point of the cache: the second dispatch of an unchanged shape must
    /// not re-run the planner. Falsifier — delete the lookup and the call count
    /// becomes 2.

    #[test]
    fn a_repeated_signature_plans_exactly_once() {
        let cache = WorkspacePlanCache::new();
        let planner = CountingPlanner::new();
        let shape = [4usize, 8];
        let metadata = [meta(DataType::Float32, &shape, true)];

        let first = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &metadata,
                &[],
                || planner.plan(&metadata),
            )
            .expect("plan");
        for _ in 0..16 {
            let again = cache
                .get_or_plan(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &metadata,
                    &[],
                    || planner.plan(&metadata),
                )
                .expect("plan");
            assert_eq!(
                again, first,
                "a cache hit must return the same requirement the planner produced"
            );
        }
        assert_eq!(
            planner.calls(),
            1,
            "16 dispatches of one unchanged shape must run the planner once, not 17"
        );
    }

    /// A different shape is a different question. Falsifier — drop `shape` from
    /// the key and the second call returns 128 bytes for a 256-byte geometry.
    #[test]
    fn a_changed_shape_is_replanned_and_not_served_stale() {
        let cache = WorkspacePlanCache::new();
        let planner = CountingPlanner::new();
        let small = [4usize, 8];
        let large = [4usize, 16];

        let small_meta = [meta(DataType::Float32, &small, true)];
        let large_meta = [meta(DataType::Float32, &large, true)];
        let small_req = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &small_meta,
                &[],
                || planner.plan(&small_meta),
            )
            .expect("plan");
        let large_req = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &large_meta,
                &[],
                || planner.plan(&large_meta),
            )
            .expect("plan");

        assert_eq!(
            small_req.require_ready().unwrap().capacity.minimum(),
            4 * 8 * 4
        );
        assert_eq!(
            large_req.require_ready().unwrap().capacity.minimum(),
            4 * 16 * 4,
            "the larger geometry must get its own plan, not the smaller one's"
        );
        assert_eq!(planner.calls(), 2);

        // And both remain individually correct once cached.
        assert_eq!(
            cache
                .get_or_plan(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &small_meta,
                    &[],
                    || planner.plan(&small_meta)
                )
                .expect("plan"),
            small_req
        );
        assert_eq!(
            cache
                .get_or_plan(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &large_meta,
                    &[],
                    || planner.plan(&large_meta)
                )
                .expect("plan"),
            large_req
        );
        assert_eq!(planner.calls(), 2, "both shapes must now be cached");
    }

    /// Same shape, different dtype: the workspace of an f32 GEMM is not the
    /// workspace of an f16 one. Falsifier — drop `dtype` from the key and this
    /// returns the f32 size for f16 operands.
    #[test]
    fn a_changed_dtype_is_replanned_and_not_served_stale() {
        let cache = WorkspacePlanCache::new();
        let planner = CountingPlanner::new();
        let shape = [64usize];

        let f32_meta = [meta(DataType::Float32, &shape, true)];
        let f16_meta = [meta(DataType::Float16, &shape, true)];
        let f32_req = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &f32_meta,
                &[],
                || planner.plan(&f32_meta),
            )
            .expect("plan");
        let f16_req = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &f16_meta,
                &[],
                || planner.plan(&f16_meta),
            )
            .expect("plan");

        assert_eq!(f32_req.require_ready().unwrap().capacity.minimum(), 64 * 4);
        assert_eq!(
            f16_req.require_ready().unwrap().capacity.minimum(),
            64 * 2,
            "an f16 dispatch must not be served the f32 plan"
        );
        assert_eq!(planner.calls(), 2);
    }

    /// Optional-input presence changes the requirement for real kernels
    /// (`MatMulNBits` charges the cuBLASLt epilogue only when `bias` is bound;
    /// `GroupQueryAttention` charges packed staging only for packed QKV).
    /// Falsifier — drop `present` from the key and the absent-bias dispatch is
    /// served the with-bias plan.
    #[test]
    fn a_changed_presence_is_replanned_and_not_served_stale() {
        let cache = WorkspacePlanCache::new();
        let planner = CountingPlanner::new();
        let a = [16usize];
        let bias = [16usize];

        let with_bias = [
            meta(DataType::Float32, &a, true),
            meta(DataType::Float32, &bias, true),
        ];
        let without_bias = [
            meta(DataType::Float32, &a, true),
            meta(DataType::Float32, &bias, false),
        ];
        let with = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &with_bias,
                &[],
                || planner.plan(&with_bias),
            )
            .expect("plan");
        let without = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &without_bias,
                &[],
                || planner.plan(&without_bias),
            )
            .expect("plan");

        assert_eq!(with.require_ready().unwrap().capacity.minimum(), 16 * 4 * 2);
        assert_eq!(
            without.require_ready().unwrap().capacity.minimum(),
            16 * 4,
            "an absent optional operand must not be served the plan that charged for it"
        );
        assert_eq!(planner.calls(), 2);
    }

    /// A different operand count is a different question too — an arity change
    /// must never collide with a prefix of a longer signature.
    #[test]
    fn a_changed_operand_count_is_replanned() {
        let cache = WorkspacePlanCache::new();
        let planner = CountingPlanner::new();
        let shape = [8usize];

        let one = [meta(DataType::Float32, &shape, true)];
        let two = [
            meta(DataType::Float32, &shape, true),
            meta(DataType::Float32, &shape, true),
        ];
        let one_req = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &one,
                &[],
                || planner.plan(&one),
            )
            .expect("plan");
        let two_req = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &two,
                &[],
                || planner.plan(&two),
            )
            .expect("plan");

        assert_eq!(one_req.require_ready().unwrap().capacity.minimum(), 8 * 4);
        assert_eq!(
            two_req.require_ready().unwrap().capacity.minimum(),
            8 * 4 * 2
        );
        assert_eq!(planner.calls(), 2);
    }

    /// Overflowing the capacity must degrade to re-planning, never to a wrong
    /// answer. Falsifier — evict by overwriting an arbitrary slot instead of
    /// the least-recently-used one and the returned bytes stop matching the
    /// signature that asked.
    #[test]
    fn exceeding_capacity_still_answers_every_signature_correctly() {
        let cache = WorkspacePlanCache::new();
        let planner = CountingPlanner::new();
        let shapes: Vec<[usize; 1]> = (1..=(WORKSPACE_PLAN_CACHE_CAPACITY * 3))
            .map(|n| [n])
            .collect();

        for _ in 0..3 {
            for shape in &shapes {
                let metadata = [meta(DataType::Float32, shape.as_slice(), true)];
                let got = cache
                    .get_or_plan(
                        onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                        &metadata,
                        &[],
                        || planner.plan(&metadata),
                    )
                    .expect("plan");
                assert_eq!(
                    got.require_ready().unwrap().capacity.minimum(),
                    (shape[0] * 4) as u64,
                    "signature {shape:?} was served another signature's plan"
                );
            }
        }
        assert!(
            cache.len() <= WORKSPACE_PLAN_CACHE_CAPACITY,
            "the cache must stay bounded, found {} entries",
            cache.len()
        );
    }

    /// The hot signature must survive a one-off shape (a single prefill step
    /// among many decode steps). The flood must run *past* capacity: filling
    /// the cache to exactly capacity never evicts anything, so a shorter loop
    /// passes with or without the promotion and proves nothing. Falsifier —
    /// remove the move-to-front on hit and the hot signature drifts to the
    /// back, gets evicted, and the planner runs again mid-flood.
    #[test]
    fn the_hot_signature_survives_a_flood_of_one_off_shapes() {
        let cache = WorkspacePlanCache::new();
        let planner = CountingPlanner::new();
        let hot = [4096usize];
        let hot_meta = [meta(DataType::Float32, &hot, true)];

        cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &hot_meta,
                &[],
                || planner.plan(&hot_meta),
            )
            .expect("plan");
        let after_hot = planner.calls();

        let flood = WORKSPACE_PLAN_CACHE_CAPACITY * 2;
        for n in 1..=flood {
            let cold = [n];
            let cold_meta = [meta(DataType::Float32, &cold, true)];
            cache
                .get_or_plan(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &cold_meta,
                    &[],
                    || planner.plan(&cold_meta),
                )
                .expect("plan");
            // Touch the hot signature between cold ones, as decode does.
            cache
                .get_or_plan(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &hot_meta,
                    &[],
                    || planner.plan(&hot_meta),
                )
                .expect("plan");
        }
        assert_eq!(
            planner.calls(),
            after_hot + flood,
            "only the cold signatures may have been planned; the hot one must have stayed cached"
        );
    }

    /// A planning error must reach the caller and must not be remembered: the
    /// next dispatch has to ask again, exactly as it did before the cache
    /// existed. Falsifier — cache the error and the second call count stays 1.
    #[test]
    fn a_planning_error_is_propagated_and_never_cached() {
        let cache = WorkspacePlanCache::new();
        let calls = AtomicUsize::new(0);
        let shape = [2usize];
        let metadata = [meta(DataType::Float32, &shape, true)];

        for expected in 1..=3 {
            let err = cache
                .get_or_plan(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &metadata,
                    &[],
                    || {
                        calls.fetch_add(1, Ordering::SeqCst);
                        Err("cuBLASLt heuristic found no algorithm".to_string())
                    },
                )
                .expect_err("the planner failed, so the dispatch must fail");
            assert!(err.contains("no algorithm"), "got: {err}");
            assert_eq!(
                calls.load(Ordering::SeqCst),
                expected,
                "a failed plan must not be remembered as an answer"
            );
        }
    }

    /// Concurrent `Run`s share one `ExportedComputeInfo`, so they share this
    /// cache. Every thread must get the plan for *its own* signature.
    ///
    /// Falsifier — replace the keyed store with a single last-plan slot and
    /// threads start reading each other's requirements; this asserts on the
    /// value, so that shows up as a wrong byte count rather than as a hit-rate
    /// change nobody notices.
    #[test]
    fn concurrent_dispatches_never_read_each_others_plans() {
        let cache = Arc::new(WorkspacePlanCache::new());
        let planner = Arc::new(CountingPlanner::new());
        let threads: Vec<_> = (1usize..=8)
            .map(|id| {
                let cache = Arc::clone(&cache);
                let planner = Arc::clone(&planner);
                std::thread::spawn(move || {
                    for _ in 0..200 {
                        let shape = [id * 32];
                        let metadata = [meta(DataType::Float32, shape.as_slice(), true)];
                        let got = cache
                            .get_or_plan(
                                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                                &metadata,
                                &[],
                                || planner.plan(&metadata),
                            )
                            .expect("plan");
                        assert_eq!(
                            got.require_ready().unwrap().capacity.minimum(),
                            (id * 32 * 4) as u64,
                            "thread {id} was served another thread's plan"
                        );
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().expect("no thread may panic");
        }
        assert!(
            cache.len() <= WORKSPACE_PLAN_CACHE_CAPACITY,
            "the cache must stay bounded under concurrency, found {} entries",
            cache.len()
        );
        assert!(
            planner.calls() < 8 * 200,
            "the cache must still be doing work under concurrency, saw {} plans for 1600 \
             dispatches",
            planner.calls()
        );
    }

    /// A poisoned lock must not turn every later dispatch into a hard error —
    /// the same `PoisonError::into_inner` policy the EP handle and the factory
    /// teardown use. Falsifier — swap to `.lock().unwrap()` and this panics.
    #[test]
    fn a_poisoned_cache_lock_is_recovered_not_propagated() {
        let cache = Arc::new(WorkspacePlanCache::new());
        let planner = CountingPlanner::new();
        let shape = [12usize];
        let metadata = [meta(DataType::Float32, &shape, true)];
        cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &metadata,
                &[],
                || planner.plan(&metadata),
            )
            .expect("plan");

        let poisoner = {
            let cache = Arc::clone(&cache);
            std::thread::spawn(move || {
                let _guard = cache.plans.lock().expect("not yet poisoned");
                panic!("poison the cache lock");
            })
        };
        assert!(poisoner.join().is_err(), "the poisoning thread must panic");

        let got = cache
            .get_or_plan(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &metadata,
                &[],
                || planner.plan(&metadata),
            )
            .expect("a poisoned lock must not fail the dispatch");
        assert_eq!(got.require_ready().unwrap().capacity.minimum(), 12 * 4);
        assert_eq!(
            planner.calls(),
            1,
            "the cached plan must survive the poisoning"
        );
    }

    // ──────────────────────────────────────────────────────────────────────
    // Lock-free fast path (#1077 lever 3)
    // ──────────────────────────────────────────────────────────────────────

    fn view<'a>(
        data: &'a [u8],
        dtype: DataType,
        shape: &'a [usize],
        strides: &'a [i64],
    ) -> TensorView<'a> {
        TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            dtype,
            shape,
            strides,
            onnx_runtime_ir::DeviceId::cpu(),
        )
    }

    /// The fast path compares against `TensorView`s to avoid building the
    /// metadata `Vec`, so its comparison must be indistinguishable from the
    /// metadata one. Falsifier: drop any field from `matches_view` and a
    /// disagreement appears here.
    #[test]
    fn the_view_and_metadata_comparisons_agree() {
        let data = [0u8; 64];
        let strides = [1i64; 3];
        let shapes: [&[usize]; 3] = [&[8], &[2, 3], &[]];
        for dtype in [DataType::Float32, DataType::Float16] {
            for shape in shapes {
                for absent in [false, true] {
                    let v = if absent {
                        TensorView::absent(dtype)
                    } else {
                        view(&data, dtype, shape, &strides[..shape.len()])
                    };
                    let m = TensorMetadata::new(v.dtype, v.shape, !v.is_absent());
                    let exact = OperandKey {
                        dtype: m.dtype,
                        present: m.present,
                        shape: m.shape.to_vec(),
                    };
                    assert_eq!(
                        exact.matches(&m),
                        exact.matches_view(&v),
                        "view and metadata comparison disagree on a matching key"
                    );
                    for wrong in [
                        OperandKey {
                            dtype: m.dtype,
                            present: !m.present,
                            shape: m.shape.to_vec(),
                        },
                        OperandKey {
                            dtype: m.dtype,
                            present: m.present,
                            shape: vec![99],
                        },
                    ] {
                        assert_eq!(
                            wrong.matches(&m),
                            wrong.matches_view(&v),
                            "view and metadata comparison disagree on a mismatching key"
                        );
                    }
                }
            }
        }
    }

    /// A signature is published only once it recurs, and the published plan is
    /// then served without re-planning.
    #[test]
    fn a_recurring_signature_is_published_to_the_lock_free_slot() {
        let cache = WorkspacePlanCache::new();
        let planner = CountingPlanner::new();
        let data = [0u8; 64];
        let shape = [8usize];
        let strides = [1i64];
        let inputs = [view(&data, DataType::Float32, &shape, &strides)];

        cache
            .get_or_plan_views(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &inputs,
                &[],
                |m| planner.plan(m),
            )
            .expect("plan");
        assert!(
            cache.hot.get().is_none(),
            "a signature seen once must not be published: a prefill shape may never recur"
        );

        cache
            .get_or_plan_views(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &inputs,
                &[],
                |m| planner.plan(m),
            )
            .expect("plan");
        assert!(
            cache.hot.get().is_some(),
            "a signature seen twice must be published"
        );

        let before = planner.calls();
        let got = cache
            .get_or_plan_views(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &inputs,
                &[],
                |_| panic!("the published plan must not be re-planned"),
            )
            .expect("served from the lock-free slot");
        assert_eq!(got.require_ready().unwrap().capacity.minimum(), 8 * 4);
        assert_eq!(planner.calls(), before);
    }

    /// The published plan must be readable while the cache lock is held by
    /// someone else — that is what "lock-free" means here. Falsifier: make the
    /// fast path take `plans.lock()` and this times out.
    #[test]
    fn a_published_plan_is_served_while_the_lock_is_held() {
        let cache = Arc::new(WorkspacePlanCache::new());
        let planner = CountingPlanner::new();
        let data = [0u8; 64];
        let shape = [8usize];
        let strides = [1i64];
        let inputs = [view(&data, DataType::Float32, &shape, &strides)];
        for _ in 0..2 {
            cache
                .get_or_plan_views(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &inputs,
                    &[],
                    |m| planner.plan(m),
                )
                .expect("plan");
        }
        assert!(cache.hot.get().is_some(), "signature must be published");

        let held = cache.plans.lock().expect("lock");
        let (tx, rx) = std::sync::mpsc::channel();
        let reader = {
            let cache = Arc::clone(&cache);
            std::thread::spawn(move || {
                let data = [0u8; 64];
                let shape = [8usize];
                let strides = [1i64];
                let inputs = [view(&data, DataType::Float32, &shape, &strides)];
                let got = cache
                    .get_or_plan_views(
                        onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                        &inputs,
                        &[],
                        |_| panic!("must not re-plan"),
                    )
                    .expect("served");
                let _ = tx.send(got.require_ready().unwrap().capacity.minimum());
            })
        };
        let bytes = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the fast path blocked on the cache lock");
        assert_eq!(bytes, 8 * 4);
        drop(held);
        reader.join().expect("reader thread");
    }

    /// Publication must pick the *recurring* signature, not merely the first
    /// one: a decoder's first `Run` is a prefill whose shape may never return.
    #[test]
    fn the_published_plan_is_the_recurring_shape_not_the_first_one() {
        let cache = WorkspacePlanCache::new();
        let planner = CountingPlanner::new();
        let data = [0u8; 512];
        let strides = [1i64];
        let prefill = [32usize];
        let decode = [1usize];

        let p = [view(&data, DataType::Float32, &prefill, &strides)];
        cache
            .get_or_plan_views(
                onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                &p,
                &[],
                |m| planner.plan(m),
            )
            .expect("plan");
        let d = [view(&data, DataType::Float32, &decode, &strides)];
        for _ in 0..2 {
            cache
                .get_or_plan_views(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &d,
                    &[],
                    |m| planner.plan(m),
                )
                .expect("plan");
        }

        let published = cache.hot.get().expect("a recurring signature must publish");
        assert_eq!(
            published.operands[0].shape.as_slice(),
            &decode[..],
            "the one-off prefill shape was pinned instead of the recurring decode shape"
        );
        assert_eq!(
            published
                .requirement
                .require_ready()
                .unwrap()
                .capacity
                .minimum(),
            4
        );
    }

    /// Falsification of fast-path bypass: once a signature is published, every
    /// *other* signature must still be planned on its own terms. Deleting any
    /// field from the fast-path comparison makes one of these serve a stale
    /// plan.
    #[test]
    fn the_lock_free_slot_is_never_served_for_a_different_signature() {
        let data = [0u8; 512];
        let strides = [1i64; 2];
        let hot_shape = [8usize];

        // Each case: (label, the differing operand list, the bytes its own
        // plan must produce).
        let publish = |cache: &WorkspacePlanCache, planner: &CountingPlanner| {
            let inputs = [view(&data, DataType::Float32, &hot_shape, &strides[..1])];
            for _ in 0..2 {
                cache
                    .get_or_plan_views(
                        onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                        &inputs,
                        &[],
                        |m| planner.plan(m),
                    )
                    .expect("plan");
            }
            assert!(cache.hot.get().is_some(), "publication precondition failed");
        };

        // Changed shape.
        {
            let cache = WorkspacePlanCache::new();
            let planner = CountingPlanner::new();
            publish(&cache, &planner);
            let other_shape = [4usize];
            let other = [view(&data, DataType::Float32, &other_shape, &strides[..1])];
            let got = cache
                .get_or_plan_views(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &other,
                    &[],
                    |m| planner.plan(m),
                )
                .expect("plan");
            assert_eq!(
                got.require_ready().unwrap().capacity.minimum(),
                4 * 4,
                "a changed shape was served the published plan"
            );
        }
        // Changed dtype.
        {
            let cache = WorkspacePlanCache::new();
            let planner = CountingPlanner::new();
            publish(&cache, &planner);
            let other = [view(&data, DataType::Float16, &hot_shape, &strides[..1])];
            let got = cache
                .get_or_plan_views(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &other,
                    &[],
                    |m| planner.plan(m),
                )
                .expect("plan");
            assert_eq!(
                got.require_ready().unwrap().capacity.minimum(),
                8 * 2,
                "a changed dtype was served the published plan"
            );
        }
        // Changed presence: an omitted optional slot.
        {
            let cache = WorkspacePlanCache::new();
            let planner = CountingPlanner::new();
            publish(&cache, &planner);
            let other = [TensorView::absent(DataType::Float32)];
            let got = cache
                .get_or_plan_views(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &other,
                    &[],
                    |m| planner.plan(m),
                )
                .expect("plan");
            assert_eq!(
                got.require_ready().unwrap().capacity.minimum(),
                1,
                "an absent optional slot was served the present operand's plan"
            );
        }
        // Changed arity.
        {
            let cache = WorkspacePlanCache::new();
            let planner = CountingPlanner::new();
            publish(&cache, &planner);
            let other = [
                view(&data, DataType::Float32, &hot_shape, &strides[..1]),
                view(&data, DataType::Float32, &hot_shape, &strides[..1]),
            ];
            let got = cache
                .get_or_plan_views(
                    onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                    &other,
                    &[],
                    |m| planner.plan(m),
                )
                .expect("plan");
            assert_eq!(
                got.require_ready().unwrap().capacity.minimum(),
                8 * 4 * 2,
                "a longer operand list was served the shorter signature's plan"
            );
        }
    }

    /// Concurrent dispatches of interleaved signatures must each receive their
    /// own plan, whichever one wins publication.
    #[test]
    fn concurrent_dispatches_never_receive_another_signatures_plan() {
        let cache = Arc::new(WorkspacePlanCache::new());
        let planner = Arc::new(CountingPlanner::new());
        let mut handles = Vec::new();
        for t in 0..8usize {
            let cache = Arc::clone(&cache);
            let planner = Arc::clone(&planner);
            handles.push(std::thread::spawn(move || {
                let data = [0u8; 512];
                let strides = [1i64];
                for i in 0..250usize {
                    let n = 1 + ((t + i) % 5);
                    let shape = [n * 2];
                    let inputs = [view(&data, DataType::Float32, &shape, &strides)];
                    let got = cache
                        .get_or_plan_views(
                            onnx_runtime_ep_api::WorkspaceContextKey::STABLE,
                            &inputs,
                            &[],
                            |m| planner.plan(m),
                        )
                        .expect("plan");
                    assert_eq!(
                        got.require_ready().unwrap().capacity.minimum() as usize,
                        n * 2 * 4,
                        "a concurrent dispatch received another signature's plan"
                    );
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread");
        }
    }
}

/// Pins the FFI cost of resolving where a routed subgraph's intermediates
/// should live — a question every `Compute` call asks, before any kernel runs.
///
/// A host EP takes the longest path through `device_mem_info`: the scan finds
/// nothing device-resident, so it runs to completion and then falls back. The
/// count below is what that costs, and it is the per-`Run` fixed overhead
/// #1077 measures as ~0.9 us worse than ORT's.
#[cfg(all(test, feature = "dispatch_probe"))]
mod mem_info_cost {
    use super::*;
    use crate::dispatch_probe::{self, Event};

    const MI: *const ort::OrtMemoryInfo = std::ptr::without_provenance(3);
    const VALUE: *const ort::OrtValue = std::ptr::without_provenance(4);
    const RECON: *const ort::OrtMemoryInfo = std::ptr::without_provenance(5);

    /// A device EP's staging context with a reconstructed memory info of the
    /// given device-ness.
    ///
    /// Built directly rather than through `set_device_staging`, which would
    /// need a live ORT to call `CreateMemoryInfo_V2`. Dropping the result is
    /// safe with no host API installed: `ReconstructedMemInfo::drop` returns
    /// early when `host_api()` is null, so the sentinel pointer is never
    /// passed to `ReleaseMemoryInfo`.
    fn staging_with_recon(ptr: *const ort::OrtMemoryInfo, is_device: bool) -> DeviceStaging {
        struct NoCopier;
        impl HostToDeviceCopier for NoCopier {
            unsafe fn copy_host_to_device(
                &self,
                _src: &[u8],
                _dst: *mut std::ffi::c_void,
            ) -> onnx_runtime_ep_api::Result<()> {
                unreachable!("scratch placement must not copy")
            }
        }
        assert!(
            crate::status::host_api().is_null(),
            "test builds a ReconstructedMemInfo over a sentinel pointer; a live \
             host API would hand it to ReleaseMemoryInfo on drop"
        );
        DeviceStaging {
            copier: Arc::new(NoCopier),
            recon_mem_info: Some(ReconstructedMemInfo { ptr, is_device }),
        }
    }

    unsafe extern "C" fn count_1(
        _c: *const ort::OrtKernelContext,
        out: *mut usize,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = 1 };
        std::ptr::null_mut()
    }
    unsafe extern "C" fn get_input(
        _c: *const ort::OrtKernelContext,
        _i: usize,
        out: *mut *const ort::OrtValue,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = VALUE };
        std::ptr::null_mut()
    }
    unsafe extern "C" fn tensor_mem_info(
        _v: *const ort::OrtValue,
        out: *mut *const ort::OrtMemoryInfo,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = MI };
        std::ptr::null_mut()
    }
    /// Always reports host memory — the answer a CPU EP always gets, and the
    /// branch that makes the scan run to completion.
    unsafe extern "C" fn device_type_cpu(
        _m: *const ort::OrtMemoryInfo,
        out: *mut ort::OrtMemoryInfoDeviceType,
    ) {
        unsafe { *out = ort::OrtMemoryInfoDeviceType_CPU };
    }
    unsafe extern "C" fn device_type_gpu(
        _m: *const ort::OrtMemoryInfo,
        out: *mut ort::OrtMemoryInfoDeviceType,
    ) {
        unsafe { *out = ort::OrtMemoryInfoDeviceType_GPU };
    }

    fn api(host: bool) -> ort::OrtApi {
        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.KernelContext_GetInputCount = Some(count_1);
        api.KernelContext_GetInput = Some(get_input);
        api.GetTensorMemoryInfo = Some(tensor_mem_info);
        api.MemoryInfoGetDeviceType = Some(if host {
            device_type_cpu
        } else {
            device_type_gpu
        });
        api
    }

    /// Four calls for a one-input host node: the input count, then `GetInput`,
    /// `GetTensorMemoryInfo` and `MemoryInfoGetDeviceType` for that input.
    ///
    /// It was seven. The scan used to discard input 0's memory info and ask ORT
    /// for it again at the fallback (two calls for a value it had already
    /// seen), and the caller then asked a third time whether the result was a
    /// device — a fact this function had just established and thrown away.
    #[test]
    fn resolving_host_scratch_costs_four_ort_calls() {
        let api = api(true);
        let before = dispatch_probe::snapshot();
        let got = unsafe { device_mem_info(&api, std::ptr::null_mut(), None) };
        let d = dispatch_probe::snapshot().since(&before);

        assert_eq!(
            got,
            Some((MI, false)),
            "host memory, reported as not device"
        );
        assert_eq!(
            d.event(Event::OrtFfiCall),
            4,
            "FFI cost of resolving scratch placement changed"
        );
    }

    /// A device-resident input short-circuits the scan, and the device-ness
    /// comes back with it rather than costing another query.
    #[test]
    fn a_device_input_short_circuits_and_reports_itself() {
        let api = api(false);
        let before = dispatch_probe::snapshot();
        let got = unsafe { device_mem_info(&api, std::ptr::null_mut(), None) };
        let d = dispatch_probe::snapshot().since(&before);

        assert_eq!(got, Some((MI, true)));
        assert_eq!(d.event(Event::OrtFfiCall), 4);
    }

    /// A routed `Run` must resolve subgraph placement **at most once**, no
    /// matter how many of its nodes reach the fallback.
    ///
    /// Deferring the resolution out of the per-`Run` prologue traded an
    /// unconditional cost for a lazy one; without the memo it would also have
    /// traded "once per `Run`" for "once per node", which for a fused subgraph
    /// whose nodes each request a step-scoped workspace is strictly worse than
    /// what it replaced.
    #[test]
    fn the_subgraph_fallback_resolves_once_per_run_however_many_nodes_ask() {
        let api = api(true);
        let memo = std::cell::Cell::new(None);
        let fallback = SubgraphFallback {
            staging: None,
            memo: &memo,
        };

        let before = dispatch_probe::snapshot();
        let first = unsafe { fallback.resolve(&api, std::ptr::null_mut()) };
        let after_first = dispatch_probe::snapshot();
        for _ in 0..8 {
            assert_eq!(
                unsafe { fallback.resolve(&api, std::ptr::null_mut()) },
                first,
                "memoised resolution changed its answer"
            );
        }
        let after_rest = dispatch_probe::snapshot();

        assert_eq!(first, Some(MI));
        assert!(
            after_first.since(&before).event(Event::OrtFfiCall) > 0,
            "first resolution should actually query ORT"
        );
        assert_eq!(
            after_rest.since(&after_first).event(Event::OrtFfiCall),
            0,
            "nodes after the first must not re-query placement"
        );
    }

    /// A node that *does* bind ORT inputs never reaches the fallback, so the
    /// memo must stay unresolved -- the lazy path has to be lazy, not merely
    /// cached. This is the case every elementwise dispatch takes.
    #[test]
    fn a_node_with_ort_inputs_never_resolves_the_subgraph_fallback() {
        let api = api(true);
        let memo = std::cell::Cell::new(None);

        let got = unsafe {
            operand_mem_info(
                &api,
                std::ptr::null_mut(),
                PlacementSources {
                    ort_inputs: OrtOperands::Resolved(&[0]),
                    subgraph_fallback: SubgraphFallback {
                        staging: None,
                        memo: &memo,
                    },
                },
            )
        };

        assert!(
            !matches!(got, OperandMemInfo::Unavailable),
            "an operand-backed node should resolve from its own operands"
        );
        assert_eq!(
            memo.get(),
            None,
            "the subgraph fallback must not be resolved for a node that binds \
             ORT inputs"
        );
    }

    /// The placement shortcut keys on `host_accessible`, and that flag must
    /// default to the *conservative* answer.
    ///
    /// `host_accessible` is what the factory registers the allocator on, so it
    /// is the only honest statement about where ORT puts this EP's tensors. It
    /// must not be inferred from `device_staging`: that tracks
    /// `host_to_device_copier()`, which defaults to `None` and which a device
    /// EP may legitimately decline, so a device EP can have no staging *and*
    /// device-resident inputs -- exactly what
    /// `a_device_input_short_circuits_and_reports_itself` above demonstrates.
    /// Defaulting to `false` means a forgotten setter costs FFI calls, not
    /// correctness.
    #[test]
    fn compute_info_assumes_device_placement_until_told_otherwise() {
        let mut info = ExportedComputeInfo::new(Vec::new(), None);
        assert!(
            !info.host_accessible,
            "default must be the conservative 'assume device', so an unset \
             flag keeps the full memory-info scan"
        );
        assert!(
            info.device_staging.is_none(),
            "and staging must stay independent of it"
        );

        info.set_host_accessible(true);
        assert!(info.host_accessible);
    }

    /// The regression test for the defect review caught: a **device** EP that
    /// declined `host_to_device_copier()` has no staging context, and must
    /// still scan for device placement.
    ///
    /// Keying the shortcut on staging presence -- as the first cut of this
    /// change did -- classifies exactly this EP as host, so its routed
    /// subgraph's intermediates get host buffers and its next device kernel
    /// dereferences a host pointer as device memory.
    /// `a_device_input_short_circuits_and_reports_itself` shows the scan such
    /// an EP performs really does report a device input.
    #[test]
    fn a_device_ep_that_declined_staging_still_scans_for_placement() {
        assert!(
            must_scan_for_device_placement(false, None),
            "a device EP without a copier must not be mistaken for a host EP"
        );
        // ...and staging presence must not sway the decision either way.
        let staging = staging_with_recon(RECON, true);
        assert!(must_scan_for_device_placement(false, Some(&staging)));
        assert!(!must_scan_for_device_placement(true, Some(&staging)));
        assert!(!must_scan_for_device_placement(true, None));
    }

    /// The two stock `DeviceSupport` recipes must keep disagreeing about
    /// placement, since the shortcut above is only sound while they do.
    #[test]
    fn stock_device_support_recipes_declare_opposite_placement() {
        use crate::device::DeviceSupport;
        assert!(DeviceSupport::cpu_only().host_accessible);
        assert!(!DeviceSupport::gpu("Gpu", 0).host_accessible);
    }

    /// The fallback still works when the scan cannot run at all, which is the
    /// one case that legitimately needs the extra fetch. Behaviour here is what
    /// it always was; only the cheap path got cheaper.
    #[test]
    fn a_missing_input_count_still_falls_back_to_input_zero() {
        let mut api = api(true);
        api.KernelContext_GetInputCount = None;
        let got = unsafe { device_mem_info(&api, std::ptr::null_mut(), None) };
        assert_eq!(got, Some((MI, false)));
    }

    /// A node with no inputs has nothing to scan and nothing to fall back on
    /// beyond input 0, which does not exist either. It must not invent one.
    #[test]
    fn a_node_with_no_inputs_reports_no_memory_info() {
        unsafe extern "C" fn none(
            _c: *const ort::OrtKernelContext,
            out: *mut usize,
        ) -> ort::OrtStatusPtr {
            unsafe { *out = 0 };
            std::ptr::null_mut()
        }
        unsafe extern "C" fn no_value(
            _c: *const ort::OrtKernelContext,
            _i: usize,
            out: *mut *const ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe { *out = std::ptr::null() };
            std::ptr::null_mut()
        }
        let mut api = api(true);
        api.KernelContext_GetInputCount = Some(none);
        api.KernelContext_GetInput = Some(no_value);
        assert_eq!(
            unsafe { device_mem_info(&api, std::ptr::null_mut(), None) },
            None
        );
    }

    /// A device EP whose node has only host-resident inputs falls back to the
    /// memory info reconstructed from its own device recipe, so intermediates
    /// still land on the device.
    ///
    /// The old code returned that pointer and left the caller to ask ORT
    /// whether it was a device; the device-ness is now carried alongside it.
    /// This is the one branch whose reporting changed, so it is pinned
    /// explicitly rather than left to the host-EP tests.
    #[test]
    fn all_host_inputs_on_a_device_ep_fall_back_to_the_reconstructed_device_info() {
        let staging = staging_with_recon(RECON, true);
        let api = api(true);
        let before = dispatch_probe::snapshot();
        let got = unsafe { device_mem_info(&api, std::ptr::null_mut(), Some(&staging)) };
        let d = dispatch_probe::snapshot().since(&before);

        assert_eq!(
            got,
            Some((RECON, true)),
            "device scratch target, reported as a device"
        );
        assert_eq!(
            d.event(Event::OrtFfiCall),
            4,
            "the fallback must not re-ask ORT about the info it just built"
        );
    }

    /// The device-ness of the reconstructed info is recorded from the
    /// `device_type` it was built with, not hardcoded.
    ///
    /// Nothing in `HostToDeviceCopier` obliges an EP that provides a copier to
    /// be non-CPU. Every one that exists today is, which is what makes a
    /// hardcoded `true` look safe -- but a CPU-typed EP that grew a copier
    /// would be handed host memory as a device scratch target, and the staging
    /// path would treat host pointers as device pointers. `mem_info_is_device`
    /// is exactly `device_type != CPU`, so recording it at construction
    /// reproduces the old query in this case too.
    #[test]
    fn a_cpu_typed_reconstruction_is_not_reported_as_a_device() {
        let staging = staging_with_recon(RECON, false);
        let api = api(true);
        assert_eq!(
            unsafe { device_mem_info(&api, std::ptr::null_mut(), Some(&staging)) },
            Some((RECON, false)),
            "host-typed reconstruction must not be reported as device memory"
        );
    }

    /// A device-resident input still wins over the reconstruction: the scan
    /// short-circuits before the fallback is consulted.
    #[test]
    fn a_device_input_wins_over_the_reconstruction() {
        let staging = staging_with_recon(RECON, true);
        let api = api(false);
        assert_eq!(
            unsafe { device_mem_info(&api, std::ptr::null_mut(), Some(&staging)) },
            Some((MI, true)),
            "the actual device input, not the fallback recipe"
        );
    }
}

#[cfg(test)]
mod optional_workspace_tests {
    use super::*;
    #[test]
    fn unowned_ort_scratch_declines_optional_only_without_placement_or_allocation() {
        // A zeroed ORT table has no callable FFI entries. The minimum-only
        // policy must return without inspecting operands or requesting scratch.
        let api: ort::OrtApi = unsafe { std::mem::zeroed() };
        let memo = std::cell::Cell::new(None);
        let placement = PlacementSources {
            ort_inputs: OrtOperands::Resolved(&[0]),
            subgraph_fallback: SubgraphFallback {
                staging: None,
                memo: &memo,
            },
        };
        let mut lane = crate::workspace::WorkspaceLane::new(None, None);
        let requirement = onnx_runtime_ep_api::WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::new(0, 80).unwrap(),
            alignment: 16,
            ..onnx_runtime_ep_api::WorkspaceRequirement::NONE
        };
        assert!(
            prepare_workspace_requirement(
                &api,
                std::ptr::null_mut(),
                placement,
                &mut lane,
                requirement,
                "optional"
            )
            .unwrap()
            .is_none()
        );
        assert!(memo.get().is_none());
        let bad = onnx_runtime_ep_api::WorkspaceRequirement {
            alignment: 3,
            ..requirement
        };
        assert!(
            prepare_workspace_requirement(
                &api,
                std::ptr::null_mut(),
                placement,
                &mut lane,
                bad,
                "optional"
            )
            .unwrap_err()
            .contains("alignment")
        );
    }

    #[test]
    fn shape_inference_does_not_hardcode_drift_private_sigmoid_mul() {
        let mut node = Node::new(
            onnx_runtime_ir::NodeId(0),
            "SigmoidMul",
            vec![
                Some(onnx_runtime_ir::ValueId(0)),
                Some(onnx_runtime_ir::ValueId(1)),
            ],
            vec![onnx_runtime_ir::ValueId(2)],
        );
        node.domain = "nxrt.ml_drift".into();
        node.version = Some(1);
        let strategy =
            ShapeInference::for_node(&node, &[vec![Some(2), Some(3)], vec![Some(2), Some(3)]], 1);
        assert!(
            matches!(strategy, ShapeInference::Declined { .. }),
            "shared ep-plugin shape table must not hardcode EP-private custom ops; got {strategy:?}"
        );
    }

    #[test]
    fn graph_metadata_shape_validation_enforces_rank_static_and_symbol_constraints() {
        use onnx_runtime_ir::{Dim, SymbolId};
        let n = SymbolId(1);
        let declared = vec![
            Some(vec![Dim::Symbolic(n), Dim::Static(64)]),
            Some(vec![Dim::Symbolic(n), Dim::Static(16)]),
        ];
        validate_graph_metadata_shapes(&[vec![4, 64], vec![4, 16]], &declared).unwrap();
        assert!(
            validate_graph_metadata_shapes(&[vec![4, 32], vec![4, 16]], &declared)
                .unwrap_err()
                .contains("declared static extent 64")
        );
        assert!(
            validate_graph_metadata_shapes(&[vec![4, 64, 1], vec![4, 16]], &declared)
                .unwrap_err()
                .contains("expected rank 2")
        );
        assert!(
            validate_graph_metadata_shapes(&[vec![4, 64], vec![8, 16]], &declared)
                .unwrap_err()
                .contains("conflicting with prior extent 4")
        );
    }
}

#[cfg(test)]
mod mapped_source_cache_tests {
    use super::*;
    use onnx_runtime_ep_api::abi::resources::{
        ComputeInputSources, NxrtResourceApi, NxrtSourceInfo, RESOURCE_API_VERSION,
    };
    use std::sync::atomic::AtomicUsize;

    struct FakeResourceCtx {
        has_resources: bool,
        shard0_present: bool,
        slot1_present: bool,
        shard0_backing: [u8; 16],
        shard1_backing: [u8; 16],
        source_info_calls: AtomicUsize,
    }

    static FAKE_TABLE: NxrtResourceApi = NxrtResourceApi {
        struct_size: std::mem::size_of::<NxrtResourceApi>() as u32,
        version: RESOURCE_API_VERSION,
        graph_domain: stub_graph_domain,
        retain_domain: stub_retain_domain,
        owned_domain_view: stub_owned_domain_view,
        same_domain: stub_same_domain,
        release_domain: stub_release_domain,
        context_scope: stub_context_scope,
        retain_scope: stub_retain_scope,
        owned_scope_view: stub_owned_scope_view,
        scope_info: stub_scope_info,
        release_scope: stub_release_scope,
        context_has_resources: fake_has_resources,
        context_input_source_info: fake_source_info,
        retain_context_input_source: stub_retain_source,
        owned_source_info: stub_owned_source_info,
        release_source: stub_release_source,
        context_input_is_fixed: stub_is_fixed,
    };

    unsafe extern "C" fn stub_is_fixed(
        _: *const ort::OrtKernelContext,
        _: usize,
        out: *mut u32,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = 1 };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn stub_graph_domain(
        _: *const ort::OrtGraph,
        _: *mut *const onnx_runtime_ep_api::abi::resources::NxrtDomain,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_retain_domain(
        _: *const onnx_runtime_ep_api::abi::resources::NxrtDomain,
        _: *mut *mut onnx_runtime_ep_api::abi::resources::NxrtOwnedDomain,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_owned_domain_view(
        _: *const onnx_runtime_ep_api::abi::resources::NxrtOwnedDomain,
        _: *mut *const onnx_runtime_ep_api::abi::resources::NxrtDomain,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_same_domain(
        _: *const onnx_runtime_ep_api::abi::resources::NxrtDomain,
        _: *const onnx_runtime_ep_api::abi::resources::NxrtDomain,
        _: *mut u32,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_release_domain(
        _: *mut onnx_runtime_ep_api::abi::resources::NxrtOwnedDomain,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_context_scope(
        _: *const ort::OrtKernelContext,
        _: *const onnx_runtime_ep_api::abi::resources::NxrtResourceSlot,
        _: *mut *const onnx_runtime_ep_api::abi::resources::NxrtScope,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_retain_scope(
        _: *const ort::OrtKernelContext,
        _: *const onnx_runtime_ep_api::abi::resources::NxrtScope,
        _: *mut *mut onnx_runtime_ep_api::abi::resources::NxrtOwnedScope,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_owned_scope_view(
        _: *const onnx_runtime_ep_api::abi::resources::NxrtOwnedScope,
        _: *mut *const onnx_runtime_ep_api::abi::resources::NxrtScope,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_scope_info(
        _: *const onnx_runtime_ep_api::abi::resources::NxrtScope,
        _: *mut onnx_runtime_ep_api::abi::resources::NxrtScopeInfo,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_release_scope(
        _: *mut onnx_runtime_ep_api::abi::resources::NxrtOwnedScope,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_retain_source(
        _: *const ort::OrtKernelContext,
        _: usize,
        _: *mut *mut onnx_runtime_ep_api::abi::resources::NxrtOwnedSource,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_owned_source_info(
        _: *const onnx_runtime_ep_api::abi::resources::NxrtOwnedSource,
        _: *mut NxrtSourceInfo,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_release_source(
        _: *mut onnx_runtime_ep_api::abi::resources::NxrtOwnedSource,
    ) -> ort::OrtStatusPtr {
        std::ptr::null_mut()
    }

    unsafe extern "C" fn fake_get_ep_api(
        _name: *const std::ffi::c_char,
        _version: u32,
        out: *mut *const c_void,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = (&FAKE_TABLE as *const NxrtResourceApi).cast() };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn fake_release_status(_: ort::OrtStatusPtr) {}

    unsafe extern "C" fn fake_has_resources(
        ctx: *const ort::OrtKernelContext,
        out: *mut u32,
    ) -> ort::OrtStatusPtr {
        let ctx = unsafe { &*ctx.cast::<FakeResourceCtx>() };
        unsafe { *out = u32::from(ctx.has_resources) };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn fake_source_info(
        ctx: *const ort::OrtKernelContext,
        slot: usize,
        out: *mut NxrtSourceInfo,
    ) -> ort::OrtStatusPtr {
        let ctx = unsafe { &*ctx.cast::<FakeResourceCtx>() };
        ctx.source_info_calls.fetch_add(1, Ordering::Relaxed);
        let info = unsafe { &mut *out };
        if !ctx.has_resources {
            info.present = 0;
            return std::ptr::null_mut();
        }
        match slot {
            0 if ctx.shard0_present => {
                info.present = 1;
                info.identity = 100;
                info.base = ctx.shard0_backing.as_ptr().cast();
                info.backing_bytes = ctx.shard0_backing.len() as u64;
                info.view_offset = 0;
                info.view_bytes = 4;
            }
            1 if ctx.shard0_present && ctx.slot1_present => {
                info.present = 1;
                info.identity = 100;
                info.base = ctx.shard0_backing.as_ptr().cast();
                info.backing_bytes = ctx.shard0_backing.len() as u64;
                info.view_offset = 4;
                info.view_bytes = 4;
            }
            2 | 3 => {
                info.present = 1;
                info.identity = 200;
                info.base = ctx.shard1_backing.as_ptr().cast();
                info.backing_bytes = ctx.shard1_backing.len() as u64;
                info.view_offset = ((slot - 2) * 4) as u64;
                info.view_bytes = 4;
            }
            _ => {
                info.present = 0;
            }
        }
        std::ptr::null_mut()
    }

    #[test]
    fn attach_mapped_inputs_verifies_per_shard_and_invalidates_on_change() {
        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.GetExecutionProviderApi = Some(fake_get_ep_api);
        api.ReleaseStatus = Some(fake_release_status);

        let mut ctx = FakeResourceCtx {
            has_resources: true,
            shard0_present: true,
            slot1_present: true,
            shard0_backing: [1u8; 16],
            shard1_backing: [2u8; 16],
            source_info_calls: AtomicUsize::new(0),
        };
        let shape = [4usize];
        let strides = [1i64];
        let make_inputs = |c: &FakeResourceCtx| -> [TensorView<'_>; 4] {
            [
                TensorView::new(
                    DevicePtr(c.shard0_backing.as_ptr().cast()),
                    DataType::Uint8,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(unsafe { c.shard0_backing.as_ptr().add(4) }.cast()),
                    DataType::Uint8,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(c.shard1_backing.as_ptr().cast()),
                    DataType::Uint8,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(unsafe { c.shard1_backing.as_ptr().add(4) }.cast()),
                    DataType::Uint8,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                ),
            ]
        };

        let const_cache: Vec<Option<CachedConstantInput>> = (0..4)
            .map(|i| {
                Some(CachedConstantInput {
                    ort_value: 0x1000 + i * 8,
                    input: crate::kernel_ctx::OwnedInput {
                        data_ptr: std::ptr::null(),
                        dtype: DataType::Uint8,
                        shape: crate::dim_vec::DimVec::new(),
                        strides: crate::dim_vec::DimVec::new(),
                        device: DeviceId::cpu(),
                    },
                })
            })
            .collect();
        let mut mapped_cache = MappedSourceCache::default();
        let mapped_slots = [0usize, 1, 2, 3];

        // Call 1 (cold): queries all 4 slots across 2 shards.
        {
            let sources = unsafe {
                ComputeInputSources::discover(&api, (&ctx as *const FakeResourceCtx).cast())
            }
            .unwrap();
            let mut inputs = make_inputs(&ctx);
            attach_mapped_inputs(
                sources,
                &mapped_slots,
                Some,
                &const_cache,
                &mut mapped_cache,
                &mut inputs,
            )
            .unwrap();
            assert_eq!(ctx.source_info_calls.load(Ordering::Relaxed), 4);
            assert_eq!(inputs[0].mapped_source_identity(), Some(100));
            assert_eq!(inputs[1].mapped_source_identity(), Some(100));
            assert_eq!(inputs[2].mapped_source_identity(), Some(200));
            assert_eq!(inputs[3].mapped_source_identity(), Some(200));
        }

        // Call 2 (warm): queries only 2 shard representatives instead of 4 slots.
        ctx.source_info_calls.store(0, Ordering::Relaxed);
        {
            let sources = unsafe {
                ComputeInputSources::discover(&api, (&ctx as *const FakeResourceCtx).cast())
            }
            .unwrap();
            let mut inputs = make_inputs(&ctx);
            attach_mapped_inputs(
                sources,
                &mapped_slots,
                Some,
                &const_cache,
                &mut mapped_cache,
                &mut inputs,
            )
            .unwrap();
            assert_eq!(
                ctx.source_info_calls.load(Ordering::Relaxed),
                2,
                "warm run should verify only 1 representative per shard"
            );
            assert_eq!(inputs[0].mapped_source_identity(), Some(100));
            assert_eq!(inputs[1].mapped_source_identity(), Some(100));
            assert_eq!(inputs[2].mapped_source_identity(), Some(200));
            assert_eq!(inputs[3].mapped_source_identity(), Some(200));
        }

        // Call 3 (shard 0 disappears): representative check invalidates cache.
        ctx.shard0_present = false;
        ctx.source_info_calls.store(0, Ordering::Relaxed);
        {
            let sources = unsafe {
                ComputeInputSources::discover(&api, (&ctx as *const FakeResourceCtx).cast())
            }
            .unwrap();
            let mut inputs = make_inputs(&ctx);
            attach_mapped_inputs(
                sources,
                &mapped_slots,
                Some,
                &const_cache,
                &mut mapped_cache,
                &mut inputs,
            )
            .unwrap();
            assert!(inputs[0].mapped_source().is_none());
            assert!(inputs[1].mapped_source().is_none());
            assert_eq!(inputs[2].mapped_source_identity(), Some(200));
            assert_eq!(inputs[3].mapped_source_identity(), Some(200));
        }

        // Call 4 (no resource envelope): 0 source_info calls, nothing attached.
        ctx.has_resources = false;
        ctx.source_info_calls.store(0, Ordering::Relaxed);
        {
            let sources = unsafe {
                ComputeInputSources::discover(&api, (&ctx as *const FakeResourceCtx).cast())
            }
            .unwrap();
            let mut inputs = make_inputs(&ctx);
            attach_mapped_inputs(
                sources,
                &mapped_slots,
                Some,
                &const_cache,
                &mut mapped_cache,
                &mut inputs,
            )
            .unwrap();
            assert_eq!(ctx.source_info_calls.load(Ordering::Relaxed), 0);
            assert!(inputs.iter().all(|v| v.mapped_source().is_none()));
        }

        // Call 5 (unfixed slot 1 drops provenance while fixed representative slot 0 stays mapped):
        // unfixed slots are never cached and must observe the host's decline.
        ctx.has_resources = true;
        ctx.shard0_present = true;
        ctx.slot1_present = true;
        let mut mixed_cache = const_cache.clone();
        mixed_cache[1] = None;
        let mut mixed_mapped_cache = MappedSourceCache::default();
        {
            let sources = unsafe {
                ComputeInputSources::discover(&api, (&ctx as *const FakeResourceCtx).cast())
            }
            .unwrap();
            let mut inputs = make_inputs(&ctx);
            attach_mapped_inputs(
                sources,
                &mapped_slots,
                Some,
                &mixed_cache,
                &mut mixed_mapped_cache,
                &mut inputs,
            )
            .unwrap();
            assert_eq!(inputs[1].mapped_source_identity(), Some(100));
        }
        ctx.slot1_present = false;
        {
            let sources = unsafe {
                ComputeInputSources::discover(&api, (&ctx as *const FakeResourceCtx).cast())
            }
            .unwrap();
            let mut inputs = make_inputs(&ctx);
            attach_mapped_inputs(
                sources,
                &mapped_slots,
                Some,
                &mixed_cache,
                &mut mixed_mapped_cache,
                &mut inputs,
            )
            .unwrap();
            assert_eq!(inputs[0].mapped_source_identity(), Some(100));
            assert!(
                inputs[1].mapped_source().is_none(),
                "unfixed slot must be re-queried and decline when its ExternalMmap tag is dropped"
            );
        }
    }
}
