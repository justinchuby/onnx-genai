//! Runtime conformance for a fixed-capacity ("static") KV cache workflow.
//!
//! The other workflow packages grow their cache: the buffer's extent along the
//! sequence axis *is* the length, so nothing has to be declared for a runtime to
//! know what is valid. A static cache separates the two. Its extent is a
//! capacity fixed when the graph was built, its valid region is a prefix named
//! by `logical_lengths`, and each step writes to a destination carried in data.
//!
//! That separation is the whole point — it is what lets rows of unequal length
//! share one rectangular buffer, lets an inactive row's slots be replaced
//! without disturbing what it still holds, and makes rewinding a cursor move
//! rather than buffer surgery. It is also what makes the buffer unsafe without a
//! declaration: an out-of-range destination is a silent out-of-bounds write, not
//! an error, on every execution provider.
//!
//! These tests pin both halves: that the declared contract executes, and that
//! the runtime rejects the writes the declaration makes illegal.

use onnx_genai_engine::{
    Engine, EngineConfig, GenerateOptions, GeneratePrompt, GenerateRequest, PipelineGenerateRequest,
};
use onnx_genai_model_io::DataType;
use onnx_genai_model_io::Value;
use std::path::PathBuf;

const CAPACITY: usize = 8;
const WIDTH: usize = 4;

fn package() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/static_cache")
}

#[cfg(feature = "native-backend")]
#[test]
fn native_indexed_scatter_expansion_preserves_committed_rows_on_later_failure() -> anyhow::Result<()>
{
    use serde_yaml::{Value as Yaml, from_str};

    let fixture = package();
    let root = tempfile::tempdir()?;
    std::fs::copy(
        fixture.join("model.onnx.textproto"),
        root.path().join("model.onnx.textproto"),
    )?;
    std::fs::create_dir(root.path().join("policies"))?;
    for policy in std::fs::read_dir(fixture.join("policies"))? {
        let policy = policy?;
        std::fs::copy(
            policy.path(),
            root.path().join("policies").join(policy.file_name()),
        )?;
    }
    let mut metadata: Yaml = from_str(&std::fs::read_to_string(
        fixture.join("inference_metadata.yaml"),
    )?)?;
    let workflow = &mut metadata["pipeline"]["workflow"];
    workflow["inputs"]["row_selection"] = from_str(
        "{contract: {dtype: int64, shape: [selected], batch_layout: {kind: shared}}, \
         role: {kind: runtime, version: '1.0', role: row_selection}, \
         source: {kind: application, name: row_selection}, required: false, present_as: has_row_selection}",
    )?;
    workflow["inputs"]["later_indices"] = workflow["inputs"]["request.write_indices"].clone();
    workflow["inputs"]["later_indices"]["source"]["name"] = Yaml::from("later_indices");
    workflow["inputs"]["expanded_mapping"] = from_str(
        "{contract: {dtype: int64, shape: [expanded], batch_layout: {kind: request_expanded, axis: 0, factor: 2}}, \
         role: {kind: opaque}, source: {kind: application, name: expanded_mapping}, required: true}",
    )?;
    workflow["outputs"]["expanded_mapping"] = from_str(
        "{contract: {dtype: int64, shape: [expanded], batch_layout: {kind: request_expanded, axis: 0, factor: 2}}, \
         role: tensor, stage: pre_adapter}",
    )?;
    for cell in ["key_cache", "value_cache"] {
        workflow["state"][cell]["scope"] = Yaml::from("session");
        workflow["state"][cell]["release_boundary"] = Yaml::from("session");
    }
    for carry in workflow["steps"][0]["carried"].as_sequence_mut().unwrap() {
        if let Some(cell @ ("key_cache" | "value_cache")) = carry["cell"].as_str() {
            carry["initial"] = Yaml::from(format!("setup.updated_{cell}"));
        }
    }
    for node in workflow["steps"][0]["steps"].as_sequence_mut().unwrap() {
        if node["component"].as_str() == Some("model") {
            node["inputs"]["write_indices"] = Yaml::from("later_indices");
        }
    }
    workflow["steps"].as_sequence_mut().unwrap().push(from_str(
        "{kind: emit, value: expanded_mapping, output: expanded_mapping, mode: replace}",
    )?);
    std::fs::write(
        root.path().join("inference_metadata.yaml"),
        serde_yaml::to_string(&metadata)?,
    )?;
    let config = EngineConfig {
        decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    let mut tested = Engine::from_dir(root.path(), config.clone())?;
    let mut control = Engine::from_dir(root.path(), config)?;
    let turn = |first: &[i64], later: &[i64], selection: Option<&[i64]>| -> anyhow::Result<_> {
        let mut input = request(&[1, 2, 3, 4, 5, 6], 3, first, &[true, true], 1)?
            .with_session_id("scatter")
            .with_input("later_indices", Value::from_slice_i64(later, &[2])?)
            .with_input(
                "expanded_mapping",
                Value::from_slice_i64(&[10, 11, 20, 21], &[4])?,
            );
        if let Some(selection) = selection {
            input = input.with_input(
                "row_selection",
                Value::from_slice_i64(selection, &[i64::try_from(selection.len())?])?,
            );
        }
        Ok(input)
    };
    for engine in [&mut tested, &mut control] {
        engine.run_pipeline_retained(turn(&[0, 2], &[1, 3], None)?)?;
    }
    let runs = tested.native_component_run_count().unwrap();
    let Err(error) = tested.run_pipeline_retained(turn(&[6, 7], &[1, 8], Some(&[1, 1, 0]))?) else {
        anyhow::bail!("later scatter must refuse its out-of-capacity position");
    };
    assert!(
        format!("{error:#}").contains("outside its capacity"),
        "{error:#}"
    );
    assert!(
        tested.native_component_run_count().unwrap() > runs,
        "setup and earlier Native work ran before the later scatter was refused"
    );

    let selection = Some(&[1, 1, 0][..]);
    let actual = tested.run_pipeline_retained(turn(&[0, 2], &[4, 5], selection)?)?;
    let expected = control.run_pipeline_retained(turn(&[0, 2], &[4, 5], selection)?)?;
    assert_eq!(
        actual["expanded_mapping"].to_vec_i64()?,
        [20, 21, 20, 21, 10, 11]
    );
    for name in [
        "key_cache",
        "value_cache",
        "logits",
        "cache_lengths",
        "write_indices",
        "expanded_mapping",
    ] {
        assert_eq!(actual[name].shape(), expected[name].shape(), "{name}");
        assert_eq!(
            actual[name].as_raw_bytes()?,
            expected[name].as_raw_bytes()?,
            "{name}"
        );
    }
    for name in ["key_cache", "value_cache"] {
        let cache = actual[name].to_vec_f32()?;
        assert_eq!(actual[name].shape(), [3, CAPACITY as i64, WIDTH as i64]);
        assert_eq!(row_slots(&cache, 0), row_slots(&cache, 1), "{name}");
        assert_ne!(row_slots(&cache, 0), row_slots(&cache, 2), "{name}");
        assert_eq!(written_slots(&cache, 0), [2, 3, 5], "{name}");
        assert_eq!(written_slots(&cache, 2), [0, 1, 4], "{name}");
    }
    Ok(())
}

fn engine() -> anyhow::Result<Engine> {
    Engine::from_dir(&package(), EngineConfig::default())
}

fn request(
    prompts: &[i64],
    prompt_width: i64,
    write_indices: &[i64],
    active: &[bool],
    steps: usize,
) -> anyhow::Result<PipelineGenerateRequest> {
    let rows = i64::try_from(write_indices.len())?;
    let options = GenerateOptions {
        max_new_tokens: steps,
        ..GenerateOptions::default()
    };
    Ok(PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![]),
        options,
    })
    .with_input(
        "request.input_ids",
        Value::from_slice_i64(prompts, &[rows, prompt_width])?,
    )
    .with_input(
        "request.write_indices",
        Value::from_slice_i64(write_indices, &[rows])?,
    )
    .with_input(
        "request.active",
        Value::from_raw_bytes(
            active.iter().map(|value| u8::from(*value)).collect(),
            &[rows],
            DataType::Bool,
        )?,
    )
    .with_input(
        "request.max_iterations",
        Value::from_slice_i64(&[i64::try_from(steps)?], &[1])?,
    ))
}

/// The slot-major view of one row of a returned cache.
fn row_slots(cache: &[f32], row: usize) -> Vec<&[f32]> {
    cache[row * CAPACITY * WIDTH..(row + 1) * CAPACITY * WIDTH]
        .chunks(WIDTH)
        .collect()
}

fn written_slots(cache: &[f32], row: usize) -> Vec<usize> {
    row_slots(cache, row)
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.iter().any(|value| *value != 0.0))
        .map(|(index, _)| index)
        .collect()
}

/// Two rows starting at different cursors share one rectangular buffer, and each
/// writes only its own slots.
///
/// This is the property a growing cache cannot express: with a shared extent and
/// no logical lengths, the shorter row would have to be padded into the longer
/// one's shape and the padding would be indistinguishable from history.
#[test]
fn static_cache_writes_unequal_rows_into_one_fixed_buffer() -> anyhow::Result<()> {
    let mut engine = engine()?;
    // Row 0 starts at slot 0, row 1 at slot 3. Both take a prefill plus 2 steps.
    let output = engine.run_pipeline_retained(request(
        &[1, 2, 3, 4, 5, 6],
        3,
        &[0, 3],
        &[true, true],
        2,
    )?)?;

    assert_eq!(
        output["key_cache"].shape(),
        [2, CAPACITY as i64, WIDTH as i64]
    );
    let keys = output["key_cache"].to_vec_f32()?;
    let values = output["value_cache"].to_vec_f32()?;

    // Prefill writes the starting slot; each of the two body steps writes the
    // next one. Nothing else in the row is touched.
    assert_eq!(written_slots(&keys, 0), vec![0, 1, 2]);
    assert_eq!(written_slots(&keys, 1), vec![3, 4, 5]);
    assert_eq!(written_slots(&values, 0), vec![0, 1, 2]);
    assert_eq!(written_slots(&values, 1), vec![3, 4, 5]);

    // The cursor and the valid length advance together, per row.
    assert_eq!(output["write_indices"].to_vec_i64()?, vec![2, 5]);
    assert_eq!(output["cache_lengths"].to_vec_i64()?, vec![3, 6]);

    // The two caches carry different updates, so a scatter that wrote the same
    // tensor into both would be caught here rather than passing silently.
    let key_slot = row_slots(&keys, 0)[0];
    let value_slot = row_slots(&values, 0)[0];
    assert_ne!(key_slot, value_slot);
    for (key, value) in key_slot.iter().zip(value_slot) {
        assert!((key * key - value).abs() < 1e-6);
    }
    Ok(())
}

/// A row that starts past slot zero leaves the slots below it untouched.
///
/// Capacity is physical and the valid prefix is logical: the runtime allocates
/// the whole buffer but the declaration says which part means anything.
#[test]
fn static_cache_leaves_slots_below_the_cursor_untouched() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let output = engine.run_pipeline_retained(request(&[1, 2, 3], 3, &[4], &[true], 1)?)?;
    let keys = output["key_cache"].to_vec_f32()?;
    assert_eq!(written_slots(&keys, 0), vec![4, 5]);
    assert_eq!(output["cache_lengths"].to_vec_i64()?, vec![6]);
    Ok(())
}

/// An inactive row freezes its valid prefix while its slots above that prefix
/// stay writable.
///
/// That is what makes a static cache compactable in place: the runtime can hand
/// the free slots of an inactive row to something else without having to prove
/// the row is finished with them, because the row's own declaration says they
/// are outside what it still holds.
#[test]
fn static_cache_freezes_inactive_rows_and_frees_their_tail() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let baseline = engine.run_pipeline_retained(request(
        &[1, 2, 3, 4, 5, 6],
        3,
        &[0, 0],
        &[true, true],
        0,
    )?)?;
    let baseline_keys = baseline["key_cache"].to_vec_f32()?;
    let baseline_lengths = baseline["cache_lengths"].to_vec_i64()?;
    assert_eq!(baseline_lengths, vec![1, 1]);

    // Same request, but row 1 is inactive for the loop.
    let output = engine.run_pipeline_retained(request(
        &[1, 2, 3, 4, 5, 6],
        3,
        &[0, 0],
        &[true, false],
        3,
    )?)?;
    let keys = output["key_cache"].to_vec_f32()?;
    let lengths = output["cache_lengths"].to_vec_i64()?;

    // The active row grows; the inactive row's valid length does not move.
    assert_eq!(lengths, vec![4, 1]);

    // Everything inside the inactive row's frozen prefix is byte-identical to
    // what it held when it went inactive.
    let frozen = usize::try_from(lengths[1])?;
    for slot in 0..frozen {
        assert_eq!(
            row_slots(&keys, 1)[slot],
            row_slots(&baseline_keys, 1)[slot],
            "inactive row lost slot {slot} from its valid prefix"
        );
    }
    Ok(())
}

/// Truncating a run reproduces the longer run's cache prefix exactly.
///
/// This is the invariant rewinding depends on: a step never disturbs a slot
/// below the cursor it wrote at, so restoring the cursor and the valid length
/// restores the state. Nothing has to be copied, cleared, or replayed.
#[test]
fn static_cache_rewind_is_a_cursor_move() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let long = engine.run_pipeline_retained(request(&[4, 5, 6], 3, &[0], &[true], 4)?)?;
    let short = engine.run_pipeline_retained(request(&[4, 5, 6], 3, &[0], &[true], 2)?)?;

    let long_keys = long["key_cache"].to_vec_f32()?;
    let short_keys = short["key_cache"].to_vec_f32()?;
    let rewound = usize::try_from(short["cache_lengths"].to_vec_i64()?[0])?;
    assert_eq!(rewound, 3);

    for slot in 0..rewound {
        assert_eq!(
            row_slots(&short_keys, 0)[slot],
            row_slots(&long_keys, 0)[slot],
            "slot {slot} below the rewind point was disturbed by a later step"
        );
    }
    // The longer run really did go further, so the comparison above is not
    // vacuous.
    assert_eq!(long["cache_lengths"].to_vec_i64()?, vec![5]);
    assert_eq!(long["write_indices"].to_vec_i64()?, vec![4]);
    Ok(())
}

/// Repeating a request reproduces its cache and logits bit for bit.
#[test]
fn static_cache_runs_are_deterministic() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let first = engine.run_pipeline_retained(request(
        &[1, 2, 3, 4, 5, 6],
        3,
        &[1, 2],
        &[true, true],
        3,
    )?)?;
    let second = engine.run_pipeline_retained(request(
        &[1, 2, 3, 4, 5, 6],
        3,
        &[1, 2],
        &[true, true],
        3,
    )?)?;
    assert_eq!(
        first["key_cache"].to_vec_f32()?,
        second["key_cache"].to_vec_f32()?
    );
    assert_eq!(
        first["logits"].to_vec_f32()?,
        second["logits"].to_vec_f32()?
    );
    assert_eq!(
        first["write_indices"].to_vec_i64()?,
        second["write_indices"].to_vec_i64()?
    );
    Ok(())
}

/// A destination outside the declared capacity is refused before the graph runs.
///
/// Without the declaration there is nothing to check against and the scatter is
/// undefined behaviour, so this is the test that justifies declaring capacity at
/// all.
#[test]
fn static_cache_rejects_a_destination_outside_capacity() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let Err(error) =
        engine.run_pipeline_retained(request(&[1, 2, 3], 3, &[CAPACITY as i64], &[true], 1)?)
    else {
        anyhow::bail!("a write past capacity must not reach the graph");
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("outside its capacity"),
        "expected a capacity diagnostic, got: {message}"
    );
    assert!(
        message.contains("decoder_cache"),
        "the diagnostic must name the group, got: {message}"
    );
    Ok(())
}

/// A negative destination is refused for the same reason.
#[test]
fn static_cache_rejects_a_negative_destination() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let Err(error) = engine.run_pipeline_retained(request(&[1, 2, 3], 3, &[-1], &[true], 1)?)
    else {
        anyhow::bail!("a negative write destination must not reach the graph");
    };
    assert!(
        format!("{error:#}").contains("outside its capacity"),
        "expected a capacity diagnostic, got: {error:#}"
    );
    Ok(())
}

#[cfg(feature = "native-backend")]
#[test]
fn context_ceiling_keeps_authored_fixed_cache_physical_extent_and_actual_raw_backing()
-> anyhow::Result<()> {
    fn copy_tree(source: &std::path::Path, destination: &std::path::Path) -> anyhow::Result<()> {
        std::fs::create_dir_all(destination)?;
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            let target = destination.join(entry.file_name());
            if entry.file_type()?.is_dir() {
                copy_tree(&entry.path(), &target)?;
            } else {
                std::fs::copy(entry.path(), target)?;
            }
        }
        Ok(())
    }
    let root = tempfile::tempdir()?;
    copy_tree(&package(), root.path())?;
    let metadata_path = root.path().join("inference_metadata.yaml");
    let original = std::fs::read_to_string(&metadata_path)?;
    let write_capacity = |capacity: usize| -> anyhow::Result<()> {
        // Only package.capacity and its rollback bound change. The logits' width8
        // and all actual model weights/operators remain untouched.
        let changed = original
            .replace("default: 8", &format!("default: {capacity}"))
            .replace(
                "rollback_positions: 8",
                &format!("rollback_positions: {capacity}"),
            );
        std::fs::write(
            &metadata_path,
            format!("model:\n  max_sequence_length: 32\n{changed}"),
        )?;
        Ok(())
    };
    write_capacity(64)?;
    let mut config = EngineConfig {
        decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
        native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
        context_limit: std::num::NonZeroUsize::new(16),
        ..Default::default()
    };
    config.limits.host_ram_limit = onnx_genai_scheduler::ResourceLimit::Bytes(32 * 1024 * 1024);
    let mut capped = Engine::from_dir(root.path(), config.clone())?;
    assert_eq!(
        capped.effective_max_context(&GenerateOptions::default()),
        Some(16)
    );
    let output = capped.run_pipeline_retained(request(&[1, 2, 3], 3, &[0], &[true], 2)?)?;
    assert_eq!(output["key_cache"].shape(), [1, 64, WIDTH as i64]);
    assert_eq!(output["value_cache"].shape(), [1, 64, WIDTH as i64]);
    assert_eq!(output["key_cache"].to_vec_f32()?.len(), 64 * WIDTH);
    assert!(capped.native_component_run_count().unwrap_or(0) > 0);
    assert_eq!(capped.execution_provider_status(), "native-cpu");
    drop(output);
    drop(capped);
    // Reusable raw graph payloads do not opt into managed private Host buffers.
    // Its coarse8MiB Host authority is not an RSS/raw-buffer ceiling. The
    // explicit logicalcap16 must still preserve both real16MiB allocations.
    write_capacity(1_048_576)?;
    config.limits.host_ram_limit = onnx_genai_scheduler::ResourceLimit::Bytes(8 * 1024 * 1024);
    let mut raw = Engine::from_dir(root.path(), config)?;
    assert_eq!(
        raw.effective_max_context(&GenerateOptions::default()),
        Some(16)
    );
    let output = raw.run_pipeline_retained(request(&[1, 2, 3], 3, &[0], &[true], 2)?)?;
    for name in ["key_cache", "value_cache"] {
        assert_eq!(output[name].shape(), [1, 1_048_576, WIDTH as i64]);
        let bytes = output[name].as_raw_bytes()?;
        assert_eq!(bytes.len(), 1_048_576 * WIDTH * std::mem::size_of::<f32>());
        assert!(
            bytes[..WIDTH * std::mem::size_of::<f32>()]
                .iter()
                .any(|byte| *byte != 0),
            "real Native cache writes must be present"
        );
        assert!(
            bytes[16 * WIDTH * std::mem::size_of::<f32>()..17 * WIDTH * std::mem::size_of::<f32>()]
                .iter()
                .all(|byte| *byte == 0),
            "physical backing beyond the logical generation cap stays allocated and initialized"
        );
    }
    assert_eq!(
        output["key_cache"].as_raw_bytes()?.len() + output["value_cache"].as_raw_bytes()?.len(),
        32 * 1024 * 1024
    );
    assert!(raw.native_component_run_count().unwrap_or(0) > 0);
    Ok(())
}
