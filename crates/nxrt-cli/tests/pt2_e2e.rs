use std::io::Write;
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

fn write_stateful_archive(path: &Path) {
    let arg = |name| json!({"as_tensor": {"name": name}});
    let tensor = json!({
        "dtype": 7,
        "sizes": [{"as_int": 1}],
        "device": {"type": "cpu"},
        "strides": [{"as_int": 1}],
        "layout": 7
    });
    let model = json!({
        "schema_version": {"major": 8, "minor": 20},
        "graph_module": {
            "graph": {
                "inputs": [arg("b_acc"), arg("x")],
                "outputs": [arg("new_acc"), arg("y")],
                "nodes": [
                    {
                        "name": "add_acc",
                        "target": "torch.ops.aten.add.Tensor",
                        "inputs": [
                            {"name": "self", "arg": arg("b_acc"), "kind": 1},
                            {"name": "other", "arg": arg("x"), "kind": 1}
                        ],
                        "outputs": [arg("new_acc")]
                    },
                    {
                        "name": "scale",
                        "target": "torch.ops.aten.mul.Scalar",
                        "inputs": [
                            {"name": "self", "arg": arg("new_acc"), "kind": 1},
                            {"name": "other", "arg": {"as_float": 2.0}, "kind": 1}
                        ],
                        "outputs": [arg("y")]
                    }
                ],
                "tensor_values": {"b_acc": tensor, "x": tensor, "new_acc": tensor, "y": tensor}
            },
            "signature": {
                "input_specs": [
                    {"buffer": {"arg": {"name": "b_acc"}, "buffer_name": "acc", "persistent": true}},
                    {"user_input": {"arg": arg("x")}}
                ],
                "output_specs": [
                    {"buffer_mutation": {"arg": {"name": "new_acc"}, "buffer_name": "acc"}},
                    {"user_output": {"arg": arg("y")}}
                ]
            }
        }
    });
    let weights = json!({
        "config": {"acc": {"path_name": "weight_0", "tensor_meta": tensor}}
    });
    let mut archive = ZipWriter::new(std::fs::File::create(path).unwrap());
    for (name, bytes) in [
        ("archive_format", b"pt2".to_vec()),
        ("archive_version", b"0".to_vec()),
        ("byteorder", b"little".to_vec()),
        (
            "models/accumulator.json",
            serde_json::to_vec(&model).unwrap(),
        ),
        (
            "data/weights/accumulator_weights_config.json",
            serde_json::to_vec(&weights).unwrap(),
        ),
        ("data/weights/weight_0", 5.0_f32.to_le_bytes().to_vec()),
        (
            "data/constants/accumulator_constants_config.json",
            br#"{"config":{}}"#.to_vec(),
        ),
    ] {
        archive
            .start_file(name, SimpleFileOptions::default())
            .unwrap();
        archive.write_all(&bytes).unwrap();
    }
    archive.finish().unwrap();
}

fn run_cli(dir: &Path, args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_onnx-torch-importer"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn inspect_convert_and_run_a_stateful_archive() {
    let dir = tempfile::tempdir().unwrap();
    write_stateful_archive(&dir.path().join("model.pt2"));

    let inspected = run_cli(
        dir.path(),
        &[
            "inspect",
            "model.pt2",
            "--model",
            "accumulator",
            "--metadata",
        ],
    );
    assert!(inspected.starts_with("Archive: model.pt2\n"));
    assert!(inspected.contains("Model 'accumulator':\n"));
    assert!(
        inspected.contains("state_in_acc -> state_out_acc [Float32 [1], overridable_init=true]")
    );
    let (_, printed_metadata) = inspected.split_once("\nInferenceMetadata JSON:\n").unwrap();

    let converted = run_cli(
        dir.path(),
        &[
            "convert",
            "model.pt2",
            "--no-optimize",
            "-o",
            "accumulator.onnx",
            "--metadata-out",
            "inference_metadata.json",
        ],
    );
    assert_eq!(
        converted,
        "Wrote ONNX model to accumulator.onnx\nWrote InferenceMetadata to inference_metadata.json\n"
    );
    assert!(
        dir.path()
            .join("accumulator.onnx")
            .metadata()
            .unwrap()
            .len()
            > 0
    );
    let written_metadata = std::fs::read(dir.path().join("inference_metadata.json")).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&written_metadata).unwrap(),
        serde_json::from_str::<Value>(printed_metadata).unwrap()
    );

    let ran = run_cli(
        dir.path(),
        &["run", "model.pt2", "--steps", "2", "--fill", "2"],
    );
    assert_eq!(
        ran,
        "Step 0:\n  output 'output_1_y' (Float32, shape=[1]): [14.0]\n  state 'state_out_acc' (Float32, shape=[1]): [7.0]\n\
         Step 1:\n  output 'output_1_y' (Float32, shape=[1]): [18.0]\n  state 'state_out_acc' (Float32, shape=[1]): [9.0]\n"
    );
}

#[test]
fn run_rejects_malformed_dimension_overrides() {
    let output = Command::new(env!("CARGO_BIN_EXE_onnx-torch-importer"))
        .args(["run", "unused.pt2", "--dim", "s0"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("invalid --dim 's0'; expected NAME=VALUE (e.g. s0=4)")
    );
}
