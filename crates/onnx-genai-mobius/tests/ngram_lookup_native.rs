//! Independent integer scalar vs real Native original-source table lookup.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::TensorBinding,
    nn::{NGramConfig, NGramInputs, NGramLookup},
};
use onnx_runtime_ir::{DataType, Graph};
use onnx_runtime_loader::KeyedWeightFile;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
const EOS: i64 = 2;
const MULT: [i64; 3] = [i64::MAX - 2, (1i64 << 45) + 17, (1i64 << 47) + 39];
const VOCAB: [i64; 4] = [5, 7, 11, 13];
const OFFSETS: [i64; 4] = [0, 5, 12, 23];
fn config() -> NGramConfig {
    NGramConfig {
        size: 3,
        heads_per_order: 2,
        eos_token: EOS,
        multipliers: MULT.to_vec(),
        head_vocab_sizes: VOCAB.to_vec(),
        head_offsets: OFFSETS.to_vec(),
    }
}
fn binding() -> Parameter {
    Parameter::new(TensorBinding {
        name: "source.table".into(),
        storage_dtype: DataType::Float32,
        storage_shape: vec![40, 2],
        logical_shape: vec![40, 2],
        packed_format: None,
    })
}
fn table() -> Vec<f32> {
    (0..80).map(|i| (i as f32 - 37.) / 13.).collect()
}
fn write_table(path: &std::path::Path) {
    let mut payload: Vec<u8> = table().iter().flat_map(|v| v.to_le_bytes()).collect();
    let table_bytes = payload.len();
    payload.extend(0.375f32.to_le_bytes());
    let mut header = serde_json::to_vec(&serde_json::json!({
        "source.table":{"dtype":"F32","shape":[40,2],"data_offsets":[0,table_bytes]},
        "source.scale":{"dtype":"F32","shape":[1],"data_offsets":[table_bytes,payload.len()]}
    }))
    .unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    std::fs::write(path, bytes).unwrap();
}
fn graph(module: &NGramLookup, refuse_foreign: bool) -> Graph {
    let limits = Limits {
        max_nodes: 100,
        max_inline_bytes: 4096,
    };
    let mut graph = GraphBuilder::new(limits);
    let time = graph.symbol("time").unwrap();
    let ids = graph
        .input("ids", DataType::Int64, vec![2.into(), time])
        .unwrap();
    let past = graph
        .input("past", DataType::Int64, vec![2.into(), 2.into()])
        .unwrap();
    if refuse_foreign {
        let mut other = GraphBuilder::new(limits);
        let wrong = other
            .input("foreign", DataType::Int64, vec![2.into(), 2.into()])
            .unwrap();
        let result = module.forward(
            &mut graph.ops(),
            NGramInputs {
                token_ids: ids.clone(),
                past_tokens: wrong,
            },
        );
        let error = match result {
            Ok(_) => panic!("foreign history unexpectedly accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("different graph"), "{error}");
        let wrong = graph
            .input("wrong_dtype", DataType::Float32, vec![2.into(), 2.into()])
            .unwrap();
        assert!(
            module
                .forward(
                    &mut graph.ops(),
                    NGramInputs {
                        token_ids: ids.clone(),
                        past_tokens: wrong
                    }
                )
                .is_err()
        );
        // Remove no input: a declared extra input stays an actual task input and
        // must be supplied when running this graph.
    }
    let out = module
        .forward(
            &mut graph.ops(),
            NGramInputs {
                token_ids: ids,
                past_tokens: past,
            },
        )
        .unwrap();
    {
        let op = graph.ops();
        let prefix = vec![
            onnx_runtime_shape_inference::DimExpr::constant(2),
            onnx_runtime_shape_inference::DimExpr::from(time),
        ];
        for value in [&out.embeddings, &out.indices] {
            assert_eq!(
                &op.type_info(value).unwrap().unwrap().shape[..2],
                prefix.as_slice(),
                "n-gram output must retain actual input batch/query axes"
            );
        }
        assert_eq!(
            op.type_info(&out.present_tokens).unwrap().unwrap().shape,
            vec![onnx_runtime_shape_inference::DimExpr::constant(2); 2],
            "raw trailing history retains its original fixed geometry"
        );
    }
    graph.output("embeddings", &out.embeddings).unwrap();
    graph.output("indices", &out.indices).unwrap();
    graph.output("present", &out.present_tokens).unwrap();
    graph.finish().unwrap()
}
// Independent scalar reconstructs each local segment, not the graph's valid
// chain. Products are reduced modulo 2^64 before signed remainder semantics.
fn scalar(rows: &[Vec<i64>]) -> (Vec<i64>, Vec<f32>) {
    let mut indices = Vec::new();
    for row in rows {
        for position in 0..row.len() {
            for order in 2..=3 {
                let mut hash = 0u64;
                let segment = row[..position]
                    .iter()
                    .rposition(|&x| x == EOS)
                    .map_or(0, |n| n + 1);
                for (back, &mult) in MULT[..order].iter().enumerate() {
                    let token = position
                        .checked_sub(back)
                        .filter(|&p| p >= segment)
                        .map_or(EOS, |p| row[p]);
                    let product = ((token as u64 as u128) * (mult as u64 as u128)) as u64;
                    hash ^= product;
                }
                for head in 0..2 {
                    let h = (order - 2) * 2 + head;
                    indices.push((hash as i64).rem_euclid(VOCAB[h]) + OFFSETS[h]);
                }
            }
        }
    }
    let source = table();
    let values = indices
        .iter()
        .flat_map(|&i| {
            source[(i as usize) * 2..(i as usize + 1) * 2]
                .iter()
                .copied()
        })
        .collect();
    (indices, values)
}
fn session(graph: Graph, path: &std::path::Path) -> InferenceSession {
    InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, vec![KeyedWeightFile::safetensors(path)])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap()
}
fn run_case(refuse_foreign: bool) {
    run_case_with_scale(refuse_foreign, false);
}
fn run_case_with_scale(refuse_foreign: bool, scaled: bool) {
    let module = NGramLookup::new(binding(), config(), DataType::Float32).unwrap();
    let module = if scaled {
        module
            .with_scale(Parameter::new(TensorBinding {
                name: "source.scale".into(),
                storage_dtype: DataType::Float32,
                storage_shape: vec![1],
                logical_shape: vec![1],
                packed_format: None,
            }))
            .unwrap()
    } else {
        module
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.safetensors");
    write_table(&path);
    let original = std::fs::read(&path).unwrap();
    let rows = vec![
        vec![5, 7, 1i64 << 30, EOS, 9, 11, 13],
        vec![EOS, 17, 19, 23, EOS, 29, 31],
    ];
    let (expected_ids, mut expected_values) = scalar(&rows);
    if scaled {
        for v in &mut expected_values {
            *v *= 0.375;
        }
    }
    assert!(
        rows.iter()
            .flatten()
            .any(|&id| (id as i128) * (MULT[0] as i128) > i64::MAX as i128),
        "fixture must really overflow i64 multiplication"
    );
    assert!(
        MULT.iter().all(|&m| m > 1 << 24),
        "constants must distinguish float32 hashing"
    );
    let built = graph(&module, refuse_foreign);
    let mut full = session(built, &path);
    let input =
        Tensor::from_i64(&[2, 7], &rows.iter().flatten().copied().collect::<Vec<_>>()).unwrap();
    let initial = Tensor::from_i64(&[2, 2], &[EOS; 4]).unwrap();
    let extra = Tensor::from_f32(&[2, 2], &[0.; 4]).unwrap();
    let mut inputs = vec![("ids", &input), ("past", &initial)];
    if refuse_foreign {
        inputs.push(("wrong_dtype", &extra));
    }
    let outputs = full.run(&inputs).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), expected_values);
    assert_eq!(outputs[1].to_vec_i64(), expected_ids);
    assert_eq!(outputs[2].to_vec_i64(), vec![11, 13, 29, 31]);
    let mut chunked = session(graph(&module, false), &path);
    let mut history = vec![EOS; 4];
    let mut offset = 0;
    for count in [3, 1, 3] {
        let values = rows
            .iter()
            .flat_map(|row| row[offset..offset + count].iter().copied())
            .collect::<Vec<_>>();
        let input = Tensor::from_i64(&[2, count], &values).unwrap();
        let past = Tensor::from_i64(&[2, 2], &history).unwrap();
        let outputs = chunked.run(&[("ids", &input), ("past", &past)]).unwrap();
        let ids = outputs[1].to_vec_i64();
        let embeddings = outputs[0].to_vec_f32();
        for batch in 0..2 {
            let begin = (batch * 7 + offset) * 4;
            let end = begin + count * 4;
            assert_eq!(
                &ids[batch * count * 4..(batch + 1) * count * 4],
                &expected_ids[begin..end]
            );
            assert_eq!(
                &embeddings[batch * count * 8..(batch + 1) * count * 8],
                &expected_values[begin * 2..end * 2]
            );
        }
        history = outputs[2].to_vec_i64();
        offset += count;
    }
    assert_eq!(history, vec![11, 13, 29, 31]);
    assert_eq!(std::fs::read(&path).unwrap(), original);
}
#[test]
fn ngram_exact_int64_wrapping_hash_eos_and_cached_chunks_match_all_scalar_arrays() {
    run_case(false);
}
#[test]
fn ngram_late_foreign_and_wrong_dtype_refuse_then_same_module_native_retry() {
    run_case(true);
}
#[test]
fn ngram_invalid_actual_head_range_refuses_then_original_table_native_retry() {
    let mut invalid = config();
    invalid.head_offsets[0] = i64::MAX;
    assert!(NGramLookup::new(binding(), invalid, DataType::Float32).is_err());
    let mut invalid = config();
    invalid.head_vocab_sizes[0] = 0;
    assert!(NGramLookup::new(binding(), invalid, DataType::Float32).is_err());
    run_case(false);
}

#[test]
fn ngram_original_nonunit_scalar_source_scales_all_rows_without_changing_hash_or_histories() {
    assert!(
        NGramLookup::new(binding(), config(), DataType::Float32)
            .unwrap()
            .with_scale(binding())
            .is_err()
    );
    run_case_with_scale(true, true);
}
