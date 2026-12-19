use nxrt_ir::DataType;
use nxrt_loader::KeyedWeightFile;
use nxrt_mobius::{
    component::TensorBinding,
    models::embedding::{self, SequenceAssembly},
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::BTreeMap;

fn table_fixture() -> (tempfile::TempDir, TensorBinding) {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("table.safetensors");
    let mut header =
        br#"{"original":{"dtype":"F32","shape":[4,2],"data_offsets":[0,32]}}"#.to_vec();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend((0..8).flat_map(|n| (n as f32).to_le_bytes()));
    std::fs::write(&path, bytes).unwrap();
    let table = TensorBinding {
        name: "raw.table".into(),
        storage_dtype: DataType::Float32,
        storage_shape: vec![4, 2],
        logical_shape: vec![4, 2],
        packed_format: None,
    };
    (root, table)
}

#[test]
fn structured_span_native_inserts_only_prefill_and_decodes_through_zero_feature_axis() {
    let (root, table) = table_fixture();
    let path = root.path().join("table.safetensors");
    let module = embedding::EmbeddingAssembler::new(
        nxrt_mobius::builder::Parameter::new(table),
        SequenceAssembly::InsertFeatures { rows: 2 },
    )
    .unwrap();
    for _graph in 0..2 {
        let artifact = embedding::EmbeddingTask
            .build(
                &module,
                nxrt_mobius::builder::Limits {
                    max_nodes: 64,
                    max_inline_bytes: 1024,
                },
            )
            .unwrap();
        let info = artifact.graph_info().unwrap();
        for name in ["position_offset", "iteration", "insert_at"] {
            assert_eq!(
                info.inputs
                    .iter()
                    .find(|port| port.name == name)
                    .unwrap()
                    .dimensions,
                vec![Some(1)],
                "task scalar {name} must match the workflow's shared [1] ABI"
            );
        }
        assert_eq!(
            info.outputs
                .iter()
                .find(|port| port.name == "next_position")
                .unwrap()
                .dimensions,
            vec![Some(1)]
        );
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                artifact.graph,
                vec![KeyedWeightFile::safetensors(&path).rename("original", "raw.table")],
            )
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let features = Tensor::from_f32(&[2, 2], &[101., 102., 201., 202.]).unwrap();
        for (tokens, insert, iteration, offset, expected) in [
            (vec![], 0, 0, 0, vec![101., 102., 201., 202.]),
            (
                vec![0, 2, 3],
                1,
                0,
                0,
                vec![0., 1., 101., 102., 201., 202., 4., 5., 6., 7.],
            ),
            (vec![1], 1, 1, 5, vec![2., 3.]),
            (vec![2], 1, 2, 6, vec![4., 5.]),
            (vec![0], 0, 0, 0, vec![101., 102., 201., 202., 0., 1.]),
            (vec![0], 1, 0, 0, vec![0., 1., 101., 102., 201., 202.]),
        ] {
            let ids = Tensor::from_i64(&[1, tokens.len()], &tokens).unwrap();
            let insertion = Tensor::from_i64(&[1], &[insert]).unwrap();
            let iteration = Tensor::from_i64(&[1], &[iteration]).unwrap();
            let offset_tensor = Tensor::from_i64(&[1], &[offset]).unwrap();
            let names = session
                .outputs()
                .iter()
                .map(|p| p.name.clone())
                .collect::<Vec<_>>();
            let outputs = names
                .into_iter()
                .zip(
                    session
                        .run(&[
                            ("token_ids", &ids),
                            ("insert_at", &insertion),
                            ("iteration", &iteration),
                            ("position_offset", &offset_tensor),
                            ("features", &features),
                        ])
                        .unwrap(),
                )
                .collect::<BTreeMap<_, _>>();
            assert_eq!(outputs["inputs_embeds"].to_vec_f32(), expected);
            let count = expected.len() / 2;
            assert_eq!(outputs["inputs_embeds"].shape, [1, count, 2]);
            assert_eq!(
                outputs["position_ids"].to_vec_i64(),
                (offset..offset + count as i64).collect::<Vec<_>>()
            );
            assert_eq!(
                outputs["next_position"].to_vec_i64(),
                [offset + count as i64]
            );
        }
    }
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
}

#[test]
fn mrope_embedding_routes_prefill_then_advances_the_distinct_rotary_cursor() {
    let (root, table) = table_fixture();
    let module = embedding::EmbeddingAssembler::new(
        nxrt_mobius::builder::Parameter::new(table),
        SequenceAssembly::InsertDynamicFeatures,
    )
    .unwrap();
    let artifact = embedding::EmbeddingTask
        .build_with_mrope_prefill(
            &module,
            nxrt_mobius::builder::Limits {
                max_nodes: 64,
                max_inline_bytes: 4096,
            },
        )
        .unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            artifact.graph,
            vec![
                KeyedWeightFile::safetensors(root.path().join("table.safetensors"))
                    .rename("original", "raw.table"),
            ],
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let planned = [0, 1, 1, 1, 1, 3, 0, 1, 1, 2, 2, 3, 0, 1, 2, 1, 2, 3];
    let tape = Tensor::from_i64(&[3, 1, 6], &planned).unwrap();
    let features =
        Tensor::from_f32(&[4, 2], &[101., 102., 201., 202., 301., 302., 401., 402.]).unwrap();
    let insertion = Tensor::from_i64(&[1], &[1]).unwrap();
    let mut offset = 4;
    for (iteration, tokens, expected_embeds, coordinates, next) in [
        (
            0,
            vec![0, 3],
            vec![
                0., 1., 101., 102., 201., 202., 301., 302., 401., 402., 6., 7.,
            ],
            planned.to_vec(),
            4,
        ),
        (1, vec![1, 2], vec![2., 3., 4., 5.], [4, 5].repeat(3), 6),
        (2, vec![3], vec![6., 7.], vec![6; 3], 7),
    ] {
        let ids = Tensor::from_i64(&[1, tokens.len()], &tokens).unwrap();
        let iter = Tensor::from_i64(&[1], &[iteration]).unwrap();
        let rotary = Tensor::from_i64(&[1], &[offset]).unwrap();
        let names = session
            .outputs()
            .iter()
            .map(|p| p.name.clone())
            .collect::<Vec<_>>();
        let outputs = names
            .into_iter()
            .zip(
                session
                    .run(&[
                        ("token_ids", &ids),
                        ("insert_at", &insertion),
                        ("iteration", &iter),
                        ("position_offset", &rotary),
                        ("features", &features),
                        ("prefill_position_ids", &tape),
                    ])
                    .unwrap(),
            )
            .collect::<BTreeMap<_, _>>();
        let count = expected_embeds.len() / 2;
        assert_eq!(outputs["inputs_embeds"].shape, [1, count, 2]);
        assert_eq!(outputs["inputs_embeds"].to_vec_f32(), expected_embeds);
        assert_eq!(outputs["position_ids"].shape, [3, 1, count]);
        assert_eq!(outputs["position_ids"].to_vec_i64(), coordinates);
        offset = outputs["next_position"].to_vec_i64()[0];
        assert_eq!(offset, next);
    }
}
