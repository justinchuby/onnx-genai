use super::*;
use crate::{ProcessorAllocationRole, ProcessorAllocationScope};
use serde_json::{Value, json};

fn record(index: usize) -> KeyRecord {
    KeyRecord {
        index,
        statistics: index + 1,
        count: 7,
        values: [ValueRecord {
            index: index + 2,
            count: 3,
            accepted: 2,
        }; 4],
    }
}
fn key_bytes() -> usize {
    2 * size_of::<usize>()
        + size_of::<u16>()
        + 4 * (size_of::<usize>() + size_of::<u16>() + size_of::<i16>())
}

#[test]
fn ngram_map_failed_growth_and_clone_refund_provisional_columns() -> anyhow::Result<()> {
    let one = key_bytes();
    // At capacity two, the first two usize columns fit but the third column
    // refuses. This exercises partial construction, not only first-grant refusal.
    let free = 4 * size_of::<usize>();
    let budget = one + free;
    let scope = ProcessorAllocationScope::standalone(budget as u64);
    let mut map = FundedMapStorage::new(scope.clone(), 8, false)?;
    map.push(record(1))?;
    assert!(map.push(record(9)).is_err());
    assert_eq!(map.len(), 1);
    assert_eq!(map.capacity(), 1);
    assert_eq!(map.get(0)?, record(1));
    assert!(map.try_clone().is_err());
    assert_eq!(map.get(0)?, record(1));
    let remaining = scope.allocate::<u8>(free, ProcessorAllocationRole::Scratch)?;
    assert!(
        scope
            .allocate::<u8>(1, ProcessorAllocationRole::Scratch)
            .is_err()
    );
    drop(map);
    let old_owner_bytes = scope.allocate::<u8>(one, ProcessorAllocationRole::Scratch)?;
    assert!(
        scope
            .allocate::<u8>(1, ProcessorAllocationRole::Scratch)
            .is_err()
    );
    drop(remaining);
    drop(old_owner_bytes);
    let all = scope.allocate::<u8>(budget, ProcessorAllocationRole::Scratch)?;
    drop(all);
    Ok(())
}

#[test]
fn ngram_map_hash_owner_and_key_limit_fail_before_retaining_payload() -> anyhow::Result<()> {
    let bytes = 262_144 * size_of::<u32>();
    let too_small = ProcessorAllocationScope::standalone((bytes - 1) as u64);
    assert!(FundedMapStorage::new(too_small.clone(), 8, true).is_err());
    let remaining = too_small.allocate::<u8>(bytes - 1, ProcessorAllocationRole::Scratch)?;
    drop(remaining);
    let scope = ProcessorAllocationScope::standalone((bytes + key_bytes()) as u64);
    let mut map = FundedMapStorage::new(scope.clone(), 1, true)?;
    assert_eq!(map.hashes().len(), 262_144);
    assert!(map.hashes().iter().all(|value| *value == 0));
    map.push(record(2))?;
    assert!(map.push(record(3)).is_err());
    assert_eq!(map.get(0)?, record(2));
    drop(map);
    let all = scope.allocate::<u8>(bytes + key_bytes(), ProcessorAllocationRole::Scratch)?;
    drop(all);
    Ok(())
}

#[test]
fn ngram_map_transaction_copy_is_independent_and_keeps_both_owners_funded() -> anyhow::Result<()> {
    let bytes = 2 * key_bytes();
    let scope = ProcessorAllocationScope::standalone(bytes as u64);
    let mut committed = FundedMapStorage::new(scope.clone(), 4, false)?;
    committed.push(record(2))?;
    let mut staged = committed.try_clone()?;
    staged.replace(0, record(8))?;
    assert_eq!(committed.get(0)?, record(2));
    assert_eq!(staged.get(0)?, record(8));
    assert!(
        scope
            .allocate::<u8>(1, ProcessorAllocationRole::Scratch)
            .is_err()
    );
    drop(staged);
    let released = scope.allocate::<u8>(key_bytes(), ProcessorAllocationRole::Scratch)?;
    drop(released);
    drop(committed);
    let all = scope.allocate::<u8>(bytes, ProcessorAllocationRole::Scratch)?;
    drop(all);
    Ok(())
}

#[test]
fn ngram_map_configuration_bounds_and_unannounced_shrink_are_actionable() -> anyhow::Result<()> {
    for (n, m, hits) in [
        (0, 1, 1),
        (1, 0, 1),
        (1025, 1, 1),
        (1, 1025, 1),
        (1, 1, 65536),
    ] {
        assert!(MapConfig::new(n, m, hits, NgramMapKind::Key, true).is_err());
    }
    let config = MapConfig::new(1, 1, 1, NgramMapKind::Key, false)?;
    let mut map = NgramMap::new(config, ProcessorAllocationScope::standalone(4096), 128)?;
    map.begin(&[1, 2, 3, 4, 5, 6])?;
    let error = map.draft(&[1, 2, 3], 4).unwrap_err().to_string();
    assert!(error.contains("shrank without begin"), "{error}");
    map.begin(&[1, 2, 3])?;
    assert!(map.draft(&[1, 2, 3], 4)?.is_empty());
    Ok(())
}

fn state(map: &NgramMap, draft: &[crate::TokenId]) -> anyhow::Result<Value> {
    let mut keys = Vec::new();
    for index in 0..map.storage.len() {
        let key = map.storage.get(index)?;
        let values: Vec<_> = key
            .values
            .iter()
            .map(|v| json!([v.index, v.count, v.accepted]))
            .collect();
        keys.push(json!({"key_idx":key.index,"stat_idx":key.statistics,"key_num":key.count,"values":values}));
    }
    let hashes: Vec<_> = map
        .storage
        .hashes()
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0)
        .map(|(index, value)| json!([index, value]))
        .collect();
    Ok(
        json!({"draft":draft,"keys":keys,"hashes":hashes,"hash_last_idx":map.hash_last,"size_last_begin":map.begin_size,"idx_last_check":map.checked,"last_draft_created":map.feedback.is_some(),"last_draft_key_idx":map.feedback.map_or(0,|s|s.key),"last_draft_value_idx":map.feedback.map_or(0,|s|s.value)}),
    )
}

fn compare_corpus(corpus: &str) -> anyhow::Result<(usize, usize)> {
    let data: Value = serde_json::from_str(corpus)?;
    let mut cases = 0;
    let mut events = 0;
    for case in data["cases"].as_array().unwrap() {
        let c = &case["config"];
        let config = MapConfig::new(
            c["n"].as_u64().unwrap() as usize,
            c["m"].as_u64().unwrap() as usize,
            c["min_hits"].as_u64().unwrap() as usize,
            if c["key_only"].as_bool().unwrap() {
                NgramMapKind::Key
            } else {
                NgramMapKind::KeyFourValues
            },
            c["hash_enabled"].as_bool().unwrap(),
        )?;
        let mut map = NgramMap::new(
            config,
            ProcessorAllocationScope::standalone(16 * 1024 * 1024),
            65536,
        )?;
        let commands = case["events"].as_array().unwrap();
        let expected = case["actual"].as_array().unwrap();
        assert_eq!(commands.len(), expected.len());
        for (event, expected) in commands.iter().zip(expected) {
            let history: Vec<crate::TokenId> = event["history"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let range = match event["op"].as_str().unwrap() {
                "begin" => {
                    map.begin(&history)?;
                    0..0
                }
                "draft" => map.draft(&history, event["sampled"].as_u64().unwrap() as u32)?,
                "accept" => {
                    map.accept(event["count"].as_u64().unwrap() as u16)?;
                    0..0
                }
                op => panic!("unexpected oracle event {op}"),
            };
            assert_eq!(
                state(&map, &history[range])?,
                *expected,
                "case {cases} event {events}"
            );
            events += 1;
        }
        cases += 1;
    }
    Ok((cases, events))
}

#[test]
fn ngram_map_governed_storage_matches_upstream_state_and_drafts() -> anyhow::Result<()> {
    let counts = compare_corpus(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/llama-ngram-map-oracle.json"
    )))?;
    assert_eq!(counts, (120, 1560));
    Ok(())
}
