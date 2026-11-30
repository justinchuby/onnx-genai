// Shared real-graph fixture utility. Follow the actual Gather edge and dimensions.
pub fn expand_position_table(mut graph: String, old_capacity: usize, capacity: usize) -> String {
    let gather = graph
        .split("\n  node {")
        .skip(1)
        .map(|block| block.split("\n  }").next().unwrap())
        .find(|block| {
            block.contains("input: \"position_ids\"") && block.contains("op_type: \"Gather\"")
        })
        .expect("fixture must consume position_ids through a real Gather");
    let table = gather
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("input: \"")
                .and_then(|name| name.strip_suffix('"'))
        })
        .unwrap()
        .to_owned();
    let block = graph
        .split("\n  initializer {")
        .skip(1)
        .map(|block| block.split("\n  }").next().unwrap())
        .find(|block| block.contains(&format!("name: \"{table}\"")))
        .unwrap()
        .to_owned();
    let dims: Vec<usize> = block
        .lines()
        .filter_map(|line| {
            line.trim()
                .strip_prefix("dims: ")
                .map(|value| value.parse().unwrap())
        })
        .collect();
    assert_eq!(dims.len(), 2, "position Gather table must be a matrix");
    assert_eq!(
        dims[0], old_capacity,
        "physical position rows must match original metadata and workflow capacity"
    );
    assert!(capacity > old_capacity);
    assert!(
        block.contains("data_type: 1"),
        "fixture position table must be float32"
    );
    let raw_line = block
        .lines()
        .find(|line| line.trim().starts_with("raw_data: "))
        .unwrap();
    let raw = raw_line
        .trim()
        .strip_prefix("raw_data: \"")
        .unwrap()
        .strip_suffix('"')
        .unwrap();
    // Count protobuf C-escaped bytes without interpreting text as UTF-8 values.
    let bytes = raw.as_bytes();
    let mut index = 0;
    let mut count = 0;
    while index < bytes.len() {
        if bytes[index] == b'\\' {
            index += 1;
            assert!(index < bytes.len());
            if (b'0'..=b'7').contains(&bytes[index]) {
                let mut digits = 0;
                while index < bytes.len() && digits < 3 && (b'0'..=b'7').contains(&bytes[index]) {
                    index += 1;
                    digits += 1;
                }
            } else if bytes[index] == b'x' {
                index += 1;
                let start = index;
                while index < bytes.len() && index - start < 2 && bytes[index].is_ascii_hexdigit() {
                    index += 1;
                }
                assert!(index > start);
            } else {
                index += 1;
            }
        } else {
            assert!(bytes[index].is_ascii());
            index += 1;
        }
        count += 1;
    }
    assert_eq!(count, dims[0] * dims[1] * std::mem::size_of::<f32>());
    let padding = "\\000".repeat((capacity - old_capacity) * dims[1] * std::mem::size_of::<f32>());
    let expanded = block
        .replacen(
            &format!("dims: {}", dims[0]),
            &format!("dims: {capacity}"),
            1,
        )
        .replace(raw_line, &format!("    raw_data: \"{raw}{padding}\""));
    graph = graph.replacen(&block, &expanded, 1);
    let shape = graph
        .split("\n  value_info {")
        .skip(1)
        .map(|block| block.split("\n  }\n").next().unwrap())
        .find(|block| block.contains(&format!("name: \"{table}\"")))
        .unwrap()
        .to_owned();
    let shape_dims: Vec<usize> = shape
        .lines()
        .filter_map(|line| {
            line.trim()
                .strip_prefix("dim_value: ")
                .map(|value| value.parse().unwrap())
        })
        .collect();
    assert_eq!(
        shape_dims, dims,
        "position value_info must match original physical table"
    );
    graph.replacen(
        &shape,
        &shape.replacen(
            &format!("dim_value: {}", dims[0]),
            &format!("dim_value: {capacity}"),
            1,
        ),
        1,
    )
}
