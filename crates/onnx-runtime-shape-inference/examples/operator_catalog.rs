//! Print the actual registry for the exact sorted catalog pin in op_rules.rs.
//! Run `cargo run -p onnx-runtime-shape-inference --example operator_catalog`.
fn main() {
    let registry = onnx_runtime_shape_inference::InferenceRegistry::default_registry();
    println!(
        "// operators: {}; entries: {}",
        registry.operator_count(),
        registry.entry_count()
    );
    println!("const PINNED_CATALOG: &[(&str, &str, u64)] = &[");
    for (domain, op, version) in registry.operator_versions() {
        println!("    ({domain:?}, {op:?}, {version}),");
    }
    println!("];");
}
