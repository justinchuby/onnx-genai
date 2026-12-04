//! Print the actual standalone CPU registry for explicit inventory review.
use onnx_runtime_ep_cpu::kernels::build_cpu_registry;

fn main() {
    let registry = build_cpu_registry().unwrap();
    let mut keys = registry.keys().collect::<Vec<_>>();
    keys.sort_by(|a, b| {
        (&a.domain, &a.op_type, a.since_version).cmp(&(&b.domain, &b.op_type, b.since_version))
    });
    println!("entries\t{}", keys.len());
    for key in keys {
        println!("{}\t{}\t{}", key.domain, key.op_type, key.since_version);
    }
}
