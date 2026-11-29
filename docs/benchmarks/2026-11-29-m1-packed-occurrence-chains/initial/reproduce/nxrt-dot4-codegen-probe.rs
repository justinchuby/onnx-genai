#[path = "/tmp/nxrt-control-flow-weight-sharing/crates/onnx-runtime-ep-cpu/src/kernels/ordered_dot.rs"]
mod ordered_dot;

#[unsafe(no_mangle)]
pub fn nxrt_ordered_four_probe(
    weights: &[f32], inputs: [&[f32]; 4], offset: usize, width: usize, initial: [f32; 4],
) -> [f32; 4] {
    let weights = &weights[..width];
    let inputs = inputs.map(|row| &row[offset..offset + width]);
    ordered_dot::four_rows(weights, inputs, initial)
}
