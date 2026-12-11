use onnx_runtime_optimizer::quantized_matmul::AffineMatMulFusion;

#[test]
fn downstream_affine_matmul_fusion_struct_literal_still_compiles() {
    let _ = AffineMatMulFusion {
        single_row_only: false,
        max_columns: usize::MAX,
        gguf_layout: |_| None,
    };
}
