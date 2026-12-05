# Qwen4 mixed original-storage reference

This is a synthetic two-block H256/streams4 text model, separate from the tiny F32 reference. Its original2674080-byte GGUF contains GGML0 F32,8 Q8_0,12 Q4_K,20 IQ4_NL and30 BF16. Expert banks use real144-byte Q4_K blocks, the PLE table real18-byte IQ4_NL blocks, and affine matrices real34-byte Q8_0 blocks. Original encoded payloads define the authored weights. They are not a conversion of another checkpoint. Activations and canonical state remain F32, with exact I64 raw token history.

Source SHA-256: `cd8191940c100a8515f78d91569cce8f34df23ca6f28cbc9492d4e420a17df58`. Expected JSON SHA-256: `d0e9459df7afdd560b4ccf0a4803b9b46cb35c4d8eb2e891962810f4eca2f767`. Driver SHA-256: `bea6b29c3f8a69e57769a1dbe044e0af446c6d85e4708bfac4ffba2316f42660`.

Actual Native whole7 and cached chunks2/1/2/2 were compared directly against independently dequantized original bytes using Python GGUF and NumPy. All50 complete logits,hidden and eight-state arrays passed: exact output/shape/dtype inventory, exact I64, finite F32 within `2e-4*(1+abs(expected))`. All9 wrong-math controls distinguish final or local reference arrays at the same tolerance. Reference diagnostics are not Native intermediate proof. Receipt binds Native export, source, driver, frozen equation helper and independent decoder hashes.

Two public Native Engine tests separately exercise the same source constructor through its real embedded seven-token BPE/template: readonly/no-Disk, whole/chunk/cached probe, after-forward cancellation, owner isolation and healthy text retry. This tiny vocabulary is not the public248k tokenizer. Existing F32 fixture/oracle/golden bytes are unchanged.

Reproduce by setting `NXRT_QWEN4_MIXED_ORACLE_EXPORT_DIR=/absolute/unused/native` for Cargo target `qwen4exp_mixed_native`, then running `../qwen4_mixed_reference.py --gguf /absolute/unused/native/synthetic-qwen4exp-mixed.gguf --native /absolute/unused/native/native.json --out /absolute/unused/reference`. Ordinary Cargo tests also compare committed independent arrays and exact original source bytes.

This fixture has equal QSA/index/rotary widths32 and GDN width8. Unequal attention/index/partial-RoPE geometry, full40-block public weights, vision,MTP,padding/packing and GPU remain separate acceptance work. CPU synthetic mixed-storage evidence does not close the full GGUF/llama.cpp goal.
