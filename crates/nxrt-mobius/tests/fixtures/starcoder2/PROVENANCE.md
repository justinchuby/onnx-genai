# StarCoder2 synthetic reference

Original two-layer H32/GQA text fixture with LayerNorm, affine biases, tanh-GELU MLP and explicit window2. This primitive source has no tokenizer. The separately authored public Engine fixture has a real embedded tokenizer/template and its own Engine acceptance.

Source SHA-256: `17ca4f351a85053a07c27649452e37485349db1cfb165ef99efe96cab1f70984`. Independent driver SHA-256: `13cff2e894fb3e7409cf693c14bd185fafedee1952b08c2956ee7c5a78d4ac3a`. Expected JSON SHA-256: `edc06ff0f961543cdd63254e7502212438f7d0deaa08addbb4d7ed03f28f31db`.

Actual Native outputs from whole prefill and chunks `[1,3,2]`, `[5]`, `[4,6]` were bound to these exact source bytes. Independent NumPy and actual Hugging Face eager CPU agreed on all24 complete logits/hidden/retained-KV arrays. Native uses finite element tolerance `0.00015*(1+abs(expected))`; shape/dtype/output inventories are exact. Removing the local mask or using RMS instead of LayerNorm produces a difference beyond this tolerance. Full KV remains retained; windowing masks reads and does not evict state.

The pinned Python Mobius default CPU F32 route emits a warning that it ignores this window. Its actual output was checked separately against full-causal values as a documented divergence control. HF/NumPy provide the windowed reference. See `receipt.json` for actual comparisons and versions.

Reproduce: run Native target `starcoder2_native` with `NXRT_STARCODER2_ORACLE_SOURCE=/absolute/fresh/source.gguf`; then run `../starcoder2_reference.py /absolute/fresh/reference --gguf /absolute/fresh/source.gguf --native /absolute/fresh/source.native.json` in the existing Python Mobius/HF environment. Ordinary Cargo execution also checks the committed golden arrays and exact original source bytes. CPU synthetic evidence does not establish a full checkpoint, GPU, CLI or arbitrary architecture support.
