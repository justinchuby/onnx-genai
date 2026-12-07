# Original MPT authored-source validation

Combined evidence: 94 selected definitions across seven positive Mobius binaries (including one source-only proof definition), 357 independent Native/NumPy arrays: 306 Float32 and 51 exact Int32 history arrays. Two prepared family wrappers cover three MPT and eight retained Dense cases; the exact Engine and lifecycle test names are recorded in acceptance.json.

Float32 comparisons retain 0.00015*(1+abs(reference)); Int32 history uses exact shape/type/values. Actual per-cohort maxima: {"mpt-mha-position-order-no-alibi-tied": 8.344650268554688e-07, "mpt-gqa-three-head-alibi-biased-clipped": 9.5367431640625e-07, "mpt-gqa-learned-alibi-tied-zero-clip": 8.717179298400879e-07}. Source-only mapped roundtrip/cold proof and all-suite independent NumPy selfchecks preceded these Native observations. R181 remains failed after its disk guard interrupted Engine discovery. Only its eight completed source/strict/Mobius/NumPy stages are reused after exact model source/freshness/evidence checks; a single Engine test was corrected to use a persistent named session, with before/after hashes in engine-test-correction.json; format/strict checks and Engine and Session are fresh in the separately successful continuation. No unfinished R181 result is accepted.

HF/custom compatibility is unverified: zero HF comparisons. Authored F32 evidence does not establish pretrained checkpoint/tokenizer, quantized-family, GPU or performance acceptance.

The five exact independent helper files are under reference/. sources.json retains primary GitHub commit URLs and SHA256 pins; these URLs are the accessible primary-source route. Absolute producer/reader paths are original local provenance, not portable dependencies bundled here. The producer contract is copied as CONTRACT.json; the separately pinned Mobius Python GGUF reader has no public URL in these pins and is not bundled, so its availability is a reproduction limitation. To reproduce, obtain those exact primary/reader sources, verify their recorded SHA256 values and arrange the documented helper environment; the archive does not silently substitute mutable latest code.

Primary and reader provenance:
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/src/models/bloom.cpp (SHA256 5545f41f83f3ba8b5e1ec1a18d9a8decbb96658b91c1071f50af88d0f197224f)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/src/models/mpt.cpp (SHA256 ff0bc5bdd8a8f8b2c244f86475156c9938d7b47311ff2f0db0ab6d552848d8e2)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/src/models/baichuan.cpp (SHA256 5eb03b3cc936a11d447666dc547dc572bc69676f8e98a8245642caa1b43545e8)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/src/llama-model.cpp (SHA256 ce1c0d2e26052582f0a2ef0a2cdbe7f9e5a5397b46ff3ace5ae2da681ab56547)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/src/llama-graph.cpp (SHA256 6ba334466877545bb99fa90a60205afbc4f32ad91e860f258f121258111e7ebd)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/src/llama-hparams.h (SHA256 d18e3a47a09e9ec3080a7f66508ba927b2451e7a8e07389d719c6403cd367419)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/src/llama-arch.cpp (SHA256 2447b4d21c11e7f379d3d53c4042f105f9f066ab219fa9e89295e622682f347b)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/ggml/src/ggml-cpu/ops.cpp (SHA256 7df8c8fe58afd7344a20c83a77e911afb9b81ffd1bcb028ba2f68d0867c30d03)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/conversion/bloom.py (SHA256 cf17a9c8717c45121c843112dfce7a2fd2aeab060158fb6349f50397f4963c1d)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/conversion/mpt.py (SHA256 07513d08befc56233d5520714876bfcf43fdece0f8c8f934249db8dcfe2bae99)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/conversion/baichuan.py (SHA256 698f48eab3fffb30226ef8ccd69fd4544ca7cac070fb44e50e70e60d235aae1d)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/gguf-py/gguf/constants.py (SHA256 88d87ef179f3a8e154a685b9d09e0f37d82f0bc9bd6e3ae8d71cc879c197cdb7)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/gguf-py/gguf/tensor_mapping.py (SHA256 ba01f36ec29f8b07471794cd9965da9102a08e14f5674fedfcc87d99027ed500)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/include/llama.h (SHA256 c959c06ffe64453f92101420bcd152dae5874a7751232b84679bb637322580a0)
- https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/ggml/src/ggml-cpu/vec.h (SHA256 438716d27a30d8229ce6107ee0bd25741ed146fb4b7fdb8cf9e29cac03b3212a)
- /Users/justinc/Documents/GitHub/mobius/src/mobius/integrations/gguf/_reader.py (SHA256 d588abb55a98a10ece8d60a7e8c67f8bab15ff7d060a986b9fefaf2e7a83ca83)
- /private/tmp/nxrt-mpt-source-r1/CONTRACT.json (SHA256 6bb95ce95c51d4a6127d8e60eae2e846bd3fcfba631fe167d21cf6630a5a9f44)

## Updated main integration

The [latest integration](integration-main/receipt.json) repeats all 94 Mobius definitions, 357 independent Native/NumPy arrays, 15 Engine definitions and one Session definition on top of main `ee543c1f0dca43c8c9eec596ccec11587a72acca`. Fresh complete Native observations, independent comparison reports and Engine case files are retained under `integration-main/`; their original GGUF bytes equal the sources above. The disk-interrupted run retains its failure status: only seven completed stages are reused after exact source identity checks, and four remaining stages passed separately. Maximum absolute differences: {"mpt-mha-position-order-no-alibi-tied": 8.344650268554688e-07, "mpt-gqa-three-head-alibi-biased-clipped": 9.5367431640625e-07, "mpt-gqa-learned-alibi-tied-zero-clip": 8.717179298400879e-07}. The subsequent commit adds evidence only.
