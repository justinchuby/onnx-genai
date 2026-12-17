# Synthetic GGUF byte-BPE vocabulary

`byte-bpe.gguf` contains no tensor payload. Its 256 byte alphabet entries use
byte values as IDs; `he`, `hel`, `hell`, `hello` are IDs 256–259 and follow the
four declared merges. `<bos>` and `<eos>` are control IDs 260 and 261. The
explicit algorithm/profile is `gpt2`/`gpt-2`; automatic BOS/EOS and cleanup are
disabled. Model dimensions describe this vocabulary-only test fixture.

Expected token IDs were actually produced by official llama.cpp b12887
(`e89795bf78b5642f851d208c18e80de01eabbc3a`) `llama-tokenize`, using
`--no-bos --no-escape --ids` on these exact bytes. Inputs cover ASCII merges,
Unicode/whitespace and parsed control tokens. This fixture is a tokenizer oracle;
it is not a Native GGUF executable model or an all-profile parity claim.

The four byte-bpe-{profile}.gguf fixtures and byte-bpe-profiles.json contain 24 actual b12887 reference cases (six per profile). They additionally include a vocabulary word without merge rules to exercise ignore_merges, and numeric merges to distinguish digit segmentation. All explicitly disable BOS/EOS and cleanup. Default cleanup is tested separately against the pinned source contract.

Expanded coverage uses 46 declared upstream profile identifiers and seven inputs each (322 official llama-tokenize executions). The expanded-* fixtures differ only in their explicit tokenizer.ggml.pre field. decode-* fixtures omit the cleanup declaration and have 70 expected results from the official b12887 llama_detokenize C API (seven profiles, five token sequences, with and without special-token rendering). mark-merge-* adds explicit byte merges spanning combining marks and prefix spaces, with eight further official reference executions. JSON files retain the exact reference inputs, token IDs, and complete decoded text. No model weights are involved in these vocabulary-only references.
