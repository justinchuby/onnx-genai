# Maintained changes relative to toktrie_hf_tokenizers 1.9.1

- Use a distinct private workspace package identity without registry patching.
- Preserve original registry source/license archives and maintained-source hashes.
- Stage complete corresponding source into Cargo OUT_DIR for Python artifacts.

- Generalize the model program and tokenizer environment over the Model trait. The owned HF wrapper is consumed through into_inner; an already resolved program is retained directly. This lets scored SentencePiece models share grammar vocabulary and encoding authority without JSON reconstruction.
- Accept an explicitly decoded vocabulary and declared token roles so grammar byte rows do not guess special tokens or reinterpret USER_DEFINED, UNUSED, and byte-looking ordinary spellings. Malformed byte-marker spellings in the generic HF path remain literal instead of panicking.
