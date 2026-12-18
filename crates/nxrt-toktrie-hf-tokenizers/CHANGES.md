# Maintained changes relative to toktrie_hf_tokenizers 1.9.1

- Use a distinct private workspace package identity without registry patching.
- Preserve original registry source/license archives and maintained-source hashes.
- Stage complete corresponding source into Cargo OUT_DIR for Python artifacts.

- Accept an explicitly decoded vocabulary and declared token roles so grammar byte rows do not guess special tokens or reinterpret USER_DEFINED, UNUSED, and byte-looking ordinary spellings. Malformed byte-marker spellings in the generic HF path remain literal instead of panicking.

- Keep decoded rows compact in canonical original-ID order; explicit generated projections preserve holes versus real empty tokens and generic ByteLevel/ByteFallback transformations.
- Require explicit admitted output extent for ByteTokenizerEnv/into_tok_env. Store original-ID DecodedTokenRoles separately; construct TokRxInfo only for an explicit generated projection, filtering input-only role IDs.

The shared toktrie24-bit format preflight runs before dense output projection and accepts actual recognizer prefix/EOF cell counts.

- Share the original-ID inventory contract from nxrt-metadata with the model loader, independently of the tokenizer implementation.

- Consume the loaded nxrt model program for raw grammar encoding and decoder facts. Share immutable upstream encoders and isolate prefix changes to programs that require them.
