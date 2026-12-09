### Summary

Keep fixed, whole-replacement Native state in the actual plugin's device storage between forwards. Add an explicit opaque tensor capability and Session bindings, separate from dense shared-memory tensors.

### Motivation

Hybrid recurrent decoders return sizeable convolution and recurrent state on every token. The MLX Native path currently exports that state to Host tensors and imports it again on the next step. Retaining its actual device value removes this boundary without changing append-only KV or treating an opaque identifier as Host memory.

### Decisions made

- Discover storage from the compiled artifact's pinned plugin image and registration; admit only ports whose actual producer and every consumer belong to that plugin, including lexical captures. Keep each Session's allocator domain distinct.
- Write each present into a fresh owner. Validate the completed value and all Host outputs before committing Native state. Failed candidates are discarded; the previous state remains intact.
- Retain real allocation, resource scope, completion and library lifetimes. Preserve execution-thread affinity and allow cross-thread destruction. Add no per-tensor payload credit.
- Export explicitly for public Host snapshots. Private rollback keeps immutable value versions. Keep ordinary CPU execution and dynamic/append state on their existing paths.

### Examples or additional notes

`NativeDecodeSession::enable_plugin_replacement_state()` returns the number of certified replacement ports. The checkpoint probe's `--plugin-retained-state` option rejects zero eligible ports and records the selected count. This is explicit while backend execution-thread ownership remains a requirement.

Local validation covers default Native CPU behavior, opaque metadata and ownership, actual resource-enabled MLX state, mixed Host/device output failure, foreign Session rejection, immutable rollback, snapshot, restore and reset. Full-checkpoint performance results will be added after the matched experiment completes.

----

- [ ] Check this box if a human author has reviewed the PR (optional)
