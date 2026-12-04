# Channel XML in realtime profiles

`package.tool_protocol: {identity: channel-xml, version: v1}` selects the canonical analysis/final/tools parser. A realtime profile additionally declares `text_framing` and `inputs.token_mask`. These are package metadata, not client request fields.

- `text_framing: complete_document`: every generated response emits its actual `<|im_start|>assistant` opener followed by the analysis/final/tools channels. This supports automatic duplex responses because the parser does not invent an assistant prefill.
- `text_framing: response_prompt`: the exact rendered `response_start` prompt is tokenized, forwarded to the native workflow and used to seed the same parser. It must be the assistant-channel prefill, not an inferred suffix. Automatic duplex mode is rejected because it has no response_start prompt.

The native workflow must apply its declared boolean `token_mask` before token selection and emit at most one generated text token per quantum, as required by the existing realtime constrained-selection ABI. The Engine's logical constraint uses the same canonical transition and offered parameter catalog before native selection. Publication advances that transition with the actual decoder output and admits every argument prefix before emitting events. A higher-logit schema-invalid argument token cannot become an external tool call.

Only the final channel becomes realtime text output. Analysis remains internal. The tools channel produces ordinary realtime function-call items, preserves model call IDs and streams admitted JSON argument fragments. XML-looking text in the final channel remains text. Execution of tools belongs to the external harness.

A cancelled or token-limited response may retain already published provisional fragments, but an unfinished call never becomes an admitted completed call. Later responses create fresh channel state. Invalid session tool updates preserve the previous admitted definitions. Byte limits, native parser limits and cancellation retain their separate roles; this does not promise a total process memory or CPU ceiling.
