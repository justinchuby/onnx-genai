# Muse workflow benchmark

`muse_workflow_h200.json` is the shared workload for a paired native and
metadata-workflow benchmark of the published Muse Glimmer INT4 package. Both
paths use the exact 68 token IDs in `muse_prompt_ids.json`, greedy parameters,
token budget, warmups, and steady-decode window. Passing token IDs avoids a
tokenizer adding another beginning-of-text token to the already rendered prompt.
Both runners set `ORT_ENABLE_CUDNN_FLASH_ATTENTION=0`; this matches the native
baseline and avoids comparing different GQA attention kernels.
`request_max_length` is prompt tokens plus new tokens (68 + 128 = 196);
`model_max_context` is the independent 131072-token artifact admission ceiling.
For the text-only VLM path, omit `request.image`. The runtime initializes
`request.image_present=false`, and the false branch supplies empty image features.

Run the native ORT GenAI path (archived under `docs/benchmarks/2026-08-21-mobius-workflow-conformance/`):

```bash
python docs/benchmarks/2026-08-21-mobius-workflow-conformance/muse/benchmark_native.py \
  --model artifacts/muse-int4-package \
  --output artifacts/muse-int4-package/native-benchmark.json
```

Run the ONNX GenAI workflow path with the `profile_native` binary built from
the runtime revision named in the JSON config. Pass `--runtime-repo` when that
revision is checked out in a different worktree:

```bash
python docs/benchmarks/2026-08-21-mobius-workflow-conformance/muse/benchmark_workflow.py \
  --model artifacts/muse-int4-package \
  --runner path/to/profile_native \
  --runtime-repo path/to/onnx-genai \
  --output artifacts/muse-int4-package/workflow-benchmark.json
```

The workflow runner must support `--pipeline --backend ort --ep cuda`,
`--prompt-ids`, and an optional `--image` request binding. The text-only workload
intentionally leaves the image unset so results remain comparable to the
published 61.76 tok/s baseline.

Compare generic workflow-conformance records (carrying the `identity` schema expected by `workflow_performance.py`; note that the dated `benchmark_native.py`/`benchmark_workflow.py` runners above emit the older Muse runner JSON format rather than `identity` records):

```bash
python docs/benchmarks/2026-08-21-mobius-workflow-conformance/compare_workflow_performance.py \
  --native path/to/native-conformance-record.json \
  --workflow path/to/workflow-conformance-record.json
```
