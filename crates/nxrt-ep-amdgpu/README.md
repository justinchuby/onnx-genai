# Native AMD GPU execution provider

This Linux bring-up ports the HIP device and MIGraphX GPU execution path from
[AMD's ONNX Runtime plugin](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/tree/b2782b98472dc1c01a68eefd4b61832146239eeb)
to the native `nxrt_ep_api::ExecutionProvider` contract. The upstream MIT
notice is in [`LICENSE.upstream`](LICENSE.upstream).

The provider explicitly targets MIGraphX on Linux. It does not import the
upstream umbrella provider's model-name routing or DirectML default for gfx9.
Like the upstream MIGraphX path, it disables automatic host transfers, binds
device inputs and the caller's device output, and executes on an explicit
HIP stream. Calls currently synchronize before returning.

The admitted surface includes contiguous, concrete, rank-2 FP32 ONNX opset-29
`MatMul`, verified portable `pkg.gguf::MulMat` with Q8_0, Q5_0, Q4_K or
Q6_K weights and FP32 compute, and `pkg.gguf::GetRows` with Q8_0 or Q5_0
weights and FP32 output.
The packed kernels use HIPRTC and read original GGUF blocks from device
memory. Axis-zero GetRows accepts INT32 or INT64 IDs and writes FP32 rows;
only its index validation flag needs a host round trip with resident inputs.
`PreparedDeviceInvocation::upload_input`
can upload a runtime weight input once for repeated resident invocations.
The symbolic Device profile also supports causal FP32 Attention with rank-3
Q/K/V, explicit rank-4 past K/V, no mask, and distinct Y and present K/V
outputs. Causal masking adds a bias to every computed score; a masked
positive infinity or NaN is not replaced with negative infinity.
Each call validates the logical present length against past plus
current length. Present K/V can be fed back as resident inputs; the kernel
does not alias or update the cache in place and is not graph-captured.
Final-axis FP32 `RMSNormalization` accepts a matching vector scale and
symbolic leading dimensions without staging its intermediate to host memory.
FP32 `Add` accepts equal-shape contiguous tensors with shared symbolic
extents; broadcasting is not admitted.
The strict dynamic AMD Device plugin can fuse a closed opset-29 rotary phase
into one HIP dispatch when both cosine and sine are used. It accepts rank-2
INT64 positions with symbolic batch/sequence and a dense FP32 frequency
vector, and writes distinct FP32 cosine and sine buffers. The rewrite proves
the final-axis Unsqueeze from bound immutable axes at compilation without
reading device metadata or requiring the axes at execution. The complete
partition retains the original device frequency initializer. Direct provider
sessions do not perform this rewrite. The separate opset-29 `RotaryEmbedding`
kernel accepts dense rank-3 FP32 activations and matching preindexed
cosine/sine on device, with interleaved or split-half channels and a full or
partial rotary width. It does not gather phase rows from `position_ids`.
Strict Device invocations require nonempty outputs; use positive batch and
sequence extents with the plugin.
For equal dense FP32 tensors, the strict Device plugin can fuse a default
alpha `Swish` consumed only by an equal-shape `Mul`. The resulting SwiGLU
gate keeps the rounded Swish result before the final multiplication.
The strict Device plugin also fuses equal-shape FP32 Add into final-axis
RMSNormalization when both results are observed. It writes the rounded
residual and the normalized tensor to independent device outputs.
For a complete strict Device partition, immutable graph initializers are
uploaded into provider-owned storage at compilation and are not invocation
inputs. This works for FP32 MatMul and verified packed projections without
requantizing or expanding the packed weights.
This is not a general GGUF, multimodal, or serving backend. Use
`AmdGpuExecutionProvider::load` with the trusted ROCm `lib` directory and a
visible GPU ordinal; neither ROCm nor a GPU is needed to compile this crate.
Applications load it via the [AMD GPU plugin](../../docs/architecture/EP_PLUGIN_ABI.md#runtime-discovery-for-the-amd-gpu-plugin).

On a Linux host with HIP and MIGraphX under `/opt/rocm`, run the explicit
hardware test under the shared host queue:

```sh
tq run cargo test -p nxrt-ep-amdgpu --test migraphx_gpu -- --ignored
```
