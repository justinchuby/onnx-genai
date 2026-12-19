# nxrt

[![PyPI: nxrt](https://img.shields.io/pypi/v/nxrt?include_prereleases=true&label=PyPI%20nxrt)](https://pypi.org/project/nxrt/)
[![PyPI: nxrt-server](https://img.shields.io/pypi/v/nxrt-server?include_prereleases=true&label=PyPI%20nxrt-server)](https://pypi.org/project/nxrt-server/)

NXRT is the neXt RunTime

**An end-to-end inference stack in Rust, from model import to serving.**

nxrt brings model preparation, ONNX graph execution, workflow orchestration,
and deployment into one stack. Run a single ONNX graph directly or compose
multiple models with typed inputs, outputs, and state. The same runtime supports
workloads such as embeddings, speech recognition, and generative AI through
CPU, CUDA, and plugin execution providers.

The `nxrt` package provides Python bindings; `nxrt-server` installs the `nxrt`
CLI and HTTP server. The badges show versions published on PyPI, not the
version on `main`. Rust runtime crates use `nxrt` and `nxrt-*`; standalone ONNX
tooling uses `onnx-*`.

> **Pre-release:** APIs and model contracts are evolving. Support depends on
> the model's operators, metadata, data types, and selected execution provider.
> See the capability and compatibility documents below for specific limits.

## What you can do

- **Run models locally.** Execute an ONNX graph through a native session,
  import supported PyTorch or GGUF models, or use a prepared model package.
- **Serve applications.** Use OpenAI-compatible HTTP endpoints, streaming,
  tool calling, structured output, and persistent sessions. An embedded
  Llama Chat frontend provides browser chat.
- **Compose model workflows.** Metadata binds components and declares control
  flow, state, and semantic inputs and outputs for text, vision, audio, and
  image-generation workflows.
- **Control generation.** Use sampling, JSON Schema/regex/grammar constraints,
  prefix reuse, and speculative decoding where the model contract supports it.
- **Extend execution.** Implement execution providers and graph fusions against
  the runtime's IR and plugin interfaces, with explicit capability checks.

The native backend is the default. ONNX Runtime is an optional reference
backend, rather than a requirement for native inference.

## Quick start

### Install

On CPython 3.10+, install the CLI and HTTP server if PyPI has a
[wheel for your platform](https://pypi.org/project/nxrt-server/#files):

```bash
python -m pip install --pre nxrt-server
nxrt version
```

If there is no wheel for your platform, build from source using the repository's
pinned Rust toolchain. Native dependencies and binding generation may need
a C compiler and libclang. The CPU EP uses Rust for
[`RegexFullMatch`](docs/architecture/STRING_TENSOR_RUNTIME.md) and requires no C++ compiler of its own.
Drift and C++ conformance tools use C++20.

```bash
git clone --recurse-submodules https://github.com/justinchuby/nxrt.git
cd nxrt
cargo build --release --locked -p nxrt-cli --bin nxrt
./target/release/nxrt version
```

The default CLI build enables native CPU execution. Native CUDA requires the
`native-cuda` build feature and its build prerequisites; installing an ORT CUDA
extra does not enable nxrt's CUDA kernels. See [build features](docs/build-features.md).

For Python inference, eager operations, and local generation, install `nxrt`:

```bash
python -m pip install --pre nxrt
```

For example, generate text from a local model package:

```python
from nxrt.genai import Engine
engine = Engine.from_dir("path/to/model_dir")
print(engine.generate("Hello", max_tokens=64).text)
```

See the [Python bindings guide](crates/nxrt-python/README.md) for more examples.

### Choose a model

Use a local model package containing its artifacts, tokenizer, and inference
metadata. Metadata describes the workflow and port roles; a model name alone
does not establish compatibility.

- [Model packages](docs/genai/MODEL_PACKAGE.md): package layout and loading.
- [Inference metadata](docs/genai/INFERENCE_METADATA_DECISIONS.md): the execution contract.
- [Examples](examples/README.md): package and workflow examples.
- [Bare GGUF import](docs/BARE_GGUF_IMPORT.md): supported direct-import behavior
  and limitations. This path currently targets native CPU execution.

The commands below use `./models/my-model` as a placeholder for a compatible
local package. It is not a Hugging Face repository ID.

### Generate text

```bash
nxrt show ./models/my-model
nxrt generate ./models/my-model \
  --max-new-tokens 128 --temperature 0 --stream \
  "Explain how a hash table works."
```

The CLI applies the package's chat template. `--temperature 0` selects greedy
generation; a positive temperature enables sampling. Generated text goes to
stdout and diagnostics go to stderr.

Use `--cpu-cores 8` to limit native CPU decode workers on a shared machine.
This controls decode workers, not the entire process's CPU usage.

### Start browser chat and the API

```bash
nxrt serve ./models/my-model \
  --model-id local-model --addr 127.0.0.1:8080
```

Open **http://127.0.0.1:8080/** for the embedded chat UI. No Node.js installation
or frontend build is required at runtime.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-model",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128,
    "stream": false
  }'
```

Clients can use `http://127.0.0.1:8080/v1` as their base URL. API compatibility
is endpoint- and capability-specific; see the [endpoint matrix](docs/LLAMA_CPP_ENDPOINT_MATRIX.md)
and [compatibility guide](docs/LLAMA_CPP_COMPATIBILITY.md).

The server binds to loopback by default. Configure authentication with
`--api-key-file` and appropriate transport/access controls before exposing it
to other machines. Tool calls are returned to the client; the client executes
those tools.

## Models and execution

Model behavior comes from graph semantics and explicit metadata. Loading a
model does not imply that every execution provider supports every operation,
quantization format, dynamic shape, or control-flow pattern.

| Execution path | Purpose | Details |
| --- | --- | --- |
| Native CPU | Default local execution | Portable execution with architecture-specific fast paths where supported. |
| Native CUDA | nxrt GPU execution | Build with `--features native-cuda`; requires compatible NVIDIA hardware and runtime support. |
| Plugin EPs | External execution providers | Availability depends on the plugin's ABI, capabilities, and platform. |
| ONNX Runtime | Reference execution and comparison | Select `--backend ort` and install the appropriate optional reference runtime. |

For ORT reference execution, the package declares `ort` and `ort-cuda` extras.
These reference extras require Python 3.11+. They are separate from native
backend selection. See the [CLI guide](crates/nxrt-cli/README.md).

For Apple Silicon, the [MLX execution provider](https://github.com/onnxruntime/onnxruntime-ep-mlx)
is maintained in a separate repository. Its supported graph regions, capture
behavior, and limitations are provider-specific.

Images, audio, speech synthesis, and diffusion require packages that declare
the corresponding workflow and preprocessing contracts. An arbitrary text
model cannot accept those inputs simply because an endpoint exists. See
[transcription](docs/TRANSCRIPTION.md), [workflow components](docs/WORKFLOW_POLICY_COMPONENTS.md),
and [ComfyUI import](docs/genai/COMFYUI_IMPORT.md).

## How it fits together

```text
CLI / HTTP API / Rust libraries
              |
Generation, templates, constraints, scheduling
              |
Metadata-defined workflows and model components
              |
Native sessions: graph IR, optimization, EP claim/compile
              |
CPU / CUDA / plugin execution providers
```

The optional ORT backend provides a separate reference execution path.

The runtime passes graph structure to execution providers so they can claim
supported regions and apply structural fusions. Device placement and
unsupported cases follow explicit capabilities rather than model-name guesses.
State, backing storage, and asynchronous completion retain their actual owners.
Resource limits guard admission and major allocations; they do not claim a
hard process RSS ceiling.

| Area | Source |
| --- | --- |
| Graph representation, loading, optimization | `crates/nxrt-ir`, `nxrt-loader`, `nxrt-optimizer` |
| Sessions and execution providers | `crates/nxrt-session`, `nxrt-ep-*` |
| Memory and resource control | `crates/nxrt-memory`, `nxrt-memory-*` |
| Model construction | `crates/nxrt-mobius` |
| Generation and workflows | `crates/nxrt-engine`, `nxrt-metadata` |
| KV storage and scheduling | `crates/nxrt-kv`, `nxrt-scheduler` |
| [Rust serving API](docs/RUST_SERVING.md) | `nxrt-serving`, `nxrt` with feature `serving` |
| CLI and HTTP serving | `crates/nxrt-cli`, `nxrt-server` |

## Documentation and development

Build a [custom Rust server](docs/RUST_SERVING.md) with the same generation and continuous batching APIs as `nxrt-server`.

Start with the [documentation index](docs/README.md). Design documents can
include proposed work; use implementation notes, tests, and dated validation
records to establish what a particular revision supports.

- [Runtime architecture](docs/architecture/ORT2.md) and [GenAI design](docs/architecture/DESIGN.md).
- [Crate boundaries and inventory](docs/architecture/CRATE_BOUNDARIES.md).
- [Execution-provider conformance](docs/execution/EP_CONFORMANCE.md) and [claim diagnostics](docs/execution/EP_CLAIM_DIAGNOSTICS.md).
- [Resource-limit principles](docs/architecture/RESOURCE_LIMITS.md) and [memory architecture](docs/memory/MEMORY_ARCHITECTURE.md).
- [Quantization and MoE](docs/quantization/MOE_SUPPORT.md).
- [Examples and fixtures](examples/README.md).

Contributors and AI agents must read [RULES.md](RULES.md). Changes should
include relevant validation; performance results need a stated model,
hardware, backend, and measurement conditions.

For a focused runtime development check:

```bash
cargo test --locked -p nxrt-ir
cargo fmt --all -- --check
```

Use the checks appropriate to the crates and features you change. The
[CI workflow](.github/workflows/ci.yml) defines the broader platform and
configuration matrix.

## License

[MIT](LICENSE).
