# Runtime conformance

Run from the workspace root with Cargo, Bash, Clang and Python 3. CI uses
Linux x86-64 and ARM64, Apple Silicon macOS and Windows x64. On Windows
use Git Bash, the MSVC Rust toolchain, Visual Studio C++ tools and LLVM
on PATH. The C11 and C++20 drivers use the Windows CRT and Win32 handles
on Windows and pthreads elsewhere. The CPU suites use the checked-in tiny
model and explicitly disable the ORT reference backend.

```sh
bash scripts/conformance/run.sh all
bash scripts/conformance/run.sh lifecycle
bash scripts/conformance/run.sh ep
```

The lifecycle suite loads the public GenAI library from C, C++ and Python.
It checks failure followed by reuse, sampler ownership transfer, final release
on another thread, explicit close, garbage collection and strings outliving
the engine. Native single-session currently rejects custom sampling. The C
and C++ drivers check that specific rejection, destructor count and recovery
with normal generation. The Rust adapter tests exercise positive sampler
callbacks. Public Rust serving tests cover dropped streams, cancellation,
worker initialization and shutdown. The memory tests exercise concurrent
release, queue rejection, quarantine and device loss.

The EP suite runs trait versus C ABI capability and copy tests, then runs
Add, Mul and MatMul against independent FP32 oracles. It checks missing-input
recovery, A/B/A input freshness, concurrent independent sessions, and retained
outputs after session destruction. Both built-in CPU and a dynamically loaded
Native host factory must pass. The example uses CPU kernels via the public
factory macro. It does not require ORT kernel registration. The shipping ORT
CPU plugin requires ORT's kernel registry and cannot substitute for this
Native fixture.

To select a trusted Native host EP, provide an absolute library path and
provider name. All three operations must be claimed exclusively and each
optimized graph must consist of a plugin partition. A missing plugin or
fallback fails the selected test.

```sh
NXRT_CONFORMANCE_EP_LIB=/path/to/libprovider.so NXRT_CONFORMANCE_EP_NAME=provider \
  bash scripts/conformance/run.sh ep
```

For Metal on macOS supply the same variables and use `run.sh metal` to set
`MTL_DEBUG_LAYER=1`. For Linux x86-64 with a CUDA device, toolkit and
Compute Sanitizer, `bash scripts/conformance/run.sh cuda` runs the physical
CUDA integration target under memcheck. Neither hardware lane is part of
CPU acceptance. Coordinate with other users of shared devices before running.

## Sanitizers

The [workflow](../../.github/workflows/runtime-conformance.yml) runs both CPU
contracts on all four runners and Clang UBSan on Linux and macOS for relevant PRs. The scheduled and
manual jobs separate address plus leak checking from thread checking. Rust
nightly instruments the target and standard library. For the foreign drivers,
Clang supplies one sanitizer runtime to the process. See the
[Rust sanitizer guide](https://doc.rust-lang.org/unstable-book/compiler-flags/sanitizer.html)
and [Clang UBSan guide](https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html).

To check only the consumers after building the ordinary debug library, run
`SANITIZER=undefined bash scripts/conformance/foreign.sh`. Use `address` or
`thread` separately. For Rust instrumentation reproduce the workflow on
Linux. Existing Miri jobs remain independent.
