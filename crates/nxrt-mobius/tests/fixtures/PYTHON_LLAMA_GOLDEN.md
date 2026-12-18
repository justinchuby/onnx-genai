# Actual Python Mobius / independent NumPy fixture

Source Mobius: Microsoft/MIT, commit
`a311ab3f00462ad49c1f57228b145c5851fe369e`.

`python_llama_f32.gguf` is the exact71936-byte file from the successful real
Python execution, not another similarly configured synthetic model:
SHA256 `f423c4b47723fa5a229508373d0bca20d13e37363a86ce744dd39166a21c0e4c`.

`python_llama_reference.py` is the exact executed oracle source, SHA256
`358f189567a472360f4fc00f922d0c6b4dcf7215bf78dec644593a85e1647128`.
It generates deterministic two-layer F32 GGUF weights (seed27391), hidden32,
query heads4, KVheads2, width8, FF48, vocab32; runs independent NumPy math and
real Python Mobius graph execution for chunks[1,7,3], [5], [2]. Head width8 is
intentional: the two opposite Q/K permutation mappings coincide at width4.

The full expected arrays are in original GGUF interleaved Q/K basis. The Python
model uses split-half basis internally; the oracle explicitly canonicalizes its
key outputs before validating. The actual Python run compared logits and every
K/V tensor at all3 steps; max observed logit absolute difference was1.43e-5.
`last_hidden_state` is independently computed NumPy data; the Python model did
not expose that output, and no Python hidden-output comparison is claimed.

`python_llama_f32_golden.json` losslessly exports the18 float32 arrays from the
successful run's `expected.npz`, SHA256
`0c0f5bfc6d4a61e261140ed9199b8e29bb085e31c598feaaec07557550ab7ec2`.
Its array dimensions, exact float values, actual model source digest, Python
source revision/hash, and actual Python numeric comparison rows are retained.

Developer reproduction, with existing Mobius Python dependencies installed:

```sh
PYTHONDONTWRITEBYTECODE=1 python tests/fixtures/python_llama_reference.py /tmp/new-python-llama-oracle
python tests/fixtures/python_llama_export.py /tmp/new-python-llama-oracle /tmp/new-python-llama-golden.json
```

This command is development-only and may use Python ORT as an independent
oracle. The Rust integration test has no Python/ORT runtime dependency, no
network download, no environment-based skip, and no ONNX graph input/cache. It
includes only the packaged local GGUF/golden and runs Native CPU direct IR.
The Rust test's actual result belongs to its revision-bound execution receipt;
packaging these successful Python data does not imply Rust passed.
