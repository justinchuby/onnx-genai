"""Check the installed native CPU wheel's library, build identity and notice.

The bundled library must match the features recorded by setup.py. A test-probe
build must not be shipped as the native wheel. This check makes no performance
comparison with historical implementations.
"""

from __future__ import annotations

import os
from pathlib import Path

import nxrt_ep_cpu
from nxrt_ep_cpu import _build

path = nxrt_ep_cpu.get_library_path()
assert os.path.exists(path), path

reported = nxrt_ep_cpu.build_features()
assert reported == _build.EXPECTED_FEATURES, (
    f"bundled cdylib reports build features {reported!r}, but this wheel was "
    f"built asking for {_build.EXPECTED_FEATURES!r}"
)
notice_path = Path(nxrt_ep_cpu.__file__).with_name("MLAS_LICENSE")
notice = notice_path.read_text(encoding="utf-8")
assert (
    "Copyright (c) Microsoft Corporation" in notice
    and "Permission is hereby granted" in notice
), (
    f"Packaged attribution notice {notice_path} is incomplete; include the complete "
    "CPU kernel MLAS_LICENSE in the wheel package data."
)
print("OK", path, f"features={reported!r}")
