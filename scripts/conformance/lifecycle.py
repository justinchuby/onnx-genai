"""Run the public C ABI from Python, including delayed finalization."""

import ctypes as ffi
import gc
import os
from pathlib import Path
import sys
import weakref


def main(library: str) -> None:
    api = ffi.CDLL(str(Path(library).resolve()))
    pointer = ffi.c_void_p
    api.oge_engine_load.argtypes = [ffi.c_char_p]
    api.oge_engine_load.restype = pointer
    api.oge_engine_generate.argtypes = [pointer, ffi.c_char_p, ffi.c_size_t]
    # Preserve the original allocation for oge_string_free.
    api.oge_engine_generate.restype = pointer
    api.oge_last_error.argtypes = []
    api.oge_last_error.restype = ffi.c_char_p
    for release in (api.oge_engine_free, api.oge_string_free):
        release.argtypes = [pointer]
        release.restype = None

    class Engine:
        def __init__(self, path: Path):
            self.handle = api.oge_engine_load(os.fsencode(path))
            if not self.handle:
                raise RuntimeError(api.oge_last_error())
            self.close = weakref.finalize(self, api.oge_engine_free, self.handle)

    fixture = Path("tests/fixtures/tiny-llm")
    for explicit in (True, False, True, False):
        try:
            Engine(fixture / "missing")
        except RuntimeError as error:
            assert error.args[0]
        else:
            raise AssertionError("missing model accepted")
        engine = Engine(fixture)
        assert not api.oge_engine_generate(engine.handle, None, 1)
        assert api.oge_last_error()
        result = api.oge_engine_generate(engine.handle, b"a", 2)
        assert result, api.oge_last_error()
        try:
            finalizer = engine.close
            if explicit:
                finalizer()
            del engine
            gc.collect()
            assert not finalizer.alive
            ffi.string_at(result).decode("utf-8")
        finally:
            api.oge_string_free(result)


if __name__ == "__main__":
    if os.name == "nt":
        # CPython's default Windows stack can be too small for debug builds.
        import threading
        from concurrent.futures import ThreadPoolExecutor

        threading.stack_size(16 * 1024 * 1024)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(main, sys.argv[1]).result()
    else:
        main(sys.argv[1])
