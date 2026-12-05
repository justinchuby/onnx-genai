"""Installed nxrt acceptance: Native generation, no optional reference runtime."""
import importlib.machinery
import importlib.metadata
import importlib.util
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    fixture = Path(sys.argv[1]).resolve()
    for package in ("onnxruntime", "onnxruntime_ep_mlx"):
        if importlib.util.find_spec(package) is not None:
            raise RuntimeError(f"wheel acceptance requires no installed {package}; use a fresh venv")
    distribution = importlib.metadata.distribution("nxrt")
    specification = importlib.util.find_spec("nxrt")
    installed_files = {distribution.locate_file(path).resolve() for path in distribution.files or []}
    extensions = {
        distribution.locate_file(path).resolve()
        for path in distribution.files or []
        if any(str(path).endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES)
    }
    # Maturin may expose a RECORD-owned package __init__.py plus nxrt/nxrt.so,
    # or the extension directly. Both are installed layouts; neither permits
    # an unrelated checkout/package to satisfy the acceptance test.
    if specification is None or specification.origin is None or Path(specification.origin).resolve() not in installed_files:
        raise RuntimeError("acceptance must import nxrt from its installed wheel RECORD, not a checkout")
    if any("onnxruntime" in requirement.lower() and "extra ==" not in requirement
           for requirement in distribution.requires or []):
        raise RuntimeError("nxrt must not require an ORT runtime for Native generation")
    os.environ.pop("ONNX_GENAI_BACKEND", None)
    os.environ["ONNX_GENAI_EP"] = "cpu"
    with tempfile.TemporaryDirectory(prefix="nxrt-wheel-") as temporary:
        missing = str(Path(temporary) / "missing-reference-runtime")
        for name in ("NXRT_ORT_LIB_DIR", "ONNX_GENAI_ORT_LIB", "ONNX_GENAI_ORT_LIB_DIR", "ORT_DYLIB_PATH"):
            os.environ[name] = missing
        import nxrt
        from nxrt.genai import Engine, GenerateResult

        native_modules = [
            module for name, module in list(sys.modules.items())
            if name == "nxrt" or name.startswith("nxrt.")
            if isinstance(getattr(getattr(module, "__spec__", None), "loader", None),
                          importlib.machinery.ExtensionFileLoader)
            and getattr(module, "__file__", None)
            and Path(module.__file__).resolve() in extensions
        ]
        if not native_modules:
            raise RuntimeError("installed nxrt did not load its RECORD-owned native extension")

        if Engine.__module__ != "nxrt.genai" or GenerateResult.__module__ != "nxrt.genai":
            raise RuntimeError("generation has a single canonical nxrt.genai API")
        engine = Engine.from_dir(fixture)
        result = engine.generate("hi", max_tokens=2)
        if len(result.token_ids) != 2 or not isinstance(result.text, str):
            raise RuntimeError(f"Native generation did not return two tokens: {result}")
        with ThreadPoolExecutor(max_workers=1) as pool:
            if not pool.submit(engine.tokenize, "hello").result(timeout=30):
                raise RuntimeError("cross-Python-thread call failed to reach the Engine owner")
        streamed = []
        stream_result = engine.generate_stream(
            "hi", lambda text, token_id, finish: streamed.append((text, token_id, finish)),
            max_tokens=2, temperature=0,
        )
        if stream_result.token_ids != result.token_ids or not streamed:
            raise RuntimeError("Native streaming did not preserve greedy generation output")
        if any(name in sys.modules for name in ("onnxruntime", "onnxruntime_ep_mlx")):
            raise RuntimeError("Native binding imported an optional reference runtime package")
    print("Installed nxrt: Native generation, streaming and owner-thread calls passed without ORT/MLX.")


if __name__ == "__main__":
    main()
