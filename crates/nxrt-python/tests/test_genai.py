"""Actual nxrt.genai behavior; build/install nxrt before running this module."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import threading

import pytest

from nxrt.genai import Engine, GenerateResult

FIXTURE = Path(__file__).resolve().parents[3] / "tests/fixtures/tiny-llm"


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.delenv("ONNX_GENAI_BACKEND", raising=False)
    monkeypatch.setenv("ONNX_GENAI_EP", "cpu")
    missing = str(tmp_path / "absent-reference")
    for name in ("NXRT_ORT_LIB_DIR", "ONNX_GENAI_ORT_LIB", "ONNX_GENAI_ORT_LIB_DIR", "ORT_DYLIB_PATH"):
        monkeypatch.setenv(name, missing)
    return Engine.from_dir(FIXTURE)


def test_default_and_explicit_greedy_return_owned_results(engine):
    implicit = engine.generate("hi", max_tokens=2)
    explicit = engine.generate("hi", max_tokens=2, temperature=0)
    assert isinstance(implicit, GenerateResult)
    assert implicit.token_ids == explicit.token_ids
    assert len(implicit.token_ids) == 2
    text, ids = implicit.text, implicit.token_ids
    del implicit
    assert isinstance(text, str) and len(ids) == 2


def test_seeded_sampling_and_streaming_use_the_same_explicit_options(engine):
    args = dict(max_tokens=2, temperature=0.7, top_p=0.9, top_k=3, seed=42)
    expected = engine.generate("hi", **args)
    observed = []
    actual = engine.generate_stream("hi", lambda text, token_id, finish: observed.append((text, token_id, finish)), **args)
    assert actual.token_ids == expected.token_ids
    assert actual.text == expected.text
    assert observed and all(isinstance(text, str) and isinstance(token, int) for text, token, _ in observed)


@pytest.mark.parametrize("kwargs,field", [
    ({"max_tokens": 0}, "max_tokens"),
    ({"temperature": -1}, "temperature"),
    ({"temperature": math.nan}, "temperature"),
    ({"temperature": math.inf}, "temperature"),
    ({"top_p": -0.1}, "top_p"),
    ({"top_p": 1.1}, "top_p"),
    ({"top_p": math.nan}, "top_p"),
])
def test_invalid_options_leave_engine_usable(engine, kwargs, field):
    with pytest.raises(ValueError, match=field):
        engine.generate("hi", **kwargs)
    assert len(engine.generate("hi", max_tokens=2).token_ids) == 2


def test_empty_prompt_and_invalid_callback_are_actionable(engine):
    with pytest.raises(ValueError, match="prompt"):
        engine.generate("")
    with pytest.raises(TypeError, match="callback must be callable"):
        engine.generate_stream("hi", None)
    assert len(engine.generate("hi", max_tokens=2).token_ids) == 2


def test_streaming_callback_error_is_preserved_and_owner_recovers(engine):
    class CallbackFailure(Exception):
        pass

    def fail(*_):
        raise CallbackFailure("original callback failure")

    with pytest.raises(CallbackFailure, match="original callback failure"):
        engine.generate_stream("hi", fail, max_tokens=2)
    assert len(engine.generate("hi", max_tokens=2).token_ids) == 2


def test_callback_reentry_fails_fast_instead_of_deadlocking(engine):
    errors = []

    def callback(*_):
        with pytest.raises(RuntimeError, match="engine is in use") as error:
            engine.tokenize("hello")
        errors.append(str(error.value))

    engine.generate_stream("hi", callback, max_tokens=2)
    assert errors


def test_detached_generation_allows_other_python_thread_and_rejects_contention(engine):
    entered, release = threading.Event(), threading.Event()

    def callback(*_):
        entered.set()
        assert release.wait(timeout=10), "caller held the GIL or callback never released"

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(engine.generate_stream, "hi", callback, max_tokens=2)
        try:
            assert entered.wait(timeout=10), "stream worker did not acquire the GIL"
            with pytest.raises(RuntimeError, match="engine is in use"):
                engine.generate("hi", max_tokens=2)
        finally:
            release.set()
        assert len(pending.result(timeout=30).token_ids) == 2
    assert engine.tokenize("hello")


def test_model_directory_validation_preserves_pathlike_and_refuses_objects(tmp_path):
    with pytest.raises(TypeError, match="filesystem path"):
        Engine.from_dir(object())
    with pytest.raises(FileNotFoundError, match="model directory not found"):
        Engine.from_dir(tmp_path / "missing")
    file = tmp_path / "model.onnx"
    file.write_bytes(b"not a directory")
    with pytest.raises(ValueError, match="not a directory"):
        Engine.from_dir(file)
    with pytest.raises(ValueError, match="page_size"):
        Engine.from_dir(FIXTURE, page_size=0)
