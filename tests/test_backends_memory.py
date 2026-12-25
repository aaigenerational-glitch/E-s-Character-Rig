"""Audit C8: one memory-frugal ORT session config for all models.

The frugal options (arena off, mem-pattern off, sequential) were
copy-pasted at the three session sites -- BiRefNet matte, face
detector, trained segment model -- and none capped ORT's thread
pool, so each thread's activation buffers ate the RAM the
heavy-split gate is waiting for.  These tests pin the shared
helper and the thread-count rules with a stubbed onnxruntime, so
no model (and no onnxruntime import) is needed.
"""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit.backends import frugal_session_options, ort_thread_count


def _stub_ort():
    ort = types.SimpleNamespace()
    ort.ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL="seq")
    ort.SessionOptions = lambda: types.SimpleNamespace()
    return ort


def test_thread_count_defaults_to_at_most_two():
    assert ort_thread_count(env={}, cpu_count=4) == 2
    assert ort_thread_count(env={}, cpu_count=16) == 2
    assert ort_thread_count(env={}, cpu_count=1) == 1


def test_thread_count_env_override_and_clamp():
    env = {"AMVCHARSPLIT_ORT_THREADS": "3"}
    assert ort_thread_count(env=env, cpu_count=4) == 3
    env = {"AMVCHARSPLIT_ORT_THREADS": " 1 "}
    assert ort_thread_count(env=env, cpu_count=4) == 1
    # A typo cannot request a pool bigger than the machine.
    env = {"AMVCHARSPLIT_ORT_THREADS": "999"}
    assert ort_thread_count(env=env, cpu_count=4) == 4


def test_thread_count_invalid_falls_back_to_default():
    for raw in ("", "many", "2.5", "0", "-3"):
        env = {"AMVCHARSPLIT_ORT_THREADS": raw}
        assert ort_thread_count(env=env, cpu_count=4) == 2, raw


def test_frugal_options_bound_arena_and_threads(monkeypatch):
    monkeypatch.delenv("AMVCHARSPLIT_ORT_THREADS", raising=False)
    opts = frugal_session_options(_stub_ort())
    assert opts.enable_cpu_mem_arena is False
    assert opts.enable_mem_pattern is False
    assert opts.execution_mode == "seq"
    assert 1 <= opts.intra_op_num_threads <= 2
    assert opts.inter_op_num_threads == 1


def test_frugal_options_honour_env_override(monkeypatch):
    monkeypatch.setenv("AMVCHARSPLIT_ORT_THREADS", "1")
    opts = frugal_session_options(_stub_ort())
    assert opts.intra_op_num_threads == 1


def test_no_session_site_builds_its_own_options():
    # The defect pattern: a site hand-rolling SessionOptions again
    # would silently lose the thread cap.  Only backends.py may.
    root = os.path.join(os.path.dirname(__file__), "..", "amvcharsplit")
    for name in os.listdir(root):
        if not name.endswith(".py") or name == "backends.py":
            continue
        with open(os.path.join(root, name)) as f:
            assert "SessionOptions(" not in f.read(), name


def test_unusable_matte_evidence_named_not_certified():
    # Mirror of the stored-output judges: a NaN model output flowed
    # through clip() into an all-NaN matte (foreground read empty,
    # no named cause), scalar/1-D/3-channel/batch outputs were
    # silently first-picked, gray/RGBA/empty/bool/list frames
    # crashed in cv2/broadcasting, a uint8 0-255 frame normalised
    # to garbage the model still answered, a float cpu_count
    # clamped to a float thread count, a string cpu_count / env
    # crashed, "3_0" read as 30 threads, quality="false" selected
    # the 1024px model, and a short/bool/zero input shape
    # IndexErrored or became the resize target.
    import numpy as np
    import pytest

    from amvcharsplit.backends import (
        BiRefNetOnnx, _input_size, _onnx_session, _prep)

    def model(out):
        m = BiRefNetOnnx.__new__(BiRefNetOnnx)
        m.size = (4, 4)
        m.in_name = "x"
        m.sess = types.SimpleNamespace(run=lambda n, f: [out])
        return m

    frame = np.zeros((8, 6, 3), dtype=np.float32)
    good = np.full((1, 1, 4, 4), 0.25, dtype=np.float32)
    assert model(good).alpha(frame).shape == (8, 6)
    # 2-D / 3-D single-channel and logit outputs keep working.
    assert model(np.zeros((4, 4), np.float32)).alpha(frame).max() == 0
    assert model(np.ones((1, 4, 4), np.float32)).alpha(frame).min() == 1
    logits = model(np.full((1, 1, 4, 4), 8.0, np.float32)).alpha(frame)
    assert logits.min() > 0.99

    for bad_out in (
            np.full((1, 1, 4, 4), np.nan, np.float32),
            np.full((1, 1, 4, 4), np.inf, np.float32),
            np.zeros((1, 1, 0, 4), np.float32),
            np.float32(0.7),
            np.zeros((4,), np.float32),
            np.zeros((1, 3, 4, 4), np.float32),
            np.zeros((2, 1, 4, 4), np.float32),
            np.ones((1, 1, 4, 4), bool),
            np.array([["a"]]),
            [[True]]):
        with pytest.raises(ValueError):
            model(bad_out).alpha(frame)
    for outputs in ([], None, "x"):
        m = model(good)
        m.sess = types.SimpleNamespace(run=lambda n, f: outputs)
        with pytest.raises(RuntimeError):
            m.alpha(frame)

    for bad_frame in (
            np.zeros((8, 6), np.float32),
            np.zeros((8, 6, 4), np.float32),
            np.zeros((0, 6, 3), np.float32),
            np.full((8, 6, 3), 255, np.float32),
            np.full((8, 6, 3), np.nan, np.float32),
            np.ones((8, 6, 3), bool),
            [[[0.0, 0.0, 0.0]]]):
        with pytest.raises(ValueError):
            model(good).alpha(bad_frame)
    for bad_size in ((0, 4), (-1, 4), (4,), (4, 4, 4), (True, 4),
                     (4.0, 4), "44", None):
        with pytest.raises(ValueError):
            _prep(frame, bad_size)

    # Thread evidence degrades to the safe default, never crashes
    # and never hands ORT a non-integer pool.
    assert ort_thread_count(env={}, cpu_count=2.5) in (1, 2)
    assert isinstance(
        ort_thread_count(
            env={"AMVCHARSPLIT_ORT_THREADS": "999"}, cpu_count=2.5), int)
    assert ort_thread_count(env="x", cpu_count=4) == 2
    assert ort_thread_count(env=[], cpu_count="4") in (1, 2)
    for raw in ("3_0", "٣", b"1", 3.0, True, "9" * 5000):
        assert ort_thread_count(
            env={"AMVCHARSPLIT_ORT_THREADS": raw}, cpu_count=64) == 2, raw

    with pytest.raises(ValueError):
        BiRefNetOnnx(quality="false")
    for repo, filename in ((None, None), ("", None), (123, None),
                           ("a/b", ""), ("a/b", 123)):
        with pytest.raises(ValueError):
            _onnx_session(repo, filename)

    assert _input_size((1, 3, 512, 512)) == (512, 512)
    assert _input_size((1, 3, "h", None)) == (1024, 1024)
    assert _input_size([1, 3, -1, 512]) == (1024, 512)
    for bad_shape in ((3, 512, 512), (), "shape", (1, 3, True, 512),
                      (1, 3, 0, 512), (1, 3, -5, 512),
                      (1, 3, 512.0, 512)):
        with pytest.raises(ValueError):
            _input_size(bad_shape)
