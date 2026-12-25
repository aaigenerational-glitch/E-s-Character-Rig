"""Audit C9 wiring: environment / model identity in the manifest.

Cycle 5131's determinism fingerprint named model hashes and
library versions as standing gaps on every result.  These tests
pin the record that closes them: local weights hashed (cached, so
sheet views do not re-hash LaMa), Hugging Face weights identified
by their cache blob name without hashing ~940 MB of BiRefNet,
absent weights named instead of guessed, and library versions
read from package metadata without importing the libraries.
"""
import hashlib
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit.environment import (environment_record, file_record,
                                      hf_cached_record, library_versions)


def test_file_record_hashes_and_names_missing(tmp_path):
    weights = tmp_path / "segment_unet_int8.onnx"
    weights.write_bytes(b"fake-weights-v1")
    rec = file_record(str(weights))
    assert rec["status"] == "present"
    assert rec["sha256"] == hashlib.sha256(b"fake-weights-v1").hexdigest()
    assert rec["sha256_source"] == "computed"
    assert rec["bytes"] == len(b"fake-weights-v1")

    missing = file_record(str(tmp_path / "nope.onnx"))
    assert missing["status"] == "missing"
    assert missing["sha256"] is None and missing["bytes"] is None
    assert file_record(None)["status"] == "missing"

    # Cache is keyed on (path, mtime, size): same-size new weights
    # must not serve the old hash.
    weights.write_bytes(b"fake-weights-v2")
    future = time.time() + 5
    os.utime(weights, (future, future))
    assert file_record(str(weights))["sha256"] == \
        hashlib.sha256(b"fake-weights-v2").hexdigest()


def test_hf_cached_record_uses_blob_name_without_hashing(tmp_path):
    cache = tmp_path / "hub"
    repo = cache / "models--onnx-community--BiRefNet_512x512-ONNX"
    blob_hash = "a" * 64
    (repo / "blobs").mkdir(parents=True)
    # Content deliberately does NOT hash to the blob name: the
    # record must trust the cache layout, not re-hash 940 MB.
    (repo / "blobs" / blob_hash).write_bytes(b"small stand-in")
    snap = repo / "snapshots" / "snap-main" / "onnx"
    snap.mkdir(parents=True)
    os.symlink(repo / "blobs" / blob_hash, snap / "model.onnx")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("snap-main\n")
    # A second snapshot that must lose to refs/main.
    other = repo / "snapshots" / "snap-other" / "onnx"
    other.mkdir(parents=True)
    (other / "model.onnx").write_bytes(b"other weights")

    rec = hf_cached_record("onnx-community/BiRefNet_512x512-ONNX",
                           "onnx/model.onnx", str(cache))
    assert rec["status"] == "present"
    assert rec["sha256"] == blob_hash
    assert rec["sha256_source"] == "hf-cache-blob-name"
    assert rec["snapshot"] == "snap-main"
    assert rec["bytes"] == len(b"small stand-in")

    absent = hf_cached_record("deepghs/anime_face_detection",
                              "face_detect_v1.4_s/model.onnx",
                              str(cache))
    assert absent["status"] == "not-cached"
    assert absent["sha256"] is None


def test_environment_record_shape_and_honest_absences(tmp_path):
    seg = tmp_path / "segment_unet_int8.onnx"
    seg.write_bytes(b"unet")
    sidecar = tmp_path / "segment_unet_int8.onnx.json"
    sidecar.write_bytes(b'{"input_size": 192}')
    tools = tmp_path / "tools-models"
    tools.mkdir()
    (tools / "mobile_sam.pt").write_bytes(b"sam")
    # big_lama.pt deliberately absent.

    rec = environment_record(str(seg), str(sidecar),
                             hf_cache=str(tmp_path / "empty-hub"),
                             tools_models=str(tools))
    assert rec["version"] == 1
    assert rec["python"]
    models = rec["models"]
    assert models["segment_unet"]["sha256"] == \
        hashlib.sha256(b"unet").hexdigest()
    assert models["segment_unet"]["sidecar"]["status"] == "present"
    assert models["mobile_sam"]["status"] == "present"
    assert models["big_lama"]["file"] == "big-lama.pt"  # hyphen
    assert models["big_lama"]["status"] == "missing"
    assert models["big_lama"]["sha256"] is None
    assert models["birefnet_512"]["status"] == "not-cached"
    assert models["face_detector"]["status"] == "not-cached"
    # Presence is not use, and there is no seed to record: both
    # stated in the record, not left as silent absences.
    assert "presence is not use" in rec["models_note"]
    assert rec["rng"]["seed"] is None
    assert "no random number generation" in rec["rng"]["note"]

    libs = library_versions()
    assert set(libs) == {"numpy", "Pillow", "cv2", "onnxruntime",
                         "huggingface_hub", "torch"}
    # numpy/Pillow are hard dependencies of the package itself.
    assert libs["numpy"]["version"] and libs["Pillow"]["version"]
    assert rec["libraries"] == libs


def test_manifest_header_carries_environment(tmp_path):
    from amvcharsplit.split import _manifest_header
    src = tmp_path / "schoolgirl.jpg"
    src.write_bytes(b"not really a jpeg")
    header = _manifest_header(str(src))
    env = header["environment"]
    assert env["version"] == 1
    assert set(env["models"]) == {"segment_unet", "birefnet_512",
                                  "face_detector", "mobile_sam",
                                  "big_lama"}
    seg = env["models"]["segment_unet"]
    # The chosen U-Net (INT8 preferred) is named with its hash
    # when the weights ship with the package; on a machine
    # without them the absence is named, never guessed.
    assert seg["status"] in ("present", "missing")
    if seg["status"] == "present":
        assert seg["file"] in ("segment_unet_int8.onnx",
                               "segment_unet.onnx")
        assert len(seg["sha256"]) == 64


def test_unusable_inputs_are_named_not_crashing_or_certified(tmp_path):
    # Non-path types crashed file_record (float/list/dict) or
    # were named as files ("123", "True"); bytes mangled the
    # name ("hostname'"); a directory read as simply missing.
    for bad in (123, True, 1.5, ["x"], {"a": 1}):
        rec = file_record(bad)
        assert rec["status"] == "unusable" and rec["file"] is None
        assert rec["sha256"] is None
    weights = tmp_path / "w.onnx"
    weights.write_bytes(b"w")
    assert file_record(os.fsencode(weights))["file"] == "w.onnx"
    assert file_record(str(tmp_path))["status"] == "unusable"
    dangling = tmp_path / "dangling.onnx"
    os.symlink(tmp_path / "gone.onnx", dangling)
    assert file_record(str(dangling))["status"] == "unusable"

    cache = tmp_path / "hub"
    repo = cache / "models--org--model"
    snap = repo / "snapshots" / "s1"
    snap.mkdir(parents=True)
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"SECRET")
    # An absolute or ".." filename escaped the snapshot and
    # certified an arbitrary file as the cached model.
    for escape in (str(secret), "../../../../secret.bin"):
        rec = hf_cached_record("org/model", escape, str(cache))
        assert rec["status"] == "unusable" and rec["sha256"] is None
    for repo_id, filename in ((None, "m"), (123, "m"), ("", "m"),
                              ("../etc", "m"), ("org//model", "m"),
                              ("org/model", None), ("org/model", 123),
                              ("org/model", "")):
        rec = hf_cached_record(repo_id, filename, str(cache))
        assert rec["status"] == "unusable" and rec["sha256"] is None
    assert hf_cached_record("org/model", "m", 123)["status"] == \
        "unusable"

    # A 64-hex symlink outside blobs/ is just a name: the file
    # is hashed, the name is not trusted as its content hash.
    fake = tmp_path / ("a" * 64)
    fake.write_bytes(b"not the hash")
    os.symlink(fake, snap / "model.onnx")
    rec = hf_cached_record("org/model", "model.onnx", str(cache))
    assert rec["status"] == "present"
    assert rec["sha256_source"] == "computed"
    assert rec["sha256"] == hashlib.sha256(b"not the hash").hexdigest()

    # A dangling snapshot link is unreadable, not not-cached,
    # and a healthy snapshot still rescues the record.
    (snap / "model.onnx").unlink()
    os.symlink(repo / "blobs" / ("b" * 64), snap / "model.onnx")
    rec = hf_cached_record("org/model", "model.onnx", str(cache))
    assert rec["status"] == "unreadable" and rec["snapshot"] == "s1"
    older = repo / "snapshots" / "s0"
    older.mkdir()
    (older / "model.onnx").write_bytes(b"healthy")
    rec = hf_cached_record("org/model", "model.onnx", str(cache))
    assert rec["status"] == "present" and rec["snapshot"] == "s0"

    # Without refs/main the newest snapshot wins, not the
    # alphabetically first.
    (snap / "model.onnx").unlink()
    (snap / "model.onnx").write_bytes(b"newer")
    past = time.time() - 1000
    os.utime(older, (past, past))
    rec = hf_cached_record("org/model", "model.onnx", str(cache))
    assert rec["snapshot"] == "s1"
    assert rec["sha256"] == hashlib.sha256(b"newer").hexdigest()

    # One bad entry degrades alone; the rest of the record
    # (libraries, other models) survives.
    rec = environment_record(segment_model=1.5,
                             segment_sidecar=["x"], hf_cache=123,
                             tools_models=123)
    assert "error" not in rec
    assert rec["models"]["segment_unet"]["status"] == "unusable"
    assert rec["models"]["segment_unet"]["sidecar"]["status"] == \
        "unusable"
    assert rec["models"]["birefnet_512"]["status"] == "unusable"
    assert rec["models"]["mobile_sam"] == {
        "file": "mobile_sam.pt", "status": "unusable",
        "sha256": None, "sha256_source": None, "bytes": None}
    assert rec["libraries"]["numpy"]["version"]
