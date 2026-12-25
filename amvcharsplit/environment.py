"""Environment / model identity record for the manifest (audit C9).

Cycle 5131's determinism fingerprint named two standing gaps on
every result: no manifest recorded model file hashes or library
versions, so BiRefNet / U-Net / SAM / LaMa weights (or a numpy /
onnxruntime upgrade) could differ between two runs without the
manifest noticing, and a score delta could be credited to a code
fix that never happened.  This module closes that gap at emit
time: ``split._manifest_header`` embeds ``environment_record()``
in every new manifest, and ``determinism`` reads it back.

What is recorded, and what it does NOT claim:

- ``libraries``: distribution versions read from package metadata
  (``importlib.metadata``) -- nothing is imported, so recording
  cv2 / onnxruntime / torch versions costs no memory in a split
  that is already fighting for it.  A distribution that is not
  installed records ``None``, never a guessed version.
- ``models``: the weights *present on this machine* at manifest
  time, each with basename, byte size and sha256.  Presence is
  not use: whether a model actually ran is the manifest's
  ``provenance`` record (foreground / face / segmentation model /
  sam / completion fill).  A model that is absent or not in the
  Hugging Face cache records that status with a null hash -- the
  gap stays named instead of being papered over.
- Hugging Face cached weights are NOT re-hashed: the BiRefNet
  512 export is ~940 MB and hashing it (per sheet view, since
  every view writes a manifest) would be pure I/O waste.  The HF
  cache stores each file as a symlink to ``blobs/<sha256>``, so
  the blob name *is* the content hash; it is recorded with
  ``sha256_source: "hf-cache-blob-name"`` so a reader can tell
  it apart from a hash computed here.  If the cached file is a
  real file rather than a blob symlink, it is hashed normally.
- Local model files (segment U-Net, MobileSAM, LaMa) are hashed
  by streaming, cached in-process on (path, mtime, size) so a
  sheet's per-view manifests hash each file once.
- ``rng``: the pipeline uses no random number generation
  (verified by grep over the package, cycle 5131), so there is
  no seed; that fact is recorded explicitly instead of leaving
  a silent absence a future RNG could hide behind.

Never raises: a recording failure must not sink a split.  Every
entry degrades to a named status / null hash.  Unusable inputs
(non-path types, a directory where a weight file belongs, a
cache filename that escapes the snapshot, a blob-named symlink
that does not live in the repo's ``blobs/``) degrade to a named
``unusable`` / ``unreadable`` status instead of crashing the
record or certifying a file that was never hashed -- one bad
entry never collapses the rest of the record.
"""
import hashlib
import os
import platform
import re
import sys
from importlib import metadata

ENVIRONMENT_RECORD_VERSION = 1

# Distribution names to try per library, in order.  cv2 ships as
# either opencv-python or opencv-python-headless; recording which
# one is present is part of the identity.
_LIBRARY_DISTS = {
    "numpy": ("numpy",),
    "Pillow": ("Pillow",),
    "cv2": ("opencv-python-headless", "opencv-python"),
    "onnxruntime": ("onnxruntime",),
    "huggingface_hub": ("huggingface-hub",),
    "torch": ("torch",),
}

# (path, mtime_ns, size) -> sha256, so per-view sheet manifests
# hash a 197 MB LaMa file once per process, not once per view.
_HASH_CACHE = {}

_BLOB_NAME = re.compile(r"^[0-9a-f]{64}$")


def _path_str(path):
    """``path`` as a str, or None when it is not a usable path.

    Accepts str, bytes and os.PathLike (what os.path accepts
    without treating an int as a file descriptor); anything else
    -- int, bool, float, list, dict -- is not a path and must not
    reach os.stat, where a float/list crashes and an int would
    be read as an fd.
    """
    if isinstance(path, str):
        return path
    if isinstance(path, (bytes, os.PathLike)):
        try:
            return os.fsdecode(path)
        except Exception:
            return None
    return None


def _display_name(path):
    name = os.path.basename(path.rstrip(os.sep))
    return name or path or None


def _dist_version(names):
    if not names:
        return {"distribution": None, "version": None}
    for name in names:
        try:
            return {"distribution": name,
                    "version": metadata.version(name)}
        except Exception:
            continue
    return {"distribution": names[0], "version": None}


def library_versions():
    """Installed versions from package metadata; imports nothing."""
    return {lib: _dist_version(dists)
            for lib, dists in _LIBRARY_DISTS.items()}


def _sha256_file(path):
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
    cached = _HASH_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _HASH_CACHE[key] = digest
    return digest


def _unusable_file_record(name):
    return {"file": name, "status": "unusable", "sha256": None,
            "sha256_source": None, "bytes": None}


def file_record(path):
    """{file, status, sha256, sha256_source, bytes} for one file.

    ``status`` is ``present`` / ``missing`` / ``unreadable`` /
    ``unusable``; the hash is null unless the file was actually
    hashed here.  ``None`` / ``""`` is the historical no-file
    record (``missing``); a non-path type, or a path that exists
    but is not a regular file (directory, FIFO, dangling
    symlink), is ``unusable`` -- named, never crashed on and
    never reported as simply absent.
    """
    if path is None or (isinstance(path, (str, bytes)) and not path):
        return {"file": None, "status": "missing", "sha256": None,
                "sha256_source": None, "bytes": None}
    path = _path_str(path)
    if path is None:
        return _unusable_file_record(None)
    rec = {"file": _display_name(path), "status": "missing",
           "sha256": None, "sha256_source": None, "bytes": None}
    if not os.path.lexists(path):
        return rec
    if not os.path.isfile(path):
        rec["status"] = "unusable"
        return rec
    try:
        rec["bytes"] = os.path.getsize(path)
        rec["sha256"] = _sha256_file(path)
        rec["sha256_source"] = "computed"
        rec["status"] = "present"
    except Exception:
        rec["status"] = "unreadable"
    return rec


def _hf_cache_dir(cache_dir=None):
    """Cache root as a str, or None for an unusable override."""
    if cache_dir is not None and not (
            isinstance(cache_dir, (str, bytes)) and not cache_dir):
        return _path_str(cache_dir)
    env = os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME")
    if env:
        return env if env.endswith("hub") else os.path.join(env, "hub")
    return os.path.expanduser("~/.cache/huggingface/hub")


def _usable_repo_id(repo_id):
    return (isinstance(repo_id, str) and bool(repo_id)
            and "\\" not in repo_id and "\0" not in repo_id
            and all(part not in ("", ".", "..")
                    for part in repo_id.split("/")))


def _usable_cache_filename(filename):
    # A cached weight lives *inside* its snapshot: an absolute
    # path or a ".." component would make os.path.join certify
    # an arbitrary file elsewhere on disk as the cached model.
    return (isinstance(filename, str) and bool(filename)
            and "\0" not in filename
            and not os.path.isabs(filename)
            and all(part != ".." for part in filename.split("/")))


def hf_cached_record(repo_id, filename, cache_dir=None):
    """Identity of a Hugging Face cached weight, without hashing it.

    Looks only in the local cache (never downloads): the snapshot
    named by ``refs/main`` when present, else the newest snapshot
    carrying the file.  A blob symlink's target name is the
    content sha256; a real file is hashed.
    """
    rec = {"repo": repo_id if isinstance(repo_id, str) else None,
           "file": filename if isinstance(filename, str) else None,
           "status": "not-cached", "sha256": None,
           "sha256_source": None, "bytes": None, "snapshot": None}
    cache_root = _hf_cache_dir(cache_dir)
    if (not _usable_repo_id(repo_id)
            or not _usable_cache_filename(filename)
            or cache_root is None):
        rec["status"] = "unusable"
        return rec
    try:
        repo_dir = os.path.join(
            cache_root, "models--" + repo_id.replace("/", "--"))
        snapshots = os.path.join(repo_dir, "snapshots")
        if not os.path.isdir(snapshots):
            if os.path.lexists(snapshots):
                rec["status"] = "unreadable"
            return rec

        def _mtime(name):
            try:
                return os.path.getmtime(os.path.join(snapshots, name))
            except Exception:
                return 0.0

        # refs/main first, then newest snapshot first (the
        # docstring's promise -- alphabetical order is not age).
        names = sorted(os.listdir(snapshots),
                       key=lambda n: (-_mtime(n), n))
        try:
            with open(os.path.join(repo_dir, "refs", "main")) as f:
                main = f.read().strip()
            if main in names:
                names = [main] + [n for n in names if n != main]
        except Exception:
            pass
        blobs_dir = os.path.realpath(os.path.join(repo_dir, "blobs"))
        broken = None  # (snapshot, bytes) of first unusable entry
        for snap in names:
            path = os.path.join(snapshots, snap, filename)
            if not os.path.lexists(path):
                continue
            if not os.path.isfile(path):
                # Dangling symlink / directory where the weight
                # belongs: named, and a healthy snapshot still
                # gets its chance.
                if broken is None:
                    broken = (snap, None)
                continue
            try:
                size = os.path.getsize(path)
                if os.path.islink(path):
                    blob = os.path.basename(os.readlink(path))
                    # The blob name is the content hash only when
                    # the link actually lands in this repo's
                    # blobs/ -- a 64-hex name anywhere else is
                    # just a name, so hash the file instead.
                    if (_BLOB_NAME.match(blob)
                            and os.path.dirname(os.path.realpath(path))
                            == blobs_dir):
                        rec.update(snapshot=snap, bytes=size,
                                   sha256=blob,
                                   sha256_source="hf-cache-blob-name",
                                   status="present")
                        return rec
                digest = _sha256_file(path)
            except Exception:
                if broken is None:
                    broken = (snap, None)
                continue
            rec.update(snapshot=snap, bytes=size, sha256=digest,
                       sha256_source="computed", status="present")
            return rec
        if broken is not None:
            rec["snapshot"], rec["bytes"] = broken
            rec["status"] = "unreadable"
    except Exception:
        rec["status"] = "unreadable"
    return rec


def environment_record(segment_model=None, segment_sidecar=None,
                       hf_cache=None, tools_models=None):
    """The manifest ``environment`` record.  Never raises.

    ``segment_model`` / ``segment_sidecar`` are the paths
    ``split._segment_model_path`` chose (INT8 preferred, stale
    INT8 refused) -- the record names the chosen file, so a
    training round that swaps weights changes the manifest even
    when the filename does not.  ``tools_models`` overrides the
    SAM/LaMa directory (tests); default ``~/workspace/tools/models``
    per ``refine.py``.
    """
    try:
        if tools_models is None:
            tools_models = os.path.expanduser(
                "~/workspace/tools/models")
        else:
            # An unusable override degrades only the SAM/LaMa
            # entries, never the whole record.
            tools_models = _path_str(tools_models) or None

        def _tools_record(name):
            if tools_models is None:
                return _unusable_file_record(name)
            return file_record(os.path.join(tools_models, name))

        seg = file_record(segment_model)
        if segment_sidecar:
            seg["sidecar"] = file_record(segment_sidecar)
        return {
            "version": ENVIRONMENT_RECORD_VERSION,
            "python": platform.python_version(),
            "platform": sys.platform,
            "libraries": library_versions(),
            "models": {
                "segment_unet": seg,
                "birefnet_512": hf_cached_record(
                    "onnx-community/BiRefNet_512x512-ONNX",
                    "onnx/model.onnx", hf_cache),
                "face_detector": hf_cached_record(
                    "deepghs/anime_face_detection",
                    "face_detect_v1.4_s/model.onnx", hf_cache),
                "mobile_sam": _tools_record("mobile_sam.pt"),
                # refine.LAMA_CKPT is big-lama.pt (hyphen) -- the
                # first replay of this record reported it missing
                # while 197 MB sat on disk.
                "big_lama": _tools_record("big-lama.pt"),
            },
            "models_note": (
                "weights present on this machine at manifest time; "
                "presence is not use -- manifest provenance records "
                "which models actually ran"),
            "rng": {"seed": None,
                    "note": "pipeline uses no random number "
                            "generation (verified by grep over the "
                            "package, cycle 5131); no seed exists "
                            "to record"},
        }
    except Exception as e:  # recording must never sink a split
        return {"version": ENVIRONMENT_RECORD_VERSION,
                "error": f"environment record failed: {e}"}
