"""Model backend for AMVCharSplit: the BiRefNet foreground matte.

Only one learned model is needed by the splitter besides the face
detector: a foreground alpha matte for images that have no alpha of
their own. Weights: ZhengPeng7/BiRefNet (MIT) via the
onnx-community/BiRefNet_512x512-ONNX export (the 512px export keeps
memory low; the default ONNX Runtime arena can OOM small machines).
"""
import os
import re

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_THREAD_RE = re.compile(r"\+?[0-9]+\Z")


def ort_thread_count(env=None, cpu_count=None):
    """ORT intra-op threads for every session (audit C8).

    Uncapped, ORT sizes its thread pool to the machine and each
    thread carries its own activation buffers -- memory this VM
    cannot spare (the heavy-split gate is available RAM, and the
    arena alone was already OOMing).  Default: at most 2 threads.
    ``AMVCHARSPLIT_ORT_THREADS`` overrides; invalid / non-positive
    values fall back to the default, huge values clamp to the CPU
    count so a typo cannot request a pool bigger than the machine.

    Unusable evidence degrades to that same safe default instead of
    crashing session creation or handing ORT a non-integer pool: a
    float cpu_count used to clamp to a float thread count, a string
    cpu_count crashed the comparison, a non-mapping env crashed on
    .get, and int() silently accepted spellings no env var should
    carry ("3_0" -> 30 threads, non-ASCII digits).  Only an ASCII
    decimal string (or a plain int, as tests pass) counts.
    """
    if (isinstance(cpu_count, bool) or not isinstance(cpu_count, int)
            or cpu_count <= 0):
        cpu_count = os.cpu_count() or 1
    cpus = cpu_count
    default = max(1, min(2, cpus))
    if env is None:
        env = os.environ
    get = getattr(env, "get", None)
    if not callable(get):
        return default
    raw = get("AMVCHARSPLIT_ORT_THREADS")
    if raw is None:
        return default
    if isinstance(raw, bool):
        return default
    if isinstance(raw, int):
        n = raw
    elif isinstance(raw, str) and _THREAD_RE.match(raw.strip()):
        try:
            n = int(raw.strip())
        except ValueError:  # thousands of digits: still just a typo
            return default
    else:
        return default
    if n <= 0:
        return default
    return max(1, min(n, cpus))


def frugal_session_options(ort):
    """The one memory-frugal ORT session config (audit C8).

    Previously copy-pasted at all three session sites (BiRefNet
    matte, face detector, trained segment model), so a fix at one
    site silently missed the others.  Arena + mem-pattern off and
    sequential execution keep RSS bounded; the thread cap bounds
    per-thread buffers.  ``ort`` is passed in so tests can stub it
    without importing onnxruntime.
    """
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = ort_thread_count()
    opts.inter_op_num_threads = 1
    return opts


def _onnx_session(repo_id: str, filename: str = None):
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError(
            f"ONNX repo id must be a non-empty string, got {repo_id!r}")
    if filename is not None and (
            not isinstance(filename, str) or not filename.strip()):
        raise ValueError(
            f"ONNX filename must be a non-empty string, got {filename!r}")
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    if filename is None:
        # onnx-community exports keep the graph under onnx/
        errors = []
        path = None
        for cand in ("onnx/model.onnx", "model.onnx"):
            try:
                path = hf_hub_download(repo_id, cand)
                filename = cand
                break
            except Exception as exc:  # try the other layout
                errors.append(f"{cand}: {exc}")
        if path is None:
            # Name why each layout failed; a bare "no graph found"
            # hid network/auth failures behind a missing-file story.
            raise RuntimeError(
                f"No ONNX graph found in {repo_id} "
                f"({'; '.join(errors)})")
    else:
        path = hf_hub_download(repo_id, filename)
    opts = frugal_session_options(ort)
    sess = ort.InferenceSession(path, sess_options=opts,
                                providers=["CPUExecutionProvider"])
    return sess


def _checked_frame(frame):
    """The float RGB frame in [0, 1] the matte contract promises.

    Anything else used to crash deep in cv2/broadcasting (gray,
    RGBA, empty, bool, list) or -- worse -- run silently: a uint8
    0-255 frame normalised to garbage the model still answered, and
    a NaN frame produced a matte nobody named.  Refuse by name.
    """
    if not isinstance(frame, np.ndarray):
        raise ValueError(
            f"matte frame must be a numpy array, got "
            f"{type(frame).__name__}")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"matte frame must be HxWx3 RGB, got shape {frame.shape}")
    if frame.shape[0] < 1 or frame.shape[1] < 1:
        raise ValueError(
            f"matte frame must be non-empty, got shape {frame.shape}")
    if frame.dtype == bool or not (
            np.issubdtype(frame.dtype, np.floating)
            or np.issubdtype(frame.dtype, np.integer)):
        raise ValueError(
            f"matte frame must be real numeric, got dtype {frame.dtype}")
    img = frame.astype(np.float32)
    if not np.isfinite(img).all():
        raise ValueError("matte frame contains NaN/inf pixels")
    if img.min() < 0.0 or img.max() > 1.0:
        raise ValueError(
            "matte frame must be scaled to [0, 1], got range "
            f"[{float(img.min())}, {float(img.max())}]")
    return img


def _checked_size(size_hw):
    if (not isinstance(size_hw, (tuple, list)) or len(size_hw) != 2
            or any(isinstance(d, bool) or not isinstance(d, int) or d < 1
                   for d in size_hw)):
        raise ValueError(
            f"matte input size must be two positive ints, got {size_hw!r}")
    return int(size_hw[0]), int(size_hw[1])


def _prep(frame: np.ndarray, size_hw):
    """Resize + ImageNet-normalize a float RGB frame for an ONNX session."""
    import cv2
    h, w = _checked_size(size_hw)
    img = cv2.resize(_checked_frame(frame), (w, h),
                     interpolation=cv2.INTER_AREA)
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)


def _input_size(shape):
    """(H, W) the model graph declares, dynamic dims at the 1024 cap.

    A short shape used to IndexError, a bool dim read as size 1, a
    float dim silently fell back per-dimension (feeding the model a
    size it never declared), and zero/negative dims (other than the
    -1 dynamic marker) became the resize target.  Dynamic markers
    (None, a name, -1) keep the historical 1024 fallback; anything
    else unusable is refused by name.
    """
    if not isinstance(shape, (tuple, list)) or len(shape) < 4:
        raise ValueError(
            f"matte model input shape must have 4 dims, got {shape!r}")
    size = []
    for dim in shape[2:4]:
        if dim is None or isinstance(dim, str) or dim == -1:
            size.append(1024)
        elif isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(
                f"matte model input shape has unusable dim {dim!r} "
                f"in {shape!r}")
        else:
            size.append(int(dim))
    return tuple(size)


def _checked_matte(out):
    """The single-channel matte a session run must return.

    The old ``while ndim > 2: a = a[0]`` silently first-picked a
    scalar, a 1-D strip, a 3-channel output and a batch of two --
    certifying whichever slice came first as the foreground -- and
    a NaN output flowed through clip() into an all-NaN matte whose
    ``> 0.5`` foreground read as empty with no named cause.  Only
    (H, W), (1, H, W) and (1, 1, H, W) finite real outputs count.
    """
    raw = np.asarray(out)
    if raw.dtype.kind not in "iuf":
        raise ValueError(
            f"matte model output must be real numeric, got dtype "
            f"{raw.dtype}")
    a = raw.astype(np.float32)
    if a.ndim == 4 and a.shape[:2] == (1, 1):
        a = a[0, 0]
    elif a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    elif a.ndim != 2:
        raise ValueError(
            f"matte model output must be single-channel, got shape "
            f"{a.shape}")
    if a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(
            f"matte model output must be non-empty, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("matte model output contains NaN/inf values")
    return a


class BiRefNetOnnx:
    """Foreground alpha matte in [0,1]. MIT weights (BiRefNet family)."""

    def __init__(self, quality: bool = False):
        # Default is the 512x512 export: same MIT weights family, far
        # lower activation memory than the 1024px exports. quality=True
        # uses the full 1024px BiRefNet for machines with more headroom.
        # A truthy non-bool ("false") used to select the big model.
        if not isinstance(quality, bool):
            raise ValueError(
                f"quality must be a bool, got {quality!r}")
        self.repo = ("onnx-community/BiRefNet-ONNX" if quality
                     else "onnx-community/BiRefNet_512x512-ONNX")
        self.sess = _onnx_session(self.repo)
        inputs = self.sess.get_inputs()
        if not inputs:
            raise RuntimeError(
                f"matte model {self.repo} declares no inputs")
        inp = inputs[0]
        self.size = _input_size(inp.shape)
        if not isinstance(inp.name, str) or not inp.name:
            raise RuntimeError(
                f"matte model {self.repo} input has no usable name, "
                f"got {inp.name!r}")
        self.in_name = inp.name

    def alpha(self, frame: np.ndarray) -> np.ndarray:
        import cv2
        checked = _checked_frame(frame)
        x = _prep(checked, self.size)
        outputs = self.sess.run(None, {self.in_name: x})
        if not isinstance(outputs, (list, tuple)) or not outputs:
            raise RuntimeError("matte model returned no outputs")
        a = _checked_matte(outputs[0])
        # BiRefNet ONNX exports already emit probabilities; clip defensively
        if a.min() < 0.0 or a.max() > 1.0:
            a = 1.0 / (1.0 + np.exp(-a))
        a = cv2.resize(a, (checked.shape[1], checked.shape[0]),
                       interpolation=cv2.INTER_LINEAR)
        return np.clip(a, 0.0, 1.0).astype(np.float32)
