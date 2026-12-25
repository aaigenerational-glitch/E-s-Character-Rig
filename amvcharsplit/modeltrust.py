"""Trained-model disagreement diagnosis (audit C2).

Stored-evidence mining (2026-12-14): 106 stored manifests carry
"Trained model's face disagrees with the colour geometry", IoU
clustered at 0.19-0.23 (fullbody.jpg 58, schoolgirl.jpg 38,
scene_chair.jpg 6) -- but the warning records ONLY the IoU.  A bare
IoU cannot separate the candidate causes the audit named (label
taxonomy, scale, threshold, training distribution, face-box
alignment): a model face shifted up into the bangs, one shrunk to
a subset of the real face, and one three times too big all score
~0.2 and demand different fixes.

This module turns the trust gate's one number into a diagnosis
record: precision/recall split the IoU, area ratio and centroid
shift (in face heights) separate shifted/oversized/undersized,
the model face's pixels are attributed to the heuristic parts they
land on (bangs-as-face shows up as front-hair share), the
heuristic face's pixels are attributed to model classes (face-as-
eyewhite shows up there), and confidence is compared on the
overlap vs the model-only pixels (a confident disagreement is a
distribution/taxonomy problem; an unconfident one is threshold
territory).  The record is JSON-serialisable and stored in the
manifest provenance on EVERY model run -- agree or not -- so the
next mining pass has distributions, not just failures.

The verdict preserves the historical gate exactly: head masks are
ignored only when both faces exist and IoU < 0.45.  A missing
model face or missing heuristic face keeps the old behaviour
(head_ok stays True) but is now named in the record instead of
passing silently.
"""
import math

import numpy as np

MODEL_TRUST_VERSION = 1
FACE_CLASS = 6
HEAD_IOU_MIN = 0.45

# training/synth.py class order, as recorded in the model sidecar.
CLASS_NAMES = (
    "bg", "back hair", "neck", "topwear", "arm", "ear", "face",
    "hair base", "front hair", "eyewhite", "iris", "eyelash",
    "eyebrow", "nose", "mouth", "leg", "footwear",
)

_HAIR_PARTS = ("front hair", "back hair", "hair base")


def _is_number(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value)))


def _classmap(classmap):
    """The model's class ids, or a named refusal.

    Float/bool/string classmaps crashed the class labelling (or,
    with no heuristic face, silently counted 6.0 px as face);
    a scalar/1-D/3-D/empty map crashed the mask geometry or
    certified head_ok on no pixels at all.  The caller falls
    back to its inline IoU gate on ValueError, so refusing
    unusable core evidence loses no gate decision.
    """
    cls = np.asarray(classmap)
    if cls.ndim != 2 or cls.size == 0:
        raise ValueError(
            f"classmap must be a non-empty 2-D array, got shape "
            f"{cls.shape}")
    if cls.dtype.kind not in "iu":
        raise ValueError(
            f"classmap must hold integer class ids, got dtype "
            f"{cls.dtype}")
    return cls


def _mask(name, value, shape):
    """A core gate mask: bool, 2-D, canvas-shaped, or refused.

    Numeric masks were silently cast (2 -> True everywhere, a
    0/255 plate -> a full-canvas face), a scalar broadcast to
    the whole canvas, and a shape mismatch crashed the boolean
    indexing instead of naming the bad mask.
    """
    mask = np.asarray(value)
    if mask.dtype != bool or mask.shape != shape:
        raise ValueError(
            f"{name} must be a bool mask of shape {shape}, got "
            f"dtype {mask.dtype} shape {mask.shape}")
    return mask


def _usable_parts(parts, shape, notes):
    """Heuristic part masks that can be attributed against.

    Parts only colour the cause, never the verdict, so an
    unusable entry is dropped and named in the evidence rather
    than sinking the diagnosis: a non-dict parts crashed on
    .items, a mismatched mask crashed the overlap, an int name
    crashed the sort, and a numeric mask silently attributed
    nothing (True & 2 == 0).  A None mask stays the caller's
    "part absent" and is skipped silently, as before.
    """
    if parts is None:
        return {}
    if not isinstance(parts, dict):
        notes.append(
            f"ignored unusable parts ({type(parts).__name__}, "
            "not a dict of masks)")
        return {}
    out = {}
    for name, mask in parts.items():
        if mask is None:
            continue
        arr = np.asarray(mask)
        if not isinstance(name, str) or not name:
            notes.append(
                f"ignored part with unusable name {name!r}")
        elif arr.dtype != bool or arr.shape != shape:
            notes.append(
                f"ignored unusable {name} mask (dtype "
                f"{arr.dtype} shape {arr.shape}, want bool "
                f"{shape})")
        else:
            out[name] = arr
    return out


def _usable_confidence(confidence, shape, notes):
    """Per-pixel confidence, or None with the drop named.

    NaN/inf means entered the provenance record as invalid
    JSON, means above 1 or below 0 read as confident/
    unconfident softmax evidence, a shape mismatch was
    silently dropped, and a string array crashed the float
    conversion.  Confidence only colours the cause, so
    unusable confidence is dropped and named.
    """
    if confidence is None:
        return None
    conf = np.asarray(confidence)
    if (conf.dtype.kind not in "fiu" or conf.shape != shape
            or not np.isfinite(conf).all()
            or float(conf.min()) < 0.0 or float(conf.max()) > 1.0):
        notes.append(
            f"ignored unusable confidence (dtype {conf.dtype} "
            f"shape {conf.shape}, want finite values in "
            f"[0, 1] at {shape})")
        return None
    return conf.astype(float)


def _usable_face_box(face_box, notes):
    """Face-box height for shift units, or None to fall back.

    A string/short/None-element box crashed, and an infinite
    height zeroed the shift in face heights, flipping a
    shifted face's cause to "mixed".  A finite box with no
    positive height keeps the historical silent fallback to
    the heuristic bbox (the caller's no-face box); a malformed
    box falls back too, but named.
    """
    if face_box is None:
        return None
    try:
        box = list(face_box)
    except TypeError:
        box = []
    if len(box) != 4 or not all(_is_number(v) for v in box):
        notes.append(
            f"ignored unusable face_box {face_box!r}; shift "
            "units fall back to the heuristic face bbox")
        return None
    height = float(box[3]) - float(box[1])
    return height if height > 0 else None


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()),
            int(xs.max()) + 1, int(ys.max()) + 1]


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _shares(mask, labelled):
    """Share of `mask` pixels covered by each (name, part_mask)."""
    total = int(mask.sum())
    if total == 0:
        return {}
    out = {}
    for name, part in labelled:
        if part is None:
            continue
        ov = int((mask & part).sum())
        if ov:
            out[name] = round(ov / total, 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def diagnose_face_disagreement(classmap, heuristic_face, fg=None,
                               confidence=None, face_box=None,
                               parts=None):
    """Diagnose model-face vs colour-geometry-face agreement.

    `classmap` is the trained model's per-pixel class ids,
    `heuristic_face` the colour-built face mask (or None), `fg`
    the foreground mask the gate intersected with, `confidence`
    the model's per-pixel max-softmax, `face_box` (x1, y1, x2, y2)
    for shift units, `parts` the heuristic part masks by name.
    Returns a JSON-serialisable dict; see module docstring.
    """
    cls = _classmap(classmap)
    notes = []
    parts = _usable_parts(parts, cls.shape, notes)
    confidence = _usable_confidence(confidence, cls.shape, notes)
    face_h = _usable_face_box(face_box, notes)
    model_face = cls == FACE_CLASS
    if fg is not None:
        model_face &= _mask("fg", fg, cls.shape)
    heur = (None if heuristic_face is None
            else _mask("heuristic_face", heuristic_face,
                       cls.shape))
    model_px = int(model_face.sum())
    heur_px = 0 if heur is None else int(heur.sum())

    record = {
        "version": MODEL_TRUST_VERSION,
        "verdict": None,
        "head_ok": True,
        "iou_min": HEAD_IOU_MIN,
        "iou": None,
        "precision": None,   # model face inside heuristic face
        "recall": None,      # heuristic face covered by model face
        "model_face_px": model_px,
        "heuristic_face_px": heur_px,
        "area_ratio": None,  # model / heuristic
        "centroid_shift_px": None,
        "centroid_shift_face_heights": None,
        "model_face_bbox": _bbox(model_face),
        "heuristic_face_bbox": None if heur is None else _bbox(heur),
        "model_face_by_part": {},
        "heuristic_face_by_model_class": {},
        "confidence": None,
        "cause": None,
        "cause_evidence": notes,
    }

    if parts:
        record["model_face_by_part"] = _shares(
            model_face, sorted(parts.items()))
    if heur_px:
        # A negative id must not wrap into a real class name
        # (-1 read as "footwear", -18 crashed the indexing).
        labelled = [(CLASS_NAMES[c]
                     if 0 <= c < len(CLASS_NAMES)
                     else f"class {c}", cls == c)
                    for c in np.unique(cls[heur])]
        record["heuristic_face_by_model_class"] = _shares(
            heur, labelled)

    if model_px == 0:
        record["verdict"] = "no-model-face"
        record["cause"] = "model abstains on face"
        record["cause_evidence"].append(
            "model labelled 0 foreground px as face; head gate "
            "keeps its historical pass, now named")
        return record
    if heur_px == 0:
        record["verdict"] = "no-heuristic-face"
        record["cause"] = "colour geometry found no face to judge"
        record["cause_evidence"].append(
            f"model face is {model_px} px but there is no "
            "heuristic face to compare; head gate keeps its "
            "historical pass, now named")
        return record

    inter = int((model_face & heur).sum())
    union = int((model_face | heur).sum())
    iou = inter / max(1, union)
    precision = inter / model_px
    recall = inter / heur_px
    area_ratio = model_px / heur_px
    record.update({
        "iou": round(float(iou), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "area_ratio": round(float(area_ratio), 4),
    })

    mc, hc = _centroid(model_face), _centroid(heur)
    shift = (mc[0] - hc[0], mc[1] - hc[1])
    record["centroid_shift_px"] = [round(shift[0], 1),
                                   round(shift[1], 1)]
    if face_h is None and record["heuristic_face_bbox"] is not None:
        bb = record["heuristic_face_bbox"]
        face_h = float(bb[3] - bb[1]) or None
    shift_fh = None
    if face_h:
        shift_fh = (shift[0] / face_h, shift[1] / face_h)
        record["centroid_shift_face_heights"] = [
            round(shift_fh[0], 3), round(shift_fh[1], 3)]

    if confidence is not None:
        conf = confidence
        model_only = model_face & ~heur
        record["confidence"] = {
            "mean_on_model_face": round(
                float(conf[model_face].mean()), 4),
            "mean_on_overlap": (
                round(float(conf[model_face & heur].mean()), 4)
                if inter else None),
            "mean_on_model_only": (
                round(float(conf[model_only].mean()), 4)
                if model_only.any() else None),
        }

    if iou >= HEAD_IOU_MIN:
        record["verdict"] = "agree"
        record["cause"] = "agreement"
        record["cause_evidence"].append(
            f"IoU {iou:.2f} >= {HEAD_IOU_MIN}; head masks trusted")
        return record

    record["verdict"] = "disagree"
    record["head_ok"] = False
    ev = record["cause_evidence"]
    by_part = record["model_face_by_part"]
    hair_share = sum(by_part.get(p, 0.0) for p in _HAIR_PARTS)
    top_part = next(iter(by_part), None)
    top_share = by_part.get(top_part, 0.0) if top_part else 0.0
    shift_mag = (None if shift_fh is None else
                 float(np.hypot(shift_fh[0], shift_fh[1])))

    if area_ratio > 1.4 and hair_share >= 0.25:
        record["cause"] = "oversized into hair (bangs-as-face)"
        ev.append(f"model face is {area_ratio:.2f}x the heuristic "
                  f"face and {hair_share:.0%} of it lands on "
                  "heuristic hair parts")
    elif area_ratio > 1.4:
        record["cause"] = "oversized"
        ev.append(f"model face is {area_ratio:.2f}x the heuristic "
                  f"face (precision {precision:.2f}, "
                  f"recall {recall:.2f})")
    elif area_ratio < 0.6 and precision >= 0.7:
        record["cause"] = "undersized subset (scale/threshold)"
        ev.append(f"model face is {area_ratio:.2f}x the heuristic "
                  f"face but {precision:.0%} of it is inside -- "
                  "it found the face and stopped early")
    elif shift_mag is not None and shift_mag >= 0.35:
        record["cause"] = "shifted (alignment/proportions)"
        ev.append(f"centroid shifted {shift_mag:.2f} face heights "
                  f"({shift[0]:+.0f}, {shift[1]:+.0f} px) at "
                  f"area ratio {area_ratio:.2f}")
    elif top_part and top_part != "face" and top_share >= 0.35:
        record["cause"] = f"displaced onto {top_part}"
        ev.append(f"{top_share:.0%} of the model face lands on "
                  f"heuristic {top_part}")
    else:
        record["cause"] = "mixed"
        ev.append(f"precision {precision:.2f}, recall "
                  f"{recall:.2f}, area ratio {area_ratio:.2f} -- "
                  "no single mechanism dominates")
    by_class = record["heuristic_face_by_model_class"]
    non_face = {k: v for k, v in by_class.items() if k != "face"}
    if non_face:
        name, share = next(iter(non_face.items()))
        if share >= 0.2:
            ev.append(f"model calls {share:.0%} of the heuristic "
                      f"face {name!r}")
    conf = record["confidence"]
    if conf and conf["mean_on_model_only"] is not None:
        kind = ("confident" if conf["mean_on_model_only"] >= 0.7
                else "unconfident")
        ev.append(f"{kind} disagreement: mean confidence "
                  f"{conf['mean_on_model_only']:.2f} on model-only "
                  "face px")
    return record


def summarize(record):
    """One-line diagnosis for the trust-gate warning.

    A malformed record is refused by name instead of crashing
    on .get/format/index or printing "diagnosis: None" / nan
    shares into the warning as if they were a diagnosis.
    """
    if not isinstance(record, dict):
        raise ValueError(
            f"record must be a dict, got "
            f"{type(record).__name__}")
    cause = record.get("cause")
    if not isinstance(cause, str) or not cause:
        raise ValueError(f"record cause must be a non-empty "
                         f"string, got {cause!r}")
    for field, hi in (("precision", 1.0), ("recall", 1.0),
                      ("area_ratio", None)):
        value = record.get(field)
        if value is not None and (not _is_number(value)
                                  or value < 0
                                  or (hi is not None
                                      and value > hi)):
            raise ValueError(
                f"record {field} must be a finite number in "
                f"range, got {value!r}")
    if record.get("precision") is not None and (
            record.get("recall") is None
            or record.get("area_ratio") is None):
        raise ValueError(
            "record precision without recall/area_ratio is "
            "incomplete")
    shift = record.get("centroid_shift_face_heights")
    if shift is not None and (
            not isinstance(shift, (list, tuple))
            or len(shift) != 2
            or not all(_is_number(v) for v in shift)):
        raise ValueError(
            f"record centroid_shift_face_heights must be two "
            f"finite numbers, got {shift!r}")
    by_part = record.get("model_face_by_part")
    if by_part is not None:
        if not isinstance(by_part, dict):
            raise ValueError(
                f"record model_face_by_part must be a dict, "
                f"got {type(by_part).__name__}")
        for name, share in by_part.items():
            if (not isinstance(name, str) or not name
                    or not _is_number(share)
                    or not 0 <= share <= 1):
                raise ValueError(
                    f"record model_face_by_part entry "
                    f"{name!r}: {share!r} is unusable")
    bits = [f"diagnosis: {cause}"]
    if record.get("precision") is not None:
        bits.append(f"precision {record['precision']:.2f}, "
                    f"recall {record['recall']:.2f}, "
                    f"area x{record['area_ratio']:.2f}")
    shift = record.get("centroid_shift_face_heights")
    if shift is not None:
        bits.append(f"shift ({shift[0]:+.2f}, {shift[1]:+.2f}) "
                    "face heights")
    by_part = record.get("model_face_by_part") or {}
    if by_part:
        name, share = next(iter(by_part.items()))
        bits.append(f"model face lands mostly on {name} "
                    f"({share:.0%})")
    return "; ".join(bits)
