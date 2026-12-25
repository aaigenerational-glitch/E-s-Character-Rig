"""Sheet view labelling by evidence (audit C5, loop cycle 5138).

``split_sheet`` used to label views inline with three hard-coded
shapes, each of which mislabels a real sheet layout:

* front + side (2 figures): the single remaining view was labelled
  ``back`` unconditionally. A side view named ``back`` then has its
  iris/nose/mouth layers suppressed as back-view phantoms at
  finalise (audit A3) -- the label deletes real facial features.
* 4+ figures (front/side/back/detail): every non-front view fell
  through to ``view N``, so no side/back label existed at all and
  phantom suppression / per-view QA facing never engaged.
* front selection trusted the face detector alone: when the
  detector missed the true front (the measured sheet front shipped
  irises with no face layer) but found the profile, the profile was
  labelled ``front`` and the true front became side/back. An
  iris/eyewhite *pair* (both -l and -r) is stronger front evidence
  than a single detected face box: a profile shows one eye.

This module is the pure labelling decision, separated from the
split so it can be fixture-tested without a heavy split. Inputs are
per-view evidence dicts gathered by ``split_sheet``:

    detected     face detector found a face (no fallback warning)
    face_box     [x0, y0, x1, y1] or None
    front_score  legacy score (eye parts / front hair / hair base)
    eye_pair     iris/eyewhite layers on BOTH sides (-l and -r)
    eye_single   eye layers on exactly one side (or unsuffixed)
    failed       the per-view split raised; evidence is absent

plus the figure bands ``(x0, y0, x1, y1)`` for geometry tie-breaks.

Rules, in order:

1. Front: an eye-pair view wins (highest front_score); else the
   detected view with the widest face box (a frontal face is wider
   than a profile -- the historical rule); else a detected view;
   else the best front_score when it reaches 2. A narrow detected
   face showing one eye is profile evidence and never wins front,
   so a side+back sheet keeps its side.
2. A remaining eye-pair view is a second front pose, never side or
   back: it is numbered (``view N``). Labelling it ``back`` would
   suppress its facial features as phantoms.
3. Exactly two unlabelled views keep the canonical forced
   side/back assignment (detected-one is the side, else
   eye-single-one, else the narrower band).
4. One unlabelled view is ``side`` when it shows a face or one eye,
   else ``back`` -- this is the front+side fix.
5. Three or more unlabelled views are labelled conservatively:
   ``side`` only with profile evidence (detected face narrower
   than 0.9 aspect, or a single eye), ``back`` only with no face
   and no eye evidence, everything else numbered. A sheet of front
   expression poses therefore gains no invented side/back.

Every label carries a one-line evidence string for the manifest, so
a wrong label is diagnosable from the output alone.

Unusable evidence is ignored and named, never judged (loop cycle
5209, mirror of the stored-output hardening series): a NaN face-box
aspect listed first won ``front`` over a healthy wide face (max()
keeps a NaN key), a NaN front_score poisoned the no-detector front
search so a healthy score-3 front was never labelled and a ``back``
was invented instead, a reversed or zero-height box manufactured
profile/front evidence from nonsense geometry, an infinite aspect
outranked every real face, and a string/short face_box, a string
front_score competing with a number, a string evidence entry or a
malformed figure band crashed the labelling -- sinking the whole
sheet split over one view's bad record.  A field that is present
but unusable (non-finite / non-numeric score, a box or band that is
not four finite numbers with positive extent, a non-boolean flag)
now counts as no evidence for that field, the healthy views still
label, and the evidence string names what was ignored.  Missing
fields stay normal (a failed view carries almost none).
"""

import math

PROFILE_FACE_ASPECT = 0.9
# A detected face this narrow showing one eye is a profile, not a
# front: it must not win the front label on a side+back sheet (the
# old rule labelled the profile "front" whenever it was the only
# detected face). A frontal box, even tightly cropped, is wider.
PROFILE_FRONT_EXCLUDE_ASPECT = 0.7


def _finite_number(value):
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool) and math.isfinite(value)


def _box_aspect(box):
    """Width/height of a usable box, else None.

    Usable = four finite non-bool numbers with positive extent.
    A reversed, zero-height, NaN or infinite box is not geometry
    evidence either way -- it must not manufacture a profile
    (negative aspect) or a front (aspect 90 from a 0-height box
    divided by the max(1, ...) floor)."""
    if not isinstance(box, (list, tuple)) or len(box) != 4 \
            or not all(_finite_number(v) for v in box):
        return None
    width = box[2] - box[0]
    height = box[3] - box[1]
    if width <= 0 or height <= 0:
        return None
    return width / height


def _face_aspect(info):
    return _box_aspect(info.get("face_box"))


def _band_aspect(band):
    return _box_aspect(band)


def _score(info):
    """front_score as a finite number; unusable counts as 0 (no
    score evidence), never as a NaN that poisons max() or a string
    that crashes the comparison against a healthy score."""
    value = info.get("front_score", 0)
    return float(value) if _finite_number(value) else 0.0


def _flag(info, key):
    """Boolean evidence flags count only when actually boolean --
    the string "false" is truthy and must not read as a detected
    face or an eye pair."""
    return info.get(key) is True


def _ignored_evidence(info, band):
    """Names of present-but-unusable evidence fields for one view,
    so the manifest evidence string can say what was ignored.
    Missing fields and a None face_box are normal, not ignored."""
    ignored = []
    if not isinstance(info, dict):
        if info is not None:
            ignored.append("evidence record")
        info = {}
    for key in ("detected", "eye_pair", "eye_single", "failed"):
        if key in info and not isinstance(info[key], bool):
            ignored.append(key)
    if info.get("face_box") is not None \
            and _box_aspect(info["face_box"]) is None:
        ignored.append("face_box")
    if "front_score" in info \
            and not _finite_number(info["front_score"]):
        ignored.append("front_score")
    if _box_aspect(band) is None:
        ignored.append("figure band")
    return ignored


def label_sheet_views(per_view, bands):
    """Return (labels, evidence): one label + reason per figure.

    ``bands`` defines the figures, so a bands argument that is not
    a list/tuple of figure bands is a caller error (ValueError),
    not evidence to ignore; individual malformed bands and
    malformed per-view evidence fields are ignored and named in
    that view's evidence string (cycle 5209)."""
    if not isinstance(bands, (list, tuple)):
        raise ValueError(
            f"bands must be a list of figure bands, "
            f"got {type(bands).__name__}")
    n = len(bands)
    labels = [None] * n
    evidence = [""] * n
    records = per_view if isinstance(per_view, (list, tuple)) else []

    def ev(i):
        record = records[i] if i < len(records) else {}
        return record if isinstance(record, dict) else {}

    def profile_evidence(i):
        aspect = _face_aspect(ev(i))
        return bool(_flag(ev(i), "eye_single") and aspect is not None
                    and aspect < PROFILE_FRONT_EXCLUDE_ASPECT)

    # ---- front ----------------------------------------------------
    front = None
    pair = [i for i in range(n) if _flag(ev(i), "eye_pair")]
    detected = [i for i in range(n)
                if _flag(ev(i), "detected")
                and not profile_evidence(i)]
    if pair:
        front = max(pair, key=lambda i: (
            _score(ev(i)), _face_aspect(ev(i)) or 0))
        evidence[front] = "iris/eyewhite pair on both sides"
    elif detected:
        with_box = [i for i in detected
                    if _face_aspect(ev(i)) is not None]
        if with_box:
            front = max(with_box, key=lambda i: _face_aspect(ev(i)))
            evidence[front] = "widest detected face box"
        else:
            front = max(detected, key=lambda i: _score(ev(i)))
            evidence[front] = "face detected (no face box recorded)"
    else:
        cand = max((i for i in range(n) if not profile_evidence(i)),
                   key=lambda i: _score(ev(i)),
                   default=None)
        if cand is not None and _score(ev(cand)) >= 2:
            front = cand
            evidence[front] = "best front score, no face detected"
    if front is not None:
        labels[front] = "front"

    rest = [i for i in range(n) if labels[i] is None]

    # ---- second front poses are numbered, never side/back ---------
    for i in list(rest):
        if _flag(ev(i), "eye_pair"):
            labels[i] = f"view {i + 1}"
            evidence[i] = ("iris/eyewhite pair: second front pose, "
                           "not side/back")
            rest.remove(i)

    def mark(i, label, why):
        labels[i] = label
        evidence[i] = why + ("; split failed, label by elimination"
                             if _flag(ev(i), "failed") else "")

    if len(rest) == 2:
        # Canonical sheet shape: one side, one back, forced.
        det = [i for i in rest if _flag(ev(i), "detected")]
        single = [i for i in rest if _flag(ev(i), "eye_single")]
        if len(det) == 1:
            side, why = det[0], "only remaining view with a detected face"
        elif len(single) == 1:
            side, why = single[0], "only remaining view with one eye"
        else:
            # An unusable band is not a narrow band: it sorts last,
            # so a usable narrower band still picks the side.
            side = min(rest, key=lambda i: (
                _band_aspect(bands[i])
                if _band_aspect(bands[i]) is not None
                else math.inf))
            why = "narrower remaining band"
        mark(side, "side", why)
        mark(rest[0] if rest[1] == side else rest[1], "back",
             "remaining view by elimination")
    elif len(rest) == 1:
        i = rest[0]
        if _flag(ev(i), "detected") or _flag(ev(i), "eye_single"):
            mark(i, "side", "face/one eye shown beside the front view")
        else:
            mark(i, "back", "no face or eye evidence beside the front")
    elif len(rest) >= 3:
        side_cands = [
            i for i in rest
            if _flag(ev(i), "eye_single")
            or (_flag(ev(i), "detected")
                and (_face_aspect(ev(i)) or 1.0) < PROFILE_FACE_ASPECT)]
        if side_cands:
            def _side_key(i):
                aspect = _face_aspect(ev(i))
                if aspect is None:
                    aspect = _band_aspect(bands[i])
                return aspect if aspect is not None else math.inf
            side = min(side_cands, key=_side_key)
            mark(side, "side", "profile evidence among extra views")
            rest.remove(side)
        back_cands = [i for i in rest
                      if not _flag(ev(i), "detected")
                      and not _flag(ev(i), "eye_single")]
        if back_cands:
            def _back_key(i):
                aspect = _band_aspect(bands[i])
                # Widest usable band wins the back; an unusable
                # band sorts last, never as the widest.
                return (_score(ev(i)),
                        -aspect if aspect is not None else math.inf)
            back = min(back_cands, key=_back_key)
            mark(back, "back",
                 "no face or eye evidence among extra views")
            rest.remove(back)

    for i in range(n):
        if labels[i] is None:
            labels[i] = f"view {i + 1}"
            evidence[i] = "no distinguishing view evidence"
    # Name present-but-unusable evidence that was ignored, so a
    # label decided without it is diagnosable from the manifest.
    for i in range(n):
        record = records[i] if i < len(records) else {}
        ignored = _ignored_evidence(record, bands[i])
        if ignored:
            evidence[i] += ("; ignored unusable evidence: "
                            + ", ".join(ignored))
    return labels, evidence
