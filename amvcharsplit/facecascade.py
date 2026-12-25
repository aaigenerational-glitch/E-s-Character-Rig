"""Face/eye/brow/glasses cascade record (audit C1).

Stored-evidence mining (2026-12-14): the face cascade's warnings
are the most repeated in the corpus -- "Eyebrow r: no brow stroke
found" (110 manifests), "No face skin region classified" (105),
"Eye l: no iris-coloured blob found in its zone" (75) -- but each
warning records only THAT a stage failed, never WHY, and several
stages fail with no record at all:

- an eye zone under 200 px is skipped silently (no eye, and then
  no brow either, because the brow fallback needs the eye);
- the iris scan's size/aspect filter drops every coloured
  component before the warning is written, so "no iris-coloured
  blob" cannot separate "no coloured pixels" (pale/grey iris,
  hair over the eye) from "blob present but 180 px" (small face,
  threshold too high) from "blob present but wrong aspect"
  (glasses frame / fringe merged into the iris colour);
- the brow fallback's no-eye / band-too-small / band-empty exits
  are silent, so a missing brow has no recorded absence reason;
- nose / mouth / blush absence is silent.

This module is the cascade's outcome record: every feature stage
appends one entry (found / rescued / rehomed / covered / absent,
with the reason and the evidence numbers), and the record is
stored in the manifest provenance on EVERY split -- success or
not -- so the next mining pass can tell which stage actually
breaks, on which images, instead of re-reading bare warnings.

`classify_iris_components` also owns the iris blob choice itself
(largest component passing the historical >=250 px and
0.4 < w/h < 2.4 filter, first on ties) so the diagnosis can
never disagree with the selection it describes.
"""

import math
import numbers

FACE_CASCADE_VERSION = 1

# Historical iris-blob filter (split.py eye scan).  Kept here as
# the single source so selection and diagnosis stay in lockstep.
IRIS_MIN_PX = 250
IRIS_ASPECT_MIN = 0.4
IRIS_ASPECT_MAX = 2.4
EYE_ZONE_MIN_PX = 200

OUTCOMES = ("found", "rescued", "rehomed", "covered", "absent")
_MISSING_OUTCOMES = ("absent", "covered")


def _count(value, what, minimum):
    """A pixel count / extent: integral, finite, non-bool."""
    if isinstance(value, bool) or not isinstance(
            value, numbers.Real):
        raise ValueError(f"unusable {what}: {value!r}")
    if isinstance(value, numbers.Integral):
        value = int(value)
    elif not math.isfinite(value) or int(value) != value:
        raise ValueError(f"unusable {what}: {value!r}")
    else:
        value = int(value)
    if value < minimum:
        raise ValueError(f"unusable {what}: {value!r}")
    return value


def _bound(value, what):
    """An aspect bound: finite, non-bool, non-negative."""
    if isinstance(value, bool) or not isinstance(
            value, numbers.Real) or not math.isfinite(value) \
            or value < 0:
        raise ValueError(f"unusable {what}: {value!r}")
    return float(value)


def classify_iris_components(components, min_px=IRIS_MIN_PX,
                             aspect_min=IRIS_ASPECT_MIN,
                             aspect_max=IRIS_ASPECT_MAX):
    """Choose the iris blob and name why the rest were rejected.

    `components` is an iterable of (px, width, height) for every
    coloured component in the eye zone.  Returns a JSON-ready
    dict: the chosen index (largest plausible, first on ties --
    the historical selection), or a named cause when nothing is
    plausible.  The cause reflects the BINDING constraint among
    near misses: a component that passes size but fails aspect
    makes aspect binding, and vice versa.
    """
    if components is None or isinstance(
            components, (str, bytes, dict)):
        raise ValueError(
            f"unusable components: {components!r}")
    min_px = _count(min_px, "min_px", 1)
    aspect_min = _bound(aspect_min, "aspect_min")
    aspect_max = _bound(aspect_max, "aspect_max")
    if aspect_min >= aspect_max:
        raise ValueError(
            f"unusable aspect bounds: {aspect_min!r}.."
            f"{aspect_max!r}")
    comps = []
    for comp in components:
        if isinstance(comp, (str, bytes, dict)):
            raise ValueError(f"unusable component: {comp!r}")
        try:
            px, w, h = comp
        except TypeError:
            raise ValueError(
                f"unusable component: {comp!r}") from None
        except ValueError:
            raise ValueError(
                f"unusable component: {comp!r}") from None
        comps.append((_count(px, "component px", 0),
                      _count(w, "component width", 1),
                      _count(h, "component height", 1)))
    rec = {
        "components": len(comps),
        "largest_px": max((c[0] for c in comps), default=0),
        "min_px": int(min_px),
        "plausible": 0,
        "rejected_too_small": 0,
        "rejected_wrong_aspect": 0,
        "chosen_index": None,
        "chosen_px": None,
        "cause": None,
        "detail": "",
    }
    if not comps:
        rec["cause"] = "no-coloured-components"
        rec["detail"] = ("no coloured component in the eye zone "
                         "at all")
        return rec
    size_binding = False
    aspect_binding = False
    best = None
    for i, (px, w, h) in enumerate(comps):
        aspect = w / max(h, 1)
        size_ok = px >= min_px
        aspect_ok = aspect_min < aspect < aspect_max
        if size_ok and aspect_ok:
            rec["plausible"] += 1
            if best is None or px > comps[best][0]:
                best = i
            continue
        if not size_ok:
            rec["rejected_too_small"] += 1
            if aspect_ok:
                size_binding = True
        if not aspect_ok:
            rec["rejected_wrong_aspect"] += 1
            if size_ok:
                aspect_binding = True
    if best is not None:
        rec["chosen_index"] = best
        rec["chosen_px"] = comps[best][0]
        rec["cause"] = "chosen"
        rec["detail"] = (f"iris blob {comps[best][0]} px chosen "
                         f"from {rec['plausible']} plausible of "
                         f"{len(comps)} coloured components")
        return rec
    if size_binding and aspect_binding:
        rec["cause"] = "too-small-and-wrong-aspect"
    elif size_binding:
        rec["cause"] = "all-too-small"
    elif aspect_binding:
        rec["cause"] = "all-wrong-aspect"
    else:
        # Every component fails both filters: neither constraint
        # alone is binding, the zone holds only specks/streaks.
        rec["cause"] = "only-specks-or-streaks"
    rec["detail"] = (
        f"{len(comps)} coloured component(s), largest "
        f"{rec['largest_px']} px (min {min_px}), "
        f"{rec['rejected_too_small']} too small, "
        f"{rec['rejected_wrong_aspect']} wrong aspect "
        f"({rec['cause']})")
    return rec


def cascade_entry(feature, outcome, reason, **evidence):
    """One cascade stage outcome.  Evidence values must stay
    JSON-serialisable (ints/floats/strings/bools)."""
    if not isinstance(feature, str) or not feature.strip():
        raise ValueError(f"unusable cascade feature: {feature!r}")
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown cascade outcome: {outcome!r}")
    if not isinstance(reason, str):
        raise ValueError(f"unusable cascade reason: {reason!r}")
    entry = {"feature": feature, "outcome": outcome,
             "reason": reason}
    for key, value in evidence.items():
        if isinstance(value, bool) or value is None or \
                isinstance(value, str):
            entry[key] = value
        elif isinstance(value, numbers.Integral):
            entry[key] = int(value)
        elif isinstance(value, numbers.Real):
            if not math.isfinite(value):
                raise ValueError(
                    f"unusable cascade evidence {key}: "
                    f"{value!r}")
            entry[key] = round(float(value), 4)
        else:
            raise ValueError(
                f"unusable cascade evidence {key}: {value!r}")
    return entry


def summarise_cascade(entries):
    """Fold stage entries into the manifest record.

    The last entry per feature is its verdict (a feature can be
    rehomed then found, e.g. glasses); `missing` names every
    feature whose final outcome is absent/covered, so a missing
    part always carries its reason instead of vanishing.
    """
    if entries is None or isinstance(
            entries, (str, bytes, dict)):
        raise ValueError(f"unusable cascade entries: {entries!r}")
    entries = list(entries)
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(
                f"unusable cascade entry: {entry!r}")
        feature = entry.get("feature")
        if not isinstance(feature, str) or not feature.strip():
            raise ValueError(
                f"unusable cascade feature: {feature!r}")
        if entry.get("outcome") not in OUTCOMES:
            raise ValueError(
                "unknown cascade outcome: "
                f"{entry.get('outcome')!r}")
        if not isinstance(entry.get("reason"), str):
            raise ValueError(
                "unusable cascade reason: "
                f"{entry.get('reason')!r}")
    final = {}
    for entry in entries:
        final[entry["feature"]] = entry
    found = sorted(f for f, e in final.items()
                   if e["outcome"] not in _MISSING_OUTCOMES)
    missing = sorted(f for f, e in final.items()
                     if e["outcome"] in _MISSING_OUTCOMES)
    parts = []
    for feature in missing:
        e = final[feature]
        parts.append(f"{feature} {e['outcome']} ({e['reason']})")
    one_line = (f"{len(found)} feature(s) present, "
                f"{len(missing)} missing"
                + (": " + "; ".join(parts) if parts else ""))
    return {
        "version": FACE_CASCADE_VERSION,
        "entries": entries,
        "final": {f: {"outcome": e["outcome"],
                      "reason": e["reason"]}
                  for f, e in sorted(final.items())},
        "found": found,
        "missing": missing,
        "one_line": one_line,
    }
