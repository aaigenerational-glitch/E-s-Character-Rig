"""Training scorecards (audit D6): which rounds helped which part family.

``training/scorecards/`` holds two incompatible schemas side by side
with nothing to read them together:

* pipeline cards (``training/evaluate.py``): ``mean_iou_full`` over
  sided parts (``arm-l``, ``iris-r`` ...), scored on a named split
  (``val`` portrait, ``val_fb`` full-body);
* U-Net cards (``training/train_unet.py``): ``per_class`` over unsided
  classes, ``val_miou``, plus optional ``per_class_fb``.

Comparing headline means across schemas, or across splits, is how a
round that helped reads as a regression: stored ``round4`` is
``val_fb`` (mean 0.414, leg/footwear parts added, face features tiny
at full-body scale) sitting between ``round3_modelmasks`` (``val``,
0.471) and ``round4_final`` (``val``, 0.516).  This module normalises
both schemas, groups parts into families, refuses headline comparison
across kind/split/part-set (common-part deltas are shown, labelled),
and provides the regression gate the next training round must pass
before its checkpoint replaces the current one.  Read-only: it never
trains, never rewrites a stored card.

Unknown/combined part names (strict QA gate 10, cycle 5276) are
named per card as ``section_problems``: a card scoring
``front hair combined`` as one part filed it under family
"other" and, with the same joined part on both sides, passed the
next-round gate clean -- a joined piece is not its own section,
so its IoU is not a measurement the gate may certify, and a
recorded-gap part no carve emits is a new contract to name, not
a score to pass (loop cycle 5284, mirror of corpus 5283).

CLI: ``python -m amvcharsplit scorecards [dir] [--json] [--out FILE]
[--gate BASELINE_JSON CANDIDATE_JSON]`` (default dir
``training/scorecards`` beside the repo root when present).
"""
import glob
import json
import math
import os
import re

from .taxonomy import CLASSES, parse_layer_name

# Scorecard families by canonical taxonomy base (loop cycle 5247).
# The old literal table listed only the spellings stored cards
# already carried, so every other emitted class -- hair strand,
# blush, hands, sleeve, collar, bodice, bottomwear/skirt, belt,
# glasses, headwear, scene plates -- and every alias/view/piece/
# capitalised spelling (ears-l, legs, iris-l (full circle),
# front topwear) fell into "other", which family_means dropped
# entirely: a candidate trading bottomwear + both sleeves away
# (-0.04 each, under the per-part line) passed the family gate
# with family_delta garment 0.0.  Family names for the stored
# parts are unchanged, so stored family means do not move.
# Recorded GAP bases (handwear/accessory) stay "other" on
# purpose, mirroring colorize: no carve emits them, and a card
# scoring one is a new contract to name, not to file away.
# Hosiery (emitted cycle 5363) is garment.
FAMILIES = {
    "hair": ("hair strand", "front hair", "back hair", "hair base"),
    "face": ("face", "ear", "neck", "nose", "mouth", "blush"),
    "eyes": ("eyewhite", "iris", "eyelash", "eyebrow"),
    "body": ("arm", "hands", "leg"),
    "garment": ("topwear", "sleeve", "collar", "bodice",
                "bottomwear", "footwear", "hosiery"),
    "accessory": ("belt", "glasses", "headwear"),
    "scene": ("background", "prop"),
}
_BASE_FAMILY = {base: fam for fam, bases in FAMILIES.items()
                for base in bases}
# Legacy synth spellings the taxonomy registry does not carry.
_LEGACY_HAIR = re.compile(r"(hair|tail|fall)(-[lr])?$")

# Next-round regression gate tolerances (IoU points).  A candidate
# that trades a whole family away for a mean gain is not an
# improvement under John's every-piece-its-own-section standard.
GATE_MEAN_DROP = 0.005
GATE_FAMILY_DROP = 0.02
GATE_PART_DROP = 0.05


def family_of(part):
    """Scorecard family for a part name, resolved through the
    taxonomy so sided/alias/view/piece/capitalised/full-circle
    spellings land with their class.  Unknown and recorded-gap
    names are "other" -- visible in family_means, never silently
    filed as a part they are not."""
    if not isinstance(part, str):
        return "other"
    base = parse_layer_name(part)["base"]
    if base is not None:
        if CLASSES[base][2] != "emitted":
            return "other"
        return _BASE_FAMILY.get(base, "other")
    if _LEGACY_HAIR.fullmatch(" ".join(part.lower().split())):
        return "hair"
    return "other"


def _part_problem(name):
    """Why a scored part is not its own section, or None.

    Strict QA gate 10's name test (cycle 5276), mirrored from
    the corpus index (5283): the name resolves to no taxonomy
    class (retrying past a ``view N`` sheet label, as gate 10
    does), or resolves only to a recorded gap no carve emits.
    Scorecards carry no ``combined_from``/``kind``, so a join
    can only arrive as its name.  The legacy synth hair
    spellings family_of already files as hair stay clean: they
    are this module's recorded contract, not a join.
    """
    if not isinstance(name, str):
        return f"{name!r}: part name is not a string"
    parsed = parse_layer_name(name)
    if parsed["base"] is None:
        parts = name.split(" ", 2)
        if len(parts) == 3 and parts[0].lower() == "view" \
                and parts[1].isdigit():
            retry = parse_layer_name(parts[2])
            if retry["base"] is not None:
                parsed = retry
    if parsed["base"] is None:
        if _LEGACY_HAIR.fullmatch(" ".join(name.lower().split())):
            return None
        return (f"{name!r}: unknown section (combined/lookalike "
                f"name, scored as one part, not its own section)")
    if CLASSES[parsed["base"]][2] != "emitted":
        return (f"{name!r}: recorded-gap section "
                f"({parsed['base']!r} is not emitted by any "
                f"carve; scoring it is a new contract to name)")
    return None


def section_problems(card):
    """Section problems of a normalised (or hand-built) card,
    derived from its part names so a stale or missing stored
    field can never hide a joined part from the gate."""
    if not isinstance(card, dict) \
            or not isinstance(card.get("parts"), dict):
        return []
    return [p for name in card["parts"]
            if (p := _part_problem(name))]


def _iou(value, path, field):
    """One IoU score: a real number in [0, 1], nothing else.

    NaN is the dangerous shape: every gate comparison against it
    is False, so a NaN candidate read as "no regression" and
    passed.  Bools, strings, infinities and out-of-range values
    are likewise not measurements.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{path}: {field} is not an IoU in "
                         f"[0, 1]: {value!r}")
    return float(value)


def _parts(raw_parts, path, field, skip_underscore=False):
    if not isinstance(raw_parts, dict):
        raise ValueError(f"{path}: {field} is not an object of "
                         f"part scores: {raw_parts!r}")
    parts = {}
    for name, value in raw_parts.items():
        if skip_underscore and name.startswith("_"):
            continue
        if not name:
            raise ValueError(f"{path}: {field} has an empty "
                             f"part name")
        parts[name] = _iou(value, path, f"{field}[{name!r}]")
    if not parts:
        raise ValueError(f"{path}: {field} has no part scores; "
                         f"an empty card is not a measurement")
    return parts


def load_card(path):
    """Normalise one stored card; unusable cards raise ValueError.

    Wrong shapes and unusable scores (NaN, bool, out of [0, 1],
    empty part set, missing U-Net mean) are refused by name
    rather than normalised into a card the gate can pass.
    """
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: scorecard is not a JSON object")
    tag = raw.get("tag")
    if tag is None or tag == "":
        tag = os.path.splitext(os.path.basename(path))[0]
    elif not isinstance(tag, str):
        raise ValueError(f"{path}: tag is not a string: {tag!r}")
    if "mean_iou_full" in raw and "per_class" in raw:
        raise ValueError(f"{path}: both pipeline (mean_iou_full) "
                         f"and U-Net (per_class) schemas present; "
                         f"refusing to guess which measurement "
                         f"this is")
    if "mean_iou_full" in raw:
        split = raw.get("split", "?")
        if not isinstance(split, str) or not split:
            raise ValueError(f"{path}: split is not a non-empty "
                             f"string: {split!r}")
        n = raw.get("n")
        if n is not None and (isinstance(n, bool)
                              or not isinstance(n, int) or n <= 0):
            raise ValueError(f"{path}: n is not a positive "
                             f"integer: {n!r}")
        parts = _parts(raw["mean_iou_full"], path, "mean_iou_full",
                       skip_underscore=True)
        mean = raw["mean_iou_full"].get("_mean")
        return {"tag": tag, "kind": "pipeline",
                "split": split, "n": n,
                "parts": parts,
                "section_problems": section_problems(
                    {"parts": parts}),
                "mean": (_iou(mean, path, "mean_iou_full['_mean']")
                         if mean is not None else
                         sum(parts.values()) / len(parts)),
                "path": path}
    if "per_class" in raw:
        if "val_miou" not in raw:
            raise ValueError(f"{path}: per_class card has no "
                             f"val_miou; refusing to invent a "
                             f"mean of 0.0")
        cards = [{"tag": tag, "kind": "unet", "split": "val",
                  "n": None,
                  "parts": _parts(raw["per_class"], path,
                                  "per_class"),
                  "mean": _iou(raw["val_miou"], path, "val_miou"),
                  "path": path,
                  "data": raw.get("data"), "epochs":
                  raw.get("epochs")}]
        if "per_class_fb" in raw:
            if "val_fb_miou" not in raw:
                raise ValueError(f"{path}: per_class_fb card has "
                                 f"no val_fb_miou; refusing to "
                                 f"invent a mean of 0.0")
            cards.append(
                {"tag": tag + " (fb)", "kind": "unet",
                 "split": "val_fb", "n": None,
                 "parts": _parts(raw["per_class_fb"], path,
                                 "per_class_fb"),
                 "mean": _iou(raw["val_fb_miou"], path,
                              "val_fb_miou"),
                 "path": path, "data": raw.get("data"),
                 "epochs": raw.get("epochs")})
        for card in cards:
            card["section_problems"] = section_problems(card)
        return cards
    raise ValueError(f"{path}: unrecognised scorecard schema "
                     f"(keys: {sorted(raw)})")


def load_dir(directory):
    if not os.path.isdir(directory):
        return [], [f"{directory}: not a directory; no "
                    f"scorecards read"]
    cards, problems = [], []
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        try:
            loaded = load_card(path)
        except (OSError, ValueError) as e:
            problems.append(str(e))
            continue
        cards.extend(loaded if isinstance(loaded, list)
                     else [loaded])
    return cards, problems


def family_means(card):
    out = {}
    # "other" is reported too: an unknown/gap part that vanishes
    # from the family table also vanishes from the gate's family
    # delta, which is how a whole traded-away family passed.
    for fam in list(FAMILIES) + ["other"]:
        vals = [v for p, v in card["parts"].items()
                if family_of(p) == fam]
        if vals:
            out[fam] = sum(vals) / len(vals)
    return out


def comparable(a, b):
    """Headline-comparable only within kind + split + part set."""
    reasons = []
    if a["kind"] != b["kind"]:
        reasons.append(f"kind {a['kind']} vs {b['kind']}")
    if a["split"] != b["split"]:
        reasons.append(f"split {a['split']} vs {b['split']}")
    if set(a["parts"]) != set(b["parts"]):
        only_a = sorted(set(a["parts"]) - set(b["parts"]))
        only_b = sorted(set(b["parts"]) - set(a["parts"]))
        reasons.append(f"part set differs (only {a['tag']}: "
                       f"{only_a}; only {b['tag']}: {only_b})")
    return (not reasons), reasons


def compare(a, b):
    """Delta b-a per part/family; headline only if comparable."""
    ok, reasons = comparable(a, b)
    common = sorted(set(a["parts"]) & set(b["parts"]))
    part_delta = {p: b["parts"][p] - a["parts"][p] for p in common}
    fam_a, fam_b = family_means(a), family_means(b)
    fam_delta = {}
    for fam in sorted(set(fam_a) & set(fam_b)):
        shared = [p for p in common if family_of(p) == fam]
        if shared:
            fam_delta[fam] = (sum(b["parts"][p] for p in shared) -
                              sum(a["parts"][p] for p in shared)) \
                / len(shared)
    identical = [p for p in common if part_delta[p] == 0.0]
    return {"from": a["tag"], "to": b["tag"], "comparable": ok,
            "incomparable_reasons": reasons,
            "mean_delta": (b["mean"] - a["mean"]) if ok else None,
            "common_part_mean_delta": (
                sum(part_delta.values()) / len(part_delta)
                if part_delta else None),
            "part_delta": part_delta, "family_delta": fam_delta,
            "identical_parts": identical,
            "section_problems": {"from": section_problems(a),
                                 "to": section_problems(b)}}


def _card_problem(card):
    """Why a normalised card is unusable, or None.

    load_card refuses these shapes, but gate() is also called on
    hand-built cards; a NaN/empty/out-of-range card must fail
    here too, never pass by making every comparison False.
    """
    if not isinstance(card, dict):
        return f"not a card object: {card!r}"
    try:
        parts = card["parts"]
        _iou(card["mean"], card.get("path", card.get("tag", "?")),
             "mean")
        if not isinstance(parts, dict) or not parts:
            return "no part scores"
        for name, value in parts.items():
            _iou(value, card.get("path", card.get("tag", "?")),
                 f"parts[{name!r}]")
    except (KeyError, TypeError, ValueError) as e:
        return str(e)
    return None


def gate(baseline, candidate):
    """Next-round gate: candidate must not regress vs baseline."""
    unusable = [f"{role} card unusable: {problem}"
                for role, card in (("baseline", baseline),
                                   ("candidate", candidate))
                if (problem := _card_problem(card))]
    if unusable:
        return {"pass": False, "comparable": False,
                "failures": unusable,
                "from": (baseline.get("tag")
                         if isinstance(baseline, dict) else None),
                "to": (candidate.get("tag")
                       if isinstance(candidate, dict) else None)}
    # A joined/unknown/gap part on either side fails the gate
    # even when both cards score it identically: identical
    # joined measurements are still not measurements of a
    # section, and the candidate checkpoint must not replace
    # the current one on their strength.
    section_failures = [
        f"{role} section problem: {problem}"
        for role, card in (("baseline", baseline),
                           ("candidate", candidate))
        for problem in section_problems(card)]
    ok, reasons = comparable(baseline, candidate)
    if not ok:
        return {"pass": False, "comparable": False,
                "failures": section_failures
                + ["not comparable: " + "; ".join(reasons)],
                "from": baseline["tag"], "to": candidate["tag"]}
    cmp_ = compare(baseline, candidate)
    failures = list(section_failures)
    if cmp_["mean_delta"] < -GATE_MEAN_DROP:
        failures.append(f"mean {cmp_['mean_delta']:+.3f} "
                        f"(< -{GATE_MEAN_DROP})")
    for fam, d in sorted(cmp_["family_delta"].items()):
        if d < -GATE_FAMILY_DROP:
            failures.append(f"family {fam} {d:+.3f} "
                            f"(< -{GATE_FAMILY_DROP})")
    for part, d in sorted(cmp_["part_delta"].items()):
        if d < -GATE_PART_DROP:
            failures.append(f"part {part} {d:+.3f} "
                            f"(< -{GATE_PART_DROP})")
    return {"pass": not failures, "comparable": True,
            "failures": failures, "from": baseline["tag"],
            "to": candidate["tag"], "mean_delta": cmp_["mean_delta"],
            "family_delta": cmp_["family_delta"]}


def summarise(cards):
    """Chains per (kind, split), consecutive deltas, weakest parts."""
    chains = {}
    for card in cards:
        chains.setdefault((card["kind"], card["split"]),
                          []).append(card)
    out = {"chains": {}, "weakest": {}}
    for key, chain in sorted(chains.items()):
        label = f"{key[0]}/{key[1]}"
        out["chains"][label] = {
            "cards": [{"tag": c["tag"], "mean": c["mean"],
                       "n": c["n"],
                       "families": family_means(c),
                       "section_problems": section_problems(c)}
                      for c in chain],
            "steps": [compare(a, b) for a, b in
                      zip(chain, chain[1:])],
        }
        last = chain[-1]
        out["weakest"][label] = {
            "tag": last["tag"],
            "parts": sorted(last["parts"].items(),
                            key=lambda kv: kv[1])[:6]}
    return out


def format_report(cards, problems):
    summary = summarise(cards)
    lines = ["training scorecards: "
             f"{len(cards)} cards, {len(problems)} unreadable"]
    for p in problems:
        lines.append(f"  ! {p}")
    for label, chain in summary["chains"].items():
        lines.append(f"\n[{label}]")
        for c in chain["cards"]:
            fams = " ".join(f"{k}={v:.3f}" for k, v in
                            sorted(c["families"].items()))
            lines.append(f"  {c['tag']:24s} mean={c['mean']:.3f} "
                         f"{fams}")
            for problem in c["section_problems"]:
                lines.append(f"  ! {c['tag']}: section problem: "
                             f"{problem}")
        for step in chain["steps"]:
            if step["comparable"]:
                head = f"mean {step['mean_delta']:+.3f}"
            else:
                head = ("NOT headline-comparable ("
                        + "; ".join(step["incomparable_reasons"])
                        + f"); common-part mean "
                          f"{step['common_part_mean_delta']:+.3f}")
            fams = " ".join(f"{k}={v:+.3f}" for k, v in
                            sorted(step["family_delta"].items()))
            lines.append(f"    {step['from']} -> {step['to']}: "
                         f"{head}; families {fams}")
            if step["identical_parts"]:
                lines.append(
                    f"      {len(step['identical_parts'])} parts "
                    f"byte-identical (not re-measured or truly "
                    f"unchanged): {step['identical_parts']}")
    for label, weak in summary["weakest"].items():
        parts = ", ".join(f"{p}={v:.3f}" for p, v in weak["parts"])
        lines.append(f"\nweakest in latest {label} "
                     f"({weak['tag']}): {parts}")
    lines.append(
        "\nnext-round gate: same kind+split+part set required; "
        f"mean drop >{GATE_MEAN_DROP}, family drop "
        f">{GATE_FAMILY_DROP} or part drop >{GATE_PART_DROP} "
        "fails the round.")
    return "\n".join(lines)
