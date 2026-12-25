"""Tier 1 deterministic flat-cel colorization (PLAN_v08 Step 1 / colorize
engine, loop cycle 40).

A black-and-white manga source has no hue to recover, so Tier 1 does
not guess colours per pixel: it applies a per-class PALETTE as a
multiply over each layer's OWN luminance. White paper becomes the
flat palette colour, black ink stays black, and shading gradients and
screentone dots survive as darker shades of the same colour -- the
flat-cel look, with zero cross-part bleeding, because the colour is
applied per layer AFTER segmentation, never to the whole image.

The palette is the character's colour design sheet (Dai et al. 2024,
"Paint Bucket Colorization Using Anime Character Color Design
Sheets", arXiv:2410.19424 -- one palette per character, stored in
the manifest): DEFAULT_PALETTE below is the built-in sheet, and a
caller may override any class by name or id. Tier 2 (a future cycle)
may run a model pass per layer with the Tier-1 flat colour as the
hint (Style2Paints V4 auto mode, or StencilTorch with the flat colour
as hint + the layer mask as stencil mask -- see the loop state file,
cycle 39); Tier 1 stays the deterministic fallback either way.

MEASUREMENT NOTE: strict QA (qa.py) derives its Gate 2 colour
prototypes from the layer pixels themselves, so a colorized split's
fail count is measured on a different colour ruler than a B&W
split's. A colorized sheet's QA number is NOT comparable to the
loop's B&W best (77) and never replaces it -- the loop best is
judged on the default command, without --colorize.

Pure numpy, no model, no network, no memory-gate issue: a full-canvas
RGBA pass is a few float32 temporaries (a 512x512 layer is ~4 MB).
"""

import json
import math
import numbers
import os
import re
from collections import Counter

import numpy as np

from .taxonomy import parse_layer_name

# Class ids 0-16 mirror training/synth.py CLASS_OF (the 17-class
# taxonomy). Keep NAME_TO_CLASS in step with it: tests/test_colorize.py
# asserts every shared name maps to the same id in both modules.
# Ids 17+ are palette-only classes for emitted layers the synth
# taxonomy never had (audit C7, loop cycle 5141): mining 8,662 stored
# manifest layers showed 2,088 (24%) silently got NO palette --
# skirt (252), blush (307), sleeve (221), glasses (80), collar (38),
# headwear (28), bodice (23) and every view-prefixed sheet layer
# ("front topwear", "back back hair", ...) -- so a B&W sheet split
# with --colorize shipped mostly uncoloured, and "front hair strand"
# even resolved to the hair-base class. Name resolution now goes
# through taxonomy.parse_layer_name (view/side/piece/alias aware).
CLASS_NAMES = {
    0: "background", 1: "hair", 2: "neck", 3: "topwear", 4: "arm",
    5: "ear", 6: "face", 7: "hair base", 8: "hair strand",
    9: "eyewhite", 10: "iris", 11: "eyelash", 12: "eyebrow",
    13: "nose", 14: "mouth", 15: "leg", 16: "footwear",
    17: "blush", 18: "bottomwear", 19: "accessory",
}

SKIN = (255, 226, 198)
HAIR = (96, 64, 48)

# The built-in colour design sheet: classic anime defaults. Hair is
# dark brown (sheet3's hair is black ink on paper -- its luminance
# already reads dark, so the multiply keeps it dark brown, not
# muddy); topwear deep red; footwear dark navy; iris blue.
DEFAULT_PALETTE = {
    1: HAIR,
    2: SKIN,
    3: (150, 40, 50),
    4: SKIN,
    5: SKIN,
    6: SKIN,
    7: HAIR,
    8: HAIR,
    9: (255, 255, 255),
    10: (60, 110, 200),
    11: (45, 35, 35),
    12: HAIR,
    13: SKIN,
    14: (198, 84, 92),
    15: SKIN,
    16: (52, 56, 84),
    17: (244, 160, 160),   # blush: soft pink
    18: (64, 72, 120),     # bottomwear/skirt: navy, distinct from top
    19: (70, 60, 55),      # accessory (glasses/headwear): dark frames
}
# Class 0 (background plate) deliberately has NO palette entry: the
# plate stays as-is (paper white), it is not a character part.

# Layer name -> class id. Mirrors training/synth.py CLASS_OF, plus
# split.py's own spellings: "hair strand 02" (taxonomy A11;
# pre-A11 "Hair strand 02" resolves through the taxonomy parser),
# "front hair" (the fringe mass; class 7, same as "hair base"),
# "ears-l/r" (the emitted spelling of the ear class -- without
# these entries ears silently got no palette),
# "iris-l (full circle)", "*_inpainted" completion twins.  Only
# the twin-tail entries (tail/fall) have no taxonomy base; the
# rest are the synth-mirror record, resolved via BASE_TO_CLASS.
NAME_TO_CLASS = {
    "back hair": 1, "tail-l": 1, "tail-r": 1, "fall-l": 1,
    "fall-r": 1, "neck": 2, "topwear": 3,
    "arm-l": 4, "arm-r": 4,
    "ear-l": 5, "ear-r": 5, "ears-l": 5, "ears-r": 5,
    "face": 6, "hair base": 7, "front hair": 7,
    "eyewhite-l": 9, "eyewhite-r": 9, "iris-l": 10, "iris-r": 10,
    "eyelash-l": 11, "eyelash-r": 11, "eyebrow-l": 12, "eyebrow-r": 12,
    "nose": 13, "mouth": 14, "leg-l": 15, "leg-r": 15,
    "footwear-l": 16, "footwear-r": 16,
}

COLORIZE_VERSION = "1.0"
ENGINE_TAG = "flat-cel-tier1"


def _normalize_name(name):
    """Strip the suffixes split.py appends to completion twins."""
    nm = name.strip()
    if nm.endswith("_inpainted"):
        nm = nm[: -len("_inpainted")]
    if nm.endswith(" (full circle)"):
        nm = nm[: -len(" (full circle)")]
    return nm


# Canonical taxonomy base -> palette class id. Every EMITTED base
# maps except the scene pair (prop/background stay uncoloured by
# design); recorded GAP bases (handwear/accessory) map to None
# on purpose -- no carve emits them, and if one ever does,
# silently colouring gloves as skin would hide the new contract.
# Hosiery (emitted cycle 5363) takes the leg palette class.
# Sleeve/collar/bodice are topwear-family garment (taxonomy), hands
# are skin, belt is footwear-family accessory (taxonomy).
BASE_TO_CLASS = {
    "hair strand": 8, "front hair": 7, "back hair": 1, "hair base": 7,
    "face": 6, "neck": 2, "ear": 5, "iris": 10, "eyewhite": 9,
    "eyelash": 11, "eyebrow": 12, "nose": 13, "mouth": 14,
    "blush": 17, "arm": 4, "hands": 4, "leg": 15,
    "sleeve": 3, "topwear": 3, "collar": 3, "bodice": 3,
    "bottomwear": 18, "belt": 16, "footwear": 16, "hosiery": 15,
    "glasses": 19, "headwear": 19,
    "prop": None, "background": None,
}


# Twin-tail legacy grammar (see class_id_for_layer): the only
# spellings with no taxonomy base that still earn a palette.
_LEGACY_HAIR_RE = re.compile(
    r"^(?:(?:front|back|side|view \d+) )?"
    r"(?:tail|fall)-[lr](?: piece \d+| \d+)?$")


def class_id_for_layer(name):
    """Class id for a split layer name, or None if it has no palette.

    Resolution goes through the taxonomy parser, so view prefixes
    ("front topwear", "back back hair"), sides, piece numbers,
    aliases ("skirt" -> bottomwear, "ears-l" -> ear) and the
    _inpainted / (full circle) suffixes all resolve to the same
    class as the bare name. "background" (the plate) and "prop"
    return None so they are left exactly as split -- the plate
    stays paper white and a prop keeps its B&W tones. Unknown and
    recorded-gap names also return None: visible in palette_coverage
    instead of silently coloured as something they are not.  A
    non-string name is unusable input, not an unknown part: it
    raises ValueError instead of AttributeError deep in the parser
    (loop cycle 5195).
    """
    if not isinstance(name, str):
        raise ValueError(
            f"layer name must be a string, got "
            f"{type(name).__name__}: {name!r}")
    base = parse_layer_name(name)["base"]
    if base is not None:
        return BASE_TO_CLASS.get(base)
    # Legacy spellings the taxonomy registry does not carry
    # (twin-tails) still resolve, in the taxonomy name grammar:
    # optional view, tail/fall + side, optional piece.  Anything
    # else unknown stays unknown -- a user-combined layer ("front
    # hair combined", stored) or a lookalike ("hair strands",
    # "hair strandXYZ") is not the part it starts with, and
    # colouring it as that part hid it from palette_coverage
    # while its sibling combined layers missed (loop cycle 5253).
    nm = _normalize_name(name).lower()
    if _LEGACY_HAIR_RE.match(nm):
        return 1
    return None


def _joined_problem(name, layer):
    """Gate 10's joined test (loop cycle 5291): a recorded combine
    of several distinct constituents, or kind "combined" without a
    single constituent, is a joined piece even under a known name;
    a single-constituent combine is a rename and stays clean, as
    do duplicate constituents and a non-list combined_from. An
    unknown joined name carries both reasons, mirroring qa.py."""
    constituents = layer.get("combined_from")
    joined = (isinstance(constituents, list)
              and len({repr(c) for c in constituents}) > 1) \
        or (layer.get("kind") == "combined"
            and not (isinstance(constituents, list)
                     and len(constituents) == 1))
    if not joined:
        return None
    why = []
    if parse_layer_name(name)["base"] is None \
            and not _LEGACY_HAIR_RE.match(_normalize_name(name).lower()):
        why.append("unknown section (combined/lookalike name, "
                   "pixels unaccounted)")
    src = (f" of {constituents}"
           if isinstance(constituents, list) and constituents
           else "")
    why.append(f"combined layer{src} -- a joined piece, not its "
               "own section; not counted as colourable as that "
               "section")
    return f"{name!r}: " + "; ".join(why)


def palette_coverage(names):
    """Audit C7 validation: which layer names would --colorize miss?

    Takes an iterable of layer names (e.g. from stored manifests, no
    split needed) and returns counts plus the unmapped names split
    into by-design scene layers (prop/background) and genuine misses
    (unknown/gap names that would ship uncoloured without a word).
    A bare string is refused rather than iterated character by
    character ("face" read as four missed one-letter layers), and a
    non-string or blank entry counts as a named miss instead of
    crashing the audit (loop cycle 5195).
    """
    if isinstance(names, (str, bytes, dict)) or names is None:
        raise ValueError(
            f"layer names must be an iterable of strings, got "
            f"{type(names).__name__}: {names!r}")
    try:
        names = list(names)
    except TypeError:
        raise ValueError(
            f"layer names must be an iterable of strings, got "
            f"{type(names).__name__}: {names!r}")
    total = 0
    mapped = Counter()
    scene = Counter()
    missed = Counter()
    for name in names:
        total += 1
        if not isinstance(name, str) or not name.strip():
            missed[repr(name)] += 1
            continue
        cid = class_id_for_layer(name)
        if cid is not None:
            mapped[CLASS_NAMES[cid]] += 1
        elif parse_layer_name(name)["base"] in ("prop", "background"):
            scene[name] += 1
        else:
            missed[name] += 1
    return {
        "total": total,
        "mapped": sum(mapped.values()),
        "by_class": dict(mapped.most_common()),
        "scene_uncoloured": dict(scene.most_common()),
        "missed": dict(missed.most_common()),
        "missed_total": sum(missed.values()),
        # Joined pieces are a manifest-record judgement
        # (combined_from/kind), so name-only coverage never fills
        # these; coverage_for_path does (loop cycle 5291).
        "joined": {},
        "joined_total": 0,
    }


def coverage_for_path(path):
    """palette_coverage over a result dir's manifest, or every
    manifest.json under a root. Returns the coverage dict plus the
    manifest count and a problems list; a path with no manifest
    raises ValueError rather than reporting a clean zero.

    A manifest that cannot be audited -- corrupt JSON, a non-object
    manifest, layers missing/not a list/empty, a layer that is not
    an object or has no usable name -- is a named problem, never a
    crash and never a clean 0/0: this audit is run precisely
    because a stored result looks wrong, and one bad manifest under
    a root must not sink the readable ones (loop cycle 5195,
    mirror of the corpus/hard-negative audits)."""
    try:
        path = os.fspath(path)
    except TypeError:
        raise ValueError(
            f"path must be a string or path-like, got "
            f"{type(path).__name__}: {path!r}")
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    manifests = []
    if os.path.isfile(path):
        manifests = [path]
    elif os.path.isfile(os.path.join(path, "manifest.json")):
        manifests = [os.path.join(path, "manifest.json")]
    else:
        for dirpath, _dirs, files in os.walk(path):
            if "manifest.json" in files:
                manifests.append(os.path.join(dirpath, "manifest.json"))
        manifests.sort()
    if not manifests:
        raise ValueError(f"no manifest.json at or under {path!r}")
    names = []
    joined = Counter()
    problems = []
    for mp in manifests:
        try:
            with open(mp, encoding="utf-8") as fh:
                manifest = json.load(fh)
        except (OSError, ValueError) as exc:
            problems.append(f"{mp}: unreadable manifest ({exc})")
            continue
        if not isinstance(manifest, dict):
            problems.append(
                f"{mp}: manifest is not an object "
                f"({type(manifest).__name__}), layers not audited")
            continue
        layers = manifest.get("layers")
        if not isinstance(layers, list) or not layers:
            problems.append(
                f"{mp}: manifest has no usable layers list, "
                f"nothing audited")
            continue
        for i, layer in enumerate(layers):
            name = layer.get("name") if isinstance(layer, dict) else None
            if not isinstance(name, str) or not name.strip():
                problems.append(
                    f"{mp}: layer {i} has no usable name "
                    f"({name!r}), not audited")
                continue
            # A joined piece under a known name ("face"
            # combined_from face+neck, kind "combined") used to
            # count mapped to that section's palette with problems
            # [] -- colouring a join as one part, the exact hiding
            # cycle 5253 closed for combined NAMES (loop cycle
            # 5291, mirror of gate 10 / 5276). Name it, count it
            # joined, never mapped/scene/missed; a clean layer
            # sharing the name still audits normally.
            problem = _joined_problem(name, layer)
            if problem is not None:
                joined[name] += 1
                entry = f"{mp}: {problem}"
                if entry not in problems:
                    problems.append(entry)
                continue
            names.append(name)
    report = palette_coverage(names)
    report["total"] += sum(joined.values())
    report["joined"] = dict(joined.most_common())
    report["joined_total"] = sum(joined.values())
    report["manifests"] = len(manifests)
    report["problems"] = problems
    return report


def format_coverage(report):
    lines = [
        f"colorize coverage: {report['mapped']}/{report['total']} "
        f"layers mapped to a palette class"
        + (f" across {report['manifests']} manifest(s)"
           if "manifests" in report else ""),
    ]
    if report["by_class"]:
        lines.append("  by class: " + ", ".join(
            f"{k} {v}" for k, v in report["by_class"].items()))
    if report["scene_uncoloured"]:
        lines.append("  scene (uncoloured by design): " + ", ".join(
            f"{k} {v}" for k, v in report["scene_uncoloured"].items()))
    if report.get("joined"):
        lines.append(f"  JOINED {report['joined_total']} layer(s) "
                     "are joined pieces, not their own section:")
        lines.extend(f"    {v}x {k}"
                     for k, v in report["joined"].items())
    if report["missed"]:
        lines.append(f"  MISSED {report['missed_total']} layer(s) "
                     "would ship uncoloured:")
        lines.extend(f"    {v}x {k}" for k, v in report["missed"].items())
    else:
        lines.append("  missed: none")
    problems = report.get("problems") or []
    if problems:
        lines.append(f"  PROBLEMS {len(problems)} manifest/layer "
                     "shape(s) could not be audited:")
        lines.extend(f"    {p}" for p in problems)
    return "\n".join(lines)


def _validate_rgb(value):
    """An (r, g, b) triple of finite non-bool numbers in 0-255,
    rounded to ints.  Anything else is a named ValueError: a bool
    channel used to colour as 1, NaN/inf crashed with
    ValueError/OverflowError from round(), and a None/int/dict
    value crashed with TypeError -- all escaping the palette
    preflight, which catches only ValueError (loop cycle 5195)."""
    if isinstance(value, (str, bytes, dict)):
        raise ValueError(
            f"bad colour: {value!r} (want (r, g, b) 0-255)")
    try:
        channels = tuple(value)
    except TypeError:
        raise ValueError(
            f"bad colour: {value!r} (want (r, g, b) 0-255)")
    if len(channels) != 3:
        raise ValueError(
            f"bad colour: {value!r} (want (r, g, b) 0-255)")
    rgb = []
    for v in channels:
        if (isinstance(v, bool) or not isinstance(v, numbers.Real)
                or not math.isfinite(float(v))
                or not 0 <= float(v) <= 255):
            raise ValueError(
                f"bad colour: {value!r} (want (r, g, b) 0-255)")
        rgb.append(int(round(float(v))))
    return tuple(rgb)


def hex_of(rgb):
    """(r, g, b) -> "#rrggbb"."""
    r, g, b = _validate_rgb(rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _parse_colour(value):
    """A palette override value: "#rrggbb" or an (r, g, b) triple."""
    if isinstance(value, str):
        s = value.strip().lstrip("#")
        if len(s) != 6:
            raise ValueError(f"bad hex colour: {value!r} (want #rrggbb)")
        try:
            rgb = tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            raise ValueError(f"bad hex colour: {value!r} (want #rrggbb)")
        return rgb
    return _validate_rgb(value)


def resolve_palette(override=None):
    """Merge a user override over DEFAULT_PALETTE -> {class id: (r,g,b)}.

    Override keys are class names ("hair", "topwear", ...) or class
    ids (1, 3, ...); values are "#rrggbb" or (r, g, b). Unknown keys
    and bad values raise ValueError -- a typo'd palette must fail
    loudly, not silently colour the wrong part.
    """
    palette = dict(DEFAULT_PALETTE)
    if override is None:
        return palette
    if not isinstance(override, dict):
        # A non-object palette JSON (["hair"], "hair", 5) used to
        # crash here with AttributeError at layer-write time,
        # after the whole segmentation (loop cycle 5173); the
        # falsy ones ([], "", 0) were silently read as "no
        # override" by the old `if not override` (cycle 5195).
        raise ValueError(
            f"palette must be an object mapping class names to "
            f"colours, got {type(override).__name__}: "
            f"{override!r}")
    name_to_id = {v: k for k, v in CLASS_NAMES.items()}
    seen = set()
    for key, value in override.items():
        if isinstance(key, (bool, float)):
            raise ValueError(f"unknown palette class: {key!r}")
        if isinstance(key, str) and key in name_to_id:
            cid = name_to_id[key]
        elif isinstance(key, int) and key in CLASS_NAMES:
            cid = key
        else:
            try:
                cid = int(key)
            except (TypeError, ValueError):
                raise ValueError(f"unknown palette class: {key!r}")
            if cid not in CLASS_NAMES:
                raise ValueError(f"unknown palette class: {key!r}")
        if cid == 0:
            raise ValueError("class 0 (background) has no palette entry")
        if cid in seen:
            # {"hair": ..., "1": ...} named one class twice and
            # the later value silently won (loop cycle 5173).
            raise ValueError(
                f"palette class {CLASS_NAMES[cid]!r} given "
                f"twice (as {key!r} and an earlier key); "
                f"keep one")
        seen.add(cid)
        palette[cid] = _parse_colour(value)
    return palette


def design_sheet(palette=None):
    """The character colour design sheet for the manifest.

    {class name: "#rrggbb"} for every class that has a palette entry
    -- the per-character palette table, user-editable, that Tier 2
    and the AE panel read back.
    """
    pal = resolve_palette(palette)
    return {CLASS_NAMES[cid]: hex_of(rgb) for cid, rgb in sorted(pal.items())}


def colorize_layer(rgba, colour):
    """Multiply one RGBA layer by a palette colour over its luminance.

    out_rgb = colour * (L / 255), L = Rec.601 luminance of the source
    pixel. White paper (L=255) becomes the full flat colour, black
    ink (L=0) stays black, a mid-grey shade becomes a darker shade of
    the colour, and screentone dots (dark ink on light base) keep
    their dot texture as darker colour on flat colour. Alpha is
    untouched -- the mask is the layer's own, never recoloured.

    rgba is uint8 [..., 4]; the return is a new uint8 array.
    """
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"want uint8 RGBA [..., 4], got shape {arr.shape}")
    if arr.dtype != np.uint8:
        raise ValueError(f"want uint8 RGBA, got dtype {arr.dtype}")
    # An unusable colour must fail by name, not clip into a wrong
    # colour (999 -> 255) or cast NaN to black (cycle 5195).
    colour = _validate_rgb(colour)
    rgb = arr[:, :, :3].astype(np.float32)
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1]
           + 0.114 * rgb[:, :, 2]) / 255.0
    out = np.empty_like(arr)
    scale = np.asarray(colour, dtype=np.float32)
    out[:, :, :3] = np.clip(
        lum[:, :, None] * scale[None, None, :], 0, 255
    ).astype(np.uint8)
    out[:, :, 3] = arr[:, :, 3]
    return out


def apply_colorize(rgba, name, palette=None):
    """Colorize one layer by its class palette.

    Returns (new_rgba, hex_colour_or_None). Layers with no palette
    (background plate, prop, unknown names) are returned unchanged
    with None -- the caller records a palette hex only when one was
    actually applied.
    """
    cid = class_id_for_layer(name)
    if cid is None or cid == 0:
        return rgba, None
    pal = resolve_palette(palette)
    if cid not in pal:
        return rgba, None
    colour = pal[cid]
    return colorize_layer(rgba, colour), hex_of(colour)
