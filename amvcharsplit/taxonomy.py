"""Canonical layer-name taxonomy (audit A11, loop cycle 5114).

Before this module the naming contract lived as prefix checks
scattered across split.py / qa.py / refine.py / colorize.py, and it
had drifted: strands were emitted as ``Hair strand 01`` (the only
capitalised base, so every consumer needed a case-sensitive special
case, and sheet views shipped ``front Hair strand 01``), ``skirt``
vs ``bottomwear`` aliasing was decided independently in four files,
arm = skin / sleeve = garment was a comment in qa.py only, and
classes the outputs already emit (belt, bodice, headwear, glasses,
prop, background) plus known gaps (handwear, generic
accessory) had no recorded contract at all.

Decisions recorded here, once:

* Emitted names are all-lowercase: ``hair strand 01``, optionally
  view-prefixed on sheets (``front hair strand 01``). Consumers
  match case-insensitively so pre-A11 manifests still read.
* ``skirt`` and ``bottomwear`` are aliases of ONE class, family
  ``bottomwear``. The emitted name keeps whichever garment word the
  carve produced (``skirt`` is meaningful to John); neither is
  renamed into the other, but every family/contract check resolves
  both to ``bottomwear`` through here.
* ``arm-*`` is skin, ``sleeve-*`` is garment (family ``topwear``):
  a sleeve is never judged as skin and an arm never as cloth.
* ``ears-*`` is the emitted spelling of the ``ear`` class.
* ``handwear`` and generic ``accessory`` are recorded GAPS: no
  carve emits them yet (gloves ride ``hands``), and the manifest
  says so instead of the absence looking like a contract.
  ``hosiery`` left the gap list in cycle 5363: the foreign-carve
  bridge split emits ``hosiery-l/r`` for a sock mass fused to a
  skirt/jacket piece by outline strokes over visible leg skin.
  Tights still ride ``leg-*``. ``glasses`` is the one emitted
  accessory.

``parse_layer_name`` is the single place that knows the name
grammar: ``[view ]base[-l|-r][ piece NN| NN][ (full circle)]
[_inpainted]``. ``back hair`` alone is a base, not view ``back`` +
``hair`` -- a view prefix is only stripped when the remainder is a
known class, so ``back back hair`` is view ``back`` of ``back
hair`` and ``side front hair`` is view ``side`` of ``front hair``.
"""

import re

TAXONOMY_VERSION = 1

VIEWS = ("front", "back", "side")

# canonical base -> (family, kind, status)
#   family: colour/contract family the strict gates judge against
#   kind:   skin / garment / hair / feature / accessory / scene
#   status: "emitted" (a carve can produce it) or "gap" (recorded
#           absence -- named in the contract, never emitted yet)
CLASSES = {
    # hair stack
    "hair strand": ("hair", "hair", "emitted"),
    "front hair": ("hair", "hair", "emitted"),
    "back hair": ("hair", "hair", "emitted"),
    "hair base": ("hair", "hair", "emitted"),
    # face + features
    "face": ("skin", "skin", "emitted"),
    "neck": ("skin", "skin", "emitted"),
    "ear": ("skin", "skin", "emitted"),
    "iris": ("feature", "feature", "emitted"),
    "eyewhite": ("feature", "feature", "emitted"),
    "eyelash": ("feature", "feature", "emitted"),
    "eyebrow": ("feature", "feature", "emitted"),
    "nose": ("feature", "feature", "emitted"),
    "mouth": ("feature", "feature", "emitted"),
    "blush": ("feature", "feature", "emitted"),
    # body: arm/hands/leg are skin, sleeve is garment
    "arm": ("skin", "skin", "emitted"),
    "hands": ("skin", "skin", "emitted"),
    "leg": ("leg", "skin", "emitted"),
    "sleeve": ("topwear", "garment", "emitted"),
    "topwear": ("topwear", "garment", "emitted"),
    "collar": ("topwear", "garment", "emitted"),
    "bodice": ("topwear", "garment", "emitted"),
    "bottomwear": ("bottomwear", "garment", "emitted"),
    "belt": ("footwear", "accessory", "emitted"),
    "footwear": ("footwear", "garment", "emitted"),
    # accessories + scene
    "glasses": ("accessory", "accessory", "emitted"),
    "headwear": ("accessory", "accessory", "emitted"),
    # weapon/prop (John 2026-12-25): held weapons, arm/head
    # chainsaws, swords, staffs, guns are their own section
    # (weapon-l/r, unsided weapon = head/centre), rig-parented
    # to hand/forearm/head -- never background/debris/bubble
    "weapon": ("weapon", "accessory", "emitted"),
    "prop": ("scene", "scene", "emitted"),
    "background": ("scene", "scene", "emitted"),
    # hosiery family is its own: a navy sock judged against
    # the skin leg prototype would flag every sock (5363)
    "hosiery": ("hosiery", "garment", "emitted"),
    # recorded gaps: in the contract, no carve emits them yet
    "handwear": ("skin", "garment", "gap"),
    "accessory": ("accessory", "accessory", "gap"),
}

# emitted spelling -> canonical base. ``skirt`` is the garment word
# for the bottomwear class; ``ears``/``legs`` are plural spellings
# of sided classes.
ALIASES = {
    "skirt": "bottomwear",
    "ears": "ear",
    "legs": "leg",
}

GAPS = tuple(sorted(b for b, (_, _, s) in CLASSES.items()
                    if s == "gap"))

# ASCII digits only: \d also matches e.g. Arabic-Indic/fullwidth
# digits, which int() would silently coerce into a piece number
# the emitter never wrote.
_PIECE_RE = re.compile(r"^(.*?)(?: piece)? ([0-9]+)$")

# Piece numbering starts at 01 and no split emits a million pieces;
# a longer digit run is not a piece number (and int() on a
# multi-thousand-digit run raises instead of parsing).
_MAX_PIECE_DIGITS = 6


def _normalise(name):
    """Lowercased name with whitespace runs collapsed to one space,
    or a ValueError for a non-string name. Consumers match
    case-insensitively, suffixes included, and canonicalisation
    exists to repair spelling drift -- a tab or double space is
    the same drift as the capitalised ``Hair strand``."""
    if not isinstance(name, str):
        raise ValueError(
            f"layer name must be a string, got "
            f"{type(name).__name__}: {name!r}")
    return " ".join(name.lower().split())


def _base_of(rest):
    """(canonical_base, side, piece) for a view-stripped name, or
    (None, side, piece) when the base is not in the registry."""
    side = None
    piece = None
    m = _PIECE_RE.match(rest)
    if m and len(m.group(2)) <= _MAX_PIECE_DIGITS \
            and int(m.group(2)) >= 1 \
            and (m.group(1) in CLASSES or m.group(1) in ALIASES
                 or m.group(1).rsplit("-", 1)[0] in CLASSES
                 or m.group(1).rsplit("-", 1)[0] in ALIASES):
        rest, piece = m.group(1), int(m.group(2))
    if rest.endswith(("-l", "-r")):
        rest, side = rest[:-2], rest[-1]
    base = ALIASES.get(rest, rest)
    if base in CLASSES:
        return base, side, piece
    return None, side, piece


def parse_layer_name(name):
    """Parse an emitted layer name against the registry.

    Returns a dict: view (front/back/side or None), base (canonical
    class or None when unknown), emitted_base (the base as spelled,
    lowercased), side (l/r/None), piece (int/None), inpainted and
    full_circle flags. Unknown names parse with base None -- they
    are visible as contract violations, never silently coerced.
    A non-string name raises ValueError: it is not a name at all,
    and crashing on ``.strip`` would sink the consumer instead of
    naming the bad record. Case and whitespace runs are spelling
    drift and normalise away, suffixes included -- ``iris-l (FULL
    CIRCLE)`` is the iris, not a contract violation.
    """
    low = _normalise(name)
    inpainted = low.endswith("_inpainted")
    if inpainted:
        low = low[: -len("_inpainted")]
    full_circle = low.endswith(" (full circle)")
    if full_circle:
        low = low[: -len(" (full circle)")]
    view = None
    rest = low
    for v in VIEWS:
        if low.startswith(v + " "):
            cand = low[len(v) + 1:]
            if _base_of(cand)[0] is not None:
                view, rest = v, cand
            break
    base, side, piece = _base_of(rest)
    emitted = rest
    if piece is not None:
        emitted = _PIECE_RE.match(rest).group(1)
    return {
        "view": view,
        "base": base,
        "emitted_base": emitted,
        "side": side,
        "piece": piece,
        "inpainted": inpainted,
        "full_circle": full_circle,
    }


def reference_identity(name):
    """Taxonomy identity of a layer reference, or None.

    A manifest reference (a parent, a composite_order entry, a
    rig part) may be written in another emitted spelling of the
    same section -- "Face" for face, "skirt" for bottomwear,
    "ears-l" for ear-l, bare "iris-l" for "iris-l (full
    circle)" -- and still name that section.  Identity is view
    + canonical base + side + piece + inpainted (full-circle is
    completeness, not identity, as in diff's rename pairing);
    an unknown lookalike ("faceplate") has no identity and
    never resolves, and a view or twin mismatch is a different
    section.  Promoted here from aeplan (loop cycle 5250) in
    cycle 5254, when the debris / eye-stack / eye-motion /
    crop-sheet prototypes were still matching parent references
    by exact spelling and reporting the same false dangling
    parents aeplan had stopped reporting.
    """
    if not isinstance(name, str):
        return None
    parsed = parse_layer_name(name)
    if parsed["base"] is None:
        return None
    return (parsed["view"], parsed["base"], parsed["side"],
            parsed["piece"], parsed["inpainted"])


def resolve_reference(ref, first_by_name):
    """(target, ambiguous) for a layer reference.

    ``first_by_name`` maps each distinct manifest name to its
    first target (the AE name in aeplan.plan_import, the name
    itself for a dangling-parent check).  An exact spelling
    always wins; otherwise a unique taxonomy-identity match
    resolves, and several identity matches (e.g. both "Face"
    and "face" shipped) are ambiguous -- reported by the
    caller, never guessed.  A non-string reference names
    nothing and resolves to nothing.
    """
    if not isinstance(ref, str):
        return None, False
    if ref in first_by_name:
        return first_by_name[ref], False
    ident = reference_identity(ref)
    if ident is None:
        return None, False
    candidates = [target for name, target in first_by_name.items()
                  if reference_identity(name) == ident]
    if len(candidates) == 1:
        return candidates[0], False
    return None, len(candidates) > 1


def canonical_layer_name(name):
    """The A11 emitted spelling: all-lowercase, view prefix kept,
    side/piece/suffixes preserved. ``front Hair strand 01`` ->
    ``front hair strand 01``; ``skirt`` stays ``skirt`` (alias of
    bottomwear, garment word kept). Unknown names are lowercased
    only -- never renamed into a class they are not."""
    p = parse_layer_name(name)
    if p["base"] is None:
        return _normalise(name)
    out = p["emitted_base"]
    if p["piece"] is not None:
        # piece pieces keep their "piece NN" spelling when the
        # emitted name had it ("topwear piece 03"), strands and
        # hair pieces use the bare number ("hair strand 01")
        had_piece = " piece " in _normalise(name)
        out += f" piece {p['piece']:02d}" if had_piece \
            else f" {p['piece']:02d}"
    if p["full_circle"]:
        out += " (full circle)"
    if p["inpainted"]:
        out += "_inpainted"
    if p["view"]:
        out = f"{p['view']} {out}"
    return out


def family_for(name):
    """Contract family of a layer name, or None when unknown."""
    base = parse_layer_name(name)["base"]
    return CLASSES[base][0] if base else None


def record_for(name):
    """Per-layer taxonomy annotation for the manifest record."""
    p = parse_layer_name(name)
    if p["base"] is None:
        return {"class": None, "family": None, "known": False}
    family, kind, status = CLASSES[p["base"]]
    return {"class": p["base"], "family": family, "kind": kind,
            "status": status, "known": True}


def manifest_record():
    """Header-level taxonomy contract shipped in every manifest, so
    a consumer can tell a recorded gap (handwear/accessory)
    from a part the split simply dropped."""
    return {
        "version": TAXONOMY_VERSION,
        "aliases": dict(ALIASES),
        "gaps": list(GAPS),
        "arm_sleeve": "arm = skin, sleeve = garment (topwear)",
    }
