"""Per-layer QA for a split result.

The v0.4.0 lesson, mechanised: a split is NOT graded by its
recomposition (stacking the layers back reproduces the original
almost by construction). It is graded layer by layer:

- detached fraction: pixels living in components that do not touch
  the layer's main mass -- floating debris, stolen fragments of
  other parts, specks. High is bad.
- pair asymmetry: left/right pairs (legs, footwear, arms, ears,
  eyes) should be within a sane ratio on a near-symmetric
  character; 2:1 means one side stole from the other.
- eye presence: an anime face split without separate iris layers
  has failed its main purpose.

analyse(result_dir) -> dict; also written to <result_dir>/qa.json.
"""
import json
import os
import re

import numpy as np

from .protos import (
    FAMILY_LAB_DIST,
    MERGE_MODAL_MIN_SHARE,
    PROTO_MERGE_DIST,
    _footwear_pool_is_hair,
    _guarded_skin_anchor,
    _hair_group_proto,
    _merge_protos,
    _modal_median,
)

from .taxonomy import parse_layer_name, resolve_reference

# Left/right pairs judged for asymmetry, by canonical taxonomy
# base.  Resolution goes through parse_layer_name, NOT literal
# name lookup (loop cycle 5226): the old literal PAIRS table
# keyed "iris-l"/"iris-r" while splits emit "iris-l (full
# circle)" (228 of 231 stored iris layers), keyed only the
# "ears-*" spelling of the ear class, and had no blush pair at
# all (430 stored blush layers) -- so the asymmetry warning
# silently never fired for iris, blush or singular-spelled
# ears, exactly the one-side-stole-from-the-other defect it
# exists to name.  Piece-numbered layers and _inpainted twins
# are not pair members; duplicate spellings of one side
# (ear-l + ears-l) sum, as both claim that side's pixels.
PAIR_BASES = ("leg", "footwear", "arm", "ear", "iris",
              "eyewhite", "eyelash", "eyebrow", "sleeve", "blush")
PAIRS = tuple((f"{b}-l", f"{b}-r") for b in PAIR_BASES)


def _pair_flags(pixels_by_name, prefix=""):
    """Asymmetry / one-sided warning flags for sided pairs.

    ``pixels_by_name`` maps emitted layer names (one view's base
    names on sheets) to claimed-pixel counts.  Flag wording is
    unchanged from the literal-table era, with canonical sided
    names (``iris-l``, not ``iris-l (full circle)``) so
    downstream parsers (hardneg) keep matching.
    """
    sides = {}
    for name, px in pixels_by_name.items():
        if not isinstance(name, str):
            continue
        p = parse_layer_name(name)
        if p["base"] in PAIR_BASES and p["side"] in ("l", "r") \
                and p["piece"] is None and not p["inpainted"]:
            key = (p["base"], p["side"])
            sides[key] = sides.get(key, 0) + px
    flags = []
    for base in PAIR_BASES:
        a, b = f"{base}-l", f"{base}-r"
        pa, pb = sides.get((base, "l")), sides.get((base, "r"))
        if pa is not None and pb is not None:
            if min(pa, pb) > 0:
                ratio = max(pa, pb) / min(pa, pb)
                if ratio > 1.6:
                    flags.append(
                        f"{prefix}asymmetry: {a} {pa}px vs "
                        f"{b} {pb}px (x{ratio:.1f})")
        elif (pa is None) != (pb is None) \
                and base in ("arm", "sleeve"):
            # other one-sided pairs are gate-8 omission FAILs,
            # not warning flags (audit A5)
            flags.append(
                f"{prefix}one-sided pair: "
                f"{a if pa is not None else b} "
                f"exists, its pair does not")
    return flags


# ----------------------------------------------------------------------
# STRICT GATES (v0.8) -- hard pass/fail, added 2026-11-17 after John's
# review of the v6 sheets: "the back hair is majorly body and not just
# the hair, barely any arm segments and a lot of pieces are joined
# though they should be one piece on its own." The gates below FAIL a
# split for exactly those defect classes; everything older in this
# file stays a warning. The numbers are the enforceable form of the
# GOOD standard in docs/PLAN_v08.md section 2.
#
# Colour method (shared with split.py, not reinvented): family
# prototypes are anchored the way split.py anchors its own -- hair
# from the figure's top region, skin from the face layer, the rest
# from their dominant colour cluster (a plain pooled median breaks
# when the pool is half contamination -- see _modal_median /
# _prototype_groups). Pixels are assigned to the nearest prototype,
# and a pixel "matches" a family when its Lab distance is < 42 --
# the threshold split.py's hair purity check uses
# (_lab_dist(lab, hair_proto) < 42), with split.py's own _lab doing
# the colour conversion.
# ----------------------------------------------------------------------
# FAMILY_LAB_DIST / PROTO_MERGE_DIST / MERGE_MODAL_MIN_SHARE live
# in .protos (shared with split.py and regions.py) -- see there for
# the values. The merge-proto selection itself is protos._merge_protos
# (loop cycle, 2026-11-23 (49)): split used to merge hair on its
# top-40% anchor while QA merged on the pooled modal.
# A hair pool below this many written pixels cannot define the hair
# prototype (loop cycle, 2026-11-23 (38)): measured on the turnaround
# back view, where a 107 px front-hair layer set the pooled modal
# median to the pale [205,146,145] -- 68 Lab from the recorded anchors
# -- and captured the whole 329 px arm-l plus 409 face pixels as hair.
# Measured good pools with recorded anchors start at 543 px (sheet_fix
# side, modal == recorded anchor); the floor matches the light-anchor
# 500 px floor precedent (split.py).
HAIR_PROTO_MIN_POOL_PX = 500
                          # for colour purposes (white dress vs white
                          # boots cannot be told apart; pretending
                          # otherwise manufactures false flags)
HAIR_MIN_FAMILY_SHARE = 0.85   # gate 1: hair layer >= 85% hair pixels
HAIR_MAX_SKIN_SHARE = 0.02     # gate 1: hair layer <= 2% skin pixels
HAIR_MAX_FOREIGN_SHARE = 0.05  # gate 1: <= 5% any single other family
CONTAM_MAX_SHARE = 0.03        # gate 2: foreign cluster > 3% of layer
CONTAM_MAX_PIXELS = 300        # gate 2: ... or > 300 px, fails
GROUND_DARK_L_MAX = 110        # gate 2 ground-shadow exemption: a
                          # cluster pixel is source-dark when its
                          # ORIGINAL-image Lab L is below this
                          # (OpenCV 0-255 scale -- the cycle-444
                          # probe definition, dark = L < 110)
GROUND_DARK_MIN_SHARE = 0.80   # gate 2 ground-shadow exemption: at
                          # least this share of the cluster's pixels
                          # must be source-dark. Calibrated on ONE
                          # image (full-body, cycle 444): the three
                          # ground clusters measure 1.00, the
                          # repaint cluster 0.40, the pale-grey
                          # clusters 0.00 -- the threshold is a
                          # design decision, not a measurement; the
                          # nearest miss on any stored output is the
                          # sheet back view's 383 px cluster at 0.74
                          # (cycle 445 probe), so the margin is thin
                          # on that side and a second image may move
                          # it. The exemption is footwear-scoped, so
                          # the equally source-dark leg/topwear hair
                          # clusters (0.93-0.98, cycle 444) stay
                          # flagged: shoes are legitimately dark,
                          # legs and topwear are not.
CONTAM_SHARE_MIN_PIXELS = 100  # gate 2: the share line only fires
                          # for clusters >= 100 px -- below that a
                          # high share is fringe/speckle, not a
                          # coherent blob. Calibrated 2026-11-21
                          # across the four measured outputs: the
                          # largest suppressed speckle is 88 px (a
                          # sheet-view reassembly artifact -- the
                          # per-view control shows the sheet front
                          # topwear holds 28 hair px where the
                          # per-view holds 14,729) and the smallest
                          # admitted real second blob is 117 px
                          # (full-body leg-r hair); the pixel line
                          # needs no floor, it is absolute already.
ARM_MIN_PAIR_RATIO = 0.40      # gate 3: smaller arm >= 40% of larger
ARM_MIN_FIGURE_SHARE = 0.015   # gate 3: each arm >= 1.5% of the figure
PIECE_MAIN_MIN_SHARE = 0.90    # gate 4: largest component >= 90%
PIECE_SECOND_MAX_SHARE = 0.05  # gate 4: second component <= 5%
PIECE_MAX_FIGURE_HEIGHT = 0.60  # gate 4: a piece may span <= 60% of
                               # the figure's height
PIECE_MAX_BBOX_OVERLAP = 0.50  # gate 4: sibling piece bboxes overlap
                               # <= 50% of the smaller bbox
DOUBLE_COVER_MAX = 0.08        # gate 5: sibling structural overlap
                               # <= 8% of the smaller layer
EYEWWHITE_MIN_L = 220.0        # gate 7: an eyewhite pixel is white
EYEWWHITE_MAX_CHROMA = 12.0    #   when L >= 220 and its a/b sit
                               #   within 12 of neutral (128) -- pale
                               #   skin is L ~237 but chroma ~16, so
                               #   a skin-filled eyewhite fails too
EYEWWHITE_MIN_WHITE_SHARE = 0.50  # gate 7: >= 50% of the layer white
DEBRIS_MIN_PIXELS = 50         # gate 9: below this a layer is a
                               # tiny-layer question (audit A7), not
                               # judged on detached share
DEBRIS_MAX_DETACHED_SHARE = 0.10  # gate 9: >10% of a layer's pixels
                               # far from its main mass = debris FAIL
                               # (4-10% stays the older warning flag).
                               # Calibrated 2026-12-14 on stored
                               # outputs: schoolgirl hair base 14%,
                               # front hair 23%, full-body back hair
                               # 42% / front hair 57% fail; full-body
                               # topwear 8.8% and sheet back hair
                               # base 9.8% stay warnings.
DEBRIS_STROKE_MAX_SHARE = 0.25  # gate 9 stroke parts (glasses,
                               # lashes, brows, blush, combined
                               # hands/legs): legitimately separate
                               # strokes/masses, so their share line
                               # is higher -- a two-lens glasses layer
                               # never fails, schoolgirl glasses
                               # (34%, 3 detached) does.
DEBRIS_MIN_DETACHED = 3        # gate 9: the detached-share prong
                               # needs >= 3 stray components. One or
                               # two far masses can be legitimate
                               # bilateral/panel anatomy (the E2E
                               # synthetic fixture's hair base is two
                               # side masses, 48% detached in ONE
                               # component; its back hair 37% in two)
                               # and are judged by the colour/size
                               # gates instead; every stored debris
                               # layer has >= 3 strays (schoolgirl
                               # glasses 3, hair base 136, front hair
                               # 27; sheet side hair base 3).
FRAGMENT_MAX_COMPONENTS = 60   # gate 9: component-count explosion.
                               # Stored explosions: topwear 104/125,
                               # hair base 248, back hair 278, front
                               # hair 283; the largest incidental
                               # count on a stored layer whose main
                               # mass is >=99% is 38 (footwear-r,
                               # already a gate-4 fail).
FRAGMENT_MAX_SPECKS = 40       # gate 9: >40 components of <=5px is
                               # a debris field even when every speck
                               # sits near the main mass (schoolgirl
                               # topwear: 91 specks, detached only
                               # 0.8%; stored incidental max 24).
STRUCT_TINY_MAX_PIXELS = 2     # gate 10: a shipped 1-2px layer is
                               # not an animatable section (A4 merges
                               # tiny features at emit; one surviving
                               # to the manifest is a structural defect)
STRUCT_BBOX_TOLERANCE = 2      # gate 10: manifest bbox edge may
                               # differ from the written PNG by this
                               # many px (float rounding) before it
                               # counts as disagreeing with the file
ALPHA_SEMI_MAX = 242           # gate 11: claimed (alpha>12) but
                               # below this = semi-transparent fringe;
                               # 243+ is the matte-capped interior
ALPHA_GHOST_MIN_PIXELS = 500   # gate 11: a layer this large that is
ALPHA_GHOST_MAX_SEMI_SHARE = 0.50  # mostly semi-transparent is a
                               # feather ghost, not a piece (full-body
                               # front hair: 1,501px, 68% semi). Stroke
                               # parts (gate 9's glasses/lashes/brows/
                               # blush) are exempt at any size: a thin
                               # stroke is fringe by anatomy -- the
                               # synthetic E2E eyelash-r is 511px at
                               # 60% semi and is a real lash, while a
                               # structural piece at that share is not
                               # a solid section.
ALPHA_OVERALL_MAX_SEMI_SHARE = 0.35  # gate 11: whole-output semi
                               # share (stored: schoolgirl 21%,
                               # full-body 14%, sheet ~0% -- the line
                               # catches a systematically feathered
                               # output, not the measured ones)
ALPHA_TRANS_RGB_MAX = 1000     # gate 11: transparent (alpha==0)
                               # pixels carrying RGB, summed over
                               # judged layers. Stored outputs carry
                               # 12k-6.7M (full-canvas source RGB left
                               # under the cutout); a clean cutout
                               # carries ~0. Emit cleanup (A8, in
                               # split._reaudit_manifest_layers) zeroes
                               # it, so a shipped output replays clean.
# gate 6: a single layer may hold at most this share of the figure,
# keyed by part (see _size_cap). Generous anatomy upper bounds for a
# full/half-body figure -- the clean fixture sits far below every
# one (footwear 0.7%, leg 2%, arm 6.7%, face 18%, back hair 21%).
# What it catches: the model labelling a whole body region as one
# small part -- sheet3's front footwear-r (2252px, ~45% of the
# figure) and back footwear-l (2248px, ~62%) are the whole lower
# body wearing one shoe, i.e. a part containing another part's
# pixels, which the hard standard forbids outright.
SIZE_MAX_SHARE = {
    "footwear": 0.12,   # one shoe: ~2-4% of a figure
    "leg": 0.20,        # one leg: ~8-12%
    "arm": 0.20,        # one arm: ~5-10%
    "sleeve": 0.20,
    "face": 0.30,       # face plate: ~5-10% (fixture rect: 18%)
    "neck": 0.10,
    "ears": 0.05,
    "hands": 0.05,       # clasped hands: ~1% of a figure; 5% still
                        # catches a hand layer holding an arm region
    "feature": 0.05,    # iris/eyewhite/eyelash/eyebrow/nose/mouth/blush
    "topwear": 0.60,    # torso + dress can legitimately be large
    "bottomwear": 0.35,  # skirt / bottomwear
    "hair_base": 0.30,
    "hair_strand": 0.20,  # a long side lock reaches ~11% on the
                          # split-test fixture; 20% still catches a
                          # strand holding a body region
    "hair": 0.50,       # long back hair can be ~30-40%
    "collar": 0.10,     # a collar band: ~1-3% of a figure
    "bodice": 0.35,     # torso garment piece (sheet side: 12%);
                        # same bound as bottomwear, its sibling
                        # semantic piece of the topwear base
    "belt": 0.12,       # waist band, footwear-coloured
    "headwear": 0.20,   # a large hat can be ~10% of a figure
    "glasses": 0.05,    # feature-sized accessory (stored: 1-2%)
    "hosiery": 0.20,    # one sock/tights leg, leg-sized bound
}


# Canonical base -> gate-6 cap key / colour family, resolved
# through the taxonomy (loop cycle 5234). The literal prefix
# checks these replace keyed unprefixed base spellings only: a
# view-prefixed sheet name ("front arm-l", "side face", "front
# topwear" -- 610 stored layers) read family None and cap None,
# so gate 5 never saw its double cover and gate 6 never bounded
# it; a piece of face/neck/hands/belt/legs ("face piece 01",
# "belt piece 01") likewise escaped both, a bare-number collar
# ("collar 01") escaped, "hair base piece 01" took the loose
# hair cap instead of hair_base, and unknown lookalikes
# ("topwearXYZ", "hairy", "skirted") were judged as real parts.
# split._gate5_family / split._part_family / refine._part_family
# mirror _BASE_FAMILY exactly (split/refine additionally drop
# hair strands, which must not define the hair prototype).
_BASE_FAMILY = {
    "hair strand": "hair", "front hair": "hair",
    "back hair": "hair", "hair base": "hair",
    "face": "skin", "neck": "skin", "ear": "skin",
    "arm": "skin", "hands": "skin",
    "topwear": "topwear", "sleeve": "topwear",
    "collar": "topwear", "bodice": "topwear",
    "bottomwear": "bottomwear", "leg": "leg",
    # hosiery (emitted cycle 5363) is its own colour family:
    # a navy sock judged against the skin leg prototype would
    # flag every sock, and pooled into leg it would poison
    # the leg prototype the skin gates judge against.
    "hosiery": "hosiery",
    # belt is footwear-coloured by construction (the belt carve
    # only fires on footwear-assigned clusters) -- judged
    # against the footwear prototype (fix loop 2026-11-21).
    "footwear": "footwear", "belt": "footwear",
}

_BASE_SIZE_CAP = {
    "footwear": "footwear", "leg": "leg", "arm": "arm",
    "sleeve": "sleeve", "face": "face", "neck": "neck",
    "ear": "ears", "hands": "hands",
    "iris": "feature", "eyewhite": "feature",
    "eyelash": "feature", "eyebrow": "feature",
    "nose": "feature", "mouth": "feature", "blush": "feature",
    "topwear": "topwear", "bottomwear": "bottomwear",
    "hair base": "hair_base", "hair strand": "hair_strand",
    "front hair": "hair", "back hair": "hair",
    "collar": "collar", "bodice": "bodice", "belt": "belt",
    "headwear": "headwear", "glasses": "glasses",
    "hosiery": "hosiery",
}


def _size_cap(name):
    """Gate 6 cap key for a layer name, or None when the layer
    has no size plausibility rule (unknown names, background/
    prop; *_inpainted twins are judged as their part)."""
    return _BASE_SIZE_CAP.get(parse_layer_name(name)["base"])


def _layer_family(name):
    """Part family of a layer name, for the strict colour gates.

    None = not a structural coloured part (face features, worn
    accessories, *_inpainted twins, background/prop, unknown
    names) -- the colour gates do not judge those. Per
    PLAN_v08 section 1: arm = skin, sleeve = garment (topwear);
    collar/bodice are semantic pieces of the topwear base
    (loop cycle 5223).
    """
    parsed = parse_layer_name(name)
    if parsed["inpainted"]:
        return None
    return _BASE_FAMILY.get(parsed["base"])


# Worn accessories: no colour prototype (a hat and glasses share
# no palette, so _layer_family deliberately returns None and the
# colour gates skip them), but they ARE structural sections --
# each owns its pixels exclusively like any other part.
_ACCESSORY_BASES = frozenset({"glasses", "headwear"})


def _is_structural(name):
    """Gate 5 / gate 11 structural scope for a layer BASE name.

    Colour family and structural scope are different questions
    (loop cycle 5230): gate 5 keyed scope on _layer_family alone,
    so glasses/headwear -- family None by design -- never
    double-covered anything in QA and were skipped by split's
    alpha exclusivity, though a hat claiming hair pixels is the
    same joined/mixed defect gate 5 exists for. Measured stored:
    out_scene_nm headwear double-covers back hair 1,402px (62%
    of the smaller layer), turnaround back headwear overlaps
    both arms, an old schoolgirl glasses layer double-covers
    topwear 12% -- all shipped unflagged. Face features stay
    out (features over the plate is the intended stack, and
    glasses over iris/eyewhite likewise: neither side is
    structural there), as do *_inpainted twins and scene layers.
    split._gate5_structural mirrors this exactly.
    """
    if _layer_family(name) is not None:
        return True
    parsed = parse_layer_name(name)
    return parsed["base"] in _ACCESSORY_BASES \
        and not parsed["inpainted"]


# Remaining literal name checks (strand pool, gate 7, gate 9,
# gate 11, missing-leg, face/tall-hair lookups) resolve through
# the taxonomy like gates 4-6 (loop cycle 5237): the literal
# spellings read a view-prefixed "front eyewhite-l" (46 stored
# layers) as not-an-eyewhite and a lookalike "eyewhiteXYZ" as
# one, judged a fragmented "front background" as debris while
# exempting "glassesXYZ" from the ghost gate, and gate 11's
# hand view-strip turned "back hair"/"front hair" into "hair"
# -- an unknown base -- so the structural-cover audit never
# counted the two largest hair masses. A "view N" sheet label
# is not a taxonomy view, so it is stripped and retried; every
# other unknown name stays unknown.
_SCENE_BASES = ("background", "prop")
_HAIR_BASES = ("hair strand", "front hair", "back hair",
               "hair base")
# Stroke parts (gate 9 share line / gate 11 ghost exemption):
# legitimately multi-mass or feathered by construction. Hands
# and the unsided both-legs layer join the face strokes; a
# sided leg is gate 4's one-piece part, not a stroke.
_STROKE_BASES = ("glasses", "eyelash", "eyebrow", "blush")


def _parse_lenient(name):
    """parse_layer_name, retrying past a "view N" sheet label."""
    parsed = parse_layer_name(name)
    if parsed["base"] is None and isinstance(name, str):
        parts = name.split(" ", 2)
        if len(parts) == 3 and parts[0].lower() == "view" \
                and parts[1].isdigit():
            retry = parse_layer_name(parts[2])
            if retry["base"] is not None:
                return retry
    return parsed


def _lenient_name(name):
    """The name with a "view N" sheet label stripped when that
    is what makes it a known class, else the name unchanged --
    for helpers (_is_structural/_gate5_excluded) that parse the
    name themselves."""
    if isinstance(name, str) \
            and parse_layer_name(name)["base"] is None:
        parts = name.split(" ", 2)
        if len(parts) == 3 and parts[0].lower() == "view" \
                and parts[1].isdigit() \
                and parse_layer_name(parts[2])["base"] is not None:
            return parts[2]
    return name


def _lenient_identity(name):
    """Taxonomy identity with a "view N" sheet label stripped
    (the _parse_lenient retry), or None for an unknown name.
    The view number itself is not identity here, so a variant
    reference that could mean either of two view-N spellings
    of one section resolves ambiguous, never guessed."""
    if not isinstance(name, str):
        return None
    parsed = _parse_lenient(name)
    if parsed["base"] is None:
        return None
    return (parsed["view"], parsed["base"], parsed["side"],
            parsed["piece"], parsed["inpainted"])


def _resolve_layer_reference(ref, names):
    """(target, ambiguous) for a manifest reference (a parent
    or a composite_order entry) against the shipped names.

    Loop cycle 5257: gate 10 matched references by exact
    spelling and gate 11 scoped its composite cover the same
    way, although every consumer (aeplan cycle 5250, the
    prototypes 5254, cel-complete 5255) resolves a reference
    written in another emitted spelling of the same section
    -- "Face" for face, "skirt" for bottomwear, bare "iris-l"
    for "iris-l (full circle)".  A healthy variant-spelled
    manifest therefore FAILed as dangling parents + composite
    mismatch and its composite cover audited as empty, while
    a self-parent or parent cycle written in variant
    spellings, one section listed twice under two spellings,
    and a capitalised "_INPAINTED" twin in composite_order
    all slipped past unnamed.  Exact spelling wins, a unique
    identity resolves, several identity matches are ambiguous
    and never guessed, lookalikes ("faceplate") name nothing.
    """
    first_by_name = {n: n for n in names if isinstance(n, str)}
    target, ambiguous = resolve_reference(ref, first_by_name)
    if target is not None or ambiguous:
        return target, ambiguous
    ident = _lenient_identity(ref)
    if ident is None:
        return None, False
    candidates = [n for n in first_by_name
                  if _lenient_identity(n) == ident]
    if len(candidates) == 1:
        return candidates[0], False
    return None, len(candidates) > 1


def _is_scene_layer(name):
    # a non-string manifest name is not a scene plate (gate 10
    # flags the record itself); parse_layer_name would raise
    return isinstance(name, str) \
        and _parse_lenient(name)["base"] in _SCENE_BASES


def _is_stroke_layer(name):
    parsed = _parse_lenient(name)
    if parsed["base"] in _STROKE_BASES \
            or parsed["base"] == "hands":
        return True
    return parsed["base"] == "leg" and parsed["side"] is None


def _face_entry(layer_rgb):
    """(name, alpha, rgb) of the face plate in a layer dict, by
    canonical base (a capitalised pre-A11 "Face" or a
    view-prefixed "front face" is the same plate), or None.
    The exact unsided, unpieced plate wins over pieces/twins."""
    fallback = None
    for name, (alpha, rgb) in layer_rgb.items():
        parsed = _parse_lenient(name)
        if parsed["base"] != "face" or parsed["inpainted"]:
            continue
        if parsed["piece"] is None and parsed["side"] is None:
            return name, alpha, rgb
        if fallback is None:
            fallback = (name, alpha, rgb)
    return fallback


def _base_layers(view, base):
    """[(name, alpha, rgb)] of one canonical base in a layer dict
    (loop cycle 5239): every spelling of the part -- capitalised,
    view-prefixed, piece-numbered -- with _inpainted twins
    excluded (a twin alone is not the shipped plate, cycle
    5232). An unsided, unpieced plate wins over its pieces, so
    a plate shipped beside its own cut pieces is not counted
    twice; pieces alone union into the part (gate 12's rule)."""
    exact, rest = [], []
    for name, (alpha, rgb) in view.items():
        if not isinstance(name, str):
            continue
        parsed = _parse_lenient(name)
        if parsed["base"] != base or parsed["inpainted"]:
            continue
        if parsed["piece"] is None and parsed["side"] is None:
            exact.append((name, alpha, rgb))
        else:
            rest.append((name, alpha, rgb))
    return exact or rest


def _recorded_hair_anchors(man):
    """Second hair prototype + midpoint + light prototype recorded
    by the split in the manifest provenance, or (None, None, None).

    Loop cycle, 2026-11-21: the split derives the two-tone hair
    anchors from the SOURCE image; QA re-derives them from the
    WRITTEN layers, whose fringe repaint can drop the saturated
    pool below the 1,000 px floor (sheet back view: 609 written vs
    1,924 source), so real shaded-pink strands score as footwear.
    The split records the anchors it computed (provenance key
    "hair anchors", JSON {"version": 1, "second": [L,a,b] | null,
    "midpoint": [L,a,b] | null, "light": [L,a,b] | null}); QA
    appends them to its derived groups. Any malformed,
    version-mismatched, or absent record falls back to the current
    derivation -- existing outputs without the record are
    unaffected, and a split that found no second tone records
    explicit nulls, so no anchors are gained there (sheet side
    view: source pool 890 < 1,000). The "light" key (loop cycle,
    2026-11-22 (32)) is optional: records written before it
    existed simply carry no light anchor, and the version stays 1
    -- the light tone is a highlight the written layers cannot
    re-derive at all (the pink locks are trapped in the face plate
    until the face-hair carve moves them), so it only ever comes
    from the record.
    """
    prov = man.get("provenance") if isinstance(man, dict) else None
    if not isinstance(prov, dict):
        return None, None, None
    raw = prov.get("hair anchors")
    if not isinstance(raw, str):
        return None, None, None
    try:
        rec = json.loads(raw)
    except Exception:
        return None, None, None
    if not isinstance(rec, dict):
        return None, None, None
    from .split import HAIR_ANCHORS_VERSION
    if rec.get("version") != HAIR_ANCHORS_VERSION:
        return None, None, None

    def _vec(v):
        if not isinstance(v, (list, tuple)) or len(v) != 3:
            return None
        try:
            out = np.asarray([float(x) for x in v], dtype=np.float32)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(out).all():
            return None
        return out

    second = _vec(rec.get("second"))
    mid = _vec(rec.get("midpoint"))
    light = _vec(rec.get("light"))
    if second is None and mid is None and light is None:
        return None, None, None
    return second, mid, light


def _recorded_skin_proto(man):
    """Clean cheek-sample skin prototype recorded by the split in
    the manifest provenance, or None.

    Loop cycle, 2026-11-23 (75): QA re-derives skin from the
    WRITTEN face layer, whose median is hair-mauve when the face
    is a hollow shell -- the same poisoning the split-side guard
    fixes. The split records the cheek-sample anchor it computed
    from the SOURCE image (provenance key "skin proto", JSON
    {"version": 1, "proto": [L,a,b] | null}); QA's guard compares
    its face median against it. Any malformed, version-mismatched,
    or absent record falls back to the current derivation --
    existing outputs without the record are unaffected, and a split
    that found no anchor records an explicit null.
    """
    prov = man.get("provenance") if isinstance(man, dict) else None
    if not isinstance(prov, dict):
        return None
    raw = prov.get("skin proto")
    if not isinstance(raw, str):
        return None
    try:
        rec = json.loads(raw)
    except Exception:
        return None
    if not isinstance(rec, dict):
        return None
    from .split import SKIN_PROTO_VERSION
    if rec.get("version") != SKIN_PROTO_VERSION:
        return None
    proto = rec.get("proto")
    if not isinstance(proto, (list, tuple)) or len(proto) != 3:
        return None
    try:
        out = np.asarray([float(x) for x in proto], dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out).all():
        return None
    return out


def _recorded_hair_group_proto(man):
    """Carve-time hair group prototype recorded by the split in the
    manifest provenance, or None.

    Loop cycle, 2026-11-28 (533): the post-QA carve strips pale hair
    highlights out of the hair layers, so the hair group proto
    re-derived from the planned/post-carve view drops ([174,141,128]
    -> [167,141,127] on the measured post-409+528 sheet front view)
    and borderline leg-coloured clusters flip their vote leg ->
    hair, so the vote-stability guard refuses them -- the carve
    double-counts its own side effects through the re-derived
    ruler. The carve records the pre-move hair group proto it
    judged by (provenance key "hair group proto", JSON
    {"version": 1, "proto": [L,a,b] | null}); QA prefers it for
    the hair-only group, so the ruler cannot move under the carve.
    Any malformed, version-mismatched, or absent record falls back
    to the current derivation -- existing outputs without the
    record are unaffected, and a split whose hair merged with
    another family records nothing (no hair-only group to freeze).
    """
    prov = man.get("provenance") if isinstance(man, dict) else None
    if not isinstance(prov, dict):
        return None
    raw = prov.get("hair group proto")
    if not isinstance(raw, str):
        return None
    try:
        rec = json.loads(raw)
    except Exception:
        return None
    if not isinstance(rec, dict):
        return None
    from .split import HAIR_GROUP_PROTO_VERSION
    if rec.get("version") != HAIR_GROUP_PROTO_VERSION:
        return None
    proto = rec.get("proto")
    if not isinstance(proto, (list, tuple)) or len(proto) != 3:
        return None
    try:
        out = np.asarray([float(x) for x in proto], dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out).all():
        return None
    return out


def _recorded_reclaim_bands(man):
    """Hair colour bands recorded by an applied hair
    reclaim (manifest ``hair_reclaim``, cycle 5357), as
    Lab prototypes, or None.

    The reclaim (hairreclaim.py) moves visible hair out
    of misnamed donor layers; the donor family's QA
    prototype is then derived from the donor's leftovers
    -- on cycle 5356's stored output the topwear
    prototype learned the reclaimed green from the
    misnamed lock's debris, so the real green locks
    flagged as topwear-coloured (QA 30 -> 41 on that
    copy).  The recorded bands are the major source
    colours of the reclaimed px themselves; appended as
    hair prototypes they arbitrate that colour back to
    hair, while donor debris of the same colour now
    honestly reads hair-coloured in the donor.  Any
    malformed, version-mismatched, or unapplied record
    falls back to the current derivation -- outputs
    without a reclaim are unaffected.
    """
    rec = man.get("hair_reclaim") if isinstance(man, dict) \
        else None
    if not isinstance(rec, dict) or rec.get("applied") is not True:
        return None
    from .hairreclaim import HAIRRECLAIM_VERSION
    if rec.get("version") != HAIRRECLAIM_VERSION:
        return None
    bands = rec.get("bands_rgb")
    if not isinstance(bands, list) or not bands \
            or len(bands) > 6:
        return None
    rgb = []
    for band in bands:
        if not isinstance(band, (list, tuple)) \
                or len(band) != 3:
            return None
        try:
            vals = [float(v) for v in band]
        except (TypeError, ValueError):
            return None
        if not all(np.isfinite(vals)) \
                or any(v < 0 or v > 255 for v in vals):
            return None
        rgb.append(vals)
    from .split import _lab
    lab = _lab(np.asarray([rgb], dtype=np.uint8))[0]
    return [np.asarray(v, dtype=np.float32) for v in lab]


def _prototype_groups(view, recorded_anchors=None,
                      recorded_skin_proto=None,
                      recorded_hair_group_proto=None,
                      recorded_reclaim_bands=None):
    """Cluster part-family colour prototypes from the result's OWN
    layers (view: {base_name: (alpha, rgb)}).

    Returns a list of {"label", "proto", "members"} groups. Two
    families are anchored, the way split.py anchors its own
    prototypes to regions that are certainly the part:

    - hair: pixels in the TOP 40% of the figure (hair grows from the
      head; a "strand" that is really a leg sits at the bottom and
      cannot poison the prototype), median Lab;
    - skin: the face layer's pixels, median Lab (neck / arm pools
      as fallbacks) -- guarded by the split's recorded cheek-sample
      anchor (loop cycle, 2026-11-23 (75)): a hollow-shell face
      medians onto hair-mauve, so on disagreement the face's own
      skin-rule pixels CONFIRM the recorded anchor (>= 50 within
      family distance) or, with no such support, their median is
      the anchor;

    every other family uses the median of its dominant colour cluster
    (_modal_median). The SKIN anchor is its group prototype, not the
    pooled modal median: a poisoned pool drags the modal off the
    anchor (loop cycle, 2026-11-21 (3) -- the measured full-body
    skin pool modals onto a dark arm tone 58 Lab from the face's own
    pale skin). Hair keeps the pooled modal median as its group
    prototype (the top-40% anchor is unrepresentative on long hair)
    -- unless the split recorded its carve-time hair group proto
    (loop cycle, 2026-11-28 (533)), which freezes the ruler so the
    carve's own side effects cannot move it.
    Families whose prototypes sit within PROTO_MERGE_DIST of each
    other are merged into one group: colour cannot tell them apart.
    """
    from .split import _lab
    fam_vals = {}
    hair_top_vals = []
    fig = None
    for name, (alpha, _rgb) in view.items():
        if _is_scene_layer(name):
            continue
        fig = alpha if fig is None else (fig | alpha)
    top_cut = None
    if fig is not None and fig.any():
        _ys = np.nonzero(fig)[0]
        top_cut = int(_ys.min() + 0.4 * (int(_ys.max()) - int(_ys.min())))
    for name, (alpha, rgb) in view.items():
        fam = _layer_family(name)
        if fam is None or not alpha.any():
            continue
        lab = _lab(rgb)
        vals = lab[alpha]
        if len(vals) > 40000:
            vals = vals[np.linspace(0, len(vals) - 1, 40000).astype(int)]
        fam_vals.setdefault(fam, []).append(vals)
        if fam == "hair" and top_cut is not None:
            rows = np.nonzero(alpha)[0]
            top = lab[alpha][rows < top_cut]
            if len(top):
                hair_top_vals.append(top)
    if not fam_vals:
        return []
    # Tiny-pool hair guard (loop cycle, 2026-11-23 (38)): a hair pool
    # under HAIR_PROTO_MIN_POOL_PX cannot define the hair prototype.
    # Measured on the turnaround back view: a 107 px front-hair layer
    # (fallback carve) set the pooled modal median to the pale
    # [205,146,145], 68 Lab from the recorded anchors ([103,177,158] /
    # [138.5,155.5,156]), and captured the whole 329 px arm-l plus 409
    # face pixels as hair -- while the top-40% anchor never fired (0 px
    # in the top pool), so the failure is the modal median of a tiny
    # pool, not the anchor. The recorded anchors come from the split's
    # SOURCE-image pool (1,000 px floor at derivation), so when at
    # least one exists it outranks a tiny written pool: drop the hair
    # family from the written pools and let the recorded anchors alone
    # define hair scoring (they are appended below). A tiny pool with
    # NO recorded anchors keeps its derived prototype -- removing it
    # would leave hair layers with nothing to score against -- and
    # recorded nulls (split found no second tone) likewise change
    # nothing.
    if ("hair" in fam_vals
            and sum(len(v) for v in fam_vals["hair"])
            < HAIR_PROTO_MIN_POOL_PX
            and recorded_anchors is not None
            and any(r is not None for r in recorded_anchors)):
        del fam_vals["hair"]
    protos = {}
    anchor_protos = {}
    for f, v in fam_vals.items():
        pool = np.concatenate(v)
        if f == "hair" and hair_top_vals \
                and sum(len(t) for t in hair_top_vals) >= 200:
            protos[f] = np.median(np.concatenate(hair_top_vals), axis=0)
        elif f == "skin":
            # Anchor plate by canonical base (loop cycle 5239):
            # the literal "face"/"neck" lookup read a capitalised
            # or view-prefixed plate (37 stored face/neck variant
            # layers) as no anchor at all, so skin fell back to
            # the poisonable pooled modal median below.
            anchor = None
            anchor_layers = []
            for cand in ("face", "neck"):
                anchor_layers = [(n, a, r) for n, a, r
                                 in _base_layers(view, cand)
                                 if a.any()]
                if anchor_layers:
                    anchor = np.concatenate(
                        [_lab(r)[a] for _n, a, r in anchor_layers])
                    break
            if anchor is not None and len(anchor) >= 50:
                # Guarded anchor (loop cycle, 2026-11-23 (75)): the
                # face/neck-layer median is the skin prototype ONLY
                # when it agrees with the split's recorded
                # cheek-sample anchor. A hollow-shell face medians
                # onto hair-mauve and poisons every gate that
                # judges by these groups; the guard lets the anchor
                # layer's own skin-rule pixels CONFIRM the recorded
                # anchor (>= 50 within family distance) or, with no
                # such support, fall back to their median
                # (protos._guarded_skin_anchor). Without a record
                # the derivation is unchanged.
                _srv = None
                if recorded_skin_proto is not None \
                        and anchor_layers:
                    from .split import _skin_rule
                    _sr_vals = []
                    for _n, _a, _rgb in anchor_layers:
                        _sr = _skin_rule(_rgb) & _a
                        if _sr.any():
                            _sr_vals.append(_lab(_rgb)[_sr])
                    if _sr_vals:
                        _srv = np.concatenate(_sr_vals)
                protos[f] = _guarded_skin_anchor(
                    np.median(anchor, axis=0), recorded_skin_proto, _srv)
                anchor_protos[f] = protos[f]
            else:
                # Fix loop 2026-11-28 (529): no face/neck layer
                # exists to anchor skin -- and the pooled modal
                # median is then the arm layers' median. On the
                # measured sheet front view those arms ARE the
                # misassigned legs (arm-l holds the 45,610 px
                # leg columns), so the median lands on the
                # tights grey [148,128,133] and every tights
                # pixel inside a hair piece votes "skin"
                # (piece 04: 26% skin, 930+450 px clusters; and
                # after 409+528 move the columns out, the pool
                # median moves to [163,134,131] and the vote
                # worsens to 66%, tripping the carve's
                # over-half guard so it selects 0 px). The
                # split's recorded cheek-sample anchor is the
                # clean skin measurement for this character, so
                # reuse the cycle-75 guard with the POOL's own
                # skin-rule pixels as support: 710 of them sit
                # within family distance of the recorded
                # [234,131,135] on the measured view, so the
                # guard returns the recorded anchor; a poisoned
                # cheek sample (no support) falls back to the
                # skin-rule median, exactly as the face branch
                # does. With no record the derivation is
                # unchanged. The anchor is recorded in
                # anchor_protos so the skin group keeps it as
                # its prototype, mirroring the face branch
                # (cycle 2026-11-21 (3)).
                if recorded_skin_proto is not None:
                    from .split import _skin_rule
                    _srv = None
                    _sr_vals = []
                    for _nm, (_a, _rgb) in view.items():
                        if _layer_family(_nm) != "skin" \
                                or not _a.any():
                            continue
                        _sr = _skin_rule(_rgb) & _a
                        if _sr.any():
                            _sr_vals.append(_lab(_rgb)[_sr])
                    if _sr_vals:
                        _srv = np.concatenate(_sr_vals)
                    protos[f] = _guarded_skin_anchor(
                        _modal_median(pool), recorded_skin_proto, _srv)
                    anchor_protos[f] = protos[f]
                else:
                    protos[f] = _modal_median(pool)
        else:
            protos[f] = _modal_median(pool)
    # Footwear-pool poison guard (fix loop 2026-11-26 (418)): a
    # footwear pool that is really hair -- the measured cycle-403
    # sheet back view, where the two long locks were claimed as
    # footwear-l and their own brown defines the footwear proto,
    # so the locks vote footwear and no carve can see them as
    # hair. Dropping the poisoned family from the derivation lets
    # the locks vote hair (nearest remaining proto, 18.9 Lab),
    # which hands the layer to the verdict-drop; a genuine boot
    # keeps its group (its pool sits at the feet, 0.000 above
    # the cut on every measured genuine view). The hair reference
    # is the POOLED modal median, not the top-40% anchor: on long
    # hair the anchor is a small unrepresentative slice. The
    # share is computed exactly over the footwear masks (no
    # 40,000 px cap), and the guard fails closed without a hair
    # pool, without a top cut, or with no footwear pixels.
    if "footwear" in protos and "hair" in fam_vals \
            and top_cut is not None:
        _foot_rows = 0
        _foot_above = 0
        for _nm, (_a, _r) in view.items():
            if _layer_family(_nm) != "footwear" or not _a.any():
                continue
            _rs = np.nonzero(_a)[0]
            _foot_rows += len(_rs)
            _foot_above += int((_rs < top_cut).sum())
        if _foot_rows:
            _hair_modal = _modal_median(
                np.concatenate(fam_vals["hair"]))
            if _footwear_pool_is_hair(
                    protos["footwear"], _hair_modal,
                    _foot_above / _foot_rows):
                del protos["footwear"]
                del fam_vals["footwear"]
    fams = sorted(protos)
    parent = {f: f for f in fams}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Merge on the GROUP protos (loop cycle, 2026-11-22 (27)): the
    # merge asks whether colour can tell two families apart, so it
    # must use the colour each family is actually judged by -- the
    # pooled modal median, the same value the merged group takes as
    # its prototype below. The hair top-40% anchor is NOT that
    # colour: it flips 9.0 -> 23.8 Lab from the footwear proto when
    # ~1,000 pink px join the top pool (measured full-body carve),
    # splitting a group whose pooled modal median never moved
    # ([134,128,136] before AND after) and condemning the hair's own
    # grey shadow as footwear. BUT the pooled modal is only trusted
    # when its dominant bin actually dominates the pool: on the
    # sheet front view the hair pool is 566 px with an 8% modal bin,
    # and that dark bin sits 2.5 Lab from the skin proto -- merging
    # on it would hide real skin contamination inside hair layers
    # (front back-hair flags 88% -> 58% non-hair, measured). So the
    # hair merge proto is the pooled modal only when its bin holds
    # >= MERGE_MODAL_MIN_SHARE of the pool (measured: confident
    # pools 41-71%, diffuse sheet-front pools 6-8%); otherwise it
    # falls back to the top-40% anchor. Skin always keeps its face
    # anchor (a pooled skin modal is poisonable -- cycle
    # 2026-11-21 (3)); every other family already merges on its
    # modal median. The selection lives in protos._merge_protos,
    # shared with split._colour_family_groups (cycle 49).
    merge_protos = _merge_protos(protos, anchor_protos, fam_vals)
    for i, a in enumerate(fams):
        for b in fams[i + 1:]:
            d = float(np.sqrt(((merge_protos[a]
                                - merge_protos[b]) ** 2).sum()))
            if d < PROTO_MERGE_DIST:
                parent[find(a)] = find(b)
    merged = {}
    for f in fams:
        merged.setdefault(find(f), []).append(f)
    groups = []
    for members in merged.values():
        # The SKIN anchor keeps its anchor as the group prototype
        # (loop cycle, 2026-11-21 (3)): mirror of the split-time
        # rule -- the pooled modal median is the fallback for every
        # other family. Hair keeps the pooled modal median when its
        # dominant bin dominates the pool; with a weak modal the
        # top-40% anchor is the proto (fix loop 2026-11-26 (419),
        # protos._hair_group_proto -- the same trust rule the merge
        # proto already uses). The anchor as group proto is still
        # wrong on long hair with a CONFIDENT modal (measured
        # full-body: the dark mass lives below the cut, and the
        # anchor scores back hair 97% leg) -- which is why the
        # fallback fires only on a weak modal, never unconditionally.
        proto = None
        if "skin" in members and "skin" in anchor_protos:
            proto = anchor_protos["skin"]
        elif members == ["hair"]:
            # Fix loop 2026-11-28 (533): the recorded carve-time
            # hair group proto freezes the ruler -- the carve
            # strips pale highlights out of the hair pool, so a
            # re-derived proto drops under its own side effects
            # (measured [174,141,128] -> [167,141,127]) and
            # borderline leg votes flip to hair. The record is
            # the proto the carve judged by, so QA (and the
            # guard's planned-view derivation) judge by the same
            # value. Merged groups (hair + another family) do
            # not use this, mirroring _hair_group_proto's scope;
            # the merge decision itself still uses the derived
            # merge protos.
            if recorded_hair_group_proto is not None:
                proto = np.asarray(recorded_hair_group_proto,
                                   dtype=np.float32)
            else:
                proto = _hair_group_proto(fam_vals, protos)
        if proto is None:
            vals = np.concatenate([v for f in members
                                   for v in fam_vals[f]])
            proto = _modal_median(vals)
        groups.append({"label": "/".join(sorted(members)),
                       "proto": proto,
                       "members": frozenset(members)})
    # Two-tone hair (loop cycle, 2026-11-20 (e)): the same
    # second-prototype rule as split._colour_family_groups, so a
    # saturated hair tone claimed into a hair layer also SCORES as
    # hair here instead of as the nearest grey family. The written
    # layers are the figure here: the pool is the layers' own
    # pixels in the head band (last layer wins overlaps -- the
    # head band is hair/face, and the modal vote is robust to the
    # few hairline pixels either way).
    hair_group = next((g for g in groups if "hair" in g["members"]), None)
    if hair_group is not None and fig is not None and fig.any():
        from .split import _second_hair_proto
        h, w = fig.shape
        lab_frame = np.zeros((h, w, 3), dtype=np.float32)
        for _name, (alpha, rgb) in view.items():
            if alpha.any():
                lab_frame[alpha] = _lab(rgb)[alpha]
        second = _second_hair_proto(lab_frame, fig, hair_group["proto"],
                                    protos.get("skin"))
        if second is not None:
            groups.append({"label": "hair", "proto": second,
                           "members": frozenset({"hair"})})
            # Midpoint anchor (loop cycle, 2026-11-20 (2)): mirror
            # of the split-time rule in _colour_family_groups -- a
            # two-tone head of hair is a LINE in Lab space, and the
            # shaded mid-tone (measured strand medians
            # [181,134,128] / [185,129,127] on the sheet back view)
            # sits nearer to grey footwear than to either end, so
            # without this centre anchor the real strands score
            # 0%/11% hair here even though the split kept them.
            mid = (np.asarray(hair_group["proto"], dtype=np.float32)
                   + np.asarray(second, dtype=np.float32)) / 2.0
            groups.append({"label": "hair", "proto": mid,
                           "members": frozenset({"hair"})})
    # Recorded anchors (loop cycle, 2026-11-21): the split records
    # the two-tone hair anchors it derived from the SOURCE image
    # in the manifest provenance; the written layers' fringe
    # repaint can drop the saturated pool below the floor, so QA's
    # own derivation misses them (sheet back view: 609 written vs
    # 1,924 source pixels). Appended here IN ADDITION to any
    # derived anchors -- a recorded anchor within 2 Lab of an
    # existing hair group is the same anchor twice and skipped.
    # A view whose split found no second tone records nulls and
    # gains nothing (sheet side view: source pool 890 < 1,000, so
    # no theft is possible there).
    if recorded_anchors:
        for _rec in recorded_anchors:
            if _rec is None:
                continue
            _rec = np.asarray(_rec, dtype=np.float32)
            if any("hair" in g["members"]
                   and float(np.sqrt(((g["proto"] - _rec) ** 2).sum()))
                   <= 2.0
                   for g in groups):
                continue
            groups.append({"label": "hair", "proto": _rec,
                           "members": frozenset({"hair"})})
    # Recorded reclaim bands (cycle 5357, see
    # _recorded_reclaim_bands): the major source colours
    # of hair px an applied reclaim moved out of misnamed
    # donors, appended as hair prototypes with the same
    # 2.0 dedup, so the donor family's leftover-derived
    # prototype cannot claim the reclaimed colour.  A
    # non-skin donor-family group whose prototype sits
    # within PROTO_MERGE_DIST of a band is that leftover
    # ruler (5356: topwear proto = the reclaimed green,
    # exact tie, argmin keeps the earlier group): merge
    # hair into it -- colour cannot tell the debris from
    # the lock, the reclaim already judged which px are
    # hair.  Skin never merges: face/neck underlay is
    # kept whole by design and its prototype must stay
    # judgeable.
    if recorded_reclaim_bands:
        for _band in recorded_reclaim_bands:
            _band = np.asarray(_band, dtype=np.float32)
            for _g in groups:
                if "hair" in _g["members"] \
                        or "skin" in _g["members"]:
                    continue
                if float(np.sqrt(
                        ((_g["proto"] - _band) ** 2).sum())) \
                        <= PROTO_MERGE_DIST:
                    _g["members"] = frozenset(
                        set(_g["members"]) | {"hair"})
            if any("hair" in g["members"]
                   and float(np.sqrt(
                       ((g["proto"] - _band) ** 2).sum()))
                   <= 2.0
                   for g in groups):
                continue
            groups.append({"label": "hair", "proto": _band,
                           "members": frozenset({"hair"})})
    # Strand-pool hair proto (fix loop 2026-11-28 (558)): mirror
    # of the split-time rule in _colour_family_groups -- the
    # written strands' own median Lab, appended as a hair group,
    # so the ruler judges a strand by the hair colour the split
    # cut, not by the pooled modal alone. Measured (557): the
    # full-body strand 01 goes 25.6% -> 99.0% hair, strand 02
    # 93.7% -> 99.3%, back hair 94.3% -> 99.3%, legs intact
    # (87.4%/76.4%); schoolgirl front hair 95.5% -> 98.0%, hair
    # base 81.7% -> 99.7%. The strands ARE in the QA hair pool
    # (_layer_family: "hair"), but the pooled modal median is
    # the back hair's colour -- the strand pool is a different
    # statistic of a subset. Same 200 px floor and 2.0 dedup as
    # the split-time rule. GUARD (fix loop 2026-11-28 (560),
    # split._strand_pool_proto_passes_guard): the pool is appended
    # only when it sits nearer a hair-containing pre-append proto
    # than any non-hair proto -- measured (559) to pass every real
    # pool and reject every fully-leg pool on all three stored
    # outputs; without it a fully-leg pool makes both full-body
    # legs judge hair (89.7%/76.7% -> 0.0%/0.0%). Known hole:
    # merged-only leg + canonical-leg contaminant would still
    # pass -- no stored output exhibits it.
    if hair_group is not None:
        _strand_vals = []
        for _nm, (_a, _rgb) in view.items():
            if _parse_lenient(_nm)["base"] == "hair strand" \
                    and _a.any():
                _strand_vals.append(_lab(_rgb)[_a])
        if _strand_vals:
            _spool = np.concatenate(_strand_vals)
            if len(_spool) >= 200:
                _sp = np.median(_spool, axis=0).astype(np.float32)
                if not any("hair" in g["members"]
                           and float(np.sqrt(
                               ((g["proto"] - _sp) ** 2).sum())) <= 2.0
                           for g in groups):
                    from .split import _strand_pool_proto_passes_guard
                    if _strand_pool_proto_passes_guard(groups, _sp):
                        groups.append({"label": "hair", "proto": _sp,
                                       "members": frozenset({"hair"})})
    return groups


def _family_shares(alpha, rgb, groups):
    """Assign a layer's opaque pixels to the nearest prototype group.

    Returns ([(count, share) per group], unmatched_count). A pixel is
    assigned only when its Lab distance to the nearest prototype is
    < FAMILY_LAB_DIST (split.py's family threshold); anything farther
    is unmatched -- for a hair layer, unmatched counts as non-hair.
    """
    from .split import _lab
    total = int(alpha.sum())
    if total == 0 or not groups:
        return [], total
    vals = _lab(rgb)[alpha]
    # split._lab_dist's formula, over a pixel list instead of an image
    dists = np.stack([np.sqrt(((vals - g["proto"]) ** 2).sum(axis=1))
                      for g in groups])
    nearest = dists.argmin(axis=0)
    matched = dists.min(axis=0) < FAMILY_LAB_DIST
    per = []
    for gi in range(len(groups)):
        c = int(((nearest == gi) & matched).sum())
        per.append((c, c / total))
    return per, total - int(matched.sum())


def _family_set_component_masks(alpha, rgb, groups):
    """Connected components per prototype-family SET: {members:
    [(mask, count), ...]} sorted largest-first, under the same
    nearest-proto assignment as _largest_group_clusters. The
    per-component masks let gate 2 judge every blob on its own
    (and test each footwear hair blob for sole-ness on its own
    mask) instead of only the largest per set."""
    import cv2
    from .split import _lab
    total = int(alpha.sum())
    if total == 0 or not groups:
        return {}
    lab = _lab(rgb)
    vals = lab[alpha]
    dists = np.stack([np.sqrt(((vals - g["proto"]) ** 2).sum(axis=1))
                      for g in groups])
    nearest = dists.argmin(axis=0)
    matched = dists.min(axis=0) < FAMILY_LAB_DIST
    out = {}
    seen = []
    for g in groups:
        if g["members"] in seen:
            continue
        seen.append(g["members"])
        same = np.array([h["members"] == g["members"] for h in groups])
        m = np.zeros(alpha.shape, dtype=bool)
        m[alpha] = matched & same[nearest]
        if not m.any():
            out[g["members"]] = []
            continue
        n, labels, stats, _c = cv2.connectedComponentsWithStats(
            m.astype(np.uint8), 8)
        comps = sorted(((labels == i,
                         int(stats[i, cv2.CC_STAT_AREA]))
                        for i in range(1, n)),
                       key=lambda t: -t[1])
        out[g["members"]] = comps
    return out


def _largest_group_clusters(alpha, rgb, groups):
    """Largest connected component per prototype-family SET, as
    (members, count, share) of the layer -- the CLUSTER for gate 2.

    Gate 2 polices a foreign-colour CLUSTER: one coherent region of
    another part's pixels inside this layer. Scattered 1px speckles
    are not a cluster: on near-greyscale art the part's own shading
    gradient crosses the neighbouring family's prototype rung, so
    isolated pixels all over the layer vote foreign while no foreign
    part is there (measured on the cycle-11 best sheet: e.g. front
    topwear's 165px "footwear" flag is 65 separate components, the
    largest 10% of the flagged pixels, and the source pixels are not
    line art -- src V>=80 -- so the flag is shading noise, not
    contamination). A real foreign fragment -- a shoe inside the
    dress -- is one coherent blob, and still fails: the thresholds
    (CONTAM_MAX_SHARE / CONTAM_MAX_PIXELS) are unchanged, only the
    thing they are measured on is now actually a cluster.

    Gate 2 reports EVERY above-threshold component per set, not
    just the largest (loop cycle, 2026-11-21: reporting only the
    largest hid real second blobs -- full-body topwear's 1,167 px
    second lock, the face's 1,988 px second hair blob -- and the
    share line now carries an absolute floor,
    CONTAM_SHARE_MIN_PIXELS, so reporting every component no
    longer adds 2-47 px share-line flags on tiny layers: measured
    across the four outputs, the floor admits every real second
    blob and suppresses 29 sheet-view reassembly artifacts).

    The unit is the family SET (the members frozenset), not the
    prototype group: one family can hold several prototypes --
    the derived second hair proto, its midpoint, and the split's
    recorded anchors are three groups with the same members
    {"hair"} -- and a single coherent region straddles them by
    exact Lab (loop cycle, 2026-11-21: the schoolgirl sole band
    splits 104/156 px across the recorded second and midpoint
    protos, and the 104 px top fragment alone trips the 3% line
    while failing the sole test because it does not reach the
    shoe bottom -- a FAIL flag on a piece of the shoe's own
    sole). Judging per proto would split one blob into
    fragments; the union across same-member groups is the blob
    gate 2 means.
    """
    total = int(alpha.sum())
    if total == 0 or not groups:
        return []
    out = []
    for members, comps in _family_set_component_masks(
            alpha, rgb, groups).items():
        if not comps:
            out.append((members, 0, 0.0))
            continue
        biggest = comps[0][1]
        out.append((members, biggest, biggest / total))
    return out


def _largest_cluster_mask(alpha, rgb, groups, members):
    """Mask of the largest connected component assigned to any
    group whose members are `members` -- the same nearest-proto
    assignment as _largest_group_clusters, but the component
    itself, so a gate can test its geometry."""
    comps = _family_set_component_masks(alpha, rgb, groups).get(
        members)
    if not comps:
        return None
    return comps[0][0]


def _distinct_cluster_flag(seen, flag):
    """Suffix the 2nd+ identical cluster flag so two same-size
    blobs in one layer stay distinguishable in the report (and in
    set-diffs of qa.json): the first keeps its plain text, the
    second gains " (2nd)", the third " (3rd)". `seen` maps the
    plain flag -> count so far. Loop cycle, 2026-11-21: the
    report-every-component change exposed it -- full-body
    topwear holds TWO 353 px hair locks, which printed as one
    duplicated line and made the re-score diff read 38 against
    a 39-flag list."""
    n = seen.get(flag, 0) + 1
    seen[flag] = n
    if n == 2:
        return flag + " (2nd)"
    if n == 3:
        return flag + " (3rd)"
    if n > 3:
        return flag + f" ({n}th)"
    return flag


def _hair_cluster_is_sole(cluster_mask, layer_alpha, hair_union):
    """True when a hair-coloured cluster inside a footwear layer is
    geometrically a shoe sole, not hair (loop cycle, 2026-11-21).

    Measured on the schoolgirl: both brown loafers hold a 346/412 px
    hair-coloured cluster (14-15%) -- the brown leather sole at the
    bottom of each shoe, 324+ px below the lowest hair pixel,
    touching no hair. The layer IS footwear; colour alone cannot
    tell a brown sole from brown hair (the sole sits 15 Lab from
    the hair proto, 22+ from its own family's), and a second
    footwear prototype was already refuted on the full-body boot
    (it would steal genuine hair). Three geometric conditions, all
    required: (a) the cluster does not touch any hair pixel
    (dilated 2 px); (b) it sits entirely below the lowest hair
    pixel -- hair grows from the head, a sole cannot sit above
    hair that reaches the shoe; (c) it reaches the footwear
    layer's bottom edge, within max(5px, 5% of layer height).
    The full-body brown boot fails (b) -- its top sits above the
    long hair's bottom -- so its flags are untouched by this.
    """
    import cv2
    if cluster_mask is None or hair_union is None \
            or not hair_union.any() or not cluster_mask.any():
        return False
    # (a) disconnected from every hair pixel
    dil = cv2.dilate(cluster_mask.astype(np.uint8),
                     np.ones((5, 5), np.uint8)) > 0
    if (dil & hair_union).any():
        return False
    # (b) entirely below the lowest hair pixel
    hair_bottom = int(np.nonzero(hair_union)[0].max())
    cluster_top = int(np.nonzero(cluster_mask)[0].min())
    if cluster_top <= hair_bottom:
        return False
    # (c) reaches the footwear layer's bottom edge (a sole)
    layer_rows = np.nonzero(layer_alpha)[0]
    layer_bottom = int(layer_rows.max())
    cluster_bottom = int(np.nonzero(cluster_mask)[0].max())
    layer_h = layer_bottom - int(layer_rows.min()) + 1
    # The sole need not touch the layer's last row: the shoe's
    # dark outline band sits below it -- measured 6 px on a 134 px
    # schoolgirl layer (4.5%), and the alpha>12 fringe adds a row
    # or two. Tolerance max(5px, 5% of layer height) covers the
    # outline band without reaching mid-shoe.
    if layer_bottom - cluster_bottom > max(5, int(0.05 * layer_h)):
        return False
    return True


def _cluster_is_source_dark_ground(cluster_mask, src_lab,
                                   l_max=GROUND_DARK_L_MAX,
                                   min_share=GROUND_DARK_MIN_SHARE):
    """True when a hair-coloured cluster inside a footwear layer is
    dark ground shadow in the ORIGINAL image, not hair (loop cycle,
    2026-11-26 (444/445)).

    Measured on the full-body: three footwear hair clusters
    (278/177/551 px, y1214-1240) sit on source pixels of dark warm
    grey (RGB median [83, 79, 75]) -- the ground the shoes stand
    on, written as hair because the grey votes hair under the
    prototypes -- while a 277 px repaint cluster below them sits
    on pale source ([145, 141, 135], written dark) and two pale-grey
    clusters ([191, 187, 177], [150, 147, 140]) sit on pale source
    written as-is. Source-darkness separates them: ground 1.00,
    repaint 0.40, pale-grey 0.00 (Lab L < 110, OpenCV scale). The
    rule is footwear-scoped by the caller: source-darkness alone
    is NOT specific (leg-l 0.93, leg-r 0.96, topwear 0.98 are real
    dark-hair contamination), only the footwear scope saves it.
    No source Lab (src_lab None, or the cluster empty) fails
    closed: the cluster stays flagged. A shape mismatch between
    the cluster mask and the source Lab (e.g. a view-sized
    source against a thumbnail-sized mask, loop cycle 2026-11-26
    (446) -- boolean indexing raises IndexError there) fails
    closed the same way: the cluster stays flagged.
    """
    if cluster_mask is None or src_lab is None \
            or not cluster_mask.any():
        return False
    if src_lab.shape[:2] != cluster_mask.shape:
        return False
    vals = src_lab[..., 0][cluster_mask]
    if vals.size == 0:
        return False
    return float((vals < l_max).mean()) >= min_share


def _group_share(per, groups, family):
    """Share of pixels assigned to any group containing `family`
    (a merged group counts for each of its members -- colour cannot
    separate them, by construction of the merge)."""
    return sum(s for g, (_c, s) in zip(groups, per)
               if family in g["members"])


# Layers that must each be ONE connected piece (gate 4), by
# canonical taxonomy base. Resolution goes through
# parse_layer_name, NOT literal name lookup (loop cycle 5233):
# the old exact-name table read a capitalised pre-A11 "Face" /
# "Arm-l" and a view-prefixed "front arm-l" as unpoliced, and a
# bare-number piece ("back hair 01", a spelling the taxonomy
# grammar allows) escaped where "back hair piece 01" was judged.
# Sleeve/hands/legs stay unpoliced here -- gate 9 owns them
# (a sleeve can legitimately split at a bend, hands are two
# masses, "legs" is both legs in one layer by construction).
_ONE_PIECE_SIDED = ("arm", "leg", "footwear")
_ONE_PIECE_UNSIZED = ("face", "neck")


def _is_one_piece(name):
    p = parse_layer_name(name)
    if p["piece"] is not None or p["base"] == "hair strand":
        return True
    if p["base"] in _ONE_PIECE_UNSIZED and p["side"] is None:
        return True
    if p["base"] in _ONE_PIECE_SIDED and p["side"] in ("l", "r"):
        return True
    # an unknown "X piece NN" is still a piece somebody cut --
    # policed as one even though its base is off-contract
    return " piece " in name.lower()


def _base_piece_pair(a, b):
    """The intentional base+pieces pattern (gate 5 exemption): a base
    layer and ITS OWN pieces/strands may overlap; nothing else may.

    Resolved through the taxonomy (loop cycle 5233): the old
    literal prefixes exempted only "back hair piece NN" /
    "topwear piece NN" in exact lowercase, so a piece of any
    other base (stored: "arm-l piece 02", cut from the arm while
    the completed arm keeps the silhouette -- the same pattern),
    a capitalised spelling, or a bare-number piece read as a
    standalone double cover. Semantic pieces (sleeve/collar/
    bodice/skirt against topwear) are different bases and stay
    NOT exempt; piece-vs-piece stays not exempt; a piece of the
    other side or another view is not this base's piece."""
    pa, pb = parse_layer_name(a), parse_layer_name(b)
    if pa["inpainted"] or pb["inpainted"] \
            or pa["view"] != pb["view"]:
        return False
    # the hair base carries its strands (strands are pieces of
    # the hair mass, not of the base layer by name)
    for base_p, strand_p in ((pa, pb), (pb, pa)):
        if base_p["base"] == "hair base" \
                and base_p["piece"] is None \
                and strand_p["base"] == "hair strand":
            return True
    if pa["base"] is None or pa["base"] != pb["base"] \
            or pa["side"] != pb["side"]:
        return False
    return (pa["piece"] is None) != (pb["piece"] is None)


def _overdraw_pair(a, b):
    """The intentional overdraw stack (gate 5 exemption,
    loop cycle 5334): the hair base / back hair drawn
    UNDER the front hair (research queue item 5 --
    hidden plates must exist or moving the front hair
    opens a hole) is the intended stack, like features
    over the face plate.  Only the base plates against
    the front hair itself; pieces, strands and every
    other pairing stay policed.  Cycle 5336 adds the
    neck drawn longer UNDER the topwear/collar (a
    topwear piece may be the collar itself, so the
    piece restriction lifts on the topwear side
    only; a neck piece stays policed).  Cycle 5337
    adds the leg drawn under the skirt/footwear
    (same piece rule; opposite-side footwear is not
    the intended stack).  Cycle 5338 adds the
    topwear drawn under an arm crossed over the
    torso (base topwear against a base arm only;
    pieces on either side stay policed).  Cycle 5339
    adds the topwear drawn under front hair over the
    torso (base plates only)."""
    pa, pb = parse_layer_name(a), parse_layer_name(b)
    if pa["inpainted"] or pb["inpainted"] \
            or pa["view"] != pb["view"]:
        return False
    bases = {pa["base"], pb["base"]}
    if "leg" in bases and bases & {"bottomwear",
                                   "footwear"}:
        # Cycle 5337: leg drawn under skirt/footwear.
        # A skirt/footwear piece may be the occluder
        # itself, so the piece restriction lifts on
        # that side only; a leg piece stays policed,
        # and leg-l under footwear-r is not the stack.
        leg_p = pa if pa["base"] == "leg" else pb
        occ_p = pb if leg_p is pa else pa
        if leg_p["piece"] is not None:
            return False
        return not (leg_p["side"] and occ_p["side"]
                    and leg_p["side"] != occ_p["side"])
    if bases == {"neck", "topwear"}:
        neck_p = pa if pa["base"] == "neck" else pb
        return neck_p["piece"] is None
    if bases == {"topwear", "arm"}:
        # Cycle 5338: topwear drawn under an arm over
        # the torso.  Receiver is the base plate and
        # the occluder a base arm; pieces stay policed.
        return pa["piece"] is None \
            and pb["piece"] is None
    if bases == {"topwear", "front hair"}:
        # Cycle 5339: topwear drawn under front hair
        # over the torso (back hair is behind the
        # topwear, never this stack).  Base plates
        # only; pieces stay policed.
        return pa["piece"] is None \
            and pb["piece"] is None
    if pa["piece"] is not None \
            or pb["piece"] is not None:
        return False
    return "front hair" in bases and bool(
        bases & {"hair base", "back hair"})


def _gate5_excluded(name):
    """Face plate / ears: excluded from gate 5 (and gate 11's
    structural cover) because features-over-plate and hair-over-
    ears are the intended stack. By canonical base (loop cycle
    5233), so "Face", "ears-l piece 01" and "front face" are
    excluded like "face"/"ears-l" -- the literal list let those
    spellings invent a double cover against the hair/neck."""
    return parse_layer_name(name)["base"] in ("face", "ear")


def _strict_gates(view, facing="front", recorded_anchors=None,
                  recorded_skin_proto=None, src_lab=None,
                  recorded_hair_group_proto=None,
                  recorded_reclaim_bands=None):
    """Run strict gates 1-7 and 9 over one character (or one sheet
    view; gate 8 omission is _omission_gates). view:
    {base_name: (alpha, rgb)}; facing: "front" applies
    the hard arm rules, "side"/"back" only warn on missing arms.
    recorded_anchors: (second, midpoint, light) hair prototypes
    the split recorded from the source image (see
    _recorded_hair_anchors) -- appended to the derived groups, so
    a two-tone head whose written pool fell below the derivation
    floor still scores its shaded strands as hair, and a
    highlight tone the written pool cannot derive at all still
    scores its light-pink locks as hair. recorded_skin_proto: the
    split's clean cheek-sample skin prototype (see
    _recorded_skin_proto) -- guards the face-median skin anchor
    against a hollow-shell face. recorded_hair_group_proto: the
    carve-time hair group prototype (see
    _recorded_hair_group_proto) -- freezes the hair ruler so the
    carve's own side effects cannot move it. src_lab: the ORIGINAL image in
    Lab (OpenCV 0-255 scale, same shape as the view canvases), or
    None -- feeds the gate-2 ground-shadow exemption only; None
    fails closed (no cluster is exempted). Returns (fail_flags,
    warn_flags)."""
    fails, warns = [], []
    if not view:
        return fails, warns
    fig = None
    for name, (alpha, _rgb) in view.items():
        if _is_scene_layer(name):
            continue
        fig = alpha if fig is None else (fig | alpha)
    if fig is None or not fig.any():
        return fails, warns
    fig_area = int(fig.sum())
    _ys, _xs = np.nonzero(fig)
    fig_h = int(_ys.max()) - int(_ys.min()) + 1
    bboxes = {}
    for name, (alpha, _r) in view.items():
        if alpha.any():
            ys, xs = np.nonzero(alpha)
            bboxes[name] = (int(xs.min()), int(ys.min()),
                            int(xs.max()) + 1, int(ys.max()) + 1)
    groups = _prototype_groups(view, recorded_anchors=recorded_anchors,
                               recorded_skin_proto=recorded_skin_proto,
                               recorded_hair_group_proto=recorded_hair_group_proto,
                               recorded_reclaim_bands=recorded_reclaim_bands)
    _shares = {}

    def shares_of(name):
        if name not in _shares:
            a, rgb = view[name]
            _shares[name] = _family_shares(a, rgb, groups)
        return _shares[name]

    _dom = {}

    def dominant_group(name):
        """The prototype group nearest to the layer's OWN dominant
        colour, or None. Pixel-share assignment is a coin flip when
        two families sit close in Lab (this art's dusty-mauve hair is
        ~23 units from its grey tights); the dominant colour of the
        whole layer is not -- a "strand" whose main colour is leg
        grey is a leg, whatever half its shaded pixels vote for."""
        if name in _dom:
            return _dom[name]
        from .split import _lab
        a, rgb = view[name]
        out = None
        if int(a.sum()) >= 50 and groups:
            vals = _lab(rgb)[a]
            if len(vals) > 40000:
                vals = vals[np.linspace(0, len(vals) - 1,
                                        40000).astype(int)]
            dom = _modal_median(vals)
            dists = [(float(np.sqrt(((dom - g["proto"]) ** 2).sum())), g)
                     for g in groups]
            dists.sort(key=lambda t: t[0])
            if dists[0][0] <= FAMILY_LAB_DIST:
                out = dists[0][1]
        _dom[name] = out
        return out

    # -- gate 1: hair purity (hard fail) ------------------------------
    for name in sorted(view):
        if _layer_family(name) != "hair":
            continue
        total = int(view[name][0].sum())
        if total < 50:
            continue
        dg = dominant_group(name)
        if dg is not None and "hair" not in dg["members"]:
            fails.append(f"{name}: dominant colour is "
                         f"{dg['label']}-coloured, not hair -- "
                         f"layer is not hair at all")
        per, unmatched = shares_of(name)
        hair_share = _group_share(per, groups, "hair")
        skin_share = _group_share(per, groups, "skin")
        foreign = [(g["label"], s) for g, (_c, s) in zip(groups, per)
                   if "hair" not in g["members"] and s > 0]
        worst_foreign = max((s for _l, s in foreign), default=0.0)
        if hair_share < HAIR_MIN_FAMILY_SHARE \
                or skin_share > HAIR_MAX_SKIN_SHARE \
                or worst_foreign > HAIR_MAX_FOREIGN_SHARE:
            bits = [(lab, s) for lab, s in foreign if s >= 0.01]
            if unmatched / total >= 0.01:
                bits.append(("other/unmatched", unmatched / total))
            bits.sort(key=lambda t: -t[1])
            breakdown = ", ".join(f"{lab} {s:.0%}" for lab, s in bits)
            tail = ("layer is mostly body, not hair"
                    if hair_share < 0.5 else "fails hair purity")
            fails.append(f"{name}: {1.0 - hair_share:.0%} non-hair "
                         f"pixels ({breakdown}) -- {tail}")

    # -- gate 2: foreign-colour contamination (all structural layers)
    # The hair union, for the shoe-sole exemption below: a
    # hair-coloured cluster inside footwear is a sole, not hair,
    # when it is disconnected from all hair, entirely below all
    # hair, and reaches the footwear's bottom edge.
    hair_union = None
    for _nm, (_a, _r) in view.items():
        if _layer_family(_nm) == "hair" and _a.any():
            hair_union = _a if hair_union is None else (hair_union | _a)
    for name in sorted(view):
        fam = _layer_family(name)
        if fam is None:
            continue
        total = int(view[name][0].sum())
        if total < 50:
            continue
        dg = dominant_group(name)
        if fam != "hair" and dg is not None \
                and fam not in dg["members"]:
            # (hair layers: gate 1 already emits this exact verdict)
            fails.append(f"{name}: dominant colour is "
                         f"{dg['label']}-coloured, not {fam} -- "
                         f"layer is not {fam} at all")
        per, _un = shares_of(name)
        # Gate 2 judges a CLUSTER, not a pixel total: every
        # connected component of the foreign-assigned pixels (see
        # _family_set_component_masks). Scattered shading speckles
        # are not contamination; a coherent foreign blob still
        # fails. A blob fails on the pixel line outright, or on
        # the share line when it is at least CONTAM_SHARE_MIN_PIXELS
        # -- below that a high share is fringe, not a blob.
        # The shoe-sole exemption is tested per component, on
        # that component's own mask: a sole beside a lock is
        # warned, the lock still fails.
        comp_masks = _family_set_component_masks(view[name][0],
                                                 view[name][1], groups)
        seen_cluster = {}
        for members, comps in comp_masks.items():
            if fam in members:
                continue
            for cmask, c in comps:
                s = c / total
                if not (c > CONTAM_MAX_PIXELS
                        or (s > CONTAM_MAX_SHARE
                            and c >= CONTAM_SHARE_MIN_PIXELS)):
                    continue
                if fam == "footwear" and "hair" in members \
                        and hair_union is not None:
                    if _hair_cluster_is_sole(cmask, view[name][0],
                                             hair_union):
                        msg = (f"{name} hair-coloured cluster "
                               f"({c}px, {s:.0%} of the layer) "
                               f"exempted as a shoe sole: below "
                               f"all hair, disconnected from "
                               f"hair, at the footwear bottom "
                               f"edge")
                        warns.append(_distinct_cluster_flag(
                            seen_cluster, msg))
                        continue
                if fam == "footwear" and "hair" in members \
                        and _cluster_is_source_dark_ground(
                            cmask, src_lab):
                    msg = (f"{name} hair-coloured cluster "
                           f"({c}px, {s:.0%} of the layer) "
                           f"exempted as dark ground shadow: "
                           f"source-dark in the original image, "
                           f"inside footwear")
                    warns.append(_distinct_cluster_flag(
                        seen_cluster, msg))
                    continue
                label = "/".join(sorted(members))
                msg = (f"{name} contains {label}-coloured "
                       f"cluster ({c}px, {s:.0%} of the layer)")
                fails.append(_distinct_cluster_flag(seen_cluster, msg))

    # -- gate 3: arm completeness --------------------------------------
    def _side_area(side):
        # Canonical base+side (loop cycle 5239): the literal
        # arm-l/sleeve-l lookup read a view-prefixed, capitalised
        # or piece-numbered arm (96 stored arm/sleeve variant
        # layers, incl. "arm-l piece 02" cut from the completed
        # arm) as a missing arm. Pieces union into their side;
        # an _inpainted twin alone is not an arm (cycle 5232).
        m = None
        for nm, (a, _r) in view.items():
            if not isinstance(nm, str):
                continue
            parsed = _parse_lenient(nm)
            if parsed["base"] in ("arm", "sleeve") \
                    and parsed["side"] == side \
                    and not parsed["inpainted"]:
                m = a if m is None else (m | a)
        return int(m.sum()) if m is not None else None

    if facing == "front":
        areas = {s: _side_area(s) for s in ("l", "r")}
        for s in ("l", "r"):
            if areas[s] is None:
                fails.append(f"arm-{s} missing: no arm or sleeve "
                             f"layer on the {s} side")
        if areas["l"] is not None and areas["r"] is not None:
            lo, hi = min(areas.values()), max(areas.values())
            if hi > 0 and lo < ARM_MIN_PAIR_RATIO * hi:
                fails.append(
                    f"arm asymmetry: arm-l {areas['l']}px vs "
                    f"arm-r {areas['r']}px (smaller arm is "
                    f"{lo / hi:.0%} of the larger)")
        for s in ("l", "r"):
            if areas[s] is not None \
                    and areas[s] < ARM_MIN_FIGURE_SHARE * fig_area:
                fails.append(f"arm-{s} is a sliver "
                             f"({areas[s] / fig_area:.1%} of figure)")
    else:
        if _side_area("l") is None and _side_area("r") is None:
            warns.append(f"no arm layers at all in this {facing} view")

    # -- gate 4: joined / fused pieces ---------------------------------
    _gate4_failed = set()
    for name in sorted(view):
        if not _is_one_piece(name):
            continue
        alpha = view[name][0]
        total = int(alpha.sum())
        if total < 20:
            continue
        comps = _components(alpha)
        if len(comps) > 1:
            areas = sorted((c["area"] for c in comps), reverse=True)
            main_share = areas[0] / total
            second_share = areas[1] / total
            if main_share < PIECE_MAIN_MIN_SHARE \
                    or second_share > PIECE_SECOND_MAX_SHARE:
                _gate4_failed.add(name)
                fails.append(f"{name}: {len(comps)} separate "
                             f"components (largest {main_share:.0%}), "
                             f"not one piece")
    piece_sets = {}
    for name in view:
        # Group by canonical (view, base, side) (loop cycle
        # 5233): the literal parent prefix split one set across
        # spellings ("Back hair piece 01" vs "back hair piece
        # 02"), so their bbox overlap was never judged, and a
        # bare-number piece joined no set at all.
        p = parse_layer_name(name)
        if p["base"] == "hair strand":
            key = f"{p['view'] or ''}|hair strand|"
        elif p["piece"] is not None:
            key = (f"{p['view'] or ''}|{p['base']}|"
                   f"{p['side'] or ''}")
        elif " piece " in name.lower():
            key = "unknown|" + name.lower().rsplit(" piece ", 1)[0]
        else:
            continue
        piece_sets.setdefault(key, []).append(name)
    for _parent, pieces in sorted(piece_sets.items()):
        for name in pieces:
            bb = bboxes.get(name)
            if bb:
                h = bb[3] - bb[1]
                if h > PIECE_MAX_FIGURE_HEIGHT * fig_h:
                    fails.append(f"{name}: piece spans {h}px = "
                                 f"{h / fig_h:.0%} of the figure "
                                 f"height -- pieces not separated")
        for i, a_name in enumerate(pieces):
            for b_name in pieces[i + 1:]:
                ba, bb = bboxes.get(a_name), bboxes.get(b_name)
                if not ba or not bb:
                    continue
                ix = max(0, min(ba[2], bb[2]) - max(ba[0], bb[0]))
                iy = max(0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
                ov = ix * iy
                smaller = min((ba[2] - ba[0]) * (ba[3] - ba[1]),
                              (bb[2] - bb[0]) * (bb[3] - bb[1]))
                if smaller > 0 and ov > PIECE_MAX_BBOX_OVERLAP * smaller:
                    fails.append(f"{a_name} and {b_name}: piece "
                                 f"bboxes overlap {ov / smaller:.0%} "
                                 f"-- pieces not separated")

    # -- gate 5: double coverage ---------------------------------------
    # Structural siblings only: the face plate and ears are excluded
    # because features-over-plate is the intended stack (PLAN_v08
    # section 2); what this gate polices is two major parts claiming
    # the same body region (v6: topwear AND skirt both holding the
    # whole dress).
    # Giant layers (gate 6 rule, computed here so gate 5 can say
    # whether an overlap is a CONSEQUENCE of a giant layer or a
    # STANDALONE overlap: cycle 47 measured gate 5 as the top
    # failure class, 41/80 flags, and the two classes need different
    # fixes -- draining the giant layer drains its flags, while a
    # standalone overlap is a real split defect of its own).
    giant_layers = set()
    for name in sorted(view):
        cap_key = _size_cap(name)
        if cap_key is None:
            continue
        total = int(view[name][0].sum())
        if total > 0 and total / fig_area > SIZE_MAX_SHARE[cap_key]:
            giant_layers.add(name)
    structural = [n for n in sorted(view)
                  if _is_structural(n) and not _gate5_excluded(n)]
    for i, a in enumerate(structural):
        for b in structural[i + 1:]:
            if _base_piece_pair(a, b) \
                    or _overdraw_pair(a, b):
                continue
            aa, bb = view[a][0], view[b][0]
            ov = int((aa & bb).sum())
            if ov == 0:
                continue
            pa, pb = int(aa.sum()), int(bb.sum())
            smaller = min(pa, pb)
            if smaller > 0 and ov > DOUBLE_COVER_MAX * smaller:
                sname = a if pa <= pb else b
                if a in giant_layers or b in giant_layers:
                    culprit = a if a in giant_layers else b
                    tag = f" -- giant-layer overlap (G6: {culprit})"
                else:
                    tag = " -- standalone overlap"
                fails.append(f"{a} and {b} double-cover "
                             f"{ov / smaller:.0%} of {sname}{tag}")
    # -- gate 6: layer implausibly large for its part -----------------
    # A single layer holding far more of the figure than its part
    # could ever be means the model labelled a whole body region as
    # one small part (sheet3's giant footwear layers). Judged on the
    # layer's share of the figure union, so overlaps cannot inflate
    # it; base+pieces are judged per layer, not summed, because the
    # pieces pattern is intentional.
    for name in sorted(view):
        cap_key = _size_cap(name)
        if cap_key is None:
            continue
        total = int(view[name][0].sum())
        if total == 0:
            continue
        share = total / fig_area
        cap = SIZE_MAX_SHARE[cap_key]
        if share > cap:
            fails.append(f"{name}: {total}px = {share:.0%} of the "
                         f"figure -- too large for a {cap_key} layer "
                         f"(cap {cap:.0%})")
    # -- gate 7: eyewhite purity --------------------------------------
    # Eyewhite is white by definition, and the colour gates skip
    # face features (_layer_family returns None for them), so a
    # hair-coloured rectangle shipped as "eyewhite" was only ever
    # caught by the size cap -- schoolgirl 2026-11-21: all four
    # eyewhite layers are brown hair-coloured rectangles
    # (modal Lab ~[103, 145, 141], white share 0.00) flagged only
    # for size (6% vs the 5% cap). Judged on the layer's OWN
    # pixels, not the family prototypes: pure white sits within
    # FAMILY_LAB_DIST of pale skin, so a prototype vote cannot
    # tell a clean eyewhite from a skin-filled one.
    from .split import _lab as _lab7
    for name in sorted(view):
        if _parse_lenient(name)["base"] != "eyewhite":
            continue
        total = int(view[name][0].sum())
        if total < 50:
            continue
        lab = _lab7(view[name][1])[view[name][0]]
        chroma = np.sqrt((lab[:, 1] - 128.0) ** 2
                         + (lab[:, 2] - 128.0) ** 2)
        white = ((lab[:, 0] >= EYEWWHITE_MIN_L)
                 & (chroma <= EYEWWHITE_MAX_CHROMA))
        white_share = float(white.mean()) if len(white) else 0.0
        if white_share < EYEWWHITE_MIN_WHITE_SHARE:
            fails.append(f"{name}: only {white_share:.0%} of its "
                         f"pixels are white -- eyewhite is not white")
    # -- gate 9: debris / fragmentation (audit A6) --------------------
    fails.extend(_debris_gates(view, already_failed=_gate4_failed))
    return fails, warns


def _components(mask):
    import cv2
    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    comps = []
    for i in range(1, n):
        comps.append({"area": int(stats[i, cv2.CC_STAT_AREA]),
                      "bbox": [int(stats[i, cv2.CC_STAT_LEFT]),
                               int(stats[i, cv2.CC_STAT_TOP]),
                               int(stats[i, cv2.CC_STAT_LEFT]
                                   + stats[i, cv2.CC_STAT_WIDTH]),
                               int(stats[i, cv2.CC_STAT_TOP]
                                   + stats[i, cv2.CC_STAT_HEIGHT])],
                      "centroid": [float(cents[i][0]), float(cents[i][1])]})
    return comps


def _detached_fraction(mask, W, H):
    comps = _components(mask)
    if not comps:
        return 0.0, 0
    main = max(comps, key=lambda c: c["area"])
    mx = max(10.0, 0.02 * max(W, H))
    mb = main["bbox"]
    detached = 0
    n_det = 0
    for c in comps:
        if c is main:
            continue
        b = c["bbox"]
        touches = not (b[2] < mb[0] - mx or b[0] > mb[2] + mx
                       or b[3] < mb[1] - mx or b[1] > mb[3] + mx)
        if not touches:
            detached += c["area"]
            n_det += 1
    return detached / max(1, int(mask.sum())), n_det


# ----------------------------------------------------------------------
# GATE 9: debris / fragmentation (audit A6, loop cycle 5109). Before
# this gate detached debris was warning-level only, so the worst
# layers in the stored outputs looked nearly clean in the fail
# score: schoolgirl front hair 23% detached / hair base 14% (248
# components) / glasses 34%, full-body front hair 57% (283
# components) / back hair 42% (278), topwear a 91-96-speck debris
# field at only ~1-9% detached -- while the fail score said 3.
# Gate 4 already FAILs one-piece layers (arm/leg/footwear/face/
# neck/pieces/strands) whose main mass is <90%; gate 9 covers the
# layers gate 4 does not (front/back hair, hair base, topwear,
# skirt, sleeve, ears, features, glasses) and the speck-field
# fragmentation gate 4's share lines cannot see. A layer gate 4
# already failed is not re-flagged here -- one defect, one flag.
# Legitimate multi-mass parts are protected three ways: a second
# mass whose bbox sits near the main mass is not detached at all
# (bangs locks, skirt panels); one or two far masses can be
# bilateral anatomy and never trip the share prong (see
# DEBRIS_MIN_DETACHED); true stroke parts get the higher share
# line. *_inpainted twins, background and prop are not judged.
# ----------------------------------------------------------------------
def _debris_gates(view, already_failed=frozenset()):
    """Gate 9 over one character/view. view: {base_name:
    (alpha, rgb)}. Returns fail_flags (one per offending layer,
    naming every prong it tripped)."""
    fails = []
    for name in sorted(view):
        if name in already_failed or _is_scene_layer(name) \
                or _parse_lenient(name)["inpainted"]:
            continue
        alpha = view[name][0]
        total = int(alpha.sum())
        if total < DEBRIS_MIN_PIXELS:
            continue
        comps = _components(alpha)
        if len(comps) <= 1:
            continue
        H, W = alpha.shape[:2]
        frac, n_det = _detached_fraction(alpha, W, H)
        specks = sum(1 for c in comps if c["area"] <= 5)
        stroke = _is_stroke_layer(name)
        reasons = []
        share_line = DEBRIS_STROKE_MAX_SHARE if stroke \
            else DEBRIS_MAX_DETACHED_SHARE
        if frac > share_line and n_det >= DEBRIS_MIN_DETACHED:
            reasons.append(
                f"{frac:.0%} detached debris ({n_det} stray "
                f"components)")
        if len(comps) > FRAGMENT_MAX_COMPONENTS:
            reasons.append(f"{len(comps)} components")
        if specks > FRAGMENT_MAX_SPECKS:
            reasons.append(f"{specks} speck components (<=5px)")
        if reasons:
            fails.append(f"{name}: {'; '.join(reasons)} -- "
                         f"debris/fragmentation gate")
    return fails


def _is_blue_iris_rgb(rgb):
    """Bool mask of blue, saturated iris-coloured pixels in an RGB
    uint8 array (OpenCV HSV hue 90-135, sat > 70, val > 40)."""
    try:
        import cv2
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16)
        return (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 135) \
            & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 40)
    except Exception:
        # fallback without cv2: strongly blue-dominant pixels
        r = rgb[:, :, 0].astype(np.int16)
        g = rgb[:, :, 1].astype(np.int16)
        b = rgb[:, :, 2].astype(np.int16)
        return (b > r + 30) & (b > g + 15) & (b > 60)


# ----------------------------------------------------------------------
# GATE 8: omission (audit A5, loop cycle 5108). PLAN_v08 section 1:
# every contract layer present, or an honest recorded absence --
# silent absence is a defect. Before this gate most missing parts
# were warning-level flags only, so DROPPING a hard part improved
# the fail score (improvement by omission: sheet front shipped no
# face/eyewhites/brows, schoolgirl no eyewhites/ears/arm-r, and the
# ruler barely noticed). The gate is evidence-based so legitimate
# crops/views are not false-failed: a part is only required when a
# sibling proves it should exist (face present -> eye stack;
# footwear present -> legs; legs present -> footwear unless a
# barefoot absence is recorded). Back views require no face
# features (phantom features are A3's job), side views require one
# iris not a pair, ears/hands/front-vs-back-hair are warn-only
# (hair legitimately covers ears, hands legitimately live inside
# arm layers, short hair has no back hair), and nose/mouth are not
# required at all (A4 merges <=2px ones into the face stack).
# Bottomwear/hosiery/glasses applicability cannot be read from
# layer names (a dress is topwear-only), so they are not gated.
# An empty (0px) layer counts as missing, and an *_inpainted twin
# never counts as the part itself.
# ----------------------------------------------------------------------
_ABSENCE_PHRASES = ("covered by bangs", "covered by hair",
                    "hidden by hair", "not separable",
                    "no separable", "recorded absence",
                    "not visible", "occluded", "barefoot",
                    "not present in source",
                    "does not exist in source", "absent")


def _absence_recorded(notes, tokens):
    """True when one clause of `notes` names a part (any token) AND
    records its honest absence. A failure admission ("no brow
    stroke found") is not an absence record and does not excuse."""
    if not notes:
        return False
    import re as _re
    for clause in _re.split(r"[;.\n]", notes.lower()):
        if any(t in clause for t in tokens) and \
                any(p in clause for p in _ABSENCE_PHRASES):
            return True
    return False


def _absence_notes(man):
    """Recorded-absence notes from one manifest, clause-separated.

    Loop cycle 5161: analyse() read provenance + warnings, but
    analyse_sheet() read only the sheet root's warnings -- the
    per-view face-cascade records (front face/eyebrow-l/r absent,
    side iris-l/r absent in the stored sheet) never reached the
    omission gate, so measured determinations read as silent drops
    (4 of the sheet's 37 flags). Each provenance entry and warning
    is its own clause, and the face-cascade JSON is rendered per
    final feature ("eyebrow-l absent: no brow stroke...") so one
    feature's absence cannot excuse another part named elsewhere
    in the same JSON blob."""
    if not isinstance(man, dict):
        return ""
    clauses = []
    prov = man.get("provenance")
    if isinstance(prov, dict):
        for key, val in prov.items():
            if key == "face cascade":
                try:
                    final = json.loads(val).get("final")
                except Exception:
                    final = None
                if isinstance(final, dict) and final:
                    for feat, rec in sorted(final.items()):
                        if isinstance(rec, dict):
                            clauses.append(
                                f"{feat} {rec.get('outcome', '')}: "
                                f"{rec.get('reason', '')}")
                    continue
            clauses.append(f"{key}: {val}")
    if isinstance(man.get("warnings"), list):
        clauses += [str(w) for w in man["warnings"]]
    return "; ".join(clauses)


def _omission_gates(pixels, facing="front", notes=""):
    """Gate 8 over one character/view. pixels: {base_name: px}.
    Returns (fail_flags, warn_flags)."""
    fails, warns = [], []

    # Presence resolves through the taxonomy, not literal name
    # lookup (loop cycle 5232, mirror of the pair gate 5226): the
    # literal table read "ears-l"+"ear-r" as a dropped ear pair
    # while a lone singular "ear-l" read as no ears at all, a
    # "leg-r piece 01" as a dropped leg, and a capitalised
    # pre-A11 "Face" as no face plate. Piece-numbered layers
    # count as their base; empty layers and _inpainted twins do
    # not count as the part; unknown names count as nothing.
    parsed = [parse_layer_name(n) for n, px in pixels.items()
              if isinstance(n, str) and px > 0]
    parsed = [q for q in parsed
              if q["base"] is not None and not q["inpainted"]]

    def present(base, side=None):
        return any(q["base"] == base
                   and (side is None or q["side"] == side)
                   for q in parsed)

    def require(part, tokens, why):
        if not _absence_recorded(notes, tokens):
            fails.append(f"{part} missing or empty: {why} and no "
                         f"recorded absence -- omission gate")

    face = present("face")
    eye_feats = any(present(p) for p in
                    ("iris", "eyewhite", "eyebrow", "eyelash"))
    hair_any = any(present(b) for b in
                   ("hair strand", "front hair", "back hair",
                    "hair base"))
    front_hair = (present("front hair") or present("hair base")
                  or present("hair strand"))
    back_hair = present("back hair")
    topwear = present("topwear")
    legs = [s for s in ("l", "r") if present("leg", s)]
    if any(q["base"] == "leg" and q["side"] is None
           for q in parsed):
        # unsided "legs" (alias of the leg class) is both legs
        legs = ["l", "r"]
    footwear = [s for s in ("l", "r") if present("footwear", s)]

    if facing in ("front", "side"):
        if not face and (eye_feats or present("mouth")
                         or present("nose")):
            require("face", ("face",),
                    "eye/mouth features present but no face plate")
        elif not face and facing == "front" and hair_any \
                and (present("neck") or topwear):
            require("face", ("face",),
                    "front view has hair and body but no face plate")
        if facing == "front" and (face or eye_feats):
            # eye stack required by a face OR by surviving eye
            # features (sheet front: irises shipped, face and the
            # rest of the stack dropped -- each absence counts)
            for s in ("l", "r"):
                if not present("iris", s):
                    require(f"iris-{s}",
                            (f"iris-{s}", f"iris {s}"),
                            "eyes are baked in or dropped")
                for part in ("eyewhite", "eyebrow", "eyelash"):
                    if not present(part, s):
                        require(f"{part}-{s}",
                                (f"{part}-{s}", f"{part} {s}"),
                                "the eye stack is incomplete")
        if face and facing == "side":
            if not present("iris"):
                require("iris", ("iris",),
                        "side face present but no iris layer")
            elif not present("eyewhite"):
                warns.append("side view: iris present but no "
                             "eyewhite layer")
        if face and topwear and not present("neck"):
            require("neck", ("neck",),
                    "face and topwear present but nothing "
                    "connects them")
    # back view: no face/feature/neck requirements -- phantom
    # features there are suppressed at emit (A3), not gated here.
    if not hair_any and (face or topwear):
        require("hair", ("hair",),
                f"{facing} view has a body but no hair layer "
                f"at all")
    elif facing == "front" and hair_any:
        if not front_hair:
            warns.append("no front hair / hair base / strands "
                         "(back hair only)")
        if not back_hair:
            warns.append("no back hair layer (short hair, or "
                         "dropped?)")
    if not topwear and (present("neck") or legs
                        or present("arm")
                        or present("sleeve")):
        require("topwear", ("topwear",),
                "body layers present but no garment layer")
    # legs <-> footwear: each proves the other should exist
    if footwear and not legs:
        require("leg-l/leg-r", ("leg",),
                "footwear layers exist but no legs connect them")
    elif len(legs) == 1 and facing in ("front", "back"):
        missing = "r" if legs == ["l"] else "l"
        require(f"leg-{missing}", (f"leg-{missing}", f"leg {missing}"),
                "one leg present, its pair dropped")
    if legs and not footwear:
        if facing == "side":
            warns.append("side view: legs present but no "
                         "footwear layer")
        else:
            require("footwear-l/footwear-r", ("footwear", "shoe"),
                    "legs present but no footwear (barefoot "
                    "must be a recorded absence)")
    elif len(footwear) == 1 and facing in ("front", "back"):
        missing = "r" if footwear == ["l"] else "l"
        require(f"footwear-{missing}",
                (f"footwear-{missing}", f"footwear {missing}"),
                "one shoe present, its pair dropped")
    if facing == "front":
        ears = [s for s in ("l", "r") if present("ear", s)]
        if len(ears) == 1:
            missing = "r" if ears == ["l"] else "l"
            require(f"ears-{missing}",
                    (f"ears-{missing}", f"ear {missing}"),
                    "one ear present, its pair dropped")
        elif face and not ears:
            warns.append("no ear layers (covered by hair, or "
                         "dropped?)")
        if present("arm") and not present("hands") \
                and not present("handwear"):
            warns.append("no hands/handwear layer (hands inside "
                         "the arm layers, or dropped?)")
    return fails, warns


# ----------------------------------------------------------------------
# GATE 10: structural integrity (audit A7, loop cycle 5110). The
# manifest is the contract the AE panel and rig consume; before this
# gate a broken manifest scored exactly like a sound one -- analyse()
# silently SKIPPED layers whose file was missing, empty layers
# shipped as sections (sheet side back hair piece 01/03 at 0px),
# dangling parents were dropped by the AE panel without a word
# (sheet: 15, schoolgirl: both irises), and manifest pixels/bbox
# could disagree with the written PNGs (sheet's pre-A1 scaled
# bboxes). A1-A4 repair these at emit; this gate makes QA FAIL any
# output where they survive, so a PASS means the manifest is sound,
# not just the colours. Optional fields (parent/pivot/z/bbox/pixels/
# composite_order/in_composite) are judged only when present -- old
# manifests and minimal fixtures omit them and absence is not a
# defect. Duplicate z is legitimate (pieces share a z band); what
# fails is a non-numeric z or a composite_order that is not
# z-sorted. Systemic classes (dangling parents, manifest/PNG
# disagreement, composite mismatch) aggregate into one flag each
# naming the layers, so one broken writer does not flood the score;
# empty/tiny/missing-file layers flag per layer.
#
# Unknown/combined sections (loop cycle 5276): every prototype
# judge learned to name an unknown layer (cycles 5264-5275), but
# strict QA itself never did -- a clean character whose hair
# strand was renamed "front hair combined" (or bare "hair",
# "prop-x", an unknown _inpainted twin) PASSed with zero flags,
# so a joined piece could clear the very gate a PASS verdict and
# a VERSION bump rest on, against John's every-piece-its-own-
# section standard. A usable plate whose name resolves to no
# taxonomy class now fails here, as does a layer recorded as a
# combine of several constituents even under a known name
# (combining strands into "hair strand 01" is still a joined
# piece). View-N sheet labels, aliases and recorded-gap bases
# (handwear) resolve known and stay clean; a single-constituent
# combine is a rename, not a join; an unusable/missing plate is
# named for its plate only, mirroring the prototype series.
# Stored baselines carry no unknown layers (schoolgirl/full-body/
# sheet checked), so their scores do not move; the stored sheet
# combine proofs gain the flag their combined layer earned.
# ----------------------------------------------------------------------
def _structural_gates(man, records):
    """Gate 10 over a whole manifest. records: [(rec, pixels, bbox)]
    in manifest order; pixels None = the layer file is missing,
    pixels -1 = the file exists but is unusable (corrupt,
    wrong-size, alpha-less, not a regular file -- already
    fail-flagged by _load_layer_plates, loop cycle 5188, so not
    re-flagged here as missing/empty), bbox None = empty/missing.
    Returns fail_flags."""
    fails = []
    names = [rec.get("name") for rec, _px, _bb in records]
    W = (man.get("canvas") or {}).get("width")
    H = (man.get("canvas") or {}).get("height")

    def _dupes(values):
        seen, dup = set(), []
        for v in values:
            if v in seen and v not in dup:
                dup.append(v)
            seen.add(v)
        return dup

    dup_names = _dupes(names)
    if dup_names:
        fails.append(f"duplicate layer names {dup_names}: later "
                     f"layers shadow earlier ones in every "
                     f"name-keyed consumer -- structural gate")
    dup_files = _dupes([rec.get("file") for rec, _p, _b in records])
    if dup_files:
        fails.append(f"duplicate layer files {dup_files}: two "
                     f"sections claim one PNG -- structural gate")

    # unknown / combined sections (cycle 5276, see gate header):
    # one flag per distinct name, usable plates only
    seen_sections = set()
    for rec, px, _bb in records:
        name = rec.get("name")
        if px is None or px < 0 or repr(name) in seen_sections:
            continue
        seen_sections.add(repr(name))
        constituents = rec.get("combined_from")
        joined = (isinstance(constituents, list)
                  and len({repr(c) for c in constituents}) > 1) \
            or (rec.get("kind") == "combined"
                and not (isinstance(constituents, list)
                         and len(constituents) == 1))
        unknown = not isinstance(name, str) or not name.strip() \
            or _parse_lenient(name)["base"] is None
        if unknown or joined:
            why = []
            if unknown:
                why.append("unknown section (combined/lookalike "
                           "name, pixels unaccounted)")
            if joined:
                src = (f" of {constituents}"
                       if isinstance(constituents, list)
                       and constituents else "")
                why.append(f"combined layer{src} -- a joined "
                           "piece, not its own section")
            fails.append(f"{name!r}: " + "; ".join(why)
                         + " -- structural gate")

    for rec, px, _bb in records:
        name = rec.get("name")
        if px is None:
            fails.append(f"{name}: layer file {rec.get('file')!r} "
                         f"is missing -- structural gate")
        elif px >= 0 and not _is_scene_layer(name):
            if px == 0:
                fails.append(f"{name}: empty layer shipped as a "
                             f"section (0px) -- structural gate")
            elif px <= STRUCT_TINY_MAX_PIXELS:
                fails.append(f"{name}: {px}px layer shipped as a "
                             f"section, too small to animate -- "
                             f"structural gate")

    # parents: dangling / self / cycle (only when the field exists)
    parent_of = {rec.get("name"): rec.get("parent")
                 for rec, _p, _b in records if "parent" in rec}
    bad_parents = []
    resolved_parent = {}
    for name, par in parent_of.items():
        if par is None:
            continue
        target, ambiguous = _resolve_layer_reference(par, names)
        if ambiguous:
            bad_parents.append(
                f"{name} -> ambiguous {par!r} "
                f"(matches several layers)")
        elif target is None:
            bad_parents.append(f"{name} -> missing {par!r}")
        elif target == name:
            bad_parents.append(f"{name} parents itself")
        else:
            resolved_parent[name] = target
    for name, par in resolved_parent.items():
        seen, cur = {name}, par
        while cur in resolved_parent:
            if cur in seen:
                bad_parents.append(f"{name} is in a parent cycle")
                break
            seen.add(cur)
            cur = resolved_parent[cur]
    if bad_parents:
        fails.append("dangling/invalid parents: "
                     + "; ".join(bad_parents)
                     + " -- the rig silently loses these links "
                       "-- structural gate")

    # pivot sanity (only when present): on-canvas, and not far
    # outside the layer's own bbox (a root anchor may sit just
    # outside the pixels; a pivot across the canvas is a bug)
    bad_pivots = []
    for rec, _px, bb in records:
        pv = rec.get("pivot")
        if not (isinstance(pv, (list, tuple)) and len(pv) == 2
                and all(isinstance(v, (int, float))
                        and not isinstance(v, bool) for v in pv)):
            if "pivot" in rec:
                bad_pivots.append(f"{rec.get('name')} pivot {pv!r} "
                                  f"is not an [x, y] pair")
            continue
        if W and H and not (0 <= pv[0] <= W and 0 <= pv[1] <= H):
            bad_pivots.append(f"{rec.get('name')} pivot {pv} is "
                              f"outside the {W}x{H} canvas")
        elif bb and W and H:
            mx, my = 0.05 * W, 0.05 * H
            if not (bb[0] - mx <= pv[0] <= bb[2] + mx
                    and bb[1] - my <= pv[1] <= bb[3] + my):
                bad_pivots.append(
                    f"{rec.get('name')} pivot {pv} is far outside "
                    f"its bbox {list(bb)}")
    if bad_pivots:
        fails.append("invalid pivots: " + "; ".join(bad_pivots)
                     + " -- structural gate")

    # z validity (duplicate z is fine: pieces share a band)
    bad_z = [f"{rec.get('name')} z={rec.get('z')!r}"
             for rec, _p, _b in records
             if "z" in rec and not (isinstance(rec["z"], (int, float))
                                    and not isinstance(rec["z"],
                                                       bool))]
    if bad_z:
        fails.append("non-numeric z-order: " + "; ".join(bad_z)
                     + " -- structural gate")

    # manifest pixels/bbox vs the written PNG (alpha>12 line)
    disagree = []
    for rec, px, bb in records:
        if px is None or px < 0:
            continue
        name = rec.get("name")
        mp = rec.get("pixels")
        if isinstance(mp, (int, float)) \
                and abs(mp - px) > max(1, 0.005 * px):
            disagree.append(f"{name} pixels manifest {mp} vs PNG {px}")
        mb = rec.get("bbox")
        if bb and isinstance(mb, (list, tuple)) and len(mb) == 4 \
                and all(isinstance(v, (int, float)) for v in mb) \
                and any(abs(float(mb[i]) - bb[i])
                        > STRUCT_BBOX_TOLERANCE for i in range(4)):
            disagree.append(f"{name} bbox manifest {list(mb)} vs "
                            f"PNG {list(bb)}")
    if disagree:
        fails.append("manifest disagrees with written PNGs: "
                     + "; ".join(disagree) + " -- structural gate")

    # composite_order consistency (only when present)
    co = man.get("composite_order")
    if isinstance(co, list):
        problems = []
        resolved = [(c, *_resolve_layer_reference(c, names))
                    for c in co]
        unknown = [c for c, target, ambiguous in resolved
                   if target is None and not ambiguous]
        if unknown:
            problems.append(f"names no layer {unknown}")
        ambiguous = [c for c, target, amb in resolved if amb]
        if ambiguous:
            problems.append(
                f"names ambiguous layer {ambiguous} "
                f"(matches several layers)")
        # one section listed twice, under any spellings, is a
        # duplicate; an unknown entry repeated is one too
        seen_keys, dup_entries = set(), []
        for c, target, _amb in resolved:
            key = ("layer", target) if target is not None else \
                ("entry", c if isinstance(c, str) else repr(c))
            if key in seen_keys and c not in dup_entries:
                dup_entries.append(c)
            seen_keys.add(key)
        if dup_entries:
            problems.append(f"duplicates {dup_entries}")
        twins = [c for c, target, _amb in resolved
                 if isinstance(c, str)
                 and (_parse_lenient(c)["inpainted"]
                      or (target is not None
                          and _parse_lenient(target)["inpainted"]))]
        if twins:
            problems.append(f"_inpainted twins in composite {twins} "
                            f"(completion underlay must not draw "
                            f"over the part)")
        listed = {target for _c, target, _amb in resolved
                  if target is not None}
        for rec, _p, _b in records:
            if "in_composite" in rec and bool(rec["in_composite"]) \
                    != (rec.get("name") in listed):
                problems.append(
                    f"{rec.get('name')} in_composite="
                    f"{rec['in_composite']} but "
                    f"{'listed' if rec.get('name') in listed else 'not listed'}"
                    f" in composite_order")
        z_of = {rec.get("name"): rec.get("z")
                for rec, _p, _b in records}
        zs = [z_of.get(target) for _c, target, _amb in resolved]
        if all(isinstance(z, (int, float)) for z in zs) \
                and zs != sorted(zs):
            problems.append("composite_order is not z-sorted "
                            "(draw order contradicts z-order)")
        if problems:
            fails.append("composite_order mismatch: "
                         + "; ".join(problems)
                         + " -- structural gate")
    return fails


# ----------------------------------------------------------------------
# GATE 11: alpha / overlap audit (audit A8, loop cycle 5111). Before
# this gate QA read alpha as a boolean (alpha>12) and never looked
# at the channel itself: stored outputs ship 10,864 semi-transparent
# claimed pixels on the schoolgirl (21% of claimed) and 36,283 on
# the full-body (14%; its front hair is a 68%-semi feather ghost),
# plus transparent pixels carrying full-canvas source RGB
# (schoolgirl 1.7M, full-body 6.7M, sheet 12k) -- invisible in a
# composite, but a fringe/bloat hazard the moment AE boosts alpha,
# premultiplies, or the layer is scaled. Double coverage was only
# ever reported pairwise (gate 5), so intended overlap (features
# over the face plate, pieces inside their base) and structural
# overlap were indistinguishable in the score. This gate FAILs the
# egregious alpha defects (transparent RGB, ghost layers, a
# systematically feathered output) and records an `alpha_audit`
# summary in qa.json separating total multi-claim from structural
# multi-claim (>=2 gate-5-scope claimants; gate 5 still owns the
# pairwise FAIL). Background/prop and *_inpainted twins are not
# judged (completion underlay alpha is its own contract).
# ----------------------------------------------------------------------
def _alpha_gates(stats, cover=None, structural_cover=None):
    """Gate 11. stats: [{name, claim, semi, faint, trans_rgb}].
    cover / structural_cover: int arrays of per-pixel claimant
    counts over composite layers (all / gate-5-scope), or None.
    Returns (fail_flags, audit_dict)."""
    fails = []
    judged = [s for s in stats
              if not _is_scene_layer(s["name"])
              and not _parse_lenient(s["name"])["inpainted"]]
    claim = sum(s["claim"] for s in judged)
    semi = sum(s["semi"] for s in judged)
    faint = sum(s["faint"] for s in judged)
    trans_rgb = sum(s["trans_rgb"] for s in judged)
    trans_layers = [s["name"] for s in judged if s["trans_rgb"] > 0]
    if trans_rgb > ALPHA_TRANS_RGB_MAX:
        fails.append(
            f"{trans_rgb:,} transparent pixels carry RGB across "
            f"{len(trans_layers)} layer(s) ({', '.join(trans_layers[:6])}"
            f"{', ...' if len(trans_layers) > 6 else ''}) -- "
            f"invisible source colour under the cutouts, a fringe "
            f"hazard in AE -- alpha gate")
    for s in judged:
        if _is_stroke_layer(s["name"]):
            continue
        if s["claim"] >= ALPHA_GHOST_MIN_PIXELS and \
                s["semi"] > ALPHA_GHOST_MAX_SEMI_SHARE * s["claim"]:
            fails.append(
                f"{s['name']}: {s['semi'] / s['claim']:.0%} of its "
                f"{s['claim']:,} claimed pixels are semi-transparent "
                f"fringe -- a feather ghost, not a solid piece "
                f"-- alpha gate")
    if claim and semi > ALPHA_OVERALL_MAX_SEMI_SHARE * claim:
        fails.append(
            f"output is {semi / claim:.0%} semi-transparent "
            f"({semi:,}/{claim:,} claimed pixels) -- systematically "
            f"feathered, not clean cel pieces -- alpha gate")
    audit = {
        "claimed_px": claim,
        "semi_transparent_px": semi,
        "semi_transparent_share": round(semi / claim, 4) if claim else 0,
        "faint_px_alpha_1_12": faint,
        "transparent_rgb_px": trans_rgb,
        "transparent_rgb_layers": trans_layers,
    }
    if cover is not None:
        union = int((cover > 0).sum())
        multi = int((cover >= 2).sum())
        audit["composite_union_px"] = union
        audit["multi_claim_px"] = multi
        audit["multi_claim_share_of_union"] = \
            round(multi / union, 4) if union else 0
        audit["max_claimants"] = int(cover.max()) if cover.size else 0
    if structural_cover is not None:
        audit["structural_multi_claim_px"] = \
            int((structural_cover >= 2).sum())
    return fails, audit


def _alpha_stats_and_cover(man, loaded, W, H):
    """loaded: [(name, rgba_array)]. Builds gate-11 stats plus
    composite / structural claimant-count maps. Composite scope is
    composite_order when present, else every non-twin layer."""
    comp = man.get("composite_order")
    if isinstance(comp, list) and comp:
        # entries resolve through the taxonomy like every
        # other consumer (cycle 5257): a variant-spelled entry
        # ("Face" for face) still scopes that layer into the
        # composite cover instead of auditing it as empty
        shipped = [rec.get("name")
                   for rec in man.get("layers") or []
                   if isinstance(rec, dict)]
        if not shipped:
            shipped = [name for name, _arr in loaded]
        comp_set = {target for entry in comp
                    for target, _amb in
                    [_resolve_layer_reference(entry, shipped)]
                    if target is not None}
    else:
        comp_set = None
    stats = []
    cover = np.zeros((H, W), dtype=np.int16)
    structural_cover = np.zeros((H, W), dtype=np.int16)
    for name, arr in loaded:
        alpha = arr[:, :, 3]
        stats.append({
            "name": name,
            "claim": int((alpha > 12).sum()),
            "semi": int(((alpha > 12)
                         & (alpha <= ALPHA_SEMI_MAX)).sum()),
            "faint": int(((alpha >= 1) & (alpha <= 12)).sum()),
            "trans_rgb": int(((alpha == 0)
                              & arr[:, :, :3].any(axis=2)).sum()),
        })
        if arr.shape[:2] != (H, W):
            continue
        in_comp = (name in comp_set) if comp_set is not None \
            else not _parse_lenient(name)["inpainted"]
        if not in_comp or _is_scene_layer(name):
            continue
        claim_mask = alpha > 12
        cover += claim_mask
        # structural scope by canonical base on the FULL name:
        # the old hand view-strip read "back hair" as "hair"
        # (unknown) and never counted it (loop cycle 5237)
        probe = _lenient_name(name)
        if _is_structural(probe) and not _gate5_excluded(probe):
            structural_cover += claim_mask
    return stats, cover, structural_cover


# ----------------------------------------------------------------------
# GATE 12: scene contract (audit C6, loop cycle 5142). Every other
# gate excludes background/prop, so scene decomposition shipped
# unjudged: stored out_probe's prop contains 4,652px of the face
# (the whole face plate), and out_scene_nm ran with --scene, separated
# no prop, and recorded nothing -- a silent absence. The contract
# split.py actually implements: background is a FULL-CANVAS plate
# (completed["background"] mask is ones), prop is only emitted at
# >=400px, completed where the character occluded it (so prop/char
# overlap is expected and only recorded, never gated), prop pixels
# are taken back from every part (so prop must not contain the face,
# the character core), and both sit behind the character, unparented.
# A scene with genuinely no furniture is legitimate only when the
# absence is recorded (gate 8's rule), which split.py now writes.
# ----------------------------------------------------------------------
SCENE_BG_MIN_COVERAGE = 0.99
SCENE_PROP_MIN_PIXELS = 400
SCENE_PROP_FACE_MAX_PX = 100
SCENE_PROP_FACE_MAX_SHARE = 0.02


def _scene_gates(man, layer_rgb, W, H):
    """Gate 12. layer_rgb: {name: (alpha, rgb)}. Returns
    (fails, warns, stats); stats is None for a non-scene result.

    Names resolve by canonical taxonomy base (loop cycle 5238,
    the gate-12 remainder of 5237): the literal "background"/
    "prop"/"face" lookups read a capitalised healthy scene as
    missing both plates, let a view-prefixed scene ship wholly
    unjudged when settings.scene was false (every other gate
    already excludes those layers as scene), and never saw a
    prop swallowing a "front face" (37 stored view-prefixed
    faces). Pieces of a plate/prop/face union into that part;
    an _inpainted twin alone is not the shipped plate, and
    lookalikes ("backgroundXYZ") are unknown names, not scene.
    """
    settings = man.get("settings") or {}
    scene_requested = bool(settings.get("scene"))
    records = [rec for rec in man.get("layers") or []
               if isinstance(rec, dict)]
    names = [rec.get("name") for rec in records]

    def _canonical(name):
        if not isinstance(name, str):
            return None
        parsed = _parse_lenient(name)
        return None if parsed["inpainted"] else parsed["base"]

    def _union(base):
        masks = [alpha for nm, (alpha, _rgb) in layer_rgb.items()
                 if _canonical(nm) == base]
        if not masks:
            return None
        out = np.zeros(masks[0].shape, bool)
        for mask in masks:
            out |= mask
        return out

    has_bg = any(_canonical(n) == "background" for n in names)
    has_prop = any(_canonical(n) == "prop" for n in names)
    if not scene_requested and not has_bg and not has_prop:
        return [], [], None
    fails, warns = [], []
    stats = {"scene_requested": scene_requested}
    if (has_bg or has_prop) and not scene_requested:
        warns.append("scene layers present but settings.scene is "
                     "false -- stale taxonomy or a hand-edited "
                     "manifest -- scene gate")
    order = man.get("composite_order") or names
    order_bases = [_canonical(n) for n in order]
    for rec in records:
        if _canonical(rec.get("name")) in _SCENE_BASES \
                and rec.get("parent") is not None:
            fails.append(f"{rec.get('name')}: parented to "
                         f"{rec.get('parent')!r}; scene layers sit "
                         f"behind the character, never rigged to "
                         f"it -- scene gate")
    if has_bg and order and order_bases[0] != "background":
        fails.append(f"background is not first in composite_order "
                     f"({order[0]!r} draws under the plate) "
                     f"-- scene gate")
    if has_prop and "face" in order_bases and any(
            base == "prop" and idx > order_bases.index("face")
            for idx, base in enumerate(order_bases)):
        fails.append("prop draws in front of the face in "
                     "composite_order -- scene gate")
    if scene_requested and not has_bg:
        fails.append("scene requested but no background plate "
                     "shipped -- scene gate")
    background = _union("background") if has_bg else None
    if background is not None:
        cov = int(background.sum()) / max(1, W * H)
        stats["background_coverage"] = round(cov, 4)
        if cov < SCENE_BG_MIN_COVERAGE:
            fails.append(f"background plate covers {cov:.1%} of the "
                         f"canvas; the plate contract is full-canvas "
                         f"-- scene gate")
    notes = ""
    if isinstance(man.get("provenance"), dict):
        notes += " ".join(f"{k}: {v}"
                           for k, v in man["provenance"].items())
    if isinstance(man.get("warnings"), list):
        notes += " " + " ".join(str(w) for w in man["warnings"])
    if scene_requested and not has_prop:
        # word-boundary: a provenance mention of "property" is
        # not a recorded prop absence
        if re.search(r"\bprop\b", notes.lower()):
            stats["prop"] = "absent (recorded)"
        else:
            fails.append("scene requested but no prop layer and no "
                         "recorded absence -- silent scene failure "
                         "-- scene gate")
    prop = _union("prop") if has_prop else None
    if prop is not None:
        px = int(prop.sum())
        comps = _components(prop)
        areas = sorted((c["area"] for c in comps), reverse=True)
        char = np.zeros(prop.shape, bool)
        for nm, (alpha, _rgb) in layer_rgb.items():
            # scene spellings/pieces are not character pixels,
            # and neither are _inpainted twins of any part
            if _canonical(nm) not in _SCENE_BASES \
                    and not (isinstance(nm, str)
                             and _parse_lenient(nm)["inpainted"]):
                char |= alpha
        face = _union("face")
        stats["prop"] = {
            "pixels": px,
            "components": len(comps),
            "largest_share": round(areas[0] / px, 4) if px else 0.0,
            "overlap_character_px": int((prop & char).sum()),
            "overlap_face_px": int((prop & face).sum())
            if face is not None else None,
        }
        if px < SCENE_PROP_MIN_PIXELS:
            fails.append(f"prop: {px}px shipped; split only emits a "
                         f"prop at >={SCENE_PROP_MIN_PIXELS}px, so "
                         f"this is stale or hand-edited -- scene gate")
        if face is not None:
            face_px = int(face.sum())
            overlap = stats["prop"]["overlap_face_px"]
            if overlap > SCENE_PROP_FACE_MAX_PX and \
                    overlap > SCENE_PROP_FACE_MAX_SHARE * face_px:
                fails.append(
                    f"prop contains {overlap}px of the face "
                    f"({overlap / max(1, face_px):.0%} of the face "
                    f"plate); character core in the furniture layer "
                    f"-- scene gate")
        specks = sum(a for a in areas[1:] if a < 100)
        if specks > 0.02 * px and specks > 100:
            warns.append(f"prop: {specks}px in sub-100px detached "
                         f"components -- debris in the furniture "
                         f"layer -- scene gate")
    return fails, warns, stats


def _load_layer_plates(result_dir, man, W, H):
    """Load every manifest layer plate for the QA gates.

    Loop cycle 5188: analyse()/analyse_sheet() loaded plates with
    a bare Image.open(...).convert("RGBA"), so the strict-QA
    verdict itself crashed on exactly the folders ae-check
    (cycle 5184) learned to name -- a corrupt plate threw a raw
    PIL UnidentifiedImageError, a wrong-size plate (a thumbnail
    where the full-canvas plate belongs) crashed the gates with
    a numpy broadcast error mixing thumbnail and canvas
    coordinates, an alpha-less RGB plate was silently converted
    to a full-canvas opaque slab and judged as a giant layer
    (misleading flag, root cause unnamed), and a directory
    sitting where the PNG should be read as merely "missing".
    In the combine/restore refresh that crash became verdict
    "unknown" with no layer named.  Now an unusable plate is a
    named fail flag and is excluded from every pixel gate (it
    cannot be judged in canvas coordinates); the remaining
    layers are still judged, so one bad file neither crashes QA
    nor hides the rest of the verdict.  A genuinely missing
    file keeps its gate-10 structural flag (pixels None);
    unusable-but-present records pixels -1 (see
    _structural_gates).  Returns (layers, layer_rgb, layer_bbox,
    loaded_rgba, struct_records, debris_flags, file_fails)."""
    from PIL import Image
    layers = {}
    layer_rgb = {}   # name -> (alpha, rgb) for the v0.7 gates
    layer_bbox = {}
    loaded_rgba = []   # gate 11: (name, rgba) as written
    struct_records = []   # gate 10: (rec, pixels|None|-1, bbox|None)
    debris_flags = []
    file_fails = []
    for rec in man["layers"]:
        path = os.path.join(result_dir, rec["file"])
        if not os.path.exists(path):
            struct_records.append((rec, None, None))
            continue
        problem = None
        arr = None
        if not os.path.isfile(path):
            problem = (f"{rec['name']}: layer file "
                       f"{rec['file']!r} is not a regular file "
                       f"(a folder sits where its PNG should "
                       f"be) -- layer-file gate")
        else:
            try:
                with Image.open(path) as im:
                    size, mode = im.size, im.mode
                    has_alpha = mode in ("RGBA", "LA", "PA") or \
                        "transparency" in im.info
                    im.load()   # header alone passes a truncated PNG
                    if size != (W, H):
                        problem = (
                            f"{rec['name']}: layer file "
                            f"{rec['file']!r} is {size[0]}x"
                            f"{size[1]}, not the {W}x{H} canvas; "
                            f"layers are full-canvas plates, so "
                            f"it cannot be judged (or imported) "
                            f"in canvas coordinates -- "
                            f"layer-file gate")
                    elif not has_alpha:
                        problem = (
                            f"{rec['name']}: layer file "
                            f"{rec['file']!r} has no alpha "
                            f"channel (mode {mode}); it is an "
                            f"opaque slab, not a cut-out section "
                            f"-- layer-file gate")
                    else:
                        arr = np.asarray(im.convert("RGBA"))
            except Exception as e:
                problem = (f"{rec['name']}: layer file "
                           f"{rec['file']!r} is unreadable as an "
                           f"image ({e}); a corrupt or truncated "
                           f"copy -- layer-file gate")
        if problem is not None:
            file_fails.append(problem)
            struct_records.append((rec, -1, None))
            continue
        loaded_rgba.append((rec["name"], arr))
        alpha = arr[:, :, 3] > 12
        layer_rgb[rec["name"]] = (alpha, arr[:, :, :3])
        if alpha.any():
            _ys, _xs = np.nonzero(alpha)
            layer_bbox[rec["name"]] = (
                int(_xs.min()), int(_ys.min()),
                int(_xs.max()) + 1, int(_ys.max()) + 1)
        frac, n_det = _detached_fraction(alpha, W, H)
        layers[rec["name"]] = {
            "pixels": int(alpha.sum()),
            "components": len(_components(alpha)),
            "detached_fraction": round(float(frac), 4),
            "detached_components": n_det,
        }
        struct_records.append(
            (rec, int(alpha.sum()), layer_bbox.get(rec["name"])))
        if frac > 0.04 and not _is_scene_layer(rec["name"]):
            debris_flags.append(
                f"{rec['name']}: {frac:.0%} of its pixels are "
                f"detached debris ({n_det} stray components)")
    return (layers, layer_rgb, layer_bbox, loaded_rgba,
            struct_records, debris_flags, file_fails)


def analyse(result_dir):
    from PIL import Image
    with open(os.path.join(result_dir, "manifest.json")) as f:
        man = json.load(f)
    W = man["canvas"]["width"]
    H = man["canvas"]["height"]
    (layers, _layer_rgb, _layer_bbox, _loaded_rgba,
     _struct_records, flags, _file_fails) = \
        _load_layer_plates(result_dir, man, W, H)
    flags.extend(_pair_flags(
        {n: info["pixels"] for n, info in layers.items()}))
    # --- gate 8: omission (audit A5) -----------------------------------
    # Replaces the v0.7 warning-only iris/brow completeness flags:
    # missing contract parts FAIL unless the split recorded the
    # honest absence ("covered by bangs, not separable") in its
    # provenance/warnings.
    _notes = _absence_notes(man)
    _omit_fails, _omit_warns = _omission_gates(
        {n: info["pixels"] for n, info in layers.items()},
        facing="front", notes=_notes)
    # --- v0.7 QA gates -------------------------------------------------
    # (c) face iris check (fix 2): blue iris pixels left in the
    # saved face layer mean the face was not cleaned under the
    # final eyes.
    _face = _face_entry(_layer_rgb)
    if _face is not None:
        _fa, _frgb = _face[1], _face[2]
        if _fa.any():
            _blue = _is_blue_iris_rgb(_frgb) & _fa
            _n_blue = int(_blue.sum())
            if _n_blue > 20 and _n_blue > 0.002 * int(_fa.sum()):
                flags.append(
                    f"face: iris pixels remain in face layer "
                    f"({_n_blue} blue iris-coloured px, "
                    f"{_n_blue / max(1, int(_fa.sum())):.1%} of the face)")
    # (a) tall hair gate (fix 6a): a hair layer spanning >85% of
    # the canvas height whose pixels (in the ORIGINAL image) are
    # >10% non-hair-coloured has almost certainly swallowed a body
    # part (v6l: a leg + boot redrawn inside back hair). Hair colour
    # prototype = median Lab of the layer's crown (top quarter of
    # its bbox in the original), where hair is certain.
    _src_path = man.get("source")
    _src_rgb = None
    _src_lab = None
    if _src_path and os.path.isfile(_src_path):
        try:
            from PIL import Image as _Im
            _src_rgb = np.asarray(_Im.open(_src_path).convert("RGB"))
            if _src_rgb.shape[:2] != (H, W):
                _src_rgb = None
        except Exception:
            _src_rgb = None
    if _src_rgb is not None:
        # _src_lab is computed here for the tall-hair gate AND passed
        # to the strict gates (gate-2 ground-shadow exemption); it
        # stays None when there is no source or the conversion fails,
        # and the exemption then fails closed.
        _src_lab = None
        try:
            import cv2 as _cv2
            _src_lab = _cv2.cvtColor(
                _src_rgb, _cv2.COLOR_RGB2Lab).astype(np.float32)
            for _nm, (_a, _rgb) in _layer_rgb.items():
                if _parse_lenient(_nm)["base"] not in _HAIR_BASES:
                    continue
                _bb = _layer_bbox.get(_nm)
                if _bb is None:
                    continue
                _bh = _bb[3] - _bb[1]
                if _bh <= 0.85 * H or int(_a.sum()) < 200:
                    continue
                _crown = _a.copy()
                _crown[int(_bb[1] + 0.25 * _bh):, :] = False
                if int(_crown.sum()) < 50:
                    _crown = _a
                _proto = np.median(_src_lab[_crown], axis=0)
                _dist = np.sqrt(
                    ((_src_lab - _proto) ** 2).sum(axis=2))
                _nonhair = float(((_dist > 42) & _a).sum()) \
                    / max(1, int(_a.sum()))
                if _nonhair > 0.10:
                    flags.append(
                        f"{_nm}: tall hair layer (bbox height "
                        f"{_bh}/{H}) is {_nonhair:.0%} non-hair-coloured "
                        f"in the original image -- likely contains a "
                        f"redrawn/stolen body part")
        except Exception:
            pass
    # --- strict gates (v0.8): hard pass/fail --------------------------
    _fails, _warns = _strict_gates(
        dict(_layer_rgb), facing="front",
        recorded_anchors=_recorded_hair_anchors(man),
        recorded_skin_proto=_recorded_skin_proto(man),
        recorded_hair_group_proto=_recorded_hair_group_proto(man),
        recorded_reclaim_bands=_recorded_reclaim_bands(man),
        src_lab=_src_lab)
    # gate 10: structural integrity of the manifest itself (A7)
    # gate 11: alpha / overlap audit (A8)
    _alpha_fails, _alpha_audit = _alpha_gates(
        *_alpha_stats_and_cover(man, _loaded_rgba, W, H))
    _scene_fails, _scene_warns, _scene_stats = _scene_gates(
        man, _layer_rgb, W, H)
    _fails = _file_fails + _omit_fails \
        + _structural_gates(man, _struct_records) \
        + _alpha_fails + _scene_fails + _fails
    _warns = _omit_warns + _scene_warns + _warns
    flags.extend(_fails)
    qa = {"layers": layers, "flags": flags, "fail_flags": _fails,
          "warnings": _warns, "alpha_audit": _alpha_audit,
          "scene": _scene_stats,
          "verdict": "fail" if _fails else "pass"}
    with open(os.path.join(result_dir, "qa.json"), "w") as f:
        json.dump(qa, f, indent=2)
    return qa


def missing_leg_layers(label, base_names, fig_h, tallest_h, canvas_h):
    """Sheet-mode check (v0.8): should this view have leg layers?

    A view is expected to have legs when its figure is a full/half
    body -- judged from the figure's own bbox height against the
    sheet's tallest figure (same character, same scale) and the
    canvas -- or when it has footwear with nothing above it. Returns
    a warning string, or None. This only ever WARNS: a view whose
    legs were segmented into the garment is a segmentation gap (the
    fix belongs to the cascade work in PLAN_v08 step 3), never
    something to paper over.
    """
    # Presence by canonical base (loop cycle 5237): the literal
    # prefixes read an unsided "leg", a "leg piece 01" or a
    # capitalised "Leg-l" as no legs, an unsided/piece footwear
    # as no footwear, and a lookalike "leg-xyz" as legs. An
    # _inpainted twin alone is not a leg layer (gate 8's rule,
    # cycle 5232).
    bases = {_parse_lenient(n)["base"] for n in base_names
             if isinstance(n, str)
             and not _parse_lenient(n)["inpainted"]}
    if "leg" in bases:
        return None
    has_footwear = "footwear" in bases
    tall = (tallest_h > 0 and fig_h >= 0.6 * tallest_h
            and fig_h >= 0.5 * canvas_h)
    if not (has_footwear or tall):
        return None
    why = []
    if has_footwear:
        why.append("footwear layers exist but no legs connect them")
    if tall:
        why.append(f"figure is {fig_h}px tall on a {canvas_h}px canvas "
                   f"(tallest view {tallest_h}px) -- a full/half body")
    return (f"{label}: NO leg layers although the figure should have "
            f"them ({'; '.join(why)}) -- segmentation gap, see "
            f"PLAN_v08 step 3")


def _sheet_view_groups(man, names):
    """Group a sheet manifest's layer names by view.

    Returns an ordered list of (label, {base_name: full_name});
    label is None for a single anonymous group (also the fallback
    for plain single-character manifests, so callers can treat both
    shapes the same). Authoritative order comes from the manifest's
    "views" field when present; otherwise view prefixes are inferred
    ("view N" labels, else first tokens) and accepted only when at
    least two labels cover >=90% of the layers -- a single split's
    "back hair ..." must never be misread as a "back" view.
    """
    import re as _re
    labels = []
    if isinstance(man.get("views"), list):
        labels = [v["label"] for v in man["views"]
                  if isinstance(v, dict) and v.get("label")]
    if labels:
        groups = []
        covered = set()
        for lab in labels:
            g = {}
            for nm in names:
                if nm.startswith(lab + " "):
                    g[nm[len(lab) + 1:]] = nm
                    covered.add(nm)
            if g:
                groups.append((lab, g))
        rest = [nm for nm in names if nm not in covered]
        if rest:
            groups.append((None, {nm: nm for nm in rest}))
        return groups
    cand = {}
    for nm in names:
        m = _re.match(r"^(view \d+)\s+(.+)$", nm)
        if m:
            cand.setdefault(m.group(1), {})[m.group(2)] = nm
        elif " " in nm:
            tok, rest = nm.split(" ", 1)
            cand.setdefault(tok, {})[rest] = nm
    cand = {k: v for k, v in cand.items() if len(v) >= 3}
    if len(cand) >= 2:
        covered = sum(len(v) for v in cand.values())
        if covered >= 0.9 * max(1, len(names)):
            order = []
            for nm in names:
                for k, v in cand.items():
                    if nm in v.values() and k not in order:
                        order.append(k)
            return [(k, cand[k]) for k in order]
    return [(None, {nm: nm for nm in names})]


def analyse_sheet(result_dir):
    """QA for a multi-view sheet result (split_sheet output).

    Per-layer stats are computed over the combined manifest exactly
    as in analyse(); the pair / completeness / face checks then run
    PER VIEW on the view's base names, so a back view (which rightly
    has no face) is not flagged for missing eyes, while a front or
    side view with a face but no legs or no irises is. Writes the
    combined qa.json at the sheet root.
    """
    from PIL import Image
    with open(os.path.join(result_dir, "manifest.json")) as f:
        man = json.load(f)
    W = man["canvas"]["width"]
    H = man["canvas"]["height"]
    fail_flags = []
    warnings = []
    (layers, _layer_rgb, _layer_bbox, _loaded_rgba,
     _struct_records, flags, _file_fails) = \
        _load_layer_plates(result_dir, man, W, H)
    for _f in _file_fails:
        flags.append(_f)
        fail_flags.append(_f)
    # gate 10: structural integrity of the whole sheet manifest (A7)
    for _f in _structural_gates(man, _struct_records):
        flags.append(_f)
        fail_flags.append(_f)
    # gate 11: alpha / overlap audit over the whole sheet (A8)
    _alpha_fails, _alpha_audit = _alpha_gates(
        *_alpha_stats_and_cover(man, _loaded_rgba, W, H))
    for _f in _alpha_fails:
        flags.append(_f)
        fail_flags.append(_f)
    groups = _sheet_view_groups(man, list(layers))
    # Loop cycle 5170: a view the manifest declares but which has
    # no layers -- its per-view split failed, or finalisation
    # dropped every layer -- was silently dropped from the groups
    # above, so a sheet missing an entire figure could PASS strict
    # QA on the remaining views (proven on a clean-front fixture
    # with a declared, layerless back view: verdict pass, no
    # flags).  A declared view with no layers is an incomplete
    # sheet, never a pass.
    _grouped = {lab for lab, _g in groups}
    for _v in man.get("views") or []:
        _lab = _v.get("label") if isinstance(_v, dict) else None
        if _lab and _lab not in _grouped:
            _grouped.add(_lab)
            _msg = (f"{_lab}: view declared in manifest but has no "
                    "layers -- its split failed or every layer was "
                    "dropped; the sheet is incomplete")
            flags.append(_msg)
            fail_flags.append(_msg)
    # figure height per view = union of its layers' bboxes (source px)
    fig_h = {}
    for label, g in groups:
        ys = [_layer_bbox[f][1] for f in g.values() if f in _layer_bbox]
        ye = [_layer_bbox[f][3] for f in g.values() if f in _layer_bbox]
        fig_h[label] = (max(ye) - min(ys)) if ys else 0
    tallest = max(fig_h.values(), default=0)
    view_layers = {}
    for label, g in groups:
        base_names = set(g)
        view_layers[label if label else "sheet"] = sorted(base_names)
        pfx = f"{label}: " if label else ""
        flags.extend(_pair_flags(
            {n: layers[full]["pixels"] for n, full in g.items()},
            prefix=pfx))
        # gate 8: omission per view (audit A5) -- facing decides
        # what is required (back: no face features; side: one iris);
        # the view's own warnings carry its recorded absences
        _lab_l = (label or "").lower()
        if "side" in _lab_l:
            _facing = "side"
        elif "back" in _lab_l:
            _facing = "back"
        else:
            _facing = "front"
        # Loop cycle 5161: the per-view manifest (loaded here once,
        # reused for anchors below) carries the face-cascade
        # recorded absences; the sheet root's provenance does not,
        # so reading root warnings only flagged measured
        # determinations as silent drops.
        _vman = None
        if label:
            try:
                with open(os.path.join(result_dir, "views", label,
                                       "manifest.json")) as _mf:
                    _vman = json.load(_mf)
            except Exception:
                _vman = None
        _notes = ""
        if isinstance(man.get("warnings"), list):
            _notes = "; ".join(
                str(w) for w in man["warnings"]
                if label is None or str(w).startswith(f"{label}:"))
        if _vman is not None:
            _notes += "; " + _absence_notes(_vman)
        _omit_fails, _omit_warns = _omission_gates(
            {base: layers[full]["pixels"]
             for base, full in g.items() if full in layers},
            facing=_facing, notes=_notes)
        for _f in _omit_fails:
            flags.append(f"{pfx}{_f}")
            fail_flags.append(f"{pfx}{_f}")
        for _w in _omit_warns:
            warnings.append(f"{pfx}{_w}")
        # face-iris gate per view (iris colour left in the face plate)
        _face = _face_entry({base: _layer_rgb[full]
                             for base, full in g.items()
                             if full in _layer_rgb})
        if _face is not None:
            _fa, _frgb = _face[1], _face[2]
            if _fa.any():
                _blue = _is_blue_iris_rgb(_frgb) & _fa
                _n_blue = int(_blue.sum())
                if _n_blue > 20 and _n_blue > 0.002 * int(_fa.sum()):
                    flags.append(
                        f"{pfx}face: iris pixels remain in face layer "
                        f"({_n_blue} blue iris-coloured px, "
                        f"{_n_blue / max(1, int(_fa.sum())):.1%} of "
                        f"the face)")
        # missing-leg check (PLAN_v08 step 3 owns the real fix)
        _msg = missing_leg_layers(label if label else "sheet",
                                  base_names, fig_h[label], tallest, H)
        if _msg and not any("leg" in _f for _f in _omit_fails):
            # gate 8 already FAILs footwear-without-legs; this
            # warning remains for the tall-figure-no-legs case
            flags.append(_msg)
        # strict gates (v0.8) per view, on base names; the view's
        # label decides facing (front = hard arm rules, side/back =
        # warn-only), and any view failing fails the whole sheet.
        # The view's own recorded hair anchors and skin proto come
        # from its per-view manifest under views/<label>/ (written
        # by that view's split_image call); a missing or unreadable
        # manifest falls back to the current derivation.
        _view = {base: _layer_rgb[full] for base, full in g.items()
                 if full in _layer_rgb}
        _anchors = None
        _skin_proto = None
        _hair_group_proto = None
        _reclaim_bands = None
        if _vman is not None:
            try:
                _anchors = _recorded_hair_anchors(_vman)
                _skin_proto = _recorded_skin_proto(_vman)
                _hair_group_proto = _recorded_hair_group_proto(_vman)
                _reclaim_bands = _recorded_reclaim_bands(_vman)
            except Exception:
                _anchors = None
                _skin_proto = None
                _hair_group_proto = None
                _reclaim_bands = None
        _vf, _vw = _strict_gates(_view, facing=_facing,
                                 recorded_anchors=_anchors,
                                 recorded_skin_proto=_skin_proto,
                                 recorded_hair_group_proto=_hair_group_proto,
                                 recorded_reclaim_bands=_reclaim_bands)
        for _f in _vf:
            flags.append(f"{pfx}{_f}")
            fail_flags.append(f"{pfx}{_f}")
        for _w in _vw:
            warnings.append(f"{pfx}{_w}")
    # tall-hair gate over the combined canvas (same rule as analyse)
    _src_path = man.get("source")
    _src_rgb = None
    if _src_path and os.path.isfile(_src_path):
        try:
            _src_rgb = np.asarray(Image.open(_src_path).convert("RGB"))
            if _src_rgb.shape[:2] != (H, W):
                _src_rgb = None
        except Exception:
            _src_rgb = None
    if _src_rgb is not None:
        try:
            import cv2 as _cv2
            _src_lab = _cv2.cvtColor(
                _src_rgb, _cv2.COLOR_RGB2Lab).astype(np.float32)
            for _nm, (_a, _rgb) in _layer_rgb.items():
                if _parse_lenient(_nm)["base"] not in _HAIR_BASES:
                    continue
                _bb = _layer_bbox.get(_nm)
                if _bb is None:
                    continue
                _bh = _bb[3] - _bb[1]
                if _bh <= 0.85 * H or int(_a.sum()) < 200:
                    continue
                _crown = _a.copy()
                _crown[int(_bb[1] + 0.25 * _bh):, :] = False
                if int(_crown.sum()) < 50:
                    _crown = _a
                _proto = np.median(_src_lab[_crown], axis=0)
                _dist = np.sqrt(((_src_lab - _proto) ** 2).sum(axis=2))
                _nonhair = float(((_dist > 42) & _a).sum()) \
                    / max(1, int(_a.sum()))
                if _nonhair > 0.10:
                    flags.append(
                        f"{_nm}: tall hair layer (bbox height "
                        f"{_bh}/{H}) is {_nonhair:.0%} non-hair-coloured "
                        f"in the original image -- likely contains a "
                        f"redrawn/stolen body part")
        except Exception:
            pass
    qa = {"layers": layers, "flags": flags, "fail_flags": fail_flags,
          "warnings": warnings, "alpha_audit": _alpha_audit,
          "verdict": "fail" if fail_flags else "pass",
          "views": view_layers}
    with open(os.path.join(result_dir, "qa.json"), "w") as f:
        json.dump(qa, f, indent=2)
    return qa


if __name__ == "__main__":
    import sys
    qa = analyse(sys.argv[1])
    for name, info in qa["layers"].items():
        print(f"{name:22s} {info['pixels']:8d}px  comps={info['components']:3d}"
              f"  detached={info['detached_fraction']:.1%}")
    print(f"\nVERDICT: {qa['verdict']}")
    print("\nFLAGS:")
    for fl in qa["flags"]:
        print(" -", fl)
    if not qa["flags"]:
        print(" (none)")
