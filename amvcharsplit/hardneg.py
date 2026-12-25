"""Hard-negative mining from stored QA (audit C3).

The stored corpus repeats the same confusions hundreds of times
(hair-coloured clusters inside footwear/topwear/arms/legs, body
clusters inside back hair, dress panels judged as leg, boots as
leg, glasses as eyewhite, hands inside neck).  Those repeats are
the training signal -- but only if they are labelled honestly:
the corpus is mostly near-duplicate reruns of a few sources, and
a flawed layer repeated 400 times is not ground truth.

``mine_hard_negatives(root)`` scans every ``qa.json`` under a
root, parses each fail flag into a category + confusion pair
(host layer family vs foreign colour family), and deduplicates
across outputs: one candidate per (category, host, foreign),
carrying occurrence count, the DISTINCT outputs and DISTINCT
sources it was seen on (so reruns cannot inflate it), the
strongest measured example, and the crop target (layer file +
bbox from the sibling manifest) a human must inspect.

Every candidate ships ``status="unverified-candidate"`` and
``ground_truth=False``.  ``promote`` is the only way to flip
that, and it refuses without a named verifier, a crop reference
and a confirmed verdict -- and never for unclassified flags,
whose meaning nobody has established yet.
"""
import ast
import json
import os
import re

from .taxonomy import family_for, parse_layer_name

# Named confusions from the audit, as (host family, foreign
# family) -> label.  Anything else keeps its generic pair label;
# the pair itself is the label that matters for training.
NAMED_CONFUSIONS = {
    ("footwear", "hair"): "hair-in-footwear",
    ("topwear", "hair"): "hair-in-topwear",
    ("arm", "hair"): "hair-in-arm",
    ("leg", "hair"): "hair-in-leg",
    ("hair", "skin"): "body-in-back-hair",
    ("back hair", "skin"): "body-in-back-hair",
    ("hair base", "skin"): "body-in-back-hair",
    ("bottomwear", "leg"): "dress-panel-as-leg",
    ("leg", "footwear"): "boot-as-leg",
    ("footwear", "leg"): "leg-as-boot",
    ("eyewhite", "glasses"): "glasses-as-eyewhite",
    ("neck", "hair"): "hair/hands-in-neck",
    ("neck", "footwear"): "hair/hands-in-neck",
}

_FOREIGN = re.compile(
    r"^(?P<host>.+?) contains (?P<foreign>[\w/]+)-coloured cluster "
    r"\((?P<px>[\d,]+)px, (?P<pct>[\d.]+)% of the layer\)")
_DOMINANT = re.compile(
    r"^(?P<host>.+?): dominant colour is (?P<foreign>[\w/]+)-coloured, "
    r"not (?P<expected>[\w/]+)")
_FRAGMENT = re.compile(
    r"^(?P<host>.+?): (?P<n>\d+) separate components "
    r"\(largest (?P<pct>[\d.]+)%\)")
_DEBRIS = re.compile(
    r"^(?P<host>.+?): (?P<pct>[\d.]+)% of its pixels are detached debris")
# Gate 8's wording is "missing or empty" (qa.require) and two
# hosts name a pair ("leg-l/leg-r"); the old pattern knew only
# bare "missing", so every omission-gate flag -- 205 of the
# stored fail flags -- mined as unclassified and could never
# be promoted (loop cycle 5240).
_MISSING = re.compile(
    r"^(?P<host>[\w /-]+?) missing(?: or empty)?(?::| --|$)")
_ONE_SIDED = re.compile(r"^one-sided pair: (?P<host>[\w -]+?) exists")
_PURITY = re.compile(
    r"^(?P<host>.+?): (?P<pct>[\d.]+)% non-hair pixels.*"
    r"(?:fails hair purity|mostly body, not hair)")
# Gate 7 names the layer as emitted, so the host can be
# view-prefixed ("front eyewhite-l"), capitalised, piece-
# numbered or an _inpainted twin; the literal eyewhite-[lr]
# pattern mined those as unclassified (loop cycle 5240).
# classify_flag verifies the host really parses as eyewhite.
_EYEWHITE = re.compile(
    r"^(?P<host>.+?): only (?P<pct>[\d.]+)% of its pixels "
    r"are white")
_ASYMMETRY = re.compile(r"^asymmetry: (?P<host>[\w-]+) [\d,]+px vs "
                        r"(?P<other>[\w-]+)")
_OVERLAP = re.compile(
    r"^(?P<host>.+?) and (?P<other>.+?): piece bboxes overlap "
    r"(?P<pct>[\d.]+)%")
_TOO_LARGE = re.compile(
    r"^(?P<host>.+?): (?P<px>[\d,]+)px = (?P<pct>[\d.]+)% of the "
    r"figure -- too large for a")
_SLIVER = re.compile(r"^(?P<host>[\w-]+) is a sliver")
_DOUBLE = re.compile(
    r"^(?P<host>.+?) and (?P<other>.+?) double-cover "
    r"(?P<pct>[\d.]+)%")
_ARM_ASYM = re.compile(r"^arm asymmetry: (?P<host>arm-[lr])")
_VIEW_PREFIX = re.compile(r"^(?:front|side|back|view \d+): ")
# Gate 9's current wording (qa._debris_gates): one flag per
# layer naming every prong tripped.  The _DEBRIS pattern above
# is the pre-gate-9 wording; stored gate-9 flags (94) mined
# as unclassified because neither pattern knew this shape
# (loop cycle 5240).
_GATE9 = re.compile(
    r"^(?P<host>.+?): (?P<reasons>.+?) -- "
    r"debris/fragmentation gate$")
_GATE9_DETACHED = re.compile(
    r"(?P<pct>[\d.]+)% detached debris \(\d+ stray components\)")
_GATE9_PRONGS = re.compile(
    r"^(?:[\d.]+% detached debris \(\d+ stray components\)"
    r"|\d+ components|\d+ speck components \(<=5px\))"
    r"(?:; (?:[\d.]+% detached debris \(\d+ stray components\)"
    r"|\d+ components|\d+ speck components \(<=5px\)))*$")
# Gates 10/11 (structural/alpha) and the piece-span flag also
# postdate the original patterns: every remaining stored
# unclassified flag (49 of 8,052) was one of these wordings
# (loop cycle 5241).  Per-layer flags name their host;
# aggregate writer defects name many layers or none, so they
# classify with host None -- counted and ranked, but the
# promotion gate still refuses them for naming no host part.
_GHOST = re.compile(
    r"^(?P<host>.+?): (?P<pct>[\d.]+)% of its (?P<px>[\d,]+) "
    r"claimed pixels are semi-transparent fringe -- a feather "
    r"ghost, not a solid piece -- alpha gate$")
_TRANS_RGB = re.compile(
    r"^(?P<px>[\d,]+) transparent pixels carry RGB across "
    r"\d+ layer\(s\) \(.*\) -- invisible source colour under "
    r"the cutouts, a fringe hazard in AE -- alpha gate$")
_OVERALL_SEMI = re.compile(
    r"^output is (?P<pct>[\d.]+)% semi-transparent "
    r"\((?P<px>[\d,]+)/[\d,]+ claimed pixels\) -- "
    r"systematically feathered, not clean cel pieces "
    r"-- alpha gate$")
_DEGENERATE = re.compile(
    r"^(?P<host>.+?): (?:empty layer shipped as a section "
    r"\(0px\)|(?P<px>\d+)px layer shipped as a section, too "
    r"small to animate) -- structural gate$")
_MISSING_FILE = re.compile(
    r"^(?P<host>.+?): layer file .+ is missing "
    r"-- structural gate$")
_PIECE_TALL = re.compile(
    r"^(?P<host>.+?): piece spans (?P<px>[\d,]+)px = "
    r"(?P<pct>[\d.]+)% of the figure height "
    r"-- pieces not separated$")
# Gate 10's aggregate flags: one flag per defect class naming
# every offending layer, so no single host part exists.
# Gate 12 (scene contract) and the layer-file gate likewise
# postdate the original patterns, as does the sheet missing-
# view flag: no stored qa.json carries them yet (0 of 8,055
# stored fail flags), so the first scene/layer-file/missing-
# view failure would have mined as unclassified, unranked and
# unpromotable (loop cycle 5242).  Per-layer flags name their
# host; the missing-view flag names a view, not a part, so it
# classifies host-less like the aggregates above.
_SCENE_PARENTED = re.compile(
    r"^(?P<host>.+?): parented to .+; scene layers sit "
    r"behind the character, never rigged to it "
    r"-- scene gate$")
_SCENE_ORDER = re.compile(
    r"^(?:(?P<bg>background) is not first in composite_order "
    r"\(.+ draws under the plate\)|"
    r"(?P<prop>prop) draws in front of the face in "
    r"composite_order) -- scene gate$")
_SCENE_MISSING = re.compile(
    r"^scene requested but no (?:(?P<bg>background) plate "
    r"shipped|(?P<prop>prop) layer and no recorded absence "
    r"-- silent scene failure) -- scene gate$")
_SCENE_BG_COVERAGE = re.compile(
    r"^background plate covers (?P<pct>[\d.]+)% of the "
    r"canvas; the plate contract is full-canvas "
    r"-- scene gate$")
_SCENE_PROP_TINY = re.compile(
    r"^prop: (?P<px>[\d,]+)px shipped; split only emits a "
    r"prop at >=\d+px, so this is stale or hand-edited "
    r"-- scene gate$")
_SCENE_PROP_FACE = re.compile(
    r"^prop contains (?P<px>[\d,]+)px of the face "
    r"\((?P<pct>[\d.]+)% of the face plate\); character "
    r"core in the furniture layer -- scene gate$")
_LAYER_FILE = re.compile(
    r"^(?P<host>.+?): layer file .+ (?:is not a regular file "
    r"\(a folder sits where its PNG should be\)|"
    r"is \d+x\d+, not the \d+x\d+ canvas; layers are "
    r"full-canvas plates, so it cannot be judged \(or "
    r"imported\) in canvas coordinates|"
    r"has no alpha channel \(mode .+\); it is an opaque "
    r"slab, not a cut-out section|"
    r"is unreadable as an image \(.*\); a corrupt or "
    r"truncated copy) -- layer-file gate$")
_MISSING_VIEW = re.compile(
    r"^.+?: view declared in manifest but has no layers "
    r"-- its split failed or every layer was dropped; "
    r"the sheet is incomplete$")
# Gate 10's unknown/combined-section flag (loop cycle 5276)
# postdates the patterns above the same way: the only two
# unclassified flags in the stored corpus (2 of 8,072) are
# this wording, on the two sheet combine proofs, so a joined
# piece mined as unclassified -- unranked, unpromotable, and
# with no crop target.  QA writes the host as a repr
# ("'front hair combined': unknown section ...; combined
# layer of [...] -- a joined piece ..."), so the host is
# recovered with literal_eval, never by stripping quotes
# (the crop target must name the manifest layer exactly).
# One flag can carry both reasons; the combined reason is
# the joined-piece violation, so it owns the category.
_SECTION_WHY = re.compile(
    r"^(?:(?P<unknown>unknown section \(combined/lookalike "
    r"name, pixels unaccounted\))"
    r"(?P<combined>; combined layer(?: of .+)? -- a joined "
    r"piece, not its own section)?"
    r"|(?P<combined_only>combined layer(?: of .+)? -- a "
    r"joined piece, not its own section))"
    r" -- structural gate$")
_STRUCTURAL_AGGREGATES = (
    ("dangling/invalid parents: ", "dangling-parents"),
    ("manifest disagrees with written PNGs: ",
     "manifest-disagreement"),
    ("duplicate layer names ", "duplicate-layers"),
    ("duplicate layer files ", "duplicate-layers"),
    ("invalid pivots: ", "invalid-pivots"),
    ("non-numeric z-order: ", "non-numeric-z"),
    ("composite_order mismatch: ", "composite-mismatch"),
)


# Categories classify_flag can actually establish.  Promotion
# requires one of these: a candidate with no category, an
# invented category, or "unclassified" has no established
# meaning and can never become ground truth.
KNOWN_CATEGORIES = frozenset({
    "foreign-cluster", "dominant-wrong-family", "fragmentation",
    "detached-debris", "hair-purity", "eyewhite-not-white",
    "piece-overlap", "giant-layer", "double-cover",
    "sliver-layer", "pair-asymmetry", "missing-pair",
    "missing-part", "feather-ghost", "transparent-rgb",
    "overall-feathered", "degenerate-layer",
    "missing-layer-file", "piece-too-tall", "dangling-parents",
    "manifest-disagreement", "duplicate-layers",
    "invalid-pivots", "non-numeric-z", "composite-mismatch",
    "scene-parented", "scene-order", "scene-missing-plate",
    "scene-background-coverage", "scene-prop-too-small",
    "scene-prop-contains-face", "layer-file-unusable",
    "missing-view", "unknown-section", "combined-layer",
})


def _pct(text):
    """A measured percentage, or None if the flag's number is
    unusable (malformed like ``1..2``, or outside 0-100: a
    999%-of-layer cluster or largest-component 150% is not a
    measurement, and ranking/promoting on it would be fiction)."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if 0.0 <= value <= 100.0 else None


def _host_key(host):
    """(base, side, family) for a flag's host layer name.

    Piece numbers and view prefixes are stripped: ``back hair
    piece 01`` and ``front back hair piece 03`` are the same
    confusion recurring, not two hard cases.
    """
    if "/" in host:
        # A pair host ("leg-l/leg-r", gate 8 when both sides
        # are gone) is not the right side alone; parsing it
        # read side "r" off the suffix.
        return host, None, None
    parsed = parse_layer_name(host)
    base = parsed["base"] or parsed["emitted_base"]
    return base, parsed["side"], family_for(host)


def _is_unknown_host(name):
    """True when QA's gate 10 would call this name unknown:
    blank, or no taxonomy base -- a "view N" sheet label of
    a known section is that section, not an unknown."""
    if not name.strip():
        return True
    low = " ".join(name.lower().split())
    m = re.match(r"^view [0-9]+ (.+)$", low)
    if m and parse_layer_name(m.group(1))["base"] is not None:
        return False
    return parse_layer_name(name)["base"] is None


def _section_flag(flag):
    """(category, host) for gate 10's unknown/combined flag,
    or None when the flag is not that wording.

    Every ": unknown section" / ": combined layer" split is
    tried, so a host or constituent name containing the
    phrase cannot truncate the parse; a split only counts
    when the host repr literal-evals and the reasons agree
    with the host (an unknown reason on a known section, or
    a combined-only reason on an unknown/non-string host --
    QA always adds the unknown reason there -- is a forged
    or stale flag, left unclassified).  An unnamed host
    (None, blank, non-string) classifies host-less: counted
    and ranked, but promotion still refuses it.
    """
    for marker in (": unknown section", ": combined layer"):
        start = 0
        while True:
            idx = flag.find(marker, start)
            if idx < 0:
                break
            start = idx + 1
            m = _SECTION_WHY.match(flag[idx + 2:])
            if not m:
                continue
            try:
                host = ast.literal_eval(flag[:idx])
            except (SyntaxError, ValueError):
                continue
            combined = bool(m["combined"] or m["combined_only"])
            if not isinstance(host, str) or not host.strip():
                if m["combined_only"]:
                    continue
                return ("combined-layer" if combined
                        else "unknown-section"), None
            if bool(m["unknown"]) != _is_unknown_host(host):
                continue
            return ("combined-layer" if combined
                    else "unknown-section"), host
    return None


def classify_flag(flag):
    """Parse one QA fail flag into a hard-case record.

    Returns dict(category, host, host_base, host_side,
    host_family, foreign, label, px, pct, flag).  Unrecognised
    flags return category ``unclassified`` with the raw text --
    visible and countable, never silently dropped or guessed at.
    """
    rec = {"category": "unclassified", "host": None, "host_base": None,
           "host_side": None, "host_family": None, "foreign": None,
           "label": None, "px": None, "pct": None, "flag": flag}
    if not isinstance(flag, str):
        return rec
    # Sheet QA prefixes flags with the view ("side: leg-r: ...");
    # the view is provenance, not part of the layer name.
    flag = _VIEW_PREFIX.sub("", flag)  # rec["flag"] keeps original
    m = _FOREIGN.match(flag)
    if m and _pct(m["pct"]) is not None:
        rec.update(category="foreign-cluster", host=m["host"],
                   foreign=m["foreign"],
                   px=int(m["px"].replace(",", "")),
                   pct=_pct(m["pct"]))
    elif (m := _DOMINANT.match(flag)):
        rec.update(category="dominant-wrong-family", host=m["host"],
                   foreign=m["foreign"], pct=100.0)
    elif (m := _FRAGMENT.match(flag)) and _pct(m["pct"]) is not None:
        # Severity is the share OUTSIDE the largest component:
        # largest 47% is worse than largest 93%.
        rec.update(category="fragmentation", host=m["host"],
                   pct=100.0 - _pct(m["pct"]))
    elif (m := _DEBRIS.match(flag)) and _pct(m["pct"]) is not None:
        rec.update(category="detached-debris", host=m["host"],
                   pct=_pct(m["pct"]))
    elif (m := _GATE9.match(flag)) \
            and _GATE9_PRONGS.match(m["reasons"]):
        det = _GATE9_DETACHED.search(m["reasons"])
        if det is not None and _pct(det["pct"]) is None:
            pass  # impossible share: not a measurement
        elif det is not None:
            rec.update(category="detached-debris",
                       host=m["host"], pct=_pct(det["pct"]))
        else:
            # Component/speck counts only: fragmentation with
            # no measured share (pct stays None, never invented
            # from the component count).
            rec.update(category="fragmentation", host=m["host"])
    elif (m := _PURITY.match(flag)) and _pct(m["pct"]) is not None:
        rec.update(category="hair-purity", host=m["host"],
                   foreign="non-hair", pct=_pct(m["pct"]))
    elif (m := _EYEWHITE.match(flag)) and _pct(m["pct"]) is not None \
            and parse_layer_name(m["host"])["base"] == "eyewhite":
        rec.update(category="eyewhite-not-white", host=m["host"],
                   foreign="non-white", pct=100.0 - _pct(m["pct"]))
    elif (m := _OVERLAP.match(flag)) and _pct(m["pct"]) is not None:
        rec.update(category="piece-overlap", host=m["host"],
                   foreign=m["other"], pct=_pct(m["pct"]))
    elif (m := _TOO_LARGE.match(flag)) and _pct(m["pct"]) is not None:
        rec.update(category="giant-layer", host=m["host"],
                   px=int(m["px"].replace(",", "")),
                   pct=_pct(m["pct"]))
    elif (m := _DOUBLE.match(flag)) and _pct(m["pct"]) is not None:
        rec.update(category="double-cover", host=m["host"],
                   foreign=m["other"], pct=_pct(m["pct"]))
    elif (m := _SLIVER.match(flag)):
        rec.update(category="sliver-layer", host=m["host"])
    elif (m := _ARM_ASYM.match(flag)):
        rec.update(category="pair-asymmetry", host=m["host"],
                   foreign="arm-r" if m["host"] == "arm-l" else "arm-l")
    elif (m := _ASYMMETRY.match(flag)):
        rec.update(category="pair-asymmetry", host=m["host"],
                   foreign=m["other"])
    elif (m := _GHOST.match(flag)) and _pct(m["pct"]) is not None:
        rec.update(category="feather-ghost", host=m["host"],
                   px=int(m["px"].replace(",", "")),
                   pct=_pct(m["pct"]))
    elif (m := _TRANS_RGB.match(flag)):
        rec.update(category="transparent-rgb",
                   px=int(m["px"].replace(",", "")))
    elif (m := _OVERALL_SEMI.match(flag)) \
            and _pct(m["pct"]) is not None:
        rec.update(category="overall-feathered",
                   px=int(m["px"].replace(",", "")),
                   pct=_pct(m["pct"]))
    elif (m := _DEGENERATE.match(flag)):
        rec.update(category="degenerate-layer", host=m["host"],
                   px=int(m["px"]) if m["px"] else 0)
    elif (m := _MISSING_FILE.match(flag)):
        rec.update(category="missing-layer-file", host=m["host"])
    elif (m := _PIECE_TALL.match(flag)) \
            and _pct(m["pct"]) is not None:
        rec.update(category="piece-too-tall", host=m["host"],
                   px=int(m["px"].replace(",", "")),
                   pct=_pct(m["pct"]))
    elif (m := _SCENE_PARENTED.match(flag)) \
            and parse_layer_name(m["host"])["base"] in (
                "background", "prop"):
        rec.update(category="scene-parented", host=m["host"])
    elif (m := _SCENE_ORDER.match(flag)):
        rec.update(category="scene-order",
                   host=m["bg"] or m["prop"])
    elif (m := _SCENE_MISSING.match(flag)):
        rec.update(category="scene-missing-plate",
                   host=m["bg"] or m["prop"])
    elif (m := _SCENE_BG_COVERAGE.match(flag)) \
            and _pct(m["pct"]) is not None:
        # Severity is the uncovered share: a 42%-covered plate
        # is worse than a 98%-covered one, so ranking on the
        # coverage itself would invert the order.
        rec.update(category="scene-background-coverage",
                   host="background",
                   pct=100.0 - _pct(m["pct"]))
    elif (m := _SCENE_PROP_TINY.match(flag)):
        rec.update(category="scene-prop-too-small",
                   host="prop",
                   px=int(m["px"].replace(",", "")))
    elif (m := _SCENE_PROP_FACE.match(flag)) \
            and _pct(m["pct"]) is not None:
        rec.update(category="scene-prop-contains-face",
                   host="prop", foreign="face",
                   px=int(m["px"].replace(",", "")),
                   pct=_pct(m["pct"]))
    elif (m := _LAYER_FILE.match(flag)):
        rec.update(category="layer-file-unusable",
                   host=m["host"])
    elif (section := _section_flag(flag)) is not None:
        rec.update(category=section[0], host=section[1])
    elif _MISSING_VIEW.match(rec["flag"]):
        # Checked on the original flag: the view-prefix strip
        # above would eat the view label ("back: view
        # declared..."), and the label is a view, not a host
        # part, so this stays host-less.
        rec.update(category="missing-view")
    elif flag.endswith(" -- structural gate") and any(
            flag.startswith(prefix)
            for prefix, _cat in _STRUCTURAL_AGGREGATES):
        rec.update(category=next(
            cat for prefix, cat in _STRUCTURAL_AGGREGATES
            if flag.startswith(prefix)))
    elif (m := _ONE_SIDED.match(flag)):
        rec.update(category="missing-pair", host=m["host"])
    elif (m := _MISSING.match(flag)):
        rec.update(category="missing-part", host=m["host"].strip())
    elif flag.startswith("NO ") and "layers" in flag:
        rec.update(category="missing-part",
                   host=flag[3:].split(" layers")[0].strip())
    if rec["host"]:
        base, side, family = _host_key(rec["host"])
        rec.update(host_base=base, host_side=side, host_family=family)
        if rec["foreign"]:
            rec["label"] = NAMED_CONFUSIONS.get(
                (base, rec["foreign"].split("/")[0]),
                f"{rec['foreign']}-in-{base}")
    return rec


def _manifest_index(result_dir):
    """(source basename, {layer name: layer record}) or (None, {}).

    A wrong-shape manifest (not an object, non-string source,
    non-list layers, unusable layer name) yields no provenance
    rather than crashing the whole mining run: the qa flags are
    still candidates, they just carry no source/crop target."""
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            m = json.load(f)
    except (OSError, ValueError):
        return None, {}
    if not isinstance(m, dict):
        return None, {}
    raw_source = m.get("source")
    source = (os.path.basename(raw_source) or None
              if isinstance(raw_source, str) else None)
    raw_layers = m.get("layers")
    layers = {}
    if isinstance(raw_layers, list):
        for r in raw_layers:
            if (isinstance(r, dict)
                    and isinstance(r.get("name"), str)
                    and r["name"]):
                layers[r["name"]] = r
    return source, layers


def _crop_target(rel, host, layer):
    """Crop target with only usable file/bbox shapes: a
    non-string file or malformed bbox is recorded as absent,
    never handed to a human as a place to look."""
    file = layer.get("file")
    bbox = layer.get("bbox")
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4
            and all(isinstance(v, (int, float))
                    and not isinstance(v, bool) for v in bbox)):
        bbox = None
    return {"output": rel, "layer": host,
            "file": file if isinstance(file, str) and file else None,
            "bbox": list(bbox) if bbox is not None else None}


def mine_hard_negatives(root):
    """Scan qa.json files under root; return deduped candidates.

    Ranking is by distinct sources first (a confusion seen on
    three different characters outranks one repeated 400 times
    on a single rerun chain), then distinct outputs, then the
    strongest measured severity.
    """
    if not isinstance(root, (str, os.PathLike)) \
            or not os.path.isdir(root):
        # A missing root must not read as "0 candidates, all
        # clean" (mirror of scorecards, cycle 5192).
        raise ValueError(
            f"hard-negative root is not a directory: {root!r}")
    candidates = {}
    scanned = unreadable = 0
    for dirpath, _dirs, files in os.walk(root):
        if "qa.json" not in files:
            continue
        scanned += 1
        try:
            with open(os.path.join(dirpath, "qa.json")) as f:
                qa = json.load(f)
        except (OSError, ValueError):
            unreadable += 1
            continue
        flags = qa.get("fail_flags") if isinstance(qa, dict) else None
        if not isinstance(flags, list):
            # Non-object qa.json, or fail_flags missing/not a
            # list: unusable for mining, counted as unreadable
            # rather than silently skipped or crashing the run.
            unreadable += 1
            continue
        source, layers = _manifest_index(dirpath)
        rel = os.path.relpath(dirpath, root)
        for flag in flags:
            rec = classify_flag(flag)
            key = (rec["category"], rec["host_base"],
                   rec["host_side"], rec["foreign"])
            cand = candidates.get(key)
            if cand is None:
                cand = candidates[key] = {
                    "category": rec["category"],
                    "label": rec["label"],
                    "host_base": rec["host_base"],
                    "host_side": rec["host_side"],
                    "host_family": rec["host_family"],
                    "foreign": rec["foreign"],
                    "occurrences": 0, "outputs": set(),
                    "sources": set(), "max_pct": None, "max_px": None,
                    "example": None, "crop_target": None,
                    "status": "unverified-candidate",
                    "ground_truth": False,
                }
            cand["occurrences"] += 1
            cand["outputs"].add(rel)
            if source:
                cand["sources"].add(source)
            pct, px = rec["pct"], rec["px"]
            stronger = (
                cand["example"] is None
                or (pct or 0) > (cand["max_pct"] or 0)
                or ((pct or 0) == (cand["max_pct"] or 0)
                    and (px or 0) > (cand["max_px"] or 0)))
            if stronger:
                cand["example"] = {"flag": flag, "output": rel,
                                   "source": source, "px": px,
                                   "pct": pct}
                layer = layers.get(rec["host"]) or {}
                cand["crop_target"] = _crop_target(
                    rel, rec["host"], layer)
            if pct is not None:
                cand["max_pct"] = max(cand["max_pct"] or 0, pct)
            if px is not None:
                cand["max_px"] = max(cand["max_px"] or 0, px)
    ranked = sorted(
        candidates.values(),
        key=lambda c: (-len(c["sources"]), -len(c["outputs"]),
                       -(c["max_pct"] or 0), -(c["max_px"] or 0),
                       c["category"], str(c["host_base"])))
    for cand in ranked:
        cand["outputs"] = sorted(cand["outputs"])
        cand["sources"] = sorted(cand["sources"])
        cand["distinct_outputs"] = len(cand["outputs"])
        cand["distinct_sources"] = len(cand["sources"])
    return {"root": root, "qa_files_scanned": scanned,
            "qa_files_unreadable": unreadable,
            "candidates": ranked}


def promotion_blockers(candidate, verification):
    """Why this candidate may not become ground truth yet.

    Only a real mined candidate can be promoted: an object
    whose category classify_flag actually established and
    which names its host part.  An empty/invented candidate,
    or a verifier/crop that is not a non-blank string, must
    never flip ground_truth -- that flag is the whole point
    of the gate."""
    blockers = []
    if not isinstance(candidate, dict):
        blockers.append("candidate is not an object")
        candidate = {}
    category = candidate.get("category")
    if category == "unclassified":
        blockers.append("unclassified flag: meaning not established")
    elif category not in KNOWN_CATEGORIES:
        blockers.append(
            f"unknown category {category!r}: meaning not established")
    host_base = candidate.get("host_base")
    if not (isinstance(host_base, str) and host_base.strip()):
        blockers.append("candidate names no host part")
    if not isinstance(verification, dict):
        blockers.append("no verification record")
        verification = {}
    verifier = verification.get("verifier")
    if not (isinstance(verifier, str) and verifier.strip()):
        blockers.append("no named verifier")
    crop = verification.get("crop")
    if not (isinstance(crop, str) and crop.strip()):
        blockers.append("no verified crop reference")
    if verification.get("verdict") != "confirmed":
        blockers.append("verdict is not 'confirmed'")
    return blockers


def promote(candidate, verification):
    """Return a verified copy, or raise ValueError with blockers.

    The original candidate is never mutated: an unverified
    mining result must stay visibly unverified wherever it was
    recorded.
    """
    blockers = promotion_blockers(candidate, verification)
    if blockers:
        raise ValueError("cannot promote to ground truth: "
                         + "; ".join(blockers))
    promoted = dict(candidate)
    promoted.update(status="verified", ground_truth=True,
                    verification=dict(verification))
    return promoted


def format_report(result, top=20):
    if isinstance(top, bool) or not isinstance(top, int) or top < 0:
        raise ValueError(
            f"top must be a non-negative integer, got {top!r}")
    lines = [f"hard-negative candidates from "
             f"{result['qa_files_scanned']} qa.json files "
             f"({result['qa_files_unreadable']} unreadable); "
             f"all unverified -- none is ground truth until a "
             f"crop is confirmed"]
    for c in result["candidates"][:top]:
        name = c["label"] or c["category"]
        host = c["host_base"] or "?"
        if c["host_side"]:
            host += f"-{c['host_side']}"
        sev = (f"max {c['max_pct']:.0f}%"
               if c["max_pct"] is not None else "unmeasured")
        lines.append(
            f"  {name} [{c['category']}] host={host} "
            f"foreign={c['foreign']} seen {c['occurrences']}x on "
            f"{c['distinct_outputs']} outputs / "
            f"{c['distinct_sources']} sources, {sev}")
        if c["example"]:
            lines.append(f"      e.g. {c['example']['output']}: "
                         f"{c['example']['flag']}")
    rest = len(result["candidates"]) - top
    if rest > 0:
        lines.append(f"  ... and {rest} more candidates")
    return "\n".join(lines)
