"""Piece-count control prototype (audit B12, last of Batch B).

Demo/sheet/full-body outputs carry many numbered pieces (26
strands and 15 topwear pieces on the demo; back-hair/topwear
pieces everywhere).  Every piece is a section an animator must
rig, but merging pieces blindly violates John's hard standard:
different parts never share a section, and a coherent hair lock
is its own physics section.  This prototype judges numbered
pieces on a COPY of stored layers (result folder never
modified, NOT wired into split) and proposes merges only where
the piece is not a real section:

- Groups are (view, base, side) from taxonomy.parse_layer_name;
  merges NEVER cross view, base or side (asserted).  The merge
  target is the group's base layer, else the manifest parent.
- Per piece: claimed px (alpha > 12, the QA line), components
  and largest-component share, share of group px, median colour
  distance to the base median, overlap share with the target
  and mean colour difference on the overlap (pieces are carved
  from a completed base, so a piece sitting on near-identical
  base colour is a duplicate section), and gap to target.
- Verdicts, in order: drop-empty (0px); merge-into-base for
  debris (<= 5px) and fragmented scraps (largest component
  < 50% and < 2% of group px -- scraps, not a section);
  foreign-suspect-keep-separate when the median colour is far
  from the base median (> 120 -- merging would bury a possibly
  foreign mass in the base, B7 territory); merge-into-base for
  redundant duplicates (non-strand, >= 90% overlap with target
  and mean colour difference <= 6 on the overlap -- the merged
  composite preserves the pixels, only animation granularity
  is lost, and that loss is named); otherwise
  keep-own-section.  Hair strands are physics sections: a
  coherent strand is always kept, redundant or not.
- Budgets per group (proposal, named as such): hair strand 12,
  back hair 6, topwear 4, other piece groups 6.  An over-budget
  non-strand group additionally merges its smallest kept pieces
  that are colour-close to the base (<= 60) and overlap/touch
  it, until the budget is met; if candidates run out the budget
  is reported unmet, never forced.  Over-budget strands are
  reported unmet too: fewer, bigger locks is B6 re-separation,
  not piece merging.
- Kept pieces get a renumbering plan (contiguous 01..; gaps in
  the stored numbering are listed).  The proposal writes one
  merged PNG per group with merges (base with merged pieces
  composited over it in manifest order; claimed px asserted
  equal to the union), a tinted per-group composite (base grey,
  kept pieces palette, merged green), and report.json with
  layer/piece counts before and after.  A lower count is NOT a
  quality or QA-score improvement and is never claimed as one.

``python -m amvcharsplit piece-count <result_dir>
[--out DIR] [--json]`` (default out:
``<result_dir>_piece_count/`` beside the result folder).

Unusable inputs are named problems, never judged (loop cycle
5207, mirroring edge-clean 5206): a list manifest, string
layers/layer and an int layer name crashed the prototype
with AttributeError, a nameless layer crashed on its name,
an int file crashed os.path.join, an alpha-less flattened
base/piece converted to a full-canvas opaque slab and
crashed the composite, a thumbnail base/piece crashed the
overlap arithmetic on a broadcast error, the recorded
canvas was ignored, two layers named "topwear piece 01"
overwrote each other so both read drop-empty and the
original piece was lost (a duplicate base likewise replaced
the base median), a piece whose parent was a sibling piece
-- or whose base plate was missing -- was counted
merge-into-base with no merged file written, a healthy
piece touching the canvas edge crashed the tinted
composite, and an unreadable manifest wrote no report.json.
Plates must be regular files, decodable, canvas-sized (or
the view's modal plate size when the canvas record is
unusable, itself a named problem) and carrying alpha;
excluded plates are neither base, piece nor merge target
(an excluded piece is listed unreadable so numbering stays
honest), duplicate names keep the first usable plate (flat
first + healthy duplicate judges the duplicate), merges
require a usable base layer, merged PNGs are
disambiguated, the healthy pieces still judge, and
report.json is written even when nothing judges.

``_inpainted`` completion twins resolve through the taxonomy
and are excluded and counted, never judged (loop cycle 5261,
mirroring debris/foreign/pair-complete): only the base spelling
was kept out of the base slot, so a numbered piece's twin
("topwear piece 01_inpainted", any suffix case) grouped as a
second piece -- counted toward the budget and numbering, judged
keep-own-section for its hidden territory or merge/drop for a
redundant/debris one (a merge proposal would paint the twin's
hidden px into the base and count the completion plate deleted),
while a non-piece twin (the stored eyewhite/eyebrow twins)
vanished uncounted.  A twin is the completion plate under its
piece, not a section of its own; stored twins are non-piece
eyewhite/eyebrow only (231 of 9,678 scratch layers), so stored
groups are unchanged apart from the excluded count.

Scene plates (background/prop, taxonomy kind "scene") are
likewise excluded and counted, never judged (loop cycle 5262,
mirroring debris/foreign/pair-complete/cel-complete): a numbered
scene piece grouped like a character piece, so a redundant
"background piece 01" / "prop piece 01" on its plate was judged
merge-into-base (the proposal deleting the scene section), a
debris prop piece merged away, and scene pieces counted toward
the piece budget and numbering.  A scene plate is not a character
section an animator rigs; stored scene layers are non-piece
only (9 background + 8 prop of 9,678 scratch layers), so stored
groups are unchanged apart from the excluded count.

Unknown combined layers are named, never silently absorbed
(loop cycle 5275, mirror of the 5264-5274 unknown-drop
series): a usable unknown ("front hair combined", bare
"hair") was already named, but an unknown ``_inpainted``
twin was counted as a routine excluded twin, a piece with no
base layer named its unknown/scene/absent parent as the
merge target although no overlap was ever measured against
it, and a combined-only manifest read as zero groups with no
omission named.  An unknown twin is now a named problem and
not counted as a routine exclusion, a piece's target is
named only when overlap was measured against it, and the
no-piece-groups-judged omission is named beside an unknown
when nothing groups.

A join recorded under a known name (``topwear`` combined_from
topwear+bottomwear, or kind ``combined``, loop cycle 5290,
mirror of strict QA gate 10 / debris + edge-clean 5289) is
named too and excluded from every role -- base/merge target,
judged piece, budget and numbering alike; it supplied the
base median, absorbed merge proposals and counted as a kept
piece with problems [], and a joined ``_inpainted`` twin was
counted as a routine exclusion.  A single-constituent
combine is a rename and stays clean; a joined-only layer
names the omission beside it.
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .neckclean import _canvas_size
from .taxonomy import CLASSES, parse_layer_name

CLAIM_ALPHA = 12
TINY_PX = 5
FRAG_LARGEST_SHARE = 0.5
SCRAP_GROUP_SHARE = 0.02
FOREIGN_DIST = 120.0
REDUNDANT_OVERLAP = 0.9
REDUNDANT_DIFF = 6.0
BUDGET_MERGE_DIST = 60.0
# Scene plates (taxonomy kind "scene") are excluded from
# judging and counted (cycle 5262): they are not character
# sections, so their pieces must not merge/drop/budget.
SCENE_BASES = tuple(sorted(
    b for b, (_fam, kind, _status) in CLASSES.items()
    if kind == "scene"))
BUDGETS = {"hair strand": 12, "back hair": 6, "topwear": 4}
DEFAULT_BUDGET = 6
PALETTE = [(230, 60, 60), (60, 160, 230), (240, 180, 40),
           (170, 80, 220), (40, 200, 190), (240, 120, 170),
           (140, 220, 80), (250, 140, 60)]


def _joined_problem(name, layer):
    """Gate 10's joined test (cycle 5290): a recorded combine
    of several distinct constituents, or kind "combined"
    without a single constituent, is a joined piece even
    under a known name; a single-constituent combine is a
    rename and stays clean."""
    constituents = layer.get("combined_from")
    joined = (isinstance(constituents, list)
              and len({repr(c) for c in constituents}) > 1) \
        or (layer.get("kind") == "combined"
            and not (isinstance(constituents, list)
                     and len(constituents) == 1))
    if not joined:
        return None
    src = (f" of {constituents}"
           if isinstance(constituents, list) and constituents
           else "")
    return (f"{name}: combined layer{src} -- a joined "
            "piece, not its own section; not grouped, never "
            "a base or merge target, and its pixels are "
            "unaccounted in this report")


def _median_colour(arr, claimed):
    if not claimed.any():
        return None
    return np.median(arr[:, :, :3][claimed].astype(np.float64),
                     axis=0)


def _load_manifest(result_dir):
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            return json.load(f), None
    except (OSError, ValueError, TypeError) as e:
        return None, f"manifest.json unreadable: {e}"


def _empty_report(result_dir, problems, layers_before=0):
    return {
        "result_dir": os.path.abspath(result_dir),
        "prototype": "B12 piece-count control; input untouched, "
                     "not wired into split; merges never cross "
                     "view/base/side; a lower count is not a "
                     "quality or QA-score improvement",
        "problems": problems,
        "excluded": {"inpainted": 0, "scene": 0},
        "groups": [],
        "summary": {
            "layers_before": layers_before,
            "layers_after_proposal": layers_before,
            "piece_layers": 0,
            "merges_proposed": 0,
            "drops_proposed": 0,
            "groups_over_budget_unmet": 0,
            "numbering_gap_groups": 0,
        },
    }


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)


def judge_pieces(result_dir, out_dir):
    os.makedirs(os.path.join(out_dir, "merged"), exist_ok=True)
    problems = []
    manifest, problem = _load_manifest(result_dir)
    if problem:
        problems.append(problem)
        report = _empty_report(result_dir, problems)
        _write_report(report, out_dir)
        return report
    if not isinstance(manifest, dict):
        problems.append(
            f"manifest.json is not a JSON object (got "
            f"{type(manifest).__name__}); nothing judged -- "
            "re-split, or restore the original manifest")
        report = _empty_report(result_dir, problems)
        _write_report(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        problems.append(
            "manifest.json layers is not a list of layer objects; "
            "nothing judged -- re-split, or restore the "
            "original manifest")
        report = _empty_report(result_dir, problems)
        _write_report(report, out_dir)
        return report
    canvas = _canvas_size(manifest)
    if canvas is None and layers:
        problems.append(
            "manifest.json canvas is missing or unusable; plate "
            "size is judged against each view's most common "
            "plate size instead of the recorded canvas")

    # Shape-validate and inspect plates before judging any of
    # them (cycle 5207, mirror of edge-clean 5206): a list
    # manifest, string layers/layer and an int layer name
    # crashed judge_pieces with AttributeError, a nameless
    # layer crashed on layer["name"], an int file crashed
    # os.path.join, an alpha-less flattened base/piece
    # converted to a full-canvas opaque slab, a thumbnail
    # crashed the overlap arithmetic, the recorded canvas
    # was ignored, duplicate names overwrote each other so
    # the original piece/base was lost, and an unreadable
    # manifest wrote no report.json.  A layer with a usable
    # name is still grouped when its plate is excluded (an
    # excluded piece lists as unreadable, keeping numbering
    # honest); excluded plates are never base or merge
    # target, and healthy pieces still judge.
    candidates = []       # name-usable layers, plate unchecked
    excluded_inpainted = 0
    excluded_scene = 0
    seen_unknown_twins = set()
    section_named = False
    for layer in layers:
        if not isinstance(layer, dict):
            problems.append(
                f"layer entry {layer!r} is not an object; "
                "skipped, not judged")
            continue
        name = layer.get("name")
        if not isinstance(name, str) or not name.strip():
            problems.append(
                f"layer with unusable name {name!r} skipped, "
                "not judged")
            continue
        parsed_name = parse_layer_name(name)
        if parsed_name["inpainted"]:
            if parsed_name["base"] is None:
                # Twin of a joined/lookalike layer: named, not
                # counted as a routine completion twin
                # (cycle 5275).  Duplicate named once.
                section_named = True
                if name not in seen_unknown_twins:
                    seen_unknown_twins.add(name)
                    problems.append(
                        f"{name}: unknown base, not grouped "
                        f"(combined/lookalike _inpainted twin, "
                        f"pixels unaccounted)")
                continue
            if not _joined_problem(name, layer):
                # Completion twin under its base/piece, not a
                # section (cycle 5261): excluded and counted
                # before plate checks, as in debris -- never
                # base, piece, merge target, budget or
                # numbering.
                excluded_inpainted += 1
                continue
            # A joined twin is named below on its usable
            # plate (cycle 5290), not counted as a routine
            # completion; it falls through to plate checks
            # and is excluded from grouping there.
        if parsed_name["base"] in SCENE_BASES:
            # Scene plate, not a character section (cycle
            # 5262): excluded and counted before plate checks,
            # as in debris -- never base, piece, merge target,
            # budget or numbering, in any spelling.
            excluded_scene += 1
            continue
        parent = layer.get("parent")
        if parent is not None and not isinstance(parent, str):
            problems.append(
                f"{name}: unusable parent {parent!r}; parent "
                "ignored, not a merge target")
            parent = None
        cand = {"name": name, "layer": layer, "parent": parent,
                "file": layer.get("file"), "rgba": None,
                "size": None,
                "parsed": parsed_name}
        candidates.append(cand)
        fname = cand["file"]
        if not isinstance(fname, str) or not fname.strip():
            problems.append(
                f"{name}: unusable file {fname!r}; plate "
                "excluded, not judged")
            continue
        path = os.path.join(result_dir, fname)
        if not os.path.isfile(path):
            problems.append(
                f"{name}: file {fname!r} is missing or not a "
                "regular file; plate excluded, not judged")
            continue
        try:
            with Image.open(path) as img:
                has_alpha = img.mode in ("RGBA", "LA", "PA") or \
                    "transparency" in img.info
                mode, size = img.mode, img.size
                img.load()   # header alone passes a truncated PNG
                rgba = np.array(img.convert("RGBA"))
        except Exception as e:                     # noqa: BLE001
            problems.append(f"{name}: unreadable ({e})")
            continue
        if not has_alpha:
            problems.append(
                f"{name}: file {fname!r} has no alpha channel "
                f"(mode {mode}); a flattened plate is an opaque "
                "slab, not a cut-out section -- plate excluded, "
                "not base, piece or merge target")
            continue
        cand["rgba"], cand["size"] = rgba, size

    # Size check per view: the recorded canvas when usable,
    # else the view's modal plate size -- never simply the
    # first plate, or a thumbnail listed first makes the
    # healthy layers the ones judged against it (cycle 5207).
    expected_by_view = {}
    for cand in candidates:
        if cand["rgba"] is None:
            continue
        view = cand["parsed"]["view"]
        if view in expected_by_view:
            continue
        if canvas is not None:
            expected_by_view[view] = canvas
        else:
            counts = {}
            for other in candidates:
                if other["rgba"] is not None and \
                        other["parsed"]["view"] == view:
                    counts[other["size"]] = \
                        counts.get(other["size"], 0) + 1
            expected_by_view[view] = max(
                counts, key=lambda s: (counts[s], s[0] * s[1]))
    for cand in candidates:
        if cand["rgba"] is None:
            continue
        expected = expected_by_view[cand["parsed"]["view"]]
        if cand["size"] != expected:
            problems.append(
                f"{cand['name']}: file {cand['file']!r} is "
                f"{cand['size'][0]}x{cand['size'][1]}, not the "
                f"{expected[0]}x{expected[1]} "
                f"{'canvas' if canvas is not None else 'view plate size'}; "
                "layers are full-canvas plates -- plate "
                "excluded, not judged in thumbnail coordinates")
            cand["rgba"] = None

    # Duplicate names keep the first usable plate: two
    # "topwear piece 01" layers both read drop-empty from the
    # duplicate's plate and the original piece was lost
    # (cycle 5207).  With no usable plate, the first entry
    # stays grouped as unreadable.
    entries, seen_usable, seen_unusable = [], set(), set()
    for cand in candidates:
        if cand["rgba"] is not None:
            if cand["name"] in seen_usable:
                problems.append(
                    f"{cand['name']}: duplicate layer name; "
                    "keeping the first usable plate, this one "
                    "skipped so it cannot replace the original "
                    "layer")
                continue
            seen_usable.add(cand["name"])
            entries.append(cand)
        elif cand["name"] not in seen_usable and \
                cand["name"] not in seen_unusable:
            seen_unusable.add(cand["name"])
            entries.append(cand)
    # A healthy duplicate replaces its unusable namesake.
    entries = [c for c in entries
               if c["rgba"] is not None
               or c["name"] not in seen_usable]
    arrays = {c["name"]: c["rgba"] for c in entries
              if c["rgba"] is not None}
    parent_of = {c["name"]: c["parent"] for c in entries}
    parsed = {c["name"]: c["parsed"] for c in entries}

    groups = {}
    for cand in entries:
        name, p = cand["name"], cand["parsed"]
        # A join under a known name is named beside the
        # unknown test (cycle 5290): "topwear" combined_from
        # topwear+bottomwear supplied the base median and
        # absorbed merges, a kind-combined piece counted as
        # a kept section, all problems [].  Named on the
        # usable plate only (entries keep the first usable
        # plate of a duplicate name), so an unusable joined
        # plate is named only for its plate and a skipped
        # duplicate join only as a duplicate; an unknown
        # join carries both reasons.  A joined layer is
        # never grouped: no base, piece, merge target,
        # budget or numbering slot.
        joined = _joined_problem(name, cand["layer"])
        if p["base"] is None and cand["rgba"] is not None:
            section_named = True
            problems.append(
                f"{name}: unknown base, not grouped")
        if joined and cand["rgba"] is not None:
            section_named = True
            problems.append(joined)
        if p["base"] is None or joined \
                or p["inpainted"]:
            continue
        key = (p["view"], p["base"], p["side"])
        g = groups.setdefault(key, {"base_layer": None,
                                    "pieces": []})
        if p["piece"] is None:  # twins excluded above
            # Only a usable plate is a base/merge target; a
            # second base for the group (alias spelling) must
            # not silently replace the first (cycle 5207).
            if cand["rgba"] is None:
                continue
            if g["base_layer"] is not None:
                problems.append(
                    f"{name}: second base layer for "
                    f"{p['view'] or 'single'} {p['base']}"
                    f"{'-' + p['side'] if p['side'] else ''} "
                    f"(keeping {g['base_layer']!r}); not a "
                    "merge target")
                continue
            g["base_layer"] = name
        elif p["piece"] is not None:
            g["pieces"].append(name)

    group_reports, composites = [], []
    total_merges = total_drops = 0
    used_merged = set()
    for key in sorted(groups, key=lambda k: str(k)):
        view, base, side = key
        g = groups[key]
        if not g["pieces"]:
            continue
        target = g["base_layer"]
        group_px = 0
        claimed_by = {}
        for name in ([target] if target else []) + g["pieces"]:
            if name in arrays:
                claimed_by[name] = arrays[name][:, :, 3] > CLAIM_ALPHA
                group_px += int(claimed_by[name].sum())
        base_median = (_median_colour(arrays[target],
                                      claimed_by[target])
                       if target in claimed_by else None)
        is_strand = base == "hair strand"
        budget = BUDGETS.get(base, DEFAULT_BUDGET)
        pieces = []
        for name in g["pieces"]:
            p = parsed[name]
            assert (p["view"], p["base"], p["side"]) == key
            rep = {"name": name, "piece": p["piece"]}
            if name not in arrays:
                rep["verdict"] = "unreadable"
                pieces.append(rep)
                continue
            claimed = claimed_by[name]
            n = int(claimed.sum())
            rep["claimed_px"] = n
            rep["share_of_group"] = round(n / group_px, 4) \
                if group_px else 0.0
            if n:
                lab, nc = ndimage.label(claimed)
                sizes = ndimage.sum_labels(
                    claimed, lab, range(1, nc + 1)) if nc else []
                rep["components"] = int(nc)
                rep["largest_share"] = round(
                    float(max(sizes)) / n, 4) if nc else 0.0
                median = _median_colour(arrays[name], claimed)
                rep["median"] = [round(float(v), 1) for v in median]
                if base_median is not None:
                    rep["median_dist_to_base"] = round(float(
                        np.linalg.norm(median - base_median)), 1)
                tgt = target if target in claimed_by else \
                    parent_of.get(name)
                # Name a target only when overlap is measured
                # against it (cycle 5275): an unknown/scene/
                # absent parent named as target claimed a
                # merge destination that was never measured
                # and is not a section.
                rep["target"] = tgt if tgt in claimed_by else None
                if tgt in claimed_by and claimed_by[tgt].any():
                    ov = claimed & claimed_by[tgt]
                    rep["overlap_target_share"] = round(
                        float(ov.sum()) / n, 4)
                    if ov.any():
                        diff = np.sqrt(((
                            arrays[name][:, :, :3].astype(np.float64)
                            - arrays[tgt][:, :, :3]
                            .astype(np.float64)) ** 2).sum(axis=2))
                        rep["mean_colour_diff_on_overlap"] = round(
                            float(diff[ov].mean()), 1)
                    dist = ndimage.distance_transform_edt(
                        ~claimed_by[tgt])
                    rep["gap_to_target"] = round(
                        float(dist[claimed].min()), 1)
            # Verdicts in order; see module docstring.
            if n == 0:
                rep["verdict"] = "drop-empty"
                rep["reason"] = "0 claimed px; an empty section"
            elif n <= TINY_PX:
                rep["verdict"] = "merge-into-base" if target \
                    else "drop-debris"
                rep["reason"] = f"debris ({n}px <= {TINY_PX})"
            elif rep.get("median_dist_to_base", 0) > FOREIGN_DIST:
                rep["verdict"] = "foreign-suspect-keep-separate"
                rep["reason"] = (
                    f"median {rep['median_dist_to_base']} from base "
                    f"median (> {FOREIGN_DIST}); merging would bury "
                    f"a possibly foreign mass (B7 territory)")
            elif (not is_strand and target
                  and rep.get("overlap_target_share", 0)
                  >= REDUNDANT_OVERLAP
                  and rep.get("mean_colour_diff_on_overlap", 999)
                  <= REDUNDANT_DIFF):
                # target (a usable base layer) is required: a
                # sibling-piece parent measured as overlap
                # target was counted merge-into-base with no
                # merged file and no base to merge into
                # (cycle 5207).
                rep["verdict"] = "merge-into-base"
                rep["reason"] = (
                    f"redundant duplicate: "
                    f"{rep['overlap_target_share']:.0%} on target, "
                    f"mean colour diff "
                    f"{rep['mean_colour_diff_on_overlap']} there; "
                    f"pixels preserved, animation granularity lost")
            elif (rep.get("largest_share", 1) < FRAG_LARGEST_SHARE
                  and rep["share_of_group"] < SCRAP_GROUP_SHARE):
                rep["verdict"] = "merge-into-base" if target \
                    else "keep-own-section"
                rep["reason"] = (
                    f"fragmented scraps: largest component "
                    f"{rep['largest_share']:.0%}, "
                    f"{rep['share_of_group']:.1%} of group")
            else:
                rep["verdict"] = "keep-own-section"
                rep["reason"] = ("coherent strand = physics section"
                                 if is_strand else
                                 "coherent piece, own section")
            pieces.append(rep)

        kept = [r for r in pieces
                if r["verdict"] in ("keep-own-section",
                                    "foreign-suspect-keep-separate")]
        budget_note = None
        if len(kept) > budget:
            if is_strand:
                budget_note = (
                    f"budget unmet: {len(kept)} strands > {budget}; "
                    f"fewer bigger locks is B6 re-separation, "
                    f"not piece merging")
            else:
                cands = sorted(
                    (r for r in kept
                     if r["verdict"] == "keep-own-section"
                     and r.get("median_dist_to_base", 999)
                     <= BUDGET_MERGE_DIST
                     and (r.get("overlap_target_share", 0) >= 0.5
                          or r.get("gap_to_target", 999) <= 3)),
                    key=lambda r: r.get("claimed_px", 0))
                for r in cands:
                    if len(kept) <= budget:
                        break
                    r["verdict"] = "merge-into-base"
                    r["reason"] = (
                        f"budget merge: group over {budget} pieces; "
                        f"smallest colour-close pieces merged first; "
                        f"animation granularity lost")
                    kept.remove(r)
                if len(kept) > budget:
                    budget_note = (
                        f"budget unmet: {len(kept)} pieces > "
                        f"{budget} and no colour-close touching "
                        f"candidates remain; not forced")
        merges = [r for r in pieces
                  if r["verdict"] == "merge-into-base"]
        drops = [r for r in pieces
                 if r["verdict"] in ("drop-empty", "drop-debris")]
        total_merges += len(merges)
        total_drops += len(drops)
        numbers = sorted(r["piece"] for r in pieces)
        gaps = [i for i in range(1, max(numbers) + 1)
                if i not in numbers] if numbers else []
        renumber = {r["name"]: i + 1 for i, r in enumerate(
            sorted(kept, key=lambda r: r["piece"]))}

        merged_file = None
        if merges and target in arrays:
            merged = arrays[target].copy()
            union = claimed_by[target].copy()
            for r in merges:  # manifest order preserved in pieces
                piece_arr = arrays[r["name"]]
                m = claimed_by[r["name"]]
                merged[m] = piece_arr[m]
                union |= m
            assert int((merged[:, :, 3] > CLAIM_ALPHA).sum()) == \
                int(union.sum())
            fname = (f"{view + ' ' if view else ''}{base}"
                     f"{'-' + side if side else ''}"
                     f" (merged).png").replace("/", "_")
            # Disambiguated like the other prototypes' copies:
            # two groups deriving one filename must not
            # silently overwrite each other's merged PNG.
            stem, ext = os.path.splitext(fname)
            candidate, n = fname, 2
            while candidate in used_merged:
                candidate = f"{stem}_{n}{ext}"
                n += 1
            used_merged.add(candidate)
            Image.fromarray(merged).save(
                os.path.join(out_dir, "merged", candidate))
            merged_file = f"merged/{candidate}"

        # Tinted composite for crop inspection.
        names = ([target] if target else []) + \
            [r["name"] for r in pieces if r["name"] in claimed_by]
        union = np.zeros_like(next(iter(claimed_by.values()))) \
            if claimed_by else None
        if union is not None:
            for name in names:
                if name in claimed_by:
                    union |= claimed_by[name]
            if union.any():
                ys, xs = np.nonzero(union)
                # Clamped to the canvas: a healthy piece
                # touching the bottom/right edge crashed the
                # composite on a boolean-index mismatch
                # (cycle 5207).
                y0 = max(0, ys.min() - 4)
                y1 = min(union.shape[0], ys.max() + 5)
                x0 = max(0, xs.min() - 4)
                x1 = min(union.shape[1], xs.max() + 5)
                img = np.full((y1 - y0, x1 - x0, 3), 30, np.uint8)
                if target in claimed_by:
                    m = claimed_by[target][y0:y1, x0:x1]
                    img[m] = (110, 110, 110)
                legend = []
                for i, r in enumerate(pieces):
                    if r["name"] not in claimed_by:
                        continue
                    m = claimed_by[r["name"]][y0:y1, x0:x1]
                    if r["verdict"] == "merge-into-base":
                        colour = (40, 220, 80)
                    elif r["verdict"].startswith("drop"):
                        colour = (255, 0, 0)
                    elif r["verdict"].startswith("foreign"):
                        colour = (255, 255, 0)
                    else:
                        colour = PALETTE[i % len(PALETTE)]
                    img[m] = colour
                    legend.append(f"{r['name']}={r['verdict']}")
                composites.append((
                    f"{view or 'single'} {base}: base grey, "
                    f"merge green, drop red, foreign yellow",
                    img, legend))

        group_reports.append({
            "view": view, "base": base, "side": side,
            "base_layer": target, "budget": budget,
            "pieces_before": len(pieces),
            "pieces_after": len(kept),
            "numbering_gaps": gaps,
            "renumber_kept": renumber,
            "budget_note": budget_note,
            "merged_file": merged_file,
            "pieces": pieces,
        })

    if composites:
        rows = []
        for title, img, legend in composites:
            im = Image.fromarray(img)
            if im.width > 480:
                im = im.resize((480, max(1, im.height * 480
                                         // im.width)),
                               Image.NEAREST)
            h = im.height + 14 * (1 + len(legend))
            row = Image.new("RGB", (max(im.width, 640), h),
                            (30, 30, 30))
            draw = ImageDraw.Draw(row)
            draw.text((2, 2), title, fill=(255, 255, 0))
            for i, line in enumerate(legend):
                draw.text((2, 16 + 14 * i), line,
                          fill=(255, 255, 255))
            row.paste(im, (0, 14 * (1 + len(legend))))
            rows.append(row)
        sheet = Image.new(
            "RGB", (max(r.width for r in rows),
                    sum(r.height for r in rows)), (30, 30, 30))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y))
            y += r.height
        sheet.save(os.path.join(out_dir, "piece_groups.png"))

    if not group_reports and section_named:
        # Combined-only / unknown-only input must not read as
        # a clean zero-group report (cycle 5275); healthy
        # base-only manifests stay silent (no pieces is a
        # legitimate clean state for piece-count).
        problems.append(
            "no piece groups judged -- piece counts are "
            "unjudged, not clean")
    piece_layers = sum(g["pieces_before"] for g in group_reports)
    report = {
        "result_dir": os.path.abspath(result_dir),
        "prototype": "B12 piece-count control; input untouched, "
                     "not wired into split; merges never cross "
                     "view/base/side; a lower count is not a "
                     "quality or QA-score improvement",
        "problems": problems,
        "excluded": {"inpainted": excluded_inpainted,
                     "scene": excluded_scene},
        "groups": group_reports,
        "summary": {
            "layers_before": len(layers),
            "layers_after_proposal": len(layers) - total_merges
                                     - total_drops,
            "piece_layers": piece_layers,
            "merges_proposed": total_merges,
            "drops_proposed": total_drops,
            "groups_over_budget_unmet": sum(
                1 for g in group_reports if g["budget_note"]),
            "numbering_gap_groups": sum(
                1 for g in group_reports if g["numbering_gaps"]),
        },
    }
    _write_report(report, out_dir)
    return report


def format_report(report):
    lines = [f"B12 piece-count control: {report['result_dir']}",
             report["prototype"]]
    for p in report["problems"]:
        lines.append(f"PROBLEM {p}")
    excluded = report.get("excluded", {})
    if excluded.get("inpainted") or excluded.get("scene"):
        lines.append(
            f"  excluded: {excluded.get('inpainted', 0)} "
            f"_inpainted completion twin(s), "
            f"{excluded.get('scene', 0)} scene layer(s), "
            "not pieces")
    for g in report["groups"]:
        lines.append(
            f"{g['view'] or 'single'} {g['base']}: "
            f"{g['pieces_before']} pieces -> {g['pieces_after']} "
            f"(budget {g['budget']}, base layer "
            f"{g['base_layer']})")
        if g["numbering_gaps"]:
            lines.append(f"  numbering gaps: {g['numbering_gaps']}")
        if g["budget_note"]:
            lines.append(f"  {g['budget_note']}")
        for r in g["pieces"]:
            lines.append(
                f"  {r['name']}: {r['verdict']} "
                f"px={r.get('claimed_px', '?')} — {r.get('reason', '')}")
        if g["merged_file"]:
            lines.append(f"  merged proposal: {g['merged_file']}")
    s = report["summary"]
    lines.append(
        f"summary: layers {s['layers_before']} -> "
        f"{s['layers_after_proposal']} if proposal applied, "
        f"{s['piece_layers']} piece layers, "
        f"{s['merges_proposed']} merges, {s['drops_proposed']} "
        f"drops, {s['groups_over_budget_unmet']} groups over "
        f"budget unmet, {s['numbering_gap_groups']} groups with "
        f"numbering gaps")
    return "\n".join(lines)
