"""AE import plan + problem report (audit A12).

The AE panels used to import a manifest by silently skipping whatever
did not fit: a missing PNG, a duplicate layer name (the second one
overwrote the first in the name-keyed dict, so a part vanished), a
parent that was never emitted, an empty 0px layer shipped as a real
section.  Nothing named what was dropped, so a broken split looked
like a clean import with fewer layers.

``plan_import`` is the single, testable description of what an import
will do with a manifest: every layer is either planned (with its AE
name, label colour, parent and enabled state) or named in
``problems`` with the reason it cannot be imported as-is.  The JSX
importers mirror this logic; ``python -m amvcharsplit ae-check <dir>``
prints the same report without opening AE, so a result folder can be
checked against stored manifests before real AE verification.
"""
import json
import math
import os

from . import taxonomy

# AE label indices (default label set): 0 none, 1 red, 2 yellow,
# 3 aqua, 4 pink, 5 lavender, 6 peach, 7 sea foam, 8 blue, 9 green,
# 10 purple, 11 orange, 12 brown, 13 fuchsia, 14 cyan, 15 sandstone,
# 16 dark green.  One colour per taxonomy family so the timeline
# reads by part family; red is reserved for problem layers.
FAMILY_LABELS = {
    "hair": 10,       # purple
    "skin": 6,        # peach
    "feature": 13,    # fuchsia
    "topwear": 8,     # blue
    "bottomwear": 14,  # cyan
    "leg": 15,        # sandstone
    "hosiery": 3,     # aqua (emitted cycle 5363)
    "footwear": 12,   # brown
    "accessory": 2,   # yellow
    "scene": 9,       # green
}
PROBLEM_LABEL = 1     # red
UNKNOWN_LABEL = 0


def _section_name(name):
    """Layer name with a ``view N`` sheet label stripped, when
    the remainder is a known section (loop cycle 5297).

    Sheet labelling numbers extra front poses ``view N`` rather
    than forcing side/back (viewlabel rule 2), and gate 10 /
    build_rig / the CEP client all retry past that label
    (5276/5279/5296) -- but the AE import family/taxonomy
    checks parsed the full name, so ``view 2 face`` imported
    as an unknown taxonomy class with label 0 and a stored
    face/skin record read as disagreeing.  A ``view N`` label
    on an unknown remainder (``view 2 hair``) strips nothing.
    """
    if not isinstance(name, str):
        return ""
    if taxonomy.parse_layer_name(name)["base"] is not None:
        return name
    parts = name.split(" ", 2)
    if len(parts) == 3 and parts[0].lower() == "view" \
            and parts[1].isdigit() \
            and taxonomy.parse_layer_name(parts[2])["base"] \
            is not None:
        return parts[2]
    return name


def _family_of(rec):
    """Label family from the layer NAME, never the stored record.

    Loop cycle 5258: the stored taxonomy.family was trusted
    blindly, so an unknown combined layer ("front hair
    combined") carrying a hair record imported labelled hair
    with no unknown-class problem, a topwear recorded as skin
    wore the skin label, and a face recorded as "garment"
    (not a family) got label 0 with nothing named.  Split
    derives the record from the name (record_for), so a record
    that disagrees is stale or hand-edited -- named by
    _taxonomy_problem, never obeyed.  The JSX importers had
    the mirror defect: no name fallback at all, so the 8,694
    stored layers without a taxonomy record (of 9,678) would
    import unlabelled while ae-check promised family colours.
    """
    return taxonomy.family_for(_section_name(rec.get("name")))


def _taxonomy_problem(rec):
    """Why the stored taxonomy record disagrees with the name.

    Only fields actually recorded are judged (a partial
    {"family": "skin"} on face agrees); a recorded class in an
    alias spelling (skirt/ears/legs) names the same class.
    Returns None when the record is absent, not an object
    (named separately), or agrees."""
    tax = rec.get("taxonomy")
    name = rec.get("name")
    if not isinstance(tax, dict) or not isinstance(name, str):
        return None
    want = taxonomy.record_for(_section_name(name))
    bad = []
    if "class" in tax:
        recorded = tax["class"]
        if isinstance(recorded, str):
            recorded = taxonomy.ALIASES.get(
                recorded.strip().lower(),
                recorded.strip().lower())
        if recorded != want["class"]:
            bad.append(f"class {tax['class']!r} recorded, "
                       f"name is {want['class']!r}")
    if "family" in tax and tax["family"] != want["family"]:
        bad.append(f"family {tax['family']!r} recorded, "
                   f"name is {want['family']!r}")
    if "known" in tax and tax["known"] is not want["known"]:
        bad.append(f"known {tax['known']!r} recorded, "
                   f"name is {want['known']!r}")
    if not bad:
        return None
    return ("taxonomy record disagrees with layer name ("
            + "; ".join(bad)
            + "; label colour from the name -- stale taxonomy "
              "or a hand-edited manifest)")


def _joined_problem(rec):
    """Why a layer record is a joined piece, or None.

    Loop cycle 5281, mirror of strict QA gate 10 (5276) at the
    AE import: an unknown combined name was already named
    ("unknown taxonomy class"), but a join recorded under a
    KNOWN name -- "front hair" combined_from front+back hair,
    or kind "combined" -- imported as that section with its
    family label and "no problems: every layer imports as
    named", so the joined piece entered AE as one section
    with nothing said.  Gate 10's joined test: several
    distinct constituents, or kind "combined" without a
    single constituent.  A single-constituent combine is a
    rename, not a join, and stays clean.  The layer still
    imports (the combine may be the user's own), named and
    red-labelled like other problem layers."""
    constituents = rec.get("combined_from")
    joined = (isinstance(constituents, list)
              and len({repr(c) for c in constituents}) > 1) \
        or (rec.get("kind") == "combined"
            and not (isinstance(constituents, list)
                     and len(constituents) == 1))
    if not joined:
        return None
    src = (f" of {constituents}"
           if isinstance(constituents, list) and constituents
           else "")
    return (f"combined layer{src} -- a joined piece, "
            f"not its own section")


def _unknown_problem(rec):
    """Why a layer record is an unknown section, or None.

    Loop cycle 5295, mirror of strict QA gate 10's unknown
    test (5276) as rig.build_rig applies it (5279): the name
    resolves to no taxonomy class, retrying past a ``view N``
    sheet label.  The layer plan already names such a layer
    ("unknown taxonomy class"), but the rig check named only
    a rigged JOINED piece (5292) -- a stale rig.json giving
    bare "hair" a bone, hair physics and puppet pins read as
    an unlabelled-but-rigged section, with nothing saying the
    rig itself rigs a piece that is not its own section or
    that regenerating strips it to unassigned.  Loop cycle
    5297: the layer plan itself now names it with this wording
    and red-labels it (it read "unknown taxonomy class (no
    label colour)" with label 0, the one surface where an
    unknown-only piece -- 24 of the 28 stored unknown records
    -- entered AE unmarked, while Rig.jsx/CEP/crop/contact
    all mark it red), record-level beside a missing file like
    a join.  Scene plates,
    aliases, known ``_inpainted`` twins and view-N labels of
    a known section stay clean, exactly as build_rig leaves
    them riggable."""
    name = rec.get("name")
    if not isinstance(name, str):
        return None
    if taxonomy.parse_layer_name(
            _section_name(name))["base"] is not None:
        return None
    return ("unknown section (combined/lookalike name, "
            "pixels unaccounted)")


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _reference_identity(name):
    """Taxonomy identity of a layer reference (taxonomy.py).

    Loop cycle 5250: parent / composite_order / rig references
    resolved by exact spelling only, so a reference written in
    another emitted spelling of the same section -- "Face" for
    face, "skirt" for bottomwear, "ears-l" for ear-l, bare
    "iris-l" for "iris-l (full circle)" -- read as naming a
    layer that was never emitted: the child shipped unparented
    in AE and the composite entry stacked by z instead, each
    with a false "not in the manifest" / "unknown layer"
    problem.  The resolver itself moved to taxonomy in cycle
    5254 so the other prototypes share it; the JSX importers
    mirror this name."""
    return taxonomy.reference_identity(name)


def _resolve_reference(ref, first_by_name):
    """(target, ambiguous) for a layer reference; see
    taxonomy.resolve_reference (exact spelling wins, a unique
    identity match resolves, several are ambiguous and never
    guessed)."""
    return taxonomy.resolve_reference(ref, first_by_name)


def manifest_shape_problem(manifest, require_bbox=False):
    """Why ``manifest`` cannot drive combine/restore/rig, or None.

    Loop cycle 5183: ae-check and the AE importers learned to
    refuse a wrong-shape manifest cleanly (cycles 5180-5182),
    but the Python operations the panel drives on the same
    folder -- combine, restore, rig -- still dereferenced it
    blindly: a list manifest, a string layers value, a layer
    with no file, a missing/string canvas all threw raw
    TypeError/KeyError/AttributeError (the CLI catches only
    OSError/ValueError, so the panel showed a traceback), and
    restore threw only AFTER writing the snapshot over
    manifest.json, leaving a half-restored folder.  This is
    the one shape contract those operations share: every field
    they dereference unconditionally (canvas size, layer
    name/file/z, composite_order, views labels, warnings /
    provenance containers they append to).  Fields with a
    designed fallback (pivot, parent, taxonomy) are ae-check's
    reported problems, not refusals here."""
    if not isinstance(manifest, dict):
        return (f"manifest is not a JSON object "
                f"(got {type(manifest).__name__})")
    canvas = manifest.get("canvas")
    if not (isinstance(canvas, dict)
            and all(_is_number(canvas.get(k))
                    and float(canvas[k]).is_integer()
                    and canvas[k] > 0
                    for k in ("width", "height"))):
        return "manifest has no usable canvas width/height"
    layers = manifest.get("layers")
    if not isinstance(layers, list) or any(
            not isinstance(r, dict) for r in layers):
        return "manifest layers is not a list of layer objects"
    for i, rec in enumerate(layers):
        if not isinstance(rec.get("name"), str) or not rec["name"]:
            return f"layer {i + 1} has no usable name {rec.get('name')!r}"
        if not isinstance(rec.get("file"), str) or not rec["file"]:
            return (f"layer {rec['name']!r} has no usable file "
                    f"{rec.get('file')!r}")
        if not _is_number(rec.get("z")):
            return (f"layer {rec['name']!r} has non-numeric z "
                    f"{rec.get('z')!r}")
        bbox = rec.get("bbox")
        # bbox None is legitimate (combine of empty layers ships
        # one), so only the rig -- which places joints from
        # bboxes -- requires it; a present-but-wrong bbox is a
        # refusal everywhere it would be dereferenced.
        if (bbox is None and require_bbox) or (
                bbox is not None and not (
                    isinstance(bbox, (list, tuple))
                    and len(bbox) == 4
                    and all(_is_number(v) for v in bbox))):
            return (f"layer {rec['name']!r} has unusable bbox "
                    f"{bbox!r}")
    composite = manifest.get("composite_order")
    if composite is not None and not (
            isinstance(composite, list)
            and all(isinstance(n, str) for n in composite)):
        return "manifest composite_order is not a list of layer names"
    views = manifest.get("views")
    if views is not None and not (
            isinstance(views, list)
            and all(isinstance(v, dict)
                    and isinstance(v.get("label"), str)
                    and v["label"] for v in views)):
        return "manifest views is not a list of view objects with labels"
    face_box = manifest.get("face_box")
    if face_box is not None and not (
            isinstance(face_box, (list, tuple))
            and len(face_box) == 4
            and all(_is_number(v) for v in face_box)):
        return f"manifest face_box is unusable {face_box!r}"
    if "warnings" in manifest \
            and not isinstance(manifest["warnings"], list):
        return "manifest warnings is not a list"
    if "provenance" in manifest \
            and not isinstance(manifest["provenance"], dict):
        return "manifest provenance is not an object"
    return None


def sheet_view_labels(manifest):
    """View labels of a multi-view sheet manifest, else [].

    Mirrors rig.sheet_view_labels (kept local so aeplan stays
    importable without rig's numpy): a sheet root holds several
    figures on one downscaled canvas with view-prefixed layer
    names; each view's own full-scale split lives in
    views/<label>/ with an unprefixed manifest."""
    views = manifest.get("views")
    if not isinstance(views, list):
        return []
    return [v["label"] for v in views
            if isinstance(v, dict)
            and isinstance(v.get("label"), str) and v["label"]]


def _sheet_problem(labels, on_disk=None):
    """The sheet-root import problem (loop cycle 5177).

    Rigging a sheet root was refused in cycle 5174, but importing
    one was not: ae-check on the stored sheet said "43 layer(s)
    planned, no problems" and the CEP panel's open-earlier-result
    flow built that comp -- three figures stacked on the root's
    downscaled overview canvas (268x188, vs 376x1360 for the
    front view alone), which is not a character anyone can rig
    or animate.  The importable/riggable copy of each figure is
    views/<label>/."""
    if on_disk is None:
        where = ", ".join(f"views/{label}" for label in labels)
    elif on_disk:
        where = ", ".join(f"views/{label}" for label in on_disk)
    else:
        where = ("no views/<label> folder with a manifest.json is "
                 "on disk -- the sheet is incomplete, re-split it")
    return (f"multi-view sheet result (views: {', '.join(labels)}): "
            "importing this folder stacks every figure on the "
            "sheet root's downscaled overview canvas, not one "
            f"character -- import a view's own folder instead: "
            f"{where}")


def plan_import(manifest, file_exists=lambda rel: True):
    """Plan an AE import of ``manifest``.

    ``file_exists(rel_path)`` checks a layer file relative to the
    result folder.  Returns {"layers": [...], "problems": [...]}.
    Planned layers are in back-to-front composite order (the order
    they stack in the comp); each carries name, ae_name (disambiguated
    when the manifest repeats a name), file, z, family, label, parent
    (an ae_name or None), pivot, enabled (False for layers outside
    the composite, e.g. ``_inpainted`` twins) and its own problems.
    A layer whose file is missing is NOT planned -- it is named in
    problems instead of being silently skipped.
    """
    records = manifest.get("layers") or []
    problems = []

    # Loop cycle 5182: ae-check is the diagnostic the importers
    # point at when they refuse a folder (cycle 5181), but fields
    # past layers still crashed it or read clean: a non-list
    # views/composite_order, a string composite_order iterated
    # character by character into false unknown-layer flags, and
    # non-string name/file/parent/taxonomy values died on
    # unhashable keys, os.path.join and .get().  Report each
    # wrong shape as the problem it is; never crash, never
    # silently plan around it.
    if "views" in manifest and not isinstance(manifest["views"], list):
        problems.append(
            "manifest views is not a list of view objects "
            "(multi-view sheet check skipped)")
    labels = sheet_view_labels(manifest)
    if labels:
        problems.append(_sheet_problem(labels))

    usable = []
    for i, rec in enumerate(records):
        name = rec.get("name")
        if not isinstance(name, str) or not name:
            problems.append(
                f"layer {i + 1} has no usable name {name!r} "
                "(not imported)")
            continue
        usable.append(rec)
    records = usable

    by_name = {}
    for rec in records:
        by_name.setdefault(rec.get("name"), []).append(rec)
    for name, dupes in by_name.items():
        if len(dupes) > 1:
            problems.append(
                f"duplicate layer name {name!r} x{len(dupes)}: AE "
                "names disambiguated with the layer id, parent "
                "references resolve to the first")
    seen_files = {}
    for rec in records:
        f = rec.get("file")
        if not isinstance(f, str):
            continue          # named as missing file below
        if f in seen_files:
            problems.append(
                f"layers {seen_files[f]!r} and {rec.get('name')!r} "
                f"share the same file {f!r}")
        else:
            seen_files[f] = rec.get("name")

    # AE names: first occurrence keeps the manifest name, later
    # duplicates get " [id]" so no part overwrites another.
    ae_name = {}
    used = set()
    for rec in records:
        name = rec.get("name")
        candidate = name
        if candidate in used:
            candidate = f"{name} [{rec.get('id') or 'dupe'}]"
            n = 2
            while candidate in used:
                candidate = f"{name} [{rec.get('id') or 'dupe'} {n}]"
                n += 1
        used.add(candidate)
        ae_name[id(rec)] = candidate
    first_ae_name = {}
    for rec in records:
        first_ae_name.setdefault(rec.get("name"), ae_name[id(rec)])

    planned = {}
    for rec in records:
        name = rec.get("name")
        own = []
        joined = _joined_problem(rec)
        if joined:
            # Record-level (mirror of 5280): named even when
            # the plate is missing, so no import report reads
            # a joined piece clean.
            own.append(joined)
        unknown = _unknown_problem(rec)
        if unknown:
            # Loop cycle 5297: same record-level rule for an
            # unknown section, red-labelled like a join below
            # instead of label 0 ("no label colour").
            own.append(unknown + " -- red-labelled, "
                       "not its own section")
        if not isinstance(rec.get("file"), str) \
                or not rec["file"] or not file_exists(rec["file"]):
            problems.append(
                f"missing file for layer {name!r}: {rec.get('file')!r} "
                "(not imported)")
            problems.extend(f"layer {name!r}: {p}" for p in own)
            continue
        pixels = rec.get("pixels")
        if pixels == 0:
            own.append("empty layer (0 px) shipped as a section")
        family = _family_of(rec)
        tax = rec.get("taxonomy")
        if tax is not None and not isinstance(tax, dict):
            own.append("taxonomy is not an object "
                       "(label colour from the layer name)")
        tax_problem = _taxonomy_problem(rec)
        if tax_problem:
            own.append(tax_problem)
        pivot = rec.get("pivot")
        if not (isinstance(pivot, (list, tuple)) and len(pivot) >= 2
                and all(isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        for v in pivot[:2])):
            own.append("no pivot (anchor left at layer origin)")
        z = rec.get("z")
        if not isinstance(z, (int, float)) or isinstance(z, bool):
            own.append(f"non-numeric z {z!r} (stacked by manifest order)")
            z = 0
        label = (PROBLEM_LABEL
                 if pixels == 0 or joined or unknown
                 else FAMILY_LABELS.get(family, UNKNOWN_LABEL))
        planned[id(rec)] = {
            "name": name,
            "ae_name": ae_name[id(rec)],
            "file": rec["file"],
            "z": z,
            "family": family,
            "label": label,
            "parent": None,          # resolved below
            "parent_name": rec.get("parent"),
            "pivot": rec.get("pivot"),
            "enabled": rec.get("in_composite", True) is not False,
            "problems": own,
        }
        for p in own:
            problems.append(f"layer {name!r}: {p}")

    # Parents: resolve to the first planned layer of that name; a
    # missing/unplanned/self/cyclic parent is reported and dropped,
    # never silently ignored.
    planned_by_ae = {p["ae_name"]: p for p in planned.values()}
    for rec in records:
        entry = planned.get(id(rec))
        if entry is None:
            continue
        parent = rec.get("parent")
        if not parent:
            continue
        if not isinstance(parent, str):
            problems.append(
                f"layer {entry['name']!r}: parent {parent!r} is "
                "not a layer name (left unparented)")
            entry["problems"].append(
                f"parent {parent!r} is not a layer name")
            continue
        target, ambiguous = _resolve_reference(parent,
                                               first_ae_name)
        if ambiguous:
            problems.append(
                f"layer {entry['name']!r}: parent {parent!r} "
                "matches multiple layers under different "
                "spellings (left unparented)")
            entry["problems"].append(
                f"parent {parent!r} matches multiple layers")
            continue
        if target is None or target not in planned_by_ae:
            why = ("is not in the manifest" if target is None
                   else "was not imported (missing file)")
            problems.append(
                f"layer {entry['name']!r}: parent {parent!r} {why} "
                "(left unparented)")
            entry["problems"].append(f"parent {parent!r} {why}")
            continue
        if target == entry["ae_name"]:
            problems.append(
                f"layer {entry['name']!r}: parent is itself "
                "(left unparented)")
            entry["problems"].append("parent is itself")
            continue
        entry["parent"] = target
    for entry in planned.values():
        seen, cur = set(), entry
        while cur is not None and cur["parent"]:
            if cur["parent"] in seen:
                problems.append(
                    f"layer {entry['name']!r}: cyclic parent chain "
                    f"via {cur['parent']!r} (left unparented)")
                entry["problems"].append("cyclic parent chain")
                entry["parent"] = None
                break
            seen.add(cur["ae_name"])
            cur = planned_by_ae.get(cur["parent"])

    # Stack order: composite_order when the manifest carries it
    # (back-to-front), then any remaining planned layers by z.
    order = []
    composite = manifest.get("composite_order")
    if composite is not None and not isinstance(composite, list):
        problems.append(
            "composite_order is not a list of layer names "
            "(stacked by z instead)")
        composite = []
    placed = set()
    for name in composite or []:
        target, ambiguous = (_resolve_reference(name,
                                                first_ae_name)
                             if isinstance(name, str)
                             else (None, False))
        if ambiguous:
            problems.append(
                "composite_order names ambiguous layer "
                f"{name!r} (matches multiple layers under "
                "different spellings)")
        elif target is None:
            problems.append(
                f"composite_order names unknown layer {name!r}")
        elif target in planned_by_ae and target not in placed:
            order.append(planned_by_ae[target])
            placed.add(target)
    rest = [p for p in planned.values() if p["ae_name"] not in placed]
    rest.sort(key=lambda p: p["z"])
    order.extend(rest)
    for entry in order:
        entry.pop("parent_name", None)
    return {"layers": order, "problems": problems}


def format_report(plan, manifest_layers=None):
    """Human-readable import report (CLI + comp comment text)."""
    lines = [f"AMVCharSplit AE import: {len(plan['layers'])} layer(s) "
             "planned"]
    if manifest_layers is not None:
        lines[0] += f" of {manifest_layers} in the manifest"
    if plan["problems"]:
        lines.append(f"{len(plan['problems'])} problem(s):")
        lines.extend(f"  - {p}" for p in plan["problems"])
    else:
        lines.append("no problems: every layer imports as named")
    return "\n".join(lines)


def layer_file_problems(result_dir, manifest, canvas_size):
    """Problems with the layer files themselves (loop cycle 5184).

    plan_import only checks a layer file EXISTS, so ae-check
    called a folder clean when a layer PNG was corrupt text, a
    5x5 thumbnail on a 10x10 canvas, a directory sitting where
    the PNG should be, or a flattened RGB export with no alpha
    (proven on a fixture: 4 layers planned, no problems, rc 0).
    In AE the corrupt/directory files throw out of importFile
    mid-build -- after earlier layers imported and the undo
    group opened -- the wrong-size layer lands misaligned
    (layers are full-canvas plates; the pivot anchor assumes
    it), and the alpha-less layer is an opaque slab over the
    character.  Inspect every existing layer file: regular
    file, decodable image, canvas-sized, carrying alpha.
    Missing files are plan_import's problem, not repeated here;
    a file shared by several layers is inspected once.  Cycle
    5186: shared with restore/combine preflight in split.py --
    restore only checked snapshot layer files EXIST, so a
    corrupt/wrong-size/alpha-less plate passed, the manifest
    was overwritten, and the refresh half-failed (QA verdict
    "unknown", previews stale) instead of refusing cleanly;
    combine loaded constituents with no alpha check, so a
    flattened RGB plate merged as a full-canvas opaque slab,
    and a corrupt constituent threw an unnamed PIL error."""
    by_file = {}
    for rec in manifest.get("layers") or []:
        f = rec.get("file")
        if isinstance(f, str) and f and os.path.exists(
                os.path.join(result_dir, f)):
            by_file.setdefault(f, []).append(rec.get("name"))
    if not by_file:
        return []
    try:
        from PIL import Image
    except Exception as e:  # pragma: no cover - Pillow is a dep
        return [f"could not verify layer files (Pillow "
                f"unavailable: {e}); ae-check cannot call this "
                f"folder importable"]
    problems = []
    for f, names in by_file.items():
        who = ", ".join(repr(n) for n in names)
        path = os.path.join(result_dir, f)
        if not os.path.isfile(path):
            problems.append(
                f"layer {who} file {f!r} is not a regular file "
                f"(a folder sits where its PNG should be); the "
                f"AE import would fail on it -- re-split, or "
                f"restore the original result folder")
            continue
        try:
            with Image.open(path) as im:
                size, mode = im.size, im.mode
                has_alpha = mode in ("RGBA", "LA", "PA") or \
                    "transparency" in im.info
                im.load()   # header alone passes a truncated PNG
        except Exception as e:
            problems.append(
                f"layer {who} file {f!r} is unreadable as an "
                f"image ({e}); a corrupt or truncated copy -- "
                f"the AE import would throw on it mid-build, "
                f"after earlier layers imported -- re-split, or "
                f"restore the original result folder")
            continue
        if canvas_size is not None and size != canvas_size:
            problems.append(
                f"layer {who} file {f!r} is {size[0]}x{size[1]}, "
                f"not the {canvas_size[0]}x{canvas_size[1]} "
                f"canvas; layers are full-canvas plates, so "
                f"imported at that size it lands misaligned "
                f"under its pivot anchor -- re-split, or "
                f"restore the original result folder")
        if not has_alpha:
            problems.append(
                f"layer {who} file {f!r} has no alpha channel "
                f"(mode {mode}); imported it is an opaque slab "
                f"over the character, not a cut-out section -- "
                f"re-split, or restore the original result "
                f"folder")
    return problems


def check_result_dir(result_dir):
    """(report_text, problem_count) for a split result folder."""
    with open(os.path.join(result_dir, "manifest.json"),
              encoding="utf-8") as fh:
        manifest = json.load(fh)
    if not isinstance(manifest, dict):
        # Loop cycle 5180: a manifest.json that parses but is not
        # an object (truncated/hand-edited/wrong file) crashed
        # ae-check with AttributeError -- the diagnostic the user
        # runs BECAUSE an import looks broken.  Name it as the
        # usage error it is; the CLI turns it into a clean rc 2.
        raise ValueError(
            f"manifest.json in {result_dir} is not a JSON object "
            f"(got {type(manifest).__name__}); it is not a split "
            "result manifest -- re-split, or restore the original "
            "manifest")
    layers = manifest.get("layers")
    if not isinstance(layers, list) or any(
            not isinstance(r, dict) for r in layers):
        # Same crash class one level down: an object manifest
        # whose layers is a string / list of strings reached
        # plan_import and died on r.get() (loop cycle 5180).
        raise ValueError(
            f"manifest.json in {result_dir} has a layers value "
            "that is not a list of layer objects; it is not a "
            "split result manifest -- re-split, or restore the "
            "original manifest")
    plan = plan_import(
        manifest,
        file_exists=lambda rel: os.path.exists(
            os.path.join(result_dir, rel)))
    canvas = manifest.get("canvas")
    # Integer size, matching manifest_shape_problem (cycle
    # 5183): a fractional canvas passed this check and the JSX
    # validators, then addComp received 10.5 after every layer
    # file was already imported.
    canvas_ok = isinstance(canvas, dict) and all(
        _is_number(canvas.get(k))
        and float(canvas[k]).is_integer() and canvas[k] > 0
        for k in ("width", "height"))
    if not canvas_ok:
        # The importers refuse this folder before importing
        # anything (cycle 5181); ae-check must not call it clean
        # or the user is sent in a circle.  The layers still
        # plan, so this is a reported problem, not a refusal.
        plan["problems"].insert(
            0, "manifest.json has no usable canvas width/height: "
            "the AE importers refuse this folder before importing "
            "anything (re-split, or restore the original manifest)")
    labels = sheet_view_labels(manifest)
    if labels:
        # Name only the view folders actually on disk (mirrors
        # the rig refusal's guidance, cycle 5174): pointing the
        # user at a views/<label> that was never written, or was
        # swept after a failed per-view split, sends them to a
        # folder that cannot be imported either.
        on_disk = [label for label in labels if os.path.exists(
            os.path.join(result_dir, "views", label,
                         "manifest.json"))]
        plan["problems"] = [
            _sheet_problem(labels, on_disk)
            if p.startswith("multi-view sheet result") else p
            for p in plan["problems"]]
    plan["problems"].extend(layer_file_problems(
        result_dir, manifest,
        (int(canvas["width"]), int(canvas["height"]))
        if canvas_ok else None))
    rig_path = os.path.join(result_dir, "rig.json")
    rig = None
    if os.path.exists(rig_path):
        try:
            with open(rig_path, encoding="utf-8") as fh:
                rig = json.load(fh)
        except (OSError, ValueError) as e:
            rig = None
            plan["problems"].append(
                f"rig.json is unreadable ({e}); the AE rig "
                "builder cannot import it -- regenerate it with "
                "the rig command, or delete it")
        if rig is not None and (not isinstance(rig, dict) or any(
                k in rig and not isinstance(rig[k], list)
                for k in ("parts", "pins", "unassigned"))
                or (isinstance(rig, dict) and (
                    any(not isinstance(p, dict)
                        or not isinstance(p.get("layer"), str)
                        for k in ("parts", "pins")
                        for p in rig.get(k) or []
                        if isinstance(rig.get(k), list))
                    or any(not isinstance(n, str)
                           for n in rig.get("unassigned") or []
                           if isinstance(rig.get("unassigned"),
                                         list))))):
            # Valid JSON, wrong shape: rig.get() used to crash
            # (list rig) or iterate a string unassigned list
            # character by character into false stale flags.
            plan["problems"].append(
                "rig.json is unreadable (not a rig object with "
                "parts/pins/unassigned lists); the AE rig builder "
                "cannot import it -- regenerate it with the rig "
                "command, or delete it")
            rig = None
    if rig is not None:
        # Loop cycle 5165: rig.json is a snapshot of the layer set
        # at generation time.  Combining layers (or re-splitting
        # into the same folder) used to leave it naming removed
        # layers -- whose PNGs still exist, so the AE rig builder
        # silently imported the pre-combine character and never
        # saw the merged layer -- while ae-check said nothing.
        # build_rig emits one part per manifest layer, so any
        # divergence between rig parts/pins/unassigned and the
        # manifest means the rig is stale: regenerate it.
        manifest_names = [r["name"]
                          for r in manifest.get("layers") or []
                          if isinstance(r.get("name"), str)]
        manifest_set = set(manifest_names)
        # Rig references resolve like parent/composite ones
        # (cycle 5250): a rig naming "skirt" for a shipped
        # bottomwear is the same section, not a stale rig.
        first_by_name = {}
        for name in manifest_names:
            first_by_name.setdefault(name, name)

        def _rig_name(name):
            if not isinstance(name, str):
                return name
            target, _amb = _resolve_reference(name,
                                              first_by_name)
            return target if target is not None else name

        rig_part_names = [_rig_name(p.get("layer"))
                          for p in rig.get("parts") or []
                          if isinstance(p, dict)]
        stale = {}
        for where, names in (
                ("parts", rig_part_names),
                ("pins", [_rig_name(p.get("layer"))
                          for p in rig.get("pins") or []
                          if isinstance(p, dict)]),
                ("unassigned", [_rig_name(n) for n in
                                rig.get("unassigned") or []])):
            for name in names:
                if name not in manifest_set:
                    stale.setdefault(name, []).append(where)
        for name in sorted(stale, key=str):
            plan["problems"].append(
                f"rig.json is stale: {name!r} appears in rig "
                f"{'/'.join(stale[name])} but is not a manifest "
                "layer (the layer set changed after the rig was "
                "generated; regenerate with the rig command)")
        for name in manifest_names:
            if name not in rig_part_names:
                plan["problems"].append(
                    f"rig.json is stale: manifest layer {name!r} "
                    "has no rig part (the rig predates it; "
                    "regenerate with the rig command)")
        for name in rig.get("unassigned") or []:
            if _rig_name(name) in manifest_set:
                plan["problems"].append(
                    f"rig part {name!r} is unassigned (no bone; "
                    "it will float or ride the fallback parent)")
        # Loop cycle 5292: the layer plan names a joined piece
        # (5281) and build_rig leaves it boneless/unassigned
        # (5279), but a rig.json written before 5279 still gives
        # it a bone, hair physics and puppet pins -- and this
        # check, like Rig.jsx, verified only that the rig's
        # layer SET matches the manifest, so the joined piece
        # rigged as one section with nothing said about the rig
        # itself.  Name any rigging a joined layer carries;
        # regenerating strips it to unassigned.
        joined_by_name = {}
        unknown_by_name = {}
        for rec in manifest.get("layers") or []:
            if isinstance(rec, dict) \
                    and isinstance(rec.get("name"), str):
                why = _joined_problem(rec)
                if why:
                    joined_by_name.setdefault(rec["name"], why)
                else:
                    # Loop cycle 5295: an unknown section that
                    # is also joined is already named above as
                    # joined; an unknown-only layer rigged by a
                    # stale rig was named nowhere as rigged.
                    why = _unknown_problem(rec)
                    if why:
                        unknown_by_name.setdefault(
                            rec["name"], why)
        rigged_joined = {}
        rigged_unknown = {}
        for part in rig.get("parts") or []:
            if not isinstance(part, dict):
                continue
            name = _rig_name(part.get("layer"))
            if name in joined_by_name:
                feats = rigged_joined.setdefault(name, [])
            elif name in unknown_by_name:
                feats = rigged_unknown.setdefault(name, [])
            else:
                continue
            if part.get("bone"):
                feats.append(f"bone {part['bone']}")
            if part.get("physics") or part.get("rotation_expr"):
                feats.append("hair physics")
        for pin_spec in rig.get("pins") or []:
            if not isinstance(pin_spec, dict) \
                    or not pin_spec.get("pins"):
                continue
            name = _rig_name(pin_spec.get("layer"))
            if name in joined_by_name:
                feats = rigged_joined.setdefault(name, [])
            elif name in unknown_by_name:
                feats = rigged_unknown.setdefault(name, [])
            else:
                continue
            if "puppet pins" not in feats:
                feats.append("puppet pins")
        for name in sorted(rigged_joined, key=str):
            feats = rigged_joined[name]
            if not feats:
                continue
            plan["problems"].append(
                f"rig.json rigs joined layer {name!r} "
                f"({', '.join(feats)}): "
                f"{joined_by_name[name]} (regenerate with the "
                "rig command; a joined piece gets no bone, "
                "physics or pins)")
        for name in sorted(rigged_unknown, key=str):
            feats = rigged_unknown[name]
            if not feats:
                continue
            plan["problems"].append(
                f"rig.json rigs unknown layer {name!r} "
                f"({', '.join(feats)}): "
                f"{unknown_by_name[name]} (regenerate with "
                "the rig command; an unknown section gets "
                "no bone, physics or pins)")
    return format_report(plan, len(manifest.get("layers") or [])), \
        len(plan["problems"])
