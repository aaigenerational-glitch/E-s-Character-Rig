"""Stored-output diff tool (audit A14).

Scores have repeatedly moved because a layer disappeared, a ruler
changed, or a rename looked like a drop plus an add -- and the claim
was made from the headline number alone.  ``diff_outputs`` compares
two result folders layer by layer: added / dropped / probable-renamed
layers, pixel / component / bbox / parent / pivot / z changes, QA
verdict and flag changes, and header (source, canvas, HEAD, settings,
warnings) changes.  When the fail-flag count improves while layers
were dropped, the report says so in as many words: that is the
improvement-by-omission pattern John's standard forbids claiming.

``python -m amvcharsplit diff <old_dir> <new_dir> [--json]
[--crops out.png]`` prints the report; ``--crops`` also writes a
contact sheet of bbox crops for every added/dropped/changed layer
(old on the left, new on the right) so the diff is judged by eye,
not by counts.  Nothing is modified in either result folder.

Loop cycle 5190: this is the tool a re-split is judged with, but it
compared manifests only -- a present-but-unusable plate (corrupt,
wrong-size thumbnail, alpha-less flattened export, folder where the
PNG should be) diffed as "no differences" and rendered in the crop
sheet as a normal crop, the shapes ae-check (5184), strict QA
(5188) and the crop QA sheet (5189) already refuse to judge.
Unusable plates are now named problems and labelled cells, never
rendered as evidence; wrong-shape manifest/qa fields are named
problems instead of crashing the diff or silently reading as zero
layers / zero flags.

Loop cycle 5244: rename pairing was pixel/bbox identity only, so a
section that changed spelling AND pixels in a re-split (pre-A11
``Hair strand 01`` -> ``hair strand 01``, ``skirt`` ->
``bottomwear``, ``ears-l`` -> ``ear-l``) read as dropped + added,
fired the omission warning on an improving score, and its pixel
movement was never compared.  Dropped/added layers sharing a
taxonomy identity now pair as certain renames (1-to-1 only) and
are compared field by field under the new name; the pixel/bbox
heuristic remains for unknown names.

Loop cycle 5278: that last clause became the hole once strict QA
gate 10 learned to fail unknown/combined sections (5276) -- the
diff itself never named one.  A re-split joining front+back hair
into ``front hair combined`` at one constituent's pixel count and
bbox paired as a probable rename of that constituent (suppressing
the omission warning on an improving score), a same-name layer
gaining ``combined_from`` read as unchanged (the field was never
compared), and an added combined layer beside a falling flag
count drew no warning at all: improvement by joining, the mirror
of improvement by omission.  Unknown/joined sections (gate 10's
own test: name resolves to no taxonomy class past a ``view N``
label, or a recorded multi-constituent combine / kind
``combined`` without a single constituent) are now named problems
per side, never pair as renames in either direction, and a
section problem the new side gained fires the omission warning
whenever the flag count fell.  A single-constituent combine is a
rename and stays clean, as in gate 10.  Naming is record-level
(the diff compares manifests, it does not judge pixels), so an
unknown layer whose plate is also unusable is named for both --
unlike the pixel judges, where the plate problem stands alone.
"""
import json
import os

from .taxonomy import parse_layer_name


def _load(result_dir, side=""):
    out = {"dir": result_dir, "problems": []}
    prefix = f"{side}: " if side else ""
    for key, fname in (("manifest", "manifest.json"), ("qa", "qa.json")):
        path = os.path.join(result_dir, fname)
        try:
            with open(path) as f:
                out[key] = json.load(f)
        except (OSError, ValueError) as e:
            out[key] = None
            out["problems"].append(f"{prefix}{fname} unreadable: {e}")
            continue
        if not isinstance(out[key], dict):
            # Parses but is not an object: .get() crashed on a
            # non-empty list, and an empty list silently diffed as
            # an empty result (mirror of crop-sheet, cycle 5189).
            out["problems"].append(
                f"{prefix}{fname} is not a JSON object (got "
                f"{type(out[key]).__name__}); it is not a split "
                f"result {key} -- re-split, or restore the "
                f"original {fname}")
            out[key] = None
    return out


def _canvas_size(manifest):
    """(width, height) positive ints from either canvas shape."""
    canvas = (manifest or {}).get("canvas")
    if isinstance(canvas, dict):
        vals = [canvas.get("width"), canvas.get("height")]
    elif isinstance(canvas, (list, tuple)) and len(canvas) == 2:
        vals = list(canvas)
    else:
        return None
    if all(isinstance(v, (int, float)) and not isinstance(v, bool)
           and float(v).is_integer() and v > 0 for v in vals):
        return (int(vals[0]), int(vals[1]))
    return None


def _plate_problems(result_dir, manifest, side):
    """Present-but-unusable layer plates, via ae-check's inspection.

    Missing files are not repeated here: a manifest-only folder is
    a legitimate diff input, and the crop sheet labels the cell.
    """
    if not manifest:
        return []
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        return []
    from .aeplan import layer_file_problems
    clean = {"layers": [r for r in layers if isinstance(r, dict)]}
    return [f"{side}: {p}" for p in layer_file_problems(
        result_dir, clean, _canvas_size(manifest))]


def _layers_by_name(manifest, problems=None, side=""):
    """name -> [records]; duplicates keep all records, never overwrite.

    Wrong shapes are named problems, not silently zero layers: a
    string ``layers`` iterated character by character and diffed
    as an empty result, and a list layer name crashed on hashing.
    """
    by_name = {}
    if manifest is None:
        return by_name
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        if problems is not None:
            problems.append(
                f"{side}: manifest layers is not a list (got "
                f"{type(layers).__name__}); no layers can be "
                f"compared from this side")
        return by_name
    for i, rec in enumerate(layers):
        if not isinstance(rec, dict) or not isinstance(
                rec.get("name"), str) or not rec["name"]:
            if problems is not None:
                problems.append(
                    f"{side}: manifest layer #{i} has no usable "
                    f"name; it cannot be compared")
            continue
        by_name.setdefault(rec["name"], []).append(rec)
    return by_name


def _qa_layers(qa, problems=None, side=""):
    if qa is None:
        return {}
    layers = qa.get("layers")
    if layers is None:
        return {}
    if not isinstance(layers, dict):
        if problems is not None:
            problems.append(
                f"{side}: qa.json layers is not an object (got "
                f"{type(layers).__name__}); per-layer QA changes "
                f"cannot be compared from this side")
        return {}
    return layers


def _flag_set(qa, manifest, key, problems=None, side=""):
    flags = (qa or {}).get(key)
    if flags is None:
        flags = (manifest or {}).get("qa_" + key)
    if flags is None:
        return []
    if not isinstance(flags, list):
        # A string flag list silently read as zero flags -- a
        # broken QA file looking like a clean score.
        if problems is not None:
            problems.append(
                f"{side}: {key} is not a list (got "
                f"{type(flags).__name__}); its flags cannot be "
                f"compared")
        return []
    bad = [f for f in flags if not isinstance(f, str)]
    if bad and problems is not None:
        problems.append(
            f"{side}: {key} holds {len(bad)} non-string "
            f"entr{'y' if len(bad) == 1 else 'ies'}; only the "
            f"string flags are compared")
    return [f for f in flags if isinstance(f, str)]


def _str_list(value, problems, side, field):
    """Manifest warnings: a string iterated into single characters."""
    if value is None:
        return []
    if not isinstance(value, list):
        problems.append(
            f"{side}: manifest {field} is not a list (got "
            f"{type(value).__name__}); it cannot be compared")
        return []
    bad = [w for w in value if not isinstance(w, str)]
    if bad:
        problems.append(
            f"{side}: manifest {field} holds {len(bad)} non-string "
            f"entr{'y' if len(bad) == 1 else 'ies'}; only the "
            f"string entries are compared")
    return [w for w in value if isinstance(w, str)]


def _dict_field(manifest, field, problems, side):
    value = manifest.get(field)
    if value is None:
        return {}
    if not isinstance(value, dict):
        problems.append(
            f"{side}: manifest {field} is not an object (got "
            f"{type(value).__name__}); it cannot be compared")
        return {}
    return value


def _identity(name):
    """Taxonomy identity of a layer name, or None when unknown.

    Two spellings of one section -- pre-A11 ``Hair strand 01`` vs
    ``hair strand 01``, ``skirt`` vs ``bottomwear``, ``ears-l`` vs
    ``ear-l``, ``topwear piece 01`` vs ``topwear 01``, bare
    ``iris-l`` vs ``iris-l (full circle)`` -- share an identity:
    same view, canonical base, side, piece number and inpainted
    flag.  The full-circle suffix is completeness of the same
    section, not a different section, so it is not part of the
    identity; the inpainted flag is (a completion twin is not the
    cutout).  Unknown names have no identity and never pair this
    way -- a lookalike stays a drop plus an add.
    """
    if not isinstance(name, str):
        return None
    parsed = parse_layer_name(name)
    if parsed["base"] is None:
        return None
    return (parsed["view"], parsed["base"], parsed["side"],
            parsed["piece"], parsed["inpainted"])


def _section_problem(rec):
    """Why a layer record is not its own section, or None.

    Strict QA gate 10's test (cycle 5276), mirrored so the diff a
    re-split is judged with cannot call a joined piece a rename or
    unchanged: the name resolves to no taxonomy class (retrying
    past a ``view N`` sheet label, as gate 10 does), or the record
    is a combine of several constituents / kind ``combined``
    without a single constituent.  A single-constituent combine
    is a rename, not a join, and stays clean.
    """
    name = rec.get("name")
    parsed = parse_layer_name(name) if isinstance(name, str) \
        else {"base": None}
    if parsed["base"] is None and isinstance(name, str):
        parts = name.split(" ", 2)
        if len(parts) == 3 and parts[0].lower() == "view" \
                and parts[1].isdigit():
            retry = parse_layer_name(parts[2])
            if retry["base"] is not None:
                parsed = retry
    constituents = rec.get("combined_from")
    joined = (isinstance(constituents, list)
              and len({repr(c) for c in constituents}) > 1) \
        or (rec.get("kind") == "combined"
            and not (isinstance(constituents, list)
                     and len(constituents) == 1))
    why = []
    if parsed["base"] is None:
        why.append("unknown section (combined/lookalike name, "
                   "pixels unaccounted)")
    if joined:
        src = (f" of {constituents}"
               if isinstance(constituents, list) and constituents
               else "")
        why.append(f"combined layer{src} -- a joined piece, "
                   f"not its own section")
    return "; ".join(why) or None


def _section_problems(layers_by_name):
    """{(name, why)} for one side, deduped, manifest order kept
    by the caller's sorted() where it matters."""
    found = {}
    for name, recs in layers_by_name.items():
        for rec in recs:
            why = _section_problem(rec)
            if why:
                found.setdefault((name, why), None)
    return found


def _layer_changes(old_rec, new_rec, old_qa, new_qa):
    changes = {}
    for field in ("pixels", "bbox", "parent", "pivot", "z", "kind",
                  "combined_from", "in_composite", "file"):
        if old_rec.get(field) != new_rec.get(field):
            # A parent that only changed spelling (``Hair strand
            # 01`` -> ``hair strand 01``) is the same parent, not a
            # reparenting.
            if field == "parent":
                old_id = _identity(old_rec.get(field))
                if old_id is not None and \
                        old_id == _identity(new_rec.get(field)):
                    continue
            changes[field] = [old_rec.get(field), new_rec.get(field)]
    for field in ("components", "detached_fraction",
                  "detached_components"):
        ov, nv = old_qa.get(field), new_qa.get(field)
        if ov is not None and nv is not None and ov != nv:
            changes[field] = [ov, nv]
    return changes


def diff_outputs(old_dir, new_dir):
    old, new = _load(old_dir, "old"), _load(new_dir, "new")
    om, nm = old["manifest"] or {}, new["manifest"] or {}
    oq, nq = old["qa"] or {}, new["qa"] or {}
    problems = old["problems"] + new["problems"]
    old_layers = _layers_by_name(old["manifest"], problems, "old")
    new_layers = _layers_by_name(new["manifest"], problems, "new")
    old_qa_layers = _qa_layers(old["qa"], problems, "old")
    new_qa_layers = _qa_layers(new["qa"], problems, "new")
    problems += _plate_problems(old_dir, old["manifest"], "old")
    problems += _plate_problems(new_dir, new["manifest"], "new")
    # Unknown/joined sections are named per side (cycle 5278):
    # gate 10 fails them, so a diff that stayed silent let a
    # joined piece pass as a rename or an unchanged layer.
    old_sections = _section_problems(old_layers)
    new_sections = _section_problems(new_layers)
    for side, sections in (("old", old_sections),
                           ("new", new_sections)):
        for name, why in sorted(sections):
            problems.append(f"{side}: {name!r}: {why}")
    gained_sections = sorted(set(new_sections) - set(old_sections))

    def _is_section_problem(layers_by_name, name):
        return any(_section_problem(rec)
                   for rec in layers_by_name[name])

    dropped = sorted(set(old_layers) - set(new_layers))
    added = sorted(set(new_layers) - set(old_layers))

    # Renames, certain first: a dropped and an added layer with the
    # same taxonomy identity are one section under two spellings
    # (cycle 5244).  The pixel/bbox heuristic below only ever paired
    # a rename whose pixels AND bbox were identical, so a re-split
    # that also moved pixels -- the normal case -- read every
    # spelling change as a disappearance plus a new piece, fired
    # the omission warning on a score improvement, and hid the
    # section's pixel change entirely.  Stored manifests carry
    # 1,110 capitalised pre-A11 layers and 11 identities under two
    # spellings (492 manifests), so this is the common diff, not an
    # edge.  Pairing is 1-to-1 only: two dropped or two added
    # layers sharing an identity are ambiguous and stay unpaired.
    renames = []
    dropped_by_id, added_by_id = {}, {}
    for name in dropped:
        ident = _identity(name)
        if ident is not None:
            dropped_by_id.setdefault(ident, []).append(name)
    for name in added:
        ident = _identity(name)
        if ident is not None:
            added_by_id.setdefault(ident, []).append(name)
    for ident in sorted(set(dropped_by_id) & set(added_by_id),
                        key=lambda i: dropped_by_id[i][0]):
        if len(dropped_by_id[ident]) != 1 \
                or len(added_by_id[ident]) != 1:
            continue
        d, a = dropped_by_id[ident][0], added_by_id[ident][0]
        if _is_section_problem(old_layers, d) \
                or _is_section_problem(new_layers, a):
            # A joined piece under a known spelling is not the
            # same section renamed (cycle 5278); it stays a drop
            # plus an add so the omission guard can see it.
            continue
        renames.append({"from": d, "to": a, "basis": "taxonomy",
                        "pixels": new_layers[a][0].get("pixels")})
        dropped.remove(d)
        added.remove(a)

    # Probable renames for what is left: a dropped and an added
    # layer with identical pixel count and bbox.  Reported as
    # candidates, and removed from added/dropped so a pure rename
    # does not read as a disappearance plus a new piece.
    for d in list(dropped):
        if _is_section_problem(old_layers, d):
            continue
        drec = old_layers[d][0]
        for a in list(added):
            if _is_section_problem(new_layers, a):
                continue
            arec = new_layers[a][0]
            if (drec.get("pixels") is not None
                    and drec.get("pixels") == arec.get("pixels")
                    and drec.get("bbox") == arec.get("bbox")):
                renames.append({"from": d, "to": a,
                                "basis": "pixels+bbox",
                                "pixels": drec.get("pixels")})
                dropped.remove(d)
                added.remove(a)
                break
    renames.sort(key=lambda r: r["from"])

    changed, unchanged = {}, []
    # Exact-name pairs, plus renamed pairs under their new name so
    # a renamed section's pixel/bbox/QA movement is compared, not
    # hidden behind the rename record.
    pairs = [(name, name)
             for name in sorted(set(old_layers) & set(new_layers))]
    pairs += [(r["from"], r["to"]) for r in renames]
    for old_name, name in pairs:
        o_recs, n_recs = old_layers[old_name], new_layers[name]
        if len(o_recs) != len(n_recs):
            changed[name] = {"count": [len(o_recs), len(n_recs)]}
            continue
        qa_recs = []
        for side, qa_layers, qa_name in (
                ("old", old_qa_layers, old_name),
                ("new", new_qa_layers, name)):
            rec = qa_layers.get(qa_name)
            if rec is not None and not isinstance(rec, dict):
                problems.append(
                    f"{side}: qa.json layer {qa_name!r} is not an "
                    f"object; its QA changes cannot be compared")
                rec = None
            qa_recs.append(rec or {})
        changes = _layer_changes(o_recs[0], n_recs[0], *qa_recs)
        if old_name != name:
            # The file path follows the layer name; a path that only
            # tracks the rename is not a move.
            old_file, new_file = changes.get("file", (None, None))
            if old_file is not None and isinstance(old_file, str) \
                    and isinstance(new_file, str) \
                    and os.path.splitext(
                        os.path.basename(old_file))[0] == old_name \
                    and os.path.splitext(
                        os.path.basename(new_file))[0] == name:
                del changes["file"]
        if changes:
            changed[name] = changes
        elif old_name == name:
            unchanged.append(name)

    old_fail = _flag_set(oq, om, "fail_flags", problems, "old")
    new_fail = _flag_set(nq, nm, "fail_flags", problems, "new")
    old_flags = _flag_set(oq, om, "flags", problems, "old")
    new_flags = _flag_set(nq, nm, "flags", problems, "new")

    def _source(manifest, side):
        src = manifest.get("source")
        if src is None:
            return ""
        if not isinstance(src, str):
            problems.append(
                f"{side}: manifest source is not a string (got "
                f"{type(src).__name__}); it cannot be compared")
            return ""
        return os.path.basename(src)

    header = {}
    for field, ov, nv in (
            ("source", _source(om, "old"), _source(nm, "new")),
            ("canvas", om.get("canvas"), nm.get("canvas")),
            ("git_head",
             _dict_field(om, "git", problems, "old").get("head"),
             _dict_field(nm, "git", problems, "new").get("head")),
            ("tool_version", om.get("tool_version") or om.get("version"),
             nm.get("tool_version") or nm.get("version"))):
        if ov != nv:
            header[field] = [ov, nv]
    o_set = _dict_field(om, "settings", problems, "old")
    n_set = _dict_field(nm, "settings", problems, "new")
    setting_changes = {k: [o_set.get(k), n_set.get(k)]
                       for k in sorted(set(o_set) | set(n_set))
                       if o_set.get(k) != n_set.get(k)}
    if setting_changes:
        header["settings"] = setting_changes
    o_warn = _str_list(om.get("warnings"), problems, "old", "warnings")
    n_warn = _str_list(nm.get("warnings"), problems, "new", "warnings")

    diff = {
        "old_dir": old_dir, "new_dir": new_dir,
        "problems": problems,
        "header_changes": header,
        "layers": {
            "old_count": sum(len(v) for v in old_layers.values()),
            "new_count": sum(len(v) for v in new_layers.values()),
            "added": added, "dropped": dropped, "renames": renames,
            "changed": changed, "unchanged": unchanged,
        },
        "qa": {
            "old_verdict": oq.get("verdict") or om.get("qa_verdict"),
            "new_verdict": nq.get("verdict") or nm.get("qa_verdict"),
            "fail_flags": {"old": len(old_fail), "new": len(new_fail),
                           "added": sorted(set(new_fail) - set(old_fail)),
                           "removed": sorted(set(old_fail) - set(new_fail))},
            "flags": {"old": len(old_flags), "new": len(new_flags),
                      "added": sorted(set(new_flags) - set(old_flags)),
                      "removed": sorted(set(old_flags) - set(new_flags))},
        },
        "warnings": {
            "added": [w for w in n_warn if w not in o_warn],
            "removed": [w for w in o_warn if w not in n_warn],
        },
    }
    # The omission guard: a better score bought by dropping pieces
    # -- or by joining them into an unknown/combined section the
    # new side gained (cycle 5278) -- is not an improvement until
    # every drop and join is explained.
    diff["gained_section_problems"] = [
        {"name": name, "why": why} for name, why in gained_sections]
    diff["omission_warning"] = bool(
        (dropped or gained_sections)
        and len(new_fail) < len(old_fail))
    return diff


def format_diff(diff):
    layers, qa = diff["layers"], diff["qa"]
    lines = [f"diff {diff['old_dir']} -> {diff['new_dir']}",
             f"layers {layers['old_count']} -> {layers['new_count']}; "
             f"QA verdict {qa['old_verdict']} -> {qa['new_verdict']}; "
             f"fail flags {qa['fail_flags']['old']} -> "
             f"{qa['fail_flags']['new']}"]
    for problem in diff["problems"]:
        lines.append(f"PROBLEM: {problem}")
    if diff["omission_warning"]:
        causes = []
        if layers["dropped"]:
            causes.append("layers were dropped ("
                          + ", ".join(layers["dropped"]) + ")")
        gained = diff.get("gained_section_problems") or []
        if gained:
            causes.append("unknown/combined sections were gained ("
                          + ", ".join(g["name"] for g in gained)
                          + ")")
        lines.append(
            "OMISSION WARNING: fail flags fell while "
            + " and ".join(causes)
            + "; do not claim this score until every drop and "
              "join is explained.")
    for field, change in sorted(diff["header_changes"].items()):
        if isinstance(change, dict):
            # Nested section (settings): {key: [old, new]} -- expand
            # per key.  Unpacking the dict as a pair crashes with >=3
            # keys and silently mislabels with exactly 2 (cycle 5133).
            for key, pair in sorted(change.items()):
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    lines.append(f"header {field}.{key}: "
                                 f"{pair[0]!r} -> {pair[1]!r}")
                else:
                    lines.append(f"header {field}.{key}: {pair!r}")
        elif isinstance(change, (list, tuple)) and len(change) == 2:
            lines.append(f"header {field}: {change[0]!r} -> "
                         f"{change[1]!r}")
        else:
            lines.append(f"header {field}: {change!r}")
    for name in layers["dropped"]:
        lines.append(f"DROPPED layer: {name}")
    for name in layers["added"]:
        lines.append(f"ADDED layer: {name}")
    for r in layers["renames"]:
        if r.get("basis") == "taxonomy":
            lines.append(f"RENAMED (same section, new spelling): "
                         f"{r['from']} -> {r['to']} "
                         f"({r['pixels']} px)")
        else:
            lines.append(f"RENAMED (probable): {r['from']} -> "
                         f"{r['to']} ({r['pixels']} px, same bbox)")
    for name, changes in sorted(layers["changed"].items()):
        parts = []
        for field, (ov, nv) in sorted(changes.items()):
            if field == "pixels" and isinstance(ov, (int, float)) \
                    and isinstance(nv, (int, float)):
                if isinstance(ov, bool) or isinstance(nv, bool):
                    parts.append(f"pixels {ov!r} -> {nv!r}")
                else:
                    parts.append(f"pixels {ov} -> {nv} ({nv - ov:+})")
            else:
                parts.append(f"{field} {ov!r} -> {nv!r}")
        lines.append(f"changed {name}: " + "; ".join(parts))
    for label, section in (("fail flag", qa["fail_flags"]),
                           ("flag", qa["flags"])):
        for flag in section["removed"]:
            lines.append(f"{label} removed: {flag}")
        for flag in section["added"]:
            lines.append(f"{label} added: {flag}")
    for w in diff["warnings"]["removed"]:
        lines.append(f"warning removed: {w}")
    for w in diff["warnings"]["added"]:
        lines.append(f"warning added: {w}")
    if not (layers["added"] or layers["dropped"] or layers["renames"]
            or layers["changed"] or diff["header_changes"]):
        lines.append("no layer or header differences")
    return "\n".join(lines)


def write_crop_sheet(diff, out_path, thumb=160):
    """Contact sheet of bbox crops for added/dropped/changed layers.

    Old crop left, new crop right, name labelled.  Layers whose PNG
    is missing, not a file, unreadable, wrong-size, alpha-less or
    carrying a malformed bbox get a labelled empty cell, never a
    silent skip and never a rendered crop: an alpha-less plate
    composited as an opaque slab and a thumbnail judged in its own
    coordinates are not evidence about the piece (cycle 5190,
    mirror of crop-sheet 5189).  Returns the number of rows
    written.
    """
    if isinstance(thumb, bool) or not isinstance(thumb, int) \
            or thumb <= 0:
        raise ValueError(
            f"thumb must be a positive integer, got {thumb!r}")
    from PIL import Image, ImageDraw

    old = _load(diff["old_dir"])["manifest"]
    new = _load(diff["new_dir"])["manifest"]
    old_layers, new_layers = _layers_by_name(old), _layers_by_name(new)
    canvases = {diff["old_dir"]: _canvas_size(old),
                diff["new_dir"]: _canvas_size(new)}
    # A renamed section with field changes is in both renames and
    # changed; it gets one crop row, not two identical ones.
    names = list(dict.fromkeys(
        diff["layers"]["dropped"] + diff["layers"]["added"]
        + [r["to"] for r in diff["layers"]["renames"]]
        + sorted(diff["layers"]["changed"])))
    label_h = 16
    sheet = Image.new("RGB", (thumb * 2 + 8,
                              max(1, len(names)) * (thumb + label_h)),
                      (24, 24, 24))
    draw = ImageDraw.Draw(sheet)

    def labelled(x, y, text, colour=(255, 160, 160)):
        draw.rectangle([x, y, x + thumb - 1, y + thumb - 1],
                       outline=(200, 60, 60))
        draw.text((x + 4, y + 4), text, fill=colour)

    def cell(result_dir, rec, x, y):
        if rec is None:
            draw.rectangle([x, y, x + thumb - 1, y + thumb - 1],
                           outline=(90, 90, 90))
            draw.text((x + 4, y + 4), "(absent)", fill=(200, 200, 200))
            return
        rel = rec.get("file")
        if not isinstance(rel, str) or not rel:
            labelled(x, y, "(missing file)")
            return
        path = os.path.join(result_dir, rel)
        if not os.path.exists(path):
            labelled(x, y, "(missing file)")
            return
        if not os.path.isfile(path):
            labelled(x, y, "(not a file)")
            return
        try:
            with Image.open(path) as opened:
                size, mode = opened.size, opened.mode
                has_alpha = mode in ("RGBA", "LA", "PA") or \
                    "transparency" in opened.info
                opened.load()   # header alone passes a truncated PNG
                img = opened.convert("RGBA")
        except Exception:
            labelled(x, y, "(unreadable)")
            return
        canvas = canvases.get(result_dir)
        if canvas is not None and size != canvas:
            labelled(x, y, f"(wrong size {size[0]}x{size[1]})")
            return
        if not has_alpha:
            labelled(x, y, "(no alpha)")
            return
        bbox = rec.get("bbox")
        if bbox is None:
            bbox = [0, 0, img.width, img.height]
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4
                and all(isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and v == v and abs(v) != float("inf")
                        for v in bbox)):
            labelled(x, y, "(bad bbox)")
            return
        crop = img.crop((max(0, int(bbox[0])), max(0, int(bbox[1])),
                         min(img.width, int(bbox[2])),
                         min(img.height, int(bbox[3]))))
        bg = Image.new("RGBA", crop.size, (240, 240, 240, 255))
        bg.alpha_composite(crop)
        bg.thumbnail((thumb, thumb))
        sheet.paste(bg.convert("RGB"), (x, y))

    rename_from = {r["to"]: r["from"] for r in diff["layers"]["renames"]}
    for i, name in enumerate(names):
        y = i * (thumb + label_h)
        draw.text((2, y + 2), str(name)[:48], fill=(255, 255, 255))
        old_name = rename_from.get(name, name)
        cell(diff["old_dir"],
             (old_layers.get(old_name) or [None])[0], 0, y + label_h)
        cell(diff["new_dir"],
             (new_layers.get(name) or [None])[0], thumb + 8, y + label_h)
    sheet.save(out_path)
    return len(names)
