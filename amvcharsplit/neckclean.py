"""Neck connectivity-guarded cleanup prototype (audit B2).

The stored schoolgirl neck is the clearest example of John's
clean-and-redraw standard failing: 32 components, 52% detached --
a 487px dark hair-side mass, a 367px skin mass below the chin
(clasped hands riding the neck layer), skin-coloured fragments
beside the face, and only a 170px true neck column under the chin.
One section holding hair, hands and neck is exactly the joined/
mixed piece the hard standard forbids.

This prototype works on a COPY of a stored result's layers (the
result folder is never modified) and classifies every claimed
neck component (alpha > 12, QA's line) by geometry against the
face box plus colour distance to the face's median skin tone:

- ``neck``: skin-like, centroid in the column under the chin;
- ``hands-candidate``: skin-like mass starting at/below the neck
  column's bottom, well below the chin -- proposed as its own
  hands section, never silently merged into the neck;
- ``foreign-rehome``: not skin-like; the receiving layer is
  proposed from border adjacency (completed underlays such as
  hair base are listed but never proposed -- they touch
  everything);
- ``unresolved``: skin-like but geometrically impossible for a
  neck (beside/above the face, far outside the column) -- kept
  visible in its own PNG, not deleted and not called neck;
- ``debris``: specks <= 5px (gate 9's definition).

Every claimed pixel lands in exactly one disposition PNG, so the
accounting sums to the input; nothing is deleted without a
record of where it went.  Kept neck fragments are then bridged:
vertical gaps between kept pixels in the same column, up to a
guarded height, are redrawn in the kept neck's median colour --
but never over pixels another layer already claims, so the
bridge cannot paint over collar, chin or hair.  Redrawn pixels
are counted separately from kept pixels.

Judged on stored layers and crops.  Since loop cycle 5305
(research queue item 2, fourth Batch B wiring step, after
debris, foreign-carve and geometric hair purity) the split
applies it behind ``--clean-neck`` (default off):
``apply_neck_clean`` moves only foreign-rehome components to
their named receiver, drops debris specks and adds the guarded
bridge redraw to the neck plate.  A hands candidate stays
visible in the neck layer, withheld whole -- it is a proposal
for John's B2 verdict, not recovered art, and is never wired
as confirmed hands before that verdict.  Unresolved px also
stay visible and counted.

``python -m amvcharsplit neck-clean <result_dir> [--out DIR]
[--json]`` (default out: ``<result_dir>_neck_clean/`` beside the
result folder).

Unusable inputs are named problems, never judged (loop cycle
5197, mirroring debris 5196 / ae-check 5184 / strict QA 5188):
a list manifest, string layers/layer and an int layer name
crashed the prototype with AttributeError, a string/NaN/
reversed face_box crashed it or silently classified the neck
against nonsense geometry, an alpha-less flattened neck
converted to a full-canvas opaque slab and was classified
whole (and a flattened face poisoned the skin prototype to
the background colour), a wrong-size thumbnail plate crashed
adjacency on a broadcast error, and two layers named "neck"
silently overwrote each other's disposition PNGs.  Plates
must be regular files, decodable, canvas-sized (or the modal
plate size when the canvas record is unusable, itself a named
problem) and carrying alpha; the face box must be four
finite numbers with positive extent (an unusable recorded
box falls back to a usable face-layer bbox, named); excluded
plates are neither judged nor adjacency receivers, duplicate
names keep the first usable plate, and the healthy neck
still classifies.  report.json is written even when nothing
classifies.

Layer bases resolve through the taxonomy (loop cycle 5231):
the old hand view-strip read plain ``back hair`` as ``hair``
and kept piece suffixes, so most stored underlay layers
escaped the never-propose-as-receiver exclusion.

Scene plates are neither adjacency receivers nor bridge
occupants (loop cycle 5245, mirror of edge-clean 5243): the
full-canvas background plate borders every component, so it
won the receiver proposal for a foreign neck/face mass,
crowded real neighbours out of the adjacency list, and --
counted in claimed-by-others -- blocked every neck bridge
redraw on a scene output.  ``_inpainted`` twins resolve
through the taxonomy too, not a case-sensitive suffix.

An unknown layer (a user-combined "front hair combined", a
bare "hair", a lookalike) is a named problem, never silently
dropped or proposed as a receiver (loop cycle 5267,
mirroring face-plate 5266 / hair-base 5265): it sat in the
neighbour set unnamed, so on fixture it won a foreign neck
mass's rehome proposal over the real front hair (336px ring
vs 168) and, counted in claimed-by-others, blocked the neck
bridge redraw entirely (144px -> 0), with problems []; the
stored sheet proofs reported only the missing neck while
their combined layer vanished unnamed, the ae-check proof
only the missing face geometry beside its bare "hair", and
a combined-only "neck combined" read as a plain no-neck
omission.  An unusable unknown plate is named only for its
plate, a duplicate keeps its duplicate naming; on the
early-refusal paths (no neck, no face geometry) plates are
not inspected, so the unknown is named beside the refusal.

A join recorded under a known name (``front hair``
combined_from front+back hair, or kind ``combined``, loop
cycle 5287, mirror of strict QA gate 10 / hair-base +
face-plate 5286) is named too and excluded from every role
-- classified neck, skin prototype, face-geometry bbox,
neighbour, rehome receiver and bridge occupant alike; it
judged clean in all of them with problems [].  A
single-constituent combine is a rename and stays clean; a
joined-only neck names the omission beside it, and on the
early-refusal paths a joined layer is named beside the
refusal (plates uninspected).
"""
import json
import os

from .taxonomy import parse_layer_name

CLAIM_ALPHA = 12          # QA's claimed-pixel line
SPECK_MAX_PX = 5          # gate 9 speck definition
SKIN_DIST_MAX = 60.0      # RGB distance to face median = skin-like
_UNDERLAYS = ("hair base", "back hair")   # touch everything; never
#                                           proposed as receivers
_SCENE_BASES = ("background", "prop")     # scene plates, not
#                                           character sections


def _is_scene_or_twin(name):
    """True for a scene plate or ``_inpainted`` completion twin
    in any emitted spelling (view/piece/capitalised), resolved
    through the taxonomy.  Neither is a character section: a
    scene plate must never be proposed as a rehome receiver,
    listed as a border neighbour, or counted as claiming the
    pixels a neck bridge would redraw (the full-canvas
    background plate otherwise does all three, cycle 5245);
    a twin is the completion of its base, not a neighbour.
    Lookalikes (``backgroundXYZ``, ``propXYZ``) are unknown
    layers: named as problems and excluded from the
    neighbour set by the caller (cycle 5267)."""
    if not isinstance(name, str):
        return False
    parsed = parse_layer_name(name)
    return parsed["inpainted"] or parsed["base"] in _SCENE_BASES


def _unknown_problem(name):
    return (f"{name}: unknown taxonomy class -- a combined "
            "or lookalike layer is not a neck, neighbour or "
            "rehome receiver, and its pixels are unaccounted "
            "in this report")


def _joined_problem(name, layer):
    """Gate 10's joined test (cycle 5287): a recorded combine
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
            "piece, not its own section; not a neck, skin "
            "prototype, face geometry, neighbour or rehome "
            "receiver, and its pixels are unaccounted in "
            "this report")


def _name_unknown_entries(report, entries):
    """Name unknown and joined layers beside an early refusal
    (cycles 5267/5287): plates are not inspected on those
    paths, so this is their only naming; duplicates named
    once per reason."""
    seen = set()
    for entry in entries:
        name = entry["name"]
        if parse_layer_name(name)["base"] is None \
                and name not in seen:
            seen.add(name)
            report["problems"].append(_unknown_problem(name))
    seen_joined = set()
    for entry in entries:
        joined = _joined_problem(entry["name"], entry["layer"])
        if joined and entry["name"] not in seen_joined:
            seen_joined.add(entry["name"])
            report["problems"].append(joined)


def _base_name(name):
    """Canonical base (plus ``-l``/``-r`` side) of a layer name,
    resolved through the taxonomy -- never by stripping a view
    word by hand.  The hand strip read plain ``back hair`` as
    view ``back`` + ``hair`` and left piece suffixes on
    (``hair base piece 01``), so 1,246 of 1,737 stored underlay
    layers escaped the _UNDERLAYS receiver exclusion and a
    foreign neck/face mass could be proposed a rehome into the
    completed back-hair/hair-base underlay it must never absorb
    into (loop cycle 5231).  Unknown names normalise to their
    lowercased spelling, never into a class they are not."""
    if not isinstance(name, str):
        return name
    parsed = parse_layer_name(name)
    if parsed["base"] is None:
        return " ".join(name.lower().split())
    if parsed["side"]:
        return f"{parsed['base']}-{parsed['side']}"
    return parsed["base"]


def _load_manifest(result_dir):
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            return json.load(f), None
    except (OSError, ValueError, TypeError) as e:
        return None, f"manifest.json unreadable: {e}"


def _canvas_size(manifest):
    """(width, height) from a usable canvas record, else None.
    Bools and fractional sizes are not a canvas (cycle 5182;
    mirror of debris._canvas_size, cycle 5196)."""
    canvas = manifest.get("canvas")
    if not isinstance(canvas, dict):
        return None
    size = []
    for key in ("width", "height"):
        value = canvas.get(key)
        if isinstance(value, bool) \
                or not isinstance(value, (int, float)) \
                or value != value or value in (float("inf"),) \
                or not float(value).is_integer() or value <= 0:
            return None
        size.append(int(value))
    return tuple(size)


def _usable_box(box):
    """[x0, y0, x1, y1] floats from a usable face box, else
    None: four finite non-bool numbers, positive extent.  A
    string box crashed float(), a NaN box classified against
    NaN geometry with no problem named, and a reversed box
    put the column/chin in nonsense places (cycle 5197)."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    vals = []
    for value in box:
        if isinstance(value, bool) \
                or not isinstance(value, (int, float)) \
                or value != value or abs(value) == float("inf"):
            return None
        vals.append(float(value))
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        return None
    return vals


def _layer_rgba(result_dir, layer):
    import numpy as np
    from PIL import Image
    path = os.path.join(result_dir, layer.get("file") or "")
    with Image.open(path) as img:
        return np.array(img.convert("RGBA"))


def _components(mask):
    """[(mask, bbox, centroid, px)] largest first, 8-connected."""
    import numpy as np
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        comp = lab == i
        px = int(comp.sum())
        ys, xs = np.nonzero(comp)
        out.append({
            "mask": comp, "px": px,
            "bbox": [int(sl[1].start), int(sl[0].start),
                     int(sl[1].stop), int(sl[0].stop)],
            "centroid": [round(float(xs.mean()), 1),
                         round(float(ys.mean()), 1)],
        })
    return sorted(out, key=lambda c: -c["px"])


def _adjacency(comp_mask, other_masks):
    """Border-contact counts with other layers, best first."""
    from scipy import ndimage
    ring = ndimage.binary_dilation(comp_mask, iterations=2) \
        & ~comp_mask
    # A mask in different coordinates cannot border this
    # component; intersecting it crashed on a broadcast error
    # (wrong-size thumbnail plate, cycle 5197).
    hits = [(name, int((ring & m).sum()))
            for name, m in other_masks.items()
            if m.shape == comp_mask.shape]
    return [[name, px] for name, px in
            sorted(hits, key=lambda h: -h[1]) if px > 0][:3]


def _bridge(kept_mask, claimed_by_others, max_gap):
    """Redraw guarded vertical gaps in the kept neck column.

    Per x column: a run of empty rows between two kept pixels no
    taller than ``max_gap`` is filled, except where another layer
    already claims the pixel.  Returns the redrawn mask.
    """
    import numpy as np
    redrawn = np.zeros_like(kept_mask)
    height, width = kept_mask.shape
    for x in range(width):
        rows = np.nonzero(kept_mask[:, x])[0]
        if len(rows) < 2:
            continue
        for top, bottom in zip(rows[:-1], rows[1:]):
            gap = bottom - top - 1
            if 0 < gap <= max_gap:
                redrawn[top + 1:bottom, x] = True
    redrawn &= ~claimed_by_others
    redrawn &= ~kept_mask
    return redrawn


def clean_neck(result_dir, out_dir):
    """Run the B2 prototype; write disposition PNGs + report.json
    under ``out_dir`` and return the report dict."""
    import numpy as np
    from PIL import Image

    report = {"dir": result_dir, "out": out_dir, "problems": [],
              "necks": []}
    os.makedirs(out_dir, exist_ok=True)
    manifest, problem = _load_manifest(result_dir)
    if problem:
        report["problems"].append(problem)
        _write_report(report, out_dir)
        return report
    if not isinstance(manifest, dict):
        report["problems"].append(
            f"manifest.json is not a JSON object (got "
            f"{type(manifest).__name__}); nothing classified -- "
            "re-split, or restore the original manifest")
        _write_report(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        report["problems"].append(
            "manifest.json layers is not a list of layer objects; "
            "nothing classified -- re-split, or restore the "
            "original manifest")
        _write_report(report, out_dir)
        return report

    # Shape-validate entries first (cycle 5197): a string layer
    # or an int name crashed on .get()/startswith, and a
    # nameless layer was judged as "?".  Unusable entries are
    # named and skipped; the healthy neck still classifies.
    entries = []
    for layer in layers:
        if not isinstance(layer, dict):
            report["problems"].append(
                f"layer entry {layer!r} is not an object; "
                "skipped, not classified")
            continue
        name = layer.get("name")
        if not isinstance(name, str) or not name.strip():
            report["problems"].append(
                f"layer with unusable name {name!r} skipped, "
                "not classified")
            continue
        fname = layer.get("file")
        if not isinstance(fname, str) or not fname.strip():
            report["problems"].append(
                f"{name}: unusable file {fname!r}; skipped, "
                "not classified")
            continue
        entries.append({"name": name, "file": fname,
                        "layer": layer})
    neck_entries = [e for e in entries
                    if _base_name(e["name"]) == "neck"]
    if not neck_entries:
        _name_unknown_entries(report, entries)
        report["problems"].append(
            "no neck layer in manifest -- nothing to clean, and "
            "the absence itself is the finding (omission gate)")
        _write_report(report, out_dir)
        return report

    # Face geometry: manifest face_box, else the face layer
    # bbox -- either must be a usable box (cycle 5197).  An
    # unusable recorded box is named and the bbox fallback
    # still gets its chance.
    raw_box = manifest.get("face_box")
    face_box = _usable_box(raw_box)
    if raw_box is not None and face_box is None:
        report["problems"].append(
            f"manifest face_box {raw_box!r} is unusable (not "
            "four finite numbers with positive extent); "
            "falling back to the face layer bbox")
    if face_box is None:
        for entry in entries:
            if _base_name(entry["name"]) != "face":
                continue
            # A joined face's bbox is not face geometry
            # (cycle 5287); the refusal below names the join
            # beside the missing geometry.
            if _joined_problem(entry["name"], entry["layer"]):
                continue
            bbox = entry["layer"].get("bbox")
            if bbox is None:
                continue
            face_box = _usable_box(bbox)
            if face_box is not None:
                break
            report["problems"].append(
                f"{entry['name']}: bbox {bbox!r} is unusable "
                "(not four finite numbers with positive "
                "extent); not used as face geometry")
    if face_box is None:
        _name_unknown_entries(report, entries)
        report["problems"].append(
            "no usable face_box and no usable face layer bbox "
            "-- neck column geometry is unknowable, refusing "
            "to guess")
        _write_report(report, out_dir)
        return report
    fx0, fy0, fx1, fy1 = face_box
    face_w, face_h = fx1 - fx0, fy1 - fy0
    chin, centre_x = fy1, (fx0 + fx1) / 2.0
    col_half = 0.25 * face_w

    # Inspect plates before judging any of them (cycle 5197,
    # mirror of debris 5196): regular file, decodable,
    # carrying alpha, then canvas-sized -- or the modal plate
    # size when the canvas record is unusable, itself named.
    # An alpha-less plate converted to a full-canvas opaque
    # slab (neck classified whole; face skin prototype read
    # as the background colour) and a thumbnail crashed
    # adjacency; excluded plates are neither classified, nor
    # adjacency receivers, nor the skin prototype.
    canvas = _canvas_size(manifest)
    if canvas is None and entries:
        report["problems"].append(
            "manifest.json canvas is missing or unusable; "
            "plate size is judged against the most common "
            "plate size instead of the recorded canvas")
    candidates = []
    for entry in entries:
        name, fname = entry["name"], entry["file"]
        path = os.path.join(result_dir, fname)
        if not os.path.isfile(path):
            report["problems"].append(
                f"{name}: file {fname!r} is missing or not a "
                "regular file; skipped, not classified")
            continue
        try:
            with Image.open(path) as img:
                has_alpha = img.mode in ("RGBA", "LA", "PA") or \
                    "transparency" in img.info
                mode, size = img.mode, img.size
                img.load()   # header alone passes a truncated PNG
        except Exception as e:                     # noqa: BLE001
            report["problems"].append(f"{name}: unreadable ({e})")
            continue
        if not has_alpha:
            report["problems"].append(
                f"{name}: file {fname!r} has no alpha channel "
                f"(mode {mode}); a flattened plate is an opaque "
                "slab, not a cut-out section -- skipped, not "
                "classified and not a receiver")
            continue
        candidates.append({**entry, "size": size})
    if canvas is not None:
        expected = canvas
    elif candidates:
        counts = {}
        for cand in candidates:
            counts[cand["size"]] = counts.get(cand["size"], 0) + 1
        expected = max(counts,
                       key=lambda s: (counts[s], s[0] * s[1]))
    else:
        expected = None

    # Claimed masks + skin prototype (face median) for
    # adjacency and colour judgement, from usable plates
    # only.  A duplicate name keeps the first usable plate:
    # two "neck" layers silently overwrote each other's
    # disposition PNGs (cycle 5197).
    masks, neck_rgba, skin_proto = {}, {}, None
    joined_names = set()
    for cand in candidates:
        name = cand["name"]
        if cand["size"] != expected:
            report["problems"].append(
                f"{name}: file {cand['file']!r} is "
                f"{cand['size'][0]}x{cand['size'][1]}, not the "
                f"{expected[0]}x{expected[1]} "
                f"{'canvas' if canvas is not None else 'plate size'}; "
                "layers are full-canvas plates -- skipped, not "
                "classified in thumbnail coordinates and not a "
                "receiver")
            continue
        if name in masks:
            report["problems"].append(
                f"{name}: duplicate layer name; keeping the "
                "first usable plate, this one skipped so its "
                "disposition PNGs cannot overwrite the first")
            continue
        try:
            rgba = _layer_rgba(result_dir, cand["layer"])
        except Exception as e:                     # noqa: BLE001
            report["problems"].append(f"{name}: unreadable ({e})")
            continue
        masks[name] = rgba[..., 3] > CLAIM_ALPHA
        # An unknown layer is named, never silently dropped
        # (cycle 5267, mirroring face-plate 5266): checked on
        # the usable plate only, so an unusable unknown plate
        # is named for its plate above and not twice, and a
        # duplicate reaches the duplicate naming above instead
        # of a second unknown line.  Its mask stays in
        # ``masks`` for that duplicate check; the neighbour
        # set below excludes it, so a joined piece is never
        # proposed as a foreign mass's rehome receiver nor
        # counted as claiming bridge-redraw pixels.
        if parse_layer_name(name)["base"] is None:
            report["problems"].append(_unknown_problem(name))
        # A join under a known name is named beside the
        # unknown test (cycle 5287): "front hair"
        # combined_from front+back hair won the rehome
        # proposal, a kind-combined topwear claimed bridge
        # pixels, a joined face supplied the skin prototype
        # and a joined neck classified as the clean neck,
        # all with problems [].  The record that supplied
        # the usable plate decides, so an unusable joined
        # plate is named only for its plate and a skipped
        # duplicate join only as a duplicate.
        joined = _joined_problem(name, cand["layer"])
        if joined:
            joined_names.add(name)
            report["problems"].append(joined)
        if _base_name(name) == "neck" \
                and name not in joined_names:
            neck_rgba[name] = rgba
        if _base_name(name) == "face" \
                and name not in joined_names \
                and masks[name].any():
            skin_proto = np.median(
                rgba[masks[name]][:, :3].astype(float), axis=0)
    if not neck_rgba and any(e["name"] in joined_names
                             for e in neck_entries):
        report["problems"].append(
            "no usable clean neck layer -- the neck section "
            "present is a joined piece, not classified as "
            "the neck (omission, not a clean pass)")
    if skin_proto is None:
        report["problems"].append(
            "no usable face layer with claimed pixels -- no "
            "skin prototype, refusing to judge neck colour")
        _write_report(report, out_dir)
        return report
    report["face_box"] = [fx0, fy0, fx1, fy1]
    report["skin_prototype_rgb"] = [round(float(v), 1)
                                    for v in skin_proto]

    judged = set()
    for neck_entry in neck_entries:
        name = neck_entry["name"]
        if name in judged or name not in neck_rgba:
            # Duplicate (named above) or unusable plate
            # (named above); never classified twice.
            continue
        judged.add(name)
        rgba = neck_rgba[name]
        claimed = rgba[..., 3] > CLAIM_ALPHA
        comps = _components(claimed)
        for comp in comps:
            median = np.median(
                rgba[comp["mask"]][:, :3].astype(float), axis=0)
            comp["median_rgb"] = [round(float(v), 1) for v in median]
            comp["skin_dist"] = round(
                float(np.linalg.norm(median - skin_proto)), 1)
            comp["skin_like"] = comp["skin_dist"] <= SKIN_DIST_MAX

        # The neck column's main mass: skin-like, centroid in the
        # column, top nearest the chin.  Hands are judged against
        # its bottom, so find it before classifying the rest.
        main = None
        for comp in comps:
            cx, _cy = comp["centroid"]
            if comp["skin_like"] and abs(cx - centre_x) <= col_half \
                    and comp["bbox"][1] <= chin + 0.30 * face_h:
                if main is None or comp["bbox"][1] < main["bbox"][1]:
                    main = comp
        main_bottom = main["bbox"][3] if main else chin

        others = {n: m for n, m in masks.items()
                  if n != name and n not in joined_names
                  and not _is_scene_or_twin(n)
                  and parse_layer_name(n)["base"] is not None}
        claimed_by_others = np.zeros_like(claimed)
        for m in others.values():
            if m.shape == claimed.shape:
                claimed_by_others |= m

        dispositions = ("neck", "hands-candidate", "foreign-rehome",
                        "unresolved", "debris")
        disp_masks = {d: np.zeros_like(claimed) for d in dispositions}
        comp_rows = []
        for comp in comps:
            cx, cy = comp["centroid"]
            _x0, top, _x1, _bottom = comp["bbox"]
            in_column = abs(cx - centre_x) <= col_half
            if comp["px"] <= SPECK_MAX_PX:
                disp, why = "debris", "speck <= 5px"
            elif comp["skin_like"] and comp is not main \
                    and top >= main_bottom - 4 \
                    and cy > chin + 0.30 * face_h \
                    and comp["px"] >= 20 \
                    and (_bottom > chin + 0.60 * face_h
                         or (main and _x1 - _x0
                             > 1.3 * (main["bbox"][2]
                                      - main["bbox"][0]))):
                # A column-aligned fragment ending within neck
                # range is a neck fragment (bridgeable), not hands:
                # hands must run past neck range or spread wider
                # than the column (schoolgirl hands: bottom 172 vs
                # chin+0.6*face_h 166; column fragment ends 140).
                disp, why = ("hands-candidate",
                             "skin mass at/below neck column bottom, "
                             "well below chin -- own section, not neck")
            elif comp["skin_like"] and in_column \
                    and chin - 0.10 * face_h <= cy \
                    <= chin + 0.60 * face_h:
                disp, why = ("neck",
                             "skin-like, in column under chin")
            elif not comp["skin_like"]:
                disp, why = ("foreign-rehome",
                             f"not skin-like (dist {comp['skin_dist']})")
            else:
                disp, why = ("unresolved",
                             "skin-like but geometrically not a neck "
                             "(outside column or beside/above face)")
            comp["disposition"], comp["why"] = disp, why
            comp["adjacent"] = _adjacency(comp["mask"], others) \
                if disp in ("foreign-rehome", "unresolved",
                            "hands-candidate") else []
            if disp == "foreign-rehome":
                receivers = [a for a in comp["adjacent"]
                             if _base_name(a[0]) not in _UNDERLAYS
                             and not _is_scene_or_twin(a[0])]
                comp["rehome_candidate"] = receivers[0][0] \
                    if receivers else None
                if not receivers:
                    comp["why"] += "; no non-underlay, non-scene, " \
                                   "known neighbour -- receiver " \
                                   "unproven"
            disp_masks[disp] |= comp["mask"]
            if disp == "foreign-rehome":
                # Per-component plate (cycle 5305): the apply
                # step moves each foreign component to its own
                # named receiver, so the aggregate disposition
                # PNG is not enough to move from.
                comp["file"] = (f"{name.replace(' ', '_')}"
                                f"_foreign_{len(comp_rows):02d}.png")
            comp_rows.append({k: comp[k] for k in
                              ("px", "bbox", "centroid", "median_rgb",
                               "skin_dist", "disposition", "why",
                               "adjacent")
                              } | ({"rehome_candidate":
                                    comp["rehome_candidate"]}
                                   if "rehome_candidate" in comp
                                   else {})
                              | ({"file": comp["file"]}
                                 if "file" in comp else {}))

        # Guarded bridge redraw between kept neck fragments.
        max_gap = max(2, int(round(0.20 * face_h)))
        redrawn = _bridge(disp_masks["neck"], claimed_by_others,
                          max_gap) if main else np.zeros_like(claimed)
        neck_out = np.zeros_like(rgba)
        neck_out[disp_masks["neck"]] = rgba[disp_masks["neck"]]
        if redrawn.any():
            fill = np.median(
                rgba[disp_masks["neck"]][:, :3].astype(float), axis=0)
            neck_out[redrawn] = [*fill.astype(np.uint8), 255]

        prefix = name.replace(" ", "_")
        files = {}
        Image.fromarray(neck_out).save(
            os.path.join(out_dir, f"{prefix}_clean.png"))
        files["neck"] = f"{prefix}_clean.png"
        for disp in dispositions[1:]:
            if disp_masks[disp].any():
                img = np.zeros_like(rgba)
                img[disp_masks[disp]] = rgba[disp_masks[disp]]
                fname = f"{prefix}_{disp}.png"
                Image.fromarray(img).save(os.path.join(out_dir, fname))
                files[disp] = fname
        for comp in comps:
            if "file" in comp:
                img = np.zeros_like(rgba)
                img[comp["mask"]] = rgba[comp["mask"]]
                Image.fromarray(img).save(
                    os.path.join(out_dir, comp["file"]))

        accounted = int(sum(m.sum() for m in disp_masks.values()))
        report["necks"].append({
            "name": name,
            "claimed_px": int(claimed.sum()),
            "components": len(comps),
            "disposition_px": {d: int(disp_masks[d].sum())
                               for d in dispositions},
            "accounted_px": accounted,
            "accounting_ok": accounted == int(claimed.sum()),
            "bridge_redrawn_px": int(redrawn.sum()),
            "bridge_max_gap": max_gap,
            "neck_components_kept": sum(
                1 for c in comps if c["disposition"] == "neck"),
            "files": files,
            "component_rows": comp_rows,
        })
    _write_report(report, out_dir)
    return report


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"neck-clean prototype: {report['dir']}"]
    for problem in report["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    for neck in report["necks"]:
        disp = neck["disposition_px"]
        lines.append(
            f"  {neck['name']}: {neck['claimed_px']}px in "
            f"{neck['components']} components -> neck {disp['neck']}px "
            f"({neck['neck_components_kept']} kept, "
            f"+{neck['bridge_redrawn_px']}px bridge redrawn), "
            f"hands-candidate {disp['hands-candidate']}px, "
            f"foreign-rehome {disp['foreign-rehome']}px, "
            f"unresolved {disp['unresolved']}px, "
            f"debris {disp['debris']}px; accounting "
            f"{'OK' if neck['accounting_ok'] else 'MISMATCH'} "
            f"({neck['accounted_px']}/{neck['claimed_px']})")
        for row in neck["component_rows"]:
            if row["disposition"] == "neck" or row["px"] <= SPECK_MAX_PX:
                continue
            extra = f" -> {row['rehome_candidate']}" \
                if row.get("rehome_candidate") else ""
            lines.append(
                f"    {row['disposition']}{extra}: {row['px']}px "
                f"bbox {row['bbox']} -- {row['why']}")
    lines.append(f"  prototype output: {report['out']} "
                 "(input folder untouched; split applies "
                 "foreign-rehome/debris/bridge only behind "
                 "--clean-neck, hands-candidate withheld)")
    return "\n".join(lines)


def apply_neck_clean(result_dir, evidence_dir=None):
    """Clean the written neck layer(s) in place.

    Loop cycle 5305 (research queue item 2, fourth Batch B
    wiring step, after debris, foreign-carve and geometric
    hair purity): judge the written layers of ``result_dir``
    and, only when the judge names no problems, apply the
    pixel-moving dispositions -- each ``foreign-rehome``
    component (a non-skin mass riding the neck, e.g. the
    stored schoolgirl 487px dark hair-side mass) moves to its
    named receiver section, original colours, only where the
    receiver does not already claim (alpha > 12); ``debris``
    specks (<= 5px) drop; the guarded bridge redraw between
    kept neck fragments is added to the neck plate (the judge
    already refuses to paint over another layer's claim).
    Withheld whole, pixels staying visible in the neck layer:
    every ``hands-candidate`` component (John's B2 verdict is
    pending -- hands are never wired as confirmed hands
    before it), a foreign component with no named receiver
    (colour condemns it as not-neck but adjacency cannot say
    whose it is), one whose receiver is ``hands``, one whose
    receiver is a lower-body section (leg/footwear/
    bottomwear -- cycle 5317: on John's 160px schoolgirl the
    fused torso+skirt+leg ``leg-l`` bordered the neck's whole
    5,248px foreign mass, adjacency alone proposed it, and
    the move emptied the neck to a shipped 0px section; a
    neck mass is never proven leg by touching a fused leg),
    and one dwarfing the kept neck column (>4x its px, or
    any mass when no neck column was kept -- the stored
    schoolgirl's legitimate 487px hair mass vs 204px kept
    still moves; a mass many times the column is upstream
    mis-segmentation, not a rehome).

    One withheld shape no longer stays labelled neck (loop
    cycle 5354, the disposition design named by cycle
    5352's fresh split): a foreign mass withheld for an
    implausible lower-body receiver, for dwarfing the kept
    column, for having no kept column, or for no receiver
    at all, which nevertheless carries torso-garment
    evidence -- >= 50px, bbox top at/below the chin line
    (within 10% of face height), centroid below the chin,
    and border contact with a topwear-family section
    (topwear/collar/bodice/sleeve) of at least 10px and
    1% of its px -- is cut into its OWN ``topwear piece
    NN`` section (view prefix kept), original colours,
    never merged into the existing topwear plate.  Cycle
    5352's mass was exactly this: 5,722px of jacket
    sleeves/torso (median RGB 69,73,85, skin distance
    224) bordering leg-l 405px / topwear 155px / face
    139px, withheld whole into the neck where it earned
    11 neck flags and blocked the neck plate from ever
    being a neck; its colour matches the fused leg, not
    the green topwear sliver, so no existing receiver is
    honest, but a below-chin garment mass is not a neck
    either.  The cut piece may still contain fused arms
    -- that defect is named on the record and in the
    summary, not laundered by the garment name; isolating
    it is what lets a later arm/sleeve carve and the
    neck overdraw work on honest plates.  A mass without
    garment-torso evidence (the 5317 leg-only fixture, a
    dwarfing hair mass beside the face) stays withheld
    in the neck exactly as before.
    ``neck`` and ``unresolved`` px are counted and kept.
    Duplicate judged neck names refuse the whole apply.
    Returns a summary dict; ``applied`` False means no file
    was modified.
    """
    import re
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "changed": [], "receivers": {},
               "moved_px": 0, "added_px": 0,
               "overlap_skipped_px": 0, "dropped_debris_px": 0,
               "bridge_redrawn_px": 0, "withheld_px": 0,
               "withheld": {}, "kept_px": {},
               "created": [], "cut_px": 0, "defects": [],
               "problems": []}
    manifest, problem = _load_manifest(result_dir)
    if problem or not isinstance(manifest, dict) \
            or not isinstance(manifest.get("layers"), list):
        summary["problems"].append(
            problem or "manifest.json is not a usable layer "
            "manifest; neck clean not applied")
        return summary
    records = {}
    for layer in manifest["layers"]:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            records.setdefault(layer["name"], []).append(layer)

    own_tmp = evidence_dir is None
    judge_dir = evidence_dir or tempfile.mkdtemp(
        prefix="amvcharsplit_neckclean_")
    try:
        report = clean_neck(result_dir, judge_dir)
        if report["problems"]:
            summary["problems"] = list(report["problems"])
            return summary
        judged_names = [neck["name"] for neck in report["necks"]]
        dupes = sorted({n for n in judged_names
                        if judged_names.count(n) > 1})
        if dupes:
            summary["problems"].append(
                "duplicate judged neck name(s) "
                + ", ".join(dupes)
                + "; neck clean not applied (a name-only "
                "mapping could clean the wrong plate)")
            return summary

        def _withhold_reason(row, neck):
            if row["disposition"] == "hands-candidate":
                return "hands-candidate-pending-b2"
            if not row.get("rehome_candidate"):
                return "no-receiver"
            receiver_base = parse_layer_name(
                row["rehome_candidate"])["base"]
            if receiver_base == "hands":
                return "hands-receiver-pending-b2"
            if receiver_base in ("leg", "footwear", "bottomwear"):
                return f"implausible-receiver-{receiver_base}"
            kept = neck["disposition_px"]["neck"]
            if kept == 0:
                return "would-empty-neck-no-kept-column"
            if row["px"] > 4 * kept:
                return "mass-dwarfs-neck-column"
            return None

        # Reclaim provenance (cycle 5359): a hair piece
        # reclaimed FROM a garment donor still marks
        # garment territory -- on John's split the neck
        # mass bordered "topwear" 155px only because that
        # topwear was the misnamed green lock; after
        # hair reclaim the same border read front hair
        # piece 04 146px and the torso-garment cut
        # silently stopped firing in the wired pipeline
        # order (reclaim before neck-clean).  Contact
        # with such a piece counts, named as reclaimed.
        garment_bases = ("topwear", "collar", "bodice",
                         "sleeve")
        reclaimed_from_garment = {}
        for layer in manifest["layers"]:
            if not isinstance(layer, dict):
                continue
            donors = layer.get("hair_reclaim_donors")
            if not isinstance(donors, dict):
                continue
            garment_donors = sorted(
                d for d, px in donors.items()
                if isinstance(d, str)
                and isinstance(px, (int, float))
                and not isinstance(px, bool) and px > 0
                and parse_layer_name(d)["base"]
                in garment_bases)
            if garment_donors \
                    and isinstance(layer.get("name"), str):
                reclaimed_from_garment[layer["name"]] = \
                    garment_donors

        def _garment_torso(row):
            """(neighbour label, contact px) when a withheld
            foreign mass carries torso-garment evidence
            (cycle 5354), else None: below-chin geometry
            plus real border contact with a topwear-family
            section -- or with a hair piece reclaimed from
            one (5359, see above).  Colour is deliberately
            not compared to that section -- a jacket over
            a shirt is a different colour from the shirt
            sliver it borders (5352), which is why the
            mass becomes its own piece instead of
            merging."""
            face_box = report.get("face_box")
            if not face_box or row["px"] < 50:
                return None
            chin = face_box[3]
            face_h = face_box[3] - face_box[1]
            if row["bbox"][1] < chin - 0.10 * face_h \
                    or row["centroid"][1] <= chin:
                return None
            for name, contact in row.get("adjacent") or []:
                if contact < 10 \
                        or contact < 0.01 * row["px"]:
                    continue
                if parse_layer_name(name)["base"] \
                        in garment_bases:
                    return name, contact
                if name in reclaimed_from_garment:
                    return (f"{name} (reclaimed from "
                            + ", ".join(
                                reclaimed_from_garment[name])
                            + ")"), contact
            return None

        moves = []          # (neck name, component row)
        cuts = []           # (neck name, row, reason,
        #                     garment neighbour, contact)
        for neck in report["necks"]:
            for disp in ("neck", "unresolved"):
                px = neck["disposition_px"][disp]
                if px:
                    summary["kept_px"][disp] = \
                        summary["kept_px"].get(disp, 0) + px
            summary["dropped_debris_px"] += \
                neck["disposition_px"]["debris"]
            summary["bridge_redrawn_px"] += \
                neck["bridge_redrawn_px"]
            for row in neck["component_rows"]:
                if row["disposition"] not in (
                        "foreign-rehome", "hands-candidate"):
                    continue
                reason = _withhold_reason(row, neck)
                if reason is None:
                    moves.append((neck["name"], row))
                elif row["disposition"] == "foreign-rehome" \
                        and (reason == "no-receiver"
                             or reason.startswith(
                                 "implausible-receiver-")
                             or reason in (
                                 "mass-dwarfs-neck-column",
                                 "would-empty-neck-no-kept-"
                                 "column")) \
                        and _garment_torso(row):
                    neighbour, contact = _garment_torso(row)
                    cuts.append((neck["name"], row, reason,
                                 neighbour, contact))
                else:
                    summary["withheld_px"] += row["px"]
                    agg = summary["withheld"].setdefault(
                        neck["name"], {"px": 0, "reasons": {}})
                    agg["px"] += row["px"]
                    agg["reasons"][reason] = \
                        agg["reasons"].get(reason, 0) + row["px"]
        needed = sorted(set(judged_names)
                        | {row["rehome_candidate"]
                           for _n, row in moves})
        missing = [n for n in needed
                   if len(records.get(n, [])) != 1]
        if missing:
            summary["problems"].append(
                "neck/receiver layer(s) without exactly one "
                "manifest record: "
                + ", ".join(sorted(set(missing)))
                + "; neck clean not applied")
            return summary

        plates = {}

        def _plate(name):
            if name not in plates:
                plates[name] = np.array(Image.open(os.path.join(
                    result_dir,
                    records[name][0]["file"])).convert("RGBA"))
            return plates[name]

        for neck in report["necks"]:
            name = neck["name"]
            plate = _plate(name)
            claimed_before = plate[..., 3] > CLAIM_ALPHA
            # Debris specks drop; the judge's debris PNG is
            # exactly those components' pixels.
            debris_file = neck["files"].get("debris")
            if debris_file:
                debris = np.array(Image.open(os.path.join(
                    judge_dir, debris_file)).convert("RGBA"))
                plate[debris[..., 3] > CLAIM_ALPHA] = 0
            # Bridge redraw: judge neck plate px the original
            # neck did not claim (kept neck px are a subset of
            # the original claim by construction).
            clean = np.array(Image.open(os.path.join(
                judge_dir, neck["files"]["neck"])).convert("RGBA"))
            bridge = (clean[..., 3] > CLAIM_ALPHA) \
                & ~claimed_before
            plate[bridge] = clean[bridge]
            if debris_file or bridge.any():
                if name not in summary["changed"]:
                    summary["changed"].append(name)
        for neck_name, row in moves:
            donor = _plate(neck_name)
            receiver = _plate(row["rehome_candidate"])
            comp = np.array(Image.open(os.path.join(
                judge_dir, row["file"])).convert("RGBA"))
            claim = comp[..., 3] > CLAIM_ALPHA
            add = claim & ~(receiver[..., 3] > CLAIM_ALPHA)
            receiver[add] = comp[add]
            donor[claim] = 0
            summary["moved_px"] += int(claim.sum())
            summary["added_px"] += int(add.sum())
            summary["overlap_skipped_px"] += int(
                (claim & ~add).sum())
            agg = summary["receivers"].setdefault(
                row["rehome_candidate"],
                {"px": 0, "donors": {}, "added_px": 0})
            agg["px"] += int(claim.sum())
            agg["added_px"] += int(add.sum())
            agg["donors"][neck_name] = \
                agg["donors"].get(neck_name, 0) + int(claim.sum())
            for name in (neck_name, row["rehome_candidate"]):
                if name not in summary["changed"]:
                    summary["changed"].append(name)
        # Torso-garment foreign masses cut into their own
        # topwear piece sections (cycle 5354): px move out
        # of the neck plate, never duplicate, never merge
        # into the existing garment plate they border.
        next_id = 1
        for layer in manifest["layers"]:
            m = re.match(r"L(\d+)$",
                         str(layer.get("id", ""))) \
                if isinstance(layer, dict) else None
            if m:
                next_id = max(next_id, int(m.group(1)) + 1)
        used_names = set(records)
        for neck_name, row, reason, neighbour, contact \
                in cuts:
            view = parse_layer_name(neck_name)["view"]
            prefix = f"{view} " if view else ""
            nums = [parse_layer_name(n)["piece"]
                    for n in used_names
                    if parse_layer_name(n)["base"] == "topwear"
                    and parse_layer_name(n)["view"] == view
                    and parse_layer_name(n)["piece"]]
            piece_no = (max(nums) + 1) if nums else 1
            new_name = f"{prefix}topwear piece {piece_no:02d}"
            if new_name in used_names:
                summary["problems"].append(
                    f"{new_name}: cut name already exists; "
                    "neck clean not applied")
                return summary
            donor = _plate(neck_name)
            comp = np.array(Image.open(os.path.join(
                judge_dir, row["file"])).convert("RGBA"))
            claim = comp[..., 3] > CLAIM_ALPHA
            if int(claim.sum()) != row["px"]:
                summary["problems"].append(
                    f"{neck_name}: judged foreign component "
                    f"{row['px']}px reads {int(claim.sum())}px "
                    "on its plate; neck clean not applied")
                return summary
            rgba = np.zeros_like(donor)
            rgba[claim] = donor[claim]
            donor[claim] = 0
            layer_id = f"L{next_id:03d}"
            next_id += 1
            fname = "layers/{}_{}.png".format(
                layer_id, new_name.replace(" ", "_"))
            os.makedirs(os.path.join(result_dir, "layers"),
                        exist_ok=True)
            Image.fromarray(rgba).save(
                os.path.join(result_dir, fname))
            base_name = f"{prefix}topwear"
            # Neighbour may be a reclaimed-hair label
            # (5359) -- never parent a garment piece to
            # hair; fall back to the neck it was cut from.
            parent = base_name if len(
                records.get(base_name, [])) == 1 else (
                neighbour if len(
                    records.get(neighbour, [])) == 1
                and parse_layer_name(neighbour)["base"]
                in garment_bases else neck_name)
            pz = records[parent][0].get("z") \
                if len(records.get(parent, [])) == 1 else None
            if not isinstance(pz, (int, float)) \
                    or isinstance(pz, bool):
                nz = records[neck_name][0].get("z")
                pz = nz if isinstance(nz, (int, float)) \
                    and not isinstance(nz, bool) else 80
            ys, xs = np.nonzero(claim)
            record = {
                "id": layer_id, "name": new_name,
                "file": fname, "kind": "cutout",
                "z": pz + 1,
                "pivot": [float(xs.mean()),
                          float(ys.mean())],
                "parent": parent,
                "bbox": [int(xs.min()), int(ys.min()),
                         int(xs.max()) + 1,
                         int(ys.max()) + 1],
                "pixels": int(claim.sum()),
                "in_composite": True,
                "taxonomy": {"class": "topwear",
                             "family": "topwear",
                             "kind": "garment",
                             "status": "emitted",
                             "known": True},
                "split_from": neck_name,
                "neck_cut": (
                    f"foreign neck mass withheld as {reason}; "
                    f"below-chin torso garment bordering "
                    f"{neighbour} ({contact}px contact), cut "
                    "to its own topwear piece (cycle 5354); "
                    "fused arms/sleeves may still ride it -- "
                    "named, not laundered"),
            }
            manifest["layers"].append(record)
            records[new_name] = [record]
            used_names.add(new_name)
            summary["created"].append(record)
            summary["cut_px"] += int(claim.sum())
            summary["defects"].append(
                f"{new_name}: {int(claim.sum())}px foreign "
                f"mass cut out of {neck_name} (withheld as "
                f"{reason}; borders {neighbour} "
                f"{contact}px below the chin); own garment "
                "piece, not merged into the existing "
                "topwear and no longer labelled neck; "
                "fused arms/sleeves may still ride it")
            if neck_name not in summary["changed"]:
                summary["changed"].append(neck_name)
        order = manifest.get("composite_order")
        if summary["created"] and isinstance(order, list):
            for record in summary["created"]:
                pos = len(order)
                for i, other in enumerate(order):
                    recs = records.get(other) or []
                    oz = recs[0].get("z") \
                        if len(recs) == 1 else None
                    if isinstance(oz, (int, float)) \
                            and oz > record["z"]:
                        pos = i
                        break
                order.insert(pos, record["name"])
        summary["changed"].sort()
        summary["emptied"] = sorted(
            name for name in summary["changed"]
            if not (plates[name][..., 3] > CLAIM_ALPHA).any())
        for name in summary["changed"]:
            Image.fromarray(plates[name]).save(os.path.join(
                result_dir, records[name][0]["file"]))
        # The shipped manifest must describe the shipped
        # files (mirror of debris 5301 / foreign 5303 /
        # hair purity 5304).
        summary["records"] = {}
        for name in summary["changed"]:
            record = records[name][0]
            claimed = plates[name][..., 3] > CLAIM_ALPHA
            ys, xs = np.nonzero(claimed)
            record["pixels"] = int(claimed.sum())
            record["bbox"] = (
                [int(xs.min()), int(ys.min()),
                 int(xs.max()) + 1, int(ys.max()) + 1]
                if len(xs) else None)
            # A cut/move can leave the stored pivot outside
            # what remains (cycle 5354: neck pivot at the
            # chin, remnant an 8px speck 100px below --
            # QA structural gate); re-anchor on the
            # remaining claim centroid, hair-pass precedent.
            pivot = record.get("pivot")
            if len(xs) and not (
                    isinstance(pivot, (list, tuple))
                    and len(pivot) == 2
                    and all(isinstance(v, (int, float))
                            and not isinstance(v, bool)
                            for v in pivot)
                    and record["bbox"][0] <= pivot[0]
                    < record["bbox"][2]
                    and record["bbox"][1] <= pivot[1]
                    < record["bbox"][3]):
                record["pivot"] = [float(xs.mean()),
                                   float(ys.mean())]
            summary["records"][name] = {
                "pixels": record["pixels"],
                "bbox": record["bbox"],
                "pivot": record.get("pivot")}
        with open(os.path.join(result_dir, "manifest.json"),
                  "w") as f:
            json.dump(manifest, f, indent=2)
        summary["applied"] = True
        return summary
    finally:
        if own_tmp:
            shutil.rmtree(judge_dir, ignore_errors=True)
