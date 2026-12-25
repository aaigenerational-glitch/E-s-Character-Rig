"""Geometric hair-purity prototype (audit B5).

Colour alone cannot separate grey shading, pink hair, skirt
shadow, pale highlights and skin, so the stored hair layers
carry body masses that colour rules keep missing: full-body
"Hair strand 01" sits at y=944-1200 (leg territory, 74%
leg-coloured in the 2026-11-19 measure) and the back-hair
giant spans y=39-1340 holding the whole figure.  This
prototype judges every hair component (front hair, back hair
and pieces, strands; the hair base is B4's subject and is
excluded, counted) by mask geometry only, on a COPY of a
stored result -- the result folder is never modified:

- root connectivity: a component is rooted when a chain of
  touching/near (<=2px) hair components connects it to the
  head zone (same-view face layer, plus the manifest face box
  for single images).  Long hair reaching the legs stays
  plausible when the chain is real.
- spanning: a rooted component taller than 3x face height
  with real mass below chin+2x face height is flagged
  spanning -- rooted hair whose tail cannot be told from the
  body silhouette it covers.  Components whose ONLY root
  chain runs through a spanning component are
  ``rooted-through-spanning``, not clean: the giant cannot
  vouch for them.
- body adjacency/overlap: ring hits and claimed-pixel overlap
  against same-view body layers (headwear included since
  cycle 5227 -- an unrooted island in hat territory read
  unresolved, not body-suspect), receiver proposed by the
  strongest body neighbour.

Dispositions, every claimed px (alpha > 12, QA's line) in
exactly one: ``hair-plausible`` (clean root chain),
``rooted-through-spanning``, ``body-suspect`` (unrooted and
body-adjacent-dominant, or an island starting below
chin+2x face height with no hair neighbour), ``unresolved``
(unrooted but near the head / hair-adjacent -- a detached tip
geometry cannot condemn), ``debris`` (<=5px).  Accounting is
asserted per layer.  Adjacency is sampled on painted ID maps
(overlaps last-layer-wins), so a component fully painted over
by another layer can lose an edge -- noted, not hidden.

Views with no face layer and no face box (sheet front/back)
fall back to a weak anchor -- the top band of the hair union
-- and say so; rooted verdicts there are weaker evidence.

Wired into split behind ``--clean-hair`` (loop cycle 5304,
research queue item 2 third wiring step, Batch B dependency
order after debris and foreign-carve): ``apply_hair_purity``
runs the judge on the written layers and moves ONLY
``body-suspect`` components that name a body receiver -- an
unrooted hair component in leg/topwear/arm territory leaves
the hair section for the body section it sits in, original
colours, only where the receiver does not already claim.
Everything geometry cannot condemn stays visible in the hair
layer and is counted, never silently absorbed:
``hair-plausible`` (including a spanning giant -- rooted, so
geometry alone cannot cut it), ``rooted-through-spanning``,
``unresolved`` detached tips and ``debris`` specks.  A
body-suspect component with no named receiver, one judged
under the weak hair-top-band anchor, and one whose receiver
is ``hands`` (John's B2 hands-separation verdict is pending;
hands are not wired as confirmed hands) are withheld whole.
A judge refusal (unknown/joined/unusable layer) applies
nothing.

``python -m amvcharsplit hair-purity <result_dir> [--out DIR]
[--json]`` (default out: ``<result_dir>_hair_purity/`` beside
the result folder).

Unusable inputs are named problems, never judged (loop cycle
5200, mirroring debris 5196 / neck-clean 5197 / face-plate
5198 / hair-base 5199): a list manifest, string layers/layer
and an int layer name crashed the judge with AttributeError,
a string/NaN face_box crashed it while a reversed one put the
chin in a nonsense place unnamed, an alpha-less flattened
face converted to a full-canvas opaque slab so the head zone
covered the whole canvas and a leg-territory strand island
read hair-plausible, an alpha-less hair layer was judged as a
whole-canvas slab, a wrong-size thumbnail body layer was
silently dropped from the adjacency receivers (the island
read unresolved, not body-suspect), a thumbnail hair layer
listed first set the view shape so the healthy canvas-sized
hair was skipped and the thumbnail judged in its own
coordinates, a nameless layer was silently carried as "?",
two layers named "front hair" overwrote each other so the
duplicate plate was judged twice and the original lost, and
an unreadable manifest wrote no report.json.  Plates must be
regular files, decodable, canvas-sized (or the modal plate
size when the canvas record is unusable, itself a named
problem) and carrying alpha; the face box must be four
finite numbers with positive extent; excluded plates are
neither judged, nor head zone, nor body receivers, nor root
connectors, duplicate names keep the first usable plate, and
the healthy hair still judges.  report.json is written even
when nothing judges.  An unknown layer (combined/lookalike,
cycle 5264) is likewise a named problem, never silently
dropped while the view's other hair judges clean.  A join
recorded under a known name (``front hair`` combined_from
front+back hair, or kind ``combined``, cycle 5285, mirror
of strict QA gate 10) is named too and excluded from every
role -- judged hair, hair-base connector, face head zone
and body receiver alike; a single-constituent combine is a
rename and stays clean.
"""
import json
import os
import re

from .neckclean import _canvas_size, _usable_box
from .taxonomy import parse_layer_name

CLAIM_ALPHA = 12
SPECK_MAX_PX = 5
_HAIR_BASES = ("front hair", "back hair", "hair strand")
# Canonical bases only: parse_layer_name maps the "skirt"
# garment word to "bottomwear", so listing "skirt" here was
# dead (cycle 5227, with headwear added as a body receiver).
_BODY_BASES = ("topwear", "bodice", "bottomwear",
               "leg", "arm", "sleeve", "footwear", "neck",
               "hands", "belt", "collar", "headwear",
               "hosiery")
DISPOSITIONS = ("hair-plausible", "rooted-through-spanning",
                "body-suspect", "unresolved", "debris")


def _joined_problem(name, layer):
    """Gate 10's joined test (cycle 5285): a recorded combine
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
            "piece, not its own section; not judged as "
            "hair, body or head zone, and its pixels are "
            "unaccounted in this report")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _load_manifest(result_dir):
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            return json.load(f), None
    except (OSError, ValueError, TypeError) as e:
        return None, f"manifest.json unreadable: {e}"


def _layer_rgba(result_dir, layer):
    import numpy as np
    from PIL import Image
    path = os.path.join(result_dir, layer.get("file") or "")
    with Image.open(path) as img:
        return np.array(img.convert("RGBA"))


def _components(mask):
    import numpy as np
    from scipy import ndimage
    lab, _n = ndimage.label(mask, structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        comp = lab == i
        out.append({"mask": comp, "px": int(comp.sum()),
                    "bbox": [int(sl[1].start), int(sl[0].start),
                             int(sl[1].stop), int(sl[0].stop)]})
    return sorted(out, key=lambda c: -c["px"])


def _crop(mask, bbox, pad):
    """(cropped mask, y slice, x slice) around bbox+pad."""
    h, w = mask.shape
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(w, bbox[2] + pad)
    y1 = min(h, bbox[3] + pad)
    return mask[y0:y1, x0:x1], slice(y0, y1), slice(x0, x1)


def judge_hair_purity(result_dir, out_dir):
    """Run the B5 prototype; write disposition PNGs + report.json
    under ``out_dir`` and return the report dict."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    report = {"dir": result_dir, "out": out_dir, "problems": [],
              "views": []}
    os.makedirs(out_dir, exist_ok=True)
    manifest, problem = _load_manifest(result_dir)
    if problem:
        report["problems"].append(problem)
        _write_report(report, out_dir)
        return report
    if not isinstance(manifest, dict):
        report["problems"].append(
            f"manifest.json is not a JSON object (got "
            f"{type(manifest).__name__}); nothing judged -- "
            "re-split, or restore the original manifest")
        _write_report(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        report["problems"].append(
            "manifest.json layers is not a list of layer objects; "
            "nothing judged -- re-split, or restore the "
            "original manifest")
        _write_report(report, out_dir)
        return report

    # Shape-validate entries first (cycle 5200, mirror of
    # hair-base 5199): a string layer or an int name crashed
    # on .get()/strip, and a nameless layer was carried as
    # "?".  Unusable entries are named and skipped; the
    # healthy hair still judges.
    entries = []
    for layer in layers:
        if not isinstance(layer, dict):
            report["problems"].append(
                f"layer entry {layer!r} is not an object; "
                "skipped, not judged")
            continue
        name = layer.get("name")
        if not isinstance(name, str) or not name.strip():
            report["problems"].append(
                f"layer with unusable name {name!r} skipped, "
                "not judged")
            continue
        fname = layer.get("file")
        if not isinstance(fname, str) or not fname.strip():
            report["problems"].append(
                f"{name}: unusable file {fname!r}; skipped, "
                "not judged")
            continue
        entries.append({"name": name, "file": fname,
                        "layer": layer})

    # Face geometry must be a usable box (cycle 5200): a
    # string/NaN face_box crashed, a reversed one put the
    # chin/face height in nonsense places unnamed.  An
    # unusable recorded box is named and dropped; the face
    # layer (or the weak hair-top band) still anchors.
    raw_box = manifest.get("face_box")
    face_box_all = _usable_box(raw_box)
    if raw_box is not None and face_box_all is None:
        report["problems"].append(
            f"manifest face_box {raw_box!r} is unusable (not "
            "four finite numbers with positive extent); not "
            "used as head-zone geometry")

    # Inspect plates before judging any of them (cycle 5200):
    # regular file, decodable, carrying alpha, then
    # canvas-sized -- or the modal plate size when the canvas
    # record is unusable, itself named.  An alpha-less face
    # converted to a full-canvas opaque slab so the head
    # zone covered the whole canvas and a leg island read
    # hair-plausible, an alpha-less hair layer was judged as
    # a whole-canvas slab, a thumbnail body layer was
    # silently dropped from the receivers, and a thumbnail
    # hair layer listed first set the view shape; excluded
    # plates are neither judged, nor head zone, nor body
    # receivers, nor root connectors.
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
                "regular file; skipped, not judged")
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
                "judged, not head zone and not a receiver")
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

    # RGBA from usable plates only.  A duplicate name keeps
    # the first usable plate: two "front hair" layers
    # overwrote each other in the name map, so the duplicate
    # plate was judged twice and the original lost (cycle
    # 5200).
    rgba_by_name = {}
    layer_by_name = {}
    for cand in candidates:
        name = cand["name"]
        if cand["size"] != expected:
            report["problems"].append(
                f"{name}: file {cand['file']!r} is "
                f"{cand['size'][0]}x{cand['size'][1]}, not the "
                f"{expected[0]}x{expected[1]} "
                f"{'canvas' if canvas is not None else 'plate size'}; "
                "layers are full-canvas plates -- skipped, not "
                "judged in thumbnail coordinates, not head "
                "zone and not a receiver")
            continue
        if name in rgba_by_name:
            report["problems"].append(
                f"{name}: duplicate layer name; keeping the "
                "first usable plate, this one skipped so it "
                "cannot overwrite or double-judge the first")
            continue
        try:
            rgba_by_name[name] = _layer_rgba(
                result_dir, cand["layer"])
            layer_by_name[name] = cand["layer"]
        except Exception as e:                     # noqa: BLE001
            report["problems"].append(f"{name}: unreadable ({e})")

    views = {}
    seen_names = set()
    for entry in entries:
        name = entry["name"]
        if name not in rgba_by_name or name in seen_names:
            continue
        seen_names.add(name)
        parsed = parse_layer_name(name)
        # An unknown layer (a user-combined "front hair
        # combined", a bare "hair", a lookalike) is a joined
        # piece this judge cannot place: named, never silently
        # dropped while the view's other hair judges clean
        # (cycle 5264; the stored sheet's front view holds
        # only "front hair combined" beside its back hair, and
        # it vanished with problems []).  Checked before the
        # twin skip so an unknown _inpainted twin is named
        # too; an unusable plate is already named above and
        # never reaches here, so it is not named twice.
        # A join under a known name is named beside the
        # unknown test (cycle 5285): "front hair"
        # combined_from front+back hair judged as clean
        # front hair, a kind-combined face anchored the
        # head zone and a joined leg received body-suspect
        # proposals, all with problems [].  The record that
        # supplied the usable plate decides, so an unusable
        # joined plate is named only for its plate and a
        # skipped duplicate join only as a duplicate.
        joined = _joined_problem(name, layer_by_name[name])
        if parsed["base"] is None or joined:
            if parsed["base"] is None:
                report["problems"].append(
                    f"{name}: unknown taxonomy class -- a "
                    "combined or lookalike layer is not "
                    "judged as hair, body or head zone, and "
                    "its pixels are unaccounted in this "
                    "report")
            if joined:
                report["problems"].append(joined)
            continue
        if parsed["inpainted"]:
            continue
        views.setdefault(parsed["view"], []).append(
            (name, parsed, rgba_by_name[name]))

    for view, entries in views.items():
        hair_entries = [(n, p, r) for n, p, r in entries
                        if p["base"] in _HAIR_BASES]
        if not hair_entries:
            continue
        shape = (expected[1], expected[0])
        # Hair base is B4's subject, never judged here, but it
        # IS the underlay connecting strands to the head (sheet
        # back view has strands + base and no back-hair layer),
        # so its components join the root graph as connectors
        # only.  A spanning base cannot vouch cleanly.
        connector_entries = [(n, p, r) for n, p, r in entries
                             if p["base"] == "hair base"]
        excluded_base = len(connector_entries)
        face_mask = np.zeros(shape, bool)
        body_id = np.zeros(shape, np.int32)
        body_names = []
        for name, parsed, rgba in entries:
            mask = rgba[..., 3] > CLAIM_ALPHA
            if parsed["base"] == "face":
                face_mask |= mask
            elif parsed["base"] in _BODY_BASES:
                body_names.append(name)
                body_id[mask] = len(body_names)  # 1-based
        face_box = face_box_all if view is None else None

        hair_union = np.zeros(shape, bool)
        comps = []          # dicts with layer/mask/bbox/px/rgba ref
        for name, _p, rgba, judged in (
                [(n, p, r, True) for n, p, r in hair_entries]
                + [(n, p, r, False)
                   for n, p, r in connector_entries]):
            claimed = rgba[..., 3] > CLAIM_ALPHA
            hair_union |= claimed
            for comp in _components(claimed):
                comp["layer"] = name
                comp["rgba"] = rgba
                comp["judged"] = judged
                comps.append(comp)
        if not comps:
            report["problems"].append(
                f"view {view}: hair layers claim no pixels")
            continue

        # --- head anchor -------------------------------------
        if face_mask.any() or face_box:
            anchor = "face"
            head_zone = face_mask.copy()
            if face_box:
                x0, y0, x1, y1 = [int(round(v)) for v in face_box]
                head_zone[max(0, y0):y1, max(0, x0):x1] = True
                chin, face_h = float(face_box[3]), \
                    float(face_box[3] - face_box[1])
                head_w = float(face_box[2] - face_box[0])
            else:
                ys, xs = np.nonzero(face_mask)
                chin = float(ys.max() + 1)
                face_h = float(ys.max() - ys.min() + 1)
                head_w = float(xs.max() - xs.min() + 1)
        else:
            anchor = "hair-top-band (weak: no face in view)"
            ys, xs = np.nonzero(hair_union)
            top, bottom = int(ys.min()), int(ys.max() + 1)
            face_h = max(1.0, 0.2 * (bottom - top))
            chin = top + face_h
            head_w = float(xs.max() - xs.min() + 1)
            head_zone = hair_union.copy()
            head_zone[int(chin):, :] = False
        margin = max(2, int(round(0.04 * head_w))) if head_w else 3
        head_zone = ndimage.binary_dilation(
            head_zone, iterations=margin)

        # --- component graph ---------------------------------
        hair_id = np.zeros(shape, np.int32)
        # Connectors painted first: judged components win
        # overlaps, else the base paints over the very edges
        # that root a strand (schoolgirl strand 04).
        for i in sorted(range(len(comps)),
                        key=lambda i: comps[i]["judged"]):
            hair_id[comps[i]["mask"]] = i + 1
        for i, comp in enumerate(comps):
            comp["spanning"] = (
                comp["bbox"][3] - comp["bbox"][1] > 3 * face_h
                and int((np.nonzero(comp["mask"])[0]
                         > chin + 2 * face_h).sum())
                >= max(50, 0.05 * comp["px"]))
            crop, ys_, xs_ = _crop(comp["mask"], comp["bbox"], 3)
            ring = ndimage.binary_dilation(crop, iterations=2) \
                & ~crop
            comp["head_touch"] = bool(
                (comp["mask"] & head_zone).any())
            near = np.unique(hair_id[ys_, xs_][ring])
            comp["hair_neighbours"] = {
                int(j) - 1 for j in near if j and int(j) - 1 != i}
            body_ring = body_id[ys_, xs_][ring]
            body_ring = body_ring[body_ring > 0]
            comp["body_adj_px"] = int(len(body_ring))
            comp["body_receiver"] = None
            if len(body_ring):
                top_id = int(np.bincount(body_ring).argmax())
                comp["body_receiver"] = body_names[top_id - 1]
                comp["body_receiver_px"] = int(
                    (body_ring == top_id).sum())
            comp["body_overlap_px"] = int(
                (body_id[comp["mask"]] > 0).sum())
            comp["hair_adj_px"] = int(
                (hair_id[ys_, xs_][ring] > 0).sum())

        def bfs(allow_spanning_conduit):
            rooted = {i for i, c in enumerate(comps)
                      if c["head_touch"]}
            frontier = [i for i in rooted
                        if allow_spanning_conduit
                        or not comps[i]["spanning"]]
            while frontier:
                nxt = []
                for i in frontier:
                    for j in comps[i]["hair_neighbours"]:
                        if j not in rooted:
                            rooted.add(j)
                            if allow_spanning_conduit \
                                    or not comps[j]["spanning"]:
                                nxt.append(j)
                frontier = nxt
            return rooted

        clean_rooted = bfs(False)
        any_rooted = bfs(True)

        # --- dispositions ------------------------------------
        disp_masks = {d: np.zeros(shape + (4,), np.uint8)
                      for d in DISPOSITIONS}
        layer_rows = {}
        suspect_rows = []
        move_rows = []
        for i, comp in enumerate(comps):
            if not comp["judged"]:
                continue            # hair-base connector only
            if comp["px"] <= SPECK_MAX_PX:
                disp = "debris"
            elif i in clean_rooted:
                disp = "hair-plausible"
            elif i in any_rooted:
                disp = "rooted-through-spanning"
            elif (comp["body_adj_px"] > 0
                    and comp["body_adj_px"] >= comp["hair_adj_px"]) \
                    or (comp["bbox"][1] > chin + 2 * face_h
                        and not comp["hair_neighbours"]):
                disp = "body-suspect"
            else:
                disp = "unresolved"
            comp["disposition"] = disp
            disp_masks[disp][comp["mask"]] = \
                comp["rgba"][comp["mask"]]
            row = layer_rows.setdefault(comp["layer"], {
                "name": comp["layer"], "claimed_px": 0,
                "components": 0,
                "disposition_px": {d: 0 for d in DISPOSITIONS}})
            row["claimed_px"] += comp["px"]
            row["components"] += 1
            row["disposition_px"][disp] += comp["px"]
            if disp == "body-suspect":
                # Per-component move evidence for the apply
                # stage (cycle 5304): the aggregated disposition
                # PNG cannot say which hair layer a px came from
                # or which body section receives it, so each
                # body-suspect component is written separately
                # in original colours with its named receiver.
                moves_dir = os.path.join(out_dir, "moves")
                os.makedirs(moves_dir, exist_ok=True)
                fname = (f"{view or 'single'}_"
                         f"{_safe(comp['layer'])}_"
                         f"{len(move_rows):03d}.png")
                move_img = np.zeros(shape + (4,), np.uint8)
                move_img[comp["mask"]] = \
                    comp["rgba"][comp["mask"]]
                Image.fromarray(move_img).save(
                    os.path.join(moves_dir, fname))
                def _median(rgba, mask):
                    return [round(float(v), 1) for v in
                            np.median(rgba[..., :3][mask], axis=0)]
                receiver_rgba = rgba_by_name.get(
                    comp["body_receiver"]) \
                    if comp["body_receiver"] else None
                move_rows.append({
                    "layer": comp["layer"], "px": comp["px"],
                    "bbox": comp["bbox"],
                    "receiver": comp["body_receiver"],
                    "file": f"moves/{fname}",
                    "median_rgb": _median(comp["rgba"],
                                          comp["mask"]),
                    "receiver_median_rgb": (
                        _median(receiver_rgba,
                                receiver_rgba[..., 3]
                                > CLAIM_ALPHA)
                        if receiver_rgba is not None
                        and (receiver_rgba[..., 3]
                             > CLAIM_ALPHA).any() else None),
                })
            if comp["px"] >= 50 and (
                    disp != "hair-plausible" or comp["spanning"]):
                suspect_rows.append({
                    "layer": comp["layer"], "px": comp["px"],
                    "bbox": comp["bbox"], "disposition": disp,
                    "spanning": comp["spanning"],
                    "px_below_chin_plus_2face": int(
                        (np.nonzero(comp["mask"])[0]
                         > chin + 2 * face_h).sum()),
                    "body_adj_px": comp["body_adj_px"],
                    "hair_adj_px": comp["hair_adj_px"],
                    "body_overlap_px": comp["body_overlap_px"],
                    "body_receiver": comp["body_receiver"],
                })
        for row in layer_rows.values():
            row["accounted_px"] = sum(row["disposition_px"].values())
            row["accounting_ok"] = \
                row["accounted_px"] == row["claimed_px"]

        prefix = (view or "single") + "_hair"
        files = {}
        for disp, img in disp_masks.items():
            if (img[..., 3] > CLAIM_ALPHA).any():
                fname = f"{prefix}_{disp}.png"
                Image.fromarray(img).save(
                    os.path.join(out_dir, fname))
                files[disp] = fname
        report["views"].append({
            "view": view, "anchor": anchor,
            "chin_y": chin, "face_height": face_h,
            "hair_base_connector_layers": excluded_base,
            "layers": sorted(layer_rows.values(),
                             key=lambda r: -r["claimed_px"]),
            "suspect_rows": sorted(
                suspect_rows, key=lambda r: -r["px"]),
            "body_suspect_moves": move_rows,
            "files": files,
        })

    # Omission is named even beside other problems (cycle
    # 5264): combined-only or all-unusable hair otherwise
    # reads as if some other hair judged.
    if not report["views"]:
        report["problems"].append(
            "no hair layers judged -- nothing to judge "
            "(omission, not a clean pass)")
    _write_report(report, out_dir)
    return report


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"hair-purity prototype: {report['dir']}"]
    for problem in report["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    for view in report["views"]:
        lines.append(
            f"  view {view['view'] or 'single'} "
            f"(anchor {view['anchor']}, chin y={view['chin_y']:.0f}, "
            f"face height {view['face_height']:.0f}px"
            + (f", {view['hair_base_connector_layers']} hair-base "
               "layer(s) as root connectors only -- B4 subject, not judged"
               if view["hair_base_connector_layers"] else "")
            + "):")
        for row in view["layers"]:
            disp = row["disposition_px"]
            lines.append(
                f"    {row['name']}: {row['claimed_px']}px in "
                f"{row['components']} components -> "
                + ", ".join(f"{d} {disp[d]}px"
                            for d in DISPOSITIONS if disp[d])
                + f"; accounting "
                  f"{'OK' if row['accounting_ok'] else 'MISMATCH'}")
        for s in view["suspect_rows"]:
            lines.append(
                f"      {s['disposition']}"
                + (" SPANNING" if s["spanning"] else "")
                + f": {s['layer']} {s['px']}px bbox {s['bbox']}, "
                  f"{s['px_below_chin_plus_2face']}px below "
                  f"chin+2xface, body-adj {s['body_adj_px']}px"
                  + (f" (receiver {s['body_receiver']})"
                     if s["body_receiver"] else "")
                  + f", hair-adj {s['hair_adj_px']}px, "
                    f"body-overlap {s['body_overlap_px']}px")
    lines.append(f"  prototype output: {report['out']} "
                 "(input folder untouched; split applies "
                 "body-suspect moves only behind --clean-hair)")
    return "\n".join(lines)


def apply_hair_purity(result_dir, evidence_dir=None):
    """Move body-suspect hair components to their body section.

    Loop cycle 5304 (research queue item 2, third Batch B
    wiring step): judge the written layers of ``result_dir``
    and, only when the judge names no problems, move each
    ``body-suspect`` component that names a body receiver out
    of its hair layer into that receiver, original colours,
    only where the receiver does not already claim (alpha >
    12).  Withheld whole, pixels staying visible in the hair
    layer: a body-suspect component with no named receiver
    (geometry condemns it as not-hair but cannot say whose it
    is), one judged under the weak hair-top-band anchor, one
    whose receiver is ``hands`` (B2 verdict pending), and one
    whose median colour is far from its receiver's median
    (> 60, foreign-carve's receiver line): geometry alone
    cannot tell long hair falling beside the body from a body
    mass stolen into hair, and the cycle-5304 stored
    measurement showed pink hair beside topwear/arm/leg
    moving into those sections without the colour guard,
    while the grey leg/boot masses stolen into back hair sit
    within the line of their leg/footwear receivers, and one
    taller than a face height: a mass that tall is a stolen
    body part spanning sections (the stored strand 01 shin
    mass rehomes whole into footwear by adjacency), so it
    needs decomposition/redraw (queue items 3/5), not a
    whole-component rehome.
    Hair-plausible (spanning giants included),
    rooted-through-spanning, unresolved and debris px are
    counted and kept.  Duplicate judged hair names refuse the
    whole apply.  Returns a summary dict; ``applied`` False
    means no file was modified.
    """
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "changed": [], "receivers": {},
               "moved_px": 0, "added_px": 0,
               "overlap_skipped_px": 0, "withheld_px": 0,
               "withheld": {}, "kept_px": {},
               "problems": []}
    manifest, problem = _load_manifest(result_dir)
    if problem or not isinstance(manifest, dict) \
            or not isinstance(manifest.get("layers"), list):
        summary["problems"].append(
            problem or "manifest.json is not a usable layer "
            "manifest; hair purity not applied")
        return summary
    records = {}
    for layer in manifest["layers"]:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            records.setdefault(layer["name"], []).append(layer)

    own_tmp = evidence_dir is None
    judge_dir = evidence_dir or tempfile.mkdtemp(
        prefix="amvcharsplit_hairpurity_")
    try:
        report = judge_hair_purity(result_dir, judge_dir)
        if report["problems"]:
            summary["problems"] = list(report["problems"])
            return summary
        judged_names = [row["name"] for view in report["views"]
                        for row in view["layers"]]
        dupes = sorted({n for n in judged_names
                        if judged_names.count(n) > 1})
        if dupes:
            summary["problems"].append(
                "duplicate judged hair name(s) "
                + ", ".join(dupes)
                + "; hair purity not applied (a name-only "
                "mapping could clean the wrong plate)")
            return summary
        for view in report["views"]:
            for row in view["layers"]:
                for disp, px in row["disposition_px"].items():
                    if disp != "body-suspect" and px:
                        summary["kept_px"][disp] = \
                            summary["kept_px"].get(disp, 0) + px

        def _withhold_reason(view, move):
            if not move["receiver"]:
                return "no-receiver"
            if view["anchor"] != "face":
                return "weak-anchor"
            if parse_layer_name(move["receiver"])["base"] \
                    == "hands":
                return "hands-receiver-pending-b2"
            if move["bbox"][3] - move["bbox"][1] \
                    > view["face_height"]:
                return "mass-too-tall-needs-decomposition"
            comp_med = move.get("median_rgb")
            recv_med = move.get("receiver_median_rgb")
            if not comp_med or not recv_med or sum(
                    (a - b) ** 2 for a, b in
                    zip(comp_med, recv_med)) ** 0.5 > 60:
                return "receiver-colour-mismatch"
            return None

        moves = [(view, move) for view in report["views"]
                 for move in view["body_suspect_moves"]]
        applied_moves = [(v, m) for v, m in moves
                         if _withhold_reason(v, m) is None]
        needed = sorted({m["layer"] for _v, m in applied_moves}
                        | {m["receiver"]
                           for _v, m in applied_moves})
        missing = [n for n in needed
                   if len(records.get(n, [])) != 1]
        if missing:
            summary["problems"].append(
                "hair/receiver layer(s) without exactly one "
                "manifest record: "
                + ", ".join(sorted(set(missing)))
                + "; hair purity not applied")
            return summary
        for view, move in moves:
            reason = _withhold_reason(view, move)
            if reason is not None:
                summary["withheld_px"] += move["px"]
                agg = summary["withheld"].setdefault(
                    move["layer"],
                    {"px": 0, "reasons": {}})
                agg["px"] += move["px"]
                agg["reasons"][reason] = \
                    agg["reasons"].get(reason, 0) + move["px"]

        plates = {}

        def _plate(name):
            if name not in plates:
                plates[name] = np.array(Image.open(os.path.join(
                    result_dir,
                    records[name][0]["file"])).convert("RGBA"))
            return plates[name]

        for _view, move in applied_moves:
            donor = _plate(move["layer"])
            receiver = _plate(move["receiver"])
            comp = np.array(Image.open(os.path.join(
                judge_dir, move["file"])).convert("RGBA"))
            claim = comp[..., 3] > CLAIM_ALPHA
            add = claim & ~(receiver[..., 3] > CLAIM_ALPHA)
            receiver[add] = comp[add]
            donor[claim] = 0
            summary["moved_px"] += int(claim.sum())
            summary["added_px"] += int(add.sum())
            summary["overlap_skipped_px"] += int(
                (claim & ~add).sum())
            agg = summary["receivers"].setdefault(
                move["receiver"],
                {"px": 0, "donors": {}, "added_px": 0})
            agg["px"] += int(claim.sum())
            agg["added_px"] += int(add.sum())
            agg["donors"][move["layer"]] = \
                agg["donors"].get(move["layer"], 0) \
                + int(claim.sum())
            for name in (move["layer"], move["receiver"]):
                if name not in summary["changed"]:
                    summary["changed"].append(name)
        summary["changed"].sort()
        summary["emptied"] = sorted(
            name for name in summary["changed"]
            if not (plates[name][..., 3] > CLAIM_ALPHA).any())
        for name in summary["changed"]:
            Image.fromarray(plates[name]).save(os.path.join(
                result_dir, records[name][0]["file"]))
        # The shipped manifest must describe the shipped
        # files (mirror of debris 5301 / foreign 5303).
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
            summary["records"][name] = {
                "pixels": record["pixels"],
                "bbox": record["bbox"]}
        with open(os.path.join(result_dir, "manifest.json"),
                  "w") as f:
            json.dump(manifest, f, indent=2)
        summary["applied"] = True
        return summary
    finally:
        if own_tmp:
            shutil.rmtree(judge_dir, ignore_errors=True)
