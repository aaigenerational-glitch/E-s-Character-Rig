"""Strand segmentation without vertical bands (audit B6).

The pipeline's strand cut falls back to six vertical bands
when line-art separators are not separable (split.py
``fallback_bands``): a diagonal lock is then sliced by x
coordinate, so one animatable lock becomes pieces of several
"strands" and each band mixes whatever locks cross it -- the
joined/mixed-piece defect John bans.  This prototype
re-separates the stored front-hair territory (front hair +
existing hair strands, per view) on a COPY of a stored result
-- the result folder is never modified -- using mask geometry
only, never x bands:

- line valleys: pixels far darker than the territory's median
  luminance are line-art candidates; dilated, they are
  barriers seeds may not cross and watershed boundaries pay
  a heavy toll to leave, so cuts settle on drawn separators.
- distance-transform seeds: the territory minus barriers,
  eroded, leaves one seed per lock core (a diagonal lock's
  core is one connected ridge however far it travels in x).
- watershed assignment: multi-source Dijkstra over territory
  pixels, entering cost rising on line pixels and in narrow
  necks (1/EDT), so each pixel joins the lock whose core
  reaches it through wide, line-free hair.  Every strand is
  one connected component by construction.
- tiny strands merge into the neighbour they share the
  longest border with (adjacency, not nearest centroid), and
  the count is capped the same way.
- unrooted islands (no touching/near chain back to the head
  zone, B5's rule) are excluded and counted, never stranded:
  the full-body leg-territory "strands" must not be re-cut
  into prettier leg pieces.  Specks <=5px are debris.
- if no separation is found the honest output is ONE grouped
  strand (also always written as the grouped-strands option),
  never vertical bands.

Every territory px (alpha > 12, QA's line) lands in exactly
one of strand / excluded-island / debris; accounting is
asserted.  The report compares against the stored strands:
count, best-overlap IoU per new strand, and what share of
internal boundary pixels sit on/near line art (new vs
stored).  Prototype only; NOT wired into the split pipeline.

``python -m amvcharsplit strand-sep <result_dir> [--out DIR]
[--json]`` (default out: ``<result_dir>_strand_sep/`` beside
the result folder).

Unusable inputs are named problems, never separated (loop
cycle 5201, mirroring debris 5196 / neck-clean 5197 /
face-plate 5198 / hair-base 5199 / hair-purity 5200): a list
manifest, string layers/layer and an int layer name crashed
the separator with AttributeError, a string/NaN face_box
crashed it while a reversed one anchored the head zone in a
nonsense place unnamed, an alpha-less flattened face
converted to a full-canvas opaque slab so the head zone
covered the whole canvas and the leg-territory strand island
rooted and was re-stranded instead of excluded, an
alpha-less front hair was separated as a whole-canvas slab,
a thumbnail front hair listed first set the view shape so
the healthy canvas-sized strand was skipped and the
thumbnail judged in its own coordinates, a thumbnail face
was silently dropped from the head anchor, a nameless layer
was silently carried as "?", two layers named "front hair"
overwrote each other so the duplicate plate was judged
twice and the original lost, and an unreadable manifest
wrote no report.json.  Plates must be regular files,
decodable, canvas-sized (or the modal plate size when the
canvas record is unusable, itself a named problem) and
carrying alpha; the face box must be four finite numbers
with positive extent; excluded plates are neither territory,
nor head zone, duplicate names keep the first usable plate,
and the healthy hair still separates.  report.json is
written even when nothing separates.  An unknown layer
(combined/lookalike, cycle 5264) is likewise a named
problem, never silently dropped -- a view whose only front
hair is combined no longer vanishes unnamed.  A join
recorded under a known name (``front hair`` combined_from
front+back hair, or kind ``combined``, cycle 5285, mirror
of strict QA gate 10) is named too and excluded from
territory and head zone alike; a single-constituent
combine is a rename and stays clean.
"""
import heapq
import json
import os

from .neckclean import _canvas_size, _usable_box
from .taxonomy import parse_layer_name

CLAIM_ALPHA = 12
SPECK_MAX_PX = 5
MAX_STRANDS = 16
_PALETTE = [(230, 60, 60), (60, 200, 90), (70, 120, 240),
            (240, 200, 50), (200, 80, 220), (50, 210, 210),
            (250, 140, 40), (150, 220, 80), (240, 110, 170),
            (120, 160, 250), (180, 130, 70), (90, 230, 160),
            (220, 90, 110), (100, 200, 240), (210, 210, 90),
            (170, 110, 240)]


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
            "piece, not its own section; not strand "
            "territory or head zone, and its pixels are "
            "unaccounted in this report")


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


def _boundary_line_share(labels, line_near):
    """Share of internal boundary px on/near line art.

    ``labels`` >0 inside the territory; a boundary px has a
    4-neighbour with a different positive label.
    """
    import numpy as np
    boundary = np.zeros(labels.shape, bool)
    for a, b in ((labels[:, :-1], labels[:, 1:]),
                 (labels[:-1, :], labels[1:, :])):
        diff = (a != b) & (a > 0) & (b > 0)
        if a.shape == labels[:, :-1].shape:
            boundary[:, :-1] |= diff
            boundary[:, 1:] |= diff
        else:
            boundary[:-1, :] |= diff
            boundary[1:, :] |= diff
    n = int(boundary.sum())
    if not n:
        return {"boundary_px": 0, "on_line_share": None}
    return {"boundary_px": n,
            "on_line_share": round(
                float((boundary & line_near).sum()) / n, 4)}


def _separate(territory, line, force_grouped=None):
    """Watershed strand labels over ``territory``.

    Returns (labels int32, seed_info).  Labels 1..n, 0 outside.
    """
    import numpy as np
    from scipy import ndimage

    area = int(territory.sum())
    if force_grouped:
        labels = np.zeros(territory.shape, np.int32)
        labels[territory] = 1
        return labels, {"erosion_k": 0, "seeds": 0,
                        "grouped_only": True,
                        "grouped_reason": force_grouped}
    barrier = ndimage.binary_dilation(line, iterations=1) \
        & territory
    core = territory & ~barrier
    min_seed = max(6, int(round(0.003 * area)))
    base_k = min(6, max(1, int(round(area ** 0.5 / 16))))
    seeds, used_k = [], 0
    # Erosion near the scale-derived base: stronger erosion
    # kills thin locks and merges the rest into the biggest
    # core (schoolgirl k=7 -> 2 seeds for a whole fringe);
    # weaker leaves shading-neck fragments.  Stored cutouts
    # carry little line art (69 line px on schoolgirl), so
    # mask necks, not drawn lines, do most of the work here.
    order = [base_k]
    for d in (1, 2, 3, 4):
        order += [base_k + d, base_k - d]
    for k in [k for k in order if k >= 1]:
        eroded = ndimage.binary_erosion(core, iterations=k) \
            if k else core
        cand = [c for c in _components(eroded)
                if c["px"] >= min_seed]
        if 2 <= len(cand) <= MAX_STRANDS:
            seeds, used_k = cand, k
            break
        if len(cand) >= 2 and not seeds:
            seeds, used_k = cand, k     # over cap; merges fix it
    if len(seeds) < 2:
        labels = np.zeros(territory.shape, np.int32)
        labels[territory] = 1
        return labels, {"erosion_k": 0, "seeds": len(seeds),
                        "grouped_only": True,
                        "grouped_reason": "no separable lock "
                        "cores at any erosion"}

    edt = ndimage.distance_transform_edt(territory)
    labels = np.zeros(territory.shape, np.int32)
    dist = np.full(territory.shape, np.inf)
    heap = []
    for i, seed in enumerate(seeds, 1):
        ys, xs = np.nonzero(seed["mask"])
        for y, x in zip(ys.tolist(), xs.tolist()):
            labels[y, x] = i
            dist[y, x] = 0.0
            heapq.heappush(heap, (0.0, y, x))
    h, w = territory.shape
    while heap:
        d, y, x = heapq.heappop(heap)
        if d > dist[y, x]:
            continue
        lab = labels[y, x]
        for ny, nx in ((y - 1, x), (y + 1, x),
                       (y, x - 1), (y, x + 1)):
            if not (0 <= ny < h and 0 <= nx < w) \
                    or not territory[ny, nx]:
                continue
            cost = 1.0 + (6.0 if line[ny, nx] else 0.0) \
                + 2.0 / (edt[ny, nx] + 0.5)
            nd = d + cost
            if nd < dist[ny, nx] - 1e-9:
                dist[ny, nx] = nd
                labels[ny, nx] = lab
                heapq.heappush(heap, (nd, ny, nx))

    # Kept fragments detached from every seed (rooted only by
    # a <=2px chain) are unreachable by the flood: a substantial
    # one becomes its own strand, a small one joins the nearest
    # strand.  No kept px may stay unlabelled.
    unlabelled = territory & (labels == 0)
    if unlabelled.any():
        min_area0 = max(60, int(round(0.02 * area)))
        nxt = int(labels.max()) + 1
        small = np.zeros(territory.shape, bool)
        for comp in _components(unlabelled):
            if comp["px"] >= min_area0:
                labels[comp["mask"]] = nxt
                nxt += 1
            else:
                small |= comp["mask"]
        if small.any():
            _d, idx = ndimage.distance_transform_edt(
                labels == 0, return_indices=True)
            labels[small] = labels[tuple(
                ax[small] for ax in idx)]

    # Merge tiny / over-cap strands into the neighbour sharing
    # the longest border -- adjacency, never x position.
    min_area = max(25, int(round(0.01 * area)))
    while True:
        ids, counts = np.unique(labels[labels > 0],
                                return_counts=True)
        if len(ids) <= 1:
            break
        sizes = dict(zip(ids.tolist(), counts.tolist()))
        small = [i for i in ids.tolist()
                 if sizes[i] < min_area]
        if not small and len(ids) <= MAX_STRANDS:
            break
        victim = min(small or ids.tolist(),
                     key=lambda i: sizes[i])
        borders = {}
        for a, b in ((labels[:, :-1], labels[:, 1:]),
                     (labels[:-1, :], labels[1:, :])):
            for x_, y_ in ((a, b), (b, a)):
                sel = (x_ == victim) & (y_ > 0) & (y_ != victim)
                if sel.any():
                    vals, cnts = np.unique(y_[sel],
                                           return_counts=True)
                    for v, c in zip(vals.tolist(),
                                    cnts.tolist()):
                        borders[v] = borders.get(v, 0) + c
        if not borders:
            break
        labels[labels == victim] = max(borders,
                                       key=borders.get)
    # Renumber left-to-right by centroid x (naming only; the
    # separation itself never used x).
    ids = [i for i in np.unique(labels) if i > 0]
    ids.sort(key=lambda i: float(
        np.nonzero(labels == i)[1].mean()))
    remap = np.zeros(int(labels.max()) + 1, np.int32)
    for new, old in enumerate(ids, 1):
        remap[old] = new
    return remap[labels], {"erosion_k": used_k,
                            "seeds": len(seeds),
                            "grouped_only": False}


def separate_strands(result_dir, out_dir):
    """Run the B6 prototype; write strand PNGs + report.json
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
            f"{type(manifest).__name__}); nothing separated -- "
            "re-split, or restore the original manifest")
        _write_report(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        report["problems"].append(
            "manifest.json layers is not a list of layer objects; "
            "nothing separated -- re-split, or restore the "
            "original manifest")
        _write_report(report, out_dir)
        return report

    # Shape-validate entries first (cycle 5201, mirror of
    # hair-purity 5200): a string layer or an int name crashed
    # on .get()/strip, and a nameless layer was carried as
    # "?".  Unusable entries are named and skipped; the
    # healthy hair still separates.
    entries = []
    for layer in layers:
        if not isinstance(layer, dict):
            report["problems"].append(
                f"layer entry {layer!r} is not an object; "
                "skipped, not separated")
            continue
        name = layer.get("name")
        if not isinstance(name, str) or not name.strip():
            report["problems"].append(
                f"layer with unusable name {name!r} skipped, "
                "not separated")
            continue
        fname = layer.get("file")
        if not isinstance(fname, str) or not fname.strip():
            report["problems"].append(
                f"{name}: unusable file {fname!r}; skipped, "
                "not separated")
            continue
        entries.append({"name": name, "file": fname,
                        "layer": layer})

    # Face geometry must be a usable box (cycle 5201): a
    # string/NaN face_box crashed, a reversed one anchored
    # the head zone in nonsense places unnamed.  An unusable
    # recorded box is named and dropped; the face layer (or
    # the weak territory-top band) still anchors.
    raw_box = manifest.get("face_box")
    face_box_all = _usable_box(raw_box)
    if raw_box is not None and face_box_all is None:
        report["problems"].append(
            f"manifest face_box {raw_box!r} is unusable (not "
            "four finite numbers with positive extent); not "
            "used as head-zone geometry")

    # Inspect plates before separating any of them (cycle
    # 5201): regular file, decodable, carrying alpha, then
    # canvas-sized -- or the modal plate size when the canvas
    # record is unusable, itself named.  An alpha-less face
    # converted to a full-canvas opaque slab so the head
    # zone covered the whole canvas and the leg island
    # rooted, an alpha-less front hair was separated as a
    # whole-canvas slab, a thumbnail front hair listed first
    # set the view shape, and a thumbnail face was silently
    # dropped from the anchor; excluded plates are neither
    # territory nor head zone.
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
                "regular file; skipped, not separated")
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
                "territory and not head zone")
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
    # 5201).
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
                "separated in thumbnail coordinates, not "
                "territory and not head zone")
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
        # piece this separator cannot place: named, never
        # silently dropped (cycle 5264; the stored sheet's
        # front view holds only "front hair combined" as its
        # front hair, so the whole view was skipped with
        # problems [] while side/back separated).  Checked
        # before the twin skip so an unknown _inpainted twin
        # is named too; an unusable plate is already named
        # above and never reaches here, so it is not named
        # twice.
        # A join under a known name is named beside the
        # unknown test (cycle 5285): "front hair"
        # combined_from front+back hair separated as clean
        # strand territory and a kind-combined face anchored
        # the head zone, both with problems [].  The record
        # that supplied the usable plate decides, so an
        # unusable joined plate is named only for its plate
        # and a skipped duplicate join only as a duplicate.
        joined = _joined_problem(name, layer_by_name[name])
        if parsed["base"] is None or joined:
            if parsed["base"] is None:
                report["problems"].append(
                    f"{name}: unknown taxonomy class -- a "
                    "combined or lookalike layer is not "
                    "strand territory or head zone, and its "
                    "pixels are unaccounted in this report")
            if joined:
                report["problems"].append(joined)
            continue
        if parsed["inpainted"]:
            continue
        views.setdefault(parsed["view"], []).append(
            (name, parsed, rgba_by_name[name]))
    for view, entries in views.items():
        terr_entries = [(n, p, r) for n, p, r in entries
                        if p["base"] in ("front hair",
                                         "hair strand")]
        if not terr_entries:
            continue
        shape = (expected[1], expected[0])
        territory = np.zeros(shape, bool)
        composite = np.zeros(shape + (4,), np.uint8)
        stored_labels = np.zeros(shape, np.int32)
        stored_names = []
        # Front hair first, stored strands paint over it.
        for name, parsed, rgba in sorted(
                terr_entries,
                key=lambda e: e[1]["base"] == "hair strand"):
            claimed = rgba[..., 3] > CLAIM_ALPHA
            territory |= claimed
            composite[claimed] = rgba[claimed]
            if parsed["base"] == "hair strand":
                stored_names.append(name)
                stored_labels[claimed] = len(stored_names)
        if not territory.any():
            report["problems"].append(
                f"view {view}: front-hair territory claims no "
                "pixels")
            continue

        # --- root filter (B5 rule) ---------------------------
        face_mask = np.zeros(shape, bool)
        for _n, parsed, rgba in entries:
            if parsed["base"] == "face":
                face_mask |= rgba[..., 3] > CLAIM_ALPHA
        face_box = face_box_all if view is None else None
        if face_mask.any() or face_box:
            anchor = "face"
            head_zone = face_mask.copy()
            if face_box:
                x0, y0, x1, y1 = [int(round(v))
                                  for v in face_box]
                head_zone[max(0, y0):y1, max(0, x0):x1] = True
                head_w = float(face_box[2] - face_box[0])
            else:
                xs = np.nonzero(face_mask)[1]
                head_w = float(xs.max() - xs.min() + 1)
        else:
            anchor = "territory-top-band (weak: no face in view)"
            ys = np.nonzero(territory)[0]
            top, bottom = int(ys.min()), int(ys.max() + 1)
            head_zone = territory.copy()
            head_zone[top + max(1, int(0.2 * (bottom - top))):,
                      :] = False
            head_w = float(np.nonzero(territory)[1].max()
                           - np.nonzero(territory)[1].min() + 1)
        margin = max(2, int(round(0.04 * head_w))) \
            if head_w else 3
        head_zone = ndimage.binary_dilation(head_zone,
                                            iterations=margin)

        comps = _components(territory)
        comp_id = np.zeros(shape, np.int32)
        for i, comp in enumerate(comps):
            comp_id[comp["mask"]] = i + 1
        rooted = {i for i, c in enumerate(comps)
                  if c["px"] > SPECK_MAX_PX
                  and (c["mask"] & head_zone).any()}
        changed = True
        while changed:
            changed = False
            for i, comp in enumerate(comps):
                if i in rooted or comp["px"] <= SPECK_MAX_PX:
                    continue
                ring = ndimage.binary_dilation(
                    comp["mask"], iterations=2) & ~comp["mask"]
                near = {int(j) - 1 for j in
                        np.unique(comp_id[ring]) if j}
                if near & rooted:
                    rooted.add(i)
                    changed = True
        kept = np.zeros(shape, bool)
        excluded_px = debris_px = 0
        excluded_rows = []
        for i, comp in enumerate(comps):
            if comp["px"] <= SPECK_MAX_PX:
                debris_px += comp["px"]
            elif i in rooted:
                kept |= comp["mask"]
            else:
                excluded_px += comp["px"]
                if comp["px"] >= 50:
                    excluded_rows.append(
                        {"px": comp["px"],
                         "bbox": comp["bbox"]})
        if not kept.any():
            report["problems"].append(
                f"view {view}: no rooted front-hair territory "
                f"({excluded_px}px unrooted island(s), "
                f"{debris_px}px debris) -- nothing to separate")
            continue

        # --- line valleys + watershed ------------------------
        lum = (0.299 * composite[..., 0]
               + 0.587 * composite[..., 1]
               + 0.114 * composite[..., 2])
        median_lum = float(np.median(lum[kept]))
        line = kept & (lum < min(0.55 * median_lum,
                                 median_lum - 35.0))
        # Stored front hair is the RESIDUAL after the pipeline
        # already carved strands out, so on some outputs the
        # kept territory is fringe scraps, not a fringe mass
        # (full-body: largest component ~28% of kept).  Cutting
        # scraps into "strands" invents pieces; grouped-only
        # with the reason named is the honest output there.
        kept_comps = _components(kept)
        largest_share = (kept_comps[0]["px"] / int(kept.sum())
                         if kept_comps else 0.0)
        force = None
        if largest_share < 0.5:
            force = (f"kept territory is fragmented scraps "
                     f"(largest component {largest_share:.0%} "
                     f"of kept, {len(kept_comps)} components) "
                     "-- residual after stored strand carve, "
                     "not a separable fringe mass")
        labels, seed_info = _separate(kept, line,
                                      force_grouped=force)
        line_near = ndimage.binary_dilation(line, iterations=1)

        prefix = (view or "single") + "_strand"
        strand_rows, files = [], {}
        colour = np.zeros(shape + (4,), np.uint8)
        for lab in [int(i) for i in np.unique(labels) if i > 0]:
            mask = labels == lab
            ys, xs = np.nonzero(mask)
            fname = f"{prefix}_{lab:02d}.png"
            img = np.zeros(shape + (4,), np.uint8)
            img[mask] = composite[mask]
            Image.fromarray(img).save(os.path.join(out_dir,
                                                   fname))
            files[f"strand {lab:02d}"] = fname
            colour[mask] = _PALETTE[(lab - 1) % len(_PALETTE)] \
                + (255,)
            best = None
            for si, sname in enumerate(stored_names, 1):
                smask = stored_labels == si
                inter = int((mask & smask).sum())
                if inter:
                    iou = inter / int((mask | smask).sum())
                    if best is None or iou > best["iou"]:
                        best = {"stored": sname,
                                "iou": round(iou, 4)}
            strand_rows.append({
                "name": f"hair strand {lab:02d}",
                "px": int(mask.sum()),
                "bbox": [int(xs.min()), int(ys.min()),
                         int(xs.max() + 1), int(ys.max() + 1)],
                "components": len(_components(mask)),
                "best_stored_overlap": best,
            })
        grouped = np.zeros(shape + (4,), np.uint8)
        grouped[kept] = composite[kept]
        Image.fromarray(grouped).save(os.path.join(
            out_dir, f"{prefix}_grouped.png"))
        files["grouped"] = f"{prefix}_grouped.png"
        Image.fromarray(colour).save(os.path.join(
            out_dir, f"{prefix}_colourcoded.png"))
        files["colourcoded"] = f"{prefix}_colourcoded.png"

        territory_px = int(territory.sum())
        strands_px = sum(s["px"] for s in strand_rows)
        accounted = strands_px + excluded_px + debris_px
        report["views"].append({
            "view": view, "anchor": anchor,
            "territory_px": territory_px,
            "kept_px": int(kept.sum()),
            "strands_px": strands_px,
            "excluded_island_px": excluded_px,
            "excluded_islands": sorted(
                excluded_rows, key=lambda r: -r["px"]),
            "debris_px": debris_px,
            "accounting_ok": accounted == territory_px,
            "median_luminance": round(median_lum, 1),
            "line_px": int(line.sum()),
            "seed_info": seed_info,
            "stored_strands": len(stored_names),
            "new_strands": len(strand_rows),
            "boundary_new": _boundary_line_share(labels,
                                                 line_near),
            "boundary_stored": _boundary_line_share(
                stored_labels, line_near),
            "strands": strand_rows,
            "files": files,
        })

    # Omission is named even beside other problems (cycle
    # 5264): combined-only or all-unusable front hair
    # otherwise reads as if some other view separated.
    if not report["views"]:
        report["problems"].append(
            "no front-hair/strand territory separated -- "
            "nothing to separate (omission, not a clean pass)")
    _write_report(report, out_dir)
    return report


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"strand-sep prototype: {report['dir']}"]
    for problem in report["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    for view in report["views"]:
        lines.append(
            f"  view {view['view'] or 'single'} "
            f"(anchor {view['anchor']}): territory "
            f"{view['territory_px']}px -> kept "
            f"{view['kept_px']}px, excluded islands "
            f"{view['excluded_island_px']}px, debris "
            f"{view['debris_px']}px; accounting "
            f"{'OK' if view['accounting_ok'] else 'MISMATCH'}")
        for isl in view["excluded_islands"]:
            lines.append(
                f"    excluded island {isl['px']}px bbox "
                f"{isl['bbox']} (unrooted -- not stranded)")
        info = view["seed_info"]
        lines.append(
            f"    line valleys {view['line_px']}px (median "
            f"luminance {view['median_luminance']}); seeds "
            f"{info['seeds']} at erosion k={info['erosion_k']}"
            + ("; ONE grouped strand, no vertical bands ("
               + info.get("grouped_reason", "no separation")
               + ")" if info["grouped_only"] else "")
            + f"; stored strands {view['stored_strands']} -> "
              f"new {view['new_strands']}")
        for key, label in (("boundary_new", "new"),
                           ("boundary_stored", "stored")):
            b = view[key]
            share = ("n/a" if b["on_line_share"] is None
                     else f"{b['on_line_share']:.0%}")
            lines.append(
                f"    {label} internal boundary "
                f"{b['boundary_px']}px, {share} on/near line "
                "art")
        for s in view["strands"]:
            best = s["best_stored_overlap"]
            lines.append(
                f"    {s['name']}: {s['px']}px bbox {s['bbox']}, "
                f"{s['components']} component(s)"
                + (f", best stored overlap {best['stored']} "
                   f"IoU {best['iou']}" if best else
                   ", no stored-strand overlap"))
    lines.append(f"  prototype output: {report['out']} "
                 "(input folder untouched; not wired into split)")
    return "\n".join(lines)
