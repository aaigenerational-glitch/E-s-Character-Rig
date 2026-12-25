"""Hair-base silhouette repair prototype (audit B4).

A hair base is a head/hair underlay: it sits behind the strands
so gaps never show skin or background.  The stored schoolgirl
hair base is not that -- 9,325px in 248 components, bbox running
from y=18 to y=325 while the chin is at y=122.  It is a body
silhouette riding a hair section, exactly the joined/mixed
piece John's hard standard forbids (hair and body are never one
section).

This prototype works on a COPY of a stored result's layers (the
result folder is never modified) and partitions every claimed
hair-base pixel (alpha > 12, QA's line) geometrically:

- ``kept-underlay``: inside the allowed head/hair zone -- the
  same-view hair union (front hair, back hair and its pieces,
  strands) dilated by a small margin, plus the face layer and,
  for single images, the manifest face box.  Long hair over the
  torso stays kept because the back-hair union covers it; kept
  pixels that a body layer also claims are counted separately
  as underlap, which is expected, not a defect.
- ``body-rehome``: outside the allowed zone and claimed by a
  same-view body layer (topwear/bodice/skirt/bottomwear/leg/
  arm/sleeve/footwear/neck/hands/belt/collar/headwear, pieces
  included; headwear joined in cycle 5227 -- a hair base
  duplicating a hat brim read unresolved, not rehome).
  The receiving layer is the body layer claiming most of that
  component's body pixels -- body silhouette, proposed back to
  the body section it duplicates.
- ``unresolved``: outside the allowed zone with no body
  claimant -- could be a hair tip no other layer claims; kept
  visible in its own PNG, not deleted and not called underlay.
- ``debris``: components <= 5px (gate 9's definition).

Every claimed pixel lands in exactly one disposition PNG, so
the accounting sums to the input.  Interior holes fully
enclosed by the kept underlay and not claimed by the face or
feature layers are redrawn in the nearest kept colour (shading
bands continue); redrawn pixels are counted separately, the
silhouette never grows, and channels to the edge stay holes --
reported, not papered over.  Span honesty is reported too:
bbox, pixels below the chin, kept-component count and fill
ratio, so a fragmented or rectangular kept shape cannot read
as a clean underlay.

A result with no hair-base layer at all (stored full-body) is
a named problem, with the back-hair span noted when that giant
is doing the underlay's job.  This is a prototype judged on
stored layers and crops; it is NOT wired into the split
pipeline.

``python -m amvcharsplit hair-base <result_dir> [--out DIR]
[--json]`` (default out: ``<result_dir>_hair_base/`` beside the
result folder).

Unusable inputs are named problems, never judged (loop cycle
5199, mirroring debris 5196 / neck-clean 5197 / face-plate
5198): a list manifest, string layers/layer and an int layer
name crashed the prototype with AttributeError, a string/NaN
face_box crashed it while a reversed one silently shrank the
allowed zone, an alpha-less flattened face converted to a
full-canvas opaque slab so the allowed zone covered the whole
canvas and the body silhouette read as all kept-underlay with
no problem named, an alpha-less hair base was judged as a
whole-canvas slab, a wrong-size thumbnail body layer was
silently dropped from the rehome claimants, a thumbnail hair
base was judged in thumbnail coordinates, a directory hair
base was named twice, and two layers named "hair base"
silently overwrote each other's disposition PNGs.  Plates
must be regular files, decodable, canvas-sized (or the modal
plate size when the canvas record is unusable, itself a named
problem) and carrying alpha; the face box must be four finite
numbers with positive extent; excluded plates are neither
judged, nor allowed-zone, nor rehome claimants, duplicate
names keep the first usable plate, and the healthy hair base
still partitions.  report.json is written even when nothing
partitions.

``_inpainted`` twins resolve through the taxonomy (loop cycle
5259, mirroring hair-purity/strand-sep): the claimant loop
excluded only the exact lowercase suffix, so a
``front hair_INPAINTED`` twin covering the body silhouette
made it all kept-underlay, a ``topwear_INPAINTED`` twin was
the rehome receiver, and a ``glasses_INPAINTED`` twin blocked
the interior-hole redraw -- while a ``hair base_inpainted``
twin was itself partitioned as a second base (a completion
redraw is not the shipped underlay section, and a twin alone
is the no-hair-base omission, named as such).  Stored twins
are exact-suffix eyewhite/eyebrow only (231 of 9,678 layers),
so stored partitions are unchanged; the first variant-spelled
or hair-base twin would have hit all of it.

An unknown layer (a user-combined "front hair combined", a
bare "hair", a lookalike) is a named problem, never silently
dropped (loop cycle 5265, mirroring hair-purity/strand-sep
5264): it is neither allowed-zone, feature blocker nor body
claimant, so the stored sheet partitioned its side/back bases
with problems [] while its front view's only front hair was
the combined layer, vanished unnamed.  An unusable unknown
plate is named only for its plate; with no hair base at all
the unknown is named beside the omission.

A join recorded under a known name (``front hair``
combined_from front+back hair, or kind ``combined``, loop
cycle 5286, mirror of strict QA gate 10 / hair-purity +
strand-sep 5285) is named too and excluded from every role
-- allowed-zone, feature blocker, body claimant and the
partitioned hair base alike; it judged clean in all four
roles with problems [].  A single-constituent combine is a
rename and stays clean; a joined-only hair base names the
omission beside it, and with no hair base at all a joined
layer is named beside that omission (plates uninspected).
"""
import json
import os

from .neckclean import _canvas_size, _usable_box
from .taxonomy import parse_layer_name

CLAIM_ALPHA = 12          # QA's claimed-pixel line
SPECK_MAX_PX = 5          # gate 9 speck definition
_BODY_BASES = ("topwear", "bodice", "bottomwear", "leg",
               "arm", "sleeve", "footwear", "neck", "hands",
               "belt", "collar", "headwear", "hosiery")
_FEATURE_BASES = ("face", "iris", "eyewhite", "eyebrow",
                  "eyelash", "nose", "mouth", "blush", "glasses",
                  "ear")
_HAIR_BASES = ("front hair", "back hair", "hair strand")


def _unknown_problem(name):
    return (f"{name}: unknown taxonomy class -- a combined "
            "or lookalike layer is not allowed-zone, feature "
            "blocker or body claimant, and its pixels are "
            "unaccounted in this report")


def _joined_problem(name, layer):
    """Gate 10's joined test (cycle 5286): a recorded combine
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
            "piece, not its own section; not allowed-zone, "
            "feature blocker, body claimant or partitioned "
            "hair base, and its pixels are unaccounted in "
            "this report")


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
    """[(mask, bbox, px)] largest first, 8-connected."""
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


def clean_hair_base(result_dir, out_dir):
    """Run the B4 prototype; write disposition PNGs + report.json
    under ``out_dir`` and return the report dict."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    report = {"dir": result_dir, "out": out_dir, "problems": [],
              "bases": []}
    os.makedirs(out_dir, exist_ok=True)
    manifest, problem = _load_manifest(result_dir)
    if problem:
        report["problems"].append(problem)
        _write_report(report, out_dir)
        return report
    if not isinstance(manifest, dict):
        report["problems"].append(
            f"manifest.json is not a JSON object (got "
            f"{type(manifest).__name__}); nothing partitioned -- "
            "re-split, or restore the original manifest")
        _write_report(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        report["problems"].append(
            "manifest.json layers is not a list of layer objects; "
            "nothing partitioned -- re-split, or restore the "
            "original manifest")
        _write_report(report, out_dir)
        return report

    # Shape-validate entries first (cycle 5199, mirror of
    # face-plate 5198): a string layer or an int name crashed
    # on .get()/strip, and a nameless layer was judged as "?".
    # Unusable entries are named and skipped; the healthy hair
    # base still partitions.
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
    base_entries = []
    twin_bases = []
    for e in entries:
        parsed = parse_layer_name(e["name"])
        if parsed["base"] != "hair base":
            continue
        if parsed["inpainted"]:
            twin_bases.append(e["name"])
        else:
            base_entries.append(e)

    # Face geometry must be a usable box (cycle 5199): a
    # string/NaN face_box crashed, a reversed one silently
    # shrank the allowed zone and put the chin in a nonsense
    # place.  An unusable recorded box is named and dropped;
    # the hair/face union still defines the zone.
    raw_box = manifest.get("face_box")
    face_box_all = _usable_box(raw_box)
    if raw_box is not None and face_box_all is None:
        report["problems"].append(
            f"manifest face_box {raw_box!r} is unusable (not "
            "four finite numbers with positive extent); not "
            "used as allowed-zone geometry")

    if not base_entries:
        note = "no hair base layer in manifest -- no underlay " \
               "section exists (omission, not a clean pass)"
        if twin_bases:
            note += ("; only its _inpainted twin "
                     + ", ".join(repr(n) for n in twin_bases)
                     + " is present -- a completion redraw, "
                     "not the shipped underlay section")
        for entry in entries:
            parsed = parse_layer_name(entry["name"])
            if parsed["base"] != "back hair" \
                    or parsed["piece"] is not None \
                    or parsed["inpainted"]:
                continue
            bbox = entry["layer"].get("bbox")
            if bbox is None or face_box_all is None:
                continue
            usable_bbox = _usable_box(bbox)
            if usable_bbox is None:
                report["problems"].append(
                    f"{entry['name']}: bbox {bbox!r} is "
                    "unusable (not four finite numbers with "
                    "positive extent); giant span not judged")
                continue
            fb = face_box_all
            span = usable_bbox[3] - usable_bbox[1]
            if span > 2 * (fb[3] - fb[1]):
                note += (f"; '{entry['name']}' spans "
                         f"{span:.0f}px vs face height "
                         f"{fb[3] - fb[1]:.0f}px -- the giant is "
                         "doing the underlay's job and needs "
                         "the same judgement")
        # Unknown layers are named beside the omission (cycle
        # 5265): a combined layer is not made accounted-for by
        # the missing underlay being named.  Plates are not
        # inspected on this path, so this is its only naming.
        seen_unknown = set()
        for entry in entries:
            if parse_layer_name(entry["name"])["base"] is None \
                    and entry["name"] not in seen_unknown:
                seen_unknown.add(entry["name"])
                report["problems"].append(
                    _unknown_problem(entry["name"]))
        # A join under a known name is named beside the
        # omission too (cycle 5286): plates are not
        # inspected on this path, so this is its only
        # naming; deduped by name like the unknown above.
        seen_joined = set()
        for entry in entries:
            joined = _joined_problem(entry["name"],
                                     entry["layer"])
            if joined and entry["name"] not in seen_joined:
                seen_joined.add(entry["name"])
                report["problems"].append(joined)
        report["problems"].append(note)
        _write_report(report, out_dir)
        return report

    # Inspect plates before judging any of them (cycle 5199):
    # regular file, decodable, carrying alpha, then
    # canvas-sized -- or the modal plate size when the canvas
    # record is unusable, itself named.  An alpha-less face
    # converted to a full-canvas opaque slab so the allowed
    # zone covered the whole canvas and the body silhouette
    # read as kept-underlay, an alpha-less hair base was
    # judged as a whole-canvas slab, and a thumbnail body
    # layer was silently dropped from the rehome claimants;
    # excluded plates are neither judged, nor allowed-zone,
    # nor rehome claimants.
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
                "judged, not allowed-zone and not a claimant")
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

    # Claimed masks from usable plates only.  A duplicate
    # name keeps the first usable plate: two "hair base"
    # layers silently overwrote each other's disposition
    # PNGs (cycle 5199), and a duplicate body/hair layer
    # overwrote the mask the zone was built from.
    masks, base_rgba = {}, {}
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
                "judged in thumbnail coordinates, not "
                "allowed-zone and not a claimant")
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
        parsed = parse_layer_name(name)
        # An unknown layer is named, never silently dropped
        # (cycle 5265, mirroring hair-purity/strand-sep 5264):
        # checked on the usable plate only, so an unusable
        # unknown plate is named for its plate above and not
        # twice, and a duplicate reaches the duplicate naming
        # above instead of a second unknown line.  Its mask
        # stays in `masks` for that duplicate check; the
        # claimant loop below places no unknown base.
        if parsed["base"] is None:
            report["problems"].append(_unknown_problem(name))
        # A join under a known name is named beside the
        # unknown test (cycle 5286): "front hair"
        # combined_from front+back hair extended the
        # allowed zone, a kind-combined topwear claimed the
        # body rehome, a joined face blocked the hole
        # redraw and a joined hair base partitioned as the
        # clean underlay, all with problems [].  The record
        # that supplied the usable plate decides, so an
        # unusable joined plate is named only for its plate
        # and a skipped duplicate join only as a duplicate.
        joined = _joined_problem(name, cand["layer"])
        if joined:
            joined_names.add(name)
            report["problems"].append(joined)
        if parsed["base"] == "hair base" \
                and not parsed["inpainted"] \
                and name not in joined_names:
            base_rgba[name] = rgba

    if not base_rgba and any(e["name"] in joined_names
                             for e in base_entries):
        report["problems"].append(
            "no usable clean hair base layer -- the hair "
            "base section present is a joined piece, not "
            "partitioned as the underlay (omission, not a "
            "clean pass)")

    for name, rgba in base_rgba.items():
        view = parse_layer_name(name)["view"]
        claimed = rgba[..., 3] > CLAIM_ALPHA
        shape = claimed.shape

        def same_view(layer_name):
            return parse_layer_name(layer_name)["view"] == view

        hair_union = np.zeros(shape, bool)
        face_mask = np.zeros(shape, bool)
        feature_mask = np.zeros(shape, bool)
        body_masks = {}
        for other, mask in masks.items():
            if other == name or other in joined_names \
                    or not same_view(other):
                continue
            parsed = parse_layer_name(other)
            if parsed["inpainted"]:
                continue
            cls = parsed["base"]
            if cls in _HAIR_BASES:
                hair_union |= mask
            elif cls in _FEATURE_BASES:
                feature_mask |= mask
                if cls == "face":
                    face_mask |= mask
            elif cls in _BODY_BASES:
                body_masks[other] = mask
        face_box = face_box_all if view is None else None
        if not hair_union.any() and not face_mask.any() \
                and not face_box:
            report["problems"].append(
                f"{name}: no same-view hair, face or face box -- "
                "allowed zone is unknowable, refusing to guess")
            continue
        # Margin scales with head width when known, else fixed.
        head_w = (face_box[2] - face_box[0]) if face_box else 0
        if not head_w and face_mask.any():
            xs = np.nonzero(face_mask.any(axis=0))[0]
            head_w = int(xs[-1] - xs[0] + 1) if len(xs) else 0
        margin = max(2, int(round(0.04 * head_w))) if head_w else 3
        allowed = ndimage.binary_dilation(
            hair_union | face_mask, iterations=margin)
        if face_box:
            x0, y0, x1, y1 = [int(round(v)) for v in face_box]
            rect = np.zeros(shape, bool)
            rect[max(0, y0 - margin):y1 + margin,
                 max(0, x0 - margin):x1 + margin] = True
            allowed |= rect

        body_claim = np.zeros(shape, bool)
        for mask in body_masks.values():
            body_claim |= mask

        dispositions = ("kept-underlay", "body-rehome",
                        "unresolved", "debris")
        disp_masks = {d: np.zeros(shape, bool) for d in dispositions}
        comp_rows = []
        for comp in _components(claimed):
            m = comp["mask"]
            if comp["px"] <= SPECK_MAX_PX:
                disp_masks["debris"] |= m
                continue
            kept = m & allowed
            body = m & ~allowed & body_claim
            rest = m & ~allowed & ~body_claim
            disp_masks["kept-underlay"] |= kept
            disp_masks["body-rehome"] |= body
            disp_masks["unresolved"] |= rest
            row = {"px": comp["px"], "bbox": comp["bbox"],
                   "kept_px": int(kept.sum()),
                   "body_px": int(body.sum()),
                   "unresolved_px": int(rest.sum())}
            if body.any():
                receivers = sorted(
                    ((int((body & bm).sum()), bn)
                     for bn, bm in body_masks.items()),
                    reverse=True)
                row["rehome_candidate"] = receivers[0][1]
                row["rehome_claim_px"] = receivers[0][0]
            if rest.any() and comp["px"] >= 50:
                # No body layer claims these pixels (cutouts are
                # exclusive), so propose a receiver by border
                # adjacency only -- a proposal, not proof.
                ring = ndimage.binary_dilation(rest, iterations=2) \
                    & ~rest
                hits = sorted(
                    ((int((ring & bm).sum()), bn)
                     for bn, bm in body_masks.items()),
                    reverse=True)
                if hits and hits[0][0] > 0:
                    row["adjacent_body"] = hits[0][1]
                    row["adjacent_px"] = hits[0][0]
            if comp["px"] >= 50 or body.any():
                comp_rows.append(row)

        kept_mask = disp_masks["kept-underlay"]
        # Redraw enclosed interior holes in nearest kept colour,
        # never over face/features, silhouette never grows.
        redrawn = np.zeros(shape, bool)
        fill_colours = 0
        if kept_mask.any():
            holes = ndimage.binary_fill_holes(kept_mask) \
                & ~kept_mask & ~feature_mask
            if holes.any():
                _dist, idx = ndimage.distance_transform_edt(
                    ~kept_mask, return_indices=True)
                redrawn = holes
                src = rgba[idx[0][holes], idx[1][holes]][:, :3]
                fill_colours = len({tuple(c) for c in src.tolist()})
        underlay_out = np.zeros_like(rgba)
        underlay_out[kept_mask] = rgba[kept_mask]
        if redrawn.any():
            _dist, idx = ndimage.distance_transform_edt(
                ~kept_mask, return_indices=True)
            underlay_out[redrawn] = rgba[idx[0][redrawn],
                                         idx[1][redrawn]]
            underlay_out[redrawn, 3] = 255

        prefix = name.replace(" ", "_")
        files = {}
        Image.fromarray(underlay_out).save(
            os.path.join(out_dir, f"{prefix}_clean.png"))
        files["kept-underlay"] = f"{prefix}_clean.png"
        for disp in dispositions[1:]:
            if disp_masks[disp].any():
                img = np.zeros_like(rgba)
                img[disp_masks[disp]] = rgba[disp_masks[disp]]
                fname = f"{prefix}_{disp}.png"
                Image.fromarray(img).save(
                    os.path.join(out_dir, fname))
                files[disp] = fname

        ys, xs = np.nonzero(claimed)
        chin = face_box[3] if face_box else None
        kept_comps = _components(kept_mask)
        accounted = int(sum(m.sum() for m in disp_masks.values()))
        report["bases"].append({
            "name": name,
            "claimed_px": int(claimed.sum()),
            "components": len(_components(claimed)),
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1]
                    if len(xs) else None,
            "px_below_chin": int((ys > chin).sum())
                             if chin is not None else None,
            "allowed_margin_px": margin,
            "disposition_px": {d: int(disp_masks[d].sum())
                               for d in dispositions},
            "kept_also_body_claimed_px":
                int((kept_mask & body_claim).sum()),
            "kept_components": len(kept_comps),
            "kept_largest_px": kept_comps[0]["px"]
                               if kept_comps else 0,
            "redrawn_hole_px": int(redrawn.sum()),
            "redrawn_fill_colours": fill_colours,
            "accounted_px": accounted,
            "accounting_ok": accounted == int(claimed.sum()),
            "files": files,
            "component_rows": comp_rows,
        })
    _write_report(report, out_dir)
    return report


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"hair-base prototype: {report['dir']}"]
    for problem in report["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    for base in report["bases"]:
        disp = base["disposition_px"]
        lines.append(
            f"  {base['name']}: {base['claimed_px']}px in "
            f"{base['components']} components, bbox {base['bbox']}"
            + (f", {base['px_below_chin']}px below chin"
               if base["px_below_chin"] is not None else "")
            + f" -> kept-underlay {disp['kept-underlay']}px "
              f"({base['kept_components']} components, largest "
              f"{base['kept_largest_px']}px, "
              f"+{base['redrawn_hole_px']}px hole redrawn in "
              f"{base['redrawn_fill_colours']} colours, "
              f"{base['kept_also_body_claimed_px']}px underlap), "
              f"body-rehome {disp['body-rehome']}px, "
              f"unresolved {disp['unresolved']}px, "
              f"debris {disp['debris']}px; accounting "
              f"{'OK' if base['accounting_ok'] else 'MISMATCH'} "
              f"({base['accounted_px']}/{base['claimed_px']})")
        for row in base["component_rows"]:
            if row["unresolved_px"] >= 50:
                lines.append(
                    f"    unresolved {row['unresolved_px']}px of "
                    f"{row['px']}px component bbox {row['bbox']}"
                    + (f"; borders {row['adjacent_body']} "
                       f"({row['adjacent_px']}px) -- receiver "
                       "proposed by adjacency only"
                       if row.get("adjacent_body") else
                       "; no body neighbour"))
            if row["body_px"]:
                lines.append(
                    f"    body silhouette -> "
                    f"{row.get('rehome_candidate')}: "
                    f"{row['body_px']}px of {row['px']}px component "
                    f"bbox {row['bbox']} "
                    f"(receiver claims {row.get('rehome_claim_px')}px)")
    lines.append(f"  prototype output: {report['out']} "
                 "(input folder untouched; not wired into split)")
    return "\n".join(lines)
