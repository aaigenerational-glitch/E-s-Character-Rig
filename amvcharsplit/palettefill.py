"""Clean/redraw palette-band flat fill (queue item 4,
step 3).

Steps 1-2 landed the line prior (linework.py) and the
trapped-ball cel regions (trappedball.py).  This step
consumes the major regions: each eligible region's
interior px are snapped to that region's own palette
shade bands (celcomplete._palette, <= 5 bands, minor
bands under 4% excluded), so a piece interior reads as
flat cel bands instead of gradient smear.  Line px,
minor regions and unseeded px are byte-identical;
alpha is untouched.  Filled plates are proposals
written under ``out_dir/filled/`` by the judge (the
result folder is only read); ``apply_palette_fill``
(step 3 wiring, cycle 5329) copies validated filled
plates over the written layers behind
``--clean-palette-fill`` (default off).

Crop-level defect this changes (stored probe, cycle
5328): stored piece interiors are not flat cel --
schoolgirl skirt chambers carry 359-485 unique
colours each, full-body skirt's largest region 1,407
unique colours in 52,242px, leg regions 697-903 --
JPEG/gradient noise through what should be one or two
shade bands.  Snapping moves px a mean 5-12 colour
units on eligible regions; that is also exactly what
painted shading looks like, so the fill is a proposal
to crop-inspect, not recovered art.

Withholds, counted, never silently filled:
- sections judged colour-leak-suspect / fragmented /
  unseeded-heavy / undivided-plate / no-interior by
  the trapped-ball judge (a leaked region spanning
  palette bands, a fused/debris section, feather
  scraps thinner than the ball, or a plate with no
  line evidence of chambers);
- feature sections (iris/eyewhite/eyelash/eyebrow/
  nose/mouth/blush/glasses): detail-bearing, band
  snapping flattens the eye gradient and feature
  strokes the head-crop pass recovered;
- individual regions whose px sit far from every
  band (>10% beyond 35 units) or whose mean shift
  exceeds 15 -- gradient/foreign art a flat fill
  would paint over, named per region.
"""

import json
import os
import re

from .celcomplete import (MINOR_BAND_SHARE, _nearest_band_dist,
                          _palette)
from .linework import extract_line_mask
from .taxonomy import parse_layer_name
from .trappedball import (MAJOR_MIN_PX, MAJOR_MIN_SHARE,
                          judge_trappedball, trapped_regions)

PALETTEFILL_VERSION = 1
WITHHOLD_VERDICTS = ("colour-leak-suspect", "fragmented",
                     "unseeded-heavy", "undivided-plate",
                     "no-interior")
FEATURE_BASES = ("iris", "eyewhite", "eyelash", "eyebrow",
                 "nose", "mouth", "blush", "glasses")
FAR_DIST = 35.0
FAR_SHARE_MAX = 0.10
MEAN_SHIFT_MAX = 15.0
DISCLAIMER = ("palette-band flat fill proposals from "
              "trapped-ball regions on the classical "
              "blackhat line prior; redrawn proposals, "
              "NOT recovered cel art")


def _parse(name):
    try:
        return parse_layer_name(name)
    except ValueError:
        return {"view": None, "base": None, "side": None,
                "piece": None, "inpainted": False}


def judge_palette_fill(result_dir, out_dir):
    """Fill eligible major regions of a stored result.

    Writes filled/ plates + palettefill.json under
    ``out_dir``; returns the report dict.  The result
    folder is only read."""
    import numpy as np
    from PIL import Image

    os.makedirs(os.path.join(out_dir, "filled"), exist_ok=True)
    report = {"version": PALETTEFILL_VERSION,
              "result_dir": result_dir,
              "disclaimer": DISCLAIMER,
              "problems": [], "views": {}}
    trapped = judge_trappedball(
        result_dir, os.path.join(out_dir, "trappedball"))
    if trapped["problems"]:
        report["problems"].extend(trapped["problems"])
        _write(report, out_dir)
        return report
    with open(os.path.join(result_dir, "manifest.json")) as f:
        manifest = json.load(f)
    source = np.array(Image.open(
        manifest["source"]).convert("RGB"))
    layers = {}
    for layer in manifest.get("layers") or []:
        if not isinstance(layer, dict) or not layer.get("file"):
            continue
        name = layer.get("name")
        if name in layers:
            report["problems"].append(
                f"{name}: duplicate layer name; keeping "
                "the first plate")
            continue
        try:
            rgba = np.array(Image.open(os.path.join(
                result_dir, layer["file"])).convert("RGBA"))
        except Exception as e:
            report["problems"].append(
                f"{name}: unreadable: {e}")
            continue
        if rgba.shape[:2] != source.shape[:2]:
            report["problems"].append(
                f"{name}: canvas {rgba.shape[:2]} != "
                f"source {source.shape[:2]}")
            continue
        layers[name] = rgba
    if not layers:
        report["problems"].append("no readable layers")
        _write(report, out_dir)
        return report

    silhouette = np.logical_or.reduce(
        [rgba[:, :, 3] > 10 for rgba in layers.values()])
    line, _, kernel, _ = extract_line_mask(source, silhouette)
    report["kernel"] = kernel
    used_stems = {}

    def stem(name):
        if name not in used_stems:
            base = re.sub(r"[^A-Za-z0-9_.-]+", "_", name) \
                or "layer"
            candidate, n = base, 2
            while candidate in used_stems.values():
                candidate = f"{base}_{n}"
                n += 1
            used_stems[name] = candidate
        return used_stems[name]

    for view, v in sorted(trapped["views"].items()):
        sections = {}
        for name, judged in sorted(v["sections"].items()):
            rgba = layers.get(name)
            if rgba is None:
                continue
            entry = {"verdicts": judged["verdicts"],
                     "regions": [], "repainted_px": 0,
                     "withheld_px": 0}
            sections[name] = entry
            base = _parse(name)["base"]
            bad = [x for x in WITHHOLD_VERDICTS
                   if x in judged["verdicts"]]
            if base in FEATURE_BASES:
                entry["fill"] = "withheld-feature-section"
                entry["withheld_px"] = judged["interior_px"]
                continue
            if bad:
                entry["fill"] = "withheld-" + bad[0]
                entry["withheld_px"] = judged["interior_px"]
                continue
            mask = rgba[:, :, 3] > 10
            free = mask & ~line
            free_px = int(free.sum())
            if free_px < MAJOR_MIN_PX:
                entry["fill"] = "withheld-no-interior"
                entry["withheld_px"] = free_px
                continue
            labels, n = trapped_regions(free)
            sizes = np.bincount(labels[free].ravel(),
                                minlength=n + 1)
            major_min = max(MAJOR_MIN_PX,
                            MAJOR_MIN_SHARE * free_px)
            out = rgba.copy()
            for label in np.argsort(-sizes[1:]) + 1:
                size = int(sizes[label])
                if size < major_min:
                    break
                region = labels == label
                colours = rgba[:, :, :3][region]
                bands_all = _palette(colours)
                bands = [b for b in bands_all
                         if b[1] >= MINOR_BAND_SHARE] \
                    or bands_all[:1]
                dist, band_idx = _nearest_band_dist(
                    colours, bands)
                far_share = float((dist > FAR_DIST).mean())
                mean_shift = float(dist.mean())
                ys, xs = np.nonzero(region)
                row = {"px": size,
                       "bbox": [int(xs.min()), int(ys.min()),
                                int(xs.max()) + 1,
                                int(ys.max()) + 1],
                       "far_px": int((dist > FAR_DIST).sum()),
                       "far_bbox": (
                           [int(xs[dist > FAR_DIST].min()),
                            int(ys[dist > FAR_DIST].min()),
                            int(xs[dist > FAR_DIST].max()) + 1,
                            int(ys[dist > FAR_DIST].max()) + 1]
                           if (dist > FAR_DIST).any()
                           else None),
                       "bands": [{"rgb": list(c), "share": s}
                                 for c, s in bands],
                       "unique_before": int(len(
                           np.unique(colours, axis=0))),
                       "mean_shift": round(mean_shift, 2),
                       "far_share": round(far_share, 4)}
                entry["regions"].append(row)
                if far_share > FAR_SHARE_MAX \
                        or mean_shift > MEAN_SHIFT_MAX:
                    row["fill"] = "withheld-gradient-or-foreign"
                    entry["withheld_px"] += size
                    continue
                centres = np.array(
                    [b[0] for b in bands], dtype=np.uint8)
                out[:, :, :3][region] = centres[band_idx]
                row["fill"] = "filled"
                row["unique_after"] = int(len(np.unique(
                    out[:, :, :3][region], axis=0)))
                row["changed_px"] = int((dist > 10).sum())
                entry["repainted_px"] += size
            if entry["repainted_px"]:
                # Only filled-region px may differ; line,
                # minor, unseeded and alpha byte-identical.
                assert (out[:, :, 3] == rgba[:, :, 3]).all()
                fname = stem(name) + ".png"
                Image.fromarray(out).save(os.path.join(
                    out_dir, "filled", fname))
                entry["fill"] = "filled"
                entry["filled_file"] = f"filled/{fname}"
            else:
                entry["fill"] = "withheld-all-regions"
        report["views"][view] = {"sections": sections}
    _write(report, out_dir)
    return report


def apply_palette_fill(result_dir):
    """Copy judged filled plates over the written layers.

    Behind ``--clean-palette-fill`` (default off, cycle
    5329).  The judge runs into a temp dir first; a
    judge problem, a filled section with no manifest
    layer, or an alpha mismatch on any filled plate
    applies NOTHING (every plate is validated before
    the first copy).  Withheld sections keep their
    stored colours whole and are counted by reason;
    alpha, line px and section shapes never change --
    only eligible region interiors flatten to their
    own palette bands.  Returns a summary dict;
    ``applied`` False means no file was modified."""
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "filled_sections": {},
               "repainted_px": 0, "withheld_px": 0,
               "withheld": {}, "problems": [],
               "defects": []}
    tmp = tempfile.mkdtemp(prefix="palettefill_")
    try:
        report = judge_palette_fill(result_dir, tmp)
        if report["problems"]:
            summary["problems"].extend(report["problems"])
            return summary
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
        files = {}
        for layer in manifest.get("layers") or []:
            if isinstance(layer, dict) and layer.get("file"):
                files.setdefault(layer.get("name"),
                                 layer["file"])
        plan = []  # (name, filled_path, layer_path, entry)
        for view, v in sorted(report["views"].items()):
            for name, entry in sorted(v["sections"].items()):
                if entry.get("fill") == "filled":
                    if name not in files:
                        summary["problems"].append(
                            f"{name}: filled plate has no "
                            "manifest layer; applying nothing")
                        continue
                    plan.append((name,
                                 os.path.join(
                                     tmp, entry["filled_file"]),
                                 os.path.join(result_dir,
                                              files[name]),
                                 entry))
                elif entry.get("withheld_px"):
                    w = summary["withheld"].setdefault(
                        name, {"px": 0, "reasons": []})
                    w["px"] += entry["withheld_px"]
                    reason = entry.get("fill") or "withheld"
                    if reason not in w["reasons"]:
                        w["reasons"].append(reason)
                    summary["withheld_px"] += \
                        entry["withheld_px"]
        if summary["problems"]:
            return summary
        # Validate every plate before copying any: alpha
        # must be byte-identical to the stored layer.
        for name, filled_path, layer_path, entry in plan:
            filled = np.array(Image.open(filled_path)
                              .convert("RGBA"))
            stored = np.array(Image.open(layer_path)
                              .convert("RGBA"))
            if filled.shape != stored.shape or not (
                    filled[:, :, 3] == stored[:, :, 3]).all():
                summary["problems"].append(
                    f"{name}: filled plate alpha/shape "
                    "differs from stored layer; applying "
                    "nothing")
        if summary["problems"]:
            return summary
        for name, filled_path, layer_path, entry in plan:
            shutil.copyfile(filled_path, layer_path)
            summary["filled_sections"][name] = \
                entry["repainted_px"]
            summary["repainted_px"] += entry["repainted_px"]
        summary["applied"] = True
        for name, w in sorted(summary["withheld"].items()):
            summary["defects"].append(
                f"{name}: {w['px']}px withheld "
                f"({', '.join(w['reasons'])}) -- stored "
                "colours kept, not flat-filled")
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write(report, out_dir):
    with open(os.path.join(out_dir, "palettefill.json"),
              "w") as f:
        json.dump(report, f, indent=1)


def format_report(report):
    lines = [f"palette-band flat fill: {report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"problem: {problem}")
    for view, v in sorted(report["views"].items()):
        lines.append(f"{view}:")
        for name, s in sorted(v["sections"].items()):
            detail = ""
            filled = [r for r in s["regions"]
                      if r.get("fill") == "filled"]
            if filled:
                detail = " " + "; ".join(
                    f"{r['px']}px bands{len(r['bands'])} "
                    f"uniq{r['unique_before']}->"
                    f"{r['unique_after']} "
                    f"shift{r['mean_shift']}"
                    for r in filled[:4])
            lines.append(
                f"  {name}: {s['fill']} "
                f"repainted {s['repainted_px']}px "
                f"withheld {s['withheld_px']}px"
                f"{detail}")
    return "\n".join(lines)


# Minor-band retention (cycle 5413): a cel trim stripe can be
# a real band yet under MINOR_BAND_SHARE of the visible part
# (measured: 2.5% red stripe on a lit garment -- _palette
# returned it at share 0.025, the share filter dropped it, and
# both palette-lock and flat-primary filled the hole lit so
# the stripe broke at the occluder).  A minor band that
# actually touches the hole edge is evidence it continues
# behind the occluder; a noise speck is not.  Keep a minor
# band only with real share AND real edge contact.  Contact
# floor is 3px (cycle 5421, the bridge cluster minimum): a
# trim stripe crossing a shadow boundary splits into two
# minor bands (bright/shaded halves), each touching the
# hole in only its own 4px cluster -- at the old 6px floor
# BOTH dropped and the stripe vanished from the hole
# entirely; the share floor still drops edge specks.
MINOR_EDGE_MIN_SHARE = 0.008
MINOR_EDGE_CONTACT_PX = 3
# Bridge eligibility is not a share cliff (cycles 5423,
# 5424): a trim stripe at 5% of the visible part (two 4px
# parallel stripes, or a 3-branch fork at 4.03%) is a MAJOR
# band, and the same red as a 4px stripe plus a panel
# elsewhere is ~40% -- or the dominant band outright -- so
# share-capped bridging never saw it and lit-like smear
# erased the stripe edge-to-edge.  Stripe-ness is cluster
# geometry, not share: every kept band may bridge, and the
# cluster-span guard in _minor_band_bridge keeps thick cel
# shadow blocks (long edge contact) on the proximity rule
# instead of painting them as stripes.
# Band cap for the default completion finish (cycle 5414):
# the cel judge's 5-band palette merged a 6-colour uniform's
# white collar (5% visible) into its lit band -- measured
# centre 223,214,205 for both, so a hole in the collar and a
# hole in the lit cloth filled the identical cream in BOTH
# palette-lock and flat-primary.  The finish redraws, so it
# samples up to 8 bands; minor/edge filtering below still
# drops blend/speck bands, and the judge keeps its stricter
# 5-band scoring palette.
FINISH_MAX_BANDS = 8
# Small-part evidence floor (cycle 5415): the finish withheld
# under 200 visible px, so a small part behind an occluder
# (collar/far hand, measured 120px visible white collar + red
# trim) kept the raw inpaint smear in palette-lock -- and
# split.py gates re-ink on palette-lock applying, so its line
# stayed broken too -- while flat-primary filled the trim
# away.  The same 200px floor on ink exclusion meant an
# outline-heavy part (240px visible, 120px non-line) sampled
# ink as a third band.  48px of evidence supports a palette
# if the band count scales with evidence (one band per 48px,
# capped at FINISH_MAX_BANDS) so a tiny part cannot sprout
# speck bands; below the floor the finish still withholds.
FINISH_MIN_VIS_PX = 48


def _finish_max_bands(evidence_px):
    return min(FINISH_MAX_BANDS,
               max(1, evidence_px // FINISH_MIN_VIS_PX))


def _kept_bands(all_bands, hole, vis_band, source):
    """Major bands plus minor bands touching the hole edge.

    Returns (kept, minor_kept, bridge_bands): bridge_bands
    are the kept minor bands plus every major band (cycle
    5424: share/dominance do not disqualify a stripe).  Edge
    contact is counted on visible px adjacent to the hole,
    labelled by nearest band centre, cropped to the hole
    bbox + 1px."""
    import numpy as np
    from scipy import ndimage
    major = [b for b in all_bands if b[1] >= MINOR_BAND_SHARE]
    if not major:
        return all_bands[:1], 0, []
    bridge_major = list(major)
    minor = [b for b in all_bands if b[1] < MINOR_BAND_SHARE]
    if not minor or hole is None or not hole.any():
        return major, 0, bridge_major
    centres = np.array([b[0] for b in all_bands],
                       dtype=np.float64)
    hy, hx = np.nonzero(hole)
    y0 = max(0, int(hy.min()) - 1)
    y1 = min(hole.shape[0], int(hy.max()) + 2)
    x0 = max(0, int(hx.min()) - 1)
    x1 = min(hole.shape[1], int(hx.max()) + 2)
    edge = ndimage.binary_dilation(
        hole[y0:y1, x0:x1]) & vis_band[y0:y1, x0:x1]
    if not edge.any():
        return major, 0, bridge_major
    edge_px = source[y0:y1, x0:x1][edge].astype(np.float64)
    counts = np.zeros(len(all_bands), dtype=int)
    for i in range(0, len(edge_px), 20000):
        chunk = edge_px[i:i + 20000]
        d = ((chunk[:, None, :] - centres[None]) ** 2).sum(axis=2)
        counts += np.bincount(d.argmin(axis=1),
                              minlength=len(all_bands))
    kept, minor_kept, minor_bands = [], 0, []
    for i, band in enumerate(all_bands):
        if band[1] >= MINOR_BAND_SHARE:
            kept.append(band)
        elif band[1] >= MINOR_EDGE_MIN_SHARE \
                and counts[i] >= MINOR_EDGE_CONTACT_PX:
            kept.append(band)
            minor_bands.append(band)
            minor_kept += 1
    return kept, minor_kept, minor_bands + bridge_major


# Minor-band bridging (cycle 5416): keeping the trim band
# (5413) is not enough when the inpaint smear erased the
# stripe entirely -- measured on a lit garment with a 4px
# red trim crossing a 40px occluder and lit-like smear in
# the hole, palette-lock filled the stripe rows lit (smear
# ~25 colour units from lit, ~175 from trim; the capped
# proximity penalty cannot overcome that) while
# flat-primary, with no colour evidence to trust, restored
# the stripe by proximity alone.  A kept minor band that
# touches the hole in two separated clusters is a stripe
# entering and leaving the occluder: paint its continuation
# across, thickness from the edge clusters, the band-level
# twin of line-stub bridging (5399).  Major cel bands keep
# the proximity rule -- a shadow touching both sides is a
# boundary, not a stripe.  One-sided contact never bridges.
# Radius tapers between the two clusters (cycle 5417): the
# first cut painted the thinner end's radius edge-to-edge,
# so a 12px trim tapering to 4px behind the occluder stepped
# to 4px at the hole edge -- the band-level twin of the
# line-bridge taper (5402).  Radius now interpolates along
# the segment like the line bridge's stamp radius.
# The bridge follows curvature (cycle 5419): a trim stripe
# arcing behind the occluder (curved hem, hair highlight
# band) bridged as a straight chord -- measured on a 6px
# arc entering/leaving a 40px hole at y~63 with true centre
# y55, the chord painted y61-66 at centre, ~9px off the
# stripe's own continuation and kinked at both edges, the
# band-level twin of the curved line bridge (5401).  Each
# cluster's tangent comes from its own band component's
# visible px behind the edge (own-component rule, 5404);
# a sane tangent-ray intersection bridges as a quadratic
# Bezier, near-parallel/curve-leaves-hole keeps the chord.
# Cluster pairing costs tangent alignment (cycle 5420):
# two same-colour stripes crossing behind the occluder
# paired first-fit by size and bridged as two bowed
# parallel bars, crossing centre lit; cost gap/min_cos^4
# (5406 twin) pairs the diagonal continuations.
# A stripe crossing a shadow boundary is two minor bands
# (cycle 5421): bright trim entering, shaded trim leaving,
# each band touching the hole in one cluster only, so the
# per-band bridge never fired and (with the old 6px contact
# floor dropping both bands) the stripe vanished from the
# hole entirely -- measured bands=1, stripe rows lit
# edge-to-edge.  Clusters now pair across minor bands when
# their colours are shading variants (dist <= 90) and both
# tangents align with the segment; unrelated colours
# (red trim vs blue trim) never bridge.  Paint grades
# between the two cluster colours along the bridge (the
# band twin of ink grading, 5407) instead of stepping at
# both hole edges from a uniform band centre.
# A stripe forking behind the occluder touches the hole
# in three clusters (cycle 5422): exclusive pairing
# bridged one branch, leaving the other branch and the
# fork centre lit.  A second pass lets a leftover cluster
# bridge to an already-bridged cluster as junction, only
# with both tangents present and aligned (cos >= 0.6).
# Eligibility past the minor share cliff (cycles 5423,
# 5424) is gated by cluster span alone: a
# stripe's edge contact is its width (<= ~2x the radius
# cap, longer when diagonal), a cel shadow block's contact
# is its whole edge length -- spans past the cap stay on
# the proximity rule, never painted as a stripe bar.
MINOR_BRIDGE_MIN_CLUSTER_PX = 3
MINOR_BRIDGE_MAX_CLUSTER_SPAN_PX = 40.0
MINOR_BRIDGE_MIN_GAP_PX = 8.0
MINOR_BRIDGE_MAX_RADIUS_PX = 12.0
MINOR_BRIDGE_MAX_CROSS_DIST = 90.0
MINOR_BRIDGE_CROSS_MIN_COS = 0.6


def _minor_band_bridge(out, hole, vis_band, source, centres,
                       minor_bands):
    """Paint kept minor bands across the hole between two
    separated edge-contact clusters.  Returns (out, bridges,
    bridged_px, curved_bridges); only hole px change."""
    import numpy as np
    from scipy import ndimage
    if not minor_bands:
        return out, 0, 0, 0, 0, 0
    hy, hx = np.nonzero(hole)
    y0 = max(0, int(hy.min()) - 1)
    y1 = min(hole.shape[0], int(hy.max()) + 2)
    x0 = max(0, int(hx.min()) - 1)
    x1 = min(hole.shape[1], int(hx.max()) + 2)
    hole_c = hole[y0:y1, x0:x1]
    edge = ndimage.binary_dilation(hole_c) \
        & vis_band[y0:y1, x0:x1]
    if not edge.any():
        return out, 0, 0, 0, 0, 0
    ey, ex = np.nonzero(edge)
    edge_px = source[y0:y1, x0:x1][edge].astype(np.float64)
    labels = np.empty(len(edge_px), dtype=int)
    for i in range(0, len(edge_px), 20000):
        chunk = edge_px[i:i + 20000]
        d = ((chunk[:, None, :] - centres[None]) ** 2).sum(axis=2)
        labels[i:i + 20000] = d.argmin(axis=1)
    centre_index = {tuple(np.rint(c).astype(int)): i
                    for i, c in enumerate(centres)}
    bridges, bridged_px, curved_bridges = 0, 0, 0
    cross_bridges = 0
    hole_ys, hole_xs = np.nonzero(hole)
    hole_pts = np.stack([hole_ys, hole_xs],
                        axis=1).astype(np.float64)
    records = []
    for band in minor_bands:
        idx = centre_index.get(
            tuple(np.rint(np.asarray(band[0], dtype=float))
                  .astype(int)))
        if idx is None:
            continue
        contact = np.zeros(hole_c.shape, bool)
        sel = labels == idx
        contact[ey[sel], ex[sel]] = True
        comp, ncomp = ndimage.label(
            contact, structure=np.ones((3, 3), int))
        clusters = []
        for c in range(1, ncomp + 1):
            cy, cx = np.nonzero(comp == c)
            if len(cy) >= MINOR_BRIDGE_MIN_CLUSTER_PX \
                    and max(cy.max() - cy.min(),
                            cx.max() - cx.min()) \
                    <= MINOR_BRIDGE_MAX_CLUSTER_SPAN_PX:
                clusters.append(np.stack(
                    [cy + y0, cx + x0], axis=1).astype(np.float64))
        clusters.sort(key=len, reverse=True)
        # Tangent per cluster from its own band component's
        # visible px behind the edge (cycle 5419): band px
        # labelled nearest-centre in a crop around the hole
        # expanded past the 16px behind-window, own component
        # only so a parallel stripe cannot drag the tangent.
        by0 = max(0, y0 - 20)
        by1 = min(hole.shape[0], y1 + 20)
        bx0 = max(0, x0 - 20)
        bx1 = min(hole.shape[1], x1 + 20)
        band_crop = np.zeros((by1 - by0, bx1 - bx0), bool)
        vis_crop = vis_band[by0:by1, bx0:bx1]
        if vis_crop.any():
            crop_px = source[by0:by1, bx0:bx1][vis_crop] \
                .astype(np.float64)
            crop_labels = np.empty(len(crop_px), dtype=int)
            for s in range(0, len(crop_px), 20000):
                chunk = crop_px[s:s + 20000]
                d = ((chunk[:, None, :] - centres[None]) ** 2) \
                    .sum(axis=2)
                crop_labels[s:s + 20000] = d.argmin(axis=1)
            band_crop[vis_crop] = crop_labels == idx
        comp_labels, _ = ndimage.label(
            band_crop, structure=np.ones((3, 3), int))
        tangents = []
        for cl in clusters:
            cy = np.clip(np.rint(cl[:, 0]).astype(int) - by0,
                         0, band_crop.shape[0] - 1)
            cx = np.clip(np.rint(cl[:, 1]).astype(int) - bx0,
                         0, band_crop.shape[1] - 1)
            touch_comps = comp_labels[cy, cx]
            touch_comps = touch_comps[touch_comps > 0]
            tangent = None
            if len(touch_comps):
                comp_id = int(np.bincount(touch_comps).argmax())
                wy, wx = np.nonzero(comp_labels == comp_id)
                wy = wy + by0
                wx = wx + bx0
                centre = cl.mean(axis=0)
                keep = ((wy - centre[0]) ** 2
                        + (wx - centre[1]) ** 2 <= 16 ** 2)
                contact_set = {(int(round(p[0])),
                                int(round(p[1]))) for p in cl}
                keep &= np.array(
                    [(int(yy), int(xx)) not in contact_set
                     for yy, xx in zip(wy, wx)])
                if keep.sum() >= 3:
                    dvec = centre - np.array(
                        [wy[keep].mean(), wx[keep].mean()])
                    norm = float(np.hypot(*dvec))
                    if norm >= 3.0:
                        tangent = dvec / norm
            tangents.append(tangent)
        for cl, tg in zip(clusters, tangents):
            records.append({
                "pts": cl, "tangent": tg, "band": idx,
                "colour": np.median(source[
                    cl[:, 0].astype(int),
                    cl[:, 1].astype(int)]
                    .astype(np.float64), axis=0)})
    # Pair clusters by tangent alignment, not size
    # order (cycle 5420): two same-colour trim stripes
    # crossing behind the occluder paired NW-NE / SW-SE
    # first-fit and bridged as two bowed parallel bars,
    # crossing centre left lit -- the band twin of the
    # crossing-line pairing defect (5406).  Cost is
    # gap / min_cos^4 of the cluster tangents against
    # the segment (missing tangent = neutral cos 1, so
    # a lone pair still bridges); cheapest pair first.
    pair_order = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            seg_ij = records[j]["pts"].mean(axis=0) \
                - records[i]["pts"].mean(axis=0)
            gap_ij = float(np.hypot(*seg_ij))
            if gap_ij < MINOR_BRIDGE_MIN_GAP_PX:
                continue
            cos_min = 1.0
            for t_ij in (records[i]["tangent"], records[j]["tangent"]):
                if t_ij is not None:
                    cos_min = min(cos_min, abs(
                        float(t_ij @ seg_ij) / gap_ij))
            colour_dist = float(np.linalg.norm(
                records[i]["colour"]
                - records[j]["colour"]))
            if records[i]["band"] != records[j]["band"] \
                    and (colour_dist
                         > MINOR_BRIDGE_MAX_CROSS_DIST
                         or cos_min
                         < MINOR_BRIDGE_CROSS_MIN_COS
                         or records[i]["tangent"] is None
                         or records[j]["tangent"] is None):
                continue
            pair_order.append(
                (gap_ij / max(cos_min, 0.05) ** 4
                 + colour_dist, i, j, cos_min))
    pair_order.sort()
    used = [False] * len(records)
    fork_bridges = 0
    for fork_pass in (False, True):
        for _cost, i, j, cos_min in pair_order:
            if fork_pass:
                # Fork second pass (cycle 5422): a stripe that
                # forks behind the occluder (trim splitting,
                # hair-highlight branch) touches the hole in
                # three clusters; exclusive pairing bridged one
                # branch and left the other branch and the fork
                # centre lit.  A leftover cluster may now bridge
                # to an already-bridged cluster as its junction,
                # but only with both tangents present and
                # aligned (cos >= 0.6, the cross-band bar), so a
                # one-sided stripe ending at the occluder does
                # not sprout a branch toward an unrelated pair.
                if used[i] == used[j] or cos_min < 0.6 \
                        or records[i]["tangent"] is None \
                        or records[j]["tangent"] is None:
                    continue
            elif used[i] or used[j]:
                continue
            a = records[i]["pts"].mean(axis=0)
            b = records[j]["pts"].mean(axis=0)
            seg = b - a
            gap = float(np.hypot(*seg))
            if gap < MINOR_BRIDGE_MIN_GAP_PX:
                continue
            ts = np.linspace(0.0, 1.0, max(9, int(gap)))
            pts = a[None] + ts[:, None] * seg[None]
            py = np.clip(np.rint(pts[:, 0]).astype(int),
                         0, hole.shape[0] - 1)
            px = np.clip(np.rint(pts[:, 1]).astype(int),
                         0, hole.shape[1] - 1)
            if hole[py, px].mean() < 0.8:
                continue
            normal = np.array([-seg[1], seg[0]]) / gap
            radii = []
            for cl in (records[i]["pts"], records[j]["pts"]):
                proj = cl @ normal
                radii.append((proj.max() - proj.min() + 1.0)
                             / 2.0)
            radii = [min(max(r, 1.0),
                         MINOR_BRIDGE_MAX_RADIUS_PX)
                     for r in radii]
            rel = hole_pts - a[None]
            t = np.clip(rel @ seg / (gap * gap), 0.0, 1.0)
            dist = np.hypot(
                *(rel - t[:, None] * seg[None]).T)
            # Curved bridge when both tangents exist and
            # their rays meet sanely (cycle 5419); the
            # curve must stay >=80% inside the hole, like
            # the chord guard above, else keep the chord.
            curved = False
            if records[i]["tangent"] is not None \
                    and records[j]["tangent"] is not None:
                stub_i = {"touch": (a[1], a[0]),
                          "dir": (records[i]["tangent"][1],
                                  records[i]["tangent"][0])}
                stub_j = {"touch": (b[1], b[0]),
                          "dir": (records[j]["tangent"][1],
                                  records[j]["tangent"][0])}
                control = _bridge_control(stub_i, stub_j,
                                          gap)
                if control is not None:
                    ctrl = np.array([control[1],
                                     control[0]])
                    nsamp = max(33, int(gap * 4))
                    ts_c = np.linspace(0.0, 1.0, nsamp)
                    curve = ((1 - ts_c) ** 2)[:, None] \
                        * a[None] \
                        + (2 * (1 - ts_c) * ts_c)[:, None] \
                        * ctrl[None] \
                        + (ts_c ** 2)[:, None] * b[None]
                    py_c = np.clip(
                        np.rint(curve[:, 0]).astype(int),
                        0, hole.shape[0] - 1)
                    px_c = np.clip(
                        np.rint(curve[:, 1]).astype(int),
                        0, hole.shape[1] - 1)
                    if hole[py_c, px_c].mean() >= 0.8:
                        curved = True
                        pad = max(radii) + 1.0
                        near = (
                            (hole_pts[:, 0]
                             >= curve[:, 0].min() - pad)
                            & (hole_pts[:, 0]
                               <= curve[:, 0].max() + pad)
                            & (hole_pts[:, 1]
                               >= curve[:, 1].min() - pad)
                            & (hole_pts[:, 1]
                               <= curve[:, 1].max() + pad))
                        dist = np.full(len(hole_pts),
                                       np.inf)
                        t = np.zeros(len(hole_pts))
                        pts_n = hole_pts[near]
                        for s in range(0, len(pts_n),
                                       2000):
                            chunk = pts_n[s:s + 2000]
                            dd = np.hypot(
                                chunk[:, None, 0]
                                - curve[None, :, 0],
                                chunk[:, None, 1]
                                - curve[None, :, 1])
                            k = dd.argmin(axis=1)
                            idx_n = np.nonzero(near)[0][
                                s:s + 2000]
                            dist[idx_n] = dd[
                                np.arange(len(chunk)), k]
                            t[idx_n] = ts_c[k]
            radius = radii[0] + t * (radii[1] - radii[0])
            paint = dist <= radius
            if not paint.any():
                continue
            if curved:
                curved_bridges += 1
            ys = hole_ys[paint]
            xs = hole_xs[paint]
            rgb = np.clip(np.rint(
                records[i]["colour"][None]
                + t[paint][:, None]
                * (records[j]["colour"]
                   - records[i]["colour"])[None]),
                0, 255).astype(out.dtype)
            bridged_px += int(
                (out[ys, xs] != rgb).any(axis=1).sum())
            out[ys, xs] = rgb
            bridges += 1
            if fork_pass:
                fork_bridges += 1
            if records[i]["band"] != records[j]["band"]:
                cross_bridges += 1
            used[i] = used[j] = True
    return out, bridges, bridged_px, curved_bridges, \
        cross_bridges, fork_bridges


def palette_lock_finish(out, hole, vis_mask, source,
                        line_mask=None):
    """Palette-lock finish for inpainted completion holes.

    Research verdict 11 (2026-12-24): raw LaMa/context inpaint
    inside a completion hole reads as airbrush smear; the finish
    is posterising the hole to the part's own sampled cel tones.
    Bands come from the VISIBLE px of the same part in the source
    image (celcomplete._palette, minor bands under
    MINOR_BAND_SHARE dropped unless they touch the hole edge
    -- cycle 5413 trim stripe, largest always kept); every hole px
    in ``out`` snaps to its nearest band.  Visible px are never
    touched and nothing outside ``hole`` changes.  Returns
    (out, info); info["applied"] is False (out unchanged) when
    there is too little visible evidence to sample a palette.
    Band choice is not colour-only (cycle 5408): a cel shadow
    band touching one side of the occluder never continued into
    the hole -- measured on a lit/shadow fixture with a 40px
    hole and inpaint smear nearer the lit band, the whole hole
    snapped lit and stepped hard to shadow at the far edge, so
    the shadow boundary sat ON the occluder edge instead of
    crossing behind it (the band-level twin of the broken line
    stub bridging fixed in 5399).  Each band's score adds a
    capped proximity penalty (2 colour units per px from that
    band's nearest visible px, capped at 32px): edge continuity
    wins over ambiguous smear, exact-colour evidence still wins
    over proximity.  ``spatial_changed_px`` counts hole px whose
    band the proximity term changed vs colour-only.
    Thick-panel continuation (cycle 5428): the capped linear
    score still failed when a whole panel/shadow block sat
    behind the occluder -- red panel rows 70+ of a 160px part,
    40px hole, lit-like smear: panel centre AND 5px from the
    panel edge filled lit (proximity cap 64 colour units vs
    smear colour gap ~180), stepping hard at both edges; the
    flat branch (5409) already continues bands by pure nearest
    visible band.  Score is now in px: uncapped (hole-size)
    distance to the band's nearest visible px plus a SATURATING
    colour term, 60*(1-exp(-dist/40)), scaled by colour
    confidence exp(-nearest_band_dist/10): inpaint colour only
    counts as evidence when it actually matches a cel band
    (exact-colour hole still outranks proximity, 5408 control);
    smear between bands is no evidence and geometry decides, so
    a lit-like smear cannot erase a panel/shadow block the hole
    px geometrically sits inside, and the panel boundary crosses
    the hole near its true line instead of ~45px late.
    Ink is not a cel band (cycle 5410): bands were sampled
    from ALL visible px, so on an outline-heavy part the ink
    px assigned to the shadow band and dragged its centre
    toward black -- measured lit 230,180,150 / shadow
    170,110,90 with 6px outlines both sides, the sampled
    shadow centre came out 129,86,71 and the whole hole
    filled that dragged colour, darker than either cel band
    and stepping at both edges (the flat branch already
    excluded line px in 5409; this branch did not).  When
    ``line_mask`` is given, bands and band proximity are
    sampled from visible non-line px only; reink_finish
    redraws the line itself afterwards.
    """
    import numpy as np
    info = {"applied": False, "bands": 0, "snapped_px": 0,
            "mean_shift": 0.0, "far_share": 0.0,
            "spatial_changed_px": 0, "ink_excluded_px": 0,
            "minor_edge_bands": 0, "minor_bridges": 0,
            "minor_bridge_px": 0, "minor_curved_bridges": 0,
            "minor_cross_band_bridges": 0,
            "minor_fork_bridges": 0}
    if hole is None or not hole.any():
        return out, info
    vis_band = vis_mask
    if line_mask is not None:
        non_line = vis_mask & ~line_mask
        if int(non_line.sum()) >= FINISH_MIN_VIS_PX:
            info["ink_excluded_px"] = int(
                (vis_mask & line_mask).sum())
            vis_band = non_line
    vis_px = source[vis_band]
    if len(vis_px) < FINISH_MIN_VIS_PX:
        return out, info
    bands, minor_kept, minor_bands = _kept_bands(
        _palette(vis_px, _finish_max_bands(len(vis_px))),
        hole, vis_band, source)
    info["minor_edge_bands"] = minor_kept
    centres = np.array([b[0] for b in bands], dtype=np.float64)
    hole_px = out[hole].astype(np.float64)
    penalty = None
    if len(bands) > 1:
        hy, hx = np.nonzero(hole)
        cap = float(max(hy.max() - hy.min(),
                        hx.max() - hx.min(), 1))
        penalty = _band_proximity_penalty(
            hole, vis_band, source, centres, cap=cap, weight=1.0)
    snapped = np.empty_like(hole_px)
    shift = np.empty(len(hole_px), dtype=np.float64)
    spatial_changed = 0
    for i in range(0, len(hole_px), 20000):
        chunk = hole_px[i:i + 20000]
        d = np.sqrt(((chunk[:, None, :] - centres[None]) ** 2)
                    .sum(axis=2))
        idx = d.argmin(axis=1)
        if penalty is not None:
            conf = np.exp(-d.min(axis=1, keepdims=True)
                          / BAND_COLOUR_CONF_TAU)
            colour = BAND_COLOUR_WEIGHT * conf * (
                1.0 - np.exp(-d / BAND_COLOUR_TAU))
            scored = (colour
                      + penalty[i:i + 20000]).argmin(axis=1)
            spatial_changed += int((scored != idx).sum())
            idx = scored
        snapped[i:i + 20000] = centres[idx]
        shift[i:i + 20000] = d[np.arange(len(chunk)), idx]
    out = out.copy()
    out[hole] = np.clip(np.rint(snapped), 0, 255).astype(out.dtype)
    out, bridges, bridge_px, curved, cross, fork = \
        _minor_band_bridge(out, hole, vis_band, source,
                           centres, minor_bands)
    info.update(minor_bridges=bridges,
                minor_bridge_px=bridge_px,
                minor_curved_bridges=curved,
                minor_cross_band_bridges=cross,
                minor_fork_bridges=fork)
    info.update(applied=True, bands=len(bands),
                snapped_px=int(len(hole_px)),
                mean_shift=round(float(shift.mean()), 2),
                far_share=round(float((shift > FAR_DIST).mean()), 4),
                spatial_changed_px=spatial_changed)
    return out, info


# Proximity penalty for palette-lock band choice (cycle 5408):
# colour units per px from a band's nearest visible px, capped
# so a band touching only a far corner cannot claim the hole
# centre, and exact-colour inpaint evidence outranks proximity.
BAND_PROX_WEIGHT = 2.0
BAND_PROX_CAP_PX = 32.0
# Saturating colour evidence (cycle 5428): palette-lock score
# is px-to-band + BAND_COLOUR_WEIGHT*(1-exp(-colour_dist/TAU)).
# Exact colour contributes 0 and wins; a far smear colour caps
# at 60px-equivalent instead of ~200, so geometric panel
# continuation wins over lit-like smear.
BAND_COLOUR_WEIGHT = 60.0
BAND_COLOUR_TAU = 40.0
BAND_COLOUR_CONF_TAU = 10.0


def _band_proximity_penalty(hole, vis_mask, source, centres,
                            cap=BAND_PROX_CAP_PX,
                            weight=BAND_PROX_WEIGHT):
    """(n_hole_px, n_bands) proximity penalty, hole px in
    np.nonzero(hole) order.  Visible px are labelled by nearest
    band centre; each band's distance field is an EDT cropped
    to the hole bbox plus the cap margin (px outside the crop
    are beyond the cap from every hole px, so capping makes the
    crop exact) -- no full-canvas float maps."""
    import numpy as np
    from scipy import ndimage
    hy, hx = np.nonzero(hole)
    margin = int(cap)
    y0 = max(0, int(hy.min()) - margin)
    y1 = min(hole.shape[0], int(hy.max()) + margin + 1)
    x0 = max(0, int(hx.min()) - margin)
    x1 = min(hole.shape[1], int(hx.max()) + margin + 1)
    vis_crop = vis_mask[y0:y1, x0:x1]
    vis_px = source[y0:y1, x0:x1][vis_crop].astype(np.float64)
    labels = np.full(vis_crop.shape, -1, dtype=np.int32)
    if len(vis_px):
        lab = np.empty(len(vis_px), dtype=np.int32)
        for i in range(0, len(vis_px), 20000):
            chunk = vis_px[i:i + 20000]
            d = ((chunk[:, None, :] - centres[None]) ** 2) \
                .sum(axis=2)
            lab[i:i + 20000] = d.argmin(axis=1)
        labels[vis_crop] = lab
    penalty = np.empty((len(hy), len(centres)), dtype=np.float64)
    for b in range(len(centres)):
        band_vis = labels == b
        if band_vis.any():
            dist = ndimage.distance_transform_edt(~band_vis)
            d = dist[hy - y0, hx - x0]
        else:
            d = np.full(len(hy), cap)
        penalty[:, b] = weight * np.minimum(d, cap)
    return penalty


def reink_finish(out, hole, vis_mask, source, line_mask):
    """Re-ink finish after palette-lock (verdict 11, second half).

    Palette-lock posterises every hole px to a cel band, which
    erases the dark line continuation ``_context_fill`` drew into
    the hole (0.35x darkening is not a retained band unless ink
    happens to be >= MINOR_BAND_SHARE of the visible part) and
    any line LaMa redrew.  The verdict-11 finish is palette-lock
    PLUS re-ink: inpaint the line-art map across the hole (same
    TELEA continuation the context fill used), keep strong paths
    within 14px of visible part px, and paint them in the part's
    own sampled ink colour (median source colour of visible line
    px; 0.35x darkening fallback when too few line px to sample).
    Visible and outside-hole px are never touched.  Returns
    (out, info); applied False when there is no line evidence.
    Wide gaps (cycle 5399): TELEA diffusion decays across a
    wide occluder (measured 5398: 20px gap centre lf 0.38 <
    0.55; 40px probe inked only 2px each side, centre blank),
    so a line crossing behind an arm stayed broken.  Stub
    bridging closes that: visible line clusters touching the
    hole are paired across it only when both stubs' outward
    directions (behind-centroid -> touch-centroid) align with
    the segment (cos >= 0.6, the linestub signed-tangent
    lesson -- sign-free pairing drew diagonal cuts), the
    segment stays >= 80% inside the hole, and the gap is
    8..128px.  Greedy by alignment-weighted cost (cycle 5406:
    nearest-first paired crossing lines into parallel bows),
    each stub end used once; unpaired ends are counted,
    never forced.  The bridge is a
    redrawn continuation in the sampled ink, not recovered
    line art.  Curved lines (cycle 5401): a straight chord
    between the touch points kinks at both ends and cuts the
    corner -- measured on a parabola fixture (50px occluder)
    the chord inked y35-38 at centre where the line's own
    continuation runs y29-31.  When the two stub tangent rays
    intersect at a sane control point the bridge is the
    quadratic Bezier through it (tangent-continuous at both
    ends, the way the line was drawn); near-parallel rays
    (straight line) or a curve leaving the hole fall back to
    the chord.  Bridge width (cycle 5402): the stamp radius
    came from the smaller touch-cluster count, capped at 2,
    so a 7px outline bridged 3px wide and a 9px outline 5px
    -- the line visibly necked down behind the occluder.
    Each stub's half-width is now measured from the visible
    line's own distance transform (max inscribed radius of
    its connected component near the touch point, so an
    oblique crossing does not inflate it the way the touch
    count does) and the stamp radius interpolates between
    the two ends, so a tapering strand keeps tapering
    across the hole instead of stepping at the edge.
    Stub direction (cycle 5404) comes from the stub's own
    connected component only -- averaging every line px
    within 16px let a parallel strand drag both tangents
    sideways and bow a straight bridge 4px off line.
    Ink colour (cycle 5405) is per line, not per part: the
    median of ALL visible line px is the outline colour, so
    a coloured detail line (red trim under a black outline)
    bridged in black.  Each bridge paints the median colour
    of its two stubs' own components; the near-edge TELEA
    continuation paints the colour of its nearest visible
    line px.  Ink also interpolates stub to stub (cycle
    5407): a line crossing a shadow boundary behind the
    occluder (shadow ink 20,10,10 one side, lit 160,90,70
    the other) bridged in the uniform mean 90,50,40, stepping
    visibly at BOTH hole edges; the stamp now grades ink
    along the bridge the way radius already tapers.
    """
    import cv2
    import numpy as np
    info = {"applied": False, "ink_px": 0, "ink_rgb": None,
            "bridged_pairs": 0, "bridged_px": 0,
            "curved_pairs": 0, "tapered_pairs": 0,
            "ink_graded_pairs": 0,
            "stub_ends": 0, "stub_unpaired": 0}
    if hole is None or not hole.any() or line_mask is None:
        return out, info
    vis_line = line_mask & vis_mask
    if int(vis_line.sum()) < 20:
        return out, info
    m = (hole.astype(np.uint8)) * 255
    lf = cv2.inpaint((line_mask.astype(np.uint8)) * 255, m, 6,
                     cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    dist = cv2.distanceTransform((~vis_mask).astype(np.uint8),
                                 cv2.DIST_L2, 5)
    cont = hole & (lf > 0.55) & (dist <= 14)
    bridge, bridge_paints = _bridge_line_stubs(
        hole, vis_line, info, source)
    paint = cont | bridge
    if not paint.any():
        return out, info
    ink = np.median(source[vis_line], axis=0)
    out = out.copy()
    if cont.any():
        # Per-line ink: colour of the nearest visible line
        # px, so a coloured detail line's continuation is
        # not painted in outline black (cycle 5405).
        from scipy import ndimage
        _, (ny, nx) = ndimage.distance_transform_edt(
            ~vis_line, return_indices=True)
        out[cont] = source[ny[cont], nx[cont]]
    for mask, rgb in bridge_paints:
        # rgb is (n_px, 3) aligned with np.nonzero(mask)
        # when ink grades along the bridge (cycle 5407),
        # else a single (3,) colour.
        out[mask] = np.clip(np.rint(rgb), 0, 255) \
            .astype(out.dtype)
    info.update(applied=True, ink_px=int(paint.sum()),
                bridged_px=int((bridge & ~cont).sum()),
                ink_rgb=[int(v) for v in ink])
    return out, info


def flat_primary_finish(out, hole, vis_mask, source, line_mask,
                        flat_rgb):
    """Finish for oversized-hole (flat-primary) completions.

    When the hole is >2x the visible part the completion is a
    flat cel colour, never inpainted invention -- but until
    cycle 5400 that branch returned early with only near-edge
    TELEA darkening (0.35x flat, within 14px of visible px):
    a line crossing behind a wide occluder in a mostly-hidden
    part (back hair, far leg) stayed broken across the centre
    and the near-edge ink was a fake darkened flat, not the
    part's sampled ink.  The verdict-11 finish applies here
    too: flat fill, then reink_finish (sampled ink + aligned
    stub bridging across the gap).  When re-ink withholds
    (too little visible line evidence to sample ink), the old
    near-edge darkening runs as fallback so pale/thin line
    art keeps its previous continuation.  Visible and
    outside-hole px are never touched.  Returns (out, info).
    Band continuation (cycle 5409): the flat colour is one
    median, so a cel shadow band touching one side of the
    occluder never continued into the hole -- measured on a
    lit/shadow fixture with an 80px hole the whole hole
    filled lit and stepped hard to shadow at the far edge,
    the flat-branch twin of the palette-lock defect fixed in
    5408.  There is no inpaint colour evidence here to weigh,
    so each hole px takes its nearest visible band (bands
    sampled from visible non-line px, so ink never becomes a
    band; uncapped-to-hole-size proximity so the boundary
    crosses mid-hole instead of tying at the 32px cap), and
    the shadow boundary crosses behind the occluder.  One
    band or thin evidence keeps the plain flat fill.
    """
    import numpy as np
    out = out.copy()
    out[hole] = flat_rgb
    flat_bands, band_changed, minor_kept = 0, 0, 0
    vis_flat = vis_mask if line_mask is None \
        else vis_mask & ~line_mask
    if hole.any() and int(vis_flat.sum()) >= FINISH_MIN_VIS_PX:
        bands, minor_kept, _minor = _kept_bands(
            _palette(source[vis_flat],
                     _finish_max_bands(int(vis_flat.sum()))),
            hole, vis_flat, source)
        if len(bands) > 1:
            centres = np.array([b[0] for b in bands],
                               dtype=np.float64)
            hy, hx = np.nonzero(hole)
            cap = float(max(hy.max() - hy.min(),
                            hx.max() - hx.min(), 1))
            penalty = _band_proximity_penalty(
                hole, vis_flat, source, centres, cap=cap)
            snapped = centres[penalty.argmin(axis=1)]
            snapped = np.clip(np.rint(snapped), 0, 255) \
                .astype(out.dtype)
            band_changed = int((snapped != np.asarray(
                flat_rgb, dtype=out.dtype)).any(axis=1).sum())
            out[hole] = snapped
            flat_bands = len(bands)
    out, info = reink_finish(out, hole, vis_mask, source,
                             line_mask)
    info = dict(info)
    info["flat_bands"] = flat_bands
    info["band_changed_px"] = band_changed
    info["minor_edge_bands"] = minor_kept
    info["fallback_dark_px"] = 0
    if info["applied"] or line_mask is None:
        return out, info
    try:
        import cv2
        m = hole.astype(np.uint8) * 255
        lf = cv2.inpaint(
            (line_mask.astype(np.uint8)) * 255, m, 6,
            cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        dist = cv2.distanceTransform(
            (~vis_mask).astype(np.uint8), cv2.DIST_L2, 5)
        cont = hole & (lf > 0.55) & (dist <= 14)
        if cont.any():
            dark = (out.astype(np.float32) * 0.35) \
                .astype(np.uint8)
            out[cont] = dark[cont]
            info["fallback_dark_px"] = int(cont.sum())
    except Exception:
        pass
    return out, info


def _bridge_control(stub_i, stub_j, gap):
    """Quadratic-Bezier control point for a stub pair, or None.

    The control point is where the two stub tangent rays meet:
    touch_i + a*dir_i = touch_j + b*dir_j (both dirs point
    into the hole).  Withheld (chord fallback) when the rays
    are near-parallel -- a straight line, where the chord is
    already tangent-continuous -- or the intersection sits at
    an implausible distance along either ray, which would
    bow the bridge far off the line's own curvature."""
    (x0, y0), (x1, y1) = stub_i["touch"], stub_j["touch"]
    d0, d1 = stub_i["dir"], stub_j["dir"]
    det = d1[0] * d0[1] - d0[0] * d1[1]
    if abs(det) < 0.15:
        return None
    rx, ry = x1 - x0, y1 - y0
    a = (d1[0] * ry - rx * d1[1]) / det
    b = (d0[0] * ry - rx * d0[1]) / det
    if not (0.15 * gap <= a <= 1.25 * gap
            and 0.15 * gap <= b <= 1.25 * gap):
        return None
    cx, cy = x0 + a * d0[0], y0 + a * d0[1]
    if ((cx - (x0 + x1) / 2) ** 2
            + (cy - (y0 + y1) / 2) ** 2) ** 0.5 > 0.6 * gap:
        return None
    return (cx, cy)


def _bridge_line_stubs(hole, vis_line, info, source=None):
    """Pair line-stub ends across a completion hole.

    Returns (bridge mask, [(pair mask, ink rgb), ...]) --
    hole px only -- and fills info stub counts.  A stub end
    is a connected cluster of visible line px touching the
    hole; its outward direction runs from the centroid of
    its own component's nearby (<=16px) px behind it to the
    touch centroid, and its ink is that component's median
    source colour (cycle 5405: per line, not per part).
    See reink_finish for the pairing guards."""
    import numpy as np
    from scipy import ndimage
    bridge = np.zeros_like(hole)
    paints = []
    touching = vis_line & ndimage.binary_dilation(hole)
    labels, n = ndimage.label(touching, np.ones((3, 3), int))
    stubs = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(labels == i)
        if len(xs) < 2:
            continue
        tx, ty = float(xs.mean()), float(ys.mean())
        # Crop must contain the whole touch cluster, not
        # just +-16px of its centroid (cycle 5426): a long
        # line running along the hole edge (fresh neck,
        # cycle 5425) touches in a cluster wider than the
        # 33px crop, and indexing comp_labels at
        # xs - x0 ran off the crop (index 33, size 33),
        # skipping re-ink for the whole part.  Behind-
        # evidence stays <=16px via the keep filter below.
        y0 = max(0, min(int(ty) - 16, int(ys.min())))
        y1 = min(hole.shape[0],
                 max(int(ty) + 17, int(ys.max()) + 1))
        x0 = max(0, min(int(tx) - 16, int(xs.min())))
        x1 = min(hole.shape[1],
                 max(int(tx) + 17, int(xs.max()) + 1))
        by, bx = np.nonzero(vis_line[y0:y1, x0:x1])
        bx, by = bx + x0, by + y0
        # The stub's own connected component in the crop.
        # Direction and half-width both come from it: the
        # behind-centroid used to average ALL line px within
        # 16px, so a parallel strand 8px away dragged both
        # tangents sideways and a straight line bridged as a
        # bow displaced 4px at centre (cycle 5404).  Fall
        # back to all line px only when the stub's own
        # component has too little behind-evidence (a line
        # broken into scraps by the mask).
        comp_labels, _ = ndimage.label(vis_line[y0:y1, x0:x1],
                                       np.ones((3, 3), int))
        touch_comps = comp_labels[ys - y0, xs - x0]
        touch_comps = touch_comps[touch_comps > 0]
        comp = int(np.bincount(touch_comps).argmax()) \
            if len(touch_comps) else 0
        keep = ((bx - tx) ** 2 + (by - ty) ** 2 <= 16 ** 2) \
            & (labels[by, bx] != i)
        own = keep & (comp_labels[by - y0, bx - x0] == comp)
        if own.sum() >= 3:
            keep = own
        if keep.sum() < 3:
            continue
        dx = tx - float(bx[keep].mean())
        dy = ty - float(by[keep].mean())
        norm = float(np.hypot(dx, dy))
        if norm < 3.0:
            continue
        # Half-width from the line's own inscribed radius
        # near the touch point (cycle 5402): EDT max of the
        # stub's connected component within 12px, minus 1
        # (EDT centre of a 7px line is 4, half-width 3).
        # Cropped per stub -- no full-canvas float map.
        edt = ndimage.distance_transform_edt(
            vis_line[y0:y1, x0:x1])
        wy, wx = np.nonzero(comp_labels == comp)
        near = ((wx + x0 - tx) ** 2
                + (wy + y0 - ty) ** 2 <= 12 ** 2)
        radius = float(min(5.0, max(
            0.0, edt[wy[near], wx[near]].max() - 1.0))) \
            if near.any() else 0.0
        ink = np.median(source[by[keep], bx[keep]], axis=0) \
            if source is not None else None
        stubs.append({"touch": (tx, ty), "dir": (dx / norm,
                                                 dy / norm),
                      "touch_px": int(len(xs)),
                      "radius": radius, "ink": ink})
    info["stub_ends"] = len(stubs)
    cands = []
    for i in range(len(stubs)):
        for j in range(i + 1, len(stubs)):
            (x0, y0), (x1, y1) = (stubs[i]["touch"],
                                  stubs[j]["touch"])
            gap = float(np.hypot(x1 - x0, y1 - y0))
            if gap < 8.0 or gap > 128.0:
                continue
            ux, uy = (x1 - x0) / gap, (y1 - y0) / gap
            cos_i = ux * stubs[i]["dir"][0] \
                + uy * stubs[i]["dir"][1]
            cos_j = -(ux * stubs[j]["dir"][0]
                      + uy * stubs[j]["dir"][1])
            if cos_i < 0.6 or cos_j < 0.6:
                continue
            steps = max(2, int(gap * 2))
            sx = np.linspace(x0, x1, steps).round().astype(int)
            sy = np.linspace(y0, y1, steps).round().astype(int)
            seg_in = hole[sy, sx].mean()
            ctrl = _bridge_control(stubs[i], stubs[j], gap)
            if ctrl is not None:
                ts = np.linspace(0, 1, steps)
                qx = ((1 - ts) ** 2 * x0
                      + 2 * (1 - ts) * ts * ctrl[0]
                      + ts ** 2 * x1)
                qy = ((1 - ts) ** 2 * y0
                      + 2 * (1 - ts) * ts * ctrl[1]
                      + ts ** 2 * y1)
                qxi = np.clip(qx.round().astype(int),
                              0, hole.shape[1] - 1)
                qyi = np.clip(qy.round().astype(int),
                              0, hole.shape[0] - 1)
                if hole[qyi, qxi].mean() < 0.8:
                    ctrl = None       # curve leaves the hole
            if seg_in < 0.8 and ctrl is None:
                continue
            # Pairing cost ranks tangent alignment above a
            # small gap advantage (cycle 5406): lines crossing
            # behind the occluder (hair strands, crossed
            # straps) have nearer WRONG partners -- the
            # horizontal arms (gap 41, cos 0.936) beat the
            # true diagonal continuations (gap 44, cos 1.0)
            # under nearest-first, so the bridges bowed into
            # two parallel lines and never crossed.  A line
            # continues in its own direction; direction
            # mismatch is penalised quartically so alignment
            # decides unless the gap difference is large.
            cost = gap / min(cos_i, cos_j) ** 4
            cands.append((cost, gap, i, j, ctrl))
    cands.sort(key=lambda c: c[0])
    used = set()
    for cost, gap, i, j, ctrl in cands:
        if i in used or j in used:
            continue
        used.update((i, j))
        info["bridged_pairs"] += 1
        if ctrl is not None:
            info["curved_pairs"] += 1
        if abs(stubs[i]["radius"] - stubs[j]["radius"]) >= 1.0:
            info["tapered_pairs"] += 1
        (x0, y0), (x1, y1) = (stubs[i]["touch"],
                              stubs[j]["touch"])
        pair_mask = np.zeros_like(hole)
        # Per-px bridge parameter t (cycle 5407 ink grading):
        # the t whose stamp centre passes nearest the px, so
        # overlapping stamps do not bias ink toward whichever
        # end stamped last.
        pair_t = np.zeros(hole.shape, np.float32)
        pair_d = np.full(hole.shape, np.inf, np.float32)
        for t in np.linspace(0, 1, max(2, int(gap * 3))):
            # radius interpolates stub to stub (taper, 5402)
            radius = stubs[i]["radius"] * (1 - t) \
                + stubs[j]["radius"] * t
            if ctrl is None:
                cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            else:
                cx = ((1 - t) ** 2 * x0
                      + 2 * (1 - t) * t * ctrl[0] + t ** 2 * x1)
                cy = ((1 - t) ** 2 * y0
                      + 2 * (1 - t) * t * ctrl[1] + t ** 2 * y1)
            # disc stamp, radius+0.5 so a half-pixel centre
            # (even-width line) does not skip its middle row;
            # a square stamp made diagonal bridges ~40% wider
            reach = int(radius) + 1
            for y in range(int(cy) - reach,
                           int(cy) + reach + 1):
                for x in range(int(cx) - reach,
                               int(cx) + reach + 1):
                    if (x - cx) ** 2 + (y - cy) ** 2 \
                            > (radius + 0.5) ** 2:
                        continue
                    if 0 <= y < hole.shape[0] \
                            and 0 <= x < hole.shape[1] \
                            and hole[y, x]:
                        bridge[y, x] = True
                        pair_mask[y, x] = True
                        d2 = (x - cx) ** 2 + (y - cy) ** 2
                        if d2 < pair_d[y, x]:
                            pair_d[y, x] = d2
                            pair_t[y, x] = t
        ink_i, ink_j = stubs[i]["ink"], stubs[j]["ink"]
        if pair_mask.any() and ink_i is not None \
                and ink_j is not None:
            # Grade ink stub to stub (cycle 5407): uniform
            # mean stepped at both hole edges when the line
            # crosses a shadow boundary behind the occluder.
            if np.abs(ink_i - ink_j).max() >= 24:
                info["ink_graded_pairs"] += 1
            ts = pair_t[pair_mask][:, None]
            paints.append((pair_mask,
                           ink_i * (1 - ts) + ink_j * ts))
        elif pair_mask.any() and (ink_i is not None
                                  or ink_j is not None):
            paints.append((pair_mask,
                           ink_i if ink_i is not None
                           else ink_j))
    info["stub_unpaired"] = len(stubs) - len(used)
    return bridge, paints
