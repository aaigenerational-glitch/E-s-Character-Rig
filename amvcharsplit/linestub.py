"""Clean/redraw line-stub continuation judge (queue
item 4, step 4).

Steps 1-3 landed the line prior (linework.py), the
trapped-ball cel regions (trappedball.py) and the
palette-band flat fill (palettefill.py, wired behind
``--clean-palette-fill``).  The fill keeps line px
byte-identical, so where the blackhat line prior breaks
-- a faint strand seam, a JPEG-softened boot edge --
the filled plate keeps the break: two line stubs facing
each other across flat fill.  This step judges which
stubs may be continued; ``apply_line_stubs`` (cycle
5332) draws them 1px wide in the stub endpoints' line
colour on the majority-owner plate behind
``--clean-line-stubs`` (default off).

Crop-level defect found this cycle (stored probe): the
raw blackhat skeleton is spur-dominated -- 526 raw
endpoints on the schoolgirl, 638 on full-body -- and
sign-free tangent pairing (regions.pair_line_endpoints
semantics) bridges noise: at gap <= 40 it proposed
diagonal cuts across hair strands and a zigzag across
the belt buckle (overlay inspected).  Three guards make
continuation honest:

- spur pruning: skeleton branches shorter than
  ``min_branch`` (scale-chosen, ~0.7% of canvas height,
  floor 4) ending at a junction are removed before
  endpoint census -- most raw endpoints are spurs, not
  stub ends (schoolgirl 526 -> 207 pruned endpoints,
  47 eligible after edge/component/cluster guards);
- signed outward tangents: the continuation direction
  must point AWAY from the stroke behind the endpoint
  (centroid-signed PCA tangent), both ends, cos >= 0.8
  -- sign-free pairing joined strokes turning away;
- short gaps only: ``gap_cap`` ~1% of canvas height
  (floor 6px), endpoints interior (not silhouette
  edge), line component >= 20px, segment inside the
  silhouette, greedy nearest-first so one stub end
  sprouts at most one continuation.

Stored measurement with these guards: full-body 7
continuations / 66px (gaps 4.1-13.0px, hair-strand,
topwear-seam and boot-edge breaks, crop-inspected --
segments sit on the strand/seam line), schoolgirl 0
(47 eligible endpoints, none paired), sheet 0.  Zero is
a verdict, not a failure: on those canvases no stub
pair survives the guards, and inventing continuations
there would draw lines the art does not support.
Unpaired eligible endpoints are counted, never forced.
"""

import json
import math
import os
from collections import Counter

from .linework import extract_line_mask
from .regions import _endpoint_tangent, _skeletonize

LINESTUB_VERSION = 1
MIN_COMPONENT_PX = 20
MIN_COS = 0.80
CLUSTER_PX = 3
MIN_GAP = 4.0
DISCLAIMER = ("line-stub continuation proposals from "
              "the classical blackhat line prior with "
              "spur pruning and signed outward tangents; "
              "redrawn proposals, NOT recovered line art")


def min_branch_for_height(height):
    return max(4, round(0.007 * height))


def gap_cap_for_height(height):
    return max(6.0, float(round(0.01 * height)))


def _neighbours(skel, x, y):
    return [(x + dx, y + dy)
            for dy in (-1, 0, 1) for dx in (-1, 0, 1)
            if (dx or dy)
            and 0 <= y + dy < skel.shape[0]
            and 0 <= x + dx < skel.shape[1]
            and skel[y + dy, x + dx]]


def _endpoints(skel):
    import numpy as np
    from scipy import ndimage
    counts = ndimage.convolve(
        skel.astype(float), np.ones((3, 3)),
        mode="constant") - skel
    ys, xs = np.nonzero(skel & (counts == 1))
    return [(int(x), int(y)) for x, y in zip(xs, ys)], counts


def prune_spurs(skel, min_branch):
    """Remove skeleton branches shorter than
    ``min_branch`` px that end at a junction, and whole
    components shorter than ``min_branch``.  True stub
    ends (long stroke behind them) survive; blackhat
    noise spurs do not."""
    skel = skel.copy()
    while True:
        eps, counts = _endpoints(skel)
        removed = False
        for x, y in eps:
            path = [(x, y)]
            prev, cur = None, (x, y)
            while True:
                ns = [p for p in _neighbours(skel, *cur)
                      if p != prev]
                if len(ns) != 1:
                    break
                prev, cur = cur, ns[0]
                path.append(cur)
                if counts[cur[1], cur[0]] != 2:
                    break
            end = path[-1]
            if counts[end[1], end[0]] >= 3 \
                    and len(path) - 1 < min_branch:
                # The junction pixel itself is branch root
                # when diagonal adjacency made it a junction
                # (its non-path neighbours stay connected
                # without it, e.g. a vertical stroke); a
                # true junction joining separate strokes
                # keeps its pixel.
                rest = [p for p in _neighbours(skel, *end)
                        if p not in path]
                connected = all(
                    max(abs(a[0] - b[0]),
                        abs(a[1] - b[1])) <= 1
                    for a, b in zip(rest, rest[1:]))
                for px, py in (path if connected
                               else path[:-1]):
                    skel[py, px] = False
                removed = True
            elif counts[end[1], end[0]] == 1 \
                    and 1 < len(path) < min_branch:
                for px, py in path:
                    skel[py, px] = False
                removed = True
        if not removed:
            return skel


def _outward_tangent(skel, x, y, radius=5):
    """PCA tangent signed to point away from the stroke:
    nearby skeleton px lie behind a stub end, so the
    sign putting the endpoint ahead of their centroid
    is the continuation direction."""
    import numpy as np
    t = _endpoint_tangent(skel, x, y, radius=radius)
    if t is None:
        return None
    y0, y1 = max(0, y - radius), min(skel.shape[0],
                                     y + radius + 1)
    x0, x1 = max(0, x - radius), min(skel.shape[1],
                                     x + radius + 1)
    ys, xs = np.nonzero(skel[y0:y1, x0:x1])
    cx, cy = xs.mean() + x0, ys.mean() + y0
    if (x - cx) * t[0] + (y - cy) * t[1] < 0:
        t = (-t[0], -t[1])
    return t


def judge_line_stubs(result_dir, out_dir):
    """Judge stub continuations of a stored result.
    Writes linestub.json, continuation_mask.png (segment
    px only) and an overlay under ``out_dir``; returns
    the report dict.  The result folder is only read."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    os.makedirs(out_dir, exist_ok=True)
    report = {"version": LINESTUB_VERSION,
              "result_dir": result_dir,
              "disclaimer": DISCLAIMER,
              "problems": [], "continuations": []}
    try:
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        report["problems"].append(f"manifest unreadable: {e}")
        _write(report, out_dir)
        return report
    source_path = manifest.get("source")
    if not source_path or not os.path.exists(source_path):
        report["problems"].append(
            f"source image missing: {source_path!r}; "
            "line stubs not judged")
        _write(report, out_dir)
        return report
    source = np.array(Image.open(source_path).convert("RGB"))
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
            mask = np.array(Image.open(os.path.join(
                result_dir, layer["file"])).convert("RGBA")
            )[:, :, 3] > 10
        except Exception as e:
            report["problems"].append(
                f"{name}: unreadable: {e}")
            continue
        if mask.shape != source.shape[:2]:
            report["problems"].append(
                f"{name}: canvas {mask.shape} != "
                f"source {source.shape[:2]}")
            continue
        layers[name] = mask
    if not layers:
        report["problems"].append("no readable layers")
        _write(report, out_dir)
        return report

    silhouette = np.logical_or.reduce(list(layers.values()))
    line, _, kernel, _ = extract_line_mask(source, silhouette)
    height = source.shape[0]
    min_branch = min_branch_for_height(height)
    gap_cap = gap_cap_for_height(height)
    report.update({"kernel": kernel,
                   "min_branch": min_branch,
                   "gap_cap": gap_cap,
                   "line_px": int(line.sum())})
    skel = _skeletonize(line)
    raw_eps, _ = _endpoints(skel)
    pruned = prune_spurs(skel, min_branch)
    eps, _ = _endpoints(pruned)
    report["skeleton_px"] = int(skel.sum())
    report["pruned_skeleton_px"] = int(pruned.sum())
    report["raw_endpoints"] = len(raw_eps)
    report["pruned_endpoints"] = len(eps)

    labels, _n = ndimage.label(line, np.ones((3, 3), int))
    sizes = np.bincount(labels.ravel())
    dist_out = ndimage.distance_transform_edt(silhouette)
    withheld = Counter()
    kept = []
    for x, y in eps:
        if dist_out[y, x] <= 2:
            withheld["silhouette-edge"] += 1
            continue
        if sizes[labels[y, x]] < MIN_COMPONENT_PX:
            withheld["small-component"] += 1
            continue
        t = _outward_tangent(pruned, x, y)
        if t is None:
            withheld["no-tangent"] += 1
            continue
        if any((x - q[0][0]) ** 2 + (y - q[0][1]) ** 2
               <= CLUSTER_PX ** 2 for q in kept):
            withheld["clustered-duplicate"] += 1
            continue
        kept.append(((x, y), int(labels[y, x]), t))
    report["eligible_endpoints"] = len(kept)

    cands = []
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            (p, lp, tp), (q, lq, tq) = kept[i], kept[j]
            if lp == lq:
                continue
            dx, dy = q[0] - p[0], q[1] - p[1]
            d = math.hypot(dx, dy)
            if d < MIN_GAP or d > gap_cap:
                continue
            ux, uy = dx / d, dy / d
            if ux * tp[0] + uy * tp[1] < MIN_COS:
                continue
            if -(ux * tq[0] + uy * tq[1]) < MIN_COS:
                continue
            seg = [(round(p[0] + ux * s),
                    round(p[1] + uy * s))
                   for s in np.linspace(0, d, int(d) + 1)]
            if not all(silhouette[sy, sx] for sx, sy in seg):
                continue
            owners = Counter()
            for sx, sy in seg:
                for name, mask in layers.items():
                    if mask[sy, sx]:
                        owners[name] += 1
                        break
            cands.append((d, p, q, owners))
    cands.sort(key=lambda c: c[0])
    report["candidate_pairs"] = len(cands)
    used = set()
    continuation = np.zeros(line.shape, dtype=bool)
    for d, p, q, owners in cands:
        if p in used or q in used:
            continue
        used.add(p)
        used.add(q)
        ux, uy = (q[0] - p[0]) / d, (q[1] - p[1]) / d
        seg_px = 0
        for s in np.linspace(0, d, int(d) + 1):
            sx, sy = round(p[0] + ux * s), round(p[1] + uy * s)
            if not continuation[sy, sx]:
                continuation[sy, sx] = True
                seg_px += 1
        report["continuations"].append({
            "from": list(p), "to": list(q),
            "gap": round(d, 1), "segment_px": seg_px,
            "owners": dict(owners.most_common()),
            "majority_owner": owners.most_common(1)[0][0]
            if owners else None})
    withheld["eligible-unpaired"] = len(kept) - len(used)
    report["withheld"] = dict(sorted(withheld.items()))
    report["continuation_px"] = int(continuation.sum())

    Image.fromarray(
        (continuation * 255).astype(np.uint8)).save(
        os.path.join(out_dir, "continuation_mask.png"))
    overlay = (source.astype(np.float64) * 0.45).astype(
        np.uint8)
    overlay[line] = [120, 120, 120]
    overlay[pruned] = [255, 0, 255]
    overlay[continuation] = [0, 255, 255]
    Image.fromarray(overlay).save(
        os.path.join(out_dir, "linestub_overlay.png"))
    _write(report, out_dir)
    return report


def apply_line_stubs(result_dir):
    """Draw judged continuations on their owner plates.

    Behind ``--clean-line-stubs`` (default off, cycle
    5332 wiring of the 5331 judge).  The judge runs into
    a temp dir first; a judge problem, a continuation
    whose majority owner has no manifest layer, or a
    segment outside the canvas applies NOTHING (every
    continuation is validated before the first plate is
    written).  Segment px are drawn 1px wide in the
    median source colour of the two stub endpoints, on
    the majority-owner plate only, and only where that
    plate already has alpha -- alpha and section shapes
    never change, no px is invented outside a section.
    Segment px the owner does not claim withhold counted
    (``owner-alpha-absent``); eligible unpaired stub
    ends stay unpaired, counted from the judge.  The
    drawn line is thinner than a 2px stub and is a
    redrawn proposal, not recovered line art.  Returns
    a summary dict; ``applied`` False means no file was
    modified."""
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "continuations": 0,
               "segment_px": 0, "drawn_px": 0,
               "withheld_px": 0, "withheld": {},
               "sections": {}, "problems": [],
               "defects": []}
    tmp = tempfile.mkdtemp(prefix="linestub_")
    try:
        report = judge_line_stubs(result_dir, tmp)
        if report["problems"]:
            summary["problems"].extend(report["problems"])
            return summary
        summary["judge_withheld"] = report.get("withheld",
                                               {})
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
        files = {}
        for layer in manifest.get("layers") or []:
            if isinstance(layer, dict) and layer.get("file"):
                files.setdefault(layer.get("name"),
                                 layer["file"])
        source = np.array(Image.open(
            manifest["source"]).convert("RGB"))
        height, width = source.shape[:2]
        # Validate every continuation and load every
        # owner plate before writing any.
        plates = {}
        plan = []  # (owner, [(x, y)], line colour)
        for c in report["continuations"]:
            owner = c.get("majority_owner")
            if owner not in files:
                summary["problems"].append(
                    f"{owner}: continuation owner has no "
                    "manifest layer; applying nothing")
                continue
            (x0, y0), (x1, y1) = c["from"], c["to"]
            d = math.hypot(x1 - x0, y1 - y0)
            seg = [(round(x0 + (x1 - x0) / d * s),
                    round(y0 + (y1 - y0) / d * s))
                   for s in np.linspace(0, d, int(d) + 1)] \
                if d else [(x0, y0)]
            seg = list(dict.fromkeys(seg))
            if not all(0 <= x < width and 0 <= y < height
                       for x, y in seg):
                summary["problems"].append(
                    f"{owner}: segment {c['from']}->"
                    f"{c['to']} leaves the canvas; "
                    "applying nothing")
                continue
            if owner not in plates:
                plates[owner] = np.array(Image.open(
                    os.path.join(result_dir,
                                 files[owner]))
                    .convert("RGBA"))
                if plates[owner].shape[:2] != (height,
                                                width):
                    summary["problems"].append(
                        f"{owner}: plate canvas "
                        f"{plates[owner].shape[:2]} != "
                        f"source {(height, width)}; "
                        "applying nothing")
            colour = np.median(
                np.stack([source[y0, x0],
                          source[y1, x1]]), axis=0)
            plan.append((owner, seg,
                         tuple(int(round(v))
                               for v in colour)))
        if summary["problems"]:
            return summary
        for owner, seg, colour in plan:
            plate = plates[owner]
            drawn = 0
            for x, y in seg:
                summary["segment_px"] += 1
                if plate[y, x, 3] <= 10:
                    summary["withheld_px"] += 1
                    summary["withheld"][
                        "owner-alpha-absent"] = summary[
                        "withheld"].get(
                            "owner-alpha-absent", 0) + 1
                    continue
                if tuple(plate[y, x, :3]) != colour:
                    plate[y, x, :3] = colour
                    drawn += 1
            summary["continuations"] += 1
            summary["drawn_px"] += drawn
            summary["sections"][owner] = summary[
                "sections"].get(owner, 0) + drawn
        for owner, plate in plates.items():
            if summary["sections"].get(owner):
                Image.fromarray(plate).save(os.path.join(
                    result_dir, files[owner]))
        summary["applied"] = True
        unpaired = summary["judge_withheld"].get(
            "eligible-unpaired", 0)
        if unpaired:
            summary["defects"].append(
                f"{unpaired} eligible stub ends unpaired "
                "-- no continuation drawn, breaks kept")
        if summary["withheld_px"]:
            summary["defects"].append(
                f"{summary['withheld_px']} segment px "
                "withheld (owner-alpha-absent) -- alpha "
                "never invented outside a section")
        return summary
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write(report, out_dir):
    with open(os.path.join(out_dir, "linestub.json"),
              "w") as f:
        json.dump(report, f, indent=1)


def format_report(report):
    lines = [f"line-stub continuation judge: "
             f"{report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"problem: {problem}")
    if "line_px" in report:
        lines.append(
            f"kernel {report['kernel']} min_branch "
            f"{report['min_branch']} gap_cap "
            f"{report['gap_cap']}: line "
            f"{report['line_px']}px, endpoints raw "
            f"{report['raw_endpoints']} -> pruned "
            f"{report['pruned_endpoints']} -> eligible "
            f"{report['eligible_endpoints']}, "
            f"continuations "
            f"{len(report['continuations'])} "
            f"({report['continuation_px']}px), withheld "
            f"{report['withheld']}")
    for c in report["continuations"]:
        lines.append(
            f"  {c['from']}->{c['to']} gap {c['gap']}px "
            f"owner {c['majority_owner']} {c['owners']}")
    return "\n".join(lines)
