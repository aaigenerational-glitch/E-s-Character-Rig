"""Nose-stroke recovery judge (research queue item 3, step 10).

Cycle 5321 wired mouth recovery and left the full-body
stored ``nose`` section as 14px of mouth-stroke remnants
[288,183,304,192] -- still misnamed -- while crop
inspection this cycle shows the real nose is a thin
vertical curved stroke above the mouth (components
[287,154,289,164] and [287,168,289,175], unclaimed on the
face plate), and the schoolgirl has no nose section at
all -- its nose is a faint shadow with no dark stroke,
and the only dark component in its zone is a 3px glasses
-bridge remnant [68,76,69,79] touching the eyelash/frame
sections, which the adjacency guard below excludes, so
the honest schoolgirl verdict is no-stroke-found.  This judge names that state; it creates and
moves nothing (a later apply must remove/replace a
suspect stored nose honestly, never duplicate it).

Zone anchors on the iris boxes like the brow/mouth
judges: centre between iris centres, +-1.0 iris widths
(the full-body iris-l box is a fragment, so the anchor
sits ~0.7 widths right of the real stroke), from iris
top + 0.4 iris heights to the mouth top when a mouth
section exists, else iris bottom + 2 iris heights,
capped at the face bbox bottom.  A candidate component
is dark-or-saturated source px inside the (1px-dilated)
face, unclaimed by iris/eyelash/glasses/eyebrow/mouth
sections, at most 0.4 iris widths wide (a nose stroke is
thin; hair tips and shadow masses are wide), at least
3px, and interior to the zone -- a component touching
the zone top is a hair-strand tip between the eyes, one
touching the bottom is mouth/chin territory.  Components
cluster by x-centre proximity (gap <= 0.35 iris widths);
the heaviest cluster is the candidate, lighter clusters
are named strays, and a rival cluster at least half the
candidate's px makes the verdict ambiguous rather than
chosen.  Claimant census names whose px the candidate
would move (front hair / stored nose).

Verdicts, never a guessed nose:

- present: a stored nose whose centroid sits in the zone
  and which covers at least half the candidate (or no
  candidate contradicts it).
- stored-nose-suspect: a stored nose exists but its
  centroid sits outside the zone (the full-body mouth
  remnants) -- the candidate fields still report the
  real stroke when one is found.
- recoverable / recoverable-partial: no stored nose and
  a candidate cluster (partial when under 8px or shorter
  than 0.35 iris heights).
- ambiguous: rival clusters; all named, none chosen.
- no-stroke-found: no candidate component in the zone.

Step 11 (cycle 5323) wires the apply behind
--clean-nose-recover (default off): recoverable verdicts
create the nose as its own section, and a
stored-nose-suspect with a candidate is replaced whole
-- its remnants transfer to the mouth section they meet
(the full-body mouth-stroke px) or fall back to the face
plate counted, never duplicated and never silently
dropped.  A suspect with a rival cluster at least half
the candidate withholds as ambiguous-rival.
"""

import json
import os

from .headcrop import plan_head_crop
from .taxonomy import parse_layer_name

NOSERECOVER_VERSION = 1
DARK_DROP = 40
SAT_MIN = 60
DISCLAIMER = ("nose stroke candidates from source pixels in "
              "the iris-anchored nose zone; proposals for "
              "inspection, NOT recovered layers")


def _parse(name):
    try:
        return parse_layer_name(name)
    except ValueError:
        return {"view": None, "base": None, "side": None,
                "piece": None, "inpainted": False}


def _bbox(mask):
    import numpy as np
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()),
            int(xs.max()) + 1, int(ys.max()) + 1]


def judge_nose_recovery(result_dir, source_path, out_dir):
    """Judge nose zones of a stored result against its
    source.  Returns the report dict; the result folder is
    only read."""
    import numpy as np
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    try:
        source = np.array(Image.open(source_path).convert("RGB"))
    except Exception as e:
        report = {"version": NOSERECOVER_VERSION,
                  "result_dir": result_dir, "source": source_path,
                  "disclaimer": DISCLAIMER,
                  "problems": [f"source unreadable: {e}"],
                  "views": {}}
        _write(report, out_dir)
        return report
    report, candidates = _judge(
        result_dir, source, os.path.join(out_dir, "plan"))
    report["source"] = source_path
    for view, mask in sorted(candidates.items()):
        path = os.path.join(out_dir, f"nose_{view}_candidate.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(path)
        report["views"][view]["nose"]["candidate_mask"] = path
    _write(report, out_dir)
    return report


def _judge(result_dir, source, plan_dir):
    """Judge against source RGB array; return (report,
    {view: candidate mask}) where a candidate was found."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    plan = plan_head_crop(result_dir, plan_dir)
    report = {"version": NOSERECOVER_VERSION,
              "result_dir": result_dir, "source": None,
              "disclaimer": DISCLAIMER,
              "problems": list(plan["problems"]), "views": {}}
    candidates = {}
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        report["problems"].append(f"manifest unreadable: {e}")
        return report, candidates
    layers = {}
    for layer in manifest.get("layers") or []:
        if not isinstance(layer, dict) or not layer.get("file"):
            continue
        try:
            layers[layer["name"]] = np.array(Image.open(
                os.path.join(result_dir, layer["file"])
            ).convert("RGBA"))
        except Exception as e:
            report["problems"].append(
                f"{layer.get('name')}: unreadable: {e}")
    if not layers:
        report["problems"].append("no readable layers")
        return report, candidates
    shape = next(iter(layers.values())).shape[:2]
    if source.shape[:2] != shape:
        report["problems"].append(
            f"source {source.shape[:2]} != canvas {shape} -- "
            "zones do not map to source pixels")
        return report, candidates
    lum = source.astype(float).mean(axis=2)
    sat = source.astype(float).max(axis=2) \
        - source.astype(float).min(axis=2)

    for view, vrow in sorted(plan["views"].items()):
        out_view = {"plan_verdict": vrow["verdict"], "nose": None}
        report["views"][view] = out_view
        if vrow["verdict"] != "planned":
            continue

        def get(base, side=None):
            for name, rgba in layers.items():
                p = _parse(name)
                if p["base"] == base and p["side"] == side \
                        and not p["inpainted"] \
                        and (p["view"] or "single") == view:
                    return name, rgba[:, :, 3] > 10, rgba
            return None, None, None

        face_name, face_mask, face_rgba = get("face")
        if face_name is None or not face_mask.any():
            report["problems"].append(f"{view}: no face layer")
            continue
        face_box = _bbox(face_mask)
        face_lum = float(np.median(
            face_rgba[:, :, :3][face_mask].astype(float)
            .mean(axis=1)))
        iris = {}
        for side in ("l", "r"):
            _n, mask, _r = get("iris", side)
            if mask is not None and mask.any():
                iris[side] = _bbox(mask)
        if len(iris) != 2:
            report["problems"].append(
                f"{view}: iris pair incomplete "
                f"({sorted(iris)}) -- zone cannot anchor")
            continue
        iw = sum(b[2] - b[0] for b in iris.values()) / 2
        ih = sum(b[3] - b[1] for b in iris.values()) / 2
        iris_top = min(b[1] for b in iris.values())
        iris_bottom = max(b[3] for b in iris.values())
        cx = sum((b[0] + b[2]) / 2 for b in iris.values()) / 2
        _mn, mouth_mask, _mr = get("mouth")
        mouth_top = _bbox(mouth_mask)[1] \
            if mouth_mask is not None and mouth_mask.any() \
            else None
        zone_bottom = iris_bottom + 2.0 * ih
        if mouth_top is not None:
            zone_bottom = min(zone_bottom, mouth_top)
        zone = [max(int(cx - 1.0 * iw), 0),
                int(iris_top + 0.4 * ih),
                min(int(cx + 1.0 * iw), shape[1]),
                min(face_box[3], int(zone_bottom), shape[0])]
        sub = (slice(zone[1], zone[3]), slice(zone[0], zone[2]))
        face_dil = ndimage.binary_dilation(
            face_mask, np.ones((3, 3), bool))
        cand = ((lum[sub] <= face_lum - DARK_DROP)
                | (sat[sub] >= SAT_MIN)) & face_dil[sub]
        # feature sections own their px; nose/front-hair
        # claims stay in and are named by the census
        for name, rgba in layers.items():
            p = _parse(name)
            if (p["view"] or "single") != view:
                continue
            if p["base"] in ("iris", "eyelash", "glasses",
                             "eyebrow", "mouth"):
                cand &= ~(rgba[sub][:, :, 3] > 10)
        # a component touching a feature section is a frame
        # remnant (schoolgirl glasses bridge), not a nose
        feature_claim = np.zeros(cand.shape, bool)
        for name, rgba in layers.items():
            p = _parse(name)
            if (p["view"] or "single") != view:
                continue
            if p["base"] in ("iris", "eyelash", "glasses",
                             "eyebrow", "mouth"):
                feature_claim |= rgba[sub][:, :, 3] > 10
        feature_dil = ndimage.binary_dilation(
            feature_claim, np.ones((3, 3), bool))
        labels, n = ndimage.label(cand, np.ones((3, 3), int))
        comps = []
        excluded_adjacent = []
        for i in range(1, n + 1):
            ys, xs = np.nonzero(labels == i)
            w = int(xs.max() - xs.min() + 1)
            h = int(ys.max() - ys.min() + 1)
            if len(xs) < 3 or w > 0.4 * iw or h > 1.6 * ih:
                continue
            if xs.min() <= 0 or xs.max() >= cand.shape[1] - 1 \
                    or ys.min() <= 0 \
                    or ys.max() >= cand.shape[0] - 1:
                continue
            if (feature_dil[labels == i]).any():
                excluded_adjacent.append({
                    "px": int(len(xs)),
                    "bbox": [int(xs.min() + zone[0]),
                             int(ys.min() + zone[1]),
                             int(xs.max() + 1 + zone[0]),
                             int(ys.max() + 1 + zone[1])]})
                continue
            comps.append({
                "px": int(len(xs)),
                "bbox": [int(xs.min() + zone[0]),
                         int(ys.min() + zone[1]),
                         int(xs.max() + 1 + zone[0]),
                         int(ys.max() + 1 + zone[1])],
                "cx": float(xs.mean() + zone[0]),
                "_mask": labels == i,
            })
        # cluster by x-centre proximity: the two halves of
        # a curved nose stroke share an x, strays sit apart
        comps.sort(key=lambda c: c["cx"])
        clusters = []
        for comp in comps:
            if clusters and comp["cx"] \
                    - clusters[-1][-1]["cx"] <= 0.35 * iw:
                clusters[-1].append(comp)
            else:
                clusters.append([comp])
        clusters.sort(key=lambda cl: -sum(c["px"] for c in cl))

        nose_name, nose_mask, _nr = get("nose")
        nose_present = bool(
            nose_mask is not None and nose_mask.any())
        row = {"name": nose_name, "zone": zone,
               "nose_present": nose_present,
               "stored_bbox": _bbox(nose_mask)
               if nose_present else None,
               "components": [{k: c[k] for k in ("px", "bbox")}
                              for c in comps],
               "excluded_adjacent_feature": excluded_adjacent}
        out_view["nose"] = row

        cand_mask = None
        if clusters:
            best = clusters[0]
            group = np.zeros(cand.shape, bool)
            for comp in best:
                group |= comp["_mask"]
            ys, xs = np.nonzero(group)
            row.update({
                "candidate_px": int(group.sum()),
                "candidate_bbox": [int(xs.min() + zone[0]),
                                   int(ys.min() + zone[1]),
                                   int(xs.max() + 1 + zone[0]),
                                   int(ys.max() + 1 + zone[1])],
                "stray_px": int(sum(
                    c["px"] for cl in clusters[1:] for c in cl)),
            })
            rival_px = sum(c["px"] for c in clusters[1]) \
                if len(clusters) > 1 else 0
            row["rival_px"] = int(rival_px)
            claimed_by = {}
            for name, rgba in layers.items():
                p = _parse(name)
                if (p["view"] or "single") != view \
                        or p["base"] == "face":
                    continue
                k = int((group
                         & (rgba[sub][:, :, 3] > 10)).sum())
                if k:
                    claimed_by[name] = k
            row["claimed_by"] = claimed_by
            cand_mask = np.zeros(shape, bool)
            cand_mask[sub] = group

        if nose_present:
            ys, xs = np.nonzero(nose_mask)
            centroid = [float(xs.mean()), float(ys.mean())]
            row["stored_centroid"] = [round(v, 1)
                                      for v in centroid]
            in_zone = zone[0] <= centroid[0] < zone[2] \
                and zone[1] <= centroid[1] < zone[3]
            overlap = int((cand_mask & nose_mask).sum()) \
                if cand_mask is not None else 0
            row["candidate_overlap_stored_px"] = overlap
            if in_zone and (cand_mask is None
                            or overlap >= 0.5
                            * row["candidate_px"]):
                row["verdict"] = "present"
            else:
                row["verdict"] = "stored-nose-suspect"
        elif not clusters:
            row["verdict"] = "no-stroke-found"
        elif row["rival_px"] >= 0.5 * row["candidate_px"]:
            row["verdict"] = "ambiguous"
        else:
            bbox = row["candidate_bbox"]
            row["verdict"] = "recoverable-partial" \
                if row["candidate_px"] < 8 \
                or bbox[3] - bbox[1] < 0.35 * ih \
                else "recoverable"
        if cand_mask is not None \
                and row["verdict"] != "ambiguous":
            candidates[view] = cand_mask
    return report, candidates


def _write(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def format_report(report):
    lines = [f"nose recovery: {report['result_dir']}",
             report["disclaimer"]]
    for problem in report["problems"]:
        lines.append(f"  problem: {problem}")
    for view, vrow in sorted(report["views"].items()):
        lines.append(f"  {view}: plan={vrow['plan_verdict']}")
        m = vrow.get("nose")
        if m:
            lines.append(
                f"    nose: {m['verdict']} zone={m['zone']} "
                f"stored={m['stored_bbox']} "
                f"candidate={m.get('candidate_bbox')} "
                f"claimed_by={m.get('claimed_by')}")
    return "\n".join(lines)


def apply_nose_recovery(result_dir, source):
    """Create/replace a nose section judged recoverable.

    ``source`` is a path or an RGB array matching the
    canvas (split passes its in-memory source).  A
    recoverable / recoverable-partial verdict (no stored
    nose) creates the nose as its own section -- source
    colours at the judged stroke core, parent face,
    canonical nose z.  A stored-nose-suspect verdict with
    a candidate replaces the misnamed section: the suspect
    is removed whole and named in ``replaced_sections``
    (never duplicated), its px transfer with their stored
    colours to the view's mouth when the suspect bbox
    meets the mouth bbox (the full-body remnants are
    mouth-stroke px), else px the face does not claim move
    to the face plate and claimed px are counted
    overlap-skipped.  Candidate px another section claims
    (front hair) are cleared from that claimant; a
    claimant emptied by the move is removed whole and
    named missing.  Present / ambiguous / no-stroke-found,
    a suspect with no candidate, and a suspect whose rival
    cluster is at least half the candidate withhold
    counted; a judge problem applies nothing.  Returns a
    summary dict; ``applied`` False means no file was
    modified.
    """
    import re
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "created": [],
               "created_px": 0, "moved_px": 0,
               "transferred_px": 0, "overlap_skipped_px": 0,
               "withheld_px": 0, "withheld": {},
               "verdicts": {}, "removed_sections": [],
               "replaced_sections": [],
               "records": {}, "defects": [], "problems": [],
               "disclaimer": DISCLAIMER}
    if isinstance(source, (str, os.PathLike)):
        try:
            source_rgb = np.array(
                Image.open(source).convert("RGB"))
        except Exception as e:
            summary["problems"].append(f"source unreadable: {e}")
            return summary
    else:
        source_rgb = np.asarray(source)[:, :, :3]
    plan_dir = tempfile.mkdtemp(prefix="amvcharsplit_nose_")
    try:
        report, candidates = _judge(
            result_dir, source_rgb, plan_dir)
    finally:
        shutil.rmtree(plan_dir, ignore_errors=True)
    if report["problems"]:
        summary["problems"] = list(report["problems"])
        return summary
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        summary["problems"].append(f"manifest unreadable: {e}")
        return summary
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        summary["problems"].append(
            "manifest has no layers list; nose recovery "
            "not applied")
        return summary
    by_name = {}
    for layer in layers:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            by_name.setdefault(layer["name"], []).append(layer)

    def _plate(name):
        return np.array(Image.open(os.path.join(
            result_dir, by_name[name][0]["file"])
        ).convert("RGBA"))

    # Resolve every creation/replacement before writing.
    planned = []  # (view, name, face, mask, verdict,
    #                claimed_by, suspect_name, transfer_to)
    for view, vrow in sorted(report["views"].items()):
        if vrow["plan_verdict"] != "planned":
            summary["defects"].append(
                f"{view}: plan {vrow['plan_verdict']} -- "
                "no nose judged or created")
            continue
        nrow = vrow["nose"] or {}
        name = ("nose" if view == "single"
                else f"{view} nose")
        verdict = nrow.get("verdict")
        summary["verdicts"][name] = verdict
        cand_px = nrow.get("candidate_px") or 0
        actionable = verdict in ("recoverable",
                                 "recoverable-partial") or (
            verdict == "stored-nose-suspect" and cand_px)
        if actionable and (nrow.get("rival_px") or 0) \
                >= 0.5 * cand_px and cand_px:
            actionable = False
            verdict = "ambiguous-rival"
            summary["verdicts"][name] = verdict
        if not actionable:
            reason = ("suspect-no-candidate"
                      if verdict == "stored-nose-suspect"
                      else verdict)
            px = cand_px or (
                _plate(nrow["name"])[:, :, 3] > 10).sum() \
                if verdict == "stored-nose-suspect" \
                and nrow.get("name") in by_name else cand_px
            if px:
                summary["withheld"][name] = {
                    "px": int(px), "reasons": [reason]}
                summary["withheld_px"] += int(px)
            continue
        suspect = nrow.get("name") \
            if verdict == "stored-nose-suspect" else None
        if verdict != "stored-nose-suspect" and name in by_name:
            summary["problems"].append(
                f"{name}: layer already exists -- refusing "
                "to duplicate a nose section")
            return summary
        if suspect is not None and (
                len(by_name.get(suspect, [])) != 1):
            summary["problems"].append(
                f"{name}: suspect {suspect} without exactly "
                "one manifest record; recovery not applied")
            return summary
        face_name = next(
            (n for n in by_name
             if _parse(n)["base"] == "face"
             and (_parse(n)["view"] or "single") == view), None)
        if face_name is None or len(by_name[face_name]) != 1:
            summary["problems"].append(
                f"{name}: no single face layer in view "
                f"{view} to parent the nose")
            return summary
        mask = candidates.get(view)
        if mask is None or not mask.any():
            summary["problems"].append(
                f"{name}: actionable verdict without a "
                "candidate mask")
            return summary
        claimed_by = {k: v for k, v in
                      (nrow.get("claimed_by") or {}).items()
                      if k != suspect}
        for cname in claimed_by:
            if len(by_name.get(cname, [])) != 1:
                summary["problems"].append(
                    f"{name}: claimant {cname} without "
                    "exactly one manifest record; recovery "
                    "not applied")
                return summary
        # suspect remnants that meet the mouth bbox are
        # mouth-stroke px and transfer there; anything else
        # falls back to the face plate (mouth-foreign
        # precedent), never silently dropped uncounted
        transfer_to = face_name
        if suspect is not None:
            mouth_name = next(
                (n for n in by_name
                 if _parse(n)["base"] == "mouth"
                 and (_parse(n)["view"] or "single") == view
                 and len(by_name[n]) == 1), None)
            if mouth_name is not None:
                sbox = _bbox(_plate(suspect)[:, :, 3] > 10)
                mbox = _bbox(_plate(mouth_name)[:, :, 3] > 10)
                if sbox and mbox and not (
                        sbox[2] + 2 < mbox[0]
                        or mbox[2] + 2 < sbox[0]
                        or sbox[3] + 2 < mbox[1]
                        or mbox[3] + 2 < sbox[1]):
                    transfer_to = mouth_name
        planned.append((view, name, face_name, mask,
                        verdict, claimed_by, suspect,
                        transfer_to))

    next_id = 1
    for layer in layers:
        m = re.match(r"L(\d+)$", str(layer.get("id", "")))
        if m:
            next_id = max(next_id, int(m.group(1)) + 1)
    created = []
    for view, name, face_name, mask, verdict, claimed_by, \
            suspect, transfer_to in planned:
        for cname in sorted(claimed_by):
            crec = by_name[cname][0]
            cplate = _plate(cname)
            clear = mask & (cplate[:, :, 3] > 10)
            summary["moved_px"] += int(clear.sum())
            if not clear.any():
                continue
            cplate[clear] = 0
            cmask = cplate[:, :, 3] > 10
            if not cmask.any():
                layers.remove(crec)
                order = manifest.get("composite_order")
                if isinstance(order, list) and cname in order:
                    order.remove(cname)
                try:
                    os.remove(os.path.join(
                        result_dir, crec["file"]))
                except OSError:
                    pass
                del by_name[cname]
                summary["removed_sections"].append(cname)
                base = _parse(cname)["base"] or cname
                summary["defects"].append(
                    f"{view}: {cname} emptied by the nose "
                    f"move and removed whole; view is "
                    f"{base}-missing, not silently absorbed")
                continue
            Image.fromarray(cplate).save(
                os.path.join(result_dir, crec["file"]))
            crec["pixels"] = int(cmask.sum())
            crec["bbox"] = _bbox(cmask)
            summary["records"][cname] = {
                "pixels": crec["pixels"],
                "bbox": crec["bbox"]}
        if suspect is not None:
            srec = by_name[suspect][0]
            splate = _plate(suspect)
            smask = splate[:, :, 3] > 10
            trec = by_name[transfer_to][0]
            tplate = _plate(transfer_to)
            gain = smask & ~(tplate[:, :, 3] > 10)
            summary["transferred_px"] += int(gain.sum())
            summary["overlap_skipped_px"] += \
                int(smask.sum()) - int(gain.sum())
            if gain.any():
                tplate[gain] = splate[gain]
                Image.fromarray(tplate).save(os.path.join(
                    result_dir, trec["file"]))
                tmask = tplate[:, :, 3] > 10
                trec["pixels"] = int(tmask.sum())
                trec["bbox"] = _bbox(tmask)
                summary["records"][transfer_to] = {
                    "pixels": trec["pixels"],
                    "bbox": trec["bbox"]}
            layers.remove(srec)
            order = manifest.get("composite_order")
            if isinstance(order, list) and suspect in order:
                order.remove(suspect)
            try:
                os.remove(os.path.join(
                    result_dir, srec["file"]))
            except OSError:
                pass
            del by_name[suspect]
            summary["replaced_sections"].append(suspect)
            summary["defects"].append(
                f"{view}: stored {suspect} judged "
                "stored-nose-suspect and replaced whole; "
                f"{int(gain.sum())}px of its remnants "
                f"transferred to {transfer_to}, "
                f"{int(smask.sum()) - int(gain.sum())}px "
                "already claimed there")
        ys, xs = np.nonzero(mask)
        rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
        rgba[mask, :3] = source_rgb[mask]
        rgba[mask, 3] = 255
        layer_id = f"L{next_id:03d}"
        next_id += 1
        fname = "layers/{}_{}.png".format(
            layer_id, name.replace(" ", "_"))
        os.makedirs(os.path.join(result_dir, "layers"),
                    exist_ok=True)
        Image.fromarray(rgba).save(os.path.join(result_dir, fname))
        face_z = by_name[face_name][0].get("z")
        if not isinstance(face_z, (int, float)):
            face_z = 130
        record = {
            "id": layer_id, "name": name, "file": fname,
            "kind": "cutout", "z": face_z + 160,
            "pivot": [float(xs.mean()), float(ys.mean())],
            "parent": face_name,
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "pixels": int(mask.sum()),
            "in_composite": True,
            "taxonomy": {"class": "nose", "family": "feature",
                         "kind": "feature", "status": "emitted",
                         "known": True},
            "recovered": verdict,
            "claimed_by": dict(claimed_by),
        }
        layers.append(record)
        by_name[name] = [record]
        created.append(record)
    order = manifest.get("composite_order")
    if isinstance(order, list):
        for record in created:
            zmap = {n: (recs[0].get("z") if len(recs) == 1
                        else None)
                    for n, recs in by_name.items()}
            pos = len(order)
            for i, other in enumerate(order):
                oz = zmap.get(other)
                if isinstance(oz, (int, float)) \
                        and oz > record["z"]:
                    pos = i
                    break
            order.insert(pos, record["name"])
    with open(os.path.join(result_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    summary["applied"] = True
    summary["created"] = created
    summary["created_px"] = sum(r["pixels"] for r in created)
    return summary
