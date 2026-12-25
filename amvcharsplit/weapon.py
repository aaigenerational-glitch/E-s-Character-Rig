"""Weapon/prop preservation + keep/remove toggle (John 2026-12-25).

Denji's chainsaws were gone: held weapons, arm/head chainsaws,
swords, staffs and guns protrude past the body, so the finder
dropped them as debris and the split fused or lost them.  A
weapon is its own section (weapon-l/r, unsided weapon for
head/centre mounts), rig-parented to hand/forearm/head.

Keep: weapon pixels rescued from the source (attached,
elongated foreground the body layers do not claim) become a
weapon layer in source colours; prop layers are renamed
weapon when they attach at a hand/head.

Remove: weapon/prop layers drop AND the occluded hand/body
is redrawn complete -- palm + fingers where the grip covered
them, in sampled skin palette with ink outline, and the body
area the weapon covered is filled in the donor layer's
palette.  The redraw is geometric/schematic, named as such
in the manifest record, never dressed as recovered art.
"""
import json
import os


def _load_layers(result_dir, manifest):
    import numpy as np
    from PIL import Image
    layers = []
    for rec in manifest["layers"]:
        path = os.path.join(result_dir, rec["file"])
        img = Image.open(path).convert("RGBA")
        layers.append((rec, np.asarray(img).copy()))
    return layers


def _save_layer(result_dir, rec, arr):
    from PIL import Image
    Image.fromarray(arr, "RGBA").save(
        os.path.join(result_dir, rec["file"]))


def _median_colour(arr, mask):
    import numpy as np
    px = arr[:, :, :3][mask]
    if len(px) == 0:
        return (240, 205, 180)
    return tuple(int(v) for v in np.median(px, axis=0))


def draw_hand(arr, centre, size, skin, ink=(25, 25, 25), side="l"):
    """Complete hand: wrist stub + palm + tapered fingers + thumb.

    ``centre`` is the palm centre; the wrist stub extends up so
    the redraw attaches to the forearm instead of floating.
    Fingers taper to rounded tips, lengths index<middle>ring>
    pinky, slight fan and curl.  Skin shading is a darker tone
    of the sampled skin (grayscale sources stay grayscale --
    never a peach cartoon hand on B&W art).
    """
    import cv2
    import numpy as np
    H, W = arr.shape[:2]
    cx, cy = int(centre[0]), int(centre[1])
    s = max(8.0, float(size))
    canvas = np.zeros((H, W), np.uint8)
    # wrist stub up into the forearm
    cv2.line(canvas, (cx, int(cy - s * 0.85)), (cx, cy), 1,
             max(3, int(s * 0.52)))
    # palm: tapered polygon, narrower at wrist, wider at knuckles
    palm = np.array([
        [cx - s * 0.30, cy - s * 0.55], [cx + s * 0.30, cy - s * 0.55],
        [cx + s * 0.44, cy + s * 0.10], [cx + s * 0.40, cy + s * 0.48],
        [cx - s * 0.40, cy + s * 0.48], [cx - s * 0.44, cy + s * 0.10],
    ], np.int32)
    cv2.fillPoly(canvas, [palm], 1)
    sign = 1 if side == "l" else -1
    fingers = []
    for dx, ln, fan in ((-0.32, 0.66, -0.10), (-0.11, 0.82, -0.03),
                        (0.11, 0.76, 0.04), (0.32, 0.54, 0.12)):
        x0, y0 = cx + dx * s, cy + s * 0.42
        x1, y1 = cx + (dx + fan) * s, cy + s * (0.42 + ln)
        w0, w1 = s * 0.085, s * 0.055
        poly = np.array([[x0 - w0, y0], [x0 + w0, y0],
                         [x1 + w1, y1], [x1 - w1, y1]], np.int32)
        cv2.fillPoly(canvas, [poly], 1)
        cv2.circle(canvas, (int(x1), int(y1)),
                   max(1, int(w1)), 1, -1)
        fingers.append((x0, y0, x1, y1))
    # thumb: angled from palm side, tapered
    tx0, ty0 = cx + sign * s * 0.38, cy + s * 0.02
    tx1, ty1 = cx + sign * s * 0.78, cy + s * 0.52
    cv2.line(canvas, (int(tx0), int(ty0)), (int(tx1), int(ty1)),
             1, max(3, int(s * 0.17)))
    cv2.circle(canvas, (int(tx1), int(ty1)),
               max(1, int(s * 0.07)), 1, -1)
    hand = canvas.astype(bool)
    ring = cv2.dilate(canvas, np.ones((3, 3), np.uint8)).astype(bool) \
        & ~hand
    skin_arr = np.array(skin, float)
    shade = tuple(int(v) for v in skin_arr * 0.82)
    arr[hand, :3] = skin
    # knuckle/palm shading + finger separation lines
    for x0, y0, x1, y1 in fingers:
        cv2.line(arr, (int(x0), int(y0 + s * 0.18)),
                 (int(x1), int(y1 - s * 0.10)),
                 shade + (255,), max(1, int(s * 0.035)))
    cv2.ellipse(arr, (cx, int(cy + s * 0.18)),
                (int(s * 0.30), int(s * 0.22)), 0, 15, 165,
                shade + (255,), max(1, int(s * 0.04)))
    arr[hand, 3] = 255
    arr[ring, :3] = ink
    arr[ring, 3] = 255
    return int(hand.sum())


def apply_weapon_stage(result_dir, keep=True, anchors_named=None,
                       source_path=None):
    """Keep or remove weapons on a written split result.

    Returns a record dict (also stored in manifest["weapon"]).
    """
    import numpy as np
    from PIL import Image
    from .charfind import _as_rgb_array, weapon_rescue
    from .taxonomy import record_for

    mpath = os.path.join(result_dir, "manifest.json")
    with open(mpath) as f:
        manifest = json.load(f)
    layers = _load_layers(result_dir, manifest)
    H = manifest["canvas"]["height"]
    W = manifest["canvas"]["width"]
    body = np.zeros((H, W), bool)
    for _rec, arr in layers:
        if _rec["name"] not in ("background", "prop") \
                and not _rec["name"].startswith("weapon"):
            body |= arr[:, :, 3] > 16
    src = source_path or manifest.get("source")
    weapon_mask = np.zeros((H, W), bool)
    records = []
    if src and os.path.exists(src):
        simg = Image.open(src)
        # source may differ in size from canvas (upscale/crop):
        # only rescue when geometry matches, else name it
        if simg.size == (W, H):
            ys, xs = np.nonzero(body)
            box = [float(xs.min()), float(ys.min()),
                   float(xs.max()), float(ys.max())] \
                if len(xs) else [0, 0, W, H]
            rescued, records = weapon_rescue(
                simg, body, box, anchors_named=anchors_named or {})
            weapon_mask = rescued & ~body
            source_rgb = _as_rgb_array(simg)
        else:
            records = [{"note": "source size != canvas, "
                                "rescue skipped"}]
            source_rgb = None
    else:
        source_rgb = None
    prop_recs = [r for r, _a in layers
                 if r["name"] == "prop"
                 or r["name"].startswith("weapon")]
    record = {"keep": bool(keep), "rescued_px": int(weapon_mask.sum()),
              "candidates": records,
              "prop_layers": [r["name"] for r in prop_recs],
              "redrawn_hands": [], "filled_px": 0}

    if keep:
        # prop -> weapon (own section, rigged), rescued px ->
        # new weapon layer in source colours
        for rec in prop_recs:
            if rec["name"] == "prop":
                rec["name"] = "weapon"
                rec["taxonomy"] = record_for("weapon")
                rec["z"] = 353
        if weapon_mask.any() and source_rgb is not None:
            attach = records[0].get("attach") if records else None
            side = attach[-1] if attach and \
                attach.startswith(("wrist-", "elbow-")) else None
            name = "weapon-%s" % side if side else "weapon"
            if any(r["name"] == name for r, _a in layers):
                name = name + " piece 02"
            ys, xs = np.nonzero(weapon_mask)
            arr = np.zeros((H, W, 4), np.uint8)
            arr[:, :, :3] = source_rgb
            arr[:, :, 3] = weapon_mask * 255
            nid = "L%03d" % (len(manifest["layers"]) + 1)
            while any(r["id"] == nid for r in manifest["layers"]):
                nid = "L%03d" % (int(nid[1:]) + 1)
            rec = {"id": nid, "name": name,
                   "file": "layers/%s_%s.png" % (
                       nid, name.replace(" ", "_")),
                   "kind": "cutout", "z": 353,
                   "pivot": [float(xs.mean()), float(ys.mean())],
                   "parent": None,
                   "bbox": [int(xs.min()), int(ys.min()),
                            int(xs.max()) + 1, int(ys.max()) + 1],
                   "pixels": int(weapon_mask.sum()),
                   "in_composite": True,
                   "taxonomy": record_for(name)}
            _save_layer(result_dir, rec, arr)
            manifest["layers"].append(rec)
            record["weapon_layer"] = name
    else:
        # remove weapon/prop layers, redraw hands + covered body
        drop = {r["id"] for r in prop_recs}
        skin = None
        for rec, arr in layers:
            if rec["name"].startswith(("hands", "face", "arm")):
                m = arr[:, :, 3] > 16
                if m.any():
                    skin = _median_colour(arr, m)
                    break
        if skin is None and source_rgb is not None:
            # sample body px; grayscale source -> gray skin,
            # never peach on B&W manga
            skin = _median_colour(
                np.dstack([source_rgb,
                           np.full((H, W), 255, np.uint8)]), body)
            sat = max(skin) - min(skin)
            if sat < 18:
                g = int(sum(skin) / 3)
                skin = (max(g, 190),) * 3
        if skin is None:
            skin = (225, 225, 225)
        # covered body area: weapon px inside body bbox filled
        # into topwear/face donor palette
        if weapon_mask.any():
            donor = None
            for rec, arr in layers:
                if rec["name"] in ("topwear", "face"):
                    donor = (rec, arr)
                    break
            if donor is not None:
                rec, arr = donor
                m = arr[:, :, 3] > 16
                col = _median_colour(arr, m) if m.any() else skin
                import cv2 as _cv2
                near = _cv2.dilate(
                    body.astype(np.uint8),
                    np.ones((25, 25), np.uint8)).astype(bool)
                fill = weapon_mask & ~body & near
                arr[fill, :3] = col
                arr[fill, 3] = 255
                _save_layer(result_dir, rec, arr)
                record["filled_px"] = int(fill.sum())
        # redraw a complete hand at each wrist anchor, or at
        # the weapon attach bbox centre when no anchors
        hands_targets = []
        if anchors_named:
            for side in ("l", "r"):
                if "wrist-%s" % side in anchors_named:
                    wx, wy = anchors_named["wrist-%s" % side]
                    covered = bool(prop_recs)
                    if weapon_mask.any():
                        ys, xs = np.nonzero(weapon_mask)
                        covered = covered or bool(
                            ((xs - wx) ** 2 + (ys - wy) ** 2
                             < (0.11 * H) ** 2).any())
                    if covered:
                        hands_targets.append((side, (wx, wy)))
        if not hands_targets and records and \
                "bbox" in records[0]:
            b = records[0]["bbox"]
            hands_targets.append(
                ("l", [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]))
        for side, centre in hands_targets:
            name = "hands-%s" % side
            existing = [(r, a) for r, a in layers
                        if r["name"] == name]
            if existing:
                rec, arr = existing[0]
            else:
                nid = "L%03d" % (len(manifest["layers"]) + 1)
                while any(r["id"] == nid
                          for r in manifest["layers"]):
                    nid = "L%03d" % (int(nid[1:]) + 1)
                rec = {"id": nid, "name": name,
                       "file": "layers/%s_%s.png" % (nid, name),
                       "kind": "completed", "z": 360,
                       "pivot": [float(centre[0]),
                                 float(centre[1])],
                       "parent": None, "bbox": [0, 0, W, H],
                       "pixels": 0, "in_composite": True,
                       "taxonomy": record_for(name)}
                arr = np.zeros((H, W, 4), np.uint8)
                manifest["layers"].append(rec)
                layers.append((rec, arr))
            size = max(14.0, 0.038 * H)
            palm = (centre[0], centre[1] + size * 0.45)
            drawn = draw_hand(arr, palm, size, skin, side=side)
            ys, xs = np.nonzero(arr[:, :, 3] > 16)
            if len(xs):
                rec["bbox"] = [int(xs.min()), int(ys.min()),
                               int(xs.max()) + 1,
                               int(ys.max()) + 1]
                rec["pixels"] = int(len(xs))
            _save_layer(result_dir, rec, arr)
            record["redrawn_hands"].append(
                {"layer": name, "px": drawn,
                 "note": "geometric palm+fingers redraw, "
                         "skin palette sampled"})
        manifest["layers"] = [r for r in manifest["layers"]
                              if r["id"] not in drop]
        record["dropped_layers"] = [r["name"] for r in prop_recs]
    manifest["weapon"] = record
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)
    return record
