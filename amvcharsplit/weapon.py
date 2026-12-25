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


def _components(mask):
    import cv2
    import numpy as np
    return cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)


def clean_weapon_mask(mask, body=None):
    """Weapon keep: complete blade, no splatter/specks.

    Drop detached components that neither touch the body nor
    are a substantial blade mass; fill enclosed holes (teeth
    gaps / highlight holes inside the blade outline).
    """
    import cv2
    import numpy as np
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask, 0
    total = int(mask.sum())
    body_dil = None
    if body is not None and np.asarray(body).any():
        body_dil = cv2.dilate(np.asarray(body).astype(np.uint8),
                              np.ones((15, 15), np.uint8)).astype(bool)
    n, lab, stats, _c = _components(mask)
    keep = np.zeros_like(mask); dropped = 0
    for i in range(1, n):
        area = int(stats[i, 4]); comp = lab == i
        if area >= 0.08 * total or (body_dil is not None
                                    and (comp & body_dil).any()):
            keep |= comp
        else:
            dropped += area
    if keep.any():
        # fill enclosed holes only (flood bg from border)
        inv = (~keep).astype(np.uint8)
        nn, ll = cv2.connectedComponents(inv, connectivity=4)
        border = set(np.unique(np.concatenate(
            [ll[0], ll[-1], ll[:, 0], ll[:, -1]])))
        for i in range(1, nn):
            if i not in border and (ll == i).sum() < 0.05 * total:
                keep[ll == i] = True
    return keep, dropped


def purge_layer_leftovers(arr, erase_mask=None):
    """Erase weapon-zone px + detached specks from one layer.

    Remove mode left blade/teeth/slab px inside body layers
    (topwear/arm) because only prop layers dropped (John
    2026-12-25).  Every remaining layer is swept: px inside
    the dilated weapon zone go, and small detached components
    (specks/splatter outside the piece) go.  Main mass and
    substantial secondary masses stay.  Returns purged_px.
    """
    import cv2
    import numpy as np
    m = arr[:, :, 3] > 16
    if not m.any():
        return 0
    purged = 0
    if erase_mask is not None and np.asarray(erase_mask).any():
        zone = cv2.dilate(np.asarray(erase_mask).astype(np.uint8),
                          np.ones((13, 13), np.uint8)).astype(bool)
        hit = m & zone
        purged += int(hit.sum()); m = m & ~zone
    if m.any():
        total = int(m.sum())
        n, lab, stats, _c = _components(m)
        if n > 2:
            largest = 1 + int(np.argmax(stats[1:, 4]))
            keep = np.zeros_like(m)
            for i in range(1, n):
                area = int(stats[i, 4])
                if i == largest or area >= max(60, 0.01 * total):
                    keep |= lab == i
                else:
                    purged += area
            m = keep
    arr[~m, 3] = 0
    return purged


def purge_garment_foreign(arr):
    """Clothing section: drop detached foreign-colour masses.

    A detached component in a garment layer whose median
    colour is far from the garment's main mass (skin, hair,
    background slab fused into clothing) is outside the
    clothing section.  Own-colour detached masses (sleeve,
    tail, second leg of trousers) stay.  Returns purged_px.
    """
    import numpy as np
    m = arr[:, :, 3] > 16
    if m.sum() < 200:
        return 0
    n, lab, stats, _c = _components(m)
    if n <= 2:
        return 0
    largest = 1 + int(np.argmax(stats[1:, 4]))
    main_col = np.median(arr[:, :, :3][lab == largest], axis=0)
    total = int(m.sum()); purged = 0
    for i in range(1, n):
        if i == largest:
            continue
        area = int(stats[i, 4])
        if area >= 0.25 * total:
            continue
        col = np.median(arr[:, :, :3][lab == i], axis=0)
        if float(np.linalg.norm(col - main_col)) > 90:
            arr[lab == i, 3] = 0; purged += area
    return purged


def complete_hand_layer(arr, wrist, skin, side="l", size=None):
    """Complete a hand section: whole fingers/palm, no claws.

    Source skin px are kept (never painted over intact art);
    non-skin specks inside the hand layer drop, gaps between
    finger fragments close, enclosed holes fill, and a wrist
    bridge attaches the hand to the forearm.  Only when the
    source hand is mostly missing/fragmented is a tapered
    geometric hand drawn.  Returns record dict.
    """
    import cv2
    import numpy as np
    H, W = arr.shape[:2]
    size = float(size or max(14.0, 0.038 * H))
    m = arr[:, :, 3] > 16
    # restrict to hand neighbourhood of the wrist
    yy, xx = np.mgrid[0:H, 0:W]
    near = (xx - wrist[0]) ** 2 + (yy - wrist[1]) ** 2 \
        < (2.2 * size) ** 2
    m = m & near
    skin_arr = np.array(skin, float)
    if m.any():
        dist = np.linalg.norm(
            arr[:, :, :3].astype(float) - skin_arr, axis=2)
        # ink outline px (dark, low sat) belong to the hand too
        dark = arr[:, :, :3].max(axis=2) < 90
        m = m & ((dist < 85) | dark)
    src_px = int(m.sum())
    expected = 1.15 * size * size
    if src_px < 0.35 * expected:
        palm = (wrist[0], wrist[1] + size * 0.45)
        drawn = draw_hand(arr, palm, size, skin, side=side)
        return {"mode": "redrawn", "src_px": src_px, "px": drawn}
    # close finger gaps, fill holes, drop specks
    k = max(3, int(size * 0.16)) | 1
    closed = cv2.morphologyEx(
        m.astype(np.uint8), cv2.MORPH_CLOSE,
        np.ones((k, k), np.uint8)).astype(bool) & near
    n, lab, stats, _c = _components(closed)
    keep = np.zeros_like(closed)
    for i in range(1, n):
        if stats[i, 4] >= max(20, 0.03 * src_px):
            keep |= lab == i
    # wrist bridge: skin line wrist -> hand centroid
    ys, xs = np.nonzero(keep)
    if len(xs):
        cx, cy = float(xs.mean()), float(ys.mean())
        bridge = np.zeros((H, W), np.uint8)
        cv2.line(bridge, (int(wrist[0]), int(wrist[1])),
                 (int(cx), int(cy)), 1, max(3, int(size * 0.34)))
        add = bridge.astype(bool) & ~keep
        arr[add, :3] = skin; arr[add, 3] = 255
        keep |= add
    # new px from closing get skin colour; source px untouched
    new = keep & ~(arr[:, :, 3] > 16)
    arr[new, :3] = skin; arr[new, 3] = 255
    arr[~keep & near, 3] = 0
    return {"mode": "completed-source", "src_px": src_px,
            "px": int(keep.sum())}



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
    rescued_mask = weapon_mask.copy()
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
            rescued_mask = weapon_mask.copy()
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
    # weapon zone = rescued px PLUS every prop/weapon layer's
    # own px: blade mass fused into body layers is the same
    # shape as the weapon layer, and remove must erase it
    # everywhere (Denji proof 2026-12-25: rescue-only mask
    # purged 0 fused px)
    for rec, arr in layers:
        if rec in prop_recs:
            weapon_mask |= arr[:, :, 3] > 16
    # clothing sections clean in both modes: detached
    # foreign-colour masses out of garment layers
    clothing_purged = 0
    for rec, arr in layers:
        if rec["name"].split("-")[0] in ("topwear", "bottomwear",
                                         "dress", "skirt",
                                         "jacket", "coat"):
            clothing_purged += purge_garment_foreign(arr)
            _save_layer(result_dir, rec, arr)
    if weapon_mask.any():
        weapon_mask, weapon_specks = clean_weapon_mask(
            weapon_mask, body)
    else:
        weapon_specks = 0
    record = {"keep": bool(keep), "rescued_px": int(rescued_mask.sum()),
              "weapon_zone_px": int(weapon_mask.sum()),
              "weapon_specks_dropped": int(weapon_specks),
              "clothing_purged_px": int(clothing_purged),
              "leftover_purged_px": 0,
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
        if rescued_mask.any() and source_rgb is not None:
            attach = records[0].get("attach") if records else None
            side = attach[-1] if attach and \
                attach.startswith(("wrist-", "elbow-")) else None
            name = "weapon-%s" % side if side else "weapon"
            if any(r["name"] == name for r, _a in layers):
                name = name + " piece 02"
            ys, xs = np.nonzero(rescued_mask)
            arr = np.zeros((H, W, 4), np.uint8)
            arr[:, :, :3] = source_rgb
            arr[:, :, 3] = rescued_mask * 255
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
                   "pixels": int(rescued_mask.sum()),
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
        # zero leftovers: sweep weapon-zone px + specks out of
        # EVERY remaining layer, not just dropped prop layers
        leftover = 0
        for rec, arr in layers:
            if rec["id"] in drop:
                continue
            leftover += purge_layer_leftovers(
                arr, erase_mask=weapon_mask
                if weapon_mask.any() else None)
            _save_layer(result_dir, rec, arr)
        record["leftover_purged_px"] = int(leftover)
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
        # skin from px near the wrist (arm), never body median
        # (white shirt median gave white cartoon hands, Denji
        # 2026-12-25); harvest source hand px into hand layer
        for side, centre in hands_targets:
            yy, xx = np.mgrid[0:H, 0:W]
            near_w = (xx - centre[0]) ** 2 + \
                (yy - centre[1]) ** 2 < (0.09 * H) ** 2
            cand = []
            for rec, arr in layers:
                if rec["id"] in drop:
                    continue
                m2 = (arr[:, :, 3] > 16) & near_w
                if m2.any():
                    px = arr[:, :, :3][m2].astype(int)
                    skinish = px[(px[:, 0] > px[:, 2] + 18)
                                 & (px[:, 0] > 90)]
                    if len(skinish) > 30:
                        cand.append(np.median(skinish, axis=0))
            if cand:
                skin = tuple(int(v) for v in
                             np.median(np.array(cand), axis=0))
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
            # harvest source skin near wrist from body layers
            # (source hand intact there; complete, don't redraw)
            if not (arr[:, :, 3] > 16).any():
                yy, xx = np.mgrid[0:H, 0:W]
                near_w = (xx - centre[0]) ** 2 + \
                    (yy - centre[1]) ** 2 < (2.4 * size) ** 2
                for rec2, arr2 in layers:
                    if rec2 is rec or rec2["id"] in drop:
                        continue
                    m2 = (arr2[:, :, 3] > 16) & near_w
                    if m2.any():
                        dist = np.linalg.norm(
                            arr2[:, :, :3].astype(float)
                            - np.array(skin, float), axis=2)
                        take = m2 & (dist < 85)
                        arr[take] = arr2[take]
            hand_rec = complete_hand_layer(
                arr, centre, skin, side=side, size=size)
            drawn = hand_rec["px"]
            ys, xs = np.nonzero(arr[:, :, 3] > 16)
            if len(xs):
                rec["bbox"] = [int(xs.min()), int(ys.min()),
                               int(xs.max()) + 1,
                               int(ys.max()) + 1]
                rec["pixels"] = int(len(xs))
            _save_layer(result_dir, rec, arr)
            record["redrawn_hands"].append(
                {"layer": name, "px": drawn,
                 "mode": hand_rec["mode"],
                 "src_px": hand_rec["src_px"],
                 "note": "source hand completed (gaps closed, "
                         "specks dropped, wrist bridge) or "
                         "geometric redraw if mostly missing; "
                         "skin palette sampled"})
        manifest["layers"] = [r for r in manifest["layers"]
                              if r["id"] not in drop]
        record["dropped_layers"] = [r["name"] for r in prop_recs]
    manifest["weapon"] = record
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)
    return record
