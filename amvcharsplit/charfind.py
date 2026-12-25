"""Character finder / cutter (John, 2026-12-24).

Given an image or manga panel, find every character, cut each
out of the background as a transparent PNG, and present numbered
candidates so the user picks which one to cut/clean/rig.  The
chosen cutout feeds the existing split pipeline unchanged.

Route (all weights user-supplied, never vendored, nothing
uploaded):
  deepghs person detector (MIT) boxes
  -> Stax124 anime RTMPose-x (Apache-2.0) gated anchors
  -> MobileSAM (Apache-2.0) box+anchor-point prompt, negative
     points on other candidates and speech-bubble centres
  -> component cleanup (drop mask mass whose centroid sits in
     another candidate / a bubble; keep components touching the
     candidate's anchor skeleton).

Without model paths it falls back to a foreground-component
matte (corner-colour background estimate) so the panel/CLI
still list candidates on plain sheets; panel scenes without
models are named as fallback, never dressed as detection.

Speech bubbles: large near-white enclosed regions with a dark
outline whose interior does not touch the candidate skeleton
are excluded (negative SAM points + component drop).  A white
shirt touching the skeleton is not a bubble.

White-on-white (John, 2026-12-25): white clothing / faces /
white hair against a white page were eaten by the uniform-bg
matte guard and by SAM itself.  ink_enclosed_fill() restores
interiors enclosed by the dark outline / strong edges: the
outline is the boundary, not the fill colour.  A background
pocket between limbs (pure page colour, no anchor, no ink
detail inside) is not restored, and neither is a bubble.
Transparent PNGs composite over white for the models and the
alpha channel bounds the final mask.
"""
import json
import os


# ----------------------------------------------------------------
# pure geometry / mask helpers (unit-tested, no models)
# ----------------------------------------------------------------

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = ((a[2] - a[0]) * (a[3] - a[1])
          + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua else 0.0


def dedupe_boxes(boxes, iou_thr=0.55, contain_thr=0.85):
    """Drop near-duplicate / contained detector boxes.

    Cast sheets make the detector fire once per character plus
    once for a pair; a box >=contain_thr covered by a tighter
    kept box (or covering it while scoring lower) is a group
    box, not another character.
    """
    order = sorted(boxes, key=lambda b: -b[4])
    keep = []
    for b in order:
        dup = False
        for k in keep:
            if iou(b, k) > iou_thr:
                dup = True
                break
            ix = max(0, min(b[2], k[2]) - max(b[0], k[0]))
            iy = max(0, min(b[3], k[3]) - max(b[1], k[1]))
            inter = ix * iy
            area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
            area_k = max(1.0, (k[2] - k[0]) * (k[3] - k[1]))
            if inter / min(area_b, area_k) >= contain_thr:
                dup = True
                break
        if not dup:
            keep.append(b)
    return keep


def sort_reading_order(boxes):
    """Number candidates left-to-right, top row first.

    Rows are grouped when vertical centres are within half the
    taller box height (cast-sheet 2x2 grid reads 1 2 / 3 4).
    """
    items = sorted(boxes, key=lambda b: (b[1] + b[3]) / 2)
    rows = []
    for b in items:
        cy = (b[1] + b[3]) / 2
        placed = False
        for row in rows:
            ref = row[0]
            if abs(cy - (ref[1] + ref[3]) / 2) <= \
                    0.5 * max(b[3] - b[1], ref[3] - ref[1]):
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    out = []
    for row in rows:
        out.extend(sorted(row, key=lambda b: b[0]))
    return out


def _components(mask):
    import cv2
    import numpy as np
    n, lab, stats, cent = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    return n, lab, stats, cent


def clean_mask(mask, box, anchors=(), other_boxes=(),
               bubble_boxes=(), min_frac=0.002, segments=()):
    """Keep mask components belonging to this candidate.

    A component survives when it touches the anchor skeleton
    (dilated anchor points) or, with no anchors, when it is the
    largest component inside the box.  Components centred in
    another candidate or a speech bubble are dropped even when
    large.  Returns (clean_mask, dropped_px).
    """
    import numpy as np
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask, 0
    H, W = mask.shape
    n, lab, stats, cent = _components(mask)
    total = int(mask.sum())
    anchor_zone = np.zeros_like(mask)
    if anchors:
        import cv2
        r = max(3, int(0.03 * max(box[2] - box[0], box[3] - box[1])))
        zone = np.zeros((H, W), dtype=np.uint8)
        for x, y in anchors:
            cv2.circle(zone, (int(x), int(y)), r, 1, -1)
        # skeleton segments, not just joint discs: hands and
        # clothing ride the limb/torso lines between anchors;
        # joint-only zones dropped forearm/hand fragments and
        # kept slabs that happened to cover a joint (John
        # 2026-12-25 hands/clothing/outside-debris)
        for a, b in segments:
            cv2.line(zone, (int(a[0]), int(a[1])),
                     (int(b[0]), int(b[1])), 1, max(3, r))
        anchor_zone = zone.astype(bool)
    largest = 1 + int(np.argmax(stats[1:, 4])) if n > 1 else 0
    keep = np.zeros_like(mask)
    dropped = 0
    for i in range(1, n):
        area = int(stats[i, 4])
        cx, cy = cent[i]
        in_other = any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
                       for b in other_boxes)
        in_bubble = any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
                        for b in bubble_boxes)
        touches = bool(anchors) and bool((lab == i)[anchor_zone].any()) \
            if anchors else False
        if in_bubble and not touches:
            dropped += area
            continue
        if in_other and not touches:
            dropped += area
            continue
        if anchors:
            in_box = box[0] <= cx <= box[2] and \
                box[1] <= cy <= box[3]
            # a big component that never touches the skeleton
            # is outside debris (ground/building slab, neighbour)
            # even inside the box -- size alone no longer keeps it
            if touches:
                keep |= lab == i
            else:
                dropped += area
        elif i == largest or area >= max(20, min_frac * W * H):
            # no anchors: keep substantial in-box mass (props,
            # hair masses detached by the matte)
            x, y, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
            if x + w >= box[0] and x <= box[2] and \
                    y + h >= box[1] and y <= box[3]:
                keep |= lab == i
            else:
                dropped += area
        else:
            dropped += area
    if not keep.any() and largest:
        keep = lab == largest
        dropped = total - int(keep.sum())
    return keep, dropped


def skeleton_segments(named):
    """Bone pairs from named pose anchors (for clean_mask)."""
    pairs = [("nose", "shoulder-l"), ("nose", "shoulder-r"),
             ("shoulder-l", "shoulder-r"),
             ("shoulder-l", "elbow-l"), ("elbow-l", "wrist-l"),
             ("shoulder-r", "elbow-r"), ("elbow-r", "wrist-r"),
             ("shoulder-l", "hip-l"), ("shoulder-r", "hip-r"),
             ("hip-l", "hip-r"), ("hip-l", "knee-l"),
             ("knee-l", "ankle-l"), ("hip-r", "knee-r"),
             ("knee-r", "ankle-r")]
    return [(tuple(named[a]), tuple(named[b]))
            for a, b in pairs if a in named and b in named]


def purge_outside_debris(mask, box, anchors_named=None,
                         keep_mask=None):
    """Drop outside-of-character mass from a cutout mask.

    John 2026-12-25: pieces left outside the character must be
    removed -- bg slabs, splatter, ground, neighbour fragments.
    A component survives when it touches the pose skeleton, is
    part of keep_mask (rescued weapon), or is a substantial
    in-box mass (hair/clothing detached by the matte).  Specks
    and detached border slabs go.  Returns (mask, dropped_px).
    """
    import cv2
    import numpy as np
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask, 0
    H, W = mask.shape
    named = anchors_named or {}
    zone = np.zeros((H, W), np.uint8)
    diag = max(1.0, float(np.hypot(box[2] - box[0],
                                   box[3] - box[1])))
    r = max(3, int(0.045 * diag))
    for x, y in named.values():
        cv2.circle(zone, (int(x), int(y)), r, 1, -1)
    for a, b in skeleton_segments(named):
        cv2.line(zone, (int(a[0]), int(a[1])),
                 (int(b[0]), int(b[1])), 1, max(3, r))
    zone = zone.astype(bool)
    total = int(mask.sum())
    n, lab, stats, cent = _components(mask)
    keep = np.zeros_like(mask)
    dropped = 0
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        comp = lab == i
        cx, cy = cent[i]
        in_box = box[0] <= cx <= box[2] and box[1] <= cy <= box[3]
        border = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
        if keep_mask is not None and (comp & keep_mask).any():
            keep |= comp
        elif named and (comp & zone).any():
            keep |= comp
        elif area < max(24, 0.0006 * total):
            dropped += area            # speck / splatter
        elif border and not in_box:
            dropped += area            # scenery slab
        elif not named and in_box:
            keep |= comp               # no skeleton: in-box mass
        elif in_box and area >= 0.02 * total and not border:
            keep |= comp               # detached hair/clothing
        else:
            dropped += area
    if not keep.any():
        return mask, 0
    # fused slab trim: ground/building mass fused to the body
    # is one component, so component rules cannot see it.
    # Character px (hair/clothing) sit near the skeleton;
    # px far from every bone and not rescued weapon are
    # outside the character.
    if named:
        dist = cv2.distanceTransform(
            (~zone).astype(np.uint8), cv2.DIST_L2, 5)
        far = keep & (dist > 0.34 * diag)
        if keep_mask is not None:
            far &= ~keep_mask
        # never trim a majority: wrong skeleton, keep mask
        if far.any() and far.sum() < 0.4 * keep.sum():
            dropped += int(far.sum())
            keep = keep & ~far
    return keep, dropped


def _as_rgb_array(img):
    """RGB ndarray from PIL (any mode incl. palette/alpha) or array."""
    import numpy as np
    if hasattr(img, "convert"):
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = np.full(img.size[::-1] + (3,), 255, np.uint8)
            a = np.asarray(img).astype(np.float32)
            alpha = a[:, :, 3:4] / 255.0
            return (a[:, :, :3] * alpha + bg * (1 - alpha)).astype(np.uint8)
        return np.asarray(img.convert("RGB"))
    a = np.asarray(img)
    return a[:, :, :3] if a.ndim == 3 else np.dstack([a] * 3)


def ink_enclosed_fill(img_rgb, mask, box, anchors=(),
                      other_boxes=(), bubble_boxes=(),
                      alpha_mask=None, _close_k=3):
    """Restore white/pale interiors enclosed by ink outline.

    Barrier = dark ink OR strong luminance edge, dilated to
    close JPEG gaps.  Non-barrier components that cannot reach
    the image border are enclosed interiors (white shirt, face,
    white hair, bubble, limb pocket).  Keep one when it sits in
    the candidate box, touches the current mask, is not centred
    in a bubble / neighbour, and carries evidence it is body
    not page: an anchor in/near it, ink detail inside it
    (eyes, buttons, hair strands), or a colour distinct from
    the page background.  Returns (mask, filled_px, kept_n).
    """
    import cv2
    import numpy as np
    a = _as_rgb_array(img_rgb).astype(np.int16)
    H, W = a.shape[:2]
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask, 0, 0
    ink = a.max(axis=2) < 140
    # Colour gradient (max per-channel), not luminance only:
    # pale lavender/grey outlines (lab coat, Emilia dress) are
    # weak in luminance but real in a colour channel.  Closing
    # (dilate+erode) seals JPEG gaps in the outline without
    # thickening it into the interior the way dilation did --
    # measured 2026-12-25 on the weak samples, enclosed-white
    # fraction roughly doubles vs lum55+dilate2 (emilia
    # 0.65->0.82, manga shirt 0.64->0.79, labcoat 0.09->0.29).
    grad = np.zeros((H, W), np.float32)
    for c in range(3):
        ch = a[:, :, c].astype(np.float32)
        grad = np.maximum(grad, np.hypot(
            cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)))
    barrier = ink | (grad > 55)
    barrier = cv2.morphologyEx(
        barrier.astype(np.uint8), cv2.MORPH_CLOSE,
        np.ones((_close_k, _close_k), np.uint8)).astype(bool)
    free = ~barrier
    n, lab, stats, cent = _components(free)
    if n <= 1:
        return mask, 0, 0
    bg = _page_bg(a)  # modal border colour, for colour test
    box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    pad = 0.06 * max(box[2] - box[0], box[3] - box[1])
    anchor_r = max(4.0, 0.02 * max(box[2] - box[0], box[3] - box[1]))
    keep = np.zeros_like(mask)
    kept_ids = set()
    # Iterative adjacency: a white coat panel separated by a
    # fold line from the SAM mask, touching only another white
    # panel, is still the character.  Each pass admits enclosed
    # components adjacent to mask|keep; evidence gates every
    # admission, so propagation cannot walk into a bubble/page
    # pocket (flat exact-page, no anchor/detail/shading).
    for _pass in range(4):
        grown_dil = cv2.dilate((mask | keep).astype(np.uint8),
                               np.ones((7, 7), np.uint8)).astype(bool)
        added = 0
        for i in range(1, n):
            if i in kept_ids:
                continue
            x, y, w, h, area = [int(v) for v in stats[i]]
            if x <= 0 or y <= 0 or x + w >= W or y + h >= H:
                continue  # border: exterior page, not enclosed
            if area < max(25, 0.0003 * box_area) \
                    or area > 0.9 * box_area:
                continue
            cx, cy = cent[i]
            if not (box[0] - pad <= cx <= box[2] + pad
                    and box[1] - pad <= cy <= box[3] + pad):
                continue
            comp = lab == i
            anchor_near = any(
                comp[max(0, int(ay - anchor_r)):int(ay + anchor_r) + 1,
                     max(0, int(ax - anchor_r)):int(ax + anchor_r) + 1].any()
                for ax, ay in anchors)
            in_bubble = any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
                            for b in bubble_boxes)
            in_other = any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
                           for b in other_boxes)
            adjacent = bool((comp & grown_dil).any())
            # a white shirt/dress is itself a "bubble" to
            # find_bubbles; adjacency acquits it, a real bubble
            # interior touches only its own dropped outline
            if in_bubble and not adjacent and not anchor_near:
                continue
            if in_other and not anchor_near:
                continue
            if not adjacent and not anchor_near:
                continue  # enclosed but not this character
            # Evidence.  Interior detail = ink components fully
            # inside the filled shape (eyes/buttons/strands);
            # ink touching the shape boundary is the enclosing
            # outline / neighbouring limb -- counting it filled
            # the page wedge between crossing legs.  Shading =
            # off-page pixels inside the eroded shape (garment
            # folds, screentone); a page pocket is flat page.
            # pad: a component touching its bbox corner made
            # the flood seed land inside it, inverting the
            # filled shape (rectangular coat panels failed)
            crop = np.pad(comp[y:y + h, x:x + w].astype(np.uint8), 1)
            ff = np.zeros((h + 4, w + 4), np.uint8)
            inv = (1 - crop).copy()
            cv2.floodFill(inv, ff, (0, 0), 2)
            filled_shape = (inv != 2)[1:-1, 1:-1]
            eroded = cv2.erode(filled_shape.astype(np.uint8),
                               np.ones((9, 9), np.uint8)).astype(bool)
            ink_crop = ink[y:y + h, x:x + w] & filled_shape
            ni, labi, statsi, _ci = _components(ink_crop)
            detail = 0
            for j in range(1, ni):
                xj, yj, wj, hj, aj = [int(v) for v in statsi[j]]
                ring = cv2.dilate((labi == j).astype(np.uint8),
                                  np.ones((3, 3), np.uint8)).astype(bool)
                if not (ring & ~filled_shape).any():
                    detail += aj  # island: button/eye/strand
            sub = a[y:y + h, x:x + w]
            off_page = (np.abs(sub - bg).max(axis=2) > 14) & eroded
            shading = float(off_page.sum()) / max(1, int(eroded.sum()))
            eroded_full = np.zeros_like(mask)
            eroded_full[y:y + h, x:x + w] = eroded
            mean_col = a[comp].mean(axis=0)
            colour_dist = float(np.abs(mean_col - bg).max())
            in_alpha = alpha_mask is not None and \
                float((comp & alpha_mask).sum()) > 0.8 * area
            anchor_inside = any(
                0 <= int(ay) < H and 0 <= int(ax) < W
                and eroded_full[int(ay), int(ax)]
                for ax, ay in anchors) if anchors else False
            if not (anchor_inside or in_alpha
                    or detail >= max(8, 0.0015 * area)
                    or shading > 0.04
                    or colour_dist > 20
                    or (anchor_near and colour_dist > 8)):
                continue  # pure page pocket between limbs
            keep |= comp
            kept_ids.add(i)
            added += 1
        if not added:
            break
    kept_n = len(kept_ids)
    if not keep.any():
        if _close_k == 3:
            return ink_enclosed_fill(
                img_rgb, mask, box, anchors=anchors,
                other_boxes=other_boxes,
                bubble_boxes=bubble_boxes,
                alpha_mask=alpha_mask, _close_k=7)
        return mask, 0, 0
    # also reclaim ink islands inside kept interiors (eyes,
    # buttons) and the outline ring the dilation ate
    grown = mask | keep
    grown = cv2.dilate(grown.astype(np.uint8),
                       np.ones((3, 3), np.uint8)).astype(bool)
    zone = cv2.dilate(keep.astype(np.uint8),
                      np.ones((9, 9), np.uint8)).astype(bool)
    filled = grown & zone
    out = mask | filled
    if _close_k == 3:
        # second scale: pale outlines with wider gaps (Emilia
        # sleeves/hair) leak at close3 and never enclose;
        # close7 seals them, evidence gates still apply
        out2, filled2, kept2 = ink_enclosed_fill(
            img_rgb, out, box, anchors=anchors,
            other_boxes=other_boxes, bubble_boxes=bubble_boxes,
            alpha_mask=alpha_mask, _close_k=7)
        return out2, int((out2 & ~mask).sum()), kept_n + kept2
    return out, int((out & ~mask).sum()), kept_n


def weapon_rescue(img_rgb, mask, box, anchors_named=None,
                  other_boxes=(), bubble_boxes=()):
    """Rescue protruding weapon/prop mass the mask dropped.

    John 2026-12-25: Denji's chainsaws gone but should be
    present.  Held weapons, arm/head chainsaws, swords,
    staffs, guns protrude past the detector box / SAM mask
    and clean_mask drops them as detached debris.  A
    foreground component that touches the candidate mask,
    attaches near a wrist or the head (nose/ears), or is
    elongated (blade/staff/barrel), and is not a border-
    touching background mass (building/tree) or a bubble /
    neighbour, is weapon/prop: include it in the cutout and
    record it so split can section it as weapon-l/r and rig
    can parent it to hand/forearm/head.  Returns
    (mask, records) with attach anchor name per component.
    """
    import cv2
    import numpy as np
    a = _as_rgb_array(img_rgb).astype(np.int16)
    H, W = a.shape[:2]
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask, []
    fg, _bg = foreground_mask(img_rgb, tol=28)
    cand = fg & ~mask
    if not cand.any():
        return mask, []
    anchors_named = anchors_named or {}
    attach_pts = [(k, v) for k, v in anchors_named.items()
                  if k.startswith(("wrist", "elbow", "nose",
                                   "ear", "eye"))]
    box_diag = max(1.0, float(np.hypot(box[2] - box[0],
                                       box[3] - box[1])))
    mask_dil = cv2.dilate(mask.astype(np.uint8),
                          np.ones((9, 9), np.uint8)).astype(bool)
    n, lab, stats, cent = _components(cand)
    out = mask.copy()
    records = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < max(40, 0.001 * mask.sum()):
            continue
        if area > 0.35 * mask.sum():
            continue  # background mass, not a held weapon
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            if area > 0.05 * mask.sum():
                continue  # border-touching scenery
        comp = lab == i
        if not (comp & mask_dil).any():
            continue  # detached: not attached to this character
        cx, cy = cent[i]
        if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
               for b in bubble_boxes):
            continue
        if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
               for b in other_boxes):
            continue
        # attachment: nearest wrist/head anchor to component
        ys, xs = np.nonzero(comp)
        attach, attach_d = None, None
        for name, (ax, ay) in attach_pts:
            d = float(np.hypot(xs - ax, ys - ay).min())
            if attach_d is None or d < attach_d:
                attach, attach_d = name, d
        # aspect only: fill-ratio alone rescued background
        # splatter/shadow chunks (Denji dark bg, 2026-12-25)
        elongated = max(w, h) / max(1, min(w, h)) > 2.5
        near_attach = attach_d is not None and \
            attach_d < 0.18 * box_diag
        # elongated alone rescued ground/shadow slabs touching
        # the legs; a blade/staff still starts near a hand/head
        if not (near_attach or (elongated and attach_d is not None
                                and attach_d < 0.35 * box_diag)):
            continue
        out |= comp
        records.append({
            "bbox": [x, y, x + w, y + h], "px": int(area),
            "attach": attach,
            "attach_dist": round(attach_d, 1)
            if attach_d is not None else None,
            "elongated": bool(elongated)})
    return out, records


def find_bubbles(img_rgb, min_area_frac=0.004):
    """Speech-bubble candidates: big near-white enclosed regions.

    Near-white components that do not touch the image border
    (border-touching white is page background) and are large
    enough to hold text.  Returns boxes; the caller decides
    exclusion per candidate (a bubble overlapping the skeleton
    is not excluded).
    """
    import numpy as np
    a = _as_rgb_array(img_rgb).astype(np.int16)
    H, W = a.shape[:2]
    near_white = (a.min(axis=2) > 235)
    if not near_white.any():
        return []
    n, lab, stats, cent = _components(near_white)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area_frac * W * H:
            continue
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue  # page background, not a bubble
        if area < 0.45 * w * h:
            continue  # wispy highlight, not an enclosed bubble
        out.append([float(x), float(y), float(x + w), float(y + h)])
    return out


def _page_bg(a):
    """Page colour = modal colour of the border ring.

    Corner median breaks when a building/tree fills a corner
    (median of white+grey corners = grey, sword becomes
    background).  The border ring's most common quantised
    colour is the page on sheets and panels alike.
    """
    import numpy as np
    H, W = a.shape[:2]
    k = max(2, min(H, W) // 60)
    ring = np.concatenate([
        a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3),
        a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
    q = (ring // 16).astype(np.int64)
    keys = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    mode = vals[int(np.argmax(counts))]
    sel = ring[keys == mode]
    return np.median(sel, axis=0)


def foreground_mask(img_rgb, tol=28):
    """Page-colour background matte (fallback, no models)."""
    import numpy as np
    a = _as_rgb_array(img_rgb).astype(np.int16)
    bg = _page_bg(a)
    dist = np.abs(a - bg).max(axis=2)
    return dist > tol, [float(v) for v in bg]


def fallback_boxes(img_rgb, min_area_frac=0.01):
    """Foreground components as candidates (plain sheets)."""
    import numpy as np
    mask, _bg = foreground_mask(img_rgb)
    H, W = mask.shape
    n, lab, stats, cent = _components(mask)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area_frac * W * H:
            continue
        if w < 0.05 * W or h < 0.12 * H:
            continue
        boxes.append([float(x), float(y), float(x + w),
                      float(y + h), 0.0])
    return dedupe_boxes(boxes)


def mask_bbox(mask):
    import numpy as np
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()),
            int(xs.max()) + 1, int(ys.max()) + 1]


# ----------------------------------------------------------------
# finder
# ----------------------------------------------------------------

def find_characters(img, detector_path=None, keypoint_path=None,
                    sam_encoder=None, sam_decoder=None,
                    thr=0.324, pad_frac=0.08, keep_weapon=True):
    """Find + cut every character.  Returns (candidates, notes).

    Each candidate: index (1-based reading order), box, score,
    anchors, mask (bool ndarray), cutout_bbox, source
    ('detector+sam' / 'detector+matte' / 'fallback-matte'),
    dropped_px.  Masks stay in memory; write_candidates()
    persists PNGs + characters.json for panel/CLI selection.
    """
    import numpy as np
    from PIL import Image
    if not hasattr(img, "convert"):
        img = Image.fromarray(np.asarray(img)[:, :, :3].astype(np.uint8))
    alpha_mask = None
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        alpha = np.asarray(rgba)[:, :, 3]
        if alpha.min() < 250:  # real transparency bounds the cut
            alpha_mask = alpha > 16
        img = Image.fromarray(_as_rgb_array(rgba))
    else:
        img = img.convert("RGB")
    W, H = img.size
    notes = []
    if alpha_mask is not None:
        notes.append("transparent PNG: composited over white, "
                     "alpha bounds the cutout")
    people = []
    if detector_path and keypoint_path:
        from .pose import estimate_pose
        rec = estimate_pose(img, detector_path, keypoint_path,
                            thr=thr)
        people = rec["people"]
        if not people:
            # panel scenes (crouching, props, screentone) can
            # score far below the sheet threshold; one retry
            # low, named in notes, user still picks visually
            rec = estimate_pose(img, detector_path,
                                keypoint_path, thr=0.05)
            people = rec["people"]
            if people:
                notes.append("detector retry at thr=0.05 "
                             "(panel scene, low confidence)")
        boxes = [p["box"] for p in people]
        source = "detector"
    elif detector_path:
        from .pose import detect_people
        boxes = detect_people(img, detector_path, thr=thr)
        if not boxes:
            boxes = detect_people(img, detector_path, thr=0.05)
            if boxes:
                notes.append("detector retry at thr=0.05 "
                             "(panel scene, low confidence)")
        source = "detector"
    else:
        boxes = fallback_boxes(img)
        source = "fallback-matte"
        notes.append("no detector model supplied: foreground-"
                     "component fallback (plain sheets only)")
    boxes = dedupe_boxes(boxes)
    boxes = [[max(0.0, b[0]), max(0.0, b[1]),
              min(float(W), b[2]), min(float(H), b[3])] + list(b[4:])
             for b in boxes]
    if people:
        for p in people:
            b = p["box"]
            p["box"] = [max(0.0, b[0]), max(0.0, b[1]),
                        min(float(W), b[2]), min(float(H), b[3])] \
                + list(b[4:])
        by_box = {tuple(p["box"]): p for p in people}
        people = [by_box[tuple(b)] for b in boxes if tuple(b) in by_box]
        boxes = [p["box"] for p in people]
    ordered = sort_reading_order(boxes)
    if people:
        by_box = {tuple(p["box"]): p for p in people}
        people = [by_box[tuple(b)] for b in ordered]
    boxes = ordered
    bubbles = find_bubbles(img)
    sam = None
    if sam_encoder and sam_decoder:
        from .samprompt import SamPrompter
        sam = SamPrompter(sam_encoder, sam_decoder).set_image(img)
    fg_mask, _bg = foreground_mask(img)
    candidates = []
    for idx, box in enumerate(boxes):
        anchors = []
        if idx < len(people):
            anchors = [tuple(v) for v in
                       people[idx].get("anchors", {}).values()]
        others = [b for j, b in enumerate(boxes) if j != idx]
        # bubbles clear of this skeleton only
        excl_bubbles = []
        for bb in bubbles:
            if anchors and any(bb[0] <= x <= bb[2] and
                               bb[1] <= y <= bb[3]
                               for x, y in anchors):
                continue
            excl_bubbles.append(bb)
        pad = pad_frac * max(box[2] - box[0], box[3] - box[1])
        pbox = [max(0, box[0] - pad), max(0, box[1] - pad),
                min(W, box[2] + pad), min(H, box[3] + pad)]
        if sam is not None:
            # spread points head->ankle: first-8 anchors are all
            # face/shoulders and SAM then truncates legs/boots
            named = (people[idx].get("anchors", {})
                     if idx < len(people) else {})
            want = ["nose", "shoulder-l", "shoulder-r", "wrist-l",
                    "wrist-r", "hip-l", "hip-r", "knee-l",
                    "knee-r", "ankle-l", "ankle-r"]
            pos = [tuple(named[k]) for k in want if k in named] \
                or anchors or [((box[0] + box[2]) / 2,
                                (box[1] + box[3]) / 2)]
            neg = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                   for b in others]
            neg += [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                    for b in excl_bubbles]
            mask, _iou = sam.prompt(pos, neg=neg, box=pbox)
            box_area = max(1.0, (pbox[2] - pbox[0])
                           * (pbox[3] - pbox[1]))
            if mask.sum() < 0.05 * box_area:
                # crouching/panel pose: anchor prompt collapsed;
                # retry box + 3x3 grid points inside the box
                grid = [(pbox[0] + (pbox[2] - pbox[0]) * fx,
                         pbox[1] + (pbox[3] - pbox[1]) * fy)
                        for fx in (0.3, 0.5, 0.7)
                        for fy in (0.25, 0.5, 0.75)]
                mask2, _ = sam.prompt(grid, neg=neg, box=pbox)
                if mask2.sum() > mask.sum():
                    mask = mask2
            zone = np.zeros_like(mask)
            zone[int(pbox[1]):int(pbox[3]),
                 int(pbox[0]):int(pbox[2])] = True
            mask &= zone
            # uniform page background (cast sheet black, manga
            # white): SAM leaks bg slabs between legs; intersect
            # with dilated foreground matte.  Dilation protects
            # dark clothing/outline near the bg colour.
            a = np.asarray(img).astype(np.int16)
            k = max(2, min(H, W) // 40)
            corners = np.concatenate([
                a[:k, :k].reshape(-1, 3), a[:k, -k:].reshape(-1, 3),
                a[-k:, :k].reshape(-1, 3),
                a[-k:, -k:].reshape(-1, 3)])
            if corners.std(axis=0).max() < 12:
                import cv2
                fg_tight, _ = foreground_mask(img, tol=12)
                fg = cv2.dilate(fg_tight.astype(np.uint8),
                                np.ones((5, 5), np.uint8)).astype(bool)
                mask &= fg
            how = source + "+sam"
        else:
            mask = fg_mask.copy()
            how = source + "+matte" if source == "detector" \
                else source
            # restrict matte to the padded box
            zone = np.zeros_like(mask)
            zone[int(pbox[1]):int(pbox[3]),
                 int(pbox[0]):int(pbox[2])] = True
            mask &= zone
        named_pre = (people[idx].get("anchors", {})
                     if idx < len(people) else {})
        mask, dropped = clean_mask(
            mask, box, anchors=anchors, other_boxes=others,
            bubble_boxes=excl_bubbles,
            segments=skeleton_segments(named_pre))
        # white-on-white: restore ink-enclosed interiors the
        # matte guard / SAM ate (shirt, face, white hair)
        mask, white_filled, _kept = ink_enclosed_fill(
            img, mask, box, anchors=anchors, other_boxes=others,
            bubble_boxes=excl_bubbles, alpha_mask=alpha_mask)
        # weapon/prop preservation (John 2026-12-25): rescue
        # protruding held/head weapons into the cutout when
        # keeping; when removing, record them and leave them
        # out (split stage redraws the hand/body underneath)
        named_anchors = (people[idx].get("anchors", {})
                         if idx < len(people) else {})
        rescued, weapon_recs = weapon_rescue(
            img, mask, box, anchors_named=named_anchors,
            other_boxes=others, bubble_boxes=excl_bubbles)
        weapon_px = int(rescued.sum() - mask.sum())
        if keep_weapon:
            mask = rescued
        # weapon/prop preservation (John 2026-12-25): rescue
        # protruding held/head weapons into the cutout when
        # keeping; when removing, record them and leave them
        # out (split stage redraws the hand/body underneath)
        named_anchors = (people[idx].get("anchors", {})
                         if idx < len(people) else {})
        rescued, weapon_recs = weapon_rescue(
            img, mask, box, anchors_named=named_anchors,
            other_boxes=others, bubble_boxes=excl_bubbles)
        weapon_px = int(rescued.sum() - mask.sum())
        weapon_only = rescued & ~mask
        if keep_weapon:
            mask = rescued
        # outside-of-character purge (slabs/splatter/neighbour
        # fragments); rescued weapon mass is protected
        mask, outside_dropped = purge_outside_debris(
            mask, box, anchors_named=named_anchors,
            keep_mask=weapon_only if keep_weapon else None)
        dropped += outside_dropped
        if alpha_mask is not None:
            import cv2
            zone_a = cv2.dilate(alpha_mask.astype(np.uint8),
                                np.ones((5, 5), np.uint8)).astype(bool)
            mask &= zone_a
        candidates.append({
            "index": idx + 1,
            "box": [round(float(v), 1) for v in box],
            "score": round(float(box[4]), 3) if len(box) > 4 else 0.0,
            "anchors": {k: v for k, v in
                        (people[idx].get("anchors", {})
                         if idx < len(people) else {}).items()},
            "mask": mask,
            "mask_px": int(mask.sum()),
            "cutout_bbox": mask_bbox(mask),
            "source": how,
            "dropped_px": int(dropped),
            "white_filled_px": int(white_filled),
            "weapon_px": int(weapon_px),
            "weapon_candidates": weapon_recs,
            "keep_weapon": bool(keep_weapon),
            "weapon_px": int(weapon_px),
            "weapon_candidates": weapon_recs,
            "keep_weapon": bool(keep_weapon),
            "bubbles_excluded": len(excl_bubbles),
        })
    if not candidates:
        notes.append("no characters found")
    return candidates, notes


def cutout_image(img, cand, pad=6):
    """Transparent PNG (PIL RGBA) of one candidate, tight crop."""
    import numpy as np
    from PIL import Image
    if not hasattr(img, "convert"):
        img = Image.fromarray(np.asarray(img)[:, :, :3].astype(np.uint8))
    img = Image.fromarray(_as_rgb_array(img))
    bb = cand["cutout_bbox"] or [0, 0, img.size[0], img.size[1]]
    x0 = max(0, bb[0] - pad)
    y0 = max(0, bb[1] - pad)
    x1 = min(img.size[0], bb[2] + pad)
    y1 = min(img.size[1], bb[3] + pad)
    rgba = np.dstack([np.asarray(img),
                      (cand["mask"] * 255).astype(np.uint8)])
    return Image.fromarray(rgba[y0:y1, x0:x1], "RGBA"), [x0, y0, x1, y1]


def write_candidates(img, candidates, out_dir, notes=()):
    """Persist numbered cutouts/thumbs/overlay + characters.json.

    The panel renders thumbnails from this; the CLI lists it;
    --pick N (or a panel click) feeds char_N.png to split.
    """
    import numpy as np
    from PIL import Image, ImageDraw
    os.makedirs(out_dir, exist_ok=True)
    if not hasattr(img, "convert"):
        img = Image.fromarray(np.asarray(img)[:, :, :3].astype(np.uint8))
    img = Image.fromarray(_as_rgb_array(img))
    overlay = img.copy()
    draw = ImageDraw.Draw(overlay)
    records = []
    for cand in candidates:
        n = cand["index"]
        cut, crop = cutout_image(img, cand)
        cut_name = "char_%d.png" % n
        cut.save(os.path.join(out_dir, cut_name))
        thumb = cut.copy()
        thumb.thumbnail((160, 220))
        thumb_name = "thumb_%d.png" % n
        thumb.save(os.path.join(out_dir, thumb_name))
        b = cand["box"]
        draw.rectangle([b[0], b[1], b[2], b[3]],
                       outline=(255, 60, 60), width=3)
        draw.rectangle([b[0], max(0, b[1] - 22), b[0] + 24,
                        max(22, b[1])],
                       fill=(255, 60, 60))
        draw.text((b[0] + 7, max(0, b[1] - 18)), str(n),
                  fill=(255, 255, 255))
        records.append({
            "index": n, "box": cand["box"], "score": cand["score"],
            "anchors": cand["anchors"], "mask_px": cand["mask_px"],
            "cutout_bbox": cand["cutout_bbox"], "crop": crop,
            "cutout": cut_name, "thumb": thumb_name,
            "source": cand["source"],
            "dropped_px": cand["dropped_px"],
            "white_filled_px": cand.get("white_filled_px", 0),
            "weapon_px": cand.get("weapon_px", 0),
            "weapon_candidates": cand.get("weapon_candidates", []),
            "keep_weapon": cand.get("keep_weapon", True),
            "weapon_px": cand.get("weapon_px", 0),
            "weapon_candidates": cand.get("weapon_candidates", []),
            "keep_weapon": cand.get("keep_weapon", True),
            "bubbles_excluded": cand["bubbles_excluded"],
        })
    overlay.save(os.path.join(out_dir, "boxes.png"))
    doc = {"characters": records, "notes": list(notes),
           "canvas": {"width": img.size[0], "height": img.size[1]}}
    with open(os.path.join(out_dir, "characters.json"), "w") as f:
        json.dump(doc, f, indent=1)
    return doc
