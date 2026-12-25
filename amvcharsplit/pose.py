"""Pose anchor prior (E's Char Rig queue item 2, cycle 5384).

Research source: verdict 6/8 (2026-12-24) -- Stax124 anime
RTMPose-x (Apache-2.0 keypoint weights) + deepghs person
detector (MIT), benchmarked cycle 5383 on John's schoolgirl,
full-body and the 3-view sheet: shoulders/elbows/wrists exact
(wrists on the clasped hands leg-l mislabels), hips/knees/
ankles good, sheet side view L/R collapse.  Weights are NOT
vendored; the caller passes local ONNX paths.  Nothing is
uploaded.

Crop-level defects this targets (fresh split, 16 FAIL):
leg-l = clasped hands + thigh, arm-l/r missing (sleeves ride
the jacket), neck 38px specks.  Colour-family ownership
cannot fix these -- sleeve and jacket share navy, hands share
skin with thigh.  Limb-segment capsules from pose anchors
assign contested mass by geometry + side consistency.

The SimCC softmax peak was flat (~0.004) on every benchmark
keypoint, so score is NOT a usable confidence.  Anchors are
geometry-gated instead: vertical ordering, segment-length
ratios, L/R separation (side-view collapse detection) and
canvas bounds.  A gated-out anchor is named with its reason
and ownership falls back to existing heuristics -- pose never
forces a piece.
"""
import math

KEYPOINTS = ["nose", "eye-l", "eye-r", "ear-l", "ear-r",
             "shoulder-l", "shoulder-r", "elbow-l", "elbow-r",
             "wrist-l", "wrist-r", "hip-l", "hip-r",
             "knee-l", "knee-r", "ankle-l", "ankle-r"]

# limb chains: (piece role, side, joint names root->tip)
CHAINS = [
    ("arm", "l", ["shoulder-l", "elbow-l", "wrist-l"]),
    ("arm", "r", ["shoulder-r", "elbow-r", "wrist-r"]),
    ("leg", "l", ["hip-l", "knee-l", "ankle-l"]),
    ("leg", "r", ["hip-r", "knee-r", "ankle-r"]),
]


def _pt(pts, name):
    p = pts.get(name)
    if p is None:
        return None
    return (float(p[0]), float(p[1]))


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _mid(a, b):
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def gate_anchors(keypoints, size):
    """Geometry-gate raw keypoints into trusted anchors.

    keypoints: {name: (x, y)} or list of {name, x, y} dicts
    (benchmark pose_results.json shape).  size: (W, H).
    Returns {"anchors": {name: [x, y]}, "rejected":
    {name: reason}, "neck_axis": [[x, y], [x, y]] or None,
    "side_collapsed": bool, "torso_px": float or None}.
    """
    if isinstance(keypoints, (list, tuple)):
        pts = {k["name"]: (k["x"], k["y"]) for k in keypoints}
    else:
        pts = dict(keypoints)
    W, H = float(size[0]), float(size[1])
    rejected = {}
    anchors = {}
    # canvas bounds with 15% slack (detector boxes overshoot)
    for name in KEYPOINTS:
        p = _pt(pts, name)
        if p is None:
            rejected[name] = "missing"
            continue
        if not (-0.15 * W <= p[0] <= 1.15 * W
                and -0.15 * H <= p[1] <= 1.15 * H):
            rejected[name] = "outside canvas slack"
            continue
        anchors[name] = [round(p[0], 1), round(p[1], 1)]

    def have(*names):
        return all(n in anchors for n in names)

    def P(name):
        return tuple(anchors[name])

    torso = None
    if have("shoulder-l", "shoulder-r", "hip-l", "hip-r"):
        sh = _mid(P("shoulder-l"), P("shoulder-r"))
        hp = _mid(P("hip-l"), P("hip-r"))
        torso = _dist(sh, hp)
        if torso < 0.05 * H:
            for n in ("shoulder-l", "shoulder-r", "hip-l", "hip-r"):
                rejected[n] = "torso implausibly short"
                anchors.pop(n, None)
            torso = None
    # vertical ordering: nose above shoulders above hips above
    # knees above ankles (tolerance 10% of torso / 5% canvas)
    tol = 0.10 * torso if torso else 0.05 * H
    order = [("nose", ["shoulder-l", "shoulder-r"]),
             ("shoulder-l", ["hip-l"]), ("shoulder-r", ["hip-r"]),
             ("hip-l", ["knee-l"]), ("hip-r", ["knee-r"]),
             ("knee-l", ["ankle-l"]), ("knee-r", ["ankle-r"])]
    for upper, lowers in order:
        if upper not in anchors:
            continue
        for lower in lowers:
            if lower in anchors and \
                    anchors[lower][1] < anchors[upper][1] - tol:
                rejected[lower] = f"above {upper} (ordering)"
                anchors.pop(lower, None)
    # limb segment ratios: forearm vs upper arm, shin vs thigh
    for role, side, joints in CHAINS:
        if not have(*joints):
            continue
        a, b, c = (P(j) for j in joints)
        s1, s2 = _dist(a, b), _dist(b, c)
        if s1 < 2 or s2 < 2:
            rejected[joints[1]] = f"{role}-{side} segment collapsed"
            anchors.pop(joints[1], None)
        elif not (0.35 <= s2 / s1 <= 2.8):
            rejected[joints[2]] = (
                f"{role}-{side} tip segment ratio "
                f"{s2 / s1:.2f} implausible")
            anchors.pop(joints[2], None)
    # side-view L/R collapse: shoulder pair nearly coincident
    side_collapsed = False
    if torso and have("shoulder-l", "shoulder-r"):
        if _dist(P("shoulder-l"), P("shoulder-r")) < 0.12 * torso:
            side_collapsed = True
    neck_axis = None
    if have("shoulder-l", "shoulder-r"):
        sh = _mid(P("shoulder-l"), P("shoulder-r"))
        if have("ear-l", "ear-r"):
            top = _mid(P("ear-l"), P("ear-r"))
        elif "nose" in anchors:
            top = P("nose")
        else:
            top = None
        if top is not None and top[1] < sh[1]:
            neck_axis = [[round(top[0], 1), round(top[1], 1)],
                         [round(sh[0], 1), round(sh[1], 1)]]
    return {"anchors": anchors, "rejected": rejected,
            "neck_axis": neck_axis,
            "side_collapsed": side_collapsed,
            "torso_px": round(torso, 1) if torso else None}


def limb_capsules(gated, radius_frac=0.32):
    """Limb segment capsules from gated anchors.

    Each capsule: {role, side, a, b, radius} where radius is
    radius_frac of segment length (sleeve/thigh bulk), min 3px.
    Chains with a gated-out joint yield only surviving segments.
    """
    anchors = gated["anchors"]
    capsules = []
    for role, side, joints in CHAINS:
        for j1, j2 in zip(joints, joints[1:]):
            if j1 in anchors and j2 in anchors:
                a, b = anchors[j1], anchors[j2]
                seg = _dist(tuple(a), tuple(b))
                capsules.append({
                    "role": role, "side": side,
                    "from": j1, "to": j2,
                    "a": list(a), "b": list(b),
                    "radius": round(max(3.0, radius_frac * seg), 1)})
    return capsules


def _seg_dist(px, py, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def capsule_owner(x, y, capsules):
    """Nearest capsule claiming point (x, y), or None.

    A capsule claims points within its radius; ties break to
    the smaller normalised distance (dist / radius), so a
    wrist inside the jacket mass is arm-owned even where the
    torso is nearer in raw pixels.
    """
    best = None
    best_key = None
    for cap in capsules:
        d = _seg_dist(x, y, cap["a"], cap["b"])
        if d <= cap["radius"]:
            key = d / cap["radius"]
            if best_key is None or key < best_key:
                best, best_key = cap, key
    return best


def mask_ownership(mask, capsules):
    """Per-capsule pixel counts for a boolean mask (numpy).

    Returns {(role, side): px} for mask pixels claimed by a
    capsule of that chain; unclaimed px are not counted.
    Bounded to each capsule's bbox; no full-canvas distance
    fields.
    """
    import numpy as np
    counts = {}
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return counts
    pts = list(zip(xs.tolist(), ys.tolist()))
    for x, y in pts:
        cap = capsule_owner(x, y, capsules)
        if cap is not None:
            key = (cap["role"], cap["side"])
            counts[key] = counts.get(key, 0) + 1
    return counts


# ----------------------------------------------------------------
# Optional ONNX inference (lazy imports; weights user-supplied)
# ----------------------------------------------------------------

def _session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(
        path, opts, providers=["CPUExecutionProvider"])


def detect_people(img, detector_path, thr=0.324):
    """deepghs person detector only -> NMS boxes [x0,y0,x1,y1,score].

    Letterbox 640 top-left, thr/NMS per cycle 5383 model card.
    Character finder uses this without paying for keypoints on
    every candidate; estimate_pose reuses it so both paths see
    identical boxes.
    """
    import numpy as np
    from PIL import Image
    if not hasattr(img, "convert"):
        img = Image.fromarray(
            np.asarray(img)[:, :, :3].astype(np.uint8))
    else:
        img = img.convert("RGB")
    det = _session(detector_path)
    W, H = img.size
    s = 640 / max(W, H)
    nw, nh = round(W * s), round(H * s)
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    canvas.paste(img.resize((nw, nh)), (0, 0))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    out = det.run(None, {det.get_inputs()[0].name: x})[0][0]
    boxes = []
    for cx, cy, w, h, sc in out.T:
        if sc >= thr:
            boxes.append([(cx - w / 2) / s, (cy - h / 2) / s,
                          (cx + w / 2) / s, (cy + h / 2) / s,
                          float(sc)])
    boxes.sort(key=lambda b: -b[4])
    keep = []
    for b in boxes:
        def iou(a, b):
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            ua = ((a[2] - a[0]) * (a[3] - a[1])
                  + (b[2] - b[0]) * (b[3] - b[1]) - inter)
            return inter / ua if ua else 0
        if all(iou(b, k) <= 0.7 for k in keep):
            keep.append(b)
    return [[round(float(v), 1) for v in b] for b in keep]


def estimate_pose(img, detector_path, keypoint_path, thr=0.324):
    """Run detector + RTMPose-x on a PIL RGB image.

    Returns a manifest-ready record: people with box, raw
    keypoints, gated anchors, capsules.  Specs per cycle 5383
    benchmark (HF model card): detector letterbox 640, thr
    0.324, NMS 0.7; keypoint crop pad 1/4, 3:4, 288x384,
    ImageNet norm, SimCC 2 bins/px.
    """
    import numpy as np
    from PIL import Image
    # split.py passes its working RGB ndarray, not PIL
    # (cycle 5393 fresh proof: img.size was the array's int
    # element count and pose silently never applied)
    if not hasattr(img, "convert"):  # ndarray has .size/.resize too
        img = Image.fromarray(
            np.asarray(img)[:, :, :3].astype(np.uint8))
    else:
        img = img.convert("RGB")
    W, H = img.size
    keep = detect_people(img, detector_path, thr=thr)
    kp_sess = _session(keypoint_path)
    people = []
    for box in keep:
        x0, y0, x1, y1 = box[:4]
        pw, ph = (x1 - x0) * 0.25, (y1 - y0) * 0.25
        x0, y0, x1, y1 = x0 - pw, y0 - ph, x1 + pw, y1 + ph
        w, h = x1 - x0, y1 - y0
        if w / h < 3 / 4:
            nw2 = h * 3 / 4
            cx = (x0 + x1) / 2
            x0, x1 = cx - nw2 / 2, cx + nw2 / 2
        else:
            nh2 = w * 4 / 3
            cy = (y0 + y1) / 2
            y0, y1 = cy - nh2 / 2, cy + nh2 / 2
        crop = img.crop((round(x0), round(y0), round(x1),
                         round(y1))).resize((288, 384))
        a = np.asarray(crop, dtype=np.float32)
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        xin = ((a - mean) / std).transpose(2, 0, 1)[None]
        sx, sy = kp_sess.run(None, {kp_sess.get_inputs()[0].name: xin})
        pts = {}
        for i, name in enumerate(KEYPOINTS):
            bx = int(np.argmax(sx[0][i]))
            by = int(np.argmax(sy[0][i]))
            pts[name] = [round(float(x0 + (bx / 2) / 288 * (x1 - x0)), 1),
                         round(float(y0 + (by / 2) / 384 * (y1 - y0)), 1)]
        gated = gate_anchors(pts, (W, H))
        people.append({
            "box": [round(float(v), 1) for v in box],
            "keypoints": pts,
            "anchors": gated["anchors"],
            "rejected": gated["rejected"],
            "neck_axis": gated["neck_axis"],
            "side_collapsed": gated["side_collapsed"],
            "capsules": limb_capsules(gated)})
    return {"applied": bool(people), "people": people,
            "model": "Stax124 anime RTMPose-x (Apache-2.0) + "
                     "deepghs detector (MIT), user-supplied paths"}
