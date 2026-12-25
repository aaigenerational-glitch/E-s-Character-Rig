"""AMVCharSplit v0.6 refinement engines.

Three learned engines replace the weakest classical pieces of the
pipeline, all local / offline / open weights:

- SamRefiner -- MobileSAM (Apache-2.0 code, MIT-weight release via
  ChaoningZhang/MobileSAM) re-segments each structural part at
  NATIVE resolution from prompts derived from the pipeline's own
  coarse masks (positive points from the part's eroded core,
  negative points from neighbouring parts, a padded box). SAM's
  boundaries follow the actual art -- line art, shading edges --
  instead of a 192px toy net's guess, and its masks are coherent
  regions, so the stray fragments that polluted layers like the
  legs are not invited back in.

- LamaFiller -- LaMa (Apache-2.0, big-lama) redraws hidden areas
  for the completion step, crop by crop, instead of the
  Navier-Stokes smear. Falls back silently to the classical fill
  when the weights are absent.

- detect_eyes_hires -- the eye pass the old pipeline needed: the
  face crop is upscaled 3-4x, iris blobs are found there (9-16x
  more pixels than the 192px path ever saw), each eye is cut with
  SAM on the crop itself, and iris / eyewhite / eyelash are split
  by colour inside the SAM mask.

Model files live in ~/workspace/tools/models (mobile_sam.pt,
big-lama.pt); the MobileSAM code is expected at
~/workspace/tools/MobileSAM. Everything degrades gracefully: no
weights -> the classical path runs, with a provenance note.
"""
import math
import os
import sys
import types

import numpy as np

from .taxonomy import parse_layer_name

TOOLS = os.path.expanduser("~/workspace/tools")
SAM_REPO = os.path.join(TOOLS, "MobileSAM")
SAM_CKPT = os.path.join(TOOLS, "models", "mobile_sam.pt")
LAMA_CKPT = os.path.join(TOOLS, "models", "big-lama.pt")


# ----------------------------------------------------------------------
# usable-evidence checks (loop cycle 5218, mirror of 5184-5217)
#
# The refinement engines are the last unmirrored module: a NaN SAM
# score refined a part and entered the provenance report as
# "SAM score nan" (every comparison against NaN is False, so the
# 0.80 floor never fired), a score of 5.0 likewise, a NaN face box
# built anatomical zones in nonsense places, 0/2 part/foreground/
# candidate masks were cast to bool, a wrong-shape or NaN candidate
# crashed the IoU arithmetic unnamed, grey/NaN images crashed in
# cv2, an empty candidate list crashed segment_crop on argmax, and
# a NaN LaMa hole was redrawn and returned as a finished fill.
# Caller evidence (image, parts, masks, boxes, points) is refused
# with named ValueErrors; model evidence (SAM candidates/scores,
# LaMa output) degrades to the documented fallback -- prior kept,
# (None, 0), classical fill -- with the cause named where the
# caller has a report channel.
# ----------------------------------------------------------------------

def _finite_number(value, name):
    if isinstance(value, (bool, np.bool_)) \
            or not isinstance(value, (int, float, np.integer,
                                      np.floating)) \
            or not math.isfinite(float(value)):
        raise ValueError(
            f"{name} must be a finite number, got {value!r}")
    return float(value)


def _int_param(value, name, minimum):
    number = _finite_number(value, name)
    if not number.is_integer() or number < minimum:
        raise ValueError(
            f"{name} must be an integer >= {minimum}, "
            f"got {value!r}")
    return int(number)


def _usable_mask(mask, name, shape=None):
    """A non-empty 2-D bool (or 0/1) mask, else a named
    ValueError: a 0/2 mask cast to bool certifies pixels the
    evidence never claimed, and a NaN pixel cast to True."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 \
            or mask.size == 0:
        raise ValueError(
            f"{name} must be a non-empty 2-D bool (or 0/1) "
            f"mask, got {type(mask).__name__} "
            f"{getattr(mask, 'shape', '')} "
            f"{getattr(mask, 'dtype', '')}")
    if shape is not None and mask.shape != shape:
        raise ValueError(
            f"{name} shape {mask.shape} != expected {shape}")
    if mask.dtype == bool:
        return mask
    if mask.dtype.kind not in "iuf" \
            or not np.isfinite(mask).all() \
            or mask.min() < 0 or mask.max() > 1 \
            or not np.equal(mask, np.floor(mask)).all():
        raise ValueError(
            f"{name} must be bool or 0/1 values, got dtype "
            f"{mask.dtype}")
    return mask.astype(bool)


def _usable_image(img, name):
    """An HxWx3 uint8 RGB image (integral 0-255 in any numeric
    dtype is the same evidence), else a named ValueError: grey
    and NaN-float images crashed in cv2 unnamed, and a float
    0-1 image is not RGB levels."""
    if not isinstance(img, np.ndarray) or img.ndim != 3 \
            or img.shape[2] != 3 or img.size == 0:
        raise ValueError(
            f"{name} must be a non-empty HxWx3 RGB array, got "
            f"{type(img).__name__} {getattr(img, 'shape', '')} "
            f"{getattr(img, 'dtype', '')}")
    if img.dtype == np.uint8:
        return img
    if img.dtype.kind not in "iuf" \
            or not np.isfinite(img).all() \
            or img.min() < 0 or img.max() > 255 \
            or not np.equal(img, np.floor(img)).all():
        raise ValueError(
            f"{name} must hold integral RGB values in "
            f"[0, 255], got dtype {img.dtype}")
    return img.astype(np.uint8)


def _usable_box(box, name):
    """An (x1, y1, x2, y2) box of finite numbers with positive
    extent, else a named ValueError: a NaN face box anchored
    every anatomical zone / eye band in a nonsense place, and a
    reversed box silently read as no face / no eye."""
    if isinstance(box, np.ndarray):
        box = box.tolist()
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        raise ValueError(
            f"{name} must be an (x1, y1, x2, y2) box, "
            f"got {box!r}")
    vals = [_finite_number(v, name) for v in box]
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError(
            f"{name} must have x2 > x1 and y2 > y1, "
            f"got {box!r}")
    return vals


def _usable_points(points, name):
    """SAM prompt points as [[x, y], ...] finite numbers, else a
    named ValueError.  An empty list is the documented
    no-points prompt."""
    if isinstance(points, np.ndarray):
        points = points.tolist()
    if not isinstance(points, (tuple, list)):
        raise ValueError(
            f"{name} must be a list of [x, y] points, "
            f"got {type(points).__name__}")
    out = []
    for p in points:
        if isinstance(p, np.ndarray):
            p = p.tolist()
        if not isinstance(p, (tuple, list)) or len(p) != 2:
            raise ValueError(
                f"{name} points must be [x, y] pairs, "
                f"got {p!r}")
        out.append([_finite_number(p[0], name),
                    _finite_number(p[1], name)])
    return out


def _usable_candidates(masks, scores, shape):
    """SAM's answer as [(bool mask, score in [0, 1]), ...], else
    a ValueError naming why it is unusable: a NaN score passed
    the 0.80 acceptance floor (nan < 0.80 is False) and refined
    the part, a 0/2 candidate cast to bool, a wrong-shape or
    NaN candidate crashed the IoU arithmetic, and an empty or
    length-mismatched answer crashed argmax / silently paired
    nothing."""
    if isinstance(masks, np.ndarray):
        if masks.ndim != 3:
            raise ValueError(
                f"SAM masks must be a stack of 2-D masks, "
                f"got shape {masks.shape}")
        masks = list(masks)
    if isinstance(scores, np.ndarray):
        if scores.ndim != 1:
            raise ValueError(
                f"SAM scores must be a 1-D sequence, "
                f"got shape {scores.shape}")
        scores = scores.tolist()
    if not isinstance(masks, (tuple, list)) \
            or not isinstance(scores, (tuple, list)) \
            or len(masks) != len(scores) or not masks:
        raise ValueError(
            f"SAM returned "
            f"{len(masks) if isinstance(masks, (tuple, list)) else type(masks).__name__} "
            f"masks and "
            f"{len(scores) if isinstance(scores, (tuple, list)) else type(scores).__name__} "
            f"scores")
    out = []
    for cand, sc in zip(masks, scores):
        cand = _usable_mask(cand, "SAM candidate mask", shape)
        sc = _finite_number(sc, "SAM score")
        if not 0.0 <= sc <= 1.0:
            raise ValueError(
                f"SAM score must be in [0, 1], got {sc!r}")
        out.append((cand, sc))
    return out


def _part_family(name):
    """Colour family of a structural part name.

    Mirrors split._part_family / qa._layer_family (same mapping, kept
    local because split imports this module; resolved through the
    taxonomy, loop cycle 5234): arm = skin, sleeve = garment
    (topwear). Face features, strands and *_inpainted twins have
    no family -- they never define a colour prototype.
    """
    if not isinstance(name, str):
        raise ValueError(
            f"part name must be a string, got {name!r}")
    parsed = parse_layer_name(name)
    if parsed["inpainted"] or parsed["base"] == "hair strand":
        return None
    return _BASE_FAMILY.get(parsed["base"])


# Canonical base -> colour family; mirrors qa._BASE_FAMILY /
# split._BASE_FAMILY exactly (loop cycle 5234).
_BASE_FAMILY = {
    "hair strand": "hair", "front hair": "hair",
    "back hair": "hair", "hair base": "hair",
    "face": "skin", "neck": "skin", "ear": "skin",
    "arm": "skin", "hands": "skin",
    "topwear": "topwear", "sleeve": "topwear",
    "collar": "topwear", "bodice": "topwear",
    "bottomwear": "bottomwear", "leg": "leg",
    "hosiery": "hosiery",
    "footwear": "footwear", "belt": "footwear",
}


def sam_available():
    return os.path.isdir(SAM_REPO) and os.path.isfile(SAM_CKPT)


def lama_available():
    return os.path.isfile(LAMA_CKPT) and os.path.getsize(LAMA_CKPT) > 50_000_000


def _install_shims():
    """The AMVFX venv's torchvision is broken (nms op missing) and
    timm pulls it in. MobileSAM needs only 4 timm symbols and 4
    torchvision symbols; provide faithful minimal versions so the
    real packages are never imported."""
    import torch
    import torch.nn as nn

    try:
        import timm  # noqa: F401
    except Exception:
        timm = types.ModuleType("timm")
        timm.__path__ = []
        models = types.ModuleType("timm.models")
        models.__path__ = []
        layers = types.ModuleType("timm.models.layers")

        class DropPath(nn.Module):
            def __init__(self, drop_prob=0.0):
                super().__init__()
                self.drop_prob = drop_prob

            def forward(self, x):
                if self.drop_prob == 0.0 or not self.training:
                    return x
                keep = 1 - self.drop_prob
                shape = (x.shape[0],) + (1,) * (x.ndim - 1)
                mask = keep + torch.rand(shape, dtype=x.dtype,
                                         device=x.device)
                return x.div(keep) * mask.floor()

        layers.DropPath = DropPath
        layers.to_2tuple = lambda x: (x, x) if isinstance(x, (int, float)) else tuple(x)  # noqa: E731
        layers.trunc_normal_ = torch.nn.init.trunc_normal_
        registry = types.ModuleType("timm.models.registry")
        registry.register_model = \
            lambda f=None, **kw: (f if f is not None else (lambda g: g))
        models.layers = layers
        models.registry = registry
        timm.models = models
        sys.modules.update({"timm": timm, "timm.models": models,
                            "timm.models.layers": layers,
                            "timm.models.registry": registry})
    try:
        import torchvision  # noqa: F401
    except Exception:
        from PIL import Image as _PILImage

        tv = types.ModuleType("torchvision")
        tv.__path__ = []
        transforms = types.ModuleType("torchvision.transforms")
        functional = types.ModuleType("torchvision.transforms.functional")

        def to_pil_image(pic, mode=None):
            if isinstance(pic, _PILImage.Image):
                return pic
            arr = np.asarray(pic)
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) \
                    if arr.max() <= 1.0 else arr.astype(np.uint8)
            if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) \
                    and arr.shape[-1] not in (1, 3, 4):
                arr = arr.transpose(1, 2, 0)
            return _PILImage.fromarray(arr.squeeze())

        def resize(img, size, interpolation=_PILImage.BILINEAR):
            # torchvision size is [h, w]; PIL wants (w, h)
            if isinstance(size, int):
                w, h = img.size
                if (w <= h and w == size) or (h <= w and h == size):
                    return img
                if w < h:
                    return img.resize((size, int(size * h / w)),
                                      interpolation)
                return img.resize((int(size * w / h), size),
                                  interpolation)
            return img.resize((size[1], size[0]), interpolation)

        functional.to_pil_image = to_pil_image
        functional.resize = resize
        transforms.functional = functional
        ops = types.ModuleType("torchvision.ops")
        boxes = types.ModuleType("torchvision.ops.boxes")

        def box_area(b):
            return (b[:, 2] - b[:, 0]).clamp(0) * (b[:, 3] - b[:, 1]).clamp(0)

        def batched_nms(b, scores, idxs, iou_threshold):
            keep = []
            order = scores.argsort(descending=True)
            areas = box_area(b)
            for i in order.tolist():
                ok = True
                for j in keep:
                    if idxs[j] != idxs[i]:
                        continue
                    xx1 = max(b[i, 0].item(), b[j, 0].item())
                    yy1 = max(b[i, 1].item(), b[j, 1].item())
                    xx2 = min(b[i, 2].item(), b[j, 2].item())
                    yy2 = min(b[i, 3].item(), b[j, 3].item())
                    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                    union = areas[i].item() + areas[j].item() - inter
                    if union > 0 and inter / union > iou_threshold:
                        ok = False
                        break
                if ok:
                    keep.append(i)
            return torch.tensor(keep, dtype=torch.long)

        boxes.box_area = box_area
        boxes.batched_nms = batched_nms
        ops.boxes = boxes
        tv.transforms = transforms
        tv.ops = ops
        sys.modules.update({"torchvision": tv,
                            "torchvision.transforms": transforms,
                            "torchvision.transforms.functional": functional,
                            "torchvision.ops": ops,
                            "torchvision.ops.boxes": boxes})


def _helpers():
    from .split import _bbox, _cc, _dilate, _erode
    return _bbox, _cc, _dilate, _erode


def _sample_core_points(mask, k, min_sep):
    """Up to k well-spread points deep inside `mask` (distance
    transform peaks, greedily suppressed)."""
    import cv2
    mask = _usable_mask(mask, "core mask")
    k = _int_param(k, "k", 0)
    min_sep = _finite_number(min_sep, "min_sep")
    if min_sep < 0:
        raise ValueError(
            f"min_sep must be >= 0, got {min_sep!r}")
    if not mask.any():
        return []
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    work = dist.copy()
    pts = []
    for _ in range(k):
        y, x = np.unravel_index(int(np.argmax(work)), work.shape)
        if work[y, x] <= 1.0:
            break
        pts.append([float(x), float(y)])
        cv2.circle(work, (int(x), int(y)), int(min_sep), 0, -1)
    return pts


class SamRefiner:
    """MobileSAM prompted by the pipeline's own coarse masks."""

    TARGETS = ("back hair", "front hair", "face", "topwear", "neck",
               "arm-l", "arm-r", "leg-l", "leg-r",
               "footwear-l", "footwear-r")

    def __init__(self):
        self._pred = None

    def load(self):
        if self._pred is not None:
            return True
        if not sam_available():
            return False
        _install_shims()
        if SAM_REPO not in sys.path:
            sys.path.insert(0, SAM_REPO)
        import torch
        from mobile_sam import SamPredictor, sam_model_registry
        sam = sam_model_registry["vit_t"](checkpoint=SAM_CKPT)
        sam.eval()
        self._pred = SamPredictor(sam)
        self._torch = torch
        return True

    def unload(self):
        self._pred = None

    def _predict(self, img, pos, neg, box):
        pos = _usable_points(pos, "positive points")
        neg = _usable_points(neg, "negative points")
        if box is not None:
            box = _usable_box(box, "prompt box")
        self._pred.set_image(img)
        coords = np.array(pos + neg, dtype=np.float32)
        labels = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
        masks, scores, _ = self._pred.predict(
            point_coords=coords if len(coords) else None,
            point_labels=labels if len(coords) else None,
            box=np.array(box, dtype=np.float32) if box else None,
            multimask_output=True)
        return masks, scores

    def _zones(self, face_box, fg, H, W):
        """Anatomical plausibility zones per part. SAM happily
        returns the whole upper body for a dress prompt; the zone
        trims a mask back to where that part can physically be."""
        zones = {}
        H = _int_param(H, "H", 1)
        W = _int_param(W, "W", 1)
        fg = _usable_mask(fg, "fg", (H, W))
        if face_box is None:
            return zones
        _bbox, _cc, _dilate, _erode = _helpers()
        fx1, fy1, fx2, fy2 = _usable_box(face_box, "face_box")
        fw, fh = fx2 - fx1, fy2 - fy1
        fcx = (fx1 + fx2) / 2.0

        def rect(x1, y1, x2, y2):
            m = np.zeros((H, W), bool)
            m[int(max(0, y1)):int(min(H, y2)),
              int(max(0, x1)):int(min(W, x2))] = True
            return m

        zones["topwear"] = rect(0, fy1 + 0.52 * fh, W, H)
        zones["face"] = rect(fx1 - 0.30 * fw, fy1 - 0.25 * fh,
                             fx2 + 0.30 * fw, fy2 + 0.25 * fh)
        zones["neck"] = rect(fx1 - 0.10 * fw, fy1 + 0.60 * fh,
                             fx2 + 0.10 * fw, fy1 + 1.70 * fh)
        zones["leg-l"] = rect(0, fy1 + 1.10 * fh, fcx + 0.06 * W, H)
        zones["leg-r"] = rect(fcx - 0.06 * W, fy1 + 1.10 * fh, W, H)
        zones["arm-l"] = rect(0, fy1 + 0.30 * fh, fcx + 0.10 * W, H)
        zones["arm-r"] = rect(fcx - 0.10 * W, fy1 + 0.30 * fh, W, H)
        fbb = _bbox(fg)
        if fbb:
            ftop, fbot = fbb[1], fbb[3]
            zones["footwear-l"] = rect(0, ftop + 0.60 * (fbot - ftop),
                                        fcx + 0.06 * W, H)
            zones["footwear-r"] = rect(fcx - 0.06 * W,
                                        ftop + 0.60 * (fbot - ftop), W, H)
        face_core = rect(fx1 + 0.12 * fw, fy1 + 0.10 * fh,
                         fx2 - 0.12 * fw, fy2 - 0.05 * fh)
        zones["back hair"] = ~face_core
        fringe = rect(fx1 + 0.10 * fw, fy1 + 0.30 * fh,
                      fx2 - 0.10 * fw, fy2 - 0.02 * fh)
        zones["front hair"] = ~fringe
        return zones

    def refine(self, img, parts, fg, face_box=None):
        """parts: name -> bool mask. Returns (new_parts, report).
        Only TARGETS with a substantial prior are refined; every
        acceptance is guarded against the prior so a SAM failure
        keeps the old mask instead of making things worse."""
        img = _usable_image(img, "img")
        H, W = img.shape[:2]
        fg = _usable_mask(fg, "fg", (H, W))
        if face_box is not None:
            face_box = _usable_box(face_box, "face_box")
        if not isinstance(parts, dict):
            raise ValueError(
                f"parts must be a dict of name -> mask, "
                f"got {type(parts).__name__}")
        checked = {}
        for name, m in parts.items():
            if not isinstance(name, str):
                raise ValueError(
                    f"part name must be a string, got {name!r}")
            checked[name] = None if m is None else _usable_mask(
                m, f"part {name!r}", (H, W))
        parts = checked
        _bbox, _cc, _dilate, _erode = _helpers()
        if not self.load():
            return parts, [("sam", "unavailable -- classical masks kept")]
        fg_d = _dilate(fg, 2)
        zones = self._zones(face_box, fg, H, W)
        report = []
        proposals = {}  # name -> (mask, sam_score, iou)
        cores = {}
        for name in self.TARGETS:
            m = parts.get(name)
            if m is not None and m.sum() >= 400:
                cores[name] = _erode(m, 3)
        for name in self.TARGETS:
            prior = parts.get(name)
            if prior is None or prior.sum() < 400 or name not in cores \
                    or not cores[name].any():
                continue
            bb = _bbox(prior)
            pad_x = (bb[2] - bb[0]) * 0.10 + 6
            pad_y = (bb[3] - bb[1]) * 0.10 + 6
            box = [max(0, bb[0] - pad_x), max(0, bb[1] - pad_y),
                   min(W, bb[2] + pad_x), min(H, bb[3] + pad_y)]
            pos = _sample_core_points(cores[name], 6,
                                      max(14, min(H, W) // 16))
            if not pos:
                continue
            near = np.zeros((H, W), bool)
            near[int(box[1]):int(box[3]), int(box[0]):int(box[2])] = True
            neg = []
            for other, core in cores.items():
                if other == name:
                    continue
                neg += _sample_core_points(core & near, 2,
                                           max(14, min(H, W) // 16))
            neg = neg[:8]
            try:
                masks, scores = self._predict(img, pos, neg, box)
                candidates = _usable_candidates(
                    masks, scores, (H, W))
            except Exception as e:  # never let SAM kill the split
                report.append((name, f"SAM failed ({e}); prior kept"))
                continue
            best = None
            for cand, sc in candidates:
                inter = (cand & prior).sum()
                union = (cand | prior).sum()
                iou = inter / max(union, 1)
                recall = (cand & cores[name]).sum() / max(1, cores[name].sum())
                # selection favours agreement with the prior: SAM's
                # own score prefers the biggest salient blob (a dress
                # prompt returning the whole upper body scored 0.95)
                key = iou + 0.2 * float(sc)
                if iou >= 0.25 and (best is None or key > best[4]):
                    best = (cand, float(sc), float(iou), float(recall), key)
            if best is None:
                report.append((name, "no SAM mask matched the prior; kept"))
                continue
            proposals[name] = best
        # colour prototypes for the SAM extension gate below: median
        # Lab of every structural prior, so a SAM mask can only grow
        # into pixels whose nearest prototype is the part's own
        # family (or line art, which matches no prototype). Mirrors
        # the nearest-family judgement strict QA applies
        # (qa._prototype_groups / split._colour_family_groups).
        import cv2
        _lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab).astype(np.float32)
        _protos = {}
        for _nm, _m in parts.items():
            if _part_family(_nm) is None or _m is None \
                    or int(_m.sum()) < 50:
                continue
            _protos[_nm] = np.median(_lab[_m], axis=0)
        # reconcile overlaps: most prior-faithful masks claim first,
        # so a ballooned mask cannot eat the others' pixels before
        # they are placed
        claimed = np.zeros((H, W), bool)
        out = dict(parts)

        def _clean(mask, name, prior):
            """One cleaning pass: anatomical zone, core-touching
            components, colour gate. The live result runs it on the
            post-claim mask; the report ALSO runs it on the
            un-claimed candidate, whose size tells a small SAM mask
            apart from a mask eaten by earlier claims -- the accept
            test below judges the post-claim size, so a good mask can
            be rejected purely by claim order (loop cycle
            2026-11-23 (54): front hair 28115 -> 409 px rejected in
            one run, 15030 px accepted in the next, same SAM
            prediction). Recording the pre-claim size makes that
            auditable on the next re-split without re-running SAM.
            DECIDED (loop cycle 2026-11-23 (69)): the 409 px flip
            did NOT reproduce -- across the schoolgirl + full-body
            re-splits claims ate at most 8.3% of any candidate and
            the m_pre rule flips 0 of 17 decisions -- so the accept
            test keeps judging the post-claim mask (see its note).
            The pre-claim size stays recorded for audit; reopen
            only if a future re-split shows a claim-eaten rejection
            (m < 0.5*prior while m_pre >= 0.5*prior)."""
            if name in zones:
                mask = mask & zones[name]
            # keep only components that touch the prior's core --
            # distant SAM islands are not this part
            core = cores[name]
            n, labels = _cc(mask)
            keep = np.zeros((H, W), bool)
            for i in range(1, n):
                comp = labels == i
                if (comp & core).any() or comp.sum() >= 0.30 * mask.sum():
                    keep |= comp
            mask = keep
            # colour gate (v0.8, loop cycle 7): SAM's soft boundary
            # paints the neighbour's colours into the part -- on the
            # synthetic character the arm's SAM mask swallowed ~250px
            # of dress-white (Gate 2 contamination + Gate 5
            # double-cover vs topwear), and on the v6 full-body split
            # back hair swallowed a leg. The classical prior stays
            # as-is; only the EXTENSION beyond it is gated: a new
            # pixel must be nearest (in Lab) to a prototype of this
            # part's own family, or match no prototype at all (line
            # art / seam). Genuine recovery still passes -- the
            # tights SAM recovers for the legs are nearest to the
            # leg prototype.
            gated = 0
            extra = mask & ~prior
            if extra.any() and _part_family(name) is not None \
                    and len(_protos) > 1:
                _fam = _part_family(name)
                _ys, _xs = np.nonzero(extra)
                _pnames = list(_protos)
                _P = np.stack([_protos[_n] for _n in _pnames])
                _keep_extra = np.zeros(len(_ys), bool)
                for _s in range(0, len(_ys), 200000):
                    _v = _lab[_ys[_s:_s + 200000], _xs[_s:_s + 200000]]
                    _d = np.sqrt(((_v[:, None, :]
                                   - _P[None, :, :]) ** 2).sum(-1))
                    _ni = np.argmin(_d, axis=1)
                    _md = _d[np.arange(len(_v)), _ni]
                    _keep_extra[_s:_s + 200000] = (
                        np.array([_part_family(_pnames[j]) == _fam
                                  for j in _ni])
                        | (_md > 42))
                _drop = np.zeros((H, W), bool)
                _drop[_ys[~_keep_extra], _xs[~_keep_extra]] = True
                if _drop.any():
                    mask = mask & ~_drop
                    gated = int(_drop.sum())
            return mask, gated

        for name, (cand, sc, iou, recall, _key) in sorted(
                proposals.items(), key=lambda kv: -kv[1][2]):
            prior = parts[name]
            m, _gated = _clean(cand & fg_d & ~claimed, name, prior)
            m_pre, _ = _clean(cand & fg_d, name, prior)
            # acceptance is by CONTAINMENT, not size ratio: the
            # coarse prior systematically UNDER-covers (the full-body
            # legs' prior held barely half the tights), so a SAM mask
            # 2-3x the prior can be the correct one. What matters:
            # the mask must contain the part's core, score well, and
            # not shrink the part away. NOTE the size test judges the
            # POST-claim mask m, not the pre-claim m_pre: a mask
            # eaten by earlier claims can still be rejected even
            # though SAM's own mask was fine -- see _clean's note.
            # DECIDED (loop cycle 2026-11-23 (69)), NOT an open
            # question any more: keep judging m. The m_pre rule flips
            # 0 of 17 decisions across the schoolgirl + full-body
            # re-splits (worst claim-eating 8.3%; the live
            # rejections were score-driven, 0.79/0.73 vs the 0.80
            # floor, or an empty candidate), and the guard must judge
            # what ships -- accepting on m_pre would certify a mask
            # the guard never evaluated (the cycle-54 409 px sliver).
            # Reopen only on a measured claim-eaten rejection.
            # DECIDED (loop cycle 2026-11-23 (80)): keep the 0.80
            # floor too. Across 9 distinct stored refine runs (68
            # scored decisions) it sits in a clean gap -- the highest
            # score-driven rejection is 0.79, the lowest acceptance
            # 0.82 -- and lowering it to 0.70 would flip exactly one
            # live decision with a measurable effect (schoolgirl
            # footwear-l, 864 vs 881 px prior, QA-clean either way)
            # plus the neck, whose SAM mask is unstable across runs
            # (442 vs 1049 px for the same 675 px prior). The
            # score's failure mode is the other direction: it PASSES
            # impure masks (front hair 0.87 ships 81% non-hair).
            # What the next probe needs is the rejected mask's
            # coherence, recorded below -- a shredded candidate and
            # a coherent one fail the floor identically.
            if recall < 0.65 or sc < 0.80 \
                    or m.sum() < 0.5 * prior.sum() \
                    or m.sum() > 3.5 * prior.sum():
                _ncomp, _largest = 0, 0.0
                if m_pre.sum():
                    # NOTE (loop cycle 486, 2026-11-27): these MUST
                    # NOT be named _lab -- _clean's colour gate
                    # closes over the HxWx3 Lab image _lab, and
                    # naming the label image _lab here rebound it
                    # to a 2-D array, crashing the NEXT proposal's
                    # _clean with IndexError at _v[:, None, :].
                    _ncc, _cc_labels = cv2.connectedComponents(
                        m_pre.astype(np.uint8), 8)
                    _ncomp = _ncc - 1
                    if _ncomp:
                        _areas = np.bincount(_cc_labels.ravel())[1:]
                        _largest = float(_areas.max() / m_pre.sum())
                report.append((name,
                               f"SAM mask rejected (recall {recall:.2f}, "
                               f"score {sc:.2f}, {int(prior.sum())} -> "
                               f"{int(m.sum())}, pre-claim "
                               f"{int(m_pre.sum())}); prior kept; "
                               f"rejected mask: {_ncomp} comps, largest "
                               f"{_largest:.0%}"))
                continue
            claimed |= m
            out[name] = m
            _gate_note = (f", colour gate dropped {_gated}px"
                          if _gated else "")
            report.append((name,
                           f"refined: {int(prior.sum())} -> "
                           f"{int(m.sum())} px (pre-claim "
                           f"{int(m_pre.sum())} px), IoU {iou:.2f}, "
                           f"core recall {recall:.2f}, SAM score {sc:.2f}"
                           f"{_gate_note}"))
        self.unload()
        return out, report

    def segment_crop(self, crop_img, pos, neg, box=None):
        """One SAM segmentation on an arbitrary crop (used by the
        hi-res eye pass). Returns (mask, score) or (None, 0)."""
        crop_img = _usable_image(crop_img, "crop_img")
        pos = _usable_points(pos, "positive points")
        neg = _usable_points(neg, "negative points")
        if box is not None:
            box = _usable_box(box, "prompt box")
        if not self.load():
            return None, 0.0
        masks, scores = self._predict(crop_img, pos, neg, box)
        try:
            candidates = _usable_candidates(
                masks, scores, crop_img.shape[:2])
        except ValueError:
            # unusable model evidence is no segmentation, the
            # same fallback as SAM being unavailable -- a NaN
            # score used to win argmax and ship its mask
            return None, 0.0
        return max(candidates, key=lambda cand: cand[1])


class LamaFiller:
    """LaMa (big-lama) inpainting, one hole at a time, on a crop
    around the hole so CPU cost and memory stay bounded."""

    def __init__(self):
        self._model = None

    def load(self):
        if self._model is not None:
            return True
        if not lama_available():
            return False
        import torch
        self._torch = torch
        self._model = torch.jit.load(LAMA_CKPT, map_location="cpu")
        self._model.eval()
        return True

    def fill(self, img, hole):
        """img: HxWx3 uint8 RGB. hole: bool mask. Returns a full
        canvas uint8 image with the hole redrawn, or None."""
        img = _usable_image(img, "img")
        H, W = img.shape[:2]
        hole = _usable_mask(hole, "hole", (H, W))
        if not hole.any() or not self.load():
            return None
        import cv2
        import torch
        _bbox, _cc, _dilate, _erode = _helpers()
        bb = _bbox(hole)
        mx = int((bb[2] - bb[0]) * 0.5) + 24
        my = int((bb[3] - bb[1]) * 0.5) + 24
        x1, y1 = max(0, bb[0] - mx), max(0, bb[1] - my)
        x2, y2 = min(W, bb[2] + mx), min(H, bb[3] + my)
        crop = img[y1:y2, x1:x2]
        cmask = hole[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        scale = min(1.0, 768.0 / max(ch, cw))
        nh = max(8, int(round(ch * scale / 8)) * 8)
        nw = max(8, int(round(cw * scale / 8)) * 8)
        small_img = cv2.resize(crop, (nw, nh),
                               interpolation=cv2.INTER_AREA)
        small_m = cv2.resize(cmask.astype(np.uint8), (nw, nh),
                             interpolation=cv2.INTER_NEAREST)
        t_img = torch.from_numpy(
            small_img.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        t_m = torch.from_numpy(
            small_m.astype(np.float32))[None, None]
        with torch.no_grad():
            res = self._model(t_img, t_m)[0].permute(1, 2, 0).numpy()
        if not isinstance(res, np.ndarray) \
                or res.shape != (nh, nw, 3) \
                or res.dtype.kind not in "fiu" \
                or not np.isfinite(res).all():
            # unusable model output is no fill -- the classical
            # fallback runs instead of a NaN redraw clipped to
            # garbage and returned as finished
            return None
        res = (np.clip(res, 0, 1) * 255).astype(np.uint8)
        res = cv2.resize(res, (cw, ch), interpolation=cv2.INTER_CUBIC)
        out = img.copy()
        feather = cv2.GaussianBlur(cmask.astype(np.float32), (0, 0), 1.2)
        feather = feather[:, :, None]
        region = out[y1:y2, x1:x2].astype(np.float32)
        out[y1:y2, x1:x2] = (region * (1 - feather)
                             + res.astype(np.float32) * feather
                             ).astype(np.uint8)
        return out


def detect_eyes_hires(img, face_box, fg, skin_mask, hair_mask, sam=None):
    """Hi-res eye pass. Works on a 3-4x upscaled face crop where an
    iris is hundreds of pixels, not tens.

    Detection is anchored on the DARK lash/pupil mass inside the
    face box's eye band -- NOT on saturated colour. (First version
    anchored on saturation and, on pink-haired art, confidently
    segmented the bangs as an eye: the hair is the most saturated
    thing in the crop. The band + darkness + size validation below
    is the fix, and a side that fails validation returns nothing --
    an honest missing eye beats a fabricated one.)

    Returns {side: {"iris","white","lash"}} in full-image
    coordinates, or {} when nothing convincing is found."""
    import cv2
    _bbox, _cc, _dilate, _erode = _helpers()
    from .split import _fill_holes
    img = _usable_image(img, "img")
    H, W = img.shape[:2]
    fg = _usable_mask(fg, "fg", (H, W))
    skin_mask = _usable_mask(skin_mask, "skin_mask", (H, W))
    hair_mask = _usable_mask(hair_mask, "hair_mask", (H, W))
    if sam is not None and not callable(
            getattr(sam, "segment_crop", None)):
        raise ValueError(
            "sam must provide a segment_crop method, "
            f"got {type(sam).__name__}")
    fx1, fy1, fx2, fy2 = [int(v) for v in
                          _usable_box(face_box, "face_box")]
    fw, fh = fx2 - fx1, fy2 - fy1
    if fw < 24 or fh < 24:
        return {}
    mx, my = int(fw * 0.30), int(fh * 0.30)
    cx1, cy1 = max(0, fx1 - mx), max(0, fy1 - my)
    cx2, cy2 = min(W, fx2 + mx), min(H, fy2 + my)
    crop = img[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    s = int(min(4, max(2, round(620 / max(cw, 1)))))
    up = cv2.resize(crop, (cw * s, ch * s), interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(up, cv2.COLOR_RGB2HSV).astype(np.int16)
    hs, hv = hsv[:, :, 1], hsv[:, :, 2]
    # QA's own white test on the full-res crop, repeated to the
    # upscaled grid: Lab L >= 220 with a/b within 12 of neutral --
    # the same numbers strict QA's gate 7 judges the shipped
    # eyewhite by. The upscaled HSV bright test (V > 195, S < 55)
    # is far looser: pale skin passes it (schoolgirl eye box:
    # 307/377 HSV-bright px vs 4 QA-white px), so it must never be
    # the gate for white taken from OUTSIDE the eye mask (below).
    # (fix loop 2026-11-26, cycle 430, defect (3).)
    from .split import _lab as _lab_of
    _lab_crop = _lab_of(crop)
    _chroma = np.sqrt((_lab_crop[:, :, 1] - 128.0) ** 2
                      + (_lab_crop[:, :, 2] - 128.0) ** 2)
    _qa_white = (_lab_crop[:, :, 0] >= 220.0) & (_chroma <= 12.0)
    white_qa_up = np.repeat(np.repeat(_qa_white, s, axis=0), s, axis=1)
    # the eye band, in crop coordinates: 26%-64% down the face box
    band_y1 = (fy1 + fh * 0.26 - cy1) * s
    band_y2 = (fy1 + fh * 0.64 - cy1) * s
    band = np.zeros(up.shape[:2], bool)
    band[int(max(0, band_y1)):int(band_y2), :] = True
    face_area_up = fw * fh * s * s
    # dark masses (lash lines + pupils) in the band, restricted to
    # the face box's x-range: the dark walls of hair framing the
    # face are bigger than the eyes and must never become candidates
    fx1u = (fx1 - fw * 0.06 - cx1) * s
    fx2u = (fx2 + fw * 0.06 - cx1) * s
    band_h = band_y2 - band_y1
    dark = band & (hv < 105)
    n, labels = _cc(dark)
    comps = []
    for i in range(1, n):
        m = labels == i
        bb = _bbox(m)
        if not bb:
            continue
        ccx = (bb[0] + bb[2]) / 2.0
        if m.sum() >= max(60, face_area_up * 0.0012) \
                and (bb[2] - bb[0]) >= fw * s * 0.05 \
                and fx1u <= ccx <= fx2u \
                and (bb[3] - bb[1]) <= band_h * 0.72:
            comps.append(m)
    if not comps:
        return {}
    # group dark components that belong to one eye (lash arc and
    # pupil are separate components): merge by bbox proximity
    groups = []
    for m in comps:
        bb = _bbox(m)
        placed = False
        for g in groups:
            gb = g["bb"]
            if abs((bb[0] + bb[2]) / 2 - (gb[0] + gb[2]) / 2) \
                    < fw * s * 0.14 \
                    and abs((bb[1] + bb[3]) / 2 - (gb[1] + gb[3]) / 2) \
                    < fh * s * 0.14:
                g["mask"] |= m
                g["bb"] = [min(gb[0], bb[0]), min(gb[1], bb[1]),
                           max(gb[2], bb[2]), max(gb[3], bb[3])]
                placed = True
                break
        if not placed:
            groups.append({"mask": m, "bb": list(bb)})
    groups.sort(key=lambda g: -g["mask"].sum())
    groups = groups[:2]
    fcx_up = (fx1 + fx2) / 2.0
    out = {}
    attempted = set()
    for g in groups:
        bb = g["bb"]
        cen_x_img = (bb[0] + bb[2]) / 2.0 / s + cx1
        side = "l" if cen_x_img < fcx_up else "r"
        if side in out or side in attempted:
            continue
        attempted.add(side)
        # generous eye box around the dark mass
        bw_, bh_ = bb[2] - bb[0], bb[3] - bb[1]
        ex1 = max(0, int(bb[0] - bw_ * 0.45))
        ex2 = min(up.shape[1], int(bb[2] + bw_ * 0.45))
        ey1 = max(0, int(bb[1] - bh_ * 0.85))
        ey2 = min(up.shape[0], int(bb[3] + bh_ * 0.85))
        # Eye mask: SAM on the crop, trimmed to an ellipse around
        # the dark mass; if SAM's mask is far bigger than the mass
        # (it merged a brow or a strand), fall back to the ellipse
        # alone. (An outline-fill version was tried and starved
        # the iris; the SAM + trim combination produced the best
        # eyes across the test rounds.)
        gcx, gcy = _centroid_of(g["mask"])
        rx = min(bw_ * 0.72, fw * s * 0.21)
        ry = min(bh_ * 0.62, fw * s * 0.17)
        ecx, ecy = gcx, bb[1] + 0.55 * bh_
        yy, xx = np.indices(up.shape[:2])
        ell = ((xx - ecx) / max(rx, 8)) ** 2 \
            + ((yy - ecy) / max(ry, 8)) ** 2
        eye_up = np.zeros(up.shape[:2], bool)
        if sam is not None:
            pos = [[gcx, gcy],
                   [bb[0] + bw_ * 0.25, (bb[1] + bb[3]) / 2],
                   [bb[0] + bw_ * 0.75, (bb[1] + bb[3]) / 2]]
            neg = [[gcx, max(0, ey1 + 2)],
                   [gcx, min(up.shape[0] - 1, ey2 - 2)],
                   [max(0, ex1 + 2), gcy],
                   [min(up.shape[1] - 1, ex2 - 2), gcy]]
            m, _score = sam.segment_crop(
                up, pos, neg, box=[ex1, ey1, ex2, ey2])
            if m is not None:
                try:
                    m = _usable_mask(m, "SAM eye mask",
                                     up.shape[:2])
                    _score = _finite_number(_score, "SAM score")
                    if not 0.0 <= _score <= 1.0:
                        raise ValueError(
                            f"SAM score must be in [0, 1], "
                            f"got {_score!r}")
                except ValueError:
                    # unusable SAM evidence: the ellipse fallback
                    # below judges this eye, instead of a
                    # wrong-shape mask crashing the whole pass
                    m = None
            if m is not None and m.sum() >= 150:
                eye_up = m & (ell <= 1.30)
                mbb = _bbox(eye_up)
                if mbb and ((mbb[3] - mbb[1]) > 1.5 * bh_
                            or (mbb[2] - mbb[0]) > 1.6 * bw_):
                    eye_up = ell <= 1.0
        if eye_up.sum() < 150:
            eye_up = (ell <= 1.0) & ((hv < 110)
                                     | ((hs > 55) & (hv > 50))
                                     | ((hv > 205) & (hs < 42)))
            eye_up = _close_eye(eye_up, g["mask"])
        import os as _os
        if _os.environ.get("AMVCHARSPLIT_DEBUG_EYES"):
            print(f"[eyes] {side}: group={int(g['mask'].sum())} "
                  f"bb={bb} eye_up={int(eye_up.sum())}")
        # split the eye by colour. The iris seed is the saturated /
        # pupil component nearest the eye's CENTRE -- the brow is
        # also dark and saturated (dark rose), is longer than the
        # iris, and won a naive largest-near contest, which parked
        # brown "irises" on the hairline. The seed then grows by
        # hue into the iris's pale gradient (which a plain
        # saturation test reads as eyewhite).
        sat = eye_up & (hs > 55) & (hv > 45)
        pupil0 = eye_up & (hv < 60)
        cand = sat | pupil0
        n, labels = _cc(cand)
        seed, seed_key = None, None
        centre_zone = ell <= 0.85
        for i in range(1, n):
            m = labels == i
            key = ((m & centre_zone).sum(), m.sum())
            if seed_key is None or key > seed_key:
                seed, seed_key = m, key
        iris_up = seed
        if seed is not None and (seed & sat).sum() >= 20:
            import cv2 as _cv2
            hsv_f = _cv2.cvtColor(up, _cv2.COLOR_RGB2HSV)
            hue = hsv_f[:, :, 0].astype(np.int16)
            med_hue = int(np.median(hue[(seed & sat)]))
            dh = np.abs(hue - med_hue)
            dh = np.minimum(dh, 180 - dh)
            grow_zone = eye_up & (dh <= 20) & (hsv_f[:, :, 1] > 25) \
                & (hsv_f[:, :, 2] > 55)
            grown = seed.copy()
            for _ in range(8):
                grown |= _dilate(grown, 2) & grow_zone
            iris_up = grown
        if iris_up is None or not iris_up.any():
            continue
        # NB: do NOT union every dark pixel of the eye box here --
        # for an eye whose dark group merged the brow, that floods
        # the iris with brow pixels (it poisoned the validity stats
        # and got the good eye mirror-replaced by the bad one).
        # The pupil is added below, restricted to the iris ellipse.
        iris_up = iris_up & eye_up
        ibb = _bbox(iris_up)
        icx, icy = _centroid_of(iris_up)
        rx = max((ibb[2] - ibb[0]) / 2 * 0.85, 5)
        ry = max((ibb[3] - ibb[1]) / 2 * 0.85, 5)
        yy, xx = np.indices(up.shape[:2])
        ell = ((xx - icx) / rx) ** 2 + ((yy - icy) / ry) ** 2
        pupil = eye_up & (hv < 70) & (ell < 0.6)
        iris_up = (iris_up | pupil) & eye_up
        lash_up = eye_up & (hv < 105) & ~_dilate(iris_up, 1)
        # Eyewhite must lie OUTSIDE the iris's own full bbox
        # ellipse: the visible iris's pale lower gradient is bright
        # and low-saturation, so the plain bright test reads it as
        # eyewhite -- measured on the stored full-body split, 9/16
        # of the l core and 9/10 of the r core sit inside the fitted
        # iris disc, while the real sclera sits outside it (gradient
        # ell_full <= 1.01, sclera >= 0.99 with 96-100% above 1.15;
        # the ellipse is the principled boundary, not a tuned cut).
        # (fix loop 2026-11-26, cycle 430, defect (3).)
        rx_f = max((ibb[2] - ibb[0]) / 2.0, 5)
        ry_f = max((ibb[3] - ibb[1]) / 2.0, 5)
        # anchored on the BBOX CENTRE, not the centroid: the visible
        # iris is top-heavy once the pale gradient is excluded, so its
        # centroid sits above its geometric centre and a
        # centroid-anchored ellipse stops short of the disc's bottom
        # rows, leaving the gradient in. (The v4/v6 measurement that
        # calibrated the separation used the bbox centre.)
        ecx_f = (ibb[0] + ibb[2]) / 2.0
        ecy_f = (ibb[1] + ibb[3]) / 2.0
        ell_full = ((xx - ecx_f) / rx_f) ** 2 \
            + ((yy - ecy_f) / ry_f) ** 2
        white_up = eye_up & (hv > 195) & (hs < 55) \
            & ~iris_up & ~lash_up & (ell_full > 1.0)
        # Sclera the eye mask stops short of: SAM's eye mask follows
        # the dark eye and cuts off the lower sclera crescent, so the
        # eye_up-gated white misses real sclera beside the iris --
        # measured full-body: 88 l / 57 r QA-true-white face-plate
        # pixels hug the disc, all passing the bright test, only 3 /
        # 1 in the shipped eyewhite. Bright pixels in the eye box
        # just outside the iris ellipse are sclera: take them in --
        # but only under QA's own white test above, never the loose
        # HSV test. Components under 20 full-res px are specks, not
        # a sclera piece (measured: real sclera mains are 73/55 px;
        # schoolgirl specks are <= 2 px, so the glasses eye -- whose
        # sclera is not drawn white -- gains nothing).
        _eye_box_up = np.zeros(up.shape[:2], bool)
        _eye_box_up[max(0, ey1):ey2, max(0, ex1):ex2] = True
        _near = _dilate(ell_full <= 1.0, int(max(rx_f, ry_f)) + 2)
        _supp_up = _eye_box_up & white_qa_up & _near \
            & (ell_full > 1.0) & ~lash_up
        if _supp_up.any():
            _supp_small = cv2.resize(
                _supp_up.astype(np.uint8), (cw, ch),
                interpolation=cv2.INTER_AREA) > 0.35
            _n, _labels = _cc(_supp_small)
            _keep = np.zeros((ch, cw), bool)
            for _i in range(1, _n):
                _m = _labels == _i
                if _m.sum() >= 20:
                    _keep |= _m
            if _keep.any():
                white_up |= np.repeat(
                    np.repeat(_keep, s, axis=0), s, axis=1)
        if _os.environ.get("AMVCHARSPLIT_DEBUG_EYES"):
            print(f"[eyes] {side}: seed={int(seed.sum()) if seed is not None else 0} "
                  f"iris_up={int(iris_up.sum())} lash={int(lash_up.sum())} "
                  f"white={int(white_up.sum())}")
        # validation: sizes must be sane against the face box
        iris_area = iris_up.sum() / (s * s)
        if not (0.002 * fw * fh <= iris_area <= 0.10 * fw * fh):
            continue
        if white_up.sum() > 2.2 * max(iris_up.sum(), 1):
            white_up = white_up & _dilate(iris_up, int(0.35 * rx) + 2)
        res = {}
        for key, mup in (("iris", iris_up), ("white", white_up),
                         ("lash", lash_up)):
            if mup is None or mup.sum() < 30:
                continue
            small = cv2.resize(mup.astype(np.uint8), (cw, ch),
                               interpolation=cv2.INTER_AREA) > 0.35
            full = np.zeros((H, W), bool)
            full[cy1:cy2, cx1:cx2] = small
            res[key] = full & fg & ~hair_mask
        if "iris" in res and res["iris"].sum() >= 25:
            out[side] = res
    # mirror rescue: frontal anime faces are near-symmetric, and
    # across test rounds exactly one eye kept failing in a new way
    # (brow won the seed, SAM merged the strand, the disc came out
    # pupil-black). If one side produced a VALID eye (right size,
    # saturated iris) and the other side was attempted but failed,
    # mirror the good eye's geometry across the face centre; the
    # layer images are then cut from the real pixels at the
    # mirrored positions.
    import cv2 as _cv2
    _hsv_full = _cv2.cvtColor(img, _cv2.COLOR_RGB2HSV).astype(np.int16)

    def _eye_stats(res):
        iris = res.get("iris")
        if iris is None or not iris.any():
            return None
        area = int(iris.sum())
        sat = _hsv_full[:, :, 1][iris]
        val = _hsv_full[:, :, 2][iris]
        white = res.get("white")
        warea = int(white.sum()) if white is not None else 0
        return {"area": area, "sat": float(sat.mean()),
                "dark_frac": float((val < 60).mean()),
                "val": float(val.mean()), "white": warea}

    def _eye_valid(st):
        return st is not None \
            and 0.0015 * fw * fh <= st["area"] <= 0.11 * fw * fh \
            and st["sat"] >= 42 and st["dark_frac"] <= 0.45 \
            and st["val"] >= 80

    def _eye_messy(st, other):
        # a sprawl signature: eyewhite ballooning past the iris or
        # far past the other eye's white, or a mostly-black iris
        if st is None:
            return True
        if st["white"] > 3.0 * max(1, st["area"]):
            return True
        if other is not None and st["white"] > 2.2 * max(1, other["white"]) \
                and st["white"] > 1.2 * st["area"]:
            return True
        return st["dark_frac"] > 0.45

    stats = {s: _eye_stats(r) for s, r in out.items()}
    ok = {s for s, st in stats.items() if _eye_valid(st)}
    if len(ok) == 2:
        a, b = sorted(ok)
        ma = _eye_messy(stats[a], stats[b])
        mb = _eye_messy(stats[b], stats[a])
        if ma != mb:
            worse = a if ma else b
            ok.discard(worse)
            attempted.add(worse)
    # both "valid" but wildly unequal in size: the smaller one is
    # an under-detection (a fragment group gave SAM a weak prompt)
    # -- mirror it from the larger, realer eye
    if len(ok) == 2:
        a, b = sorted(ok)
        if max(stats[a]["area"], stats[b]["area"]) \
                > 2.0 * max(1, min(stats[a]["area"], stats[b]["area"])):
            worse = a if stats[a]["area"] < stats[b]["area"] else b
            ok.discard(worse)
            attempted.add(worse)
    for side in list(attempted):
        if side in ok:
            continue
        other = "l" if side == "r" else "r"
        if other not in ok:
            continue
        shift = int(round(2 * fcx_up - (W - 1)))
        mirrored = {}
        for key, m in out[other].items():
            mm = np.roll(np.fliplr(m), shift, axis=1) & fg & ~hair_mask
            if mm.any():
                mirrored[key] = mm
        if "iris" in mirrored:
            out[side] = mirrored
    # eyewhite-only mirror rescue (v0.7, fix 5): both irises may be
    # present while exactly one eyewhite is missing (v6l:
    # eyewhite-l present, eyewhite-r absent). Mirror just the white
    # across the face centre, cut from the real art, and trim it
    # against the receiving eye's iris/lash.
    _whites = {s: r.get("white") for s, r in out.items()
               if r.get("white") is not None and r["white"].any()}
    if len(_whites) == 1 and len(out) == 2:
        _have = next(iter(_whites))
        _miss = "r" if _have == "l" else "l"
        if "iris" in out.get(_miss, {}):
            _shift = int(round(2 * fcx_up - (W - 1)))
            _mir = np.roll(np.fliplr(_whites[_have]), _shift, axis=1) \
                & fg & ~hair_mask
            _mir &= ~_dilate(out[_miss]["iris"], 1)
            if out[_miss].get("lash") is not None:
                _mir &= ~_dilate(out[_miss]["lash"], 1)
            if _mir.sum() >= 25:
                out[_miss]["white"] = _mir
    return out


def _centroid_of(mask):
    mask = _usable_mask(mask, "mask")
    ys, xs = np.nonzero(mask)
    if not len(ys):
        raise ValueError(
            "centroid of an empty mask is undefined "
            "(it used to return (nan, nan) and anchor the "
            "eye ellipse nowhere)")
    return float(xs.mean()), float(ys.mean())


def _close_eye(mask, seed):
    import cv2
    _bbox, _cc, _dilate, _erode = _helpers()
    mask = _usable_mask(mask, "mask")
    seed = _usable_mask(seed, "seed", mask.shape)
    if not seed.any():
        raise ValueError(
            "seed must be non-empty: an empty seed kept no "
            "component and silently deleted the eye mask")
    n, labels = _cc(mask)
    if n <= 1:
        return mask
    seed_lab = 0
    ys, xs = np.nonzero(seed)
    if len(ys):
        seed_lab = labels[int(ys.mean()), int(xs.mean())]
    keep = np.zeros_like(mask)
    for i in range(1, n):
        m = labels == i
        if i == seed_lab or (m & _dilate(seed, 6)).any():
            keep |= m
    closed = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((5, 5), np.uint8)).astype(bool)
    return closed


def _largest_near(mask, seed):
    _bbox, _cc, _dilate, _erode = _helpers()
    mask = _usable_mask(mask, "mask")
    seed = _usable_mask(seed, "seed", mask.shape)
    if not mask.any():
        return mask
    if not seed.any():
        raise ValueError(
            "seed must be non-empty: with no anchor the "
            "largest component won unnamed")
    n, labels = _cc(mask)
    best, best_key = None, None
    for i in range(1, n):
        m = labels == i
        key = ((m & _dilate(seed, 4)).sum(), m.sum())
        if best_key is None or key > best_key:
            best, best_key = m, key
    return best if best is not None else mask
