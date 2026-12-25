"""Pose-prompted MobileSAM pieces (E's Char Rig queue item 2,
cycle 5385; research verdicts 6/8).

Research source: verdict 6 -- MobileSAM (Apache-2.0) as prompted
piece snapper at pose capsules; verdict 8 -- pose anchors exact
on John's schoolgirl (wrists on clasped hands).  Benchmarked
cycle 5385 with the ONNX encoder/decoder export
(comet3d/mobile-sam-onnx, Apache-2.0, sha256 verified against
its model card; weights user-supplied, never vendored, nothing
uploaded): encode 1.1-1.6s CPU, decode ~0.1s/prompt.

Crop-judged verdict (contact sheet in cycle scratch):
- clasped hands: clean mask (1,084px) -- the mass leg-l claims.
- leg-l/leg-r (John + full-body): clean leg+sock+shoe, small
  skirt bleed patch on John.
- arm-l/arm-r raw: FAIL -- SAM returns the whole jacket both
  sides (sleeve and torso are one navy garment object).
- arm mask INTERSECTED with its pose capsule (largest
  component): clean sleeves both sides (3,361 / 2,069px).
- full-body arms: arm + hair strand behind fused; capsule
  constraint + hair-colour veto still owed there.

So SAM is adopted only capsule-constrained, for pieces the
colour pipeline cannot create (missing arms -- SamRefiner in
refine.py needs a prior mask, so a missing arm is never even
prompted; hands fused into leg; fused leg-r).  Modal only:
overdraw owns hidden parts.  Default off until a fresh split
with it beats the 16-flag John result crop-judged.
"""
from .pose import capsule_owner, limb_capsules


def _mid(a, b):
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def build_prompts(anchors):
    """Pose anchors -> {target: {"pos": [...], "neg": [...]}}.

    Targets: arm-l, arm-r, hands, leg-l, leg-r.  A target is
    omitted when its joints were gated out -- pose never
    forces a piece.  Negatives: torso centre (and the other
    wrist / other leg) so the garment object does not swallow
    the prompt whole; the capsule constraint does the rest.
    """
    a = anchors
    out = {}
    torso = None
    if all(k in a for k in ("shoulder-l", "shoulder-r",
                            "hip-l", "hip-r")):
        torso = _mid(_mid(a["shoulder-l"], a["shoulder-r"]),
                     _mid(a["hip-l"], a["hip-r"]))
    for side, other in (("l", "r"), ("r", "l")):
        sh, el, wr = (f"shoulder-{side}", f"elbow-{side}",
                      f"wrist-{side}")
        if all(k in a for k in (sh, el, wr)):
            neg = [p for p in (torso, a.get(f"wrist-{other}"))
                   if p is not None]
            out[f"arm-{side}"] = {
                "pos": [tuple(a[sh]), _mid(a[sh], a[el]),
                        tuple(a[el]), _mid(a[el], a[wr])],
                "neg": neg}
        hip, knee, ank = (f"hip-{side}", f"knee-{side}",
                          f"ankle-{side}")
        if all(k in a for k in (hip, knee, ank)):
            neg = [p for p in (torso,) if p is not None]
            ohip, oknee = f"hip-{other}", f"knee-{other}"
            if ohip in a and oknee in a:
                neg.append(_mid(a[ohip], a[oknee]))
            out[f"leg-{side}"] = {
                "pos": [_mid(a[hip], a[knee]), tuple(a[knee]),
                        _mid(a[knee], a[ank])],
                "neg": neg}
    if "wrist-l" in a and "wrist-r" in a:
        neg = [p for p in (torso, a.get("elbow-l"),
                           a.get("elbow-r")) if p is not None]
        out["hands"] = {
            "pos": [tuple(a["wrist-l"]), tuple(a["wrist-r"]),
                    _mid(a["wrist-l"], a["wrist-r"])],
            "neg": neg}
    # Per-hand box prompts (verdict 10, cycle 5393): box
    # quality dominates hand segmentation (HandSegNet IoU
    # 0.888 GT-box vs 0.722 auto-box), and our wrists are
    # crop-exact, so derive each box from wrist + forearm
    # geometry -- side 0.55x forearm, centre offset from the
    # wrist away from the elbow 0.35x forearm -- instead of
    # the finger-cutting wrist capsule (704/1,084px).
    # Measured cycle 5393 on John: 0.9x side swallowed the
    # torso (6,407px) and leaked to the face (1,921px);
    # 0.55x centre-point returns the clean clasped mass
    # from both sides (1,007/993px, IoU>0.9 -> clasped).
    import math
    for side, other in (("l", "r"), ("r", "l")):
        wr, el = a.get(f"wrist-{side}"), a.get(f"elbow-{side}")
        if wr is None or el is None:
            continue
        fore = math.hypot(wr[0] - el[0], wr[1] - el[1])
        if fore <= 0:
            continue
        ux, uy = (wr[0] - el[0]) / fore, (wr[1] - el[1]) / fore
        cx, cy = wr[0] + 0.35 * fore * ux, \
            wr[1] + 0.35 * fore * uy
        half = 0.275 * fore
        neg = [p for p in (torso, a.get(f"wrist-{other}"),
                           el) if p is not None]
        out[f"hand-{side}"] = {
            "pos": [(cx, cy)], "neg": neg,
            "box": (cx - half, cy - half,
                    cx + half, cy + half)}
    return out


def constrain_to_capsule(mask, capsules, role, side):
    """SAM mask -> px owned by the (role, side) capsule chain,
    largest 4-connected component only.

    This is the step that turns the whole-jacket arm mask into
    a sleeve (cycle 5385: 6,939 -> 3,361px arm-l).  Returns
    (mask, stats); an empty result is named, never forced.
    """
    import numpy as np
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    keep = np.zeros_like(mask)
    for x, y in zip(xs.tolist(), ys.tolist()):
        cap = capsule_owner(x, y, capsules)
        if cap is not None and cap["role"] == role \
                and cap["side"] == side:
            keep[y, x] = True
    final, _ = largest_component(keep)
    return final, {"sam_px": int(mask.sum()),
                   "capsule_px": int(keep.sum()),
                   "kept_px": int(final.sum())}


def components(mask):
    """All 4-connected components of a bool mask, as masks."""
    import numpy as np
    from collections import deque
    keep = np.asarray(mask, dtype=bool)
    seen = np.zeros_like(keep)
    out = []
    for sy, sx in zip(*np.nonzero(keep)):
        if seen[sy, sx]:
            continue
        q = deque([(sy, sx)])
        seen[sy, sx] = True
        comp = np.zeros_like(keep)
        while q:
            y, x = q.popleft()
            comp[y, x] = True
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < keep.shape[0] \
                        and 0 <= nx < keep.shape[1] \
                        and keep[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        out.append(comp)
    return out


def largest_component(mask):
    """Largest 4-connected component of a bool mask + stats."""
    import numpy as np
    from collections import deque
    keep = np.asarray(mask, dtype=bool)
    seen = np.zeros_like(keep)
    best = []
    for sy, sx in zip(*np.nonzero(keep)):
        if seen[sy, sx]:
            continue
        q = deque([(sy, sx)])
        seen[sy, sx] = True
        comp = []
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < keep.shape[0] \
                        and 0 <= nx < keep.shape[1] \
                        and keep[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        if len(comp) > len(best):
            best = comp
    final = np.zeros_like(keep)
    for y, x in best:
        final[y, x] = True
    return final, {"sam_px": int(keep.sum()),
                   "kept_px": int(final.sum())}


# ----------------------------------------------------------------
# Optional ONNX inference (lazy; user-supplied encoder/decoder)
# ----------------------------------------------------------------

class SamPrompter:
    """MobileSAM ONNX encoder/decoder, encode once per image.

    Specs per comet3d/mobile-sam-onnx model card: encoder
    image (1,3,1024,1024) longer side resized to 1024 top-left,
    SAM mean/std, zero padding after norm; decoder points
    (B,N,3) x,y in 1024 frame + label, exactly one padding
    point (0,0,-1); output 4 masks 256x256 + 4 predicted IoUs,
    mask 0 = multi-point single mask.
    """

    def __init__(self, encoder_path, decoder_path):
        self.encoder_path = encoder_path
        self.decoder_path = decoder_path
        self._enc = self._dec = None
        self._emb = None
        self._size = None

    def _session(self, path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.intra_op_num_threads = 2
        return ort.InferenceSession(
            path, opts, providers=["CPUExecutionProvider"])

    def set_image(self, img):
        import numpy as np
        from PIL import Image
        if self._enc is None:
            self._enc = self._session(self.encoder_path)
            self._dec = self._session(self.decoder_path)
        W, H = img.size
        s = 1024 / max(W, H)
        nw, nh = round(W * s), round(H * s)
        a = np.asarray(img.resize((nw, nh), Image.BILINEAR),
                       dtype=np.float32)
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        canvas = np.zeros((1024, 1024, 3), dtype=np.float32)
        canvas[:nh, :nw] = (a - mean) / std
        x = canvas.transpose(2, 0, 1)[None]
        self._emb = self._enc.run(
            None, {self._enc.get_inputs()[0].name: x})[0]
        self._size = (W, H)
        return self

    def prompt(self, pos, neg=(), box=None):
        """Multi-point prompt -> (bool mask, predicted IoU).

        ``box`` is (x0, y0, x1, y1) in image px, sent as the
        SAM corner points (labels 2/3) -- verdict 10 hand
        prompts; box quality dominates hand IoU.
        """
        import numpy as np
        from PIL import Image
        if self._emb is None:
            raise ValueError("set_image must run before prompt")
        W, H = self._size
        s = 1024 / max(W, H)
        pts = [[x * s, y * s, 1.0] for x, y in pos] + \
              [[x * s, y * s, 0.0] for x, y in neg]
        if box is not None:
            pts += [[box[0] * s, box[1] * s, 2.0],
                    [box[2] * s, box[3] * s, 3.0]]
        pts += [[0, 0, -1]]
        inp = {self._dec.get_inputs()[0].name: self._emb,
               self._dec.get_inputs()[1].name:
                   np.array([pts], dtype=np.float32)}
        out = self._dec.run(None, inp)[0][0]
        logits = out[:256 * 256].reshape(256, 256)
        iou = float(out[4 * 256 * 256])
        m = Image.fromarray(logits.astype(np.float32), mode="F")
        m = m.resize((1024, 1024), Image.BILINEAR)
        nw, nh = round(W * s), round(H * s)
        m = m.crop((0, 0, nw, nh)).resize((W, H), Image.BILINEAR)
        return np.asarray(m) > 0, iou


def prompted_pieces(img, gated, encoder_path, decoder_path):
    """Anchors -> capsule-constrained SAM pieces + report.

    Returns {target: {"mask", "pred_iou", stats...}}.  Hands
    are constrained to either arm capsule (clasped hands sit
    on both wrists); arms/legs to their own chain.
    """
    capsules = limb_capsules(gated)
    prompts = build_prompts(gated["anchors"])
    prompter = SamPrompter(encoder_path, decoder_path)
    prompter.set_image(img)
    out = {}
    for target, spec in prompts.items():
        mask, iou = prompter.prompt(spec["pos"], spec["neg"],
                                    box=spec.get("box"))
        if target == "hands" or target.startswith("hand-"):
            # SAM hands mask is already the clasped mass; the
            # arm capsule ends at the wrist and would cut the
            # fingers (704/1,084px kept, crop-judged cycle
            # 5385).  Largest component only -- drops the neck
            # speck, keeps the fingers.
            kept, stats = largest_component(mask)
        else:
            role, side = target.split("-")
            kept, stats = constrain_to_capsule(
                mask, capsules, role, side)
        out[target] = {"mask": kept, "pred_iou": round(iou, 3),
                       **stats}
    return out


# ----------------------------------------------------------------
# Apply on written layers (cycle 5386): sleeve creation only
# ----------------------------------------------------------------
# Crop defect targeted: arm-l/arm-r missing on John's fresh
# split (2 of 16 QA fail flags) because both sleeves ride the
# jacket section (topwear piece 01) -- same navy, colour
# ownership cannot separate them, capsule-constrained SAM can
# (5385: clean sleeves 3,361/2,069px).  Taxonomy: arm = skin,
# sleeve = garment, so the created section is sleeve-<side>,
# parent topwear, z one over the topwear base (demo_result
# convention).  Px move ONLY out of topwear-family donor
# sections in source colours; mask px claimed by hair/skin/
# face/background never move (full-body arm mask fuses a hair
# strand -- that strand stays hair).  Hands stay record-only:
# naming waits on John's B2 verdict.
#
# Side convention (cycle 5387): pose anchors are anatomical
# (COCO left = image right on a front view) but repo layer
# names are viewer-side (image-left = -l; split.py arm/leg/
# ear rescues all assign by centroid vs face centre).  The
# 5386 sleeve creation named by pose side, so its sleeve-l
# sits image-right opposite leg-l/footwear-l.  Created/
# repaired sections are now named by mask centroid vs canvas
# centre, matching the manifest they join.
#
# Leg arbitration (cycle 5387, same verdicts): leg-r on
# John's split is skirt+thigh+sock fused, leg-l claims the
# clasped hands+thigh; the capsule-constrained SAM leg mask
# is clean leg+sock+shoe with a small skirt-bleed patch
# (5385).  Px move ONLY out of bottomwear donors (the skirt
# piece claiming thigh skin) and only where the source
# colour is far from that donor's dominant colour -- thigh
# skin is not skirt navy, so the bleed patch (skirt-coloured)
# stays skirt.  Hosiery/footwear/hair/skin-face px never
# move: sock and shoe keep their own sections.  A present
# leg is repaired only by a component touching it; a missing
# leg is created from the same gated px (modal skin section,
# z 40, under the hem).  Stored-copy measurement then showed
# John's fusion runs the other way: leg-r already claims
# 2,833 garment-coloured px outside the SAM leg mask above
# the knee (skirt fused INTO the leg section), bottomwear
# holds ~0 thigh px.  So arbitration also evacuates: leg
# px outside the SAM mask, near the bottomwear dominant
# colour, above the pose knee, move to the largest
# bottomwear piece.  Skin px outside the mask (leg-l's
# clasped hands) never move -- B2 still pending.  Default
# off; a fresh split must
# beat the 16-flag John result crop-judged before this joins
# any default path.

_SLEEVE_MIN_PX = 80
_LEG_MIN_PX = 80
_LEG_COLOUR_DIST = 60.0
_DONOR_BASES = ("topwear", "collar", "bodice")


def apply_sam_prompted(result_dir, source, gated,
                       encoder_path=None, decoder_path=None,
                       pieces=None):
    """Create missing sleeves; create/repair legs (5387).

    ``source`` is a PIL image, path, or RGB array; ``gated``
    is a pose people[0]/gate_anchors dict.  ``pieces`` may be
    injected (tests); otherwise prompted_pieces runs with the
    user-supplied encoder/decoder paths.  Returns a summary
    dict; ``applied`` False means no file was modified.
    """
    import json
    import os
    import re

    import numpy as np
    from PIL import Image

    from .taxonomy import parse_layer_name

    summary = {"applied": False, "created": [],
               "repaired": [], "evacuated": [],
               "created_px": 0, "moved_px": 0,
               "withheld": {}, "withheld_px": 0,
               "record_only": {}, "records": {},
               "defects": [], "problems": []}
    if isinstance(source, (str, os.PathLike)):
        try:
            img = Image.open(source).convert("RGB")
        except Exception as e:
            summary["problems"].append(f"source unreadable: {e}")
            return summary
    elif hasattr(source, "size") and hasattr(source, "convert"):
        img = source.convert("RGB")
    else:
        img = Image.fromarray(
            np.asarray(source)[:, :, :3].astype(np.uint8))
    source_rgb = np.asarray(img)
    if pieces is None:
        if not (encoder_path and decoder_path):
            summary["problems"].append(
                "sam prompted needs encoder+decoder paths")
            return summary
        try:
            pieces = prompted_pieces(
                img, gated, encoder_path, decoder_path)
        except Exception as e:
            summary["problems"].append(
                f"sam prompted failed: {e}")
            return summary
    # hands are planned below (B2, verdict 10, cycle 5393):
    # clasped = one `hands` section, separated = hands-l/r.
    try:
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        summary["problems"].append(
            f"manifest unreadable: {e}")
        return summary
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        summary["problems"].append(
            "manifest has no layers list; sam prompted "
            "not applied")
        return summary
    by_name = {}
    for layer in layers:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            by_name.setdefault(layer["name"], []).append(layer)

    def _parse(name):
        try:
            return parse_layer_name(name)
        except ValueError:
            return {"view": None, "base": None, "side": None}

    def _plate(name):
        return np.array(Image.open(os.path.join(
            result_dir, by_name[name][0]["file"])
        ).convert("RGBA"))

    def _layer_side(mask, pose_side):
        # viewer-side naming: image-left = -l (see header)
        ys, xs = np.nonzero(mask)
        if not len(xs):
            return "r" if pose_side == "l" else "l"
        return "l" if xs.mean() < mask.shape[1] / 2.0 else "r"

    donor_names = [n for n in by_name
                   if _parse(n)["base"] in _DONOR_BASES
                   and len(by_name[n]) == 1]
    donor_alpha = {}
    for n in donor_names:
        donor_alpha[n] = _plate(n)[:, :, 3] > 10
    donor_orig_px = {n: int(a.sum())
                     for n, a in donor_alpha.items()}
    topwear_rec = next(
        (by_name[n][0] for n in donor_names
         if _parse(n)["base"] == "topwear"
         and _parse(n)["piece"] is None), None)
    planned = []  # (side, name, mask, claimed_by, stats)
    planned_union = None
    for side in ("l", "r"):
        target = f"arm-{side}"
        piece = pieces.get(target)
        if piece is None:
            continue
        mask = np.asarray(piece["mask"], dtype=bool)
        name = f"sleeve-{_layer_side(mask, side)}"
        if any(nm == name for _, nm, *_ in planned):
            summary["withheld"][name] = {
                "px": int(mask.sum()),
                "reasons": ["both pose arms map to this "
                            "layer side (crossed arms?)"]}
            summary["withheld_px"] += int(mask.sum())
            continue
        present = [n for n in by_name
                   if _parse(n)["base"] in ("arm", "sleeve")
                   and _parse(n)["side"] == name[-1]]
        if planned_union is not None \
                and mask.shape == planned_union.shape:
            # the other sleeve already owns these px; a
            # capsule overlap must not double-claim them
            mask = mask & ~planned_union
        if present:
            summary["withheld"][name] = {
                "px": int(mask.sum()),
                "reasons": [f"arm/sleeve already present: "
                            f"{', '.join(sorted(present))}"]}
            summary["withheld_px"] += int(mask.sum())
            continue
        if mask.shape != source_rgb.shape[:2]:
            summary["problems"].append(
                f"{name}: mask shape {mask.shape} != canvas "
                f"{source_rgb.shape[:2]}")
            return summary
        claimed = {}
        union = np.zeros_like(mask)
        for n in donor_names:
            c = mask & donor_alpha[n]
            if c.any():
                claimed[n] = int(c.sum())
                union |= c
        donor_px = int(union.sum())
        reasons = []
        if int(mask.sum()) < _SLEEVE_MIN_PX:
            reasons.append("prompted mask under min px")
        if donor_px < _SLEEVE_MIN_PX:
            reasons.append(
                f"only {donor_px}px claimed by topwear "
                "donors (mask is hair/skin/background)")
        elif donor_px < 0.55 * int(mask.sum()):
            reasons.append(
                f"donor-claimed share {donor_px}/"
                f"{int(mask.sum())} under 55% -- mask not "
                "mostly garment")
        created_mask, _ = largest_component(union)
        if donor_px and int(created_mask.sum()) \
                < 0.5 * donor_px:
            reasons.append(
                "donor-claimed px fragment; largest "
                "component under half")
        for n, px in claimed.items():
            if px > 0.5 * donor_orig_px[n]:
                reasons.append(
                    f"would take {px}/{donor_orig_px[n]}px "
                    f"of donor {n} -- capsule constraint "
                    "failed, mask is the whole garment")
        if reasons:
            summary["withheld"][name] = {
                "px": int(mask.sum()), "reasons": reasons}
            summary["withheld_px"] += int(mask.sum())
            continue
        planned_union = created_mask.copy() \
            if planned_union is None \
            else planned_union | created_mask
        planned.append((side, name, created_mask, claimed,
                        {"sam_px": piece.get("sam_px"),
                         "capsule_px": piece.get("capsule_px"),
                         "kept_px": piece.get("kept_px"),
                         "pred_iou": piece.get("pred_iou")}))
    # --- leg arbitration (cycle 5387) ---
    leg_donor_names = [n for n in by_name
                       if _parse(n)["base"] == "bottomwear"
                       and len(by_name[n]) == 1]
    leg_donor_alpha = {n: _plate(n)[:, :, 3] > 10
                       for n in leg_donor_names}
    leg_donor_orig = {n: int(a.sum())
                      for n, a in leg_donor_alpha.items()}
    leg_planned = []  # (side, name, mask, claimed, stats, existing)
    for side in ("l", "r"):
        piece = pieces.get(f"leg-{side}")
        if piece is None:
            continue
        mask = np.asarray(piece["mask"], dtype=bool)
        name = f"leg-{_layer_side(mask, side)}"
        layer_side = name[-1]
        if mask.shape != source_rgb.shape[:2]:
            summary["problems"].append(
                f"{name}: mask shape {mask.shape} != canvas "
                f"{source_rgb.shape[:2]}")
            return summary
        if planned_union is not None:
            mask = mask & ~planned_union
        for other in leg_planned:
            mask = mask & ~other[2]
        existing = [n for n in by_name
                    if _parse(n)["base"] == "leg"
                    and _parse(n)["side"] == layer_side]
        reasons = []
        existing_name = None
        existing_alpha = None
        if len(existing) > 1:
            reasons.append(
                f"multiple leg sections present: "
                f"{', '.join(sorted(existing))}")
        elif existing:
            existing_name = existing[0]
            existing_alpha = _plate(existing_name)[:, :, 3] > 10
        claimed = {}
        union = np.zeros_like(mask)
        for n in leg_donor_names:
            cand = mask & leg_donor_alpha[n]
            if existing_alpha is not None:
                cand = cand & ~existing_alpha
            if not cand.any():
                continue
            # colour gate: moved px must not be the donor
            # garment's own colour (skirt bleed stays skirt;
            # thigh skin moves).  Median donor colour is the
            # garment flat; shading sits near it, skin far.
            dom = np.median(
                source_rgb[leg_donor_alpha[n]].astype(float),
                axis=0)
            dist = np.sqrt(
                ((source_rgb.astype(float) - dom) ** 2)
                .sum(axis=2))
            cand = cand & (dist > _LEG_COLOUR_DIST)
            if cand.any():
                claimed[n] = int(cand.sum())
                union |= cand
        donor_px = int(union.sum())
        move_mask, _ = largest_component(union)
        if int(mask.sum()) < _LEG_MIN_PX:
            reasons.append("prompted mask under min px")
        if donor_px < _LEG_MIN_PX:
            reasons.append(
                f"only {donor_px}px colour-gated bottomwear "
                "px (thigh already leg-owned, or mask is "
                "hosiery/footwear/skirt-coloured)")
        elif int(move_mask.sum()) < 0.5 * donor_px:
            reasons.append(
                "bottomwear-claimed px fragment; largest "
                "component under half")
        for n, px in claimed.items():
            if px > 0.5 * leg_donor_orig[n]:
                reasons.append(
                    f"would take {px}/{leg_donor_orig[n]}px "
                    f"of donor {n} -- capsule constraint "
                    "failed, mask is the whole garment")
        if existing_alpha is not None and move_mask.any():
            touch = existing_alpha.copy()
            touch[1:, :] |= existing_alpha[:-1, :]
            touch[:-1, :] |= existing_alpha[1:, :]
            touch[:, 1:] |= existing_alpha[:, :-1]
            touch[:, :-1] |= existing_alpha[:, 1:]
            if not (move_mask & touch).any():
                reasons.append(
                    "repair component does not touch the "
                    "existing leg -- detached patch, not "
                    "fused thigh")
        if reasons:
            summary["withheld"][name] = {
                "px": int(mask.sum()), "reasons": reasons}
            summary["withheld_px"] += int(mask.sum())
            continue
        # claimed counts must match the moved component
        claimed = {n: int((move_mask
                           & leg_donor_alpha[n]).sum())
                   for n in claimed}
        claimed = {n: px for n, px in claimed.items() if px}
        leg_planned.append(
            (side, name, move_mask, claimed,
             {"sam_px": piece.get("sam_px"),
              "capsule_px": piece.get("capsule_px"),
              "kept_px": piece.get("kept_px"),
              "pred_iou": piece.get("pred_iou")},
             existing_name))
    # --- hosiery creation (cycle 5390): sock fused in leg ---
    # Crop defect: John's leg-r keeps a 594px sock top below
    # the knee (y373-418) and hosiery-r is missing while
    # hosiery-l exists -- the pair gives the sock colour.
    # Candidate: leg px knee..ankle near the opposite
    # hosiery's median colour, largest component only.
    # Withheld when no pair reference exists (both missing:
    # footwear colour is not sock evidence) or the reference
    # sits near skin (skin-tone tights would steal shin).
    hosiery_planned = []  # (name, mask, leg_name, stats)
    for side in ("l", "r"):
        piece = pieces.get(f"leg-{side}")
        if piece is None:
            continue
        mask = np.asarray(piece["mask"], dtype=bool)
        if mask.shape != source_rgb.shape[:2]:
            continue
        layer_side = _layer_side(mask, side)
        name = f"hosiery-{layer_side}"
        if any(_parse(n)["base"] == "hosiery"
               and _parse(n)["side"] == layer_side
               for n in by_name):
            continue
        legs = [n for n in by_name
                if _parse(n)["base"] == "leg"
                and _parse(n)["side"] == layer_side]
        pair = [n for n in by_name
                if _parse(n)["base"] == "hosiery"
                and _parse(n)["side"] not in (None, layer_side)
                and len(by_name[n]) == 1]
        knee = anchors.get(f"knee-{side}") \
            if (anchors := (gated or {}).get("anchors") or {}) \
            else None
        ankle = anchors.get(f"ankle-{side}")
        if len(legs) != 1 or not pair \
                or knee is None or ankle is None:
            summary["withheld"].setdefault(name, {
                "px": 0, "reasons": []})["reasons"].append(
                "hosiery creation needs one leg, opposite "
                "hosiery colour reference, knee+ankle anchors")
            continue
        leg_name = legs[0]
        leg_alpha = _plate(leg_name)[:, :, 3] > 10
        pair_alpha = _plate(pair[0])[:, :, 3] > 10
        if not leg_alpha.any() or not pair_alpha.any():
            continue
        ref = np.median(
            source_rgb[pair_alpha].astype(float), axis=0)
        # skin reference from warm px only: a fused leg's
        # overall median is garment (John leg-r median is
        # skirt/sock navy-grey, cycle 5393 single-apply, so
        # the pair sock colour read as "near skin" and
        # hosiery-r withheld); skin is warm (R-B>=30),
        # sock/skirt are not
        warm = leg_alpha & (
            source_rgb[:, :, 0].astype(float)
            - source_rgb[:, :, 2].astype(float) >= 30)
        if int(warm.sum()) < _LEG_MIN_PX:
            summary["withheld"].setdefault(name, {
                "px": 0, "reasons": []})["reasons"].append(
                "no warm skin reference in leg section; "
                "sock/shin cannot separate by colour")
            continue
        skin = np.median(
            source_rgb[warm].astype(float), axis=0)
        if float(np.sqrt(((ref - skin) ** 2).sum())) \
                <= _LEG_COLOUR_DIST:
            summary["withheld"].setdefault(name, {
                "px": 0, "reasons": []})["reasons"].append(
                "opposite hosiery colour near leg skin; "
                "sock/shin cannot separate by colour")
            continue
        dist = np.sqrt(((source_rgb.astype(float) - ref)
                        ** 2).sum(axis=2))
        rows = np.arange(mask.shape[0])[:, None]
        cand = leg_alpha & (dist <= _LEG_COLOUR_DIST) \
            & (rows >= knee[1]) & (rows < ankle[1])
        comp, _ = largest_component(cand)
        px = int(comp.sum())
        if px < _LEG_MIN_PX:
            # Cycle 5429: the whole sock can be fused into
            # footwear instead of the leg (John 5428 fresh:
            # leg-r held 3px sock px, footwear-r the whole
            # dark sock above the brown shoe, hosiery-r
            # missing).  Creation searched only the leg and
            # the sock strip below only runs when hosiery
            # already exists, so sock+shoe stayed one
            # section.  Search footwear with the sock-strip
            # evidence (tight colour + hue, knee..ankle+24,
            # components touching the shin) and create the
            # hosiery from there; pair reference and skin
            # separation above still gate it.
            foot = [n for n in by_name
                    if _parse(n)["base"] == "footwear"
                    and _parse(n)["side"] == layer_side
                    and len(by_name[n]) == 1]
            planned_from_foot = False
            if foot:
                foot_alpha = _plate(foot[0])[:, :, 3] > 10
                hue = source_rgb[:, :, 0].astype(float) \
                    - source_rgb[:, :, 2].astype(float)
                fcand = foot_alpha & (dist <= 40) \
                    & (np.abs(hue - (ref[0] - ref[2])) <= 20) \
                    & (rows >= knee[1]) \
                    & (rows < ankle[1] + 24)
                # 2px dilation: the ink outline between shin
                # and sock top leaves only 9px directly
                # adjacent on John 5428 (30px within 2px),
                # under the 10px border gate
                touch = leg_alpha.copy()
                for _ in range(2):
                    grown = touch.copy()
                    grown[1:, :] |= touch[:-1, :]
                    grown[:-1, :] |= touch[1:, :]
                    grown[:, 1:] |= touch[:, :-1]
                    grown[:, :-1] |= touch[:, 1:]
                    touch = grown
                kept = np.zeros_like(fcand)
                for fcomp in components(fcand):
                    if int((fcomp & touch).sum()) >= 10:
                        kept |= fcomp
                fpx = int(kept.sum())
                if fpx >= _LEG_MIN_PX \
                        and fpx <= 0.6 * int(foot_alpha.sum()):
                    hosiery_planned.append(
                        (name, kept, leg_name,
                         {"pair_reference": pair[0],
                          "donor": foot[0],
                          "pred_iou": piece.get("pred_iou")}))
                    planned_from_foot = True
                elif fpx >= _LEG_MIN_PX:
                    summary["withheld"].setdefault(name, {
                        "px": fpx, "reasons": []})[
                        "reasons"].append(
                        f"sock component {fpx}/"
                        f"{int(foot_alpha.sum())}px of "
                        f"{foot[0]} -- sock/shoe colour "
                        "gate failed")
                    summary["withheld_px"] += fpx
            if not planned_from_foot:
                summary["withheld"].setdefault(name, {
                    "px": px, "reasons": []})["reasons"].append(
                    f"only {px}px pair-coloured sock px below "
                    "knee in leg section")
            continue
        if px > 0.6 * int(leg_alpha.sum()):
            summary["withheld"].setdefault(name, {
                "px": px, "reasons": []})["reasons"].append(
                f"sock component {px}/"
                f"{int(leg_alpha.sum())}px of {leg_name} "
                "-- colour gate failed")
            summary["withheld_px"] += px
            continue
        hosiery_planned.append(
            (name, comp, leg_name,
             {"pair_reference": pair[0],
              "pred_iou": piece.get("pred_iou")}))
    # --- sock strip claimed by footwear (cycle 5391) ---
    # Crop defect: John's footwear-r holds the right strip
    # and lower part of the sock (hosiery-r created 5390 is
    # only the top), footwear-l likewise holds hosiery-l's
    # lower sock.  Sock is neutral grey (median R-B ~1),
    # shoe warm brown (R-B ~43), so colour distance alone
    # (<=60 claimed 2,259/2,753px incl. shoe) cannot
    # separate them; tight distance + hue direction can.
    # Candidate: footwear px knee..ankle+24 near the
    # hosiery reference colour and hue, in components
    # touching the hosiery section (existing or planned
    # this apply).  Withheld when it would take most of
    # the footwear (sock/shoe same colour: no evidence).
    sock_planned = []  # (footwear_name, mask, hosiery_name)
    planned_hosiery = {n: m for n, m, _l, _s
                       in hosiery_planned}
    for side in ("l", "r"):
        piece = pieces.get(f"leg-{side}")
        if piece is None:
            continue
        mask = np.asarray(piece["mask"], dtype=bool)
        if mask.shape != source_rgb.shape[:2]:
            continue
        layer_side = _layer_side(mask, side)
        hos_name = f"hosiery-{layer_side}"
        foot = [n for n in by_name
                if _parse(n)["base"] == "footwear"
                and _parse(n)["side"] == layer_side
                and len(by_name[n]) == 1]
        anchors = (gated or {}).get("anchors") or {}
        knee = anchors.get(f"knee-{side}")
        ankle = anchors.get(f"ankle-{side}")
        if not foot or knee is None or ankle is None:
            continue
        if hos_name in planned_hosiery:
            recv_alpha = planned_hosiery[hos_name]
            ref_alpha = recv_alpha
        elif hos_name in by_name \
                and len(by_name[hos_name]) == 1:
            recv_alpha = _plate(hos_name)[:, :, 3] > 10
            ref_alpha = recv_alpha
        else:
            continue
        foot_name = foot[0]
        foot_alpha = _plate(foot_name)[:, :, 3] > 10
        if not foot_alpha.any() or not ref_alpha.any():
            continue
        ref = np.median(
            source_rgb[ref_alpha].astype(float), axis=0)
        dist = np.sqrt(((source_rgb.astype(float) - ref)
                        ** 2).sum(axis=2))
        hue = source_rgb[:, :, 0].astype(float) \
            - source_rgb[:, :, 2].astype(float)
        rows = np.arange(mask.shape[0])[:, None]
        cand = foot_alpha & (dist <= 40) \
            & (np.abs(hue - (ref[0] - ref[2])) <= 20) \
            & (rows >= knee[1]) & (rows < ankle[1] + 24)
        touch = recv_alpha.copy()
        touch[1:, :] |= recv_alpha[:-1, :]
        touch[:-1, :] |= recv_alpha[1:, :]
        touch[:, 1:] |= recv_alpha[:, :-1]
        touch[:, :-1] |= recv_alpha[:, 1:]
        kept = np.zeros_like(cand)
        for comp in components(cand):
            if int((comp & touch).sum()) >= 10:
                kept |= comp
        px = int(kept.sum())
        if px < _LEG_MIN_PX:
            continue
        if px > 0.6 * int(foot_alpha.sum()):
            summary["withheld"].setdefault(hos_name, {
                "px": px, "reasons": []})["reasons"].append(
                f"sock strip {px}/"
                f"{int(foot_alpha.sum())}px of {foot_name} "
                "-- sock/shoe colour gate failed")
            summary["withheld_px"] += px
            continue
        sock_planned.append((foot_name, kept, hos_name))
    # --- hands arbitration (B2, verdict 10, cycle 5393) ---
    # Crop defect: John's clasped hands (clean 1,084px SAM
    # mass, 5385) are claimed by leg-l; arms/hands own
    # sections unchecked.  Clasped hands are ONE section
    # (HandSegNet mirroring collapse: touching hands merge
    # into one blob -- never fake an L/R split); separated
    # hands are hands-l/r (taxonomy base `hands` + side;
    # `hand-l` does not parse).  The mask evacuates from
    # ANY donor (leg/topwear/bottomwear/arm/sleeve), dark
    # outline remnants bordering the hand travel with it,
    # and a 5px sleeve tuck is duplicated (not moved) under
    # the wrist edge so rotation opens no gap.
    hand_planned = []  # (name, mask, claimed, stats, pivot,
    #                     parent, tuck_mask)
    _anchors = (gated or {}).get("anchors") or {}
    _wr = {s: _anchors.get(f"wrist-{s}") for s in ("l", "r")}
    _el = {s: _anchors.get(f"elbow-{s}") for s in ("l", "r")}
    _hand_pieces = {s: pieces.get(f"hand-{s}")
                    for s in ("l", "r")}
    if pieces.get("hands") is not None \
            or any(_hand_pieces.values()):
        import math as _math
        _masks = {}
        for s, p in _hand_pieces.items():
            if p is not None:
                _m = np.asarray(p["mask"], dtype=bool)
                if _m.shape == source_rgb.shape[:2]:
                    _masks[s] = largest_component(_m)[0]
        _combined = None
        if pieces.get("hands") is not None:
            _m = np.asarray(pieces["hands"]["mask"],
                            dtype=bool)
            if _m.shape == source_rgb.shape[:2]:
                _combined = largest_component(_m)[0]
        _fore = [_math.hypot(_wr[s][0] - _el[s][0],
                             _wr[s][1] - _el[s][1])
                 for s in ("l", "r")
                 if _wr[s] and _el[s]]
        _clasped = _combined is not None and not _masks
        if _wr["l"] and _wr["r"] and _fore:
            _wd = _math.hypot(_wr["l"][0] - _wr["r"][0],
                              _wr["l"][1] - _wr["r"][1])
            if _wd < 0.5 * (sum(_fore) / len(_fore)):
                _clasped = True
        if len(_masks) == 2:
            _inter = int((_masks["l"] & _masks["r"]).sum())
            _union = int((_masks["l"] | _masks["r"]).sum())
            if _union and _inter / _union > 0.2:
                _clasped = True
        _targets = []  # (name, mask, pivot, parent, stats)
        if _clasped:
            _mask = _combined
            if _mask is None and _masks:
                _u = None
                for _m in _masks.values():
                    _u = _m.copy() if _u is None else _u | _m
                _mask = largest_component(_u)[0]
            _pivot = _mid(_wr["l"], _wr["r"]) \
                if _wr["l"] and _wr["r"] else None
            _parent = topwear_rec["name"] if topwear_rec \
                else None
            _targets.append(
                ("hands", _mask, _pivot, _parent,
                 {"clasped": True,
                  "note": "clasped -- not L/R split",
                  "wrist_nulls": {
                      s: list(_wr[s]) for s in ("l", "r")
                      if _wr[s]},
                  "pred_iou": (pieces.get("hands") or {})
                  .get("pred_iou")}))
        else:
            for s, _m in sorted(_masks.items()):
                _side = _layer_side(_m, s)
                _name = f"hands-{_side}"
                _parent = next(
                    (n for n in (f"arm-{_side}",
                                 f"sleeve-{_side}")
                     if n in by_name), None) or (
                    topwear_rec["name"] if topwear_rec
                    else None)
                _targets.append(
                    (_name, _m, _wr[s], _parent,
                     {"clasped": False,
                      "pred_iou": _hand_pieces[s]
                      .get("pred_iou")}))
        _donor_bases = ("leg", "topwear", "collar", "bodice",
                        "bottomwear", "arm", "sleeve")
        _hand_donors = [n for n in by_name
                        if _parse(n)["base"] in _donor_bases
                        and len(by_name[n]) == 1]
        _donor_alpha = {n: _plate(n)[:, :, 3] > 10
                        for n in _hand_donors}
        _face_alpha = None
        for n in by_name:
            if _parse(n)["base"] == "face" \
                    and len(by_name[n]) == 1:
                _face_alpha = _plate(n)[:, :, 3] > 10
        _dark = source_rgb.max(axis=2) <= 60  # outline, not navy garment (max 90)
        for _name, _mask, _pivot, _parent, _stats in _targets:
            if _mask is None or not _mask.any():
                continue
            _mask = _mask.copy()
            if planned_union is not None:
                _mask &= ~planned_union
            for _lp in leg_planned:
                _mask &= ~_lp[2]
            _present = [n for n in by_name
                        if _parse(n)["base"] == "hands"
                        and (_name == "hands"
                             or _parse(n)["side"]
                             in (None, _name[-1]))]
            _claimed = {n: int((_mask & _donor_alpha[n]).sum())
                        for n in _hand_donors}
            _claimed = {n: px for n, px in _claimed.items()
                        if px}
            _union = np.zeros_like(_mask)
            for n in _claimed:
                _union |= _mask & _donor_alpha[n]
            _reasons = []
            if _present:
                _reasons.append(
                    "hands already present: "
                    + ", ".join(sorted(_present)))
            if int(_mask.sum()) < _LEG_MIN_PX:
                _reasons.append("prompted mask under min px")
            if int(_union.sum()) < _LEG_MIN_PX:
                _reasons.append(
                    f"only {int(_union.sum())}px claimed by "
                    "donor sections (mask is hair/background)")
            elif int(_union.sum()) < 0.55 * int(_mask.sum()):
                _reasons.append(
                    f"donor-claimed share "
                    f"{int(_union.sum())}/"
                    f"{int(_mask.sum())} under 55% -- mask "
                    "not mostly a fused hand mass")
            for n, px in _claimed.items():
                if px > 0.6 * int(_donor_alpha[n].sum()):
                    _reasons.append(
                        f"would take {px}/"
                        f"{int(_donor_alpha[n].sum())}px of "
                        f"donor {n} -- mask is the donor")
            if _face_alpha is not None and int(
                    (_mask & _face_alpha).sum()) > 10:
                _reasons.append(
                    "mask reaches the face section -- "
                    "prompt leaked upward")
            if _reasons:
                summary["withheld"][_name] = {
                    "px": int(_mask.sum()),
                    "reasons": _reasons}
                summary["withheld_px"] += int(_mask.sum())
                continue
            # outline remnants: dark donor px with >=2 of 4
            # neighbours in the hand travel with the hand
            _nb = np.zeros(_mask.shape, dtype=np.int8)
            _nb[1:, :] += _mask[:-1, :]
            _nb[:-1, :] += _mask[1:, :]
            _nb[:, 1:] += _mask[:, :-1]
            _nb[:, :-1] += _mask[:, 1:]
            _donor_union = np.zeros_like(_mask)
            for n in _hand_donors:
                _donor_union |= _donor_alpha[n]
            # component-wise: a straight outline edge gives
            # each px only 1 hand neighbour, so judge the
            # dark component's border share, not per-px
            _outline = np.zeros_like(_mask)
            for _comp in components(
                    _dark & _donor_union & ~_mask):
                _touch = int((_comp & (_nb >= 1)).sum())
                if _touch >= 0.5 * int(_comp.sum()):
                    _outline |= _comp
            _final = _union | _outline
            _claimed = {n: int((_final
                                 & _donor_alpha[n]).sum())
                        for n in _hand_donors}
            _claimed = {n: px for n, px in _claimed.items()
                        if px}
            # sleeve tuck: duplicate sleeve px within 5px of
            # the hand and near a wrist (cuff overlap);
            # donor keeps its px
            _dil = _final.copy()
            for _ in range(5):
                _d = _dil.copy()
                _d[1:, :] |= _dil[:-1, :]
                _d[:-1, :] |= _dil[1:, :]
                _d[:, 1:] |= _dil[:, :-1]
                _d[:, :-1] |= _dil[:, 1:]
                _dil = _d
            _sleeve_alpha = np.zeros_like(_mask)
            for n in _hand_donors:
                if _parse(n)["base"] in ("sleeve", "arm"):
                    _sleeve_alpha |= _donor_alpha[n]
            for _sp in planned:
                _sleeve_alpha |= _sp[2]
            _tuck = _dil & _sleeve_alpha & ~_final
            _wrists = [w for w in _wr.values() if w]
            if _wrists and _tuck.any():
                _yy, _xx = np.mgrid[0:_mask.shape[0],
                                    0:_mask.shape[1]]
                _near = np.zeros_like(_mask)
                _rad = 0.5 * (sum(_fore) / len(_fore)) \
                    if _fore else 40.0
                for wx, wy in _wrists:
                    _near |= (_xx - wx) ** 2 \
                        + (_yy - wy) ** 2 <= _rad ** 2
                _tuck &= _near
            _stats = {**_stats,
                      "outline_px": int(_outline.sum()),
                      "tuck_px": int(_tuck.sum())}
            hand_planned.append(
                (_name, _final, _claimed, _stats, _pivot,
                 _parent, _tuck))
    # --- reverse: garment px fused INTO a leg section ---
    evac_planned = []  # (leg_name, mask, receiver_name, band)
    anchors = (gated or {}).get("anchors") or {}
    receiver = max(leg_donor_names,
                   key=lambda n: leg_donor_orig[n],
                   default=None)
    top_receiver = max(donor_names,
                       key=lambda n: donor_orig_px[n],
                       default=None)
    for side in ("l", "r"):
        piece = pieces.get(f"leg-{side}")
        if piece is None or receiver is None:
            continue
        mask = np.asarray(piece["mask"], dtype=bool)
        if mask.shape != source_rgb.shape[:2]:
            continue
        name = f"leg-{_layer_side(mask, side)}"
        existing = [n for n in by_name
                    if _parse(n)["base"] == "leg"
                    and _parse(n)["side"] == name[-1]]
        if len(existing) != 1:
            continue
        leg_name = existing[0]
        leg_alpha = _plate(leg_name)[:, :, 3] > 10
        knee = anchors.get(f"knee-{side}")
        hip = anchors.get(f"hip-{side}")
        if knee is None or hip is None:
            summary["withheld"].setdefault(name, {
                "px": 0, "reasons": []})["reasons"].append(
                "no hip/knee anchor; garment evacuation "
                "withheld (jacket/skirt/sock boundaries "
                "unknown)")
            continue
        dom = np.median(
            source_rgb[leg_donor_alpha[receiver]]
            .astype(float), axis=0)
        dist = np.sqrt(((source_rgb.astype(float) - dom)
                        ** 2).sum(axis=2))
        rows = np.arange(mask.shape[0])[:, None]
        # hip..knee band only: navy above the hip is
        # jacket/hands outline, below the knee is sock.
        # SAM leg masks bleed into the skirt (5385/5389:
        # John's leg-r kept a 1,018px skirt chunk inside
        # the mask), so a garment-coloured component that
        # touches the bottomwear receiver along a real
        # border evacuates whole even inside the mask;
        # skin is far from the garment colour and never
        # enters candidacy.
        cand = leg_alpha & ~mask \
            & (dist <= _LEG_COLOUR_DIST) \
            & (rows >= hip[1]) & (rows < knee[1])
        recv_alpha = leg_donor_alpha[receiver]
        rtouch = recv_alpha.copy()
        rtouch[1:, :] |= recv_alpha[:-1, :]
        rtouch[:-1, :] |= recv_alpha[1:, :]
        rtouch[:, 1:] |= recv_alpha[:, :-1]
        rtouch[:, :-1] |= recv_alpha[:, 1:]
        inband = leg_alpha & (dist <= _LEG_COLOUR_DIST) \
            & (rows >= hip[1]) & (rows < knee[1])
        for comp in components(inband):
            border = int((comp & rtouch).sum())
            if border >= 10 and border >= 0.08 * comp.sum():
                cand |= comp
        # forward-planned px sit inside the SAM mask, so
        # they cannot overlap cand; sleeve px neither
        px = int(cand.sum())
        if px >= _LEG_MIN_PX:
            if px > 0.6 * int(leg_alpha.sum()):
                summary["withheld"].setdefault(name, {
                    "px": px, "reasons": []})["reasons"].append(
                    f"evacuation would take {px}/"
                    f"{int(leg_alpha.sum())}px of {leg_name} "
                    "-- mask/colour gate failed")
                summary["withheld_px"] += px
            else:
                evac_planned.append(
                    (leg_name, cand, receiver, "hip..knee"))
        # above the hip the fused garment is jacket (5388):
        # shoulder..hip band, topwear-coloured, components
        # touching the largest topwear piece only
        shoulder = anchors.get(f"shoulder-{side}")
        if top_receiver is None:
            continue
        if shoulder is None:
            summary["withheld"].setdefault(name, {
                "px": 0, "reasons": []})["reasons"].append(
                "no shoulder anchor; above-hip jacket "
                "evacuation withheld")
            continue
        tdom = np.median(
            source_rgb[donor_alpha[top_receiver]]
            .astype(float), axis=0)
        tdist = np.sqrt(((source_rgb.astype(float) - tdom)
                         ** 2).sum(axis=2))
        tcand = leg_alpha & ~mask \
            & (tdist <= _LEG_COLOUR_DIST) \
            & (rows >= shoulder[1]) & (rows < hip[1])
        if planned_union is not None:
            tcand = tcand & ~planned_union
        recv_alpha = donor_alpha[top_receiver]
        touch = recv_alpha.copy()
        touch[1:, :] |= recv_alpha[:-1, :]
        touch[:-1, :] |= recv_alpha[1:, :]
        touch[:, 1:] |= recv_alpha[:, :-1]
        touch[:, :-1] |= recv_alpha[:, 1:]
        kept = np.zeros_like(tcand)
        hem = np.zeros_like(tcand)
        for comp in components(tcand):
            if (comp & touch).any():
                kept |= comp
            elif (dist[comp] <= _LEG_COLOUR_DIST).mean() \
                    >= 0.8:
                # hem strip just above the hip anchor
                # (5389: 271px touching skirt, not jacket):
                # receiver chosen by border, not band alone
                border = int((comp & rtouch).sum())
                if border >= 10 \
                        and border >= 0.05 * comp.sum():
                    hem |= comp
        hpx = int(hem.sum())
        if hpx >= _LEG_MIN_PX \
                and hpx <= 0.6 * int(leg_alpha.sum()):
            evac_planned.append(
                (leg_name, hem, receiver,
                 "shoulder..hip hem"))
        tpx = int(kept.sum())
        if tpx < _LEG_MIN_PX:
            continue
        if tpx > 0.6 * int(leg_alpha.sum()):
            summary["withheld"].setdefault(name, {
                "px": tpx, "reasons": []})["reasons"].append(
                f"above-hip evacuation would take {tpx}/"
                f"{int(leg_alpha.sum())}px of {leg_name} "
                "-- colour gate failed")
            summary["withheld_px"] += tpx
            continue
        evac_planned.append(
            (leg_name, kept, top_receiver, "shoulder..hip"))
    if not planned and not leg_planned and not evac_planned \
            and not hosiery_planned and not sock_planned \
            and not hand_planned:
        summary["defects"].append(
            "no sleeve/leg/hands created or repaired; "
            "withheld named per side")
        return summary
    next_id = 1
    for layer in layers:
        m = re.match(r"L(\d+)$", str(layer.get("id", "")))
        if m:
            next_id = max(next_id, int(m.group(1)) + 1)
    created = []
    for side, name, mask, claimed, stats in planned:
        for cname in sorted(claimed):
            crec = by_name[cname][0]
            cplate = _plate(cname)
            clear = mask & (cplate[:, :, 3] > 10)
            summary["moved_px"] += int(clear.sum())
            if not clear.any():
                continue
            cplate[clear] = 0
            cmask = cplate[:, :, 3] > 10
            Image.fromarray(cplate).save(
                os.path.join(result_dir, crec["file"]))
            crec["pixels"] = int(cmask.sum())
            ys, xs = np.nonzero(cmask)
            crec["bbox"] = [int(xs.min()), int(ys.min()),
                            int(xs.max()) + 1,
                            int(ys.max()) + 1] if len(xs) \
                else None
            summary["records"][cname] = {
                "pixels": crec["pixels"],
                "bbox": crec["bbox"]}
        ys, xs = np.nonzero(mask)
        rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
        rgba[mask, :3] = source_rgb[mask]
        rgba[mask, 3] = 255
        layer_id = f"L{next_id:03d}"
        next_id += 1
        fname = "layers/{}_{}.png".format(layer_id, name)
        os.makedirs(os.path.join(result_dir, "layers"),
                    exist_ok=True)
        Image.fromarray(rgba).save(
            os.path.join(result_dir, fname))
        # one over the highest topwear donor (piece sections
        # sit at base+1; the sleeve must clear them, demo
        # convention sleeve = topwear z + 1 when no pieces)
        donor_zs = [by_name[n][0].get("z") for n in claimed]
        donor_zs = [z for z in donor_zs
                    if isinstance(z, (int, float))]
        base_z = max(donor_zs) if donor_zs else 80
        if not isinstance(base_z, (int, float)):
            base_z = 80
        record = {
            "id": layer_id, "name": name, "file": fname,
            "kind": "cutout", "z": base_z + 1,
            "pivot": [float(xs.mean()), float(ys.mean())],
            # parent the topwear base when it exists, else
            # the largest donor piece -- never a dangling
            # parent name no layer carries
            "parent": topwear_rec["name"] if topwear_rec
            else max(claimed, key=claimed.get),
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "pixels": int(mask.sum()),
            "in_composite": True,
            "taxonomy": {"class": "sleeve",
                         "family": "topwear",
                         "kind": "garment",
                         "status": "emitted",
                         "known": True},
            "sam_prompted": stats,
            "claimed_by": dict(claimed),
        }
        layers.append(record)
        by_name[name] = [record]
        created.append(record)
        summary["defects"].append(
            f"created {name} is the modal capsule-"
            "constrained SAM sleeve in source colours, "
            "not a redrawn sleeve; hidden part under "
            "torso/hair is overdraw's job")
    for side, name, mask, claimed, stats, existing_name \
            in leg_planned:
        for cname in sorted(claimed):
            crec = by_name[cname][0]
            cplate = _plate(cname)
            clear = mask & (cplate[:, :, 3] > 10)
            summary["moved_px"] += int(clear.sum())
            if not clear.any():
                continue
            cplate[clear] = 0
            cmask = cplate[:, :, 3] > 10
            Image.fromarray(cplate).save(
                os.path.join(result_dir, crec["file"]))
            crec["pixels"] = int(cmask.sum())
            ys, xs = np.nonzero(cmask)
            crec["bbox"] = [int(xs.min()), int(ys.min()),
                            int(xs.max()) + 1,
                            int(ys.max()) + 1] if len(xs) \
                else None
            summary["records"][cname] = {
                "pixels": crec["pixels"],
                "bbox": crec["bbox"]}
        ys, xs = np.nonzero(mask)
        if existing_name:
            erec = by_name[existing_name][0]
            eplate = _plate(existing_name)
            add = mask & ~(eplate[:, :, 3] > 10)
            eplate[add, :3] = source_rgb[add]
            eplate[add, 3] = 255
            Image.fromarray(eplate).save(
                os.path.join(result_dir, erec["file"]))
            emask = eplate[:, :, 3] > 10
            erec["pixels"] = int(emask.sum())
            eys, exs = np.nonzero(emask)
            erec["bbox"] = [int(exs.min()), int(eys.min()),
                            int(exs.max()) + 1,
                            int(eys.max()) + 1]
            erec["sam_prompted"] = stats
            summary["records"][existing_name] = {
                "pixels": erec["pixels"],
                "bbox": erec["bbox"]}
            summary["repaired"].append(
                {"name": existing_name,
                 "added_px": int(add.sum()),
                 "claimed_by": dict(claimed)})
            summary["defects"].append(
                f"repaired {existing_name} gained modal "
                "thigh px out of bottomwear in source "
                "colours; hidden part under the hem is "
                "overdraw's job")
            continue
        rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
        rgba[mask, :3] = source_rgb[mask]
        rgba[mask, 3] = 255
        layer_id = f"L{next_id:03d}"
        next_id += 1
        fname = "layers/{}_{}.png".format(layer_id, name)
        os.makedirs(os.path.join(result_dir, "layers"),
                    exist_ok=True)
        Image.fromarray(rgba).save(
            os.path.join(result_dir, fname))
        record = {
            "id": layer_id, "name": name, "file": fname,
            "kind": "cutout", "z": 40,
            "pivot": [float(xs.mean()), float(ys.mean())],
            "parent": None,
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "pixels": int(mask.sum()),
            "in_composite": True,
            "taxonomy": {"class": "leg",
                         "family": "leg",
                         "kind": "skin",
                         "status": "emitted",
                         "known": True},
            "sam_prompted": stats,
            "claimed_by": dict(claimed),
        }
        layers.append(record)
        by_name[name] = [record]
        created.append(record)
        summary["defects"].append(
            f"created {name} is the modal colour-gated "
            "SAM leg section in source colours, not a "
            "redrawn leg; hosiery/footwear keep their own "
            "sections, hidden part is overdraw's job")
    for leg_name, mask, receiver, band in evac_planned:
        lrec = by_name[leg_name][0]
        lplate = _plate(leg_name)
        clear = mask & (lplate[:, :, 3] > 10)
        if not clear.any():
            continue
        lplate[clear] = 0
        Image.fromarray(lplate).save(
            os.path.join(result_dir, lrec["file"]))
        lmask = lplate[:, :, 3] > 10
        lrec["pixels"] = int(lmask.sum())
        ys, xs = np.nonzero(lmask)
        lrec["bbox"] = [int(xs.min()), int(ys.min()),
                        int(xs.max()) + 1,
                        int(ys.max()) + 1] if len(xs) else None
        summary["records"][leg_name] = {
            "pixels": lrec["pixels"], "bbox": lrec["bbox"]}
        rrec = by_name[receiver][0]
        rplate = _plate(receiver)
        add = clear & ~(rplate[:, :, 3] > 10)
        rplate[add, :3] = source_rgb[add]
        rplate[add, 3] = 255
        Image.fromarray(rplate).save(
            os.path.join(result_dir, rrec["file"]))
        rmask = rplate[:, :, 3] > 10
        rrec["pixels"] = int(rmask.sum())
        ys, xs = np.nonzero(rmask)
        rrec["bbox"] = [int(xs.min()), int(ys.min()),
                        int(xs.max()) + 1,
                        int(ys.max()) + 1] if len(xs) else None
        summary["records"][receiver] = {
            "pixels": rrec["pixels"], "bbox": rrec["bbox"]}
        summary["moved_px"] += int(clear.sum())
        summary["evacuated"].append(
            {"name": leg_name,
             "removed_px": int(clear.sum()),
             "added_px": int(add.sum()), "to": receiver})
        summary["defects"].append(
            f"{leg_name} evacuated {int(clear.sum())}px "
            f"garment-coloured px in the {band} band "
            f"to {receiver}; "
            "skin px untouched")
    for name, mask, leg_name, stats in hosiery_planned:
        # donor is the leg, or footwear when the whole sock
        # was fused there (cycle 5429); parent/z stay the
        # leg's either way
        donor_name = stats.get("donor") or leg_name
        lrec = by_name[leg_name][0]
        drec = by_name[donor_name][0]
        dplate = _plate(donor_name)
        clear = mask & (dplate[:, :, 3] > 10)
        if not clear.any():
            continue
        dplate[clear] = 0
        Image.fromarray(dplate).save(
            os.path.join(result_dir, drec["file"]))
        dmask = dplate[:, :, 3] > 10
        drec["pixels"] = int(dmask.sum())
        ys, xs = np.nonzero(dmask)
        drec["bbox"] = [int(xs.min()), int(ys.min()),
                        int(xs.max()) + 1,
                        int(ys.max()) + 1] if len(xs) else None
        summary["records"][donor_name] = {
            "pixels": drec["pixels"], "bbox": drec["bbox"]}
        ys, xs = np.nonzero(clear)
        rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
        rgba[clear, :3] = source_rgb[clear]
        rgba[clear, 3] = 255
        layer_id = f"L{next_id:03d}"
        next_id += 1
        fname = "layers/{}_{}.png".format(layer_id, name)
        os.makedirs(os.path.join(result_dir, "layers"),
                    exist_ok=True)
        Image.fromarray(rgba).save(
            os.path.join(result_dir, fname))
        leg_z = lrec.get("z")
        record = {
            "id": layer_id, "name": name, "file": fname,
            "kind": "cutout",
            "z": leg_z + 1 if isinstance(leg_z, (int, float))
            else 41,
            "pivot": [float(xs.mean()), float(ys.mean())],
            "parent": leg_name,
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "pixels": int(clear.sum()),
            "in_composite": True,
            "taxonomy": {"class": "hosiery",
                         "family": "hosiery",
                         "kind": "garment",
                         "status": "emitted",
                         "known": True},
            "sam_prompted": stats,
            "claimed_by": {donor_name: int(clear.sum())},
        }
        layers.append(record)
        by_name[name] = [record]
        created.append(record)
        summary["moved_px"] += int(clear.sum())
        summary["defects"].append(
            f"created {name} from pair-coloured sock px "
            f"fused in {donor_name} below the knee, modal "
            "source colours; hidden part under footwear "
            "is overdraw's job")
    for foot_name, mask, hos_name in sock_planned:
        frec = by_name[foot_name][0]
        fplate = _plate(foot_name)
        clear = mask & (fplate[:, :, 3] > 10)
        if not clear.any() or hos_name not in by_name:
            continue
        fplate[clear] = 0
        Image.fromarray(fplate).save(
            os.path.join(result_dir, frec["file"]))
        fmask = fplate[:, :, 3] > 10
        frec["pixels"] = int(fmask.sum())
        ys, xs = np.nonzero(fmask)
        frec["bbox"] = [int(xs.min()), int(ys.min()),
                        int(xs.max()) + 1,
                        int(ys.max()) + 1] if len(xs) else None
        summary["records"][foot_name] = {
            "pixels": frec["pixels"], "bbox": frec["bbox"]}
        hrec = by_name[hos_name][0]
        hplate = _plate(hos_name)
        add = clear & ~(hplate[:, :, 3] > 10)
        hplate[add, :3] = source_rgb[add]
        hplate[add, 3] = 255
        Image.fromarray(hplate).save(
            os.path.join(result_dir, hrec["file"]))
        hmask = hplate[:, :, 3] > 10
        hrec["pixels"] = int(hmask.sum())
        ys, xs = np.nonzero(hmask)
        hrec["bbox"] = [int(xs.min()), int(ys.min()),
                        int(xs.max()) + 1,
                        int(ys.max()) + 1] if len(xs) else None
        summary["records"][hos_name] = {
            "pixels": hrec["pixels"], "bbox": hrec["bbox"]}
        summary["moved_px"] += int(clear.sum())
        summary["evacuated"].append(
            {"name": foot_name,
             "removed_px": int(clear.sum()),
             "added_px": int(add.sum()), "to": hos_name})
        summary["defects"].append(
            f"{foot_name} evacuated {int(clear.sum())}px "
            f"sock-coloured strip to {hos_name}; shoe "
            "colour px untouched, hidden sock under the "
            "shoe is overdraw's job")
    for name, mask, claimed, stats, pivot, parent, tuck \
            in hand_planned:
        for cname in sorted(claimed):
            crec = by_name[cname][0]
            cplate = _plate(cname)
            clear = mask & (cplate[:, :, 3] > 10)
            summary["moved_px"] += int(clear.sum())
            if not clear.any():
                continue
            cplate[clear] = 0
            cmask = cplate[:, :, 3] > 10
            Image.fromarray(cplate).save(
                os.path.join(result_dir, crec["file"]))
            crec["pixels"] = int(cmask.sum())
            ys, xs = np.nonzero(cmask)
            crec["bbox"] = [int(xs.min()), int(ys.min()),
                            int(xs.max()) + 1,
                            int(ys.max()) + 1] if len(xs) \
                else None
            summary["records"][cname] = {
                "pixels": crec["pixels"],
                "bbox": crec["bbox"]}
        plate_mask = mask | tuck
        ys, xs = np.nonzero(plate_mask)
        rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
        rgba[plate_mask, :3] = source_rgb[plate_mask]
        rgba[plate_mask, 3] = 255
        layer_id = f"L{next_id:03d}"
        next_id += 1
        fname = "layers/{}_{}.png".format(layer_id, name)
        os.makedirs(os.path.join(result_dir, "layers"),
                    exist_ok=True)
        Image.fromarray(rgba).save(
            os.path.join(result_dir, fname))
        donor_zs = [by_name[n][0].get("z") for n in claimed]
        donor_zs = [z for z in donor_zs
                    if isinstance(z, (int, float))]
        # tuck px are duplicated sleeve px and must sit
        # UNDER the sleeve (cycle 5393 crop: at donor+1 the
        # 102px tuck showed as a navy slab on the hand), so
        # hands z goes just below the lowest sleeve/arm
        # section when one exists, still over the garment
        sleeve_zs = [by_name[n][0].get("z") for n in by_name
                     if _parse(n)["base"] in ("sleeve", "arm")
                     and len(by_name[n]) == 1]
        sleeve_zs = [z for z in sleeve_zs
                     if isinstance(z, (int, float))]
        if sleeve_zs:
            hand_z = min(sleeve_zs) - 0.5
        else:
            hand_z = (max(donor_zs) + 1) if donor_zs else 85
        record = {
            "id": layer_id, "name": name, "file": fname,
            "kind": "cutout",
            "z": hand_z,
            "pivot": [float(pivot[0]), float(pivot[1])]
            if pivot else [float(xs.mean()),
                           float(ys.mean())],
            "parent": parent,
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max()) + 1, int(ys.max()) + 1],
            "pixels": int(plate_mask.sum()),
            "in_composite": True,
            "taxonomy": {"class": "hands",
                         "family": "skin",
                         "kind": "skin",
                         "status": "emitted",
                         "known": True},
            "sam_prompted": stats,
            "claimed_by": dict(claimed),
        }
        layers.append(record)
        by_name[name] = [record]
        created.append(record)
        summary["defects"].append(
            f"created {name} from the prompted hand mass "
            f"evacuated out of {', '.join(sorted(claimed))} "
            "in source colours"
            + ("; clasped -- not L/R split, two wrist "
               "nulls recorded" if stats.get("clasped")
               else "; pivot at the wrist")
            + f"; {stats.get('outline_px', 0)}px outline "
            f"travelled with it, {stats.get('tuck_px', 0)}px "
            "sleeve tuck duplicated under the wrist edge; "
            "hidden part under the hand is overdraw's job")
    order = manifest.get("composite_order")
    if isinstance(order, list):
        for record in created:
            zmap = {n: (recs[0].get("z")
                        if len(recs) == 1 else None)
                    for n, recs in by_name.items()}
            pos = len(order)
            for i, other in enumerate(order):
                oz = zmap.get(other)
                if isinstance(oz, (int, float)) \
                        and oz > record["z"]:
                    pos = i
                    break
            order.insert(pos, record["name"])
    with open(os.path.join(result_dir, "manifest.json"),
              "w") as f:
        json.dump(manifest, f, indent=2)
    summary["applied"] = True
    summary["created"] = created
    summary["created_px"] = sum(r["pixels"] for r in created)
    return summary
