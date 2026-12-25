"""Student/teacher hair-mask benchmark (research queue item 1).

Research source: Motion Comic Lite ``hair_seg.onnx``
(Sad-Salad/motioncomic-lite-onnx, Apache-2.0, MobileNetV3-Large
+ skip U-Net distilled from See-through hair layers; model card
input ``[1,3,512,512]`` RGB 0..1, output logits, sigmoid>0.5).
See ~/workspace/goals/amvcharsplit-anime-character-splitter/
files/research-refresh-2026-12-19.md.

Crop-level defect this measures: stored hair ownership -- front/
back/strand cutouts carrying face, neck or body pixels, and
visible hair the stored cutouts miss.  A candidate visible-hair
mask is therefore compared against the stored *cutout* hair
union only: completed layers (hair base, completed back hair)
are deliberate overdraw of occluded hair, so counting them as
visible hair would punish a correct candidate and reward the
joined silhouette.  Candidate overlap onto stored face/neck/
body layers and the largest candidate-only / stored-only
components (with bboxes, i.e. crop targets) are reported so the
verdict is per-crop, never layer count or recomposition.

Two input framings are benchmarked because the test images are
tall/small: ``squash`` (the model card's resize to 512x512) and
``letterbox`` (aspect preserved, white pad -- the sources sit on
light backgrounds).  This module never uploads anything and the
weights are not vendored; pass a local model path.

``python -m amvcharsplit.maskbench MODEL RESULT_DIR... [--out DIR]``
writes report.json plus per-result overlay PNGs (candidate-only
green, stored-only red, agreement yellow over the source).

Second leg of queue item 1 (cycle 5299): ``--unet`` benchmarks
the current in-repo U-Net (``split.model_classmap``, trained on
synthetic characters, 17 classes) on the same stored baselines
with the same judging, so the student hair_seg verdict and the
incumbent model are directly comparable.  The U-Net visible-hair
candidate is front hair (8) + back hair (1); hair base (7) is
deliberate under-front-hair overdraw, reported as a separate
variant, never counted as visible hair.  Its foreground alpha
is the stored layers' union silhouette (the matte the split
actually produced), stated in the report.

Third leg of queue item 1 (cycle 5300): ``--skytnt`` benchmarks
the SkyTNT anime-segmentation ISNet silhouette (``isnetis.onnx``,
Apache-2.0, ~176 MB, rembg ``isnet-anime`` preprocessing:
squash to 1024, ImageNet mean, std 1, min-max output) against
the stored figure silhouette.  The crop-level defect: the
foreground matte decides what is figure at all -- background
claimed as figure becomes joined/mixed pieces downstream, and
figure the matte misses (hair tips, skirt hem, footwear) can
never be its own section.  Judged against two stored references
so completed overdraw cannot hide either way: the union of all
clean known non-scene layers (completed plates included) and
the cutout-only union (visible pieces).  Candidate-only
components are background claimed; stored-only components are
figure missed; both are crop targets.  Joined/unknown/scene
layers are named and excluded from both references.
"""
import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from .backends import frugal_session_options
from .taxonomy import CLASSES, parse_layer_name

CLAIM_ALPHA = 12
_HAIR_VISIBLE = ("front hair", "back hair", "hair strand")
_OWNERSHIP = ("face", "neck", "ear", "topwear", "bodice",
              "bottomwear", "leg", "arm", "sleeve", "footwear",
              "hands", "collar", "belt", "headwear")


def _joined(layer):
    constituents = layer.get("combined_from")
    return (isinstance(constituents, list)
            and len({repr(c) for c in constituents}) > 1) or (
        layer.get("kind") == "combined"
        and not (isinstance(constituents, list)
                 and len(constituents) == 1))


def _components(mask, limit=8, min_px=20):
    """Largest connected components as crop targets."""
    import cv2
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    rows = [{"px": int(stats[i, cv2.CC_STAT_AREA]),
             "bbox": [int(stats[i, cv2.CC_STAT_LEFT]),
                      int(stats[i, cv2.CC_STAT_TOP]),
                      int(stats[i, cv2.CC_STAT_LEFT]
                          + stats[i, cv2.CC_STAT_WIDTH]),
                      int(stats[i, cv2.CC_STAT_TOP]
                          + stats[i, cv2.CC_STAT_HEIGHT])]}
            for i in range(1, n)
            if stats[i, cv2.CC_STAT_AREA] >= min_px]
    return sorted(rows, key=lambda r: -r["px"])[:limit]


def compare_masks(candidate, stored_visible, ownership=None):
    """IoU/precision/recall of candidate vs stored visible hair,
    plus overlap onto non-hair ownership masks.  Pure; unit
    tested without a model."""
    cand = np.asarray(candidate, dtype=bool)
    stored = np.asarray(stored_visible, dtype=bool)
    if cand.shape != stored.shape:
        raise ValueError(f"shape mismatch {cand.shape} vs {stored.shape}")
    inter = int((cand & stored).sum())
    union = int((cand | stored).sum())
    out = {
        "candidate_px": int(cand.sum()),
        "stored_visible_hair_px": int(stored.sum()),
        "intersection_px": inter,
        "iou": round(inter / union, 4) if union else 1.0,
        "precision_vs_stored": round(inter / cand.sum(), 4)
        if cand.any() else 0.0,
        "recall_vs_stored": round(inter / stored.sum(), 4)
        if stored.any() else 0.0,
        "candidate_only_px": int((cand & ~stored).sum()),
        "stored_only_px": int((stored & ~cand).sum()),
        "candidate_only_components": _components(cand & ~stored),
        "stored_only_components": _components(stored & ~cand),
        "candidate_overlap": {},
    }
    for name, mask in (ownership or {}).items():
        m = np.asarray(mask, dtype=bool)
        px = int((cand & m).sum())
        if px:
            out["candidate_overlap"][name] = {
                "px": px,
                "share_of_candidate": round(px / cand.sum(), 4)
                if cand.any() else 0.0,
                "share_of_layer": round(px / m.sum(), 4)
                if m.any() else 0.0,
            }
    return out


def stored_masks(result_dir):
    """(visible_hair, all_hair, ownership, problems, manifest).

    Joined/unknown layers are named problems and excluded from
    every mask -- a joined piece is never a benchmark reference.
    Returns (visible, all_hair, cutout_ownership,
    completed_ownership, problems, manifest).
    """
    with open(os.path.join(result_dir, "manifest.json")) as f:
        manifest = json.load(f)
    canvas = manifest.get("canvas") or {}
    shape = (int(canvas["height"]), int(canvas["width"]))
    visible = np.zeros(shape, bool)
    all_hair = np.zeros(shape, bool)
    ownership = {}
    completed_ownership = {}
    problems = []
    for layer in manifest.get("layers", []):
        name = layer.get("name")
        try:
            parsed = parse_layer_name(name)
        except Exception:
            parsed = None
        base = parsed.get("base") if isinstance(parsed, dict) else None
        if base not in CLASSES:
            problems.append(f"{name!r}: unknown section, excluded")
            continue
        if _joined(layer):
            problems.append(f"{name!r}: joined piece, excluded")
            continue
        path = os.path.join(result_dir, layer.get("file", ""))
        try:
            with Image.open(path) as img:
                alpha = np.asarray(img.convert("RGBA"))[:, :, 3]
        except Exception as exc:
            problems.append(f"{name!r}: unreadable plate ({exc})")
            continue
        if alpha.shape != shape:
            problems.append(
                f"{name!r}: plate {alpha.shape} != canvas {shape}")
            continue
        mask = alpha > CLAIM_ALPHA
        if base in _HAIR_VISIBLE or base == "hair base":
            all_hair |= mask
            if base in _HAIR_VISIBLE and layer.get("kind") != "completed":
                visible |= mask
        elif base in _OWNERSHIP:
            # A completed plate (blank face, completed topwear)
            # deliberately extends under the hair that occludes
            # it, so candidate overlap there is expected overdraw
            # territory, not stolen ownership.  Only cutout
            # layers count as ownership evidence.
            target = (completed_ownership
                      if layer.get("kind") == "completed"
                      else ownership)
            target[base] = target.get(base, np.zeros(shape, bool)) | mask
    return (visible, all_hair, ownership, completed_ownership,
            problems, manifest)


def _run_session(session, rgb, framing, bands=None):
    """Candidate mask at source resolution for one framing."""
    h, w = rgb.shape[:2]
    if framing == "squash":
        resized = np.asarray(Image.fromarray(rgb).resize(
            (512, 512), Image.BILINEAR), dtype=np.float32) / 255.0
        logits = session.run(None, {
            "image": resized.transpose(2, 0, 1)[None]})[0][0, 0]
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        return np.asarray(Image.fromarray(
            (prob * 255).astype(np.uint8)).resize(
                (w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    if framing == "letterbox":
        scale = 512 / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        canvas = np.full((512, 512, 3), 255, np.uint8)
        x0, y0 = (512 - nw) // 2, (512 - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = np.asarray(
            Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
        x = canvas.astype(np.float32) / 255.0
        logits = session.run(None, {
            "image": x.transpose(2, 0, 1)[None]})[0][0, 0]
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        crop = prob[y0:y0 + nh, x0:x0 + nw]
        return np.asarray(Image.fromarray(
            (crop * 255).astype(np.uint8)).resize(
                (w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    if framing == "view-crop":
        # Sheet figures are tiny at canvas scale (sheet3 is
        # 268px wide for three figures); run the model per view
        # band and union, the recursive-decomposition framing
        # from the research queue item 3.
        if not bands:
            raise ValueError("view-crop needs view bands")
        prob = np.zeros((h, w), np.float32)
        for x0, y0, x1, y1 in bands:
            crop = rgb[y0:y1, x0:x1]
            prob[y0:y1, x0:x1] = np.maximum(
                prob[y0:y1, x0:x1],
                _run_session(session, crop, "squash"))
        return prob
    raise ValueError(f"unknown framing {framing!r}")


def benchmark(model_path, result_dirs, out_dir):
    import onnxruntime as ort
    session = ort.InferenceSession(
        model_path, sess_options=frugal_session_options(ort),
        providers=["CPUExecutionProvider"])
    os.makedirs(out_dir, exist_ok=True)
    report = {"model": os.path.basename(model_path),
              "research_source": "Sad-Salad/motioncomic-lite-onnx "
              "hair_seg.onnx (Apache-2.0, distilled from See-through)",
              "results": {}}
    for result_dir in result_dirs:
        (visible, all_hair, ownership, completed_ownership,
         problems, manifest) = stored_masks(result_dir)
        source = manifest["source"]
        with Image.open(source) as img:
            rgb = np.asarray(img.convert("RGB"))
        entry = {"source": source, "canvas": list(visible.shape[::-1]),
                 "problems": problems, "framings": {}}
        framings = ["squash", "letterbox"]
        bands = [v["band"] for v in manifest.get("views") or []
                 if isinstance(v, dict) and v.get("band")]
        if bands:
            framings.append("view-crop")
        for framing in framings:
            t0 = time.perf_counter()
            prob = _run_session(session, rgb, framing, bands)
            entry["framings"][framing] = {
                "seconds": round(time.perf_counter() - t0, 3),
                **compare_masks(prob > 0.5, visible, ownership),
                "candidate_overlap_completed_plates": {
                    k: int(((prob > 0.5) & v).sum())
                    for k, v in completed_ownership.items()
                    if ((prob > 0.5) & v).any()},
                "candidate_inside_all_hair_share": round(
                    float(((prob > 0.5) & all_hair).sum()
                          / max(1, (prob > 0.5).sum())), 4),
            }
            overlay = rgb.astype(np.float32)
            cand = prob > 0.5
            for mask, colour in ((cand & visible, (255, 220, 0)),
                                 (cand & ~visible, (0, 220, 0)),
                                 (visible & ~cand, (255, 0, 0))):
                overlay[mask] = 0.45 * overlay[mask] + 0.55 * np.array(colour)
            name = (f"{os.path.basename(os.path.normpath(result_dir))}"
                    f"_{framing}_overlay.png")
            Image.fromarray(overlay.astype(np.uint8)).save(
                os.path.join(out_dir, name))
            entry["framings"][framing]["overlay"] = name
            Image.fromarray((cand * 255).astype(np.uint8)).save(
                os.path.join(out_dir, name.replace("overlay", "mask")))
        report["results"][os.path.basename(
            os.path.normpath(result_dir))] = entry
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


UNET_CLASSES = ("bg", "back hair", "neck", "topwear", "arm",
                "ear", "face", "hair base", "front hair",
                "eyewhite", "iris", "eyelash", "eyebrow",
                "nose", "mouth", "leg", "footwear")
# Student-v2 (queue item 6): append-only, v1 ids unchanged.
UNET_CLASSES_V2 = UNET_CLASSES + ("bottomwear", "eyewear",
                                  "headwear")


def unet_candidate_masks(classmap):
    """Visible-hair candidate variants from a U-Net classmap.

    Front (8) + back (1) hair is the visible-hair candidate;
    hair base (7) joins only the ``with_hair_base`` variant,
    mirroring how stored completed hair base is excluded from
    the stored visible union.  Pure; unit tested.
    """
    cls = np.asarray(classmap)
    front = cls == 8
    back = cls == 1
    base = cls == 7
    return {
        "front+back": front | back,
        "front+back+base": front | back | base,
        "front": front,
        "back": back,
        "hair_base": base,
        "face": cls == 6,
        "neck": cls == 2,
        "bottomwear": cls == 17,
        "eyewear": cls == 18,
        "headwear": cls == 19,
    }


def _stored_silhouette(result_dir, manifest, shape):
    """Union alpha of every stored layer: the figure matte."""
    fg = np.zeros(shape, bool)
    for layer in manifest.get("layers", []):
        try:
            with Image.open(os.path.join(
                    result_dir, layer.get("file", ""))) as img:
                alpha = np.asarray(img.convert("RGBA"))[:, :, 3]
        except Exception:
            continue
        if alpha.shape == shape:
            fg |= alpha > CLAIM_ALPHA
    return fg


def benchmark_unet(result_dirs, out_dir, classmap_fn=None):
    """Current U-Net leg of queue item 1, same judging as the
    hair_seg leg.  ``classmap_fn(rgb, fg_alpha_float)`` defaults
    to split.model_classmap (lazy: split is a heavy module)."""
    if classmap_fn is None:
        from .split import model_classmap
        classmap_fn = model_classmap
    os.makedirs(out_dir, exist_ok=True)
    report = {"model": "amvcharsplit segment_unet (in-repo, "
              "synthetic-trained, INT8 preferred)",
              "research_source": "research queue item 1, "
              "current U-Net leg; judged identically to the "
              "Motion Comic Lite hair_seg leg (cycle 5298)",
              "foreground": "stored layers' union silhouette",
              "results": {}}
    for result_dir in result_dirs:
        (visible, all_hair, ownership, completed_ownership,
         problems, manifest) = stored_masks(result_dir)
        source = manifest["source"]
        with Image.open(source) as img:
            rgb = np.asarray(img.convert("RGB"))
        fg = _stored_silhouette(result_dir, manifest,
                                visible.shape)
        t0 = time.perf_counter()
        got = classmap_fn(rgb, fg.astype(np.float32))
        seconds = round(time.perf_counter() - t0, 3)
        entry = {"source": source,
                 "canvas": list(visible.shape[::-1]),
                 "problems": problems, "seconds": seconds}
        if got is None:
            entry["error"] = "model_classmap returned None"
            report["results"][os.path.basename(
                os.path.normpath(result_dir))] = entry
            continue
        classmap, conf = got
        masks = unet_candidate_masks(classmap)
        # A v2 classmap (ids 17-19) must never have its new
        # classes silently dropped from the census; an id
        # past the v2 list is named, not clipped.
        _names = (UNET_CLASSES_V2
                  if classmap.size and classmap.max() >= 17
                  else UNET_CLASSES)
        entry["class_px"] = {
            _names[i]: int((classmap == i).sum())
            for i in range(min(len(_names),
                               int(classmap.max()) + 1
                               if classmap.size else 0))
            if (classmap == i).any()}
        if classmap.size and classmap.max() >= len(_names):
            entry["unknown_class_ids"] = sorted(
                int(v) for v in np.unique(classmap)
                if v >= len(_names))
        entry["mean_confidence"] = round(float(conf.mean()), 4)
        entry["variants"] = {}
        for name in ("front+back", "front+back+base"):
            cand = masks[name]
            entry["variants"][name] = {
                **compare_masks(cand, visible, ownership),
                "candidate_overlap_completed_plates": {
                    k: int((cand & v).sum())
                    for k, v in completed_ownership.items()
                    if (cand & v).any()},
                "candidate_inside_all_hair_share": round(
                    float((cand & all_hair).sum()
                          / max(1, cand.sum())), 4),
            }
        entry["face_px"] = int(masks["face"].sum())
        entry["neck_px"] = int(masks["neck"].sum())
        for _v2 in ("bottomwear", "eyewear", "headwear"):
            entry[f"{_v2}_px"] = int(masks[_v2].sum())
        # Bottomwear candidate judged against the stored
        # cutout bottomwear section when one exists: the
        # skirt crop is where v1 called dark bottomwear
        # hair (cycle 5299), so agreement/steal is per-crop.
        if masks["bottomwear"].any() and "bottomwear" in ownership:
            entry["bottomwear_vs_stored"] = compare_masks(
                masks["bottomwear"], ownership["bottomwear"],
                {k: v for k, v in ownership.items()
                 if k != "bottomwear"})
        cand = masks["front+back"]
        overlay = rgb.astype(np.float32)
        for mask, colour in ((cand & visible, (255, 220, 0)),
                             (cand & ~visible, (0, 220, 0)),
                             (visible & ~cand, (255, 0, 0))):
            overlay[mask] = (0.45 * overlay[mask]
                             + 0.55 * np.array(colour))
        name = (f"{os.path.basename(os.path.normpath(result_dir))}"
                f"_unet_overlay.png")
        Image.fromarray(overlay.astype(np.uint8)).save(
            os.path.join(out_dir, name))
        Image.fromarray((cand * 255).astype(np.uint8)).save(
            os.path.join(out_dir, name.replace("overlay", "mask")))
        entry["overlay"] = name
        report["results"][os.path.basename(
            os.path.normpath(result_dir))] = entry
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


_SCENE = ("prop", "background")


def silhouette_masks(result_dir):
    """(union_all, union_cutout, problems, manifest).

    Clean known non-scene layers only: a joined/unknown piece is
    never a silhouette reference and a scene plate (background/
    prop) is not figure.  ``union_all`` includes completed
    overdraw plates; ``union_cutout`` is visible pieces only.
    """
    with open(os.path.join(result_dir, "manifest.json")) as f:
        manifest = json.load(f)
    canvas = manifest.get("canvas") or {}
    shape = (int(canvas["height"]), int(canvas["width"]))
    union_all = np.zeros(shape, bool)
    union_cutout = np.zeros(shape, bool)
    problems = []
    for layer in manifest.get("layers", []):
        name = layer.get("name")
        try:
            parsed = parse_layer_name(name)
        except Exception:
            parsed = None
        base = parsed.get("base") if isinstance(parsed, dict) else None
        if base not in CLASSES:
            problems.append(f"{name!r}: unknown section, excluded")
            continue
        if _joined(layer):
            problems.append(f"{name!r}: joined piece, excluded")
            continue
        if base in _SCENE:
            problems.append(f"{name!r}: scene plate, excluded")
            continue
        path = os.path.join(result_dir, layer.get("file", ""))
        try:
            with Image.open(path) as img:
                alpha = np.asarray(img.convert("RGBA"))[:, :, 3]
        except Exception as exc:
            problems.append(f"{name!r}: unreadable plate ({exc})")
            continue
        if alpha.shape != shape:
            problems.append(
                f"{name!r}: plate {alpha.shape} != canvas {shape}")
            continue
        mask = alpha > CLAIM_ALPHA
        union_all |= mask
        if layer.get("kind") != "completed":
            union_cutout |= mask
    return union_all, union_cutout, problems, manifest


def skytnt_prob(session, rgb, size=1024):
    """SkyTNT ISNet silhouette probability at source resolution.

    rembg ``isnet-anime`` preprocessing: squash to ``size``,
    (x/255 - ImageNet mean) / 1.0, min-max normalise the single
    output channel.  A constant output is named, never silently
    read as an empty/full figure.
    """
    h, w = rgb.shape[:2]
    resized = np.asarray(Image.fromarray(rgb).resize(
        (size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    x = ((resized - mean) / 1.0).transpose(2, 0, 1)[None]
    name = session.get_inputs()[0].name
    out = np.asarray(session.run(None, {name: x})[0],
                     dtype=np.float32)
    if out.ndim != 4 or out.shape[0] != 1 or out.shape[1] != 1:
        raise ValueError(
            f"skytnt output must be [1,1,H,W], got {out.shape}")
    pred = out[0, 0]
    if not np.isfinite(pred).all():
        raise ValueError("skytnt output contains NaN/inf values")
    lo, hi = float(pred.min()), float(pred.max())
    if hi <= lo:
        raise ValueError(
            f"skytnt output is constant ({lo}); no silhouette")
    prob = (pred - lo) / (hi - lo)
    return np.asarray(Image.fromarray(
        (prob * 255).astype(np.uint8)).resize(
            (w, h), Image.BILINEAR), dtype=np.float32) / 255.0


def _silhouette_entry(cand, reference):
    out = compare_masks(cand, reference, {})
    out["stored_silhouette_px"] = out.pop("stored_visible_hair_px")
    return out


def benchmark_skytnt(model_path, result_dirs, out_dir,
                     session=None, size=1024):
    if session is None:
        import onnxruntime as ort
        session = ort.InferenceSession(
            model_path, sess_options=frugal_session_options(ort),
            providers=["CPUExecutionProvider"])
    os.makedirs(out_dir, exist_ok=True)
    report = {"model": os.path.basename(model_path),
              "research_source": "SkyTNT/anime-segmentation ISNet "
              "isnetis.onnx (Apache-2.0), rembg isnet-anime "
              "preprocessing; research queue item 1, silhouette leg",
              "input_size": size,
              "references": "union_all = clean known non-scene "
              "layers incl. completed overdraw; union_cutout = "
              "visible cutout pieces only; joined/unknown/scene "
              "excluded and named",
              "results": {}}
    for result_dir in result_dirs:
        union_all, union_cutout, problems, manifest = \
            silhouette_masks(result_dir)
        source = manifest["source"]
        with Image.open(source) as img:
            rgb = np.asarray(img.convert("RGB"))
        t0 = time.perf_counter()
        prob = skytnt_prob(session, rgb, size=size)
        seconds = round(time.perf_counter() - t0, 3)
        cand = prob > 0.5
        entry = {"source": source,
                 "canvas": list(union_all.shape[::-1]),
                 "problems": problems, "seconds": seconds,
                 "vs_union_all": _silhouette_entry(cand, union_all),
                 "vs_union_cutout": _silhouette_entry(
                     cand, union_cutout)}
        overlay = rgb.astype(np.float32)
        for mask, colour in ((cand & union_all, (255, 220, 0)),
                             (cand & ~union_all, (0, 220, 0)),
                             (union_all & ~cand, (255, 0, 0))):
            overlay[mask] = (0.45 * overlay[mask]
                             + 0.55 * np.array(colour))
        name = (f"{os.path.basename(os.path.normpath(result_dir))}"
                f"_skytnt_overlay.png")
        Image.fromarray(overlay.astype(np.uint8)).save(
            os.path.join(out_dir, name))
        Image.fromarray((cand * 255).astype(np.uint8)).save(
            os.path.join(out_dir, name.replace("overlay", "mask")))
        entry["overlay"] = name
        report["results"][os.path.basename(
            os.path.normpath(result_dir))] = entry
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="maskbench")
    parser.add_argument("model", nargs="?")
    parser.add_argument("result_dirs", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--unet", action="store_true",
                        help="benchmark the in-repo U-Net instead "
                        "of an external hair_seg model; MODEL "
                        "is then the first result dir")
    parser.add_argument("--skytnt", action="store_true",
                        help="benchmark MODEL as the SkyTNT ISNet "
                        "silhouette against stored figure unions")
    parser.add_argument("--size", type=int, default=1024,
                        help="skytnt input size (default 1024, "
                        "the rembg isnet-anime size)")
    args = parser.parse_args(argv)
    if args.skytnt:
        if not args.model:
            parser.error("MODEL is required with --skytnt")
        report = benchmark_skytnt(args.model, args.result_dirs,
                                  args.out, size=args.size)
        for name, entry in report["results"].items():
            for ref in ("vs_union_all", "vs_union_cutout"):
                m = entry[ref]
                print(f"{name} skytnt {ref}: IoU {m['iou']} "
                      f"P {m['precision_vs_stored']} "
                      f"R {m['recall_vs_stored']} "
                      f"cand {m['candidate_px']} stored "
                      f"{m['stored_silhouette_px']} "
                      f"cand-only {m['candidate_only_px']} "
                      f"stored-only {m['stored_only_px']}")
        return 0
    if args.unet:
        dirs = ([args.model] if args.model else []) \
            + list(args.result_dirs)
        report = benchmark_unet(dirs, args.out)
        for name, entry in report["results"].items():
            if "error" in entry:
                print(f"{name} unet: {entry['error']}")
                continue
            for variant, m in entry["variants"].items():
                overlap = {k: v["px"] for k, v in
                           m["candidate_overlap"].items()}
                print(f"{name} unet {variant}: IoU {m['iou']} "
                      f"P {m['precision_vs_stored']} "
                      f"R {m['recall_vs_stored']} "
                      f"cand {m['candidate_px']} stored "
                      f"{m['stored_visible_hair_px']} "
                      f"overlap {overlap}")
        return 0
    if not args.model:
        parser.error("MODEL is required unless --unet")
    report = benchmark(args.model, args.result_dirs, args.out)
    for name, entry in report["results"].items():
        for framing, m in entry["framings"].items():
            overlap = {k: v["px"] for k, v in
                       m["candidate_overlap"].items()}
            print(f"{name} {framing}: IoU {m['iou']} "
                  f"P {m['precision_vs_stored']} "
                  f"R {m['recall_vs_stored']} "
                  f"cand {m['candidate_px']} stored "
                  f"{m['stored_visible_hair_px']} overlap {overlap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
