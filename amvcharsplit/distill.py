"""Distillation judge (queue item 6, step 1).

Queue item 6: distill the See-through parser into the
small U-Net on synthetic + licence-clean Live2D sample
renders, 19/23-class taxonomy, per-class IoU reported.
Before any teacher label is generated or any class list
changes, this judge pins the exact teacher schemas,
maps every teacher tag onto the current student classes
with a counted verdict, and censuses what the synthetic
corpus can and cannot teach.  It runs no inference,
downloads no weights and uploads nothing.

Teacher schemas verified 2026-12-22 from source
(shitagaki-lab/see-through, Apache-2.0,
common/live2d/scrap_model.py VALID_BODY_PARTS_V2/V3;
SAM body parser 24yearsold/l2d_sam_iter2, Apache-2.0
weights, 19 parts = V2).  V3 (23 tags) is the LayerDiff
layer schema.  Neither schema has arm/leg skin, sleeve
or hair-base tags: limbs ride handwear/legwear/topwear
in teacher labels, so the teacher alone cannot teach
the student's arm/leg/hair-base classes -- synthetic
ground truth stays their only source.

Crop-level defect this names (cycle 5299 benchmark,
overlays inspected): the 17-class student has no
bottomwear class, so a dark skirt has nowhere to go --
on schoolgirl it called bottomwear 1,319px + footwear
2,093px hair, on full-body leg 12,431px + bottomwear
19,178px hair.  training/synth.py folds skirt into
class 3 (topwear) and the stored corpus carries no
skirt/glasses/hands ground truth at all, so no amount
of retraining on it can fix the skirt crop.  Teacher
V2/V3 both carry bottomwear/eyewear/headwear/
handwear/legwear; those tags are exactly the student
gaps, and each needs a new student class (an NCLASS
decision this judge names, not takes) or a counted
withhold when teacher labels are ingested.

Verdicts per teacher tag, never silently dropped:
- maps: one student class takes the tag whole.
- merged: tag is coarser than student classes (V2
  hair/eyes); usable only as a union prior, never as
  per-class ground truth.
- no-student-class: teacher knows it, student cannot
  say it (bottomwear, eyewear, headwear, handwear,
  legwear, earwear, neckwear, tail, wings, objects).
Student classes no teacher tag can teach are listed
separately (arm, leg, hair base; bg is implicit).
"""

import json
import os

import numpy as np
from PIL import Image

# Exact tag order from scrap_model.py (see module doc).
TEACHER_V2 = [
    "hair", "headwear", "face", "eyes", "eyewear",
    "ears", "earwear", "nose", "mouth", "neck",
    "neckwear", "topwear", "handwear", "bottomwear",
    "legwear", "footwear", "tail", "wings", "objects",
]
TEACHER_V3 = [
    "front hair", "back hair", "headwear", "face",
    "irides", "eyebrow", "eyewhite", "eyelash",
    "eyewear", "ears", "earwear", "nose", "mouth",
    "neck", "neckwear", "topwear", "handwear",
    "bottomwear", "legwear", "footwear", "tail",
    "wings", "objects",
]

# Mirror of training/train_unet.py CLASS_NAMES (17).
STUDENT_CLASSES = [
    "bg", "back hair", "neck", "topwear", "arm", "ear",
    "face", "hair base", "front hair", "eyewhite",
    "iris", "eyelash", "eyebrow", "nose", "mouth",
    "leg", "footwear",
]

# teacher tag -> (verdict, student class or union, why)
TEACHER_MAP = {
    "hair": ("merged", ["front hair", "back hair",
                        "hair base"],
             "V2 hair is one tag; front/back/base split "
             "is student-only knowledge"),
    "front hair": ("maps", "front hair", ""),
    "back hair": ("maps", "back hair", ""),
    "face": ("maps", "face", ""),
    "eyes": ("merged", ["eyewhite", "iris", "eyelash"],
             "V2 eyes is one tag; the eye stack is "
             "student-only knowledge"),
    "irides": ("maps", "iris", ""),
    "eyebrow": ("maps", "eyebrow", ""),
    "eyewhite": ("maps", "eyewhite", ""),
    "eyelash": ("maps", "eyelash", ""),
    "ears": ("maps", "ear", ""),
    "nose": ("maps", "nose", ""),
    "mouth": ("maps", "mouth", ""),
    "neck": ("maps", "neck", ""),
    "topwear": ("maps", "topwear",
                "teacher topwear also covers sleeves; "
                "student has no sleeve class either"),
    "footwear": ("maps", "footwear", ""),
    "headwear": ("no-student-class", None,
                 "hats/ribbons ride front hair today"),
    "eyewear": ("no-student-class", None,
                "glasses are a taxonomy class with no "
                "student class and no corpus ground "
                "truth"),
    "earwear": ("no-student-class", None,
                "earrings ride ear/hair today"),
    "neckwear": ("no-student-class", None,
                 "chokers/ties ride neck/topwear today"),
    "handwear": ("no-student-class", None,
                 "gloves ride hands, itself untaught; "
                 "bare-hand skin has no teacher tag"),
    "bottomwear": ("no-student-class", None,
                   "skirt folds into topwear class 3 in "
                   "synth; dark skirts get called hair "
                   "(cycle 5299)"),
    "legwear": ("no-student-class", None,
                "hosiery/socks ride leg/footwear today"),
    "tail": ("no-student-class", None, "no student class"),
    "wings": ("no-student-class", None, "no student class"),
    "objects": ("no-student-class", None,
                "props are scene, not a student class"),
}

# Student classes no teacher tag maps to (bg implicit).
UNTEACHABLE_BY_TEACHER = ["arm", "leg", "hair base"]

# Student-v2 class list (queue item 6 step 2): append-only
# over the 17 v1 classes, so every v1 id keeps its meaning.
# The three additions are the teacher tags whose absence
# does measured crop damage -- bottomwear (dark skirt
# called hair, cycle 5299), eyewear (glasses fused into
# face/hair), headwear (hats ride front hair).  Remaining
# no-student-class tags (earwear/neckwear/handwear/
# legwear/tail/wings/objects) stay counted withholds:
# handwear/legwear ride hands/legs whose own classes are
# still unsettled (B2 hands verdict pending), the rest
# are rare/scene.  training/synth.py renders ground truth
# for all three under class_schema="v2"; train_unet
# train_unet grows the 20-class head only behind --classes 20
# (step 3), with corpus + checkpoint guards; default stays 17.
STUDENT_V2_CLASSES = STUDENT_CLASSES + [
    "bottomwear", "eyewear", "headwear"]

_V2_MAP_OVERRIDES = {
    "bottomwear": ("maps", "bottomwear", "student-v2 class 17"),
    "eyewear": ("maps", "eyewear", "student-v2 class 18"),
    "headwear": ("maps", "headwear", "student-v2 class 19"),
}


# Pixels a teacher label cannot honestly assign to a
# student class carry this id in a distilled classmap
# (queue item 6 step 9).  It is never a class: training
# must exclude it from the loss (ignore_index) and from
# every census/IoU denominator.  The alternative -- bg --
# would teach the student that handwear/legwear skin,
# merged V2 hair/eyes and the unteachable arm/leg/
# hair-base px are background, which is exactly the
# dark-skirt-called-hair class of defect (cycle 5299)
# moved one step earlier.
IGNORE_ID = 255


def teacher_to_student(masks, schema="v3", student="v2",
                       order=None, foreground=None):
    """Convert teacher tag masks to a student classmap.

    masks: {teacher tag: 2D array, nonzero = claimed}.
    Visible parser masks (See-through SAM, V2) are
    disjoint; inpainted layer masks (LayerDiff, V3)
    overlap wherever a hidden part was completed, so
    overlap needs a verdict, never last-write-wins by
    dict order:

    - order=None: a px claimed by two different verdicts
      (two mapped classes, or mapped + withheld/merged)
      is IGNORE_ID, counted overlap-conflict.  Same-class
      claims (ears l/r style duplicates are one tag, so
      this is two tags mapping to one class) agree.
    - order=[tags back-to-front]: the frontmost claim
      wins, occluded px counted per tag.  A withheld or
      merged tag in front still yields IGNORE_ID -- the
      visible px is that tag, not the class behind it.

    Merged and no-student-class tags yield IGNORE_ID,
    counted by verdict.  Px claimed by no tag are bg,
    unless foreground (2D nonzero = figure) marks them:
    unclaimed foreground is IGNORE_ID, counted -- that
    is where arm/leg/hair-base skin lands, since no
    teacher tag can teach those classes.  Unknown tags,
    tags outside the named schema, shape mismatches and
    an order naming absent/duplicate tags raise; nothing
    is clipped or dropped silently.

    Returns (classmap uint8, report dict).  Writes
    nothing; the caller decides where a distilled sample
    may live (licence-clean renders only, queue item 6).
    """
    if schema not in ("v2", "v3"):
        raise ValueError(f"unknown teacher schema {schema!r}")
    if not masks:
        raise ValueError("no teacher masks given")
    rep = mapping_report(schema, student)
    verdict = {r["tag"]: r for r in rep["rows"]}
    classes = (STUDENT_V2_CLASSES if student == "v2"
               else STUDENT_CLASSES)
    shape = None
    claims = {}
    for tag, arr in masks.items():
        if tag not in verdict:
            raise ValueError(
                f"teacher tag {tag!r} not in schema {schema}")
        a = np.asarray(arr)
        if a.ndim != 2:
            raise ValueError(f"mask {tag!r} is {a.ndim}D, not 2D")
        if shape is None:
            shape = a.shape
        elif a.shape != shape:
            raise ValueError(
                f"mask {tag!r} shape {a.shape} != {shape}")
        claims[tag] = a != 0
    if foreground is not None:
        fg = np.asarray(foreground)
        if fg.shape != shape:
            raise ValueError(
                f"foreground shape {fg.shape} != {shape}")
        fg = fg != 0
    else:
        fg = None
    if order is not None:
        if len(set(order)) != len(order):
            raise ValueError("order names a tag twice")
        absent = [t for t in order if t not in claims]
        if absent:
            raise ValueError(
                f"order names absent tags: {absent}")
        missing = [t for t in claims if t not in order]
        if missing:
            raise ValueError(
                f"order omits claimed tags: {missing}")

    # Per-px winning claim: with an order, frontmost;
    # without, only an uncontested claim wins.
    cmap = np.zeros(shape, dtype=np.uint8)
    ignore_reason = {}
    tag_rows = {}
    if order is not None:
        winner = np.full(shape, -1, dtype=np.int64)
        for idx, tag in enumerate(order):
            winner[claims[tag]] = idx
        for idx, tag in enumerate(order):
            won = winner == idx
            tag_rows[tag] = {
                "verdict": verdict[tag]["verdict"],
                "student": verdict[tag]["student"],
                "claimed_px": int(claims[tag].sum()),
                "won_px": int(won.sum()),
                "occluded_px": int(
                    (claims[tag] & ~won).sum())}
            v = verdict[tag]["verdict"]
            if v == "maps":
                cmap[won] = classes.index(
                    verdict[tag]["student"])
            elif won.any():
                cmap[won] = IGNORE_ID
                ignore_reason[v] = ignore_reason.get(v, 0) \
                    + int(won.sum())
        claimed_any = winner >= 0
    else:
        # Claim key per px: student id for maps, -2/-3
        # for merged/no-student-class; two different keys
        # on one px = conflict (incl. merged vs withheld:
        # which reason owns the px would be dict order).
        key = np.full(shape, -1, dtype=np.int64)
        conflict = np.zeros(shape, dtype=bool)
        codes = {"merged": -2, "no-student-class": -3}
        for tag, m in claims.items():
            v = verdict[tag]["verdict"]
            k = classes.index(verdict[tag]["student"]) \
                if v == "maps" else codes[v]
            conflict |= m & (key != -1) & (key != k)
            key = np.where(m & (key == -1), k, key)
        claimed_any = key != -1
        for tag, m in claims.items():
            v = verdict[tag]["verdict"]
            if v == "maps":
                cid = classes.index(verdict[tag]["student"])
                won = m & (key == cid) & ~conflict
                cmap[won] = cid
            else:
                won = m & (key == codes[v]) & ~conflict
            tag_rows[tag] = {
                "verdict": v,
                "student": verdict[tag]["student"],
                "claimed_px": int(m.sum()),
                "won_px": int(won.sum()),
                "occluded_px": int((m & conflict).sum())}
        # Ignore reasons counted per px once, however many
        # same-verdict tags claimed it.
        for v, code in codes.items():
            px = (key == code) & ~conflict
            if px.any():
                cmap[px] = IGNORE_ID
                ignore_reason[v] = int(px.sum())
        if conflict.any():
            cmap[conflict] = IGNORE_ID
            ignore_reason["overlap-conflict"] = int(
                conflict.sum())
    if fg is not None:
        unclaimed = fg & ~claimed_any
        if unclaimed.any():
            cmap[unclaimed] = IGNORE_ID
            ignore_reason["unclaimed-foreground"] = int(
                unclaimed.sum())
    report = {
        "schema": schema, "student": student,
        "shape": list(shape),
        "tags": tag_rows,
        "labelled_px": int(
            ((cmap != 0) & (cmap != IGNORE_ID)).sum()),
        "bg_px": int((cmap == 0).sum()),
        "ignore_px": int((cmap == IGNORE_ID).sum()),
        "ignore_reasons": ignore_reason,
    }
    return cmap, report


# Licence verdicts for distilled training renders (queue
# item 6 step 10, research scan 2026-12-22).  A distilled
# sample is training data derived from someone's artwork:
# its provenance must be recorded at write time, not
# reconstructed later.  Live2D Cubism sample data splits
# three ways -- original characters (general/small-scale
# users may publish derivative works commercial or not,
# with the Live2D copyright notice and per-character
# restrictions, e.g. some designs may not be changed),
# collaboration and externally licensed characters (their
# own terms).  None of that grants redistribution of the
# sample material itself, so a Live2D-derived sample is
# local-training-only and must carry its notice.  Unknown,
# non-commercial, no-derivatives and copyleft licences are
# refused outright: a sample whose terms cannot support a
# shipped student must never enter the corpus silently.
DISTILL_LICENCES = {
    "cc0": "public-domain dedication; no notice required",
    "mit": "permissive; keep copyright notice in meta",
    "apache-2.0": "permissive; keep notice in meta",
    "cc-by": "attribution required; notice in meta",
    "live2d-original-general":
        "Live2D original character, general/small-scale "
        "user terms; copyright notice required, "
        "per-character restrictions apply, sample "
        "material itself is not redistributable -- "
        "local training only",
    "own-work": "John's own artwork/render",
    "synthetic": "generated in-repo (synth.py)",
}
_NOTICE_REQUIRED = {"mit", "apache-2.0", "cc-by",
                    "live2d-original-general"}


def write_distilled_sample(out_dir, composite, masks,
                           provenance, schema="v3",
                           student="v2", order=None,
                           foreground=None):
    """Write one distilled corpus sample, licence-guarded.

    composite: RGBA array (the render).  masks: teacher
    tag masks as in teacher_to_student.  provenance:
    {source, licence, notice?} -- source names where the
    render came from, licence must be a DISTILL_LICENCES
    key, notice is required for attribution licences.
    Foreground defaults to composite alpha > 30; an
    all-opaque composite has no figure silhouette, so
    unclaimed arm/leg px would be taught as bg -- that
    raises unless foreground is passed explicitly.

    Writes composite.png + classmap.png + meta.json
    (provenance, conversion report) in train_unet sample
    layout.  Refuses, writing nothing: unknown/missing
    licence or source, missing required notice, existing
    non-empty out_dir, shape mismatch, zero labelled px.
    Returns the meta dict.
    """
    prov = dict(provenance or {})
    licence = prov.get("licence")
    if licence not in DISTILL_LICENCES:
        raise ValueError(
            f"distilled sample licence {licence!r} not in "
            f"{sorted(DISTILL_LICENCES)}: unknown/NC/ND/"
            "copyleft terms cannot support a shipped "
            "student, sample refused")
    if not str(prov.get("source") or "").strip():
        raise ValueError(
            "distilled sample provenance has no source: "
            "where the render came from must be recorded")
    if licence in _NOTICE_REQUIRED and not str(
            prov.get("notice") or "").strip():
        raise ValueError(
            f"licence {licence} requires a copyright/"
            "attribution notice in provenance")
    comp = np.asarray(composite)
    if comp.ndim != 3 or comp.shape[2] != 4:
        raise ValueError(
            f"composite shape {comp.shape} is not RGBA")
    if foreground is None:
        alpha = comp[:, :, 3]
        if (alpha > 30).all():
            raise ValueError(
                "composite is all-opaque: no figure "
                "silhouette, unclaimed arm/leg px would "
                "be taught as bg -- pass foreground")
        foreground = alpha > 30
    cmap, report = teacher_to_student(
        masks, schema=schema, student=student, order=order,
        foreground=foreground)
    if cmap.shape != comp.shape[:2]:
        raise ValueError(
            f"classmap shape {cmap.shape} != composite "
            f"{comp.shape[:2]}")
    if report["labelled_px"] == 0:
        raise ValueError(
            "distilled sample has zero labelled px: it "
            "teaches nothing, refused")
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise ValueError(
            f"{out_dir} exists and is not empty: refusing "
            "to overwrite a corpus sample")
    meta = {"kind": "distilled", "schema": schema,
            "student": student, "provenance": prov,
            "licence_terms": DISTILL_LICENCES[licence],
            "conversion": report}
    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(comp.astype(np.uint8), "RGBA").save(
        os.path.join(out_dir, "composite.png"))
    Image.fromarray(cmap).save(
        os.path.join(out_dir, "classmap.png"))
    with open(os.path.join(out_dir, "meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def mapping_report(schema="v3", student="v1"):
    """Verdict census for one teacher schema.

    student="v2" judges against STUDENT_V2_CLASSES:
    bottomwear/eyewear/headwear flip from
    no-student-class to maps; every other verdict is
    unchanged (append-only classes cannot unmap a tag).
    """
    if student not in ("v1", "v2"):
        raise ValueError(f"unknown student schema {student!r}")
    tags = TEACHER_V2 if schema == "v2" else TEACHER_V3
    rows = []
    counts = {"maps": 0, "merged": 0, "no-student-class": 0}
    for tag in tags:
        verdict, target, why = TEACHER_MAP[tag]
        if student == "v2" and tag in _V2_MAP_OVERRIDES:
            verdict, target, why = _V2_MAP_OVERRIDES[tag]
        counts[verdict] += 1
        rows.append({"tag": tag, "verdict": verdict,
                     "student": target, "why": why})
    return {"schema": schema, "student": student,
            "student_classes": len(
                STUDENT_V2_CLASSES if student == "v2"
                else STUDENT_CLASSES),
            "tags": len(tags),
            "counts": counts, "rows": rows,
            "unteachable_by_teacher":
                list(UNTEACHABLE_BY_TEACHER)}


def per_class_iou(pred, gt, class_names=STUDENT_CLASSES):
    """Per-class IoU/precision/recall for two classmaps.

    A class absent from both maps reports iou None --
    never 1.0; absent-class agreement is not evidence
    (the recorded-absence trap).  Shape mismatch or an
    out-of-range id raises, it is never clipped away.
    IGNORE_ID px in gt (teacher could not label them,
    step 9) are excluded from every denominator and
    counted as ignored_px; a prediction there is
    neither right nor wrong.  IGNORE_ID in pred raises:
    an argmax never emits it, so it is a bug upstream.
    """
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    if pred.shape != gt.shape:
        raise ValueError(
            f"shape mismatch {pred.shape} vs {gt.shape}")
    if pred.size and (pred.min() < 0 or
                      pred.max() >= len(class_names)):
        raise ValueError(
            f"pred class id out of range "
            f"[{pred.min()}, {pred.max()}] for "
            f"{len(class_names)} classes")
    labelled = gt != IGNORE_ID
    if gt.size and labelled.any() and (
            gt[labelled].min() < 0 or
            gt[labelled].max() >= len(class_names)):
        raise ValueError(
            f"gt class id out of range for "
            f"{len(class_names)} classes (only "
            f"{IGNORE_ID} may exceed them)")
    rows = {}
    for cid, cname in enumerate(class_names):
        p = (pred == cid) & labelled
        g = gt == cid
        tp = int((p & g).sum())
        fp = int((p & ~g).sum())
        fn = int((~p & g).sum())
        union = tp + fp + fn
        rows[cname] = {
            "iou": (tp / union) if union else None,
            "precision": (tp / (tp + fp)) if tp + fp else None,
            "recall": (tp / (tp + fn)) if tp + fn else None,
            "support_px": int(g.sum()),
            "pred_px": int(p.sum()),
        }
    scored = [r["iou"] for r in rows.values()
              if r["iou"] is not None]
    return {"classes": rows,
            "mean_iou_present":
                (sum(scored) / len(scored)) if scored else None,
            "classes_present": len(scored),
            "ignored_px": int((~labelled).sum())}


# Promotion gate tolerances (queue item 6 step 8).  A v2
# candidate may replace the shipped v1 model only if the
# new classes actually fire and shared classes do not
# regress beyond noise on the regression splits.  Mean
# tolerance 0.02 mirrors the INT8 adoption evidence
# (mIoU delta -0.013 inside val-sample noise, cycle 38);
# a single shared class dropping >0.10 is a named crop
# regression (e.g. neck collapsing) even if the mean holds.
PROMOTION_MEAN_TOL = 0.02
PROMOTION_CLASS_TOL = 0.10
NEW_V2_CLASSES = ["bottomwear", "eyewear", "headwear"]


def promotion_judge(candidate, baseline):
    """Eligible/withhold verdict for a student-v2 scorecard.

    candidate/baseline are train_unet scorecard dicts
    (candidate: --classes 20 with evals val_v2 primary +
    val/val_fb regression; baseline: shipped round4,
    legacy per_class/per_class_fb fields).  Withholds,
    each named, when: candidate is not a 20-class run;
    a required eval split is missing; bottomwear/
    eyewear/headwear IoU on val_v2 is missing or zero
    (the class never fires -- a dark skirt would still
    be called hair, cycle 5299); neck IoU is missing or
    zero on val_v2/val_fb (neck absent at inference is
    the defect the measured weights target); or shared
    classes regress past tolerance vs baseline on val
    or val_fb.  "eligible" means the shipped-model
    export may proceed -- synthetic IoU alone is not art
    proof, a fresh split + crop inspection still judges
    the result.  Nothing is written.
    """
    reasons = []
    if candidate.get("classes") != 20:
        reasons.append(
            f"candidate classes={candidate.get('classes')!r}, "
            "not a student-v2 (20) run")
    evals = candidate.get("evals") or {}
    for split in ("val_v2", "val", "val_fb"):
        if split not in evals:
            reasons.append(f"missing eval split {split}: "
                           "unscored, cannot promote")
    primary = (evals.get("val_v2") or {}).get(
        "per_class") or {}
    new_iou = {}
    for cname in NEW_V2_CLASSES:
        iou = primary.get(cname)
        new_iou[cname] = iou
        if not iou:
            reasons.append(
                f"{cname} IoU on val_v2 is {iou!r}: class "
                "never fires, its crop defect is unfixed")
    for split in ("val_v2", "val_fb"):
        per = (evals.get(split) or {}).get("per_class") or {}
        if split in evals and not per.get("neck"):
            reasons.append(
                f"neck IoU on {split} is "
                f"{per.get('neck')!r}: neck still absent")
    regression = {}
    for split, base_key in (("val", "per_class"),
                            ("val_fb", "per_class_fb")):
        base = baseline.get(base_key) or {}
        cand = (evals.get(split) or {}).get(
            "per_class") or {}
        if split not in evals:
            continue
        if not base:
            reasons.append(
                f"baseline has no {base_key}: {split} "
                "regression unjudgeable")
            continue
        deltas = {c: cand[c] - base[c] for c in base
                  if c in cand}
        missing = [c for c in base if c not in cand]
        if missing:
            reasons.append(
                f"{split}: shared classes unscored in "
                f"candidate: {', '.join(sorted(missing))}")
        if not deltas:
            continue
        mean_delta = sum(deltas.values()) / len(deltas)
        worst = min(deltas, key=deltas.get)
        regression[split] = {
            "mean_delta": mean_delta,
            "worst_class": worst,
            "worst_delta": deltas[worst],
            "classes_compared": len(deltas)}
        if mean_delta < -PROMOTION_MEAN_TOL:
            reasons.append(
                f"{split} shared-class mean IoU delta "
                f"{mean_delta:+.3f} past -"
                f"{PROMOTION_MEAN_TOL} tolerance")
        if deltas[worst] < -PROMOTION_CLASS_TOL:
            reasons.append(
                f"{split} {worst} IoU delta "
                f"{deltas[worst]:+.3f} past -"
                f"{PROMOTION_CLASS_TOL} tolerance")
    return {"verdict": "withhold" if reasons else "eligible",
            "reasons": reasons,
            "new_class_iou_val_v2": new_iou,
            "regression": regression}


def census_classmaps(sample_dirs,
                     class_names=STUDENT_CLASSES):
    """Aggregate class px over synthetic sample dirs.

    Each dir must hold classmap.png; a missing file is
    counted, never skipped silently.  Classes with zero
    px across the census are named -- the student cannot
    learn what the corpus never shows.  IGNORE_ID px
    (distilled samples, step 9) are counted separately
    as ignore_px and excluded from class totals/shares:
    unlabelled px are not bg evidence.
    """
    totals = {c: 0 for c in class_names}
    present_in = {c: 0 for c in class_names}
    missing = []
    samples = 0
    ignore_px = 0
    for sdir in sample_dirs:
        path = os.path.join(sdir, "classmap.png")
        if not os.path.isfile(path):
            missing.append(sdir)
            continue
        arr = np.asarray(Image.open(path))
        labelled = arr != IGNORE_ID
        if arr.size and labelled.any() and (
                arr[labelled].max() >= len(class_names)):
            raise ValueError(
                f"{path}: class id {arr[labelled].max()} "
                f"out of range for {len(class_names)} "
                "classes")
        ignore_px += int((~labelled).sum())
        samples += 1
        for cid, cname in enumerate(class_names):
            n = int((arr == cid).sum())
            totals[cname] += n
            if n:
                present_in[cname] += 1
    total_px = sum(totals.values())
    return {
        "samples": samples,
        "missing_classmap": missing,
        "total_px": total_px,
        "ignore_px": ignore_px,
        "classes": {
            c: {"px": totals[c],
                "share": (totals[c] / total_px)
                if total_px else None,
                "present_in_samples": present_in[c]}
            for c in class_names},
        "absent_classes": [c for c in class_names
                           if totals[c] == 0],
    }


def judge_distill(data_root, out_dir):
    """Mapping verdicts + corpus census over data_root.

    data_root holds split dirs (train/val/...) of sample
    dirs.  Writes distill.json under out_dir; the corpus
    is only read.
    """
    splits = {}
    if os.path.isdir(data_root):
        for name in sorted(os.listdir(data_root)):
            sdir = os.path.join(data_root, name)
            if not os.path.isdir(sdir):
                continue
            samples = [os.path.join(sdir, s)
                       for s in sorted(os.listdir(sdir))
                       if os.path.isdir(
                           os.path.join(sdir, s))]
            if samples:
                splits[name] = census_classmaps(samples)
    report = {
        "teacher_v2": mapping_report("v2"),
        "teacher_v3": mapping_report("v3"),
        "teacher_v3_student_v2": mapping_report("v3", "v2"),
        "student_classes": list(STUDENT_CLASSES),
        "student_v2_classes": list(STUDENT_V2_CLASSES),
        "corpus": splits,
        "problem": None if splits else
        f"no sample splits under {data_root}",
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "distill.json"),
              "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    return report


def format_report(report):
    lines = []
    for key in ("teacher_v2", "teacher_v3",
                "teacher_v3_student_v2"):
        m = report[key]
        c = m["counts"]
        lines.append(
            f"{key}: {m['tags']} tags, maps {c['maps']}, "
            f"merged {c['merged']}, no-student-class "
            f"{c['no-student-class']}")
        for row in m["rows"]:
            if row["verdict"] != "maps":
                lines.append(
                    f"  {row['tag']}: {row['verdict']} -- "
                    f"{row['why']}")
    lines.append(
        "unteachable by teacher: "
        + ", ".join(report["teacher_v3"]
                    ["unteachable_by_teacher"]))
    for name, cen in report["corpus"].items():
        absent = ", ".join(cen["absent_classes"]) or "none"
        lines.append(
            f"corpus {name}: {cen['samples']} samples, "
            f"absent classes: {absent}")
    if report["problem"]:
        lines.append(f"problem: {report['problem']}")
    return "\n".join(lines)
