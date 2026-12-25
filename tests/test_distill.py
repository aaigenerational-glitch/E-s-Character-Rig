"""Queue item 6 step 1: distillation judge.

Fixtures replicate the measured defect pattern: the
17-class student has no bottomwear class, so skirt px
fold into topwear in synth classmaps and a dark skirt
is called hair at inference (cycle 5299: schoolgirl
bottomwear 1,319px stolen by hair).  The teacher
schemas (See-through V2 19 tags / V3 23 tags, verified
from scrap_model.py 2026-12-22) both carry bottomwear
-- the mapping judge must name it no-student-class,
never drop it, and per-class IoU must report an absent
class as None, never 1.0.
"""
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit.distill import (IGNORE_ID, STUDENT_CLASSES,
                                  STUDENT_V2_CLASSES, TEACHER_V2,
                                  TEACHER_V3, census_classmaps,
                                  format_report, judge_distill,
                                  mapping_report, per_class_iou,
                                  promotion_judge,
                                  teacher_to_student,
                                  write_distilled_sample)


def test_teacher_schemas_exact_and_mapped():
    assert len(TEACHER_V2) == 19
    assert len(TEACHER_V3) == 23
    assert len(STUDENT_CLASSES) == 17
    for schema in ("v2", "v3"):
        rep = mapping_report(schema)
        assert sum(rep["counts"].values()) == rep["tags"]
        by_tag = {r["tag"]: r for r in rep["rows"]}
        # The skirt defect: teacher knows bottomwear,
        # student cannot say it.
        assert by_tag["bottomwear"]["verdict"] == \
            "no-student-class"
        assert by_tag["eyewear"]["verdict"] == \
            "no-student-class"
    v2 = {r["tag"]: r for r in mapping_report("v2")["rows"]}
    assert v2["hair"]["verdict"] == "merged"
    assert v2["eyes"]["verdict"] == "merged"
    v3 = {r["tag"]: r for r in mapping_report("v3")["rows"]}
    assert v3["front hair"]["student"] == "front hair"
    assert v3["irides"]["student"] == "iris"
    # No teacher tag teaches limb skin or the hair base.
    assert mapping_report("v3")["unteachable_by_teacher"] == \
        ["arm", "leg", "hair base"]


def test_per_class_iou_absent_is_none_not_perfect():
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[2:6, 2:6] = 3          # topwear block (skirt folded in)
    pred = gt.copy()
    pred[4:6, 2:6] = 8        # dark skirt half called hair
    rep = per_class_iou(pred, gt)
    assert rep["classes"]["topwear"]["iou"] == \
        pytest.approx(8 / 16)
    assert rep["classes"]["front hair"]["recall"] is None
    assert rep["classes"]["front hair"]["iou"] == 0.0
    # bottomwear is not a student class at all; an absent
    # student class (neck) must not score a fake 1.0.
    assert rep["classes"]["neck"]["iou"] is None
    assert rep["classes_present"] == 3  # bg, topwear, hair
    with pytest.raises(ValueError):
        per_class_iou(pred, gt[:5])
    bad = gt.copy()
    bad[0, 0] = 17
    with pytest.raises(ValueError):
        per_class_iou(bad, gt)


def test_census_names_absent_and_missing(tmp_path):
    for name, fill in (("s1", 3), ("s2", 8)):
        d = tmp_path / name
        d.mkdir()
        arr = np.zeros((8, 8), dtype=np.uint8)
        arr[2:6, 2:6] = fill
        Image.fromarray(arr).save(d / "classmap.png")
    (tmp_path / "s3").mkdir()  # no classmap: counted
    cen = census_classmaps(
        [str(tmp_path / s) for s in ("s1", "s2", "s3")])
    assert cen["samples"] == 2
    assert len(cen["missing_classmap"]) == 1
    assert cen["classes"]["topwear"]["px"] == 16
    assert cen["classes"]["front hair"][
        "present_in_samples"] == 1
    assert "neck" in cen["absent_classes"]
    assert "bg" not in cen["absent_classes"]


def test_judge_distill_writes_report(tmp_path):
    split = tmp_path / "data" / "val"
    sample = split / "val_1"
    sample.mkdir(parents=True)
    Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(
        sample / "classmap.png")
    out = tmp_path / "out"
    rep = judge_distill(str(tmp_path / "data"), str(out))
    assert rep["problem"] is None
    assert (out / "distill.json").is_file()
    text = format_report(rep)
    assert "bottomwear: no-student-class" in text
    assert "corpus val: 1 samples" in text
    empty = judge_distill(str(tmp_path / "nope"),
                          str(tmp_path / "out2"))
    assert empty["problem"] is not None


def test_student_v2_append_only_and_maps_gaps():
    # Step 2: v2 appends bottomwear/eyewear/headwear --
    # every v1 id keeps its meaning, the three measured
    # crop-damage gaps flip to maps, the rest stay counted
    # withholds (handwear/legwear ride unsettled hands/legs).
    assert STUDENT_V2_CLASSES[:17] == STUDENT_CLASSES
    assert STUDENT_V2_CLASSES[17:] == [
        "bottomwear", "eyewear", "headwear"]
    rep = mapping_report("v3", student="v2")
    assert rep["counts"] == {"maps": 16, "merged": 0,
                             "no-student-class": 7}
    by_tag = {r["tag"]: r for r in rep["rows"]}
    for tag in ("bottomwear", "eyewear", "headwear"):
        assert by_tag[tag]["verdict"] == "maps"
        assert by_tag[tag]["student"] == tag
    for tag in ("handwear", "legwear", "neckwear"):
        assert by_tag[tag]["verdict"] == "no-student-class"
    rep2 = mapping_report("v2", student="v2")
    assert rep2["counts"] == {"maps": 10, "merged": 2,
                              "no-student-class": 7}
    with pytest.raises(ValueError):
        mapping_report("v3", student="v9")


def test_per_class_iou_v2_bottomwear_scored():
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[2:6, 2:6] = 17         # bottomwear block
    pred = gt.copy()
    pred[4:6, 2:6] = 8        # dark skirt half called hair
    rep = per_class_iou(pred, gt,
                        class_names=STUDENT_V2_CLASSES)
    assert rep["classes"]["bottomwear"]["iou"] == \
        pytest.approx(8 / 16)
    assert rep["classes"]["eyewear"]["iou"] is None


def _scorecards():
    base_per = {"back hair": 0.95, "neck": 0.73,
                "topwear": 0.98, "face": 0.94}
    base_fb = {"back hair": 0.92, "neck": 0.39,
               "topwear": 0.88, "leg": 0.65}
    baseline = {"tag": "round4", "per_class": base_per,
                "per_class_fb": base_fb}
    primary = dict(base_per, bottomwear=0.81, eyewear=0.62,
                   headwear=0.70)
    candidate = {
        "tag": "student_v2", "classes": 20,
        "evals": {
            "val_v2": {"miou": 0.8, "per_class": primary},
            "val": {"miou": 0.9,
                    "per_class": dict(base_per)},
            "val_fb": {"miou": 0.7,
                       "per_class": dict(base_fb)}}}
    return candidate, baseline


def test_promotion_judge_eligible():
    # Step 8: new classes fire, neck present, no shared
    # regression vs shipped baseline -> eligible.
    cand, base = _scorecards()
    rep = promotion_judge(cand, base)
    assert rep["verdict"] == "eligible", rep
    assert rep["reasons"] == []
    assert rep["new_class_iou_val_v2"]["bottomwear"] == 0.81
    assert rep["regression"]["val"]["mean_delta"] == 0.0


def test_promotion_judge_withholds():
    cand, base = _scorecards()
    # Dark skirt still called hair: bottomwear never fires.
    cand["evals"]["val_v2"]["per_class"]["bottomwear"] = 0.0
    # Neck collapse on the fullbody regression split.
    cand["evals"]["val_fb"]["per_class"]["neck"] = 0.10
    rep = promotion_judge(cand, base)
    assert rep["verdict"] == "withhold"
    text = "; ".join(rep["reasons"])
    assert "bottomwear" in text and "neck" in text, text
    # Unscored candidate (no regression splits) and a v1
    # scorecard can never promote over the shipped model.
    bare = {"classes": 20, "evals": {}}
    assert promotion_judge(bare, base)["verdict"] == "withhold"
    v1 = dict(cand, classes=17)
    assert promotion_judge(v1, base)["verdict"] == "withhold"


def _mask(shape, rows, cols):
    m = np.zeros(shape, dtype=np.uint8)
    m[rows[0]:rows[1], cols[0]:cols[1]] = 255
    return m


def test_teacher_to_student_withheld_never_bg():
    # Step 9: the defect pattern -- teacher knows
    # bottomwear/handwear, student-v2 can say bottomwear
    # but not handwear, and arm skin has no teacher tag.
    # Naive conversion would label handwear + arm px bg
    # and teach the student skin is background.
    shape = (10, 10)
    masks = {
        "topwear": _mask(shape, (0, 4), (0, 6)),
        "bottomwear": _mask(shape, (4, 7), (0, 6)),
        "handwear": _mask(shape, (0, 3), (6, 9)),
    }
    fg = _mask(shape, (0, 7), (0, 10))  # arm strip cols 9-10
    cmap, rep = teacher_to_student(masks, foreground=fg)
    assert (cmap[0:4, 0:6] == 3).all()        # topwear
    assert (cmap[4:7, 0:6] == 17).all()       # bottomwear
    assert (cmap[0:3, 6:9] == IGNORE_ID).all()  # handwear
    assert (cmap[0:7, 9:10] == IGNORE_ID).all()  # arm fg
    assert (cmap[7:, :] == 0).all()           # true bg
    assert rep["ignore_reasons"]["no-student-class"] == 9
    assert rep["ignore_reasons"]["unclaimed-foreground"] == \
        7 + 4 * 3  # arm strip + unclaimed fg beside handwear
    assert rep["ignore_px"] == sum(rep["ignore_reasons"].values())
    # V2 merged hair/eyes likewise ignore, never a guess
    # at front/back/base or the eye stack.
    cmap2, rep2 = teacher_to_student(
        {"hair": _mask(shape, (0, 5), (0, 5)),
         "face": _mask(shape, (5, 8), (0, 5))}, schema="v2")
    assert (cmap2[0:5, 0:5] == IGNORE_ID).all()
    assert (cmap2[5:8, 0:5] == 6).all()
    assert rep2["ignore_reasons"] == {"merged": 25}


def test_teacher_to_student_overlap_needs_order():
    # Inpainted teacher layers overlap: front hair over
    # face.  Without a drawing order the overlap is a
    # counted conflict, never dict-order last-write-wins;
    # with one, frontmost wins and occlusion is counted.
    shape = (10, 10)
    masks = {"face": _mask(shape, (0, 8), (0, 8)),
             "front hair": _mask(shape, (0, 3), (0, 8))}
    cmap, rep = teacher_to_student(masks)
    assert (cmap[0:3, 0:8] == IGNORE_ID).all()
    assert (cmap[3:8, 0:8] == 6).all()
    assert rep["ignore_reasons"] == {"overlap-conflict": 24}
    cmap, rep = teacher_to_student(
        masks, order=["face", "front hair"])
    assert (cmap[0:3, 0:8] == 8).all()   # front hair wins
    assert (cmap[3:8, 0:8] == 6).all()
    assert rep["tags"]["face"]["occluded_px"] == 24
    assert rep["ignore_px"] == 0
    # A withheld tag in front still hides the class
    # behind it: visible px are handwear, not topwear.
    masks2 = {"topwear": _mask(shape, (0, 6), (0, 6)),
              "handwear": _mask(shape, (0, 3), (0, 6))}
    cmap, rep = teacher_to_student(
        masks2, order=["topwear", "handwear"])
    assert (cmap[0:3, 0:6] == IGNORE_ID).all()
    assert rep["ignore_reasons"] == {"no-student-class": 18}
    for bad, kw in (
            ({"sleeve": _mask(shape, (0, 2), (0, 2))}, {}),
            ({"front hair": _mask(shape, (0, 2), (0, 2))},
             {"schema": "v2"}),
            (masks, {"order": ["face"]}),
            (masks, {"order": ["face", "face"]}),
            ({}, {})):
        with pytest.raises(ValueError):
            teacher_to_student(bad, **kw)
    with pytest.raises(ValueError):
        teacher_to_student(
            {"face": _mask(shape, (0, 2), (0, 2)),
             "nose": _mask((5, 5), (0, 2), (0, 2))})


def test_ignore_excluded_from_iou_and_census(tmp_path):
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[0:5, 0:5] = 17
    gt[0:5, 5:10] = IGNORE_ID   # handwear/arm territory
    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[0:5, 0:5] = 17
    pred[0:5, 5:10] = 8        # guess on ignored px: free
    rep = per_class_iou(pred, gt, class_names=STUDENT_V2_CLASSES)
    assert rep["classes"]["bottomwear"]["iou"] == 1.0
    assert rep["classes"]["front hair"]["iou"] is None
    assert rep["ignored_px"] == 25
    bad = pred.copy()
    bad[9, 9] = IGNORE_ID
    with pytest.raises(ValueError):
        per_class_iou(bad, gt, class_names=STUDENT_V2_CLASSES)
    d = tmp_path / "s1"
    d.mkdir()
    Image.fromarray(gt).save(d / "classmap.png")
    cen = census_classmaps([str(d)],
                           class_names=STUDENT_V2_CLASSES)
    assert cen["ignore_px"] == 25
    assert cen["classes"]["bottomwear"]["px"] == 25
    assert cen["classes"]["bg"]["px"] == 50
    assert cen["total_px"] == 75  # ignore not in shares


def _render(shape=(10, 10)):
    comp = np.zeros(shape + (4,), dtype=np.uint8)
    comp[0:8, 0:6] = (200, 90, 110, 255)   # figure
    return comp


def test_write_distilled_sample_licence_guarded(tmp_path):
    # Step 10: a distilled sample is training data derived
    # from someone's artwork.  Unknown/NC terms, a missing
    # source, or a missing attribution notice must refuse
    # before anything is written -- provenance recorded at
    # write time, never reconstructed later.
    masks = {"topwear": _mask((10, 10), (0, 4), (0, 6)),
             "bottomwear": _mask((10, 10), (4, 7), (0, 6))}
    for prov in ({}, {"source": "x"},
                 {"source": "x", "licence": "cc-by-nc"},
                 {"source": "x", "licence": "gpl-3.0"},
                 {"licence": "cc0"},
                 {"source": "x", "licence": "cc-by"},
                 {"source": "Live2D sample Hiyori",
                  "licence": "live2d-original-general"}):
        out = tmp_path / "bad"
        with pytest.raises(ValueError):
            write_distilled_sample(
                str(out), _render(), masks, prov)
        assert not out.exists()
    meta = write_distilled_sample(
        str(tmp_path / "s1"), _render(), masks,
        {"source": "Live2D sample (original character)",
         "licence": "live2d-original-general",
         "notice": "sample data owned and copyrighted by "
                   "Live2D Inc."})
    cmap = np.asarray(Image.open(
        tmp_path / "s1" / "classmap.png"))
    assert (cmap[4:7, 0:6] == 17).all()      # bottomwear
    # Unclaimed figure row (arm/leg territory) is ignore,
    # never bg; outside the silhouette stays bg.
    assert (cmap[7:8, 0:6] == IGNORE_ID).all()
    assert (cmap[8:, :] == 0).all()
    assert meta["conversion"]["ignore_reasons"] == {
        "unclaimed-foreground": 6}
    saved = __import__("json").loads(
        (tmp_path / "s1" / "meta.json").read_text())
    assert saved["provenance"]["licence"] == \
        "live2d-original-general"
    assert "not redistributable" in saved["licence_terms"]
    # No silent overwrite of a corpus sample.
    with pytest.raises(ValueError):
        write_distilled_sample(
            str(tmp_path / "s1"), _render(), masks,
            {"source": "x", "licence": "cc0"})


def test_write_distilled_sample_refuses_unteachable(tmp_path):
    masks = {"topwear": _mask((10, 10), (0, 4), (0, 6))}
    prov = {"source": "own render", "licence": "own-work"}
    # All-opaque composite: no silhouette, arm/leg px would
    # be taught as bg.
    opaque = _render()
    opaque[:, :, 3] = 255
    with pytest.raises(ValueError):
        write_distilled_sample(
            str(tmp_path / "a"), opaque, masks, prov)
    meta = write_distilled_sample(
        str(tmp_path / "b"), opaque, masks, prov,
        foreground=_mask((10, 10), (0, 8), (0, 6)))
    assert meta["conversion"]["ignore_px"] == 24
    # Withheld-only teacher labels teach nothing.
    with pytest.raises(ValueError):
        write_distilled_sample(
            str(tmp_path / "c"), _render(),
            {"handwear": _mask((10, 10), (0, 4), (0, 6))},
            prov)
    assert not (tmp_path / "c").exists()
    # Composite/mask shape mismatch raises, writes nothing.
    with pytest.raises(ValueError):
        write_distilled_sample(
            str(tmp_path / "d"), _render((8, 8)), masks, prov)
    assert not (tmp_path / "d").exists()
