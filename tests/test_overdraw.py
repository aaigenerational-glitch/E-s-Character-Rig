"""Queue item 5 step 1: explicit overdraw-template judge.

Fixtures replicate the stored patterns probed cycle
5333: disjoint cutout plates (overlap 0.000 for
hair-base/topwear/legs/neck-collar on both stored
baselines -- named absent, never partial), the one
real overdraw present (full-body eyewhites 654px vs
503px iris; partial face plate under bangs 0.386),
and schoolgirl's missing eyewhites.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.overdraw import (format_report,
                                   judge_overdraw)

W, H = 200, 400


def _fixture(root, layers):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    src_path = os.path.join(root, "source.png")
    Image.new("RGB", (W, H), (255, 255, 255)).save(src_path)
    manifest_layers = []
    for name, rects in layers.items():
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        px = img.load()
        for x0, y0, x1, y1 in rects:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    px[x, y] = (200, 160, 140, 255)
        fname = name.replace(" ", "_") + ".png"
        img.save(os.path.join(d, "layers", fname))
        manifest_layers.append(
            {"name": name, "file": f"layers/{fname}"})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": src_path,
                   "layers": manifest_layers}, f)
    return d


def _rows(report):
    return {r["template"]: r for r in report["templates"]}


def test_disjoint_cutouts_named_absent(tmp_path):
    # Stored pattern: plates touch but never overlap.
    d = _fixture(str(tmp_path), {
        "face": [(60, 60, 140, 140)],
        "front hair": [(60, 20, 140, 60)],
        "hair base": [(40, 20, 60, 200)],
        "iris-l (full circle)": [(75, 80, 95, 100)],
        "iris-r (full circle)": [(105, 80, 125, 100)],
        "neck": [(90, 140, 110, 150)],
        "topwear": [(50, 150, 150, 260)],
        "arm-l": [(30, 150, 50, 260)],
        "skirt": [(50, 260, 150, 320)],
        "leg-l": [(70, 320, 90, 380)],
        "footwear-l": [(65, 380, 95, 400)],
    })
    report = judge_overdraw(
        d, os.path.join(str(tmp_path), "out"))
    assert report["problems"] == []
    rows = _rows(report)
    for template in ("face-plate-to-hairline",
                     "hair-base-under-front-hair",
                     "topwear-under-arms",
                     "topwear-under-hair",
                     "legs-under-skirt",
                     "legs-under-footwear"):
        assert rows[template]["verdict"] == "absent", \
            rows[template]
        assert rows[template]["coverage"] == 0.0
    # Schoolgirl pattern: no eyewhite sections at all.
    assert rows["full-eyewhite-l"]["verdict"] == \
        "missing-section"
    assert rows["full-eyewhite-r"]["verdict"] == \
        "missing-section"
    # Neck stub 10px below chin vs 100px face: short.
    assert rows["longer-neck"]["verdict"] == "partial"
    assert rows["longer-neck"]["below_chin_height"] == 10
    assert "absent" in format_report(report)
    assert os.path.exists(os.path.join(
        str(tmp_path), "out", "overdraw_overlay.png"))


def test_real_overdraw_covered(tmp_path):
    # Full-body pattern: face plate under bangs,
    # eyewhites larger than iris, long neck behind
    # collar, hair base / topwear / legs drawn under
    # their occluders.
    d = _fixture(str(tmp_path), {
        "face": [(60, 30, 140, 140)],
        "front hair": [(60, 20, 140, 60)],
        "hair base": [(50, 20, 150, 200)],
        "iris-l (full circle)": [(75, 80, 95, 100)],
        "iris-r (full circle)": [(105, 80, 125, 100)],
        "eyewhite-l": [(70, 75, 100, 105)],
        "eyewhite-r_inpainted": [(100, 75, 130, 105)],
        "neck": [(90, 130, 110, 190)],
        "topwear": [(50, 150, 150, 260)],
        "arm-l": [(40, 150, 60, 260)],
        "skirt": [(50, 260, 150, 320)],
        "leg-l": [(70, 280, 90, 390)],
        "footwear-l": [(65, 380, 95, 400)],
    })
    report = judge_overdraw(
        d, os.path.join(str(tmp_path), "out"))
    assert report["problems"] == []
    rows = _rows(report)
    for template in ("face-plate-to-hairline",
                     "full-eyewhite-l", "full-eyewhite-r",
                     "longer-neck",
                     "hair-base-under-front-hair",
                     "topwear-under-arms",
                     "legs-under-skirt",
                     "legs-under-footwear"):
        assert rows[template]["verdict"] == "covered", \
            rows[template]
    # Front hair never reaches the torso in this
    # fixture, so topwear-under-hair is absent: the
    # hair base is the behind plate, not an occluder.
    assert rows["topwear-under-hair"]["verdict"] == \
        "absent"


def test_missing_anchor_not_guessed(tmp_path):
    d = _fixture(str(tmp_path), {
        "front hair": [(60, 20, 140, 60)],
        "neck": [(90, 140, 110, 190)],
    })
    report = judge_overdraw(
        d, os.path.join(str(tmp_path), "out"))
    rows = _rows(report)
    assert rows["face-plate-to-hairline"]["verdict"] == \
        "missing-section"
    assert rows["full-eyewhite-l"]["verdict"] == \
        "unanchored"
    assert rows["longer-neck"]["verdict"] == "unanchored"
    assert rows["hair-base-under-front-hair"]["verdict"] \
        == "missing-section"


def test_missing_source_named(tmp_path):
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    report = judge_overdraw(
        d, os.path.join(str(tmp_path), "out"))
    assert report["templates"] == []
    assert any("source image missing" in p
               for p in report["problems"])


def test_fragmented_neck_length_not_trusted(tmp_path):
    # Schoolgirl pattern: neck debris scattered below
    # the chin flatters the length ratio.
    d = _fixture(str(tmp_path), {
        "face": [(60, 60, 140, 140)],
        "neck": [(90, 140, 100, 150), (70, 170, 80, 180),
                 (120, 200, 130, 210), (60, 230, 70, 240)],
        "topwear": [(50, 150, 150, 260)],
    })
    report = judge_overdraw(
        d, os.path.join(str(tmp_path), "out"))
    row = _rows(report)["longer-neck"]
    assert row["verdict"] == "partial"
    assert "fragmented debris" in row["defect"]
    assert row["largest_component_share"] < 0.5


def test_apply_draws_base_under_front_hair(tmp_path):
    # Queue item 5 step 2: disjoint cutout (front hair
    # beside, never over, the base) gets the base drawn
    # under it within the distance cap; far px withhold.
    import inspect

    import numpy as np

    from amvcharsplit.overdraw import apply_hair_base_overdraw
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path), {
        "front hair": [(60, 20, 140, 60)],
        "hair base": [(40, 20, 60, 200)],
    })
    summary = apply_hair_base_overdraw(d)
    assert summary["applied"], summary["problems"]
    assert summary["verdict_before"] == "absent"
    assert summary["receiver"] == "hair base"
    # cap = max(16, 0.07*400) = 28px from x=59 edge:
    # columns 60..87 drawn (28 cols x 40 rows)
    assert summary["drawn_px"] == 28 * 40
    assert summary["withheld"]["too-far-from-base"] == \
        52 * 40
    assert 0 < summary["coverage_after"] < 1
    plate = np.array(Image.open(os.path.join(
        d, "layers", "hair_base.png")).convert("RGBA"))
    assert (plate[20:60, 60:88, 3] == 255).all()
    assert (plate[20:60, 88:140, 3] == 0).all()
    # original plate px untouched
    assert (plate[20:200, 40:60, 3] == 255).all()

    assert inspect.signature(split_image).parameters[
        "clean_overdraw_hairbase"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_overdraw_hairbase=True)
    except ValueError as e:
        raise AssertionError(
            f"clean_overdraw_hairbase refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_overdraw_hairbase"' in src_text
    assert 'manifest["overdraw_hairbase"]' in src_text


def test_apply_covered_draws_nothing(tmp_path):
    from amvcharsplit.overdraw import apply_hair_base_overdraw

    d = _fixture(str(tmp_path), {
        "front hair": [(60, 20, 140, 60)],
        "hair base": [(50, 20, 150, 200)],
    })
    summary = apply_hair_base_overdraw(d)
    assert summary["applied"]
    assert summary["verdict_before"] == "covered"
    assert summary["drawn_px"] == 0
    assert summary["withheld_px"] == 0


def test_apply_missing_receiver_withholds(tmp_path):
    from amvcharsplit.overdraw import apply_hair_base_overdraw

    d = _fixture(str(tmp_path), {
        "front hair": [(60, 20, 140, 60)],
    })
    summary = apply_hair_base_overdraw(d)
    assert summary["applied"]
    assert summary["verdict_before"] == "missing-section"
    assert summary["drawn_px"] == 0
    assert summary["withheld"]["missing-section"] == 80 * 40


def test_apply_judge_problem_applies_nothing(tmp_path):
    from amvcharsplit.overdraw import apply_hair_base_overdraw

    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    summary = apply_hair_base_overdraw(d)
    assert not summary["applied"]
    assert summary["problems"]
    assert summary["drawn_px"] == 0


def test_apply_face_draws_forehead_under_bangs(tmp_path):
    # Queue item 5 step 3: schoolgirl pattern -- face
    # plate stops below the bangs (coverage ~0), side
    # lock outside the face span, far crown px, and a
    # dark baked strip on the plate edge (full-body
    # colour-outlier pattern) all withhold counted.
    import inspect

    import numpy as np

    from amvcharsplit.overdraw import (
        apply_face_hairline_overdraw)
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path), {
        "face": [(60, 60, 140, 140)],
        "front hair": [(40, 20, 160, 60)],
        "iris-l (full circle)": [(75, 80, 95, 100)],
        "iris-r (full circle)": [(105, 80, 125, 100)],
    })
    # Dark baked strip along the plate's top edge.
    face_path = os.path.join(d, "layers", "face.png")
    img = Image.open(face_path).convert("RGBA")
    px = img.load()
    for x in range(60, 80):
        px[x, 60] = (10, 10, 10, 255)
    img.save(face_path)

    summary = apply_face_hairline_overdraw(d)
    assert summary["applied"], summary["problems"]
    assert summary["verdict_before"] == "absent"
    assert summary["receiver"] == "face"
    # cap = max(16, 0.07*400) = 28px: rows 32..59 in
    # span drawn except the 20-col dark strip, minus
    # 16 crown px the head silhouette rounds off
    # (John 2026-12-24: plate resembles the head).
    assert summary["drawn_px"] == 28 * 60 - 16
    assert summary["withheld"]["outside-face-span"] == \
        2134  # incl. crown/side px outside silhouette
    assert summary["withheld"]["too-far-from-face"] == 458
    assert summary["withheld"]["colour-outlier"] == 544
    assert summary["coverage_after"] == round(
        (28 * 60 - 16) / (120 * 40), 3)
    plate = np.array(Image.open(face_path).convert("RGBA"))
    # drawn inside silhouette; crown corners rounded off
    assert (plate[40:60, 80:140, 3] == 255).all()
    assert (plate[32:40, 132:140, 3] == 0).any()
    assert (plate[20:32, 60:140, 3] == 0).all()
    assert (plate[20:60, 40:60, 3] == 0).all()
    assert (plate[32:60, 60:80, 3] == 0).all()
    # original plate px untouched
    assert (plate[60:140, 60:140, 3] == 255).all()

    assert inspect.signature(split_image).parameters[
        "clean_overdraw_face"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_overdraw_face=True)
    except ValueError as e:
        raise AssertionError(
            f"clean_overdraw_face refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_overdraw_face"' in src_text
    assert 'manifest["overdraw_face"]' in src_text


def test_apply_face_covered_and_missing(tmp_path):
    from amvcharsplit.overdraw import (
        apply_face_hairline_overdraw)

    d = _fixture(str(tmp_path / "a"), {
        "face": [(60, 30, 140, 140)],
        "front hair": [(60, 20, 140, 60)],
        "iris-l (full circle)": [(75, 80, 95, 100)],
    })
    summary = apply_face_hairline_overdraw(d)
    assert summary["applied"]
    assert summary["verdict_before"] == "covered"
    assert summary["drawn_px"] == 0
    assert summary["withheld_px"] == 0

    d = _fixture(str(tmp_path / "b"), {
        "front hair": [(60, 20, 140, 60)],
        "iris-l (full circle)": [(75, 80, 95, 100)],
    })
    summary = apply_face_hairline_overdraw(d)
    assert summary["applied"]
    assert summary["verdict_before"] == "missing-section"
    assert summary["drawn_px"] == 0
    assert summary["withheld"]["missing-section"] == 80 * 40


def test_apply_face_judge_problem_applies_nothing(tmp_path):
    from amvcharsplit.overdraw import (
        apply_face_hairline_overdraw)

    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    summary = apply_face_hairline_overdraw(d)
    assert not summary["applied"]
    assert summary["problems"]
    assert summary["drawn_px"] == 0


def test_apply_neck_extends_behind_collar(tmp_path):
    # Queue item 5 step 4: full-body pattern -- clean
    # neck stub below the chin, extension zone partly
    # not behind the collar and partly nearest a dark
    # baked strip on the stub edge; both withhold.
    import inspect

    import numpy as np

    from amvcharsplit.overdraw import apply_neck_overdraw
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path), {
        "face": [(60, 60, 140, 140)],
        "neck": [(90, 140, 110, 150)],
        "topwear": [(50, 150, 100, 260)],
    })
    neck_path = os.path.join(d, "layers", "neck.png")
    img = Image.open(neck_path).convert("RGBA")
    px = img.load()
    for x in range(90, 96):
        px[x, 149] = (10, 10, 10, 255)
    img.save(neck_path)

    summary = apply_neck_overdraw(d)
    assert summary["applied"], summary["problems"]
    assert summary["verdict_before"] == "partial"
    assert summary["receiver"] == "neck"
    # chin 139, face height 80, target row 159; zone
    # rows 140..159 x cols 90..109, stub claims the
    # top half.  Behind collar: cols 90..99; dark
    # strip cols 90..95 colour-outlier; drawn 96..99.
    assert summary["drawn_px"] == 10 * 4
    assert summary["withheld"]["not-behind-collar"] == 10 * 10
    assert summary["withheld"]["colour-outlier"] == 10 * 6
    assert summary["coverage_before"] == 0.125
    assert summary["coverage_after"] == 0.25
    plate = np.array(Image.open(neck_path).convert("RGBA"))
    assert (plate[150:160, 96:100, 3] == 255).all()
    assert (plate[150:160, 90:96, 3] == 0).all()
    assert (plate[150:160, 100:110, 3] == 0).all()
    # original stub untouched, neck never widened
    assert (plate[140:150, 90:110, 3] == 255).all()
    assert (plate[:, :90, 3] == 0).all()
    assert (plate[:, 110:, 3] == 0).all()

    assert inspect.signature(split_image).parameters[
        "clean_overdraw_neck"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_overdraw_neck=True)
    except ValueError as e:
        raise AssertionError(
            f"clean_overdraw_neck refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_overdraw_neck"' in src_text
    assert 'manifest["overdraw_neck"]' in src_text


def test_apply_neck_fragmented_withholds_whole(tmp_path):
    # Schoolgirl pattern: neck debris field -- the
    # extension withholds whole rather than growing
    # debris into a fake neck.
    from amvcharsplit.overdraw import apply_neck_overdraw

    d = _fixture(str(tmp_path), {
        "face": [(60, 60, 140, 140)],
        "neck": [(90, 140, 100, 150), (70, 170, 80, 180),
                 (120, 200, 130, 210), (60, 230, 70, 240)],
        "topwear": [(50, 150, 150, 260)],
    })
    summary = apply_neck_overdraw(d)
    assert summary["applied"], summary["problems"]
    assert summary["verdict_before"] == "partial"
    assert summary["drawn_px"] == 0
    # zone rows 140..159 x largest-comp cols 90..99;
    # that component claims rows 140..149.
    assert summary["withheld"]["fragmented-neck"] == 10 * 10


def test_apply_neck_covered_missing_and_problem(tmp_path):
    from amvcharsplit.overdraw import apply_neck_overdraw

    d = _fixture(str(tmp_path / "a"), {
        "face": [(60, 60, 140, 140)],
        "neck": [(90, 130, 110, 190)],
        "topwear": [(50, 150, 150, 260)],
    })
    summary = apply_neck_overdraw(d)
    assert summary["applied"]
    assert summary["verdict_before"] == "covered"
    assert summary["drawn_px"] == 0
    assert summary["withheld_px"] == 0

    d = _fixture(str(tmp_path / "b"), {
        "face": [(60, 60, 140, 140)],
        "topwear": [(50, 150, 150, 260)],
    })
    summary = apply_neck_overdraw(d)
    assert summary["applied"]
    assert summary["verdict_before"] == "missing-section"
    assert summary["drawn_px"] == 0
    assert summary["withheld_px"] == 0
    assert any("missing-section" in x
               for x in summary["defects"])

    d = os.path.join(str(tmp_path / "c"), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    summary = apply_neck_overdraw(d)
    assert not summary["applied"]
    assert summary["problems"]
    assert summary["drawn_px"] == 0


def test_apply_legs_draws_under_skirt_and_footwear(tmp_path):
    # Queue item 5 step 5: schoolgirl pattern -- leg
    # cutout below the skirt hem and above the shoe,
    # hidden thigh/shin drawn in the column profile;
    # far skirt px and other-leg px withhold.
    import inspect

    import numpy as np

    from amvcharsplit.overdraw import apply_legs_overdraw
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path), {
        "skirt": [(40, 200, 160, 300)],
        "leg-l": [(60, 300, 90, 370)],
        "leg-r": [(110, 300, 140, 370)],
        "footwear-l": [(55, 370, 95, 400)],
        "footwear-r": [(105, 370, 145, 400)],
    })
    summary = apply_legs_overdraw(d)
    assert summary["applied"], summary["problems"]
    assert summary["verdict_before"]["legs-under-skirt"] \
        == "absent"
    # cap = max(16, 7% of 400) = 28px: skirt rows
    # 272..299 in each leg's 30px columns drawn
    # (28*30 per leg), rows 200..271 too far; footwear
    # rows 370..397 drawn (28*30), 398..399 too far
    # (distance 29-30 from the leg bottom at 369).
    assert summary["per_side"]["leg-l"]["drawn_px"] \
        == 28 * 30 + 28 * 30
    assert summary["per_side"]["leg-r"]["drawn_px"] \
        == 28 * 30 + 28 * 30
    assert summary["withheld"]["too-far-from-leg"] > 0
    plate = np.array(Image.open(os.path.join(
        d, "layers", "leg-l.png")).convert("RGBA"))
    assert (plate[272:300, 60:90, 3] == 255).all()
    assert (plate[200:272, 60:90, 3] == 0).all()
    assert (plate[370:398, 60:90, 3] == 255).all()
    # never widened beyond the column profile
    assert (plate[:, :60, 3] == 0).all()
    assert (plate[:, 90:, 3] == 0).all()

    assert inspect.signature(split_image).parameters[
        "clean_overdraw_legs"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_overdraw_legs=True)
    except ValueError as e:
        raise AssertionError(
            f"clean_overdraw_legs refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_overdraw_legs"' in src_text
    assert 'manifest["overdraw_legs"]' in src_text


def test_apply_legs_guards_withhold(tmp_path):
    # Fragmented leg, dwarfing footwear mass (sheet
    # pattern) and a disconnected skirt block
    # (full-body pattern: skirt hem does not touch the
    # leg's largest component) all withhold counted.
    from amvcharsplit.overdraw import apply_legs_overdraw

    d = _fixture(str(tmp_path / "a"), {
        "skirt": [(40, 200, 160, 300)],
        "leg-l": [(60, 300, 80, 330), (60, 340, 80, 370),
                  (120, 300, 140, 330)],
    })
    summary = apply_legs_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert summary["withheld"]["fragmented-leg"] > 0

    d = _fixture(str(tmp_path / "b"), {
        "leg-l": [(60, 300, 80, 320)],
        "footwear-l": [(40, 320, 120, 400)],
    })
    summary = apply_legs_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert summary["withheld"]["gap-dwarfs-receiver"] > 0

    d = _fixture(str(tmp_path / "c"), {
        "skirt": [(40, 200, 160, 290)],
        "leg-l": [(60, 300, 90, 370)],
    })
    summary = apply_legs_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert summary["withheld"][
        "disconnected-from-leg"] > 0


def test_apply_legs_missing_and_problem(tmp_path):
    from amvcharsplit.overdraw import apply_legs_overdraw

    d = _fixture(str(tmp_path / "a"), {
        "skirt": [(40, 200, 160, 300)],
    })
    summary = apply_legs_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert any("no leg-l/leg-r" in x
               for x in summary["defects"])

    d = os.path.join(str(tmp_path / "b"), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    summary = apply_legs_overdraw(d)
    assert not summary["applied"]
    assert summary["problems"]
    assert summary["drawn_px"] == 0


def test_apply_topwear_draws_under_arm_over_torso(tmp_path):
    # Queue item 5 step 6: schoolgirl pattern -- clasped
    # hands over the chest (torso behind them) drawn;
    # forearm beside the torso (no garment behind it)
    # withholds outside-torso-span.
    import inspect

    import numpy as np

    from amvcharsplit.overdraw import \
        apply_topwear_arms_overdraw
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path), {
        # topwear frame around the hand hole
        "topwear": [(50, 150, 80, 260), (120, 150, 150, 260),
                    (80, 150, 120, 180), (80, 220, 120, 260)],
        # hand over chest + forearm beside torso
        "arm-l": [(80, 180, 120, 220), (30, 150, 50, 260)],
    })
    summary = apply_topwear_arms_overdraw(d)
    assert summary["applied"], summary["problems"]
    assert summary["verdict_before"] == "absent"
    assert summary["drawn_px"] == 40 * 40
    assert summary["withheld"]["outside-torso-span"] \
        == 20 * 110
    assert summary["coverage_after"] == 1.0
    plate = np.array(Image.open(os.path.join(
        d, "layers", "topwear.png")).convert("RGBA"))
    assert (plate[180:220, 80:120, 3] == 255).all()
    # forearm column never painted: no torso invented
    # wider than the body
    assert (plate[:, :50, 3] == 0).all()

    assert inspect.signature(split_image).parameters[
        "clean_overdraw_topwear"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_overdraw_topwear=True)
    except ValueError as e:
        raise AssertionError(
            f"clean_overdraw_topwear refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_overdraw_topwear"' in src_text
    assert 'manifest["overdraw_topwear"]' in src_text


def test_apply_topwear_guards_withhold(tmp_path):
    # Fragmented topwear, sliver-row interior and a
    # colour-outlier ring around the hole all withhold
    # counted; nothing drawn.
    import numpy as np

    from amvcharsplit.overdraw import \
        apply_topwear_arms_overdraw

    d = _fixture(str(tmp_path / "a"), {
        "topwear": [(50, 150, 80, 260), (120, 150, 150, 260),
                    (160, 150, 180, 200)],
        "arm-l": [(80, 180, 120, 220)],
    })
    summary = apply_topwear_arms_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert summary["withheld"]["fragmented-topwear"] \
        == 40 * 40

    # torso rows 150-199 (width 100), sliver rows
    # 200-259 (two 10px pillars, width 20 < 30% of 100):
    # arm between the pillars is interior but not torso
    d = _fixture(str(tmp_path / "b"), {
        "topwear": [(50, 150, 150, 200),
                    (50, 200, 60, 260), (140, 200, 150, 260)],
        "arm-l": [(60, 210, 140, 250)],
    })
    summary = apply_topwear_arms_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert summary["withheld"]["outside-torso-rows"] \
        == 80 * 40

    # nearest topwear colour around the hole is a baked
    # foreign colour far from the plate median
    d = _fixture(str(tmp_path / "c"), {
        "topwear": [(50, 150, 80, 260), (120, 150, 150, 260),
                    (80, 150, 120, 180), (80, 220, 120, 260)],
        "arm-l": [(80, 180, 120, 220)],
    })
    path = os.path.join(d, "layers", "topwear.png")
    plate = np.array(Image.open(path).convert("RGBA"))
    plate[175:225, 75:125] = np.where(
        (plate[175:225, 75:125, 3:4] > 10),
        np.array([10, 10, 200, 255], dtype=np.uint8),
        plate[175:225, 75:125])
    Image.fromarray(plate).save(path)
    summary = apply_topwear_arms_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert summary["withheld"]["colour-outlier"] == 40 * 40


def test_apply_topwear_missing_and_problem(tmp_path):
    from amvcharsplit.overdraw import \
        apply_topwear_arms_overdraw

    d = _fixture(str(tmp_path / "a"), {
        "arm-l": [(80, 180, 120, 220)],
    })
    summary = apply_topwear_arms_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert any("no topwear base" in x
               for x in summary["defects"])

    d = _fixture(str(tmp_path / "b"), {
        "topwear": [(50, 150, 150, 260)],
    })
    summary = apply_topwear_arms_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert any("no arm section" in x
               for x in summary["defects"])

    d = os.path.join(str(tmp_path / "c"), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    summary = apply_topwear_arms_overdraw(d)
    assert not summary["applied"]
    assert summary["problems"]
    assert summary["drawn_px"] == 0


def test_apply_topwear_hair_draws_under_front_hair(tmp_path):
    # Queue item 5 step 7: front hair over the chest
    # (torso behind it, below the chin) drawn; back
    # hair in the torso interior sits BEHIND the
    # topwear and withholds, never painted under.
    import inspect

    import numpy as np

    from amvcharsplit.overdraw import \
        apply_topwear_hair_overdraw
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path), {
        "face": [(70, 60, 130, 140)],
        # topwear frame around the hair hole
        "topwear": [(50, 150, 80, 260), (120, 150, 150, 260),
                    (80, 150, 120, 180), (80, 220, 120, 260)],
        "front hair": [(80, 180, 120, 220)],
        "back hair": [(80, 180, 120, 200)],
    })
    summary = apply_topwear_hair_overdraw(d)
    assert summary["applied"], summary["problems"]
    assert summary["drawn_px"] == 40 * 40
    assert summary["withheld"][
        "back-hair-behind-topwear"] == 40 * 20
    plate = np.array(Image.open(os.path.join(
        d, "layers", "topwear.png")).convert("RGBA"))
    assert (plate[180:220, 80:120, 3] == 255).all()

    assert inspect.signature(split_image).parameters[
        "clean_overdraw_topwear_hair"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_overdraw_topwear_hair=True)
    except ValueError as e:
        raise AssertionError(
            f"clean_overdraw_topwear_hair refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_overdraw_topwear_hair"' in src_text
    assert 'manifest["overdraw_topwear_hair"]' in src_text


def test_apply_topwear_hair_guards_withhold(tmp_path):
    # Above-chin front hair (face behind it, not
    # garment) and fragmented topwear withhold counted.
    from amvcharsplit.overdraw import \
        apply_topwear_hair_overdraw

    d = _fixture(str(tmp_path / "a"), {
        "face": [(70, 60, 130, 200)],
        "topwear": [(50, 150, 80, 260), (120, 150, 150, 260),
                    (80, 150, 120, 180), (80, 220, 120, 260)],
        "front hair": [(80, 180, 120, 220)],
    })
    summary = apply_topwear_hair_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 20 * 40
    assert summary["withheld"]["above-chin"] == 20 * 40

    d = _fixture(str(tmp_path / "b"), {
        "face": [(70, 60, 130, 140)],
        "topwear": [(50, 150, 80, 260), (120, 150, 150, 260),
                    (160, 150, 180, 200)],
        "front hair": [(80, 180, 120, 220)],
    })
    summary = apply_topwear_hair_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert summary["withheld"]["fragmented-topwear"] \
        == 40 * 40


def test_apply_topwear_hair_missing_and_problem(tmp_path):
    from amvcharsplit.overdraw import \
        apply_topwear_hair_overdraw

    # no face anchor: chin unplaced, nothing guessed
    d = _fixture(str(tmp_path / "a"), {
        "topwear": [(50, 150, 150, 260)],
        "front hair": [(80, 180, 120, 220)],
    })
    summary = apply_topwear_hair_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert any("chin line unanchored" in x
               for x in summary["defects"])

    # back hair only: behind the topwear, no occluder
    d = _fixture(str(tmp_path / "b"), {
        "face": [(70, 60, 130, 140)],
        "topwear": [(50, 150, 150, 260)],
        "back hair": [(80, 180, 120, 220)],
    })
    summary = apply_topwear_hair_overdraw(d)
    assert summary["applied"]
    assert summary["drawn_px"] == 0
    assert any("no front hair section" in x
               for x in summary["defects"])

    d = os.path.join(str(tmp_path / "c"), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    summary = apply_topwear_hair_overdraw(d)
    assert not summary["applied"]
    assert summary["problems"]
    assert summary["drawn_px"] == 0


def test_apply_eyewhite_creates_missing_sections(tmp_path):
    # Queue item 5 step 8: schoolgirl pattern -- iris
    # discs with no eyewhite sections; ellipse pockets
    # created under them, iris reparented, flat
    # assumed neutral named not polished.
    import inspect

    import numpy as np

    from amvcharsplit.overdraw import \
        apply_eyewhite_overdraw
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path), {
        "face": [(40, 40, 160, 160)],
        "iris-l (full circle)": [(70, 80, 90, 100)],
        "iris-r (full circle)": [(110, 80, 130, 100)],
        "eyelash-l": [(68, 76, 92, 80)],
        "eyelash-r": [(108, 76, 132, 80)],
    })
    with open(os.path.join(d, "manifest.json")) as f:
        manifest = json.load(f)
    for i, layer in enumerate(manifest["layers"]):
        layer["id"] = f"L{i + 1:03d}"
        layer["z"] = 130 + 10 * i
        layer["parent"] = "face" \
            if layer["name"].startswith("iris") else None
        layer["pixels"] = 0
        layer["bbox"] = [0, 0, 1, 1]
    manifest["composite_order"] = [
        layer["name"] for layer in manifest["layers"]]
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    summary = apply_eyewhite_overdraw(d)
    assert summary["applied"], summary["problems"]
    assert [r["name"] for r in summary["created"]] == \
        ["eyewhite-l", "eyewhite-r"]
    assert summary["coverage_after"]["l"] >= 0.8
    assert summary["coverage_after"]["r"] >= 0.8
    with open(os.path.join(d, "manifest.json")) as f:
        manifest = json.load(f)
    by_name = {layer["name"]: layer
               for layer in manifest["layers"]}
    assert by_name["iris-l (full circle)"]["parent"] == \
        "eyewhite-l"
    assert by_name["eyewhite-l"]["parent"] == "face"
    order = manifest["composite_order"]
    assert order.index("eyewhite-l") < \
        order.index("iris-l (full circle)")
    plate = np.array(Image.open(os.path.join(
        d, by_name["eyewhite-l"]["file"])).convert("RGBA"))
    claimed = plate[:, :, 3] > 10
    assert claimed.sum() == by_name["eyewhite-l"]["pixels"]
    assert (plate[claimed][:, :3] == (245, 245, 248)).all()
    # ellipse wider than the iris: white ring beside it
    assert plate[90, 68, 3] == 255
    assert any("assumed light neutral" in x
               for x in summary["defects"])

    assert inspect.signature(split_image).parameters[
        "clean_overdraw_eyewhite"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_overdraw_eyewhite=True)
    except ValueError as e:
        raise AssertionError(
            f"clean_overdraw_eyewhite refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_overdraw_eyewhite"' in src_text
    assert 'manifest["overdraw_eyewhite"]' in src_text


def test_apply_eyewhite_guards_withhold(tmp_path):
    # Speck iris, dark source with no white evidence,
    # and an existing covered eyewhite all withhold /
    # draw nothing, counted and named.
    from amvcharsplit.overdraw import \
        apply_eyewhite_overdraw

    d = _fixture(str(tmp_path / "a"), {
        "face": [(40, 40, 160, 160)],
        "iris-l (full circle)": [(78, 88, 82, 92)],
        "iris-r (full circle)": [(110, 80, 130, 100)],
    })
    # darken the source: no bright white evidence
    Image.new("RGB", (W, H), (60, 40, 40)).save(
        os.path.join(str(tmp_path / "a"), "source.png"))
    summary = apply_eyewhite_overdraw(d)
    assert summary["applied"]
    assert summary["created"] == []
    assert summary["withheld"]["speck-iris"] == 16
    assert summary["withheld"]["no-white-evidence"] > 0

    d = _fixture(str(tmp_path / "b"), {
        "face": [(40, 40, 160, 160)],
        "iris-l (full circle)": [(70, 80, 90, 100)],
        "iris-r (full circle)": [(110, 80, 130, 100)],
        "eyewhite-l": [(65, 75, 95, 105)],
        "eyewhite-r": [(105, 75, 135, 105)],
    })
    summary = apply_eyewhite_overdraw(d)
    assert summary["applied"]
    assert summary["created"] == []
    assert summary["drawn_px"] == 0
    assert summary["verdict_before"] == \
        {"l": "covered", "r": "covered"}


def test_apply_eyewhite_judge_problem_applies_nothing(
        tmp_path):
    from amvcharsplit.overdraw import \
        apply_eyewhite_overdraw

    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    summary = apply_eyewhite_overdraw(d)
    assert not summary["applied"]
    assert summary["problems"]
    assert summary["created"] == []


def test_split_pipeline_syncs_overdraw_manifest_refresh(
        tmp_path):
    # Loop cycle 5353: cycle 5352's fresh split QA-flagged
    # neck/face/hair base manifest-vs-PNG by exactly the
    # overdraw drawn px (+480/+1,823/+1,262) -- each apply
    # refreshed manifest.json on disk, then split_image
    # dumped its stale in-memory manifest over it.  Replay
    # the pipeline sequence (apply -> sync -> dump, chained
    # hair-base then face) and require drawn px == manifest
    # delta for BOTH receivers, bbox matching the PNG.
    import copy
    import inspect

    import numpy as np

    from amvcharsplit.overdraw import (
        apply_face_hairline_overdraw,
        apply_hair_base_overdraw)
    from amvcharsplit.split import (
        _sync_layer_records_from_disk, split_image)

    d = _fixture(str(tmp_path), {
        "face": [(60, 60, 140, 140)],
        "front hair": [(40, 20, 160, 60)],
        "hair base": [(40, 20, 60, 200)],
        "iris-l (full circle)": [(75, 80, 95, 100)],
        "iris-r (full circle)": [(105, 80, 125, 100)],
    })
    # Give every layer the pixels/bbox a real split writes.
    with open(os.path.join(d, "manifest.json")) as f:
        disk = json.load(f)
    for layer in disk["layers"]:
        plate = np.array(Image.open(os.path.join(
            d, layer["file"])).convert("RGBA"))
        ys, xs = np.nonzero(plate[:, :, 3] > 10)
        layer["pixels"] = int(len(xs))
        layer["bbox"] = [int(xs.min()), int(ys.min()),
                         int(xs.max()) + 1,
                         int(ys.max()) + 1]
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(disk, f)
    # split_image's in-memory manifest/records.
    manifest = copy.deepcopy(disk)
    records = manifest["layers"]
    before = {r["name"]: r["pixels"] for r in records}

    drawn = {}
    for apply_fn, key in (
            (apply_hair_base_overdraw, "hair base"),
            (apply_face_hairline_overdraw, "face")):
        summary = apply_fn(d)
        assert summary["applied"], summary["problems"]
        assert summary["drawn_px"] > 0
        drawn[key] = summary["drawn_px"]
        changed = _sync_layer_records_from_disk(d, records)
        assert (key, before[key],
                before[key] + drawn[key]) in changed
        # the dump that used to clobber the refresh
        with open(os.path.join(d, "manifest.json"),
                  "w") as f:
            json.dump(manifest, f)

    with open(os.path.join(d, "manifest.json")) as f:
        final = json.load(f)
    for layer in final["layers"]:
        plate = np.array(Image.open(os.path.join(
            d, layer["file"])).convert("RGBA"))
        ys, xs = np.nonzero(plate[:, :, 3] > 10)
        assert layer["pixels"] == int(len(xs)), layer["name"]
        assert layer["bbox"] == [int(xs.min()),
                                 int(ys.min()),
                                 int(xs.max()) + 1,
                                 int(ys.max()) + 1]
    for name, px in drawn.items():
        rec = next(r for r in final["layers"]
                   if r["name"] == name)
        assert rec["pixels"] - before[name] == px
    # unreadable disk manifest syncs nothing, never raises
    assert _sync_layer_records_from_disk(
        str(tmp_path / "nope"), records) == []
    # all seven overdraw stages sync before their dump
    src_text = inspect.getsource(split_image)
    assert src_text.count(
        "_sync_layer_records_from_disk(out_dir, records)"
    ) == 7


def test_head_plate_silhouette_tracks_head_size():
    """John 2026-12-24: plate resembles the head/size of
    the character, not a fixed oval -- a bigger head
    yields a bigger plate, chin/crown anchored to the
    character's own face/hair bounds."""
    import numpy as np

    from amvcharsplit.overdraw import head_plate_silhouette

    def head(fx0, fx1, fy0, fy1, hx0, hx1, hy0):
        face = np.zeros((200, 200), bool)
        hair = np.zeros((200, 200), bool)
        face[fy0:fy1, fx0:fx1] = True
        hair[hy0:fy0 + 10, hx0:hx1] = True
        return head_plate_silhouette(face, hair)

    small = head(90, 110, 60, 100, 85, 115, 40)
    big = head(70, 130, 60, 130, 60, 140, 25)
    for plate, chin in ((small, 99), (big, 129)):
        ys, xs = np.nonzero(plate)
        assert ys.max() == chin
        assert ys.min() < 60  # crown under the hair
    sw = np.nonzero(small.any(axis=0))[0]
    bw = np.nonzero(big.any(axis=0))[0]
    assert bw.max() - bw.min() > 2 * (sw.max() - sw.min())
    assert head_plate_silhouette(
        np.zeros((10, 10), bool),
        np.ones((10, 10), bool)) is None
