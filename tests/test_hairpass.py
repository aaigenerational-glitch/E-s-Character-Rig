"""Queue item 3 step 12: recursive hair-pass judge.

Fixtures replicate the stored pattern measured cycle 5324:
schoolgirl hair base fuses crown/left lock + right lock +
torso body mass in one section; full-body back hair is a
component field.  A clean single lock must read
single-piece and a hairless view must be named -- the
judge must neither always-refuse nor invent roles.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.hairpass import format_report, judge_hair_pass

W, H = 200, 400
HAIR = (120, 80, 60, 255)
SKIN = (240, 211, 195, 255)
CLOTH = (60, 70, 110, 255)


def _fixture(root, specs):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    layers = []
    for i, (name, blobs) in enumerate(specs):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        px = img.load()
        for x0, y0, x1, y1, rgba in blobs:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    px[x, y] = rgba
        fname = f"layers/L{i:03d}.png"
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    return d


def _specs():
    # face x60..140 y40..140 (chin 140, centre 90)
    return [
        ("face", [(60, 40, 140, 140, SKIN)]),
        ("topwear", [(50, 200, 150, 300, CLOTH)]),
        # hair base: crown/front mass + right side lock +
        # torso mass riding the section + debris specks
        ("hair base", [(55, 10, 145, 60, HAIR),
                       (150, 30, 175, 130, HAIR),
                       (60, 210, 140, 290, HAIR),
                       (10, 10, 12, 12, HAIR),
                       (185, 380, 187, 382, HAIR)]),
        # back hair: one long lock below the chin, beside
        # the torso (not body-claimed)
        ("back hair", [(20, 60, 45, 320, HAIR)]),
        # thin detached strand
        ("hair strand 01", [(160, 150, 166, 260, HAIR)]),
    ]


def test_fused_hair_base_roles_named(tmp_path):
    d = _fixture(str(tmp_path), _specs())
    report = judge_hair_pass(d, str(tmp_path / "out"))
    view = report["views"]["single"]
    assert view["verdict"] == "judged"
    base = view["sections"]["hair base"]
    assert "fused-locks" in base["verdicts"]
    assert "body-riding-present" in base["verdicts"]
    roles = sorted(c["role"] for c in base["major"])
    assert roles == ["body-riding", "front", "side"]
    assert base["debris_px"] == 8
    back = view["sections"]["back hair"]
    assert back["verdicts"] == ["single-piece"]
    assert back["major"][0]["role"] == "back"
    strand = view["sections"]["hair strand 01"]
    assert strand["major"][0]["role"] == "strand"
    assert view["roles_missing"] == []
    # plan proposes one own section per major component
    assert len(view["plan"]) == 5
    assert "fused-locks" in format_report(report)


def test_clean_single_lock_and_no_hair_view(tmp_path):
    specs = [("face", [(60, 40, 140, 140, SKIN)]),
             ("front hair", [(55, 10, 145, 60, HAIR)])]
    d = _fixture(str(tmp_path), specs)
    report = judge_hair_pass(d, str(tmp_path / "out"))
    view = report["views"]["single"]
    assert view["sections"]["front hair"]["verdicts"] == \
        ["single-piece"]
    assert view["roles_missing"] == ["side", "back", "strand"]

    d2 = _fixture(str(tmp_path / "b"),
                  [("face", [(60, 40, 140, 140, SKIN)])])
    report2 = judge_hair_pass(d2, str(tmp_path / "out2"))
    assert report2["views"]["single"]["verdict"] == \
        "no-hair-sections"


def test_no_face_anchor_named_unjudged(tmp_path):
    specs = [("back hair", [(20, 60, 45, 320, HAIR),
                            (150, 60, 175, 320, HAIR)])]
    d = _fixture(str(tmp_path), specs)
    report = judge_hair_pass(d, str(tmp_path / "out"))
    view = report["views"]["single"]
    assert "body-riding unjudged" in view["anchor"]
    assert view["roles_px"]["body-riding"] == 0
    assert view["roles_px"]["unanchored"] > 0
    assert "fused-locks" in \
        view["sections"]["back hair"]["verdicts"]


def _alpha(d, name):
    man = json.load(open(os.path.join(d, "manifest.json")))
    for layer in man["layers"]:
        if layer["name"] == name:
            img = Image.open(os.path.join(d, layer["file"]))
            return sum(1 for a in img.convert("RGBA")
                       .getchannel("A").getdata() if a > 10)
    return None


def test_apply_cuts_fused_locks_withholds_body_riding(tmp_path):
    """Step 13: fused hair base keeps its largest major
    (the body-riding torso mass, withheld named, never
    laundered as hair) and cuts the crown front lock and
    side lock into their own sections; px conserved,
    re-apply cuts nothing twice; flag default off and
    sheet splits accept + aggregate it."""
    import inspect

    from amvcharsplit.hairpass import apply_hair_pass
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path), _specs())
    man_path = os.path.join(d, "manifest.json")
    man = json.load(open(man_path))
    man["composite_order"] = [l["name"] for l in man["layers"]]
    for layer in man["layers"]:
        layer["z"] = {"face": 130, "topwear": 100,
                      "hair base": 140, "back hair": 20,
                      "hair strand 01": 161}[layer["name"]]
    json.dump(man, open(man_path, "w"))
    total_before = sum(_alpha(d, n) for n in
                       ("hair base", "back hair",
                        "hair strand 01"))

    summary = apply_hair_pass(d)
    assert summary["applied"] and not summary["problems"]
    created = {r["name"]: r for r in summary["created"]}
    assert set(created) == {"front hair", "hair strand 02"}
    assert created["front hair"]["pixels"] == 90 * 50
    assert created["front hair"]["hair_role"] == "front"
    assert created["front hair"]["split_from"] == "hair base"
    assert created["hair strand 02"]["pixels"] == 25 * 100
    assert created["hair strand 02"]["hair_role"] == "side"
    # body-riding torso mass stayed in hair base, counted
    assert summary["withheld"]["hair base"]["px"] == 80 * 80
    assert summary["withheld"]["hair base"]["reasons"] == \
        ["body-riding"]
    assert _alpha(d, "hair base") == 80 * 80 + 8  # + debris
    total_after = sum(_alpha(d, n) for n in
                      ("hair base", "back hair",
                       "hair strand 01", "front hair",
                       "hair strand 02"))
    assert total_after == total_before  # moved, not duplicated
    man = json.load(open(man_path))
    assert man["composite_order"].count("front hair") == 1
    assert man["composite_order"].count("hair strand 02") == 1

    again = apply_hair_pass(d)
    assert again["applied"] and again["created"] == []
    assert _alpha(d, "front hair") == 90 * 50

    assert inspect.signature(split_image).parameters[
        "clean_hair_pass"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_hair_pass=True)
    except ValueError as e:
        raise AssertionError(f"clean_hair_pass refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_hair_pass"' in src_text
    assert 'manifest["hair_pass"]' in src_text


def test_apply_unanchored_and_extends_withhold(tmp_path):
    """Unanchored fused hair cuts nothing (roles not
    guessed); a front/base component fused from crown
    into the torso withholds as extends-into-body while
    its clean side lock still cuts."""
    from amvcharsplit.hairpass import apply_hair_pass

    d = _fixture(str(tmp_path), [
        ("back hair", [(20, 60, 45, 320, HAIR),
                       (150, 60, 175, 320, HAIR)])])
    summary = apply_hair_pass(d)
    assert summary["applied"] and summary["created"] == []
    assert summary["withheld"]["back hair"]["reasons"] == \
        ["unanchored-view"]
    assert _alpha(d, "back hair") == 2 * 25 * 260

    # crown fused down into the torso (one component,
    # deep tail below chin + half face height) + side lock
    d2 = _fixture(str(tmp_path / "b"), [
        ("face", [(60, 40, 140, 140, SKIN)]),
        ("hair base", [(55, 10, 145, 60, HAIR),
                       (90, 60, 110, 260, HAIR),
                       (150, 30, 175, 130, HAIR)])])
    summary2 = apply_hair_pass(d2)
    assert summary2["applied"] and not summary2["problems"]
    assert [r["name"] for r in summary2["created"]] == \
        ["hair strand 01"]
    assert summary2["created"][0]["hair_role"] == "side"
    assert summary2["withheld"]["hair base"]["reasons"] == \
        ["extends-into-body"]


def test_apply_withholds_already_sectioned_component(tmp_path):
    """Stored base plates double-cover piece sections by
    design; a fused component that already is another
    section must withhold, not duplicate it."""
    from amvcharsplit.hairpass import apply_hair_pass

    specs = _specs() + [
        # piece section already owning the side lock
        ("hair strand 02", [(150, 30, 175, 130, HAIR)])]
    d = _fixture(str(tmp_path), specs)
    summary = apply_hair_pass(d)
    assert summary["applied"] and not summary["problems"]
    names = [r["name"] for r in summary["created"]]
    assert names == ["front hair"]  # side lock not duplicated
    assert "already-sectioned-elsewhere" in \
        summary["withheld"]["hair base"]["reasons"]
    assert _alpha(d, "hair strand 02") == 25 * 100


def test_share_minor_lock_cut_colour_outlier_withheld(tmp_path):
    """Step 14 (cycle 5342): a >=50px lock under 5% of a
    large section was trapped fused forever (full-body
    back hair: 25 such locks, 16,630px).  Own-colour
    share-minors now cut into their own section; a
    colour-outlier share-minor withholds named, debris
    and <50px minors stay counted in small_px."""
    from amvcharsplit.hairpass import apply_hair_pass

    # back hair main 60x300=18000px; own-colour minor lock
    # 10x60=600px (3.2% share); foreign-colour minor
    # 10x60 cloth-coloured; debris speck; 30px small minor
    d = _fixture(str(tmp_path), [
        ("face", [(60, 40, 140, 140, SKIN)]),
        ("back hair", [(10, 20, 70, 320, HAIR),
                       (150, 150, 160, 210, HAIR),
                       (175, 150, 185, 210, CLOTH),
                       (190, 380, 192, 382, HAIR),
                       (100, 350, 105, 356, HAIR)])])
    report = judge_hair_pass(d, str(tmp_path / "out"))
    sec = report["views"]["single"]["sections"]["back hair"]
    assert "minor-locks" in sec["verdicts"]
    assert sorted(c["px"] for c in sec["minor"]) == [600, 600]
    summary = apply_hair_pass(d)
    assert summary["applied"] and not summary["problems"]
    assert [(r["name"], r["pixels"])
            for r in summary["created"]] == \
        [("back hair piece 01", 600)]
    assert summary["withheld"]["back hair"]["reasons"] == \
        ["minor-colour-outlier"]
    assert summary["small_px"]["back hair"] == \
        {"debris": 4, "minor_small": 30}
    assert _alpha(d, "back hair") == 18000 + 600 + 4 + 30
    again = apply_hair_pass(d)
    assert again["created"] == []


def test_share_major_under_px_floor_cut(tmp_path):
    """Cycle 5376: on John's 160px-wide output, hair
    strand 10's 45px component (9.6% of its section) and
    back hair's 32px tip (7.2%) read minor_small under
    the absolute 50px floor and stayed fused.  A
    component major by share (>=5%, >=16px) is censused
    and cut into its own section; a <50px share-minor
    in a large section and a sub-16px speck stay counted
    small."""
    from amvcharsplit.hairpass import apply_hair_pass

    d = _fixture(str(tmp_path), [
        ("face", [(60, 40, 140, 140, SKIN)]),
        # strand: 20x20=400 main + 5x9=45 share-major
        # fragment (10.1%) + 3x3=9 speck
        ("hair strand 01", [(20, 150, 40, 170, HAIR),
                            (60, 150, 65, 159, HAIR),
                            (80, 150, 83, 153, HAIR)]),
        # back hair: 20x20=400 main + 4x8=32 tip (7.4%)
        ("back hair", [(20, 200, 40, 220, HAIR),
                       (60, 200, 64, 208, HAIR)]),
        # hair base: 90x100=9000 main + 5x6=30 share-minor
        # under the px floor -- stays counted small
        ("hair base", [(10, 10, 100, 110, HAIR),
                       (150, 150, 155, 156, HAIR)])])
    report = judge_hair_pass(d, str(tmp_path / "out"))
    secs = report["views"]["single"]["sections"]
    assert [c["px"] for c in
            secs["hair strand 01"]["major"]] == [400, 45]
    assert "fused-locks" in secs["hair strand 01"]["verdicts"]
    assert [c["px"] for c in
            secs["back hair"]["major"]] == [400, 32]
    assert secs["hair base"]["minor"] == []
    summary = apply_hair_pass(d)
    assert summary["applied"] and not summary["problems"]
    created = {r["name"]: r["pixels"]
               for r in summary["created"]}
    assert created == {"hair strand 02": 45,
                       "back hair piece 01": 32}
    assert _alpha(d, "hair strand 01") == 400 + 9
    assert _alpha(d, "back hair") == 400
    assert summary["small_px"]["hair base"] == \
        {"debris": 0, "minor_small": 30}
    again = apply_hair_pass(d)
    assert again["created"] == []


def test_cut_lock_foreign_fringe_trimmed(tmp_path):
    """Cycle 5377: John's front hair pieces 04/05 are gold
    bang tips whose masks claim skin/blush fringe over the
    forehead (piece 05 31% non-hair, QA purity fail) while
    the face plate already claims that fringe underneath;
    the hair is two-tone gold/green.  A cut lock's px far
    from every hair section median, claimed underneath by
    a non-hair section and not line-dark, trim to that
    owner; a green second-tone lock (protected by the
    green section's median) and fringe no section claims
    underneath stay whole."""
    from amvcharsplit.hairpass import apply_hair_pass

    gold = (197, 158, 34, 255)
    green = (60, 162, 38, 255)
    d = _fixture(str(tmp_path), [
        ("face", [(60, 40, 140, 140, SKIN)]),
        # existing green lock section: its median is the
        # second tone's protection
        ("front hair piece 01", [(150, 150, 175, 200, green)]),
        ("front hair", [
            (55, 10, 145, 60, gold),          # main crown
            (70, 70, 85, 85, gold),           # bang tip core
            (85, 70, 90, 85, SKIN),           # skin fringe
            (100, 70, 115, 90, green),        # green lock
            (20, 70, 35, 85, gold),           # side tip core
            (35, 70, 40, 85, SKIN)])])        # unclaimed fringe
    summary = apply_hair_pass(d)
    assert summary["applied"] and not summary["problems"]
    created = {r["name"]: r for r in summary["created"]}
    assert summary["trimmed_px"] == 75
    # bang tip ships its gold core only, fringe named
    tip = [r for r in created.values()
           if r.get("fringe_trim_px") == 75]
    assert len(tip) == 1 and tip[0]["pixels"] == 225
    # green lock and unclaimed-fringe side tip stay whole
    assert sorted(r["pixels"] for r in created.values()) == \
        [225, 300, 300]
    assert _alpha(d, "front hair") == 4500
    again = apply_hair_pass(d)
    assert again["created"] == [] and again["trimmed_px"] == 0
