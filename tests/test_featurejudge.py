"""Queue item 3 step 4: eyelash/glasses/mouth zone judge.

Fixtures replicate the stored patterns measured cycle 5313:
schoolgirl eyelash layers are glasses rings around each iris
while the glasses layer is hair scraps above/below the eyes;
full-body eyelash-l a solid blob, eyelash-r fragments, mouth
centroid offset from the inter-iris centre.  A clean top-band
lash + centred mouth + no glasses must read plausible /
absent-no-frame-evidence -- the judge must not always flag.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.featurejudge import format_report, judge_features

W, H = 200, 300
SKIN = (240, 211, 195, 255)
DARK = (60, 40, 40, 255)
PINK = (240, 170, 200, 255)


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
    src = Image.new("RGB", (W, H), SKIN[:3])
    src_path = os.path.join(root, "source.png")
    src.save(src_path)
    return d, src_path


def _base(lash_l, lash_r, extra=()):
    # face 60..140 x 40..140; iris boxes 75..90 / 110..125,
    # y 80..95 (iw=ih=15, inter-iris centre x=100)
    return [
        ("face", [(60, 40, 140, 140, SKIN)]),
        ("iris-l (full circle)", [(75, 80, 90, 95, DARK)]),
        ("iris-r (full circle)", [(110, 80, 125, 95, DARK)]),
        ("eyelash-l", lash_l),
        ("eyelash-r", lash_r),
        *extra,
    ]


def _judge(tmp_path, specs):
    d, src = _fixture(str(tmp_path), specs)
    report = judge_features(d, src, str(tmp_path / "out"))
    assert report["problems"] == [], format_report(report)
    return report["views"]["single"]


def test_ring_lash_and_foreign_glasses_flagged(tmp_path):
    # eyelash = ring around the iris box (top+side+bottom
    # bars), glasses = bangs mass above + cheek mass below
    ring_l = [(73, 78, 92, 82, DARK), (73, 82, 76, 93, DARK),
              (89, 82, 92, 93, DARK), (73, 93, 92, 97, DARK)]
    ring_r = [(108, 78, 127, 82, DARK), (108, 82, 111, 93, DARK),
              (124, 82, 127, 93, DARK), (108, 93, 127, 97, DARK)]
    view = _judge(tmp_path, _base(ring_l, ring_r, extra=[
        ("glasses", [(70, 55, 95, 68, DARK),
                      (65, 100, 85, 125, DARK)]),
        ("mouth", [(94, 115, 106, 122, DARK)]),
    ]))
    assert "ring-or-lower-mass" in view["eyelash"]["l"]["flags"]
    assert "ring-or-lower-mass" in view["eyelash"]["r"]["flags"]
    assert view["glasses"]["flags"] == ["foreign-mass"]
    assert view["glasses"]["foreign_frac"] == 1.0
    assert view["mouth"]["flags"] == ["plausible"]


def test_blob_fragmented_lash_and_offset_mouth(tmp_path):
    blob = [(73, 70, 87, 84, DARK)]  # solid diamond stand-in
    frags = [(108, 76, 118, 79, DARK), (120, 78, 127, 81, DARK),
             (112, 92, 120, 95, DARK), (128, 98, 133, 103, DARK)]
    view = _judge(tmp_path, _base(blob, frags, extra=[
        ("mouth", [(112, 118, 126, 126, DARK)]),
    ]))
    assert "solid-blob" in view["eyelash"]["l"]["flags"]
    assert "fragmented" in view["eyelash"]["r"]["flags"]
    # no glasses layer and no dark frame claimed by lashes in
    # the source (blank skin source) -> no frame evidence
    assert view["glasses"]["flags"] == [
        "absent-no-frame-evidence"]
    assert "offset" in view["mouth"]["flags"]
    assert view["mouth"]["dx_iris_widths"] >= 0.35


def test_clean_features_plausible(tmp_path):
    top_l = [(73, 76, 92, 80, DARK)]
    top_r = [(108, 76, 127, 80, DARK)]
    view = _judge(tmp_path, _base(top_l, top_r, extra=[
        ("mouth", [(94, 115, 106, 122, DARK)]),
    ]))
    assert view["eyelash"]["l"]["flags"] == ["top-band"]
    assert view["eyelash"]["r"]["flags"] == ["top-band"]
    assert view["mouth"]["flags"] == ["plausible"]
    assert view["mouth"]["unclaimed_candidate_px"] == 0


def test_missing_mouth_and_size_mismatch(tmp_path):
    top_l = [(73, 76, 92, 80, DARK)]
    top_r = [(108, 76, 127, 80, DARK)]
    view = _judge(tmp_path, _base(top_l, top_r))
    assert view["mouth"]["flags"] == ["missing"]

    d, _src = _fixture(str(tmp_path / "b"),
                       _base(top_l, top_r))
    bad = tmp_path / "bad.png"
    Image.new("RGB", (50, 50), SKIN[:3]).save(str(bad))
    report = judge_features(d, str(bad), str(tmp_path / "out2"))
    assert any("zones do not map" in p
               for p in report["problems"])


BROWN = (110, 70, 60, 255)


def _alpha(d, name):
    man = json.load(open(os.path.join(d, "manifest.json")))
    rec = next((l for l in man["layers"] if l["name"] == name),
               None)
    if rec is None:
        return None
    img = Image.open(os.path.join(d, rec["file"])).convert("RGBA")
    return sum(1 for a in img.getchannel("A").getdata() if a > 10)


def test_apply_carve_moves_foreign_keeps_in_band(tmp_path):
    """Foreign bangs/cheek scraps move to front hair where
    unclaimed; the in-band temple component stays in
    glasses; re-apply moves nothing more."""
    import inspect

    from amvcharsplit.featurejudge import apply_glasses_carve
    from amvcharsplit.split import split_image, split_sheet

    top_l = [(73, 76, 92, 80, DARK)]
    top_r = [(108, 76, 127, 80, DARK)]
    d, src = _fixture(str(tmp_path), _base(top_l, top_r, extra=[
        ("front hair", [(60, 40, 140, 55, BROWN),
                        (70, 55, 80, 60, BROWN)]),
        ("glasses", [(70, 55, 95, 68, BROWN),
                     (65, 100, 85, 125, BROWN),
                     (128, 82, 140, 90, BROWN)]),
        ("mouth", [(94, 115, 106, 122, DARK)]),
    ]))
    summary = apply_glasses_carve(d, src)
    assert summary["applied"], summary["problems"]
    # foreign 25*13 + 20*25 = 825; 10*5 already front hair
    assert summary["moved_px"] == 775
    assert summary["overlap_skipped_px"] == 50
    assert summary["withheld_px"] == 0
    assert _alpha(d, "glasses") == 12 * 8  # in-band stays
    assert _alpha(d, "front hair") == 80 * 15 + 50 + 775
    assert summary["records"]["glasses"]["pixels"] == 96
    again = apply_glasses_carve(d, src)
    assert again["moved_px"] == 0

    assert inspect.signature(
        split_image).parameters["clean_glasses"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_glasses=True)
    except ValueError as e:
        raise AssertionError(f"clean_glasses refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_glasses"' in src_text
    assert 'manifest["glasses_carve"]' in src_text


def test_apply_carve_withholds_and_removes_emptied(tmp_path):
    """No front-hair receiver or a foreign-coloured mass
    withholds whole; a carve that empties glasses removes
    the section and names it."""
    from amvcharsplit.featurejudge import apply_glasses_carve

    top_l = [(73, 76, 92, 80, DARK)]
    top_r = [(108, 76, 127, 80, DARK)]
    scraps = [(70, 55, 95, 68, BROWN), (65, 100, 85, 125, BROWN)]

    d, src = _fixture(str(tmp_path / "a"),
                      _base(top_l, top_r, extra=[
                          ("glasses", scraps)]))
    summary = apply_glasses_carve(d, src)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["withheld"]["glasses"]["reasons"] == {
        "no-front-hair-receiver": 825}
    assert _alpha(d, "glasses") == 825

    blue = [(x0, y0, x1, y1, (40, 60, 220, 255))
            for x0, y0, x1, y1, _c in scraps]
    d, src = _fixture(str(tmp_path / "b"),
                      _base(top_l, top_r, extra=[
                          ("front hair",
                           [(60, 40, 140, 55, BROWN)]),
                          ("glasses", blue)]))
    summary = apply_glasses_carve(d, src)
    assert summary["moved_px"] == 0
    assert summary["withheld"]["glasses"]["reasons"] == {
        "receiver-colour-mismatch": 825}
    assert _alpha(d, "glasses") == 825

    d, src = _fixture(str(tmp_path / "c"),
                      _base(top_l, top_r, extra=[
                          ("front hair",
                           [(60, 40, 140, 55, BROWN)]),
                          ("glasses", scraps)]))
    summary = apply_glasses_carve(d, src)
    assert summary["moved_px"] == 825
    assert summary["removed_sections"] == ["glasses"]
    assert _alpha(d, "glasses") is None
    assert _alpha(d, "front hair") == 80 * 15 + 825


RING_L = [(73, 78, 92, 82, DARK), (73, 82, 76, 93, DARK),
          (89, 82, 92, 93, DARK), (73, 93, 92, 97, DARK)]
RING_R = [(108, 78, 127, 82, DARK), (108, 82, 111, 93, DARK),
          (124, 82, 127, 93, DARK), (108, 93, 127, 97, DARK)]
# iris y 80..95, top band y < 83.75: ring px per side are
# side bars rows 84..92 (2*3*9) + bottom bar (19*4) = 130;
# kept top bar 76 + side rows 82..83 (12) = 88


def test_apply_ring_separation_moves_ring_keeps_top(tmp_path):
    """Both lashes ring + glasses foreign-mass: mid+bottom
    ring px move to glasses, top band stays in eyelash;
    absent glasses is created as its own section;
    re-apply moves nothing more."""
    import inspect

    from amvcharsplit.featurejudge import (
        apply_lash_ring_separation)
    from amvcharsplit.split import split_image, split_sheet

    d, src = _fixture(str(tmp_path / "a"),
                      _base(RING_L, RING_R, extra=[
                          ("glasses", [(70, 55, 95, 68, DARK),
                                       (65, 100, 85, 125,
                                        DARK)]),
                          ("mouth", [(94, 115, 106, 122,
                                      DARK)]),
                      ]))
    summary = apply_lash_ring_separation(d, src)
    assert summary["applied"], summary["problems"]
    assert summary["moved_px"] == 260
    assert summary["withheld_px"] == 0
    assert _alpha(d, "eyelash-l") == 88
    assert _alpha(d, "eyelash-r") == 88
    assert _alpha(d, "glasses") == 825 + 260
    assert summary["records"]["glasses"]["pixels"] == 1085
    again = apply_lash_ring_separation(d, src)
    assert again["moved_px"] == 0

    d, src = _fixture(str(tmp_path / "b"),
                      _base(RING_L, RING_R, extra=[
                          ("mouth", [(94, 115, 106, 122,
                                      DARK)]),
                      ]))
    summary = apply_lash_ring_separation(d, src)
    assert summary["applied"], summary["problems"]
    assert summary["moved_px"] == 260
    assert [r["name"] for r in summary["created"]] == [
        "glasses"]
    assert summary["created"][0]["parent"] == "face"
    assert _alpha(d, "glasses") == 260
    assert _alpha(d, "eyelash-l") == 88

    # carve-first stack: glasses is a 96px in-band temple
    # scrap (plausible, smaller than the 260px ring mass)
    # -- the frame is still in the lashes, separation runs
    d, src = _fixture(str(tmp_path / "c"),
                      _base(RING_L, RING_R, extra=[
                          ("glasses", [(128, 82, 140, 90,
                                        DARK)]),
                          ("mouth", [(94, 115, 106, 122,
                                      DARK)]),
                      ]))
    summary = apply_lash_ring_separation(d, src)
    assert summary["moved_px"] == 260
    assert _alpha(d, "glasses") == 96 + 260

    assert inspect.signature(
        split_image).parameters["clean_lash_ring"].default \
        is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_lash_ring=True)
    except ValueError as e:
        raise AssertionError(f"clean_lash_ring refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_lash_ring"' in src_text
    assert 'manifest["lash_ring"]' in src_text


def test_apply_ring_separation_withholds_one_sided(tmp_path):
    """Glasses-free pattern (blob one side, ring the
    other): no frame evidence, ring px withheld whole,
    nothing moves and no glasses section is invented."""
    from amvcharsplit.featurejudge import (
        apply_lash_ring_separation)

    blob = [(73, 70, 87, 84, DARK)]
    d, src = _fixture(str(tmp_path), _base(blob, RING_R, extra=[
        ("mouth", [(94, 115, 106, 122, DARK)]),
    ]))
    summary = apply_lash_ring_separation(d, src)
    assert summary["applied"], summary["problems"]
    assert summary["moved_px"] == 0
    assert summary["created"] == []
    assert _alpha(d, "glasses") is None
    assert summary["withheld"]["eyelash-r"]["reasons"] == {
        "frame-evidence-incomplete": 130}

    # a plausible glasses section larger than the ring
    # mass already holds the frame: lower-lash mass is
    # not moved into it on suspicion
    d, src = _fixture(str(tmp_path / "b"),
                      _base(RING_L, RING_R, extra=[
                          ("glasses", [(60, 80, 140, 95,
                                        DARK)]),
                          ("mouth", [(94, 115, 106, 122,
                                      DARK)]),
                      ]))
    summary = apply_lash_ring_separation(d, src)
    assert summary["moved_px"] == 0
    assert summary["withheld_px"] == 260


def test_apply_mouth_foreign_removal(tmp_path):
    """Offset + edge-touching mouth (the full-body jaw/neck
    shadow scrap, cycle 5319 crops) is removed whole and
    named; px the face does not claim move to the face;
    re-apply removes nothing more."""
    import inspect

    from amvcharsplit.featurejudge import (
        apply_mouth_foreign_removal)
    from amvcharsplit.split import split_image, split_sheet

    top_l = [(73, 76, 92, 80, DARK)]
    top_r = [(108, 76, 127, 80, DARK)]
    # face 60..140 x 40..140; mouth 124..146 x 118..132:
    # centroid x=135, dx=(135-100)/15=2.33 (offset), right
    # part hangs past the face edge (edge-touching)
    d, src = _fixture(str(tmp_path), _base(top_l, top_r, extra=[
        ("mouth", [(124, 118, 146, 132, DARK)]),
    ]))
    view = judge_features(d, src, str(tmp_path / "out"))[
        "views"]["single"]
    assert "foreign-mass" in view["mouth"]["flags"]
    summary = apply_mouth_foreign_removal(d, src)
    assert summary["applied"], summary["problems"]
    assert summary["removed_sections"] == ["mouth"]
    assert _alpha(d, "mouth") is None
    # 6*14 px past the face edge move to the face plate
    assert summary["moved_px"] == 84
    assert summary["overlap_skipped_px"] == 22 * 14 - 84
    assert _alpha(d, "face") == 80 * 100 + 84
    assert any("mouth-missing" in x
               for x in summary["defects"])
    again = apply_mouth_foreign_removal(d, src)
    assert again["removed_sections"] == []
    assert again["moved_px"] == 0

    assert inspect.signature(
        split_image).parameters["clean_mouth"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_mouth=True)
    except ValueError as e:
        raise AssertionError(f"clean_mouth refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_mouth"' in src_text
    assert 'manifest["mouth_foreign"]' in src_text


def test_apply_mouth_withholds_interior_and_centred(tmp_path):
    """Offset-but-interior (3/4-view mouth) and
    centred-but-edge-touching (open mouth at the chin)
    withhold whole; a plausible mouth is kept."""
    from amvcharsplit.featurejudge import (
        apply_mouth_foreign_removal)

    top_l = [(73, 76, 92, 80, DARK)]
    top_r = [(108, 76, 127, 80, DARK)]

    d, src = _fixture(str(tmp_path / "a"),
                      _base(top_l, top_r, extra=[
                          ("mouth", [(112, 118, 126, 126,
                                      DARK)]),
                      ]))
    summary = apply_mouth_foreign_removal(d, src)
    assert summary["applied"] and summary["moved_px"] == 0
    assert summary["removed_sections"] == []
    assert summary["withheld"]["mouth"]["reasons"] == {
        "offset-interior": 14 * 8}
    assert _alpha(d, "mouth") == 14 * 8

    d, src = _fixture(str(tmp_path / "b"),
                      _base(top_l, top_r, extra=[
                          ("mouth", [(94, 126, 106, 140,
                                      DARK)]),
                      ]))
    summary = apply_mouth_foreign_removal(d, src)
    assert summary["removed_sections"] == []
    assert summary["withheld"]["mouth"]["reasons"] == {
        "edge-touching-centred": 12 * 14}
    assert _alpha(d, "mouth") == 12 * 14

    d, src = _fixture(str(tmp_path / "c"),
                      _base(top_l, top_r, extra=[
                          ("mouth", [(94, 115, 106, 122,
                                      DARK)]),
                      ]))
    summary = apply_mouth_foreign_removal(d, src)
    assert summary["removed_sections"] == []
    assert summary["withheld"]["mouth"]["reasons"] == {
        "plausible": 12 * 7}
    assert _alpha(d, "mouth") == 12 * 7
