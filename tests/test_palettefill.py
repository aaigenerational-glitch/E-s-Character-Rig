"""Queue item 4 step 3: palette-band flat fill.

Fixtures replicate the stored patterns probed cycle
5328: skirt pleat chambers carrying hundreds of
unique colours of gradient noise through one shade
band (schoolgirl skirt 359-485 unique/chamber -- fill
must flatten to the band, line px untouched); a face
region spanning two palette bands with no line
(schoolgirl face colour-leak-suspect -- withheld
whole); an iris gradient (detail-bearing feature
section -- withheld, eye gradient not flattened).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from amvcharsplit.palettefill import (format_report,
                                      judge_palette_fill)

W, H = 200, 500
LINE = (20, 15, 15)


def _fixture(root):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    src = Image.new("RGB", (W, H), (255, 255, 255))
    px = src.load()
    # skirt: pink chamber with gradient noise, blue
    # chamber, dark dividing line with a 1px break
    for y in range(300, 480):
        for x in range(40, 100):
            px[x, y] = (215 + (x * 7 + y) % 25,
                        120 + (x + y * 3) % 18, 140)
        for x in range(100, 160):
            px[x, y] = (120, 150 + (x * 5 + y) % 20,
                        215 + (x + y) % 22)
    for y in range(300, 480):
        if y == 390:
            continue
        for x in (99, 100):
            px[x, y] = LINE
    # face: pale top, saturated bottom, no line
    for y in range(0, 100):
        for x in range(40, 160):
            px[x, y] = (240, 205, 205)
    for y in range(100, 200):
        for x in range(40, 160):
            px[x, y] = (215, 40, 40)
    # iris: saturated gradient block
    for y in range(210, 250):
        for x in range(40, 80):
            px[x, y] = (60 + (x - 40) * 4, 80, 200)
    src_path = os.path.join(root, "source.png")
    src.save(src_path)
    specs = [("skirt", (40, 300, 160, 480)),
             ("face", (40, 0, 160, 200)),
             ("iris-l (full circle)", (40, 210, 80, 250))]
    layers = []
    for i, (name, (x0, y0, x1, y1)) in enumerate(specs):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ipx = img.load()
        for y in range(y0, y1):
            for x in range(x0, x1):
                ipx[x, y] = px[x, y] + (255,)
        fname = f"layers/L{i:03d}.png"
        img.save(os.path.join(d, fname))
        layers.append({"name": name, "file": fname})
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": src_path,
                   "canvas": {"width": W, "height": H},
                   "layers": layers}, f)
    return d


def test_fill_flattens_chambers_and_withholds(tmp_path):
    import numpy as np
    d = _fixture(str(tmp_path))
    out_dir = str(tmp_path / "out")
    report = judge_palette_fill(d, out_dir)
    assert report["problems"] == []
    sections = report["views"]["single"]["sections"]
    skirt = sections["skirt"]
    assert skirt["fill"] == "filled"
    assert skirt["repainted_px"] > 10000
    for region in skirt["regions"]:
        assert region["fill"] == "filled"
        assert region["unique_before"] > 50
        assert region["unique_after"] <= len(region["bands"])
    face = sections["face"]
    assert face["fill"] == "withheld-colour-leak-suspect"
    assert face["repainted_px"] == 0
    iris = sections["iris-l (full circle)"]
    assert iris["fill"] == "withheld-feature-section"
    # filled plate: alpha identical, line px identical,
    # chamber interior flattened
    stored = np.array(Image.open(os.path.join(
        d, "layers/L000.png")).convert("RGBA"))
    filled = np.array(Image.open(os.path.join(
        out_dir, skirt["filled_file"])).convert("RGBA"))
    assert (filled[:, :, 3] == stored[:, :, 3]).all()
    assert (filled[320, 99] == stored[320, 99]).all()
    chamber = filled[310:470, 45:95, :3].reshape(-1, 3)
    assert len(np.unique(chamber, axis=0)) <= 5
    assert "palette-band flat fill" in format_report(report)


def test_missing_source(tmp_path):
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    report = judge_palette_fill(d, str(tmp_path / "out"))
    assert report["problems"]
    assert "source image missing" in report["problems"][0]
    assert report["views"] == {}


def test_apply_flattens_in_place_and_withholds(tmp_path):
    """Cycle 5329 wiring: apply copies filled plates
    over the written layers; withheld face/iris plates
    stay byte-identical, alpha never changes, and the
    flag is default-off + sheet-accepted."""
    import hashlib
    import inspect

    import numpy as np

    from amvcharsplit.palettefill import apply_palette_fill
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path))

    def digest(fname):
        with open(os.path.join(d, fname), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    before = {f: digest(f) for f in
              ("layers/L000.png", "layers/L001.png",
               "layers/L002.png")}
    alpha_before = np.array(Image.open(os.path.join(
        d, "layers/L000.png")).convert("RGBA"))[:, :, 3]
    summary = apply_palette_fill(d)
    assert summary["applied"] and not summary["problems"]
    assert summary["filled_sections"]["skirt"] > 10000
    assert summary["repainted_px"] == \
        summary["filled_sections"]["skirt"]
    assert summary["withheld"]["face"]["reasons"] == \
        ["withheld-colour-leak-suspect"]
    assert summary["withheld"][
        "iris-l (full circle)"]["reasons"] == \
        ["withheld-feature-section"]
    assert digest("layers/L000.png") != before["layers/L000.png"]
    assert digest("layers/L001.png") == before["layers/L001.png"]
    assert digest("layers/L002.png") == before["layers/L002.png"]
    after = np.array(Image.open(os.path.join(
        d, "layers/L000.png")).convert("RGBA"))
    assert (after[:, :, 3] == alpha_before).all()
    chamber = after[310:470, 45:95, :3].reshape(-1, 3)
    assert len(np.unique(chamber, axis=0)) <= 5
    # re-apply is stable: already-flat regions repaint
    # to the same bands, withheld stay withheld
    again = apply_palette_fill(d)
    assert again["applied"]
    assert digest("layers/L001.png") == before["layers/L001.png"]

    assert inspect.signature(split_image).parameters[
        "clean_palette_fill"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_palette_fill=True)
    except ValueError as e:
        raise AssertionError(f"clean_palette_fill refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_palette_fill"' in src_text
    assert 'manifest["palette_fill"]' in src_text


def test_apply_judge_problem_applies_nothing(tmp_path):
    from amvcharsplit.palettefill import apply_palette_fill

    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    summary = apply_palette_fill(d)
    assert not summary["applied"]
    assert summary["problems"]
    assert summary["repainted_px"] == 0


def test_palette_lock_finish_snaps_hole_only():
    """Verdict 11: raw inpaint hole -> part's cel bands; visible
    and outside-hole px byte-identical."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish
    src = np.zeros((60, 60, 3), dtype=np.uint8)
    src[:, :30] = (220, 130, 150)   # visible pink band
    src[:30, 30:] = (150, 70, 90)   # visible shade band
    vis = np.zeros((60, 60), bool)
    vis[:, :30] = True
    vis[:30, 30:] = True
    hole = ~vis
    out = src.copy()
    # airbrush gradient smear inside the hole
    for y in range(30, 60):
        for x in range(30, 60):
            out[y, x] = (180 + x - 30, 100 + y - 30, 120)
    before = out.copy()
    locked, info = palette_lock_finish(out, hole, vis, src)
    assert info["applied"] and info["snapped_px"] == int(hole.sum())
    assert info["bands"] >= 2
    uniq = {tuple(c) for c in locked[hole].reshape(-1, 3)}
    assert len(uniq) <= info["bands"]  # gradient gone, cel bands
    assert (locked[vis] == before[vis]).all()
    assert (out == before).all()  # input not mutated


def test_palette_lock_finish_withholds_thin_evidence():
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish
    src = np.full((20, 20, 3), 200, dtype=np.uint8)
    vis = np.zeros((20, 20), bool)
    vis[:5, :5] = True  # 25px visible: too little to sample
    hole = ~vis
    locked, info = palette_lock_finish(src.copy(), hole, vis, src)
    assert not info["applied"]
    assert (locked == src).all()


def test_reink_finish_restores_line_palette_lock_erased():
    """Verdict 11 second half: palette-lock snaps the hole's dark
    line continuation to a cel band; re-ink redraws the strong
    line-map path in the part's sampled ink colour, visible and
    outside-hole px byte-identical."""
    import numpy as np
    from amvcharsplit.palettefill import (palette_lock_finish,
                                          reink_finish)
    src = np.zeros((60, 80, 3), dtype=np.uint8)
    src[:] = (220, 130, 150)          # pink cel band
    src[28:32, :] = (40, 25, 35)      # ink line across the part
    vis = np.zeros((60, 80), bool)
    vis[:, :30] = True
    vis[:, 50:] = True
    hole = ~vis                       # occluder band x30-49
    line = np.zeros((60, 80), bool)
    line[28:32, :] = True
    out = src.copy()
    out[hole] = (200, 120, 140)       # inpaint smear, line gone
    # Production passes line_mask (ink excluded from bands,
    # 5410); without it the 6.7% ink band bridges itself
    # since cycle 5423 and there is nothing to re-ink.
    locked, plock = palette_lock_finish(out, hole, vis, src,
                                        line_mask=line)
    assert plock["applied"]
    # palette-lock alone leaves no ink in the hole
    assert (locked[28:32, 35:45] > 100).all()
    inked, info = reink_finish(locked, hole, vis, src, line)
    assert info["applied"] and info["ink_px"] > 0
    assert info["ink_rgb"] == [40, 25, 35]
    # near-edge continuation restored at the line's own rows,
    # and stub bridging (cycle 5399) closes the centre TELEA
    # diffusion could not reach across the 20px occluder
    assert (inked[29:31, 30:33] == (40, 25, 35)).all()
    assert (inked[29:31, 47:50] == (40, 25, 35)).all()
    assert info["bridged_pairs"] == 1 and info["bridged_px"] > 0
    assert (inked[29:31, 38:42] == (40, 25, 35)).all()
    assert (inked[10, 35:45] == locked[10, 35:45]).all()
    assert (inked[vis] == locked[vis]).all()
    assert (locked[hole] != inked[hole]).any()
    # input not mutated
    assert (locked[29:31, 30:33] > 100).all()


def test_reink_finish_withholds_without_line_evidence():
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src = np.full((40, 40, 3), 200, dtype=np.uint8)
    vis = np.zeros((40, 40), bool)
    vis[:, :20] = True
    hole = ~vis
    line = np.zeros((40, 40), bool)   # no line px at all
    out, info = reink_finish(src.copy(), hole, vis, src, line)
    assert not info["applied"] and info["ink_px"] == 0
    assert (out == src).all()


def _wide_gap_fixture():
    import numpy as np
    src = np.full((80, 120, 3), (240, 200, 180), np.uint8)
    src[38:41, :] = (30, 20, 20)      # line across the part
    vis = np.ones((80, 120), bool)
    hole = np.zeros((80, 120), bool)
    hole[:, 40:80] = True             # 40px occluder
    vis &= ~hole
    line = np.zeros((80, 120), bool)
    line[38:41, :] = True
    out = src.copy()
    out[hole] = (240, 200, 180)       # palette-locked cel, no ink
    return src, vis, hole, line, out


def test_reink_bridges_wide_gap_stub_pair():
    """Cycle 5399: TELEA inked only 2px each side of a 40px
    occluder; aligned stub ends now bridge the centre in ink,
    visible px byte-identical."""
    from amvcharsplit.palettefill import reink_finish
    src, vis, hole, line, out = _wide_gap_fixture()
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["applied"] and info["bridged_pairs"] == 1
    assert info["stub_ends"] == 2 and info["stub_unpaired"] == 0
    assert (inked[39, 40:80] == (30, 20, 20)).all()  # centre closed
    assert (inked[10, 40:80] == (240, 200, 180)).all()
    assert (inked[vis] == out[vis]).all()
    assert (out[39, 60] == (240, 200, 180)).all()    # input intact


def test_reink_wide_touch_cluster_does_not_crash():
    """Cycle 5426: a long line running along the hole edge
    touches in a cluster wider than the +-16px stub crop;
    indexing the crop at xs-x0 ran off it (fresh neck,
    cycle 5425: index 33, size 33) and re-ink was skipped
    for the whole part.  Crop now spans the cluster."""
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src = np.full((120, 160, 3), 200, np.uint8)
    hole = np.zeros((120, 160), bool)
    hole[50:80, 60:100] = True
    vis = np.ones((120, 160), bool)
    vis[hole] = False
    line = np.zeros((120, 160), bool)
    line[40:50, 20:141] = True
    line[80:90, 20:141] = True
    src[line] = (20, 20, 20)
    out = src.copy()
    out[hole] = (200, 200, 200)
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["applied"] and info["bridged_pairs"] == 1
    assert (inked[65, 79:82] == (20, 20, 20)).all()
    assert (inked[vis] == out[vis]).all()


def test_reink_refuses_misaligned_stub_pair():
    """A vertical stub facing a horizontal one across the hole
    must not be bridged -- signed outward tangents guard
    against diagonal cuts (linestub lesson)."""
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src = np.full((80, 120, 3), (240, 200, 180), np.uint8)
    src[38:41, :40] = (30, 20, 20)    # horizontal, left of hole
    src[:, 97:100] = (30, 20, 20)     # vertical, right of hole
    vis = np.ones((80, 120), bool)
    hole = np.zeros((80, 120), bool)
    hole[:, 40:80] = True
    vis &= ~hole
    line = np.zeros((80, 120), bool)
    line[38:41, :40] = True
    line[:, 97:100] = True
    out = src.copy()
    out[hole] = (240, 200, 180)
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["bridged_pairs"] == 0
    assert (inked[39, 55:75] == (240, 200, 180)).all()


def test_reink_single_stub_stays_unpaired():
    """One stub end only: counted unpaired, no invented line
    across the hole centre."""
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src, vis, hole, line, out = _wide_gap_fixture()
    line[:, 80:] = False              # right stub evidence gone
    src[38:41, 80:] = (240, 200, 180)
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["bridged_pairs"] == 0 and info["stub_unpaired"] >= 1
    assert (inked[39, 55:75] == (240, 200, 180)).all()


def test_flat_primary_finish_bridges_mostly_occluded_part():
    """Cycle 5400: hole >2x visible (back hair / far leg) took
    flat fill + near-edge darkening only -- a line crossing
    behind the occluder stayed broken across the centre and
    ink was 0.35x flat, never sampled.  Flat-primary now gets
    the verdict-11 re-ink finish: sampled ink, stub bridging."""
    import numpy as np
    from amvcharsplit.palettefill import flat_primary_finish
    src = np.full((80, 160, 3), (240, 200, 180), np.uint8)
    src[38:41, :] = (30, 20, 20)
    vis = np.zeros((80, 160), bool)
    vis[:, :20] = True
    vis[:, 140:] = True
    hole = ~vis                    # 120px occluder, hole 3x vis
    assert hole.sum() > 2 * vis.sum()
    line = np.zeros((80, 160), bool)
    line[38:41, :] = True
    out, info = flat_primary_finish(
        src, hole, vis, src, line,
        np.array([240, 200, 180], np.uint8))
    assert info["applied"] and info["bridged_pairs"] == 1
    assert info["ink_rgb"] == [30, 20, 20]
    assert info["fallback_dark_px"] == 0
    # centre closed in sampled ink, not 0.35x flat (84,70,63)
    assert (out[39, 20:140] == (30, 20, 20)).all()
    assert (out[10, 20:140] == (240, 200, 180)).all()
    assert (out[vis] == src[vis]).all()
    assert (src[39, 80] == (30, 20, 20)).all()  # input intact


def test_flat_primary_finish_thin_line_evidence_falls_back():
    """Too little visible line to sample ink (<20px): re-ink
    withholds and the old near-edge darkening still runs, no
    invented bridge across the centre."""
    import numpy as np
    from amvcharsplit.palettefill import flat_primary_finish
    src = np.full((80, 120, 3), (240, 200, 180), np.uint8)
    src[38:41, :6] = (30, 20, 20)
    vis = np.zeros((80, 120), bool)
    vis[:, :6] = True              # 18 visible line px
    hole = ~vis
    line = np.zeros((80, 120), bool)
    line[38:41, :] = True
    out, info = flat_primary_finish(
        src, hole, vis, src, line,
        np.array([240, 200, 180], np.uint8))
    assert not info["applied"] and info["bridged_pairs"] == 0
    assert info["fallback_dark_px"] > 0
    assert (out[39, 60:100] == (240, 200, 180)).all()
    assert (out[vis] == src[vis]).all()


def test_reink_bridge_follows_line_curvature():
    """Cycle 5401: the 5399/5400 bridge was a straight chord --
    on a curved line (hair strand, skirt hem) it kinked at
    both touch points and cut the corner (parabola fixture,
    50px occluder: chord inked y35-38 at centre, the line's
    own continuation runs y29-31).  Tangent-ray intersection
    gives a quadratic Bezier, tangent-continuous both ends."""
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src = np.full((90, 170, 3), (240, 200, 180), np.uint8)
    line = np.zeros((90, 170), bool)
    for x in range(170):
        y = int(round(30 + 0.01 * (x - 85) ** 2))
        line[y - 1:y + 2, x] = True
    src[line] = (30, 20, 20)
    hole = np.zeros((90, 170), bool)
    hole[:, 60:110] = True
    vis = ~hole
    out = src.copy()
    out[hole] = (240, 200, 180)
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["bridged_pairs"] == 1 and info["curved_pairs"] == 1
    centre = np.nonzero(
        (inked[:, 85] == (30, 20, 20)).all(axis=1))[0]
    assert len(centre) and centre.min() >= 27
    assert centre.max() <= 32          # on the parabola, not chord
    assert (inked[36, 80:91] == (240, 200, 180)).all()  # no chord
    assert (inked[vis] == out[vis]).all()


def test_reink_straight_bridge_stays_chord():
    """Near-parallel tangent rays (straight line) withhold the
    Bezier -- the chord is already tangent-continuous and a
    far intersection would bow it."""
    from amvcharsplit.palettefill import reink_finish
    src, vis, hole, line, out = _wide_gap_fixture()
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["bridged_pairs"] == 1 and info["curved_pairs"] == 0
    assert (inked[39, 40:80] == (30, 20, 20)).all()


def _thick_line_fixture(left_rows, right_rows):
    import numpy as np
    src = np.full((90, 140, 3), (240, 200, 180), np.uint8)
    line = np.zeros((90, 140), bool)
    line[left_rows, :40] = True
    line[right_rows, 80:] = True
    src[line] = (30, 20, 20)
    hole = np.zeros((90, 140), bool)
    hole[:, 40:80] = True
    vis = ~hole
    out = src.copy()
    out[hole] = (240, 200, 180)
    return src, vis, hole, line, out


def test_reink_bridge_keeps_thick_line_width():
    """Cycle 5402: stamp radius came from the smaller touch
    count capped at 2 -- a 7px outline bridged 3px wide at
    the occluder centre, necking down behind it.  Half-width
    now comes from the visible line's distance transform."""
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src, vis, hole, line, out = _thick_line_fixture(
        slice(36, 43), slice(36, 43))       # 7px line
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["bridged_pairs"] == 1
    assert info["tapered_pairs"] == 0
    centre = np.nonzero(
        (inked[:, 60] == (30, 20, 20)).all(axis=1))[0]
    assert centre.min() == 36 and centre.max() == 42
    assert (inked[vis] == out[vis]).all()


def test_reink_bridge_tapers_between_stub_widths():
    """A strand tapering 7px -> 3px across the occluder keeps
    tapering (radius interpolates stub to stub) instead of
    stepping to the thinner width at the hole edge."""
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src, vis, hole, line, out = _thick_line_fixture(
        slice(36, 43), slice(38, 41))       # 7px -> 3px
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["bridged_pairs"] == 1
    assert info["tapered_pairs"] == 1
    centre = np.nonzero(
        (inked[:, 60] == (30, 20, 20)).all(axis=1))[0]
    # midway radius (3+1)/2 = 2 -> 5px wide, rows 37-41
    assert centre.min() == 37 and centre.max() == 41
    assert (inked[vis] == out[vis]).all()


def test_reink_bridge_ignores_neighbouring_strand():
    """Cycle 5404: the stub direction came from the centroid of
    ALL visible line px within 16px, so a parallel hair strand
    8px above the line dragged both tangents down and a straight
    line bridged as a bow (centre rows 42-44, not 38-40).
    Direction now comes from the stub's own connected component."""
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src, vis, hole, line, out = _thick_line_fixture(
        slice(38, 41), slice(38, 41))
    line[30:33, :37] = True        # parallel strand, own comp
    line[30:33, 83:] = True
    src[line] = (30, 20, 20)
    out = src.copy()
    out[hole] = (240, 200, 180)
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["bridged_pairs"] == 1 and info["curved_pairs"] == 0
    centre = np.nonzero(
        (inked[:, 60] == (30, 20, 20)).all(axis=1))[0]
    assert centre.min() == 38 and centre.max() == 40
    assert (inked[vis] == out[vis]).all()


def test_reink_bridge_ink_is_per_line_not_part_median():
    """Cycle 5405: ink was the median of ALL visible line px
    -- the outline colour -- so a red detail line under a
    black outline bridged across the occluder in black.
    Each bridge now paints its own stubs' sampled ink, and
    the near-edge continuation its nearest line px colour."""
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src = np.full((80, 140, 3), (240, 200, 180), np.uint8)
    line = np.zeros((80, 140), bool)
    line[20:27, :] = True              # black outline, majority
    src[line] = (25, 25, 25)
    line[38:41, :] = True              # red detail line
    src[38:41, :] = (200, 30, 40)
    hole = np.zeros((80, 140), bool)
    hole[:, 40:80] = True
    vis = ~hole
    out = src.copy()
    out[hole] = (240, 200, 180)
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["bridged_pairs"] == 2
    assert (inked[39, 60] == (200, 30, 40)).all()   # red stays red
    assert (inked[23, 60] == (25, 25, 25)).all()    # outline black
    assert (inked[39, 42] == (200, 30, 40)).all()   # near-edge too
    assert (inked[vis] == out[vis]).all()


def test_reink_crossing_lines_pair_by_direction_not_distance():
    """Cycle 5406: two lines crossing behind the occluder
    (hair strands, crossed straps) paired nearest-first --
    the horizontal arms (gap 41, cos 0.936) beat the true
    diagonal continuations (gap 44, cos 1.0), so the bridges
    bowed into two parallel lines and never crossed at the
    centre.  Pairing cost now ranks tangent alignment above
    a small gap advantage."""
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src = np.full((100, 160, 3), (240, 200, 180), np.uint8)
    line = np.zeros((100, 160), bool)
    for x in range(160):
        y1 = int(round(20 + 0.375 * x))
        y2 = int(round(80 - 0.375 * x))
        line[y1 - 1:y1 + 2, x] = True
        line[y2 - 1:y2 + 2, x] = True
    src[line] = (30, 20, 20)
    hole = np.zeros((100, 160), bool)
    hole[:, 60:100] = True
    vis = ~hole
    out = src.copy()
    out[hole] = (240, 200, 180)
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["bridged_pairs"] == 2
    assert info["stub_unpaired"] == 0
    # the lines cross at the occluder centre (x=80, y=50)
    centre = np.nonzero(
        (inked[:, 80] == (30, 20, 20)).all(axis=1))[0]
    assert len(centre) and centre.min() >= 47
    assert centre.max() <= 53
    # and they have swapped sides by the far edge
    far = np.nonzero(
        (inked[:, 95] == (30, 20, 20)).all(axis=1))[0]
    assert far.min() <= 45 and far.max() >= 55
    assert (inked[vis] == out[vis]).all()


def test_reink_bridge_ink_grades_across_shadow_boundary():
    """Cycle 5407: bridge ink was the uniform mean of the
    two stubs, so a line crossing a shadow boundary behind
    the occluder (20,10,10 shadow side, 160,90,70 lit side)
    bridged 90,50,40 edge to edge, stepping at both hole
    edges.  Ink now interpolates stub to stub like radius."""
    import numpy as np
    from amvcharsplit.palettefill import reink_finish
    src = np.full((80, 140, 3), (240, 200, 180), np.uint8)
    line = np.zeros((80, 140), bool)
    line[38:41, :] = True
    src[38:41, :70] = (20, 10, 10)
    src[38:41, 70:] = (160, 90, 70)
    hole = np.zeros((80, 140), bool)
    hole[:, 50:90] = True
    vis = ~hole
    out = src.copy()
    out[hole] = (240, 200, 180)
    inked, info = reink_finish(out, hole, vis, src, line)
    assert info["bridged_pairs"] == 1
    assert info["ink_graded_pairs"] == 1
    # near each edge the ink matches that side's stub...
    assert abs(int(inked[39, 52, 0]) - 20) <= 12
    assert abs(int(inked[39, 87, 0]) - 160) <= 12
    # ...centre is the midpoint, and it grades monotonically
    assert abs(int(inked[39, 70, 0]) - 90) <= 12
    reds = [int(inked[39, x, 0]) for x in (52, 60, 70, 80, 87)]
    assert reds == sorted(reds)
    assert (inked[vis] == out[vis]).all()


def test_palette_lock_shadow_band_continues_into_hole():
    """Cycle 5408: palette-lock band choice was colour-only, so
    a cel shadow band touching the right of a 40px occluder
    never continued into the hole -- inpaint smear nearer the
    lit band snapped the whole hole lit and stepped hard to
    shadow at the far edge (shadow boundary ON the occluder
    edge).  A capped proximity penalty lets edge continuity
    win over ambiguous smear, while exact-colour evidence
    still outranks proximity."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish
    src = np.zeros((80, 140, 3), dtype=np.uint8)
    src[:, :50] = (230, 170, 180)    # lit band, left of hole
    src[:, 90:] = (150, 85, 105)     # shadow band, right
    vis = np.zeros((80, 140), bool)
    vis[:, :50] = True
    vis[:, 90:] = True
    hole = ~vis
    out = src.copy()
    out[hole] = (205, 140, 150)      # smear nearer lit
    locked, info = palette_lock_finish(out, hole, vis, src)
    assert info["applied"] and info["bands"] == 2
    assert info["spatial_changed_px"] > 0
    # both edges continue their own band into the hole...
    assert tuple(locked[40, 52]) == (230, 170, 180)
    assert tuple(locked[40, 87]) == (150, 85, 105)
    # ...so the shadow boundary crosses INSIDE the hole, not
    # on the occluder edge: both bands present in the hole
    uniq = {tuple(c) for c in locked[hole].reshape(-1, 3)}
    assert uniq == {(230, 170, 180), (150, 85, 105)}
    assert (locked[vis] == out[vis]).all()
    # exact-colour evidence outranks proximity: hole painted
    # exactly the lit band stays lit even at the shadow edge
    exact = src.copy()
    exact[hole] = (230, 170, 180)
    locked2, info2 = palette_lock_finish(exact, hole, vis, src)
    assert tuple(locked2[40, 87]) == (230, 170, 180)
    assert info2["spatial_changed_px"] == 0


def test_flat_primary_shadow_band_continues_into_hole():
    """Cycle 5409: flat-primary filled the whole oversized hole
    one median colour, so a shadow band touching the right of
    an 80px occluder never continued in -- hole all lit, hard
    step to shadow at the far edge (flat twin of 5408).  Hole
    px now take their nearest visible band (line px excluded
    from the palette), boundary crossing inside the hole."""
    import numpy as np
    from amvcharsplit.palettefill import flat_primary_finish
    src = np.zeros((60, 160, 3), np.uint8)
    src[:, :] = (200, 180, 160)      # lit band, left
    src[:, 120:] = (110, 90, 80)     # shadow band, right
    vis = np.zeros((60, 160), bool)
    vis[:, :40] = True
    vis[:, 120:] = True
    hole = ~vis                      # 80px occluder
    line = np.zeros((60, 160), bool)
    line[10, :] = True
    src[line] = (25, 25, 25)
    out, info = flat_primary_finish(
        src, hole, vis, src, line,
        np.array([200, 180, 160], np.uint8))
    assert info["flat_bands"] == 2
    assert info["band_changed_px"] > 0
    # both edges continue their own band; boundary inside hole
    assert tuple(out[30, 45]) == (200, 180, 160)
    assert tuple(out[30, 115]) == (110, 90, 80)
    uniq = {tuple(c) for c in out[30, 40:120]}
    assert uniq == {(200, 180, 160), (110, 90, 80)}
    assert (out[vis] == src[vis]).all()
    # single-band part keeps the plain flat fill
    src1 = np.full((60, 160, 3), (200, 180, 160), np.uint8)
    out1, info1 = flat_primary_finish(
        src1, hole, vis, src1, line,
        np.array([200, 180, 160], np.uint8))
    assert info1["flat_bands"] == 0
    assert info1["band_changed_px"] == 0
    assert (out1[30, 40:120] == (200, 180, 160)).all()


def test_palette_lock_ink_not_a_cel_band():
    """Cycle 5410: palette-lock sampled bands from ALL visible
    px, so outline ink assigned to the shadow band and dragged
    its centre toward black (170,110,90 sampled as 129,86,71);
    the hole filled darker than either cel band.  Line px are
    excluded from band sampling/proximity (flat branch did
    this in 5409); reink redraws the line afterwards."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish
    src = np.zeros((60, 140, 3), np.uint8)
    src[:, :50] = (230, 180, 150)    # lit band
    src[:, 50:56] = (25, 25, 25)     # outline
    src[:, 104:110] = (25, 25, 25)
    src[:, 110:] = (170, 110, 90)    # shadow band
    line = np.zeros((60, 140), bool)
    line[:, 50:56] = True
    line[:, 104:110] = True
    vis = np.zeros((60, 140), bool)
    vis[:, :56] = True
    vis[:, 104:] = True
    hole = ~vis
    out = src.copy()
    out[hole] = (200, 145, 120)      # smear between bands
    locked, info = palette_lock_finish(out, hole, vis, src, line)
    assert info["applied"] and info["bands"] == 2
    assert info["ink_excluded_px"] == int((vis & line).sum())
    # hole holds only the two true cel bands, no dragged centre
    uniq = {tuple(c) for c in locked[hole].reshape(-1, 3)}
    assert uniq == {(230, 180, 150), (170, 110, 90)}
    assert tuple(locked[30, 58]) == (230, 180, 150)
    assert tuple(locked[30, 101]) == (170, 110, 90)
    assert (locked[vis] == out[vis]).all()


def test_palette_lock_minority_stripe_band_not_collapsed():
    """Cycle 5411: _palette seeded k-means at luminance
    quantiles, so an 8% red trim stripe on a lit garment put
    both seeds on the lit colour and the palette collapsed
    to one band -- palette-lock then filled the whole hole
    lit and the stripe broke at the occluder.  Duplicate
    seeds now reseed farthest-point; the stripe is a band
    and continues through the hole."""
    import numpy as np
    from amvcharsplit.celcomplete import _palette
    from amvcharsplit.palettefill import palette_lock_finish
    src = np.full((120, 160, 3), (220, 210, 200), np.uint8)
    src[45:55, :] = (200, 30, 40)    # trim stripe, 8% visible
    vis = np.zeros((120, 160), bool)
    vis[:, :60] = True
    vis[:, 100:] = True
    hole = ~vis
    bands = _palette(src[vis])
    assert len(bands) == 2
    assert (200, 30, 40) in [b[0] for b in bands]
    out = src.copy()
    out[hole] = (205, 120, 120)      # inpaint smear of stripe
    locked, info = palette_lock_finish(out, hole, vis, src)
    assert info["applied"] and info["bands"] == 2
    # stripe continues through the hole centre, lit stays lit
    assert tuple(locked[50, 80]) == (200, 30, 40)
    assert tuple(locked[20, 80]) == (220, 210, 200)
    assert (locked[vis] == out[vis]).all()


def test_minor_band_touching_hole_kept_speck_dropped():
    """Cycle 5413: a 2.5% red trim stripe is a real _palette
    band but under MINOR_BAND_SHARE, so the share filter
    dropped it and both palette-lock and flat-primary filled
    the hole lit -- stripe broken at the occluder (5411 fixed
    seeding at 8%; this is the <4% remainder).  A minor band
    touching the hole edge is kept; a 3x3 speck of the same
    colour at the edge is not a band and claims nothing."""
    import numpy as np
    from amvcharsplit.palettefill import (flat_primary_finish,
                                          palette_lock_finish)
    src = np.full((120, 160, 3), (220, 210, 200), np.uint8)
    src[48:51, :] = (200, 30, 40)    # trim stripe, 2.5% visible
    vis = np.zeros((120, 160), bool)
    vis[:, :60] = True
    vis[:, 100:] = True
    hole = ~vis
    out = src.copy()
    out[hole] = (205, 120, 120)      # inpaint smear of stripe
    locked, info = palette_lock_finish(out, hole, vis, src)
    assert info["applied"] and info["bands"] == 2
    assert info["minor_edge_bands"] == 1
    assert tuple(locked[49, 80]) == (200, 30, 40)
    assert tuple(locked[20, 80]) == (220, 210, 200)
    assert (locked[vis] == out[vis]).all()
    flat, finfo = flat_primary_finish(
        out.copy(), hole, vis, src, None, (220, 210, 200))
    assert finfo["flat_bands"] == 2
    assert finfo["minor_edge_bands"] == 1
    assert tuple(flat[49, 80]) == (200, 30, 40)
    assert tuple(flat[20, 80]) == (220, 210, 200)
    # speck control: same colour, 9px at the edge only
    speck = np.full((120, 160, 3), (220, 210, 200), np.uint8)
    speck[48:51, 57:60] = (200, 30, 40)
    out2 = speck.copy()
    out2[hole] = (220, 210, 200)
    locked2, info2 = palette_lock_finish(out2, hole, vis, speck)
    assert info2["bands"] == 1 and info2["minor_edge_bands"] == 0
    assert tuple(locked2[49, 80]) == (220, 210, 200)

def test_finish_palette_keeps_sixth_band_white_collar():
    """Cycle 5414: the cel judge's 5-band palette cap merged
    a 6-colour uniform's white collar (5% visible) into its
    lit band -- both centres measured 223,214,205, so a hole
    in the collar filled the same cream as the lit cloth in
    BOTH palette-lock and flat-primary.  The default finish
    samples up to FINISH_MAX_BANDS bands (judge unchanged);
    the collar stays white and the lit band stays exact."""
    import numpy as np
    from amvcharsplit.celcomplete import _palette
    from amvcharsplit.palettefill import (flat_primary_finish,
                                          palette_lock_finish)
    src = np.zeros((120, 160, 3), np.uint8)
    for (a, b), c in [((0, 60), (220, 210, 200)),
                      ((60, 90), (170, 160, 150)),
                      ((90, 99), (200, 30, 40)),
                      ((99, 108), (30, 60, 180)),
                      ((108, 114), (240, 200, 60)),
                      ((114, 120), (250, 250, 250))]:
        src[a:b, :] = c
    vis = np.zeros((120, 160), bool)
    vis[:, :60] = True
    vis[:, 100:] = True
    hole = ~vis
    # judge palette still capped at 5, collar merged away
    assert len(_palette(src[vis])) == 5
    out = src.copy()
    # inpaint smear: each band washed toward grey, so the
    # hole still carries its own band's colour evidence
    out[hole] = (src[hole].astype(float) * 0.7 + 70).astype(np.uint8)
    locked, info = palette_lock_finish(out, hole, vis, src)
    assert info["applied"] and info["bands"] == 6
    assert tuple(locked[117, 80]) == (250, 250, 250)
    assert tuple(locked[20, 80]) == (220, 210, 200)
    assert (locked[vis] == out[vis]).all()
    flat, finfo = flat_primary_finish(
        out.copy(), hole, vis, src, None, (220, 210, 200))
    assert finfo["flat_bands"] == 6
    assert tuple(flat[117, 80]) == (250, 250, 250)
    assert tuple(flat[20, 80]) == (220, 210, 200)
    assert (flat[vis] == out[vis]).all()


def test_finish_small_part_evidence_floor():
    """Cycle 5415: the finish withheld under 200 visible px,
    so a small part behind an occluder (120px visible white
    collar + red trim) kept raw inpaint smear in palette-lock
    (and split.py gates re-ink on palette-lock, so its line
    stayed broken) while flat-primary filled the trim away.
    The same floor on ink exclusion sampled ink as a band on
    an outline-heavy part (240px visible, 120px non-line).
    Floor is now 48px with band count scaled by evidence;
    below it the finish still withholds."""
    import numpy as np
    from amvcharsplit.palettefill import (flat_primary_finish,
                                          palette_lock_finish)
    src = np.full((40, 80, 3), (240, 240, 245), np.uint8)
    src[34:40, :] = (200, 30, 40)    # red trim
    vis = np.zeros((40, 80), bool)
    vis[20:40, :3] = True
    vis[20:40, 36:39] = True         # 120px visible
    hole = np.zeros((40, 80), bool)
    hole[20:40, 3:36] = True
    out = src.copy()
    out[hole] = (src[hole].astype(float) * 0.6 + 80) \
        .astype(np.uint8)            # washed inpaint smear
    locked, info = palette_lock_finish(out, hole, vis, src)
    assert info["applied"] and info["bands"] == 2
    assert tuple(locked[24, 20]) == (240, 240, 245)
    assert tuple(locked[37, 20]) == (200, 30, 40)
    assert (locked[vis] == out[vis]).all()
    flat, finfo = flat_primary_finish(
        out.copy(), hole, vis, src, None, (240, 240, 245))
    assert finfo["flat_bands"] == 2
    assert tuple(flat[37, 20]) == (200, 30, 40)
    # outline-heavy twin: ink excluded at 120px non-line
    vis2 = np.zeros((40, 80), bool)
    vis2[20:40, :6] = True
    vis2[20:40, 36:42] = True        # 240px visible
    line = np.zeros((40, 80), bool)
    line[20:40, :6] = True           # half of it ink
    src2 = src.copy()
    src2[line] = (20, 20, 20)
    hole2 = np.zeros((40, 80), bool)
    hole2[20:40, 6:36] = True
    out2 = src2.copy()
    out2[hole2] = (src2[hole2].astype(float) * 0.6 + 80) \
        .astype(np.uint8)
    locked2, info2 = palette_lock_finish(
        out2, hole2, vis2, src2, line)
    assert info2["applied"] and info2["bands"] == 2
    assert info2["ink_excluded_px"] == 120
    assert tuple(locked2[37, 20]) == (200, 30, 40)
    # below the floor still withholds, smear untouched
    vis3 = np.zeros((40, 80), bool)
    vis3[20:40, :2] = True           # 40px visible
    locked3, info3 = palette_lock_finish(out, hole, vis3, src)
    assert not info3["applied"]
    assert (locked3[hole] == out[hole]).all()


def test_minor_band_bridges_when_smear_erased_stripe():
    """Cycle 5416: keeping the minor trim band (5413) was
    not enough when the inpaint smear erased the stripe --
    lit-like smear in the hole is ~25 units from lit and
    ~175 from trim, so palette-lock filled the stripe rows
    lit while flat-primary restored them by proximity.  A
    kept minor band touching the hole in two separated
    clusters now bridges across at its own thickness;
    one-sided contact never bridges."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish
    src = np.full((120, 320, 3), (220, 210, 200), np.uint8)
    src[58:62, :] = (200, 30, 40)    # 4px trim, 3.3% visible
    vis = np.ones((120, 320), bool)
    hole = np.zeros((120, 320), bool)
    hole[:, 140:180] = True          # 40px occluder
    vis &= ~hole
    out = src.copy()
    out[hole] = (215, 190, 170)      # smear erased the stripe
    locked, info = palette_lock_finish(out, hole, vis, src)
    assert info["applied"] and info["minor_edge_bands"] == 1
    assert info["minor_bridges"] == 1
    assert info["minor_bridge_px"] > 0
    assert tuple(locked[60, 160]) == (200, 30, 40)
    assert tuple(locked[58, 160]) == (200, 30, 40)
    assert tuple(locked[55, 160]) == (220, 210, 200)
    assert tuple(locked[30, 160]) == (220, 210, 200)
    assert (locked[vis] == out[vis]).all()
    # one-sided control: stripe ends at the occluder, no
    # far-side contact, nothing bridges to the centre
    src1 = src.copy()
    src1[58:62, 180:] = (220, 210, 200)
    locked1, info1 = palette_lock_finish(out, hole, vis, src1)
    assert info1["minor_bridges"] == 0
    assert tuple(locked1[60, 160]) == (220, 210, 200)


def test_minor_band_bridge_tapers_between_clusters():
    """Cycle 5417: the 5416 bridge painted the thinner
    cluster's radius edge-to-edge -- a 12px trim tapering
    to 4px behind the occluder stepped to 4px at the hole
    edge.  Radius now interpolates along the segment, the
    band-level twin of the line-bridge taper (5402)."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish
    src = np.full((240, 320, 3), (220, 210, 200), np.uint8)
    src[114:126, :140] = (200, 30, 40)   # 12px entering
    src[118:122, 180:] = (200, 30, 40)   # 4px leaving
    vis = np.ones((240, 320), bool)
    hole = np.zeros((240, 320), bool)
    hole[:, 140:180] = True
    vis &= ~hole
    out = src.copy()
    out[hole] = (215, 190, 170)          # smear erased it
    locked, info = palette_lock_finish(out, hole, vis, src)
    assert info["minor_bridges"] == 1

    def width(x):
        return int((locked[:, x] == (200, 30, 40)).all(axis=1).sum())
    assert width(141) >= 11              # no step at edge
    assert 6 <= width(160) <= 9          # mid-taper
    assert width(179) <= 5               # thin end honoured
    assert tuple(locked[100, 160]) == (220, 210, 200)
    assert (locked[vis] == out[vis]).all()


def test_minor_band_bridge_follows_stripe_curvature():
    """Cycle 5419: a trim stripe arcing behind the occluder
    (curved hem, hair highlight band) bridged as a straight
    chord -- 6px arc entering/leaving a 40px hole at y~63,
    true centre y55, chord painted y61-66 at centre, kinked
    at both edges.  Cluster tangents from each cluster's own
    band component now bridge as a quadratic Bezier (band
    twin of the curved line bridge, 5401); a straight stripe
    keeps the chord (5416 test)."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish
    src = np.full((160, 320, 3), (220, 210, 200), np.uint8)
    for x in range(320):
        yc = 55 + (x - 160) ** 2 / 44.4
        for dy in range(-3, 3):
            y = int(round(yc)) + dy
            if 0 <= y < 160:
                src[y, x] = (200, 30, 40)
    vis = np.ones((160, 320), bool)
    hole = np.zeros((160, 320), bool)
    hole[:, 140:180] = True          # 40px occluder
    vis &= ~hole
    out = src.copy()
    out[hole] = (215, 190, 170)      # smear erased the arc
    locked, info = palette_lock_finish(out, hole, vis, src)
    assert info["minor_bridges"] == 1
    assert info["minor_curved_bridges"] == 1
    # arc centre restored near its true y55, not chord y63
    assert tuple(locked[55, 160]) == (200, 30, 40)
    assert tuple(locked[63, 160]) == (220, 210, 200)
    assert tuple(locked[57, 150]) == (200, 30, 40)
    assert (locked[vis] == out[vis]).all()


def test_minor_band_bridge_pairs_crossing_stripes():
    """Cycle 5420: two same-colour trim stripes crossing
    in an X behind the occluder paired first-fit by cluster
    size (NW-NE / SW-SE) and bridged as two bowed parallel
    bars -- crossing centre lit, arms ~9px off their true
    diagonals.  Pairing now costs gap / min_cos^4 of the
    cluster tangents (band twin of crossing-line pairing,
    5406), so the diagonal continuations win."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish
    src = np.full((160, 320, 3), (220, 210, 200), np.uint8)
    for x in range(320):
        for yc in (80 + (x - 160) * 0.75,
                   80 - (x - 160) * 0.75):
            for dy in range(-2, 2):
                y = int(round(yc)) + dy
                if 0 <= y < 160:
                    src[y, x] = (200, 30, 40)
    vis = np.ones((160, 320), bool)
    hole = np.zeros((160, 320), bool)
    hole[:, 140:180] = True          # 40px occluder
    vis &= ~hole
    out = src.copy()
    out[hole] = (215, 190, 170)      # smear erased the X
    locked, info = palette_lock_finish(out, hole, vis, src)
    # two red diagonals plus the lit wedge between them
    # (cycle 5424 all-band eligibility; diagonals repaint
    # over the wedge bar at the crossing)
    assert info["minor_bridges"] == 3
    assert tuple(locked[80, 160]) == (200, 30, 40)   # cross
    assert tuple(locked[72, 150]) == (200, 30, 40)   # NW arm
    assert tuple(locked[87, 150]) == (200, 30, 40)   # SW arm
    assert tuple(locked[65, 160]) == (220, 210, 200)  # no bar
    assert tuple(locked[95, 160]) == (220, 210, 200)
    assert (locked[vis] == out[vis]).all()


def test_minor_band_bridge_crosses_shadow_boundary_bands():
    """Cycle 5421: a trim stripe crossing a shadow boundary
    is two minor bands (bright entering, shaded leaving),
    each touching the hole in one 4px cluster -- the 6px
    contact floor dropped BOTH bands (bands=1) and the
    per-band bridge could never fire, so the stripe
    vanished from the hole edge-to-edge.  Contact floor is
    now the 3px cluster minimum (share floor still drops
    specks), clusters pair across minor bands when colours
    are shading variants with aligned tangents, and paint
    grades between cluster colours (band twin of ink
    grading, 5407).  Unrelated colours never bridge."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish
    src = np.full((120, 320, 3), (220, 210, 200), np.uint8)
    src[58:62, :160] = (215, 45, 55)    # bright trim
    src[58:62, 160:] = (175, 30, 40)    # shaded trim
    vis = np.ones((120, 320), bool)
    hole = np.zeros((120, 320), bool)
    hole[:, 140:180] = True             # 40px occluder
    vis &= ~hole
    out = src.copy()
    out[hole] = (215, 190, 170)         # smear erased it
    locked, info = palette_lock_finish(out, hole, vis, src)
    assert info["minor_edge_bands"] == 2
    assert info["minor_bridges"] == 1
    assert info["minor_cross_band_bridges"] == 1
    row = [tuple(int(v) for v in locked[60, x])
           for x in (141, 150, 160, 170, 179)]
    assert row[0][0] >= 210             # bright at entry
    assert row[-1][0] <= 180            # shaded at exit
    reds = [c[0] for c in row]
    assert reds == sorted(reds, reverse=True)   # graded
    assert tuple(locked[55, 160]) == (220, 210, 200)
    assert (locked[vis] == out[vis]).all()
    # control: red trim vs blue trim are not one stripe
    src2 = src.copy()
    src2[58:62, 160:] = (30, 60, 180)
    locked2, info2 = palette_lock_finish(out, hole, vis, src2)
    assert info2["minor_bridges"] == 0
    assert tuple(locked2[60, 160]) == (220, 210, 200)


def test_minor_band_bridge_forked_stripe():
    """Cycle 5422: a trim stripe forking behind the
    occluder touches the hole in three clusters (stem
    entering, two branches leaving); exclusive pairing
    bridged one branch and left the other branch and the
    fork centre lit.  A second pass bridges a leftover
    cluster to an already-bridged cluster as junction,
    only with both tangents aligned; an unrelated-colour
    branch never forks."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish

    def run(branch_colour):
        src = np.full((160, 320, 3), (220, 210, 200), np.uint8)
        src[78:82, :160] = (200, 30, 40)     # stem
        for x in range(160, 320):
            for k, yc in enumerate(
                    (80 - (x - 160) * 0.1875,
                     80 + (x - 160) * 0.1875)):
                for dy in range(-2, 2):
                    src[int(round(yc)) + dy, x] = \
                        (200, 30, 40) if k == 0 \
                        else branch_colour
        vis = np.ones((160, 320), bool)
        hole = np.zeros((160, 320), bool)
        hole[:, 140:180] = True              # 40px occluder
        vis &= ~hole
        out = src.copy()
        out[hole] = (215, 190, 170)          # smear erased it
        locked, info = palette_lock_finish(out, hole, vis, src)
        assert (locked[vis] == out[vis]).all()
        return locked, info

    locked, info = run((200, 30, 40))
    assert info["minor_bridges"] == 2
    assert info["minor_fork_bridges"] == 1
    assert tuple(locked[80, 160]) == (200, 30, 40)   # fork centre
    assert tuple(locked[76, 170]) == (200, 30, 40)   # upper branch
    assert tuple(locked[84, 170]) == (200, 30, 40)   # lower branch
    assert tuple(locked[65, 160]) == (220, 210, 200)
    assert tuple(locked[95, 160]) == (220, 210, 200)
    # control: blue branch is not part of the red stripe
    locked2, info2 = run((30, 60, 180))
    assert info2["minor_bridges"] == 1
    assert info2["minor_fork_bridges"] == 0
    assert tuple(locked2[84, 170]) == (220, 210, 200)

def test_band_bridge_past_minor_share_cliff():
    """Cycle 5423: bridge eligibility was the minor share
    cliff -- two 4px parallel trim stripes are 5% of the
    visible part (a major band), so bridging never fired
    and lit-like smear erased both stripes edge-to-edge;
    a 3-branch fork at 4.03% vanished the same way.
    Major bands now bridge too, gated by cluster span so
    a thick cel shadow
    block (48px edge contact, 15% share) stays on the
    proximity rule and is never painted as a stripe."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish

    def run(src, hole_cols=(140, 180)):
        vis = np.ones(src.shape[:2], bool)
        hole = np.zeros(src.shape[:2], bool)
        hole[:, hole_cols[0]:hole_cols[1]] = True
        vis &= ~hole
        out = src.copy()
        out[hole] = (215, 190, 170)          # smear erased it
        locked, info = palette_lock_finish(out, hole, vis, src)
        assert (locked[vis] == out[vis]).all()
        return locked, info

    src = np.full((160, 320, 3), (220, 210, 200), np.uint8)
    src[73:77, :] = (200, 30, 40)
    src[83:87, :] = (200, 30, 40)           # 5% share band
    locked, info = run(src)
    # both red stripes plus the lit gap between them (a
    # true continuation, cycle 5424 all-band eligibility)
    assert info["minor_bridges"] == 3
    assert tuple(locked[75, 160]) == (200, 30, 40)
    assert tuple(locked[85, 160]) == (200, 30, 40)
    assert tuple(locked[80, 160]) == (220, 210, 200)

    src = np.full((200, 320, 3), (220, 210, 200), np.uint8)
    src[98:102, :160] = (200, 30, 40)       # stem
    for x in range(160, 320):
        for slope in (-0.25, 0.0, 0.25):   # 3 branches, 4.03%
            yc = 100 + (x - 160) * slope
            for dy in range(-2, 2):
                src[int(round(yc)) + dy, x] = (200, 30, 40)
    locked, info = run(src)
    assert info["minor_bridges"] == 3
    assert info["minor_fork_bridges"] == 2
    assert tuple(locked[100, 160]) == (200, 30, 40)
    assert tuple(locked[96, 175]) == (200, 30, 40)
    assert tuple(locked[104, 175]) == (200, 30, 40)

    # control: thick shadow block never bridges as a stripe
    # bar; since cycle 5428 its centre continues as shadow by
    # band geometry (was lit under the capped proximity score)
    src = np.full((320, 320, 3), (220, 210, 200), np.uint8)
    src[272:, :] = (120, 100, 90)           # 15%, 48px contact
    locked, info = run(src)
    assert info["minor_bridges"] == 0
    assert tuple(locked[296, 160]) == (120, 100, 90)


def test_band_bridge_share_and_dominance_do_not_disqualify():
    """Cycle 5424: the 5423 share cap (20%, non-dominant
    only) still erased a stripe whose colour also fills a
    panel elsewhere -- red 4px stripe + red panel is ~40%
    of the visible part, and with a taller panel red is
    the dominant band; both bridged 0 and lit-like smear
    filled the stripe rows lit.  Stripe-ness is cluster
    geometry (span guard), not share: every kept band may
    bridge.  The thick panel contact itself (60px span)
    still never bridges as a stripe bar."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish

    def run(src):
        vis = np.ones(src.shape[:2], bool)
        hole = np.zeros(src.shape[:2], bool)
        hole[:, 140:180] = True
        vis &= ~hole
        out = src.copy()
        out[hole] = (215, 190, 170)          # smear erased it
        locked, info = palette_lock_finish(out, hole, vis, src)
        assert (locked[vis] == out[vis]).all()
        return locked, info

    src = np.full((160, 320, 3), (220, 210, 200), np.uint8)
    src[100:, :] = (200, 30, 40)             # panel, ~40% red
    src[58:62, :] = (200, 30, 40)            # stripe
    locked, info = run(src)
    assert info["minor_bridges"] >= 1
    assert tuple(locked[60, 160]) == (200, 30, 40)
    assert tuple(locked[55, 160]) == (220, 210, 200)
    assert tuple(locked[80, 160]) == (220, 210, 200)

    src = np.full((160, 320, 3), (220, 210, 200), np.uint8)
    src[70:, :] = (200, 30, 40)              # red dominant
    src[28:32, :] = (200, 30, 40)            # stripe
    locked, info = run(src)
    assert info["minor_bridges"] >= 1
    assert tuple(locked[30, 160]) == (200, 30, 40)
    assert tuple(locked[50, 160]) == (220, 210, 200)

def test_thick_panel_continues_behind_occluder():
    """Cycle 5428 (5424 remainder): a thick panel/shadow block
    behind the occluder filled lit even 5px from its own edge
    -- capped proximity (64 colour units) vs lit-like smear
    colour gap ~180.  Score is now px-to-band plus a saturating
    colour term scaled by colour confidence (inpaint colour is
    evidence only when it matches a cel band), so geometry
    continues the panel and its boundary crosses the hole near
    the true line; exact-colour evidence still wins (5408)."""
    import numpy as np
    from amvcharsplit.palettefill import palette_lock_finish

    def run(src):
        vis = np.ones(src.shape[:2], bool)
        hole = np.zeros(src.shape[:2], bool)
        hole[:, 140:180] = True
        vis &= ~hole
        out = src.copy()
        out[hole] = (215, 190, 170)          # lit-like smear
        locked, info = palette_lock_finish(out, hole, vis, src)
        assert (locked[vis] == out[vis]).all()
        return locked, info

    src = np.full((160, 320, 3), (220, 210, 200), np.uint8)
    src[70:, :] = (200, 30, 40)              # panel, dominant
    src[28:32, :] = (200, 30, 40)            # stripe
    locked, info = run(src)
    assert tuple(locked[120, 160]) == (200, 30, 40)   # centre
    assert tuple(locked[120, 145]) == (200, 30, 40)   # near edge
    assert tuple(locked[50, 160]) == (220, 210, 200)  # lit area
    assert tuple(locked[30, 160]) == (200, 30, 40)    # stripe
    boundary = min(y for y in range(40, 160)
                   if tuple(locked[y, 160]) == (200, 30, 40))
    assert boundary <= 80                    # true line y=70
    assert info["spatial_changed_px"] > 0
