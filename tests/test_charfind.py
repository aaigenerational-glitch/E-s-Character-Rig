"""Character finder/cutter: pure helpers + fallback + CLI."""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit.charfind import (clean_mask, dedupe_boxes,
                                   fallback_boxes, find_bubbles,
                                   find_characters, ink_enclosed_fill,
                                   sort_reading_order, write_candidates)


def test_dedupe_group_box():
    boxes = [[0, 0, 50, 100, 0.9], [55, 0, 105, 100, 0.9],
             [0, 0, 105, 100, 0.8]]
    assert len(dedupe_boxes(boxes)) == 2


def test_reading_order_grid():
    boxes = [[110, 110, 160, 210, 1], [10, 10, 60, 110, 1],
             [110, 10, 160, 110, 1], [10, 110, 60, 210, 1]]
    got = [(b[0], b[1]) for b in sort_reading_order(boxes)]
    assert got == [(10, 10), (110, 10), (10, 110), (110, 110)]


def test_bubble_vs_background():
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.ellipse([20, 20, 90, 70], fill=(255, 255, 255),
              outline=(0, 0, 0), width=3)
    d.rectangle([120, 40, 150, 180], fill=(30, 30, 30))
    bubbles = find_bubbles(img)
    assert len(bubbles) == 1
    assert bubbles[0][0] < 30 and bubbles[0][2] > 80


def test_clean_mask_drops_bubble_and_other():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:90, 40:60] = True          # character
    mask[10:30, 5:25] = True           # bubble mass
    mask[10:90, 80:95] = True          # neighbour
    keep, dropped = clean_mask(
        mask, [35, 5, 65, 95], anchors=[(50, 20), (50, 80)],
        other_boxes=[[75, 5, 100, 95]],
        bubble_boxes=[[0, 5, 30, 35]])
    assert keep[50, 50] and not keep[20, 15] and not keep[50, 87]
    assert dropped > 0


def _sheet():
    img = Image.new("RGB", (300, 300), (0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([30, 40, 80, 260], fill=(200, 60, 60))
    d.rectangle([200, 40, 250, 260], fill=(60, 60, 220))
    return img


def test_fallback_find_and_write(tmp_path):
    img = _sheet()
    assert len(fallback_boxes(img)) == 2
    cands, notes = find_characters(img)
    assert len(cands) == 2
    assert cands[0]["source"] == "fallback-matte"
    doc = write_candidates(img, cands, str(tmp_path), notes)
    assert [r["index"] for r in doc["characters"]] == [1, 2]
    for r in doc["characters"]:
        cut = Image.open(tmp_path / r["cutout"])
        assert cut.mode == "RGBA"
        assert np.asarray(cut)[:, :, 3].max() == 255
    assert (tmp_path / "boxes.png").exists()
    saved = json.loads((tmp_path / "characters.json").read_text())
    assert len(saved["characters"]) == 2


def test_cli_find_characters_pick(tmp_path):
    from amvcharsplit.split import main
    src = tmp_path / "sheet.png"
    _sheet().save(src)
    out = tmp_path / "chars"
    rc = main(["find-characters", str(src), "-o", str(out),
               "--pick", "2"])
    assert rc == 0
    assert (out / "char_2.png").exists()
    rc = main(["find-characters", str(src), "-o", str(out),
               "--pick", "9"])
    assert rc == 2


def _white_on_white():
    """White shirt + pale face + white hair on a white page,
    dark outline, speech bubble, limb pocket of pure page."""
    img = Image.new("RGB", (300, 400), (255, 255, 255))
    d = ImageDraw.Draw(img)
    # white hair mass with strand lines
    d.ellipse([110, 20, 190, 110], fill=(255, 255, 255),
              outline=(20, 20, 20), width=3)
    for x in (130, 150, 170):
        d.line([x, 30, x - 5, 95], fill=(40, 40, 40), width=2)
    # pale face with eyes
    d.ellipse([125, 60, 175, 125], fill=(255, 240, 230),
              outline=(20, 20, 20), width=3)
    d.ellipse([138, 88, 146, 100], fill=(10, 10, 10))
    d.ellipse([156, 88, 164, 100], fill=(10, 10, 10))
    # white shirt with buttons
    d.rectangle([105, 130, 195, 250], fill=(255, 255, 255),
                outline=(20, 20, 20), width=3)
    for y in (160, 190, 220):
        d.ellipse([146, y, 154, y + 8], fill=(10, 10, 10))
    # dark trousers, page pocket between legs
    d.rectangle([105, 250, 140, 380], fill=(40, 40, 90),
                outline=(20, 20, 20), width=3)
    d.rectangle([160, 250, 195, 380], fill=(40, 40, 90),
                outline=(20, 20, 20), width=3)
    # speech bubble with text bars
    d.ellipse([215, 30, 290, 95], fill=(255, 255, 255),
              outline=(0, 0, 0), width=3)
    d.rectangle([235, 55, 270, 62], fill=(0, 0, 0))
    return img


def test_ink_enclosed_fill_white_on_white():
    img = _white_on_white()
    a = np.asarray(img).astype(np.int16)
    # matte-guard result: everything near page colour removed
    mask = np.abs(a - 255).max(axis=2) > 28
    assert not mask[190, 130] and not mask[92, 150]  # shirt/face gone
    anchors = [(150, 92), (115, 140), (185, 140), (120, 255), (180, 255)]
    out, filled, kept = ink_enclosed_fill(
        img, mask, [100, 15, 200, 385], anchors=anchors,
        bubble_boxes=[[215, 30, 290, 95]])
    assert filled > 5000 and kept >= 2
    assert out[190, 130]          # white shirt restored
    assert out[92, 150]           # face restored
    assert out[45, 150]           # white hair restored
    assert not out[45, 252]       # bubble interior stays out
    assert not out[320, 150]      # page pocket between legs stays out
    assert not out[10, 10]        # page background stays out


def test_transparent_png_white_dress_kept():
    img = Image.new("RGBA", (200, 300), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([70, 40, 130, 220], fill=(255, 255, 255, 255),
                outline=(20, 20, 20, 255), width=3)
    d.rectangle([70, 220, 130, 290], fill=(60, 60, 60, 255))
    cands, notes = find_characters(img)
    assert len(cands) == 1
    assert cands[0]["mask"][130, 100]     # white dress kept
    assert not cands[0]["mask"][10, 10]   # transparency stays out
    assert any("transparent" in n for n in notes)


def test_palette_image_no_crash():
    img = _white_on_white().convert("P", palette=Image.ADAPTIVE)
    assert isinstance(find_bubbles(img), list)


def test_pale_outline_white_coat_restored():
    """Pale lavender outline (no dark ink) white coat on white:
    colour-gradient barrier + closing must enclose it."""
    img = Image.new("RGB", (300, 400), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([90, 60, 210, 320], fill=(250, 250, 255),
                outline=(205, 200, 225), width=3)
    for y in (120, 180, 240):  # shading folds
        d.line([100, y, 200, y + 18], fill=(215, 215, 235), width=5)
    d.rectangle([120, 320, 145, 390], fill=(40, 40, 60))
    d.rectangle([160, 320, 185, 390], fill=(40, 40, 60))
    a = np.asarray(img).astype(np.int16)
    mask = np.abs(a - 255).max(axis=2) > 28
    assert not mask[150, 150]
    out, filled, kept = ink_enclosed_fill(
        img, mask, [85, 55, 215, 395],
        anchors=[(110, 80), (190, 80), (130, 330), (175, 330)])
    assert out[150, 150] and filled > 5000


def test_weapon_rescue_protruding_sword():
    from amvcharsplit.charfind import weapon_rescue
    img = Image.new("RGB", (400, 400), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([150, 60, 230, 340], fill=(60, 60, 120))  # body
    d.polygon([(230, 180), (380, 130), (385, 145), (230, 205)],
              fill=(180, 185, 195), outline=(20, 20, 20))  # sword
    d.rectangle([0, 0, 60, 400], fill=(120, 120, 120))  # building
    mask = np.zeros((400, 400), bool)
    mask[60:341, 150:231] = True
    out, recs = weapon_rescue(
        img, mask, [150, 60, 230, 340],
        anchors_named={"wrist-l": (235, 190), "nose": (190, 80)})
    assert out[150, 340]           # sword tip rescued
    assert not out[200, 30]        # building stays out
    assert recs and recs[0]["attach"] == "wrist-l"


def test_purge_outside_debris_slab_and_specks():
    from amvcharsplit.charfind import purge_outside_debris
    mask = np.zeros((400, 400), bool)
    mask[50:350, 170:230] = True        # body on skeleton
    mask[330:400, 0:400] = True         # ground slab (touching)
    mask[20:26, 20:26] = True           # splatter speck
    mask[60:120, 320:380] = True        # neighbour fragment
    named = {"nose": (200, 60), "shoulder-l": (180, 100),
             "shoulder-r": (220, 100), "hip-l": (185, 200),
             "hip-r": (215, 200), "ankle-l": (185, 340),
             "ankle-r": (215, 340), "wrist-l": (160, 190),
             "wrist-r": (240, 190)}
    keep, dropped = purge_outside_debris(
        mask, [150, 40, 250, 360], anchors_named=named)
    assert keep[200, 200]               # body kept
    assert not keep[23, 23]             # speck gone
    assert not keep[90, 350]            # neighbour gone
    assert dropped > 3000


def test_purge_fused_ground_slab_trimmed():
    from amvcharsplit.charfind import purge_outside_debris
    mask = np.zeros((400, 400), bool)
    mask[50:350, 170:230] = True
    mask[330:400, 0:400] = True         # fused ground slab
    named = {"nose": (200, 60), "shoulder-l": (180, 100),
             "shoulder-r": (220, 100), "hip-l": (185, 200),
             "hip-r": (215, 200), "ankle-l": (185, 340),
             "ankle-r": (215, 340)}
    keep, dropped = purge_outside_debris(
        mask, [150, 40, 250, 360], anchors_named=named)
    assert keep[200, 200] and keep[345, 200]   # body/feet
    assert not keep[390, 20] and not keep[390, 380]
    assert dropped > 5000
