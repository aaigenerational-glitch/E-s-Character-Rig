"""Weapon keep/remove stage + taxonomy + rig parenting."""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit.taxonomy import parse_layer_name, record_for
from amvcharsplit.weapon import apply_weapon_stage, draw_hand


def _result(tmp_path):
    """Split dir: body layers + source with protruding sword."""
    src = Image.new("RGB", (400, 400), (255, 255, 255))
    d = ImageDraw.Draw(src)
    d.rectangle([150, 60, 230, 340], fill=(60, 60, 120))
    d.ellipse([165, 20, 215, 75], fill=(240, 205, 180),
              outline=(20, 20, 20))
    d.polygon([(230, 180), (380, 130), (385, 145), (230, 205)],
              fill=(180, 185, 195), outline=(20, 20, 20))
    src_path = tmp_path / "src.png"
    src.save(src_path)
    out = tmp_path / "split"
    (out / "layers").mkdir(parents=True)
    layers = []
    for i, (name, box, col) in enumerate([
            ("topwear", (150, 60, 230, 340), (60, 60, 120)),
            ("face", (165, 20, 215, 75), (240, 205, 180))], 1):
        arr = np.zeros((400, 400, 4), np.uint8)
        arr[box[1]:box[3], box[0]:box[2], :3] = col
        arr[box[1]:box[3], box[0]:box[2], 3] = 255
        fn = "layers/L%03d_%s.png" % (i, name)
        Image.fromarray(arr, "RGBA").save(out / fn)
        layers.append({"id": "L%03d" % i, "name": name, "file": fn,
                       "kind": "cutout", "z": 80, "pivot": [190, 200],
                       "parent": None, "bbox": list(box),
                       "pixels": int((arr[:, :, 3] > 0).sum()),
                       "in_composite": True,
                       "taxonomy": record_for(name)})
    manifest = {"canvas": {"width": 400, "height": 400},
                "source": str(src_path), "layers": layers,
                "warnings": []}
    (out / "manifest.json").write_text(json.dumps(manifest))
    return out


def test_taxonomy_weapon():
    assert parse_layer_name("weapon-l")["base"] == "weapon"
    assert parse_layer_name("weapon")["side"] is None
    assert record_for("weapon-r")["known"]


def test_keep_weapon_own_section(tmp_path):
    out = _result(tmp_path)
    rec = apply_weapon_stage(
        str(out), keep=True,
        anchors_named={"wrist-l": (235, 190), "nose": (190, 45)})
    assert rec["rescued_px"] > 1000
    man = json.loads((out / "manifest.json").read_text())
    names = [l["name"] for l in man["layers"]]
    assert "weapon-l" in names
    wl = [l for l in man["layers"] if l["name"] == "weapon-l"][0]
    assert wl["taxonomy"]["class"] == "weapon"
    arr = np.asarray(Image.open(out / wl["file"]))
    assert arr[150, 340, 3] == 255  # sword tip present


def test_remove_weapon_redraws_hand(tmp_path):
    out = _result(tmp_path)
    apply_weapon_stage(str(out), keep=True,
                       anchors_named={"wrist-l": (235, 190)})
    rec = apply_weapon_stage(
        str(out), keep=False,
        anchors_named={"wrist-l": (235, 190), "wrist-r": (150, 190)})
    man = json.loads((out / "manifest.json").read_text())
    names = [l["name"] for l in man["layers"]]
    assert not any(n.startswith("weapon") for n in names)
    assert "hands-l" in names and rec["redrawn_hands"]
    arr = np.asarray(Image.open(
        out / [l for l in man["layers"]
               if l["name"] == "hands-l"][0]["file"]))
    assert arr[190, 235, 3] == 255          # palm redrawn
    assert (arr[:, :, 3] > 0).sum() > 500   # fingers too


def test_draw_hand_complete():
    arr = np.zeros((200, 200, 4), np.uint8)
    px = draw_hand(arr, (100, 80), 40, (240, 205, 180), side="l")
    assert px > 800
    assert arr[80, 100, 3] == 255


def test_draw_hand_grayscale_skin_stays_gray():
    arr = np.zeros((200, 200, 4), np.uint8)
    draw_hand(arr, (100, 90), 40, (225, 225, 225), side="r")
    px = arr[arr[:, :, 3] > 0][:, :3].astype(int)
    assert (px.max(axis=1) - px.min(axis=1)).max() < 10
    assert arr[45, 100, 3] == 255  # wrist stub attaches upward
