"""PSD import/export (psdio) + AE JSX export (aeexport).

The RLE / 3-channel read tests use a hand-built PSD fixture (not
the writer, which emits raw 4-channel data) so the reader is
checked against the format, not against itself.
"""
import json
import os
import struct
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit import aeexport, psdio  # noqa: E402


def _layer_image(w, h, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)


# --------------------------------------------------------------------
# psdio: roundtrip
# --------------------------------------------------------------------

def test_psd_roundtrip_preserves_everything(tmp_path):
    bottom = _layer_image(20, 14, 1)
    mid = Image.fromarray(_layer_image(8, 6, 2), "RGBA")
    top = _layer_image(5, 5, 3)
    path = tmp_path / "char.psd"
    psdio.write_psd(path, [
        {"name": "back hair", "rgba": bottom, "offset": (0, 0),
         "opacity": 255, "visible": True},
        {"name": "hidden ref", "rgba": mid, "offset": (3, 4),
         "opacity": 128, "visible": False},
        {"name": "front hair \u524d\u9aea", "rgba": top,
         "offset": (-2, 9), "opacity": 200},
    ], canvas=(24, 18))

    result = psdio.read_psd(path)
    assert result["width"] == 24
    assert result["height"] == 18
    layers = result["layers"]
    assert [layer["name"] for layer in layers] == [
        "back hair", "hidden ref", "front hair \u524d\u9aea"]
    assert [layer["offset"] for layer in layers] == [
        (0, 0), (3, 4), (-2, 9)]
    assert [layer["opacity"] for layer in layers] == [255, 128, 200]
    assert [layer["visible"] for layer in layers] == [
        True, False, True]
    np.testing.assert_array_equal(
        np.asarray(layers[0]["rgba"]), bottom)
    np.testing.assert_array_equal(
        np.asarray(layers[1]["rgba"]), np.asarray(mid))
    np.testing.assert_array_equal(
        np.asarray(layers[2]["rgba"]), top)


def test_psd_header_and_merged_composite(tmp_path):
    red = np.zeros((4, 4, 4), dtype=np.uint8)
    red[:, :] = (255, 0, 0, 255)
    green_half = np.zeros((4, 4, 4), dtype=np.uint8)
    green_half[:, :] = (0, 255, 0, 128)
    path = tmp_path / "flat.psd"
    psdio.write_psd(path, [
        {"name": "red", "rgba": red},
        {"name": "green", "rgba": green_half},
        {"name": "ghost", "rgba": _layer_image(4, 4, 9),
         "visible": False},
    ], canvas={"width": 4, "height": 4})

    data = path.read_bytes()
    assert data[:4] == b"8BPS"
    version, = struct.unpack(">H", data[4:6])
    channels, height, width, depth, mode = struct.unpack(
        ">HIIHH", data[12:26])
    assert (version, channels, height, width, depth, mode) == \
        (1, 4, 4, 4, 8, 3)
    # Pillow itself must open the file and see the merged image:
    # half-alpha green over opaque red, hidden layer ignored.
    with Image.open(path) as img:
        assert img.size == (4, 4)
        px = img.convert("RGBA").getpixel((0, 0))
    assert px[3] == 255
    assert 120 < px[0] < 135 and 120 < px[1] < 135 and px[2] == 0


def test_psd_write_validation(tmp_path):
    with pytest.raises(ValueError, match="opacity"):
        psdio.write_psd(tmp_path / "x.psd",
                        [{"name": "a", "rgba": _layer_image(2, 2, 0),
                          "opacity": 300}], (4, 4))
    with pytest.raises(ValueError, match="canvas"):
        psdio.write_psd(tmp_path / "x.psd", [], (0, 4))
    with pytest.raises(ValueError, match="rgba"):
        psdio.write_psd(tmp_path / "x.psd", [{"name": "a"}], (4, 4))


# --------------------------------------------------------------------
# psdio: hand-built fixtures (RLE, 3-channel, unsupported variants)
# --------------------------------------------------------------------

def _packbits_row(row):
    """Encode one row with both PackBits opcodes: literal runs
    for varying bytes, repeat runs for constant stretches."""
    out, i = bytearray(), 0
    while i < len(row):
        run = 1
        while i + run < len(row) and row[i + run] == row[i] \
                and run < 128:
            run += 1
        if run >= 3:
            out += bytes([257 - run, row[i]])
            i += run
        else:
            start = i
            i += run
            while i < len(row) and i - start < 128:
                nxt = 1
                while i + nxt < len(row) \
                        and row[i + nxt] == row[i] and nxt < 3:
                    nxt += 1
                if nxt >= 3:
                    break
                i += 1
            literal = row[start:i]
            out += bytes([len(literal) - 1]) + literal
    return bytes(out)


def _hand_built_psd(planes, compression=1, version=1, depth=8,
                    mode=3):
    """Minimal one-layer PSD built byte by byte.  ``planes`` maps
    channel id -> list of row bytes."""
    height = len(next(iter(planes.values())))
    width = len(next(iter(planes.values()))[0])
    channel_data = []
    for cid in planes:
        rows = planes[cid]
        if compression == 1:
            encoded = [_packbits_row(row) for row in rows]
            blob = struct.pack(">H", 1) + struct.pack(
                f">{height}H", *[len(e) for e in encoded]) \
                + b"".join(encoded)
        else:
            blob = struct.pack(">H", compression) + b"".join(rows)
        channel_data.append((cid, blob))
    name = b"fixture"
    pascal = bytes([len(name)]) + name
    pascal += b"\x00" * (-len(pascal) % 4)
    extra = struct.pack(">II", 0, 0) + pascal
    record = struct.pack(">iiiiH", 1, 2, 1 + height, 2 + width,
                         len(channel_data))
    for cid, blob in channel_data:
        record += struct.pack(">hI", cid, len(blob))
    record += b"8BIMnorm" + struct.pack(">BBBB", 90, 0, 0x08, 0)
    record += struct.pack(">I", len(extra)) + extra
    layer_info = struct.pack(">h", 1) + record + b"".join(
        blob for _cid, blob in channel_data)
    if len(layer_info) % 2:
        layer_info += b"\x00"
    layer_mask = struct.pack(">I", len(layer_info)) + layer_info \
        + struct.pack(">I", 0)
    header = b"8BPS" + struct.pack(">H", version) + b"\x00" * 6 \
        + struct.pack(">HIIHH", len(planes), height + 2, width + 4,
                      depth, mode)
    merged = struct.pack(">H", 0) + b"\x00" * (
        len(planes) * (width + 4) * (height + 2))
    return header + struct.pack(">II", 0, 0) \
        + struct.pack(">I", len(layer_mask)) + layer_mask + merged


def test_psd_read_rle_three_channel(tmp_path):
    # 6x2 layer, RGB only (no alpha -> reads fully opaque).
    planes = {
        0: [bytes([10, 20, 30, 99, 99, 99]),
            bytes([1, 2, 3, 7, 7, 7])],
        1: [bytes([40, 50, 60, 88, 88, 88]),
            bytes([4, 5, 6, 8, 8, 8])],
        2: [bytes([70, 80, 90, 77, 77, 77]),
            bytes([9, 10, 11, 12, 12, 12])],
    }
    path = tmp_path / "rle.psd"
    path.write_bytes(_hand_built_psd(planes, compression=1))
    result = psdio.read_psd(path)
    assert (result["width"], result["height"]) == (10, 4)
    (layer,) = result["layers"]
    assert layer["name"] == "fixture"
    assert layer["offset"] == (2, 1)
    assert layer["opacity"] == 90
    assert layer["visible"] is True
    arr = np.asarray(layer["rgba"])
    assert arr.shape == (2, 6, 4)
    assert list(arr[0, 0]) == [10, 40, 70, 255]
    assert list(arr[0, 5]) == [99, 88, 77, 255]
    assert list(arr[1, 3]) == [7, 8, 12, 255]


def test_packbits_decoder_unit():
    # literal run, repeat run, no-op header
    assert psdio._packbits_decode(
        bytes([2, 1, 2, 3, 128, 254, 9]), 6) == \
        bytes([1, 2, 3, 9, 9, 9])
    with pytest.raises(ValueError, match="PackBits"):
        psdio._packbits_decode(bytes([5, 1]), 6)


@pytest.mark.parametrize("kwargs,match", [
    ({"version": 2}, "PSB"),
    ({"depth": 16}, "bit depth 16"),
    ({"mode": 4}, "CMYK"),
    ({"compression": 2}, "compression"),
])
def test_psd_read_unsupported(tmp_path, kwargs, match):
    planes = {0: [b"\x01\x02\x03\x04"], 1: [b"\x05\x06\x07\x08"],
              2: [b"\x09\x0a\x0b\x0c"], -1: [b"\xff\xff\xff\xff"]}
    path = tmp_path / "bad.psd"
    path.write_bytes(_hand_built_psd(planes, **kwargs))
    with pytest.raises(ValueError, match=match):
        psdio.read_psd(path)


def test_psd_read_not_a_psd(tmp_path):
    path = tmp_path / "nope.psd"
    path.write_bytes(b"PNG....")
    with pytest.raises(ValueError, match="8BPS"):
        psdio.read_psd(path)


# --------------------------------------------------------------------
# aeexport
# --------------------------------------------------------------------

def _project():
    return {
        "name": "hero",
        "canvas": {"width": 800, "height": 1000},
        "base_folder": "C:/exports/hero",
        "layers": [
            {"name": "back hair", "file": "layers/001_back.png",
             "offset": [300, 50], "pivot": [400, 80],
             "parent": "BONE_HEAD", "hair": True},
            {"name": "face", "file": "layers/002_face.png",
             "offset": [330, 120], "pivot": [400, 200],
             "parent": "BONE_HEAD", "opacity": 128},
            {"name": "arm-l", "file": "layers/003_arm.png",
             "offset": [200, 300], "pivot": [280, 320],
             "parent": "IK_ARM_L_MID", "visible": False},
        ],
        "nulls": [
            {"name": "BONE_HEAD", "pos": [400, 200],
             "parent": "CTRL_MASTER"},
            {"name": "IK_ARM_L_ROOT", "pos": [280, 320]},
            {"name": "IK_ARM_L_MID", "pos": [220, 460]},
            {"name": "IK_ARM_L_END", "pos": [200, 600]},
        ],
        "pins": [
            {"name": "shoulder", "layer": "arm-l",
             "pos": [280, 320], "parent_null": "IK_ARM_L_ROOT"},
            {"name": "PIN_elbow", "layer": "arm-l",
             "pos": [220, 460], "parent_null": "IK_ARM_L_MID"},
        ],
        "ik_chains": [
            {"name": "arm-l", "root": "IK_ARM_L_ROOT",
             "mid": "IK_ARM_L_MID", "end": "IK_ARM_L_END",
             "bend_direction": -1, "stiffness": 0.25,
             "limits": {"min": 20, "max": 170}},
        ],
    }


def test_jsx_structure():
    jsx = aeexport.generate_ae_jsx(_project())
    # comp + folder + editable base folder
    assert 'var BASE_FOLDER = "C:/exports/hero";' in jsx
    assert "addComp" in jsx and '"hero_RIGGED", 800, 1000' in jsx
    assert "findFolder" in jsx
    # layers back-to-front, anchor at pivot-offset, opacity, hidden
    assert jsx.index('"back hair"') < jsx.index('"face"') \
        < jsx.index('"arm-l"')
    assert "anchorPoint.setValue([100, 30])" in jsx
    assert "position.setValue([400, 80])" in jsx
    assert "opacity.setValue(50.1961)" in jsx  # 128/255 as percent
    assert "enabled = false" in jsx
    # parenting by name
    assert 'setParentKeepWorld(byName["face"], ' \
        'byName["BONE_HEAD"], [400, 200])' in jsx
    # CTRL_MASTER + every required control
    assert '"CTRL_MASTER"' in jsx
    for control in ("Hair Physics", "Wind Direction",
                    "Wind Strength", "Wind Gust", "Wind Turbulence",
                    "Wind Seed", "Master Amp", "Master Freq",
                    "Master Delay", "Hair Sway", "Hair Stiffness",
                    "Idle Sway", "IK Stiffness"):
        assert f'"{control}"' in jsx, control
    assert "ADBE Checkbox Control" in jsx
    assert "ADBE Angle Control" in jsx
    assert "ADBE Slider Control" in jsx


def test_jsx_pins_are_guided_and_honest():
    jsx = aeexport.generate_ae_jsx(_project())
    assert '"PIN_shoulder"' in jsx
    assert '"PIN_elbow"' in jsx          # no double PIN_ prefix
    assert "PIN_PIN_" not in jsx
    assert "guideLayer = true" in jsx
    assert "ExtendScript cannot create puppet pins" in jsx
    assert "Puppet Pin tool" in jsx
    assert "README_PINS" in jsx


def test_jsx_ik_and_hair_expressions():
    jsx = aeexport.generate_ae_jsx(_project())
    assert '"IK_ARM_L_TARGET"' in jsx
    # mid/end position expressions + rotation alignment
    assert "two-bone IK (mid)" in jsx
    assert "two-bone IK (end)" in jsx
    assert "var bend = -1;" in jsx        # bend sign baked in
    assert 'C.effect(\\"IK Stiffness\\")' in jsx
    assert "0.25" in jsx                  # chain stiffness
    # hair expression on the hair layer only, CTRL trimmed
    assert "hair physics -- back hair" in jsx
    for control in ("Hair Physics", "Wind Direction",
                    "Wind Strength", "Wind Gust", "Wind Turbulence",
                    "Wind Seed", "Master Amp", "Master Freq",
                    "Master Delay", "Hair Sway", "Hair Stiffness",
                    "Idle Sway"):
        assert f'effect(\\"{control}\\")' in jsx, control


def test_jsx_string_escaping():
    project = _project()
    nasty = 'a"b\\c\nd\te'
    project["layers"][0]["name"] = nasty
    project["layers"][0]["file"] = 'layers/x"y.png'
    jsx = aeexport.generate_ae_jsx(project)
    # The name appears only as an escaped JS string literal:
    # quote, backslash, newline and tab are all escaped, so the
    # raw name (with a real newline) never breaks a literal.
    assert json.dumps(nasty) in jsx
    assert nasty not in jsx
    assert json.dumps('layers/x"y.png') in jsx


def test_jsx_validation():
    project = _project()
    project["layers"][0]["parent"] = "NOPE"
    with pytest.raises(ValueError, match="parent"):
        aeexport.generate_ae_jsx(project)

    project = _project()
    project["nulls"].append({"name": "face", "pos": [0, 0]})
    with pytest.raises(ValueError, match="duplicate"):
        aeexport.generate_ae_jsx(project)

    project = _project()
    del project["canvas"]
    with pytest.raises(ValueError, match="canvas"):
        aeexport.generate_ae_jsx(project)

    project = _project()
    project["nulls"][0]["parent"] = "BONE_HEAD"
    with pytest.raises(ValueError, match="own parent|cycle"):
        aeexport.generate_ae_jsx(project)


def test_write_ae_export(tmp_path):
    project = _project()
    images = {layer["name"]: Image.fromarray(
        _layer_image(10, 12, i), "RGBA")
        for i, layer in enumerate(project["layers"])}
    result = aeexport.write_ae_export(
        tmp_path / "export", project, images)
    assert os.path.isfile(result["jsx"])
    assert os.path.isfile(result["rig_json"])
    assert len(result["layers"]) == 3
    for png in result["layers"]:
        assert os.path.isfile(png)
        with Image.open(png) as img:
            assert img.size == (10, 12)
    rig = json.loads(open(result["rig_json"]).read())
    assert rig["layers"][0]["file"] == "layers/001_back.png"
    assert rig["base_folder"] == result["dir"]
    jsx = open(result["jsx"]).read()
    assert f'var BASE_FOLDER = {json.dumps(result["dir"])};' in jsx
    assert '"hero_RIGGED"' in jsx
    # the caller's project dict is not mutated
    assert project["layers"][0]["file"] == "layers/001_back.png"
    assert "base_folder" in project  # original value kept
    assert project["base_folder"] == "C:/exports/hero"


def test_write_ae_export_missing_image(tmp_path):
    with pytest.raises(ValueError, match="no image"):
        aeexport.write_ae_export(tmp_path / "export", _project(),
                                 {})
