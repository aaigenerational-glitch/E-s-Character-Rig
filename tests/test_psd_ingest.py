"""PSD ingestion: name mapping, licence gate, modal/amodal truth."""
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
sys.path.insert(0, os.path.expanduser("~/workspace/scratch/psdtools_lib"))

import psd_ingest  # noqa: E402
from amvcharsplit.distill import STUDENT_V2_CLASSES, IGNORE_ID  # noqa: E402

ENTRY = {"licence": "CC0-1.0", "source": "synthetic fixture",
         "character_id": "fixture_char", "view": "front"}


@pytest.mark.parametrize("name,cls", [
    ("Back hair", "back hair"), ("Front Hair", "front hair"),
    ("bangs", "front hair"), ("Arm L", "arm"), ("Part_Arm_R", "arm"),
    ("sleeve-l", "arm"), ("Handwear", "arm"),
    ("Eye R white", "eyewhite"), ("sclera_l", "eyewhite"),
    ("Eye L iris", "iris"), ("Eye R lashes", "eyelash"),
    ("Brow L", "eyebrow"), ("Glasses", "eyewear"),
    ("Face", "face"), ("Neck", "neck"), ("Ear R", "ear"),
    ("Torso", "topwear"), ("Uniform Blazer & Bow", "topwear"),
    ("Pleated Skirt", "bottomwear"), ("Lower body", "bottomwear"),
    ("Leg L", "leg"), ("hosiery-r", "leg"),
    ("Shoes", "footwear"), ("Hat", "headwear"),
    ("Background", "bg"), ("hair", "back hair"),
])
def test_name_mapping(name, cls):
    assert psd_ingest.map_layer_name(name)[0] == cls


@pytest.mark.parametrize("name", ["Mystery Blob", "Layer 42", "zzz"])
def test_unmapped_reported_not_guessed(name):
    cls, reason = psd_ingest.map_layer_name(name)
    assert cls is None and reason == "unmapped"


def test_reference_layers_skipped():
    for name in ("Whole parts (reference)", "Body reference",
                 "Eyes, brows and mouth"):
        cls, reason = psd_ingest.map_layer_name(name)
        assert cls is None and reason == "skipped-reference"


@pytest.mark.parametrize("entry", [
    None, {}, {"licence": "", "source": "x", "character_id": "y"},
    {"licence": "unknown", "source": "x", "character_id": "y"},
    {"licence": "CC0", "character_id": "y"},
    {"licence": "CC0", "source": "x"},
])
def test_licence_gate_refuses(entry):
    with pytest.raises(ValueError):
        psd_ingest.check_manifest_entry(entry, "char.psd")


def _make_psd(path):
    """Synthetic 40x60 character: back hair behind face, arm over
    torso, one unmapped blob, one reference duplicate."""
    from psd_tools import PSDImage
    psd = PSDImage.new("RGBA", (40, 60))

    def rect(name, box, rgba):
        img = Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), rgba)
        layer = psd.create_pixel_layer(img, name=name,
                                       top=box[1], left=box[0])
        return layer

    rect("Back hair", (5, 0, 35, 30), (30, 30, 120, 255))
    rect("Torso", (10, 25, 30, 45), (160, 30, 30, 255))
    rect("Face", (12, 5, 28, 22), (240, 200, 170, 255))
    rect("Arm L", (8, 28, 16, 44), (240, 200, 170, 255))
    rect("Mystery Blob", (32, 48, 38, 56), (0, 255, 0, 255))
    ref = rect("Whole body reference", (0, 0, 40, 60), (9, 9, 9, 255))
    ref.visible = False
    psd.save(path)


def test_ingest_modal_amodal(tmp_path):
    psd_path = str(tmp_path / "char.psd")
    _make_psd(psd_path)
    meta = psd_ingest.ingest_psd(psd_path, ENTRY, str(tmp_path / "out"))
    sample = tmp_path / "out" / meta["sample_id"]
    modal = np.asarray(Image.open(sample / "labels_modal.png"))
    cid = {c: i for i, c in enumerate(STUDENT_V2_CLASSES)}
    # face wins over back hair where they overlap (modal truth)
    assert modal[10, 20] == cid["face"]
    # back hair visible beside the face
    assert modal[10, 7] == cid["back hair"]
    # arm wins over torso
    assert modal[35, 12] == cid["arm"]
    assert modal[35, 25] == cid["topwear"]
    # unmapped blob is IGNORE, never bg
    assert modal[52, 35] == IGNORE_ID
    assert modal[58, 2] == cid["bg"]
    # amodal: back hair mask is the WHOLE piece incl. behind face
    amodal_hair = np.asarray(
        Image.open(sample / "labels_amodal" / "back_hair.png"))
    assert amodal_hair[10, 20] == 255
    assert (amodal_hair == 255).sum() == 30 * 30
    # report honesty
    assert [u["layer"] for u in meta["unmapped"]] == ["Mystery Blob"]
    assert [s["layer"] for s in meta["skipped"]] == \
        ["Whole body reference"]
    assert meta["licence"] == "CC0-1.0"
    assert (sample / "composite.png").exists()
    json.loads((sample / "meta.json").read_text())


def test_ingest_refuses_unlicensed(tmp_path):
    psd_path = str(tmp_path / "char.psd")
    _make_psd(psd_path)
    with pytest.raises(ValueError, match="licence"):
        psd_ingest.ingest_psd(psd_path, {"source": "x"},
                              str(tmp_path / "out"))


def test_corpus_requires_manifest(tmp_path):
    _make_psd(str(tmp_path / "char.psd"))
    with pytest.raises(ValueError, match="corpus_manifest"):
        psd_ingest.ingest_corpus(str(tmp_path), str(tmp_path / "out"))
    (tmp_path / "corpus_manifest.json").write_text(
        json.dumps({"other.psd": ENTRY}))
    with pytest.raises(ValueError, match="no licence"):
        psd_ingest.ingest_corpus(str(tmp_path), str(tmp_path / "out"))
    (tmp_path / "corpus_manifest.json").write_text(
        json.dumps({"char.psd": ENTRY}))
    metas = psd_ingest.ingest_corpus(str(tmp_path),
                                     str(tmp_path / "out"))
    assert len(metas) == 1 and metas[0]["character_id"] == "fixture_char"
