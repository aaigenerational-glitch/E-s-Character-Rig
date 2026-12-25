"""Audit A11: naming/taxonomy consistency.

Reproduces the measured drift: strands emitted as the only
capitalised base ("Hair strand 01", sheet "front Hair strand 01"),
skirt/bottomwear aliasing decided per-file, arm/sleeve contract as
a qa.py comment, emitted classes (belt/bodice/headwear/glasses/
prop/background) and gaps (handwear/accessory) with no
recorded contract, and colorize missing the emitted "ears-r"
spelling so ears silently got no palette.
"""

from amvcharsplit import colorize, taxonomy
from amvcharsplit.split import _finalise_layer_records, _manifest_header


def test_canonical_names_are_all_lowercase():
    assert taxonomy.canonical_layer_name("Hair strand 01") == \
        "hair strand 01"
    assert taxonomy.canonical_layer_name("front Hair strand 01") == \
        "front hair strand 01"
    assert taxonomy.canonical_layer_name("back Hair strand 12") == \
        "back hair strand 12"
    # already-canonical names are untouched, suffixes preserved
    for name in ("topwear piece 03", "back topwear piece 02",
                 "iris-l (full circle)", "eyewhite-r_inpainted",
                 "ears-r", "back back hair", "side front hair",
                 "hair base", "leg-l"):
        assert taxonomy.canonical_layer_name(name) == name


def test_view_prefix_only_when_remainder_is_a_class():
    # "back hair" alone is a base, not view back + "hair"
    p = taxonomy.parse_layer_name("back hair")
    assert p["view"] is None and p["base"] == "back hair"
    p = taxonomy.parse_layer_name("back back hair")
    assert p["view"] == "back" and p["base"] == "back hair"
    p = taxonomy.parse_layer_name("side front hair")
    assert p["view"] == "side" and p["base"] == "front hair"


def test_skirt_bottomwear_one_class_garment_word_kept():
    assert taxonomy.parse_layer_name("skirt")["base"] == "bottomwear"
    assert taxonomy.parse_layer_name("front skirt")["base"] == \
        "bottomwear"
    assert taxonomy.family_for("skirt") == \
        taxonomy.family_for("bottomwear piece 01") == "bottomwear"
    # aliasing is a contract decision, not a rename
    assert taxonomy.canonical_layer_name("skirt") == "skirt"


def test_arm_is_skin_sleeve_is_garment():
    assert taxonomy.family_for("arm-l") == "skin"
    assert taxonomy.record_for("arm-l")["kind"] == "skin"
    assert taxonomy.family_for("sleeve-r") == "topwear"
    assert taxonomy.record_for("sleeve-r")["kind"] == "garment"


def test_emitted_classes_and_recorded_gaps():
    for name in ("belt", "bodice", "collar", "headwear", "glasses",
                 "prop", "background", "hands", "neck"):
        rec = taxonomy.record_for(name)
        assert rec["known"] and rec["status"] == "emitted", name
    assert set(taxonomy.GAPS) == {"handwear", "accessory"}
    # Hosiery left the gaps in cycle 5363 (foreign-carve
    # bridge split emits hosiery-l/r sock sections).
    assert taxonomy.record_for("hosiery-l")["status"] == "emitted"
    assert taxonomy.record_for("hosiery-l")["family"] == "hosiery"
    for gap in taxonomy.GAPS:
        assert taxonomy.record_for(gap)["status"] == "gap"
    # unknown names are visible contract violations, never coerced
    rec = taxonomy.record_for("mystery part")
    assert rec == {"class": None, "family": None, "known": False}
    assert taxonomy.canonical_layer_name("Mystery Part") == \
        "mystery part"


def test_finalise_canonicalises_names_parents_and_annotates():
    records = [
        {"name": "front Hair strand 01", "pixels": 100,
         "parent": "front hair base"},
        {"name": "front hair base", "pixels": 500, "parent": None},
        {"name": "front skirt", "pixels": 300,
         "parent": "front topwear"},
        {"name": "front topwear", "pixels": 900, "parent": None},
        {"name": "mystery part", "pixels": 10, "parent": None},
    ]
    kept, dropped, repairs, suppressed = \
        _finalise_layer_records(records)
    names = [r["name"] for r in kept]
    assert "front hair strand 01" in names
    assert not any("Hair" in n for n in names)
    strand = kept[names.index("front hair strand 01")]
    assert strand["parent"] == "front hair base"
    assert strand["taxonomy"]["class"] == "hair strand"
    skirt = kept[names.index("front skirt")]
    assert skirt["taxonomy"]["class"] == "bottomwear"
    assert skirt["taxonomy"]["family"] == "bottomwear"
    mystery = kept[names.index("mystery part")]
    assert mystery["taxonomy"]["known"] is False
    assert dropped == [] and suppressed == []


def test_manifest_header_carries_taxonomy_contract(tmp_path):
    src = tmp_path / "x.png"
    src.write_bytes(b"png")
    header = _manifest_header(str(src))
    tax = header["taxonomy"]
    assert tax["version"] == taxonomy.TAXONOMY_VERSION
    assert tax["aliases"]["skirt"] == "bottomwear"
    assert set(tax["gaps"]) == {"handwear", "accessory"}


def test_colorize_knows_emitted_ear_spelling_and_strands():
    assert colorize.class_id_for_layer("ears-r") == 5
    assert colorize.class_id_for_layer("ears-l") == 5
    assert colorize.class_id_for_layer("hair strand 02") == 8
    # pre-A11 spelling still resolves
    assert colorize.class_id_for_layer("Hair strand 02") == 8


def test_unusable_names_raise_and_spelling_drift_normalises():
    # Non-string names crashed on .strip (AttributeError) or, for
    # bytes, on endswith (TypeError), sinking the consumer instead
    # of naming the bad record; every entry point now raises
    # ValueError, matching colorize.class_id_for_layer.
    import pytest
    for bad in (None, 123, ["face"], b"face", True):
        for fn in (taxonomy.parse_layer_name,
                   taxonomy.canonical_layer_name,
                   taxonomy.family_for, taxonomy.record_for):
            with pytest.raises(ValueError):
                fn(bad)
    # Case-insensitive matching includes the suffixes: an uppercase
    # suffix read as an unknown contract violation while
    # canonicalisation silently produced the known spelling.
    p = taxonomy.parse_layer_name("iris-l (FULL CIRCLE)")
    assert p["base"] == "iris" and p["full_circle"]
    assert taxonomy.canonical_layer_name("iris-l (FULL CIRCLE)") == \
        "iris-l (full circle)"
    p = taxonomy.parse_layer_name("eyewhite-r_INPAINTED")
    assert p["base"] == "eyewhite" and p["inpainted"]
    # Whitespace runs are the same spelling drift as the
    # capitalised strand: tabs/double spaces parse and canonicalise
    # instead of reading unknown.
    assert taxonomy.canonical_layer_name(
        "front  hair strand 01") == "front hair strand 01"
    assert taxonomy.canonical_layer_name("hair strand\t01") == \
        "hair strand 01"
    assert taxonomy.canonical_layer_name("topwear\tpiece\t03") == \
        "topwear piece 03"
    assert taxonomy.canonical_layer_name("iris-l  (full circle)") == \
        "iris-l (full circle)"
    # Piece 00 certifies nothing: numbering starts at 01, so a 00
    # piece is a visible unknown, never a known hair strand.
    for name in ("hair strand 00", "topwear piece 00"):
        assert taxonomy.parse_layer_name(name)["base"] is None
        assert taxonomy.record_for(name)["known"] is False
    # Non-ASCII digits were silently coerced by int() into a piece
    # number the emitter never wrote; they stay unknown.
    assert taxonomy.parse_layer_name(
        "hair strand \u0660\u0661")["base"] is None
    # A multi-thousand-digit piece crashed int conversion; an
    # over-long digit run is simply not a piece number.
    assert taxonomy.parse_layer_name(
        "hair strand " + "9" * 5000)["base"] is None
    # Healthy spellings are untouched.
    assert taxonomy.canonical_layer_name("hair strand 01") == \
        "hair strand 01"
    assert taxonomy.parse_layer_name("back back hair")["base"] == \
        "back hair"


def test_resolve_reference_through_taxonomy_identity():
    """Loop cycle 5254: the reference resolver promoted from
    aeplan (5250) so every prototype shares it.  Exact
    spelling wins, a unique identity match resolves, several
    are ambiguous and never guessed, lookalikes and view/twin
    mismatches never resolve, non-strings name nothing."""
    names = {n: n for n in (
        "face", "bottomwear", "ear-l", "iris-l (full circle)",
        "front face", "face_inpainted", "hair strand 01")}
    resolve = taxonomy.resolve_reference
    assert resolve("face", names) == ("face", False)
    assert resolve("Face", names) == ("face", False)
    assert resolve("skirt", names) == ("bottomwear", False)
    assert resolve("ears-l", names) == ("ear-l", False)
    assert resolve("iris-l", names) == (
        "iris-l (full circle)", False)
    assert resolve("Hair Strand 01", names) == (
        "hair strand 01", False)
    # Lookalike / unknown / view- and twin-mismatch: no home.
    for ref in ("faceplate", "hair combined", "back face",
                "front face_inpainted", "hair strand 02"):
        assert resolve(ref, names) == (None, False), ref
    # The twin itself resolves only to the twin.
    assert resolve("Face_Inpainted", names) == (
        "face_inpainted", False)
    # Both spellings shipped: a third spelling is ambiguous,
    # an exact one still wins.
    both = {"face": "face", "Face": "Face"}
    assert resolve("FACE", both) == (None, True)
    assert resolve("Face", both) == ("Face", False)
    # Non-string references name nothing (and never crash on
    # an unhashable value).
    for ref in (None, 7, ["face"]):
        assert resolve(ref, names) == (None, False)
    assert taxonomy.reference_identity("faceplate") is None
    assert taxonomy.reference_identity("Face") == \
        taxonomy.reference_identity("face")
