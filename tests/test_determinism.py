"""Audit C9: determinism / reproducibility fingerprint.

Fixture replicates the stored patterns: a legacy manifest with
only an absolute source path and a dirty git tree (stored
schoolgirl), transparent RGB under alpha <= 12 (B11: schoolgirl
1,713,861 px), and the re-split comparison problem -- a score
delta credited to code when the source or settings actually
changed.  The fingerprint must be stable for an untouched folder,
distinguish PNG re-encoding from a real pixel change, name every
differing layer/identity field, and never modify its input.
"""
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from PIL import Image

from amvcharsplit.determinism import (compare_results,
                                      fingerprint_result,
                                      format_report)

W, H = 60, 40


def _layer(colour, box, transparent_rgb=False):
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    if transparent_rgb:
        arr[:, :, :3] = (200, 30, 30)  # source RGB under alpha 0
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = colour
    return arr


def _environment(seg_sha="b" * 64):
    return {"version": 1, "python": "3.12.3",
            "libraries": {"numpy": {"distribution": "numpy",
                                    "version": "2.5.4"}},
            "models": {
                "segment_unet": {"file": "segment_unet_int8.onnx",
                                 "status": "present",
                                 "sha256": seg_sha, "bytes": 10},
                "big_lama": {"file": "big_lama.pt",
                             "status": "missing", "sha256": None,
                             "bytes": None}},
            "rng": {"seed": None,
                    "note": "pipeline uses no random number "
                            "generation"}}


def _result(root, name="result", settings=None, source_file=None,
            dirty=True, face_colour=(240, 200, 180, 255),
            environment=None):
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "layers"))
    specs = [("face", _layer(face_colour, (10, 5, 30, 25),
                             transparent_rgb=True)),
             ("topwear", _layer((40, 60, 200, 255), (5, 25, 55, 38)))]
    layers = []
    for i, (lname, arr) in enumerate(specs):
        fname = f"layers/L{i:03d}_{lname}.png"
        Image.fromarray(arr).save(os.path.join(d, fname))
        layers.append({"name": lname, "file": fname,
                       "kind": "cutout", "parent": None, "z": i})
    manifest = {"tool": "AMVCharSplit", "version": 1,
                "git": {"head": "abc1234", "dirty": dirty},
                "source": "/somewhere/schoolgirl.jpg",
                "canvas": {"width": W, "height": H},
                "settings": settings if settings is not None
                else {"cut_hair": True, "underlap": 6},
                "layers": layers,
                "composite_order": [l["name"] for l in layers],
                "qa_verdict": "fail", "qa_fail_flags": ["x"]}
    if source_file is not None:
        manifest["source_file"] = source_file
        manifest["tool_version"] = "0.6.0"
        manifest["schema_version"] = 1
    if environment is not None:
        manifest["environment"] = environment
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return d


def _tree_hashes(root):
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for fname in files:
            path = os.path.join(dirpath, fname)
            out[os.path.relpath(path, root)] = hashlib.sha256(
                open(path, "rb").read()).hexdigest()
    return out


def test_fingerprint_stable_gaps_named_input_untouched(tmp_path):
    d = _result(str(tmp_path))
    before = _tree_hashes(d)
    rep = fingerprint_result(d)
    assert rep["fingerprint"] and rep["pixel_fingerprint"]
    assert fingerprint_result(d)["fingerprint"] == rep["fingerprint"]
    assert _tree_hashes(d) == before  # read-only
    assert rep["layer_count"] == 2
    face = next(e for e in rep["layers"] if e["name"] == "face")
    assert face["claimed_px"] == 20 * 20
    # B11 measure: RGB under alpha <= 12 outside the claimed box.
    assert face["transparent_rgb_px"] == W * H - 20 * 20
    gaps = " ".join(rep["gaps"])
    assert "source image hash not recorded" in gaps
    assert "dirty git tree" in gaps
    assert "model file hashes" in gaps
    assert "fingerprint:" in format_report(rep)


def test_compare_verdicts_and_named_diffs(tmp_path):
    old = _result(str(tmp_path), "old")
    # Byte-identical copy under a different path: same measurement.
    same = os.path.join(str(tmp_path), "same")
    shutil.copytree(old, same)
    cmp_same = compare_results(old, same)
    assert cmp_same["verdict"] == "byte-identical", cmp_same
    assert not cmp_same["changed_layers"]

    # Re-encoded PNG (different compression), same pixels:
    # pixel-identical, encoding-only layer named.
    reenc = os.path.join(str(tmp_path), "reenc")
    shutil.copytree(old, reenc)
    face_path = os.path.join(reenc, "layers", "L000_face.png")
    Image.open(face_path).save(face_path, compress_level=0)
    cmp_reenc = compare_results(old, reenc)
    assert cmp_reenc["verdict"] == "pixel-identical", cmp_reenc
    assert cmp_reenc["encoding_only_layers"] == ["face"]

    # One layer's pixels change AND settings change: different,
    # both named, score delta flagged not-code-alone.
    changed = _result(str(tmp_path), "changed",
                      settings={"cut_hair": False, "underlap": 6},
                      face_colour=(100, 200, 180, 255))
    cmp_changed = compare_results(old, changed)
    assert cmp_changed["verdict"] == "different"
    assert [c["name"] for c in cmp_changed["changed_layers"]] == ["face"]
    assert "settings_sha256" in cmp_changed["identity_diffs"]
    assert any("NOT attributable to code alone" in n
               for n in cmp_changed["notes"])
    assert "verdict: different" in format_report(cmp_changed)


def test_modern_manifest_has_no_legacy_gaps(tmp_path):
    d = _result(str(tmp_path), dirty=False,
                source_file={"file": "schoolgirl.jpg",
                             "sha256": "a" * 64, "bytes": 123})
    rep = fingerprint_result(d)
    gaps = " ".join(rep["gaps"])
    assert "source image hash not recorded" not in gaps
    assert "dirty git tree" not in gaps
    assert rep["identity"]["source_sha256"] == "a" * 64
    # Missing layer file is a named problem, never a crash.
    os.remove(os.path.join(d, "layers", "L001_topwear.png"))
    rep2 = fingerprint_result(d)
    assert any("topwear" in p for p in rep2["problems"])
    assert rep2["fingerprint"] != rep["fingerprint"]


def test_environment_record_closes_standing_gaps(tmp_path):
    # Cycle 5132: a manifest carrying the environment record no
    # longer gets the blanket model/library gaps -- only the
    # per-model gap for weights that were actually absent.
    d = _result(str(tmp_path), "modern", dirty=False,
                source_file={"file": "schoolgirl.jpg",
                             "sha256": "a" * 64, "bytes": 123},
                environment=_environment())
    rep = fingerprint_result(d)
    gaps = " ".join(rep["gaps"])
    assert "model file hashes are not recorded" not in gaps
    assert "library versions" not in gaps
    assert "model big_lama hash not recorded" in gaps
    assert "segment_unet" not in gaps
    assert rep["identity"]["environment_sha256"]

    # A weights swap (same layers, same settings) is an identity
    # diff naming the model, flagged not-code-alone -- the exact
    # confound the record exists to expose.
    swapped = _result(str(tmp_path), "swapped", dirty=False,
                      source_file={"file": "schoolgirl.jpg",
                                   "sha256": "a" * 64, "bytes": 123},
                      environment=_environment(seg_sha="c" * 64))
    cmp_env = compare_results(d, swapped)
    assert "environment_sha256" in cmp_env["identity_diffs"]
    assert any("model segment_unet" in n
               and "NOT attributable to code alone" in n
               for n in cmp_env["notes"]), cmp_env["notes"]
    # Same pixels: still the same measurement, bookkeeping aside.
    assert cmp_env["verdict"] == "pixel-identical"


def test_unusable_plates_and_wrong_shapes_named_not_certified(tmp_path):
    # Cycle 5191 (mirror of ae-check/QA/crop-sheet/diff cycles
    # 5184-5190): the fingerprint hashed an alpha-less flattened
    # plate and a wrong-size thumbnail clean (claimed_px the
    # whole canvas / in thumbnail coordinates, zero problems),
    # wrong-shape git/source_file/environment records crashed,
    # layers-as-string silently fingerprinted as a zero-layer
    # result, and two folders with a corrupt face + missing hair
    # on BOTH sides compared byte/pixel-identical -- "scores are
    # the same measurement" -- with the comparison report
    # printing neither side's problems.
    d = _result(str(tmp_path), "flat")
    Image.new("RGB", (W, H), (240, 200, 180)).save(
        os.path.join(d, "layers", "L000_face.png"))
    Image.new("RGBA", (10, 10), (40, 60, 200, 255)).save(
        os.path.join(d, "layers", "L001_topwear.png"))
    rep = fingerprint_result(d)
    probs = " ".join(rep["problems"])
    assert "face" in probs and "no alpha channel" in probs
    assert "topwear" in probs and "10x10" in probs
    face = next(e for e in rep["layers"] if e["name"] == "face")
    top = next(e for e in rep["layers"] if e["name"] == "topwear")
    assert face["no_alpha"] and top["wrong_size"]
    assert face["file_sha256"] and face["pixel_sha256"]  # identity kept

    # Corrupt + missing on both sides, different corrupt bytes:
    # never pixel-identical, problems printed, layers named.
    sides = []
    for name, junk in (("a", b"junk-a"), ("b", b"junk-b-longer")):
        side = _result(str(tmp_path), name)
        with open(os.path.join(side, "layers", "L000_face.png"),
                  "wb") as f:
            f.write(junk)
        os.remove(os.path.join(side, "layers", "L001_topwear.png"))
        sides.append(side)
    cmp_bad = compare_results(*sides)
    assert cmp_bad["verdict"] == "different", cmp_bad
    assert cmp_bad["unusable_layers"] == {
        "old": ["face", "topwear"], "new": ["face", "topwear"]}
    text = format_report(cmp_bad)
    assert "old problem:" in text and "new problem:" in text
    assert "same measurement" not in text
    # Same corrupt bytes: byte-identical files, but the report
    # says that certifies files, not a usable measurement.
    shutil.copytree(sides[0], os.path.join(str(tmp_path), "a2"))
    cmp_same_bad = compare_results(
        sides[0], os.path.join(str(tmp_path), "a2"))
    assert cmp_same_bad["verdict"] == "byte-identical"
    assert any("not a usable measurement" in n
               for n in cmp_same_bad["notes"])

    # Wrong shapes named, never crash, never silent-empty.
    for label, mutate in (
            ("git", lambda m: m.update(git="abc")),
            ("source_file", lambda m: m.update(source_file="x.png")),
            ("layers", lambda m: m.update(layers="face")),
            ("environment", lambda m: m.update(environment={
                "models": ["m"], "libraries": "numpy",
                "rng": "none"})),
            ("file int", lambda m: m["layers"][0].update(file=7)),
            ("name list", lambda m: m["layers"][0].update(
                name=["face"]))):
        d = _result(str(tmp_path), f"shape_{label.replace(' ', '_')}")
        mpath = os.path.join(d, "manifest.json")
        manifest = json.load(open(mpath))
        mutate(manifest)
        json.dump(manifest, open(mpath, "w"))
        rep = fingerprint_result(d)
        assert rep["problems"] or rep["gaps"], (label, rep)
        if label == "layers":
            assert rep["layer_count"] == 0
            assert any("layers is not a list" in p
                       for p in rep["problems"])
    # Healthy result still problem-free (stored-output shape).
    assert fingerprint_result(_result(str(tmp_path), "ok"))["problems"] == []


def test_compare_pairs_spelling_renames_through_taxonomy(tmp_path):
    """Cycle 5256: exact-spelling matching read a section that
    changed spelling between runs (pre-A11 "Hair strand 01",
    skirt -> bottomwear, bare iris-l -> full circle) as dropped
    + added -- a rename with identical pixels verdicts
    "different", a rename with a pixel change hid the movement,
    a variant-spelled composite_order entry likewise, and a
    genuine reorder was a bare "different" with no named cause.
    Stored probe: 849 capitalised layers and 9 identities under
    two spellings across 290 scratch manifests / 7,214 layers."""
    def result(name, specs, order=None):
        d = os.path.join(str(tmp_path), name)
        os.makedirs(os.path.join(d, "layers"))
        layers = []
        for i, (lname, colour, box) in enumerate(specs):
            fname = f"layers/L{i:03d}.png"
            Image.fromarray(_layer(colour, box)).save(
                os.path.join(d, fname))
            layers.append({"name": lname, "file": fname,
                           "kind": "cutout", "parent": None, "z": i})
        manifest = {"tool": "AMVCharSplit", "version": 1,
                    "git": {"head": "abc1234", "dirty": False},
                    "canvas": {"width": W, "height": H},
                    "settings": {"cut_hair": True},
                    "layers": layers,
                    "composite_order": order or
                    [s[0] for s in specs],
                    "qa_verdict": "fail", "qa_fail_flags": ["x"]}
        with open(os.path.join(d, "manifest.json"), "w") as f:
            json.dump(manifest, f)
        return d

    face = ((240, 200, 180, 255), (10, 5, 30, 25))
    skirt = ((200, 40, 40, 255), (5, 25, 55, 38))
    strand = ((30, 30, 30, 255), (10, 0, 50, 8))
    iris = ((40, 80, 200, 255), (15, 10, 20, 15))
    old = result("old", [("Face", *face), ("skirt", *skirt),
                         ("Hair strand 01", *strand),
                         ("iris-l", *iris)])
    new = result("new", [("face", *face), ("bottomwear", *skirt),
                         ("hair strand 01", *strand),
                         ("iris-l (full circle)", *iris)])
    cmp = compare_results(old, new)
    assert cmp["verdict"] == "pixel-identical", cmp["notes"]
    assert cmp["added_layers"] == [] and cmp["dropped_layers"] == []
    assert {(r["old"], r["new"]) for r in cmp["renamed_layers"]} == {
        ("Face", "face"), ("skirt", "bottomwear"),
        ("Hair strand 01", "hair strand 01"),
        ("iris-l", "iris-l (full circle)")}
    assert "renamed layer: skirt -> bottomwear" in \
        format_report(cmp)
    # Fingerprints still record the spelling as written.
    assert cmp["old"]["fingerprint"] != cmp["new"]["fingerprint"]

    # Rename + pixel change: movement compared under new name.
    changed = result("changed",
                     [("face", (100, 100, 100, 255), face[1]),
                      ("bottomwear", *skirt),
                      ("hair strand 01", *strand),
                      ("iris-l (full circle)", *iris)])
    cmp = compare_results(old, changed)
    assert cmp["verdict"] == "different"
    assert cmp["added_layers"] == [] and cmp["dropped_layers"] == []
    assert [(c["name"], c.get("old_name"))
            for c in cmp["changed_layers"]] == [("face", "Face")]

    # Composite order: variant spelling is bookkeeping, a
    # genuine reorder is named, not a bare "different".
    o_old = result("o_old", [("face", *face),
                             ("bottomwear", *skirt)],
                   order=["Face", "skirt"])
    o_new = result("o_new", [("face", *face),
                             ("bottomwear", *skirt)],
                   order=["face", "bottomwear"])
    cmp = compare_results(o_old, o_new)
    assert cmp["verdict"] == "pixel-identical", cmp["notes"]
    assert cmp["composite_order_diff"] is None
    o_swap = result("o_swap", [("face", *face),
                               ("bottomwear", *skirt)],
                    order=["bottomwear", "face"])
    cmp = compare_results(o_new, o_swap)
    assert cmp["verdict"] == "different"
    assert cmp["composite_order_diff"] == {
        "old": ["face", "bottomwear"],
        "new": ["bottomwear", "face"]}
    assert "composite order:" in format_report(cmp)

    # Never guessed: ambiguous (both spellings shipped), lookalike,
    # view mismatch and _inpainted twin stay added/dropped.
    amb_old = result("amb_old", [("Face", *face), ("face", *face)])
    amb_new = result("amb_new", [("face", *face)])
    cmp = compare_results(amb_old, amb_new)
    assert cmp["renamed_layers"] == []
    assert cmp["dropped_layers"] == ["Face"]
    assert cmp["verdict"] == "different"
    for i, (o_name, n_name) in enumerate(
            (("faceplate", "Faceplate"), ("face", "face_inpainted"),
             ("front face", "face"))):
        cmp = compare_results(result(f"np{i}o", [(o_name, *face)]),
                              result(f"np{i}n", [(n_name, *face)]))
        assert cmp["renamed_layers"] == [], (o_name, n_name)
        assert cmp["added_layers"] == [n_name]
        assert cmp["dropped_layers"] == [o_name]
        assert cmp["verdict"] == "different"

    # Duplicate names cannot certify pixel-identical.
    dup_old = result("dup_old", [("face", *face), ("face", *face)])
    dup_new = result("dup_new", [("face", *face)])
    cmp = compare_results(dup_old, dup_new)
    assert cmp["verdict"] == "different"
    assert any("duplicate layer names" in p
               for p in cmp["old"]["problems"])


def test_unknown_combined_sections_named_never_certified(tmp_path):
    # Cycle 5280: gate 10 / diff / rig name a joined piece, but
    # the fingerprint never recorded combined_from -- joining
    # face+neck into "face" at the same pixels verdicts
    # byte-identical, kind "combined" pixel-identical, and an
    # unknown "front hair combined" on both sides read clean.
    old = _result(str(tmp_path), "old")

    def variant(name, mutate):
        d = os.path.join(str(tmp_path), name)
        shutil.copytree(old, d)
        path = os.path.join(d, "manifest.json")
        with open(path) as f:
            manifest = json.load(f)
        mutate(manifest)
        with open(path, "w") as f:
            json.dump(manifest, f)
        return d

    for name, mutate in (
            ("joined", lambda m: m["layers"][0].update(
                combined_from=["face", "neck"])),
            ("joined_kind", lambda m: m["layers"][0].update(
                combined_from=["face", "neck"],
                kind="combined")),
            ("kind_only", lambda m: m["layers"][0].update(
                kind="combined"))):
        cmp = compare_results(old, variant(name, mutate))
        assert cmp["verdict"] == "different", (name, cmp["notes"])
        assert cmp["old"]["fingerprint"] != \
            cmp["new"]["fingerprint"], name
        assert cmp["section_problems"]["old"] == []
        assert any("face: combined layer" in p
                   for p in cmp["section_problems"]["new"]), name
        assert any("combined layer" in p
                   for p in cmp["new"]["problems"]), name
        assert "new section problem: face:" in format_report(cmp)

    # Unknown section identical on both sides: the files are
    # byte-identical, but the problem is named, never clean.
    unknown = variant("unknown", lambda m: (
        m["layers"][0].update(name="front hair combined"),
        m.update(composite_order=["front hair combined",
                                  "topwear"])))
    unknown2 = os.path.join(str(tmp_path), "unknown2")
    shutil.copytree(unknown, unknown2)
    cmp = compare_results(unknown, unknown2)
    assert cmp["verdict"] == "byte-identical"
    assert cmp["section_problems"]["old"] and \
        cmp["section_problems"]["new"]
    assert any("unknown section" in p
               for p in cmp["old"]["problems"])
    assert any("problems included" in n for n in cmp["notes"])

    # A joined layer never pairs as a rename of a constituent.
    joined_rename = variant("joined_rename", lambda m: (
        m["layers"][0].update(
            name="Face", combined_from=["face", "neck"]),
        m.update(composite_order=["Face", "topwear"])))
    cmp = compare_results(old, joined_rename)
    assert cmp["renamed_layers"] == []
    assert cmp["added_layers"] == ["Face"]
    assert cmp["dropped_layers"] == ["face"]
    assert cmp["verdict"] == "different"

    # Clean pins: single-constituent rename and a view-N sheet
    # label stay problem-free and pixel-identical.
    single = variant("single", lambda m: m["layers"][0].update(
        combined_from=["face"]))
    cmp = compare_results(old, single)
    assert cmp["verdict"] == "pixel-identical", cmp["notes"]
    assert cmp["section_problems"] == {"old": [], "new": []}
    assert cmp["new"]["problems"] == []
    view = variant("view", lambda m: (
        m["layers"][0].update(name="view 1 face"),
        m.update(composite_order=["view 1 face", "topwear"])))
    rep = fingerprint_result(view)
    assert rep["problems"] == [], rep["problems"]
    face = next(e for e in rep["layers"]
                if e["name"] == "view 1 face")
    assert face["section_problem"] is None
    # Ordinary layers record no combine, so their fingerprint
    # core is unchanged from stored baselines.
    plain = fingerprint_result(old)
    assert all(e["combined_from"] is None
               and e["section_problem"] is None
               for e in plain["layers"])
