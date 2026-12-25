"""Audit A13: regression corpus index/dedupe/labels/golden set."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amvcharsplit.corpus import format_report, golden_set, scan_corpus


def _write(root, name, manifest, qa=None):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    if qa is not None:
        with open(os.path.join(d, "qa.json"), "w") as f:
            json.dump(qa, f)
    return d


def _manifest(source="schoolgirl.jpg", head="abc1234", settings=None,
              layers=24):
    import hashlib
    sha = hashlib.sha256(source.encode()).hexdigest()
    return {"source": f"/elsewhere/{source}",
            "source_file": {"file": source, "sha256": sha},
            "git": {"head": head, "dirty": False},
            "settings": settings or {"sheet": False},
            "layers": [{"name": f"layer {i}"} for i in range(layers)],
            "qa_verdict": "fail", "qa_fail_flags": ["x", "y"]}


def test_scan_labels_dedupes_and_resolves_golden(tmp_path):
    root = str(tmp_path)
    _write(root, "out_school_fix", _manifest())
    # Same source hash + HEAD + settings under another name: duplicate.
    _write(root, "out_school_copy", _manifest())
    # Same source, different HEAD: not a duplicate, stale vs current.
    _write(root, "out_school_old", _manifest(head="0000000"))
    _write(root, "out_sheet_fix_sim112",
           _manifest(source="sheet3.jpg", settings={"sheet": True}))
    _write(root, "out_sheet_fix_pre403",
           _manifest(source="sheet3.jpg", head="0000000",
                     settings={"sheet": True}))
    _write(root, "probe_neck", _manifest(source="probe.png"))
    # Same input+HEAD+settings, different layer output: a different
    # measurement, counted as same-input but NOT a duplicate.
    _write(root, "out_school_rerun", _manifest(layers=25))
    bad = os.path.join(root, "broken")
    os.makedirs(bad)
    with open(os.path.join(bad, "manifest.json"), "w") as f:
        f.write("{not json")

    scan = scan_corpus(root, current_head="abc1234")
    by_name = {e["name"]: e for e in scan["entries"]}
    assert "golden" in by_name["out_school_fix"]["labels"]
    assert "current" in by_name["out_school_fix"]["labels"]
    assert "stale" in by_name["out_school_old"]["labels"]
    assert "sim" in by_name["out_sheet_fix_sim112"]["labels"]
    assert "preserved" in by_name["out_sheet_fix_pre403"]["labels"]
    assert "probe" in by_name["probe_neck"]["labels"]
    assert by_name["broken"]["problems"]

    assert len(scan["duplicate_groups"]) == 1
    group = scan["duplicate_groups"][0]
    # Golden dir is canonical even though the copy sorts nearby.
    assert group["canonical"] == "out_school_fix"
    assert group["duplicates"] == ["out_school_copy"]
    assert scan["same_input_groups"] >= 1

    golden = scan["golden"]
    assert golden["schoolgirl"]["status"] == "present"
    assert golden["schoolgirl"]["source_matches"] is True
    assert golden["schoolgirl"]["qa_fail_flags"] == 2
    # A sim of the sheet does not fill the sheet slot.
    assert golden["sheet"]["status"] == "missing"
    assert golden["cleaned-neck-hands"]["status"] == "missing"

    report = format_report(scan)
    assert "MISSING" in report and "unreadable: broken" in report


def test_golden_source_mismatch_is_flagged_not_hidden(tmp_path):
    root = str(tmp_path)
    _write(root, "out_demo", _manifest(source="something_else.png"),
           qa={"verdict": "fail", "fail_flags": ["a"]})
    # Manifest QA wins over qa.json when present; drop it to check
    # the qa.json fallback separately below.
    scan = scan_corpus(root)
    assert scan["golden"]["demo"]["status"] == "present"
    assert scan["golden"]["demo"]["source_matches"] is False
    assert "source mismatch" in format_report(scan)

    m = _manifest(source="demo_character.png")
    del m["qa_verdict"], m["qa_fail_flags"]
    _write(root, "out_demo", m, qa={"verdict": "fail",
                                    "fail_flags": ["a", "b", "c"]})
    golden = golden_set(scan_corpus(root)["entries"])
    assert golden["demo"]["qa_verdict"] == "fail"
    assert golden["demo"]["qa_fail_flags"] == 3


def test_unusable_manifests_named_not_certified(tmp_path):
    # Cycle 5194: the index crashed on wrong-shape fields, counted
    # readable plain outputs as "unreadable", grouped source-less
    # outputs as exact duplicates, called a corrupt golden folder
    # "present", and read a missing root as an empty corpus.
    root = str(tmp_path)
    _write(root, "plain_result", _manifest(source="plain.jpg"))
    _write(root, "plain_copy", _manifest(source="plain.jpg"))
    bad = os.path.join(root, "out_school_fix")
    os.makedirs(bad)
    with open(os.path.join(bad, "manifest.json"), "w") as f:
        f.write("{not json")
    shapes = {
        "int_source": {"source": 123, "layers": []},
        "list_source_file": {"source_file": ["x"], "layers": []},
        "string_git": {"git": "abc", "layers": []},
        "string_layers": {"source": "/x/a.jpg", "layers": "abcdef"},
        "list_sha": {"source_file": {"file": "a.jpg",
                                     "sha256": ["x"]}, "layers": []},
        "list_head": {"git": {"head": ["abc"]}, "layers": []},
        "string_settings": {"source": "/x/a.jpg",
                            "settings": "sheet", "layers": []},
        "empty_a": {},
        "empty_b": {},
    }
    for name, manifest in shapes.items():
        _write(root, name, manifest)
    _write(root, "list_qa", {"layers": []}, qa=["fail"])

    scan = scan_corpus(root)
    by_name = {e["name"]: e for e in scan["entries"]}
    # Readable plain outputs are unlabeled, never "unreadable";
    # only problem entries count unreadable.
    assert scan["counts"]["unlabeled"] == 2
    assert scan["counts"]["unreadable"] == len(shapes) + 2
    for name in list(shapes) + ["list_qa"]:
        assert by_name[name]["problems"], name
    assert by_name["string_layers"]["layers"] is None
    # Healthy pair still dedupes; no source-less/wrong-shape output
    # joins a duplicate or same-input group.
    assert len(scan["duplicate_groups"]) == 1
    assert scan["duplicate_groups"][0]["canonical"] == "plain_copy" or \
        scan["duplicate_groups"][0]["canonical"] == "plain_result"
    grouped = {d for g in scan["duplicate_groups"]
               for d in [g["canonical"]] + g["duplicates"]}
    assert grouped == {"plain_result", "plain_copy"}
    # Corrupt golden folder is unreadable, not present.
    golden = scan["golden"]["schoolgirl"]
    assert golden["status"] == "unreadable"
    assert "UNREADABLE out_school_fix" in format_report(scan)

    # Missing/file root is a refusal, not an empty corpus; CLI rc 2.
    for bad_root in (os.path.join(root, "nope"),
                     os.path.join(root, "plain_result",
                                  "manifest.json")):
        try:
            scan_corpus(bad_root)
        except ValueError:
            pass
        else:
            raise AssertionError(f"root {bad_root!r} accepted")
    from amvcharsplit.split import main
    assert main(["corpus", os.path.join(root, "nope")]) == 2
    assert main(["corpus", root]) == 0


def test_unknown_combined_sections_named_not_deduped_clean(tmp_path):
    # Cycle 5283: the index never named an unknown/combined
    # section, and the output signature was names+pixels only --
    # joining face+neck under "face" (or kind "combined" alone)
    # at the same names/pixels signature-matched the clean
    # output, so the clean output was the joined one's redundant
    # duplicate (canonical: the joined golden dir), and a joined
    # golden baseline read plain "present".  Mirror of gate 10
    # (5276) / diff (5278) / determinism (5280).
    root = str(tmp_path)
    face = {"name": "face", "pixels": 100}
    neck = {"name": "neck", "pixels": 50}
    joined = [dict(face, combined_from=["face", "neck"]), neck]
    _write(root, "clean", _manifest() | {"layers": [face, neck]})
    _write(root, "joined_known", _manifest() | {"layers": joined})
    _write(root, "joined_copy", _manifest() | {"layers": joined})
    _write(root, "joined_kind", _manifest() | {
        "layers": [dict(face, kind="combined"), neck]})
    _write(root, "unknown_joined", _manifest() | {"layers": [
        {"name": "front hair combined", "pixels": 100,
         "combined_from": ["front hair", "back hair"]}, neck]})
    _write(root, "dup_unknown", _manifest() | {"layers": [
        {"name": "hair", "pixels": 10},
        {"name": "hair", "pixels": 10}, neck]})
    # Clean spellings: single-constituent rename (also kind
    # combined), duplicate constituents, view-N sheet label,
    # recorded-gap base, known twin.
    _write(root, "rename", _manifest() | {"layers": [
        dict(face, kind="combined", combined_from=["face"]), neck]})
    _write(root, "clean_spellings", _manifest() | {"layers": [
        {"name": "view 1 face", "pixels": 100},
        {"name": "handwear", "pixels": 10},
        {"name": "face_inpainted", "pixels": 100},
        dict(neck, combined_from=["neck", "neck"])]})
    _write(root, "out_school_fix", _manifest() | {"layers": joined})

    scan = scan_corpus(root)
    by_name = {e["name"]: e for e in scan["entries"]}
    # Named record-level, separate from readability problems:
    # the manifest read fine, the piece is not its own section.
    for name in ("joined_known", "joined_kind", "unknown_joined",
                 "dup_unknown", "out_school_fix"):
        assert by_name[name]["section_problems"], name
        assert by_name[name]["problems"] == [], name
    assert "combined layer of ['face', 'neck']" in \
        by_name["joined_known"]["section_problems"][0]
    assert "combined layer -- a joined piece" in \
        by_name["joined_kind"]["section_problems"][0]
    both = by_name["unknown_joined"]["section_problems"][0]
    assert "unknown section" in both and "combined layer" in both
    # Duplicate unknown named once.
    assert len(by_name["dup_unknown"]["section_problems"]) == 1
    for name in ("clean", "rename", "clean_spellings"):
        assert by_name[name]["section_problems"] == [], name

    # Only the identical joined outputs dedupe (golden canonical);
    # the clean output is nobody's redundant duplicate, and the
    # rename/kind/unknown variants are different measurements.
    assert len(scan["duplicate_groups"]) == 1
    group = scan["duplicate_groups"][0]
    assert group["canonical"] == "out_school_fix"
    assert sorted(group["duplicates"]) == ["joined_copy",
                                            "joined_known"]
    assert by_name["clean"]["output_signature"] != \
        by_name["joined_known"]["output_signature"]
    assert by_name["clean"]["output_signature"] != \
        by_name["rename"]["output_signature"]

    # Joined golden baseline: present, but named -- in the dict
    # and in the report, beside every section-problem entry.
    golden = scan["golden"]["schoolgirl"]
    assert golden["status"] == "present"
    assert golden["section_problems"]
    report = format_report(scan)
    assert "entries with unknown/combined sections: 6" in report
    assert "section problems: out_school_fix:" in report
    assert "[section problems: layer 'face': combined layer" \
        in report
