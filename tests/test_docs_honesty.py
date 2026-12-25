"""Audit D5: documentation honesty pass.

README/ROADMAP described older builds as current fact (63-layer
demo, 42 layers / 0 warnings, LaMa+SAM as future candidates) with
no FAIL baselines, clean/redraw gap, taxonomy gaps or memory
limit.  These tests pin the docs to measured state: VERSION file,
stored demo manifest, actual test-file count, and the recorded
strict-QA baselines.  When a baseline genuinely improves, update
docs and BASELINES here together -- that is the point.
"""
import glob
import json
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
# Strict-QA fail-flag baselines measured 2026-12-15 (state file;
# 10/10 -> 9/8 was recorded-absence accounting, not segmentation).
BASELINES = {"schoolgirl": 9, "full-body": 8, "sheet": 37}


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def test_docs_state_current_version_and_fail_baselines():
    version = _read("VERSION").strip()
    for rel in ("README.md", os.path.join("docs", "ROADMAP.md")):
        text = _read(rel)
        assert f"v{version}" in text, f"{rel} never states v{version}"
        assert "FAIL" in text, f"{rel} hides the strict-QA FAIL"
        for name, flags in BASELINES.items():
            assert re.search(rf"{name}\D{{0,20}}{flags}\b", text), \
                f"{rel} missing {name} baseline {flags}"


def test_docs_name_clean_redraw_gap_taxonomy_and_memory():
    for rel in ("README.md", os.path.join("docs", "ROADMAP.md")):
        text = re.sub(r"[\s>]+", " ", _read(rel).lower())
        assert "cut out rather than cleaned and redrawn" in text, rel
        for gap in ("handwear", "hosiery"):
            assert gap in text, f"{rel} hides taxonomy gap {gap}"
        assert "3.2 gb" in text, f"{rel} hides the memory cost"
        assert "not" in text and "real after effects" in text, rel


def test_demo_layer_count_matches_stored_manifest():
    manifest = json.loads(_read(os.path.join(
        "examples", "demo_result", "manifest.json")))
    layers = manifest["layers"] if isinstance(manifest, dict) else manifest
    readme = _read("README.md")
    assert f"**{len(layers)} layers**" in readme
    assert "63 layers" not in readme  # the stale pre-QA claim


def test_examples_readme_labels_demo_historical_and_unscored():
    """Audit D4: the stored demo is a 2026-11-16 result with no qa.json,
    24 numbered sub-pieces and whole parts missing; examples/README.md
    must say so, and the claims must match the stored manifest."""
    inv = _read(os.path.join("examples", "README.md"))
    manifest = json.loads(_read(os.path.join(
        "examples", "demo_result", "manifest.json")))
    names = [layer["name"] for layer in manifest["layers"]]
    # No qa.json was ever written for the demo: it is unscored, and the
    # inventory must not let a verdict be quoted for it.
    assert not os.path.exists(os.path.join(
        ROOT, "examples", "demo_result", "qa.json"))
    assert "no `qa.json`" in inv and "historical" in inv.lower()
    assert "2026-11-16" in inv
    # Piece inflation: numbered sub-pieces are not body parts.
    pieces = [n for n in names if re.search(r"piece \d+$", n)]
    assert f"{len(pieces)} of them are numbered" in inv, len(pieces)
    # Missing parts named in the inventory are really missing, and the
    # one arm that exists is not silently upgraded to a pair.
    assert "arm-l" in names
    for missing in ("arm-r", "leg-l", "leg-r", "footwear-l",
                    "footwear-r", "skirt"):
        assert missing not in names, missing
        assert f"`{missing}`" in inv or missing.split("-")[0] in inv
    # Reference images are the target, not tool output.
    assert "not our output" in inv


def test_test_file_count_matches_readme():
    count = len(glob.glob(os.path.join(ROOT, "tests", "test_*.py")))
    assert f"{count} test files" in _read("README.md")


def test_roadmap_marks_old_builds_historical():
    roadmap = _read(os.path.join("docs", "ROADMAP.md"))
    assert "historical" in roadmap.lower()
    # LaMa/SAM were adopted in v0.6.0; they must not read as future.
    assert "adopted in v0.6.0" in roadmap


if __name__ == "__main__":
    for fn in (test_docs_state_current_version_and_fail_baselines,
               test_docs_name_clean_redraw_gap_taxonomy_and_memory,
               test_demo_layer_count_matches_stored_manifest,
               test_examples_readme_labels_demo_historical_and_unscored,
               test_test_file_count_matches_readme,
               test_roadmap_marks_old_builds_historical):
        fn()
        print(f"ok {fn.__name__}")
