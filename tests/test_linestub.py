"""Queue item 4 step 4: line-stub continuation judge.

Fixtures replicate the stored patterns probed cycle
5331: a strand/seam line broken by a short gap inside
one section (full-body hair-strand and boot-edge
breaks, gaps 4.1-13.0px at 1350px canvas -- the only
continuations the guards allow); blackhat noise spurs
(schoolgirl 351 clustered raw endpoints, mostly spurs
-- pruned before census, never paired); a long gap
(sign-free pairing at gap <= 40 proposed diagonal cuts
across hair strands -- withheld whole, counted).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from PIL import Image

from amvcharsplit.linestub import (format_report,
                                   judge_line_stubs,
                                   prune_spurs)

W, H = 200, 500
LINE = (20, 15, 15)
PINK = (215, 130, 145)


def _fixture(root, gap):
    d = os.path.join(root, "result")
    os.makedirs(os.path.join(d, "layers"))
    src = Image.new("RGB", (W, H), (255, 255, 255))
    px = src.load()
    for y in range(80, 480):
        for x in range(40, 160):
            px[x, y] = PINK
    # vertical seam line with a break of `gap` px
    for y in list(range(120, 240)) + \
            list(range(240 + gap, 380)):
        for x in (99, 100):
            px[x, y] = LINE
    src_path = os.path.join(root, "source.png")
    src.save(src_path)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    lp = layer.load()
    for y in range(80, 480):
        for x in range(40, 160):
            lp[x, y] = PINK + (255,)
    layer.save(os.path.join(d, "layers", "skirt.png"))
    manifest = {"source": src_path,
                "layers": [{"name": "skirt",
                            "file": "layers/skirt.png"}]}
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return d


def test_short_gap_stub_pair_continued(tmp_path):
    # 3 broken rows; skeleton endpoints sit ~1px inset
    # each side, so endpoint gap is 6px = this canvas cap
    d = _fixture(str(tmp_path), gap=3)
    out = os.path.join(str(tmp_path), "out")
    report = judge_line_stubs(d, out)
    assert report["problems"] == []
    assert len(report["continuations"]) == 1
    c = report["continuations"][0]
    assert c["majority_owner"] == "skirt"
    assert c["gap"] <= report["gap_cap"]
    # segment runs vertically along the seam x~99-100
    assert abs(c["from"][0] - c["to"][0]) <= 2
    assert os.path.exists(
        os.path.join(out, "continuation_mask.png"))
    assert "continuations 1" in format_report(report)


def test_long_gap_withheld_not_invented(tmp_path):
    d = _fixture(str(tmp_path), gap=40)
    report = judge_line_stubs(
        d, os.path.join(str(tmp_path), "out"))
    assert report["problems"] == []
    assert report["continuations"] == []
    assert report["withheld"]["eligible-unpaired"] >= 2


def test_spur_pruning_removes_noise_branches():
    skel = np.zeros((60, 60), dtype=bool)
    skel[10:50, 30] = True          # main stroke
    skel[30, 30:34] = True          # 3px spur branch
    skel[10, 50:53] = True          # tiny component
    pruned = prune_spurs(skel, min_branch=6)
    assert pruned[10:50, 30].all()  # stroke kept whole
    assert not pruned[30, 31:34].any()
    assert not pruned[10, 50:53].any()


def test_missing_source_named(tmp_path):
    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    report = judge_line_stubs(
        d, os.path.join(str(tmp_path), "out"))
    assert report["continuations"] == []
    assert any("source image missing" in p
               for p in report["problems"])


def test_apply_draws_continuation_alpha_kept(tmp_path):
    import inspect

    from amvcharsplit.linestub import apply_line_stubs
    from amvcharsplit.split import split_image, split_sheet

    d = _fixture(str(tmp_path), gap=3)
    before = np.array(Image.open(os.path.join(
        d, "layers", "skirt.png")).convert("RGBA"))
    summary = apply_line_stubs(d)
    assert summary["applied"], summary["problems"]
    assert summary["continuations"] == 1
    assert summary["drawn_px"] >= 3
    assert summary["withheld_px"] == 0
    after = np.array(Image.open(os.path.join(
        d, "layers", "skirt.png")).convert("RGBA"))
    assert (after[:, :, 3] == before[:, :, 3]).all()
    # the break rows now carry line colour on the seam
    seam = after[240:243, 98:102, :3].reshape(-1, 3)
    assert any(tuple(px) == LINE for px in seam)
    # nothing outside the seam column changed
    changed = np.nonzero(
        (after[:, :, :3] != before[:, :, :3]).any(axis=2))
    assert set(changed[1].tolist()) <= {99, 100}
    # re-apply draws nothing new (judge reads source,
    # segment px already line colour)
    again = apply_line_stubs(d)
    assert again["applied"]
    assert again["drawn_px"] == 0

    assert inspect.signature(split_image).parameters[
        "clean_line_stubs"].default is False
    try:
        split_sheet("/nonexistent.png", str(tmp_path / "o"),
                    clean_line_stubs=True)
    except ValueError as e:
        raise AssertionError(f"clean_line_stubs refused: {e}")
    except (FileNotFoundError, OSError):
        pass
    else:
        raise AssertionError("missing input should have raised")
    src_text = inspect.getsource(split_sheet)
    assert '"clean_line_stubs"' in src_text
    assert 'manifest["line_stubs"]' in src_text


def test_apply_judge_problem_applies_nothing(tmp_path):
    from amvcharsplit.linestub import apply_line_stubs

    d = os.path.join(str(tmp_path), "result")
    os.makedirs(d)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"source": "/nonexistent.png",
                   "layers": []}, f)
    summary = apply_line_stubs(d)
    assert not summary["applied"]
    assert summary["problems"]
    assert summary["drawn_px"] == 0
