"""Scene contract gate 12 (audit C6): background/prop were excluded
from every QA gate, so a prop containing the whole face (stored
out_probe, 4,652px) and a silent missing prop (out_scene_nm) both
shipped unflagged."""
import os

import numpy as np

from amvcharsplit.qa import _scene_gates

W, H = 100, 100


def _mask(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def _man(names, scene=True, order=None, provenance=None,
         warnings=None, parents=None):
    parents = parents or {}
    return {
        "settings": {"scene": scene},
        "layers": [{"name": n, "parent": parents.get(n)}
                   for n in names],
        "composite_order": order or list(names),
        "provenance": provenance or {},
        "warnings": warnings or [],
    }


def _rgb(**masks):
    return {n: (m, np.zeros((H, W, 3), np.uint8))
            for n, m in masks.items()}


def _good():
    # full plate, prop chair behind/around, face clear of prop;
    # prop overlapping body layers is occlusion completion, legal
    return (_man(["background", "prop", "back hair", "face"]),
            _rgb(background=_mask(0, 0, W, H),
                 prop=_mask(10, 50, 90, 100),
                 **{"back hair": _mask(20, 10, 80, 80),
                    "face": _mask(35, 15, 65, 45)}))


def test_non_scene_result_not_judged():
    fails, warns, stats = _scene_gates(
        _man(["face"], scene=False), _rgb(face=_mask(0, 0, 10, 10)),
        W, H)
    assert fails == [] and warns == [] and stats is None


def test_good_scene_passes_and_records_stats():
    man, layers = _good()
    fails, warns, stats = _scene_gates(man, layers, W, H)
    assert fails == [] and warns == []
    assert stats["background_coverage"] == 1.0
    assert stats["prop"]["overlap_face_px"] == 0
    assert stats["prop"]["overlap_character_px"] > 0  # completion


def test_prop_containing_face_fails():
    # stored out_probe pattern: prop swallows the face plate
    man, layers = _good()
    layers["prop"] = (_mask(0, 0, W, H), layers["prop"][1])
    fails, _, stats = _scene_gates(man, layers, W, H)
    assert stats["prop"]["overlap_face_px"] == 900
    assert any("prop contains" in f and "face" in f for f in fails)


def test_small_prop_face_fringe_tolerated():
    man, layers = _good()
    prop = _mask(10, 50, 90, 100)
    prop[44, 35:65] = True  # 30px fringe into face bbox row
    layers["prop"] = (prop, layers["prop"][1])
    fails, _, _ = _scene_gates(man, layers, W, H)
    assert fails == []


def test_silent_missing_prop_fails_recorded_absence_passes():
    man = _man(["background", "face"])
    layers = _rgb(background=_mask(0, 0, W, H),
                  face=_mask(35, 15, 65, 45))
    fails, _, _ = _scene_gates(man, layers, W, H)
    assert any("no prop layer" in f for f in fails)
    man["provenance"] = {"prop": "no prop layer: recorded absence"}
    fails, _, stats = _scene_gates(man, layers, W, H)
    assert fails == []
    assert stats["prop"] == "absent (recorded)"


def test_missing_background_and_partial_plate_fail():
    man, layers = _good()
    del layers["background"]
    man["layers"] = [r for r in man["layers"]
                     if r["name"] != "background"]
    man["composite_order"].remove("background")
    fails, _, _ = _scene_gates(man, layers, W, H)
    assert any("no background plate" in f for f in fails)

    man, layers = _good()
    layers["background"] = (_mask(0, 0, W, 80),
                            layers["background"][1])
    fails, _, stats = _scene_gates(man, layers, W, H)
    assert stats["background_coverage"] == 0.8
    assert any("full-canvas" in f for f in fails)


def test_tiny_prop_parented_prop_and_order_fail():
    man, layers = _good()
    layers["prop"] = (_mask(10, 90, 20, 100), layers["prop"][1])
    fails, _, _ = _scene_gates(man, layers, W, H)
    assert any("prop: 100px" in f for f in fails)

    man, layers = _good()
    man["layers"][1]["parent"] = "face"
    man["composite_order"] = ["prop", "background", "face",
                              "back hair"]
    fails, _, _ = _scene_gates(man, layers, W, H)
    assert any("parented" in f for f in fails)
    assert any("not first" in f for f in fails)

    man, layers = _good()
    man["composite_order"] = ["background", "face", "prop",
                              "back hair"]
    fails, _, _ = _scene_gates(man, layers, W, H)
    assert any("in front of the face" in f for f in fails)


def test_scene_layers_without_scene_setting_warn():
    man, layers = _good()
    man["settings"] = {"scene": False}
    fails, warns, stats = _scene_gates(man, layers, W, H)
    assert fails == []
    assert any("stale taxonomy" in w for w in warns)
    assert stats is not None


def _layers(masks):
    return {n: (m, np.zeros((H, W, 3), np.uint8))
            for n, m in masks.items()}


def test_scene_names_resolve_through_taxonomy():
    # Loop cycle 5238: gate 12 keyed literal background/prop/face,
    # so a capitalised healthy scene read as missing both plates,
    # a view-prefixed scene shipped unjudged with settings.scene
    # false, and a prop swallowing a "front face" (37 stored
    # view-prefixed faces) passed. Pieces union into their part;
    # an _inpainted twin alone is not the shipped plate and
    # lookalikes are unknown names, not scene.
    man = _man(["Background", "Prop", "Face"])
    layers = _layers({"Background": _mask(0, 0, W, H),
                      "Prop": _mask(10, 50, 90, 100),
                      "Face": _mask(35, 15, 65, 45)})
    fails, warns, stats = _scene_gates(man, layers, W, H)
    assert fails == [] and warns == []
    assert stats["background_coverage"] == 1.0
    assert stats["prop"]["overlap_face_px"] == 0

    # view-prefixed / view-N scene with the setting off is still
    # scene: stale warning, and the prop/face overlap is judged
    man = _man(["front background", "view 2 prop", "front face"],
               scene=False)
    layers = _layers({"front background": _mask(0, 0, W, H),
                      "view 2 prop": _mask(0, 0, W, H),
                      "front face": _mask(35, 15, 65, 45)})
    fails, warns, stats = _scene_gates(man, layers, W, H)
    assert stats is not None
    assert any("stale taxonomy" in w for w in warns)
    assert stats["prop"]["overlap_face_px"] == 900
    assert any("prop contains" in f for f in fails)

    # pieces union: two half plates are a full plate, two prop
    # pieces clear the emit floor together; a parented piece and
    # a prop piece drawn after the face still flag, by name/order
    man = _man(["background piece 01", "background piece 02",
                "prop piece 01", "prop piece 02", "face"],
               parents={"prop piece 02": "face"})
    layers = _layers({"background piece 01": _mask(0, 0, W, 50),
                      "background piece 02": _mask(0, 50, W, H),
                      "prop piece 01": _mask(0, 50, 30, 100),
                      "prop piece 02": _mask(70, 50, W, 100),
                      "face": _mask(35, 15, 65, 45)})
    fails, _, stats = _scene_gates(man, layers, W, H)
    assert stats["background_coverage"] == 1.0
    assert stats["prop"]["pixels"] == 3000
    assert [f for f in fails if "parented" in f] and \
        "prop piece 02: parented" in fails[0]
    assert not any("full-canvas" in f or "prop:" in f
                   for f in fails)
    man["layers"][3]["parent"] = None
    man["composite_order"] = ["background piece 01", "face",
                              "prop piece 01"]
    fails, _, _ = _scene_gates(man, layers, W, H)
    assert any("in front of the face" in f for f in fails)
    man["composite_order"] = ["face", "background piece 01",
                              "prop piece 01"]
    fails, _, _ = _scene_gates(man, layers, W, H)
    assert any("not first" in f for f in fails)

    # scene pieces/twins are not character pixels in the prop
    # overlap record, and a face twin is not the face plate
    man = _man(["background", "background piece 01", "prop",
                "face", "face_inpainted"])
    layers = _layers({"background": _mask(0, 0, W, H),
                      "background piece 01": _mask(10, 50, 90, 100),
                      "prop": _mask(10, 50, 90, 100),
                      "face": _mask(35, 15, 65, 45),
                      "face_inpainted": _mask(10, 50, 90, 100)})
    fails, _, stats = _scene_gates(man, layers, W, H)
    assert fails == []
    assert stats["prop"]["overlap_character_px"] == 0
    assert stats["prop"]["overlap_face_px"] == 0

    # twins alone / lookalikes alone ship no plate and no prop;
    # lookalikes with the setting off are not scene at all
    for names in (["background_inpainted", "prop_inpainted",
                   "face"],
                  ["backgroundXYZ", "propXYZ", "faceXYZ"]):
        layers = _layers({n: _mask(0, 0, W, H) for n in names})
        fails, _, _ = _scene_gates(_man(names), layers, W, H)
        assert any("no background plate" in f for f in fails), names
        assert any("no prop layer" in f for f in fails), names
    fails, warns, stats = _scene_gates(
        _man(["backgroundXYZ", "propXYZ"], scene=False),
        _layers({"backgroundXYZ": _mask(0, 0, W, H),
                 "propXYZ": _mask(0, 0, W, H)}), W, H)
    assert fails == [] and warns == [] and stats is None

    # a provenance mention of "property" is not a recorded
    # prop absence; the split's own wording still counts
    man = _man(["background", "face"],
               provenance={"note": "property damage in frame"})
    layers = _layers({"background": _mask(0, 0, W, H),
                      "face": _mask(35, 15, 65, 45)})
    fails, _, _ = _scene_gates(man, layers, W, H)
    assert any("no prop layer" in f for f in fails)
    man["provenance"] = {"note": "no prop separated from the "
                                 "character; background plate only"}
    fails, _, stats = _scene_gates(man, layers, W, H)
    assert fails == [] and stats["prop"] == "absent (recorded)"


def test_split_records_prop_absence_and_qa_wires_gate():
    root = os.path.join(os.path.dirname(__file__), "..",
                        "amvcharsplit")
    split_src = open(os.path.join(root, "split.py")).read()
    assert "no prop layer: no foreground object" in split_src
    qa_src = open(os.path.join(root, "qa.py")).read()
    assert "_scene_gates(" in qa_src
    assert '"scene": _scene_stats' in qa_src
