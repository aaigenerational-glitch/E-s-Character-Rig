"""Pose anchor gating + capsule ownership (cycle 5384).

Synthetic anchors only -- no model weights in tests.  One
fixture is the cycle 5383 benchmark output on John's
schoolgirl (wrists on clasped hands), recorded numbers.
"""
import numpy as np

from amvcharsplit.pose import (capsule_owner, gate_anchors,
                               limb_capsules, mask_ownership)

JOHN = {  # cycle 5383 bench, 160x501
    "nose": (66.9, 92.4), "eye-l": (86.4, 76.9),
    "eye-r": (52.3, 82.7), "ear-l": (106.8, 82.7),
    "ear-r": (40.7, 91.4), "shoulder-l": (113.6, 136.2),
    "shoulder-r": (38.7, 136.2), "elbow-l": (124.3, 202.3),
    "elbow-r": (21.2, 202.3), "wrist-l": (79.6, 166.3),
    "wrist-r": (50.4, 166.3), "hip-l": (100.0, 258.7),
    "hip-r": (47.5, 258.7), "knee-l": (92.2, 356.9),
    "knee-r": (57.2, 356.9), "ankle-l": (122.3, 434.7),
    "ankle-r": (60.1, 447.3)}


def test_john_anchors_all_gate_in():
    g = gate_anchors(JOHN, (160, 501))
    assert g["rejected"] == {}
    assert g["side_collapsed"] is False
    assert g["neck_axis"][1][1] == 136.2  # shoulder midpoint
    assert g["torso_px"] > 100


def test_clasped_hands_owned_by_arm_capsule():
    g = gate_anchors(JOHN, (160, 501))
    caps = limb_capsules(g)
    # midpoint between wrists = clasped hands mass leg-l claims
    owner = capsule_owner(65, 166, caps)
    assert owner is not None and owner["role"] == "arm"
    # thigh midpoint is leg-owned, not arm
    owner = capsule_owner(96, 307, caps)
    assert owner is not None and owner["role"] == "leg"


def test_mask_ownership_counts():
    g = gate_anchors(JOHN, (160, 501))
    caps = limb_capsules(g)
    mask = np.zeros((501, 160), dtype=bool)
    mask[160:175, 55:75] = True  # hands block
    counts = mask_ownership(mask, caps)
    arm_px = counts.get(("arm", "l"), 0) + counts.get(("arm", "r"), 0)
    assert arm_px > 0
    assert counts.get(("leg", "l"), 0) == 0


def test_ordering_rejects_inverted_knee():
    pts = dict(JOHN)
    pts["knee-l"] = (92.2, 200.0)  # above hip
    g = gate_anchors(pts, (160, 501))
    assert "knee-l" in g["rejected"]
    assert "knee-l" not in g["anchors"]


def test_side_view_collapse_flagged():
    pts = dict(JOHN)
    pts["shoulder-l"] = (80.0, 136.2)
    pts["shoulder-r"] = (84.0, 136.2)
    g = gate_anchors(pts, (160, 501))
    assert g["side_collapsed"] is True


def test_implausible_forearm_rejected():
    pts = dict(JOHN)
    pts["wrist-l"] = (79.6, 400.0)  # forearm >> upper arm
    g = gate_anchors(pts, (160, 501))
    assert "wrist-l" in g["rejected"]


def test_missing_and_outside_named():
    pts = dict(JOHN)
    del pts["nose"]
    pts["ankle-l"] = (900.0, 434.7)
    g = gate_anchors(pts, (160, 501))
    assert g["rejected"]["nose"] == "missing"
    assert "ankle-l" in g["rejected"]


def test_benchmark_list_shape_accepted():
    lst = [{"name": k, "x": v[0], "y": v[1], "score": 0.004}
           for k, v in JOHN.items()]
    g = gate_anchors(lst, (160, 501))
    assert len(g["anchors"]) == 17


def test_estimate_pose_accepts_ndarray(monkeypatch):
    # split.py passes its working RGB ndarray; cycle 5393
    # fresh proof found img.size unpacking the array's int
    # element count, so pose (and SAM) silently never ran
    import numpy as np

    import amvcharsplit.pose as pose

    class _In:
        name = "in"

    class _Sess:
        def __init__(self, out):
            self._out = out

        def get_inputs(self):
            return [_In()]

        def run(self, _o, _i):
            return self._out

    det_out = [np.zeros((1, 5, 1), dtype=np.float32)]
    det_out[0][0, :, 0] = [320, 320, 200, 600, 0.9]
    kp_out = [np.zeros((1, 17, 576), dtype=np.float32),
              np.zeros((1, 17, 768), dtype=np.float32)]
    sessions = iter([_Sess(det_out), _Sess(kp_out)])
    monkeypatch.setattr(pose, "_session",
                        lambda _p: next(sessions))
    img = np.zeros((501, 160, 3), dtype=np.uint8)
    r = pose.estimate_pose(img, "det.onnx", "kp.onnx")
    assert r["applied"] and len(r["people"]) == 1
