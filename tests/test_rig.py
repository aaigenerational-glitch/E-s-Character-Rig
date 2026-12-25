"""AMVCharSplit rig-generation tests.

Pure geometry/JSON checks on rig.build_rig: bone graph sanity,
local/world position consistency, IK closed-form reconstruction
(the same math the AE expressions run), hair-physics parameter
ranges, and pin specs. Run: python tests/test_rig.py
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amvcharsplit import rig as rigmod  # noqa: E402


def _layer(name, bbox, pivot, z):
    return {"name": name, "file": f"layers/{name}.png", "kind": "cutout",
            "z": z, "pivot": pivot, "parent": None, "bbox": bbox,
            "pixels": 1000, "in_composite": True}


def _fullbody_manifest():
    return {
        "source": "girl.png", "canvas": {"width": 600, "height": 1350},
        "face_box": [255, 95, 345, 235],
        "layers": [
            _layer("back hair", [215, 60, 385, 700], [300, 70], 0),
            _layer("leg-l", [225, 830, 285, 1230], [255, 835], 5),
            _layer("leg-r", [315, 830, 375, 1230], [345, 835], 5),
            _layer("footwear-l", [215, 1230, 290, 1330], [250, 1235], 6),
            _layer("footwear-r", [310, 1230, 385, 1330], [350, 1235], 6),
            _layer("topwear", [190, 430, 410, 860], [300, 500], 20),
            _layer("arm-l", [165, 450, 215, 830], [200, 460], 30),
            _layer("arm-r", [385, 450, 435, 830], [400, 460], 30),
            _layer("face", [250, 90, 350, 240], [300, 165], 70),
            _layer("hair base", [225, 65, 375, 260], [300, 70], 90),
            _layer("Hair strand 01", [235, 70, 275, 420], [255, 75], 101),
            _layer("Hair strand 02", [325, 70, 365, 420], [345, 75], 102),
            _layer("Hair strand 03", [285, 70, 325, 420], [305, 75], 103),
        ],
    }


def _check_bone_graph(r):
    names = [b["name"] for b in r["bones"]]
    assert len(names) == len(set(names)), "duplicate bone names"
    seen = set()
    pos = {}
    for b in r["bones"]:
        if b["parent"]:
            assert b["parent"] in seen, f"{b['name']} parent not yet built"
            exp = [pos[b["parent"]][0] + b["local"][0],
                   pos[b["parent"]][1] + b["local"][1]]
            assert abs(exp[0] - b["pos"][0]) < 0.2
            assert abs(exp[1] - b["pos"][1]) < 0.2
        seen.add(b["name"])
        pos[b["name"]] = b["pos"]
    for core in ("BONE_ROOT", "BONE_TORSO", "BONE_NECK", "BONE_HEAD"):
        assert core in seen


def _ik_reconstruct(chain, bones):
    """Run the expressions' math in Python at the rest pose: the
    solved elbow/knee must land on the generated middle joint."""
    pos = {b["name"]: b["pos"] for b in bones}
    S = pos[chain["bones"][0]]
    M = pos[chain["bones"][1]]
    T = pos[chain["bones"][2]]
    a, b = chain["lengths"]
    s = chain["bend"]
    assert s in (1, -1)
    assert abs(a - math.dist(S, M)) < 0.6
    assert abs(b - math.dist(M, T)) < 0.6
    d = math.dist(S, T)
    phi = math.atan2(T[1] - S[1], T[0] - S[0])
    alpha = math.acos((a * a + d * d - b * b) / (2 * a * d))
    th = phi - s * alpha
    E = [S[0] + a * math.cos(th), S[1] + a * math.sin(th)]
    assert math.dist(E, M) < 1.5, f"{chain['name']}: IK elbow off by {math.dist(E, M)}"
    beta = math.acos((a * a + b * b - d * d) / (2 * a * b))
    lower_local = s * (math.pi - beta)
    th2 = th + lower_local
    T2 = [E[0] + b * math.cos(th2), E[1] + b * math.sin(th2)]
    assert math.dist(T2, T) < 1.5, f"{chain['name']}: IK end off"


def test_fullbody_rig():
    r = rigmod.build_rig(_fullbody_manifest())
    _check_bone_graph(r)
    kinds = {(c["kind"], c["side"]) for c in r["chains"]}
    assert kinds == {("arm", "l"), ("arm", "r"), ("leg", "l"),
                     ("leg", "r")}, kinds
    for c in r["chains"]:
        _ik_reconstruct(c, r["bones"])
        assert "CTRL_MASTER" in c["upper_expr"]
        assert "value" in c["lower_expr"]
    parts = {p["layer"]: p for p in r["parts"]}
    assert parts["footwear-l"]["bone"] == "BONE_ANKLE_L"
    assert parts["footwear-r"]["bone"] == "BONE_ANKLE_R"
    assert parts["face"]["bone"] == "BONE_HEAD"
    assert parts["topwear"]["bone"] == "BONE_TORSO"
    for strand in ("Hair strand 01", "Hair strand 02"):
        ph = parts[strand]["physics"]
        assert ph and 15 <= ph["stiffness"] <= 120, ph
        assert ph["damping"] > 0
        assert "BONE_HEAD" in parts[strand]["rotation_expr"]
        assert "Hair Physics" in parts[strand]["rotation_expr"]
    pin_layers = {p["layer"]: p for p in r["pins"]}
    assert set(pin_layers) == {"arm-l", "arm-r", "leg-l", "leg-r",
                               "topwear"}
    assert [p["name"] for p in pin_layers["leg-l"]["pins"]] == \
        ["PIN_hip", "PIN_knee", "PIN_ankle"]
    hem = pin_layers["topwear"]["pins"]
    assert len(hem) == 2 and "mul(" in hem[0]["expr"] \
        and "BONE_ROOT" in hem[0]["expr"]


def test_belt_follows_torso():
    """The belt layer (loop cycle, 2026-11-21) follows BONE_TORSO.

    The belt audit carves the dark waist belt out of topwear into
    its own "belt" layer (measured bbox x[269,317] y[372,398] on
    the full-body split); before this fix the rig left it in
    `unassigned` with bone None, so it would float while the
    dress moved with the torso. A belt is a torso garment.
    """
    man = _fullbody_manifest()
    man["layers"].append(_layer("belt", [269, 372, 317, 398],
                                [293, 385], 82))
    r = rigmod.build_rig(man)
    parts = {p["layer"]: p for p in r["parts"]}
    assert parts["belt"]["bone"] == "BONE_TORSO"
    assert "belt" not in r["unassigned"]
    torso = next(b for b in r["bones"] if b["name"] == "BONE_TORSO")
    # local is pivot relative to the torso bone, not the raw pivot
    assert parts["belt"]["local"] == [
        round(293.0 - torso["pos"][0], 1),
        round(385.0 - torso["pos"][1], 1)]


def test_hands_follows_torso():
    """The un-sided "hands" layer (fix-loop cycle 21) follows
    BONE_TORSO, not a wrist.

    The hands re-home creates one "hands" layer for a clasped pair,
    which must never be split by side; before this fix the rig left
    it in `unassigned` with bone None, so it would float while the
    body moved. Measured on the schoolgirl the hands pivot sits
    14 px from BONE_TORSO vs 226-258 px from either wrist bone.
    Sided handwear still follows its own wrist (contrast case).
    """
    man = _fullbody_manifest()
    man["layers"].append(_layer("hands", [270, 560, 330, 620],
                                [300, 590], 95))
    man["layers"].append(_layer("handwear-l", [175, 800, 215, 860],
                                [195, 830], 96))
    man["layers"].append(_layer("handwear-r", [385, 800, 425, 860],
                                [405, 830], 96))
    r = rigmod.build_rig(man)
    parts = {p["layer"]: p for p in r["parts"]}
    assert parts["hands"]["bone"] == "BONE_TORSO"
    assert "hands" not in r["unassigned"]
    assert parts["handwear-l"]["bone"] == "BONE_WRIST_L"
    assert parts["handwear-r"]["bone"] == "BONE_WRIST_R"
    torso = next(b for b in r["bones"] if b["name"] == "BONE_TORSO")
    # topwear [190,430,410,860] -> torso (300, 516); local is pivot
    # relative to the torso bone, not the raw pivot
    assert torso["pos"] == [300.0, 516.0]
    assert parts["hands"]["local"] == [0.0, 74.0]


def test_hands_follows_torso_without_arms():
    """Hands still follows BONE_TORSO when no arm chain exists.

    Schoolgirl-like manifest: the arms are empty/deleted on the
    re-split, so there is no wrist bone to choose — and a clasped
    pair must never be sided anyway. Locks the cycle-21 decision
    against a future nearest-wrist refactor.
    """
    man = _fullbody_manifest()
    man["layers"] = [l for l in man["layers"]
                     if not l["name"].startswith("arm-")]
    man["layers"].append(_layer("hands", [270, 560, 330, 620],
                                [300, 590], 95))
    r = rigmod.build_rig(man)
    parts = {p["layer"]: p for p in r["parts"]}
    assert parts["hands"]["bone"] == "BONE_TORSO"
    assert "hands" not in r["unassigned"]
    assert not [c for c in r["chains"] if c["kind"] == "arm"]


def test_demo_rig():
    path = os.path.join(ROOT, "examples", "demo_result", "manifest.json")
    with open(path) as f:
        man = json.load(f)
    r = rigmod.build_rig(man)
    _check_bone_graph(r)
    strands = [p for p in r["parts"] if p["layer"].startswith("Hair strand")]
    assert strands and all(p["physics"] for p in strands)
    assert not r["unassigned"] or isinstance(r["unassigned"], list)


def test_mask_joints_resist_fragments():
    """A leg layer polluted by a thin strip running up the image's
    side (as real splits produce) must still get its hip at the top
    of the leg mass, not halfway up the canvas."""
    import numpy as np
    man = _fullbody_manifest()
    mask = np.zeros((1350, 600), bool)
    mask[830:1230, 232:278] = True        # the real left leg
    mask[300:1230, 150:158] = True        # a stray strip fragment
    r = rigmod.build_rig(man, alpha_of=lambda n: mask if n == "leg-l"
                         else None)
    pos = {b["name"]: b["pos"] for b in r["bones"]}
    hip = pos["BONE_HIP_L"]
    assert hip[1] < 900, f"hip dragged up by fragment: {hip}"
    assert 225 < hip[0] < 285, f"hip x off the leg: {hip}"
    knee = pos["BONE_KNEE_L"]
    ankle = pos["BONE_ANKLE_L"]
    assert hip[1] < knee[1] < ankle[1]


def test_hair_physics_delay_group_gain_wind():
    """Step 4 single-driver pattern (cycle 29): per-strand phase lag
    cascades 0/1/2 frames by strand order, each hair kind reads its
    own group-gain slider, and one shared wind control leans every
    strand. The delay-0 strand must sample the head angle exactly
    like the pre-delay expression (wang(t), lookback 4 frames)."""
    r = rigmod.build_rig(_fullbody_manifest())
    parts = {p["layer"]: p for p in r["parts"]}
    # controls on CTRL_MASTER: wind calm at 50, group gains at 100
    ctrls = {c["name"]: c for c in r["controls"]}
    assert ctrls["Hair Wind"]["value"] == 50
    # E's Char Rig wind vector controls: direction angle + strength
    # (calm by default) + gust, on CTRL_MASTER beside Hair Wind
    assert ctrls["Wind Direction"]["match"] == "ADBE Angle Control"
    assert ctrls["Wind Strength"]["value"] == 0
    assert ctrls["Wind Gust"]["value"] == 25
    for g in ("Front", "Back", "Strands"):
        assert ctrls[f"Hair Gain {g}"]["value"] == 100, g
    # strand delays stagger 0/1/2 by strand order
    delays = [parts[f"Hair strand 0{i}"]["physics"]["delay_frames"]
              for i in (1, 2, 3)]
    assert delays == [0, 1, 2], delays
    # back hair lags 1 frame, front hair / hair base lag 0
    assert parts["back hair"]["physics"]["delay_frames"] == 1
    assert parts["hair base"]["physics"]["delay_frames"] == 0
    assert parts["back hair"]["physics"]["group"] == "Back"
    assert parts["hair base"]["physics"]["group"] == "Front"
    assert parts["Hair strand 01"]["physics"]["group"] == "Strands"
    # every hair expression reads its group gain + the shared wind,
    # samples the head angle at (t - delay), and keeps the +/-0.6
    # clamp; no independent wiggle() anywhere
    for name, part in parts.items():
        if not part["physics"]:
            continue
        expr = part["rotation_expr"]
        assert f'Hair Gain {part["physics"]["group"]}' in expr, name
        assert 'Hair Wind' in expr, name
        assert 'Wind Direction' in expr, name
        assert 'Wind Strength' in expr, name
        assert 'Wind Gust' in expr, name
        assert "wang(t - delay)" in expr, name
        assert "Math.max(-0.6, Math.min(0.6, target))" in expr, name
        assert "wiggle(" not in expr, name
    # delay-0 strand: the sampled window is the old one, with the
    # Master Delay trim added (clamped at 0, never future-sampling)
    e0 = parts["Hair strand 01"]["rotation_expr"]
    assert "var delay = Math.max(0, 0" in e0
    assert 'C.effect("Master Delay")("Slider")) * dt;' in e0
    assert "var t0 = Math.max(inPoint, time - 4 - delay);" in e0
    assert "prev = wang(t0 - delay);" in e0
    e2 = parts["Hair strand 03"]["rotation_expr"]
    assert "var delay = Math.max(0, 2" in e2


def _strand_phys():
    r = rigmod.build_rig(_fullbody_manifest())
    parts = {p["layer"]: p for p in r["parts"]}
    return parts["Hair strand 01"]["physics"]


def test_verlet_bake_rest_stays_down():
    """No head motion, no wind: the chain hangs straight down at
    angle ~0 and every segment keeps its rest length."""
    phys = _strand_phys()
    bake = rigmod.verlet_bake([0.0] * 90, phys, fps=30, idle_sway=0)
    assert len(bake["angles_deg"]) == 90
    assert all(abs(a) < 1.0 for a in bake["angles_deg"])
    seg = phys["length"] / 4
    for frame in bake["points"]:
        for i in range(4):
            d = math.dist(frame[i], frame[i + 1])
            assert abs(d - seg) < seg * 0.005, (i, d, seg)


def test_verlet_bake_head_turn_lags_and_settles():
    """Head steps 0 -> 0.5 rad at frame 10 and holds: the tip lags
    (barely moved one frame after the step), catches up over the
    next frames, and settles at a lean between straight down and
    the head angle -- the driven root segment follows the head,
    gravity holds the rest back."""
    phys = _strand_phys()
    angles = [0.0] * 10 + [0.5] * 80
    bake = rigmod.verlet_bake(angles, phys, fps=30, idle_sway=0)
    a = bake["angles_deg"]
    assert abs(a[9]) < 1.0, a[9]
    assert a[11] < a[30], (a[11], a[30])
    assert a[30] > 2.0, a[30]
    assert 3.0 < a[-1] < math.degrees(0.5), a[-1]
    assert abs(a[-1] - a[-10]) < 1.0, "not settled"


def test_verlet_bake_wind_leans_chain():
    """Full wind one way leans the settled chain clearly positive,
    the other way clearly negative; calm stays down."""
    phys = _strand_phys()
    zeros = [0.0] * 90
    pos = rigmod.verlet_bake(zeros, phys, fps=30, wind=1.0,
                             idle_sway=0)["angles_deg"][-1]
    neg = rigmod.verlet_bake(zeros, phys, fps=30, wind=-1.0,
                             idle_sway=0)["angles_deg"][-1]
    assert pos > 5.0, pos
    assert neg < -5.0, neg


def test_verlet_bake_whip_keeps_segments():
    """A fast sine head sweep (whip) must not stretch the chain:
    constraints hold every segment to rest length throughout."""
    phys = _strand_phys()
    angles = [0.6 * math.sin(2 * math.pi * 2 * f / 30.0)
              for f in range(90)]
    bake = rigmod.verlet_bake(angles, phys, fps=30, idle_sway=0)
    seg = phys["length"] / 4
    for frame in bake["points"]:
        for i in range(4):
            d = math.dist(frame[i], frame[i + 1])
            assert abs(d - seg) < seg * 0.01, (i, d, seg)
    assert all(math.isfinite(x) for x in bake["angles_deg"])


def test_verlet_bake_deterministic_and_guards():
    phys = _strand_phys()
    series = [0.1 * math.sin(f / 7.0) for f in range(30)]
    b1 = rigmod.verlet_bake(series, phys, fps=30)
    b2 = rigmod.verlet_bake(series, phys, fps=30)
    assert b1["angles_deg"] == b2["angles_deg"]
    assert rigmod.verlet_bake([], phys)["angles_deg"] == []
    for bad in (dict(points=1), dict(fps=0), dict(wind=2.0),
                dict(length=0)):
        try:
            rigmod.verlet_bake([0.0] * 5, phys, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"no ValueError for {bad}")


def test_verlet_keyframes_jsx():
    """One setValueAtTime per frame at the right times, the live
    spring expression cleared, linear interpolation on every key."""
    phys = _strand_phys()
    bake = rigmod.verlet_bake([0.0] * 10 + [0.3] * 20, phys, fps=30,
                              idle_sway=0)
    jsx = rigmod.verlet_keyframes_jsx("Hair strand 01", bake, fps=30)
    assert "Hair strand 01" in jsx
    assert 'rot.expression = "";' in jsx
    assert jsx.count("rot.setValueAtTime(") == 30
    assert "rot.setValueAtTime(0.0, " in jsx
    assert "rot.setValueAtTime(0.9667, " in jsx
    assert "KeyframeInterpolationType.LINEAR" in jsx
    assert "wiggle(" not in jsx


def test_bake_rig_bakes_only_physics_parts():
    """bake_rig over the fullbody rig bakes the hair parts (back
    hair, hair base, 3 strands) and nothing else, one angle per
    input frame, and the whole-rig JSX carries a block per part."""
    r = rigmod.build_rig(_fullbody_manifest())
    series = [0.0] * 5 + [0.2] * 25
    bakes = rigmod.bake_rig(r, series, fps=30, idle_sway=0)
    assert set(bakes) == {"back hair", "hair base", "Hair strand 01",
                          "Hair strand 02", "Hair strand 03"}, set(bakes)
    for bake in bakes.values():
        assert len(bake["angles_deg"]) == len(series)
        assert all(math.isfinite(x) for x in bake["angles_deg"])
    jsx = rigmod.bake_rig_jsx(r, series, fps=30, idle_sway=0)
    for name in bakes:
        assert f'layer "{name}"' in jsx, name
    assert jsx.count("rot.setValueAtTime(") == 5 * len(series)


def test_glasses_follows_head():
    """The glasses layer (loop cycle, 2026-11-21) follows BONE_HEAD.

    The glasses audit re-homes the eye-pocket remainder (the
    frames) out of "eyewhite" into its own "glasses" layer
    (measured schoolgirl union bbox x[15,117] y[38,119]); before
    this fix the rig left it in `unassigned` with bone None, so
    it would float while the head moved. Glasses sit on the face.
    """
    from amvcharsplit import split as partsplit  # noqa: E402
    man = _fullbody_manifest()
    man["layers"].append(_layer(
        "glasses", [15, 38, 117, 119], [66, 72],
        partsplit._draw_z("glasses", {})))
    r = rigmod.build_rig(man)
    parts = {p["layer"]: p for p in r["parts"]}
    assert parts["glasses"]["bone"] == "BONE_HEAD"
    assert "glasses" not in r["unassigned"]
    head = next(b for b in r["bones"] if b["name"] == "BONE_HEAD")
    # local is pivot relative to the head bone, not the raw pivot
    assert parts["glasses"]["local"] == [
        round(66.0 - head["pos"][0], 1),
        round(72.0 - head["pos"][1], 1)]


def test_blush_and_bottomwear_get_bones():
    """Blush follows BONE_HEAD, bottomwear BONE_TORSO (cycle 5222).

    Every other emitted face feature was in _HEAD_PREFIX, but
    "blush" was not: blush-l/r (363 layers across 190 scratch
    manifests; the cycle-5178 proof rig lists both in
    `unassigned`) got bone None and floated unparented in AE
    while the head moved. Likewise skirt/bottomwear are aliases
    of one taxonomy class and every consumer resolves both
    spellings, but the torso tuple resolved only "skirt", so a
    layer keeping the "bottomwear" garment word -- or its
    pieces -- floated unassigned. Same defect class as the
    belt/hands/glasses fixes above; these two names were missed.
    """
    man = _fullbody_manifest()
    man["layers"].append(_layer("blush-l", [260, 180, 285, 200],
                                [272, 190], 71))
    man["layers"].append(_layer("blush-r", [315, 180, 340, 200],
                                [327, 190], 71))
    man["layers"].append(_layer("bottomwear", [220, 700, 380, 900],
                                [300, 720], 15))
    man["layers"].append(_layer("bottomwear piece 01",
                                [220, 700, 300, 900], [260, 720], 16))
    r = rigmod.build_rig(man)
    parts = {p["layer"]: p for p in r["parts"]}
    assert parts["blush-l"]["bone"] == "BONE_HEAD"
    assert parts["blush-r"]["bone"] == "BONE_HEAD"
    assert parts["bottomwear"]["bone"] == "BONE_TORSO"
    assert parts["bottomwear piece 01"]["bone"] == "BONE_TORSO"
    for nm in ("blush-l", "blush-r", "bottomwear",
               "bottomwear piece 01"):
        assert nm not in r["unassigned"], nm
    head = next(b for b in r["bones"] if b["name"] == "BONE_HEAD")
    assert parts["blush-l"]["local"] == [
        round(272.0 - head["pos"][0], 1),
        round(190.0 - head["pos"][1], 1)]


def test_every_emitted_taxonomy_class_gets_a_bone():
    """No emitted taxonomy class may land in `unassigned` (5222).

    Belt, hands, glasses, blush and bottomwear each floated
    unparented until someone noticed one at a time. Walk the
    taxonomy registry instead: one representative layer per
    emitted class (sided spelling where the emitter sides it,
    plus the skirt alias) must all resolve to a bone. Scene
    layers (background/prop) are bone-None by design and are
    the only exclusion. A future emitted class added to the
    registry without a rig home fails here, not in AE.
    """
    from amvcharsplit import taxonomy
    representative = {
        "hair strand": "hair strand 01", "front hair": "front hair",
        "back hair": "back hair", "hair base": "hair base",
        "face": "face", "neck": "neck", "ear": "ears-l",
        "iris": "iris-l", "eyewhite": "eyewhite-l",
        "eyelash": "eyelash-l", "eyebrow": "eyebrow-l",
        "nose": "nose", "mouth": "mouth", "blush": "blush-l",
        "arm": "arm-l", "hands": "hands", "leg": "leg-l",
        "sleeve": "sleeve-l", "topwear": "topwear",
        "collar": "collar", "bodice": "bodice",
        "bottomwear": "bottomwear", "belt": "belt",
        "footwear": "footwear-l", "hosiery": "hosiery-l",
        "glasses": "glasses",
        "headwear": "headwear", "weapon": "weapon-l",
    }
    emitted = {base for base, (_fam, _kind, status)
               in taxonomy.CLASSES.items() if status == "emitted"}
    assert emitted - {"background", "prop"} == set(representative), \
        "representative map must cover every emitted class"
    man = _fullbody_manifest()
    have = {r["name"] for r in man["layers"]}
    z = 200
    for nm in sorted(set(representative.values()) | {"skirt"}):
        if nm in have:
            continue
        z += 1
        man["layers"].append(_layer(nm, [280, 300, 320, 340],
                                    [300, 320], z))
    r = rigmod.build_rig(man)
    parts = {p["layer"]: p for p in r["parts"]}
    for base, nm in sorted(representative.items()):
        assert nm not in r["unassigned"], (base, nm)
        assert parts[nm]["bone"], (base, nm, parts[nm])
    assert "skirt" not in r["unassigned"]
    assert parts["skirt"]["bone"] == "BONE_TORSO"


def test_sheet_result_refused_not_rigged_as_one_figure():
    """Loop cycle 5174: rig on a sheet root silently wrote a
    guessed cross-figure skeleton (stored sheet: 39/43 layers
    unassigned, no chains/pins, exit 0) that the AE rig builder
    imports blindly.  A sheet has no single rig; each
    views/<label> folder rigs separately."""
    import tempfile
    from amvcharsplit import split as partsplit  # noqa: E402

    sheet = {
        "source": "sheet3.jpg",
        "canvas": {"width": 268, "height": 188},
        "views": [{"label": "side"}, {"label": "front"},
                  {"label": "back"}],
        "layers": [
            _layer("side face", [40, 20, 70, 60], [55, 40], 70),
            _layer("front face", [110, 20, 140, 60], [125, 40], 70),
            _layer("front arm-l", [100, 60, 115, 140], [107, 65], 30),
            _layer("back hair base", [190, 15, 225, 120], [207, 20], 90),
        ],
    }
    try:
        rigmod.build_rig(sheet)
        raise AssertionError("sheet manifest rigged as one figure")
    except ValueError as e:
        assert "views/front" in str(e) and "side" in str(e), e

    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "manifest.json"), "w") as f:
            json.dump(sheet, f)
        # only the front view's own split is on disk
        vdir = os.path.join(tmp, "views", "front")
        os.makedirs(vdir)
        with open(os.path.join(vdir, "manifest.json"), "w") as f:
            json.dump(_fullbody_manifest(), f)
        try:
            rigmod.write_rig(tmp)
            raise AssertionError("sheet root write_rig succeeded")
        except ValueError as e:
            # guidance names the view that can actually be rigged
            assert "views/front" in str(e), e
            assert "views/side" not in str(e), e
        assert not os.path.exists(os.path.join(tmp, "rig.json"))
        assert not os.path.exists(os.path.join(tmp, "PIN_MAP.txt"))
        # CLI: clean usage error, still nothing written
        assert partsplit.main(["rig", tmp]) == 2
        assert not os.path.exists(os.path.join(tmp, "rig.json"))
        assert partsplit.main(
            ["rig", os.path.join(tmp, "nope")]) == 2
        # the per-view folder itself rigs fine (real plates on
        # disk: write_rig refuses missing/unusable layer files,
        # cycle 5187)
        from PIL import Image
        os.makedirs(os.path.join(vdir, "layers"))
        for rec in _fullbody_manifest()["layers"]:
            Image.new("RGBA", (600, 1350), (0, 0, 0, 0)).save(
                os.path.join(vdir, rec["file"]))
        rig = rigmod.write_rig(vdir)
        assert rig["chains"] and not rig["unassigned"], rig
        assert os.path.exists(os.path.join(vdir, "rig.json"))
        # re-split regeneration: an existing root rig.json is
        # left untouched with a warning, never refreshed into
        # the guessed sheet skeleton
        stale = os.path.join(tmp, "rig.json")
        with open(stale, "w") as f:
            f.write('{"stale": true}')
        man = dict(sheet, warnings=[], provenance={})
        assert partsplit._regenerate_rig_after_resplit(
            tmp, man) is False
        with open(stale) as f:
            assert json.load(f) == {"stale": True}
        assert any("no single rig" in w
                   for w in man["warnings"]), man["warnings"]
    # wiring pin: combine/restore refresh takes the same sheet
    # branch instead of calling write_rig on the sheet root
    with open(os.path.join(ROOT, "amvcharsplit", "split.py")) as f:
        src = f.read()
    assert src.count("a sheet result has ") >= 2


def test_sleeve_only_arm_pins_the_sleeve_layer():
    """Cycle 5178: an arm chain built from the sleeve alone (no
    arm layer emitted -- stored sheet front view has sleeve-r,
    no arm-r) pinned "arm-r", a layer in neither manifest nor
    comp: PIN_MAP sent the user to place pins on a nonexistent
    layer, wirePins could never find them, and ae-check flagged
    the freshly generated rig as stale. Pins now target the
    layer that exists; every pin/part/unassigned name in a fresh
    rig is a manifest layer."""
    man = _fullbody_manifest()
    man["layers"] = [r for r in man["layers"]
                     if r["name"] != "arm-r"]
    man["layers"].append(
        _layer("sleeve-r", [385, 450, 435, 700], [400, 460], 31))
    r = rigmod.build_rig(man)
    pin_layers = {p["layer"] for p in r["pins"]}
    assert "arm-r" not in pin_layers, pin_layers
    assert "sleeve-r" in pin_layers, pin_layers
    sleeve_pins = [p for p in r["pins"]
                   if p["layer"] == "sleeve-r"][0]["pins"]
    assert [p["name"] for p in sleeve_pins] == \
        ["PIN_shoulder", "PIN_elbow", "PIN_wrist"]
    names = {layer["name"] for layer in man["layers"]}
    named = ({p["layer"] for p in r["parts"]} | pin_layers
             | set(r["unassigned"]))
    assert named <= names, named - names
    assert {p["layer"] for p in r["parts"]} == names
    # arm present: pins stay on the arm, not the sleeve
    man2 = _fullbody_manifest()
    man2["layers"].append(
        _layer("sleeve-r", [385, 450, 435, 700], [400, 460], 31))
    pin2 = {p["layer"] for p in rigmod.build_rig(man2)["pins"]}
    assert "arm-r" in pin2 and "sleeve-r" not in pin2, pin2


def test_write_rig_refuses_unusable_layer_files():
    """Cycle 5187: write_rig loaded limb plates for alpha masks
    with failures swallowed into the bbox fallback, so a
    corrupt, missing, wrong-size or alpha-less plate still
    produced rig.json + PIN_MAP.txt and a success exit --
    naming layers AE cannot import, and a wrong-size opaque
    limb plate placed joints in thumbnail coordinates.
    Combine/restore refuse such plates in preflight (5186);
    rig now does too, before writing anything, leaving an
    existing rig.json untouched.  Healthy plates still rig."""
    import shutil
    import tempfile

    from PIL import Image

    def make(kind):
        root = tempfile.mkdtemp(prefix="amvcs_rig5187_")
        os.makedirs(os.path.join(root, "layers"))
        man = {"canvas": {"width": 100, "height": 200},
               "face_box": [30, 10, 70, 60],
               "layers": [
                   {"name": "arm-l", "file": "layers/arm-l.png",
                    "z": 30, "pivot": [20, 80], "parent": None,
                    "bbox": [10, 70, 30, 160]},
                   {"name": "face", "file": "layers/face.png",
                    "z": 70, "pivot": [50, 35], "parent": None,
                    "bbox": [30, 10, 70, 60]}]}
        with open(os.path.join(root, "manifest.json"), "w") as f:
            json.dump(man, f)
        Image.new("RGBA", (100, 200), (0, 0, 0, 0)).save(
            os.path.join(root, "layers", "face.png"))
        p = os.path.join(root, "layers", "arm-l.png")
        if kind == "rgb":
            Image.new("RGB", (100, 200), (255, 0, 0)).save(p)
        elif kind == "corrupt":
            with open(p, "w") as f:
                f.write("not a png")
        elif kind == "wrongsize":
            Image.new("RGBA", (5, 5), (0, 0, 0, 255)).save(p)
        elif kind == "ok":
            Image.new("RGBA", (100, 200), (0, 0, 0, 0)).save(p)
        return root

    for kind in ("rgb", "corrupt", "wrongsize", "missing"):
        root = make(kind)
        try:
            with open(os.path.join(root, "rig.json"), "w") as f:
                f.write('{"sentinel": true}')
            try:
                rigmod.write_rig(root)
            except ValueError as e:
                assert "arm-l" in str(e), (kind, e)
                assert "no rig written" in str(e), (kind, e)
            else:
                raise AssertionError(
                    f"{kind} plate rigged without refusal")
            with open(os.path.join(root, "rig.json")) as f:
                assert json.load(f) == {"sentinel": True}, kind
            assert not os.path.exists(
                os.path.join(root, "PIN_MAP.txt")), kind
        finally:
            shutil.rmtree(root, ignore_errors=True)
    root = make("ok")
    try:
        rigmod.write_rig(root)
        assert os.path.exists(os.path.join(root, "rig.json"))
        assert os.path.exists(os.path.join(root, "PIN_MAP.txt"))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_assignment_resolves_spellings_through_taxonomy():
    """Sided pieces follow their own side; aliases/case/twins rig
    (cycle 5236).

    Part assignment keyed literal prefixes and read a sided
    layer's side off its last character, so "arm-l piece 02"
    (stored x3) followed BONE_SHOULDER_R -- likewise leg,
    footwear and sleeve pieces and "arm-l_inpainted" -- while
    singular "ear-l" (stored x1), unsided "legs", capitalised
    "Face"/"Neck" and "face_inpainted" floated unassigned, and
    the lookalike "topwearXYZ" was rigged as a real topwear.
    Assignment now resolves canonical base+side through
    taxonomy.parse_layer_name.
    """
    man = _fullbody_manifest()
    variants = {
        "arm-l piece 02": "BONE_SHOULDER_L",
        "arm-r 01": "BONE_SHOULDER_R",
        "sleeve-l piece 01": "BONE_SHOULDER_L",
        "leg-l piece 01": "BONE_HIP_L",
        "footwear-l piece 01": "BONE_ANKLE_L",
        "handwear-r piece 01": "BONE_WRIST_R",
        "arm-l_inpainted": "BONE_SHOULDER_L",
        "ear-l": "BONE_HEAD",
        "ears-r piece 01": "BONE_HEAD",
        "Face": "BONE_HEAD",
        "face_inpainted": "BONE_HEAD",
        "iris-l (full circle)": "BONE_HEAD",
        "Neck": "BONE_NECK",
        "neck piece 01": "BONE_NECK",
        "legs": "BONE_ROOT",
        "skirt piece 01": "BONE_TORSO",
        "Hands": "BONE_TORSO",
        "back hair piece 01": "BONE_HEAD",
        "front hair_inpainted": "BONE_HEAD",
    }
    z = 300
    for nm in variants:
        z += 1
        man["layers"].append(_layer(nm, [280, 300, 320, 340],
                                    [300, 320], z))
    for nm in ("topwearXYZ", "accessory",
               "background", "prop"):
        z += 1
        man["layers"].append(_layer(nm, [280, 300, 320, 340],
                                    [300, 320], z))
    r = rigmod.build_rig(man)
    parts = {p["layer"]: p for p in r["parts"]}
    for nm, bone in variants.items():
        assert parts[nm]["bone"] == bone, (nm, parts[nm])
        assert nm not in r["unassigned"], nm
    # hair pieces keep their physics group, not just the bone
    assert parts["back hair piece 01"]["physics"]["group"] == "Back"
    assert parts["front hair_inpainted"]["physics"]["group"] == "Front"
    # unknown lookalikes and recorded-gap classes stay visible as
    # unassigned; scene layers are bone-None by design, not misses
    for nm in ("topwearXYZ", "accessory"):
        assert parts[nm]["bone"] is None, nm
        assert nm in r["unassigned"], nm
    for nm in ("background", "prop"):
        assert parts[nm]["bone"] is None, nm
        assert nm not in r["unassigned"], nm
    # registry pin: every emitted base is named in exactly one
    # assignment group (head/torso tuples, hair, neck, limbs,
    # scene), so a new emitted class cannot silently float
    from amvcharsplit import taxonomy
    grouped = (set(rigmod._HEAD_BASES) | set(rigmod._TORSO_BASES)
               | {"hair strand", "back hair", "front hair",
                  "hair base", "neck", "arm", "sleeve", "leg",
                  "footwear", "hosiery", "background", "prop", "weapon"})
    emitted = {base for base, (_fam, _kind, status)
               in taxonomy.CLASSES.items() if status == "emitted"}
    assert emitted == grouped, (emitted - grouped, grouped - emitted)


def test_core_anchors_resolve_spellings_through_taxonomy():
    """Variant-spelled anchors place joints/chains/pins.

    Part assignment resolved spellings through the taxonomy
    (cycle 5236) but the core geometry lookup was exact-name
    only, so a manifest whose only face/topwear/limbs were
    "Face"/"Topwear"/"Arm-l"/"Leg-l" (right arm sleeve-only
    "Sleeve-r") warned no face/topwear, guessed the head/torso
    joints, built no limb chains and emitted no pins, while
    assignment rigged those layers to HEAD/TORSO.  Anchors now
    resolve by taxonomy identity: exact wins, a unique variant
    resolves with identical geometry, pins name the emitted
    spelling, and ambiguous variants / pieces / twins /
    view-prefixed / lookalike names never anchor.
    """
    def variant_manifest():
        man = _fullbody_manifest()
        del man["face_box"]
        rename = {"face": "Face", "topwear": "Topwear",
                  "arm-l": "Arm-l", "leg-l": "Leg-l",
                  "leg-r": "Leg-r"}
        man["layers"] = [l for l in man["layers"]
                         if l["name"] != "arm-r"]
        for layer in man["layers"]:
            if layer["name"] in rename:
                layer["name"] = rename[layer["name"]]
        man["layers"].append(_layer(
            "Sleeve-r", [385, 450, 435, 830], [400, 460], 31))
        return man

    exact = _fullbody_manifest()
    del exact["face_box"]
    exact["layers"] = [l for l in exact["layers"]
                       if l["name"] != "arm-r"]
    exact["layers"].append(_layer(
        "sleeve-r", [385, 450, 435, 830], [400, 460], 31))
    r_exact = rigmod.build_rig(exact)
    r = rigmod.build_rig(variant_manifest())
    assert r["warnings"] == [], r["warnings"]
    assert {(c["kind"], c["side"]) for c in r["chains"]} == \
        {("arm", "l"), ("arm", "r"), ("leg", "l"), ("leg", "r")}
    # identical geometry to the exact-spelling manifest
    assert {b["name"]: b["pos"] for b in r["bones"]} == \
        {b["name"]: b["pos"] for b in r_exact["bones"]}
    # pins name the emitted spellings AE actually holds
    assert [p["layer"] for p in r["pins"]] == \
        ["Arm-l", "Sleeve-r", "Leg-l", "Leg-r", "Topwear"]
    parts = {p["layer"]: p for p in r["parts"]}
    assert parts["Arm-l"]["bone"] == "BONE_SHOULDER_L"
    assert parts["Sleeve-r"]["bone"] == "BONE_SHOULDER_R"
    assert parts["Leg-l"]["bone"] == "BONE_HIP_L"
    assert parts["Leg-r"]["bone"] == "BONE_HIP_R"

    # ambiguous variants are named, never guessed; a piece, an
    # _inpainted twin, a view-prefixed name and a lookalike are
    # different sections and never anchor the head joints
    for extra in (["Face", "FACE"], ["face piece 01"],
                  ["face_inpainted"], ["front face"],
                  ["faceplate"]):
        man = _fullbody_manifest()
        del man["face_box"]
        man["layers"] = [l for l in man["layers"]
                         if l["name"] != "face"]
        for i, nm in enumerate(extra):
            man["layers"].append(_layer(
                nm, [250, 90, 350, 240], [300, 165], 300 + i))
        rr = rigmod.build_rig(man)
        assert "no face found; head joints are guessed" \
            in rr["warnings"], (extra, rr["warnings"])
        if len(extra) > 1:
            assert any("ambiguous" in w for w in rr["warnings"]), \
                rr["warnings"]


def test_unknown_combined_sections_named_never_rigged():
    """Joined/unknown pieces get no bone, physics, pins or anchor.

    Strict QA gate 10 fails unknown/combined sections (cycle
    5276) and the diff names them (5278), but the rig builder
    still rigged a joined piece under a known name silently --
    "front hair" combined from front+back hair got BONE_HEAD
    plus hair physics, a combined "face"/"arm-l" anchored the
    head joints / arm chain and took puppet pins, warnings []
    -- while an unknown combined layer sat in unassigned with
    no reason named.  Section problems (gate 10's test) are now
    named in warnings, left unassigned, and excluded from the
    anchor map; a single-constituent rename rigs normally and
    a clean duplicate spelling can still anchor.
    """
    man = _fullbody_manifest()
    del man["face_box"]
    by_name = {l["name"]: l for l in man["layers"]}
    for nm, src in (("face", ["face", "neck"]),
                    ("arm-l", ["arm-l", "sleeve-l"])):
        by_name[nm]["kind"] = "combined"
        by_name[nm]["combined_from"] = src
    man["layers"].append(dict(
        _layer("front hair", [235, 60, 365, 420], [300, 70], 95),
        kind="combined",
        combined_from=["front hair", "back hair"]))
    man["layers"].append(dict(
        _layer("front hair combined", [235, 60, 365, 420],
               [300, 70], 96),
        kind="combined",
        combined_from=["front hair", "back hair"]))
    man["layers"].append(_layer("hair", [235, 60, 365, 420],
                                [300, 70], 97))
    # duplicate unknown: named once, unassigned per layer
    man["layers"].append(_layer("hair", [235, 60, 365, 420],
                                [300, 70], 98))
    # single-constituent rename stays clean and rigs
    man["layers"].append(dict(
        _layer("neck", [285, 235, 315, 275], [300, 240], 65),
        kind="combined", combined_from=["neck"]))
    r = rigmod.build_rig(man)
    parts = {}
    for p in r["parts"]:
        parts.setdefault(p["layer"], []).append(p)
    for nm in ("face", "arm-l", "front hair",
               "front hair combined", "hair"):
        assert all(p["bone"] is None and p["physics"] is None
                   for p in parts[nm]), (nm, parts[nm])
        assert nm in r["unassigned"], nm
        assert sum(w.startswith(f"'{nm}':") and "not rigged" in w
                   for w in r["warnings"]) == 1, (nm, r["warnings"])
    assert r["unassigned"].count("hair") == 2
    # joined face/arm anchor nothing: head guessed, no arm-l
    # chain or pins; the clean side still chains and pins
    assert "no face found; head joints are guessed" \
        in r["warnings"], r["warnings"]
    assert {(c["kind"], c["side"]) for c in r["chains"]} == \
        {("arm", "r"), ("leg", "l"), ("leg", "r")}
    assert [p["layer"] for p in r["pins"]] == \
        ["arm-r", "leg-l", "leg-r", "topwear"]
    # clean layers untouched, rename rigs on its bone
    assert parts["neck"][0]["bone"] == "BONE_NECK"
    assert "neck" not in r["unassigned"]
    assert not any(w.startswith("'neck':")
                   for w in r["warnings"]), r["warnings"]
    assert parts["back hair"][0]["physics"]["group"] == "Back"

    # a clean duplicate spelling anchors where the joined
    # exact-name record cannot
    man2 = _fullbody_manifest()
    del man2["face_box"]
    face = [l for l in man2["layers"] if l["name"] == "face"][0]
    face["kind"] = "combined"
    face["combined_from"] = ["face", "neck"]
    man2["layers"].append(_layer("Face", [250, 90, 350, 240],
                                 [300, 165], 300))
    r2 = rigmod.build_rig(man2)
    assert "no face found; head joints are guessed" \
        not in r2["warnings"], r2["warnings"]
    assert any("'face'" in w and "not rigged" in w
               for w in r2["warnings"]), r2["warnings"]


def test_master_trims_turbulence_presets():
    """E's Char Rig queue item 4 (research verdicts 3-4): Master
    Amp/Freq/Delay trims + Wind Turbulence/Seed on CTRL_MASTER at
    behaviour-neutral defaults, every hair expression reads them,
    presets ship in rig.json and apply without touching the
    manual direction/seed override, and the verlet bake replays
    the same seeded turbulence and delay as the live spring."""
    r = rigmod.build_rig(_fullbody_manifest())
    ctrls = {c["name"]: c for c in r["controls"]}
    assert ctrls["Master Amp"]["value"] == 100
    assert ctrls["Master Freq"]["value"] == 100
    assert ctrls["Master Delay"]["value"] == 0
    assert ctrls["Wind Turbulence"]["value"] == 0
    assert ctrls["Wind Seed"]["value"] == 1
    for part in r["parts"]:
        if not part["physics"]:
            continue
        expr = part["rotation_expr"]
        for name in ("Master Amp", "Master Freq", "Master Delay",
                     "Wind Turbulence", "Wind Seed"):
            assert name in expr, (part["layer"], name)
        assert "wiggle(" not in expr and "Math.random" not in expr
    # presets: data in rig.json, Still is calm, Storm is strongest,
    # strength rises monotonically across the ladder
    assert r["wind_presets"] == rigmod.WIND_PRESETS
    ladder = ["Still", "Soft", "Normal", "Windy", "Storm"]
    strengths = [rigmod.WIND_PRESETS[p]["Wind Strength"]
                 for p in ladder]
    assert strengths == sorted(strengths) and strengths[0] == 0
    # applying a preset sets its sliders, leaves direction/seed
    # (manual override) and the input list untouched
    applied = {c["name"]: c for c in
               rigmod.apply_wind_preset(r["controls"], "Windy")}
    assert applied["Wind Strength"]["value"] == 70
    assert applied["Wind Turbulence"]["value"] == 50
    assert applied["Wind Direction"]["value"] == 0
    assert applied["Wind Seed"]["value"] == 1
    assert ctrls["Wind Strength"]["value"] == 0
    for bad in ("Hurricane",):
        try:
            rigmod.apply_wind_preset(r["controls"], bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"preset {bad} must raise")
    try:
        rigmod.apply_wind_preset(
            [c for c in r["controls"]
             if c["name"] != "Wind Turbulence"], "Soft")
    except ValueError:
        pass
    else:
        raise AssertionError("missing preset control must raise")
    # bake parity: turbulence 0 is the old bake exactly; seeded
    # turbulence flutters deterministically, seed changes it, and
    # calm wind stays calm under turbulence
    phys = _strand_phys()
    zeros = [0.0] * 90
    calm = rigmod.verlet_bake(zeros, phys, fps=30, wind=0.6,
                              idle_sway=0)["angles_deg"]
    same = rigmod.verlet_bake(zeros, phys, fps=30, wind=0.6,
                              idle_sway=0, wind_turbulence=0,
                              wind_seed=7)["angles_deg"]
    assert same == calm
    t1 = rigmod.verlet_bake(zeros, phys, fps=30, wind=0.6,
                            idle_sway=0, wind_turbulence=80,
                            wind_seed=1)["angles_deg"]
    t2 = rigmod.verlet_bake(zeros, phys, fps=30, wind=0.6,
                            idle_sway=0, wind_turbulence=80,
                            wind_seed=1)["angles_deg"]
    t3 = rigmod.verlet_bake(zeros, phys, fps=30, wind=0.6,
                            idle_sway=0, wind_turbulence=80,
                            wind_seed=2)["angles_deg"]
    assert t1 == t2 and t1 != calm and t1 != t3
    still = rigmod.verlet_bake(zeros, phys, fps=30, wind=0.0,
                               idle_sway=0, wind_turbulence=100,
                               wind_seed=1)["angles_deg"]
    assert all(abs(a) < 1.0 for a in still)
    try:
        rigmod.verlet_bake(zeros, phys, wind_turbulence=101)
    except ValueError:
        pass
    else:
        raise AssertionError("turbulence >100 must raise")
    # master delay shifts the sampled head series late (strand's
    # own delay_frames included, total clamped at 0)
    series = [0.0] * 10 + [0.4] * 80
    base = rigmod.verlet_bake(series, phys, fps=30,
                              idle_sway=0)["angles_deg"]
    late = rigmod.verlet_bake(series, phys, fps=30, idle_sway=0,
                              master_delay_frames=10)["angles_deg"]
    assert late[:10] == [0.0] * 10 and late != base
    early = rigmod.verlet_bake(series, phys, fps=30, idle_sway=0,
                               master_delay_frames=-99)["angles_deg"]
    assert early == rigmod.verlet_bake(
        series, dict(phys, delay_frames=0), fps=30,
        idle_sway=0)["angles_deg"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
