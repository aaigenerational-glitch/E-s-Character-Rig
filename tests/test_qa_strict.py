"""Unit tests for qa.py's STRICT gates (v0.8).

Each test builds a tiny synthetic result dir (manifest + layer PNGs)
and runs qa.analyse() over it. The CLEAN character -- disjoint,
single-colour, single-component parts -- must PASS; each dirty
variant breaks exactly one gate and must FAIL with that gate's flag.
Run: python tests/test_qa_strict.py
"""
import json
import os
import sys
import tempfile

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amvcharsplit import qa  # noqa: E402

W, H = 200, 300
HAIR = (240, 150, 180, 255)
SKIN = (255, 230, 205, 255)
SKIN2 = (250, 220, 195, 255)
BLUE = (90, 130, 200, 255)
YELLOW = (230, 190, 70, 255)
GREY = (150, 150, 150, 255)
DARK = (60, 60, 60, 255)


def _clean_spec():
    """Disjoint rectangles, one per part, each a single component in
    its own family colour. The back-hair piece sits INSIDE back hair
    (the exempt base+pieces pattern)."""
    return {
        "back hair": [(HAIR, (5, 5, 55, 120))],
        "back hair piece 01": [(HAIR, (15, 20, 45, 80))],
        "hair base": [(HAIR, (75, 5, 145, 35))],
        "Hair strand 01": [(HAIR, (160, 5, 180, 70))],
        "face": [(SKIN, (75, 45, 145, 115))],
        # complete eye stack + ears (gate 8, audit A5: a "clean"
        # character with baked-in eyes must not pass)
        "eyewhite-l": [((255, 255, 255, 255), (82, 62, 98, 74))],
        "eyewhite-r": [((255, 255, 255, 255), (122, 62, 138, 74))],
        "iris-l (full circle)": [(BLUE, (86, 64, 94, 72))],
        "iris-r (full circle)": [(BLUE, (126, 64, 134, 72))],
        "eyebrow-l": [(DARK, (82, 54, 98, 58))],
        "eyebrow-r": [(DARK, (122, 54, 138, 58))],
        "eyelash-l": [(DARK, (82, 60, 98, 62))],
        "eyelash-r": [(DARK, (122, 60, 138, 62))],
        "ears-l": [(SKIN, (65, 70, 75, 90))],
        "ears-r": [(SKIN, (145, 70, 155, 90))],
        "neck": [(SKIN2, (95, 120, 125, 140))],
        "arm-l": [(SKIN, (5, 150, 25, 240))],
        "arm-r": [(SKIN, (175, 150, 195, 240))],
        "topwear": [(BLUE, (70, 150, 150, 200))],
        "skirt": [(YELLOW, (70, 205, 150, 245))],
        "leg-l": [(GREY, (85, 250, 100, 285))],
        "leg-r": [(GREY, (120, 250, 135, 285))],
        "footwear-l": [(DARK, (83, 288, 102, 298))],
        "footwear-r": [(DARK, (118, 288, 137, 298))],
    }


def _make_result(spec, source_draws=None, warnings=None):
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_qa_")
    layers_dir = os.path.join(tmp, "layers")
    os.makedirs(layers_dir)
    records = []
    for i, (name, draws) in enumerate(spec.items()):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        for color, (x0, y0, x1, y1) in draws:
            d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color)
        fn = f"L{i + 1:03d}_{name}.png"
        img.save(os.path.join(layers_dir, fn))
        records.append({"name": name, "file": f"layers/{fn}"})
    man = {"canvas": {"width": W, "height": H}, "layers": records}
    if warnings is not None:
        man["warnings"] = warnings
    if source_draws is not None:
        # the ORIGINAL image the split worked from (what the
        # ground-shadow exemption reads); pale grey background
        # unless a draw says otherwise
        src = Image.new("RGB", (W, H), (200, 200, 200))
        d = ImageDraw.Draw(src)
        for color, (x0, y0, x1, y1) in source_draws:
            d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color[:3])
        src_path = os.path.join(tmp, "source.png")
        src.save(src_path)
        man["source"] = src_path
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(man, f)
    return tmp


def test_clean_split_passes():
    res = qa.analyse(_make_result(_clean_spec()))
    assert res["verdict"] == "pass", res["fail_flags"]
    assert res["fail_flags"] == []


def test_hair_purity_gate():
    # 41% of back hair is skin-coloured -> gate 1 must fail it
    spec = _clean_spec()
    spec["back hair"] = [(HAIR, (5, 5, 55, 72)),
                         (SKIN, (5, 73, 55, 120))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any(f.startswith("back hair:") and "non-hair" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # and the clean character has no hair-purity flag
    res = qa.analyse(_make_result(_clean_spec()))
    assert not any("non-hair" in f for f in res["fail_flags"])


def test_joined_piece_gate():
    # arm-r in two separate blobs -> gate 4 must fail it
    spec = _clean_spec()
    spec["arm-r"] = [(SKIN, (175, 150, 195, 185)),
                     (SKIN, (175, 205, 195, 240))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any("arm-r" in f and "not one piece" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # single-blob arm passes gate 4
    res = qa.analyse(_make_result(_clean_spec()))
    assert not any("not one piece" in f for f in res["fail_flags"])


def test_arm_completeness_gate():
    spec = _clean_spec()
    del spec["arm-r"]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any("arm-r missing" in f
               for f in res["fail_flags"]), res["fail_flags"]


def test_oversize_layer_gate():
    # footwear-r blown up to a whole lower body (22% of the figure,
    # cap 12%) -> gate 6 must fail it with the size flag
    spec = _clean_spec()
    spec["footwear-r"] = [(DARK, (100, 220, 190, 298))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any("footwear-r" in f and "too large for a footwear layer" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # and the clean character's footwear (0.7% of the figure) has no
    # size flag
    res = qa.analyse(_make_result(_clean_spec()))
    assert not any("too large" in f for f in res["fail_flags"])


def test_hands_layer_judged_skin_with_size_cap():
    # The hands re-home (loop cycle, 2026-11-22) creates a `hands`
    # layer: QA must judge it as skin with a 5% size cap -- a small
    # skin-coloured hands layer passes, a giant one fails gate 6.
    # The small rect sits in the clean spec's empty pocket
    # (x150-170, y120-140) so it double-covers nothing.
    spec = _clean_spec()
    spec["hands"] = [(SKIN, (150, 120, 170, 140))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "pass", res["fail_flags"]
    assert not any("hands" in f for f in res["fail_flags"])
    spec = _clean_spec()
    spec["hands"] = [(SKIN, (70, 150, 150, 200))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any("hands" in f and "too large for a hands layer" in f
               for f in res["fail_flags"]), res["fail_flags"]


def test_eyewhite_purity_gate():
    # Schoolgirl 2026-11-21 (defect 8): all four eyewhite layers are
    # brown hair-coloured rectangles (white share 0.00, modal Lab
    # ~[103, 145, 141]) -- the ruler only ever flagged their size
    # (6% vs the 5% cap) because the colour gates skip face
    # features. A hair-coloured eyewhite must fail gate 7 with a
    # purity flag; a white one must not, and the clean character
    # still passes overall.
    spec = _clean_spec()
    spec["eyewhite-l"] = [(HAIR, (80, 60, 100, 80))]
    spec["eyewhite-r"] = [(HAIR, (120, 60, 140, 80))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any("eyewhite-l" in f and "not white" in f
               for f in res["fail_flags"]), res["fail_flags"]
    assert any("eyewhite-r" in f and "not white" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # clean control: white eyewhites pass gate 7
    WHITE = (255, 255, 255, 255)
    spec = _clean_spec()
    spec["eyewhite-l"] = [(WHITE, (80, 60, 100, 80))]
    spec["eyewhite-r"] = [(WHITE, (120, 60, 140, 80))]
    res = qa.analyse(_make_result(spec))
    assert not any("not white" in f for f in res["fail_flags"]), \
        res["fail_flags"]
    assert res["verdict"] == "pass", res["fail_flags"]


def test_double_coverage_gate():
    # skirt moved up over the topwear -> gate 5 must fail the pair
    spec = _clean_spec()
    spec["skirt"] = [(YELLOW, (70, 170, 150, 245))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any("double-cover" in f and "topwear" in f and "skirt" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # base + its OWN piece overlapping is the exempt pattern: the
    # clean spec's back-hair piece sits inside back hair and no
    # double-cover flag may mention back hair
    res = qa.analyse(_make_result(_clean_spec()))
    assert not any("double-cover" in f and "back hair" in f
                   for f in res["fail_flags"]), res["fail_flags"]


def test_double_coverage_gate_tags_giant_layer():
    # footwear-r blown up to a whole lower body (26% of the figure,
    # cap 12%) AND overlapping the skirt -> gate 5 must say the
    # overlap is a CONSEQUENCE of the giant layer, not a standalone
    # split defect (cycle 47: 41/80 flags are gate 5, and draining
    # the giant layer drains its flags)
    spec = _clean_spec()
    spec["footwear-r"] = [(DARK, (100, 220, 190, 298))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any("double-cover" in f and "footwear-r" in f
               and "giant-layer overlap" in f and "G6: footwear-r" in f
               for f in res["fail_flags"]), res["fail_flags"]


def test_double_coverage_gate_tags_standalone():
    # skirt moved up over the topwear, neither layer giant -> gate 5
    # must tag the overlap standalone: a real split defect of its
    # own, not a giant-layer consequence
    spec = _clean_spec()
    spec["skirt"] = [(YELLOW, (70, 170, 150, 245))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any("double-cover" in f and "topwear" in f and "skirt" in f
               and "standalone overlap" in f
               for f in res["fail_flags"]), res["fail_flags"]


def _topwear_path(result_dir):
    for fn in os.listdir(os.path.join(result_dir, "layers")):
        if fn.endswith("_topwear.png"):
            return os.path.join(result_dir, "layers", fn)
    raise AssertionError("topwear layer missing")


def test_gate2_speckles_are_not_a_cluster():
    # 200 isolated dark pixels inside the topwear (5% of its 4000px)
    # -- under a pixel-total rule this is a "footwear-coloured
    # cluster" over the 3% line; under the cluster rule it is 200
    # one-pixel speckles, no foreign part at all (the cycle-11 best
    # sheet's front-topwear flag was exactly this shape: 65 separate
    # components, largest 10%). Must NOT fail gate 2.
    tmp = _make_result(_clean_spec())
    p = _topwear_path(tmp)
    img = Image.open(p).convert("RGBA")
    px = img.load()
    n = 0
    for y in range(152, 199, 4):
        for x in range(72, 149, 4):
            if n >= 200:
                break
            px[x, y] = DARK
            n += 1
        if n >= 200:
            break
    assert n == 200
    img.save(p)
    res = qa.analyse(tmp)
    assert not any("contains" in f and "topwear" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    assert res["verdict"] == "pass", res["fail_flags"]


def test_gate2_coherent_blob_is_a_cluster():
    # The SAME 200 dark pixels as one solid rect inside the topwear
    # -- a real foreign fragment -- must still fail gate 2, with the
    # blob's size in the flag (thresholds unchanged: 3% / 300px).
    tmp = _make_result(_clean_spec())
    p = _topwear_path(tmp)
    img = Image.open(p).convert("RGBA")
    d = ImageDraw.Draw(img)
    d.rectangle([75, 155, 94, 164], fill=DARK)  # 20x10 = 200px
    img.save(p)
    res = qa.analyse(tmp)
    assert res["verdict"] == "fail"
    assert any("topwear contains" in f and "footwear-coloured" in f
               and "200px" in f for f in res["fail_flags"]), \
        res["fail_flags"]


def test_prototype_groups_second_hair_proto_two_tone():
    # Loop cycle, 2026-11-20 (e): QA's mirror of the split-time
    # second hair prototype. Same measured values as the split
    # fixture (OpenCV Lab 0-255): pale hair base [226,128,130]
    # plus saturated magenta locks [135,155,124] in the head band.
    # The locks must score as HAIR (their own anchor), not as the
    # nearest grey family -- and a one-tone control must gain no
    # second anchor.
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    pale = np.array([226., 128., 130.])
    pink = np.array([135., 155., 124.])
    skin = np.array([205., 143., 138.])
    top = np.array([160., 128., 132.])
    leg = np.array([140., 128., 130.])
    foot = np.array([145., 128., 133.])

    def _view(with_pink):
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        rgb[:, :] = _rgb(top)
        layers = {}
        bh = np.zeros((H, W), dtype=bool)
        bh[0:120, 0:50] = True
        rgb[bh] = _rgb(pale)
        if with_pink:
            pk = np.zeros((H, W), dtype=bool)
            pk[0:30, 50:100] = True
            bh |= pk
            rgb[pk] = _rgb(pink)
        layers["back hair"] = bh
        fa = np.zeros((H, W), dtype=bool)
        fa[30:60, 50:100] = True
        rgb[fa] = _rgb(skin)
        layers["face"] = fa
        tw = np.zeros((H, W), dtype=bool)
        tw[60:200, 50:100] = True
        layers["topwear"] = tw
        lg = np.zeros((H, W), dtype=bool)
        lg[120:160, 0:50] = True
        rgb[lg] = _rgb(leg)
        layers["leg-l"] = lg
        ft = np.zeros((H, W), dtype=bool)
        ft[160:200, 0:50] = True
        rgb[ft] = _rgb(foot)
        layers["footwear-l"] = ft
        return {n: (m, rgb.copy()) for n, m in layers.items()}, bh

    view, bh = _view(True)
    groups = qa._prototype_groups(view)
    hair_groups = [g for g in groups if "hair" in g["members"]]
    assert len(hair_groups) == 3, groups
    protos = [g["proto"] for g in hair_groups]
    assert any(np.allclose(p, pale, atol=6.0) for p in protos), protos
    assert any(np.allclose(p, pink, atol=6.0) for p in protos), protos
    # midpoint anchor (loop cycle, 2026-11-20 (2)): the centre of
    # the two-tone line, so the shaded mid-tone scores as hair too
    assert any(np.allclose(p, (pale + pink) / 2.0, atol=6.0)
               for p in protos), protos
    per, unmatched = qa._family_shares(bh, view["back hair"][1], groups)
    total = int(bh.sum())
    hair_share = sum(c for g, (c, _s) in zip(groups, per)
                     if "hair" in g["members"]) / total
    assert hair_share == 1.0, (hair_share, per, unmatched)
    # control: one-tone pale hair gains no second anchor, and the
    # same pink pixels score as the nearest grey family, not hair
    view_plain, _ = _view(False)
    groups_plain = qa._prototype_groups(view_plain)
    assert len([g for g in groups_plain
                if "hair" in g["members"]]) == 1, groups_plain
    pk = np.zeros((H, W), dtype=bool)
    pk[0:30, 50:100] = True
    rgb_pink = np.zeros((H, W, 3), dtype=np.uint8)
    rgb_pink[pk] = _rgb(pink)
    per, _ = qa._family_shares(pk, rgb_pink, groups_plain)
    hair_share = sum(c for g, (c, _s) in zip(groups_plain, per)
                     if "hair" in g["members"]) / int(pk.sum())
    assert hair_share == 0.0, (hair_share, per)


def test_prototype_groups_hair_midpoint_anchor():
    # Loop cycle, 2026-11-20 (2): QA's mirror of the split-time
    # midpoint anchor. Same measured values as the split fixture:
    # pale hair base [226,128,130] plus saturated magenta locks
    # [135,155,124], and a real pale strand at [181,134,128]
    # (sheet back view strand 01's median). Without the midpoint
    # the strand is nearer to grey footwear/topwear than to either
    # hair anchor and scores 0.0 hair; with it, the strand must
    # score 1.0 -- and a one-tone control must gain no midpoint.
    # (558 addendum, SUPERSEDED by the (560) guard: the
    # strand-pool proto cured the strand in the one-tone control
    # too -- but the guard now refuses that pool there, because
    # it sits ~45.5 from the only hair proto [226] vs ~22.2 from
    # topwear [160]: colour alone says it looks more like
    # topwear than hair. The control's 0.0 is restored, and the
    # control now proves BOTH that no midpoint appears without a
    # second tone AND that the guard refuses the pool there. The
    # midpoint remains the cure for shaded strands in this
    # geometry; on the real sheet back view the recorded
    # midpoint exists, so the guard passes there.)
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    pale = np.array([226., 128., 130.])
    pink = np.array([135., 155., 124.])
    strand_lab = np.array([181., 134., 128.])
    skin = np.array([205., 143., 138.])
    top = np.array([160., 128., 132.])
    leg = np.array([140., 128., 130.])
    foot = np.array([145., 128., 133.])

    def _view(with_pink):
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        rgb[:, :] = _rgb(top)
        layers = {}
        bh = np.zeros((H, W), dtype=bool)
        bh[0:120, 0:50] = True
        rgb[bh] = _rgb(pale)
        if with_pink:
            pk = np.zeros((H, W), dtype=bool)
            pk[0:30, 50:100] = True
            bh |= pk
            rgb[pk] = _rgb(pink)
        layers["back hair"] = bh
        fa = np.zeros((H, W), dtype=bool)
        fa[30:60, 50:100] = True
        rgb[fa] = _rgb(skin)
        layers["face"] = fa
        tw = np.zeros((H, W), dtype=bool)
        tw[60:200, 50:100] = True
        layers["topwear"] = tw
        lg = np.zeros((H, W), dtype=bool)
        lg[120:160, 0:50] = True
        rgb[lg] = _rgb(leg)
        layers["leg-l"] = lg
        ft = np.zeros((H, W), dtype=bool)
        ft[160:200, 0:50] = True
        rgb[ft] = _rgb(foot)
        layers["footwear-l"] = ft
        st = np.zeros((H, W), dtype=bool)
        st[100:130, 60:80] = True
        rgb[st] = _rgb(strand_lab)
        layers["Hair strand 01"] = st
        return {n: (m, rgb.copy()) for n, m in layers.items()}, st

    view, strand = _view(True)
    groups = qa._prototype_groups(view)
    hair_groups = [g for g in groups if "hair" in g["members"]]
    # Loop cycle, 2026-11-28 (558): the strand-pool hair proto
    # appends a fourth group -- the strand's own median
    # [181,134,128], > 2 Lab from the midpoint. The strand still
    # scores 1.0 hair (it did so via the midpoint before 558).
    assert len(hair_groups) == 4, groups
    assert any(np.allclose(g["proto"], strand_lab, atol=6.0)
               for g in hair_groups), [g["proto"] for g in hair_groups]
    mid = (pale + pink) / 2.0
    assert any(np.allclose(g["proto"], mid, atol=6.0)
               for g in hair_groups), [g["proto"] for g in hair_groups]
    per, unmatched = qa._family_shares(
        strand, view["Hair strand 01"][1], groups)
    total = int(strand.sum())
    hair_share = sum(c for g, (c, _s) in zip(groups, per)
                     if "hair" in g["members"]) / total
    assert hair_share == 1.0, (hair_share, per, unmatched)
    # control: one-tone pale hair gains no midpoint -- and (560)
    # the guard refuses the strand-pool proto there too: the
    # strand's own 600 px pool (floor 200) is [181,134,128],
    # ~45.5 from the only hair proto [226] vs ~22.2 from topwear
    # [160], so no strand-pool group appends and the strand
    # scores 0.0 hair again (the 558 cure is superseded by the
    # guard in this geometry). What the control proves is that no
    # midpoint group appears without a second tone, and that the
    # guard does not launder a pool colour alone places nearer
    # a non-hair family.
    view_plain, strand_plain = _view(False)
    groups_plain = qa._prototype_groups(view_plain)
    assert len([g for g in groups_plain
                if "hair" in g["members"]]) == 1, groups_plain
    assert not any(np.allclose(g["proto"], mid, atol=6.0)
                   for g in groups_plain
                   if "hair" in g["members"]), \
        [g["proto"] for g in groups_plain]
    per, _ = qa._family_shares(
        strand_plain, view_plain["Hair strand 01"][1], groups_plain)
    hair_share = sum(c for g, (c, _s) in zip(groups_plain, per)
                     if "hair" in g["members"]) / int(strand_plain.sum())
    assert hair_share == 0.0, (hair_share, per)


def test_prototype_groups_keeps_face_anchor_as_skin_proto():
    # Loop cycle, 2026-11-21 (3): QA mirror of the split-time
    # anchor fix. Measured full-body: the skin prototype modals
    # onto a dark arm tone 58 Lab from the face's own pale skin,
    # so the face cannot vote skin at all and QA flags it
    # "footwear-coloured" (32% cluster) although the plate IS the
    # face. The face IS skin: its median is the skin prototype,
    # whatever the pool (face + two mislabelled arms) modals onto.
    # Same measured Lab values as the split fixture.
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    skin = np.array([196., 149., 126.])
    arm_dark = np.array([140., 128., 130.])
    arm_dark2 = np.array([150., 130., 132.])
    leg = np.array([140., 128., 130.])
    foot = np.array([189., 127., 133.])
    top = np.array([235., 129., 128.])
    hair = np.array([74., 153., 125.])
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    layers = {}
    bh = np.zeros((H, W), dtype=bool)
    bh[0:40, 0:100] = True
    rgb[bh] = _rgb(hair)
    layers["back hair"] = bh
    fa = np.zeros((H, W), dtype=bool)
    fa[40:70, 25:75] = True
    rgb[fa] = _rgb(skin)
    layers["face"] = fa
    al = np.zeros((H, W), dtype=bool)
    al[70:130, 0:50] = True
    rgb[al] = _rgb(arm_dark)
    layers["arm-l"] = al
    ar = np.zeros((H, W), dtype=bool)
    ar[70:130, 50:100] = True
    rgb[ar] = _rgb(arm_dark2)
    layers["arm-r"] = ar
    lg = np.zeros((H, W), dtype=bool)
    lg[130:170, 0:50] = True
    rgb[lg] = _rgb(leg)
    layers["leg-l"] = lg
    ft = np.zeros((H, W), dtype=bool)
    ft[170:200, 0:50] = True
    rgb[ft] = _rgb(foot)
    layers["footwear-l"] = ft
    tw = np.zeros((H, W), dtype=bool)
    tw[130:200, 50:100] = True
    rgb[tw] = _rgb(top)
    layers["topwear"] = tw
    view = {n: (m, rgb.copy()) for n, m in layers.items()}
    # the poison is real: the pooled modal median of the skin pool
    # sits on an arm tone, > 42 Lab from the face
    from amvcharsplit.split import _lab as _split_lab
    skin_pool = np.concatenate([
        _split_lab(view["face"][1])[view["face"][0]],
        _split_lab(view["arm-l"][1])[view["arm-l"][0]],
        _split_lab(view["arm-r"][1])[view["arm-r"][0]]])
    pooled = qa._modal_median(skin_pool)
    assert float(np.sqrt(((pooled - skin) ** 2).sum())) > 42.0, pooled
    groups = qa._prototype_groups(view)
    by_member = {}
    for g in groups:
        for m in g["members"]:
            by_member[m] = g
    assert "skin" in by_member and "hair" in by_member
    assert np.allclose(by_member["skin"]["proto"], skin, atol=6.0), \
        by_member["skin"]["proto"]
    # hair deliberately keeps the pooled modal median, NOT the
    # top-40% anchor (measured full-body: the anchor as group proto
    # scores long back hair 97% leg). One tone here, so the modal is
    # the hair tone itself.
    hair_pool = qa._modal_median(
        _split_lab(view["back hair"][1])[view["back hair"][0]])
    assert np.allclose(by_member["hair"]["proto"], hair_pool, atol=6.0), \
        by_member["hair"]["proto"]
    per, unmatched = qa._family_shares(
        view["face"][0], view["face"][1], groups)
    skin_share = sum(c for g, (c, _s) in zip(groups, per)
                     if "skin" in g["members"]) / int(fa.sum())
    assert skin_share == 1.0, (skin_share, per, unmatched)


def test_prototype_groups_merge_uses_pooled_modal_when_confident():
    # Loop cycle, 2026-11-22 (27): the QA ruler merge must use the
    # colour each family is actually judged by -- the pooled modal
    # median -- not the hair top-40% anchor. Measured full-body
    # post-carve state: the hair top pool goes pink (locks re-homed
    # out of the face) so the anchor sits 23.8 Lab from the footwear
    # proto and the merge splits, condemning the hair's own grey
    # shadow as footwear; the pooled modal median never moves
    # ([134,128,136] before AND after). Fixture reproduces that
    # shape: pink top band (anchor pink, ~30 Lab from footwear grey)
    # over a grey majority pool (modal grey, ~7 Lab from footwear).
    # The hair/footwear merge must HOLD. Fails on HEAD (anchor rule).
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    pink = np.array([135., 155., 124.])
    grey_hair = np.array([134., 128., 136.])
    foot = np.array([127., 128., 135.])
    skin = np.array([205., 143., 138.])
    top = np.array([160., 128., 132.])
    leg = np.array([236., 127., 128.])
    topwear_c = np.array([236., 128., 128.])
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = _rgb(top)
    layers = {}
    bh = np.zeros((H, W), dtype=bool)
    bh[0:80, 0:40] = True
    rgb[bh] = _rgb(pink)
    grey = np.zeros((H, W), dtype=bool)
    grey[80:200, 0:40] = True
    bh |= grey
    rgb[grey] = _rgb(grey_hair)
    layers["back hair"] = bh
    fa = np.zeros((H, W), dtype=bool)
    fa[100:130, 50:100] = True
    rgb[fa] = _rgb(skin)
    layers["face"] = fa
    lg = np.zeros((H, W), dtype=bool)
    lg[80:100, 50:100] = True
    rgb[lg] = _rgb(leg)
    layers["leg-l"] = lg
    tw = np.zeros((H, W), dtype=bool)
    tw[130:160, 50:100] = True
    rgb[tw] = _rgb(topwear_c)
    layers["topwear"] = tw
    ft = np.zeros((H, W), dtype=bool)
    ft[160:200, 50:100] = True
    rgb[ft] = _rgb(foot)
    layers["footwear-l"] = ft
    view = {n: (m, rgb.copy()) for n, m in layers.items()}
    groups = qa._prototype_groups(view)
    assert any({"hair", "footwear"} <= set(g["members"]) for g in groups), \
        groups
    # skin stays separate: the merge is hair/footwear only
    assert not any({"hair", "skin"} <= set(g["members"])
                   for g in groups), groups


def test_prototype_groups_merge_falls_back_to_anchor_when_modal_diffuse():
    # Loop cycle, 2026-11-22 (27): the pooled modal is only trusted
    # when its dominant bin actually dominates the pool. Measured
    # sheet front view: the hair pool is 566 px with an 8% modal bin
    # (dark [54,130,128]), 2.5 Lab from the skin proto -- merging on
    # it hides real skin contamination inside hair layers (front
    # back-hair flags 88% -> 58% non-hair). The top-40% anchor stays
    # light grey [130,133,128], ~74 Lab from skin. Fixture
    # reproduces that shape: diffuse hair pool whose modal bin holds
    # 15% (< 20%) and sits ~3 Lab from the skin anchor, while the
    # top anchor sits ~74 Lab away. Hair/skin must NOT merge. Fails
    # on the ungated modal-merge variant (verified in-cycle).
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    light = np.array([130., 133., 128.])
    dark = np.array([54., 130., 128.])
    darkskin = np.array([56., 129., 129.])
    top = np.array([160., 128., 132.])
    topwear_c = np.array([236., 128., 128.])
    foot = np.array([153., 128., 133.])
    others = [np.array([90., 110., 140.]), np.array([110., 150., 110.]),
              np.array([150., 110., 150.]), np.array([170., 140., 110.]),
              np.array([200., 120., 150.])]
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = _rgb(top)
    layers = {}
    bh = np.zeros((H, W), dtype=bool)
    bh[0:40, 0:10] = True
    rgb[bh] = _rgb(light)
    dk = np.zeros((H, W), dtype=bool)
    dk[80:90, 0:50] = True
    bh |= dk
    rgb[dk] = _rgb(dark)
    for i, col in enumerate(others):
        reg = np.zeros((H, W), dtype=bool)
        reg[90 + 8 * i:98 + 8 * i, 0:50] = True
        bh |= reg
        rgb[reg] = _rgb(col)
    layers["back hair"] = bh
    fa = np.zeros((H, W), dtype=bool)
    fa[100:130, 50:100] = True
    rgb[fa] = _rgb(darkskin)
    layers["face"] = fa
    tw = np.zeros((H, W), dtype=bool)
    tw[130:160, 50:100] = True
    rgb[tw] = _rgb(topwear_c)
    layers["topwear"] = tw
    ft = np.zeros((H, W), dtype=bool)
    ft[160:200, 50:100] = True
    rgb[ft] = _rgb(foot)
    layers["footwear-l"] = ft
    view = {n: (m, rgb.copy()) for n, m in layers.items()}
    # the trap is real: the pooled hair modal sits ~3 Lab from skin
    from amvcharsplit.split import _lab
    hair_pool = _lab(view["back hair"][1])[view["back hair"][0]]
    hair_modal = qa._modal_median(hair_pool)
    assert float(np.sqrt(((hair_modal - darkskin) ** 2).sum())) < 12.0, \
        hair_modal
    groups = qa._prototype_groups(view)
    assert not any({"hair", "skin"} <= set(g["members"])
                   for g in groups), groups


def test_gate2_hair_cluster_in_footwear_exempted_as_sole():
    # Schoolgirl 2026-11-21: both brown loafers hold a 346/412 px
    # hair-coloured cluster (14-15% of the layer) -- the brown
    # leather sole at the bottom of each shoe, 324+ px below the
    # lowest hair pixel, touching no hair (source crop inspected:
    # the red overlay covers the loafers themselves, not hair).
    # The layer IS footwear; the ruler's colour-only assignment is
    # wrong, and no prototype fixes it (the sole sits 15 Lab from
    # the hair proto, 22+ from its own family's). A hair cluster
    # inside footwear is a SOLE when it is disconnected from all
    # hair, entirely below all hair, and reaches the footwear's
    # bottom edge: gate 2 then exempts it (warn, not fail).
    # Three refusals pin the geometry: a cluster mid-shoe, a
    # cluster overlapping hair's y-range, and the same cluster in
    # a leg layer all still fail.
    spec = _clean_spec()
    # bigger shoe, disjoint from the legs (legs end y 285) and
    # from footwear-r (starts x 118): dark upper + hair-brown sole.
    # The sole is 380px / 33% -- over BOTH gate-2 lines, like the
    # measured 346/412px, while the dark upper (760px) keeps the
    # layer's dominant colour footwear.
    spec["footwear-l"] = [(DARK, (20, 286, 115, 294)),
                          (HAIR, (20, 294, 115, 298))]
    res = qa.analyse(_make_result(spec))
    assert not any("footwear-l" in f and "hair-coloured" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    assert any("footwear-l" in w and "sole" in w
               for w in res["warnings"]), res["warnings"]
    assert res["verdict"] == "pass", res["fail_flags"]
    # refusal 1: the same brown block mid-shoe, dark leather below
    # it (cluster bottom 6px above the layer bottom) -- still fails
    spec = _clean_spec()
    spec["footwear-l"] = [(DARK, (20, 286, 115, 288)),
                          (HAIR, (20, 288, 115, 292)),
                          (DARK, (20, 292, 115, 298))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any("footwear-l contains" in f and "hair-coloured" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # refusal 2: the same cluster in a leg layer (exemption is
    # footwear-only) -- still fails
    spec = _clean_spec()
    spec["leg-l"] = [(GREY, (85, 250, 100, 270)),
                     (HAIR, (85, 270, 100, 285))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any("leg-l contains" in f and "hair-coloured" in f
               for f in res["fail_flags"]), res["fail_flags"]


def test_hair_cluster_is_sole_geometry():
    # Direct helper tests: the three conditions, each alone refusing.
    import numpy as np
    H, W = 100, 100
    hair = np.zeros((H, W), dtype=bool)
    hair[0:20, 0:100] = True  # hair bottom row 19
    layer = np.zeros((H, W), dtype=bool)
    layer[80:100, 0:100] = True  # footwear bottom row 99
    sole = np.zeros((H, W), dtype=bool)
    sole[95:100, 0:100] = True  # below hair, at the layer bottom
    assert qa._hair_cluster_is_sole(sole, layer, hair) is True
    # (a) touches hair when dilated: cluster just under the hair
    near = np.zeros((H, W), dtype=bool)
    near[20:25, 0:100] = True
    assert qa._hair_cluster_is_sole(near, layer, hair) is False
    # (b) overlapping hair's y-range: cluster top above hair bottom
    high = np.zeros((H, W), dtype=bool)
    high[10:100, 0:100] = True
    assert qa._hair_cluster_is_sole(high, layer, hair) is False
    # (c) mid-layer: cluster bottom 6px above the layer bottom
    mid = np.zeros((H, W), dtype=bool)
    mid[85:93, 0:100] = True
    assert qa._hair_cluster_is_sole(mid, layer, hair) is False
    # no hair at all: fail closed
    assert qa._hair_cluster_is_sole(sole, layer, None) is False
    assert qa._hair_cluster_is_sole(
        sole, layer, np.zeros((H, W), dtype=bool)) is False
    # (c) outline band: a 6px gap on a 140-row layer is the shoe's
    # dark outline below the sole (measured schoolgirl footwear-r:
    # 6px on 134 rows), inside max(5px, 5%); an 8px gap is not
    H2, W2 = 160, 100
    hair2 = np.zeros((H2, W2), dtype=bool)
    hair2[0:20, 0:100] = True
    layer2 = np.zeros((H2, W2), dtype=bool)
    layer2[0:140, 0:100] = True
    sole2 = np.zeros((H2, W2), dtype=bool)
    sole2[130:134, 0:100] = True  # bottom 133, layer bottom 139
    assert qa._hair_cluster_is_sole(sole2, layer2, hair2) is True
    sole3 = np.zeros((H2, W2), dtype=bool)
    sole3[128:132, 0:100] = True  # bottom 131, gap 8 > max(5, 7)
    assert qa._hair_cluster_is_sole(sole3, layer2, hair2) is False


def test_cluster_is_source_dark_ground():
    # Direct helper tests: the share line, its boundary, and the
    # fail-closed cases. Lab L is the OpenCV 0-255 scale, the
    # cycle-444 probe definition (dark = L < 110).
    import numpy as np
    H, W = 10, 10
    lab = np.zeros((H, W, 3), dtype=np.float32)
    lab[..., 0] = 200.0  # pale everywhere
    mask = np.zeros((H, W), dtype=bool)
    mask[0, 0:10] = True  # 10 px, one row for exact counting
    assert qa._cluster_is_source_dark_ground(mask, lab) is False
    lab[0, 0:10, 0] = 80.0  # all dark -> 1.00
    assert qa._cluster_is_source_dark_ground(mask, lab) is True
    lab[0, 0:6, 0] = 200.0  # 4/10 dark -> 0.40 (the repaint value)
    assert qa._cluster_is_source_dark_ground(mask, lab) is False
    lab[0, 0:4, 0] = 80.0  # 8/10 dark -> 0.80, the line itself
    assert qa._cluster_is_source_dark_ground(mask, lab) is True
    lab[0, 0:1, 0] = 200.0  # 7/10 dark -> 0.70
    assert qa._cluster_is_source_dark_ground(mask, lab) is False
    # fail closed: no source Lab, or an empty cluster
    assert qa._cluster_is_source_dark_ground(mask, None) is False
    assert qa._cluster_is_source_dark_ground(
        np.zeros((H, W), dtype=bool), lab) is False
    assert qa._cluster_is_source_dark_ground(None, lab) is False
    # fail closed: shape mismatch between mask and source Lab --
    # loop cycle 2026-11-26 (446): a view-sized source Lab
    # (376x1360) against a thumbnail-sized cluster mask (268x188)
    # raised IndexError in the boolean index; the helper must
    # refuse, not crash, so a future caller can never take the
    # sheet QA down with it.
    big_lab = np.full((20, 20, 3), 80.0, dtype=np.float32)
    small_lab = np.full((5, 5, 3), 80.0, dtype=np.float32)
    assert qa._cluster_is_source_dark_ground(mask, big_lab) is False
    assert qa._cluster_is_source_dark_ground(mask, small_lab) is False
    big_mask = np.zeros((20, 20), dtype=bool)
    big_mask[0, 0:10] = True
    assert qa._cluster_is_source_dark_ground(big_mask, lab) is False


def test_gate2_hair_cluster_in_footwear_exempted_as_ground_shadow():
    # Full-body 2026-11-26 (444): three footwear hair clusters
    # (278/177/551 px) sit on dark warm-grey SOURCE pixels (RGB
    # median [83, 79, 75]) -- the ground the shoes stand on,
    # written as hair because the grey votes hair under the
    # prototypes. A hair cluster inside footwear is GROUND SHADOW
    # when >= 80% of its pixels are source-dark (Lab L < 110):
    # gate 2 then exempts it (warn, not fail). The layout mirrors
    # the sole test's refusal-1 (hair block mid-shoe, dark leather
    # below it) so the SOLE exemption refuses and only the ground
    # exemption can clear it. Three refusals pin the rule: a pale
    # source, a half-dark source (0.50, the repaint value), and
    # the same dark-source cluster in a leg layer all still fail.
    spec = _clean_spec()
    spec["footwear-l"] = [(DARK, (20, 286, 115, 288)),
                          (HAIR, (20, 288, 115, 292)),
                          (DARK, (20, 292, 115, 298))]
    # the cluster rect in the original is dark ground (83, 79, 75)
    res = qa.analyse(_make_result(
        spec, source_draws=[((83, 79, 75), (20, 288, 115, 292))]))
    assert not any("footwear-l" in f and "hair-coloured" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    assert any("footwear-l" in w and "ground shadow" in w
               for w in res["warnings"]), res["warnings"]
    assert res["verdict"] == "pass", res["fail_flags"]
    # refusal 1: the same cluster on a pale source (191, 187, 177)
    # -- the pale-grey value -- still fails
    res = qa.analyse(_make_result(
        spec, source_draws=[((191, 187, 177), (20, 288, 115, 292))]))
    assert res["verdict"] == "fail"
    assert any("footwear-l contains" in f and "hair-coloured" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # refusal 2: half the cluster dark, half pale (0.50, below the
    # 0.80 line -- the repaint value) -- still fails
    res = qa.analyse(_make_result(
        spec, source_draws=[((83, 79, 75), (20, 288, 67, 292)),
                            ((191, 187, 177), (67, 288, 115, 292))]))
    assert res["verdict"] == "fail"
    assert any("footwear-l contains" in f and "hair-coloured" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # refusal 3: the same dark-source cluster in a leg layer
    # (exemption is footwear-only) -- still fails
    spec = _clean_spec()
    spec["leg-l"] = [(GREY, (85, 250, 100, 270)),
                     (HAIR, (85, 270, 100, 285))]
    res = qa.analyse(_make_result(
        spec, source_draws=[((83, 79, 75), (85, 270, 100, 285))]))
    assert res["verdict"] == "fail"
    assert any("leg-l contains" in f and "hair-coloured" in f
               for f in res["fail_flags"]), res["fail_flags"]


def test_gate2_cluster_unions_across_same_family_protos():
    # Loop cycle, 2026-11-21: the recorded-anchors fix fragments
    # ONE coherent sole across the hair protos. Measured on the
    # schoolgirl sim (recorded second [54,147,142], midpoint
    # [78.5,146,141]): the 412 px sole band splits into a 180 px
    # bottom fragment (exempted as a sole) and a 104 px top
    # fragment at y437-453 (3.6% -- over the 3% line, 33 px above
    # the layer bottom, so the sole exemption refuses it) -- a
    # FAIL flag on a piece of the shoe's own sole. Gate 2 judges
    # a connected region of one FAMILY, not one prototype: the
    # per-group split is an artifact of the anchors appending a
    # group per proto. The union of the fragments is the whole
    # sole, reaches the bottom edge, and must be exempted as one.
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    hair_main = np.array([103., 145., 140.])
    second = np.array([54., 147., 142.])
    mid = np.array([78.5, 146., 141.])
    foot = np.array([73., 131., 120.])
    skin = np.array([224., 136., 142.])
    leg = np.array([160., 128., 132.])

    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = _rgb(foot)
    layers = {}
    bh = np.zeros((H, W), dtype=bool)
    bh[0:60, 0:50] = True
    rgb[bh] = _rgb(hair_main)
    layers["back hair"] = bh
    fa = np.zeros((H, W), dtype=bool)
    fa[20:50, 50:100] = True
    rgb[fa] = _rgb(skin)
    layers["face"] = fa
    tw = np.zeros((H, W), dtype=bool)
    tw[60:160, 0:100] = True
    layers["topwear"] = tw
    ft = np.zeros((H, W), dtype=bool)
    ft[160:200, 0:50] = True
    rgb[ft] = _rgb(foot)
    # sole band, 26 wide x 10 tall at the shoe bottom: its top
    # 4 rows vote the recorded second proto, its bottom 6 rows
    # vote the recorded midpoint -- one coherent band, split
    # across two hair groups by exact Lab, as measured.
    sole_top = np.zeros((H, W), dtype=bool)
    sole_top[190:194, 12:38] = True
    rgb[sole_top] = _rgb(second)
    sole_bot = np.zeros((H, W), dtype=bool)
    sole_bot[194:200, 12:38] = True
    rgb[sole_bot] = _rgb(mid)
    layers["footwear-r"] = ft
    lg = np.zeros((H, W), dtype=bool)
    lg[160:200, 50:100] = True
    rgb[lg] = _rgb(leg)
    layers["leg-l"] = lg
    view = {n: (m, rgb.copy()) for n, m in layers.items()}

    # the union cluster is the whole 260 px sole, not the 104 px
    # top fragment alone
    groups = qa._prototype_groups(
        view, recorded_anchors=(second, mid))
    assert len([g for g in groups if "hair" in g["members"]]) == 3, groups
    clusters = qa._largest_group_clusters(
        view["footwear-r"][0], view["footwear-r"][1], groups)
    by_members = {frozenset(m): (c, s) for m, c, s in clusters}
    assert by_members[frozenset({"hair"})] == (260, 260 / 2000), clusters

    fails, warns = qa._strict_gates(
        view, facing="back", recorded_anchors=(second, mid))
    assert not any("footwear-r contains" in f for f in fails), fails
    assert any("footwear-r" in w and "sole" in w and "260px" in w
               for w in warns), warns
    assert fails == [], fails


def _gate2_view():
    # Shared palette + view skeleton for the gate-2 tests below:
    # one hair tone, distinct skin / topwear / footwear / leg tones,
    # so each family derives exactly one prototype group (a second
    # hair proto, if derived, shares the {"hair"} members and does
    # not change the family-set unions). Returns (view, rgb, _rgb).
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    labs = {
        "hair": np.array([103., 145., 140.]),
        "skin": np.array([224., 136., 142.]),
        "topwear": np.array([238., 127., 128.]),
        "foot": np.array([73., 131., 120.]),
        "leg": np.array([160., 128., 132.]),
    }
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = _rgb(labs["foot"])
    layers = {}
    bh = np.zeros((H, W), dtype=bool)
    bh[0:60, 0:50] = True
    rgb[bh] = _rgb(labs["hair"])
    layers["back hair"] = bh
    fa = np.zeros((H, W), dtype=bool)
    fa[20:50, 50:100] = True
    rgb[fa] = _rgb(labs["skin"])
    layers["face"] = fa
    lg = np.zeros((H, W), dtype=bool)
    lg[160:200, 50:100] = True
    rgb[lg] = _rgb(labs["leg"])
    layers["leg-l"] = lg
    view = {n: (m, rgb.copy()) for n, m in layers.items()}
    return view, rgb, _rgb, labs


def test_gate2_reports_every_above_threshold_component():
    # Loop cycle, 2026-11-21: gate 2 reported only the LARGEST
    # component per family-set, so a second real blob in the same
    # layer stayed unreported -- measured full-body topwear's
    # 1,167 px second lock (and 1,988 px second face blob) hiding
    # behind the largest. Every above-threshold component is a
    # defect on its own; gate 2 reports each one.
    import numpy as np

    view, rgb, _rgb, labs = _gate2_view()
    tw = np.zeros((200, 100), dtype=bool)
    tw[60:160, 0:100] = True
    rgb[tw] = _rgb(labs["topwear"])
    # two separate hair locks in the dress, 400 px + 350 px --
    # both over the 300 px pixel line, neither touching the other
    lock1 = np.zeros((200, 100), dtype=bool)
    lock1[70:90, 10:30] = True
    rgb[lock1] = _rgb(labs["hair"])
    lock2 = np.zeros((200, 100), dtype=bool)
    lock2[100:117, 60:80] = True  # 17*20 = 340 px, also > 300
    rgb[lock2] = _rgb(labs["hair"])
    tw = tw & ~lock1 & ~lock2
    view["topwear"] = (tw | lock1 | lock2, rgb.copy())
    # footwear-r layer (needed so the footwear family exists)
    ft = np.zeros((200, 100), dtype=bool)
    ft[160:200, 0:50] = True
    rgb[ft] = _rgb(labs["foot"])
    view["footwear-r"] = (ft, rgb.copy())

    fails, _warns = qa._strict_gates(view, facing="back")
    hair_flags = [f for f in fails
                  if f.startswith("topwear contains hair-coloured")]
    assert len(hair_flags) == 2, fails
    assert any("400px" in f for f in hair_flags), fails
    assert any("340px" in f for f in hair_flags), fails


def test_gate2_identical_blobs_are_distinguished():
    # Loop cycle, 2026-11-21: reporting every component exposed
    # that two same-size blobs in one layer print as one
    # duplicated flag line -- full-body topwear holds TWO 353 px
    # hair locks, and the re-score diff read 38 against a
    # 39-flag list. The 2nd+ identical flag gains a (2nd)/(3rd)
    # suffix so the report (and any set-diff of it) counts both.
    import numpy as np

    view, rgb, _rgb, labs = _gate2_view()
    tw = np.zeros((200, 100), dtype=bool)
    tw[60:160, 0:100] = True
    rgb[tw] = _rgb(labs["topwear"])
    lock1 = np.zeros((200, 100), dtype=bool)
    lock1[70:87, 10:30] = True  # 17 rows x 20 cols = 340 px
    rgb[lock1] = _rgb(labs["hair"])
    lock2 = np.zeros((200, 100), dtype=bool)
    lock2[100:117, 60:80] = True  # also 17*20 = 340 px
    rgb[lock2] = _rgb(labs["hair"])
    tw = tw & ~lock1 & ~lock2
    view["topwear"] = (tw | lock1 | lock2, rgb.copy())
    ft = np.zeros((200, 100), dtype=bool)
    ft[160:200, 0:50] = True
    rgb[ft] = _rgb(labs["foot"])
    view["footwear-r"] = (ft, rgb.copy())

    fails, _warns = qa._strict_gates(view, facing="back")
    hair_flags = [f for f in fails
                  if f.startswith("topwear contains hair-coloured")]
    assert len(hair_flags) == 2, fails
    assert len(set(hair_flags)) == 2, fails
    assert any(f.endswith(" (2nd)") for f in hair_flags), fails


def test_gate2_share_line_has_pixel_floor():
    # Loop cycle, 2026-11-21: the share line (3% of the layer) has
    # no absolute floor, so a 2-47 px fringe speck on a tiny layer
    # flags as contamination -- measured 29 such flags on the
    # sheet views (3-88 px clusters, all reassembly artifacts: the
    # per-view control shows the sheet front topwear holds 28
    # hair px where the per-view holds 14,729). The share line
    # only fires for clusters >= 100 px (calibrated gap: largest
    # suppressed speckle 88 px, smallest admitted real second
    # blob 117 px across the four measured outputs); the pixel
    # line (> 300 px) is unchanged and needs no floor.
    import numpy as np

    view, rgb, _rgb, labs = _gate2_view()
    # footwear-r: 50 x 40 = 2,000 px; a 20 px hair speck at the
    # top of the shoe is 1% -- under BOTH lines, never flagged.
    # The floor case needs share > 3% at < 100 px: use a small
    # layer instead -- a 100 px eyewhite-style layer is not a
    # structural layer, so put the speck in a small footwear
    # sliver: footwear-l 10 x 20 = 200 px with a 20 px hair
    # cluster = 10% share, 20 px -- flagged today, floored out.
    ft = np.zeros((200, 100), dtype=bool)
    ft[160:200, 0:50] = True
    rgb[ft] = _rgb(labs["foot"])
    speck = np.zeros((200, 100), dtype=bool)
    speck[160:162, 10:20] = True  # 20 px hair speck, top of shoe
    rgb[speck] = _rgb(labs["hair"])
    view["footwear-r"] = (ft | speck, rgb.copy())
    ftl = np.zeros((200, 100), dtype=bool)
    ftl[160:180, 50:60] = True  # 200 px sliver
    rgb[ftl] = _rgb(labs["foot"])
    speck2 = np.zeros((200, 100), dtype=bool)
    speck2[160:162, 50:60] = True  # 20 px = 10% of the sliver
    rgb[speck2] = _rgb(labs["hair"])
    view["footwear-l"] = (ftl | speck2, rgb.copy())
    # and a 120 px cluster at 10% on a 1,200 px layer: over the
    # floor, must still flag
    tw = np.zeros((200, 100), dtype=bool)
    tw[60:72, 0:100] = True  # 1,200 px
    rgb[tw] = _rgb(labs["topwear"])
    blob = np.zeros((200, 100), dtype=bool)
    blob[60:66, 0:20] = True  # 120 px hair blob, 10% of topwear
    rgb[blob] = _rgb(labs["hair"])
    view["topwear"] = (tw | blob, rgb.copy())

    fails, _warns = qa._strict_gates(view, facing="back")
    assert not any("footwear-l contains hair" in f for f in fails), fails
    assert not any("footwear-r contains hair" in f for f in fails), fails
    assert any("topwear contains hair-coloured cluster (120px, 10%"
               in f for f in fails), fails


def test_gate2_second_sole_exempted_per_component():
    # Loop cycle, 2026-11-21: the sole exemption was tested only
    # on the LARGEST hair component of a footwear layer, so a
    # sole that is NOT the largest was never examined -- a
    # mid-shoe lock (largest) flagged while the sole beside it
    # went unreported instead of warned. Each component is now
    # judged on its own mask: sole warned, lock failed.
    import numpy as np

    view, rgb, _rgb, labs = _gate2_view()
    ft = np.zeros((200, 100), dtype=bool)
    ft[160:200, 0:50] = True
    rgb[ft] = _rgb(labs["foot"])
    # mid-shoe lock: 400 px, rows 165-172, well above the bottom
    lock = np.zeros((200, 100), dtype=bool)
    lock[165:173, 5:55] = True  # 8*50 = 400 px
    rgb[lock] = _rgb(labs["hair"])
    # sole band: 350 px at the shoe bottom, below all hair,
    # disconnected from hair and from the lock
    sole = np.zeros((200, 100), dtype=bool)
    sole[193:200, 5:55] = True  # 7*50 = 350 px
    rgb[sole] = _rgb(labs["hair"])
    view["footwear-r"] = (ft | lock | sole, rgb.copy())
    tw = np.zeros((200, 100), dtype=bool)
    tw[60:160, 0:100] = True
    rgb[tw] = _rgb(labs["topwear"])
    view["topwear"] = (tw, rgb.copy())

    fails, warns = qa._strict_gates(view, facing="back")
    lock_flags = [f for f in fails
                  if f.startswith("footwear-r contains hair-coloured")]
    assert len(lock_flags) == 1 and "400px" in lock_flags[0], fails
    assert any("footwear-r" in w and "sole" in w and "350px" in w
               for w in warns), warns


def test_recorded_hair_anchors_parsing():
    # Loop cycle, 2026-11-21: the split records the two-tone hair
    # anchors it derived from the SOURCE image in the manifest
    # provenance ("hair anchors", JSON {"version": 1, "second":
    # [L,a,b] | null, "midpoint": [L,a,b] | null}), because QA's
    # own derivation from the WRITTEN layers can miss them (sheet
    # back view: 609 written vs 1,924 source saturated pixels).
    # Any malformed, version-mismatched, or absent record falls
    # back to the current derivation -- existing outputs without
    # the record are unaffected.
    rec = {"version": 1, "second": [135, 155, 124],
           "midpoint": [180.5, 141.5, 127]}
    man = {"provenance": {"hair anchors": json.dumps(rec)}}
    second, mid, light = qa._recorded_hair_anchors(man)
    assert second is not None and list(second) == [135, 155, 124]
    assert mid is not None and list(mid) == [180.5, 141.5, 127]
    assert light is None, "a pre-light record carries no light anchor"
    # a record WITH the light key returns all three (loop cycle,
    # 2026-11-22 (32)); the version stays 1, so old records keep
    # working -- the key is optional, not a format break
    rec["light"] = [153, 147, 126]
    man = {"provenance": {"hair anchors": json.dumps(rec)}}
    second, mid, light = qa._recorded_hair_anchors(man)
    assert light is not None and list(light) == [153, 147, 126]
    # a light-only record is usable on its own
    man = {"provenance": {"hair anchors": json.dumps(
        {"version": 1, "second": None, "midpoint": None,
         "light": [153, 147, 126]})}}
    second, mid, light = qa._recorded_hair_anchors(man)
    assert second is None and mid is None and light is not None
    # split found no second tone: explicit nulls mean "no anchors"
    man = {"provenance": {"hair anchors": json.dumps(
        {"version": 1, "second": None, "midpoint": None})}}
    assert qa._recorded_hair_anchors(man) == (None, None, None)
    # second without a midpoint is still usable on its own
    man = {"provenance": {"hair anchors": json.dumps(
        {"version": 1, "second": [135, 155, 124], "midpoint": None})}}
    second, mid, light = qa._recorded_hair_anchors(man)
    assert second is not None and mid is None
    # everything else falls back to (None, None, None)
    assert qa._recorded_hair_anchors({}) == (None, None, None)
    assert qa._recorded_hair_anchors({"provenance": {}}) \
        == (None, None, None)
    assert qa._recorded_hair_anchors(
        {"provenance": {"hair anchors": "not json"}}) == (None, None, None)
    assert qa._recorded_hair_anchors(
        {"provenance": {"hair anchors": json.dumps({"version": 2,
         "second": [135, 155, 124], "midpoint": [180, 141, 127]})}}) \
        == (None, None, None)
    assert qa._recorded_hair_anchors(
        {"provenance": {"hair anchors": json.dumps(
            {"version": 1, "second": [135, 155]})}}) == (None, None, None)
    assert qa._recorded_hair_anchors(
        {"provenance": {"hair anchors": json.dumps(
            {"version": 1, "second": ["a", "b", "c"]})}}) \
        == (None, None, None)


def test_prototype_groups_recorded_hair_anchors():
    # Loop cycle, 2026-11-21: the sheet back view's real defect.
    # The written layers hold only 200 saturated pink pixels in the
    # head band -- below QA's 1,000 px floor, so QA derives NO
    # second hair prototype and the real shaded-pink strand at
    # [181,134,128] scores 0.0 hair (nearest grey family). The
    # split's SOURCE pool clears the floor, so its recorded anchors
    # (second [135,155,124], midpoint [180.5,141.5,127]) must make
    # the same strand score 1.0 hair -- and a view whose split
    # recorded nulls must gain no RECORDED group. (558 addendum:
    # the strand-pool proto now also cures the strand with no
    # record at all -- the 0.0 score this test documented is
    # superseded for strands at/above the 200 px floor. (560:
    # SUPERSEDED in turn by the G1 guard -- the guard refuses
    # that pool here, because it sits ~45.5 from the only hair
    # proto [226] vs ~22.2 from topwear [160]: colour alone says
    # it looks more like topwear than hair. The 0.0 score is
    # restored for the no-record case; the recorded-anchor
    # mechanism is again the cure, and the strand-pool cure
    # applies where the pool sits nearer hair -- the measured
    # stored outputs (7.0-18.7 from a hair proto) all pass.)
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    pale = np.array([226., 128., 130.])
    pink = np.array([135., 155., 124.])
    strand_lab = np.array([181., 134., 128.])
    skin = np.array([205., 143., 138.])
    top = np.array([160., 128., 132.])
    leg = np.array([140., 128., 130.])
    foot = np.array([145., 128., 133.])

    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = _rgb(top)
    layers = {}
    bh = np.zeros((H, W), dtype=bool)
    bh[0:120, 0:50] = True
    rgb[bh] = _rgb(pale)
    pk = np.zeros((H, W), dtype=bool)
    pk[0:10, 50:70] = True  # 200 px: below the 1,000 px floor
    bh |= pk
    rgb[pk] = _rgb(pink)
    layers["back hair"] = bh
    fa = np.zeros((H, W), dtype=bool)
    fa[30:60, 50:100] = True
    rgb[fa] = _rgb(skin)
    layers["face"] = fa
    tw = np.zeros((H, W), dtype=bool)
    tw[60:200, 50:100] = True
    layers["topwear"] = tw
    lg = np.zeros((H, W), dtype=bool)
    lg[120:160, 0:50] = True
    rgb[lg] = _rgb(leg)
    layers["leg-l"] = lg
    ft = np.zeros((H, W), dtype=bool)
    ft[160:200, 0:50] = True
    rgb[ft] = _rgb(foot)
    layers["footwear-l"] = ft
    st = np.zeros((H, W), dtype=bool)
    st[100:130, 60:80] = True
    rgb[st] = _rgb(strand_lab)
    layers["Hair strand 01"] = st
    view = {n: (m, rgb.copy()) for n, m in layers.items()}

    # no recorded anchors: QA derives none (200 < 1,000 px) --
    # and (560) the guard refuses the strand-pool proto too (the
    # 600 px pool is [181,134,128], ~45.5 from hair [226] vs
    # ~22.2 from topwear [160]), so the strand scores 0.0 hair
    # again: the 558 cure is superseded by the guard in this
    # geometry. The recorded-anchor mechanism is again the cure
    # for shaded strands here.
    groups = qa._prototype_groups(view)
    assert len([g for g in groups if "hair" in g["members"]]) == 1, \
        groups
    per, _ = qa._family_shares(st, view["Hair strand 01"][1], groups)
    hair_share = sum(c for g, (c, _s) in zip(groups, per)
                     if "hair" in g["members"]) / int(st.sum())
    assert hair_share == 0.0, (hair_share, per)
    # recorded nulls (split found no second tone) change nothing
    # relative to the no-record case -- no strand-pool group
    # either (560, guard refuses), so the count is 1, not 2
    groups_null = qa._prototype_groups(view, recorded_anchors=(None, None))
    assert len([g for g in groups_null
                if "hair" in g["members"]]) == 1, groups_null
    # recorded anchors cure it: strand scores 1.0 hair
    mid = (pale + pink) / 2.0
    groups_rec = qa._prototype_groups(
        view, recorded_anchors=(pink, mid))
    hair_groups = [g for g in groups_rec if "hair" in g["members"]]
    # (558) four groups now: pale + pink + midpoint + the
    # strand-pool proto ([181,134,128]).
    assert len(hair_groups) == 4, groups_rec
    assert any(np.allclose(g["proto"], pink, atol=6.0)
               for g in hair_groups), [g["proto"] for g in hair_groups]
    assert any(np.allclose(g["proto"], mid, atol=6.0)
               for g in hair_groups), [g["proto"] for g in hair_groups]
    per, _ = qa._family_shares(st, view["Hair strand 01"][1], groups_rec)
    hair_share = sum(c for g, (c, _s) in zip(groups_rec, per)
                     if "hair" in g["members"]) / int(st.sum())
    assert hair_share == 1.0, (hair_share, per)


def test_prototype_groups_tiny_hair_pool_drops_derived_proto():
    # Loop cycle, 2026-11-23 (38): the turnaround back view's defect.
    # A 107 px front-hair layer (fallback carve) set the pooled modal
    # median to the pale [205,146,145] -- 68 Lab from the recorded
    # anchors ([103,177,158] / [138.5,155.5,156]) -- and captured the
    # whole 329 px arm-l plus 409 face pixels as hair. The top-40%
    # anchor never fired (0 px in the top pool), so the failure is the
    # modal median of a tiny pool, not the anchor. With recorded
    # anchors present, a hair pool under HAIR_PROTO_MIN_POOL_PX (500)
    # must NOT define a hair group: the recorded anchors alone score
    # hair, the arm goes back to unmatched, and the derived pale group
    # is gone. A pool at/above the floor keeps its derived group.
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    pale = np.array([205., 146., 145.])
    second = np.array([103., 177., 158.])
    mid = np.array([138.5, 155.5, 156.])
    skin = np.array([75., 143., 143.])
    topwear = np.array([55., 143., 142.])

    def _build(hair_px_target):
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        rgb[:, :] = _rgb(topwear)
        layers = {}
        fh = np.zeros((H, W), dtype=bool)
        # hair block in the head band, exactly hair_px_target px
        rows = hair_px_target // 20
        fh[0:rows, 0:20] = True
        fh[rows:rows + 1, 0:(hair_px_target - rows * 20)] = True
        assert int(fh.sum()) == hair_px_target, int(fh.sum())
        rgb[fh] = _rgb(pale)
        layers["front hair"] = fh
        arm = np.zeros((H, W), dtype=bool)
        arm[100:117, 0:19] = True
        arm[117:118, 0:6] = True
        assert int(arm.sum()) == 329, int(arm.sum())
        rgb[arm] = _rgb(pale)
        layers["arm-l"] = arm
        fa = np.zeros((H, W), dtype=bool)
        fa[30:60, 50:100] = True
        rgb[fa] = _rgb(skin)
        layers["face"] = fa
        tw = np.zeros((H, W), dtype=bool)
        tw[60:200, 50:100] = True
        layers["topwear"] = tw
        return {n: (m, rgb.copy()) for n, m in layers.items()}, arm

    def _hair_share(view, groups, mask, rgb):
        per, un = qa._family_shares(mask, rgb, groups)
        tot = int(mask.sum())
        hair = sum(c for g, (c, _s) in zip(groups, per)
                   if "hair" in g["members"])
        return hair / tot, un

    # (a) no recorded anchors: the defect reproduces -- one derived
    # pale hair group, and the pale arm scores 1.0 hair
    view, arm = _build(107)
    groups = qa._prototype_groups(view)
    hair_groups = [g for g in groups if "hair" in g["members"]]
    assert len(hair_groups) == 1, groups
    assert np.allclose(hair_groups[0]["proto"], pale, atol=6.0), \
        [g["proto"] for g in hair_groups]
    share, _un = _hair_share(view, groups, arm, view["arm-l"][1])
    assert share == 1.0, (share, groups)
    # (b) recorded anchors present: the derived pale group is gone,
    # only the two recorded hair groups remain, and the arm scores
    # 0.0 hair (329 px unmatched, as in the ORIG turnaround back)
    groups_rec = qa._prototype_groups(view, recorded_anchors=(second, mid))
    hair_groups = [g for g in groups_rec if "hair" in g["members"]]
    assert len(hair_groups) == 2, groups_rec
    assert any(np.allclose(g["proto"], second, atol=6.0)
               for g in hair_groups), [g["proto"] for g in hair_groups]
    assert any(np.allclose(g["proto"], mid, atol=6.0)
               for g in hair_groups), [g["proto"] for g in hair_groups]
    assert not any(float(np.sqrt(((g["proto"] - pale) ** 2).sum())) < 20.0
                   for g in hair_groups), [g["proto"] for g in hair_groups]
    share, un = _hair_share(view, groups_rec, arm, view["arm-l"][1])
    assert share == 0.0 and un == 329, (share, un, groups_rec)
    # recorded nulls change nothing: the derived group stays
    groups_null = qa._prototype_groups(view, recorded_anchors=(None, None))
    hair_groups = [g for g in groups_null if "hair" in g["members"]]
    assert len(hair_groups) == 1, groups_null
    # (c) control: a 600 px pool (>= 500 floor) keeps its derived
    # group alongside the recorded anchors, and the arm still votes hair
    view_big, arm_big = _build(600)
    groups_big = qa._prototype_groups(view_big,
                                      recorded_anchors=(second, mid))
    hair_groups = [g for g in groups_big if "hair" in g["members"]]
    assert len(hair_groups) == 3, groups_big
    assert any(np.allclose(g["proto"], pale, atol=6.0)
               for g in hair_groups), [g["proto"] for g in hair_groups]
    share, _un = _hair_share(view_big, groups_big, arm_big,
                             view_big["arm-l"][1])
    assert share == 1.0, (share, groups_big)


def test_prototype_groups_recorded_anchor_dedupes_derived():
    # A recorded anchor that duplicates one QA already derived is
    # appended once, not twice: the front view already fires the
    # second prototype from its written layers, so its recorded
    # copy must not inflate the group list.
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    pale = np.array([226., 128., 130.])
    pink = np.array([135., 155., 124.])
    skin = np.array([205., 143., 138.])
    top = np.array([160., 128., 132.])
    leg = np.array([140., 128., 130.])
    foot = np.array([145., 128., 133.])
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = _rgb(top)
    layers = {}
    bh = np.zeros((H, W), dtype=bool)
    bh[0:120, 0:50] = True
    rgb[bh] = _rgb(pale)
    pk = np.zeros((H, W), dtype=bool)
    pk[0:30, 50:100] = True  # 1,500 px: derivation fires on its own
    bh |= pk
    rgb[pk] = _rgb(pink)
    layers["back hair"] = bh
    fa = np.zeros((H, W), dtype=bool)
    fa[30:60, 50:100] = True
    rgb[fa] = _rgb(skin)
    layers["face"] = fa
    tw = np.zeros((H, W), dtype=bool)
    tw[60:200, 50:100] = True
    layers["topwear"] = tw
    lg = np.zeros((H, W), dtype=bool)
    lg[120:160, 0:50] = True
    rgb[lg] = _rgb(leg)
    layers["leg-l"] = lg
    ft = np.zeros((H, W), dtype=bool)
    ft[160:200, 0:50] = True
    rgb[ft] = _rgb(foot)
    layers["footwear-l"] = ft
    view = {n: (m, rgb.copy()) for n, m in layers.items()}
    groups = qa._prototype_groups(view)
    assert len([g for g in groups if "hair" in g["members"]]) == 3, \
        groups
    derived_second = [g["proto"] for g in groups
                      if "hair" in g["members"]
                      and np.allclose(g["proto"], pink, atol=6.0)][0]
    derived_mid = [g["proto"] for g in groups
                   if "hair" in g["members"]
                   and np.allclose(g["proto"], (pale + pink) / 2.0,
                                   atol=6.0)][0]
    groups_rec = qa._prototype_groups(
        view, recorded_anchors=(derived_second, derived_mid))
    assert len([g for g in groups_rec
                if "hair" in g["members"]]) == 3, groups_rec


def test_analyse_recorded_hair_anchors_cures_strand():
    # End to end: the same back-view defect pattern as a result
    # dir. Without the manifest record the pink patch in back hair
    # fails gate 2 -- and (560) the strand fails too: the guard
    # refuses the strand-pool proto in this geometry (pool
    # [181,134,128] ~45.5 from hair [226] vs ~22.2 from topwear
    # [160]), so the 558 cure ("the strand is cured by the
    # strand-pool proto even without the record") no longer holds
    # here. The first half now fails on the strand flag AND the
    # back-hair flag; with the split's recorded anchors the whole
    # result PASSES. The guard restores this test's original
    # discrimination: records are what cure the strand here.
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    pale = np.array([226., 128., 130.])
    pink = np.array([135., 155., 124.])
    strand_lab = np.array([181., 134., 128.])
    skin = np.array([205., 143., 138.])
    top = np.array([160., 128., 132.])
    leg = np.array([140., 128., 130.])
    foot = np.array([145., 128., 133.])
    IRIS = (120, 70, 40, 255)
    spec = {
        "back hair": [(_rgb(pale) + (255,), (0, 0, 50, 110)),
                      (_rgb(pink) + (255,), (50, 0, 70, 10))],
        "face": [(_rgb(skin) + (255,), (55, 30, 95, 60))],
        "topwear": [(_rgb(top) + (255,), (50, 60, 100, 95))],
        "arm-l": [(_rgb(skin) + (255,), (0, 130, 20, 180))],
        "arm-r": [(_rgb(skin) + (255,), (80, 130, 100, 180))],
        "leg-l": [(_rgb(leg) + (255,), (25, 130, 45, 180))],
        "leg-r": [(_rgb(leg) + (255,), (55, 130, 75, 180))],
        "footwear-l": [(_rgb(foot) + (255,), (25, 180, 45, 200))],
        "footwear-r": [(_rgb(foot) + (255,), (55, 180, 75, 200))],
        "Hair strand 01": [(_rgb(strand_lab) + (255,),
                            (60, 100, 80, 120))],
        "iris-l": [(IRIS, (60, 40, 70, 50))],
        "iris-r": [(IRIS, (80, 40, 90, 50))],
    }
    # gate 8: this fixture's eye stack/neck are absent by design
    # (it tests hair anchors), so record the honest absences
    tmp = _make_result(spec, warnings=[
        f"{p}-{s}: covered by hair, not separable"
        for p in ("eyewhite", "eyebrow", "eyelash")
        for s in ("l", "r")] + ["neck: occluded, recorded absence"])
    res = qa.analyse(tmp)
    # (560) the guard refuses the strand-pool proto without the
    # manifest record (pool ~45.5 from hair vs ~22.2 from
    # topwear), so the first half now fails on the strand flag
    # too -- the 558 "strand flag is gone" reading is superseded.
    # The recorded anchors still turn the whole result PASS below.
    assert res["verdict"] == "fail", res["fail_flags"]
    assert any("Hair strand 01" in f for f in res["fail_flags"]), \
        res["fail_flags"]
    assert any("back hair contains" in f for f in res["fail_flags"]), \
        res["fail_flags"]
    # the split's record: same anchors it derived from the source
    with open(os.path.join(tmp, "manifest.json")) as f:
        man = json.load(f)
    man["provenance"] = {"hair anchors": json.dumps(
        {"version": 1, "second": [135, 155, 124],
         "midpoint": [180.5, 141.5, 127]})}
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(man, f)
    res = qa.analyse(tmp)
    assert res["verdict"] == "pass", res["fail_flags"]
    assert res["fail_flags"] == [], res["fail_flags"]


def test_prototype_groups_top_heavy_footwear_pool_is_hair():
    # Fix loop 2026-11-26 (418): the stored cycle-403 sheet back
    # view -- the two long locks were claimed as footwear-l, so
    # the footwear pool's modal IS the lock brown and the locks
    # vote footwear: a circular prototype. The pool is 96.9%
    # above the figure's top-40% cut, which boots never are, so
    # the footwear family drops out of the derivation and the
    # locks vote hair instead. The control moves the same locks
    # to the feet: the position condition fails, the footwear
    # group survives, and the locks keep voting footwear (the
    # circularity is real there -- at the feet they could be
    # boots, colour-wise -- so the guard correctly does not
    # fire). Colours are OpenCV Lab 0-255, as in the two-tone
    # tests: hair pale [226,128,130], boot green (30,110,30) RGB
    # as [105,82,167], leg grey [140,128,130], skin [205,143,138],
    # topwear [180,128,132].
    import cv2
    import numpy as np

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])

    H, W = 200, 100
    hair = np.array([226., 128., 130.])
    foot = np.array([105., 82., 167.])
    leg = np.array([140., 128., 130.])
    skin = np.array([205., 143., 138.])
    top = np.array([180., 128., 132.])

    def _view(locks_top):
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        rgb[:, :] = _rgb(top)
        layers = {}
        bh = np.zeros((H, W), dtype=bool)
        bh[0:80, 0:50] = True
        rgb[bh] = _rgb(hair)
        layers["back hair"] = bh
        lk = np.zeros((H, W), dtype=bool)
        if locks_top:
            lk[0:40, 50:100] = True
        else:
            lk[140:180, 50:100] = True
        rgb[lk] = _rgb(hair)
        layers["footwear-l"] = lk
        bt = np.zeros((H, W), dtype=bool)
        bt[180:200, 50:70] = True
        rgb[bt] = _rgb(foot)
        layers["footwear-r"] = bt
        lg = np.zeros((H, W), dtype=bool)
        lg[120:200, 0:50] = True
        rgb[lg] = _rgb(leg)
        layers["leg-l"] = lg
        tw = np.zeros((H, W), dtype=bool)
        tw[80:140, 50:100] = True
        rgb[tw] = _rgb(top)
        layers["topwear"] = tw
        fa = np.zeros((H, W), dtype=bool)
        fa[40:70, 50:100] = True
        rgb[fa] = _rgb(skin)
        layers["face"] = fa
        return {n: (m, rgb.copy()) for n, m in layers.items()}, lk

    # locks at the top: no footwear group at all, locks vote hair
    view, lk = _view(True)
    groups = qa._prototype_groups(view)
    assert not any("footwear" in g["members"] for g in groups), groups
    per, unmatched = qa._family_shares(lk, view["footwear-l"][1], groups)
    hair_share = sum(c for g, (c, _s) in zip(groups, per)
                     if "hair" in g["members"]) / int(lk.sum())
    assert hair_share == 1.0, (hair_share, per, unmatched)
    # and the genuine boot keeps its verdict: its dominant is
    # unmatched (green is >42 Lab from every remaining group),
    # so the dominant rule keeps it -- no group, no false drop
    from amvcharsplit.split import _dominant_family_verdict, _lab
    bt = view["footwear-r"][0]
    keep, dg, _share = _dominant_family_verdict(
        _lab(view["footwear-r"][1]), bt, groups, "footwear")
    assert keep and dg is None, (keep, dg)
    # control: the same locks at the feet -- the footwear group
    # survives and the locks vote footwear, not hair
    view_low, lk_low = _view(False)
    groups_low = qa._prototype_groups(view_low)
    assert any("footwear" in g["members"] for g in groups_low), \
        groups_low
    per, _ = qa._family_shares(lk_low, view_low["footwear-l"][1],
                               groups_low)
    foot_share = sum(c for g, (c, _s) in zip(groups_low, per)
                     if "footwear" in g["members"]) / int(lk_low.sum())
    assert foot_share == 1.0, (foot_share, per)


def test_omission_gate_face_without_eye_stack_fails():
    # Audit A5 / stored pattern: sheet front shipped iris layers
    # with no face/eyewhites/brows and schoolgirl a face with no
    # eyewhites -- warning-level only, so dropping parts improved
    # the score. Gate 8 FAILs each missing contract part.
    spec = _clean_spec()
    for nm in ("eyewhite-l", "eyewhite-r", "eyebrow-r",
               "iris-l (full circle)", "iris-r (full circle)"):
        del spec[nm]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    for part in ("iris-l", "iris-r", "eyewhite-l", "eyewhite-r",
                 "eyebrow-r"):
        assert any(f.startswith(f"{part} missing")
                   and "omission gate" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    # present brow-l / lashes are not flagged
    assert not any(f.startswith(("eyebrow-l missing",
                                 "eyelash-l missing"))
                   for f in res["fail_flags"])
    # a recorded honest absence excuses exactly that part; a mere
    # failure admission ("no brow stroke found") does not
    spec = _clean_spec()
    del spec["eyebrow-r"]
    res = qa.analyse(_make_result(
        spec, warnings=["eyebrow-r: covered by bangs, "
                        "not separable"]))
    assert not any("eyebrow-r missing" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    assert res["verdict"] == "pass", res["fail_flags"]
    res = qa.analyse(_make_result(
        spec, warnings=["Eyebrow r: no brow stroke found in the "
                        "band above the eye (hair covers 4% of it)."]))
    assert any("eyebrow-r missing" in f
               for f in res["fail_flags"]), res["fail_flags"]


def test_omission_gate_legs_footwear_and_face():
    # footwear without legs, one-sided leg/shoe, and features
    # without a face plate all FAIL; the clean character passes.
    spec = _clean_spec()
    del spec["leg-l"], spec["leg-r"]
    res = qa.analyse(_make_result(spec))
    assert any(f.startswith("leg-l/leg-r missing")
               for f in res["fail_flags"]), res["fail_flags"]
    spec = _clean_spec()
    del spec["leg-r"], spec["footwear-l"]
    res = qa.analyse(_make_result(spec))
    assert any(f.startswith("leg-r missing")
               for f in res["fail_flags"]), res["fail_flags"]
    assert any(f.startswith("footwear-l missing")
               for f in res["fail_flags"]), res["fail_flags"]
    spec = _clean_spec()
    del spec["face"]
    res = qa.analyse(_make_result(spec))
    assert any(f.startswith("face missing")
               for f in res["fail_flags"]), res["fail_flags"]
    # legs with no footwear fail unless barefoot is recorded
    spec = _clean_spec()
    del spec["footwear-l"], spec["footwear-r"]
    res = qa.analyse(_make_result(spec))
    assert any(f.startswith("footwear-l/footwear-r missing")
               for f in res["fail_flags"]), res["fail_flags"]
    res = qa.analyse(_make_result(
        spec, warnings=["footwear: barefoot in source, "
                        "recorded absence"]))
    assert not any("footwear" in f and "missing" in f
                   for f in res["fail_flags"]), res["fail_flags"]


def test_omission_gate_facing_and_empty_layers():
    # Back view: no face features required. Side view: one iris
    # required, not a pair. Empty layers and _inpainted twins do
    # not count as the part.
    back = {"back hair": 5000, "topwear": 4000, "skirt": 2000,
            "leg-l": 900, "leg-r": 900, "footwear-l": 300,
            "footwear-r": 300, "arm-l": 800, "arm-r": 800}
    fails, _warns = qa._omission_gates(back, facing="back")
    assert fails == [], fails
    side = dict(back)
    side.update({"face": 2000, "neck": 200, "front hair": 1500})
    fails, _warns = qa._omission_gates(side, facing="side")
    assert any(f.startswith("iris missing") for f in fails), fails
    side["iris-l (full circle)"] = 80
    side["eyewhite-l"] = 0            # empty counts as missing
    side["eyewhite-r_inpainted"] = 90  # twin is not the part
    fails, warns = qa._omission_gates(side, facing="side")
    assert not any(f.startswith("iris") for f in fails), fails
    assert any("no eyewhite" in w for w in warns), warns


def test_omission_gate_resolves_emitted_spellings():
    # Loop cycle 5232 (mirror of the pair gate, cycle 5226):
    # presence was literal name lookup, so "ears-l" + singular
    # "ear-r" read as a dropped ear pair while a lone "ear-l"
    # read as no ears at all, a "leg-r piece 01" read as a
    # dropped leg, and a capitalised pre-A11 "Face" read as no
    # face plate. Presence now resolves through the taxonomy:
    # alias/piece/case spellings count as their base, empty and
    # _inpainted layers still do not, unknown names count as
    # nothing.
    clean = {"face": 2000, "neck": 200, "front hair": 1500,
             "back hair": 3000, "topwear": 4000,
             "iris-l (full circle)": 80,
             "iris-r (full circle)": 80, "eyewhite-l": 100,
             "eyewhite-r": 100, "eyebrow-l": 50, "eyebrow-r": 50,
             "eyelash-l": 50, "eyelash-r": 50, "leg-l": 900,
             "leg-r": 900, "footwear-l": 300, "footwear-r": 300,
             "arm-l": 800, "arm-r": 800, "hands": 100,
             "ears-l": 120, "ears-r": 120}
    assert qa._omission_gates(clean) == ([], [])
    # lone singular ear: the pair drop now fails, not warns away
    d = dict(clean)
    del d["ears-l"], d["ears-r"]
    d["ear-l"] = 120
    fails, warns = qa._omission_gates(d)
    assert any(f.startswith("ears-r missing") for f in fails), fails
    assert not any("no ear layers" in w for w in warns), warns
    # mixed spellings of a complete pair are complete
    d = dict(clean)
    del d["ears-r"]
    d["ear-r"] = 120
    assert qa._omission_gates(d) == ([], [])
    # piece-numbered and capitalised spellings count as the part
    d = dict(clean)
    del d["leg-r"], d["face"], d["neck"]
    del d["iris-l (full circle)"], d["eyewhite-r"]
    d.update({"leg-r piece 01": 900, "Face": 2000, "Neck": 200,
              "iris-l piece 01": 80, "eyewhite-r piece 01": 100})
    assert qa._omission_gates(d) == ([], [])
    # an _inpainted twin or an unknown lookalike is not the part
    d = dict(clean)
    del d["eyebrow-r"]
    d["eyebrow-r_inpainted"] = 50
    fails, _warns = qa._omission_gates(d)
    assert any(f.startswith("eyebrow-r missing") for f in fails), fails
    d = dict(clean)
    del d["face"]
    d["faceplate"] = 2000
    fails, _warns = qa._omission_gates(d)
    assert any(f.startswith("face missing") for f in fails), fails


def test_sheet_omission_reads_per_view_face_cascade():
    # Loop cycle 5161 / stored sheet pattern: analyse() read
    # provenance + warnings, analyse_sheet() only the sheet root's
    # warnings, so per-view face-cascade recorded absences (front
    # face/eyebrow-l/r, side iris in out_sheet_fix) read as silent
    # drops -- 4 of the sheet's 37 flags. The sheet gate must read
    # views/<label>/manifest.json, clause per feature so one
    # absence cannot excuse a different missing part.
    spec = _clean_spec()
    del spec["eyebrow-r"], spec["eyewhite-l"]
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_sheet_qa_")
    layers_dir = os.path.join(tmp, "layers")
    os.makedirs(layers_dir)
    records = []
    for i, (name, draws) in enumerate(spec.items()):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        for color, (x0, y0, x1, y1) in draws:
            d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color)
        fn = f"L{i + 1:03d}_front_{name}.png"
        img.save(os.path.join(layers_dir, fn))
        records.append({"name": f"front {name}",
                        "file": f"layers/{fn}"})
    man = {"canvas": {"width": W, "height": H}, "layers": records,
           "views": [{"label": "front"}], "warnings": []}
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(man, f)
    # no per-view manifest: both absences are silent drops
    res = qa.analyse_sheet(tmp)
    assert any("front: eyebrow-r missing" in f
               for f in res["fail_flags"]), res["fail_flags"]
    assert any("front: eyewhite-l missing" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # per-view cascade records eyebrow-r absent (eyewhite-l is
    # only mentioned in a found feature's reason): exactly the
    # recorded absence clears
    vdir = os.path.join(tmp, "views", "front")
    os.makedirs(vdir)
    cascade = {"version": 1, "final": {
        "eyebrow-r": {"outcome": "absent",
                      "reason": "no brow stroke in band above eye"},
        "mouth": {"outcome": "found",
                  "reason": "mouth-band strokes near eyewhite-l"}}}
    with open(os.path.join(vdir, "manifest.json"), "w") as f:
        json.dump({"provenance": {
            "face cascade": json.dumps(cascade)}}, f)
    res = qa.analyse_sheet(tmp)
    assert not any("eyebrow-r missing" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    assert any("front: eyewhite-l missing" in f
               for f in res["fail_flags"]), res["fail_flags"]


def test_sheet_declared_view_without_layers_fails():
    # Loop cycle 5170: a view the manifest declares but which has
    # no layers (its per-view split failed, or finalisation
    # dropped every layer) was silently dropped from the QA view
    # groups, so a sheet missing an entire figure PASSED strict
    # QA on the remaining views -- proven pre-fix on this exact
    # fixture (clean front + declared layerless back: pass, no
    # flags).  An incomplete sheet must fail, naming the view.
    spec = _clean_spec()
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_sheet_missing_")
    layers_dir = os.path.join(tmp, "layers")
    os.makedirs(layers_dir)
    records = []
    for i, (name, draws) in enumerate(spec.items()):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        for color, (x0, y0, x1, y1) in draws:
            d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color)
        fn = f"L{i + 1:03d}_front_{name}.png"
        img.save(os.path.join(layers_dir, fn))
        records.append({"name": f"front {name}",
                        "file": f"layers/{fn}"})
    man = {"canvas": {"width": W, "height": H}, "layers": records,
           "views": [{"label": "front"}, {"label": "back"}],
           "warnings": ["back: split failed (boom)"]}
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(man, f)
    res = qa.analyse_sheet(tmp)
    assert res["verdict"] == "fail", res["fail_flags"]
    assert any(f.startswith("back: view declared in manifest "
                            "but has no layers")
               for f in res["fail_flags"]), res["fail_flags"]
    # the clean front alone still passes: no false flag when every
    # declared view has layers
    man["views"] = [{"label": "front"}]
    man["warnings"] = []
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(man, f)
    res = qa.analyse_sheet(tmp)
    assert res["verdict"] == "pass", res["fail_flags"]


def test_debris_gate_detached_hair_and_glasses():
    # Audit A6 / stored pattern: schoolgirl front hair 23% detached,
    # hair base 14%, glasses 34% in 3 stray components, full-body
    # front hair 57% -- warning-level only, fail score said 3.
    # Gate 9 FAILs detached debris; a two-lens glasses layer (one
    # detached mass) and the clean character do not fail.
    spec = _clean_spec()
    spec["front hair"] = [(HAIR, (150, 120, 170, 160)),
                          (HAIR, (5, 260, 20, 275)),
                          (HAIR, (30, 260, 45, 275)),
                          (HAIR, (55, 260, 70, 275))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "fail"
    assert any(f.startswith("front hair:")
               and "detached debris" in f
               and "debris/fragmentation gate" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # one far second mass is bilateral anatomy, not debris: a
    # two-sided hair base (the E2E synthetic fixture pattern) must
    # not fail gate 9 however large the detached share
    spec = _clean_spec()
    spec["hair base"] = [(HAIR, (75, 5, 105, 35)),
                         (HAIR, (5, 260, 35, 290))]
    res = qa.analyse(_make_result(spec))
    assert not any("hair base" in f
                   and "debris/fragmentation" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    # two equal lenses far apart: legitimate separate masses
    spec = _clean_spec()
    spec["glasses"] = [(DARK, (80, 60, 100, 76)),
                       (DARK, (120, 60, 140, 76))]
    res = qa.analyse(_make_result(spec))
    assert not any("glasses" in f for f in res["fail_flags"]), \
        res["fail_flags"]
    assert res["verdict"] == "pass", res["fail_flags"]
    # glasses carrying three far stray blobs (schoolgirl pattern)
    spec = _clean_spec()
    spec["glasses"] = [(DARK, (80, 60, 110, 80)),
                       (DARK, (5, 260, 20, 275)),
                       (DARK, (30, 260, 45, 275)),
                       (DARK, (55, 260, 70, 275))]
    res = qa.analyse(_make_result(spec))
    assert any(f.startswith("glasses:")
               and "debris/fragmentation gate" in f
               for f in res["fail_flags"]), res["fail_flags"]


def test_debris_gate_speck_field_and_no_double_flag():
    # Schoolgirl/full-body topwear: 91-96 speck components at only
    # ~1-9% detached -- a debris field the share lines cannot see.
    spec = _clean_spec()
    specks = [(BLUE, (5 + 5 * (i % 12), 255 + 5 * (i // 12),
                      6 + 5 * (i % 12), 256 + 5 * (i // 12)))
              for i in range(45)]
    spec["topwear"] = spec["topwear"] + specks
    res = qa.analyse(_make_result(spec))
    assert any(f.startswith("topwear:") and "speck" in f
               and "debris/fragmentation gate" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # a layer gate 4 already failed is not re-flagged by gate 9
    spec = _clean_spec()
    spec["neck"] = [(SKIN2, (95, 120, 125, 135)),
                    (SKIN2, (5, 260, 35, 290))]
    res = qa.analyse(_make_result(spec))
    neck_flags = [f for f in res["fail_flags"]
                  if f.startswith("neck:")]
    assert len(neck_flags) == 1, res["fail_flags"]
    assert "not one piece" in neck_flags[0]
    # clean character: no debris flags at all
    res = qa.analyse(_make_result(_clean_spec()))
    assert not any("debris/fragmentation" in f
                   for f in res["fail_flags"]), res["fail_flags"]


def _mutate_manifest(tmp, fn):
    path = os.path.join(tmp, "manifest.json")
    with open(path) as f:
        man = json.load(f)
    fn(man)
    with open(path, "w") as f:
        json.dump(man, f)
    return tmp


def test_structural_gate_missing_empty_tiny_and_duplicates():
    # gate 10 (audit A7): a missing layer file was silently skipped
    # by analyse() before; empty/tiny sections shipped (sheet side
    # back hair piece 01/03 at 0px, 1px nose/mouth).
    tmp = _make_result(_clean_spec())
    with open(os.path.join(tmp, "manifest.json")) as f:
        man = json.load(f)
    fw = next(r for r in man["layers"] if r["name"] == "footwear-r")
    p = os.path.join(tmp, fw["file"])
    if os.path.exists(p):
        os.remove(p)
    res = qa.analyse(tmp)
    assert any("footwear-r" in f and "missing" in f
               and "structural gate" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # empty + tiny layers
    spec = _clean_spec()
    spec["glasses"] = []                       # 0px section
    spec["nose"] = [(DARK, (108, 90, 109, 91))]  # 1px section
    res = qa.analyse(_make_result(spec))
    assert any(f.startswith("glasses:") and "empty layer" in f
               for f in res["fail_flags"]), res["fail_flags"]
    assert any(f.startswith("nose:") and "too small to animate" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # duplicate name + duplicate file
    tmp = _make_result(_clean_spec())

    def dup(man):
        man["layers"].append(dict(man["layers"][0]))
    res = qa.analyse(_mutate_manifest(tmp, dup))
    assert any("duplicate layer names" in f
               for f in res["fail_flags"]), res["fail_flags"]
    assert any("duplicate layer files" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # clean character: no structural flags (optional fields absent
    # is not a defect)
    res = qa.analyse(_make_result(_clean_spec()))
    assert not any("structural gate" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    assert res["verdict"] == "pass", res["fail_flags"]


def test_structural_gate_parents_pivot_composite_and_png_disagreement():
    # stored patterns: schoolgirl irises parented to missing
    # eyewhites, sheet features parented to a missing front face;
    # sheet manifest bboxes disagreed with the written PNGs.
    tmp = _make_result(_clean_spec())

    def break_it(man):
        by = {r["name"]: r for r in man["layers"]}
        by["iris-l (full circle)"]["parent"] = "eyewhite-missing"
        by["face"]["parent"] = "face"          # self-parent
        by["neck"]["pivot"] = [9999, 10]       # off-canvas
        by["topwear"]["pixels"] = 123456       # vs PNG
        by["skirt"]["bbox"] = [0, 0, 10, 10]   # vs PNG
        by["arm-l"]["z"] = "high"              # non-numeric z
        man["composite_order"] = ["face_inpainted", "ghost",
                                  "face", "face"]
        by["face"]["in_composite"] = False     # but listed
    res = qa.analyse(_mutate_manifest(tmp, break_it))
    joined = "\n".join(res["fail_flags"])
    assert "dangling/invalid parents" in joined, joined
    assert "eyewhite-missing" in joined and "parents itself" in joined
    assert "invalid pivots" in joined and "outside" in joined
    assert "manifest disagrees with written PNGs" in joined
    assert "topwear pixels" in joined and "skirt bbox" in joined
    assert "non-numeric z-order" in joined
    assert "composite_order mismatch" in joined
    assert "_inpainted twins in composite" in joined
    assert "names no layer" in joined
    # a sound full manifest (parents/pivot/z/composite all present
    # and consistent, duplicate z band included) passes gate 10
    tmp = _make_result(_clean_spec())

    def sound(man):
        for i, r in enumerate(man["layers"]):
            r["parent"] = None
            r["z"] = 10 * (i // 2)     # duplicate z bands are fine
            r["in_composite"] = True
        by = {r["name"]: r for r in man["layers"]}
        by["iris-l (full circle)"]["parent"] = "eyewhite-l"
        by["face"]["pivot"] = [110, 80]        # inside face bbox
        man["composite_order"] = [r["name"] for r in man["layers"]]
    res = qa.analyse(_mutate_manifest(tmp, sound))
    assert not any("structural gate" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    assert res["verdict"] == "pass", res["fail_flags"]


def test_alpha_gate_transparent_rgb_and_ghost_layer():
    # gate 11 (audit A8): stored outputs ship full-canvas RGB under
    # alpha==0 (schoolgirl 1.7M px) and a 68%-semi front hair ghost
    # (full-body, 1,501px). Both must FAIL; the audit summary must
    # separate total multi-claim from structural multi-claim.
    tmp = _make_result(_clean_spec())
    with open(os.path.join(tmp, "manifest.json")) as f:
        man = json.load(f)
    by = {r["name"]: r for r in man["layers"]}
    # transparent RGB: paint source colour under topwear's alpha 0
    p = os.path.join(tmp, by["topwear"]["file"])
    img = Image.open(p).convert("RGBA")
    px = img.load()
    for y in range(0, 40):
        for x in range(W):
            px[x, y] = (200, 30, 30, 0)
    img.save(p)
    # ghost layer: hair base (70x30=2,100px) at alpha 100
    p = os.path.join(tmp, by["hair base"]["file"])
    img = Image.open(p).convert("RGBA")
    px = img.load()
    for y in range(H):
        for x in range(W):
            r, g, b, a = px[x, y]
            if a:
                px[x, y] = (r, g, b, 100)
    img.save(p)
    res = qa.analyse(tmp)
    assert any("transparent pixels carry RGB" in f
               and "alpha gate" in f
               for f in res["fail_flags"]), res["fail_flags"]
    assert any(f.startswith("hair base:") and "semi-transparent" in f
               and "alpha gate" in f
               for f in res["fail_flags"]), res["fail_flags"]
    audit = res["alpha_audit"]
    assert audit["transparent_rgb_px"] >= 40 * W, audit
    assert audit["semi_transparent_px"] >= 2000, audit
    # intended overlap (eye stack over face, piece inside base) is
    # counted in multi-claim but the structural count only sees
    # gate-5-scope claimants
    assert audit["multi_claim_px"] > 0, audit
    assert audit["structural_multi_claim_px"] <= \
        audit["multi_claim_px"], audit
    # stroke parts are fringe by anatomy: a 511px eyelash at 60%
    # semi (the synthetic E2E character) is a real lash, not a
    # ghost; a structural piece at the same share still fails
    fails, _ = qa._alpha_gates([
        {"name": "eyelash-r", "claim": 511, "semi": 307,
         "faint": 0, "trans_rgb": 0},
        {"name": "front hair", "claim": 1501, "semi": 1021,
         "faint": 0, "trans_rgb": 0},
        {"name": "topwear", "claim": 20000, "semi": 0,
         "faint": 0, "trans_rgb": 0}])
    assert len(fails) == 1 and fails[0].startswith("front hair:"), fails
    # clean character: no alpha flags, audit present and clean
    res = qa.analyse(_make_result(_clean_spec()))
    assert not any("alpha gate" in f for f in res["fail_flags"]), \
        res["fail_flags"]
    assert res["alpha_audit"]["transparent_rgb_px"] == 0, \
        res["alpha_audit"]
    assert res["verdict"] == "pass", res["fail_flags"]


def test_unusable_layer_file_fails_named_not_crashes():
    # Loop cycle 5188: analyse()/analyse_sheet() loaded plates
    # with a bare Image.open(...).convert("RGBA"), so strict QA
    # itself crashed on the folders ae-check (5184) names -- a
    # corrupt plate threw raw PIL UnidentifiedImageError, a
    # wrong-size plate crashed the gates with a numpy broadcast
    # error (thumbnail vs canvas coordinates), an alpha-less
    # RGB plate was converted to a full-canvas opaque slab and
    # judged as a giant layer with the root cause unnamed, and
    # a directory where the PNG should be read as merely
    # "missing".  Each shape must now fail-flag by name, the
    # rest of the character must still be judged, and the clean
    # character must still pass.
    cases = {
        "corrupt": "unreadable as an image",
        "wrongsize": "not the 200x300 canvas",
        "rgb": "no alpha channel",
        "dir": "not a regular file",
    }
    for kind, needle in cases.items():
        tmp = _make_result(_clean_spec())
        with open(os.path.join(tmp, "manifest.json")) as f:
            man = json.load(f)
        rec = [r for r in man["layers"]
               if r["name"] == "face"][0]
        p = os.path.join(tmp, rec["file"])
        if kind == "corrupt":
            with open(p, "wb") as f:
                f.write(b"not a png")
        elif kind == "wrongsize":
            Image.open(p).resize((100, 150)).save(p)
        elif kind == "rgb":
            Image.open(p).convert("RGB").save(p)
        else:
            os.remove(p)
            os.makedirs(p)
        res = qa.analyse(tmp)   # must not raise
        assert res["verdict"] == "fail", (kind, res["fail_flags"])
        assert any(f.startswith("face:") and needle in f
                   and "layer-file gate" in f
                   for f in res["fail_flags"]), \
            (kind, res["fail_flags"])
        # not double-flagged as missing/empty/tiny by gate 10,
        # and the healthy layers were still judged
        assert not any("layer file" in f and "is missing" in f
                       for f in res["fail_flags"]), \
            (kind, res["fail_flags"])
        assert "topwear" in res["layers"], (kind, res["layers"])
        assert "face" not in res["layers"], (kind, res["layers"])
    # sheet path shares the loader: a corrupt front plate fails
    # the sheet by name instead of crashing analyse_sheet
    spec = _clean_spec()
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_sheet_badfile_")
    layers_dir = os.path.join(tmp, "layers")
    os.makedirs(layers_dir)
    records = []
    for i, (name, draws) in enumerate(spec.items()):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        for color, (x0, y0, x1, y1) in draws:
            d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color)
        fn = f"L{i + 1:03d}_front_{name}.png"
        img.save(os.path.join(layers_dir, fn))
        records.append({"name": f"front {name}",
                        "file": f"layers/{fn}"})
    man = {"canvas": {"width": W, "height": H}, "layers": records,
           "views": [{"label": "front"}], "warnings": []}
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(man, f)
    face = [r for r in records
            if r["name"] == "front face"][0]
    with open(os.path.join(tmp, face["file"]), "wb") as f:
        f.write(b"not a png")
    res = qa.analyse_sheet(tmp)   # must not raise
    assert res["verdict"] == "fail", res["fail_flags"]
    assert any(f.startswith("front face:")
               and "unreadable as an image" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # clean character still passes with no layer-file flag
    res = qa.analyse(_make_result(_clean_spec()))
    assert res["verdict"] == "pass", res["fail_flags"]
    assert not any("layer-file gate" in f
                   for f in res["fail_flags"])


def test_collar_bodice_family_size_and_piece_pair():
    """Loop cycle 5223: collar/bodice are semantic pieces of the
    topwear base (taxonomy family topwear; 38 collar + 29 bodice
    layers in stored manifests) but every family mirror returned
    None for them, so no colour gate judged them, gate 5 never
    saw their double cover, alpha exclusivity skipped them, and
    _size_cap had no collar/bodice/belt/headwear/glasses bound at
    all. Hands was likewise missing from refine's mirror and the
    ear-l spelling from all of them."""
    from amvcharsplit import refine, split, taxonomy
    names = ["collar", "bodice", "collar piece 01", "sleeve-l",
             "hands", "ear-l", "ears-r", "belt", "topwear", "skirt",
             "face", "leg-l", "footwear-r", "back hair"]
    for n in names:
        fam = qa._layer_family(n)
        assert fam is not None, n
        assert split._part_family(n) == fam, n
        assert split._gate5_family(n) == fam, n
        assert refine._part_family(n) == fam, n
    assert qa._layer_family("collar") == "topwear"
    assert qa._layer_family("bodice") == "topwear"
    # registry walk: every emitted class except background/prop
    # has a size cap, and a family unless it is a face feature or
    # an accessory with no colour prototype (glasses/headwear)
    rep = {"hair strand": "hair strand 01", "front hair": "front hair",
           "back hair": "back hair", "hair base": "hair base",
           "ear": "ears-l", "arm": "arm-l", "leg": "leg-l",
           "sleeve": "sleeve-l", "footwear": "footwear-l",
           "iris": "iris-l", "eyewhite": "eyewhite-l",
           "eyelash": "eyelash-l", "eyebrow": "eyebrow-l",
           "blush": "blush-l"}
    for base, (family, kind, status) in taxonomy.CLASSES.items():
        if status != "emitted" or base in ("background", "prop"):
            continue
        n = rep.get(base, base)
        assert qa._size_cap(n) is not None, (base, n)
        if kind not in ("feature", "accessory"):
            assert qa._layer_family(n) == family, (base, n)
    # Semantic pieces are NOT gate-5 exempt (the sleeve safety
    # pin in test_split: alpha exclusivity resolves piece-vs-base
    # by z in the written files, so a stored result where both
    # still claim the pixels is a real double cover -- stored
    # sheet bodice overlaps topwear 83% side / 86% front, shipped
    # because family None kept them out of exclusivity entirely)
    for pair in (qa._base_piece_pair, split._gate5_base_piece_pair):
        assert not pair("topwear", "collar")
        assert not pair("bodice", "topwear")
        assert not pair("topwear", "sleeve-l")
        assert not pair("collar", "bodice")
        assert not pair("topwear", "skirt")
    # end to end: a disjoint topwear-coloured collar passes; the
    # same collar claiming topwear pixels double-covers; a
    # hair-coloured collar fails by name; a giant glasses layer
    # hits its size cap; a bodice claiming the skirt double-covers
    spec = _clean_spec()
    spec["collar"] = [(BLUE, (90, 142, 130, 150))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "pass", res["fail_flags"]
    spec = _clean_spec()
    spec["collar"] = [(BLUE, (90, 155, 130, 170))]
    res = qa.analyse(_make_result(spec))
    assert any("collar and topwear double-cover" in f
               or "topwear and collar double-cover" in f
               for f in res["fail_flags"]), res["fail_flags"]
    spec = _clean_spec()
    spec["collar"] = [(HAIR, (90, 142, 130, 150))]
    res = qa.analyse(_make_result(spec))
    assert any(f.startswith("collar: dominant colour is "
                            "hair-coloured")
               for f in res["fail_flags"]), res["fail_flags"]
    spec = _clean_spec()
    spec["glasses"] = [(DARK, (60, 40, 160, 90))]
    res = qa.analyse(_make_result(spec))
    assert any("too large for a glasses layer" in f
               for f in res["fail_flags"]), res["fail_flags"]
    spec = _clean_spec()
    spec["bodice"] = [(BLUE, (70, 205, 150, 245))]
    res = qa.analyse(_make_result(spec))
    assert any("bodice and skirt double-cover" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # ear-l/r spelling: colour-judged as skin like ears-l/r, but
    # gate-5-excluded like them too (hair/face legitimately cover
    # ears) -- gaining a family must not invent a double cover
    spec = _clean_spec()
    spec["ear-l"] = [(SKIN, (70, 70, 80, 90))]
    spec["ear-r"] = [(SKIN, (140, 70, 150, 90))]
    del spec["ears-l"], spec["ears-r"]
    res = qa.analyse(_make_result(spec))
    assert not any("double-cover" in f and "ear-" in f
                   for f in res["fail_flags"]), res["fail_flags"]


def test_pair_asymmetry_resolves_emitted_spellings():
    # Loop cycle 5226: the literal PAIRS table keyed bare
    # "iris-l"/"iris-r" while splits emit "iris-l (full circle)"
    # (228 of 231 stored iris layers), keyed only "ears-*" for
    # the ear class, and had no blush pair (430 stored layers),
    # so the asymmetry warning silently never fired for those.
    flags = qa._pair_flags({
        "iris-l (full circle)": 100, "iris-r (full circle)": 10,
        "blush-l": 90, "blush-r": 10,
        "ear-l": 80, "ears-r": 10,
        "leg-l": 100, "leg-r": 90,
    })
    assert flags == [
        "asymmetry: ear-l 80px vs ear-r 10px (x8.0)",
        "asymmetry: iris-l 100px vs iris-r 10px (x10.0)",
        "asymmetry: blush-l 90px vs blush-r 10px (x9.0)",
    ], flags
    # healthy pairs, pieces and inpainted twins stay silent;
    # duplicate spellings of one side sum
    assert qa._pair_flags({
        "iris-l (full circle)": 50, "iris-r (full circle)": 55,
        "arm-l piece 02": 500, "arm-r": 10,
        "eyewhite-l_inpainted": 500, "eyewhite-r": 10,
    }) == ["one-sided pair: arm-r exists, its pair does not"]
    assert qa._pair_flags({
        "ear-l": 30, "ears-l": 30, "ears-r": 10,
    }) == ["asymmetry: ear-l 60px vs ear-r 10px (x6.0)"]
    # one-sided warning stays arm/sleeve-only (gate 8 owns the
    # rest), prefix carries through for sheet views, and every
    # sided emitted base except hands/glasses-style unsided
    # classes is a judged pair
    assert qa._pair_flags({"blush-l": 10}) == []
    assert qa._pair_flags({"sleeve-r": 10}, prefix="front: ") == [
        "front: one-sided pair: sleeve-r exists, its pair "
        "does not"]
    from amvcharsplit.taxonomy import CLASSES
    sided = {"arm", "sleeve", "leg", "footwear", "ear", "iris",
             "eyewhite", "eyelash", "eyebrow", "blush"}
    assert sided <= set(CLASSES)
    assert set(qa.PAIR_BASES) == sided


def test_accessories_are_structural_for_gate5_not_colour():
    """Loop cycle 5230: glasses/headwear have no colour prototype
    (_layer_family None, deliberately), but gate 5 keyed its
    structural scope on family alone, so a hat double-covering
    hair shipped unflagged (stored out_scene_nm headwear over
    back hair 1,402px = 62% of the smaller layer; turnaround
    back headwear over both arms; old schoolgirl glasses over
    topwear 12%). Structural scope is now family OR accessory;
    features stay out, so glasses over iris/face -- the intended
    stack -- is still silent."""
    from amvcharsplit import split, taxonomy
    # registry walk: every emitted class is structural except
    # face features and scene; accessories structural but
    # colour-unjudged; mirrors agree on every spelling
    rep = {"hair strand": "hair strand 01", "ear": "ears-l",
           "arm": "arm-l", "leg": "leg-l", "sleeve": "sleeve-l",
           "footwear": "footwear-l", "iris": "iris-l (full circle)",
           "eyewhite": "eyewhite-l", "eyelash": "eyelash-l",
           "eyebrow": "eyebrow-l", "blush": "blush-l"}
    for base, (family, kind, status) in taxonomy.CLASSES.items():
        if status != "emitted":
            continue
        n = rep.get(base, base)
        assert qa._is_structural(n) == (kind not in
                                        ("feature", "scene")), (base, n)
        assert split._gate5_structural(n) == qa._is_structural(n), n
        if base in ("glasses", "headwear"):
            # no colour prototype; belt is the accessory that
            # does have one (footwear-coloured by construction)
            assert qa._layer_family(n) is None, n
    for n in ("headwear piece 01", "glasses piece 01"):
        assert qa._is_structural(n) and split._gate5_structural(n), n
    for n in ("glasses_inpainted", "headwear_inpainted",
              "iris-l (full circle)", "background", "prop"):
        assert not qa._is_structural(n), n
        assert not split._gate5_structural(n), n
    # end to end: disjoint headwear passes; headwear claiming
    # back-hair pixels and glasses claiming topwear pixels
    # double-cover; glasses over the eye stack stays silent
    spec = _clean_spec()
    spec["headwear"] = [(YELLOW, (75, 0, 145, 4))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "pass", res["fail_flags"]
    spec = _clean_spec()
    spec["headwear"] = [(YELLOW, (5, 5, 55, 60))]
    res = qa.analyse(_make_result(spec))
    assert any("headwear" in f and "back hair" in f
               and "double-cover" in f
               for f in res["fail_flags"]), res["fail_flags"]
    spec = _clean_spec()
    spec["glasses"] = [(DARK, (80, 60, 140, 76))]
    res = qa.analyse(_make_result(spec))
    assert not any("glasses" in f and "double-cover" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    spec = _clean_spec()
    spec["glasses"] = [(DARK, (70, 150, 150, 165))]
    res = qa.analyse(_make_result(spec))
    assert any("glasses" in f and "topwear" in f
               and "double-cover" in f
               for f in res["fail_flags"]), res["fail_flags"]


def test_gate4_gate5_names_resolve_through_taxonomy():
    # Loop cycle 5233: gate 4's one-piece table and gate 5's
    # base+piece exemption / face-ear exclusion keyed literal
    # spellings. A capitalised "Face"/"Arm-l" or view-prefixed
    # "front arm-l" was unpoliced by gate 4, a bare-number piece
    # ("back hair 01") escaped both gates, a piece of any base
    # other than back hair/topwear (stored: "arm-l piece 02",
    # cut from the arm while the completed arm keeps the
    # silhouette) read as a standalone double cover, and
    # "ears-l piece 01" invented one against the hair.
    from amvcharsplit import split, taxonomy
    policed = ("face", "Face", "neck", "Neck", "arm-l", "Arm-l",
               "front arm-l", "leg-r", "footwear-l",
               "back hair piece 01", "Back hair piece 01",
               "back hair 01", "topwear 01", "Hair strand 01",
               "front hair strand 01", "chest piece 01")
    unpoliced = ("sleeve-l", "hands", "legs", "front hair",
                 "back hair", "hair base", "skirt", "collar",
                 "faceplate", "hair strandXYZ")
    for n in policed:
        assert qa._is_one_piece(n), n
        assert split._gate4_one_piece(n), n
    for n in unpoliced:
        assert not qa._is_one_piece(n), n
        assert not split._gate4_one_piece(n), n
    # registry walk: every emitted class's piece spelling is
    # gate-4 policed and gate-5 exempt against its own base
    # (alias spellings included), never against another base
    rep = {"ear": "ears-l",
           "arm": "arm-l", "leg": "leg-l", "sleeve": "sleeve-l",
           "footwear": "footwear-l", "iris": "iris-l",
           "eyewhite": "eyewhite-l", "eyelash": "eyelash-l",
           "eyebrow": "eyebrow-l", "blush": "blush-l"}
    for base, (_fam, _kind, status) in taxonomy.CLASSES.items():
        if status != "emitted":
            continue
        n = rep.get(base, base)
        piece = f"{n} piece 01"
        assert qa._is_one_piece(piece), piece
        for pair in (qa._base_piece_pair,
                     split._gate5_base_piece_pair):
            assert pair(n, piece), (n, piece)
            assert pair(piece, n), (piece, n)
            if base != "topwear":
                assert not pair("topwear", piece), piece
    for pair in (qa._base_piece_pair, split._gate5_base_piece_pair):
        assert pair("Back hair", "back hair piece 01")
        assert pair("back hair", "back hair 01")
        assert pair("bottomwear", "skirt piece 01")
        assert pair("front hair base", "front hair strand 01")
        # semantic pieces, piece-vs-piece, wrong side/view and
        # inpainted twins stay NOT exempt
        assert not pair("topwear", "collar")
        assert not pair("topwear", "sleeve-l")
        assert not pair("topwear", "skirt piece 01")
        assert not pair("back hair piece 01", "back hair piece 02")
        assert not pair("leg-l", "leg-r piece 01")
        assert not pair("hair base", "front hair strand 01")
        assert not pair("topwear", "topwear piece 01_inpainted")
    for n in ("face", "Face", "ears-l", "ear-r", "ears-l piece 01",
              "front face"):
        assert qa._gate5_excluded(n), n
        assert split._gate5_excluded(n), n
    for n in ("neck", "faceplate", "hair base"):
        assert not qa._gate5_excluded(n), n
        assert not split._gate5_excluded(n), n
    # end to end: an arm piece inside the completed arm is the
    # exempt pattern, not a double cover
    spec = _clean_spec()
    spec["arm-l piece 01"] = [(SKIN, (8, 160, 22, 200))]
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "pass", res["fail_flags"]
    # a fragmented capitalised face plate trips gate 4 by name
    spec = _clean_spec()
    spec["Face"] = [(SKIN, (75, 45, 145, 75)),
                    (SKIN, (75, 90, 145, 115))]
    del spec["face"]
    res = qa.analyse(_make_result(spec))
    assert any(f.startswith("Face:") and "not one piece" in f
               for f in res["fail_flags"]), res["fail_flags"]
    # an ear piece over the hair invents no double cover
    spec = _clean_spec()
    spec["ears-l piece 01"] = [(SKIN, (10, 10, 30, 40))]
    res = qa.analyse(_make_result(spec))
    assert not any("ears-l piece 01" in f and "double-cover" in f
                   for f in res["fail_flags"]), res["fail_flags"]


def test_family_and_size_cap_resolve_through_taxonomy():
    """Loop cycle 5234: _layer_family/_size_cap and their split/
    refine mirrors keyed literal unprefixed spellings, so a
    view-prefixed sheet name ("front arm-l", "side face", "front
    topwear" -- 610 stored layers) read family None and cap None
    (gate 5 never saw its double cover, gate 6 never bounded
    it), a piece of face/neck/hands/belt/legs or a bare-number
    collar escaped both, "hair base piece 01" took the loose
    hair cap, a view-prefixed strand read "hair" in split/refine
    and could poison the hair prototype, and unknown lookalikes
    ("topwearXYZ", "hairy", "skirted") were judged as parts."""
    from amvcharsplit import refine, split, taxonomy
    rep = {"hair strand": "hair strand 01", "ear": "ears-l",
           "arm": "arm-l", "leg": "leg-l", "sleeve": "sleeve-l",
           "footwear": "footwear-l", "iris": "iris-l",
           "eyewhite": "eyewhite-l", "eyelash": "eyelash-l",
           "eyebrow": "eyebrow-l", "blush": "blush-l"}
    for base, (family, kind, status) in taxonomy.CLASSES.items():
        if status != "emitted":
            continue
        n0 = rep.get(base, base)
        spellings = [n0, f"front {n0}", n0.title()]
        if base != "hair strand":   # strands are already numbered
            spellings.append(f"{n0} piece 01")
        for n in spellings:
            fam = qa._layer_family(n)
            assert split._gate5_family(n) == fam, n
            part = None if base == "hair strand" else fam
            assert split._part_family(n) == part, n
            assert refine._part_family(n) == part, n
            if base in ("background", "prop"):
                assert fam is None and qa._size_cap(n) is None, n
            else:
                assert qa._size_cap(n) in qa.SIZE_MAX_SHARE, n
                if kind not in ("feature", "accessory") \
                        or base == "belt":
                    assert fam == family, (base, n)
                else:
                    assert fam is None, (base, n)
    # exact pins for the spellings that escaped / were misjudged
    assert qa._size_cap("hair base piece 01") == "hair_base"
    assert qa._size_cap("front hair strand 01") == "hair_strand"
    assert qa._layer_family("collar 01") == "topwear"
    assert qa._layer_family("legs piece 01") == "leg"
    assert split._part_family("front hair strand 01") is None
    assert refine._part_family("front hair strand 01") is None
    for n in ("topwearXYZ", "hairy", "skirted", "faceplate",
              "armchair", "prop-x"):
        assert qa._layer_family(n) is None, n
        assert qa._size_cap(n) is None, n
        assert split._gate5_family(n) is None, n
        assert split._part_family(n) is None, n
        assert refine._part_family(n) is None, n
    # inpainted twins: no family, cap as their part, not structural
    assert qa._layer_family("eyewhite-l_inpainted") is None
    assert qa._size_cap("eyewhite-l_inpainted") == "feature"
    assert not qa._is_structural("front glasses_inpainted")
    assert not split._gate5_structural("front glasses_inpainted")
    # end to end: a view-prefixed arm claiming topwear pixels
    # double-covers; a giant view-prefixed glasses hits its cap;
    # a hair-coloured belt piece is colour-judged by name
    spec = _clean_spec()
    spec["front arm-l"] = [(SKIN, (90, 160, 110, 190))]
    res = qa.analyse(_make_result(spec))
    assert any("front arm-l" in f and "double-cover" in f
               for f in res["fail_flags"]), res["fail_flags"]
    spec = _clean_spec()
    spec["front glasses"] = [(DARK, (60, 40, 160, 90))]
    res = qa.analyse(_make_result(spec))
    assert any("front glasses" in f
               and "too large for a glasses layer" in f
               for f in res["fail_flags"]), res["fail_flags"]
    spec = _clean_spec()
    spec["belt piece 01"] = [(HAIR, (30, 247, 60, 252))]
    res = qa.analyse(_make_result(spec))
    assert any(f.startswith("belt piece 01: dominant colour is "
                            "hair-coloured")
               for f in res["fail_flags"]), res["fail_flags"]


def test_literal_name_checks_resolve_through_taxonomy():
    # Loop cycle 5237: the strand pool, gate 7 (eyewhite), gate 9
    # (debris scene/stroke), gate 11 (alpha scene/stroke/structural
    # cover), the missing-leg check and the face/tall-hair lookups
    # still keyed literal spellings after gates 4-6 were resolved
    # (5233/5234). A view-prefixed "front eyewhite-l" (46 stored
    # layers) escaped gate 7 while lookalike "eyewhiteXYZ" was
    # judged; a fragmented "front background" read as debris;
    # "glassesXYZ" was ghost-exempt; gate 11's hand view-strip
    # turned "back hair"/"front hair" into unknown "hair", so the
    # structural-cover audit never counted them; an unsided "leg"
    # read as no legs and "leg-xyz" as legs; a capitalised "Face"
    # escaped the iris-in-face check.
    import numpy as np
    from amvcharsplit.taxonomy import CLASSES

    # registry walk: scene/stroke classification of every emitted
    # class, in plain/view/capitalised/piece spellings
    for base, (_fam, _kind, status) in CLASSES.items():
        if status != "emitted":
            continue
        for n in (base, f"front {base}", base.title(),
                  f"{base} piece 01"):
            assert qa._is_scene_layer(n) == \
                (base in ("background", "prop")), n
            assert qa._is_stroke_layer(n) == (
                base in ("glasses", "eyelash", "eyebrow", "blush",
                         "hands")
                or base == "leg"), n
    # a sided leg is gate 4's one-piece part, not a stroke;
    # lookalikes are neither scene nor stroke; "view N" labels
    # still resolve (sheet grouping emits them)
    assert not qa._is_stroke_layer("leg-l")
    assert qa._is_stroke_layer("legs piece 01")
    for n in ("glassesXYZ", "eyelashXYZ", "backgroundXYZ",
              "prop-x", "hairy"):
        assert not qa._is_stroke_layer(n), n
        assert not qa._is_scene_layer(n), n
    assert qa._is_stroke_layer("view 1 glasses")
    assert qa._is_scene_layer("view 2 background")

    # gate 9 at 15% detached: over the normal 10% line, under
    # the 25% stroke line -- stroke spellings silent, normal and
    # lookalike layers flag, scene spellings unjudged
    def _frag():
        m = np.zeros((200, 200), bool)
        m[0:50, 0:20] = True
        for i in range(4):
            m[100 + i * 20:104 + i * 20, 100:111] = True
        return m
    rgb = np.zeros((200, 200, 3), np.uint8)
    for n in ("glasses", "front glasses", "Glasses",
              "hands piece 01", "legs", "legs piece 01",
              "background", "front background", "front prop"):
        assert qa._debris_gates({n: (_frag(), rgb)}) == [], n
    for n in ("topwear", "front topwear", "eyelashXYZ", "leg-l"):
        assert qa._debris_gates({n: (_frag(), rgb)}), n

    # gate 11: scene/inpainted spellings unjudged, stroke
    # spellings ghost-exempt, lookalikes judged
    def _stat(name):
        return {"name": name, "claim": 1000, "semi": 900,
                "faint": 0, "trans_rgb": 0}
    for n in ("background", "front background", "Background",
              "front prop", "topwear_inpainted",
              "Topwear_INPAINTED"):
        fails, audit = qa._alpha_gates([_stat(n)])
        assert fails == [] and audit["claimed_px"] == 0, n
    for n in ("glasses", "front glasses", "Glasses",
              "view 1 glasses"):
        fails, _a = qa._alpha_gates([_stat(n)])
        assert not any("feather ghost" in f for f in fails), n
    fails, _a = qa._alpha_gates([_stat("glassesXYZ")])
    assert any("feather ghost" in f for f in fails), fails

    # gate 11 structural cover counts back/front hair (the old
    # view-strip read them as unknown "hair") and view-N layers
    def _plate(x0, x1):
        a = np.zeros((10, 20, 4), np.uint8)
        a[:, x0:x1, 3] = 255
        return a
    _stats, cover, structural = qa._alpha_stats_and_cover(
        {}, [("back hair", _plate(0, 10)),
             ("front hair", _plate(0, 10)),
             ("view 1 topwear", _plate(5, 15)),
             ("front background", _plate(0, 20))], 20, 10)
    assert int((cover >= 2).sum()) == 100, cover
    assert int((structural >= 2).sum()) == 100, structural

    # missing-leg presence by canonical base; a twin alone is
    # not a leg layer
    for names in ({"leg"}, {"legs"}, {"Leg-l"}, {"leg piece 01"},
                  {"front leg-r"}):
        assert qa.missing_leg_layers(
            "front", names, 900, 1000, 1000) is None, names
    for names in ({"footwear"}, {"footwear piece 01"},
                  {"Footwear-l"}, {"leg-xyz"},
                  {"leg-l_inpainted"}, {"topwear"}):
        assert qa.missing_leg_layers(
            "front", names, 900, 1000, 1000), names

    # end to end: brown view-prefixed eyewhite flags gate 7,
    # lookalike does not; capitalised Face flags iris-in-face
    brown = (120, 80, 50, 255)
    spec = _clean_spec()
    del spec["eyewhite-l"]
    spec["front eyewhite-l"] = [(brown, (82, 62, 98, 74))]
    res = qa.analyse(_make_result(spec))
    assert any("front eyewhite-l" in f and "not white" in f
               for f in res["fail_flags"]), res["fail_flags"]
    spec = _clean_spec()
    spec["eyewhiteXYZ"] = [(brown, (160, 250, 176, 262))]
    res = qa.analyse(_make_result(spec))
    assert not any("not white" in f for f in res["fail_flags"]), \
        res["fail_flags"]
    spec = _clean_spec()
    spec["Face"] = [(BLUE, (75, 45, 145, 115))]
    del spec["face"]
    res = qa.analyse(_make_result(spec))
    assert any("iris pixels remain" in f for f in res["flags"]), \
        res["flags"]

    # strand pool: a view-prefixed strand pools (its median
    # appends as a hair group); a lookalike does not. Geometry
    # mirrors test_prototype_groups_hair_midpoint_anchor.
    import cv2

    def _rgb(lab):
        return tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[list(np.round(lab).astype(int))]]),
            cv2.COLOR_Lab2RGB)[0, 0])
    pale = np.array([226., 128., 130.])
    pink = np.array([135., 155., 124.])
    strand_lab = np.array([181., 134., 128.])

    def _view(strand_name):
        h, w = 200, 100
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = _rgb([160., 128., 132.])
        layers = {}
        bh = np.zeros((h, w), dtype=bool)
        bh[0:120, 0:50] = True
        img[bh] = _rgb(pale)
        pk = np.zeros((h, w), dtype=bool)
        pk[0:30, 50:100] = True
        bh |= pk
        img[pk] = _rgb(pink)
        layers["back hair"] = bh
        fa = np.zeros((h, w), dtype=bool)
        fa[30:60, 50:100] = True
        img[fa] = _rgb([205., 143., 138.])
        layers["face"] = fa
        tw = np.zeros((h, w), dtype=bool)
        tw[60:200, 50:100] = True
        layers["topwear"] = tw
        lg = np.zeros((h, w), dtype=bool)
        lg[120:160, 0:50] = True
        img[lg] = _rgb([140., 128., 130.])
        layers["leg-l"] = lg
        ft = np.zeros((h, w), dtype=bool)
        ft[160:200, 0:50] = True
        img[ft] = _rgb([145., 128., 133.])
        layers["footwear-l"] = ft
        st = np.zeros((h, w), dtype=bool)
        st[100:130, 60:80] = True
        img[st] = _rgb(strand_lab)
        layers[strand_name] = st
        return {n: (m, img.copy()) for n, m in layers.items()}
    for name, pooled in (("Hair strand 01", True),
                         ("front Hair strand 01", True),
                         ("hair strandXYZ", False)):
        groups = qa._prototype_groups(_view(name))
        has_pool = any(
            "hair" in g["members"]
            and np.allclose(g["proto"], strand_lab, atol=6.0)
            for g in groups)
        assert has_pool == pooled, (name, [g["proto"]
                                           for g in groups])


def test_figure_arm_anchor_and_scene_exemptions_resolve_taxonomy():
    # Loop cycle 5239: the last literal manifest-facing name
    # checks in qa -- the figure union in _prototype_groups /
    # _strict_gates, the skin-anchor face/neck lookup, gate 3's
    # arm/sleeve area, gate 10's empty/tiny scene exemption and
    # the plate loader's detached-debris scene exemption --
    # keyed exact "background"/"prop"/"face"/"neck"/"arm-l"
    # spellings. A capitalised full-canvas Background counted
    # as figure (diluting every size cap), a view-prefixed or
    # piece-numbered arm (96 stored arm/sleeve variant layers)
    # read as a missing arm, a capitalised Face (37 stored
    # face/neck variants) left skin to the poisonable pooled
    # modal, and an empty/fragmented scene variant flagged
    # where the exact spelling was exempt. All resolve by
    # canonical base now; lookalikes stay unknown and judged.
    import numpy as np
    from amvcharsplit.split import _lab

    def _layer(rects, colour):
        a = np.zeros((H, W), bool)
        rgb = np.zeros((H, W, 3), np.uint8)
        for x0, y0, x1, y1 in rects:
            a[y0:y1, x0:x1] = True
            rgb[y0:y1, x0:x1] = colour
        return a, rgb

    # _base_layers: exact plate wins over pieces, pieces alone
    # union, twins and lookalikes are not the plate
    view = {"Face": _layer([(0, 0, 10, 10)], SKIN[:3]),
            "face piece 01": _layer([(20, 0, 30, 10)], SKIN[:3]),
            "face_inpainted": _layer([(40, 0, 50, 10)], SKIN[:3]),
            "faceXYZ": _layer([(60, 0, 70, 10)], SKIN[:3])}
    assert [n for n, _a, _r in qa._base_layers(view, "face")] == \
        ["Face"]
    del view["Face"]
    assert [n for n, _a, _r in qa._base_layers(view, "face")] == \
        ["face piece 01"]
    assert qa._base_layers({"view 2 neck": view["face piece 01"]},
                           "neck")

    # figure excludes scene variants (giant footwear judged
    # against the character, not character+background), and
    # gate 3 sees view-prefixed/piece arms on their sides
    view = {
        "Background": _layer([(0, 0, W, H)], (10, 10, 10)),
        "Prop piece 01": _layer([(0, 260, 60, H)], (20, 20, 20)),
        "back hair": _layer([(5, 5, 55, 120)], HAIR[:3]),
        "Face": _layer([(75, 45, 145, 115)], SKIN[:3]),
        "Neck": _layer([(95, 120, 125, 140)], SKIN[:3]),
        "front arm-l": _layer([(5, 150, 25, 240)], SKIN[:3]),
        "Arm-r piece 01": _layer([(175, 150, 195, 240)],
                                 SKIN[:3]),
        "topwear": _layer([(70, 150, 150, 200)], BLUE[:3]),
        "leg-l": _layer([(85, 210, 100, 285)], GREY[:3]),
        "leg-r": _layer([(120, 210, 135, 285)], GREY[:3]),
        "footwear-l": _layer([(70, 250, 170, 298)], DARK[:3]),
    }
    fails, _warns = qa._strict_gates(view)
    assert not any("missing: no arm" in f for f in fails), fails
    assert any("footwear-l" in f and "too large" in f
               for f in fails), fails
    # a twin alone is still no arm
    twin = dict(view)
    del twin["front arm-l"]
    twin["arm-l_inpainted"] = _layer([(5, 150, 25, 240)],
                                     SKIN[:3])
    fails, _warns = qa._strict_gates(twin)
    assert any("arm-l missing" in f for f in fails), fails

    # skin anchor is the capitalised face plate, not the
    # pooled modal of the much larger dark arms
    view = {
        "back hair": _layer([(5, 5, 55, 120)], HAIR[:3]),
        "Face": _layer([(75, 45, 145, 115)], SKIN[:3]),
        "arm-l": _layer([(5, 150, 65, 290)], (120, 80, 60)),
        "arm-r": _layer([(135, 150, 195, 290)], (120, 80, 60)),
        "topwear": _layer([(70, 150, 130, 200)], BLUE[:3]),
    }
    skin = next(g for g in qa._prototype_groups(view)
                if "skin" in g["members"])
    face_lab = _lab(np.uint8([[SKIN[:3]]]))[0, 0]
    assert np.allclose(skin["proto"], face_lab, atol=1.0), skin

    # gate 10: scene variants exempt from empty/tiny, lookalike
    # and non-string names still flag (empty, and since cycle
    # 5276 also as unknown sections)
    records = [({"name": n, "file": f"layers/{i}.png"}, 0, None)
               for i, n in enumerate(
                   ["prop piece 01", "Background", "view 2 prop",
                    "backgroundXYZ", "topwear", None])]
    fails = qa._structural_gates({}, records)
    assert len(fails) == 5, fails
    assert sum("empty layer" in f for f in fails) == 3, fails
    assert sum("unknown section" in f for f in fails) == 2, fails
    assert not any(n in f for f in fails for n in
                   ("prop piece 01", "Background", "view 2 prop")), \
        fails

    # end to end: renamed clean character still passes, and a
    # fragmented scene variant is not detached debris while a
    # fragmented lookalike is
    spec = _clean_spec()
    spec["Face"] = spec.pop("face")
    spec["Neck"] = spec.pop("neck")
    spec["front arm-l"] = spec.pop("arm-l")
    spec["Arm-r piece 01"] = spec.pop("arm-r")
    res = qa.analyse(_make_result(spec))
    assert res["verdict"] == "pass", res["fail_flags"]
    frag = [(GREY, (0, 0, 20, 50))] + [
        (GREY, (100, 100 + i * 20, 111, 104 + i * 20))
        for i in range(4)]
    for name, flagged in (("front background", False),
                          ("backgroundXYZ", True)):
        spec = _clean_spec()
        spec[name] = frag
        res = qa.analyse(_make_result(spec))
        assert any("detached debris" in f for f in res["flags"]) \
            == flagged, (name, res["flags"])


def test_structural_references_resolve_through_taxonomy():
    # loop cycle 5257: gate 10 matched parent/composite_order
    # references by exact spelling and gate 11 scoped its
    # composite cover the same way, although every consumer
    # (aeplan 5250, prototypes 5254, cel-complete 5255)
    # resolves a reference in another emitted spelling of the
    # same section.  A healthy variant-spelled manifest FAILed
    # as dangling parents + composite mismatch with an empty
    # composite cover, while a variant-spelled self-parent /
    # parent cycle, one section listed twice under two
    # spellings and a capitalised _INPAINTED twin in composite
    # slipped past.  Stored probe: 0 variant-resolvable among
    # 7,687 parents / 9,266 composite entries across 488
    # scratch manifests, so stored scores are unchanged.
    canvas = {"canvas": {"width": 100, "height": 100}}
    healthy = [
        ({"name": "face", "file": "a.png", "parent": None,
          "z": 10, "in_composite": True}, 1000, None),
        ({"name": "bottomwear", "file": "b.png", "parent": None,
          "z": 20, "in_composite": True}, 1000, None),
        ({"name": "iris-l (full circle)", "file": "c.png",
          "parent": "Face", "z": 30, "in_composite": True},
         1000, None),
        ({"name": "belt", "file": "d.png", "parent": "skirt",
          "z": 40, "in_composite": True}, 1000, None),
    ]
    man = dict(canvas, composite_order=["Face", "skirt",
                                        "iris-l", "belt"])
    assert qa._structural_gates(man, healthy) == []
    # variant-spelled self-parent and parent cycle are named
    # as what they are, not as missing layers
    bad = [
        ({"name": "face", "file": "a.png", "parent": "Face",
          "z": 10}, 1000, None),
        ({"name": "neck", "file": "b.png", "parent": "topwear",
          "z": 20}, 1000, None),
        ({"name": "topwear", "file": "c.png", "parent": "Neck",
          "z": 30}, 1000, None),
    ]
    joined = "\n".join(qa._structural_gates(canvas, bad))
    assert "face parents itself" in joined, joined
    assert "neck is in a parent cycle" in joined, joined
    assert "missing" not in joined, joined
    # one section listed twice under two spellings is a
    # duplicate, and a capitalised twin entry is a twin
    dup = [
        ({"name": "face", "file": "a.png", "z": 10,
          "in_composite": True}, 1000, None),
        ({"name": "face_inpainted", "file": "b.png", "z": 5,
          "in_composite": False}, 1000, None),
    ]
    man = dict(canvas, composite_order=["face", "Face",
                                        "face_INPAINTED"])
    joined = "\n".join(qa._structural_gates(man, dup))
    assert "duplicates ['Face']" in joined, joined
    assert "_inpainted twins in composite" in joined, joined
    assert "face_INPAINTED" in joined, joined
    # ambiguous (both spellings shipped), lookalike and
    # view-mismatch references still name nothing sound
    amb = [
        ({"name": "Face", "file": "a.png", "z": 1}, 1000, None),
        ({"name": "face", "file": "b.png", "z": 2}, 1000, None),
        ({"name": "nose", "file": "c.png", "parent": "FACE",
          "z": 3}, 1000, None),
        ({"name": "mouth", "file": "d.png",
          "parent": "faceplate", "z": 4}, 1000, None),
        ({"name": "blush-l", "file": "e.png",
          "parent": "front face", "z": 5}, 1000, None),
    ]
    man = dict(canvas, composite_order=["FACE"])
    joined = "\n".join(qa._structural_gates(man, amb))
    assert "nose -> ambiguous 'FACE'" in joined, joined
    assert "mouth -> missing 'faceplate'" in joined, joined
    assert "blush-l -> missing 'front face'" in joined, joined
    assert "names ambiguous layer ['FACE']" in joined, joined
    # gate 11: variant-spelled composite entries scope their
    # layers into the cover audit (25px double-claimed, not 0)
    import numpy as np
    arr = np.zeros((10, 10, 4), dtype=np.uint8)
    arr[:5, :5] = [200, 0, 0, 255]
    arr2 = np.zeros((10, 10, 4), dtype=np.uint8)
    arr2[:5, :5] = [0, 0, 200, 255]
    _stats, cover, _structural = qa._alpha_stats_and_cover(
        {"composite_order": ["Face", "Topwear"]},
        [("face", arr), ("topwear", arr2)], 10, 10)
    assert int((cover >= 2).sum()) == 25, cover


def test_unknown_or_combined_section_fails_structural_gate():
    # Loop cycle 5276: every prototype judge learned to name an
    # unknown layer (5264-5275), but strict QA itself never did --
    # a clean character whose strand was renamed "front hair
    # combined" (or bare "hair", "prop-x", an unknown twin)
    # PASSed with zero flags, so a joined piece could clear the
    # gate a PASS / VERSION bump rests on. Gate 10 now fails a
    # usable unknown section and a recorded multi-constituent
    # combine even under a known name; view-N labels, recorded-
    # gap bases and a single-constituent rename stay clean, a
    # duplicate unknown flags once, and an unusable unknown
    # plate is named for its plate only.
    import shutil
    for name in ("front hair combined", "hair", "prop-x",
                 "front hair combined_inpainted",
                 "view 2 hair combined"):
        spec = _clean_spec()
        spec[name] = spec.pop("Hair strand 01")
        res = qa.analyse(_make_result(spec))
        assert res["verdict"] == "fail", name
        assert res["fail_flags"] == [
            f"{name!r}: unknown section (combined/lookalike "
            "name, pixels unaccounted) -- structural gate"], \
            (name, res["fail_flags"])
    for name, colour in (("view 2 hair strand 01", HAIR),
                         ("handwear", SKIN)):
        spec = _clean_spec()
        rect = spec.pop("Hair strand 01")[0][1]
        spec[name] = [(colour, rect)]
        res = qa.analyse(_make_result(spec))
        assert res["verdict"] == "pass", (name, res["fail_flags"])

    def _with_strand_record(extra):
        tmp = _make_result(_clean_spec())
        path = os.path.join(tmp, "manifest.json")
        man = json.load(open(path))
        for rec in man["layers"]:
            if rec["name"] == "Hair strand 01":
                rec.update(extra)
        json.dump(man, open(path, "w"))
        return qa.analyse(tmp)
    res = _with_strand_record(
        {"kind": "combined",
         "combined_from": ["hair strand 01", "hair strand 02"]})
    assert res["verdict"] == "fail"
    assert any("combined layer of" in f and "joined piece" in f
               for f in res["fail_flags"]), res["fail_flags"]
    res = _with_strand_record({"kind": "combined"})
    assert res["verdict"] == "fail", res["fail_flags"]
    res = _with_strand_record(
        {"kind": "combined", "combined_from": ["hair strand 01"]})
    assert res["verdict"] == "pass", res["fail_flags"]

    # duplicate unknown: duplicate flag + unknown flag once
    spec = _clean_spec()
    spec["hair combined"] = spec.pop("Hair strand 01")
    tmp = _make_result(spec)
    path = os.path.join(tmp, "manifest.json")
    man = json.load(open(path))
    dup = dict(man["layers"][-1], file="layers/dup.png")
    shutil.copy(os.path.join(tmp, man["layers"][-1]["file"]),
                os.path.join(tmp, dup["file"]))
    man["layers"].append(dup)
    json.dump(man, open(path, "w"))
    res = qa.analyse(tmp)
    assert sum("unknown section" in f
               for f in res["fail_flags"]) == 1, res["fail_flags"]
    # unusable unknown plate: named for its plate only
    tmp = _make_result(spec)
    man = json.load(open(os.path.join(tmp, "manifest.json")))
    with open(os.path.join(tmp, man["layers"][-1]["file"]),
              "wb") as f:
        f.write(b"not a png")
    res = qa.analyse(tmp)
    assert res["verdict"] == "fail"
    assert not any("unknown section" in f
                   for f in res["fail_flags"]), res["fail_flags"]
    assert any("unreadable" in f for f in res["fail_flags"])


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
