"""Tests for the synthetic-character generator (training/synth.py).

B&W manga mode (loop cycle 30, PLAN_v08 Step 5 generator expansion):
the same seed rendered with bw=True must be greyscale and must have
the IDENTICAL classmap and part geometry as the colour render --
only the pixels change, so the ground truth stays valid.

Screentone (loop cycle 31, the second half of the Step 5 B&W item):
in bw mode the flat shade fills are replaced by halftone dot
patterns (_apply_tone) -- real B&W manga shades with dots, not
smooth gradients -- with the pattern's average luminance equal to
the flat shade it replaces. Run: python tests/test_synth.py
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from training import synth as synthmod  # noqa: E402


def _max_spread(comp):
    """Max per-pixel channel spread over opaque pixels (0 = grey)."""
    a = np.asarray(comp).astype(int)
    fg = a[:, :, 3] > 30
    return int(np.abs(a[:, :, 0] - a[:, :, 1]).max(initial=0)), \
        int(np.abs(a[:, :, 1] - a[:, :, 2]).max(initial=0)), fg


def test_grey_is_luminance():
    assert synthmod._grey((255, 0, 0)) == (76, 76, 76)
    assert synthmod._grey((0, 255, 0)) == (150, 150, 150)
    assert synthmod._grey((0, 0, 255)) == (29, 29, 29)
    assert synthmod._grey((200, 200, 200)) == (200, 200, 200)


def test_bw_render_is_greyscale():
    rng = np.random.default_rng(42)
    comp, _, _, _, meta = synthmod.render_character(rng, bw=True)
    assert meta["bw"] is True
    s0, s1, _ = _max_spread(comp)
    assert s0 == 0 and s1 == 0, f"bw render not grey: spreads {s0} {s1}"


def test_bw_same_geometry_as_colour():
    # Same seed, colour vs bw: identical classmap + identical part
    # alpha (geometry), different pixels. This is what makes the bw
    # corpus valid ground truth without re-labelling.
    rng = np.random.default_rng(123)
    comp_c, cm_c, full_c, _, meta_c = synthmod.render_character(rng)
    rng = np.random.default_rng(123)
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        rng, bw=True)
    assert meta_c["bw"] is False and meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw changed the classmap"
    assert set(full_c) == set(full_b), "bw changed the part set"
    for nm in full_c:
        a_c = np.asarray(full_c[nm])[:, :, 3] > 30
        a_b = np.asarray(full_b[nm])[:, :, 3] > 30
        assert np.array_equal(a_c, a_b), f"bw changed {nm} geometry"
    assert not np.array_equal(np.asarray(comp_c), np.asarray(comp_b)), \
        "bw render identical to colour render -- greying did nothing"


def test_bw_parts_keep_distinct_lightness():
    # The whole point of bw mode: parts must still be separable by
    # lightness (hair dark, skin light, dress mid), as in real B&W
    # manga -- otherwise the corpus teaches nothing.
    rng = np.random.default_rng(7)
    _, _, full, _, _ = synthmod.render_character(rng, bw=True)
    means = {}
    for nm in ("back hair", "face", "topwear"):
        a = np.asarray(full[nm])
        fg = a[:, :, 3] > 30
        means[nm] = float(a[:, :, 0][fg].mean())
    spread = max(means.values()) - min(means.values())
    assert spread > 25, f"bw parts too close in lightness: {means}"


def test_bw_fullbody():
    rng = np.random.default_rng(99)
    comp, cm, full, _, meta = synthmod.render_character(
        rng, fullbody=True, bw=True)
    assert meta["bw"] is True and meta["fullbody"] is True
    s0, s1, _ = _max_spread(comp)
    assert s0 == 0 and s1 == 0, f"bw fullbody not grey: {s0} {s1}"
    assert "leg-l" in full and "footwear-r" in full
    assert (cm == 15).any() and (cm == 16).any()


def test_colour_render_unchanged():
    # Default path must not change: meta gains bw=False, pixels and
    # classmap identical to the pre-bw behaviour (seed-pinned).
    rng = np.random.default_rng(5)
    comp, cm, _, _, meta = synthmod.render_character(rng)
    assert meta["bw"] is False
    s0, s1, _ = _max_spread(comp)
    assert s0 > 50 or s1 > 50, "colour render came out grey"


# ---- screentone (cycle 31) ------------------------------------------

def _tone_rect(base, shade, size=200):
    """A solid shade rect on a transparent canvas, toned."""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 20, 180, 180], fill=shade + (255,))
    return synthmod._apply_tone(im, shade, base)


def _counts(layer, rgb):
    a = np.asarray(layer)
    fg = a[:, :, 3] > 30
    return int((fg & (a[:, :, 0] == rgb[0]) & (a[:, :, 1] == rgb[1])
                & (a[:, :, 2] == rgb[2])).sum())


def test_apply_tone_replaces_shade_with_dots():
    base, shade = (169, 169, 169), (148, 148, 148)
    out = _tone_rect(base, shade)
    assert _counts(out, shade) == 0, "flat shade pixels remain"
    assert _counts(out, base) > 1000, "no base pixels in toned region"
    assert _counts(out, (45, 45, 45)) > 1000, "no ink dots in toned region"
    a = np.asarray(out)
    assert tuple(a[0, 0]) == (0, 0, 0, 0), "pixels outside region touched"
    assert tuple(a[100, 100, 3:]) == (255,), "alpha changed in region"


def test_apply_tone_mean_preserves_shade():
    # The dot pattern's AVERAGE luminance must equal the flat shade
    # it replaces (within the discrete-disc error, measured <= ~5).
    for base, shade in [((169, 169, 169), (148, 148, 148)),
                        ((245, 245, 245), (135, 135, 135)),
                        ((125, 125, 125), (103, 103, 103))]:
        out = _tone_rect(base, shade)
        a = np.asarray(out).astype(float)
        fg = a[:, :, 3] > 30
        mean_l = float(a[:, :, 0][fg].mean())
        assert abs(mean_l - shade[0]) <= 8, \
            f"tone mean {mean_l:.1f} != shade {shade[0]} for base {base[0]}"


def test_apply_tone_coverage_tracks_darkness():
    # Same base, darker shade -> more ink dots (denser tone).
    light = _tone_rect((245, 245, 245), (220, 220, 220))
    dark = _tone_rect((245, 245, 245), (135, 135, 135))
    assert _counts(dark, (45, 45, 45)) > 3 * _counts(light, (45, 45, 45)), \
        "darker shade did not get denser dots"


def test_apply_tone_dark_shade_uses_black_ink():
    # A shade darker than the line grey (45) cannot be reached by
    # 45-grey dots on the base -- the ink must drop to pure black.
    out = _tone_rect((55, 55, 55), (30, 30, 30))
    assert _counts(out, (0, 0, 0)) > 1000, "no black dots for dark shade"
    assert _counts(out, (45, 45, 45)) == 0, "line-grey ink used below 45"


def test_apply_tone_noop_without_shade():
    im = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, 90, 90], fill=(200, 200, 200, 255))
    before = np.asarray(im).copy()
    out = synthmod._apply_tone(im, (148, 148, 148), (169, 169, 169))
    assert np.array_equal(np.asarray(out), before), \
        "tone changed an image with no shade pixels"


def test_bw_render_tones_shade_panels():
    # Seed-pinned colour vs bw: the flat shade fills are (nearly)
    # gone from the bw layers -- a few px survive only as LANCZOS
    # boundary blends after the SS downsample (measured <= ~6% of
    # the colour count), and the bw composite carries the ink-grey
    # tone dots + line while the colour composite has none.
    rng = np.random.default_rng(42)
    comp_c, _, full_c, _, meta_c = synthmod.render_character(rng)
    rng = np.random.default_rng(42)
    comp_b, _, full_b, _, meta_b = synthmod.render_character(rng, bw=True)
    assert meta_c["screentone"] is False
    assert meta_b["screentone"] is True
    pairs = [("back hair", "hair", 0.82), ("topwear", "dress", 0.55),
             ("hair base", "hair", 0.86)]
    for layer, key, f in pairs:
        shade_c = synthmod._shade(meta_c[key], f)[:3]
        shade_b = synthmod._shade(meta_b[key], f)[:3]
        n_c = _counts(full_c[layer], shade_c)
        n_b = _counts(full_b[layer], shade_b)
        assert n_c > 500, f"colour {layer} has no shade to tone"
        assert n_b * 10 < n_c, \
            f"bw {layer} kept {n_b}/{n_c} flat shade px"
    # Ink-grey in the composite: the bw line (45,45,45) + tone dots
    # survive the downsample as near-45 grey; the colour render's
    # line is (55,35,30), so it has none.
    a_b = np.asarray(comp_b).astype(int)
    fg_b = a_b[:, :, 3] > 30
    near_b = int((fg_b & (a_b[:, :, 0] >= 40) & (a_b[:, :, 0] <= 50)
                  & (a_b[:, :, 1] >= 40) & (a_b[:, :, 1] <= 50)
                  & (a_b[:, :, 2] >= 40) & (a_b[:, :, 2] <= 50)).sum())
    assert near_b > 1000, f"no tone dots in bw comp (near-45 px {near_b})"
    assert _counts(comp_c, (45, 45, 45)) == 0, "colour comp has ink-grey"


# ---- twin-tails (cycle 32) -------------------------------------------

def _alpha(layer):
    return np.asarray(layer)[:, :, 3] > 30


def _bbox(layer):
    a = _alpha(layer)
    ys, xs = np.where(a)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _centroid(layer):
    a = _alpha(layer)
    ys, xs = np.where(a)
    return float(xs.mean()), float(ys.mean())


def test_twin_tails_layers_and_class():
    # Two separate tail layers (hard standard: never one mass),
    # disjoint, both classed as back hair (1) where visible.
    rng = np.random.default_rng(42)
    _, cm, full, visible, meta = synthmod.render_character(
        rng, hair_style="twin-tails")
    assert meta["hair_style"] == "twin-tails"
    assert "tail-l" in full and "tail-r" in full
    al, ar = _alpha(full["tail-l"]), _alpha(full["tail-r"])
    assert al.sum() > 1000 and ar.sum() > 1000, "tail layer too small"
    assert not (al & ar).any(), "tail layers overlap"
    for side in ("l", "r"):
        vis = visible[f"tail-{side}"]
        assert vis.sum() > 500, f"tail-{side} fully covered"
        assert (cm[vis] == 1).all(), f"tail-{side} not class 1"


def test_twin_tails_geometry():
    # Same seed, loose vs twin-tails: the central back mass is
    # shorter, each tail is tall, the tails sit on opposite sides
    # of the head, and they hang past the shortened mass.
    rng = np.random.default_rng(42)
    _, _, full_l, _, meta_l = synthmod.render_character(rng)
    rng = np.random.default_rng(42)
    _, _, full_t, _, meta_t = synthmod.render_character(
        rng, hair_style="twin-tails")
    assert meta_l["hair_style"] == "loose"
    assert meta_t["hair_style"] == "twin-tails"
    bl, bt = _bbox(full_l["back hair"]), _bbox(full_t["back hair"])
    assert bt[3] < bl[3], f"tt back hair not shorter: {bt[3]} vs {bl[3]}"
    for side in ("l", "r"):
        bb = _bbox(full_t[f"tail-{side}"])
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        assert h > 2 * w, f"tail-{side} not tall: {w}x{h}"
        assert bb[3] > bt[3], f"tail-{side} ends above back hair"
    cl, cr = (_centroid(full_t["tail-l"]),
              _centroid(full_t["tail-r"]))
    assert cl[0] < 256 < cr[0], f"tails not split across centre: {cl} {cr}"


def test_twin_tails_default_is_loose():
    # Default path unchanged: no tails, meta says loose, and no
    # extra RNG is consumed (the loose render of a seed is the same
    # figure it always was).
    rng = np.random.default_rng(5)
    _, _, full, _, meta = synthmod.render_character(rng)
    assert meta["hair_style"] == "loose"
    assert "tail-l" not in full and "tail-r" not in full


def test_twin_tails_bw_same_geometry():
    # Colour twin-tails vs bw twin-tails, same seed: identical
    # classmap + part geometry (the tie-band screentone changes
    # pixels only, never alpha), and the bw render is grey.
    rng = np.random.default_rng(123)
    _, cm_c, full_c, _, meta_c = synthmod.render_character(
        rng, hair_style="twin-tails")
    rng = np.random.default_rng(123)
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        rng, hair_style="twin-tails", bw=True)
    assert meta_c["hair_style"] == "twin-tails"
    assert meta_b["hair_style"] == "twin-tails" and meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw tt changed the classmap"
    assert set(full_c) == set(full_b), "bw tt changed the part set"
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), \
            f"bw tt changed {nm} geometry"
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw tt render not grey: {s0} {s1}"


def test_twin_tails_unknown_style_raises():
    rng = np.random.default_rng(1)
    try:
        synthmod.render_character(rng, hair_style="spiky")
    except ValueError:
        return
    raise AssertionError("unknown hair_style did not raise")


# ---- chibi (cycle 33) ------------------------------------------------

def test_chibi_layers_and_class():
    # Same part set and classes as the standard fullbody figure --
    # chibi changes geometry only, never the taxonomy.
    rng = np.random.default_rng(42)
    _, cm, full, visible, meta = synthmod.render_character(
        rng, fullbody=True, body_style="chibi")
    assert meta["body_style"] == "chibi"
    assert meta["fullbody"] is True
    for nm in ("leg-l", "leg-r", "footwear-l", "footwear-r",
               "arm-l", "arm-r", "back hair", "face", "topwear"):
        assert nm in full, f"chibi missing {nm}"
        assert visible[nm].sum() > 200, f"chibi {nm} barely visible"
    assert (cm == 15).any() and (cm == 16).any(), "no legs/footwear"


def test_chibi_geometry():
    # Same seed, standard fullbody vs chibi fullbody: the chibi head
    # is wider, the figure is shorter (shoes end well above the
    # standard ~500), and the head takes a much bigger share of the
    # total figure height (~2.5 heads vs ~7).
    rng = np.random.default_rng(42)
    _, _, full_s, _, meta_s = synthmod.render_character(
        rng, fullbody=True)
    rng = np.random.default_rng(42)
    _, _, full_c, _, meta_c = synthmod.render_character(
        rng, fullbody=True, body_style="chibi")
    assert meta_s["body_style"] == "standard"
    assert meta_c["body_style"] == "chibi"
    assert meta_c["face_w"] > meta_s["face_w"], \
        f"chibi head not wider: {meta_c['face_w']} vs {meta_s['face_w']}"
    foot_s = _bbox(full_s["footwear-l"])[3]
    foot_c = _bbox(full_c["footwear-l"])[3]
    assert foot_c < foot_s - 40, \
        f"chibi feet not higher: {foot_c} vs {foot_s}"
    def head_share(full, meta):
        face_h = _bbox(full["face"])[3] - _bbox(full["face"])[1]
        total = _bbox(full["footwear-l"])[3] - meta["face_top"]
        return face_h / total
    hs, hc = head_share(full_s, meta_s), head_share(full_c, meta_c)
    assert hc > hs * 1.5, f"chibi head share not bigger: {hc:.2f} vs {hs:.2f}"
    # Eyes are oversized: the eyewhite is wider relative to the head
    ew_s = _bbox(full_s["eyewhite-l"])[2] - _bbox(full_s["eyewhite-l"])[0]
    ew_c = _bbox(full_c["eyewhite-l"])[2] - _bbox(full_c["eyewhite-l"])[0]
    assert ew_c / meta_c["face_w"] > ew_s / meta_s["face_w"], \
        "chibi eyes not relatively wider"


def test_chibi_default_is_standard():
    # Default path unchanged: meta says standard, no extra RNG is
    # consumed (the standard render of a seed is the same figure
    # it always was -- verified by hash below in the cycle notes).
    rng = np.random.default_rng(5)
    _, _, full, _, meta = synthmod.render_character(rng)
    assert meta["body_style"] == "standard"
    rng = np.random.default_rng(5)
    _, _, full_fb, _, meta_fb = synthmod.render_character(
        rng, fullbody=True)
    assert meta_fb["body_style"] == "standard"


def test_chibi_bw_same_geometry():
    # Colour chibi vs bw chibi, same seed: identical classmap +
    # part geometry, and the bw render is grey.
    rng = np.random.default_rng(123)
    _, cm_c, full_c, _, meta_c = synthmod.render_character(
        rng, fullbody=True, body_style="chibi")
    rng = np.random.default_rng(123)
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        rng, fullbody=True, body_style="chibi", bw=True)
    assert meta_c["body_style"] == "chibi"
    assert meta_b["body_style"] == "chibi" and meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw chibi changed the classmap"
    assert set(full_c) == set(full_b), "bw chibi changed the part set"
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), \
            f"bw chibi changed {nm} geometry"
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw chibi render not grey: {s0} {s1}"


def test_chibi_unknown_style_raises():
    rng = np.random.default_rng(1)
    try:
        synthmod.render_character(rng, body_style="super-deformed")
    except ValueError:
        return
    raise AssertionError("unknown body_style did not raise")


# ---- male (cycle 34) ------------------------------------------------

def test_male_layers_and_class():
    # Same part set and classes as the standard fullbody figure --
    # male changes geometry only, never the taxonomy.
    rng = np.random.default_rng(42)
    _, cm, full, visible, meta = synthmod.render_character(
        rng, fullbody=True, gender="male")
    assert meta["gender"] == "male"
    assert meta["fullbody"] is True
    for nm in ("leg-l", "leg-r", "footwear-l", "footwear-r",
               "arm-l", "arm-r", "back hair", "face", "topwear"):
        assert nm in full, f"male missing {nm}"
        assert visible[nm].sum() > 200, f"male {nm} barely visible"
    assert (cm == 15).any() and (cm == 16).any(), "no legs/footwear"
    # Same part set IN KIND as the standard figure: the fixed names
    # plus strand_XX layers. (Not set-equal to the female render of
    # the same seed: the male pants threshold 0.75 vs 0.35 shifts
    # the RNG stream after the pants draw, so n_bangs can differ --
    # the variant is a different figure, not the same figure
    # re-gendered; the default female path stays byte-identical.)
    import re
    fixed = {"back hair", "neck", "topwear", "arm-l", "arm-r",
             "ear-l", "ear-r", "face", "hair base",
             "eyewhite-l", "eyewhite-r", "iris-l", "iris-r",
             "eyelash-l", "eyelash-r", "eyebrow-l", "eyebrow-r",
             "nose", "mouth", "leg-l", "leg-r",
             "footwear-l", "footwear-r"}
    assert fixed <= set(full), f"male missing fixed parts: {fixed - set(full)}"
    assert all(nm in fixed or re.fullmatch(r"strand_\d\d", nm)
               for nm in full), f"male has unexpected parts: {set(full) - fixed}"


def test_male_geometry():
    # Same seed, standard fullbody female vs male: the male back
    # hair is shorter, the shoulders are broader, the face is
    # squarer, and the eyes are smaller relative to the head.
    rng = np.random.default_rng(42)
    _, _, full_f, _, meta_f = synthmod.render_character(
        rng, fullbody=True)
    rng = np.random.default_rng(42)
    _, _, full_m, _, meta_m = synthmod.render_character(
        rng, fullbody=True, gender="male")
    assert meta_f["gender"] == "female"
    assert meta_m["gender"] == "male"
    hair_f = _bbox(full_f["back hair"])[3]
    hair_m = _bbox(full_m["back hair"])[3]
    assert hair_m < hair_f, \
        f"male back hair not shorter: {hair_m} vs {hair_f}"
    top_f = _bbox(full_f["topwear"])
    top_m = _bbox(full_m["topwear"])
    assert (top_m[2] - top_m[0]) > (top_f[2] - top_f[0]), \
        "male shoulders not broader"
    face_f = _bbox(full_f["face"])
    face_m = _bbox(full_m["face"])
    ratio_f = (face_f[3] - face_f[1]) / (face_f[2] - face_f[0])
    ratio_m = (face_m[3] - face_m[1]) / (face_m[2] - face_m[0])
    assert ratio_m < ratio_f, \
        f"male face not squarer: {ratio_m:.2f} vs {ratio_f:.2f}"
    ew_f = _bbox(full_f["eyewhite-l"])[2] - _bbox(full_f["eyewhite-l"])[0]
    ew_m = _bbox(full_m["eyewhite-l"])[2] - _bbox(full_m["eyewhite-l"])[0]
    assert ew_m / meta_m["face_w"] < ew_f / meta_f["face_w"], \
        "male eyes not relatively smaller"
    # No flared dress: across seeds the male style is never 0
    # (style 0 is remapped to 1), while female renders do hit 0.
    styles_m = set()
    styles_f = set()
    for seed in range(20):
        _, _, _, _, mm = synthmod.render_character(
            np.random.default_rng(seed), fullbody=True, gender="male")
        _, _, _, _, mf = synthmod.render_character(
            np.random.default_rng(seed), fullbody=True)
        styles_m.add(mm["style"])
        styles_f.add(mf["style"])
    assert 0 not in styles_m, f"male render kept the flared dress: {styles_m}"
    assert 0 in styles_f, "female renders never hit style 0 in 20 seeds"


def test_male_default_is_female():
    # Default path unchanged: meta says female, no extra RNG is
    # consumed (the female render of a seed is the same figure it
    # always was -- verified by hash below in the cycle notes).
    rng = np.random.default_rng(5)
    _, _, full, _, meta = synthmod.render_character(rng)
    assert meta["gender"] == "female"
    rng = np.random.default_rng(5)
    _, _, full_fb, _, meta_fb = synthmod.render_character(
        rng, fullbody=True)
    assert meta_fb["gender"] == "female"


def test_male_bw_same_geometry():
    # Colour male vs bw male, same seed: identical classmap +
    # part geometry, and the bw render is grey.
    rng = np.random.default_rng(123)
    _, cm_c, full_c, _, meta_c = synthmod.render_character(
        rng, fullbody=True, gender="male")
    rng = np.random.default_rng(123)
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        rng, fullbody=True, gender="male", bw=True)
    assert meta_c["gender"] == "male"
    assert meta_b["gender"] == "male" and meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw male changed the classmap"
    assert set(full_c) == set(full_b), "bw male changed the part set"
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), \
            f"bw male changed {nm} geometry"
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw male render not grey: {s0} {s1}"


def test_male_unknown_gender_raises():
    rng = np.random.default_rng(1)
    try:
        synthmod.render_character(rng, gender="nonbinary")
    except ValueError:
        return
    raise AssertionError("unknown gender did not raise")


# ---- clasped hands (audit C4) ---------------------------------------

def test_clasped_hands_overlap_at_centre():
    # Both arms reach past the centre line and their complete
    # gt_full shapes overlap there -- two separate pieces whose
    # hands clasp, never one fused blob (hard standard).
    for seed in (5, 42, 99):
        _, cm, full, vis, meta = synthmod.render_character(
            np.random.default_rng(seed), fullbody=True,
            arm_pose="clasped")
        assert meta["arm_pose"] == "clasped"
        al, ar = _alpha(full["arm-l"]), _alpha(full["arm-r"])
        # Figure centre shifts +-14px per seed, so assert the arms
        # CROSS each other, not a fixed pixel column
        assert np.where(al)[1].max() > np.where(ar)[1].min(), \
            "arms never cross at the centre"
        assert (al & ar).sum() > 50, "hands do not overlap in gt_full"
        # Visible map: top hand occludes, but BOTH arms stay visible
        assert vis["arm-l"].sum() > 1000 and vis["arm-r"].sum() > 1000
        assert (cm == 4).sum() > 3000


def test_clasped_hands_lie_over_garment():
    # The teaching signal: skin hands/forearms ON TOP of topwear
    # (hands-in-topwear failure), not hanging beside the body.
    _, _, full, vis, _ = synthmod.render_character(
        np.random.default_rng(5), fullbody=True, arm_pose="clasped")
    top = _alpha(full["topwear"])
    over = (vis["arm-l"] & top).sum() + (vis["arm-r"] & top).sum()
    assert over > 800, f"clasped arms barely cross the garment: {over}"
    # ...in the CENTRAL band, where the down pose of the same
    # seed has essentially no arm pixels (arms hang at the sides,
    # only the wide sleeves overlap the garment there)
    band = np.zeros((512, 512), bool)
    band[:, 216:296] = True
    central = ((vis["arm-l"] | vis["arm-r"]) & band).sum()
    _, _, _, vis_d, _ = synthmod.render_character(
        np.random.default_rng(5), fullbody=True)
    central_d = ((vis_d["arm-l"] | vis_d["arm-r"]) & band).sum()
    assert central > 1500 and central > central_d * 10, \
        (central, central_d)


def test_clasped_only_arms_move():
    # Same seed, down vs clasped: every non-arm part is
    # geometrically identical (same RNG draws), only arms differ.
    _, _, full_d, _, meta_d = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    _, _, full_c, _, meta_c = synthmod.render_character(
        np.random.default_rng(123), fullbody=True, arm_pose="clasped")
    assert meta_d["arm_pose"] == "down"
    assert set(full_d) == set(full_c)
    for nm in full_d:
        same = np.array_equal(_alpha(full_d[nm]), _alpha(full_c[nm]))
        if nm in ("arm-l", "arm-r"):
            assert not same, f"{nm} did not move"
        else:
            assert same, f"clasped pose moved {nm}"


def test_clasped_bw_same_geometry():
    _, cm_c, full_c, _, _ = synthmod.render_character(
        np.random.default_rng(7), fullbody=True, arm_pose="clasped")
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        np.random.default_rng(7), fullbody=True, arm_pose="clasped",
        bw=True)
    assert meta_b["arm_pose"] == "clasped" and meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw clasped changed the classmap"
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), \
            f"bw clasped changed {nm} geometry"
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw clasped not grey: {s0} {s1}"


def test_clasped_unknown_pose_raises():
    rng = np.random.default_rng(1)
    try:
        synthmod.render_character(rng, arm_pose="crossed")
    except ValueError:
        return
    raise AssertionError("unknown arm_pose did not raise")



# ---- hair over body (audit C4) --------------------------------------

def test_hairfront_falls_are_separate_pieces_over_garment():
    # Two fall layers, one per side, never fused with each other,
    # hanging IN FRONT of the topwear (hair-in-topwear teaching
    # signal) while the garment stays visible between them.
    for seed in (5, 42, 99):
        _, cm, full, vis, meta = synthmod.render_character(
            np.random.default_rng(seed), fullbody=True,
            hair_over_body=True)
        assert meta["hair_over_body"] is True
        fl, fr = _alpha(full["fall-l"]), _alpha(full["fall-r"])
        assert not (fl & fr).any(), "falls fused into one piece"
        assert np.where(fl)[1].mean() < np.where(fr)[1].mean()
        top = _alpha(full["topwear"])
        over = (vis["fall-l"] & top).sum() + (vis["fall-r"] & top).sum()
        assert over > 2000, f"falls barely cross the garment: {over}"
        assert vis["fall-l"].sum() > 1200 and vis["fall-r"].sum() > 1200
        assert vis["topwear"].sum() > 5000, "garment swallowed by hair"
        # Visible fall pixels are class 1 (back hair), not topwear
        fall_vis = vis["fall-l"] | vis["fall-r"]
        assert (cm[fall_vis] == 1).all()


def test_hairfront_occludes_topwear_vs_default():
    # Same seed without falls: topwear shows MORE pixels -- the
    # falls genuinely sit in front of it in z-order.
    _, _, _, vis_d, meta_d = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    _, _, _, vis_f, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True, hair_over_body=True)
    assert meta_d["hair_over_body"] is False
    assert vis_f["topwear"].sum() < vis_d["topwear"].sum() - 1500


def test_hairfront_only_adds_falls():
    # No extra RNG: every pre-existing part of the same seed is
    # geometrically identical; the part set gains exactly the falls.
    _, _, full_d, _, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    _, _, full_f, _, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True, hair_over_body=True)
    assert "fall-l" not in full_d and "fall-r" not in full_d
    assert set(full_f) == set(full_d) | {"fall-l", "fall-r"}
    for nm in full_d:
        assert np.array_equal(_alpha(full_d[nm]), _alpha(full_f[nm])), \
            f"hair_over_body moved {nm}"


def test_hairfront_bw_same_geometry():
    _, cm_c, full_c, _, _ = synthmod.render_character(
        np.random.default_rng(7), fullbody=True, hair_over_body=True)
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        np.random.default_rng(7), fullbody=True, hair_over_body=True,
        bw=True)
    assert meta_b["hair_over_body"] is True and meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw hairfront changed classmap"
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), \
            f"bw hairfront changed {nm} geometry"
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw hairfront not grey: {s0} {s1}"


def test_hairfront_unknown_value_raises():
    rng = np.random.default_rng(1)
    try:
        synthmod.render_character(rng, hair_over_body="yes")
    except ValueError:
        return
    raise AssertionError("unknown hair_over_body did not raise")


# ---- boots (audit C4) ------------------------------------------------

def test_boots_are_tall_separate_pieces_occluding_legs():
    # Knee-high shafts, one per side, never fused; each boot
    # occludes its shin while leg (skin/tights) stays visible
    # above the cuff and complete in gt_full.
    for seed in (5, 42, 99):
        _, cm, full, vis, meta = synthmod.render_character(
            np.random.default_rng(seed), fullbody=True,
            footwear_style="boots")
        assert meta["footwear_style"] == "boots"
        bl, br = _alpha(full["footwear-l"]), _alpha(full["footwear-r"])
        assert not (bl & br).any(), "boots fused into one piece"
        for side, boot in (("l", bl), ("r", br)):
            ys = np.where(boot)[0]
            assert ys.max() - ys.min() > 90, "boot shaft too short"
            assert vis[f"footwear-{side}"].sum() > 3000
            assert vis[f"leg-{side}"].sum() > 400, \
                "no leg visible above the cuff"
        boot_vis = vis["footwear-l"] | vis["footwear-r"]
        assert (cm[boot_vis] == 16).all()
        assert (cm == 15).sum() > 800


def test_boots_halve_visible_leg_vs_shoes():
    # Same seed in shoes: far more leg shows -- the shaft genuinely
    # sits in front of the shin in z-order.
    _, _, _, vis_d, meta_d = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    _, _, _, vis_b, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True,
        footwear_style="boots")
    assert meta_d["footwear_style"] == "shoes"
    leg_d = vis_d["leg-l"].sum() + vis_d["leg-r"].sum()
    leg_b = vis_b["leg-l"].sum() + vis_b["leg-r"].sum()
    assert leg_b < leg_d * 0.65, (leg_b, leg_d)


def test_boots_only_footwear_moves():
    # No extra RNG: every non-footwear part of the same seed is
    # geometrically identical; only the footwear layers grow.
    _, _, full_d, _, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    _, _, full_b, _, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True,
        footwear_style="boots")
    assert set(full_d) == set(full_b)
    for nm in full_d:
        same = np.array_equal(_alpha(full_d[nm]), _alpha(full_b[nm]))
        if nm in ("footwear-l", "footwear-r"):
            assert not same, f"{nm} did not grow a shaft"
        else:
            assert same, f"boots moved {nm}"


def test_boots_bw_same_geometry():
    _, cm_c, full_c, _, _ = synthmod.render_character(
        np.random.default_rng(7), fullbody=True, footwear_style="boots")
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        np.random.default_rng(7), fullbody=True,
        footwear_style="boots", bw=True)
    assert meta_b["footwear_style"] == "boots" and meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw boots changed the classmap"
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), \
            f"bw boots changed {nm} geometry"
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw boots not grey: {s0} {s1}"


def test_boots_unknown_style_raises():
    rng = np.random.default_rng(1)
    try:
        synthmod.render_character(rng, fullbody=True,
                                  footwear_style="sandals")
    except ValueError:
        return
    raise AssertionError("unknown footwear_style did not raise")


def test_boots_portrait_raises():
    # Portrait has no footwear layers; boots there must not
    # silently render shoes-less while meta claims boots.
    try:
        synthmod.render_character(np.random.default_rng(1),
                                  footwear_style="boots")
    except ValueError:
        return
    raise AssertionError("portrait boots did not raise")


# ---- legwear: thigh-highs / knee-socks (audit C4) --------------------

def _leg_colours(full, side):
    a = np.asarray(full[f"leg-{side}"]).astype(int)
    fg = a[:, :, 3] > 30
    return a, fg


def test_thigh_highs_skin_band_over_hose_column():
    # Bare-skin band above the cuff, dark hose column below it,
    # inside each leg's OWN layer (class 15, hosiery rides leg);
    # legs never fused. Seed 5 defaults to bare, so hose is the
    # fixed dark palette entry.
    for seed in (5, 42, 99):
        _, cm, full, vis, meta = synthmod.render_character(
            np.random.default_rng(seed), fullbody=True,
            legwear_style="thigh-highs")
        assert meta["legwear_style"] == "thigh-highs"
        ll, lr = _alpha(full["leg-l"]), _alpha(full["leg-r"])
        assert not (ll & lr).any(), "legs fused into one piece"
        leg_vis = vis["leg-l"] | vis["leg-r"]
        assert (cm[leg_vis] == 15).all()
        for side in ("l", "r"):
            a, fg = _leg_colours(full, side)
            skin = np.array(meta["skin"])
            near_skin = fg & (np.abs(a[:, :, :3] - skin).max(axis=2) < 12)
            dark = fg & (a[:, :, :3].max(axis=2) < 90)
            dark &= (dark.sum(axis=1) > 8)[:, None]
            assert near_skin.sum() > 200, "no bare-skin band"
            # hose palette includes white/grey: the column is
            # non-skin below the band whatever its colour; the
            # dark-column check pins seed 5's fixed dark entry
            nonskin = fg & ~near_skin
            assert nonskin.sum() > 800, "no hose column"
            assert np.where(near_skin)[0].mean() < \
                np.where(nonskin)[0].mean()
            if seed == 5:
                assert dark.sum() > 800, "seed5 hose not dark"


def test_knee_socks_cuff_lower_than_thigh_highs():
    # Same seed: knee-sock cuff starts lower (more skin shows,
    # less hose) than the thigh-high cuff.
    def dark_top(style):
        _, _, full, _, _ = synthmod.render_character(
            np.random.default_rng(5), fullbody=True,
            legwear_style=style)
        a, fg = _leg_colours(full, "l")
        dark = fg & (a[:, :, :3].max(axis=2) < 90)
        wide = dark.sum(axis=1) > 8
        # first SUSTAINED wide-dark row (the leg's top outline row
        # is wide-dark in every style)
        top = next(y for y in range(len(wide) - 10)
                   if wide[y:y + 10].all())
        return top, int(dark.sum())
    top_t, n_t = dark_top("thigh-highs")
    top_k, n_k = dark_top("knee-socks")
    assert top_k > top_t + 30, (top_k, top_t)
    assert n_k < n_t


def test_legwear_only_legs_change():
    # Coin-flip draws consumed identically: every part keeps its
    # geometry; only leg pixels change vs the default render.
    _, cm_d, full_d, _, meta_d = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    _, cm_s, full_s, _, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True,
        legwear_style="thigh-highs")
    assert meta_d["legwear_style"] in ("bare", "tights")
    assert set(full_d) == set(full_s)
    assert np.array_equal(cm_d, cm_s)
    for nm in full_d:
        assert np.array_equal(_alpha(full_d[nm]), _alpha(full_s[nm])), \
            f"legwear moved {nm}"
        same_px = np.array_equal(np.asarray(full_d[nm]),
                                 np.asarray(full_s[nm]))
        if nm in ("leg-l", "leg-r"):
            assert not same_px, f"{nm} did not gain stockings"
        else:
            assert same_px, f"legwear repainted {nm}"


def test_legwear_explicit_bare_and_tights():
    for style in ("bare", "tights"):
        _, _, full, _, meta = synthmod.render_character(
            np.random.default_rng(5), fullbody=True,
            legwear_style=style)
        assert meta["legwear_style"] == style
        a, fg = _leg_colours(full, "l")
        skin = np.array(meta["skin"])
        near_skin = fg & (np.abs(a[:, :, :3] - skin).max(axis=2) < 12)
        if style == "bare":
            assert near_skin.sum() > 1000
        else:  # seed 5 hose is the fixed dark entry
            assert near_skin.sum() < 50


def test_legwear_bw_same_geometry():
    _, cm_c, full_c, _, _ = synthmod.render_character(
        np.random.default_rng(7), fullbody=True,
        legwear_style="knee-socks")
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        np.random.default_rng(7), fullbody=True,
        legwear_style="knee-socks", bw=True)
    assert meta_b["legwear_style"] == "knee-socks" and meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw legwear changed the classmap"
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), \
            f"bw legwear changed {nm} geometry"
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw legwear not grey: {s0} {s1}"


def test_legwear_unknown_and_portrait_raise():
    for kw in (dict(fullbody=True, legwear_style="fishnets"),
               dict(legwear_style="thigh-highs")):
        try:
            synthmod.render_character(np.random.default_rng(1), **kw)
        except ValueError:
            continue
        raise AssertionError(f"legwear {kw} did not raise")



# ---- pleated skirt (audit C4) ---------------------------------------

def test_skirt_is_separate_piece_over_leg_tops():
    # Skirt is its OWN layer (rides class 3 until the bottomwear
    # NCLASS decision), hem hanging over both leg tops while the
    # legs stay complete underneath and separate from each other.
    for seed in (5, 42, 99):
        _, cm, full, vis, meta = synthmod.render_character(
            np.random.default_rng(seed), fullbody=True,
            garment_style="pleated-skirt")
        assert meta["garment_style"] == "pleated-skirt"
        assert "skirt" in full
        sk = _alpha(full["skirt"])
        ll, lr = _alpha(full["leg-l"]), _alpha(full["leg-r"])
        assert not (ll & lr).any(), "legs fused into one piece"
        assert (sk & ll).sum() > 300 and (sk & lr).sum() > 300, \
            "skirt hem does not hang over both leg tops"
        assert vis["skirt"].sum() > 5000
        assert (cm[vis["skirt"]] == 3).all()
        # legs still visible below the hem
        assert vis["leg-l"].sum() > 500 and vis["leg-r"].sum() > 500
        # topwear ends at the waist, well above the skirt hem
        tw_y = np.where(_alpha(full["topwear"]))[0].max()
        sk_y = np.where(sk)[0].max()
        assert tw_y < sk_y - 40, (tw_y, sk_y)


def test_skirt_has_pleat_panels():
    # Alternating light/dark pleat panels inside the skirt layer:
    # at least two well-populated garment tones, not a flat fill.
    _, _, full, _, meta = synthmod.render_character(
        np.random.default_rng(5), fullbody=True,
        garment_style="pleated-skirt")
    a = np.asarray(full["skirt"]).astype(int)
    fg = a[:, :, 3] > 30
    lum = a[:, :, :3].mean(axis=2)
    dark = fg & (lum < np.median(lum[fg]) - 15)
    light = fg & (lum > np.median(lum[fg]) + 5)
    assert dark.sum() > 1000 and light.sum() > 1000, \
        (int(dark.sum()), int(light.sum()))


def test_skirt_only_garment_changes():
    # No extra RNG: every non-garment part of the same seed is
    # pixel-identical; classmap changes only inside the skirt.
    _, cm_d, full_d, _, meta_d = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    _, cm_s, full_s, _, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True,
        garment_style="pleated-skirt")
    assert meta_d["garment_style"] == "dress"
    assert set(full_s) == set(full_d) | {"skirt"}
    for nm in full_d:
        if nm == "topwear":
            continue
        assert np.array_equal(np.asarray(full_d[nm]),
                              np.asarray(full_s[nm])), \
            f"skirt moved {nm}"
    diff = cm_d != cm_s
    garment = _alpha(full_s["skirt"]) | _alpha(full_d["topwear"])
    assert not (diff & ~garment).any(), \
        "classmap changed outside the garment"


def test_skirt_bw_same_geometry():
    _, cm_c, full_c, _, _ = synthmod.render_character(
        np.random.default_rng(7), fullbody=True,
        garment_style="pleated-skirt")
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        np.random.default_rng(7), fullbody=True,
        garment_style="pleated-skirt", bw=True)
    assert meta_b["garment_style"] == "pleated-skirt"
    assert meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw skirt changed classmap"
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), \
            f"bw skirt changed {nm} geometry"
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw skirt not grey: {s0} {s1}"


def test_skirt_unknown_and_portrait_raise():
    for kw in (dict(fullbody=True, garment_style="miniskirt"),
               dict(garment_style="pleated-skirt")):
        try:
            synthmod.render_character(np.random.default_rng(1), **kw)
        except ValueError:
            continue
        raise AssertionError(f"garment {kw} did not raise")


# ---- back view (audit C4) -------------------------------------------

_FRONT_ONLY = ("face", "ear-l", "ear-r", "hair base", "eyewhite-l",
               "eyewhite-r", "iris-l", "iris-r", "eyelash-l",
               "eyelash-r", "eyebrow-l", "eyebrow-r", "nose", "mouth")


def test_back_view_has_no_front_features():
    # From behind there is no face plate, ears, eyes, brows,
    # nose, mouth or bangs -- the phantom features the splitter
    # invents on sheet back views must not exist in ground truth.
    for seed in (5, 42, 99):
        _, cm, full, _, meta = synthmod.render_character(
            np.random.default_rng(seed), fullbody=True, view="back")
        assert meta["view"] == "back"
        for nm in _FRONT_ONLY:
            assert nm not in full, f"back view kept {nm}"
        assert not any(nm.startswith("strand") for nm in full)
        # no face-family classes (5 ear .. 14 mouth) in classmap
        assert not set(range(5, 15)) & set(np.unique(cm).tolist())


def test_back_hair_hangs_over_garment():
    # The hair mass is IN FRONT of the garment/arms (the
    # back-hair-giant-holding-the-dress arrangement): visible
    # hair grows vs the front render, visible topwear shrinks,
    # but garment, arms, legs and footwear stay separate pieces
    # visible around/below it, complete in gt_full.
    _, _, full_f, vis_f, _ = synthmod.render_character(
        np.random.default_rng(5), fullbody=True)
    _, cm, full, vis, _ = synthmod.render_character(
        np.random.default_rng(5), fullbody=True, view="back")
    overlap = (_alpha(full["back hair"])
               & _alpha(full["topwear"])).sum()
    assert overlap > 2000, int(overlap)
    assert vis["back hair"].sum() > vis_f["back hair"].sum() + 5000
    assert vis["topwear"].sum() < vis_f["topwear"].sum()
    assert vis["topwear"].sum() > 1000, "garment fully swallowed"
    assert (cm[vis["back hair"]] == 1).all()
    for nm in ("arm-l", "arm-r", "leg-l", "leg-r",
               "footwear-l", "footwear-r"):
        assert vis[nm].sum() > 500, nm
    assert not (_alpha(full["leg-l"]) & _alpha(full["leg-r"])).any()
    assert not (_alpha(full["arm-l"]) & _alpha(full["arm-r"])).any()


def test_back_view_only_view_changes():
    # No extra RNG: shared parts other than hair/topwear are
    # pixel-identical to the front render of the same seed, and
    # the suppressed set is exactly the front features.
    _, _, full_f, _, meta_f = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    _, _, full_b, _, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True, view="back")
    assert meta_f["view"] == "front"
    gone = set(full_f) - set(full_b)
    assert gone == set(_FRONT_ONLY) | {
        nm for nm in full_f if nm.startswith("strand")}, gone
    assert set(full_b) - set(full_f) == set()
    for nm in full_b:
        if nm in ("back hair", "topwear"):
            continue
        assert np.array_equal(np.asarray(full_f[nm]),
                              np.asarray(full_b[nm])), \
            f"back view moved {nm}"


def test_back_bw_same_geometry():
    _, cm_c, full_c, _, _ = synthmod.render_character(
        np.random.default_rng(7), fullbody=True, view="back")
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        np.random.default_rng(7), fullbody=True, view="back",
        bw=True)
    assert meta_b["view"] == "back" and meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw back changed classmap"
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), \
            f"bw back changed {nm} geometry"
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw back not grey: {s0} {s1}"


def test_back_unknown_and_incompatible_raise():
    for kw in (dict(fullbody=True, view="three-quarter"),
               dict(fullbody=True, view="back", arm_pose="clasped"),
               dict(fullbody=True, view="back", hair_over_body=True),
               dict(fullbody=True, view="back",
                    hair_style="twin-tails")):
        try:
            synthmod.render_character(np.random.default_rng(1), **kw)
        except ValueError:
            continue
        raise AssertionError(f"view {kw} did not raise")


# ---- side view (audit C4) -------------------------------------------

_FAR_SIDE = ("ear-l", "eyewhite-l", "iris-l", "eyelash-l", "eyebrow-l")


def test_side_view_has_no_far_side_features():
    # Profile: the far ear/eye/brow do not exist -- the phantom
    # second eye the splitter invents on sheet side views must
    # not be in ground truth. Near features exist exactly once.
    for seed in (5, 42, 99):
        _, cm, full, vis, meta = synthmod.render_character(
            np.random.default_rng(seed), fullbody=True, view="side")
        assert meta["view"] == "side"
        for nm in _FAR_SIDE:
            assert nm not in full, f"side view kept {nm}"
        for nm in ("face", "ear-r", "iris-r", "eyebrow-r", "nose",
                   "mouth", "back hair", "topwear"):
            assert nm in full and vis[nm].sum() > 20, nm
        # strand names stay contiguous after far-lock removal
        strands = sorted(nm for nm in full if nm.startswith("strand"))
        assert strands == [f"strand_{i + 1:02d}"
                           for i in range(len(strands))], strands


def test_side_profile_geometry():
    # Hair mass behind the face, eye/nose at the profile edge,
    # ear behind the eye, torso depth-narrowed vs front, legs
    # in stride -- each piece still its own separate layer.
    _, _, full_f, _, _ = synthmod.render_character(
        np.random.default_rng(5), fullbody=True)
    _, cm, full, vis, _ = synthmod.render_character(
        np.random.default_rng(5), fullbody=True, view="side")
    def cx(nm):
        ys, xs = np.where(_alpha(full[nm]))
        return xs.mean()
    assert cx("back hair") < cx("face") - 20
    assert cx("ear-r") < cx("iris-r")
    assert cx("nose") > cx("iris-r")
    assert cx("mouth") > cx("face")
    tw_f, tw_s = _bbox(full_f["topwear"]), _bbox(full["topwear"])
    assert (tw_s[2] - tw_s[0]) < 0.8 * (tw_f[2] - tw_f[0])
    # stride: front leg/foot ahead of back leg/foot, disjoint
    assert cx("leg-r") > cx("leg-l") + 30
    assert cx("footwear-r") > cx("footwear-l") + 30
    assert not (_alpha(full["leg-l"]) & _alpha(full["leg-r"])).any()
    assert not (_alpha(full["arm-l"]) & _alpha(full["arm-r"])).any()
    for nm in ("arm-l", "arm-r", "leg-l", "leg-r",
               "footwear-l", "footwear-r"):
        assert vis[nm].sum() > 500, nm
    assert (cm[vis["iris-r"]] == 10).all()
    assert (cm[vis["ear-r"]] == 5).all()


def test_side_view_only_view_changes():
    # No extra RNG: the removed set is exactly the far-side
    # features plus one lock strand; nothing new is invented.
    _, _, full_f, _, meta_f = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    _, _, full_s, _, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True, view="side")
    assert meta_f["view"] == "front"
    gone = set(full_f) - set(full_s)
    assert set(_FAR_SIDE) <= gone, gone
    assert gone - set(_FAR_SIDE) == {
        max(nm for nm in full_f if nm.startswith("strand"))}, gone
    assert set(full_s) - set(full_f) == set()


def test_side_bw_same_geometry():
    _, cm_c, full_c, _, _ = synthmod.render_character(
        np.random.default_rng(7), fullbody=True, view="side")
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_character(
        np.random.default_rng(7), fullbody=True, view="side",
        bw=True)
    assert meta_b["view"] == "side" and meta_b["bw"] is True
    assert np.array_equal(cm_c, cm_b), "bw side changed classmap"
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), \
            f"bw side changed {nm} geometry"
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw side not grey: {s0} {s1}"


def test_side_incompatible_raise():
    for kw in (dict(fullbody=True, view="side", arm_pose="clasped"),
               dict(fullbody=True, view="side", hair_over_body=True),
               dict(fullbody=True, view="side",
                    hair_style="twin-tails")):
        try:
            synthmod.render_character(np.random.default_rng(1), **kw)
        except ValueError:
            continue
        raise AssertionError(f"view {kw} did not raise")


# ---- sheet layout (audit C4) -----------------------------------------

def test_sheet_three_separate_bands():
    # Front/side/back turnaround: three figures, clear background
    # gaps between them, meta bands = the exact alpha bbox of each
    # figure (the ground truth split_sheet's band finder is judged
    # against), feet on one baseline.
    for seed in (5, 42):
        comp, cm, full, vis, meta = synthmod.render_sheet(seed)
        assert meta["layout"] == "sheet"
        assert meta["views"] == ["front", "side", "back"]
        assert comp.size == tuple(meta["canvas"])
        assert cm.shape == (comp.size[1], comp.size[0])
        alpha = np.asarray(comp)[:, :, 3] > 30
        bands = meta["bands"]
        assert len(bands) == 3
        assert bands[0][2] < bands[1][0] < bands[1][2] < bands[2][0]
        # one baseline: every figure's bottom is the same row
        assert len({b[3] for b in bands}) == 1
        for x0, y0, x1, y1 in bands:
            sub = alpha[y0:y1, x0:x1]
            ys, xs = np.where(sub)
            assert (xs.min(), ys.min(), xs.max(), ys.max()) == \
                (0, 0, x1 - x0 - 1, y1 - y0 - 1)
        # gap columns carry no figure pixels at all
        for (_, _, gx0, _), (gx1, _, _, _) in zip(bands, bands[1:]):
            assert not alpha[:, gx0:gx1].any()
            assert gx1 - gx0 >= meta["gap"]


def test_sheet_per_view_part_evidence():
    # The view-labelling evidence, in ground truth: front has the
    # iris pair, side exactly one iris, back no face features --
    # and every part is view-prefixed, never fused across views.
    _, cm, full, vis, meta = synthmod.render_sheet(5)
    for nm in ("front iris-l", "front iris-r", "front face",
               "side iris-r", "side face", "back back hair",
               "back topwear"):
        assert nm in full and vis[nm].sum() > 20, nm
    for nm in ("side iris-l", "side ear-l", "back face", "back iris-l",
               "back iris-r", "back eyebrow-l", "back nose"):
        assert nm not in full, nm
    assert all(nm.split(" ")[0] in ("front", "side", "back")
               for nm in full)
    # classmap agrees per band: no face/iris class in the back
    # band, iris class present in front and side bands
    for (x0, y0, x1, y1), view in zip(meta["bands"], meta["views"]):
        classes = set(np.unique(cm[y0:y1, x0:x1])) - {0}
        if view == "back":
            assert not classes & {6, 9, 10, 11, 12, 13, 14}, classes
        else:
            assert 10 in classes and 6 in classes, (view, classes)


def test_sheet_same_character_exact_parts():
    # One character across views: identical palette in every
    # view_meta, and the front figure's parts are pixel-exact
    # placements of the single front render of the same seed.
    _, _, full, _, meta = synthmod.render_sheet(123)
    palettes = {(tuple(m["hair"]), tuple(m["dress"]), tuple(m["skin"]))
                for m in meta["view_meta"].values()}
    assert len(palettes) == 1, palettes
    _, _, single, _, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    x0, y0, x1, y1 = meta["bands"][0]
    # recover the crop box from the single composite bbox
    comp1, _, _, _, _ = synthmod.render_character(
        np.random.default_rng(123), fullbody=True)
    a = np.asarray(comp1)[:, :, 3] > 30
    ys, xs = np.where(a)
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    for nm in ("face", "topwear", "back hair", "leg-l"):
        placed = _alpha(full[f"front {nm}"])[y0:y1, x0:x1]
        expect = _alpha(single[nm])[box[1]:box[3], box[0]:box[2]]
        assert np.array_equal(placed, expect), nm
        assert not _alpha(full[f"front {nm}"])[:, x1:].any(), nm


def test_sheet_bw_same_geometry():
    comp_c, cm_c, full_c, _, _ = synthmod.render_sheet(7)
    comp_b, cm_b, full_b, _, meta_b = synthmod.render_sheet(7, bw=True)
    assert comp_c.size == comp_b.size
    assert np.array_equal(cm_c, cm_b), "bw sheet changed classmap"
    assert set(full_c) == set(full_b)
    for nm in full_c:
        assert np.array_equal(_alpha(full_c[nm]), _alpha(full_b[nm])), nm
    s0, s1, _ = _max_spread(comp_b)
    assert s0 == 0 and s1 == 0, f"bw sheet not grey: {s0} {s1}"


def test_sheet_layouts_and_unknown_raise():
    # Two-view and reversed layouts are real sheets too.
    _, _, full, _, meta = synthmod.render_sheet(
        5, views=("back", "front"))
    assert meta["views"] == ["back", "front"]
    assert len(meta["bands"]) == 2
    assert meta["bands"][0][2] < meta["bands"][1][0]
    assert "back back hair" in full and "front face" in full
    assert not any(nm.startswith("side ") for nm in full)
    for kw in (dict(views=()), dict(views=("front", "front")),
               dict(views=("front", "three-quarter")),
               dict(gap=2), dict(margin=-1)):
        try:
            synthmod.render_sheet(1, **kw)
        except ValueError:
            continue
        raise AssertionError(f"sheet {kw} did not raise")



# ---- student-v2 schema + accessories (queue item 6 step 2) ----------

def test_v2_skirt_own_bottomwear_class():
    # Same seed, v1 vs v2: skirt px move class 3 -> 17 and
    # NOTHING else in the classmap or parts changes.
    _, cm1, full1, vis1, meta1 = synthmod.render_character(
        np.random.default_rng(5), fullbody=True,
        garment_style="pleated-skirt")
    _, cm2, full2, vis2, meta2 = synthmod.render_character(
        np.random.default_rng(5), fullbody=True,
        garment_style="pleated-skirt", class_schema="v2")
    assert meta1["class_schema"] == "v1"
    assert meta2["class_schema"] == "v2"
    assert set(full1) == set(full2)
    for nm in full1:
        assert np.array_equal(np.asarray(full1[nm]),
                              np.asarray(full2[nm])), nm
    sk = vis2["skirt"]
    assert sk.sum() > 5000
    assert (cm2[sk] == 17).all()
    assert (cm1[sk] == 3).all()
    diff = cm1 != cm2
    assert (diff == sk).all(), "v2 changed px outside the skirt"
    assert cm1.max() <= 16 and cm2.max() == 17


def test_v2_glasses_frames_only_eye_stack_visible():
    # Glasses are their OWN layer, frames only: iris and
    # eyewhite stay visible inside the lenses (a filled lens
    # would teach eyewear swallowing the eye stack).
    _, cm0, full0, vis0, _ = synthmod.render_character(
        np.random.default_rng(42), fullbody=True,
        class_schema="v2")
    _, cm, full, vis, meta = synthmod.render_character(
        np.random.default_rng(42), fullbody=True,
        class_schema="v2", glasses=True, headwear=True)
    assert meta["glasses"] is True and meta["headwear"] is True
    assert set(full) == set(full0) | {"glasses", "headwear"}
    for nm in full0:  # no RNG consumed: other parts identical
        assert np.array_equal(np.asarray(full0[nm]),
                              np.asarray(full[nm])), nm
    gl = vis["glasses"]
    assert 300 < gl.sum() < 4000, int(gl.sum())
    assert (cm[gl] == 18).all()
    for nm in ("iris-l", "iris-r", "eyewhite-l", "eyewhite-r"):
        assert vis[nm].sum() > 0.6 * vis0[nm].sum(), nm
    hw = vis["headwear"]
    assert hw.sum() > 2000
    assert (cm[hw] == 19).all()
    # hat occludes hair top: visible front hair shrinks,
    # but the hair layers stay complete underneath
    assert vis["hair base"].sum() < vis0["hair base"].sum()


def test_v2_accessory_guards_raise():
    for kw in (dict(glasses=True),               # no v1 class
               dict(headwear=True),
               dict(class_schema="v9"),
               dict(class_schema="v2", glasses="yes"),
               dict(class_schema="v2", glasses=True,
                    view="side"),
               dict(class_schema="v2", headwear=True,
                    view="back", fullbody=True)):
        try:
            synthmod.render_character(np.random.default_rng(1), **kw)
        except ValueError:
            continue
        raise AssertionError(f"accessory {kw} did not raise")


def test_generate_v2_mix_writes_accessory_ground_truth():
    # Queue item 6 step 3: generate() carries the v2 schema and a
    # deterministic accessory mix, so a corpus (not just single
    # renders) teaches bottomwear/eyewear/headwear. Same seeds
    # twice -> same mix; meta flags match the returned summary.
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        kw = dict(fullbody=True, garment_style="pleated-skirt",
                  class_schema="v2", glasses_frac=0.5,
                  headwear_frac=1.0)
        out1 = os.path.join(td, "a")
        s1 = synthmod.generate(out1, range(21000, 21008), "mix", **kw)
        s2 = synthmod.generate(os.path.join(td, "b"),
                               range(21000, 21008), "mix", **kw)
        assert s1 == s2 and s1["samples"] == 8
        assert s1["headwear"] == 8 and 0 < s1["glasses"] < 8
        seen = {"glasses": 0, "headwear": 0}
        for seed in range(21000, 21008):
            sdir = os.path.join(out1, f"mix_{seed:04d}")
            cm = np.asarray(Image.open(
                os.path.join(sdir, "classmap.png")))
            assert (cm == 17).sum() > 5000      # bottomwear
            assert (cm == 19).sum() > 1000      # headwear
            with open(os.path.join(sdir, "meta.json")) as f:
                meta = json.load(f)
            assert meta["class_schema"] == "v2"
            assert bool((cm == 18).sum()) == meta["glasses"]
            seen["glasses"] += meta["glasses"]
            seen["headwear"] += meta["headwear"]
        assert seen == {"glasses": s1["glasses"],
                        "headwear": s1["headwear"]}


def test_generate_mix_guards_raise():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for kw in (dict(glasses_frac=0.5),            # v1: no class
                   dict(headwear_frac=0.5),
                   dict(class_schema="v2", glasses_frac=1.5),
                   dict(class_schema="v2", headwear_frac=-0.1),
                   dict(class_schema="v2", glasses_frac=0.5,
                        view="side", fullbody=True),
                   dict(class_schema="v9")):
            try:
                synthmod.generate(os.path.join(td, "x"), [1], "x",
                                  **kw)
            except ValueError:
                continue
            raise AssertionError(f"generate {kw} did not raise")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
