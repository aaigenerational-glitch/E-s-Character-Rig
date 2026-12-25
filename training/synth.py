"""Synthetic anime-character generator with ground-truth part layers.

Renders parametric characters (PIL, supersampled) where every part is
drawn on its OWN layer first -- so we know each part's FULL shape and
appearance before occlusion -- then composites them into the flat
image a user would feed AMVCharSplit.

Per sample:
  composite.png          the flat character (RGBA, transparent bg)
  classmap.png           per-pixel VISIBLE class ids (for training)
  gt_full/<part>.png     the part's complete layer (the redraw target)
  gt_visible/<part>.png  the part as visible in the composite
  meta.json              the parameters used

Classes: 0 bg, 1 back hair, 2 neck, 3 topwear, 4 arm, 5 ear, 6 face,
7 hair base, 8 front hair, 9 eyewhite, 10 iris, 11 eyelash,
12 eyebrow, 13 nose, 14 mouth, 15 leg, 16 footwear.

Student-v2 schema (class_schema="v2", queue item 6 step 2) appends
17 bottomwear (the pleated skirt's own class, no longer folded into
topwear), 18 eyewear (glasses frames) and 19 headwear -- append-only,
so every v1 id keeps its meaning and a v1 checkpoint's class order is
untouched.  The default v1 render is byte-identical to before.

Full-body samples (fullbody=True) shrink the figure to ~1/7 head
height and add legs (skin or tights) and footwear below the garment,
sometimes with garment trouser legs (class topwear) over the thighs.
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw

SS = 2  # supersample
SIZE = 512

CLASS_OF = {
    "back hair": 1, "tail-l": 1, "tail-r": 1, "fall-l": 1,
    "fall-r": 1, "neck": 2, "topwear": 3, "skirt": 3,
    "arm-l": 4, "arm-r": 4,
    "ear-l": 5, "ear-r": 5, "face": 6, "hair base": 7,
    "eyewhite-l": 9, "eyewhite-r": 9, "iris-l": 10, "iris-r": 10,
    "eyelash-l": 11, "eyelash-r": 11, "eyebrow-l": 12, "eyebrow-r": 12,
    "nose": 13, "mouth": 14, "leg-l": 15, "leg-r": 15,
    "footwear-l": 16, "footwear-r": 16,
}
# Student-v2 class ids (append-only over CLASS_OF; see module doc).
CLASS_OF_V2 = {"skirt": 17, "glasses": 18, "headwear": 19}
Z_ORDER = ["back hair", "tail-l", "tail-r", "neck", "leg-l", "leg-r",
           "footwear-l", "footwear-r", "topwear",
           # skirt hem hangs OVER the leg tops, under arms/hands
           "skirt", "arm-l", "arm-r",
           # hair falls sit IN FRONT of garment/arms (long hair over
           # the body), behind ears/face/front hair
           "fall-l", "fall-r",
           "ear-l", "ear-r", "face", "hair base"]  # strands inserted after

HAIR_COLORS = [(240, 150, 180), (90, 70, 60), (250, 215, 130),
               (120, 180, 235), (170, 130, 220), (235, 120, 90),
               (105, 200, 180), (60, 60, 70), (245, 245, 245),
               (200, 90, 110)]
SKIN_TONES = [(255, 230, 205), (250, 214, 175), (238, 190, 150),
              (255, 238, 220)]
EYE_COLORS = [(120, 70, 40), (60, 110, 200), (90, 170, 90),
              (200, 60, 80), (150, 90, 200), (220, 150, 40)]
DRESS_COLORS = [(245, 245, 245), (50, 55, 80), (150, 40, 50),
                (70, 130, 90), (240, 200, 220), (90, 90, 100)]


def _shade(c, f):
    return tuple(max(0, min(255, int(v * f))) for v in c) + (255,)


def _grey(c):
    """Luminance greyscale of an RGB colour (B&W manga mode).

    Parts keep DISTINCT lightness levels (hair dark, skin light, dress
    mid) -- exactly how a real B&W character separates parts: by
    lightness + geometry + line, never by hue. That is the case the
    colour-trained U-Net fails on (sheet3: median saturation 0, parts
    differing almost only by lightness, shading gradients crossing
    the colour ladder rungs)."""
    l = int(round(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]))
    return (l, l, l)


def _lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def _apply_tone(im, shade, base, spacing=10):
    """Replace a solid shade fill with a halftone dot pattern (screentone).

    Real B&W manga shades with halftone dots, not smooth gradients:
    within the region filled with `shade`, dots of ink sit on `base`
    on a regular grid (spacing px at SS resolution, grid origin offset
    by spacing//2). Ink coverage t = (L_base - L_shade) / (L_base -
    L_ink), so the pattern's AVERAGE luminance equals the flat shade
    it replaces; dot radius r = spacing * sqrt(t / pi). Ink is the
    near-black line grey (45) unless the shade is darker than that,
    in which case pure black -- a shade darker than the ink cannot be
    reached by dots of that ink on the base.

    Only pixels exactly `shade` with alpha > 30 are touched; alpha is
    never changed, so part geometry, classmap and ground truth stay
    identical -- only the pixels change. Returns a new image.
    """
    shade = tuple(shade[:3])
    base = tuple(base[:3])
    lb, ls = _lum(base), _lum(shade)
    ink = (45, 45, 45) if ls >= 45 else (0, 0, 0)
    li = _lum(ink)
    t = (lb - ls) / (lb - li) if lb > li else 0.0
    t = min(0.95, max(0.02, t))
    arr = np.array(im)
    rgb = arr[:, :, :3].astype(int)
    mask = ((arr[:, :, 3] > 30) & (rgb[:, :, 0] == shade[0])
            & (rgb[:, :, 1] == shade[1]) & (rgb[:, :, 2] == shade[2]))
    if not mask.any():
        return im
    r = spacing * (t / np.pi) ** 0.5
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    yy, xx = np.mgrid[y0:y1, x0:x1]
    off = spacing // 2
    dx = (xx - off) % spacing
    dx = np.minimum(dx, spacing - dx)
    dy = (yy - off) % spacing
    dy = np.minimum(dy, spacing - dy)
    dot = (dx * dx + dy * dy) <= r * r
    sub = mask[y0:y1, x0:x1]
    region = arr[y0:y1, x0:x1]
    region[sub] = np.array(base + (255,), dtype=np.uint8)
    region[sub & dot] = np.array(ink + (255,), dtype=np.uint8)
    return Image.fromarray(arr)


def _layer():
    return Image.new("RGBA", (SIZE * SS, SIZE * SS), (0, 0, 0, 0))


def _down(img):
    return img.resize((SIZE, SIZE), Image.LANCZOS)


def _shift_layer(im, dx):
    """Translate a supersampled layer by dx final-px (no wrap)."""
    out = _layer()
    out.paste(im, (int(round(dx * SS)), 0))
    return out


def _scale_x_layer(im, factor, centre):
    """Scale a supersampled layer horizontally about centre (final px)."""
    w = max(1, int(round(im.width * factor)))
    resized = im.resize((w, im.height), Image.LANCZOS)
    out = _layer()
    out.paste(resized, (int(round(centre * SS * (1 - factor))), 0))
    return out


def render_character(rng, hard=False, fullbody=False, bw=False,
                     hair_style=None, body_style=None, gender=None,
                     arm_pose=None, hair_over_body=False,
                     footwear_style=None, legwear_style=None,
                     garment_style=None, view=None,
                     class_schema="v1", glasses=False,
                     headwear=False):
    """Returns (composite, classmap, parts) where parts maps name ->
    full RGBA layer (PIL, SIZE x SIZE). Strands are named strand_01...
    bw=True renders the same character in greyscale (B&W manga mode):
    every palette colour is replaced by its luminance, so the classmap
    and part geometry are IDENTICAL to the colour render of the same
    seed -- only the pixels change. Shade panels are rendered as
    halftone screentone dots (see _apply_tone) instead of flat grey
    fills, as in real B&W manga; alpha is never touched, so the
    ground truth stays valid.
    hair_style: None (default "loose" -- the pre-existing single back
    mass) or "twin-tails" -- the central back mass ends near the chin
    and the length lives in two separate tail-l / tail-r layers (both
    class 1, back hair), tied high at the sides of the head. The
    default path consumes no extra RNG, so existing renders are
    byte-identical.
    body_style: None (default "standard" -- the pre-existing ~7-heads
    fullbody / portrait figure) or "chibi" -- a ~2.5-heads figure:
    a much bigger head (face_w 140-160 fullbody / 200-230 portrait),
    a shorter torso (hem 200-240), short legs (ankle 380-400, shoes
    ending 420-432), shorter arms and locks, and eyes 1.2x wider --
    the proportions real chibi art uses, with pixel-perfect ground
    truth by construction. Same part set, same classes; only the
    geometry changes, so the corpus teaches proportion variation
    the standard figure never shows.
    gender: None (default "female" -- the pre-existing figure) or
    "male" -- the proportions real male anime art uses: shorter hair
    (long capped to medium, back mass *0.72, locks *0.6, bangs
    shallower), a squarer face (height/width 1.05-1.20 vs 1.10-1.28),
    broader shoulders (sh_w 1.30-1.55x face_w vs 1.05-1.3), no flared
    dress (style 0 remapped to straight), trousers far more often
    (0.75 vs 0.35), wider arms, smaller eyes (*0.88), thicker
    straighter brows, blush rare (0.25 vs 0.8). Same part set, same
    classes; only the geometry changes. The default path consumes
    no extra RNG, so existing renders are byte-identical.
    arm_pose: None (default "down" -- arms hanging at the sides) or
    "clasped" -- forearms angled in across the garment, hands
    overlapping at the centre front (the schoolgirl hard case:
    hands-in-topwear / hands fused into one blob). Each arm stays
    its OWN layer (class 4) with its hand drawn complete in
    gt_full; only the visible map shows the top hand occluding
    the other. The clasped branch draws the same per-arm length
    value the down branch draws, so every other part of the same
    seed is geometrically identical -- only the arms move.
    hair_over_body: False (default -- all long hair hangs BEHIND
    the garment, the only arrangement the corpus ever showed) or
    True -- two separate fall-l / fall-r layers (class 1, back
    hair) hang from the sides of the head IN FRONT of the topwear
    and arms, over the chest/shoulders to hair_bottom: the real
    long-hair arrangement behind the hair-in-topwear and
    back-hair-giant-holding-the-dress failures. Each fall is its
    OWN layer, never fused with the back mass or each other; the
    garment stays visible between them. No extra RNG is consumed,
    so every other part of the same seed is identical and the
    default render is byte-identical.
    footwear_style: None (default "shoes" -- ankle shoes only, the
    only footwear the corpus ever showed) or "boots" -- knee-high
    boot shafts (class 16) rising ~58% of the visible leg, each
    boot its OWN layer occluding its leg (the leg stays complete
    in gt_full; only the part above the cuff stays visible, skin
    or tights). Tall footwear claiming the shin is the arrangement
    behind footwear-claims-both-legs / leg-fragmentation failures.
    Fullbody only (portrait has no legs); no extra RNG, so every
    non-footwear part of the same seed is identical and the
    default render is byte-identical.
    legwear_style: None (default -- the pre-existing coin flip:
    55% full tights, else bare skin, the only leg arrangements
    the corpus ever showed) or "bare" / "tights" /
    "thigh-highs" / "knee-socks". Thigh-highs and knee-socks
    leave a bare-skin band above a cuffed stocking/sock column
    INSIDE each leg layer (hosiery rides the leg class -- the
    recorded taxonomy gap; no new class taken unilaterally):
    the skin->stocking boundary mid-leg is the arrangement
    behind sock-line leg truncation and stocking columns
    claimed by footwear/back-hair. Fullbody only; the default
    coin-flip draws are consumed identically either way, so
    every non-leg part of the same seed is identical and the
    default render is byte-identical.
    garment_style: None (default "dress" -- one topwear polygon
    to the hem, the only garment the corpus ever showed: skirt
    fused into topwear, no pleats, no hem-over-legs boundary)
    or "pleated-skirt" -- topwear ends at a waistband and a
    SEPARATE skirt layer (pleated flare, waistband, hem hanging
    over the leg tops) is its own piece, occluding the thighs
    while the legs stay complete in gt_full. The skirt rides
    class 3 (topwear) in the v1 schema and its own bottomwear
    class 17 under class_schema="v2" (student-v2, queue item 6
    step 2; train_unet takes the 20-class head only behind
    --classes 20, step 3 -- v2 samples must not enter a v1
    corpus, and its corpus guard refuses them by split name).
    Fullbody only; no
    extra RNG, so every non-garment part of the same seed is
    identical and the default render is byte-identical.
    view: None (default "front" -- the only view the corpus ever
    showed), "side" -- the same figure in profile (facing right):
    far-side ear/eye/brow/lock do not exist, ONE eye/brow/ear
    (ear on the face surface, behind the eye), nose/mouth at the
    profile edge, hair mass behind the narrower face, torso
    depth-narrowed, near arm over the garment with the far arm
    behind it, legs in stride with the front foot forward --
    the sheet side-view arrangement behind duplicated far-eye
    phantoms and front-facing side figures. Or "back" -- the
    same figure from behind: NO face,
    ears, eyes, brows, nose, mouth, bangs or hair base (the
    phantom features the splitter invents on back views), the
    back-hair mass hangs IN FRONT of the garment/arms with
    strand lines down it (the back-hair-giant-holding-the-dress
    arrangement), and the garment shows a centre back seam
    instead of collar/buttons. Every other part keeps its own
    layer and stays complete in gt_full under the hair. All RNG
    draws are consumed identically (suppressed features are
    drawn then discarded), so the default render is
    byte-identical and a back render aligns part-for-part with
    the front render of the same seed. Side view is an exact
    per-layer transform of the same drawn parts (shifts / depth
    narrowing / far-side removal), so its ground truth is exact
    by construction and consumes no extra RNG either.
    Combinations whose back/side geometry is not modelled
    (clasped hands, hair falls, twin-tails) raise instead of
    mislabelling meta.
    class_schema: "v1" (default, 17 classes, byte-identical
    renders) or "v2" (student-v2, queue item 6 step 2: skirt
    takes its own bottomwear class 17 instead of folding into
    topwear class 3 -- the fold behind dark skirts being
    called hair, cycle 5299).
    glasses / headwear: False (default) or True -- draw the
    accessory as its OWN layer (glasses frames only, lenses
    transparent so iris/eyewhite stay visible inside; a hat
    crown+brim over the hair top) with v2 classes 18/19.
    They require class_schema="v2" (v1 has no class for them;
    folding glasses into face/hair is exactly the silent
    mislabel this schema exists to end) and front view
    (profile/back accessory geometry is not modelled).
    Geometry derives from the already-drawn eye/face params
    and consumes no RNG, so every other part of the same seed
    is pixel-identical."""
    u = lambda a, b: rng.uniform(a, b)
    if hard:
        # confusable combinations: hair close to skin, dress close to
        # hair, pale-on-pale -- the cases colour rules fail on
        hair = [(245, 200, 170), (250, 235, 215), (240, 150, 180),
                (200, 200, 205), (120, 80, 60)][rng.integers(5)]
        dress = [(245, 245, 245), (240, 150, 180), (250, 230, 200),
                 (210, 210, 215)][rng.integers(4)]
    else:
        hair = HAIR_COLORS[rng.integers(len(HAIR_COLORS))]
        dress = DRESS_COLORS[rng.integers(len(DRESS_COLORS))]
    skin = SKIN_TONES[rng.integers(len(SKIN_TONES))]
    eye_c = EYE_COLORS[rng.integers(len(EYE_COLORS))]
    line = (55, 35, 30, 255)
    if bw:
        # B&W manga mode: palette -> luminance, line -> near-black grey.
        # Derived shades (skin_sh, dress_dark) are recomputed below from
        # the greyed palette, so shading stays consistent.
        hair = _grey(hair)
        skin = _grey(skin)
        eye_c = _grey(eye_c)
        dress = _grey(dress)
        line = (45, 45, 45, 255)
    skin_sh = _shade(skin, 0.90)
    dress_dark = _shade(dress, 0.55)
    if body_style is None:
        body_style = "standard"
    if body_style not in ("standard", "chibi"):
        raise ValueError(f"unknown body_style {body_style!r}")
    chibi = body_style == "chibi"
    if gender is None:
        gender = "female"
    if gender not in ("female", "male"):
        raise ValueError(f"unknown gender {gender!r}")
    male = gender == "male"
    if arm_pose is None:
        arm_pose = "down"
    if arm_pose not in ("down", "clasped"):
        raise ValueError(f"unknown arm_pose {arm_pose!r}")
    clasped = arm_pose == "clasped"
    if not isinstance(hair_over_body, bool):
        raise ValueError(f"unknown hair_over_body {hair_over_body!r}")
    if footwear_style is None:
        footwear_style = "shoes"
    if footwear_style not in ("shoes", "boots"):
        raise ValueError(f"unknown footwear_style {footwear_style!r}")
    boots = footwear_style == "boots"
    if legwear_style is not None and legwear_style not in (
            "bare", "tights", "thigh-highs", "knee-socks"):
        raise ValueError(f"unknown legwear_style {legwear_style!r}")
    if legwear_style is not None and not fullbody:
        # Portrait renders have no leg layers at all; accepting a
        # legwear style there would silently mislabel meta.
        raise ValueError("legwear_style requires fullbody=True")
    if garment_style is None:
        garment_style = "dress"
    if garment_style not in ("dress", "pleated-skirt"):
        raise ValueError(f"unknown garment_style {garment_style!r}")
    pleated = garment_style == "pleated-skirt"
    if pleated and not fullbody:
        # Portrait garment runs to the frame bottom; a skirt hem
        # over legs cannot exist there -- do not mislabel meta.
        raise ValueError("garment_style='pleated-skirt' requires "
                         "fullbody=True")
    if boots and not fullbody:
        # Portrait renders have no legs/footwear layers at all;
        # accepting "boots" there would silently mislabel meta.
        raise ValueError("footwear_style='boots' requires fullbody=True")
    if view is None:
        view = "front"
    if view not in ("front", "back", "side"):
        raise ValueError(f"unknown view {view!r}")
    back = view == "back"
    profile = view == "side"
    if (back or profile) and (clasped or hair_over_body
                           or hair_style == "twin-tails"):
        # Front-only arrangements: clasped hands meet at the
        # centre FRONT, falls hang over the chest, twin-tails
        # tie at the sides of the face. Their back/side geometry
        # is not modelled -- raise rather than mislabel meta.
        raise ValueError(f"view={view!r} does not combine with "
                         "arm_pose='clasped', hair_over_body or "
                         "hair_style='twin-tails'")
    if class_schema not in ("v1", "v2"):
        raise ValueError(f"unknown class_schema {class_schema!r}")
    for nm, flag in (("glasses", glasses), ("headwear", headwear)):
        if not isinstance(flag, bool):
            raise ValueError(f"unknown {nm} {flag!r}")
        if flag and class_schema != "v2":
            raise ValueError(f"{nm}=True requires "
                             "class_schema='v2' (no v1 class)")
        if flag and view != "front":
            raise ValueError(f"{nm}=True requires front view "
                             "(profile/back geometry not modelled)")
    lw = int(rng.integers(2, 4)) * SS
    cx = SIZE // 2 + int(u(-14, 14))
    if fullbody:
        # ~7-heads figure: small head, garment ends mid-thigh, legs
        # and footwear fill the lower half of the frame; chibi is
        # ~2.5 heads: a much bigger head, short torso and legs
        face_w = u(140, 160) if chibi else u(92, 112)
        face_top = u(18, 38) if chibi else u(36, 56)
    else:
        # Portrait chibi: the head fills more of the frame
        face_w = u(200, 230) if chibi else u(150, 185)
        face_top = u(70, 95) if chibi else u(95, 125)
    # Male faces are squarer: a lower height/width ratio (same one
    # draw either way, so the RNG stream stays aligned).
    face_h = face_w * (u(1.05, 1.20) if male else u(1.10, 1.28))
    fcx, fcy = cx, face_top + face_h / 2
    hair_len = rng.choice(["long", "medium", "short"])
    if male and hair_len == "long":
        # Male long hair exists, but the corpus gap is short hair --
        # cap the longest draw; no extra RNG consumed.
        hair_len = "medium"
    if fullbody:
        if chibi:
            # Hair must not hang past the short chibi body
            hair_bottom = {"long": u(240, 300), "medium": u(190, 230),
                           "short": u(150, 180)}[hair_len]
        else:
            hair_bottom = {"long": u(300, 370), "medium": u(225, 265),
                           "short": u(175, 205)}[hair_len]
    else:
        hair_bottom = {"long": 500, "medium": 400, "short": 320}[hair_len]
    if male:
        # Shorter male hair mass (pure scaling, no extra RNG).
        hair_bottom *= 0.72
    if hair_style is None:
        hair_style = "loose"
    if hair_style not in ("loose", "twin-tails"):
        raise ValueError(f"unknown hair_style {hair_style!r}")
    twin = hair_style == "twin-tails"
    parts = {}

    S = SS  # shorthand: all coords below are in final px, scaled by S
    def X(v):
        return v * S

    # ---- back hair: full mass behind everything ----------------------
    im = _layer(); d = ImageDraw.Draw(im)
    hw = face_w * u(1.28, 1.45)
    if male:
        hw *= 0.92  # narrower male back-hair mass
    back_bottom = hair_bottom
    if twin:
        # Twin-tails: the central mass ends near the chin; the length
        # lives in the two tail layers instead. Clamped to 85% of the
        # loose bottom so it is ALWAYS shorter than the loose mass,
        # whatever the face size / hair length draw.
        hw *= 0.88
        back_bottom = min(face_top + face_h * 1.05, hair_bottom * 0.85)
    d.ellipse([X(cx - hw), X(face_top - 55), X(cx + hw), X(back_bottom)],
              fill=_shade(hair, 0.94), outline=line, width=lw)
    # side shading panels
    d.pieslice([X(cx - hw), X(face_top - 55), X(cx + hw), X(back_bottom)],
               start=80, end=150, fill=_shade(hair, 0.82))
    d.pieslice([X(cx - hw), X(face_top - 55), X(cx + hw), X(back_bottom)],
               start=30, end=100, fill=_shade(hair, 0.82))
    if back:
        # Back view: the mass IS the visible head/back surface,
        # so strand lines run down it (centre part + falls) --
        # the texture the splitter must read as hair-over-garment,
        # not as garment panels. Lines are clipped to the mass
        # alpha so the silhouette never grows spikes.
        alpha0 = np.asarray(im)[:, :, 3].copy()
        d = ImageDraw.Draw(im)
        for frac in (-0.62, -0.34, 0.0, 0.34, 0.62):
            x_top = cx + frac * hw * 0.55
            x_bot = cx + frac * hw * 0.92
            d.line([(X(x_top), X(face_top - 38)),
                    (X(x_bot), X(back_bottom - 24))],
                   fill=_shade(hair, 0.82), width=lw)
        arr = np.asarray(im).copy()
        arr[:, :, 3] = alpha0
        im = Image.fromarray(arr)
    if bw:
        im = _apply_tone(im, _shade(hair, 0.82), _shade(hair, 0.94))
    parts["back hair"] = im

    if twin:
        # Twin-tails: ONE layer per tail (class 1, back hair), tied
        # high at the sides of the head and hanging to hair_bottom
        # -- two separate pieces, never one mass (hard standard).
        # The polygon is built outer-edge -> tip -> inner-edge so it
        # stays simple for either side (sgn mirrors it).
        for side, sgn in (("l", -1), ("r", 1)):
            im = _layer(); d = ImageDraw.Draw(im)
            tx = cx + sgn * face_w * 0.52
            ty = face_top + face_h * 0.08
            tw = face_w * 0.24
            mid_y = ty + (hair_bottom - ty) * 0.55
            outer_top = (tx + sgn * tw / 2, ty)
            outer_mid = (tx + sgn * tw * 0.85, mid_y)
            tip = (tx + sgn * face_w * 0.08, hair_bottom)
            inner_mid = (tx - sgn * tw * 0.45, mid_y)
            inner_top = (tx - sgn * tw / 2, ty)
            d.polygon([(X(x), X(y)) for x, y in
                       (outer_top, outer_mid, tip, inner_mid, inner_top)],
                      fill=_shade(hair, 0.97), outline=line, width=lw)
            # tie band: darker hair across the tail at the tie point
            d.rectangle([X(tx - tw / 2), X(ty - 7),
                         X(tx + tw / 2), X(ty + 7)],
                        fill=_shade(hair, 0.55), outline=line,
                        width=max(2, lw // 2))
            if bw:
                im = _apply_tone(im, _shade(hair, 0.55),
                                 _shade(hair, 0.97))
            parts[f"tail-{side}"] = im

    # ---- neck ---------------------------------------------------------
    im = _layer(); d = ImageDraw.Draw(im)
    nw = face_w * 0.30
    d.rectangle([X(cx - nw / 2), X(face_top + face_h * 0.78),
                 X(cx + nw / 2), X(face_top + face_h * 1.12)],
                fill=skin_sh, outline=line, width=lw)
    if bw:
        im = _apply_tone(im, skin_sh, _shade(skin, 1.0))
    parts["neck"] = im

    # ---- topwear ------------------------------------------------------
    im = _layer(); d = ImageDraw.Draw(im)
    sh_y = face_top + face_h * 1.02
    # Male shoulders are broader (same one draw either way).
    sh_w = face_w * (u(1.30, 1.55) if male else u(1.05, 1.3))
    style = rng.integers(3)
    if male and style == 0:
        # No flared dress on the male figure -- straight top instead.
        style = 1
    if fullbody:
        # Chibi torso is short: the hem sits higher than mid-thigh
        hem_y = u(200, 240) if chibi else u(238, 302)
    else:
        hem_y = 505
    pants = bool(fullbody and rng.random() < (0.75 if male else 0.35))
    pants_bottom = hem_y + u(85, 120) if pants else hem_y
    if pleated:
        # Draws above consumed identically; trousers under a
        # pleated skirt are not the arrangement being taught.
        pants = False
        pants_bottom = hem_y
    # Pleated skirt: waistband partway down the garment, hem
    # below the dress hem so it hangs over the leg tops.
    waist_y = sh_y + (hem_y - sh_y) * 0.48
    skirt_hem_y = hem_y + 38
    if style == 0:  # flared dress
        pts = [(cx - sh_w / 2, sh_y), (cx + sh_w / 2, sh_y),
               (cx + sh_w * 0.78, hem_y), (cx - sh_w * 0.78, hem_y)]
    elif style == 1:  # straight top + skirt band
        pts = [(cx - sh_w / 2, sh_y), (cx + sh_w / 2, sh_y),
               (cx + sh_w * 0.55, hem_y), (cx - sh_w * 0.55, hem_y)]
    else:  # sailor: top + dark collar
        pts = [(cx - sh_w / 2, sh_y), (cx + sh_w / 2, sh_y),
               (cx + sh_w * 0.6, hem_y), (cx - sh_w * 0.6, hem_y)]
    if pleated:
        # Topwear tucks under the waistband: it ends just below
        # the waist, never reaching the skirt hem or the legs.
        pts = [(cx - sh_w / 2, sh_y), (cx + sh_w / 2, sh_y),
               (cx + sh_w * 0.52, waist_y + 12),
               (cx - sh_w * 0.52, waist_y + 12)]
    d.polygon([(X(x), X(y)) for x, y in pts], fill=_shade(dress, 1.0),
              outline=line)
    if pants:  # garment trouser legs over the thighs (still topwear)
        for sgn in (-1, 1):
            lx = cx + sgn * face_w * 0.21
            lw2 = face_w * 0.20
            d.polygon([(X(lx - lw2 / 2), X(hem_y - 14)),
                       (X(lx + lw2 / 2), X(hem_y - 14)),
                       (X(lx + lw2 / 2 - 3), X(pants_bottom)),
                       (X(lx - lw2 / 2 + 3), X(pants_bottom))],
                      fill=_shade(dress, 0.96), outline=line, width=lw)
    # sleeves (profile: ONE near sleeve over the near arm --
    # drawn pre-transform so the depth narrowing lands it there)
    if profile:
        d.ellipse([X(cx - 17), X(sh_y - 6), X(cx + 39), X(sh_y + 62)],
                  fill=_shade(dress, 0.92), outline=line, width=lw)
    else:
        for sgn in (-1, 1):
            d.ellipse([X(cx + sgn * sh_w / 2 - 26), X(sh_y - 6),
                       X(cx + sgn * sh_w / 2 + 30), X(sh_y + 62)],
                      fill=_shade(dress, 0.92), outline=line, width=lw)
    # collar / trim (front only; the back shows a centre seam,
    # profile shows a front-edge placket, no collar/buttons)
    if back:
        d.line([(X(cx), X(sh_y + 8)), (X(cx), X(hem_y - 8))],
               fill=dress_dark, width=max(2, lw // 2))
    elif profile:
        d.line([(X(cx + sh_w * 0.34), X(sh_y + 8)),
                (X(cx + sh_w * 0.34), X(hem_y - 8))],
               fill=dress_dark, width=max(2, lw // 2))
    elif style == 2:
        d.polygon([(X(cx - 44), X(sh_y)), (X(cx + 44), X(sh_y)),
                   (X(cx), X(sh_y + 52))], fill=dress_dark, outline=line)
    else:
        d.rectangle([X(cx - 40), X(sh_y), X(cx + 40), X(sh_y + 16)],
                    fill=dress_dark)
        for bx in (-16, 0, 16):
            d.ellipse([X(cx + bx - 4), X(sh_y + 66), X(cx + bx + 4),
                       X(sh_y + 74)], fill=dress_dark)
    if style == 1 and not fullbody:
        d.rectangle([X(cx - sh_w * 0.55), X(430), X(cx + sh_w * 0.55),
                     X(446)], fill=dress_dark)
    if bw:
        # Shade panels as screentone: collar/trim/band, sleeves, pants.
        im = _apply_tone(im, dress_dark, _shade(dress, 1.0))
        im = _apply_tone(im, _shade(dress, 0.92), _shade(dress, 1.0))
        if pants:
            im = _apply_tone(im, _shade(dress, 0.96), _shade(dress, 1.0))
    parts["topwear"] = im

    if pleated:
        # Separate pleated skirt layer: flared trapezoid from the
        # waistband to a hem over the leg tops, alternating pleat
        # panels (the schoolgirl skirt geometry the corpus never
        # showed -- pleats are what throw the tall zones the
        # splitter misreads). Its OWN piece, never fused with
        # topwear or legs.
        im = _layer(); d = ImageDraw.Draw(im)
        waist_hw = sh_w * 0.54
        hem_hw = sh_w * 0.92
        d.polygon([(X(cx - waist_hw), X(waist_y)),
                   (X(cx + waist_hw), X(waist_y)),
                   (X(cx + hem_hw), X(skirt_hem_y)),
                   (X(cx - hem_hw), X(skirt_hem_y))],
                  fill=_shade(dress, 0.78), outline=line, width=lw)
        n_pleats = 7
        for i in range(n_pleats):
            f0, f1 = i / n_pleats, (i + 1) / n_pleats
            if i % 2 == 0:
                continue  # light panels keep the base shade
            d.polygon([(X(cx - waist_hw + 2 * waist_hw * f0),
                        X(waist_y + 14)),
                       (X(cx - waist_hw + 2 * waist_hw * f1),
                        X(waist_y + 14)),
                       (X(cx - hem_hw + 2 * hem_hw * f1),
                        X(skirt_hem_y)),
                       (X(cx - hem_hw + 2 * hem_hw * f0),
                        X(skirt_hem_y))],
                      fill=_shade(dress, 0.60))
        for i in range(1, n_pleats):  # fold lines waist -> hem
            f = i / n_pleats
            d.line([(X(cx - waist_hw + 2 * waist_hw * f),
                     X(waist_y + 14)),
                    (X(cx - hem_hw + 2 * hem_hw * f),
                     X(skirt_hem_y))], fill=line,
                   width=max(2, lw // 2))
        d.rectangle([X(cx - waist_hw), X(waist_y),
                     X(cx + waist_hw), X(waist_y + 14)],
                    fill=dress_dark, outline=line,
                    width=max(2, lw // 2))
        if bw:
            im = _apply_tone(im, dress_dark, _shade(dress, 0.78))
            im = _apply_tone(im, _shade(dress, 0.60),
                             _shade(dress, 0.78))
        parts["skirt"] = im

    # ---- legs + footwear (full-body only) ------------------------------
    if fullbody:
        # Default coin flip consumed identically for every
        # legwear_style (incl. the conditional colour draw), so
        # downstream RNG -- and every non-leg part -- is aligned
        # with the default render of the same seed.
        tights = rng.random() < 0.55
        hose_c = [(118, 118, 124), (52, 50, 56), (238, 236, 234),
                  (96, 74, 66)][rng.integers(4)] if tights else (52, 50, 56)
        worn = legwear_style or ("tights" if tights else "bare")
        leg_c = hose_c if worn == "tights" else skin
        if bw:
            leg_c = _grey(leg_c)
            hose_c = _grey(hose_c)
        ankle_y = u(380, 400) if chibi else u(448, 466)
        leg_top = pants_bottom - 12 if pants else hem_y - 10
        for side, sgn in (("l", -1), ("r", 1)):
            im = _layer(); d = ImageDraw.Draw(im)
            lx = cx + sgn * face_w * 0.21
            lw2 = face_w * u(0.17, 0.21)
            d.polygon([(X(lx - lw2 / 2), X(leg_top)),
                       (X(lx + lw2 / 2), X(leg_top)),
                       (X(lx + lw2 / 2 - 4), X(ankle_y)),
                       (X(lx - lw2 / 2 + 4), X(ankle_y))],
                      fill=_shade(leg_c, 1.0), outline=line, width=lw)
            if worn in ("thigh-highs", "knee-socks"):
                # Cuffed stocking/sock column inside the leg layer
                # (hosiery rides class 15): bare skin above the
                # cuff, hose below it to the ankle, each leg its
                # OWN layer -- never fused, never footwear.
                frac = 0.30 if worn == "thigh-highs" else 0.58
                cuff_y = leg_top + (ankle_y - leg_top) * frac
                def half(y):
                    return lw2 / 2 - 4 * (y - leg_top) / (ankle_y - leg_top)
                d.polygon([(X(lx - half(cuff_y)), X(cuff_y)),
                           (X(lx + half(cuff_y)), X(cuff_y)),
                           (X(lx + half(ankle_y)), X(ankle_y)),
                           (X(lx - half(ankle_y)), X(ankle_y))],
                          fill=_shade(hose_c, 1.0), outline=line,
                          width=lw)
                d.rectangle([X(lx - half(cuff_y)), X(cuff_y),
                             X(lx + half(cuff_y)), X(cuff_y + 12)],
                            fill=_shade(hose_c, 0.7), outline=line,
                            width=max(2, lw // 2))
                if bw:
                    im = _apply_tone(im, _shade(hose_c, 0.7),
                                     _shade(hose_c, 1.0))
                    d = ImageDraw.Draw(im)
            # knee shading tick (shade of whatever covers the knee)
            ky = leg_top + (ankle_y - leg_top) * 0.52
            tick_c = hose_c if worn in ("tights", "thigh-highs") else leg_c
            d.line([(X(lx - lw2 * 0.2), X(ky)), (X(lx + lw2 * 0.1),
                    X(ky + 5))], fill=_shade(tick_c, 0.8), width=lw)
            parts[f"leg-{side}"] = im
            im = _layer(); d = ImageDraw.Draw(im)
            shoe_c = [(52, 44, 40), (240, 240, 242), (120, 52, 48),
                      (66, 60, 88)][rng.integers(4)]
            if bw:
                shoe_c = _grey(shoe_c)
            sw2 = lw2 + u(12, 20)
            # Chibi shoes end higher (the whole figure is shorter);
            # standard shoes end near the frame bottom.
            shoe_bottom = u(420, 432) if chibi else u(494, 504)
            if boots:
                # Knee-high shaft over the shin (class 16, its own
                # layer per side): cuff ~58% of the visible leg
                # above the ankle, tapering to the foot. The leg
                # layer underneath stays complete in gt_full; the
                # visible map keeps only leg above the cuff. No
                # extra RNG -- geometry derives from the leg draws.
                boot_top = ankle_y - (ankle_y - leg_top) * 0.58
                bw_top = lw2 + 10
                d.polygon([(X(lx - bw_top / 2), X(boot_top)),
                           (X(lx + bw_top / 2), X(boot_top)),
                           (X(lx + sw2 / 2), X(ankle_y + 10)),
                           (X(lx - sw2 / 2), X(ankle_y + 10))],
                          fill=_shade(shoe_c, 1.0), outline=line,
                          width=lw)
                # cuff band across the shaft top
                d.rectangle([X(lx - bw_top / 2), X(boot_top),
                             X(lx + bw_top / 2), X(boot_top + 15)],
                            fill=_shade(shoe_c, 0.7), outline=line,
                            width=max(2, lw // 2))
            d.rounded_rectangle([X(lx - sw2 / 2), X(ankle_y - 8),
                                 X(lx + sw2 / 2), X(shoe_bottom)],
                                radius=X(9), fill=_shade(shoe_c, 1.0),
                                outline=line, width=lw)
            d.rectangle([X(lx - sw2 / 2), X(ankle_y + 16),
                         X(lx + sw2 / 2), X(ankle_y + 22)],
                        fill=_shade(shoe_c, 0.7))
            if bw:
                im = _apply_tone(im, _shade(shoe_c, 0.7),
                                 _shade(shoe_c, 1.0))
            parts[f"footwear-{side}"] = im

    # ---- arms (skin, from sleeves downward) ---------------------------
    clasp_hand_y = None  # both hands meet at ONE height (first draw)
    for side, sgn in (("l", -1), ("r", 1)):
        im = _layer(); d = ImageDraw.Draw(im)
        ax = cx + sgn * (sh_w / 2 + 8)
        # Male arms are wider (half-width 18 vs 15).
        ahw = 18 if male else 15
        # Same length draw in both poses: the RNG stream (and so
        # every later part) stays aligned with the down pose.
        arm_len = u(80, 110) if chibi else u(120, 165)
        if clasped:
            # Forearm angled in across the garment, hand clasped
            # over the other at the centre front. Drawn as an
            # outlined thick polyline (wide line-colour pass under
            # a skin pass) plus a complete hand ellipse with
            # finger ticks -- each arm/hand is its own layer, the
            # hands overlap but are never one fused piece.
            if clasp_hand_y is None:
                clasp_hand_y = sh_y + arm_len * 0.92
                if fullbody and not chibi:
                    # Hands rest over the skirt/upper legs, not knees
                    clasp_hand_y = min(clasp_hand_y, hem_y + 25)
            hand_y = clasp_hand_y
            pts = [(ax, sh_y + 48),
                   (cx + sgn * (sh_w / 2 + 10), sh_y + arm_len * 0.55),
                   (cx + sgn * 16, hand_y)]
            xy = [(X(x), X(y)) for x, y in pts]
            d.line(xy, fill=line, width=int(X(ahw * 2)) + lw,
                   joint="curve")
            d.line(xy, fill=_shade(skin, 1.0), width=int(X(ahw * 2)),
                   joint="curve")
            hx, hy = cx + sgn * 11, hand_y + 8
            d.ellipse([X(hx - 19), X(hy - 14), X(hx + 19), X(hy + 14)],
                      fill=_shade(skin, 1.0), outline=line, width=lw)
            for fx in (-9, 0, 9):
                d.line([(X(hx + fx), X(hy - 8)), (X(hx + fx), X(hy + 6))],
                       fill=_shade(skin, 0.8), width=max(2, lw // 2))
        else:
            d.rounded_rectangle([X(ax - ahw), X(sh_y + 48), X(ax + ahw),
                                 X(sh_y + arm_len)], radius=X(14),
                                fill=_shade(skin, 1.0), outline=line,
                                width=lw)
        parts[f"arm-{side}"] = im

    # ---- hair falls over the body (optional) --------------------------
    if hair_over_body:
        # One layer per fall (class 1): from the side of the head,
        # over shoulder/chest, tapering to a tip at hair_bottom
        # (at least well past the shoulder line, even when the
        # hair-length draw was short -- the fall IS the length).
        fall_bottom = min(505, max(hair_bottom, sh_y + 90))
        for side, sgn in (("l", -1), ("r", 1)):
            im = _layer(); d = ImageDraw.Draw(im)
            tx = cx + sgn * face_w * 0.46
            ty = face_top + face_h * 0.18
            tw = face_w * 0.34
            mid_y = ty + (fall_bottom - ty) * 0.55
            pts = [(tx + sgn * tw / 2, ty),
                   (tx + sgn * tw * 0.58, mid_y),
                   (tx - sgn * tw * 0.05, fall_bottom),
                   (tx - sgn * tw * 0.50, mid_y),
                   (tx - sgn * tw / 2, ty)]
            d.polygon([(X(x), X(y)) for x, y in pts],
                      fill=_shade(hair, 0.97), outline=line, width=lw)
            # strand shading line down the middle of the fall
            d.line([(X(tx), X(ty + 18)),
                    (X(tx - sgn * tw * 0.08), X(fall_bottom - 26))],
                   fill=_shade(hair, 0.82), width=lw)
            if bw:
                im = _apply_tone(im, _shade(hair, 0.82),
                                 _shade(hair, 0.97))
            parts[f"fall-{side}"] = im

    # ---- ears ----------------------------------------------------------
    for side, sgn in (("l", -1), ("r", 1)):
        im = _layer(); d = ImageDraw.Draw(im)
        ex = cx + sgn * face_w / 2
        d.ellipse([X(ex - 10), X(fcy + 6), X(ex + 10), X(fcy + 44)],
                  fill=_shade(skin, 1.0), outline=line, width=lw)
        if not back:
            parts[f"ear-{side}"] = im

    # ---- face ----------------------------------------------------------
    im = _layer(); d = ImageDraw.Draw(im)
    d.ellipse([X(cx - face_w / 2), X(face_top), X(cx + face_w / 2),
               X(face_top + face_h)], fill=_shade(skin, 1.0),
              outline=line, width=lw)
    if rng.random() < (0.25 if male else 0.8):
        # profile: only the near cheek's blush exists
        for sgn in ((1,) if profile else (-1, 1)):
            d.ellipse([X(cx + sgn * face_w * 0.30 - 15), X(fcy + face_h * 0.22),
                       X(cx + sgn * face_w * 0.30 + 15), X(fcy + face_h * 0.30)],
                      fill=_shade(_grey((250, 175, 170)), 1.0) if bw
                      else (250, 175, 170, 255))
    if not back:
        parts["face"] = im

    # ---- front hair assembly: strands + base ---------------------------
    strand_layers = []
    # Male bangs are shallower (same one draw either way).
    bang_bottom = face_top + face_h * (u(0.10, 0.18) if male
                                       else u(0.16, 0.26))
    n_bangs = int(rng.integers(4, 8))
    edges = np.linspace(cx - face_w * 0.52, cx + face_w * 0.52, n_bangs + 1)
    for i in range(n_bangs):
        im = _layer(); d = ImageDraw.Draw(im)
        x0, x1 = edges[i], edges[i + 1]
        mid = (x0 + x1) / 2
        tip = bang_bottom + u(-8, 16)
        d.polygon([(X(x0), X(face_top - 46)), (X(x1), X(face_top - 46)),
                   (X(mid + u(-4, 4)), X(tip))], fill=_shade(hair, 1.0))
        d.line([(X(x0), X(face_top - 46)), (X(mid), X(tip)),
                (X(x1), X(face_top - 46))], fill=line, width=lw)
        strand_layers.append(im)
    if chibi and fullbody:
        # Locks must not hang past the short chibi body either
        lock_len = {"long": u(150, 200), "medium": u(110, 150),
                    "short": u(70, 110)}[hair_len]
    else:
        lock_len = {"long": u(210, 280), "medium": u(150, 210),
                    "short": u(90, 140)}[hair_len]
    if male:
        lock_len *= 0.6  # short male side locks
    for sgn in (-1, 1):
        im = _layer(); d = ImageDraw.Draw(im)
        x0 = cx + sgn * face_w * 0.46
        x1 = cx + sgn * face_w * 0.66
        d.polygon([(X(min(x0, x1)), X(face_top - 40)),
                   (X(max(x0, x1)), X(face_top - 40)),
                   (X((x0 + x1) / 2 + sgn * 6), X(face_top + lock_len))],
                  fill=_shade(hair, 0.97))
        d.line([(X(min(x0, x1)), X(face_top - 40)),
                (X((x0 + x1) / 2 + sgn * 6), X(face_top + lock_len)),
                (X(max(x0, x1)), X(face_top - 40))], fill=line, width=lw)
        strand_layers.append(im)
    # hair base = filled silhouette of the whole front assembly
    base = _layer()
    for sl in strand_layers:
        base = Image.alpha_composite(base, sl)
    ba = np.asarray(base)[:, :, 3] > 30
    import cv2
    ba = cv2.morphologyEx(ba.astype(np.uint8), cv2.MORPH_CLOSE,
                          np.ones((15 * S, 15 * S), np.uint8)).astype(bool)
    cnts, _ = cv2.findContours(ba.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(ba)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    base_im = Image.new("RGBA", base.size, _shade(hair, 0.86))
    base_im.putalpha(Image.fromarray((filled * 255).astype(np.uint8)))
    if bw:
        base_im = _apply_tone(base_im, _shade(hair, 0.86),
                              _shade(hair, 1.0))
    strand_names = []
    if not back:
        parts["hair base"] = base_im
        for i, sl in enumerate(strand_layers):
            nm = f"strand_{i + 1:02d}"
            parts[nm] = sl
            strand_names.append(nm)

    # ---- eyes ----------------------------------------------------------
    eye_y = face_top + face_h * u(0.44, 0.50)
    eye_dx = face_w * u(0.24, 0.28)
    eye_w = face_w * u(0.21, 0.26)
    if chibi:
        # Chibi eyes are oversized relative to the head
        eye_w *= 1.2
    if male:
        # Male eyes are smaller relative to the head
        eye_w *= 0.88
    eye_h = eye_w * u(0.72, 0.85)
    for side, sgn in (("l", -1), ("r", 1)):
        ex = cx + sgn * eye_dx
        im = _layer(); d = ImageDraw.Draw(im)
        d.ellipse([X(ex - eye_w / 2), X(eye_y - eye_h / 2),
                   X(ex + eye_w / 2), X(eye_y + eye_h / 2)],
                  fill=(252, 252, 252, 255), outline=line, width=lw)
        if not back:
            parts[f"eyewhite-{side}"] = im
        im = _layer(); d = ImageDraw.Draw(im)
        r = eye_w * 0.30
        d.ellipse([X(ex - r), X(eye_y - r), X(ex + r), X(eye_y + r)],
                  fill=_shade(eye_c, 1.0))
        d.ellipse([X(ex - r * 0.45), X(eye_y - r * 0.45),
                   X(ex + r * 0.45), X(eye_y + r * 0.45)],
                  fill=_shade(_grey((25, 15, 12)), 1.0) if bw
                  else (25, 15, 12, 255))
        d.ellipse([X(ex - r * 0.55), X(eye_y - r * 0.75),
                   X(ex - r * 0.15), X(eye_y - r * 0.35)],
                  fill=(255, 255, 255, 255))
        if not back:
            parts[f"iris-{side}"] = im
        im = _layer(); d = ImageDraw.Draw(im)
        d.arc([X(ex - eye_w / 2 - 2), X(eye_y - eye_h / 2 - 4),
               X(ex + eye_w / 2 + 2), X(eye_y + eye_h / 2)],
              start=180, end=360, fill=line, width=lw * 2)
        d.line([(X(ex - eye_w / 2), X(eye_y + eye_h * 0.18)),
                (X(ex + eye_w / 2), X(eye_y + eye_h * 0.18))],
               fill=_shade(line[:3], 1.4), width=max(2, lw // 2))
        if not back:
            parts[f"eyelash-{side}"] = im
        im = _layer(); d = ImageDraw.Draw(im)
        # Male brows sit closer to the eye and are drawn thicker.
        brow_y = eye_y - eye_h * (u(0.80, 1.05) if male
                                  else u(0.95, 1.25))
        d.line([(X(ex - eye_w * 0.55), X(brow_y + 4)),
                (X(ex + eye_w * 0.55), X(brow_y))],
               fill=_shade(hair, 0.55), width=lw + (4 if male else 2))
        if not back:
            parts[f"eyebrow-{side}"] = im

    # ---- nose + mouth ---------------------------------------------------
    im = _layer(); d = ImageDraw.Draw(im)
    ny = face_top + face_h * 0.66
    d.line([(X(cx + 2), X(ny)), (X(cx - 3), X(ny + 9))],
           fill=_shade(skin, 0.72), width=lw)
    if not back:
        parts["nose"] = im
    im = _layer(); d = ImageDraw.Draw(im)
    my = face_top + face_h * 0.80
    if rng.random() < 0.5:
        d.arc([X(cx - 13), X(my - 8), X(cx + 13), X(my + 10)],
              start=15, end=165,
              fill=_shade(_grey((190, 80, 90)), 1.0) if bw
              else (190, 80, 90, 255), width=lw)
    else:
        d.ellipse([X(cx - 8), X(my - 4), X(cx + 8), X(my + 7)],
                  fill=_shade(_grey((205, 95, 105)), 1.0) if bw
                  else (205, 95, 105, 255), outline=line,
                  width=max(2, lw // 2))
    if not back:
        parts["mouth"] = im

    # ---- accessories (student-v2 only, front view) ---------------------
    if glasses:
        # Frames ONLY: lens interiors stay transparent, so the
        # iris/eyewhite/lash inside keep their own classes --
        # a filled lens would teach eyewear swallowing the eye
        # stack (the glasses-fused-into-face failure). Bridge +
        # temples to the face edge; one layer, never fused
        # with face or hair.
        im = _layer(); d = ImageDraw.Draw(im)
        frame = _shade(_grey((40, 40, 48)), 1.0) if bw \
            else (40, 40, 48, 255)
        gw, gh = eye_w * 1.30, eye_h * 1.55
        for sgn in (-1, 1):
            ex = cx + sgn * eye_dx
            d.rounded_rectangle(
                [X(ex - gw / 2), X(eye_y - gh / 2),
                 X(ex + gw / 2), X(eye_y + gh / 2)],
                radius=X(gh * 0.32), outline=frame, width=lw + 2)
            d.line([(X(ex + sgn * gw / 2), X(eye_y - gh * 0.18)),
                    (X(cx + sgn * face_w * 0.54),
                     X(eye_y - gh * 0.30))],
                   fill=frame, width=lw + 2)
        d.line([(X(cx - eye_dx + gw / 2), X(eye_y - gh * 0.22)),
                (X(cx + eye_dx - gw / 2), X(eye_y - gh * 0.22))],
               fill=frame, width=lw + 2)
        parts["glasses"] = im
    if headwear:
        # Hat: crown over the hair top + brim band across the
        # bangs -- its OWN layer occluding hair, never fused
        # into the front-hair mass (hats ride front hair today
        # because no class/layer exists for them).
        im = _layer(); d = ImageDraw.Draw(im)
        brim_y = face_top - face_h * 0.16
        brim_hw = face_w * 0.78
        d.pieslice([X(cx - face_w * 0.52), X(brim_y - face_h * 0.52),
                    X(cx + face_w * 0.52), X(brim_y + face_h * 0.10)],
                   start=180, end=360, fill=_shade(dress, 0.72),
                   outline=line, width=lw)
        d.ellipse([X(cx - brim_hw), X(brim_y - face_h * 0.07),
                   X(cx + brim_hw), X(brim_y + face_h * 0.07)],
                  fill=_shade(dress, 0.60), outline=line, width=lw)
        d.rectangle([X(cx - face_w * 0.52), X(brim_y - face_h * 0.13),
                     X(cx + face_w * 0.52), X(brim_y - face_h * 0.02)],
                    fill=dress_dark)
        if bw:
            im = _apply_tone(im, _shade(dress, 0.60),
                             _shade(dress, 0.72))
            im = _apply_tone(im, dress_dark, _shade(dress, 0.72))
        parts["headwear"] = im

    # ---- side view: profile transform of the drawn parts -------------
    if profile:
        # Every part above was drawn exactly as in front view
        # (RNG identical); profile is an exact per-layer
        # transform, so gt_full stays pixel-true. Facing right:
        # hair mass behind, face narrower and forward, ONE
        # eye/brow/ear, nose/mouth at the profile edge, torso
        # depth-narrowed, near arm over the garment, far arm
        # behind it, legs in stride. Far-side pieces are
        # removed, never fused into their near twins.
        fw = face_w
        parts["back hair"] = _shift_layer(
            _scale_x_layer(parts["back hair"], 0.78, cx), -0.30 * fw)
        parts["neck"] = _shift_layer(
            _scale_x_layer(parts["neck"], 0.70, cx), 0.08 * fw)
        parts["topwear"] = _scale_x_layer(parts["topwear"], 0.70, cx)
        if "skirt" in parts:
            parts["skirt"] = _scale_x_layer(parts["skirt"], 0.72, cx)
        # far arm peeks behind the torso's back edge; near arm
        # hangs over the garment near its centre
        parts["arm-l"] = _shift_layer(parts["arm-l"], sh_w * 0.20 - 8)
        parts["arm-r"] = _shift_layer(parts["arm-r"], -sh_w / 2)
        if fullbody:
            parts["leg-l"] = _shift_layer(parts["leg-l"], -20)
            parts["leg-r"] = _shift_layer(parts["leg-r"], 16)
            parts["footwear-l"] = _shift_layer(parts["footwear-l"], -20)
            parts["footwear-r"] = _shift_layer(parts["footwear-r"], 22)
        parts["face"] = _shift_layer(
            _scale_x_layer(parts["face"], 0.82, cx), 0.16 * fw)
        # near ear sits ON the face surface, behind the eye,
        # narrower than the front-view ear silhouette
        parts["ear-r"] = _shift_layer(
            _scale_x_layer(parts["ear-r"], 0.60, cx), -0.28 * fw)
        for nm in ("eyewhite-r", "iris-r", "eyelash-r", "eyebrow-r"):
            parts[nm] = _shift_layer(parts[nm], 0.20 * fw)
        parts["nose"] = _shift_layer(parts["nose"], 0.58 * fw)
        parts["mouth"] = _shift_layer(parts["mouth"], 0.42 * fw)
        parts["hair base"] = _shift_layer(
            _scale_x_layer(parts["hair base"], 0.85, cx), -0.05 * fw)
        # strands: bangs narrow+forward, far lock removed, near
        # lock hangs in front of the face/chest; renumber so
        # strand names stay contiguous
        far_lock = strand_names[-2]
        near_lock = strand_names[-1]
        kept = []
        for nm in strand_names:
            if nm == far_lock:
                del parts[nm]
                continue
            if nm == near_lock:
                parts[nm] = _shift_layer(parts[nm], -0.10 * fw)
            else:
                parts[nm] = _shift_layer(
                    _scale_x_layer(parts[nm], 0.85, cx), 0.08 * fw)
            kept.append(nm)
        strand_names = []
        for i, nm in enumerate(kept):
            new = f"strand_{i + 1:02d}"
            if new != nm:
                parts[new] = parts.pop(nm)
            strand_names.append(new)
        for nm in ("ear-l", "eyewhite-l", "iris-l", "eyelash-l",
                   "eyebrow-l"):
            del parts[nm]

    # ---- composite + visible masks + classmap ---------------------------
    # Front features above are drawn (RNG consumed identically)
    # but not stored in back view: no face/ears/eyes/brows/nose/
    # mouth/bangs exist from behind.
    order = [nm for nm in Z_ORDER if nm in parts] + strand_names + [
        nm for nm in ("eyewhite-l", "eyewhite-r", "iris-l", "iris-r",
                      "eyelash-l", "eyelash-r", "eyebrow-l",
                      "eyebrow-r", "nose", "mouth", "glasses",
                      "headwear") if nm in parts]
    if profile:
        # Far arm behind the garment; near ear on the face
        # surface (in front of the face plate, behind strands).
        order.remove("arm-l")
        order.insert(order.index("topwear"), "arm-l")
        order.remove("ear-r")
        order.insert(order.index("face") + 1, "ear-r")
    if back:
        # The hair mass hangs down the back IN FRONT of garment,
        # skirt and arms; legs/footwear stay visible below it.
        order.remove("back hair")
        order.insert(order.index("arm-r") + 1, "back hair")
    full = {k: _down(v) for k, v in parts.items()}
    comp = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    for nm in order:
        comp = Image.alpha_composite(comp, full[nm])
    covered = np.zeros((SIZE, SIZE), bool)
    visible = {}
    classmap = np.zeros((SIZE, SIZE), np.uint8)
    for nm in reversed(order):
        a = np.asarray(full[nm])[:, :, 3] > 30
        vis = a & ~covered
        visible[nm] = vis
        cid = CLASS_OF.get(nm, 8 if nm.startswith("strand") else 0)
        if class_schema == "v2" and nm in CLASS_OF_V2:
            cid = CLASS_OF_V2[nm]
        classmap[vis] = cid
        covered |= a
    meta = {"hair": hair, "skin": skin, "eye": eye_c, "dress": dress,
            "hair_len": hair_len, "hair_style": hair_style,
            "body_style": body_style, "gender": gender,
            "arm_pose": arm_pose, "hair_over_body": bool(hair_over_body),
            "footwear_style": footwear_style,
            "legwear_style": (worn if fullbody else None),
            "garment_style": garment_style, "view": view,
            "class_schema": class_schema,
            "glasses": bool(glasses), "headwear": bool(headwear),
            "style": int(style),
            "face_w": float(face_w), "face_top": float(face_top),
            "fullbody": bool(fullbody), "bw": bool(bw),
            "screentone": bool(bw)}
    return comp, classmap, full, visible, meta


def render_sheet(seed, views=("front", "side", "back"), gap=36,
                 margin=24, **kw):
    """Render a multi-view character sheet (turnaround) with GT.

    The same seed is rendered once per view -- ONE character, same
    palette and geometry, exactly like a real turnaround sheet --
    each view cropped to its alpha bbox and placed bottom-aligned
    (feet on one baseline) with a clear background gap between
    figures. Parts carry the view prefix split_sheet emits
    ("front face", "side topwear", "back back hair", ...), each
    still its OWN layer, never fused across views; meta["bands"]
    records each figure's exact alpha bbox on the sheet canvas --
    the ground truth split_sheet's column-band finder and the
    view labeller are judged against (front = iris pair, side =
    one iris, back = no face at all). Layouts are any non-empty
    ordered subset of ("front", "side", "back") without repeats,
    so front+side, side+back and reversed sheets are covered too.
    Extra kw go to render_character (fullbody defaults True --
    a turnaround shows the whole figure). Returns the same
    (composite, classmap, full, visible, meta) shape as
    render_character, on the sheet canvas instead of SIZE x SIZE.
    """
    views = tuple(views)
    if not views or len(set(views)) != len(views) or any(
            v not in ("front", "side", "back") for v in views):
        raise ValueError(f"unknown sheet views {views!r}")
    if gap < 8 or margin < 0:
        # Figures must stay separate bands: a gap under the
        # band finder's minimum would teach fused figures.
        raise ValueError(f"sheet gap/margin too small: {gap}/{margin}")
    kw.setdefault("fullbody", True)
    rendered = []
    for view in views:
        comp, classmap, full, visible, meta = render_character(
            np.random.default_rng(seed), view=view, **kw)
        alpha = np.asarray(comp)[:, :, 3] > 30
        ys, xs = np.where(alpha)
        box = (int(xs.min()), int(ys.min()),
               int(xs.max()) + 1, int(ys.max()) + 1)
        rendered.append((view, comp, classmap, full, visible, meta, box))
    width = (2 * margin + sum(b[2] - b[0] for *_, b in rendered)
             + gap * (len(rendered) - 1))
    height = 2 * margin + max(b[3] - b[1] for *_, b in rendered)
    comp = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    classmap = np.zeros((height, width), np.uint8)
    full, visible, bands = {}, {}, []
    x = margin
    for view, vcomp, vcm, vfull, vvis, _meta, box in rendered:
        bw_, bh_ = box[2] - box[0], box[3] - box[1]
        y = height - margin - bh_  # feet on one baseline
        bands.append([x, y, x + bw_, y + bh_])
        comp.alpha_composite(vcomp.crop(box), (x, y))
        sub = vcm[box[1]:box[3], box[0]:box[2]]
        region = classmap[y:y + bh_, x:x + bw_]
        region[sub > 0] = sub[sub > 0]
        for nm, layer in vfull.items():
            canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            canvas.alpha_composite(layer.crop(box), (x, y))
            full[f"{view} {nm}"] = canvas
            vis = np.zeros((height, width), bool)
            vis[y:y + bh_, x:x + bw_] = vvis[nm][box[1]:box[3],
                                                  box[0]:box[2]]
            visible[f"{view} {nm}"] = vis
        x += bw_ + gap
    meta = {"layout": "sheet", "seed": int(seed),
            "views": list(views), "gap": gap, "margin": margin,
            "bands": bands, "canvas": [width, height],
            "view_meta": {r[0]: r[5] for r in rendered}}
    return comp, classmap, full, visible, meta


def _write_sample(sdir, comp, classmap, full, visible, meta):
    os.makedirs(os.path.join(sdir, "gt_full"), exist_ok=True)
    os.makedirs(os.path.join(sdir, "gt_visible"), exist_ok=True)
    comp.save(os.path.join(sdir, "composite.png"))
    Image.fromarray(classmap).save(os.path.join(sdir, "classmap.png"))
    for nm, layer in full.items():
        layer.save(os.path.join(sdir, "gt_full", nm + ".png"))
        vis = layer.copy()
        alpha = np.asarray(vis)[:, :, 3].copy()
        alpha[~visible[nm]] = 0
        vis.putalpha(Image.fromarray(alpha))
        vis.save(os.path.join(sdir, "gt_visible", nm + ".png"))
    with open(os.path.join(sdir, "meta.json"), "w") as f:
        json.dump(meta, f)


def generate(out_dir, seeds, split_name, hard=False, fullbody=False,
             bw=False, hair_style=None, body_style=None, gender=None,
             arm_pose=None, hair_over_body=False, footwear_style=None,
             legwear_style=None, garment_style=None, view=None,
             class_schema="v1", glasses_frac=0.0, headwear_frac=0.0):
    """Write one corpus split; returns the mix actually written.

    class_schema="v2" (queue item 6 step 3) renders student-v2
    ground truth (bottomwear 17 / eyewear 18 / headwear 19).
    glasses_frac / headwear_frac are the share of samples wearing
    each accessory, decided per seed from a SEPARATE rng so the
    character stream (and every other part) is untouched -- the
    same seed with and without accessories is the same character.
    Accessories need v2 + front view; asking otherwise raises
    instead of silently writing a corpus with no accessory px.
    """
    if class_schema not in ("v1", "v2"):
        raise ValueError(f"unknown class_schema {class_schema!r}")
    for nm, frac in (("glasses_frac", glasses_frac),
                     ("headwear_frac", headwear_frac)):
        if not 0.0 <= frac <= 1.0:
            raise ValueError(f"{nm} {frac!r} outside [0, 1]")
        if frac > 0 and class_schema != "v2":
            raise ValueError(f"{nm}>0 requires class_schema='v2' "
                             "(no v1 class for the accessory)")
        if frac > 0 and view not in (None, "front"):
            raise ValueError(f"{nm}>0 requires front view "
                             "(profile/back geometry not modelled)")
    os.makedirs(out_dir, exist_ok=True)
    seeds = list(seeds)
    n_glasses = n_headwear = 0
    for seed in seeds:
        # Accessory coin flips live on their own stream: seed +
        # fixed offsets, never the character rng.
        acc = np.random.default_rng(seed + 777000)
        glasses = bool(acc.random() < glasses_frac)
        headwear = bool(acc.random() < headwear_frac)
        n_glasses += glasses
        n_headwear += headwear
        rng = np.random.default_rng(seed)
        comp, classmap, full, visible, meta = render_character(
            rng, hard, fullbody=fullbody, bw=bw, hair_style=hair_style,
            body_style=body_style, gender=gender, arm_pose=arm_pose,
            hair_over_body=hair_over_body,
            footwear_style=footwear_style,
            legwear_style=legwear_style,
            garment_style=garment_style, view=view,
            class_schema=class_schema, glasses=glasses,
            headwear=headwear)
        _write_sample(os.path.join(out_dir, f"{split_name}_{seed:04d}"),
                      comp, classmap, full, visible, meta)
    print(f"{split_name}: {len(seeds)} samples -> {out_dir}")
    return {"samples": len(seeds), "class_schema": class_schema,
            "glasses": n_glasses, "headwear": n_headwear}


def generate_sheet(out_dir, seeds, split_name,
                   views=("front", "side", "back"), **kw):
    """Write sheet samples in the same on-disk layout as generate().

    NOTE: sheet canvases are wide, and train_unet's loader resizes
    every sample to a square -- do NOT feed train_sheet/val_sheet
    to the U-Net as-is. The sheet corpus validates the split_sheet
    band-finding / view-labelling path (and future per-figure crop
    training) against exact bands and per-view ground truth.
    """
    os.makedirs(out_dir, exist_ok=True)
    for seed in seeds:
        comp, classmap, full, visible, meta = render_sheet(
            seed, views=views, **kw)
        _write_sample(os.path.join(out_dir, f"{split_name}_{seed:04d}"),
                      comp, classmap, full, visible, meta)
    print(f"{split_name}: {len(seeds)} samples -> {out_dir}")


if __name__ == "__main__":
    import sys
    base = os.path.join(os.path.dirname(__file__), "data")
    if "sheet" in sys.argv:
        # Sheet-layout corpus (audit C4): front/side/back turnaround
        # of ONE character with exact figure bands + view-prefixed
        # ground truth -- validates split_sheet band-finding and
        # view labelling. NOT U-Net training data as-is (the loader
        # squashes wide canvases to square); see generate_sheet.
        generate_sheet(os.path.join(base, "train_sheet"),
                       range(20000, 20060), "train_sheet")
        generate_sheet(os.path.join(base, "val_sheet"),
                       range(20500, 20512), "val_sheet")
    elif "sideview" in sys.argv:
        # Side-view corpus (audit C4): profile figure, one
        # eye/brow/ear, hair mass behind the face, stride legs
        # -- the sheet side-view phantom-eye / front-facing-side
        # failure mode -- with pixel-perfect ground truth.
        generate(os.path.join(base, "train_side"),
                 range(19000, 19060), "train_side", fullbody=True,
                 view="side")
        generate(os.path.join(base, "val_side"),
                 range(19500, 19512), "val_side", fullbody=True,
                 view="side")
    elif "backview" in sys.argv:
        # Back-view corpus (audit C4): no face features at all,
        # hair mass hanging over the garment -- the back-hair
        # giant / phantom-feature failure mode -- with
        # pixel-perfect ground truth by construction.
        generate(os.path.join(base, "train_back"),
                 range(18000, 18060), "train_back", fullbody=True,
                 view="back")
        generate(os.path.join(base, "val_back"),
                 range(18500, 18512), "val_back", fullbody=True,
                 view="back")
    elif "v2" in sys.argv:
        # Student-v2 corpus (queue item 6 step 3): fullbody
        # pleated-skirt figures under the 20-class schema --
        # bottomwear its own class 17, half the samples wearing
        # glasses (eyewear 18), a third a hat (headwear 19).
        # Feeds train_unet --classes 20 ONLY; a v1 (17-class)
        # run must never ingest ids 17-19 (train_unet guards).
        generate(os.path.join(base, "train_v2"),
                 range(21000, 21060), "train_v2", fullbody=True,
                 garment_style="pleated-skirt", class_schema="v2",
                 glasses_frac=0.5, headwear_frac=1 / 3)
        generate(os.path.join(base, "val_v2"),
                 range(21500, 21512), "val_v2", fullbody=True,
                 garment_style="pleated-skirt", class_schema="v2",
                 glasses_frac=0.5, headwear_frac=1 / 3)
    elif "skirt" in sys.argv:
        # Pleated-skirt corpus (audit C4): separate skirt layer,
        # pleats + waistband + hem over the leg tops -- the
        # skirt-fused-into-topwear / no-skirt-layer failure mode
        # -- with pixel-perfect ground truth by construction.
        generate(os.path.join(base, "train_skirt"),
                 range(17000, 17060), "train_skirt", fullbody=True,
                 garment_style="pleated-skirt")
        generate(os.path.join(base, "val_skirt"),
                 range(17500, 17512), "val_skirt", fullbody=True,
                 garment_style="pleated-skirt")
    elif "stockings" in sys.argv:
        # Stockings corpus (audit C4): thigh-highs and knee-socks
        # -- bare-skin band above a cuffed hose column inside
        # each leg -- the sock-line / stocking-column failure
        # mode, with pixel-perfect ground truth by construction.
        generate(os.path.join(base, "train_thighhighs"),
                 range(15000, 15060), "train_thighhighs",
                 fullbody=True, legwear_style="thigh-highs")
        generate(os.path.join(base, "val_thighhighs"),
                 range(15500, 15512), "val_thighhighs",
                 fullbody=True, legwear_style="thigh-highs")
        generate(os.path.join(base, "train_kneesocks"),
                 range(16000, 16060), "train_kneesocks",
                 fullbody=True, legwear_style="knee-socks")
        generate(os.path.join(base, "val_kneesocks"),
                 range(16500, 16512), "val_kneesocks",
                 fullbody=True, legwear_style="knee-socks")
    elif "boots" in sys.argv:
        # Boots corpus (audit C4): knee-high shafts occluding the
        # shins, leg visible only above the cuff -- the
        # footwear-claims-legs failure mode -- with pixel-perfect
        # ground truth by construction.
        generate(os.path.join(base, "train_boots"),
                 range(14000, 14060), "train_boots", fullbody=True,
                 footwear_style="boots")
        generate(os.path.join(base, "val_boots"),
                 range(14500, 14512), "val_boots", fullbody=True,
                 footwear_style="boots")
    elif "hairfront" in sys.argv:
        # Hair-over-body corpus (audit C4): long falls in front of
        # the garment/arms -- the hair-in-topwear failure mode --
        # with pixel-perfect ground truth by construction.
        generate(os.path.join(base, "train_hairfront"),
                 range(13000, 13060), "train_hairfront", fullbody=True,
                 hair_over_body=True)
        generate(os.path.join(base, "val_hairfront"),
                 range(13500, 13512), "val_hairfront", fullbody=True,
                 hair_over_body=True)
    elif "clasped" in sys.argv:
        # Clasped-hands corpus (audit C4): forearms across the
        # garment, hands overlapping at the centre front -- the
        # schoolgirl failure mode (hands fused / lost in topwear)
        # with pixel-perfect ground truth by construction.
        generate(os.path.join(base, "train_clasped"), range(12000, 12060),
                 "train_clasped", fullbody=True, arm_pose="clasped")
        generate(os.path.join(base, "val_clasped"), range(12500, 12512),
                 "val_clasped", fullbody=True, arm_pose="clasped")
    elif "male" in sys.argv:
        # Male corpus (PLAN_v08 Step 5 generator expansion): the
        # same figure at male proportions -- shorter hair, squarer
        # face, broader shoulders, no flared dress, trousers more
        # often, smaller eyes, thicker brows -- a figure family the
        # female corpus never shows, with pixel-perfect ground truth
        # by construction. Male is a fullbody proportion variant.
        generate(os.path.join(base, "train_male"), range(11000, 11060),
                 "train_male", fullbody=True, gender="male")
        generate(os.path.join(base, "val_male"), range(11500, 11512),
                 "val_male", fullbody=True, gender="male")
    elif "chibi" in sys.argv:
        # Chibi corpus (PLAN_v08 Step 5 generator expansion): the
        # same figure at ~2.5 heads -- big head, short torso/legs,
        # oversized eyes -- a proportion family the standard corpus
        # never shows, with pixel-perfect ground truth by
        # construction. Chibi is a fullbody proportion variant.
        generate(os.path.join(base, "train_chibi"), range(10000, 10060),
                 "train_chibi", fullbody=True, body_style="chibi")
        generate(os.path.join(base, "val_chibi"), range(10500, 10512),
                 "val_chibi", fullbody=True, body_style="chibi")
    elif "tt" in sys.argv:
        # Twin-tails corpus (PLAN_v08 Step 5 generator expansion):
        # same figure, hair as two tied tails instead of one loose
        # mass -- a hair geometry the loose corpus never shows, with
        # pixel-perfect ground truth by construction.
        generate(os.path.join(base, "train_tt"), range(9000, 9060),
                 "train_tt", hair_style="twin-tails")
        generate(os.path.join(base, "val_tt"), range(9500, 9512),
                 "val_tt", hair_style="twin-tails")
    elif "bw" in sys.argv:
        # B&W manga-mode corpus (PLAN_v08 Step 5 generator expansion):
        # same seeds/geometry as a colour render, pixels greyscale,
        # shading as halftone screentone dots.
        generate(os.path.join(base, "train_bw"), range(7000, 7060),
                 "train_bw", bw=True)
        generate(os.path.join(base, "val_bw"), range(8000, 8012),
                 "val_bw", bw=True)
    elif "fb" in sys.argv:
        generate(os.path.join(base, "train_fb"), range(5000, 5060),
                 "train_fb", fullbody=True)
        generate(os.path.join(base, "val_fb"), range(6000, 6012),
                 "val_fb", fullbody=True)
    else:
        generate(os.path.join(base, "train"), range(1000, 1140), "train")
        generate(os.path.join(base, "val"), range(2000, 2030), "val")
        generate(os.path.join(base, "hard"), range(3000, 3060), "hard",
                 hard=True)
