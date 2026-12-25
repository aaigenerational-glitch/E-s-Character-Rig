"""Line-art closed-region extraction.

Clean-room first increment of the region-definition pass from loop
cycle 20 (Fourey et al. 2018, "A Fast and Efficient Semi-guided
Algorithm for Flat Coloring Line-arts", VMV 2018, HAL hal-01891876;
GIMP's implementation notes in gimplineart.c): ZONES ARE DEFINED BY
LINES, NOT BY COLOUR PROXIMITY. A pale-pink lock with a dark outline
and a white highlight is ONE closed zone whatever its shading spans,
and the zone is then LABELLED by its dominant colour / model vote
instead of per-pixel colour assignment.

That is the structural answer to the cycle-20 Gate 1 measurement:
a thin lock's shading gradient crosses every rung of the B&W
lightness ladder (hair 196 / topwear 170 / footwear 204 / skin 64,
all within the 42 match radius), so per-pixel colour assignment
cannot call it hair -- but the lock IS one closed region, and a
zone labelled once by its dominant colour survives.

This module is the REGION DEFINITION + LABELLING only. It was NOT
wired into split.py until 2026-11-19, when the arm chain (5) and the
giant-leftover routing (6) were wired in, B&W-gated on
``source_is_bw`` (see the call sites in split.py): the splitter
still defines regions by colour/position on colour art, and the
region pass runs only where the per-pixel colour assignment is
known to fail -- B&W shading gradients that cross the whole
lightness ladder.

  1. ``line_mask_from_gray`` -- the line-art definition split.py
     already uses (dark absolute OR dark relative to a blurred
     neighbourhood), so the regions this module finds are regions
     of the splitter's own line art.
  2. ``line_mask_canny`` (loop cycle 23) -- a GRADIENT-based line
     definition for soft-shaded art. MEASURED on sheet3's real
     views: the dark definition finds ZERO zones >= 200px at any
     max_gap (2-24) -- the arm's edges are soft gradients (grey
     dips ~55 levels over ~20px, no pixel under the dark line at
     y=450-650), so the "walls" are not in the mask and the flood
     leaks everywhere. Canny(20, 60) + max_gap 6 finds zones on
     all three views, including an arm-shaped zone in the front
     view (x[67,127] y[406,617], 60x211, aspect 3.5). The dark
     method stays the default: Canny is opt-in via
     ``extract_regions_from_gray(..., line_method="canny")``.
  3. ``extract_regions`` -- close gaps up to ``max_gap`` px (the
     paper's "maximum gap length", the single closure parameter),
     flood-fill the exterior from the border, label the enclosed
     components as zones, and grow each zone back into the stroke
     by at most half the closure band (GIMP's distance-map +
     local-thickness rule, implemented here as a conflict-aware
     iterative growth: a stroke pixel claimed by two zones stays
     line, so zones never merge across a shared wall).
     ``pair_radius`` (off by default) adds the endpoint-pairing
     closure of ``pair_line_endpoints`` (loop cycle 45) before
     the dilation: facing line endpoints within the radius are
     bridged along their tangents, closing the
     longer-than-``max_gap`` gaps the dilation cannot -- the
     unclosed dress+body zone (cycle 23) is the motivating case.
  3b. ``pair_line_endpoints`` -- see its own docstring: skeletonize
     (Zhang-Suen, pure numpy), take the skeleton endpoints,
     estimate each tangent by PCA, and bridge endpoint pairs that
     face each other across a gap, greedy nearest-first, each
     endpoint used at most once. Non-facing endpoints (parallel
     strokes offset sideways) are never joined.
  4. ``label_regions`` -- label each zone ONCE by nearest-family
     share over its pixels (QA Gate 1's semantics), with a
     ``min_share`` line below which the zone stays UNLABELLED for
     a later model vote -- never forced into a family it is not.
     A thin lock whose shading spans the whole B&W ladder is one
     zone labelled by its dominant share, not per-pixel assignment.
  5. ``find_arm_zones`` (loop cycle 24) + ``confirm_arm_zones``
     (loop cycle 25) + ``emit_arm_layers`` (loop cycle 26) -- the
     arm-zone rescue: geometry-only candidates from the region
     pass, confirmation against the model's arm vote, merging
     split pieces of one arm, then the arm-l / arm-r layer masks.
     Wired into split.py's ``split_image`` 2026-11-19 (B&W sources
     only, right after the model class-4 arm mask is placed).
  6. ``route_leftover_through_zones`` (loop cycle 27) -- the
     giant-leftover routing: a giant leftover component is split
     by line-defined zones instead of by per-pixel colour, so a
     thin lock keeps its highlight instead of fragmenting into
     hair + topwear + footwear pieces (cycle 12's per-pixel split
     fragments it; cycle 20 measured why). Zones are labelled
     once by whole-zone share; unrouted pixels fall back to the
     per-pixel split. Wired into ``split._assign_leftover``
     2026-11-19 (B&W sources only, giant components only).

Digital-topology pairing, deliberate: the exterior flood uses
4-connectivity and the enclosed zones are labelled 4-connected,
while the line barrier is 8-connected. A diagonal line seals under
that pairing (a 4-connected flood cannot step between two
diagonally-touching barrier pixels); the opposite pairing leaks.

Unusable line/region evidence is refused with a named
``ValueError``, never judged (loop cycle 5216, mirroring protos
5214 / backends 5215): a NaN grey pixel cast to a line pixel, a
float 0-1 grey image read as all-line (every pixel under the
dark threshold), list/3-channel/bool grey crashed inside cv2
unnamed, a NaN ``dark_abs`` silently changed the line mask,
even/zero/negative Canny blur and ``low > high`` crashed or
inverted hysteresis unnamed, NaN ``pair_radius``/``min_cos``
silently paired nothing, a 0/2-valued line mask was cast to
bool, fractional ``max_gap`` crashed in cv2's ksize parser, an
empty line crashed dilate, and negative morphology radii read
as a silent no-op. Grey must be a non-empty 2-D array of
integral values in [0, 255] (uint8 from split.py unchanged),
line masks non-empty 2-D bool or 0/1, and every threshold /
radius / count a finite number in its documented range.
The arm-zone / labelling / routing entry points follow the
same rule (loop cycle 5217): a NaN shoulder fraction or
figure height certified every tall zone as an arm candidate,
a NaN lock-cover let a 100%-hair lock confirm as an arm, a
0/2 model vote cast to bool, a candidate claiming zone 0
confirmed the background, a "middle"-side candidate silently
vanished, duplicate candidates double-counted pixels, NaN
Lab / NaN prototypes silently unlabelled every zone, and
string/missing-key region, candidate and group records
crashed unnamed.  Bboxes, ids, fractions, label maps, masks,
colour images and groups are now refused with named
``ValueError``s when unusable, before any early return.
"""

import math

import cv2
import numpy as np

from .protos import FAMILY_LAB_DIST, _modal_median


# Lab here is the OpenCV space split._lab produces (L 0-255, a/b
# offset by 128); FAMILY_LAB_DIST lives in .protos, shared with
# qa.py / split.py.


# ----------------------------------------------------------------------
# line art
# ----------------------------------------------------------------------

def _finite_number(value, name):
    """float(value) for a finite non-bool number, else ValueError
    naming the parameter (cycle 5216): a NaN threshold makes
    every comparison False, so the mask silently changes shape
    instead of the caller learning its evidence was unusable."""
    if isinstance(value, (bool, np.bool_)) \
            or not isinstance(value, (int, float, np.integer,
                                      np.floating)) \
            or not math.isfinite(float(value)):
        raise ValueError(
            f"{name} must be a finite number, got {value!r}")
    return float(value)


def _int_param(value, name, minimum):
    """An integral count/radius >= ``minimum`` as int, else a
    named ValueError: fractional max_gap/close_px crashed in
    cv2's ksize parser and a string count crashed comparisons
    unnamed (cycle 5216).  Integral floats (3.0) are accepted."""
    number = _finite_number(value, name)
    if not number.is_integer() or number < minimum:
        raise ValueError(
            f"{name} must be an integer >= {minimum}, "
            f"got {value!r}")
    return int(number)


def _usable_gray(gray):
    """The grey image as 2-D uint8, else a named ValueError
    (cycle 5216): NaN cast to a line pixel, a float 0-1 image
    read as all-line, and list/3-channel/bool grey crashed
    inside cv2 unnamed.  Integral values in [0, 255] in any
    numeric dtype are the same evidence split.py's uint8 is."""
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 \
            or gray.size == 0:
        raise ValueError(
            "gray must be a non-empty 2-D array of integral "
            f"values in [0, 255], got "
            f"{type(gray).__name__} "
            f"{getattr(gray, 'shape', '')} "
            f"{getattr(gray, 'dtype', '')}")
    if gray.dtype == np.uint8:
        return gray
    if gray.dtype.kind not in "iuf" \
            or not np.isfinite(gray).all() \
            or gray.min() < 0 or gray.max() > 255 \
            or not np.equal(gray, np.floor(gray)).all():
        raise ValueError(
            "gray must hold integral values in [0, 255] "
            f"(a float 0-1 image is not grey levels), got "
            f"dtype {gray.dtype} range "
            f"[{gray.min() if gray.dtype.kind in 'iuf' else '?'}, "
            f"{gray.max() if gray.dtype.kind in 'iuf' else '?'}]")
    return gray.astype(np.uint8)


def _usable_line(line, name="line"):
    """The line mask as 2-D bool, else a named ValueError
    (cycle 5216): a 0/2 mask was silently cast to bool and a
    NaN pixel cast to True (a line pixel invented from
    unusable evidence); an empty mask crashed cv2 dilate."""
    if not isinstance(line, np.ndarray) or line.ndim != 2 \
            or line.size == 0:
        raise ValueError(
            f"{name} must be a non-empty 2-D bool (or 0/1) "
            f"mask, got {type(line).__name__} "
            f"{getattr(line, 'shape', '')} "
            f"{getattr(line, 'dtype', '')}")
    if line.dtype == bool:
        return line
    if line.dtype.kind not in "iuf" \
            or not np.isfinite(line).all() \
            or line.min() < 0 or line.max() > 1 \
            or not np.equal(line, np.floor(line)).all():
        raise ValueError(
            f"{name} must be bool or 0/1 values, got dtype "
            f"{line.dtype} range "
            f"[{line.min() if line.dtype.kind in 'iuf' else '?'}, "
            f"{line.max() if line.dtype.kind in 'iuf' else '?'}]")
    return line.astype(bool)


def _frac_param(value, name, low=0.0, high=1.0):
    """A finite fraction in [``low``, ``high``], else a named
    ValueError (cycle 5217): a NaN shoulder/agreement/lock
    fraction makes every comparison False, so the arm rescue
    certified zones it never judged -- a NaN lock_cover let a
    100% hair-covered lock confirm as an arm."""
    number = _finite_number(value, name)
    if not low <= number <= high:
        raise ValueError(
            f"{name} must be in [{low}, {high}], got {value!r}")
    return number


def _usable_bbox(bbox, name):
    """``(x, y, w, h)`` as finite floats with positive extent,
    else a named ValueError (cycle 5217): a NaN figure height
    made the shoulder line NaN and every tall zone an arm
    candidate, and a negative-width zone read aspect 100."""
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        raise ValueError(
            f"{name} must be an (x, y, w, h) bbox, got {bbox!r}")
    # Integral values stay ints so reason strings / bboxes
    # built from them are byte-identical for healthy callers.
    vals = []
    for v in bbox:
        v = _finite_number(v, name)
        vals.append(int(v) if v.is_integer() else v)
    x, y, w, h = vals
    if w <= 0 or h <= 0:
        raise ValueError(
            f"{name} must have positive w and h, got {bbox!r}")
    return x, y, w, h


def _usable_id(value, name):
    """A zone id: integral, non-bool, >= 1 (cycle 5217).  Id 0
    is the line/exterior background -- a candidate claiming it
    confirmed the whole background as an arm; True read as
    zone 1 and 1.5 matched nothing yet was carried."""
    number = _finite_number(value, name)
    if not number.is_integer() or number < 1:
        raise ValueError(
            f"{name} must be an integer >= 1, got {value!r}")
    return int(number)


def _usable_labels(labels, name="labels"):
    """The zone map as 2-D int64, else a named ValueError
    (cycle 5217): string/float-fractional/negative/bool/empty
    label maps crashed on ``max()`` unnamed or silently
    matched no zone.  Integral floats are the same evidence
    extract_regions' int32 is."""
    if not isinstance(labels, np.ndarray) or labels.ndim != 2 \
            or labels.size == 0 or labels.dtype == bool \
            or labels.dtype.kind not in "iuf" \
            or not np.isfinite(labels).all() \
            or labels.min() < 0 \
            or not np.equal(labels, np.floor(labels)).all():
        raise ValueError(
            f"{name} must be a non-empty 2-D array of integer "
            f"zone ids >= 0, got {type(labels).__name__} "
            f"{getattr(labels, 'shape', '')} "
            f"{getattr(labels, 'dtype', '')}")
    return labels.astype(np.int64)


def _usable_mask(mask, shape, name):
    """A bool (or 0/1) mask on the labels grid, else a named
    ValueError (cycle 5217): a 0/2 model vote was cast to bool
    and certified agreement it never gave."""
    mask = _usable_line(mask, name)
    if mask.shape != shape:
        raise ValueError(
            f"{name} shape {mask.shape} != labels shape {shape}")
    return mask


def _usable_colour(img, shape, name):
    """An (H, W, 3) finite numeric image on the labels grid,
    else a named ValueError (cycle 5217): NaN Lab silently
    unlabelled every zone (every distance test False), NaN
    RGB produced a NaN mean colour, and a 2-channel image
    crashed in broadcasting unnamed."""
    if not isinstance(img, np.ndarray) or img.ndim != 3 \
            or img.shape != (shape[0], shape[1], 3) \
            or img.dtype == bool or img.dtype.kind not in "iuf" \
            or not np.isfinite(img).all():
        raise ValueError(
            f"{name} must be a finite (H, W, 3) numeric array "
            f"matching labels shape {shape}, got "
            f"{type(img).__name__} {getattr(img, 'shape', '')} "
            f"{getattr(img, 'dtype', '')}")
    return img


def _usable_groups(groups):
    """Family prototype groups as ``[(proto tuple, members)]``,
    else a named ValueError (cycle 5217): a NaN prototype
    silently unlabelled every zone, a string groups crashed
    unnamed, and an empty-members group crashed ranking.
    An empty group list is the documented no-families case."""
    if not isinstance(groups, (list, tuple)):
        raise ValueError(
            f"groups must be a list of group dicts, "
            f"got {type(groups).__name__}")
    out = []
    for g in groups:
        if not isinstance(g, dict) or "proto" not in g \
                or "members" not in g:
            raise ValueError(
                "each group must be a dict with 'proto' and "
                f"'members', got {g!r}")
        proto = g["proto"]
        if isinstance(proto, np.ndarray):
            proto = proto.tolist()
        if not isinstance(proto, (tuple, list)) or len(proto) != 3:
            raise ValueError(
                f"group proto must be 3 finite numbers, "
                f"got {g['proto']!r}")
        proto = tuple(_finite_number(v, "group proto")
                      for v in proto)
        members = g["members"]
        if isinstance(members, (str, bytes)) \
                or not isinstance(members, (set, frozenset,
                                            list, tuple)) \
                or not members \
                or any(not isinstance(m, str) or not m
                       for m in members):
            raise ValueError(
                "group members must be a non-empty collection "
                f"of family names, got {members!r}")
        out.append((proto, frozenset(members)))
    return out


def _drop_specks(line, min_speck):
    """Drop connected line components under ``min_speck`` px.

    Shared by both line definitions. Label 0 is the background and
    is never kept as line.
    """
    min_speck = _int_param(min_speck, "min_speck", 0)
    if min_speck <= 1:
        return line
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        line.astype(np.uint8), connectivity=8)
    if n <= 1:
        return line
    keep = np.isin(labels, np.nonzero(
        stats[:, cv2.CC_STAT_AREA] >= min_speck)[0])
    keep = keep & (labels != 0)
    return line & keep


def line_mask_from_gray(gray, dark_abs=105, local_delta=28,
                        sensitivity=1.0, close_px=1, min_speck=6):
    """Line-art mask from a 2-D uint8 grey image.

    Same definition as split.py: a pixel is line when it is dark in
    absolute terms (``gray < dark_abs``) or dark relative to its
    blurred neighbourhood (blur - gray > ``local_delta`` times
    ``sensitivity``). Cel outlines are near-black / dark brown even
    inside pale hair, so they survive both tests; flat fills fail
    both. Specks under ``min_speck`` px are dropped. The caller ANDs
    with the figure mask when one exists (split.py does
    ``line = fg & (...)``); this function takes grey only.
    """
    gray = _usable_gray(gray)
    dark_abs = _finite_number(dark_abs, "dark_abs")
    if not 0 <= dark_abs <= 256:
        raise ValueError(
            f"dark_abs must be in [0, 256], got {dark_abs!r}")
    local_delta = _finite_number(local_delta, "local_delta")
    sensitivity = _finite_number(sensitivity, "sensitivity")
    if local_delta < 0 or sensitivity <= 0 \
            or not math.isfinite(local_delta * sensitivity):
        raise ValueError(
            "local_delta must be >= 0 and sensitivity > 0, "
            f"got local_delta={local_delta!r} "
            f"sensitivity={sensitivity!r}")
    close_px = _int_param(close_px, "close_px", 0)
    blur = cv2.GaussianBlur(gray, (0, 0), 3.0)
    dark_local = (blur.astype(np.int16) - gray.astype(np.int16)) \
        > int(local_delta * sensitivity)
    line = (gray < dark_abs) | dark_local
    if close_px > 0:
        line = _close_mask(line, close_px)
    return _drop_specks(line, min_speck).astype(bool)


def line_mask_canny(gray, low=20, high=60, blur_ksize=5, min_speck=6):
    """Gradient-based line mask (Canny) for soft-shaded art.

    The dark definition (``line_mask_from_gray``) needs a hard dark
    stroke; soft-shaded art draws its part boundaries as shading
    ramps (sheet3's arm edge: grey 242 -> 186 over ~20px, no dark
    pixel at all), so the dark mask has no wall there and no zone
    encloses. Canny fires on the gradient itself: a ramp that wide
    still carries a Sobel response above ``low`` (a linear ramp of
    slope s/px gives a Sobel response of roughly 8s), so the edge
    is found where the dark test sees flat fill. ``low``/``high``
    are the Canny hysteresis thresholds on the gradient magnitude
    after a ``blur_ksize`` Gaussian (defaults 20/60, measured on
    sheet3: (30, 90) misses the arm edges, (20, 60) finds them on
    all three views). A blurred hard stroke yields TWO flanks, so a
    hard outline can enclose a thin ring zone as well as its
    interior -- callers that need exactly the interior should take
    the largest zone, as the tests do. Specks under ``min_speck``
    px are dropped, as in the dark definition.
    """
    gray = _usable_gray(gray)
    low = _finite_number(low, "low")
    high = _finite_number(high, "high")
    if low < 0 or high < low:
        raise ValueError(
            "Canny thresholds must satisfy 0 <= low <= high, "
            f"got low={low!r} high={high!r}")
    blur_ksize = _int_param(blur_ksize, "blur_ksize", 1)
    if blur_ksize % 2 == 0:
        raise ValueError(
            f"blur_ksize must be odd, got {blur_ksize!r}")
    blur = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    edges = cv2.Canny(blur, low, high) > 0
    return _drop_specks(edges, min_speck).astype(bool)


# ----------------------------------------------------------------------
# endpoint-pairing gap closure (loop cycle 45)
# ----------------------------------------------------------------------

def _skeletonize(line):
    """Zhang-Suen thinning of a boolean line mask to a 1px skeleton.

    Pure numpy/cv2 (cv2.ximgproc is not installed in the venv), so
    endpoints can be found on the 2px strokes the dark line
    definition draws -- a blunt 2px cap has no pixel with exactly
    one 8-neighbour, so endpoint detection needs the skeleton
    first. Standard two-sub-iteration Zhang-Suen: a pixel is
    removed when it has 2..6 foreground neighbours, exactly one
    0->1 transition around it, and the sub-iteration's product
    conditions hold. Topology-preserving: a closed loop thins to
    a loop (no endpoints), a stroke thins to its centreline.
    """
    img = np.pad(np.asarray(line).astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
            a_count = sum(
                ((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8)
                for i in range(8))
            core = img[1:-1, 1:-1]
            cond = (core == 1) & (b >= 2) & (b <= 6) & (a_count == 1)
            if step == 0:
                cond &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if cond.any():
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool)


def _skeleton_endpoints(skel):
    """Endpoints of a 1px skeleton: pixels with exactly one
    8-neighbour. Returns a list of ``(x, y)`` ints."""
    counts = cv2.filter2D(
        skel.astype(np.uint8), -1, np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT) - skel.astype(np.uint8)
    ys, xs = np.nonzero(skel & (counts == 1))
    return [(int(x), int(y)) for x, y in zip(xs, ys)]


def _endpoint_tangent(skel, x, y, radius=5):
    """Local stroke direction at a skeleton endpoint.

    PCA (first principal component) of the skeleton pixels within
    ``radius`` px of the endpoint -- the stroke runs one way from
    an endpoint, so the dominant axis is the tangent. Returns a
    unit ``(dx, dy)`` tuple, or None when fewer than 3 skeleton
    pixels are in the window (no direction to estimate). The
    direction is sign-free: callers use |dot| against it.
    """
    y0, y1 = max(0, y - radius), min(skel.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(skel.shape[1], x + radius + 1)
    ys, xs = np.nonzero(skel[y0:y1, x0:x1])
    if len(xs) < 3:
        return None
    pts = np.stack([xs + x0 - x, ys + y0 - y], axis=1).astype(np.float64)
    pts -= pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    d = vt[0]
    n = float(np.hypot(d[0], d[1]))
    if n == 0:
        return None
    return (float(d[0] / n), float(d[1] / n))


def pair_line_endpoints(line, pair_radius=12, min_cos=0.80,
                        tangent_radius=5, cluster_px=3):
    """Connect facing line endpoints across gaps up to
    ``pair_radius`` px, along their local tangents.

    The cycle-44 build item: the straight ``max_gap`` dilation
    bridge in ``extract_regions`` closes only gaps up to
    ``max_gap`` px (6 on sheet3) and closes them in every
    direction at once. The unclosed dress+body zone (cycle 23)
    is two endpoints FACING each other across a longer gap --
    the line never closed there, so the zone spans two real
    parts. This pairs endpoints that face each other:

    * skeletonize the line mask (Zhang-Suen, above) and take
      its endpoints;
    * cluster endpoints within ``cluster_px`` px (a blunt cap
      can thin to two adjacent ends) and keep one per cluster;
    * estimate each endpoint's tangent by PCA over the nearby
      skeleton (``tangent_radius``);
    * a pair is a candidate when the endpoints are within
      ``pair_radius`` px AND the segment between them is within
      ``acos(min_cos)`` (~37 deg at the 0.80 default) of BOTH
      tangents -- i.e. both strokes point at each other across
      the gap. Two parallel strokes offset sideways fail this
      test and are never joined, and neither are two ends of a
      curve turning away from each other;
    * greedy nearest-first matching: each endpoint is used at
      most once, so one stroke end cannot sprout two bridges.

    Returns ``(closed, pairs)`` where ``closed`` is the line
    mask with the bridging segments drawn (1px, cv2.line) and
    ``pairs`` is a list of ``{"from", "to", "gap"}`` dicts
    (``gap`` in px). No candidate -> the mask is returned
    unchanged and ``pairs`` is empty.

    KNOWN LIMITS, deliberate: a bridge is drawn straight, so a
    gap crossed by an unrelated stroke still gets bridged
    (the dilation bridge has the same property); and closing a
    C-shaped stroke's opening creates a zone where the art has
    an open shape -- again the same semantics as the dilation
    closure, only longer-range and direction-aware.
    """
    line = _usable_line(line)
    pair_radius = _finite_number(pair_radius, "pair_radius")
    if pair_radius <= 0:
        raise ValueError(
            f"pair_radius must be > 0, got {pair_radius!r}")
    min_cos = _finite_number(min_cos, "min_cos")
    if not 0 <= min_cos <= 1:
        raise ValueError(
            f"min_cos must be in [0, 1], got {min_cos!r}")
    tangent_radius = _int_param(tangent_radius, "tangent_radius", 1)
    cluster_px = _finite_number(cluster_px, "cluster_px")
    if cluster_px < 0:
        raise ValueError(
            f"cluster_px must be >= 0, got {cluster_px!r}")
    skel = _skeletonize(line)
    pts = _skeleton_endpoints(skel)
    kept = []
    for p in pts:
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > cluster_px ** 2
               for q in kept):
            kept.append(p)
    tangents = {}
    for p in kept:
        t = _endpoint_tangent(skel, p[0], p[1], radius=tangent_radius)
        if t is not None:
            tangents[p] = t
    cands = []
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            p, q = kept[i], kept[j]
            if p not in tangents or q not in tangents:
                continue
            dx, dy = q[0] - p[0], q[1] - p[1]
            d = math.hypot(dx, dy)
            if d == 0 or d > pair_radius:
                continue
            ux, uy = dx / d, dy / d
            tp, tq = tangents[p], tangents[q]
            if abs(ux * tp[0] + uy * tp[1]) < min_cos:
                continue
            if abs(ux * tq[0] + uy * tq[1]) < min_cos:
                continue
            cands.append((d, p, q))
    cands.sort(key=lambda c: c[0])
    used = set()
    pairs = []
    closed = line.astype(np.uint8)
    for d, p, q in cands:
        if p in used or q in used:
            continue
        used.add(p)
        used.add(q)
        cv2.line(closed, p, q, 1, 1)
        pairs.append({"from": p, "to": q, "gap": float(d)})
    return closed.astype(bool), pairs


# ----------------------------------------------------------------------
# region extraction
# ----------------------------------------------------------------------

def extract_regions(line, max_gap=2, min_px=12, grow_into_stroke=True,
                    pair_radius=0, pair_min_cos=0.80):
    """Extract the closed regions of a line-art mask.

    ``line`` is a boolean 2-D array (True = line pixel). Returns
    ``(labels, regions)`` where ``labels`` is an int32 array of the
    same shape (0 = line / exterior, 1..K = zone ids) and ``regions``
    is a list of ``{"id", "pixels", "bbox"}`` dicts (bbox as
    ``(x, y, w, h)``).

    ``pair_radius`` (default 0 = off) enables the endpoint-pairing
    gap closure of ``pair_line_endpoints`` BEFORE the dilation
    step: facing line endpoints within ``pair_radius`` px are
    bridged along their tangents (``pair_min_cos`` is the
    |cos| threshold, 0.80 by default). It closes the
    longer-than-``max_gap`` gaps the dilation bridge cannot --
    the unclosed dress+body zone (cycle 23) is the motivating
    case -- without widening the dilation, which would merge
    zones across every nearby stroke. Off by default so existing
    callers keep byte-identical behaviour.

    Steps: (0) optionally pair facing endpoints across gaps up
    to ``pair_radius`` px; (1) dilate the lines by
    ``ceil(max_gap / 2)`` so gaps up to ``max_gap`` px close --
    the paper's closure parameter; (2) flood-fill the exterior
    (4-connectivity, so a diagonal barrier seals); (3) label the
    enclosed non-barrier pixels 4-connected -- each component is one
    zone; (4) drop zones under ``min_px`` px; (5) optionally grow
    each zone back into the stroke band by at most the dilation
    radius, one pixel per step, a pixel claimed by two zones staying
    line (zones never merge across a shared wall, and growth never
    crosses into exterior-adjacent pixels, so a zone never leaks
    outside the figure). Growth is 4-connected, like the flood:
    with a 1-step growth the four convex corner pixels of a zone
    stay line (a diagonal corner cannot be reached in one
    4-connected step; a wider max_gap reclaims them in later
    steps). Those pixels are outline-adjacent, and the caller
    routes them with the line assignment -- measured on the
    cycle-27 routing fixture: a 56x86 interior yields a 4812-px
    zone, the 4 missing pixels being exactly the corners.
    """
    line = _usable_line(line)
    max_gap = _int_param(max_gap, "max_gap", 0)
    min_px = _int_param(min_px, "min_px", 1)
    if not isinstance(grow_into_stroke, (bool, np.bool_)):
        raise ValueError(
            "grow_into_stroke must be a bool, got "
            f"{grow_into_stroke!r}")
    pair_radius = _finite_number(pair_radius, "pair_radius")
    if pair_radius < 0:
        raise ValueError(
            f"pair_radius must be >= 0 (0 = off), "
            f"got {pair_radius!r}")
    pair_min_cos = _finite_number(pair_min_cos, "pair_min_cos")
    if not 0 <= pair_min_cos <= 1:
        raise ValueError(
            f"pair_min_cos must be in [0, 1], "
            f"got {pair_min_cos!r}")
    if pair_radius > 0:
        line, _pairs = pair_line_endpoints(
            line, pair_radius=pair_radius, min_cos=pair_min_cos)
    h, w = line.shape
    radius = max(0, (max_gap + 1) // 2)

    barrier = _dilate_mask(line, radius) if radius > 0 else line.copy()

    # (2) exterior: flood-fill the free area from outside the image
    # (4-connectivity: see module docstring). Pad with a 1px free
    # border first so the seed is exterior even when the figure
    # touches the image edge -- seeding at the first free pixel
    # would mislabel an enclosed pocket as exterior.
    padded = np.pad(~barrier, 1, constant_values=True)
    ff = padded.astype(np.uint8)
    flood_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, flood_mask, (0, 0), 2)
    exterior = (ff == 2)[1:-1, 1:-1]

    # (3) enclosed = free and not exterior; label 4-connected.
    enclosed = (~barrier) & (~exterior)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        enclosed.astype(np.uint8), connectivity=4)
    labels = labels.astype(np.int32)

    # (4) drop zones under min_px, renumber 1..K.
    keep_ids = [i for i in range(1, n)
                if stats[i, cv2.CC_STAT_AREA] >= min_px]
    remap = {old: new + 1 for new, old in enumerate(keep_ids)}
    out = np.zeros(line.shape, dtype=np.int32)
    for old, new in remap.items():
        out[labels == old] = new
    labels = out

    # (5) grow back into the stroke band, at most `radius` steps.
    if grow_into_stroke and radius > 0 and len(keep_ids) > 0:
        labels = _grow_into_stroke(labels, barrier, exterior, radius)

    regions = []
    for zid in range(1, int(labels.max()) + 1):
        ys, xs = np.nonzero(labels == zid)
        if len(xs) == 0:
            continue
        regions.append({
            "id": zid,
            "pixels": int(len(xs)),
            "bbox": (int(xs.min()), int(ys.min()),
                     int(xs.max() - xs.min() + 1),
                     int(ys.max() - ys.min() + 1)),
        })
    return labels, regions


def extract_regions_from_gray(gray, max_gap=2, min_px=12,
                              grow_into_stroke=True, line_method="dark",
                              canny_low=20, canny_high=60,
                              pair_radius=0, pair_min_cos=0.80,
                              **line_kw):
    """Convenience: line mask from grey, then ``extract_regions``.

    ``line_method`` is "dark" (``line_mask_from_gray``, the default
    -- the splitter's own line definition) or "canny"
    (``line_mask_canny``, for soft-shaded art whose part boundaries
    are shading ramps with no dark stroke; see that function's
    docstring for the measured sheet3 case). Any other value raises
    ``ValueError``. ``**line_kw`` passes through to the dark
    definition; ``canny_low``/``canny_high`` to the Canny one.
    ``pair_radius`` / ``pair_min_cos`` pass through to
    ``extract_regions`` (endpoint-pairing gap closure, off by
    default -- see that function's docstring).
    """
    if line_method == "dark":
        line = line_mask_from_gray(gray, **line_kw)
    elif line_method == "canny":
        line = line_mask_canny(gray, low=canny_low, high=canny_high)
    else:
        raise ValueError(f"unknown line_method: {line_method!r}")
    return extract_regions(
        line, max_gap=max_gap, min_px=min_px,
        grow_into_stroke=grow_into_stroke,
        pair_radius=pair_radius, pair_min_cos=pair_min_cos)


# ----------------------------------------------------------------------
# arm-zone rescue
# ----------------------------------------------------------------------

def find_arm_zones(regions, figure_bbox, shoulder_frac=0.25,
                   min_aspect=2.5, min_height_frac=0.08,
                   hair_side=None, hair_margin_frac=0.30):
    """Pick arm-candidate zones out of line-art regions.

    The arms are the loop's longest-standing missing family
    (cycle 23: front arms are 20px slivers, side/back have none --
    the model votes no usable class-4 mask there and the pale arm
    strips classify as topwear, because on this B&W source skin
    and dress-white share one prototype). Colour cannot rescue
    them, and saturation cannot either (measured on sheet3: arm
    zones S_med 43-54, hair locks 43-60 -- the arm's shading is
    pink, nearly the hair colour). What separates an arm zone from
    a hair lock is geometry + vertical position, and that is all
    this filter uses:

    * TALL: bbox height / width >= ``min_aspect`` (2.5) and height
      >= ``min_height_frac`` of the figure height (0.08).
    * BELOW THE SHOULDER: bbox top >= ``figure_bbox`` top +
      ``shoulder_frac`` of the figure height (0.25 -- the head is
      roughly the top quarter). Hair locks hang from the head, so
      their tops sit above the shoulder line; an arm starts at it.
    * NOT A HANGING LOCK (profile views only): when ``hair_side``
      is "left"/"right", zones centred in the outer
      ``hair_margin_frac`` (0.30) of the figure on that side are
      the back hair hanging past the shoulder, not arms. A front
      view passes ``hair_side=None`` (hair is symmetric there, so
      no back strip exists); a back view likewise.

    MEASURED on sheet3's real views (Canny(20, 60), max_gap 6,
    min_px 200; figure bboxes from the fg mask):
    * front, hair_side=None: selects 4 zones -- left arm (64x243,
      aspect 3.80), right arm upper (42x144, 3.43), right forearm
      (42x113, 2.69), left wrist sliver (34x108, 3.18). Excludes
      the head locks (tops y=119/245, above the shoulder y=356),
      the hand (aspect 1.67) and the dress+legs zone (aspect
      2.17). The shortest kept piece is 108px against a 107px
      height bar -- the bar's real work is excluding sub-100px
      fragments, not splitting arms.
    * side, hair_side="right": selects NOTHING. The two tall zones
      are back-hair locks (centres at 0.81 / 0.88 of the width,
      inside the back 30%) and the real arm forms NO closed zone
      there -- pale-on-white, no closed loop. The side arm is not
      recoverable from zones alone. The live caller passes
      hair_side=None (the lock guard replaces the margin rule): on
      the 2026-11-25 sheet re-split the side view then selects the
      2 lock zones (4 regions, 2 candidates) and confirm_arm_zones
      refuses both at lock cover 1.0, so 0 are confirmed -- the
      guard does the separation, correctly. Re-running the region
      pass on that stored side source reproduces it exactly (loop
      cycle 2026-11-25 (404)): 4 regions, only the 2 locks tall,
      nothing at the arm strip. Do NOT cite the side view as "0
      zones" -- the 0 is confirmed zones, after 2 lock refusals.
    * back, hair_side=None: selects NOTHING -- the tall zones are
      hair locks above the shoulder line (tops y=130/282 vs
      shoulder y=345).

    Returns a list of ``{"id", "bbox", "pixels", "aspect", "side",
    "reason"}`` dicts; ``side`` is which half of the figure the
    zone sits on. These are CANDIDATES, not arm layers: the wiring
    step (a later cycle) still has to confirm each one against the
    model's arm vote / skin family before creating arm-l/arm-r
    layers, and to merge split pieces of one arm (front right arm
    is two zones) and decide the hand zones (aspect < 2.5, so
    never selected here). Unknown ``hair_side`` raises ValueError.
    """
    if hair_side not in (None, "left", "right"):
        raise ValueError(f"unknown hair_side: {hair_side!r}")
    shoulder_frac = _frac_param(shoulder_frac, "shoulder_frac")
    min_aspect = _finite_number(min_aspect, "min_aspect")
    if min_aspect <= 0:
        raise ValueError(
            f"min_aspect must be > 0, got {min_aspect!r}")
    min_height_frac = _frac_param(
        min_height_frac, "min_height_frac")
    hair_margin_frac = _frac_param(
        hair_margin_frac, "hair_margin_frac")
    fx, fy, fw, fh = _usable_bbox(figure_bbox, "figure_bbox")
    if not isinstance(regions, (list, tuple)):
        raise ValueError(
            f"regions must be a list of region dicts, "
            f"got {type(regions).__name__}")
    shoulder_y = fy + shoulder_frac * fh
    min_h = min_height_frac * fh
    cx_fig = fx + fw / 2.0
    out = []
    seen_ids = set()
    for r in regions:
        if not isinstance(r, dict) or "id" not in r \
                or "bbox" not in r or "pixels" not in r:
            raise ValueError(
                "each region must be a dict with 'id', 'bbox' "
                f"and 'pixels', got {r!r}")
        rid = _usable_id(r["id"], "region id")
        if rid in seen_ids:
            raise ValueError(f"duplicate region id: {rid}")
        seen_ids.add(rid)
        _int_param(r["pixels"], "region pixels", 1)
        x, y, w, h = _usable_bbox(r["bbox"], "region bbox")
        aspect = h / max(w, 1)
        if h < min_h:
            continue
        if aspect < min_aspect:
            continue
        if y < shoulder_y:
            continue
        cx = x + w / 2.0
        if hair_side == "left" and cx < fx + hair_margin_frac * fw:
            continue
        if hair_side == "right" and cx > fx + fw - hair_margin_frac * fw:
            continue
        out.append({
            "id": r["id"],
            "bbox": r["bbox"],
            "pixels": r["pixels"],
            "aspect": round(aspect, 2),
            "side": "left" if cx < cx_fig else "right",
            "reason": (f"tall {aspect:.2f} x {h}px, top y={y} below "
                       f"shoulder y={shoulder_y:.0f}"),
        })
    return out


def confirm_arm_zones(candidates, labels, model_arm_mask, figure_bbox,
                      min_agreement=0.20, merge_gap_frac=0.05,
                      back_hair_mask=None, lock_cover_frac=0.50,
                      shoulder_frac=0.25, max_top_off_frac=0.20):
    """Confirm arm-zone candidates against the model's arm vote.

    The wiring step ``find_arm_zones`` leaves open (loop cycle 24):
    a geometry candidate is only a CANDIDATE -- a tall below-
    shoulder zone could still be a dress strip, a lock fragment,
    or a shading artefact. This function is the confirmation, and
    it is the last step before an arm layer can be created:

    * CONFIRM: a candidate zone is confirmed iff at least
      ``min_agreement`` (0.20 -- the same 20% agreement guard
      split.py applies to a model mask before trusting it, cf.
      cycle 23) of the zone's pixels sit inside
      ``model_arm_mask`` (the U-Net class-4 arm mask, or any
      model arm vote, as a boolean array aligned with
      ``labels``). A candidate whose id is absent from the label
      map has no pixels and is rejected, never confirmed on a
      bbox alone.
    * ABSTENTION: the model vote is positive evidence only. When
      it confirms NO candidate at all -- agreement below
      ``min_agreement`` on every geometric arm candidate -- the
      model has abstained on this image's arms, and geometry
      decides: every surviving candidate confirms, tagged
      ``confirmed_by="geometry"`` -- EXCEPT a candidate whose top
      sits far below the shoulder line, which geometry alone must
      not bless. An arm ATTACHES at the shoulder: a tall zone
      starting far below it is a dress pleat or a leg column.
      MEASURED 2026-11-21 (loop cycle, defect (1)): on the
      schoolgirl the pleated skirt throws four tall zones at
      +0.25/+0.26 of the figure height and a leg column at +0.53,
      and on the full-body the two leg columns start at +0.26/
      +0.27 -- the right one confirmed as arm-r on the 11:50
      re-split (defect 9, leg/arm mislabelling). Real arms on
      sheet3's front view start at +0.03..+0.13. The band is
      ``shoulder_frac`` + ``max_top_off_frac`` (0.25 + 0.20) of
      the figure height, and it binds ONLY the geometry fallback:
      a zone the model itself backs (>= ``min_agreement``) is an
      arm wherever it starts -- the synthetic fixture's arms
      start at +0.42 fh (their upper halves hide behind the
      hair/dress) and the model confirms them, so the band must
      not touch the model path. A garment guard cannot do this
      job instead: at rescue time the model topwear mask covers
      the real arms too (74-98% on sheet3's front view -- the
      pale strips classify as topwear, which is why the rescue
      exists), so topwear cover does not separate arms from
      pleats. A detached forearm/wrist sliver starting below the
      band is the only real loss, and it costs recall, not a
      wrong layer: emitting a leg as an arm breaks the hard
      standard, dropping a sliver does not. MEASURED on sheet3's
      front view (2026-11-19/20): the four genuine arm zones
      (cycle 23's zones 6/7/8/9) measure 0.0-0.8% model
      agreement -- 98.8% of the model arm vote falls on zone
      label 0 (line/exterior), i.e. the model arm pixels and the
      line-bounded arm interiors sit in different places -- so
      the strict rule vetoed all four and the rescue fired 0
      zones. The veto only bites when the model HAS an opinion:
      as soon as one candidate reaches ``min_agreement`` the
      strict per-zone rule applies to all of them and the
      fallback does not fire. Colour cannot replace the vote
      either (arm zones are hair-coloured: Lab [123-129,
      138-141, 129-131], the same pink as hair zone 1), so the
      geometry filter (aspect / height / below-shoulder) is the
      operative guard in the abstention case.
    * LOCK GUARD: a candidate that is mostly hair is a
      hanging lock, not an arm, and is dropped on either path.
      When ``back_hair_mask`` is supplied, a candidate with at
      least ``lock_cover_frac`` (0.50) of its pixels inside it
      never confirms. The splitter passes the union of the hair
      parts (front and/or back hair) here, not back hair alone:
      a lock is hair whichever part holds it, and a front view
      with only front hair still needs the guard (2026-11-21,
      defect (1)). MEASURED on sheet3 (2026-11-20): the side
      view's two tall candidates are 100% / 96% back-hair
      covered (93-100% against the main back-hair layer alone),
      while the front view's four real arms are 0-5% covered --
      the 50% line separates them with a wide margin. This is
      what makes the abstention fallback safe on profile views,
      where ``find_arm_zones`` is called with
      ``hair_side=None`` and the locks pass the geometry filter.
    * MERGE: one arm can arrive as two zones -- on sheet3's
      front view the right arm is zones 6 (upper, 42x144) + 9
      (forearm, 42x113), split in two by a shading line (cycle
      24). Confirmed zones on the SAME side whose bboxes are
      vertically near (gap <= ``merge_gap_frac`` of the figure
      height, 0.05) AND horizontally overlapping (overlap >=
      half the narrower zone's width) merge into ONE arm region.
      Zones on opposite sides never merge, and neither do
      same-side zones separated by a real gap -- a wrist sliver
      detached from its arm stays its own region, for the wiring
      step to decide.

    Returns a list of ``{"side", "zone_ids", "bbox", "pixels",
    "agreement", "zones", "confirmed_by"}`` dicts -- ``bbox`` is
    the union bbox, ``pixels`` the summed zone pixels (zones are
    disjoint by construction), ``agreement`` the pixel-weighted
    mean model agreement over the merged zones, ``zones`` the
    confirmed candidate dicts that merged into it,
    ``confirmed_by`` is ``"model"`` (the >= ``min_agreement``
    path) or ``"geometry"`` (the abstention fallback). Unconfirmed
    candidates are dropped silently: the caller that needs the
    audit trail can re-run the agreement computation itself.

    ``model_arm_mask`` must be a boolean array of the same shape
    as ``labels``; ``None`` or a shape mismatch raises
    ``ValueError`` -- confirming against no vote, or a vote on
    the wrong grid, would silently bless geometry as arms.
    ``back_hair_mask``, when supplied, must match ``labels`` in
    shape too (a mismatch raises ``ValueError`` for the same
    reason).
    """
    labels = _usable_labels(labels)
    if model_arm_mask is None:
        raise ValueError("model_arm_mask is required: cannot confirm "
                         "arm zones without a model arm vote")
    model_arm_mask = _usable_mask(
        model_arm_mask, labels.shape, "model_arm_mask")
    if back_hair_mask is not None:
        back_hair_mask = _usable_mask(
            back_hair_mask, labels.shape, "back_hair_mask")
    min_agreement = _frac_param(min_agreement, "min_agreement")
    merge_gap_frac = _frac_param(merge_gap_frac, "merge_gap_frac")
    lock_cover_frac = _frac_param(lock_cover_frac, "lock_cover_frac")
    shoulder_frac = _frac_param(shoulder_frac, "shoulder_frac")
    max_top_off_frac = _frac_param(
        max_top_off_frac, "max_top_off_frac")
    _, _fy, _, fh = _usable_bbox(figure_bbox, "figure_bbox")
    if not isinstance(candidates, (list, tuple)):
        raise ValueError(
            f"candidates must be a list of candidate dicts, "
            f"got {type(candidates).__name__}")
    merge_gap = merge_gap_frac * fh

    # Score every candidate first: agreement with the model vote,
    # and the lock guard (a hanging lock is back hair, never an
    # arm, on either confirmation path).
    scored = []
    seen_ids = set()
    for cand in candidates:
        if not isinstance(cand, dict) or "id" not in cand \
                or "bbox" not in cand or "side" not in cand:
            raise ValueError(
                "each candidate must be a dict with 'id', "
                f"'bbox' and 'side', got {cand!r}")
        cid = _usable_id(cand["id"], "candidate id")
        if cid in seen_ids:
            raise ValueError(f"duplicate candidate id: {cid}")
        seen_ids.add(cid)
        _usable_bbox(cand["bbox"], "candidate bbox")
        if cand["side"] not in ("left", "right"):
            raise ValueError(
                f"unknown candidate side: {cand['side']!r}")
        m = labels == cid
        n = int(m.sum())
        if n == 0:
            continue
        if back_hair_mask is not None:
            cover = float((m & back_hair_mask).sum()) / n
            if cover >= lock_cover_frac:
                continue
        agreement = float((m & model_arm_mask).sum()) / n
        # Use the counted pixels, not the candidate's stored count:
        # a hand-built candidate could disagree with the label map.
        scored.append({**cand, "pixels": n, "agreement": agreement})

    # Model path when the model has an opinion; geometry fallback
    # when it abstained on every candidate (see ABSTENTION above).
    if any(s["agreement"] >= min_agreement for s in scored):
        confirmed = [{**s, "confirmed_by": "model"} for s in scored
                     if s["agreement"] >= min_agreement]
    else:
        # Geometry fallback: the band binds here only (see
        # ABSTENTION above) -- a candidate starting far below the
        # shoulder is a pleat or a leg, not an arm, and geometry
        # alone must not bless it. A zone the model backed never
        # reaches this branch, so model-confirmed arms starting
        # low (occluded upper arms) are unaffected.
        _top_band_y = _fy + (shoulder_frac + max_top_off_frac) * fh
        confirmed = [{**s, "confirmed_by": "geometry"} for s in scored
                     if s["bbox"][1] <= _top_band_y]

    # Merge split pieces of one arm, per side, top to bottom.
    merged = []
    for side in ("left", "right"):
        same = sorted((c for c in confirmed if c["side"] == side),
                      key=lambda c: c["bbox"][1])
        for cand in same:
            x, y, w, h = cand["bbox"]
            if merged and merged[-1]["side"] == side:
                prev = merged[-1]
                px, py, pw, ph = prev["bbox"]
                gap = y - (py + ph)
                overlap = (min(x + w, px + pw) - max(x, px))
                narrow = min(w, pw)
                if gap <= merge_gap and overlap >= 0.5 * narrow:
                    prev["zone_ids"].append(cand["id"])
                    prev["zones"].append(cand)
                    prev["bbox"] = (
                        min(px, x), min(py, y),
                        max(px + pw, x + w) - min(px, x),
                        max(py + ph, y + h) - min(py, y))
                    prev["pixels"] += cand["pixels"]
                    prev["agreement"] = sum(
                        z["agreement"] * z["pixels"]
                        for z in prev["zones"]) / prev["pixels"]
                    continue
            merged.append({
                "side": side,
                "zone_ids": [cand["id"]],
                "bbox": cand["bbox"],
                "pixels": cand["pixels"],
                "agreement": cand["agreement"],
                "zones": [cand],
                "confirmed_by": cand["confirmed_by"],
            })
    merged.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
    return merged


def emit_arm_layers(confirmed_regions, labels):
    """Build arm-l / arm-r layer masks from confirmed arm regions.

    The last step of the arm-zone rescue (loop cycles 24-26):
    ``find_arm_zones`` picks geometry candidates,
    ``confirm_arm_zones`` checks them against the model's arm vote
    and merges split pieces of one arm, and this function turns
    the confirmed regions into the two arm layer masks the
    splitter can write. Wired into ``split.split_image``
    2026-11-19 (all sources since measure-job A2 the same day):
    the call site passes the view's zone map and the class-4 mask,
    and unions the returned masks into ``arm-l`` / ``arm-r``.

    ``confirmed_regions`` is the list from ``confirm_arm_zones``
    (each with "side", "zone_ids", ...); ``labels`` is the int32
    zone map from ``extract_regions``. Returns
    ``{"arm-l": bool mask, "arm-r": bool mask}`` for the sides
    present -- an empty dict when no region is confirmed, a
    single entry when only one side has arms:

    * ONE LAYER PER SIDE: several confirmed regions on the same
      side union into one mask. A wrist sliver detached from its
      arm (confirm keeps it a separate region when the gap is
      real) is still the same arm's layer -- the split is a
      shading artefact, not a second arm.
    * A region whose zones have ZERO pixels in the label map
      raises ValueError: confirm already rejected ids absent
      from the map, so an empty region here is a wiring bug, not
      a soft case -- a silent empty layer would read as "no arm"
      downstream.
    * ``side`` must be "left"/"right", else ValueError.
    * arm-l and arm-r must be DISJOINT: an overlap raises
      ValueError rather than silently double-covering (QA Gate 5
      forbids it). Zone ids are disjoint by construction in one
      label map, so an overlap means the same zone was claimed
      by both sides -- a bug upstream, fail loudly.
    """
    labels = _usable_labels(labels)
    if not isinstance(confirmed_regions, (list, tuple)):
        raise ValueError(
            f"confirmed_regions must be a list of region "
            f"dicts, got {type(confirmed_regions).__name__}")
    claimed = set()
    for region in confirmed_regions:
        if not isinstance(region, dict) or "side" not in region \
                or "zone_ids" not in region:
            raise ValueError(
                "each confirmed region must be a dict with "
                f"'side' and 'zone_ids', got {region!r}")
        if region["side"] not in ("left", "right"):
            raise ValueError(f"unknown arm side: {region['side']!r}")
        if not isinstance(region["zone_ids"], (list, tuple)) \
                or not region["zone_ids"]:
            raise ValueError(
                "zone_ids must be a non-empty list of zone "
                f"ids, got {region['zone_ids']!r}")
        for zid in region["zone_ids"]:
            zid = _usable_id(zid, "zone id")
            if zid in claimed:
                raise ValueError(
                    f"zone {zid} claimed by two arm regions")
            claimed.add(zid)
    masks = {}
    for side, name in (("left", "arm-l"), ("right", "arm-r")):
        mask = np.zeros(labels.shape, dtype=bool)
        for region in confirmed_regions:
            if region["side"] != side:
                continue
            zone_mask = np.isin(
                labels, [_usable_id(z, "zone id")
                         for z in region["zone_ids"]])
            if not zone_mask.any():
                raise ValueError(
                    f"arm region {region['zone_ids']} has no pixels "
                    f"in the label map")
            mask |= zone_mask
        if mask.any():
            masks[name] = mask
    if "arm-l" in masks and "arm-r" in masks:
        if (masks["arm-l"] & masks["arm-r"]).any():
            raise ValueError("arm-l and arm-r overlap: a zone was "
                             "claimed by both sides")
    return masks


def find_arm_columns(pale_mask, arm_mask, figure_bbox, hair_guard=None,
                     min_px=200, shoulder_frac=0.25, min_aspect=2.5,
                     min_height_frac=0.08, max_top_off_frac=0.20,
                     lock_cover_frac=0.50):
    """Pick pale-warm arm-column candidates out of an arm mask.

    The arm-rescue item's surviving direction (loop cycles
    2026-11-26 (438), designed there, wired 2026-11-26 (439)):
    the pale skin column S -- 992 px on the stored cycle-403
    sheet front view, Lab L>200 & R-B>12 inside the preclaim
    arm-l -- is NOT a Canny region (cycle 433: it sits on the
    dilated line barrier and leaks out the 18-px shoulder join),
    so no zone machinery ever sees it, and the (g) foreign carve
    takes 950/992 of it because it votes topwear under the live
    groups (806/992; the skin proto is the arms' own grey median
    [145,128,133], cycle 434). Colour cannot separate it either
    (434: the pale anchor and the topwear proto are 1.4 Lab
    apart), and no mask-geometry exemption can (437: the arm
    mask at S's rows is 1-5 narrow runs, so a geometry rule
    either misses S entirely or exempts the carve targets with
    it). What DOES separate it is a connected pale-warm column
    judged by the rescue's own guards -- the guards of
    ``find_arm_zones`` / ``confirm_arm_zones`` re-expressed on a
    component's bbox, NOT by mask geometry:

    * TALL: bbox height / width >= ``min_aspect`` (2.5) and
      height >= ``min_height_frac`` of the figure height (0.08)
      -- the same floors as ``find_arm_zones``.
    * BELOW THE SHOULDER: bbox top >= figure top +
      ``shoulder_frac`` of the figure height (0.25) -- a lock
      hangs from the head, an arm starts at the shoulder.
    * TOP BAND: bbox top <= figure top + (``shoulder_frac`` +
      ``max_top_off_frac``) (0.25 + 0.20) of the figure height --
      the geometry-fallback band of ``confirm_arm_zones``: an
      arm ATTACHES at the shoulder, a tall column starting far
      below it is a dress pleat or a leg column.
    * LOCK GUARD: less than ``lock_cover_frac`` (0.50) of the
      component inside ``hair_guard`` -- a hanging lock is hair,
      not an arm, on either confirmation path.

    MEASURED on the stored cycle-403 sheet front view (438):
    the pale-warm set inside arm-l is 2,212 px in 14 components,
    only 2 >= 200 px, and exactly ONE passes G1-G4 -- comp #5,
    1,440 px, bbox x36-113 y372-597, aspect 2.90, lock 0.00,
    holding 904/992 S. The (g) replay with it exempt keeps
    943/992 S (95.1%) at a 243-px hair cost -- 0.27 hair px per
    S px kept, ~6x better than the 431 bbox exemption's 2.58 --
    and the kept arm stays skin-dominant (90.4% skin). The
    measured cost is one NEW gate-2 topwear-cluster flag on
    arm-l (924 px, 79% of it real arm skin voting topwear under
    the grey skin proto -- inherent to rescuing S while that
    proto stands; the control arm already carries hair clusters
    [1943, 841, 333], all over the 300-px line). G5 (reach to
    head hair) is NOT a guard here: the passing column measures
    13 px and the failing one 15 px -- uninformative, no line,
    no role. The model-agreement guard is likewise absent: live
    the vote abstained (0.0 agreement on all 4 Canny
    candidates), so the geometry fallback is the operative path
    and G1-G4 are the guards that decide. The final verdict
    awaits a heavy re-split: this function + the (g) replay are
    the measurement, not a scored split.

    ``pale_mask`` is the pale-warm set (Lab L>200 & R-B>12 --
    the caller computes it, see split ``_pale_warm_mask``);
    ``arm_mask`` is the arm layer the (g) is about to carve
    (the audit-time parts mask, NOT a Canny label map -- the
    column is defined on the mask the carve actually carves).
    Returns ``(labels, columns)`` like
    ``extract_regions_from_gray``: ``labels`` is the int32
    component map of the pale-warm set inside the arm mask
    (8-connectivity), ``columns`` a list of ``{"id", "bbox",
    "pixels", "aspect", "side", "lock_cover", "reason"}`` dicts
    for the passing components only -- ``side`` is which half
    of the figure the column sits on, as in ``find_arm_zones``.
    A component under ``min_px`` (200, the regions min_px) is
    not a candidate at all. ``hair_guard=None`` means no guard
    exists and G4 passes trivially (lock cover 0.0), as in
    ``confirm_arm_zones``; a shape mismatch raises ValueError.
    """
    pale_mask = _usable_line(pale_mask, "pale_mask")
    arm_mask = _usable_mask(arm_mask, pale_mask.shape, "arm_mask")
    if hair_guard is not None:
        hair_guard = _usable_mask(
            hair_guard, pale_mask.shape, "hair_guard")
    min_px = _int_param(min_px, "min_px", 1)
    shoulder_frac = _frac_param(shoulder_frac, "shoulder_frac")
    min_aspect = _finite_number(min_aspect, "min_aspect")
    if min_aspect <= 0:
        raise ValueError(
            f"min_aspect must be > 0, got {min_aspect!r}")
    min_height_frac = _frac_param(
        min_height_frac, "min_height_frac")
    max_top_off_frac = _frac_param(
        max_top_off_frac, "max_top_off_frac")
    lock_cover_frac = _frac_param(lock_cover_frac, "lock_cover_frac")
    fx, fy, fw, fh = _usable_bbox(figure_bbox, "figure_bbox")
    cand = pale_mask & arm_mask
    labels = np.zeros(cand.shape, dtype=np.int32)
    if not cand.any():
        return labels, []
    n, labels = cv2.connectedComponents(cand.astype(np.uint8),
                                        connectivity=8)
    shoulder_y = fy + shoulder_frac * fh
    band_top_y = fy + (shoulder_frac + max_top_off_frac) * fh
    min_h = min_height_frac * fh
    cx_fig = fx + fw / 2.0
    out = []
    for cid in range(1, n):
        m = labels == cid
        px = int(m.sum())
        if px < min_px:
            continue
        ys, xs = np.where(m)
        x1, x2, y1, y2 = (int(xs.min()), int(xs.max()),
                         int(ys.min()), int(ys.max()))
        w, h = x2 - x1 + 1, y2 - y1 + 1
        aspect = h / max(w, 1)
        lock = 0.0
        if hair_guard is not None:
            lock = float((m & hair_guard).sum()) / px
        if h < min_h:
            continue
        if aspect < min_aspect:
            continue
        if y1 < shoulder_y:
            continue
        if y1 > band_top_y:
            continue
        if lock >= lock_cover_frac:
            continue
        cx = x1 + w / 2.0
        out.append({
            "id": cid,
            "bbox": (x1, y1, w, h),
            "pixels": px,
            "aspect": round(aspect, 2),
            "side": "left" if cx < cx_fig else "right",
            "lock_cover": round(lock, 3),
            "reason": (f"pale column {aspect:.2f} x {h}px, top "
                       f"y={y1} below shoulder y={shoulder_y:.0f}, "
                       f"lock cover {lock:.2f}"),
        })
    return labels, out


def region_mean_colour(labels, rgb):
    """Mean RGB per zone id, for the later labelling step.

    ``rgb`` is an (H, W, 3) array aligned with ``labels``. Returns
    ``{zone_id: (r, g, b)}`` as floats. A zone is labelled by this
    mean (or by a model vote over it) instead of per-pixel colour
    assignment -- the point of defining regions by lines.
    """
    labels = _usable_labels(labels)
    rgb = _usable_colour(rgb, labels.shape, "rgb") \
        .astype(np.float64)
    means = {}
    for zid in range(1, int(labels.max()) + 1):
        m = labels == zid
        if not m.any():
            continue
        means[zid] = tuple(float(v) for v in rgb[m].mean(axis=0))
    return means


# ----------------------------------------------------------------------
# zone labelling
# ----------------------------------------------------------------------

def region_modal_colour(labels, lab, binw=10.0):
    """Dominant-cluster median Lab per zone id.

    ``lab`` is an (H, W, 3) OpenCV-Lab array aligned with
    ``labels`` (see ``split._lab``). Returns
    ``{zone_id: (L, a, b)}`` as floats. Unlike
    ``region_mean_colour``, this survives a zone whose shading
    gradient spans the ladder: the modal cluster is the zone's
    base colour, the mean is not.
    """
    labels = _usable_labels(labels)
    lab = _usable_colour(lab, labels.shape, "lab") \
        .astype(np.float64)
    binw = _finite_number(binw, "binw")
    if binw <= 0:
        raise ValueError(f"binw must be > 0, got {binw!r}")
    out = {}
    for zid in range(1, int(labels.max()) + 1):
        m = labels == zid
        if not m.any():
            continue
        med = _modal_median(lab[m], binw=binw)
        if med is not None:
            out[zid] = tuple(float(v) for v in med)
    return out


def label_regions(labels, lab, groups, min_share=0.50,
                  match_dist=FAMILY_LAB_DIST):
    """Label each zone ONCE by nearest-family share over its pixels.

    ``labels`` is the int32 zone map from ``extract_regions``,
    ``lab`` an (H, W, 3) OpenCV-Lab array, ``groups`` the family
    prototype groups in qa/split's shape --
    ``[{"label", "proto", "members"}]`` where ``members`` is the
    frozenset of families the group covers (merged groups cover
    several). Returns ``{zone_id: {"family", "share", "runner_up",
    "margin", "pixels"}}``:

    - ``share`` is the fraction of the zone's pixels whose NEAREST
      prototype (within ``match_dist``) is a group containing that
      family -- QA Gate 1's semantics, applied to a whole zone
      instead of per-pixel (cf. split._nearest_family_share).
      Unmatched pixels count against every share, so a zone whose
      colours match no family dilutes to unlabelled.
    - ``family`` is the top family only when its share is at least
      ``min_share`` (0.50 -- the cycle-14/16/18 "not X at all"
      line); below it the zone stays UNLABELLED (``family`` None)
      for a later model vote. A zone is never forced into a
      family it is not: a 45/45 split between two families, or a
      zone matching nothing, comes back unlabelled rather than
      mislabelled.
    - ``runner_up`` is the (family, share) second place (or None),
      ``margin`` the top-minus-runner-up gap, so a caller can see
      how contested a label is -- a 0.51 share with a 0.49
      runner-up is labelled but barely, and the margin says so.
      Members of one merged group tie EXACTLY (same share: every
      pixel whose nearest prototype is the group's is counted for
      each member), so the returned family is the alphabetically
      first tied member -- "leg" can crown a zone that is really
      skin. A caller that homes by family must resolve the label
      to the group's members and let the nearest part decide
      (cf. split._assign_leftover's _one_family).
    """
    labels = _usable_labels(labels)
    lab = _usable_colour(lab, labels.shape, "lab") \
        .astype(np.float32)
    min_share = _frac_param(min_share, "min_share")
    match_dist = _finite_number(match_dist, "match_dist")
    if match_dist <= 0:
        raise ValueError(
            f"match_dist must be > 0, got {match_dist!r}")
    groups = _usable_groups(groups)
    out = {}
    if int(labels.max()) < 1:
        return out
    if not groups:
        for zid in range(1, int(labels.max()) + 1):
            m = labels == zid
            if m.any():
                out[zid] = {"family": None, "share": 0.0,
                            "runner_up": None, "margin": 0.0,
                            "pixels": int(m.sum())}
        return out
    protos = np.stack([np.asarray(proto, dtype=np.float32)
                       for proto, _members in groups])
    fams = sorted({f for _proto, members in groups
                   for f in members})
    for zid in range(1, int(labels.max()) + 1):
        m = labels == zid
        n = int(m.sum())
        if n == 0:
            continue
        vals = lab[m]
        dists = np.sqrt(
            ((vals[:, None, :] - protos[None, :, :]) ** 2).sum(axis=2))
        nearest = dists.argmin(axis=1)
        matched = dists.min(axis=1) < match_dist
        shares = {}
        for fam in fams:
            gis = [gi for gi, (_proto, members)
                   in enumerate(groups) if fam in members]
            shares[fam] = float(
                (np.isin(nearest, gis) & matched).sum()) / n
        ranked = sorted(shares.items(), key=lambda kv: -kv[1])
        top_fam, top_share = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else None
        out[zid] = {
            "family": top_fam if top_share >= min_share else None,
            "share": top_share,
            "runner_up": runner,
            "margin": top_share - (runner[1] if runner else 0.0),
            "pixels": n,
        }
    return out


# ----------------------------------------------------------------------
# giant-leftover routing (cycle 27)
# ----------------------------------------------------------------------

def route_leftover_through_zones(leftover, gray, lab, groups,
                                 line_method="canny", max_gap=6,
                                 min_px=200, min_share=0.50,
                                 canny_low=20, canny_high=60):
    """Route a giant leftover component through line-defined zones.

    The last step of the giant-leftover chain, wired into
    ``split._assign_leftover`` 2026-11-19 (giant components only --
    the per-pixel split stays the default everywhere else;
    enabled for colour sources too since 2026-11-19, measure-job
    A2). The defect it answers, measured in cycle 12:
    when the model masks are zone-trimmed, the leftover is one
    ~130k-px component (dress interior + line art + legs + shoes,
    all touching through 8-connectivity), and assigning it
    wholesale hands the whole figure to the darkest family.
    Cycle 12's repair, ``_split_leftover_by_family``, splits the
    giant by PER-PIXEL nearest prototype -- but on this B&W sheet
    a thin lock's shading gradient crosses every rung of the
    lightness ladder (cycle 20: hair 196 / topwear 170 / footwear
    204 / skin 64, all within the 42 match radius), so the
    per-pixel split FRAGMENTS one closed lock into hair + topwear
    + footwear pieces. Zones do not fragment: a lock with a white
    highlight is ONE closed region, labelled ONCE by its dominant
    share (cycle 22's ``label_regions``), and its leftover pixels
    route together to that family.

    ``leftover`` is one giant component (bool mask) from
    ``_assign_leftover``; ``gray``/``lab`` are the view's grey and
    OpenCV-Lab images; ``groups`` the family prototype groups.
    Returns ``(routed, unrouted)``:

    - ``routed`` is ``{family: bool mask}`` -- the union, per
      family, of the leftover pixels inside zones labelled that
      family. The caller assigns each mask to its family the way
      ``_split_leftover_by_family``'s sub-masks are assigned now.
    - ``unrouted`` is the leftover remainder (pixels in no routed
      zone) -- the caller falls back to
      ``_split_leftover_by_family`` on these, so nothing this
      function cannot judge is lost.

    Design decisions, deliberate and pinned by the tests:

    - WHOLE-ZONE labelling, not leftover-part labelling: the zone
      is labelled by ALL its pixels (claimed or not), because a
      closed region has one identity (Fourey). Only the leftover
      pixels are routed, so claimed pixels stay where they are --
      but a white-highlight sliver of a pink lock routes to HAIR
      because the lock labels hair, where the per-pixel split
      would have sent the highlight to topwear. That is the
      headline behaviour (test: leftover covering only the
      highlight third of a lock still routes to hair).
    - NO fraction guard on how much of a zone is leftover: under
      whole-zone labelling a leftover sliver's family IS the
      zone's family wherever it sits, so a "mostly claimed" zone
      needs no special case. The ``min_px`` guard (default 200,
      the scale of a real part on this sheet -- an arm zone is
      ~10k px) keeps noise slivers in the fallback instead.
    - KNOWN LIMIT: a zone spanning two real parts because the
      line never closed (cycle 23's back-view dress+body zone,
      arms merged in) labels by its dominant family and routes
      its leftover pixels there -- no worse than the per-pixel
      fallback, which does the same for those pixels on this
      B&W sheet (skin ~ topwear), but the arms are NOT rescued
      by this step; that is the arm chain's job
      (find/confirm/emit). The 0.50 ``min_share`` line is the
      cycle-14/16/18 "not X at all" line: a zone below it stays
      unlabelled and its pixels stay unrouted.
    - ``line_method`` defaults to "canny" with ``max_gap`` 6 --
      the measured sheet3 setting (cycle 23: the dark definition
      finds ZERO zones >= 200px on the real views; Canny(20, 60)
      + max_gap 6 finds them). "dark" stays available for hard
      line art. Unknown methods raise ``ValueError`` via
      ``extract_regions_from_gray``; shape mismatches raise
      ``ValueError`` here.
    """
    leftover = _usable_line(leftover, "leftover")
    gray = _usable_gray(gray)
    if gray.shape != leftover.shape:
        raise ValueError(
            f"gray shape {gray.shape} != leftover shape "
            f"{leftover.shape}")
    lab = _usable_colour(lab, leftover.shape, "lab")
    _usable_groups(groups)
    if line_method not in ("dark", "canny"):
        raise ValueError(f"unknown line_method: {line_method!r}")
    max_gap = _int_param(max_gap, "max_gap", 0)
    min_px = _int_param(min_px, "min_px", 1)
    min_share = _frac_param(min_share, "min_share")
    if line_method == "canny":
        canny_low = _finite_number(canny_low, "canny_low")
        canny_high = _finite_number(canny_high, "canny_high")
        if canny_low < 0 or canny_high < canny_low:
            raise ValueError(
                "Canny thresholds must satisfy "
                "0 <= canny_low <= canny_high, got "
                f"canny_low={canny_low!r} "
                f"canny_high={canny_high!r}")
    if not leftover.any() or not groups:
        return {}, leftover.copy()
    labels, _regions = extract_regions_from_gray(
        gray, max_gap=max_gap, line_method=line_method,
        canny_low=canny_low, canny_high=canny_high)
    if int(labels.max()) < 1:
        return {}, leftover.copy()
    info = label_regions(labels, lab, groups, min_share=min_share)
    routed = {}
    for zid, meta in info.items():
        fam = meta["family"]
        if fam is None:
            continue
        part = (labels == zid) & leftover
        if int(part.sum()) < min_px:
            continue
        routed[fam] = part if fam not in routed \
            else routed[fam] | part
    if not routed:
        return {}, leftover.copy()
    claimed = np.zeros_like(leftover)
    for m in routed.values():
        claimed |= m
    return routed, leftover & ~claimed


# ----------------------------------------------------------------------
# helpers (cv2 + numpy only, mirroring split.py's mask helpers)
# ----------------------------------------------------------------------

def _dilate_mask(mask, px):
    mask = _usable_line(mask, "mask")
    px = _int_param(px, "px", 0)
    if px == 0:
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def _erode_mask(mask, px):
    mask = _usable_line(mask, "mask")
    px = _int_param(px, "px", 0)
    if px == 0:
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.erode(mask.astype(np.uint8), k).astype(bool)


def _close_mask(mask, px):
    return _erode_mask(_dilate_mask(mask, px), px)


def _grow_into_stroke(labels, barrier, exterior, steps):
    """Grow each zone into the stroke band, conflict-aware.

    One pixel per step, at most ``steps`` steps (the closure radius:
    at most half the stroke band). A candidate pixel is a barrier
    pixel adjacent to a zone; it joins the zone only when exactly
    one zone reaches it, and only when it is not adjacent to the
    exterior (a zone never leaks outside the figure). Pixels
    claimed by two zones stay line, so zones never merge.
    """
    out = labels.copy()
    exterior_adj = _dilate_mask(exterior, 1)
    for _ in range(steps):
        current = out > 0
        cand = _dilate_mask(current, 1) & barrier & (~current) \
            & (~exterior_adj)
        if not cand.any():
            break
        reach = np.zeros(labels.shape, dtype=np.int32)
        count = np.zeros(labels.shape, dtype=np.int32)
        for zid in range(1, int(out.max()) + 1):
            d = _dilate_mask(out == zid, 1) & cand
            if not d.any():
                continue
            count += d
            reach = np.where(d & (reach == 0), zid, reach)
        assign = cand & (count == 1)
        if not assign.any():
            break
        out[assign] = reach[assign]
    return out
