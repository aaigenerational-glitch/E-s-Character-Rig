"""Recursive hair-pass judge (research queue item 3, step 12).

The head/face crop pass (steps 1-11) now creates brow,
mouth and nose pieces, but the hair itself was never
recursively decomposed: crop inspection this cycle shows
the stored schoolgirl ``hair base`` fuses the crown+left
lock, the right lock and torso/hands body masses into one
section (501 components), and the full-body ``back hair``
is 572 components whose largest is a crown cap while
``front hair`` is a feather of scraps over the eyes.
John's hard standard: every piece its own section, hair
and body never one section, no joined/fused/mixed pieces.
The taxonomy has no side-hair base, so side locks ride
inside front/back/base sections unnamed.

This judge plans the recursive split; it creates and
moves nothing.  Step 13 (cycle 5325) wires the apply
behind --clean-hair-pass (default off): fused sections
keep their largest major component and cut every other
actionable major into its own section, body-riding /
extends-into-body / unanchored components withheld
counted in place, never laundered into hair.
Per view, every hair section's components are censused
and each major component is role-classified against the
face anchor:

- front: centroid inside the face x-range and above the
  face centre (bangs / crown front).
- side: centroid outside the face x-range, at or above
  chin level (side locks trapped in other sections).
- back: centroid below the chin, not body-riding (long
  hair behind/beside the torso).
- body-riding: centroid below chin + half a face height
  and at least half its px also claimed by a same-view
  body section -- body silhouette riding a hair section.
- strand: a component of an existing hair-strand section
  (already its own section; role confirms coverage).
- unanchored: no usable face anchor (sheet front/back
  views, or a face scrap far shorter than the hair union)
  -- roles are not guessed from the hair union alone.
A front/base major component with >=5% of its px below
chin + half a face height earns extends-into-body: the
schoolgirl hair base fuses crown into torso masses that
no body section claims, so body-riding alone never fires
and the deep tail share names the defect instead.
- debris: <=5px components, counted never proposed.
- share-minor lock: >=50px but <5% of a large section.
  Cycle 5342 probe: the share rule trapped real locks
  (full-body back hair: 25 such components, 16,630px,
  largest 1,881px) inside one fused section forever --
  the apply only cut majors.  Share-minors are now
  censused with role + plate-colour distance from the
  section's largest component; the apply cuts own-colour
  ones into their own sections and withholds counted
  colour-outlier / body-riding / extends-into-body /
  already-sectioned ones.  Debris and <50px minors stay
  in place, counted separately (debris disposition is
  --clean-debris's job, not laundered here).
- share-major lock under the px floor: cycle 5376 crop
  probe of John's 160px-wide output -- hair strand 10's
  45px component is 9.6% of its 467px section and back
  hair's 32px tip 7.2% of 447px, yet the absolute 50px
  floor read both minor_small and left them fused in
  their sections (strand 10 QA-flagged 3 components).
  Part ownership is relative to the part: a component
  major by share (>=5% of its section) and >=16px is
  censused as a major even under 50px, so the apply can
  cut it into its own section; <50px components that
  are also share-minor in a large section stay counted
  small, exactly as before.
- foreign fringe on a cut lock: cycle 5377 crop probe --
  John's front hair pieces 04/05 are detached gold bang
  tips over the forehead whose masks also claim skin /
  blush fringe px (31% of piece 05 non-hair, QA purity
  fail; the face plate already claims every fringe px
  underneath, and the hair is two-tone gold/green so no
  single section colour can judge the fringe).  When a
  component is cut into its own section, px far from
  EVERY hair section median in the view, not line-dark
  outline, and already claimed by a non-hair section are
  trimmed out of the piece and the donor -- ownership
  returns to the section underneath, no hole opens, and
  a two-tone lock's second tone is protected by the
  other tone's section median.  Fringe over 40% of the
  component, or a remainder that would fragment, withholds
  the trim whole and names it; the cut itself proceeds.

Without a face layer the hair union bbox anchors instead
and body-riding cannot be judged (named, not guessed).
Section verdicts: single-piece (one major component
>=90% of section px), fused-locks (>=2 major components
each >=5% and >=50px), debris-field (debris/minor share
>=20%), body-riding-present, empty.  The view report
names role coverage (front/side/back/strand present or
missing across all hair sections) and a proposed plan:
one own-section entry per major component with its role,
px and bbox.  Proposals only -- geometry cannot prove a
component is one drawn lock, so a fused verdict is a
floor, not a ceiling.
"""

import json
import os

from .taxonomy import parse_layer_name

HAIRPASS_VERSION = 1
HAIR_BASES = ("front hair", "back hair", "hair base",
              "hair strand")
BODY_BASES = ("topwear", "bodice", "skirt", "bottomwear",
              "leg", "arm", "sleeve", "footwear", "neck",
              "hands", "belt", "collar", "headwear")
DEBRIS_MAX = 5
MAJOR_MIN_PX = 50
MAJOR_MIN_SHARE = 0.05
# Share-major floor (cycle 5376): a component holding
# >= MAJOR_MIN_SHARE of a small section is a lock of that
# section however few px the canvas gives it; 16px keeps
# speck fields in tiny sections counted small, not cut.
SHARE_MAJOR_MIN_PX = 16
# Foreign-fringe trim (cycle 5377): a cut lock's px farther
# than this (RGB) from every hair section median in the
# view, claimed underneath by a non-hair section and not
# line-dark outline, are skin/blush fringe the mask
# swallowed, not hair.  Measured on John's pieces 04/05:
# fringe sits >60 from both the gold and green medians,
# the gold core <=37; 60 is also the minor colour-outlier
# line the apply already trusts.  Over 40% foreign is a
# foreign mass, not fringe -- trim withholds whole.
FRINGE_DIST = 60.0
FRINGE_MAX_SHARE = 0.40
FRINGE_LINE_LUM = 60.0
DISCLAIMER = ("hair component roles from stored-layer "
              "geometry against the face anchor; proposals "
              "for inspection, NOT recovered layers")


def _parse(name):
    try:
        return parse_layer_name(name)
    except ValueError:
        return {"view": None, "base": None, "side": None,
                "piece": None, "inpainted": False}


def _bbox(mask):
    import numpy as np
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()),
            int(xs.max()) + 1, int(ys.max()) + 1]


def judge_hair_pass(result_dir, out_dir, _masks=None):
    """Judge hair sections of a stored result.  Returns
    the report dict; the result folder is only read.
    ``_masks`` (apply only) collects {(view, section,
    major_index): component mask} aligned with the
    report's major lists."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    os.makedirs(out_dir, exist_ok=True)
    report = {"version": HAIRPASS_VERSION,
              "result_dir": result_dir,
              "disclaimer": DISCLAIMER,
              "problems": [], "views": {}}
    try:
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        report["problems"].append(f"manifest unreadable: {e}")
        _write(report, out_dir)
        return report
    layers = {}
    for layer in manifest.get("layers") or []:
        if not isinstance(layer, dict) or not layer.get("file"):
            continue
        try:
            layers[layer["name"]] = np.array(Image.open(
                os.path.join(result_dir, layer["file"])
            ).convert("RGBA"))
        except Exception as e:
            report["problems"].append(
                f"{layer.get('name')}: unreadable: {e}")
    if not layers:
        report["problems"].append("no readable layers")
        _write(report, out_dir)
        return report

    views = {}
    for name in layers:
        p = _parse(name)
        if p["base"] is None:
            report["problems"].append(f"{name}: unknown layer")
            continue
        views.setdefault(p["view"] or "single", []).append(name)

    for view, names in sorted(views.items()):
        hair = [n for n in names
                if _parse(n)["base"] in HAIR_BASES
                and not _parse(n)["inpainted"]]
        if not hair:
            report["views"][view] = {
                "verdict": "no-hair-sections", "sections": {},
                "roles": {}, "plan": []}
            continue
        alpha = {n: layers[n][:, :, 3] > 10 for n in names}
        face = next((alpha[n] for n in names
                     if _parse(n)["base"] == "face"
                     and alpha[n].any()), None)
        hair_union = _bbox(np.logical_or.reduce(
            [alpha[n] for n in hair]))
        # a tiny face scrap (sheet side view: 21px tall
        # pink mass) cannot anchor roles; long hair makes
        # the union tall legitimately, so guard on the
        # scrap's absolute size, not the ratio alone
        if face is not None:
            fb = _bbox(face)
            if fb[3] - fb[1] < 30 and \
                    hair_union[3] - hair_union[1] > \
                    4 * (fb[3] - fb[1]):
                face = None
        anchor = _bbox(face) if face is not None else hair_union
        face_h = anchor[3] - anchor[1]
        body = np.zeros_like(next(iter(alpha.values())))
        for n in names:
            if _parse(n)["base"] in BODY_BASES:
                body |= alpha[n]

        sections = {}
        plan = []
        roles = {"front": 0, "side": 0, "back": 0,
                 "strand": 0, "body-riding": 0,
                 "unanchored": 0}
        for name in sorted(hair):
            mask = alpha[name]
            total = int(mask.sum())
            labels, k = ndimage.label(mask,
                                      np.ones((3, 3), int))
            comps = []
            minors = []
            debris_px = minor_px = 0
            sizes = [int((labels == i).sum())
                     for i in range(1, k + 1)]
            main_med = None
            if sizes:
                main = labels == (1 + sizes.index(max(sizes)))
                main_med = np.median(
                    layers[name][main][:, :3].astype(float),
                    axis=0)
            for i in range(1, k + 1):
                comp = labels == i
                px = sizes[i - 1]
                if px <= DEBRIS_MAX:
                    debris_px += px
                    continue
                is_minor = px < MAJOR_MIN_SHARE * total
                if px < MAJOR_MIN_PX and (is_minor or
                        px < SHARE_MAJOR_MIN_PX):
                    minor_px += px
                    continue
                if is_minor:
                    minor_px += px
                ys, xs = np.nonzero(comp)
                cx, cy = float(xs.mean()), float(ys.mean())
                bb = [int(xs.min()), int(ys.min()),
                      int(xs.max()) + 1, int(ys.max()) + 1]
                body_share = float((comp & body).sum()) / px
                below = float((ys > anchor[3]
                               + 0.5 * face_h).mean()) \
                    if face is not None else 0.0
                if face is not None and \
                        cy > anchor[3] + 0.5 * face_h and \
                        body_share >= 0.5:
                    role = "body-riding"
                elif _parse(name)["base"] == "hair strand":
                    role = "strand"
                elif face is None:
                    role = "unanchored"
                elif cy > anchor[3]:
                    role = "back"
                elif anchor[0] <= cx < anchor[2] and \
                        cy < (anchor[1] + anchor[3]) / 2:
                    role = "front"
                elif cx < anchor[0] or cx >= anchor[2]:
                    role = "side"
                else:
                    role = "front"
                roles[role] += px
                entry = {"px": px, "bbox": bb,
                         "centroid": [round(cx, 1),
                                      round(cy, 1)],
                         "role": role,
                         "below_chin_share": round(below, 3),
                         "body_share": round(body_share, 3)}
                if is_minor:
                    med = np.median(
                        layers[name][comp][:, :3].astype(float),
                        axis=0)
                    entry["colour_dist"] = round(float(
                        np.linalg.norm(med - main_med)), 1) \
                        if main_med is not None else None
                    if _masks is not None:
                        _masks[(view, name, "minor",
                                len(minors))] = comp
                    minors.append(entry)
                else:
                    if _masks is not None:
                        _masks[(view, name, len(comps))] = comp
                    comps.append(entry)
                plan.append({"from": name, "role": role,
                             "px": px, "bbox": bb,
                             "minor": is_minor})
            morder = sorted(range(len(minors)),
                            key=lambda i: -minors[i]["px"])
            minors = [minors[i] for i in morder]
            if _masks is not None and minors:
                oldm = {i: _masks.pop((view, name, "minor", i))
                        for i in morder}
                for new_i, old_i in enumerate(morder):
                    _masks[(view, name, "minor", new_i)] = \
                        oldm[old_i]
            order = sorted(range(len(comps)),
                           key=lambda i: -comps[i]["px"])
            comps = [comps[i] for i in order]
            if _masks is not None:
                old = {i: _masks.pop((view, name, i))
                       for i in order}
                for new_i, old_i in enumerate(order):
                    _masks[(view, name, new_i)] = old[old_i]
            verdicts = []
            if total == 0:
                verdicts.append("empty")
            elif len(comps) == 1 and \
                    comps[0]["px"] >= 0.9 * total:
                verdicts.append("single-piece")
            if len(comps) >= 2:
                verdicts.append("fused-locks")
            if minors:
                verdicts.append("minor-locks")
            if total and (debris_px + minor_px) >= 0.2 * total:
                verdicts.append("debris-field")
            if any(c["role"] == "body-riding" for c in comps):
                verdicts.append("body-riding-present")
            # a front/base component fused from crown into
            # the torso never centroids below the chin, so
            # name the deep tail share instead (schoolgirl
            # hair base: body layers claim none of it)
            if _parse(name)["base"] in ("front hair",
                                        "hair base") and any(
                    c["below_chin_share"] >= 0.05
                    for c in comps):
                verdicts.append("extends-into-body")
            if not verdicts:
                verdicts.append("minor-only")
            sections[name] = {
                "px": total, "components": int(k),
                "debris_px": debris_px, "minor_px": minor_px,
                "major": comps, "minor": minors,
                "verdicts": verdicts}
        plan.sort(key=lambda e: -e["px"])
        report["views"][view] = {
            "verdict": "judged",
            "anchor": "face" if face is not None
                      else "hair-union (body-riding unjudged)",
            "anchor_bbox": anchor,
            "sections": sections,
            "roles_px": roles,
            "roles_missing": [r for r in
                              ("front", "side", "back", "strand")
                              if roles[r] == 0],
            "plan": plan}
    _write(report, out_dir)
    return report


def _write(report, out_dir):
    with open(os.path.join(out_dir, "hairpass.json"), "w") as f:
        json.dump(report, f, indent=1)


ROLE_BASE = {"front": "front hair", "back": "back hair",
             "side": "hair strand", "strand": "hair strand"}


def apply_hair_pass(result_dir):
    """Cut fused hair sections into one section per lock.

    Step 13 (cycle 5325), behind --clean-hair-pass
    (default off).  For each face-anchored view, a hair
    section judged fused-locks keeps its largest major
    component (plus debris/minor px, which stay named in
    the section verdict) and every other actionable major
    component is cut into its own section with its stored
    colours -- px move, never duplicate, total hair px
    conserved.  Naming uses existing taxonomy only: a
    front/back lock becomes ``front hair``/``back hair``
    when that section is absent in the view, else
    ``<base> piece NN`` continuing the view's numbering;
    a side/strand lock (no side-hair base exists) becomes
    ``hair strand NN`` with its role recorded on the
    record, never renamed into a guessed class.

    Withheld whole and counted, staying in their section
    with the defect named: body-riding components (body
    silhouette in a hair section -- cutting it out as
    hair would launder it), extends-into-body components
    (front/base fused from crown into the torso; the
    schoolgirl hair base), every major in an unanchored
    view (roles not guessed), and single-piece/minor-only
    sections (nothing fused to cut).  A judge problem
    applies nothing.  Returns a summary dict; ``applied``
    False means no file was modified.
    """
    import re
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "created": [],
               "created_px": 0, "cut_px": 0, "trimmed_px": 0,
               "small_px": {},
               "withheld_px": 0, "withheld": {},
               "verdicts": {}, "records": {},
               "defects": [], "problems": [],
               "disclaimer": DISCLAIMER}
    masks = {}
    plan_dir = tempfile.mkdtemp(prefix="amvcharsplit_hair_")
    try:
        report = judge_hair_pass(result_dir, plan_dir,
                                 _masks=masks)
    finally:
        shutil.rmtree(plan_dir, ignore_errors=True)
    if report["problems"]:
        summary["problems"] = list(report["problems"])
        return summary
    try:
        with open(os.path.join(result_dir,
                               "manifest.json")) as f:
            manifest = json.load(f)
    except Exception as e:
        summary["problems"].append(f"manifest unreadable: {e}")
        return summary
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        summary["problems"].append(
            "manifest has no layers list; hair pass "
            "not applied")
        return summary
    by_name = {}
    for layer in layers:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            by_name.setdefault(layer["name"], []).append(layer)

    def _withhold(name, px, reason):
        if not px:
            return
        row = summary["withheld"].setdefault(
            name, {"px": 0, "reasons": []})
        row["px"] += int(px)
        if reason not in row["reasons"]:
            row["reasons"].append(reason)
        summary["withheld_px"] += int(px)

    hair_masks = {}
    # Foreign-fringe trim evidence (cycle 5377): every hair
    # section's median colour per view (two-tone hair needs
    # all of them) and the px non-hair sections already
    # claim underneath.  Scene plates claim everywhere and
    # inpainted twins duplicate their section, so neither
    # counts as the owner underneath.
    hair_medians = {}
    nonhair_claimed = {}
    for lname, recs in by_name.items():
        p = _parse(lname)
        if len(recs) != 1 or p["inpainted"] \
                or p["base"] is None \
                or p["base"] in ("background", "prop"):
            continue
        view = p["view"] or "single"
        try:
            plate = np.array(Image.open(os.path.join(
                result_dir, recs[0]["file"])).convert("RGBA"))
        except Exception as e:
            if p["base"] in HAIR_BASES:
                summary["problems"].append(
                    f"{lname}: unreadable: {e}")
                return summary
            continue
        claimed = plate[:, :, 3] > 10
        if p["base"] in HAIR_BASES:
            hair_masks.setdefault(view, {})[lname] = claimed
            if int(claimed.sum()) >= 50:
                hair_medians.setdefault(view, []).append(
                    np.median(
                        plate[:, :, :3][claimed].astype(float),
                        axis=0))
        else:
            prev = nonhair_claimed.get(view)
            if prev is None:
                nonhair_claimed[view] = claimed
            elif prev.shape == claimed.shape:
                nonhair_claimed[view] = prev | claimed

    # Resolve every cut before writing anything.
    planned = []  # (view, source, [(new_name, base, role,
    #                mask, trim_mask)])
    used_names = set(by_name)
    donor_rgb = {}
    for view, vrow in sorted(report["views"].items()):
        if vrow["verdict"] != "judged":
            continue
        anchored = vrow["anchor"] == "face"
        for name, srow in sorted(vrow["sections"].items()):
            summary["verdicts"][name] = srow["verdicts"]
            majors = srow["major"]
            minors = srow.get("minor") or []
            summary["small_px"][name] = {
                "debris": srow["debris_px"],
                "minor_small": srow["minor_px"]
                - sum(c["px"] for c in minors)}
            if "fused-locks" not in srow["verdicts"] \
                    and not minors:
                continue
            if len(by_name.get(name, [])) != 1:
                summary["problems"].append(
                    f"{name}: fused section without exactly "
                    "one manifest record; hair pass "
                    "not applied")
                return summary
            if not anchored:
                for c in majors + minors:
                    _withhold(name, c["px"], "unanchored-view")
                summary["defects"].append(
                    f"{view}: {name} fused but view has no "
                    "face anchor; roles not guessed, "
                    "nothing cut")
                continue
            base = _parse(name)["base"]
            cuts = []
            entries = [(c, (view, name, i), False)
                       for i, c in enumerate(majors)] + \
                [(c, (view, name, "minor", i), True)
                 for i, c in enumerate(minors)]
            for idx, (c, mkey, is_minor) in enumerate(entries):
                i = idx
                reason = None
                if c["role"] == "body-riding":
                    reason = "body-riding"
                elif c["role"] == "unanchored":
                    reason = "unanchored"
                elif base in ("front hair", "hair base") \
                        and c["below_chin_share"] >= 0.05:
                    reason = "extends-into-body"
                elif is_minor and (c.get("colour_dist") is None
                                   or c["colour_dist"] > 60):
                    # a share-minor far from the section's own
                    # colour is a foreign mass, not a lock;
                    # cutting it as hair would launder it
                    reason = "minor-colour-outlier"
                if idx == 0 and is_minor and not majors:
                    # no major at all: the largest minor is
                    # the section itself, never cut out of it
                    _withhold(name, c["px"],
                              "largest-component-kept")
                    continue
                if idx == 0 and not is_minor:
                    # largest major stays as the section
                    # itself, withheld or not; name why
                    # when it is not clean hair
                    if reason:
                        _withhold(name, c["px"], reason)
                        summary["defects"].append(
                            f"{view}: {name} largest component "
                            f"{c['px']}px {c['bbox']} is "
                            f"{reason}; it stays in the "
                            "section, named not laundered")
                    continue
                if reason:
                    _withhold(name, c["px"], reason)
                    summary["defects"].append(
                        f"{view}: {name} {c['role']} component "
                        f"{c['px']}px {c['bbox']} withheld "
                        f"({reason}), stays in the section")
                    continue
                mask = masks.get(mkey)
                if mask is None or int(mask.sum()) != c["px"]:
                    summary["problems"].append(
                        f"{name}: judged component {mkey} mask "
                        "missing or size-mismatched; hair "
                        "pass not applied")
                    return summary
                # stored base/back plates double-cover the
                # strand/piece sections cut from them by
                # design (full-body back hair covers 95-100%
                # of pieces 01-06); cutting such a component
                # would duplicate a section that already
                # exists, so withhold it named instead
                dup = None
                for other, omask in hair_masks.get(
                        view, {}).items():
                    if other == name or not omask.any():
                        continue
                    ov = int((mask & omask).sum())
                    # the 50px absolute line never fires for
                    # a share-major cut under it (cycle
                    # 5376); half the cut double-covered by
                    # the other section is the same proof
                    if (ov >= 50 or
                            ov >= 0.5 * int(mask.sum())) and \
                            ov >= 0.5 * int(omask.sum()):
                        dup = (other, ov)
                        break
                if dup:
                    _withhold(name, c["px"],
                              "already-sectioned-elsewhere")
                    summary["defects"].append(
                        f"{view}: {name} {c['role']} component "
                        f"{c['px']}px {c['bbox']} already "
                        f"sectioned as {dup[0]} ({dup[1]}px "
                        "double-covered); withheld, not "
                        "duplicated")
                    continue
                # Foreign fringe (cycle 5377): skin/blush px
                # the component mask swallowed over the
                # forehead, far from every hair median in
                # the view and already claimed underneath
                # by a non-hair section, leave the piece
                # (and the donor) to that owner; line-dark
                # outline stays.  Over-share fringe or a
                # fragmenting remainder withholds the trim
                # whole, named; the cut proceeds untrimmed.
                trim = np.zeros_like(mask)
                kept = mask
                medians = hair_medians.get(view) or []
                under = nonhair_claimed.get(view)
                if medians and under is not None \
                        and under.shape == mask.shape:
                    if name not in donor_rgb:
                        donor_rgb[name] = np.array(Image.open(
                            os.path.join(
                                result_dir,
                                by_name[name][0]["file"])
                        ).convert("RGBA"))[:, :, :3] \
                            .astype(float)
                    rgb = donor_rgb[name]
                    dmin = np.min(np.stack([
                        np.sqrt(((rgb - med) ** 2).sum(axis=2))
                        for med in medians]), axis=0)
                    lum = rgb @ np.array([0.299, 0.587, 0.114])
                    cand = mask & under \
                        & (dmin > FRINGE_DIST) \
                        & (lum > FRINGE_LINE_LUM)
                    n_cand = int(cand.sum())
                    if n_cand:
                        rest = mask & ~cand
                        from scipy import ndimage as _ndi
                        _lab, _k = _ndi.label(
                            rest, np.ones((3, 3), int))
                        _raw = [int((_lab == i).sum())
                                for i in range(1, _k + 1)]
                        _sizes = sorted(_raw, reverse=True)
                        if n_cand > FRINGE_MAX_SHARE * c["px"]:
                            summary["defects"].append(
                                f"{view}: {name} {c['role']} "
                                f"component {c['px']}px "
                                f"{c['bbox']} foreign fringe "
                                f"{n_cand}px over "
                                f"{FRINGE_MAX_SHARE:.0%} -- a "
                                "foreign mass, not fringe; "
                                "trim withheld, cut untrimmed")
                        elif not _sizes or _sizes[0] < 16 or (
                                len(_sizes) > 1
                                and _sizes[1] >= 16):
                            summary["defects"].append(
                                f"{view}: {name} {c['role']} "
                                f"component {c['px']}px "
                                f"{c['bbox']} fringe trim "
                                f"{n_cand}px would fragment "
                                "the lock; trim withheld, "
                                "cut untrimmed")
                        else:
                            trim = cand
                            # gold specks the fringe bridged
                            # (John's piece 05: 9+3px) are real
                            # hair but not part of the piece;
                            # they stay in the donor counted
                            # small rather than fragmenting the
                            # new section or being deleted
                            kept = _lab == (
                                1 + _raw.index(max(_raw)))
                cuts.append((c, kept, trim))
            if not cuts:
                continue
            named = []
            for c, mask, trim in cuts:
                tbase = ROLE_BASE[c["role"]]
                prefix = "" if view == "single" \
                    else f"{view} "
                plain = f"{prefix}{tbase}"
                if c["role"] in ("front", "back") \
                        and plain not in used_names:
                    new_name = plain
                else:
                    nums = []
                    for other in used_names:
                        p = _parse(other)
                        if p["base"] == tbase and \
                                (p["view"] or "single") == view \
                                and p["piece"]:
                            nums.append(p["piece"])
                    n = (max(nums) + 1) if nums else 1
                    if tbase == "hair strand":
                        new_name = f"{prefix}hair strand {n:02d}"
                    else:
                        new_name = \
                            f"{prefix}{tbase} piece {n:02d}"
                if new_name in used_names:
                    summary["problems"].append(
                        f"{new_name}: cut name already "
                        "exists; hair pass not applied")
                    return summary
                used_names.add(new_name)
                named.append((new_name, tbase, c["role"],
                              mask & ~trim, trim))
            planned.append((view, name, named))

    next_id = 1
    for layer in layers:
        m = re.match(r"L(\d+)$", str(layer.get("id", "")))
        if m:
            next_id = max(next_id, int(m.group(1)) + 1)
    created = []
    for view, name, named in planned:
        srec = by_name[name][0]
        plate = np.array(Image.open(os.path.join(
            result_dir, srec["file"])).convert("RGBA"))
        for new_name, tbase, role, mask, trim in named:
            rgba = np.zeros_like(plate)
            rgba[mask] = plate[mask]
            # trimmed fringe leaves the donor too -- the
            # non-hair section underneath owns those px
            plate[mask | trim] = 0
            layer_id = f"L{next_id:03d}"
            next_id += 1
            fname = "layers/{}_{}.png".format(
                layer_id, new_name.replace(" ", "_"))
            os.makedirs(os.path.join(result_dir, "layers"),
                        exist_ok=True)
            Image.fromarray(rgba).save(
                os.path.join(result_dir, fname))
            prefix = "" if view == "single" else f"{view} "
            parent_name = f"{prefix}{tbase}"
            if parent_name not in by_name \
                    or parent_name == new_name:
                parent_name = name
            pz = by_name[parent_name][0].get("z")
            if not isinstance(pz, (int, float)):
                pz = srec.get("z") \
                    if isinstance(srec.get("z"),
                                  (int, float)) else 140
            ys, xs = np.nonzero(mask)
            record = {
                "id": layer_id, "name": new_name,
                "file": fname, "kind": "cutout",
                "z": pz + 1,
                "pivot": [float(xs.mean()),
                          float(ys.mean())],
                "parent": parent_name,
                "bbox": _bbox(mask),
                "pixels": int(mask.sum()),
                "in_composite": True,
                "taxonomy": {"class": tbase,
                             "family": "hair",
                             "kind": "hair",
                             "status": "emitted",
                             "known": True},
                "hair_role": role, "split_from": name,
            }
            if int(trim.sum()):
                record["fringe_trim_px"] = int(trim.sum())
                record["fringe_trim"] = (
                    "foreign skin/blush fringe far from every "
                    "hair median, already claimed by a "
                    "non-hair section underneath, trimmed "
                    "from the cut lock (cycle 5377)")
                summary["trimmed_px"] += int(trim.sum())
            layers.append(record)
            by_name[new_name] = [record]
            created.append(record)
            summary["cut_px"] += int(mask.sum())
        Image.fromarray(plate).save(
            os.path.join(result_dir, srec["file"]))
        smask = plate[:, :, 3] > 10
        srec["pixels"] = int(smask.sum())
        srec["bbox"] = _bbox(smask)
        if smask.any():
            # the stored pivot may sit in a cut lock
            # (full-body back hair pivot in the crown cap);
            # re-anchor it on what remains
            sys_, sxs = np.nonzero(smask)
            srec["pivot"] = [float(sxs.mean()),
                             float(sys_.mean())]
        summary["records"][name] = {
            "pixels": srec["pixels"], "bbox": srec["bbox"],
            "pivot": srec.get("pivot")}
    order = manifest.get("composite_order")
    if isinstance(order, list):
        for record in created:
            zmap = {n: (recs[0].get("z") if len(recs) == 1
                        else None)
                    for n, recs in by_name.items()}
            pos = len(order)
            for i, other in enumerate(order):
                oz = zmap.get(other)
                if isinstance(oz, (int, float)) \
                        and oz > record["z"]:
                    pos = i
                    break
            order.insert(pos, record["name"])
    with open(os.path.join(result_dir, "manifest.json"),
              "w") as f:
        json.dump(manifest, f, indent=2)
    summary["applied"] = True
    summary["created"] = created
    summary["created_px"] = sum(r["pixels"] for r in created)
    return summary


def format_report(report):
    lines = [f"hair pass judge: {report['disclaimer']}"]
    for problem in report["problems"]:
        lines.append(f"problem: {problem}")
    for view, v in sorted(report["views"].items()):
        lines.append(f"{view}: {v['verdict']}")
        if v["verdict"] != "judged":
            continue
        lines.append(f"  anchor {v['anchor']} {v['anchor_bbox']}"
                     f" roles_px={v['roles_px']}"
                     f" missing={v['roles_missing']}")
        for name, s in sorted(v["sections"].items()):
            lines.append(
                f"  {name}: {s['px']}px {s['components']} comps"
                f" debris={s['debris_px']} minor={s['minor_px']}"
                f" {','.join(s['verdicts'])}")
            for c in s["major"]:
                lines.append(
                    f"    {c['role']} {c['px']}px {c['bbox']}"
                    f" body_share={c['body_share']}"
                    f" below_chin={c['below_chin_share']}")
            for c in s.get("minor") or []:
                lines.append(
                    f"    minor {c['role']} {c['px']}px "
                    f"{c['bbox']} colour_dist="
                    f"{c.get('colour_dist')}")
    return "\n".join(lines)
